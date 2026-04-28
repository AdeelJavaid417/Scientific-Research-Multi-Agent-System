"""
Document Evaluator - Scores each document individually
Core of Corrective RAG with lowered thresholds
LangSmith: traced as "node:evaluate" with verdict + scores in metadata
"""
from typing import Dict, List
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger
from langsmith import traceable

from backend.graph.state import GraphState
from backend.config.settings import get_settings


class DocEvalScore(BaseModel):
    """Score for a single document"""
    score: float = Field(description="Relevance score 0.0-1.0")
    reason: str  = Field(description="Why this score")


class DocEvaluatorNode:
    def __init__(self):
        self.settings = get_settings()
        self.llm = ChatGroq(
            api_key=self.settings.groq_api_key,
            model="openai/gpt-oss-120b",
            temperature=0.1
        )

        self.eval_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a strict retrieval evaluator.
Score how well this document chunk answers the question.

Scoring:
- 1.0: Perfect - contains complete answer
- 0.7-0.9: Good - contains most of answer
- 0.4-0.6: Partial - some relevant info
- 0.1-0.3: Weak - barely relevant
- 0.0: Irrelevant - no useful info

Be conservative with high scores."""),
            ("human", """Question: {question}

Document Chunk:
{chunk}

Score (0.0-1.0) and reason:""")
        ])

        self.eval_chain = self.eval_prompt | self.llm.with_structured_output(DocEvalScore)

    @traceable(name="node:evaluate", run_type="llm",
               metadata={"node": "evaluate", "description": "CRAG document relevance scoring"})
    async def run(self, state: GraphState) -> Dict:
        """Score each document, determine CRAG verdict — traced as 'node:evaluate'"""
        query = state["query"]
        docs  = state["docs"]

        if not docs:
            logger.warning("No documents to evaluate")
            return {
                "verdict":    "INCORRECT",
                "reason":     "No documents retrieved",
                "good_docs":  [],
                "doc_scores": []
            }

        logger.info(f"Evaluating {len(docs)} documents...")

        scores    = []
        good_docs = []

        for i, doc in enumerate(docs):
            try:
                result = await self.eval_chain.ainvoke({
                    "question": query,
                    "chunk":    doc.page_content[:1000]
                })
                scores.append(result.score)
                if result.score > self.settings.lower_threshold:
                    good_docs.append(doc)
                short_reason = result.reason[:50]
                logger.debug(f"  Doc {i}: {result.score:.2f} - {short_reason}...")
            except Exception as e:
                logger.error(f"Failed to evaluate doc {i}: {e}")
                scores.append(0.0)

        # Determine verdict
        if any(s >= self.settings.upper_threshold for s in scores):
            verdict = "CORRECT"
            reason  = f"At least one doc scored >= {self.settings.upper_threshold}"
        elif scores and all(s < self.settings.lower_threshold for s in scores):
            verdict   = "INCORRECT"
            reason    = f"All docs scored < {self.settings.lower_threshold}"
            good_docs = []
        else:
            verdict = "AMBIGUOUS"
            reason  = f"Mixed scores, no doc >= {self.settings.upper_threshold}"

        score_strs = ["{:.2f}".format(s) for s in scores]
        logger.info(f"Verdict: {verdict} (scores: {score_strs})")

        return {
            "verdict":    verdict,
            "reason":     reason,
            "good_docs":  good_docs,
            "doc_scores": scores
        }


evaluator_node = DocEvaluatorNode()
