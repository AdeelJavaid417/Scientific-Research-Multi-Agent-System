"""
Knowledge Refiner - Sentence-level decomposition and filtering
Part of Corrective RAG
LangSmith: traced as "node:refine" with kept/total sentence counts
"""
import re
from typing import Dict, List
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger
from langsmith import traceable

from backend.graph.state import GraphState
from backend.config.settings import get_settings


class KeepOrDrop(BaseModel):
    keep:   bool
    reason: str


class KnowledgeRefinerNode:
    def __init__(self):
        self.settings = get_settings()
        self.llm = ChatGroq(
            api_key=self.settings.groq_api_key,
            model="openai/gpt-oss-120b",
            temperature=0.1
        )

        self.filter_prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a strict relevance filter.\n"
                "Decide if this sentence helps answer the question.\n"
                "Return keep=true ONLY if directly relevant."
            )),
            ("human", "Question: {question}\n\nSentence:\n{sentence}\n\nKeep this sentence? (true/false):")
        ])
        self.filter_chain = self.filter_prompt | self.llm.with_structured_output(KeepOrDrop)

    def decompose_to_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        text      = re.sub(r"\s+", " ", text).strip()
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if len(s.strip()) > 20]

    @traceable(name="node:refine:sentence_filter", run_type="llm",
               metadata={"step": "sentence_filter"})
    async def filter_sentence(self, sentence: str, query: str) -> bool:
        """LLM judge: is this sentence relevant? — traced as sub-span"""
        try:
            result = await self.filter_chain.ainvoke({
                "question": query,
                "sentence": sentence
            })
            return result.keep
        except Exception as e:
            logger.error(f"Filter error: {e}")
            return True  # default: keep on error

    @traceable(name="node:refine", run_type="chain",
               metadata={"node": "refine", "description": "Sentence-level knowledge filtering"})
    async def run(self, state: GraphState) -> Dict:
        """Refine knowledge based on verdict — traced as 'node:refine'"""
        query     = state["query"]
        verdict   = state["verdict"]
        good_docs = state["good_docs"]
        web_docs  = state.get("web_docs", [])

        logger.info(f"Refining knowledge (verdict: {verdict})...")

        if verdict == "CORRECT":
            docs_to_use = good_docs
        elif verdict == "INCORRECT":
            docs_to_use = web_docs
        else:  # AMBIGUOUS
            docs_to_use = good_docs + web_docs

        if not docs_to_use:
            logger.warning("No documents to refine")
            return {
                "strips":          [],
                "kept_strips":     [],
                "refined_context": "No relevant context found."
            }

        all_text  = "\n\n".join([d.page_content for d in docs_to_use])
        sentences = self.decompose_to_sentences(all_text)
        logger.info(f"Decomposed into {len(sentences)} sentences")

        kept_sentences = []
        for sentence in sentences[:50]:  # cap at 50 to avoid overload
            if await self.filter_sentence(sentence, query):
                kept_sentences.append(sentence)

        refined_context = "\n".join(kept_sentences)
        logger.info(f"Kept {len(kept_sentences)}/{len(sentences)} sentences")

        return {
            "strips":          sentences,
            "kept_strips":     kept_sentences,
            "refined_context": refined_context
        }


refiner_node = KnowledgeRefinerNode()
