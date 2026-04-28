"""
Scientific Research Generator — CRAG pipeline for "Research" tab.

Flow:
  1. Retrieve from Qdrant (vector store)
  2. Evaluate docs (LLM judge — score each)
  3. Route:
       CORRECT   → skip web search, go straight to generate
       INCORRECT → discard local docs, search web
       AMBIGUOUS → keep good local docs + augment with web search
  4. Refine  — sentence-level filtering
  5. Generate — rich structured Markdown research document

LangSmith tracing is applied automatically when configured.
"""
import asyncio
from typing import List, Dict, Optional, AsyncGenerator

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from loguru import logger

from backend.memory.vector.qdrant_store import get_qdrant_store
from backend.graph.nodes.doc_evaluator import DocEvaluatorNode
from backend.graph.nodes.web_search import WebSearchNode
from backend.graph.nodes.knowledge_refiner import KnowledgeRefinerNode
from langsmith import traceable
from backend.config.settings import get_settings, configure_langsmith


RESEARCH_STEPS = [
    ("vector_search",  "🔍 Searching vector store (your uploaded papers)"),
    ("evaluate",       "📊 Evaluating document relevance (CRAG)"),
    ("web_search",     "🌐 Searching web & Semantic Scholar"),
    ("refine",         "✂️  Refining & filtering knowledge"),
    ("generate",       "📝 Generating structured research document"),
]


class ResearchPipeline:
    def __init__(self):
        configure_langsmith()
        self.settings = get_settings()
        self.qdrant   = get_qdrant_store()
        self.evaluator = DocEvaluatorNode()
        self.web_node  = WebSearchNode()
        self.refiner   = KnowledgeRefinerNode()
        self.llm = ChatGroq(
            api_key=self.settings.groq_api_key,
            model="openai/gpt-oss-120b",
            temperature=0.3
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an expert scientific researcher and technical writer.\n"
                "Your task: write a comprehensive, well-structured research document on the given topic.\n\n"
                "STRICT FORMAT RULES:\n"
                "1. Use Markdown with clear headings (##, ###)\n"
                "2. Include: Overview, Background, Key Findings, Methodology Notes, "
                "Applications, Limitations, Future Directions, References\n"
                "3. Use bullet points and numbered lists where appropriate\n"
                "4. Cite sources as [Source N] inline\n"
                "5. Be knowledge-dense, accurate, and academic in tone\n"
                "6. Minimum 600 words\n"
                "7. End with a 'References' section listing all sources used"
            )),
            ("human", (
                "Research Topic: {topic}\n\n"
                "Context from documents and web search:\n{context}\n\n"
                "Generate a full structured research document in Markdown:"
            ))
        ])

    # ── public streaming interface ───────────────────────────────────────────
    async def run_streaming(self, topic: str) -> AsyncGenerator[Dict, None]:
        """
        Yields progress dicts:
          {"type": "step_start", "step": str, "label": str}
          {"type": "step_done",  "step": str}
          {"type": "verdict",    "verdict": str, "reason": str}
          {"type": "result",     "content": str, "sources": list}
          {"type": "error",      "message": str}
        """
        try:
            # ── Step 1: Vector store search ─────────────────────────────
            yield {"type": "step_start", "step": "vector_search",
                   "label": RESEARCH_STEPS[0][1]}

            hits      = self.qdrant.search(topic, top_k=self.settings.top_k_retrieval)
            local_docs = [doc for doc, _ in hits]
            logger.info(f"[ResearchPipeline] Vector search: {len(local_docs)} docs")

            yield {"type": "step_done", "step": "vector_search"}

            # ── Step 2: CRAG Evaluate ────────────────────────────────────
            yield {"type": "step_start", "step": "evaluate",
                   "label": RESEARCH_STEPS[1][1]}

            # Build a minimal state dict for the evaluator node
            eval_state = {"query": topic, "docs": local_docs}
            eval_result = await self.evaluator.run(eval_state)

            verdict   = eval_result.get("verdict", "INCORRECT")
            reason    = eval_result.get("reason",  "")
            good_docs = eval_result.get("good_docs", [])

            logger.info(f"[ResearchPipeline] CRAG Verdict: {verdict}")
            yield {"type": "step_done",  "step": "evaluate"}
            yield {"type": "verdict", "verdict": verdict, "reason": reason}

            # ── Step 3: Web search (if needed) ───────────────────────────
            web_docs: List[Document] = []

            if verdict in ("INCORRECT", "AMBIGUOUS"):
                yield {"type": "step_start", "step": "web_search",
                       "label": RESEARCH_STEPS[2][1]}

                web_state  = {"query": topic, "web_query": topic, "web_docs": []}
                web_result = await self.web_node.run(web_state)
                web_docs   = web_result.get("web_docs", [])

                logger.info(f"[ResearchPipeline] Web docs: {len(web_docs)}")
                yield {"type": "step_done", "step": "web_search"}
            else:
                # Still mark step as skipped so UI can show it
                yield {"type": "step_skip", "step": "web_search",
                       "label": "🌐 Web search skipped (local docs sufficient)"}

            # ── Step 4: Refine ───────────────────────────────────────────
            yield {"type": "step_start", "step": "refine",
                   "label": RESEARCH_STEPS[3][1]}

            if verdict == "CORRECT":
                docs_to_refine = good_docs
            elif verdict == "INCORRECT":
                docs_to_refine = web_docs
            else:   # AMBIGUOUS
                docs_to_refine = good_docs + web_docs

            refine_state = {
                "query":     topic,
                "verdict":   verdict,
                "good_docs": good_docs,
                "web_docs":  web_docs
            }
            refine_result  = await self.refiner.run(refine_state)
            refined_context = refine_result.get("refined_context", "")

            if not refined_context.strip():
                refined_context = "\n\n".join(
                    d.page_content for d in (docs_to_refine or web_docs or local_docs)
                )

            yield {"type": "step_done", "step": "refine"}

            # ── Step 5: Generate ─────────────────────────────────────────
            yield {"type": "step_start", "step": "generate",
                   "label": RESEARCH_STEPS[4][1]}

            chain  = self.prompt | self.llm
            result = await chain.ainvoke({
                "topic":   topic,
                "context": refined_context[:6000]
            })
            content = result.content

            # Build sources
            all_docs = list(good_docs) + list(web_docs)
            sources  = []
            seen     = set()
            for i, doc in enumerate(all_docs):
                title = doc.metadata.get("title") or doc.metadata.get("source", "Unknown")
                if title not in seen:
                    seen.add(title)
                    sources.append({
                        "id":     len(sources) + 1,
                        "title":  title,
                        "source": doc.metadata.get("source", "unknown"),
                        "url":    doc.metadata.get("url", "")
                    })

            yield {"type": "step_done", "step": "generate"}
            yield {"type": "result", "content": content, "sources": sources}

        except Exception as e:
            logger.error(f"[ResearchPipeline] Error: {e}")
            yield {"type": "error", "message": str(e)}


_pipeline: Optional[ResearchPipeline] = None

def get_research_pipeline() -> ResearchPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ResearchPipeline()
    return _pipeline
