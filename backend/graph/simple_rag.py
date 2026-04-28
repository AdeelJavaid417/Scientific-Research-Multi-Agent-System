"""
Simple RAG — Chat with Papers tab
Retrieve → Generate. Strictly PDF-only answers.
LTM: smart async extraction after each exchange.

LangSmith Integration:
  - Top-level trace: "simple-rag:run"
  - Child spans automatically captured via LangChain auto-instrumentation
    (ChatGroq chain invocation is traced by the LangChain callback system)
"""
import asyncio
from typing import List, Dict, Optional
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger
from langsmith import traceable

from backend.memory.vector.qdrant_store import get_qdrant_store
from backend.memory.stm.postgres_store  import get_stm_store
from backend.memory.ltm.mem0_store      import get_ltm_store
from backend.config.settings import get_settings, configure_langsmith

MIN_RELEVANCE_SCORE = 0.25


class SimpleRAG:
    def __init__(self):
        configure_langsmith()
        self.settings = get_settings()
        self.qdrant   = get_qdrant_store()
        self.stm      = get_stm_store()
        self.ltm      = get_ltm_store()
        self.llm      = ChatGroq(
            api_key=self.settings.groq_api_key,
            model="openai/gpt-oss-120b",
            temperature=0.2
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a helpful research assistant with access to the user's uploaded PDF documents.\n"
                "RULES:\n"
                "1. Use ALL provided context chunks to answer — even partial matches are useful.\n"
                "2. For broad questions (e.g. 'what is this book about'), synthesize across all chunks.\n"
                "3. Cite [Source N] for specific facts.\n"
                "4. ONLY say you cannot find information if the context is completely unrelated.\n"
                "5. Never refuse to answer if relevant chunks are present.\n"
                "6. Use style preferences to personalize response format."
            )),
            ("human", (
                "Style preferences:\n{preferences}\n\n"
                "Conversation history:\n{history}\n\n"
                "Question: {question}\n\n"
                "--- Context from uploaded PDFs ---\n{context}\n--- End of context ---\n\n"
                "Relevant past research memory:\n{ltm}\n\n"
                "Answer (ONLY from the PDF context above):"
            ))
        ])

    @traceable(
        name="simple-rag:run",
        run_type="chain",
        metadata={
            "pipeline": "SimpleRAG",
            "description": "Retrieve from Qdrant → Generate answer from PDFs"
        }
    )
    async def run(self, query: str, session_id: Optional[str] = None,
                  chat_history: Optional[List[Dict]] = None,
                  session_title: Optional[str] = None) -> Dict:
        """
        Full SimpleRAG pipeline.
        LangSmith top-level trace: 'simple-rag:run'
        """
        # ── 1. Session management ──────────────────────────────────────────
        if not session_id:
            title      = session_title or query[:60]
            session_id = self.stm.create_session(title)
        else:
            self.stm.add_message(session_id, "user", query)

        db_history = self.stm.get_messages(session_id, limit=20)
        prev_chat  = db_history if db_history else (chat_history or [])

        # ── 2. Long-term memory context ───────────────────────────────────
        ltm_ctx     = self.ltm.get_context(query)
        preferences = self.ltm.get_style_preferences()

        # ── 3. Retrieve from Qdrant ───────────────────────────────────────
        logger.info(f"[SimpleRAG] Retrieving for: {query[:60]}")
        hits = self.qdrant.search(query, top_k=self.settings.top_k_retrieval)
        relevant_hits = [(doc, score) for doc, score in hits if score >= MIN_RELEVANCE_SCORE]

        context = "\n\n".join(
            f"[Source {i+1}] (score: {score:.2f})\n{doc.page_content}"
            for i, (doc, score) in enumerate(relevant_hits)
        ) if relevant_hits else "No relevant content found in uploaded PDFs."

        history_str = ""
        for msg in prev_chat[-8:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            history_str += f"{role}: {msg.get('content', '')}\n"

        # ── 4. Generate ───────────────────────────────────────────────────
        logger.info(f"[SimpleRAG] Generating — {len(relevant_hits)} relevant docs found")
        chain  = self.prompt | self.llm
        result = await chain.ainvoke({
            "preferences": preferences or "None stored yet",
            "history":     history_str or "No previous conversation.",
            "question":    query,
            "context":     context[:5000],
            "ltm":         (ltm_ctx or "")[:600] or "None"
        })
        answer = result.content

        # ── 5. Sources ────────────────────────────────────────────────────
        sources = [{
            "id":     i + 1,
            "title":  doc.metadata.get("source", "Unknown"),
            "source": doc.metadata.get("source", "unknown"),
            "score":  round(score, 3),
            "url":    doc.metadata.get("url", "")
        } for i, (doc, score) in enumerate(relevant_hits)]

        # ── 6. Persist to STM ─────────────────────────────────────────────
        self.stm.add_message(session_id, "assistant", answer, {"sources": sources})

        # ── 7. Smart LTM extraction (async, non-blocking) ─────────────────
        asyncio.create_task(
            self.ltm.extract_and_store(
                query=query,
                answer=answer,
                session_id=session_id
            )
        )

        # ── 8. Session title ──────────────────────────────────────────────
        sess  = self.stm.get_session(session_id)
        title = sess.get("title", "") if sess else (session_title or query[:60])

        logger.info(f"[SimpleRAG] Done — session {session_id[:8]}")
        return {
            "session_id":    session_id,
            "session_title": title,
            "answer":        answer,
            "sources":       sources,
            "num_docs":      len(relevant_hits)
        }


_simple_rag: Optional[SimpleRAG] = None

def get_simple_rag() -> SimpleRAG:
    global _simple_rag
    if _simple_rag is None:
        _simple_rag = SimpleRAG()
    return _simple_rag
