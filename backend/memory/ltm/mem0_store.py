"""
Long-Term Memory (LTM) — Mem0 Cloud + local PostgreSQL mirror

What gets stored automatically:
  research_topic : specific topics the user explores
  key_fact       : important facts from documents/answers
  document_info  : info about uploaded books/papers (title, author, subject)
  style          : inferred response style preferences
  personal_info  : user's name, background, preferences they share
  research_summary: summaries of completed research reports

Mem0 v2 API requires filters={user_id:...} on search — handled here.
"""
import re
from typing import Dict, List, Optional
from loguru import logger

try:
    from mem0 import MemoryClient
    MEM0_AVAILABLE = True
except ImportError:
    MEM0_AVAILABLE = False

from backend.config.settings import get_settings

MEMORY_TYPES = {
    "research_topic":    "Research topic the user explored",
    "key_fact":          "Important fact from a document or answer",
    "document_info":     "Info about an uploaded document",
    "style":             "User response style preference",
    "personal_info":     "Personal info user shared (name, background, preferences)",
    "research_summary":  "Summary of a completed research report",
}


class LTMStore:
    def __init__(self):
        self.settings = get_settings()
        self.client   = None
        self._stm     = None
        self._llm     = None
        self._init_client()

    def _get_stm(self):
        if self._stm is None:
            from backend.memory.stm.postgres_store import get_stm_store
            self._stm = get_stm_store()
        return self._stm

    def _get_llm(self):
        if self._llm is None:
            from langchain_groq import ChatGroq
            self._llm = ChatGroq(
                api_key=self.settings.groq_api_key,
                model="openai/gpt-oss-120b",
                temperature=0.0
            )
        return self._llm

    def _init_client(self):
        if not MEM0_AVAILABLE:
            logger.warning("[LTM] mem0ai not installed")
            return
        try:
            key = self.settings.mem0_api_key
            if not key or "your_mem0" in key:
                logger.warning("[LTM] Mem0 API key not set")
                return
            self.client = MemoryClient(api_key=key)
            logger.info("✅ LTM (Mem0 Cloud) connected")
        except Exception as e:
            logger.error(f"[LTM] Mem0 connection failed: {e}")

    # ── Store one clean memory ────────────────────────────────────────────────
    def _store(self, content: str, mem_type: str,
               session_id: str = None, user_id: str = "default"):
        if not content or len(content.strip()) < 10:
            return
        synced = False
        if self.client:
            try:
                self.client.add(
                    [{"role": "user", "content": content}],
                    user_id=user_id,
                    metadata={"type": mem_type, "session_id": session_id or ""}
                )
                synced = True
                logger.debug(f"[LTM] Stored ({mem_type}): {content[:60]}")
            except Exception as e:
                logger.error(f"[LTM] Mem0 add failed: {e}")
        try:
            self._get_stm().save_memory_record(
                content=content, mem_type=mem_type,
                session_id=session_id, mem0_synced=synced,
                meta={"type": mem_type}
            )
        except Exception as e:
            logger.error(f"[LTM] Local mirror failed: {e}")

    # ── Auto-extract from Q&A ─────────────────────────────────────────────────
    async def extract_and_store(self, query: str, answer: str,
                                 session_id: str = None, user_id: str = "default"):
        """
        LLM extracts high-signal memories from a Q&A pair.
        Stores: topics researched, key facts, personal info shared, style preferences.
        """
        try:
            llm = self._get_llm()
            prompt = (
                "Extract useful long-term memories from this Q&A. Return JSON list only.\n"
                'Each item: {"type": "...", "content": "..."}\n\n'
                "Types:\n"
                "- research_topic: specific topic explored (e.g. 'User researches transformer attention mechanisms')\n"
                "- key_fact: important specific fact (e.g. 'Book: Deep Learning by Goodfellow, covers CNNs and backprop')\n"
                "- document_info: book/paper info revealed (e.g. 'Uploaded: Introduction to ML by Alpaydin')\n"
                "- personal_info: user shared personal info (e.g. 'User's name is Adeel', 'User is a CS student')\n"
                "- style: clear style preference shown (e.g. 'User prefers bullet-point concise answers')\n"
                "- research_summary: if a full research report was generated, one-sentence summary\n\n"
                "Rules:\n"
                "- Return [] if nothing genuinely worth storing\n"
                "- NEVER store generic activity like 'user asked a question' or 'user is researching'\n"
                "- Content must be specific, factual, reusable in future conversations\n"
                "- Max 3 items\n"
                "- Return ONLY valid JSON array, no explanation\n\n"
                f"Q: {query}\nA: {answer[:800]}\n\nJSON:"
            )
            result = await llm.ainvoke(prompt)
            text   = result.content.strip()
            import json
            match  = re.search(r'\[.*?\]', text, re.DOTALL)
            if not match:
                return
            items = json.loads(match.group())
            for item in items:
                if not isinstance(item, dict):
                    continue
                mem_type = item.get("type","")
                content  = (item.get("content") or "").strip()
                if mem_type in MEMORY_TYPES and content and len(content) > 15:
                    self._store(content, mem_type, session_id, user_id)
        except Exception as e:
            logger.warning(f"[LTM] extract_and_store failed: {e}")

    # ── Store document info on upload ─────────────────────────────────────────
    def store_document_info(self, filename: str, page_count: int = 0,
                             session_id: str = None, user_id: str = "default"):
        name = filename.rsplit(".", 1)[0].replace("_"," ").replace("-"," ")
        content = f"User uploaded document: '{name}'"
        if page_count:
            content += f" (~{page_count} pages)"
        self._store(content, "document_info", session_id, user_id)

    # ── Search ────────────────────────────────────────────────────────────────
    def search(self, query: str, user_id: str = "default", limit: int = 5) -> List[Dict]:
        """
        Mem0 v2 requires filters={user_id:...} — always pass it.
        Falls back to local Postgres if Mem0 fails.
        """
        if self.client:
            try:
                # v2 API: filters are mandatory
                results = self.client.search(
                    query=query,
                    user_id=user_id,
                    limit=limit,
                    filters={"user_id": user_id}   # required by Mem0 v2
                )
                if isinstance(results, list) and results:
                    return results
            except TypeError:
                # Older mem0ai version — try without filters param
                try:
                    results = self.client.search(query=query, user_id=user_id, limit=limit)
                    if isinstance(results, list) and results:
                        return results
                except Exception as e:
                    logger.error(f"[LTM] Mem0 search failed: {e}")
            except Exception as e:
                logger.error(f"[LTM] Mem0 search failed: {e}")

        # Local fallback
        try:
            rows = self._get_stm().get_memory_records(limit=limit)
            return [{"memory": r["content"], "type": r["type"]} for r in rows]
        except Exception:
            return []

    def get_context(self, query: str, user_id: str = "default") -> str:
        """Return relevant memories formatted for LLM prompts."""
        memories = self.search(query, user_id, limit=5)
        if not memories:
            return ""
        parts = []
        for mem in memories:
            content = mem.get("memory") or mem.get("content","")
            mtype   = mem.get("type","")
            if content and len(content) > 10:
                parts.append(f"[{mtype}] {content}")
        return "\n".join(parts)

    def get_all_personal_memory(self, user_id: str = "default") -> str:
        """Get ALL stored memories to answer personal questions comprehensively."""
        # Try Mem0 first with broader search
        if self.client:
            try:
                results = self.client.get_all(user_id=user_id)
                if isinstance(results, list) and results:
                    parts = []
                    for mem in results[:20]:
                        c = mem.get("memory") or mem.get("content","")
                        if c: parts.append(f"• {c}")
                    return "\n".join(parts)
            except Exception:
                pass
        # Local fallback
        try:
            rows = self._get_stm().get_memory_records(limit=30)
            if rows:
                parts = [f"• [{r['type']}] {r['content']}" for r in rows]
                return "\n".join(parts)
        except Exception:
            pass
        return ""

    def get_style_preferences(self, user_id: str = "default") -> str:
        try:
            rows = self._get_stm().get_memory_records(mem_type="style", limit=5)
            if not rows:
                return ""
            return "\n".join(f"• {r['content']}" for r in rows)
        except Exception:
            return ""

    # ── Legacy compat ─────────────────────────────────────────────────────────
    def add_memory(self, content: str, mem_type: str = "qa",
                   session_id: str = None, user_id: str = "default",
                   metadata: Dict = None) -> bool:
        skip = ["user is conducting","research session","user is asking","the user asked"]
        if any(p in content.lower() for p in skip):
            return False
        self._store(content, mem_type, session_id, user_id)
        return True

    def get_preferences(self, user_id: str = "default") -> str:
        return self.get_style_preferences(user_id)


_ltm_store: Optional[LTMStore] = None

def get_ltm_store() -> LTMStore:
    global _ltm_store
    if _ltm_store is None:
        _ltm_store = LTMStore()
    return _ltm_store
