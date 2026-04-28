"""
Unified Research Agent — single chatbot with two modes:

NORMAL MODE (checkbox unchecked):
  1. Validate query (LLM classifier)
  2. Search PDFs if any uploaded
  3. If found → answer from PDF
  4. If not found → HITL: "Search internet?" Yes/No
  5. Yes → Tavily general web (no arxiv/semantic scholar)
  6. No → polite message

RESEARCH MODE (checkbox checked):
  → CRAG pipeline: vector store → evaluate → Semantic Scholar + arxiv + web → refine → structured Markdown report
  → Returns downloadable Markdown with full references

Personal questions → always answered from Mem0 memory

LangSmith Integration:
  - Normal mode: top-level trace "agent:run" with child spans per step
  - Research mode: top-level trace "agent:run_research" wrapping all 6 steps
  - Each sub-operation (validate, refine_query, search_pdfs, etc.) traced as child spans
  - All traces appear under project "scientific-research-agent"
"""
import asyncio
import re
from typing import List, Dict, Optional, AsyncGenerator
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from tavily import TavilyClient
import aiohttp
from loguru import logger
from langsmith import traceable

from backend.memory.vector.qdrant_store import get_qdrant_store
from backend.memory.stm.postgres_store  import get_stm_store
from backend.memory.ltm.mem0_store      import get_ltm_store
from backend.graph.nodes.doc_evaluator  import DocEvaluatorNode
from backend.graph.nodes.knowledge_refiner import KnowledgeRefinerNode
from backend.config.settings import get_settings, configure_langsmith

MIN_RELEVANCE_SCORE = 0.25

RESEARCH_STEPS = [
    ("vector_search", "🔍 Searching your uploaded papers"),
    ("evaluate",      "📊 Evaluating document relevance (CRAG)"),
    ("paper_search",  "📚 Searching Semantic Scholar & arXiv"),
    ("web_search",    "🌐 Supplementing with web results"),
    ("refine",        "✂️  Refining & filtering knowledge"),
    ("generate",      "📝 Generating structured research report"),
]


class UnifiedAgent:
    def __init__(self):
        configure_langsmith()
        self.settings  = get_settings()
        self.qdrant    = get_qdrant_store()
        self.stm       = get_stm_store()
        self.ltm       = get_ltm_store()
        self.evaluator = DocEvaluatorNode()
        self.refiner   = KnowledgeRefinerNode()

        self.llm_fast = ChatGroq(
            api_key=self.settings.groq_api_key,
            model="openai/gpt-oss-120b",
            temperature=0.0
        )
        self.llm_main = ChatGroq(
            api_key=self.settings.groq_api_key,
            model="openai/gpt-oss-120b",
            temperature=0.2
        )
        self.tavily = TavilyClient(api_key=self.settings.tavily_api_key)

    # ── Query Validation ──────────────────────────────────────────────────────
    @traceable(name="agent:validate_query", run_type="llm",
               metadata={"step": "validate_query", "model": "openai/gpt-oss-120b"})
    async def validate_query(self, query: str) -> Dict:
        """Classify query — traced as 'agent:validate_query'"""
        prompt = (
            "Classify this user query strictly. Reply with ONLY one JSON object:\n\n"
            '{"valid": true,  "type": "personal"}     <- about user (name, preferences, history)\n'
            '{"valid": true,  "type": "pdf_question"}  <- any clear factual/research/knowledge question\n'
            '{"valid": false, "reason": "Please write a clear, specific question about a topic."}\n\n'
            "Rules:\n"
            "- Short greetings ('hi', 'hello') -> invalid\n"
            "- Gibberish, random chars, 'what is what', 'blah blah' -> invalid\n"
            "- Anything with a real topic (science, history, tech, medicine, books, people) -> valid\n"
            "- 'Who am I', 'what do I like', 'what is my name' -> valid personal\n"
            "- When in doubt -> valid pdf_question\n\n"
            f"Query: {query}\nJSON:"
        )
        try:
            result = await self.llm_fast.ainvoke(prompt)
            match  = re.search(r'\{.*?\}', result.content.strip(), re.DOTALL)
            if match:
                import json
                return json.loads(match.group())
        except Exception as e:
            logger.warning(f"[Agent] Validation error: {e}")
        return {"valid": True, "type": "pdf_question"}

    # ── Check indexed docs ────────────────────────────────────────────────────
    def has_indexed_docs(self) -> bool:
        """Check if any vectors exist in Qdrant"""
        try:
            self.qdrant._safe_ensure_collection()
            info = self.qdrant.client.get_collection(self.settings.qdrant_collection)
            for attr in ("points_count", "vectors_count", "indexed_vectors_count"):
                val = getattr(info, attr, None)
                if val is not None:
                    return int(val) > 0
            try:
                result = self.qdrant.client.count(
                    collection_name=self.settings.qdrant_collection,
                    exact=False
                )
                return result.count > 0
            except Exception:
                pass
            results, _ = self.qdrant.client.scroll(
                collection_name=self.settings.qdrant_collection,
                limit=1,
                with_payload=False,
                with_vectors=False
            )
            return len(results) > 0
        except Exception as e:
            logger.warning(f"[Agent] has_indexed_docs error: {e}")
            try:
                docs = self._get_stm_docs()
                return len(docs) > 0
            except Exception:
                return False

    def _get_stm_docs(self):
        try:
            return self.stm.list_documents(limit=1)
        except Exception:
            return []

    # ── PDF search ────────────────────────────────────────────────────────────
    @traceable(name="agent:refine_query", run_type="llm",
               metadata={"step": "refine_query", "model": "openai/gpt-oss-120b"})
    async def refine_query(self, query: str) -> str:
        """Use LLM to rewrite query for better vector retrieval — traced"""
        try:
            prompt = (
                "Rewrite this question into a better search query for semantic vector retrieval.\n"
                "Rules:\n"
                "- Expand abbreviations\n"
                "- Add relevant synonyms or related terms\n"
                "- Keep it concise (1-2 sentences max)\n"
                "- Preserve the original intent\n"
                "- Do NOT add unrelated terms\n"
                "Return ONLY the rewritten query, nothing else.\n\n"
                f"Original: {query}\n\nRewritten:"
            )
            result = await self.llm_fast.ainvoke(prompt)
            refined = result.content.strip()
            if refined and len(refined) > 5:
                logger.info(f"[Agent] Query refined: '{query[:40]}' → '{refined[:60]}'")
                return refined
        except Exception as e:
            logger.warning(f"[Agent] Query refinement failed: {e}")
        return query

    def search_pdfs(self, query: str, top_k: int = None) -> List[tuple]:
        k    = top_k or self.settings.top_k_retrieval
        hits = self.qdrant.search(query, top_k=k)
        return [(doc, score) for doc, score in hits if score >= MIN_RELEVANCE_SCORE]

    # ── General web search ────────────────────────────────────────────────────
    @traceable(name="agent:search_web_general", run_type="tool",
               metadata={"step": "web_search", "source": "tavily"})
    async def search_web_general(self, query: str) -> List[Document]:
        """General Tavily web search — traced"""
        try:
            results = self.tavily.search(
                query=query,
                max_results=5,
                search_depth="advanced",
                exclude_domains=["arxiv.org", "semanticscholar.org", "scholar.google.com",
                                  "researchgate.net", "pubmed.ncbi.nlm.nih.gov"]
            )
            docs = []
            for r in results.get("results", []):
                docs.append(Document(
                    page_content=f"Title: {r.get('title','')}\n{r.get('content','')}",
                    metadata={"source": "web", "title": r.get("title",""), "url": r.get("url","")}
                ))
            logger.info(f"[Agent] General web: {len(docs)} results")
            return docs
        except Exception as e:
            logger.error(f"[Agent] Web search failed: {e}")
            return []

    # ── Academic paper search ─────────────────────────────────────────────────
    @traceable(name="agent:search_academic", run_type="tool",
               metadata={"step": "academic_search", "sources": "semantic_scholar+arxiv"})
    async def search_academic(self, query: str) -> List[Document]:
        """Search Semantic Scholar API + arXiv via Tavily — traced"""
        docs = []

        # 1. Semantic Scholar
        try:
            url    = "https://api.semanticscholar.org/graph/v1/paper/search"
            params = {"query": query, "fields": "title,abstract,year,authors,openAccessPdf", "limit": 5}
            headers = {}
            if self.settings.semantic_scholar_api_key:
                headers["x-api-key"] = self.settings.semantic_scholar_api_key
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        for paper in data.get("data", []):
                            abstract = paper.get("abstract") or "No abstract available"
                            content  = f"Title: {paper.get('title','')}\nAbstract: {abstract}\nYear: {paper.get('year','')}"
                            pdf_url  = ""
                            if paper.get("openAccessPdf"):
                                pdf_url = paper["openAccessPdf"].get("url", "")
                            docs.append(Document(
                                page_content=content,
                                metadata={
                                    "source": "semantic_scholar",
                                    "title":  paper.get("title",""),
                                    "year":   paper.get("year",""),
                                    "url":    pdf_url,
                                    "authors": [a.get("name","") for a in paper.get("authors",[])]
                                }
                            ))
            logger.info(f"[Agent] Semantic Scholar: {len(docs)} papers")
        except Exception as e:
            logger.warning(f"[Agent] Semantic Scholar failed: {e}")

        # 2. arXiv via Tavily
        try:
            arxiv_results = self.tavily.search(
                query=f"{query} site:arxiv.org",
                max_results=3,
                search_depth="advanced"
            )
            for r in arxiv_results.get("results", []):
                if "arxiv.org" in r.get("url", ""):
                    docs.append(Document(
                        page_content=f"Title: {r.get('title','')}\n{r.get('content','')}",
                        metadata={"source": "arxiv", "title": r.get("title",""), "url": r.get("url","")}
                    ))
            logger.info(f"[Agent] arXiv: {len([d for d in docs if d.metadata.get('source')=='arxiv'])} papers")
        except Exception as e:
            logger.warning(f"[Agent] arXiv search failed: {e}")

        return docs

    # ── Generate normal answer ────────────────────────────────────────────────
    @traceable(name="agent:generate_answer", run_type="llm",
               metadata={"step": "generate_answer", "model": "openai/gpt-oss-120b"})
    async def generate_answer(self, query: str, context_docs: List[tuple],
                               history_str: str, ltm_ctx: str,
                               preferences: str, source_label: str) -> Dict:
        """Generate answer from context — traced as 'agent:generate_answer'"""
        if source_label == "pdf":
            system = (
                "You are a helpful research assistant with access to the user's uploaded PDF documents.\n"
                "RULES:\n"
                "1. Use the context chunks to answer as best you can — partial context is still useful.\n"
                "2. For broad questions ('what is this book about', 'summarize this'), synthesize ALL chunks.\n"
                "3. Cite [Source N] for specific facts.\n"
                "4. If the context is partially relevant, answer what you can and note any gaps.\n"
                "5. Start your response with INSUFFICIENT: (and nothing else on that line) ONLY IF "
                "the context chunks are 100% completely unrelated to the question — not just incomplete.\n"
                "6. Never use INSUFFICIENT: just because the answer is incomplete — only if context is totally off-topic."
            )
        else:
            system = (
                "You are a research assistant. Answer using the provided web search results.\n"
                "Cite sources by title or URL. Be accurate and comprehensive."
            )

        context = "\n\n".join(
            f"[Source {i+1}] {doc.page_content}"
            for i, (doc, _) in enumerate(context_docs)
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", (
                "Style preferences:\n{preferences}\n\n"
                "Conversation history:\n{history}\n\n"
                "Question: {question}\n\nContext from PDFs:\n{context}\n\n"
                "Relevant memory:\n{ltm}\n\nAnswer:"
            ))
        ])
        result = await (prompt | self.llm_main).ainvoke({
            "preferences": preferences or "None",
            "history":     history_str or "None",
            "question":    query,
            "context":     context[:5000],
            "ltm":         (ltm_ctx or "")[:600] or "None"
        })
        raw = result.content.strip()

        if raw.startswith("INSUFFICIENT:"):
            logger.info("[Agent] LLM flagged context as insufficient → triggering HITL")
            return {"answer": raw.replace("INSUFFICIENT:", "").strip(), "sufficient": False}

        return {"answer": raw, "sufficient": True}

    # ── Generate structured research report ───────────────────────────────────
    @traceable(name="agent:generate_research_report", run_type="llm",
               metadata={"step": "research_report", "model": "openai/gpt-oss-120b"})
    async def generate_research_report(self, topic: str, context_docs: List[Document],
                                        ltm_ctx: str) -> str:
        """Generate full Markdown research report — traced"""
        context = "\n\n".join(
            f"[Source {i+1}] (from: {doc.metadata.get('source','?')})\n{doc.page_content}"
            for i, doc in enumerate(context_docs[:12])
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an expert scientific researcher and technical writer.\n"
                "Write a comprehensive, well-structured research report in Markdown.\n\n"
                "REQUIRED SECTIONS (use ## headings):\n"
                "1. ## Executive Summary\n"
                "2. ## Background & Context\n"
                "3. ## Key Findings\n"
                "4. ## Methodology & Approaches\n"
                "5. ## Applications & Use Cases\n"
                "6. ## Limitations & Challenges\n"
                "7. ## Future Directions\n"
                "8. ## References\n\n"
                "FORMATTING RULES:\n"
                "- Use **bold** for key terms\n"
                "- Use bullet points for lists\n"
                "- Cite as [Source N] inline\n"
                "- Academic tone, minimum 800 words\n"
                "- References section: list each source with title and URL if available"
            )),
            ("human", (
                "Research Topic: **{topic}**\n\n"
                "User's past research context:\n{ltm}\n\n"
                "Source materials:\n{context}\n\n"
                "Write the full research report in Markdown:"
            ))
        ])
        result = await (prompt | self.llm_main).ainvoke({
            "topic":   topic,
            "ltm":     ltm_ctx or "None",
            "context": context[:6000]
        })
        return result.content

    # ── Session helpers ───────────────────────────────────────────────────────
    def _setup_session(self, query, session_id, session_title):
        if not session_id:
            title      = session_title or query[:60]
            session_id = self.stm.create_session(title)
        else:
            self.stm.add_message(session_id, "user", query)
        db_history  = self.stm.get_messages(session_id, limit=20)
        ltm_ctx     = self.ltm.get_context(query)
        preferences = self.ltm.get_style_preferences()
        history_str = ""
        for msg in (db_history or [])[-8:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            history_str += f"{role}: {msg.get('content','')}\n"
        return session_id, history_str, ltm_ctx, preferences

    def _get_title(self, session_id, fallback):
        sess = self.stm.get_session(session_id)
        return sess.get("title","") if sess else fallback[:40]

    # ── MAIN RUN — Normal Mode ─────────────────────────────────────────────────
    @traceable(
        name="agent:run",
        run_type="chain",
        metadata={
            "pipeline": "UnifiedAgent-Normal",
            "description": "Normal mode: validate → PDF search → HITL → web fallback"
        }
    )
    async def run(self, query: str, session_id: Optional[str] = None,
                  web_search_approved: bool = False,
                  session_title: Optional[str] = None) -> Dict:
        """
        Normal mode full pipeline.
        LangSmith top-level trace: 'agent:run'
        Child spans: agent:validate_query, agent:refine_query,
                     agent:search_web_general, agent:generate_answer
        """
        session_id, history_str, ltm_ctx, preferences = self._setup_session(
            query, session_id, session_title
        )

        # Step 1: Validate
        validation = await self.validate_query(query)
        if not validation.get("valid"):
            msg = f"⚠️ {validation.get('reason', 'Please write a clear, specific question about a topic.')}"
            self.stm.add_message(session_id, "assistant", msg)
            return {"status": "invalid", "answer": msg, "sources": [],
                    "session_id": session_id, "session_title": self._get_title(session_id, query)}

        query_type = validation.get("type", "pdf_question")

        # Step 2: Personal → LTM
        if query_type == "personal":
            answer = await self.answer_personal(query, ltm_ctx)
            self.stm.add_message(session_id, "assistant", answer)
            asyncio.create_task(self.ltm.extract_and_store(query, answer, session_id))
            return {"status": "answered", "answer": answer, "sources": [],
                    "session_id": session_id, "session_title": self._get_title(session_id, query)}

        # Step 3: Web search approved (HITL yes)
        if web_search_approved:
            web_docs = await self.search_web_general(query)
            if web_docs:
                ctx_docs   = [(doc, 1.0) for doc in web_docs]
                gen_result = await self.generate_answer(query, ctx_docs, history_str, ltm_ctx, preferences, "web")
                answer     = gen_result["answer"]
                sources    = [{"id":i+1,"title":d.metadata.get("title","Web"),
                               "source":"web","url":d.metadata.get("url","")}
                              for i,(d,_) in enumerate(ctx_docs)]
                self.stm.add_message(session_id, "assistant", answer, {"sources": sources})
                asyncio.create_task(self.ltm.extract_and_store(query, answer, session_id))
                return {"status":"answered","answer":answer,"sources":sources,
                        "session_id":session_id,"session_title":self._get_title(session_id,query)}
            else:
                msg = "I couldn't find relevant results on the web for this query."
                self.stm.add_message(session_id, "assistant", msg)
                return {"status":"answered","answer":msg,"sources":[],
                        "session_id":session_id,"session_title":self._get_title(session_id,query)}

        # Step 4: Try PDFs
        has_docs = self.has_indexed_docs()
        if has_docs:
            refined_query = await self.refine_query(query)
            pdf_hits = self.search_pdfs(refined_query)
            if not pdf_hits and refined_query != query:
                logger.info("[Agent] Refined query found nothing, trying original")
                pdf_hits = self.search_pdfs(query)

            if not pdf_hits:
                all_hits = self.qdrant.search(refined_query, top_k=10)
                if all_hits:
                    best_score = all_hits[0][1]
                    logger.info(f"[Agent] Best score with relaxed search: {best_score:.3f}")
                    if best_score >= 0.15:
                        pdf_hits = [(doc, score) for doc, score in all_hits[:5]]

            if pdf_hits:
                ctx_docs = [(doc, score) for doc, score in pdf_hits]
                gen_result = await self.generate_answer(
                    query, ctx_docs, history_str, ltm_ctx, preferences, "pdf"
                )
                answer    = gen_result["answer"]
                sufficient = gen_result["sufficient"]

                sources = [{"id":i+1,"title":doc.metadata.get("source","Unknown"),
                             "source":"pdf","score":round(score,3),"url":""}
                            for i,(doc,score) in enumerate(pdf_hits)]

                if not sufficient:
                    logger.info("[Agent] Context insufficient for query → HITL triggered")
                    return {
                        "status":        "hitl_web",
                        "answer":        "I couldn't find relevant information about this specific question in your uploaded PDFs.",
                        "sources":       sources,
                        "session_id":    session_id,
                        "session_title": self._get_title(session_id, query)
                    }

                self.stm.add_message(session_id, "assistant", answer, {"sources": sources})
                asyncio.create_task(self.ltm.extract_and_store(query, answer, session_id))
                return {"status":"answered","answer":answer,"sources":sources,
                        "session_id":session_id,"session_title":self._get_title(session_id,query)}
            else:
                return {"status":"hitl_web",
                        "answer":"I couldn't find relevant information in your uploaded PDFs for this question.",
                        "sources":[],"session_id":session_id,"session_title":self._get_title(session_id,query)}
        else:
            return {"status":"hitl_web",
                    "answer":"No PDFs are indexed yet.",
                    "sources":[],"session_id":session_id,"session_title":self._get_title(session_id,query)}

    @traceable(name="agent:answer_personal", run_type="llm",
               metadata={"step": "personal_memory", "model": "openai/gpt-oss-120b"})
    async def answer_personal(self, query: str, ltm_ctx: str) -> str:
        """Answer personal questions from LTM — traced"""
        all_memory = self.ltm.get_all_personal_memory()
        combined   = all_memory or ltm_ctx or "No memory stored yet."
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a personal assistant with full access to the user's memory.\n"
                "Answer from the memory context below. Include specific details you know.\n"
                "If you don't have certain info, say so and ask them to share it."
            )),
            ("human", "All stored memory about this user:\n{memory}\n\nQuestion: {question}\n\nAnswer:")
        ])
        result = await (prompt | self.llm_main).ainvoke(
            {"memory": combined[:3000], "question": query}
        )
        return result.content

    # ── RESEARCH MODE — CRAG + Academic Search ────────────────────────────────
    @traceable(
        name="agent:run_research",
        run_type="chain",
        metadata={
            "pipeline": "UnifiedAgent-Research",
            "description": "Research mode: vector_search→CRAG→academic→web→refine→report"
        }
    )
    async def run_research_streaming(self, topic: str,
                                      session_id: Optional[str] = None,
                                      session_title: Optional[str] = None
                                      ) -> AsyncGenerator[Dict, None]:
        """
        Research pipeline with streaming SSE events.
        LangSmith top-level trace: 'agent:run_research'
        Child spans: node:evaluate, agent:search_academic,
                     agent:search_web_general, node:refine, agent:generate_research_report
        """
        # Session setup
        if not session_id:
            title      = session_title or f"Research: {topic[:40]}"
            session_id = self.stm.create_session(title)
        else:
            self.stm.add_message(session_id, "user", f"[Research] {topic}")
        ltm_ctx = self.ltm.get_context(topic)

        try:
            # ── Step 1: Vector store search ──────────────────────────────────
            yield {"type":"step_start","step":"vector_search","label":RESEARCH_STEPS[0][1]}
            local_docs_raw = self.qdrant.search(topic, top_k=self.settings.top_k_retrieval)
            local_docs     = [doc for doc, _ in local_docs_raw]
            yield {"type":"step_done","step":"vector_search"}

            # ── Step 2: CRAG evaluate ─────────────────────────────────────────
            yield {"type":"step_start","step":"evaluate","label":RESEARCH_STEPS[1][1]}
            eval_state  = {"query": topic, "docs": local_docs}
            eval_result = await self.evaluator.run(eval_state)
            verdict     = eval_result.get("verdict","INCORRECT")
            good_docs   = eval_result.get("good_docs",[])
            yield {"type":"step_done","step":"evaluate"}
            yield {"type":"verdict","verdict":verdict,"reason":eval_result.get("reason","")}

            # ── Step 3: Academic paper search ─────────────────────────────────
            academic_docs: List[Document] = []
            yield {"type":"step_start","step":"paper_search","label":RESEARCH_STEPS[2][1]}
            academic_docs = await self.search_academic(topic)
            yield {"type":"step_done","step":"paper_search"}

            # ── Step 4: Supplement with general web ───────────────────────────
            web_docs: List[Document] = []
            if verdict in ("INCORRECT","AMBIGUOUS") or not academic_docs:
                yield {"type":"step_start","step":"web_search","label":RESEARCH_STEPS[3][1]}
                web_docs = await self.search_web_general(topic)
                yield {"type":"step_done","step":"web_search"}
            else:
                yield {"type":"step_skip","step":"web_search","label":"🌐 Sufficient sources found"}

            # ── Step 5: Refine ────────────────────────────────────────────────
            yield {"type":"step_start","step":"refine","label":RESEARCH_STEPS[4][1]}
            all_source_docs = list(good_docs) + academic_docs + web_docs
            if all_source_docs:
                refine_state   = {"query":topic,"verdict":verdict,
                                   "good_docs":good_docs,"web_docs":academic_docs+web_docs}
                refine_result  = await self.refiner.run(refine_state)
                refined_ctx    = refine_result.get("refined_context","")
                if not refined_ctx.strip():
                    refined_ctx = "\n\n".join(d.page_content for d in all_source_docs)
            else:
                refined_ctx = ""
            yield {"type":"step_done","step":"refine"}

            # ── Step 6: Generate report ───────────────────────────────────────
            yield {"type":"step_start","step":"generate","label":RESEARCH_STEPS[5][1]}
            report_docs = []
            for d in all_source_docs:
                report_docs.append(d)
            if refined_ctx:
                from langchain_core.documents import Document as LCDoc
                report_docs = [LCDoc(page_content=refined_ctx,
                                      metadata={"source":"refined","title":"Refined Context"})] + report_docs

            report = await self.generate_research_report(topic, report_docs, ltm_ctx)
            yield {"type":"step_done","step":"generate"}

            # Build sources
            sources = []
            seen    = set()
            for doc in all_source_docs:
                t = doc.metadata.get("title") or doc.metadata.get("source","Unknown")
                if t not in seen:
                    seen.add(t)
                    sources.append({
                        "id":     len(sources)+1,
                        "title":  t,
                        "source": doc.metadata.get("source","unknown"),
                        "url":    doc.metadata.get("url",""),
                        "year":   doc.metadata.get("year","")
                    })

            # Persist
            self.stm.add_message(session_id, "assistant",
                                  f"[Research Report] {topic}", {"sources": sources})
            asyncio.create_task(
                self.ltm.extract_and_store(f"Research on: {topic}", report[:600], session_id)
            )

            yield {"type":"result","content":report,"sources":sources,
                   "session_id":session_id,"session_title":self._get_title(session_id,topic)}

        except Exception as e:
            logger.error(f"[Agent] Research streaming error: {e}")
            yield {"type":"error","message":str(e)}


_agent: Optional[UnifiedAgent] = None

def get_unified_agent() -> UnifiedAgent:
    global _agent
    if _agent is None:
        _agent = UnifiedAgent()
    return _agent
