"""
FastAPI Backend — Research Chatbot v4
"""
import os, sys, json, asyncio, hashlib
from contextlib import asynccontextmanager
from typing import List, Optional, AsyncGenerator

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.graph.unified_agent        import get_unified_agent
from backend.memory.vector.qdrant_store import get_qdrant_store, clean_chunk
from backend.memory.stm.postgres_store  import get_stm_store
from backend.memory.ltm.mem0_store      import get_ltm_store
from backend.config.settings import get_settings, configure_langsmith


class ChatRequest(BaseModel):
    query:               str
    session_id:          Optional[str]        = None
    web_search_approved: bool                 = False

class ResearchRequest(BaseModel):
    topic:      str
    session_id: Optional[str] = None


def sse(t: str, p: dict) -> str:
    return f"data: {json.dumps({'type': t, **p})}\n\n"


async def _gen_title(query: str) -> str:
    try:
        from langchain_groq import ChatGroq
        s   = get_settings()
        llm = ChatGroq(api_key=s.groq_api_key, model="openai/gpt-oss-120b", temperature=0.1)
        r   = await llm.ainvoke(
            f"Create a short 4-6 word title for a chat starting with: {query}\nReturn ONLY the title:")
        return r.content.strip()[:80] or query[:60]
    except Exception:
        return query[:60]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Research Chatbot v4...")
    try:
        configure_langsmith()
        get_settings()
        get_qdrant_store()
        get_stm_store()
        get_ltm_store()
        get_unified_agent()
        logger.info("✅ All services initialized")
    except Exception as e:
        logger.error(f"Init error: {e}"); raise
    yield
    logger.info("Shutting down...")


app = FastAPI(title="Research Chatbot", version="4.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Normal chat ───────────────────────────────────────────────────────────────
@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    async def generate() -> AsyncGenerator[str, None]:
        try:
            smart_title = None
            if not request.session_id:
                yield sse("step_start", {"step":"thinking","label":"🧠 Understanding question..."})
                smart_title = await _gen_title(request.query)

            yield sse("step_start", {"step":"retrieve","label":"🔍 Searching knowledge base..."})
            await asyncio.sleep(0)

            agent  = get_unified_agent()
            result = await agent.run(
                query=request.query,
                session_id=request.session_id,
                web_search_approved=request.web_search_approved,
                session_title=smart_title
            )

            status = result.get("status","answered")
            yield sse("step_done", {"step":"retrieve"})
            yield sse("step_done", {"step":"thinking"})

            if status == "invalid":
                yield sse("answer", {"content": result.get("answer","")})
            elif status == "hitl_web":
                yield sse("answer",   {"content": result.get("answer","")})
                yield sse("hitl_web", {"message": "Would you like me to search the internet for this?"})
            else:
                yield sse("step_start", {"step":"generate","label":"📝 Generating answer..."})
                yield sse("step_done",  {"step":"generate"})
                yield sse("answer",   {"content": result.get("answer","")})
                yield sse("sources",  {"sources": result.get("sources",[])})

            yield sse("session", {
                "session_id":    result.get("session_id",""),
                "session_title": result.get("session_title","")
            })
            yield sse("done", {})
        except Exception as e:
            logger.error(f"Chat error: {e}")
            yield sse("error", {"message": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── Research mode (CRAG + academic) ──────────────────────────────────────────
@app.post("/research/stream")
async def research_stream(request: ResearchRequest):
    async def generate() -> AsyncGenerator[str, None]:
        smart_title = None
        if not request.session_id:
            smart_title = await _gen_title(f"Research: {request.topic}")
        agent = get_unified_agent()
        async for event in agent.run_research_streaming(
            topic=request.topic,
            session_id=request.session_id,
            session_title=smart_title
        ):
            yield sse(event.pop("type"), event)

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── PDF Upload ────────────────────────────────────────────────────────────────
@app.post("/upload-pdf/stream")
async def upload_pdf_stream(file: UploadFile = File(...)):
    async def generate() -> AsyncGenerator[str, None]:
        try:
            yield sse("progress", {"message":"📖 Reading file...","percent":5})
            content   = await file.read()
            file_hash = hashlib.sha256(content).hexdigest()
            stm       = get_stm_store()

            yield sse("progress", {"message":"🔍 Checking for duplicates...","percent":10})
            if stm.document_exists(file_hash):
                yield sse("complete", {"filename":file.filename,"chunks_indexed":0,
                    "chunks_skipped":0,"total_chunks":0,
                    "message":"Already indexed — this exact file was uploaded before."})
                return

            yield sse("progress", {"message":"📄 Parsing PDF...","percent":20})
            import fitz
            doc   = fitz.open(stream=content, filetype="pdf")
            pages = doc.page_count
            text  = "".join(page.get_text() for page in doc)
            doc.close()

            if not text.strip():
                yield sse("error",{"message":"Could not extract text. PDF may be image-based."}); return

            yield sse("progress", {"message":"✂️  Splitting into chunks...","percent":30})
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_core.documents import Document
            raw_chunks  = RecursiveCharacterTextSplitter(chunk_size=512,chunk_overlap=50).split_text(text)

            yield sse("progress", {"message":"🧹 Filtering junk chunks...","percent":45})
            good_chunks = [c for raw in raw_chunks if (c := clean_chunk(raw))]
            total_raw   = len(raw_chunks)
            total_good  = len(good_chunks)
            filtered    = total_raw - total_good

            if not good_chunks:
                yield sse("error",{"message":"No usable content found after filtering."}); return

            yield sse("progress", {"message":f"📦 {total_good} quality chunks ready...","percent":55})
            documents = [
                Document(page_content=chunk,
                         metadata={"source":file.filename,"title":file.filename,
                                    "chunk":i,"file_hash":file_hash})
                for i, chunk in enumerate(good_chunks)
            ]

            yield sse("progress", {"message":f"🗄️  Indexing into Qdrant...","percent":65})
            qdrant = get_qdrant_store()
            added  = qdrant.add_documents(documents)

            yield sse("progress", {"message":"💾 Saving to database...","percent":90})
            stm.register_document(filename=file.filename, file_hash=file_hash,
                                   chunks_count=added, meta={"total_chunks":total_raw,"filtered":filtered})
            try:
                get_ltm_store().store_document_info(filename=file.filename, page_count=pages)
            except Exception: pass

            yield sse("progress", {"message":"✅ Done!","percent":100})
            yield sse("complete", {"filename":file.filename,"chunks_indexed":added,
                                    "chunks_skipped":filtered,"total_chunks":total_raw})
        except Exception as e:
            logger.error(f"Upload error: {e}")
            yield sse("error", {"message": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── Sessions ──────────────────────────────────────────────────────────────────
@app.get("/sessions")
async def list_sessions(limit: int = 20):
    try: return get_stm_store().list_sessions(limit=limit)
    except Exception: return []

@app.post("/sessions/new")
async def new_session(title: str = Query(default="New Session")):
    try:
        sid = get_stm_store().create_session(title)
        return {"session_id": sid, "title": title}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    try:
        s = get_stm_store().get_session(session_id)
        if not s: raise HTTPException(status_code=404, detail="Not found")
        return s
    except HTTPException: raise
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    try: get_stm_store().update_session_status(session_id,"deleted"); return {"success":True}
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))


# ── Documents ─────────────────────────────────────────────────────────────────
@app.get("/documents")
async def list_documents(limit: int = 50):
    try: return get_stm_store().list_documents(limit=limit)
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    try:
        stm = get_stm_store()
        db  = stm.Session()
        from backend.memory.stm.postgres_store import Document as DocModel
        doc = db.query(DocModel).filter_by(id=doc_id).first()
        db.close()
        if not doc: raise HTTPException(status_code=404, detail="Not found")
        get_qdrant_store().delete_by_source(doc.filename)
        stm.delete_document(doc_id)
        return {"success":True,"filename":doc.filename}
    except HTTPException: raise
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))


# ── Memory ────────────────────────────────────────────────────────────────────
@app.get("/memory/records")
async def get_memory_records(mem_type: Optional[str] = None, limit: int = 20):
    try: return get_stm_store().get_memory_records(mem_type=mem_type, limit=limit)
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/qdrant-stats")
async def qdrant_stats():
    try: return get_qdrant_store().get_stats()
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    q = p = False
    try: get_qdrant_store(); q = True
    except Exception: pass
    try: get_stm_store(); p = True
    except Exception: pass
    return {"status":"healthy","services":{"api":"up","qdrant":"up" if q else "down","postgres":"up" if p else "down"}}

if __name__ == "__main__":
    import uvicorn
    s = get_settings()
    uvicorn.run("backend.api.main:app", host=s.api_host, port=s.api_port, reload=s.api_reload)
