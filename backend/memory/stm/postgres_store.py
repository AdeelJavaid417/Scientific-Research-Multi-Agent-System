"""
PostgreSQL Store — self-migrating schema
Tables: chat_sessions, messages, documents, memory_records

On every startup, _run_migrations() issues ALTER TABLE ADD COLUMN IF NOT EXISTS
for any column that didn't exist in an older schema version.
This means it is safe to run against an existing database.
"""
import uuid
from datetime import datetime
from typing import Dict, List, Optional

# ── driver probe ──────────────────────────────────────────────────────────────
def _detect_driver() -> str:
    try:
        import psycopg2  # noqa
        return "postgresql+psycopg2"
    except ImportError:
        pass
    try:
        import pg8000  # noqa
        return "postgresql+pg8000"
    except ImportError:
        pass
    raise RuntimeError(
        "\n\n❌  No PostgreSQL driver found!\n"
        "    pip install psycopg2-binary   OR   pip install pg8000\n"
    )

# ── ORM ───────────────────────────────────────────────────────────────────────
from sqlalchemy import (
    create_engine, Column, String, DateTime, Text,
    JSON, Integer, ForeignKey, Index, text
)
from sqlalchemy.orm import sessionmaker, DeclarativeBase, relationship
from loguru import logger
from backend.config.settings import get_settings


class Base(DeclarativeBase):
    pass


# ── Table 1: chat_sessions ────────────────────────────────────────────────────
class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id             = Column(String,   primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at     = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at     = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    title          = Column(Text,     nullable=True)
    status         = Column(String,   default="active")
    retrieval_meta = Column(JSON,     default=dict)
    message_count  = Column(Integer,  default=0)

    messages = relationship("Message",      back_populates="session",
                            cascade="all, delete-orphan", order_by="Message.created_at")
    memories = relationship("MemoryRecord", back_populates="session",
                            cascade="all, delete-orphan")


# ── Table 2: messages ─────────────────────────────────────────────────────────
class Message(Base):
    __tablename__ = "messages"

    id         = Column(String,   primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String,   ForeignKey("chat_sessions.id", ondelete="CASCADE"),
                        nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    role       = Column(String)
    content    = Column(Text)
    sources    = Column(JSON,     default=list)
    meta       = Column(JSON,     default=dict)

    session = relationship("ChatSession", back_populates="messages")

    __table_args__ = (
        Index("ix_messages_session_created", "session_id", "created_at"),
    )


# ── Table 3: documents ────────────────────────────────────────────────────────
class Document(Base):
    __tablename__ = "documents"

    id           = Column(String,   primary_key=True, default=lambda: str(uuid.uuid4()))
    uploaded_at  = Column(DateTime, default=datetime.utcnow, index=True)
    filename     = Column(Text,     nullable=False)
    file_hash    = Column(String,   index=True)
    chunks_count = Column(Integer,  default=0)
    status       = Column(String,   default="indexed")
    meta         = Column(JSON,     default=dict)


# ── Table 4: memory_records ───────────────────────────────────────────────────
class MemoryRecord(Base):
    __tablename__ = "memory_records"

    id          = Column(String,   primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id  = Column(String,   ForeignKey("chat_sessions.id", ondelete="SET NULL"),
                         nullable=True, index=True)
    created_at  = Column(DateTime, default=datetime.utcnow, index=True)
    mem_type    = Column(String,   default="qa")
    content     = Column(Text)
    mem0_synced = Column(String,   default="no")
    meta        = Column(JSON,     default=dict)

    session = relationship("ChatSession", back_populates="memories")


# ── Migration helper ──────────────────────────────────────────────────────────
_MIGRATIONS = [
    # (table, column, column_definition)
    # Safe to re-run — uses IF NOT EXISTS
    ("chat_sessions", "title",         "TEXT"),
    ("chat_sessions", "message_count", "INTEGER DEFAULT 0"),
    ("chat_sessions", "retrieval_meta","JSONB DEFAULT '{}'"),
    ("messages",      "sources",       "JSONB DEFAULT '[]'"),
    ("messages",      "meta",          "JSONB DEFAULT '{}'"),
    ("documents",     "file_hash",     "TEXT"),
    ("documents",     "meta",          "JSONB DEFAULT '{}'"),
    ("memory_records","mem0_synced",   "TEXT DEFAULT 'no'"),
    ("memory_records","meta",          "JSONB DEFAULT '{}'"),
]

def _run_migrations(engine) -> None:
    """Add any missing columns to existing tables — safe to run every startup."""
    with engine.connect() as conn:
        for table, column, col_def in _MIGRATIONS:
            try:
                conn.execute(text(
                    f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {col_def}"
                ))
                conn.commit()
            except Exception as e:
                # Table might not exist yet (first run) — that's fine, create_all handles it
                logger.debug(f"[Migration] {table}.{column}: {e}")
    logger.info("[STM] Schema migrations applied")


# ── Store ─────────────────────────────────────────────────────────────────────
class STMStore:
    def __init__(self):
        self.settings = get_settings()
        self.engine   = None
        self.Session  = None
        self._init_db()

    def _init_db(self):
        driver = _detect_driver()
        logger.info(f"[STM] Postgres driver: {driver}")
        url = self.settings.postgres_url.replace("postgresql://", f"{driver}://", 1)
        try:
            self.engine = create_engine(
                url, pool_pre_ping=True, pool_recycle=300,
                pool_size=5, max_overflow=10
            )
            # 1. Create tables that don't exist yet
            Base.metadata.create_all(self.engine)
            # 2. Add any missing columns to tables that already existed
            _run_migrations(self.engine)
            self.Session = sessionmaker(bind=self.engine)
            logger.info("✅ STM (Postgres) connected — all tables ready")
        except Exception as e:
            logger.error(f"❌ STM connection failed: {e}")
            raise

    # ── Sessions ──────────────────────────────────────────────────────────────
    def create_session(self, title: str) -> str:
        db = self.Session()
        try:
            sid = str(uuid.uuid4())
            db.add(ChatSession(id=sid, title=(title or "New Session")[:200]))
            db.commit()
            logger.info(f"[STM] Session created: {sid[:8]}…")
            return sid
        finally:
            db.close()

    def get_session(self, session_id: str) -> Optional[Dict]:
        db = self.Session()
        try:
            s = db.query(ChatSession).filter_by(id=session_id).first()
            if not s:
                return None
            history = [
                {
                    "role":      m.role,
                    "content":   m.content,
                    "sources":   m.sources or [],
                    "timestamp": m.created_at.isoformat(),
                }
                for m in s.messages
            ]
            return {
                "id":             s.id,
                "title":          s.title or "",
                "query":          s.title or "",
                "status":         s.status,
                "chat_history":   history,
                "retrieval_meta": s.retrieval_meta or {},
                "message_count":  s.message_count or 0,
                "created_at":     s.created_at.isoformat(),
                "updated_at":     s.updated_at.isoformat(),
            }
        finally:
            db.close()

    def list_sessions(self, limit: int = 20) -> List[Dict]:
        db = self.Session()
        try:
            rows = (
                db.query(ChatSession)
                .order_by(ChatSession.updated_at.desc())
                .limit(limit)
                .all()
            )
            return [{
                "id":            s.id,
                "query":         (s.title or "")[:80],
                "status":        s.status,
                "message_count": s.message_count or 0,
                "updated_at":    s.updated_at.isoformat(),
            } for s in rows]
        finally:
            db.close()

    def update_session_status(self, session_id: str, status: str):
        db = self.Session()
        try:
            s = db.query(ChatSession).filter_by(id=session_id).first()
            if s:
                s.status     = status
                s.updated_at = datetime.utcnow()
                db.commit()
        finally:
            db.close()

    # ── Messages ──────────────────────────────────────────────────────────────
    def add_message(self, session_id: str, role: str, content: str,
                    metadata: Dict = None) -> str:
        db = self.Session()
        try:
            sources = (metadata or {}).get("sources", [])
            extra   = {k: v for k, v in (metadata or {}).items() if k != "sources"}
            msg_id  = str(uuid.uuid4())
            db.add(Message(
                id=msg_id,
                session_id=session_id,
                role=role,
                content=content,
                sources=sources,
                meta=extra
            ))
            s = db.query(ChatSession).filter_by(id=session_id).first()
            if s:
                s.message_count = (s.message_count or 0) + 1
                s.updated_at    = datetime.utcnow()
            db.commit()
            return msg_id
        finally:
            db.close()

    def get_messages(self, session_id: str, limit: int = 50) -> List[Dict]:
        db = self.Session()
        try:
            msgs = (
                db.query(Message)
                .filter_by(session_id=session_id)
                .order_by(Message.created_at.asc())
                .limit(limit)
                .all()
            )
            return [{
                "role":      m.role,
                "content":   m.content,
                "sources":   m.sources or [],
                "timestamp": m.created_at.isoformat(),
            } for m in msgs]
        finally:
            db.close()

    def update_retrieval_meta(self, session_id: str, meta: Dict):
        db = self.Session()
        try:
            s = db.query(ChatSession).filter_by(id=session_id).first()
            if s:
                s.retrieval_meta = meta
                s.updated_at     = datetime.utcnow()
                db.commit()
        finally:
            db.close()

    # ── Documents ─────────────────────────────────────────────────────────────
    def register_document(self, filename: str, file_hash: str,
                           chunks_count: int, meta: Dict = None) -> str:
        db = self.Session()
        try:
            doc_id = str(uuid.uuid4())
            db.add(Document(
                id=doc_id,
                filename=filename,
                file_hash=file_hash,
                chunks_count=chunks_count,
                meta=meta or {}
            ))
            db.commit()
            return doc_id
        finally:
            db.close()

    def document_exists(self, file_hash: str) -> bool:
        db = self.Session()
        try:
            return db.query(Document).filter_by(
                file_hash=file_hash, status="indexed"
            ).first() is not None
        finally:
            db.close()

    def list_documents(self, limit: int = 50) -> List[Dict]:
        db = self.Session()
        try:
            docs = (
                db.query(Document)
                .order_by(Document.uploaded_at.desc())
                .limit(limit)
                .all()
            )
            return [{
                "id":           d.id,
                "filename":     d.filename,
                "chunks_count": d.chunks_count,
                "status":       d.status,
                "uploaded_at":  d.uploaded_at.isoformat(),
            } for d in docs]
        finally:
            db.close()

    def delete_document(self, doc_id: str) -> bool:
        """Delete document record from DB (does NOT delete from Qdrant — use separate call)."""
        db = self.Session()
        try:
            d = db.query(Document).filter_by(id=doc_id).first()
            if d:
                db.delete(d)
                db.commit()
                return True
            return False
        finally:
            db.close()

    # ── Memory Records ────────────────────────────────────────────────────────
    def save_memory_record(self, content: str, mem_type: str = "qa",
                            session_id: str = None, mem0_synced: bool = False,
                            meta: Dict = None) -> str:
        db = self.Session()
        try:
            rec_id = str(uuid.uuid4())
            db.add(MemoryRecord(
                id=rec_id,
                session_id=session_id,
                mem_type=mem_type,
                content=content,
                mem0_synced="yes" if mem0_synced else "no",
                meta=meta or {}
            ))
            db.commit()
            return rec_id
        finally:
            db.close()

    def get_memory_records(self, mem_type: str = None,
                            limit: int = 20) -> List[Dict]:
        db = self.Session()
        try:
            q = db.query(MemoryRecord).order_by(MemoryRecord.created_at.desc())
            if mem_type:
                q = q.filter_by(mem_type=mem_type)
            rows = q.limit(limit).all()
            return [{
                "id":         r.id,
                "type":       r.mem_type,
                "content":    r.content,
                "session_id": r.session_id,
                "synced":     r.mem0_synced,
                "created_at": r.created_at.isoformat(),
            } for r in rows]
        finally:
            db.close()


# ── singleton ─────────────────────────────────────────────────────────────────
_stm_store: Optional[STMStore] = None

def get_stm_store() -> STMStore:
    global _stm_store
    if _stm_store is None:
        _stm_store = STMStore()
    return _stm_store
