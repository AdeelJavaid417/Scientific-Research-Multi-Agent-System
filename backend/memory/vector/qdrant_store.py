"""
Qdrant Vector Store
- Auto-recreates collection if deleted
- Smart chunking with regex filtering
"""
import os
import re
import uuid
from typing import List, Dict, Optional, Tuple
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from loguru import logger
import numpy as np

from backend.config.settings import get_settings


# ── Smart text cleaner ────────────────────────────────────────────────────────
def clean_chunk(text: str) -> Optional[str]:
    """
    Returns cleaned text or None if the chunk is junk/useless.
    Filters out: page numbers, headers, TOC lines, whitespace blobs,
    excessive punctuation, URLs only, single words, copyright lines.
    """
    t = text.strip()

    # Too short to be useful
    if len(t) < 40:
        return None

    # Mostly non-alphanumeric (symbols, dots, dashes)
    alpha_ratio = len(re.findall(r'[a-zA-Z]', t)) / max(len(t), 1)
    if alpha_ratio < 0.35:
        return None

    # Lines that are just page numbers / chapter headers (e.g. "Chapter 3", "Page 12")
    if re.match(r'^(chapter|page|section|part|appendix|table of contents|index)\s*[\d\w]*\.?$', t, re.IGNORECASE):
        return None

    # Mostly dots/dashes (TOC lines like "Introduction ......... 5")
    if len(re.findall(r'[.\-_]{3,}', t)) > 2:
        return None

    # Copyright / legal boilerplate
    if re.search(r'(all rights reserved|copyright ©|\bISBN\b|printed in|published by)', t, re.IGNORECASE):
        return None

    # Pure URLs
    if re.match(r'^https?://\S+$', t):
        return None

    # Repeated single character (e.g. "- - - - - -")
    if re.match(r'^(\W\s*){5,}$', t):
        return None

    # Fewer than 5 actual words
    words = re.findall(r'\b\w+\b', t)
    if len(words) < 5:
        return None

    # Clean extra whitespace
    t = re.sub(r'\s+', ' ', t)
    return t


class QdrantStore:
    def __init__(self):
        self.settings   = get_settings()
        self.client     = None
        self.model      = None
        self.model_path = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "..", "models", "all-MiniLM-L6-v2"
        ))
        self._init_connection()
        self._init_model()
        self._ensure_collection()

    def _init_connection(self):
        try:
            self.client = QdrantClient(
                host=self.settings.qdrant_host,
                port=self.settings.qdrant_port
            )
            logger.info(f"✅ Qdrant connected: {self.settings.qdrant_url}")
        except Exception as e:
            logger.error(f"❌ Qdrant connection failed: {e}")
            raise

    def _init_model(self):
        try:
            if os.path.exists(self.model_path):
                logger.info(f"📂 Loading model from local cache: {self.model_path}")
                self.model = SentenceTransformer(self.model_path)
            else:
                logger.info(f"⬇️ Downloading model: {self.settings.sentence_transformer_model}")
                self.model = SentenceTransformer(self.settings.sentence_transformer_model)
                os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
                self.model.save(self.model_path)
                logger.info(f"💾 Model saved to: {self.model_path}")
            logger.info(f"✅ Embedding model ready: {self.settings.sentence_transformer_model}")
        except Exception as e:
            logger.error(f"❌ Model loading failed: {e}")
            raise

    def _ensure_collection(self):
        """Create collection if it doesn't exist. Called at startup and before every operation."""
        try:
            existing = [c.name for c in self.client.get_collections().collections]
            if self.settings.qdrant_collection not in existing:
                self.client.create_collection(
                    collection_name=self.settings.qdrant_collection,
                    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
                )
                logger.info(f"✅ Created Qdrant collection: {self.settings.qdrant_collection}")
            else:
                logger.info(f"✅ Using existing collection: {self.settings.qdrant_collection}")
        except Exception as e:
            logger.error(f"❌ Collection setup failed: {e}")
            raise

    def _safe_ensure_collection(self):
        """Silently recreate collection if it was deleted mid-session."""
        try:
            existing = [c.name for c in self.client.get_collections().collections]
            if self.settings.qdrant_collection not in existing:
                logger.warning(f"Collection '{self.settings.qdrant_collection}' missing — recreating...")
                self.client.create_collection(
                    collection_name=self.settings.qdrant_collection,
                    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
                )
                logger.info(f"✅ Recreated collection: {self.settings.qdrant_collection}")
        except Exception as e:
            logger.error(f"Collection recreate failed: {e}")

    def embed_text(self, text: str) -> List[float]:
        embedding = self.model.encode(text, convert_to_numpy=True)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.tolist()

    def add_documents(self, documents: List[Document], batch_size: int = 100) -> int:
        """Index documents. Auto-recreates collection if missing."""
        self._safe_ensure_collection()

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=self.embed_text(doc.page_content),
                payload={"content": doc.page_content, **doc.metadata}
            )
            for doc in documents
        ]
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.settings.qdrant_collection,
                points=points[i:i + batch_size]
            )
        logger.info(f"✅ Added {len(documents)} documents to Qdrant")
        return len(documents)

    def _do_search(self, query_vector: List[float], top_k: int):
        self._safe_ensure_collection()
        try:
            response = self.client.query_points(
                collection_name=self.settings.qdrant_collection,
                query=query_vector,
                limit=top_k,
                with_payload=True
            )
            hits = response.points if hasattr(response, "points") else list(response)
            logger.debug(f"Qdrant query_points returned {len(hits)} hits")
            return hits
        except AttributeError:
            pass
        except Exception as e:
            logger.debug(f"query_points failed: {e}")

        try:
            hits = self.client.search(
                collection_name=self.settings.qdrant_collection,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True
            )
            logger.debug(f"Qdrant search() returned {len(hits)} hits")
            return hits
        except Exception as e:
            logger.error(f"All Qdrant search methods failed: {e}")
            return []

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        query_vector = self.embed_text(query)
        hits         = self._do_search(query_vector, top_k)
        results = []
        for hit in hits:
            payload = hit.payload or {}
            doc = Document(
                page_content=payload.get("content", ""),
                metadata={k: v for k, v in payload.items() if k != "content"}
            )
            results.append((doc, hit.score))
        return results

    def delete_by_source(self, filename: str) -> bool:
        """Delete all vectors for a specific source file."""
        self._safe_ensure_collection()
        try:
            self.client.delete(
                collection_name=self.settings.qdrant_collection,
                points_selector=Filter(
                    must=[FieldCondition(key="source", match=MatchValue(value=filename))]
                )
            )
            logger.info(f"✅ Deleted vectors for source: {filename}")
            return True
        except Exception as e:
            logger.error(f"Delete by source failed: {e}")
            return False

    def get_stats(self) -> Dict:
        self._safe_ensure_collection()
        try:
            info = self.client.get_collection(self.settings.qdrant_collection)
            return {
                "collection_name": self.settings.qdrant_collection,
                "vectors_count":   info.vectors_count,
                "status":          str(info.status),
                "qdrant_url":      self.settings.qdrant_url,
                "model_path":      self.model_path
            }
        except Exception as e:
            return {"error": str(e)}


_qdrant_store: Optional[QdrantStore] = None

def get_qdrant_store() -> QdrantStore:
    global _qdrant_store
    if _qdrant_store is None:
        _qdrant_store = QdrantStore()
    return _qdrant_store
