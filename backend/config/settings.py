"""
Configuration — Research Chatbot
"""
import os
from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", extra="ignore")

    # Required
    groq_api_key:  str
    tavily_api_key: str

    # Optional
    semantic_scholar_api_key: Optional[str] = None
    mem0_api_key:             Optional[str] = None

    # LangSmith — set LANGSMITH_TRACING=true and LANGSMITH_API_KEY to enable
    langsmith_api_key: Optional[str] = None
    langsmith_project: str  = "scientific-research-agent"
    langsmith_tracing: bool = False

    # PostgreSQL
    postgres_host:     str = "localhost"
    postgres_port:     int = 5432
    postgres_db:       str = "research_agent"
    postgres_user:     str = "research_user"
    postgres_password: str = "research_pass_123"

    # Qdrant
    qdrant_host:       str = "localhost"
    qdrant_port:       int = 6333
    qdrant_collection: str = "research_documents"

    # Embedding
    sentence_transformer_model: str = "all-MiniLM-L6-v2"

    # CRAG Thresholds
    upper_threshold: float = 0.6
    lower_threshold: float = 0.25

    # API
    api_host:   str  = "0.0.0.0"
    api_port:   int  = 8000
    api_reload: bool = True

    # Frontend
    streamlit_port: int = 8501

    # Research
    max_papers_per_query: int = 8
    chunk_size:           int = 512
    chunk_overlap:        int = 50
    top_k_retrieval:      int = 8

    @property
    def postgres_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


def configure_langsmith() -> bool:
    """
    Activate LangSmith full tracing.
    Set LANGSMITH_API_KEY and LANGSMITH_TRACING=true in .env to enable.

    All LangChain/LangGraph calls are automatically traced.
    @traceable decorators on node run() methods provide named spans.
    The top-level project name is 'scientific-research-agent' (or env override).
    """
    s = get_settings()
    if s.langsmith_api_key and s.langsmith_tracing:
        os.environ["LANGCHAIN_TRACING_V2"]  = "true"
        os.environ["LANGCHAIN_API_KEY"]     = s.langsmith_api_key
        os.environ["LANGCHAIN_PROJECT"]     = s.langsmith_project
        os.environ["LANGCHAIN_ENDPOINT"]    = "https://api.smith.langchain.com"
        # Also set LANGSMITH_* vars (newer SDK uses these)
        os.environ["LANGSMITH_TRACING"]     = "true"
        os.environ["LANGSMITH_API_KEY"]     = s.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"]     = s.langsmith_project
        from loguru import logger
        logger.info(f"✅ LangSmith tracing ON — project: {s.langsmith_project}")
        return True
    return False
