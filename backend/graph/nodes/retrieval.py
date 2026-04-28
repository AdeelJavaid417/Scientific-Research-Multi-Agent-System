"""
Retrieval Node - Fetch from Qdrant
LangSmith: traced as "retrieval" node within the parent CRAG trace
"""
from typing import Dict
from loguru import logger
from langsmith import traceable

from backend.graph.state import GraphState
from backend.memory.vector.qdrant_store import get_qdrant_store
from backend.config.settings import get_settings


class RetrievalNode:
    def __init__(self):
        self.qdrant   = get_qdrant_store()
        self.settings = get_settings()

    @traceable(name="node:retrieval", run_type="retriever",
               metadata={"node": "retrieval", "description": "Qdrant vector search"})
    async def run(self, state: GraphState) -> Dict:
        """Retrieve documents from Qdrant — traced as 'node:retrieval'"""
        query = state["query"]
        logger.info(f"Retrieving from Qdrant: {query[:50]}...")

        results = self.qdrant.search(query, top_k=self.settings.top_k_retrieval)

        docs = []
        for doc, score in results:
            docs.append(doc)
            title = doc.metadata.get("title", "Unknown")[:30]
            logger.debug(f"  Retrieved: {title}... (score: {score:.3f})")

        logger.info(f"Retrieved {len(docs)} documents")
        return {"docs": docs, "status": "retrieved"}


retrieval_node_instance = RetrievalNode()
