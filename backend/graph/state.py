"""
Chatbot State for Corrective RAG with Memory
"""
from typing import TypedDict, List, Dict, Optional, Annotated
from operator import add
from langchain_core.documents import Document


class GraphState(TypedDict):
    """State for conversational research agent"""

    # Chat
    query: str
    session_id: str
    chat_history: List[Dict]

    # Corrective RAG
    docs: List[Document]
    good_docs: List[Document]
    doc_scores: List[float]

    # Evaluation
    verdict: str  # "CORRECT", "INCORRECT", "AMBIGUOUS"
    reason: str

    # Knowledge Refinement
    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    # Web Search
    web_query: str
    web_docs: List[Document]

    # Response
    answer: str
    sources: List[Dict]

    # Memory
    stm_context: Dict
    ltm_context: str

    # Control
    iteration_count: int
    max_iterations: int
    status: str
    papers_processed: List[str]
    errors: Annotated[List[str], add]
