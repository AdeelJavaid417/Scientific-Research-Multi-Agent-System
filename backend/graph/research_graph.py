"""
Research Graph - Corrective RAG with Chatbot
Uses: Qdrant, Postgres, Mem0, Tavily, Semantic Scholar

LangSmith Integration:
  - Top-level trace named "research-graph:run" wraps the full LangGraph invocation
  - Each node (retrieve, evaluate, web_search, refine, generate) emits its own
    child span via @traceable on the node's run() method
  - All traces appear under project "scientific-research-agent" in LangSmith
"""
from typing import List, Dict, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from loguru import logger
from langsmith import traceable

from backend.graph.state import GraphState
from backend.graph.nodes.retrieval import retrieval_node_instance
from backend.graph.nodes.doc_evaluator import evaluator_node
from backend.graph.nodes.web_search import web_search_node_instance
from backend.graph.nodes.knowledge_refiner import refiner_node
from backend.graph.nodes.generator import generator_node_instance
from backend.memory.stm.postgres_store import get_stm_store
from backend.memory.ltm.mem0_store import get_ltm_store


class ResearchGraph:
    def __init__(self):
        self.stm = get_stm_store()
        self.ltm = get_ltm_store()
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build Corrective RAG graph"""
        workflow = StateGraph(GraphState)

        workflow.add_node("retrieve",   self._retrieve)
        workflow.add_node("evaluate",   self._evaluate)
        workflow.add_node("web_search", self._web_search)
        workflow.add_node("refine",     self._refine)
        workflow.add_node("generate",   self._generate)

        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "evaluate")

        workflow.add_conditional_edges(
            "evaluate",
            self._route_by_verdict,
            {
                "correct":   "refine",
                "incorrect": "web_search",
                "ambiguous": "web_search"
            }
        )

        workflow.add_edge("web_search", "refine")
        workflow.add_edge("refine",     "generate")
        workflow.add_edge("generate",   END)

        return workflow.compile(checkpointer=MemorySaver())

    async def _retrieve(self, state: GraphState):
        return await retrieval_node_instance.run(state)

    async def _evaluate(self, state: GraphState):
        result = await evaluator_node.run(state)
        self.stm.update_retrieval_meta(
            state["session_id"],
            {
                "verdict":       result.get("verdict"),
                "reason":        result.get("reason"),
                "scores":        result.get("doc_scores", []),
                "num_good_docs": len(result.get("good_docs", []))
            }
        )
        return result

    def _route_by_verdict(self, state: GraphState) -> str:
        verdict = state.get("verdict", "INCORRECT")
        logger.info(f"🚦 Routing by verdict: {verdict}")
        return verdict.lower()

    async def _web_search(self, state: GraphState):
        return await web_search_node_instance.run(state)

    async def _refine(self, state: GraphState):
        return await refiner_node.run(state)

    async def _generate(self, state: GraphState):
        result = await generator_node_instance.run(state)
        self.stm.add_message(
            state["session_id"],
            "assistant",
            result.get("answer", ""),
            {"sources": result.get("sources", [])}
        )
        return result

    @traceable(
        name="research-graph:run",
        run_type="chain",
        metadata={
            "pipeline": "CRAG",
            "description": "Full Corrective RAG: retrieve→evaluate→[web_search]→refine→generate"
        }
    )
    async def run(self, query: str, session_id: str = None,
                  chat_history: List[Dict] = None) -> GraphState:
        """
        Run the full CRAG graph.
        LangSmith top-level trace: 'research-graph:run'
        Child spans: node:retrieval, node:evaluate, node:web_search (if triggered),
                     node:refine, node:generate
        """
        if not session_id:
            session_id = self.stm.create_session(query)
        else:
            self.stm.add_message(session_id, "user", query)

        session     = self.stm.get_session(session_id)
        prev_chat   = session.get("chat_history", []) if session else []
        ltm_context = self.ltm.get_context(query)

        initial_state = GraphState(
            query=query,
            session_id=session_id,
            chat_history=chat_history or prev_chat,
            docs=[],
            good_docs=[],
            doc_scores=[],
            verdict="",
            reason="",
            strips=[],
            kept_strips=[],
            refined_context="",
            web_query="",
            web_docs=[],
            answer="",
            sources=[],
            stm_context={},
            ltm_context=ltm_context,
            iteration_count=0,
            max_iterations=3,
            status="running",
            papers_processed=[],
            errors=[]
        )

        return await self.graph.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": session_id}}
        )


_research_graph: Optional[ResearchGraph] = None


def get_research_graph() -> ResearchGraph:
    global _research_graph
    if _research_graph is None:
        _research_graph = ResearchGraph()
    return _research_graph
