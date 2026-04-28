"""
Final Unified Graph

Combines all graph-style execution paths behind one LangGraph router:
- normal             -> UnifiedAgent.run
- research           -> UnifiedAgent.run_research_streaming
- simple_rag         -> SimpleRAG.run
- research_pipeline  -> ResearchPipeline.run_streaming
- crag               -> ResearchGraph.run

Use `mode="auto"` (default) to route by available inputs:
- if `topic` is present -> research
- else -> normal
"""
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from loguru import logger

from backend.graph.unified_agent import get_unified_agent
from backend.graph.simple_rag import get_simple_rag
from backend.graph.research_pipeline import get_research_pipeline
from backend.graph.research_graph import get_research_graph


class FinalGraphState(TypedDict, total=False):
    mode: str
    route: str

    # Inputs
    query: str
    topic: str
    session_id: Optional[str]
    session_title: Optional[str]
    web_search_approved: bool
    chat_history: List[Dict[str, Any]]

    # Outputs
    result: Dict[str, Any]
    error: str


class FinalUnifiedGraph:
    def __init__(self):
        self.unified_agent = get_unified_agent()
        self.simple_rag = get_simple_rag()
        self.research_pipeline = get_research_pipeline()
        self.research_graph = get_research_graph()
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(FinalGraphState)

        workflow.add_node("route", self._route_node)
        workflow.add_node("normal", self._run_normal)
        workflow.add_node("research", self._run_research)
        workflow.add_node("simple_rag", self._run_simple_rag)
        workflow.add_node("research_pipeline", self._run_research_pipeline)
        workflow.add_node("crag", self._run_crag)

        workflow.set_entry_point("route")
        workflow.add_conditional_edges(
            "route",
            self._route_decision,
            {
                "normal": "normal",
                "research": "research",
                "simple_rag": "simple_rag",
                "research_pipeline": "research_pipeline",
                "crag": "crag",
            },
        )

        workflow.add_edge("normal", END)
        workflow.add_edge("research", END)
        workflow.add_edge("simple_rag", END)
        workflow.add_edge("research_pipeline", END)
        workflow.add_edge("crag", END)

        return workflow.compile(checkpointer=MemorySaver())

    def compiled_graph_mermaid(self) -> str:
        """
        Return graph structure in Mermaid format, matching compiled LangGraph style.
        Falls back to a static structure if runtime graph rendering is unavailable.
        """
        try:
            compiled_graph = self.graph.get_graph()
            return compiled_graph.draw_mermaid()
        except Exception:
            return (
                "graph TD\n"
                "  __start__ --> route\n"
                "  route --> normal\n"
                "  route --> research\n"
                "  route --> simple_rag\n"
                "  route --> research_pipeline\n"
                "  route --> crag\n"
                "  normal --> __end__\n"
                "  research --> __end__\n"
                "  simple_rag --> __end__\n"
                "  research_pipeline --> __end__\n"
                "  crag --> __end__\n"
            )

    def compiled_graph_structure(self) -> Dict[str, Any]:
        """Return a lightweight structure view similar to compiled graph metadata."""
        return {
            "entry": "route",
            "nodes": [
                "route",
                "normal",
                "research",
                "simple_rag",
                "research_pipeline",
                "crag",
            ],
            "edges": [
                ["__start__", "route"],
                ["route", "normal"],
                ["route", "research"],
                ["route", "simple_rag"],
                ["route", "research_pipeline"],
                ["route", "crag"],
                ["normal", "__end__"],
                ["research", "__end__"],
                ["simple_rag", "__end__"],
                ["research_pipeline", "__end__"],
                ["crag", "__end__"],
            ],
        }

    async def _route_node(self, state: FinalGraphState) -> Dict[str, Any]:
        mode = (state.get("mode") or "auto").strip().lower()

        if mode in {"normal", "research", "simple_rag", "research_pipeline", "crag"}:
            return {"route": mode}

        # Auto-routing policy: topic implies research mode, otherwise normal mode.
        if state.get("topic"):
            return {"route": "research"}
        return {"route": "normal"}

    def _route_decision(self, state: FinalGraphState) -> str:
        route = state.get("route", "normal")
        logger.info(f"[FinalUnifiedGraph] route={route}")
        return route

    async def _run_normal(self, state: FinalGraphState) -> Dict[str, Any]:
        query = (state.get("query") or "").strip()
        if not query:
            return {"error": "Missing query for normal mode", "result": {}}

        result = await self.unified_agent.run(
            query=query,
            session_id=state.get("session_id"),
            web_search_approved=bool(state.get("web_search_approved", False)),
            session_title=state.get("session_title"),
        )
        return {"result": result, "error": ""}

    async def _run_research(self, state: FinalGraphState) -> Dict[str, Any]:
        topic = (state.get("topic") or state.get("query") or "").strip()
        if not topic:
            return {"error": "Missing topic/query for research mode", "result": {}}

        events: List[Dict[str, Any]] = []
        final_result: Dict[str, Any] = {}

        async for event in self.unified_agent.run_research_streaming(
            topic=topic,
            session_id=state.get("session_id"),
            session_title=state.get("session_title"),
        ):
            events.append(event)
            if event.get("type") == "error":
                return {
                    "error": event.get("message", "Research flow failed"),
                    "result": {"events": events},
                }
            if event.get("type") == "result":
                final_result = {
                    "content": event.get("content", ""),
                    "sources": event.get("sources", []),
                    "session_id": event.get("session_id", ""),
                    "session_title": event.get("session_title", ""),
                }

        return {"result": {"events": events, **final_result}, "error": ""}

    async def _run_simple_rag(self, state: FinalGraphState) -> Dict[str, Any]:
        query = (state.get("query") or "").strip()
        if not query:
            return {"error": "Missing query for simple_rag mode", "result": {}}

        result = await self.simple_rag.run(
            query=query,
            session_id=state.get("session_id"),
            chat_history=state.get("chat_history"),
            session_title=state.get("session_title"),
        )
        return {"result": result, "error": ""}

    async def _run_research_pipeline(self, state: FinalGraphState) -> Dict[str, Any]:
        topic = (state.get("topic") or state.get("query") or "").strip()
        if not topic:
            return {"error": "Missing topic/query for research_pipeline mode", "result": {}}

        events: List[Dict[str, Any]] = []
        final_result: Dict[str, Any] = {}

        async for event in self.research_pipeline.run_streaming(topic):
            events.append(event)
            if event.get("type") == "error":
                return {
                    "error": event.get("message", "Research pipeline failed"),
                    "result": {"events": events},
                }
            if event.get("type") == "result":
                final_result = {
                    "content": event.get("content", ""),
                    "sources": event.get("sources", []),
                }

        return {"result": {"events": events, **final_result}, "error": ""}

    async def _run_crag(self, state: FinalGraphState) -> Dict[str, Any]:
        query = (state.get("query") or state.get("topic") or "").strip()
        if not query:
            return {"error": "Missing query/topic for crag mode", "result": {}}

        result = await self.research_graph.run(
            query=query,
            session_id=state.get("session_id"),
            chat_history=state.get("chat_history"),
        )
        return {"result": result, "error": ""}

    async def run(self, state: FinalGraphState) -> FinalGraphState:
        """Run unified graph with explicit or auto mode routing."""
        thread_id = state.get("session_id") or "final-unified-graph"
        return await self.graph.ainvoke(
            state,
            config={"configurable": {"thread_id": thread_id}},
        )


_final_graph: Optional[FinalUnifiedGraph] = None


def get_final_graph() -> FinalUnifiedGraph:
    global _final_graph
    if _final_graph is None:
        _final_graph = FinalUnifiedGraph()
    return _final_graph
