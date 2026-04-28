"""
Generator Node - Create final answer with citations
LangSmith: traced as "node:generate" — final node, logs answer length + source count
"""
from typing import Dict, List
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger
from langsmith import traceable

from backend.graph.state import GraphState
from backend.config.settings import get_settings
from backend.memory.ltm.mem0_store import get_ltm_store


class GeneratorNode:
    def __init__(self):
        self.settings = get_settings()
        self.llm = ChatGroq(
            api_key=self.settings.groq_api_key,
            model="openai/gpt-oss-120b",
            temperature=0.2
        )
        self.ltm = get_ltm_store()

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a helpful research assistant.\n"
                "Answer using ONLY the provided context.\n"
                "Include citations [Source X] for key claims.\n"
                'If context is insufficient, say "I don\'t have enough information."\n\n'
                "Guidelines:\n"
                "1. Be conversational but informative\n"
                "2. Use bullet points for clarity\n"
                "3. Cite sources for facts\n"
                "4. Acknowledge uncertainty if present"
            )),
            ("human", (
                "Previous conversation:\n{history}\n\n"
                "Current question: {question}\n\n"
                "Context from documents:\n{context}\n\n"
                "Previous research memory:\n{ltm}\n\n"
                "Provide a helpful answer with citations:"
            ))
        ])

    @traceable(name="node:generate", run_type="llm",
               metadata={"node": "generate", "description": "Final answer generation with citations"})
    async def run(self, state: GraphState) -> Dict:
        """Generate final answer — traced as 'node:generate'"""
        query        = state["query"]
        context      = state["refined_context"]
        chat_history = state.get("chat_history", [])
        ltm_context  = self.ltm.get_context(query)

        logger.info("Generating answer...")

        # Build history string (last 4 exchanges)
        history_str = ""
        for msg in (chat_history or [])[-4:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            history_str += f"{role}: {msg.get('content', '')}\n"

        try:
            chain  = self.prompt | self.llm
            result = await chain.ainvoke({
                "history":  history_str,
                "question": query,
                "context":  context[:4000],
                "ltm":      (ltm_context or "")[:1000] or "None"
            })

            answer = result.content

            # Collect sources
            sources = []
            all_docs = list(state.get("good_docs", [])) + list(state.get("web_docs", []))
            for i, doc in enumerate(all_docs):
                meta = doc.metadata
                sources.append({
                    "id":     i + 1,
                    "title":  meta.get("title",  "Unknown"),
                    "source": meta.get("source", "unknown"),
                    "url":    meta.get("url",    "")
                })

            # Store to LTM
            self.ltm.add_memory(
                content=f"Q: {query}\nA: {answer[:500]}...",
                mem_type="qa",
                session_id=state["session_id"]
            )

            logger.info(f"Answer generated: {len(answer)} chars, {len(sources)} sources")
            return {"answer": answer, "sources": sources, "status": "completed"}

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return {
                "answer":  f"Error generating answer: {str(e)}",
                "sources": [],
                "status":  "error",
                "errors":  [str(e)]
            }


generator_node_instance = GeneratorNode()
