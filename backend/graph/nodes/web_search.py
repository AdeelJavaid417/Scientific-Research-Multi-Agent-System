"""
Web Search Node - Tavily + Semantic Scholar
Triggered when verdict is INCORRECT or AMBIGUOUS
LangSmith: traced as "node:web_search" with source counts in metadata
"""
from typing import Dict, List
import aiohttp
import asyncio
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from tavily import TavilyClient
from loguru import logger
from langsmith import traceable

from backend.graph.state import GraphState
from backend.config.settings import get_settings


class WebSearchNode:
    def __init__(self):
        self.settings = get_settings()
        self.tavily   = TavilyClient(api_key=self.settings.tavily_api_key)
        self.llm      = ChatGroq(
            api_key=self.settings.groq_api_key,
            model="openai/gpt-oss-120b"
        )

        self.rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "Rewrite the question into an effective web search query.\n"
                "Rules:\n"
                "- 6-12 words\n"
                "- Include key technical terms\n"
                '- Add "recent" or "2024" if temporal\n'
                "- No question marks"
            )),
            ("human", "Question: {question}\n\nSearch query:")
        ])
        self.rewrite_chain = self.rewrite_prompt | self.llm

    @traceable(name="node:web_search:query_rewrite", run_type="llm",
               metadata={"step": "query_rewrite"})
    async def rewrite_query(self, query: str) -> str:
        """Rewrite for better web search — traced as sub-span"""
        try:
            result    = await self.rewrite_chain.ainvoke({"question": query})
            rewritten = result.content.strip()
            logger.info(f"Rewritten query: {rewritten}")
            return rewritten
        except Exception as e:
            logger.error(f"Query rewrite failed: {e}")
            return query

    @traceable(name="node:web_search:tavily", run_type="tool",
               metadata={"source": "tavily"})
    async def search_tavily(self, query: str) -> List[Document]:
        """Search Tavily — traced as sub-span"""
        try:
            results = self.tavily.search(
                query=query,
                max_results=5,
                search_depth="advanced"
            )
            docs = []
            for r in results.get("results", []):
                content = f"Title: {r.get('title', '')}\n{r.get('content', '')}"
                docs.append(Document(
                    page_content=content,
                    metadata={
                        "source": "tavily",
                        "url":    r.get("url"),
                        "title":  r.get("title")
                    }
                ))
            logger.info(f"Tavily: {len(docs)} results")
            return docs
        except Exception as e:
            logger.error(f"Tavily search failed: {e}")
            return []

    @traceable(name="node:web_search:semantic_scholar", run_type="tool",
               metadata={"source": "semantic_scholar"})
    async def search_semantic_scholar(self, query: str) -> List[Document]:
        """Search Semantic Scholar API — traced as sub-span"""
        if not self.settings.semantic_scholar_api_key:
            return []

        url     = "https://api.semanticscholar.org/graph/v1/paper/search"
        headers = {"x-api-key": self.settings.semantic_scholar_api_key}
        params  = {
            "query":  query,
            "fields": "title,abstract,year,authors,openAccessPdf",
            "limit":  5
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, params=params) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        docs = []
                        for paper in data.get("data", []):
                            content = (
                                f"Title: {paper.get('title')}\n"
                                f"Abstract: {paper.get('abstract', 'No abstract')}"
                            )
                            docs.append(Document(
                                page_content=content,
                                metadata={
                                    "source":  "semantic_scholar",
                                    "title":   paper.get("title"),
                                    "year":    paper.get("year"),
                                    "authors": [a.get("name") for a in paper.get("authors", [])]
                                }
                            ))
                        logger.info(f"Semantic Scholar: {len(docs)} results")
                        return docs
        except Exception as e:
            logger.error(f"Semantic Scholar search failed: {e}")
        return []

    @traceable(name="node:web_search", run_type="tool",
               metadata={"node": "web_search", "description": "Tavily + Semantic Scholar parallel search"})
    async def run(self, state: GraphState) -> Dict:
        """Web search for additional information — traced as 'node:web_search'"""
        original_query = state["query"]
        logger.info("Starting web search...")

        web_query = await self.rewrite_query(original_query)

        tavily_docs, s2_docs = await asyncio.gather(
            self.search_tavily(web_query),
            self.search_semantic_scholar(web_query)
        )

        # Deduplicate by title
        seen_titles = set()
        unique_docs = []
        for doc in tavily_docs + s2_docs:
            title = doc.metadata.get("title", "")
            if title and title not in seen_titles:
                seen_titles.add(title)
                unique_docs.append(doc)

        logger.info(f"Web search complete: {len(unique_docs)} unique results")
        return {
            "web_docs":  unique_docs,
            "web_query": web_query,
            "status":    "web_searched"
        }


web_search_node_instance = WebSearchNode()
