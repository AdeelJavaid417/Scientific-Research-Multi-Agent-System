# Architecture

This repository contains multiple execution paths. The live API entrypoints call `UnifiedAgent` directly, while `FinalUnifiedGraph` is a wrapper/router that is currently not wired into the API.

## System Overview

```mermaid
flowchart TD
    U[User / Streamlit UI] --> F[FastAPI backend]
    F --> C[POST /chat/stream]
    F --> RQ[POST /research/stream]
    C --> N[UnifiedAgent.run]
    RQ --> S[UnifiedAgent.run_research_streaming]
    N --> M1[Normal mode answer]
    S --> M2[Research mode report]
    W[FinalUnifiedGraph wrapper] -. not wired into API .-> N
    W -. not wired into API .-> S
    W -. not wired into API .-> SR[SimpleRAG.run]
    W -. not wired into API .-> RP[ResearchPipeline.run_streaming]
    W -. not wired into API .-> CR[ResearchGraph.run]
```

## Live Normal Flow

```mermaid
flowchart TD
    A[Query] --> B[validate_query]
    B -->|invalid| X[Return invalid answer]
    B -->|personal| P[answer_personal from Mem0]
    B -->|pdf_question + approved web| W[search_web_general]
    B -->|pdf_question + web not approved| H{Indexed PDFs?}
    H -->|no| N[HITL: no PDFs indexed]
    H -->|yes| R[refine_query -> search_pdfs]
    R --> D{Enough context?}
    D -->|yes| G[generate_answer]
    D -->|no| H2[Return HITL web fallback]
    W --> G
    G --> O[Persist answer + LTM]
```

### Normal Mode Conditions

- `validate_query` classifies the input as `valid=false`, `personal`, or `pdf_question`.
- Invalid input stops the flow immediately.
- Personal queries bypass retrieval and answer from LTM.
- When `web_search_approved=true`, the agent skips PDF retrieval and answers from web results.
- PDF answering only continues if indexed docs exist.
- If refined PDF search fails, it retries the original query, then relaxes to a lower similarity cutoff.
- If the answer generator marks the context as insufficient, the flow returns a HITL web fallback.

## Live Research Flow

```mermaid
flowchart TD
    A[Research topic] --> R1[vector_search]
    R1 --> E[evaluate docs]
    E -->|CORRECT| A2[academic search]
    E -->|INCORRECT| A2
    E -->|AMBIGUOUS| A2
    A2 --> W{Need general web?}
    W -->|yes| G[general web search]
    W -->|no| R2[refine]
    G --> R2
    R2 --> M[generate research report]
    M --> O[Persist sources + LTM]
```

### Research Mode Conditions

- Vector search always runs first.
- Evaluation uses thresholds from settings: `upper_threshold=0.6`, `lower_threshold=0.25`.
- `CORRECT` means at least one doc meets the upper threshold.
- `INCORRECT` means all docs are below the lower threshold.
- `AMBIGUOUS` means mixed scores.
- Academic search always runs in the unified research stream.
- General web search is added when verdict is `INCORRECT` or `AMBIGUOUS`, or when no academic docs were found.
- Refinement uses the selected source docs and falls back to raw content if the refined context is empty.

## Graph Node Responsibilities

### Retrieval

`backend/graph/nodes/retrieval.py` retrieves top-k documents from Qdrant.

### Evaluation

`backend/graph/nodes/doc_evaluator.py` scores each doc with an LLM judge and assigns `CORRECT`, `INCORRECT`, or `AMBIGUOUS`.

### Web Search

`backend/graph/nodes/web_search.py` rewrites the query, then searches Tavily and Semantic Scholar in parallel and deduplicates by title.

### Knowledge Refinement

`backend/graph/nodes/knowledge_refiner.py` decomposes documents into sentences and keeps only the sentences judged relevant.

### Generation

`backend/graph/nodes/generator.py` writes the final cited answer and stores a condensed memory entry in LTM.

## Alternate Graphs

### `ResearchGraph`

`retrieve -> evaluate -> route by verdict -> refine/web_search -> generate`

### `ResearchPipeline`

`vector_search -> evaluate -> optional web_search -> refine -> generate`

### `SimpleRAG`

`retrieve -> filter by score >= 0.25 -> generate`

### `FinalUnifiedGraph`

Routes between the above modes based on `mode` or `topic`, but it is not the API entrypoint today.

## Wrapper Graph Router

`FinalUnifiedGraph` is a thin router over four pipelines plus one CRAG path. Its route logic is explicit:

- If `mode` is one of `normal`, `research`, `simple_rag`, `research_pipeline`, or `crag`, that exact route is taken.
- If `mode` is not explicit and `topic` is present, it routes to `research`.
- Otherwise it routes to `normal`.

```mermaid
flowchart TD
    S[Start] --> R[route]
    R --> D{mode}
    D -->|normal| N[UnifiedAgent.run]
    D -->|research| RS[UnifiedAgent.run_research_streaming]
    D -->|simple_rag| SR[SimpleRAG.run]
    D -->|research_pipeline| RP[ResearchPipeline.run_streaming]
    D -->|crag| CG[ResearchGraph.run]
    D -->|auto + topic present| RS
    D -->|auto + no topic| N
    N --> E[END]
    RS --> E
    SR --> E
    RP --> E
    CG --> E
```

## Node Decision Map

```mermaid
flowchart TD
    Q[Inputs] --> V[DocEvaluator]
    V -->|score >= 0.6| C[CORRECT]
    V -->|all < 0.25| I[INCORRECT]
    V -->|mixed| A[AMBIGUOUS]

    C --> RC[Refine good_docs]
    I --> RI[Web search then refine web_docs]
    A --> RA[Refine good_docs + web_docs]

    RC --> G[Generator]
    RI --> G
    RA --> G
```

### Wrapper Mode Conditions

- `normal` requires a non-empty `query`.
- `research` requires `topic` or `query`.
- `simple_rag` requires a non-empty `query`.
- `research_pipeline` requires `topic` or `query`.
- `crag` requires `query` or `topic`.
- Any missing required input returns an error payload before the target pipeline starts.

## Graph Summary

```mermaid
flowchart LR
    subgraph Live API
        C1[/chat/stream/] --> U1[UnifiedAgent.run]
        R1[/research/stream/] --> U2[UnifiedAgent.run_research_streaming]
    end

    subgraph Alternate Paths
        F1[FinalUnifiedGraph] --> P1[normal]
        F1 --> P2[research]
        F1 --> P3[simple_rag]
        F1 --> P4[research_pipeline]
        F1 --> P5[crag]
    end

    subgraph CRAG Nodes
        N1[retrieve] --> N2[evaluate]
        N2 --> N3[web_search]
        N2 --> N4[refine]
        N3 --> N4
        N4 --> N5[generate]
    end
```