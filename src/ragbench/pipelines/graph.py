"""Pipeline 3: GraphRAG on NetworkX (local and global search).

Both modes share one GraphIndex (see ragbench.graph.index). Building it calls the
extraction LLM, so it is never triggered by the free /ingest jobs: it has its
own endpoint (POST /index/graph) with a cost estimate and the MAX_BUDGET_EUR cap.

- graph_local: the passages (P1-style 512-token chunks) attached to the entities
  closest to the query and to their relations; contexts of kind "chunk".
- graph_global: the community summaries closest to the query; contexts of kind
  "community_summary". Context Precision/Recall are N/A for this mode (spec 7.2).
  Simplification: summaries are ranked by embedding similarity and fed to the
  shared prompt within the 2,048-token budget, instead of Microsoft GraphRAG's
  map-reduce over all communities (one LLM call per community per question),
  which would break the same-prompt / same-budget rule and multiply the cost.
"""
from ragbench.graph.index import get_index
from ragbench.ingestion.parser import Document
from ragbench.llm.base import LLMClient
from ragbench.pipelines.base import RAGPipeline, RetrievedContext


class GraphRAGLocal(RAGPipeline):
    name = "graph_local"

    def __init__(self, llm: LLMClient):
        super().__init__(llm)
        self.index_ = get_index()

    def index(self, documents: list[Document]) -> dict:
        return self.index_.build(documents)

    def retrieve(self, query: str) -> list[RetrievedContext]:
        out = []
        for cid, score, entities in self.index_.local_search(query):
            chunk = self.index_.chunks[cid]
            meta = {k: v for k, v in chunk.items() if k != "text"}
            out.append(RetrievedContext(
                text=chunk["text"], score=score, kind="chunk",
                metadata={**meta, "chunk_id": cid, "entities": entities},
            ))
        return out


class GraphRAGGlobal(GraphRAGLocal):
    name = "graph_global"

    def retrieve(self, query: str) -> list[RetrievedContext]:
        return [
            RetrievedContext(
                text=p["text"], score=score, kind="community_summary",
                metadata={k: v for k, v in p.items() if k != "text"},
            )
            for p, score in self.index_.global_search(query)
        ]
