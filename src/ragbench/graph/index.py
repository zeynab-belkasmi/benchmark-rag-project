"""GraphRAG index: paid build (with cost estimate and budget cap), persistence, local/global search.

Build steps: chunk every document exactly like P1 (512/50 text units), extract
entities/relations per chunk, build the NetworkX graph, detect communities,
summarise them, then embed entities and community summaries in two Qdrant
collections. The graph, the communities and the chunk texts are saved as JSON
in `data/graph/`, so a restart reloads them for free; LLM results are cached
separately (see extraction.py).
"""
import json
import threading
from collections import defaultdict
from pathlib import Path

import networkx as nx

from ragbench.config import get_settings
from ragbench.graph.builder import build_graph, community_description, detect_communities, node_text
from ragbench.graph.extraction import EXTRACTION_SYSTEM, SUMMARY_SYSTEM, Extractor
from ragbench.indexing.qdrant_store import QdrantStore
from ragbench.ingestion.chunking import Chunk, chunk_document, count_tokens
from ragbench.ingestion.parser import Document

GRAPH_DIR = Path("data/graph")

# Cost-estimate assumptions (refined after a real run, see data/graph/usage.json).
TOKENIZER_FACTOR = 1.35      # Claude counts ~1.2-1.4x more tokens than tiktoken cl100k (measured in week 1)
SCHEMA_OVERHEAD = 400        # tokens added by the JSON-schema structured output
EXTRACTION_OUTPUT = 700      # expected output tokens per chunk
COMMUNITIES_PER_CHUNK = 0.5  # expected summarised communities per chunk (before the graph exists)
SUMMARY_INPUT = 2500         # = builder.SUMMARY_INPUT_TOKENS (upper bound)
SUMMARY_OUTPUT = 400


class BudgetExceeded(RuntimeError):
    pass


def _eur(input_tokens: float, output_tokens: float) -> float:
    s = get_settings()
    usd = (input_tokens * s.extraction_price_in + output_tokens * s.extraction_price_out) / 1e6
    return usd * s.usd_to_eur


def make_chunks(documents: list[Document]) -> list[Chunk]:
    return [c for doc in documents for c in chunk_document(doc, size=512, overlap=50)]


def estimate_cost(chunks: list[Chunk], extractor: Extractor | None = None) -> dict:
    """Upper-bound estimate in EUR; chunks already in the extraction cache cost nothing."""
    todo = [c for c in chunks if not (extractor and extractor.is_cached("extract", c.text))]
    prompt = count_tokens(EXTRACTION_SYSTEM) + SCHEMA_OVERHEAD
    ext_in = sum(count_tokens(c.text) + prompt for c in todo) * TOKENIZER_FACTOR
    ext_out = len(todo) * EXTRACTION_OUTPUT
    n_comm = int(len(chunks) * COMMUNITIES_PER_CHUNK)
    sum_in = n_comm * (SUMMARY_INPUT + count_tokens(SUMMARY_SYSTEM) + SCHEMA_OVERHEAD) * TOKENIZER_FACTOR
    sum_out = n_comm * SUMMARY_OUTPUT
    s = get_settings()
    total = _eur(ext_in, ext_out) + _eur(sum_in, sum_out)
    return {
        "model": s.extraction_model,
        "chunks": len(chunks),
        "chunks_to_extract": len(todo),
        "extraction_eur": round(_eur(ext_in, ext_out), 3),
        "summaries_eur_upper_bound": round(_eur(sum_in, sum_out), 3),
        "total_eur": round(total, 3),
        "budget_eur": s.max_budget_eur,
        "within_budget": total <= s.max_budget_eur,
    }


class GraphIndex:
    """Graph + communities + chunk texts, shared by the local and global pipelines."""

    TOP_ENTITIES = 10     # seed entities matched by embedding
    NEIGHBOUR_WEIGHT = 0.5  # share of a seed's similarity credited to chunks of its edges
    TOP_CHUNKS = 8        # candidate passages for local search (the budget keeps ~4)
    TOP_COMMUNITIES = 10  # candidate summaries for global search (the budget keeps ~6-8)

    def __init__(self):
        self.graph: nx.Graph | None = None
        self.communities: list[dict] = []
        self.chunks: dict[str, dict] = {}
        self.entity_store = QdrantStore("graph_entities")
        self.community_store = QdrantStore("graph_communities")
        self._lock = threading.Lock()

    # ---------- build ----------
    def build(self, documents: list[Document], status=lambda msg: None) -> dict:
        s = get_settings()
        extractor = Extractor()
        chunks = make_chunks(documents)
        estimate = estimate_cost(chunks, extractor)
        if not estimate["within_budget"]:
            raise BudgetExceeded(f"Estimated {estimate['total_eur']} EUR > MAX_BUDGET_EUR={s.max_budget_eur}")

        status(f"extracting entities from {len(chunks)} chunks ({estimate['chunks_to_extract']} not cached)")
        results = extractor.extract([c.text for c in chunks])
        extractions = {c.chunk_id: r for c, r in zip(chunks, results) if r is not None}
        if len(extractions) < 0.95 * len(chunks):
            # e.g. a TLS/connection problem: do not build a partial graph. Successes stay cached.
            raise RuntimeError(f"{len(chunks) - len(extractions)} extraction calls failed; "
                               f"first errors: {extractor.usage.errors[:3]}")

        status("building graph and communities")
        g = build_graph(extractions)
        members = detect_communities(g)
        descriptions = [community_description(g, m) for m in members]
        todo = [d for d in descriptions if not extractor.is_cached("summary", d)]
        prompt = count_tokens(SUMMARY_SYSTEM) + SCHEMA_OVERHEAD
        summary_eur = _eur(sum(count_tokens(d) + prompt for d in todo) * TOKENIZER_FACTOR,
                           len(todo) * SUMMARY_OUTPUT)
        spent = extractor.usage.cost_usd() * s.usd_to_eur
        if spent + summary_eur > s.max_budget_eur:
            raise BudgetExceeded(f"Spent {spent:.2f} EUR + summaries {summary_eur:.2f} EUR > cap; "
                                 "extractions are cached, raise MAX_BUDGET_EUR and re-run")

        status(f"summarising {len(members)} communities ({len(todo)} not cached)")
        summaries = extractor.summarize(descriptions)
        communities = []
        for i, (m, summ) in enumerate(zip(members, summaries)):
            if summ is None:
                continue
            docs = sorted({cid.rsplit(":", 1)[0] for k in m for cid in g.nodes[k]["chunks"]})
            communities.append({"id": i, "title": summ["title"], "summary": summ["summary"],
                                "size": len(m), "members": m, "docs": docs})
        chunk_map = {c.chunk_id: {"text": c.text, **c.metadata} for c in chunks}

        status("embedding entities and community summaries")
        self._save(g, communities, chunk_map)
        keys = list(g.nodes)
        self.entity_store.reset()
        for i in range(0, len(keys), 256):  # batches: Qdrant caps request size at 32 MB
            batch = keys[i:i + 256]
            self.entity_store.add(batch, [node_text(g, k) for k in batch], [{"node": k} for k in batch])
        self.community_store.reset()
        if communities:
            self.community_store.add(
                [f"community:{c['id']}" for c in communities],
                [f"{c['title']}\n{c['summary']}" for c in communities],
                [{"community": c["id"], "title": c["title"], "size": c["size"], "docs": c["docs"]}
                 for c in communities],
            )
        with self._lock:
            self.graph, self.communities, self.chunks = g, communities, chunk_map

        u = extractor.usage
        report = {
            "estimate": estimate,
            "calls": u.calls, "cached": u.cached, "failed": u.failed,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cost_eur": round(u.cost_usd() * s.usd_to_eur, 3),
            "nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "communities": len(communities), "errors": u.errors[:20],
        }
        (GRAPH_DIR / "usage.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return report

    # ---------- persistence ----------
    def _save(self, g: nx.Graph, communities: list[dict], chunks: dict) -> None:
        GRAPH_DIR.mkdir(parents=True, exist_ok=True)
        data = {
            "nodes": [{"id": k, **d} for k, d in g.nodes(data=True)],
            "edges": [{"source": a, "target": b, **d} for a, b, d in g.edges(data=True)],
        }
        (GRAPH_DIR / "graph.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        (GRAPH_DIR / "communities.json").write_text(json.dumps(communities, ensure_ascii=False), encoding="utf-8")
        (GRAPH_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

    def ensure_loaded(self) -> None:
        with self._lock:
            if self.graph is not None:
                return
            path = GRAPH_DIR / "graph.json"
            if not path.exists():
                raise RuntimeError("Graph not built yet: run POST /index/graph first")
            data = json.loads(path.read_text(encoding="utf-8"))
            g = nx.Graph()
            for n in data["nodes"]:
                g.add_node(n.pop("id"), **n)
            for e in data["edges"]:
                g.add_edge(e.pop("source"), e.pop("target"), **e)
            self.communities = json.loads((GRAPH_DIR / "communities.json").read_text(encoding="utf-8"))
            self.chunks = json.loads((GRAPH_DIR / "chunks.json").read_text(encoding="utf-8"))
            self.graph = g

    # ---------- search ----------
    def local_search(self, query: str) -> list[tuple[str, float, list[str]]]:
        """(chunk_id, score, entity names) of the passages around the query entities.

        A chunk scores the similarity of each seed entity it mentions, plus a share
        of it for each relation of that seed it states: chunks tying several
        relevant entities together come first.
        """
        self.ensure_loaded()
        g = self.graph
        seeds = [(p["node"], sim) for p, sim in self.entity_store.search(query, self.TOP_ENTITIES)
                 if p["node"] in g]
        scores: dict[str, float] = defaultdict(float)
        entities: dict[str, set[str]] = defaultdict(set)
        for key, sim in seeds:
            for cid in g.nodes[key]["chunks"]:
                scores[cid] += sim
                entities[cid].add(g.nodes[key]["name"])
            for _, nb, edge in g.edges(key, data=True):
                for cid in edge["chunks"]:
                    scores[cid] += sim * self.NEIGHBOUR_WEIGHT
                    entities[cid].update((g.nodes[key]["name"], g.nodes[nb]["name"]))
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[: self.TOP_CHUNKS]
        return [(cid, score, sorted(entities[cid])) for cid, score in ranked if cid in self.chunks]

    def global_search(self, query: str) -> list[tuple[dict, float]]:
        self.ensure_loaded()
        return self.community_store.search(query, self.TOP_COMMUNITIES)


_index: GraphIndex | None = None
_index_lock = threading.Lock()


def get_index() -> GraphIndex:
    global _index
    with _index_lock:
        if _index is None:
            _index = GraphIndex()
        return _index
