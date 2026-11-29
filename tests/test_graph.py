import threading

import networkx as nx

from ragbench.graph import builder, index as graph_index
from ragbench.graph.builder import build_graph, community_description, detect_communities, normalize
from ragbench.graph.index import GraphIndex, estimate_cost
from ragbench.ingestion.chunking import Chunk
from ragbench.pipelines.graph import GraphRAGGlobal, GraphRAGLocal


def ent(name, typ="method", desc=""):
    return {"name": name, "type": typ, "description": desc or f"{name} is a thing."}


def rel(a, b, strength=5, desc=""):
    return {"source": a, "target": b, "description": desc or f"{a} relates to {b}.", "strength": strength}


def test_normalize_ignores_case_spaces_and_surrounding_punctuation():
    assert normalize("  RAGAS. ") == normalize("ragas") == "ragas"
    assert normalize("GPT-4  Turbo") == "gpt-4 turbo"


def test_entities_merge_across_chunks_and_keep_provenance():
    """Same entity in two chunks = one node with both chunk ids and both descriptions."""
    g = build_graph({
        "d:0": {"entities": [ent("RAGAS", "tool", "A framework."), ent("Faithfulness", "metric")],
                "relations": [rel("RAGAS", "Faithfulness", 8)]},
        "d:1": {"entities": [ent("ragas", "tool", "Uses an LLM judge."), ent("Faithfulness", "metric")],
                "relations": [rel("ragas", "faithfulness", 4)]},
    })
    node = g.nodes["ragas"]
    assert node["chunks"] == ["d:0", "d:1"]
    assert node["descriptions"] == ["A framework.", "Uses an LLM judge."]
    assert node["name"] == "RAGAS" and node["type"] == "tool"
    edge = g.edges["ragas", "faithfulness"]
    assert edge["weight"] == 12 and edge["chunks"] == ["d:0", "d:1"]


def test_relations_to_unlisted_entities_and_self_loops_are_dropped():
    g = build_graph({"d:0": {"entities": [ent("A"), ent("B")],
                             "relations": [rel("A", "Ghost"), rel("A", "a"), rel("A", "B")]}})
    assert set(g.nodes) == {"a", "b"}
    assert list(g.edges) == [("a", "b")]


def test_communities_are_deterministic_and_small_ones_skipped():
    """Two dense triangles joined by one weak edge, plus an isolated pair."""
    g = nx.Graph()
    for a, b in [("a", "b"), ("b", "c"), ("a", "c"), ("x", "y"), ("y", "z"), ("x", "z")]:
        g.add_edge(a, b, weight=10)
    g.add_edge("c", "x", weight=1)
    g.add_edge("p", "q", weight=10)
    comms = detect_communities(g)
    assert comms == detect_communities(g)  # fixed seed
    assert sorted(comms) == [["a", "b", "c"], ["x", "y", "z"]]  # the pair is too small


def test_community_description_is_capped_and_keeps_relations(monkeypatch):
    """Even a community too large for the cap shows some relations."""
    monkeypatch.setattr(builder, "SUMMARY_INPUT_TOKENS", 200)
    ents = [ent(f"Entity{i}", desc="word " * 30) for i in range(20)]
    rels = [rel(f"Entity{i}", f"Entity{i + 1}") for i in range(19)]
    g = build_graph({"d:0": {"entities": ents, "relations": rels}})
    text = community_description(g, list(g.nodes))
    assert text == community_description(g, list(reversed(list(g.nodes))))  # order-independent
    entities, relations = text.split("Relations:")
    assert entities.count("\n- ") < 20 and relations.count("- ") >= 1
    assert builder.count_tokens(text) <= 200 + 10  # + the two headers


def test_estimate_skips_cached_chunks_and_checks_budget(monkeypatch):
    chunks = [Chunk(f"d:{i}", "d", "some text " * 200, {}) for i in range(10)]

    class FakeExtractor:
        def is_cached(self, kind, text):
            return False

    class AllCached(FakeExtractor):
        def is_cached(self, kind, text):
            return True

    full = estimate_cost(chunks, FakeExtractor())
    cached = estimate_cost(chunks, AllCached())
    assert full["chunks_to_extract"] == 10 and cached["chunks_to_extract"] == 0
    assert cached["extraction_eur"] == 0 and full["extraction_eur"] > 0
    monkeypatch.setattr(graph_index.get_settings(), "max_budget_eur", 0.0)
    assert not estimate_cost(chunks, FakeExtractor())["within_budget"]


class FakeStore:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, top_k):
        return self.hits[:top_k]


def make_index():
    """A-B linked; chunk c1 mentions A, c2 states A-B, c3 mentions only unrelated C."""
    g = build_graph({
        "c1": {"entities": [ent("A")], "relations": []},
        "c2": {"entities": [ent("A"), ent("B")], "relations": [rel("A", "B")]},
        "c3": {"entities": [ent("C")], "relations": []},
    })
    idx = GraphIndex.__new__(GraphIndex)
    idx.graph = g
    idx.chunks = {c: {"text": f"text of {c}", "source": f"{c}.pdf"} for c in ("c1", "c2", "c3")}
    idx.communities = []
    idx._lock = threading.Lock()
    idx.entity_store = FakeStore([({"node": "a"}, 0.9), ({"node": "missing"}, 0.8), ({"node": "c"}, 0.2)])
    idx.community_store = FakeStore([({"text": "T\nsummary", "community": 0, "title": "T", "docs": ["d"]}, 0.7)])
    return idx


def test_local_search_ranks_chunks_tying_seed_entities_and_relations():
    """c2 mentions A (0.9) and states A-B (0.45): it beats c1 (0.9), then c3 (0.2)."""
    out = make_index().local_search("q")
    assert [c for c, _, _ in out] == ["c2", "c1", "c3"]
    assert abs(out[0][1] - 1.35) < 1e-9
    assert out[0][2] == ["A", "B"]


def test_pipelines_return_chunks_or_community_summaries():
    idx = make_index()
    local = GraphRAGLocal.__new__(GraphRAGLocal)
    local.index_ = idx
    ctx = local.retrieve("q")
    assert ctx[0].kind == "chunk" and ctx[0].text == "text of c2"
    assert ctx[0].metadata["source"] == "c2.pdf" and ctx[0].metadata["entities"] == ["A", "B"]

    glob = GraphRAGGlobal.__new__(GraphRAGGlobal)
    glob.index_ = idx
    ctx = glob.retrieve("q")
    assert ctx[0].kind == "community_summary" and ctx[0].text == "T\nsummary"
    assert ctx[0].metadata == {"community": 0, "title": "T", "docs": ["d"]}
