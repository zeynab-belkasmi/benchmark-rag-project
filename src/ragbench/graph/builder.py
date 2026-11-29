"""Pure graph construction for GraphRAG: no LLM and no I/O here, so it is unit-testable.

- Entities from all chunks are merged on a normalised name (case, spaces and
  surrounding punctuation ignored). Each node keeps its descriptions and the ids
  of the chunks that mention it; each edge keeps its descriptions, the chunks
  that state it and a weight (sum of the extracted strengths).
- Communities: Louvain (NetworkX, fixed seed) on the weighted graph. NetworkX
  has no Leiden implementation; Louvain is the documented substitute.
"""
import re
from collections import Counter

import networkx as nx

from ragbench.ingestion.chunking import count_tokens

MIN_COMMUNITY_SIZE = 3      # smaller communities get no summary
SUMMARY_INPUT_TOKENS = 2500  # cap on the community description sent to the summariser
MAX_DESCRIPTIONS = 3         # descriptions kept per node/edge in a community description


def normalize(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip().strip(".,;:()[]\"'").strip()
    return name.lower()


def build_graph(extractions: dict[str, dict]) -> nx.Graph:
    """extractions: {chunk_id: {"entities": [...], "relations": [...]}}."""
    g = nx.Graph()
    for chunk_id, ext in extractions.items():
        local = {}  # names valid in this chunk -> node key
        for e in ext.get("entities", []):
            key = normalize(e["name"])
            if not key:
                continue
            local[key] = key
            if key not in g:
                g.add_node(key, names=Counter(), types=Counter(), descriptions=[], chunks=[])
            node = g.nodes[key]
            node["names"][e["name"].strip()] += 1
            node["types"][e["type"]] += 1
            if e["description"] and e["description"] not in node["descriptions"]:
                node["descriptions"].append(e["description"])
            if chunk_id not in node["chunks"]:
                node["chunks"].append(chunk_id)
        for r in ext.get("relations", []):
            a, b = normalize(r["source"]), normalize(r["target"])
            if a not in local or b not in local or a == b:
                continue  # relation to an entity the model did not list: dropped
            if not g.has_edge(a, b):
                g.add_edge(a, b, weight=0.0, descriptions=[], chunks=[])
            edge = g.edges[a, b]
            edge["weight"] += max(1, min(10, int(r.get("strength", 5))))
            if r["description"] and r["description"] not in edge["descriptions"]:
                edge["descriptions"].append(r["description"])
            if chunk_id not in edge["chunks"]:
                edge["chunks"].append(chunk_id)
    for _, data in g.nodes(data=True):
        data["name"] = data["names"].most_common(1)[0][0]
        data["type"] = data["types"].most_common(1)[0][0]
        data["names"], data["types"] = dict(data["names"]), dict(data["types"])
    return g


def detect_communities(g: nx.Graph, seed: int = 42) -> list[list[str]]:
    """Louvain communities of size >= MIN_COMMUNITY_SIZE, largest first."""
    if g.number_of_edges() == 0:
        return []
    comms = nx.community.louvain_communities(g, weight="weight", seed=seed)
    comms = [sorted(c) for c in comms if len(c) >= MIN_COMMUNITY_SIZE]
    return sorted(comms, key=lambda c: (-len(c), c[0]))


def node_text(g: nx.Graph, key: str) -> str:
    """Text embedded for entity search: name, type and descriptions."""
    d = g.nodes[key]
    return f"{d['name']} ({d['type']}): " + " ".join(d["descriptions"][:MAX_DESCRIPTIONS])


def community_description(g: nx.Graph, members: list[str]) -> str:
    """Entities then relations of a community, most connected first, capped in tokens.

    Deterministic (sorted) so that the summary cache key is stable across runs.
    """
    sub = g.subgraph(members)
    nodes = sorted(members, key=lambda k: (-sub.degree(k, weight="weight"), k))
    edges = sorted(sub.edges(data=True), key=lambda e: (-e[2]["weight"], e[0], e[1]))
    entity_lines = [f"- {node_text(g, k)}" for k in nodes]
    relation_lines = [
        f"- {g.nodes[a]['name']} -- {g.nodes[b]['name']}: " + " ".join(d["descriptions"][:MAX_DESCRIPTIONS])
        for a, b, d in edges
    ]
    # Entities get at most 60% of the cap so that large communities still show relations.
    entities = _take(entity_lines, int(SUMMARY_INPUT_TOKENS * 0.6))
    relations = _take(relation_lines, SUMMARY_INPUT_TOKENS - sum(map(count_tokens, entities)))
    return "\n".join(["Entities:", *entities, "Relations:", *relations])


def _take(lines: list[str], budget: int) -> list[str]:
    out, used = [], 0
    for line in lines:
        n = count_tokens(line)
        if used + n > budget:
            break
        out.append(line)
        used += n
    return out
