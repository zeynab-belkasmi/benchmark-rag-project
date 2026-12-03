"""Pipeline 4: Agentic RAG, a LangGraph state graph (spec section 4.4).

    route -> retrieve -> grade --sufficient--> generate -> faithfulness check
                 ^         |
                 |   rejected (1st time)
                 +-- reformulate
    route --direct--> generate (no context)

- Routes: `vector` (its own hybrid dense + BM25 RRF index over 512/50 chunks,
  collection `agentic`, no reranker), `graph` (P3's local search over the shared
  GraphRAG index: rebuilding a dedicated graph would cost the same LLM spend for
  the same result, so results flag "P4 graph route = P3 local retriever"), and
  `direct` (no context; Context Precision/Recall and Faithfulness are N/A).
- CRAG grading: one call judges which retrieved passages are relevant and whether
  they suffice. If the grader rejects the context twice (initial query, then one
  reformulation), the answer is produced from the best attempt with
  `low_confidence=True`.
- The final answer uses the shared system prompt and the 2,048-token budget, like
  P1-P3. The faithfulness check only flags the answer; it does not regenerate it.
- Control calls (route, grade, reformulate, check) use the generation model with
  structured output, no thinking and low effort. Their tokens are counted in the
  result totals and listed per call in `trace`.
"""
import threading
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ragbench.graph.index import get_index
from ragbench.indexing.hybrid_store import HybridStore
from ragbench.ingestion.chunking import chunk_document
from ragbench.ingestion.parser import Document
from ragbench.llm.base import LLMClient
from ragbench.pipelines.base import (
    SYSTEM_PROMPT,
    PipelineResult,
    RAGPipeline,
    RetrievedContext,
    apply_budget,
    build_user_prompt,
)

ROUTES = ["vector", "graph", "direct"]

ROUTER_SYSTEM = (
    "You route questions for a question-answering system over a corpus of research papers about "
    "LLM systems, retrieval-augmented generation (RAG), evaluation and agents. Pick one route:\n"
    "- vector: the answer is a specific fact, figure, setting, definition or quote stated in one "
    "or a few passages (most questions).\n"
    "- graph: the question asks how several methods, models, datasets or papers relate to, compare "
    "with or build on each other, or asks for a broad theme across the corpus.\n"
    "- direct: the question does not need the corpus at all (greetings, arithmetic, questions about "
    "the assistant itself). Never use direct for a question about a paper, method or result."
)
ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": ROUTES}, "reason": {"type": "string"}},
    "required": ["route", "reason"],
    "additionalProperties": False,
}

GRADER_SYSTEM = (
    "You grade retrieved passages for a question. List the numbers of the passages that contain "
    "information useful to answer it. Then say whether the useful passages together are sufficient "
    "to answer the question fully, including any figures it asks for. Be strict: a passage on the "
    "same topic that lacks the asked information is not useful."
)
GRADER_SCHEMA = {
    "type": "object",
    "properties": {
        "relevant": {"type": "array", "items": {"type": "integer"}},
        "sufficient": {"type": "boolean"},
        "missing": {"type": "string", "description": "what information is still missing, if any"},
    },
    "required": ["relevant", "sufficient", "missing"],
    "additionalProperties": False,
}

REFORMULATE_SYSTEM = (
    "You rewrite a search query for a hybrid keyword + semantic search over research papers. "
    "The previous query did not retrieve the information needed. Write one new query that targets "
    "the missing information: use the likely technical terms, method or paper names, and metric "
    "names, and drop words that do not help retrieval."
)
REFORMULATE_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}

FAITHFULNESS_SYSTEM = (
    "Check whether an answer is fully supported by the context passages. A statement that the "
    "context does not contain the answer counts as supported. List any claim that the context "
    "does not support."
)
FAITHFULNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["faithful", "unsupported_claims"],
    "additionalProperties": False,
}

# The `direct` route has no context, so the shared "answer only from the context" prompt
# would always abstain: it gets its own prompt (same concision and language rules).
DIRECT_SYSTEM_PROMPT = (
    "Answer the question directly. If you do not know, say so. Be concise. Write the answer in "
    "the same language as the question."
)


class AgentState(TypedDict, total=False):
    question: str
    route: str
    query: str
    attempts: list[dict]          # one per retrieval: query, contexts, relevant, sufficient
    contexts: list[RetrievedContext]
    low_confidence: bool
    answer: str
    faithful: bool | None
    unsupported_claims: list[str]


class AgenticRAG(RAGPipeline):
    name = "agentic"
    TOP_K = 6             # passages retrieved per attempt (before grading and budget)
    PREFETCH = 20         # dense and sparse candidates fused with RRF
    MAX_RETRIEVALS = 2    # initial query + one reformulation; a second rejection -> low confidence

    def __init__(self, llm: LLMClient):
        super().__init__(llm)
        self.store = HybridStore("agentic")
        self.graph = self._build_graph()
        # Per-run bookkeeping lives on the instance: serialise runs of this pipeline.
        self._lock = threading.Lock()

    # ---- indexing (free: local embeddings only) ----
    def index(self, documents: list[Document]) -> None:
        self.store.reset()
        for doc in documents:
            chunks = chunk_document(doc, size=512, overlap=50)
            self.store.add(
                [c.chunk_id for c in chunks],
                [c.text for c in chunks],
                [{**c.metadata, "text": c.text} for c in chunks],
            )

    # ---- retrieval tools ----
    def vector_search(self, query: str) -> list[RetrievedContext]:
        hits = self.store.search(query, limit=self.TOP_K, prefetch=self.PREFETCH)
        return [
            RetrievedContext(text=p["text"], score=s, metadata={k: v for k, v in p.items() if k != "text"})
            for p, s in hits
        ]

    def graph_search(self, query: str) -> list[RetrievedContext]:
        index = get_index()
        out = []
        for cid, score, entities in index.local_search(query):
            chunk = index.chunks[cid]
            meta = {k: v for k, v in chunk.items() if k != "text"}
            out.append(RetrievedContext(chunk["text"], score, "chunk", {**meta, "chunk_id": cid, "entities": entities}))
        return out

    def retrieve(self, query: str) -> list[RetrievedContext]:
        """Plain vector tool (used outside the agent loop, e.g. by generic callers)."""
        return self.vector_search(query)

    # ---- run ----
    def run(self, query: str) -> PipelineResult:
        with self._lock:
            return self._run(query)

    def _run(self, query: str) -> PipelineResult:
        self._calls: list[dict] = []
        self._retrieval_ms = 0.0
        self._gen: dict = {}
        self._t0 = time.perf_counter()
        state = self.graph.invoke({"question": query, "query": query, "attempts": []})
        total_ms = (time.perf_counter() - self._t0) * 1000

        route = state["route"]
        flags = {
            "route": route,
            "low_confidence": state.get("low_confidence", False),
            "faithful": state.get("faithful"),
            "unsupported_claims": state.get("unsupported_claims", []),
            "retrievals": len(state["attempts"]),
            "llm_calls": len(self._calls),
        }
        if route == "graph":
            flags["shared_retriever"] = "P3 local search (graph_local)"
        return PipelineResult(
            pipeline=self.name,
            answer=state["answer"],
            contexts=state.get("contexts", []),
            retrieval_ms=self._retrieval_ms,
            generation_ms=self._gen.get("ms", 0.0),
            total_ms=total_ms,
            ttft_ms=self._gen.get("ttft_ms"),
            input_tokens=sum(c["input_tokens"] for c in self._calls),
            output_tokens=sum(c["output_tokens"] for c in self._calls),
            trace=self._calls + [{"step": "attempt", "query": a["query"], "relevant": a["relevant"],
                                  "sufficient": a["sufficient"], "missing": a["missing"],
                                  "sources": [c.metadata.get("source", "") for c in a["contexts"]]}
                                 for a in state["attempts"]],
            flags=flags,
        )

    def _control(self, step: str, system: str, user: str, schema: dict) -> dict:
        t = time.perf_counter()
        data, usage = self.llm.generate_json(system, user, schema)
        self._calls.append({"step": step, "ms": round((time.perf_counter() - t) * 1000),
                            "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                            "output": data})
        return data

    # ---- graph nodes ----
    def _route(self, state: AgentState) -> dict:
        data = self._control("route", ROUTER_SYSTEM, f"Question: {state['question']}", ROUTER_SCHEMA)
        route = data["route"] if data.get("route") in ROUTES else "vector"
        return {"route": route}

    def _retrieve(self, state: AgentState) -> dict:
        t = time.perf_counter()
        tool = self.graph_search if state["route"] == "graph" else self.vector_search
        contexts = tool(state["query"])
        self._retrieval_ms += (time.perf_counter() - t) * 1000
        attempt = {"query": state["query"], "contexts": contexts, "relevant": [], "sufficient": False, "missing": ""}
        return {"attempts": state["attempts"] + [attempt]}

    def _grade(self, state: AgentState) -> dict:
        attempt = state["attempts"][-1]
        passages = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(attempt["contexts"]))
        data = self._control("grade", GRADER_SYSTEM,
                             f"Question: {state['question']}\n\nPassages:\n{passages}", GRADER_SCHEMA)
        n = len(attempt["contexts"])
        relevant = sorted({i for i in data.get("relevant", []) if 1 <= i <= n})
        graded = {**attempt, "relevant": relevant,
                  "sufficient": bool(data.get("sufficient")) and bool(relevant),
                  "missing": data.get("missing", "")}
        return {"attempts": state["attempts"][:-1] + [graded]}

    def _after_grade(self, state: AgentState) -> str:
        if state["attempts"][-1]["sufficient"]:
            return "generate"
        return "reformulate" if len(state["attempts"]) < self.MAX_RETRIEVALS else "generate"

    def _reformulate(self, state: AgentState) -> dict:
        last = state["attempts"][-1]
        user = (f"Question: {state['question']}\nPrevious query: {last['query']}\n"
                f"Missing information: {last['missing'] or 'not found in the retrieved passages'}")
        data = self._control("reformulate", REFORMULATE_SYSTEM, user, REFORMULATE_SCHEMA)
        return {"query": data.get("query") or state["question"]}

    def _generate(self, state: AgentState) -> dict:
        if state["route"] == "direct":
            system, user, contexts, low = DIRECT_SYSTEM_PROMPT, state["question"], [], False
        else:
            system = SYSTEM_PROMPT
            final = state["attempts"][-1]
            low = not final["sufficient"]
            if low:
                # Best available context: the attempt with the most relevant passages;
                # if the grader found none at all, the first attempt's raw passages.
                best = max(state["attempts"], key=lambda a: len(a["relevant"]))
                final = best if best["relevant"] else state["attempts"][0]
            pool = ([final["contexts"][i - 1] for i in final["relevant"]] if final["relevant"]
                    else final["contexts"])
            contexts = apply_budget(pool, self.settings.context_token_budget)
            user = build_user_prompt(state["question"], contexts)
        t = time.perf_counter()
        res = self.llm.generate(system, user)
        self._gen = {
            "ms": (time.perf_counter() - t) * 1000,
            # TTFT from request receipt: routing, retrieval and grading calls count (spec 7.4).
            "ttft_ms": None if res.ttft_ms is None else (t - self._t0) * 1000 + res.ttft_ms,
        }
        self._calls.append({"step": "generate", "ms": round(self._gen["ms"]),
                            "input_tokens": res.usage.input_tokens, "output_tokens": res.usage.output_tokens})
        return {"answer": res.text, "contexts": contexts, "low_confidence": low}

    def _check(self, state: AgentState) -> dict:
        if state["route"] == "direct":
            return {"faithful": None, "unsupported_claims": []}  # N/A: no context
        block = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(state["contexts"]))
        data = self._control("faithfulness", FAITHFULNESS_SYSTEM,
                             f"Context:\n{block}\n\nAnswer: {state['answer']}", FAITHFULNESS_SCHEMA)
        return {"faithful": bool(data.get("faithful")), "unsupported_claims": data.get("unsupported_claims", [])}

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("route", self._route)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade", self._grade)
        g.add_node("reformulate", self._reformulate)
        g.add_node("generate", self._generate)
        g.add_node("check", self._check)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", lambda s: "generate" if s["route"] == "direct" else "retrieve",
                                {"generate": "generate", "retrieve": "retrieve"})
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self._after_grade,
                                {"generate": "generate", "reformulate": "reformulate"})
        g.add_edge("reformulate", "retrieve")
        g.add_edge("generate", "check")
        g.add_edge("check", END)
        return g.compile()
