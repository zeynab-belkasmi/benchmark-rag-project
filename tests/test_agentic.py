from ragbench.llm.base import LLMClient, LLMResult, LLMUsage
from ragbench.pipelines.agentic import DIRECT_SYSTEM_PROMPT, AgenticRAG
from ragbench.pipelines.base import SYSTEM_PROMPT, RetrievedContext


class ScriptedLLM(LLMClient):
    """Returns scripted JSON for control calls, keyed by the call's schema purpose."""

    def __init__(self, route="vector", grades=(), query="better query", faithful=True):
        self.route, self.grades, self.query, self.faithful = route, list(grades), query, faithful
        self.generated = []   # (system, user) of final-answer calls
        self.steps = []

    def generate(self, system, user):
        self.generated.append((system, user))
        return LLMResult("final answer", LLMUsage(100, 10), ttft_ms=7.0)

    def stream(self, system, user):
        yield "final answer"

    def generate_json(self, system, user, schema, max_tokens=1024):
        props = schema["properties"]
        if "route" in props:
            self.steps.append("route")
            data = {"route": self.route, "reason": "r"}
        elif "sufficient" in props:
            self.steps.append("grade")
            data = self.grades.pop(0)
        elif "query" in props:
            self.steps.append("reformulate")
            data = {"query": self.query}
        else:
            self.steps.append("faithfulness")
            data = {"faithful": self.faithful, "unsupported_claims": [] if self.faithful else ["x"]}
        return data, LLMUsage(20, 5)


def make_pipe(llm, vector=None, graph=None):
    """Agentic pipeline without Qdrant: retrieval tools replaced by fakes recording the queries."""
    pipe = AgenticRAG.__new__(AgenticRAG)
    super(AgenticRAG, pipe).__init__(llm)
    import threading
    pipe._lock = threading.Lock()
    pipe.queries = []

    def tool(results):
        def search(query):
            pipe.queries.append(query)
            return results(query) if callable(results) else results
        return search

    pipe.vector_search = tool(vector or [])
    pipe.graph_search = tool(graph or [])
    pipe.graph = pipe._build_graph()
    return pipe


def ctx(text, score=0.5, source="A01.pdf"):
    return RetrievedContext(text, score, metadata={"source": source})


def test_sufficient_context_is_answered_with_relevant_passages_only():
    """Vector route, grader keeps passage 2 and says it suffices: one retrieval, no reformulation.

    Only the relevant passage reaches the shared prompt; tokens of all 4 calls are summed.
    """
    llm = ScriptedLLM(route="vector", grades=[{"relevant": [2], "sufficient": True, "missing": ""}])
    pipe = make_pipe(llm, vector=[ctx("noise"), ctx("the answer is 42")])
    res = pipe.run("What is it?")

    assert llm.steps == ["route", "grade", "faithfulness"]
    system, user = llm.generated[0]
    assert system == SYSTEM_PROMPT
    assert "[1] the answer is 42" in user and "noise" not in user
    assert res.flags["route"] == "vector" and res.flags["low_confidence"] is False
    assert res.flags["faithful"] is True and res.flags["retrievals"] == 1
    assert (res.input_tokens, res.output_tokens) == (3 * 20 + 100, 3 * 5 + 10)
    assert res.ttft_ms > 7.0  # fake 7 ms first token + the time spent before the final call


def test_two_rejections_give_low_confidence_answer_from_best_attempt():
    """Grader rejects twice: one reformulation, then answer with the best attempt's passages."""
    llm = ScriptedLLM(grades=[
        {"relevant": [], "sufficient": False, "missing": "the figure"},
        {"relevant": [1], "sufficient": False, "missing": "still partial"},
    ])
    pipe = make_pipe(llm, vector=lambda q: [ctx(f"passage for {q}")])
    res = pipe.run("original question")

    assert llm.steps == ["route", "grade", "reformulate", "grade", "faithfulness"]
    assert pipe.queries == ["original question", "better query"]
    assert res.flags["low_confidence"] is True and res.flags["retrievals"] == 2
    assert [c.text for c in res.contexts] == ["passage for better query"]


def test_nothing_relevant_falls_back_to_first_attempt_raw_passages():
    llm = ScriptedLLM(grades=[{"relevant": [], "sufficient": False, "missing": ""}] * 2)
    pipe = make_pipe(llm, vector=lambda q: [ctx(f"p:{q}")])
    res = pipe.run("q")
    assert [c.text for c in res.contexts] == ["p:q"]
    assert res.flags["low_confidence"] is True


def test_sufficient_without_relevant_passage_is_not_trusted():
    """'sufficient' with an empty relevant list is treated as a rejection."""
    llm = ScriptedLLM(grades=[{"relevant": [], "sufficient": True, "missing": ""},
                              {"relevant": [1], "sufficient": True, "missing": ""}])
    pipe = make_pipe(llm, vector=[ctx("a")])
    res = pipe.run("q")
    assert "reformulate" in llm.steps and res.flags["low_confidence"] is False


def test_graph_route_uses_graph_tool_and_is_flagged():
    llm = ScriptedLLM(route="graph", grades=[{"relevant": [1], "sufficient": True, "missing": ""}])
    pipe = make_pipe(llm, vector=[ctx("vector")], graph=[ctx("graph chunk")])
    res = pipe.run("How do A and B relate?")
    assert [c.text for c in res.contexts] == ["graph chunk"]
    assert res.flags["shared_retriever"].startswith("P3")


def test_direct_route_skips_retrieval_and_faithfulness():
    """Direct route: no retrieval, own prompt, no context, faithfulness N/A (None)."""
    llm = ScriptedLLM(route="direct")
    pipe = make_pipe(llm, vector=[ctx("unused")])
    res = pipe.run("Hello, who are you?")

    assert llm.steps == ["route"]
    assert pipe.queries == []
    assert llm.generated == [(DIRECT_SYSTEM_PROMPT, "Hello, who are you?")]
    assert res.contexts == [] and res.flags["faithful"] is None
    assert res.retrieval_ms == 0.0
