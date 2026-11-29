"""LLM extraction for GraphRAG (Pipeline 3): entities/relations per chunk, community summaries.

Every call goes to the extraction model (`claude-haiku-5-5`) with a JSON-schema
structured output, and every result is cached on disk under `data/graph/cache/`,
keyed by a hash of the model and the input text. A restart, a crash or a
re-indexing therefore never pays twice for the same chunk or community.
"""
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from ragbench.config import get_settings

CACHE_DIR = Path("data/graph/cache")

ENTITY_TYPES = ["method", "model", "dataset", "metric", "task", "concept", "tool", "organization", "person"]

EXTRACTION_SYSTEM = (
    "You build a knowledge graph from research papers about LLM systems, RAG, evaluation and agents. "
    "From the passage, extract the important named entities (methods, models, datasets, metrics, tasks, "
    "concepts, tools, organizations, people) and the explicit relations between them. "
    "Use the canonical short name of each entity as written in the passage (e.g. 'RAGAS', 'HotpotQA', "
    "'GPT-4'), not a sentence. Each description is one factual sentence grounded in the passage, "
    "keeping any figures it states. Only relate entities that you also list. "
    "Skip citations, authors of cited works, section titles and generic words. "
    "An empty passage (references, layout debris) gets empty lists."
)

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {"type": "string", "enum": ENTITY_TYPES},
                    "description": {"type": "string"},
                },
                "required": ["name", "type", "description"],
                "additionalProperties": False,
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "description": {"type": "string"},
                    "strength": {"type": "integer", "description": "1 (weak) to 10 (strong)"},
                },
                "required": ["source", "target", "description", "strength"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["entities", "relations"],
    "additionalProperties": False,
}

SUMMARY_SYSTEM = (
    "You write the report of one community of a knowledge graph built from research papers. "
    "Given its entities and relations, give a short title and a summary of 150-250 words that "
    "states what the community is about, its key entities and how they relate, and the concrete "
    "findings and figures mentioned. Use only the information provided."
)

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["title", "summary"],
    "additionalProperties": False,
}


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: list[str] = field(default_factory=list)

    def cost_usd(self) -> float:
        s = get_settings()
        return (self.input_tokens * s.extraction_price_in + self.output_tokens * s.extraction_price_out) / 1e6


class Extractor:
    """Cached, concurrent structured-output calls to the extraction model."""

    def __init__(self, workers: int = 8):
        s = get_settings()
        self.model = s.extraction_model
        self.workers = workers
        self.usage = Usage()
        self._lock = threading.Lock()  # usage counters are updated from worker threads
        self._api_key = s.anthropic_api_key or None
        self._client = None  # created on the first paid call: estimates need no API key

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic(api_key=self._api_key, max_retries=5)
        return self._client

    def _cache_path(self, kind: str, text: str) -> Path:
        key = hashlib.sha256(f"{self.model}\n{kind}\n{text}".encode()).hexdigest()
        return CACHE_DIR / kind / f"{key}.json"

    def _call(self, kind: str, system: str, schema: dict, text: str, max_tokens: int) -> dict | None:
        path = self._cache_path(kind, text)
        if path.exists():
            with self._lock:
                self.usage.cached += 1
            return json.loads(path.read_text(encoding="utf-8"))
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": text}],
                # Plain extraction: no thinking (allowed on Haiku 5.5 at effort <= high), fewer billed tokens.
                thinking={"type": "disabled"},
                output_config={"format": {"type": "json_schema", "schema": schema}},
            )
            with self._lock:
                self.usage.calls += 1
                self.usage.input_tokens += resp.usage.input_tokens
                self.usage.output_tokens += resp.usage.output_tokens
            if resp.stop_reason != "end_turn":
                raise ValueError(f"stop_reason={resp.stop_reason}")
            data = json.loads(next(b.text for b in resp.content if b.type == "text"))
        except Exception as exc:  # one failed chunk must not stop a paid run; reported in usage
            with self._lock:
                self.usage.failed += 1
                self.usage.errors.append(f"{kind}: {type(exc).__name__}: {str(exc)[:200]}")
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data

    def is_cached(self, kind: str, text: str) -> bool:
        return self._cache_path(kind, text).exists()

    def extract(self, texts: list[str]) -> list[dict | None]:
        """Entities and relations for each chunk text (None when the call failed)."""
        fn = lambda t: self._call("extract", EXTRACTION_SYSTEM, EXTRACTION_SCHEMA, t, 4096)
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(fn, texts))

    def summarize(self, inputs: list[str]) -> list[dict | None]:
        """Title and summary for each community description."""
        fn = lambda t: self._call("summary", SUMMARY_SYSTEM, SUMMARY_SCHEMA, t, 1024)
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(fn, inputs))
