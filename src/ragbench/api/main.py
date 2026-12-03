"""FastAPI app: health, ingestion jobs, paid graph indexing, query on any pipeline.

Ingestion runs in a background job so that /health and /query stay responsive
while parsing and embedding (minutes on CPU). Note: indexing replaces the whole
collection, so ingest the full corpus in a single job.

/ingest jobs only index the free (local-model) pipelines. The GraphRAG index calls
the extraction LLM, so it has its own endpoint: POST /index/graph returns a cost
estimate, and POST /index/graph?confirm=true starts the build (refused above
MAX_BUDGET_EUR).
"""
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from ragbench.ingestion.parser import parse_file
from ragbench.llm.anthropic_client import AnthropicClient
from ragbench.pipelines.advanced import AdvancedRAG
from ragbench.pipelines.agentic import AgenticRAG
from ragbench.graph.index import estimate_cost, get_index, make_chunks
from ragbench.graph.extraction import Extractor
from ragbench.pipelines.base import RAGPipeline
from ragbench.pipelines.graph import GraphRAGGlobal, GraphRAGLocal
from ragbench.pipelines.naive import NaiveRAG

UPLOAD_DIR = Path("data/uploads")
CORPUS_DIR = Path("corpus/raw")

app = FastAPI(title="RAG-BenchLab")
PIPELINES = {"naive": NaiveRAG, "advanced": AdvancedRAG,
             "graph_local": GraphRAGLocal, "graph_global": GraphRAGGlobal, "agentic": AgenticRAG}
INGEST_PIPELINES = ["naive", "advanced", "agentic"]  # free indexing; the graph is built by /index/graph
_pipelines: dict[str, RAGPipeline] = {}
_jobs: dict[str, dict] = {}
_job_lock = threading.Lock()


def _get(name: str) -> RAGPipeline:
    if name not in PIPELINES:
        raise HTTPException(404, f"Unknown pipeline '{name}' (available: {sorted(PIPELINES)})")
    if name not in _pipelines:
        _pipelines[name] = PIPELINES[name](AnthropicClient())
    return _pipelines[name]


class Query(BaseModel):
    question: str
    pipeline: str = "naive"


def _run_ingest(job_id: str, paths: list[Path], graph: bool = False,
                targets: list[str] | None = None) -> None:
    job = _jobs[job_id]
    try:
        docs = []
        for i, path in enumerate(paths, 1):
            job["status"] = f"parsing {i}/{len(paths)}: {path.name}"
            docs.append(parse_file(path))
        if graph:
            report = get_index().build(docs, status=lambda msg: job.update(status=f"graph: {msg}"))
            job["report"] = report
        else:
            for name in targets or INGEST_PIPELINES:
                job["status"] = f"indexing {name}"
                _get(name).index(docs)
        job.update(status="done", indexed_documents=len(docs))
    except Exception as exc:  # reported through GET /ingest/{job_id}
        job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        _job_lock.release()


def _start_job(paths: list[Path], background: BackgroundTasks, graph: bool = False,
               targets: list[str] | None = None) -> dict:
    if not paths:
        raise HTTPException(400, "No document to ingest")
    if not _job_lock.acquire(blocking=False):
        raise HTTPException(409, "An ingestion job is already running")
    job_id = uuid.uuid4().hex[:8]
    _jobs[job_id] = {"status": "queued", "documents": [p.name for p in paths]}
    background.add_task(_run_ingest, job_id, paths, graph, targets)
    return {"job_id": job_id, "documents": len(paths)}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(files: list[UploadFile], background: BackgroundTasks) -> dict:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in files:
        dest = UPLOAD_DIR / Path(f.filename).name
        dest.write_bytes(await f.read())
        paths.append(dest)
    return _start_job(paths, background)


def _corpus_paths() -> list[Path]:
    exts = {".pdf", ".md", ".markdown", ".txt"}
    return sorted(p for p in CORPUS_DIR.glob("*") if p.suffix.lower() in exts)


@app.post("/ingest/corpus")
def ingest_corpus(background: BackgroundTasks, pipelines: str | None = None) -> dict:
    """Ingest every PDF/Markdown file under corpus/raw/ (see scripts/download_corpus.py).

    `pipelines` (comma-separated, e.g. "agentic") limits indexing to those collections;
    by default every free pipeline is (re)indexed.
    """
    targets = [p.strip() for p in pipelines.split(",")] if pipelines else None
    unknown = set(targets or []) - set(INGEST_PIPELINES)
    if unknown:
        raise HTTPException(400, f"Not indexable by /ingest: {sorted(unknown)} (available: {INGEST_PIPELINES})")
    return _start_job(_corpus_paths(), background, targets=targets)


@app.post("/index/graph")
def index_graph(background: BackgroundTasks, confirm: bool = False) -> dict:
    """Cost estimate of the GraphRAG build on corpus/raw/; starts it only with confirm=true.

    Parsing reuses data/parsed/ (fast once /ingest/corpus has run).
    """
    paths = _corpus_paths()
    if not paths:
        raise HTTPException(400, "No document to index")
    estimate = estimate_cost(make_chunks([parse_file(p) for p in paths]), Extractor())
    if not confirm:
        return {"estimate": estimate, "started": False}
    if not estimate["within_budget"]:
        raise HTTPException(402, f"Estimate {estimate['total_eur']} EUR exceeds MAX_BUDGET_EUR")
    return {"estimate": estimate, "started": True, **_start_job(paths, background, graph=True)}


@app.get("/ingest/{job_id}")
def ingest_status(job_id: str) -> dict:
    if job_id not in _jobs:
        raise HTTPException(404, "Unknown job")
    return {"job_id": job_id, **_jobs[job_id]}


@app.post("/query")
def query(q: Query) -> dict:
    return asdict(_get(q.pipeline).run(q.question))
