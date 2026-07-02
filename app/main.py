"""FastAPI app: enqueue research jobs, poll status, health check.

The heavy lifting runs in the Celery worker (app.tasks.run_deep_research). This
process only creates job rows and reads them back.
"""
import redis
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app import repository as repo
from app.agent.llm import ChatClient
from app.agent.retrievers import QdrantRetriever
from app.config import settings
from app.db import init_db
from app.schemas import (
    HealthResponse,
    JobCreatedResponse,
    JobStatusResponse,
    ReportPayload,
    ResearchRequest,
)
from app.tasks import run_deep_research

app = FastAPI(
    title="Deep Research Service",
    description="Agentic multi-step research over the shared paper corpus.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    # Create our own tables (idempotent). Never touches Django tables.
    try:
        init_db()
        print("Deep-research tables ensured.")
    except Exception as e:
        print(f"WARNING: could not initialize DB tables: {e}")


@app.post("/research", response_model=JobCreatedResponse, status_code=202)
def create_research(req: ResearchRequest) -> JobCreatedResponse:
    max_iters = req.max_iters or (
        settings.default_max_iters if req.depth == "deep" else 1
    )
    params = {
        "depth": req.depth,
        "max_iters": max_iters,
        "top_k": settings.default_top_k,
        "rerank_top_n": settings.default_rerank_top_n,
    }
    job_id = repo.create_job(req.question, req.user_id, params)
    run_deep_research.delay(job_id)
    return JobCreatedResponse(job_id=job_id, status="pending")


@app.get("/research/{job_id}", response_model=JobStatusResponse)
def get_research(job_id: str) -> JobStatusResponse:
    job = repo.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    report = None
    if job.status == "done" and job.report is not None:
        report = ReportPayload(
            markdown=job.report.markdown,
            citations=job.report.citations or [],
            sub_findings=job.report.sub_findings or [],
        )

    return JobStatusResponse(
        job_id=str(job.id),
        status=job.status,
        question=job.question,
        progress=job.progress or {},
        report=report,
        error=job.error,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    # LLM
    try:
        llm_ok = ChatClient().available
    except Exception:
        llm_ok = False

    # Qdrant
    try:
        qdrant_ok = QdrantRetriever().health()
    except Exception:
        qdrant_ok = False

    # Redis
    try:
        redis.Redis.from_url(settings.redis_url, socket_connect_timeout=3).ping()
        redis_ok = True
    except Exception:
        redis_ok = False

    return HealthResponse(
        status="healthy" if (qdrant_ok and redis_ok) else "degraded",
        llm="available" if llm_ok else "unavailable",
        qdrant="available" if qdrant_ok else "unavailable",
        redis="available" if redis_ok else "unavailable",
    )
