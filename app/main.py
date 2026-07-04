"""FastAPI app: enqueue research jobs, poll status, health check.

The heavy lifting runs in the Celery worker (app.tasks.run_deep_research). This
process only creates job rows and reads them back.
"""
import os

import redis
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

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
    if req.mode == "scientist":
        params = {
            "mode": "scientist",
            "keywords": req.keywords,
            "tldr": req.tldr,
            "abstract": req.abstract,
            "writeup_type": req.writeup_type,
            "skip_writeup": req.skip_writeup,
            "skip_review": req.skip_review,
            "model_writeup": req.model_writeup,
            "model_citation": req.model_citation,
            "model_review": req.model_review,
            "model_agg_plots": req.model_agg_plots,
        }
    else:
        max_iters = req.max_iters or (
            settings.default_max_iters if req.depth == "deep" else 1
        )
        params = {
            "mode": "rag",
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
        r = job.report
        has_pdf = bool(getattr(r, "pdf_path", None))
        has_tree = bool(getattr(r, "tree_viz_path", None))
        report = ReportPayload(
            markdown=r.markdown,
            citations=r.citations or [],
            sub_findings=r.sub_findings or [],
            pdf_url=f"/research/{job.id}/pdf" if has_pdf else None,
            tree_url=f"/research/{job.id}/tree" if has_tree else None,
            artifact_dir=getattr(r, "artifact_dir", None),
            review=getattr(r, "review", None),
            idea=getattr(r, "idea", None),
            token_usage=getattr(r, "token_usage", None),
        )

    return JobStatusResponse(
        job_id=str(job.id),
        status=job.status,
        question=job.question,
        progress=job.progress or {},
        report=report,
        error=job.error,
    )


def _artifact_path(job_id: str, attr: str) -> str:
    """Resolve a stored artifact path for a finished job, or raise 404."""
    job = repo.get_job(job_id)
    if job is None or job.report is None:
        raise HTTPException(status_code=404, detail="Job or report not found")
    path = getattr(job.report, attr, None)
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Artifact '{attr}' not available")
    return path


@app.get("/research/{job_id}/pdf")
def get_pdf(job_id: str):
    path = _artifact_path(job_id, "pdf_path")
    return FileResponse(path, media_type="application/pdf",
                        filename=os.path.basename(path))


@app.get("/research/{job_id}/tree")
def get_tree(job_id: str):
    path = _artifact_path(job_id, "tree_viz_path")
    return FileResponse(path, media_type="text/html")


@app.get("/research/{job_id}/artifacts")
def list_artifacts(job_id: str):
    job = repo.get_job(job_id)
    if job is None or job.report is None:
        raise HTTPException(status_code=404, detail="Job or report not found")
    art_dir = getattr(job.report, "artifact_dir", None)
    if not art_dir or not os.path.isdir(art_dir):
        raise HTTPException(status_code=404, detail="No artifact directory")
    files = []
    for root, _dirs, names in os.walk(art_dir):
        for n in names:
            full = os.path.join(root, n)
            files.append({
                "path": os.path.relpath(full, art_dir),
                "size": os.path.getsize(full),
            })
    return {"artifact_dir": art_dir, "files": files}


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
