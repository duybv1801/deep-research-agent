"""Celery tasks. ``run_deep_research`` drives the agent loop and persists every
state transition so the API layer can poll job progress.
"""
from typing import Any, Dict

from celery.utils.log import get_task_logger

from app import repository as repo
from app.agent import orchestrator
from app.celery_app import celery_app

logger = get_task_logger(__name__)


@celery_app.task(name="app.tasks.run_deep_research", bind=True, max_retries=0)
def run_deep_research(self, job_id: str) -> Dict[str, Any]:
    job = repo.get_job(job_id)
    if job is None:
        logger.error("Job %s not found", job_id)
        return {"job_id": job_id, "status": "missing"}

    params = job.params or {}

    def on_progress(status: str, progress: Dict[str, Any]) -> None:
        repo.set_status(job_id, status, progress=progress)

    try:
        if params.get("mode") == "scientist":
            _run_scientist(job.question, params, job_id, on_progress)
        else:
            _run_rag(job.question, params, job_id, on_progress)
        return {"job_id": job_id, "status": "done"}
    except Exception as e:
        logger.exception("Deep research job %s failed", job_id)
        repo.set_status(
            job_id,
            "failed",
            progress={"message": "Failed"},
            error=str(e),
        )
        raise


def _run_rag(question, params, job_id, on_progress) -> None:
    """The original corpus-RAG report engine (mode='rag')."""
    report = orchestrator.run(
        question,
        max_iters=int(params.get("max_iters", 1)),
        top_k=params.get("top_k"),
        rerank_top_n=params.get("rerank_top_n"),
        on_progress=on_progress,
    )
    repo.save_report(
        job_id,
        markdown=report["markdown"],
        citations=report["citations"],
        sub_findings=report["sub_findings"],
    )
    repo.set_status(
        job_id, "done",
        progress={"step": 4, "total_steps": 4, "message": "Completed"},
    )


def _run_scientist(question, params, job_id, on_progress) -> None:
    """The AI-Scientist-v2 full pipeline engine (mode='scientist')."""
    # Imported lazily so the RAG path never pays for AI-Scientist imports.
    from app.agent import scientist_engine

    report = scientist_engine.run(question, params, on_progress=on_progress)
    repo.save_scientist_report(
        job_id,
        markdown=report["markdown"],
        artifact_dir=report.get("artifact_dir"),
        pdf_path=report.get("pdf_path"),
        tree_viz_path=report.get("tree_viz_path"),
        idea=report.get("idea"),
        review=report.get("review"),
        token_usage=report.get("token_usage"),
    )
    repo.set_status(
        job_id, "done",
        progress={"step": 6, "total_steps": 6, "message": "Completed"},
    )
