"""CRUD helpers that keep DB access out of the agent/orchestrator logic.

Every function opens its own short-lived session so it is safe to call from the
Celery worker (which may run many jobs over a long-lived process) and from the
FastAPI request handlers alike.
"""
from contextlib import contextmanager
from typing import Any, Dict, Optional
from uuid import UUID

from app.db import ResearchJob, ResearchReport, SessionLocal


@contextmanager
def session_scope():
    """Provide a transactional scope around a series of operations."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_job(question: str, user_id: Optional[str], params: Dict[str, Any]) -> str:
    with session_scope() as s:
        job = ResearchJob(
            question=question,
            user_id=user_id,
            params=params,
            status="pending",
            progress={"step": 0, "total_steps": 4, "message": "Queued"},
        )
        s.add(job)
        s.flush()
        return str(job.id)


def get_job(job_id: str) -> Optional[ResearchJob]:
    """Return the job (detached) or None. Eager-loads the report if present."""
    with session_scope() as s:
        job = s.get(ResearchJob, UUID(str(job_id)))
        if job is None:
            return None
        # Touch the relationship while the session is open so callers can read it.
        _ = job.report
        s.expunge_all()
        return job


def set_status(
    job_id: str,
    status: str,
    *,
    progress: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    with session_scope() as s:
        job = s.get(ResearchJob, UUID(str(job_id)))
        if job is None:
            return
        job.status = status
        if progress is not None:
            job.progress = progress
        if error is not None:
            job.error = error


def update_progress(job_id: str, progress: Dict[str, Any]) -> None:
    with session_scope() as s:
        job = s.get(ResearchJob, UUID(str(job_id)))
        if job is not None:
            job.progress = progress


def save_report(
    job_id: str,
    *,
    markdown: str,
    citations: list,
    sub_findings: list,
    token_usage: Optional[Dict[str, Any]] = None,
) -> None:
    with session_scope() as s:
        # One report per job: replace if a previous attempt left one behind.
        existing = (
            s.query(ResearchReport)
            .filter(ResearchReport.job_id == UUID(str(job_id)))
            .one_or_none()
        )
        if existing is not None:
            s.delete(existing)
            s.flush()
        report = ResearchReport(
            job_id=UUID(str(job_id)),
            markdown=markdown,
            citations=citations,
            sub_findings=sub_findings,
            token_usage=token_usage,
        )
        s.add(report)


def save_scientist_report(
    job_id: str,
    *,
    markdown: str,
    artifact_dir: Optional[str] = None,
    pdf_path: Optional[str] = None,
    tree_viz_path: Optional[str] = None,
    idea: Optional[Dict[str, Any]] = None,
    review: Optional[Dict[str, Any]] = None,
    citations: Optional[list] = None,
    token_usage: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist the output of the AI-Scientist-v2 pipeline (mode='scientist')."""
    with session_scope() as s:
        existing = (
            s.query(ResearchReport)
            .filter(ResearchReport.job_id == UUID(str(job_id)))
            .one_or_none()
        )
        if existing is not None:
            s.delete(existing)
            s.flush()
        report = ResearchReport(
            job_id=UUID(str(job_id)),
            markdown=markdown,
            citations=citations or [],
            sub_findings=[],
            token_usage=token_usage,
            artifact_dir=artifact_dir,
            pdf_path=pdf_path,
            tree_viz_path=tree_viz_path,
            idea=idea,
            review=review,
        )
        s.add(report)
