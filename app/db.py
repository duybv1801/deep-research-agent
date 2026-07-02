"""SQLAlchemy engine, session factory, and ORM models.

The service owns its own tables (prefixed ``deep_research_*``) inside the shared
``research_paper`` Postgres database. We never touch Django-managed tables and
never run Django migrations; ``init_db()`` issues ``create_all`` which is
idempotent and only creates our own tables.
"""
import uuid
from datetime import datetime

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    String,
    Text,
    create_engine,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from app.config import settings

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,   # recycle dead connections (long-idle workers)
    future=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

Base = declarative_base()


def _uuid() -> uuid.UUID:
    return uuid.uuid4()


class ResearchJob(Base):
    __tablename__ = "deep_research_job"

    id = Column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    user_id = Column(String, nullable=True)
    question = Column(Text, nullable=False)
    # params: {depth, max_iters, top_k, rerank_top_n}
    params = Column(JSONB, nullable=False, default=dict)
    # pending|planning|searching|reflecting|synthesizing|done|failed
    status = Column(String, nullable=False, default="pending", index=True)
    # progress: {step, total_steps, message, sub_questions, iter}
    progress = Column(JSONB, nullable=False, default=dict)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(
        DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    report = relationship(
        "ResearchReport",
        back_populates="job",
        uselist=False,
        cascade="all, delete-orphan",
    )


class ResearchReport(Base):
    __tablename__ = "deep_research_report"

    id = Column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    job_id = Column(
        UUID(as_uuid=True),
        ForeignKey("deep_research_job.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    markdown = Column(Text, nullable=False)
    # citations: [{id, title, url, paper_id, snippet}]
    citations = Column(JSONB, nullable=False, default=list)
    # sub_findings: [{sub_question, sources, summary}]
    sub_findings = Column(JSONB, nullable=False, default=list)
    # token_usage: {prompt_tokens, completion_tokens} (Phase 3)
    token_usage = Column(JSONB, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    job = relationship("ResearchJob", back_populates="report")


def init_db() -> None:
    """Create our tables if they do not yet exist. Safe to call repeatedly."""
    Base.metadata.create_all(bind=engine)
