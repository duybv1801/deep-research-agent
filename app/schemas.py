"""Pydantic request/response models for the FastAPI layer."""
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=3, description="The research question")
    user_id: Optional[str] = None
    depth: Literal["standard", "deep"] = "standard"
    max_iters: Optional[int] = Field(
        None, ge=1, le=5, description="Override reflection iterations"
    )


class Citation(BaseModel):
    id: int
    title: str = ""
    url: Optional[str] = None
    paper_id: Optional[str] = None
    snippet: str = ""


class SubFinding(BaseModel):
    sub_question: str
    summary: str = ""
    sources: List[Dict[str, Any]] = Field(default_factory=list)


class ReportPayload(BaseModel):
    markdown: str
    citations: List[Citation] = Field(default_factory=list)
    sub_findings: List[SubFinding] = Field(default_factory=list)


class JobCreatedResponse(BaseModel):
    job_id: str
    status: str = "pending"


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    question: str
    progress: Dict[str, Any] = Field(default_factory=dict)
    report: Optional[ReportPayload] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    llm: str
    qdrant: str
    redis: str
