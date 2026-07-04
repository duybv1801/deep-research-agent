"""Pydantic request/response models for the FastAPI layer."""
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=3, description="The research question")
    user_id: Optional[str] = None
    # Engine selector. "rag" = the original corpus RAG report (fast, cheap).
    # "scientist" = full AI-Scientist-v2 pipeline (ideation -> tree search ->
    # experiments -> writeup -> PDF -> review). Defaults to "rag" so existing
    # callers are unaffected.
    mode: Literal["rag", "scientist"] = "rag"

    # --- rag mode ---
    depth: Literal["standard", "deep"] = "standard"
    max_iters: Optional[int] = Field(
        None, ge=1, le=5, description="Override reflection iterations"
    )

    # --- scientist mode (all optional; fall back to server config) ---
    # Extra context woven into the ideation topic description.
    keywords: Optional[str] = None
    tldr: Optional[str] = None
    abstract: Optional[str] = None
    writeup_type: Optional[Literal["normal", "icbinb"]] = None
    skip_writeup: Optional[bool] = None
    skip_review: Optional[bool] = None
    # Per-role model overrides (e.g. "vllm/Qwen2.5-Coder-32B", "gpt-4o").
    model_writeup: Optional[str] = None
    model_citation: Optional[str] = None
    model_review: Optional[str] = None
    model_agg_plots: Optional[str] = None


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
    # --- scientist-mode artifacts (None in rag mode) ---
    pdf_url: Optional[str] = None
    tree_url: Optional[str] = None
    artifact_dir: Optional[str] = None
    review: Optional[Dict[str, Any]] = None
    idea: Optional[Dict[str, Any]] = None
    token_usage: Optional[Dict[str, Any]] = None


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
