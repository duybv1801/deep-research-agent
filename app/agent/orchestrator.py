"""The deep-research agent loop: plan -> search -> read -> reflect -> synthesize.

Designed to run inside a Celery task but written so it can also run fully
synchronously (Phase 0 spike / unit tests) by passing a no-op ``on_progress``.

Every step reports progress through the injected callback; the orchestrator
never imports the DB layer directly, keeping it testable without Postgres.
"""
from typing import Any, Callable, Dict, List, Optional

from app.agent import planner, prompts, synthesizer
from app.agent.llm import ChatClient
from app.agent.retrievers import QdrantRetriever
from app.config import settings

# on_progress(status, progress_dict)
ProgressCb = Callable[[str, Dict[str, Any]], None]


def _noop(status: str, progress: Dict[str, Any]) -> None:
    pass


def run(
    question: str,
    *,
    max_iters: int = 1,
    top_k: Optional[int] = None,
    rerank_top_n: Optional[int] = None,
    on_progress: ProgressCb = _noop,
    llm: Optional[ChatClient] = None,
    retriever: Optional[QdrantRetriever] = None,
) -> Dict[str, Any]:
    """Execute the loop and return a report dict (markdown, citations, sub_findings)."""
    top_k = top_k or settings.default_top_k
    rerank_top_n = rerank_top_n or settings.default_rerank_top_n
    llm = llm or ChatClient()
    retriever = retriever or QdrantRetriever()

    total_steps = 4

    # 1. PLAN -----------------------------------------------------------------
    on_progress("planning", {"step": 1, "total_steps": total_steps, "message": "Planning sub-questions"})
    plan = planner.make_plan(llm, question)
    pending: List[str] = list(plan["sub_questions"])  # type: ignore[arg-type]

    sub_findings: List[Dict[str, Any]] = []
    seen_paper_ids: set = set()

    for it in range(max_iters):
        # 2. SEARCH + 3. READ -------------------------------------------------
        on_progress(
            "searching",
            {
                "step": 2,
                "total_steps": total_steps,
                "message": f"Searching corpus (iteration {it + 1})",
                "sub_questions": pending,
                "iter": it + 1,
            },
        )
        for sq in pending:
            try:
                hits = retriever.search(sq, top_k=top_k, rerank_top_n=rerank_top_n)
            except Exception as e:
                print(f"Retrieval failed for '{sq}': {e}")
                hits = []

            new_hits = [h for h in hits if h["paper_id"] not in seen_paper_ids]
            seen_paper_ids.update(h["paper_id"] for h in new_hits)

            for h in new_hits:
                h["summary"] = _summarize(llm, sq, h)

            sub_findings.append({"sub_question": sq, "sources": new_hits})

        # 4. REFLECT ----------------------------------------------------------
        if it == max_iters - 1:
            break
        on_progress(
            "reflecting",
            {"step": 3, "total_steps": total_steps, "message": "Checking coverage", "iter": it + 1},
        )
        gaps = planner.reflect(llm, question, sub_findings)
        if gaps["complete"]:
            break
        pending = list(gaps["missing_sub_questions"])  # type: ignore[arg-type]
        if not pending:
            break

    # 5. SYNTHESIZE -----------------------------------------------------------
    on_progress(
        "synthesizing",
        {"step": 4, "total_steps": total_steps, "message": "Writing report"},
    )
    report = synthesizer.write(llm, question, sub_findings)
    return report


def _summarize(llm: ChatClient, sub_question: str, source: Dict[str, Any]) -> str:
    """Summarize a single source; degrade to a truncated abstract on failure."""
    try:
        text = llm.chat(prompts.summarize_messages(sub_question, source), max_tokens=256)
        if text and text.strip():
            return text.strip()
    except Exception as e:
        print(f"Summarize failed for '{source.get('title', '')}': {e}")
    return (source.get("abstract", "") or "")[:300]
