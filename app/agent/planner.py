"""Planning and reflection steps (LLM-driven, with robust fallbacks)."""
from typing import Dict, List

from app.agent import prompts
from app.agent.llm import ChatClient


def make_plan(llm: ChatClient, question: str) -> Dict[str, object]:
    """Return {'sub_questions': [...], 'rationale': str}.

    Falls back to the bare question as a single sub-question if the LLM is down
    or returns unparseable / empty output.
    """
    data = llm.chat_json(prompts.plan_messages(question), max_tokens=512)
    sub_questions: List[str] = []
    rationale = ""
    if isinstance(data, dict):
        raw = data.get("sub_questions")
        if isinstance(raw, list):
            sub_questions = [str(s).strip() for s in raw if str(s).strip()]
        rationale = str(data.get("rationale", ""))

    # Clamp to 3..6; always guarantee at least the original question.
    sub_questions = sub_questions[:6]
    if not sub_questions:
        sub_questions = [question]
    return {"sub_questions": sub_questions, "rationale": rationale}


def reflect(
    llm: ChatClient, question: str, sub_findings: List[Dict[str, object]]
) -> Dict[str, object]:
    """Return {'complete': bool, 'missing_sub_questions': [...]}.

    On any failure, default to complete=True so the loop terminates rather than
    spinning — better a shorter report than a hung job.
    """
    digest = _digest(sub_findings)
    data = llm.chat_json(prompts.reflect_messages(question, digest), max_tokens=512)
    if not isinstance(data, dict):
        return {"complete": True, "missing_sub_questions": []}

    missing = data.get("missing_sub_questions") or []
    if not isinstance(missing, list):
        missing = []
    missing = [str(s).strip() for s in missing if str(s).strip()][:4]
    complete = bool(data.get("complete", True)) or not missing
    return {"complete": complete, "missing_sub_questions": missing}


def _digest(sub_findings: List[Dict[str, object]]) -> str:
    lines = []
    for sf in sub_findings:
        lines.append(f"- {sf.get('sub_question', '')}")
        for src in sf.get("sources", []):  # type: ignore[union-attr]
            title = src.get("title", "") if isinstance(src, dict) else ""
            lines.append(f"    * {title}")
    return "\n".join(lines) if lines else "(nothing found yet)"
