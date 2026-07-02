"""Prompt templates for every agent step.

Design rule (see plan §3): the target LLM is small (Llama-3-8B). Keep prompts
short, single-purpose, and force strict JSON where structured output is needed.
Each helper returns a ``messages`` list ready for the chat client.
"""
from typing import Any, Dict, List


# --- PLAN -------------------------------------------------------------------

PLAN_SYSTEM = (
    "You are a research planner. Break a research question into focused "
    "sub-questions that can each be answered by searching a corpus of academic "
    "papers. Reply with STRICT JSON only — no prose, no markdown fences."
)


def plan_messages(question: str) -> List[Dict[str, str]]:
    user = (
        f"Research question:\n{question}\n\n"
        "Produce 3 to 5 sub-questions covering distinct aspects of the question.\n"
        "Return JSON exactly in this shape:\n"
        '{"sub_questions": ["...", "..."], "rationale": "one short sentence"}'
    )
    return [
        {"role": "system", "content": PLAN_SYSTEM},
        {"role": "user", "content": user},
    ]


# --- SUMMARIZE A SINGLE SOURCE ---------------------------------------------

SUMMARIZE_SYSTEM = (
    "You summarize one academic paper with respect to a specific sub-question. "
    "Be factual and concise (2-4 sentences). Only use the provided abstract; do "
    "not invent findings."
)


def summarize_messages(sub_question: str, source: Dict[str, Any]) -> List[Dict[str, str]]:
    keywords = source.get("keywords") or []
    kw = ", ".join(keywords) if isinstance(keywords, list) else str(keywords)
    user = (
        f"Sub-question: {sub_question}\n\n"
        f"Paper title: {source.get('title', '')}\n"
        f"Abstract: {source.get('abstract', '')}\n"
        f"Keywords: {kw}\n\n"
        "In 2-4 sentences, explain what this paper contributes to the "
        "sub-question. If it is not relevant, say 'Not directly relevant.'"
    )
    return [
        {"role": "system", "content": SUMMARIZE_SYSTEM},
        {"role": "user", "content": user},
    ]


# --- REFLECT ----------------------------------------------------------------

REFLECT_SYSTEM = (
    "You audit research coverage. Given the original question and what has been "
    "found so far, decide whether the findings are sufficient. Reply with STRICT "
    "JSON only."
)


def reflect_messages(question: str, findings_digest: str) -> List[Dict[str, str]]:
    user = (
        f"Original question:\n{question}\n\n"
        f"Findings so far:\n{findings_digest}\n\n"
        "Are there important gaps? Return JSON exactly in this shape:\n"
        '{"complete": true/false, "missing_sub_questions": ["...", "..."]}\n'
        "If coverage is good, set complete=true and missing_sub_questions=[]."
    )
    return [
        {"role": "system", "content": REFLECT_SYSTEM},
        {"role": "user", "content": user},
    ]


# --- SYNTHESIZE -------------------------------------------------------------

SYNTHESIZE_SYSTEM = (
    "You are a research writer. Write a well-structured markdown report that "
    "answers the question using ONLY the numbered sources provided. Cite claims "
    "inline with bracketed numbers like [1], [2]. Do not invent sources or facts."
)


def synthesize_messages(question: str, sources_block: str) -> List[Dict[str, str]]:
    user = (
        f"Question:\n{question}\n\n"
        f"Numbered sources (use these citation numbers):\n{sources_block}\n\n"
        "Write a markdown report with:\n"
        "1. A short introduction.\n"
        "2. Thematic sections synthesizing the sources (cite inline with [n]).\n"
        "3. A short conclusion.\n"
        "Do NOT include a 'References' section — it will be appended automatically. "
        "Only cite numbers that appear in the sources above."
    )
    return [
        {"role": "system", "content": SYNTHESIZE_SYSTEM},
        {"role": "user", "content": user},
    ]
