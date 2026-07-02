"""Synthesis step: turn collected sources into a cited markdown report.

Citation numbering is assigned deterministically here (not by the LLM) so the
appended References list always matches. The LLM is asked to weave [n] markers
into prose; if it fails, we fall back to a structured digest that still carries
every citation.
"""
from typing import Any, Dict, List, Tuple

from app.agent import prompts
from app.agent.llm import ChatClient


def write(
    llm: ChatClient, question: str, sub_findings: List[Dict[str, Any]]
) -> Dict[str, Any]:
    citations, sources_block = _build_citations(sub_findings)

    if not citations:
        return {
            "markdown": f"# {question}\n\n_No relevant sources were found in the "
            f"corpus for this question._\n",
            "citations": [],
            "sub_findings": sub_findings,
        }

    body = None
    try:
        body = llm.chat(
            prompts.synthesize_messages(question, sources_block),
            temperature=0.3,
            max_tokens=1500,
        )
    except Exception as e:
        print(f"Synthesis LLM call failed, using fallback: {e}")

    if not body or not body.strip():
        body = _fallback_body(question, sub_findings)

    markdown = f"# {question}\n\n{body.strip()}\n\n{_references_section(citations)}"
    return {
        "markdown": markdown,
        "citations": citations,
        "sub_findings": sub_findings,
    }


def _build_citations(
    sub_findings: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], str]:
    """Assign a stable citation id per unique paper and build the prompt block."""
    citations: List[Dict[str, Any]] = []
    by_paper: Dict[str, int] = {}
    block_lines: List[str] = []

    for sf in sub_findings:
        for src in sf.get("sources", []):
            pid = str(src.get("paper_id", "")) or src.get("title", "")
            if pid in by_paper:
                continue
            cid = len(citations) + 1
            by_paper[pid] = cid
            snippet = src.get("summary") or (src.get("abstract", "")[:300])
            citations.append(
                {
                    "id": cid,
                    "title": src.get("title", ""),
                    "url": src.get("url"),
                    "paper_id": src.get("paper_id"),
                    "snippet": snippet,
                }
            )
            block_lines.append(
                f"[{cid}] {src.get('title', '')}\n"
                f"     {snippet}"
            )

    return citations, "\n".join(block_lines)


def _references_section(citations: List[Dict[str, Any]]) -> str:
    lines = ["## References", ""]
    for c in citations:
        title = c.get("title", "") or "(untitled)"
        url = c.get("url")
        suffix = f" — {url}" if url else ""
        lines.append(f"[{c['id']}] {title}{suffix}")
    return "\n".join(lines)


def _fallback_body(question: str, sub_findings: List[Dict[str, Any]]) -> str:
    """Structured digest used when the LLM cannot synthesize prose."""
    parts = [
        "_This report was assembled directly from retrieved sources "
        "(LLM synthesis unavailable)._",
        "",
    ]
    cid = 0
    for sf in sub_findings:
        parts.append(f"## {sf.get('sub_question', '')}")
        for src in sf.get("sources", []):
            cid += 1
            summary = src.get("summary") or src.get("abstract", "")[:300]
            parts.append(f"- **{src.get('title', '')}** [{cid}]: {summary}")
        parts.append("")
    return "\n".join(parts)
