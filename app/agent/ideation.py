"""Ideation step for the scientist engine.

The microservice input is a single ``question`` string, but AI-Scientist-v2
expects a research *idea* JSON produced from a topic/workshop description. This
module bridges the two, and satisfies the "hybrid retrieval" requirement: before
asking the LLM to brainstorm, we ground it with the most relevant papers already
in our Qdrant corpus (RAG), so generated ideas build on — and are checked
against — what we already have. AI-Scientist's own Semantic Scholar novelty
check still runs on top of that.

Output: a list of idea dicts (also written to ``<idea_dir>/ideas.json``), shaped
exactly like AI-Scientist's ideation output so the rest of the pipeline consumes
it unchanged.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from app.agent import llm_router
from app.agent.retrievers import QdrantRetriever
from app.config import settings


def _build_topic_markdown(
    question: str,
    *,
    keywords: Optional[str],
    tldr: Optional[str],
    abstract: Optional[str],
    corpus_context: str,
) -> str:
    """Assemble the workshop-description markdown fed to ideation."""
    lines = [
        f"# Title\n\n{question}\n",
        f"## Keywords\n\n{keywords or question}\n",
        f"## TL;DR\n\n{tldr or question}\n",
    ]
    if abstract:
        lines.append(f"## Abstract\n\n{abstract}\n")
    else:
        lines.append(
            "## Abstract\n\n"
            f"We seek novel, feasible research directions addressing: {question}. "
            "Proposals should be publishable at top ML venues and runnable in an "
            "academic lab.\n"
        )
    if corpus_context:
        lines.append(
            "## Related work already in our corpus\n\n"
            "The following papers are the most relevant items retrieved from our "
            "internal paper database. Ground new ideas in this prior work and make "
            "sure proposals are novel relative to it:\n\n"
            f"{corpus_context}\n"
        )
    return "\n".join(lines)


def _corpus_context(question: str, retriever: Optional[QdrantRetriever]) -> str:
    """Retrieve grounding papers from Qdrant; degrade to empty on any failure."""
    if retriever is None:
        try:
            retriever = QdrantRetriever()
        except Exception as e:  # noqa: BLE001
            print(f"[ideation] Qdrant unavailable, skipping RAG grounding: {e}")
            return ""
    try:
        hits = retriever.search(
            question,
            top_k=settings.sci_rag_top_k,
            rerank_top_n=settings.sci_rag_top_k,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[ideation] corpus retrieval failed: {e}")
        return ""

    lines: List[str] = []
    for i, h in enumerate(hits, start=1):
        title = h.get("title", "") or "(untitled)"
        abstract = (h.get("abstract", "") or "")[:400]
        lines.append(f"{i}. **{title}** — {abstract}")
    return "\n".join(lines)


def generate_ideas(
    question: str,
    idea_dir: str,
    *,
    keywords: Optional[str] = None,
    tldr: Optional[str] = None,
    abstract: Optional[str] = None,
    retriever: Optional[QdrantRetriever] = None,
) -> List[Dict[str, Any]]:
    """Produce research idea(s) from the question + corpus grounding.

    Returns the list of ideas and writes ``<idea_dir>/ideas.json`` + the
    ``topic.md`` used, for reproducibility. Raises if ideation produced nothing.
    """
    llm_router.install()
    # Imported lazily so the module is importable without AI-Scientist present.
    from ai_scientist.llm import create_client  # type: ignore
    from ai_scientist.perform_ideation_temp_free import (  # type: ignore
        generate_temp_free_idea,
    )

    os.makedirs(idea_dir, exist_ok=True)

    corpus_context = _corpus_context(question, retriever)
    topic_md = _build_topic_markdown(
        question,
        keywords=keywords,
        tldr=tldr,
        abstract=abstract,
        corpus_context=corpus_context,
    )
    topic_path = os.path.join(idea_dir, "topic.md")
    with open(topic_path, "w", encoding="utf-8") as f:
        f.write(topic_md)

    client, client_model = create_client(settings.sci_model_ideation)

    ideas_path = os.path.join(idea_dir, "ideas.json")
    ideas = generate_temp_free_idea(
        idea_fname=ideas_path,
        client=client,
        model=client_model,
        workshop_description=topic_md,
        max_num_generations=settings.sci_max_num_generations,
        num_reflections=settings.sci_num_reflections,
        reload_ideas=False,
    )

    if not ideas:
        raise RuntimeError("Ideation produced no ideas")

    # generate_temp_free_idea already writes ideas_path, but guarantee it exists.
    if not os.path.exists(ideas_path):
        with open(ideas_path, "w", encoding="utf-8") as f:
            json.dump(ideas, f, indent=2)

    return ideas
