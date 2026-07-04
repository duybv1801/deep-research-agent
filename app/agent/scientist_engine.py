"""AI-Scientist-v2 pipeline behind the deep-research microservice.

Runs the full autonomous pipeline as the engine for ``mode="scientist"`` jobs,
reporting progress through the same ``on_progress`` callback the RAG orchestrator
uses, so the Celery task and polling API stay unchanged:

    ideation (RAG-grounded)      -> step 1
    experiments (BFTS tree search) -> step 2   [the long, GPU-bound phase]
    plot aggregation             -> step 3
    citation gathering           -> step 4
    writeup (LaTeX -> PDF)       -> step 5
    review (LLM + VLM)           -> step 6

Design mirrors ``AI-Scientist-v2/launch_scientist_bfts.py`` but as an importable
function. AI-Scientist source is never modified — only imported and driven, with
model routing supplied by :mod:`app.agent.llm_router` (vLLM / multi-provider).

Because AI-Scientist uses many repo-relative paths (config, LaTeX templates,
dataset refs), we ``chdir`` into ``AI_SCIENTIST_ROOT`` for the duration of a run.
"""
from __future__ import annotations

import copy
import os
import os.path as osp
import re
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional

from app.agent import ideation, llm_router
from app.config import settings

ProgressCb = Callable[[str, Dict[str, Any]], None]
TOTAL_STEPS = 6


def _noop(status: str, progress: Dict[str, Any]) -> None:  # pragma: no cover
    pass


@contextmanager
def _chdir(path: str):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _bfts_model(m: str) -> str:
    """Translate a config model string into what the tree-search config expects.

    ``vllm/<name>`` is rewritten to ``ollama/<name>`` because AI-Scientist's code
    paths recognise the ``ollama/`` prefix as a generic OpenAI-compatible chat
    endpoint, which our llm_router points at the vLLM server. Hosted provider
    names pass through unchanged.
    """
    if m.startswith("vllm/"):
        return "ollama/" + m[len("vllm/"):]
    return m


def _write_bfts_config(base_config_path: str, out_path: str) -> str:
    """Copy bfts_config.yaml applying our model + tree-search overrides."""
    import yaml  # AI-Scientist dependency

    with open(base_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg = copy.deepcopy(cfg)
    cfg.setdefault("report", {})["model"] = _bfts_model(settings.sci_model_agg_plots)

    agent = cfg.setdefault("agent", {})
    agent["num_workers"] = settings.bfts_num_workers
    agent["steps"] = settings.bfts_steps
    agent.setdefault("multi_seed_eval", {})["num_seeds"] = min(
        settings.bfts_num_workers, 3
    )
    agent.setdefault("code", {})["model"] = _bfts_model(settings.sci_model_code)
    agent.setdefault("feedback", {})["model"] = _bfts_model(settings.sci_model_feedback)
    agent.setdefault("vlm_feedback", {})["model"] = _bfts_model(
        settings.sci_model_vlm_feedback
    )
    search = agent.setdefault("search", {})
    search["num_drafts"] = settings.bfts_num_drafts
    search["max_debug_depth"] = settings.bfts_max_debug_depth

    cfg.setdefault("exec", {})["timeout"] = settings.bfts_exec_timeout

    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out_path


def _find_pdf(idea_dir: str) -> Optional[str]:
    """Pick the best PDF in idea_dir (prefer final > highest reflection)."""
    if not osp.isdir(idea_dir):
        return None
    pdfs = [f for f in os.listdir(idea_dir) if f.endswith(".pdf")]
    if not pdfs:
        return None
    reflection = [f for f in pdfs if "reflection" in f]
    pool = reflection or pdfs
    finals = [f for f in pool if "final" in f.lower()]
    if finals:
        return osp.join(idea_dir, finals[0])
    numbered = []
    for f in pool:
        m = re.search(r"reflection[_.]?(\d+)", f)
        if m:
            numbered.append((int(m.group(1)), f))
    if numbered:
        return osp.join(idea_dir, max(numbered, key=lambda x: x[0])[1])
    return osp.join(idea_dir, pool[0])


def _token_usage() -> Optional[Dict[str, Any]]:
    try:
        from ai_scientist.utils.token_tracker import token_tracker  # type: ignore

        return token_tracker.get_summary()
    except Exception:  # noqa: BLE001
        return None


def run(
    question: str,
    params: Dict[str, Any],
    *,
    on_progress: ProgressCb = _noop,
) -> Dict[str, Any]:
    """Execute the AI-Scientist-v2 pipeline; return an artifacts dict.

    Returned keys: markdown, artifact_dir, pdf_path, tree_viz_path, idea, review,
    token_usage. Missing artifacts are None (e.g. skip_writeup).
    """
    root = settings.ai_scientist_root
    if not osp.isdir(root):
        raise RuntimeError(
            f"AI_SCIENTIST_ROOT not found: {root}. Set AI_SCIENTIST_ROOT to the "
            "AI-Scientist-v2 checkout."
        )

    os.environ["AI_SCIENTIST_ROOT"] = root
    if settings.s2_api_key:
        os.environ.setdefault("S2_API_KEY", settings.s2_api_key)
    llm_router.install()

    writeup_type = params.get("writeup_type") or settings.sci_writeup_type
    skip_writeup = (
        params.get("skip_writeup")
        if params.get("skip_writeup") is not None
        else settings.sci_skip_writeup
    )
    skip_review = (
        params.get("skip_review")
        if params.get("skip_review") is not None
        else settings.sci_skip_review
    )
    model_writeup = params.get("model_writeup") or settings.sci_model_writeup
    model_writeup_small = settings.sci_model_writeup_small
    model_citation = params.get("model_citation") or settings.sci_model_citation
    model_review = params.get("model_review") or settings.sci_model_review
    model_agg_plots = params.get("model_agg_plots") or settings.sci_model_agg_plots

    os.makedirs(settings.experiments_dir, exist_ok=True)

    # ---- 1. IDEATION (RAG-grounded) -----------------------------------------
    on_progress("ideating", {"step": 1, "total_steps": TOTAL_STEPS,
                             "message": "Generating research idea from corpus"})
    # Use a temp dir for ideation, then move into the timestamped idea_dir.
    staging = osp.join(settings.experiments_dir, "_staging")
    ideas = ideation.generate_ideas(
        question,
        staging,
        keywords=params.get("keywords"),
        tldr=params.get("tldr"),
        abstract=params.get("abstract"),
    )
    idea = ideas[0]

    safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", str(idea.get("Name", "idea")))[:60]
    idea_dir = osp.join(settings.experiments_dir, f"{safe_name}")
    # Disambiguate if the directory already exists (no clock available here).
    suffix = 0
    base_idea_dir = idea_dir
    while osp.exists(idea_dir):
        suffix += 1
        idea_dir = f"{base_idea_dir}_{suffix}"
    os.makedirs(idea_dir, exist_ok=True)

    idea_path_json = osp.join(idea_dir, "idea.json")
    with open(idea_path_json, "w", encoding="utf-8") as f:
        import json
        json.dump(idea, f, indent=4)

    result: Dict[str, Any] = {
        "markdown": _idea_markdown(question, idea),
        "artifact_dir": idea_dir,
        "pdf_path": None,
        "tree_viz_path": None,
        "idea": idea,
        "review": None,
        "token_usage": None,
    }

    # Everything below expects AI-Scientist's repo-relative resources.
    with _chdir(root):
        from ai_scientist.treesearch.bfts_utils import (  # type: ignore
            idea_to_markdown,
            edit_bfts_config_file,
        )
        from ai_scientist.treesearch.perform_experiments_bfts_with_agentmanager import (  # type: ignore
            perform_experiments_bfts,
        )
        from ai_scientist.perform_plotting import aggregate_plots  # type: ignore

        idea_to_markdown(idea, osp.join(idea_dir, "idea.md"), None)

        base_cfg = _write_bfts_config(
            osp.join(root, "bfts_config.yaml"),
            osp.join(idea_dir, "bfts_config.yaml"),
        )
        idea_config_path = edit_bfts_config_file(base_cfg, idea_dir, idea_path_json)

        # ---- 2. EXPERIMENTS (BFTS tree search) ------------------------------
        on_progress("experimenting", {"step": 2, "total_steps": TOTAL_STEPS,
                                      "message": "Running experiments (tree search)"})
        perform_experiments_bfts(idea_config_path)

        tree_viz = osp.join(idea_dir, "logs", "0-run", "unified_tree_viz.html")
        result["tree_viz_path"] = tree_viz if osp.exists(tree_viz) else None

        # ---- 3. PLOT AGGREGATION -------------------------------------------
        on_progress("plotting", {"step": 3, "total_steps": TOTAL_STEPS,
                                 "message": "Aggregating plots"})
        try:
            aggregate_plots(base_folder=idea_dir, model=_bfts_model(model_agg_plots))
        except Exception as e:  # noqa: BLE001
            print(f"[scientist] plot aggregation failed (continuing): {e}")

        result["token_usage"] = _token_usage()

        if not skip_writeup:
            from ai_scientist.perform_icbinb_writeup import (  # type: ignore
                perform_writeup as perform_icbinb_writeup,
                gather_citations,
            )
            from ai_scientist.perform_writeup import perform_writeup  # type: ignore

            # ---- 4. CITATIONS ----------------------------------------------
            on_progress("citing", {"step": 4, "total_steps": TOTAL_STEPS,
                                   "message": "Gathering citations"})
            citations_text = ""
            try:
                citations_text = gather_citations(
                    idea_dir,
                    num_cite_rounds=settings.sci_num_cite_rounds,
                    small_model=model_citation,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[scientist] citation gathering failed (continuing): {e}")

            # ---- 5. WRITEUP -------------------------------------------------
            on_progress("writing", {"step": 5, "total_steps": TOTAL_STEPS,
                                    "message": f"Writing paper ({writeup_type})"})
            ok = False
            for attempt in range(settings.sci_writeup_retries):
                try:
                    if writeup_type == "normal":
                        ok = perform_writeup(
                            base_folder=idea_dir,
                            small_model=model_writeup_small,
                            big_model=model_writeup,
                            page_limit=8,
                            citations_text=citations_text,
                        )
                    else:
                        ok = perform_icbinb_writeup(
                            base_folder=idea_dir,
                            small_model=model_writeup_small,
                            big_model=model_writeup,
                            page_limit=4,
                            citations_text=citations_text,
                        )
                    if ok:
                        break
                except Exception as e:  # noqa: BLE001
                    print(f"[scientist] writeup attempt {attempt + 1} failed: {e}")

            result["pdf_path"] = _find_pdf(idea_dir)
            result["token_usage"] = _token_usage()

            # ---- 6. REVIEW --------------------------------------------------
            if not skip_review and result["pdf_path"]:
                on_progress("reviewing", {"step": 6, "total_steps": TOTAL_STEPS,
                                          "message": "Reviewing paper"})
                try:
                    result["review"] = _review(result["pdf_path"], model_review)
                except Exception as e:  # noqa: BLE001
                    print(f"[scientist] review failed (continuing): {e}")

    return result


def _review(pdf_path: str, model_review: str) -> Dict[str, Any]:
    from ai_scientist.llm import create_client  # type: ignore
    from ai_scientist.perform_llm_review import load_paper, perform_review  # type: ignore
    from ai_scientist.perform_vlm_review import (  # type: ignore
        perform_imgs_cap_ref_review,
    )

    paper_content = load_paper(pdf_path)
    client, client_model = create_client(model_review)
    review_text = perform_review(paper_content, client_model, client)
    try:
        img_review = perform_imgs_cap_ref_review(client, client_model, pdf_path)
    except Exception as e:  # noqa: BLE001
        print(f"[scientist] image/caption review failed: {e}")
        img_review = None
    return {"text": review_text, "img_cap_ref": img_review}


def _idea_markdown(question: str, idea: Dict[str, Any]) -> str:
    """A compact markdown summary of the idea, for the report's markdown field."""
    parts = [f"# {idea.get('Title', question)}", ""]
    if idea.get("Short Hypothesis"):
        parts += ["## Hypothesis", str(idea["Short Hypothesis"]), ""]
    if idea.get("Abstract"):
        parts += ["## Abstract", str(idea["Abstract"]), ""]
    if idea.get("Experiments"):
        parts += ["## Proposed Experiments", str(idea["Experiments"]), ""]
    parts += ["_See the attached PDF for the full auto-generated paper._"]
    return "\n".join(parts)
