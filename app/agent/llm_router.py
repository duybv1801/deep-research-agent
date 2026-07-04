"""Flexible LLM routing for the AI-Scientist-v2 engine.

AI-Scientist selects an LLM client purely by *model-name pattern* inside
``ai_scientist.llm.create_client`` (gpt-* -> OpenAI, claude-* -> Anthropic,
gemini-* -> Gemini, ollama/* -> a generic OpenAI-compatible endpoint, ...).

Our deployment serves its own models through **vLLM** (OpenAI-compatible) and
also wants to switch to hosted providers freely via env vars. Rather than fork
AI-Scientist, we monkeypatch ``create_client`` so that:

  * ``vllm/<served-model>``  -> an OpenAI client pointed at ``VLLM_BASE_URL``,
    returned with the model string rewritten to ``ollama/<served-model>`` so all
    of AI-Scientist's existing ``ollama/`` code paths (chat.completions) handle
    it unchanged.
  * ``ollama/<name>``        -> same vLLM endpoint (base_url overridden from the
    hard-coded localhost:11434), model string kept as-is.
  * everything else          -> delegated to the original ``create_client``
    (native OpenAI / Anthropic / Gemini / Bedrock / Vertex clients, keys from
    env).

Call :func:`install` once, early, before any pipeline step runs.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Tuple

from app.config import settings

_installed = False


def _ensure_ai_scientist_on_path() -> None:
    root = settings.ai_scientist_root
    if root and root not in sys.path and os.path.isdir(root):
        sys.path.insert(0, root)


def resolve_model(model: str) -> str:
    """Normalize a config model string into what create_client should receive.

    ``vllm/<name>`` is a convenience alias; downstream we route it through the
    ``ollama/`` path, so create_client itself accepts either form.
    """
    return model


def install() -> None:
    """Monkeypatch ``ai_scientist.llm.create_client`` for vLLM / multi-provider.

    Idempotent. Also exports ``OPENAI_BASE_URL``/``OPENAI_API_KEY`` pointing at
    vLLM as a catch-all so OpenAI-client code paths *inside* the tree-search
    backend (which we do not route explicitly) also reach the local server when
    the configured code model is a ``vllm/`` model.
    """
    global _installed
    if _installed:
        return

    _ensure_ai_scientist_on_path()

    import openai  # noqa: WPS433 (import here: only when engine is used)
    from ai_scientist import llm as ai_llm  # type: ignore

    original_create_client = ai_llm.create_client

    def patched_create_client(model: str) -> Tuple[Any, str]:
        # vLLM alias -> reuse the ollama/ code path with our base_url.
        if model.startswith("vllm/"):
            served = model[len("vllm/"):]
            client = openai.OpenAI(
                base_url=settings.vllm_base_url,
                api_key=settings.vllm_api_key or "EMPTY",
            )
            print(f"[llm_router] vLLM model '{served}' @ {settings.vllm_base_url}")
            return client, f"ollama/{served}"

        # Bare ollama/ names also point at vLLM (override localhost:11434).
        if model.startswith("ollama/"):
            client = openai.OpenAI(
                base_url=settings.vllm_base_url,
                api_key=settings.vllm_api_key or "EMPTY",
            )
            print(f"[llm_router] ollama->vLLM '{model}' @ {settings.vllm_base_url}")
            return client, model

        # Hosted providers: let upstream build the native client (keys from env).
        return original_create_client(model)

    ai_llm.create_client = patched_create_client

    # Catch-all for OpenAI-client paths we don't route explicitly (treesearch).
    # Only when the primary code model is vLLM, so hosted runs are unaffected.
    if settings.sci_model_code.startswith(("vllm/", "ollama/")):
        os.environ.setdefault("OPENAI_BASE_URL", settings.vllm_base_url)
        os.environ.setdefault("OPENAI_API_KEY", settings.vllm_api_key or "EMPTY")

    _installed = True
    print("[llm_router] AI-Scientist create_client patched for vLLM/multi-provider.")
