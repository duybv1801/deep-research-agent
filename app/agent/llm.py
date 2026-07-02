"""OpenAI-compatible chat client with retry + strict-JSON helper.

Modeled on research_assistant/api/vllm_client.py (same headers, tenacity retry,
connectivity probe) but generalized to multi-turn ``chat(messages)`` and adds a
``chat_json`` helper that tolerates the small model's frequent JSON slips.
"""
import json
import re
from typing import Any, Dict, List, Optional

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings


class ChatClient:
    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_url = (api_url or settings.llm_api_url).rstrip("/")
        self.api_key = api_key or settings.llm_api_key
        self.model = model or settings.llm_model
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.api_key:
            self.headers["api-key"] = self.api_key

        self.available = self._test_connection()
        if not self.available:
            print(f"Warning: LLM API at {self.api_url} unreachable. Degraded mode.")

    def _test_connection(self) -> bool:
        try:
            r = requests.get(f"{self.api_url}/models", headers=self.headers, timeout=5)
            return r.status_code == 200
        except Exception as e:
            print(f"Error connecting to LLM API: {e}")
            return False

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> str:
        """Single completion. Raises on hard failure so callers can fall back."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        r = requests.post(
            f"{self.api_url}/chat/completions",
            headers=self.headers,
            json=payload,
            timeout=settings.llm_timeout,
        )
        if r.status_code != 200:
            raise RuntimeError(f"LLM API error {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected LLM response shape: {data}") from e

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Optional[Dict[str, Any]]:
        """Chat that expects JSON. Returns parsed dict or None if unrecoverable.

        Small models often wrap JSON in prose or markdown fences; we strip and
        extract the first balanced JSON object before giving up.
        """
        try:
            raw = self.chat(messages, temperature=temperature, max_tokens=max_tokens)
        except Exception as e:
            print(f"chat_json: LLM call failed: {e}")
            return None
        return _extract_json(raw)


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    # 1. Direct parse.
    try:
        return json.loads(text)
    except Exception:
        pass
    # 2. Strip markdown fences.
    fenced = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(fenced)
    except Exception:
        pass
    # 3. Grab the first {...} block (greedy, balanced-ish).
    match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None
