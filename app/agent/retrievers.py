"""Retrieval layer: embed -> Qdrant search -> rerank.

Reuses the shared infrastructure exactly as research_assistant does, but with a
self-contained, requests-based embedding client (no sentence-transformers
dependency) and a graceful reranker that degrades to identity ordering when the
reranker endpoint is unavailable. Qdrant is accessed read-only.
"""
from typing import Any, Dict, List, Optional

import numpy as np
import requests
from qdrant_client import QdrantClient
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings


# ---------------------------------------------------------------------------
# Embedding client (OpenAI-compatible /embeddings)
# ---------------------------------------------------------------------------
class EmbeddingClient:
    def __init__(self):
        self.api_url = settings.embedding_api_url.rstrip("/")
        self.api_key = settings.embedding_api_key
        self.model = settings.embedding_model
        self.target_dim = settings.embedding_dim
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.api_key:
            self.headers["api-key"] = self.api_key

    def _adjust_dim(self, vec: np.ndarray) -> np.ndarray:
        if vec.shape[0] == self.target_dim:
            return vec
        if vec.shape[0] > self.target_dim:
            return vec[: self.target_dim]
        padded = np.zeros(self.target_dim)
        padded[: vec.shape[0]] = vec
        return padded

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def encode(self, text: str) -> List[float]:
        payload = {"model": self.model, "input": [text]}
        r = requests.post(
            f"{self.api_url}/embeddings",
            headers=self.headers,
            json=payload,
            timeout=settings.retrieval_timeout,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Embedding API error {r.status_code}: {r.text[:200]}")
        emb = r.json()["data"][0]["embedding"]
        return self._adjust_dim(np.array(emb, dtype=float)).tolist()


# ---------------------------------------------------------------------------
# Reranker client (Cohere/Jina-style /rerank); degrades to identity ordering
# ---------------------------------------------------------------------------
class RerankerClient:
    def __init__(self):
        self.api_url = settings.reranker_api_url.rstrip("/")
        self.api_key = settings.reranker_api_key
        self.model = settings.reranker_model
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.api_key:
            self.headers["api-key"] = self.api_key

    def rerank(
        self, query: str, docs: List[str], top_n: int
    ) -> Optional[List[Dict[str, Any]]]:
        """Return [{index, relevance_score}] or None on failure (caller falls back)."""
        if not docs:
            return []
        payload = {
            "model": self.model,
            "query": query,
            "documents": docs,
            "top_n": top_n,
        }
        try:
            r = requests.post(
                f"{self.api_url}/rerank",
                headers=self.headers,
                json=payload,
                timeout=settings.retrieval_timeout,
            )
            if r.status_code != 200:
                print(f"Reranker error {r.status_code}: {r.text[:200]}")
                return None
            results = r.json().get("results", [])
            # Normalize across slight API variations.
            out = []
            for item in results:
                idx = item.get("index")
                score = item.get("relevance_score", item.get("score", 0.0))
                if idx is not None:
                    out.append({"index": idx, "relevance_score": score})
            return out
        except Exception as e:
            print(f"Reranker call failed: {e}")
            return None


# ---------------------------------------------------------------------------
# Combined retriever
# ---------------------------------------------------------------------------
class QdrantRetriever:
    def __init__(self):
        self.embedder = EmbeddingClient()
        self.reranker = RerankerClient()
        self.collection = settings.qdrant_collection
        self.client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key or None,
            https=False,
        )

    def health(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception as e:
            print(f"Qdrant health check failed: {e}")
            return False

    def search(
        self, query: str, top_k: int, rerank_top_n: int
    ) -> List[Dict[str, Any]]:
        """Embed -> vector search -> rerank. Returns up to rerank_top_n sources."""
        vector = self.embedder.encode(query)
        points = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=max(top_k, rerank_top_n),
            with_payload=True,
        ).points

        hits: List[Dict[str, Any]] = []
        for p in points:
            payload = p.payload or {}
            keywords = payload.get("keywords", [])
            if isinstance(keywords, str):
                keywords = [k.strip() for k in keywords.split(",") if k.strip()]
            elif not isinstance(keywords, list):
                keywords = []
            hits.append(
                {
                    "paper_id": str(p.id),
                    "score": p.score,
                    "title": payload.get("title", ""),
                    "abstract": payload.get("abstract", ""),
                    "keywords": keywords,
                    "url": payload.get("url") or payload.get("github_url"),
                }
            )

        if not hits:
            return []

        # Rerank by the sub-question; fall back to vector order if it fails.
        docs = [f"{h['title']}. {h['abstract']}" for h in hits]
        ranked = self.reranker.rerank(query, docs, rerank_top_n)
        if ranked:
            ordered = []
            for item in ranked[:rerank_top_n]:
                h = hits[item["index"]]
                h["rerank_score"] = item["relevance_score"]
                ordered.append(h)
            return ordered
        return hits[:rerank_top_n]
