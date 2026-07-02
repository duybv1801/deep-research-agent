"""Application settings loaded from environment variables.

Mirrors the style of research_assistant/api/config.py so the two services feel
familiar, but adds Redis/Postgres/agent knobs specific to deep-research.
"""
import os
from pydantic_settings import BaseSettings
from dotenv import load_dotenv, find_dotenv

# Load .env if present (no-op when running purely from container env vars).
load_dotenv(find_dotenv())


class Settings(BaseSettings):
    # --- Server ---
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8002"))

    # --- LLM (OpenAI-compatible) ---
    llm_api_url: str = os.getenv("LLM_API_URL", "http://172.16.0.115:8082/v1")
    llm_model: str = os.getenv("LLM_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
    llm_api_key: str = os.getenv("LLM_API_KEY", "hf-Abc13579@")

    # --- Embedding API ---
    embedding_api_url: str = os.getenv("EMBEDDING_API_URL", "https://api.openai.com/v1")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY", "")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "1536"))

    # --- Reranker API ---
    reranker_api_url: str = os.getenv("RERANKER_API_URL", "http://172.16.0.116:8091/v1")
    reranker_model: str = os.getenv("RERANKER_MODEL", "rerank")
    reranker_api_key: str = os.getenv("RERANKER_API_KEY", "hf-Abc13579@")

    # --- Qdrant (read-only) ---
    qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "research_papers")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")

    # --- Redis / Celery (DB index 1, separate from crawler's 0) ---
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/1")

    # --- Postgres (shared DB, deep_research_* tables) ---
    postgres_host: str = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    postgres_db: str = os.getenv("POSTGRES_DB", "research_paper")
    postgres_user: str = os.getenv("POSTGRES_USER", "postgres")
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "postgres")

    # --- Agent tuning ---
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "5"))
    default_rerank_top_n: int = int(os.getenv("DEFAULT_RERANK_TOP_N", "3"))
    default_max_iters: int = int(os.getenv("DEFAULT_MAX_ITERS", "2"))

    # Per-call timeouts (seconds).
    llm_timeout: int = int(os.getenv("LLM_TIMEOUT", "60"))
    retrieval_timeout: int = int(os.getenv("RETRIEVAL_TIMEOUT", "30"))

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def log_config(self) -> None:
        print("\n--- Deep-Research Service Configuration ---")
        print(f"Server:        {self.host}:{self.port}")
        print(f"LLM:           {self.llm_model} @ {self.llm_api_url}")
        print(f"Embedding:     {self.embedding_model} @ {self.embedding_api_url}")
        print(f"Reranker:      {self.reranker_model} @ {self.reranker_api_url}")
        print(f"Qdrant:        {self.qdrant_host}:{self.qdrant_port}/{self.qdrant_collection}")
        print(f"Redis:         {self.redis_url}")
        print(f"Postgres:      {self.postgres_host}:{self.postgres_port}/{self.postgres_db}")
        print(f"Agent:         top_k={self.default_top_k} rerank_top_n={self.default_rerank_top_n} "
              f"max_iters={self.default_max_iters}")
        print("------------------------------------------\n")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
settings.log_config()
