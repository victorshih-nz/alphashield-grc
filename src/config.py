"""Centralized runtime settings loaded from environment variables.

WHY: Keeping all provider, storage, and safety budgets in one validated Settings
model avoids scattered `os.getenv` calls, prevents accidental secret logging via
`SecretStr`, and makes deterministic local testing (`LLM_PROVIDER=fake`) trivial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with safe local-first defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM provider routing: deterministic fake by default; switchable to local Ollama or OpenAI API.
    llm_provider: Literal["fake", "ollama", "openai_compatible"] = "fake"
    llm_model: str = "fake-grc-v1"
    ollama_model: str = "qwen3:8b-q4_K_M"
    ollama_base_url: str = "http://127.0.0.1:11434"
    openai_base_url: str | None = None
    openai_api_key: SecretStr | None = None
    use_structured_outputs: bool = True

    # Embedding & chunking strategy (deterministic hash by default for zero-dep CI;
    # "auto" selects AI NLP semantic chunking with Ollama 768d embeddings, sentence with hash).
    embedding_provider: Literal["hash", "ollama"] = "hash"
    ollama_embed_model: str = "nomic-embed-text"
    chunk_strategy: Literal["auto", "fixed", "sentence", "semantic"] = "auto"

    # Local 8 GB VRAM orchestration & multi-format evidence vision parsing (v1.3).
    ollama_vision_model: str = "qwen3.5:4b"
    ollama_embed_keep_alive: str = "30m"
    ollama_chat_keep_alive: str = "10m"
    ollama_vision_keep_alive: str = "90s"
    ingest_batch_debounce_sec: float = Field(default=1.5, ge=0.0, le=30.0)
    pdf_vlm_min_chars_per_page: int = Field(default=80, ge=0, le=2000)
    uploads_dir: str = "data/uploads"

    # Local-first SQLite persistence (default zero-setup) OR PostgreSQL 17 + pgvector.
    # Set DATABASE_URL=postgresql://user:pass@host:5432/dbname to activate PostgreSQL mode.
    sqlite_path: str = "data/alphashield_mvp.db"
    database_url: SecretStr | None = None

    # Optional external services (gracefully bypassed when unset).
    redis_url: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Context, execution, concurrency, and abuse-prevention budgets.
    max_context_tokens: int = Field(default=4096, ge=512, le=128000)
    max_agent_steps: int = Field(default=6, ge=2, le=20)
    max_concurrent_llm: int = Field(default=4, ge=1, le=64)
    rate_limit_rpm: int = Field(default=120, ge=1, le=10000)

    @model_validator(mode="after")
    def _ensure_storage_dir(self) -> Settings:
        if self.db_backend == "sqlite" and self.sqlite_path != ":memory:":
            Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def db_backend(self) -> Literal["sqlite", "postgresql"]:
        """Select PostgreSQL when DATABASE_URL is configured; otherwise default to SQLite."""
        url = self.database_url_value()
        if url and url.lower().startswith(("postgresql://", "postgres://")):
            return "postgresql"
        return "sqlite"

    def database_url_value(self) -> str | None:
        raw = self.database_url.get_secret_value().strip() if self.database_url else ""
        return raw or None

    @property
    def database_label(self) -> str:
        """Safe non-secret label for startup logs and telemetry."""
        if self.db_backend == "postgresql":
            return "postgresql (pgvector + PostgresSaver)"
        return f"sqlite ({self.sqlite_path})"

    @property
    def effective_model(self) -> str:
        """Resolve active model label (defaults to OLLAMA_MODEL when provider is ollama)."""
        if self.llm_provider == "ollama" and self.llm_model == "fake-grc-v1":
            return self.ollama_model
        return self.llm_model

    @property
    def effective_embedding_model(self) -> str:
        """Resolve active embedding model label."""
        if self.embedding_provider == "ollama":
            return f"ollama:{self.ollama_embed_model}"
        return "hash-embed-64-v1"

    @property
    def checkpoint_sqlite_path(self) -> str:
        """Dedicated SQLite file for LangGraph SqliteSaver beside the main app DB."""
        if self.sqlite_path == ":memory:":
            return ":memory:"
        db_path = Path(self.sqlite_path)
        return str(db_path.with_name(f"{db_path.stem}_checkpoints.db"))

    def openai_api_key_value(self) -> str | None:
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None

    def langfuse_secret_key_value(self) -> str | None:
        return self.langfuse_secret_key.get_secret_value() if self.langfuse_secret_key else None


def get_settings() -> Settings:
    """Return a fresh Settings instance loaded from current environment."""
    return Settings()
