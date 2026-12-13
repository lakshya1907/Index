"""Application configuration (pydantic-settings v2).

All configuration is read from environment variables / .env. Nothing here
reaches out to a network at import time, so it is safe to import in tests.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEV_JWT_SECRET = "dev-only-insecure-jwt-secret-change-me-in-prod"

# Variables hosting platforms set on every service. If one is present the app is deployed,
# whatever ENVIRONMENT says: forgetting to set ENVIRONMENT must not mean "development".
HOSTING_MARKERS = ("RENDER", "FLY_APP_NAME", "DYNO", "K_SERVICE", "RAILWAY_ENVIRONMENT", "SPACE_ID")


def hosted_on() -> str | None:
    return next((name for name in HOSTING_MARKERS if os.environ.get(name)), None)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False,
        # A failed check must not print the settings it was given: they hold the keys,
        # and start-up errors land in the host's logs.
        hide_input_in_errors=True,
    )

    app_name: str = "Index"
    environment: str = "development"
    debug: bool = False

    # --- security ---
    jwt_secret: str = DEV_JWT_SECRET
    jwt_algorithm: str = "HS256"
    access_token_ttl_minutes: int = 30
    refresh_token_ttl_days: int = 14

    # Public deployments close sign-up so strangers cannot use up the model quota;
    # accounts are then added with scripts/add_member.py.
    registration_open: bool = True

    # --- datastores ---
    database_url: str = "postgresql+asyncpg://index:index@localhost:5432/index"
    sync_database_url: str = "postgresql+psycopg://index:index@localhost:5432/index"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    redis_url: str = "redis://localhost:6379/0"

    # --- AI ---
    openai_api_key: str | None = None
    # cohere | gemini | openai | hashing (hashing: offline, deterministic, weak; for dev and tests)
    embedder: Literal["cohere", "gemini", "openai", "hashing"] = "cohere"
    # The legacy console (main.py) embeds with its own model; these are the platform's.
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 1536
    # Platform collection (the legacy console uses "docs"). One point per chunk.
    qdrant_collection: str = "index_chunks"
    chat_model: str = "gpt-4o-mini"
    # gemini | openai | extractive (extractive: offline, quotes the best sentence; no LLM)
    generator: Literal["gemini", "openai", "extractive"] = "gemini"

    # Gemini (free tier from Google AI Studio). Embeddings use the native API (task types,
    # smaller vectors); answers use Gemini's OpenAI-compatible chat endpoint.
    gemini_api_key: str | None = None
    gemini_embed_model: str = "gemini-embedding-001"
    # 768, 1536 or 3072; changing it needs a new QDRANT_COLLECTION.
    gemini_embed_dim: int = 768
    # Small batches keep each request under the free tier's tokens-per-minute limit.
    gemini_embed_batch: int = 16
    # Measured on a free key: flash-lite answers in ~1 s; the larger Flash models took minutes.
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_openai_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # Cohere embeddings (free trial key from dashboard.cohere.com: 40 calls a minute of up to
    # 96 texts each, and 1,000 calls a month).
    # Gemini's free tier embeds only 1,000 texts a day, too few to load a real corpus.
    cohere_api_key: str | None = None
    cohere_embed_model: str = "embed-v4.0"
    # embed-v4.0 offers 256, 512, 1024 or 1536; changing it needs a new QDRANT_COLLECTION.
    cohere_embed_dim: int = 1024

    # --- uploads / retrieval ---
    max_upload_mb: int = 25
    default_top_k: int = 5
    # none | lexical | cross-encoder (cross-encoder needs requirements/rerank.txt)
    reranker: Literal["none", "lexical", "cross-encoder"] = "lexical"

    # Ingestion worker (app/worker). It runs inside the API process unless disabled;
    # `python -m app.worker` runs the same loop on its own.
    worker_enabled: bool = True
    worker_poll_seconds: float = 2.0
    # A job not finished within its lease is assumed abandoned and claimed again.
    worker_lease_seconds: int = 900
    ingestion_max_attempts: int = 3
    # How often the worker checks Postgres and Qdrant agree (orphaned or missing vectors).
    reconcile_interval_seconds: int = 600
    rerank_candidate_k: int = 10
    cors_origins: list[str] = ["*"]

    @model_validator(mode="after")
    def _require_real_secret_outside_dev(self):
        # Refuse to start a deployment that signs tokens with the public default key, or
        # with one too short for HS256 (RFC 7518 §3.2). A deployment is any ENVIRONMENT
        # other than development/test, or any process a hosting platform started.
        host = hosted_on()
        if self.environment not in ("development", "test") or host:
            if self.jwt_secret == DEV_JWT_SECRET or len(self.jwt_secret.encode()) < 32:
                where = f"on {host}" if host else f"with ENVIRONMENT={self.environment!r}"
                raise ValueError(f"JWT_SECRET must be set to a random value of at least 32 bytes {where}")
        return self

    @model_validator(mode="after")
    def _derive_database_urls(self):
        # One plain DATABASE_URL is enough: both driver-specific URLs are derived from it.
        plain = self.database_url
        if plain.startswith(("postgres://", "postgresql://")):
            self.database_url = _with_driver(plain, "asyncpg", asyncpg=True)
            if "sync_database_url" not in self.model_fields_set:
                self.sync_database_url = _with_driver(plain, "psycopg", asyncpg=False)
        return self

    @field_validator("jwt_secret", mode="before")
    @classmethod
    def _blank_secret_is_unset(cls, v):
        # `JWT_SECRET=` copied from .env.example means "not set", not "sign with an empty key".
        return DEV_JWT_SECRET if v is None or not str(v).strip() else v

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_csv(cls, v):
        if isinstance(v, str) and not v.strip().startswith("["):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v


def _with_driver(url: str, driver: str, *, asyncpg: bool) -> str:
    """Rewrite a plain postgres:// URL (as Neon, Render or Heroku hand out) for one driver.
    asyncpg spells TLS `ssl=` instead of `sslmode=` and rejects libpq-only options."""
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True)
    if asyncpg:
        query = [("ssl", v) if k == "sslmode" else (k, v) for k, v in query if k != "channel_binding"]
    return urlunsplit((f"postgresql+{driver}", parts.netloc, parts.path, urlencode(query), parts.fragment))


@lru_cache
def get_settings() -> Settings:
    return Settings()
