"""Cohere embeddings over the v2 REST API.

Passages are embedded as `search_document` and questions as `search_query`, the
asymmetric setup Cohere's embed models are trained for. A free trial key allows
40 calls a minute of up to 96 texts each, and 1,000 calls a month, so a corpus of a
few thousand chunks loads in minutes but questions draw on the same monthly budget. Vectors are normalised here because the docs don't promise it."""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import httpx

from app.core.config import get_settings
from app.integrations.http_retry import EmbeddingAPIError, post_json
from app.rag.embedding import normalise

EMBED_URL = "https://api.cohere.com/v2/embed"
MAX_TEXTS_PER_CALL = 96


class CohereEmbeddingError(EmbeddingAPIError):
    pass


class CohereEmbedder:
    def __init__(self, *, api_key: str | None = None, model: str | None = None, dim: int | None = None,
                 batch_size: int | None = None, max_retries: int = 8,
                 client: httpx.Client | None = None, sleep: Callable[[float], None] = time.sleep):
        s = get_settings()
        self.model = model or s.cohere_embed_model
        self.dim = dim or s.cohere_embed_dim
        self.batch_size = min(batch_size or MAX_TEXTS_PER_CALL, MAX_TEXTS_PER_CALL)
        self.name = f"cohere-{self.model}-{self.dim}"
        self._api_key = api_key or s.cohere_api_key
        self._max_retries = max_retries
        self._client = client
        self._sleep = sleep

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages for indexing."""
        return self._embed(texts, "search_document")

    def embed_query(self, text: str) -> list[float]:
        """Embed a search question (a different input type from the passages)."""
        return self._embed([text], "search_query")[0]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed many questions, 96 per call: what a benchmark needs to fit the trial quota."""
        return self._embed(texts, "search_query")

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        if not self._api_key:
            raise CohereEmbeddingError("COHERE_API_KEY is not set")
        if self._client is None:
            self._client = httpx.Client(timeout=60)
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i:i + self.batch_size])
            body = {"model": self.model, "texts": batch, "input_type": input_type,
                    "embedding_types": ["float"], "output_dimension": self.dim}
            res = post_json(self._client, EMBED_URL, body, {"Authorization": f"Bearer {self._api_key}"},
                            provider="Cohere", max_retries=self._max_retries, sleep=self._sleep,
                            error=CohereEmbeddingError)
            vectors = (res.get("embeddings") or {}).get("float") or []
            if len(vectors) != len(batch) or any(len(v) != self.dim for v in vectors):
                raise CohereEmbeddingError("Cohere returned the wrong number or size of vectors")
            out.extend(normalise(v) for v in vectors)
        return out
