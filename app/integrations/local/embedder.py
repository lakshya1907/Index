"""Embeddings computed on this machine with sentence-transformers: no API key, no quota.

The default model, BAAI/bge-small-en-v1.5 (MIT licence, 384 dimensions, about
130 MB), is one of the strongest small English retrieval models. BGE models
expect a short instruction in front of search questions, and not in front of
passages; `embed_query` adds it.

Runs on the CPU by default: torch's Apple-GPU backend crashed natively on this
macOS 14 machine, and weights memory-mapped at an odd offset made the CPU return
NaN (see app/integrations/crossencoder/reranker.py), so the weights are realigned
after loading and every batch is checked for non-finite values.

Needs the optional dependency: pip install -r requirements/rerank.txt"""
from __future__ import annotations

import math
from typing import Sequence

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class LocalEmbeddingError(RuntimeError):
    pass


class LocalEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, *, query_instruction: str | None = None,
                 batch_size: int = 64, device: str = "cpu", model=None):
        self.model_name, self.batch_size, self.device = model_name, batch_size, device
        if query_instruction is None:
            query_instruction = BGE_QUERY_INSTRUCTION if "bge-" in model_name.lower() else ""
        self.query_instruction = query_instruction
        self._model = model
        model = self._get_model()
        # sentence-transformers renamed this method; accept either name.
        self.dim = (getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension)()
        self.name = f"local-{model_name.split('/')[-1]}-{self.dim}"

    def _get_model(self):  # pragma: no cover - needs the optional dependency + download
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy, optional
            from app.integrations.crossencoder.reranker import realign_parameters
            self._model = SentenceTransformer(self.model_name, device=self.device)
            realign_parameters(self._model)
        return self._model

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._get_model().encode(list(texts), batch_size=self.batch_size,
                                           normalize_embeddings=True, show_progress_bar=False)
        out = [[float(x) for x in v] for v in vectors]
        if any(not math.isfinite(x) for v in out for x in v):
            raise LocalEmbeddingError(f"{self.model_name} returned non-finite values")
        return out

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages for indexing."""
        return self._encode(texts)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.query_instruction + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]
