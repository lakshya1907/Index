"""The platform's Qdrant collection: one point per chunk, id = chunk id.

Every point carries workspace_id and document_id in its payload (both
indexed), so searches can be scoped to a tenant and a document's points can be
deleted in one call. Searches without a workspace_id filter are refused."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Sequence

from app.rag.types import RetrievedChunk


class CollectionMismatchError(RuntimeError):
    """The collection exists with a vector size that does not match the embedder."""


@dataclass
class ChunkPoint:
    id: uuid.UUID
    vector: list[float]
    workspace_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    text: str
    page_number: int | None = None
    section_title: str | None = None
    filename: str | None = None


class QdrantChunkStore:
    def __init__(self, client, collection: str, dim: int):
        self.client, self.collection, self.dim = client, collection, dim
        self._ready = False

    def ensure_collection(self) -> None:
        if self._ready:
            return
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams  # lazy
        if self.client.collection_exists(self.collection):
            size = self.client.get_collection(self.collection).config.params.vectors.size
            if size != self.dim:
                raise CollectionMismatchError(
                    f"Qdrant collection '{self.collection}' has vectors of size {size}, but the "
                    f"embedder produces {self.dim}. Use another QDRANT_COLLECTION or re-index.")
        else:
            self.client.create_collection(self.collection,
                                          vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE))
            for field in ("workspace_id", "document_id"):
                self.client.create_payload_index(self.collection, field, PayloadSchemaType.KEYWORD)
        self._ready = True

    def upsert(self, points: Sequence[ChunkPoint]) -> None:
        if not points:
            return
        from qdrant_client.models import PointStruct  # lazy
        self.ensure_collection()
        self.client.upsert(self.collection, wait=True, points=[
            PointStruct(id=str(p.id), vector=p.vector, payload={
                "workspace_id": str(p.workspace_id), "document_id": str(p.document_id),
                "chunk_index": p.chunk_index, "page_number": p.page_number,
                "section_title": p.section_title, "filename": p.filename, "text": p.text,
            }) for p in points])

    def delete_document(self, document_id: uuid.UUID) -> None:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue  # lazy
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(self.collection, wait=True, points_selector=FilterSelector(filter=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))])))

    def count(self, document_id: uuid.UUID | None = None) -> int:
        from qdrant_client.models import FieldCondition, Filter, MatchValue  # lazy
        if not self.client.collection_exists(self.collection):
            return 0
        flt = None if document_id is None else Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))])
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def document_counts(self) -> dict[str, int]:
        """Points per document_id across the whole collection (payload only, no vectors).
        For the reconciler; one scroll page per 1,000 points."""
        if not self.client.collection_exists(self.collection):
            return {}
        counts: dict[str, int] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=1000, offset=offset,
                                                with_payload=["document_id"], with_vectors=False)
            for p in points:
                doc = (p.payload or {}).get("document_id")
                if doc:
                    counts[doc] = counts.get(doc, 0) + 1
            if offset is None:
                return counts

    def search(self, vector: list[float], top_k: int, filters: dict) -> list[RetrievedChunk]:
        if not filters or "workspace_id" not in filters:
            raise ValueError("chunk search must be scoped to a workspace_id")
        from qdrant_client.models import FieldCondition, Filter, MatchValue  # lazy
        if not self.client.collection_exists(self.collection):
            return []
        flt = Filter(must=[FieldCondition(key=k, match=MatchValue(value=str(v))) for k, v in filters.items()])
        hits = self.client.query_points(self.collection, query=vector, limit=top_k,
                                        query_filter=flt, with_payload=True).points
        return [_to_chunk(h.id, h.score, h.payload or {}) for h in hits]


def _to_chunk(point_id, score: float, payload: dict) -> RetrievedChunk:
    return RetrievedChunk(id=str(point_id), text=payload.get("text", ""), score=float(score), metadata={
        k: payload.get(k) for k in
        ("workspace_id", "document_id", "chunk_index", "page_number", "section_title", "filename")})


class StoreDenseRetriever:
    """Retriever over QdrantChunkStore: embeds the query, then searches the workspace."""

    def __init__(self, store: QdrantChunkStore, embedder):
        self.store, self.embedder = store, embedder

    def search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[RetrievedChunk]:
        # Embedders that embed questions differently from passages (Gemini task types) say so.
        embed_query = getattr(self.embedder, "embed_query", None)
        vector = embed_query(query) if embed_query else self.embedder.embed([query])[0]
        return self.store.search(vector, top_k, filters or {})
