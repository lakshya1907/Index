"""Keyword retrieval in Postgres, scored with BM25. The sparse half of live hybrid search.

Postgres' own `ts_rank_cd` has no inverse document frequency: a match on a word
found in every chunk counts as much as a match on a rare one. On the 3,134-chunk
Kubernetes corpus that cost a third of recall@5 (0.30 against 0.51 for BM25 on
the same chunks), so this retriever computes BM25 itself:

1. stem the query's content words with the same `english` configuration as the
   stored `chunks.search_vector`;
2. count, per word, how many of the workspace's chunks contain it (one GIN index
   lookup each), plus the workspace's chunk count and average chunk length;
3. score only the chunks that contain at least one word, reading term
   frequencies and chunk length from their stored tsvectors.

Chunk length is the number of distinct lexemes (`length(tsvector)`), a cheap
stand-in for token count. Every search must name a workspace_id: an unscoped
query is refused, not run."""
from __future__ import annotations

import math
import uuid

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.db import rls
from app.rag.text import content_tokens
from app.rag.types import RetrievedChunk

_ALLOWED_FILTERS = {"workspace_id", "document_id"}

_LEXEMES = text("SELECT DISTINCT unnest(tsvector_to_array(to_tsvector('english', :q)))")

_STATS = text("""
    SELECT count(*) AS n, coalesce(avg(length(search_vector)), 0) AS avgdl
    FROM chunks WHERE workspace_id = :ws""")

_DF = text("""
    SELECT l.lexeme, (SELECT count(*) FROM chunks c
                      WHERE c.workspace_id = :ws AND c.search_vector @@ quote_literal(l.lexeme)::tsquery) AS df
    FROM unnest(CAST(:lexemes AS text[])) AS l(lexeme)""")

_SCORE = """
    WITH q AS (
        SELECT * FROM unnest(CAST(:lexemes AS text[]), CAST(:idf AS float8[])) AS q(lexeme, idf)
    ), cand AS (
        SELECT c.id, c.search_vector FROM chunks c
        WHERE c.workspace_id = :ws {doc_clause} AND c.search_vector @@ CAST(:any_term AS tsquery)
    ), scored AS (
        SELECT cand.id,
               sum(q.idf * (cardinality(t.positions) * (:k1 + 1))
                   / (cardinality(t.positions)
                      + :k1 * (1 - :b + :b * length(cand.search_vector) / :avgdl))) AS score
        FROM cand
        CROSS JOIN LATERAL unnest(cand.search_vector) AS t(lexeme, positions, weights)
        JOIN q ON q.lexeme = t.lexeme
        GROUP BY cand.id
    )
    SELECT c.id, c.text, c.document_id, c.chunk_index, c.page_number, c.section_title, d.filename, s.score
    FROM scored s
    JOIN chunks c ON c.id = s.id
    JOIN documents d ON d.id = c.document_id
    ORDER BY s.score DESC, c.id
    LIMIT :k"""


class PostgresKeywordRetriever:
    def __init__(self, engine: Engine, max_terms: int = 32, k1: float = 1.5, b: float = 0.75):
        self.engine, self.max_terms, self.k1, self.b = engine, max_terms, k1, b

    def search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[RetrievedChunk]:
        filters = filters or {}
        if "workspace_id" not in filters:
            raise ValueError("keyword search must be scoped to a workspace_id")
        unknown = set(filters) - _ALLOWED_FILTERS
        if unknown:
            raise ValueError(f"unsupported filters: {sorted(unknown)}")
        terms = list(dict.fromkeys(content_tokens(query)))[: self.max_terms]
        if not terms:
            return []
        ws = uuid.UUID(str(filters["workspace_id"]))
        with self.engine.connect() as conn:
            rls.apply(conn)   # the request's tenant scope (row-level security)
            lexemes = [lx for lx in conn.execute(_LEXEMES, {"q": " ".join(terms)}).scalars() if lx]
            if not lexemes:   # every word was a Postgres stopword
                return []
            stats = conn.execute(_STATS, {"ws": ws}).one()
            if not stats.n:
                return []
            df = dict(conn.execute(_DF, {"ws": ws, "lexemes": lexemes}).tuples().all())
            present = [lx for lx in lexemes if df.get(lx)]
            if not present:
                return []
            idf = [math.log(1 + (stats.n - df[lx] + 0.5) / (df[lx] + 0.5)) for lx in present]
            params = {"ws": ws, "lexemes": present, "idf": idf, "k": top_k, "k1": self.k1, "b": self.b,
                      "avgdl": float(stats.avgdl) or 1.0,
                      # quoted lexemes: matched exactly, with no second round of stemming
                      "any_term": " | ".join("'" + lx.replace("'", "''") + "'" for lx in present)}
            doc_clause = ""
            if "document_id" in filters:
                doc_clause, params["doc"] = "AND c.document_id = :doc", uuid.UUID(str(filters["document_id"]))
            rows = conn.execute(text(_SCORE.format(doc_clause=doc_clause)), params).mappings().all()
        return [RetrievedChunk(id=str(r["id"]), text=r["text"], score=float(r["score"]), metadata={
            "workspace_id": str(ws), "document_id": str(r["document_id"]),
            "chunk_index": r["chunk_index"], "page_number": r["page_number"],
            "section_title": r["section_title"], "filename": r["filename"]}) for r in rows]
