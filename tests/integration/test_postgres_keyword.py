"""Postgres full-text keyword retrieval. Needs a real Postgres at `alembic upgrade head`:

    INDEX_TEST_DATABASE_URL=postgresql+psycopg://user@host:5432/db pytest tests/integration/test_postgres_keyword.py

Skipped when the variable is unset; CI sets it."""
import os
import uuid

import pytest
from sqlalchemy import create_engine, delete, text
from sqlalchemy.orm import Session

from app.db import rls
from app.models import Chunk, Document, Organization, Workspace
from app.models.enums import DocumentStatus
from app.rag.retrieval.postgres_keyword import PostgresKeywordRetriever

URL = os.environ.get("INDEX_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="INDEX_TEST_DATABASE_URL not set")

TEXTS_A = [
    "Remote employees receive a home-office stipend of 500 euros per year.",
    "Annual leave is 25 days, accrued monthly from the start date.",
    "Production deploys are frozen on Fridays after 4 pm.",
]
TEXT_B = "Remote employees receive a stipend of 9999 euros. Other tenant, confidential."


@pytest.fixture(scope="module")
def engine():
    eng = create_engine(URL)
    yield eng
    eng.dispose()


@pytest.fixture
def seeded(engine):
    org = Organization(id=uuid.uuid4(), name="KW", slug=f"kw-{uuid.uuid4().hex[:8]}")
    ws_a = Workspace(id=uuid.uuid4(), organization_id=org.id, name="A", slug="a")
    ws_b = Workspace(id=uuid.uuid4(), organization_id=org.id, name="B", slug="b")
    docs, chunks = [], []
    for ws, texts, name in ((ws_a, TEXTS_A, "handbook.md"), (ws_b, [TEXT_B], "secret.md")):
        d = Document(id=uuid.uuid4(), workspace_id=ws.id, filename=name, content_hash=uuid.uuid4().hex,
                     size_bytes=1, chunk_count=len(texts), status=DocumentStatus.INDEXED)
        docs.append(d)
        chunks += [Chunk(id=uuid.uuid4(), document_id=d.id, workspace_id=ws.id, chunk_index=i, text=t)
                   for i, t in enumerate(texts)]
    with rls.bypass(), Session(engine, expire_on_commit=False) as s:   # seeding is an admin job
        s.add(org)
        s.flush()
        s.add_all([ws_a, ws_b])
        s.flush()
        s.add_all(docs)
        s.flush()
        s.add_all(chunks)
        s.commit()
    with rls.as_org(org.id):          # searches run as a request for this org would
        yield {"a": str(ws_a.id), "b": str(ws_b.id), "doc_a": str(docs[0].id)}
    with rls.bypass(), Session(engine) as s:
        s.execute(delete(Organization).where(Organization.id == org.id))   # cascades
        s.commit()


def test_ranks_matching_chunks_within_the_workspace(engine, seeded):
    hits = PostgresKeywordRetriever(engine).search("How big is the remote stipend?", 5, {"workspace_id": seeded["a"]})
    assert hits and "500 euros" in hits[0].text
    assert all("9999" not in h.text for h in hits)
    assert hits[0].metadata["filename"] == "handbook.md" and hits[0].metadata["chunk_index"] == 0


def test_partial_term_matches_still_rank(engine, seeded):
    # "vacation" is in no chunk; "leave" and "days" are: OR semantics still find it.
    hits = PostgresKeywordRetriever(engine).search("vacation leave days", 5, {"workspace_id": seeded["a"]})
    assert hits and hits[0].text.startswith("Annual leave")


def test_stemming(engine, seeded):
    hits = PostgresKeywordRetriever(engine).search("deploying", 5, {"workspace_id": seeded["a"]})
    assert hits and "deploys" in hits[0].text


def test_other_workspace_sees_only_its_own(engine, seeded):
    hits = PostgresKeywordRetriever(engine).search("remote stipend", 5, {"workspace_id": seeded["b"]})
    assert [h.metadata["filename"] for h in hits] == ["secret.md"]


def test_refuses_unscoped_and_unknown_filters(engine, seeded):
    r = PostgresKeywordRetriever(engine)
    with pytest.raises(ValueError):
        r.search("stipend", 5, None)
    with pytest.raises(ValueError):
        r.search("stipend", 5, {"workspace_id": seeded["a"], "page_number": 1})


def test_stopword_only_query_returns_nothing(engine, seeded):
    assert PostgresKeywordRetriever(engine).search("what is the", 5, {"workspace_id": seeded["a"]}) == []


def test_query_can_use_the_gin_index(engine, seeded):
    with engine.connect() as conn:
        conn.execute(text("SET enable_seqscan = off"))
        plan = "\n".join(r[0] for r in conn.execute(text(
            "EXPLAIN SELECT id FROM chunks WHERE search_vector @@ to_tsquery('english', 'stipend')")))
    assert "ix_chunks_search_vector" in plan, plan


def test_rare_words_outweigh_common_ones(engine):
    """The reason this retriever computes BM25: ts_rank_cd has no IDF, so a chunk that
    repeats a word found everywhere outranked the one chunk with the rare word."""
    org = Organization(id=uuid.uuid4(), name="IDF", slug=f"idf-{uuid.uuid4().hex[:8]}")
    ws = Workspace(id=uuid.uuid4(), organization_id=org.id, name="W", slug="w")
    doc = Document(id=uuid.uuid4(), workspace_id=ws.id, filename="k8s.md", content_hash=uuid.uuid4().hex,
                   size_bytes=1, chunk_count=0, status=DocumentStatus.INDEXED)
    texts = [f"Pods run containers. A pod is scheduled; pod {i} restarts its pod." for i in range(20)]
    texts.append("A PodDisruptionBudget limits voluntary disruptions for a pod.")
    with rls.bypass(), Session(engine, expire_on_commit=False) as s:
        s.add(org); s.flush(); s.add(ws); s.flush(); s.add(doc); s.flush()
        s.add_all(Chunk(id=uuid.uuid4(), document_id=doc.id, workspace_id=ws.id, chunk_index=i, text=t)
                  for i, t in enumerate(texts))
        s.commit()
    try:
        with rls.as_org(org.id):
            hits = PostgresKeywordRetriever(engine).search("pod disruption budget poddisruptionbudget", 3,
                                                           {"workspace_id": str(ws.id)})
        assert hits[0].text.startswith("A PodDisruptionBudget")
    finally:
        with rls.bypass(), Session(engine) as s:
            s.execute(delete(Organization).where(Organization.id == org.id))
            s.commit()
