"""Row-level security: the database itself keeps tenants apart, under the API's checks.

The tests act as a buggy query would: a missing filter, a wrong id, a write into
another tenant's workspace. Needs Postgres at `alembic upgrade head`:

    INDEX_TEST_DATABASE_URL=postgresql+psycopg://user@host:5432/db pytest tests/integration/test_rls_postgres.py

Skipped when the variable is unset; CI sets it."""
import asyncio
import json
import os
import uuid

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, delete, func, select, text, update
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session
from sqlalchemy.orm import Session as SyncSession

from sqlalchemy.pool import NullPool

from app.api.v1.providers import get_chunk_store, get_embedder, get_pipeline
from app.db import rls
from app.db.session import get_db
from app.integrations.qdrant.chunk_store import QdrantChunkStore, StoreDenseRetriever
from app.main import app
from app.models import (Chunk, Document, DocumentBlob, EvaluationDataset, EvaluationItem, EvaluationResult,
                        EvaluationRun, IngestionJob, Membership, Organization, User, Workspace)
from app.models.enums import DocumentStatus, JobStatus
from app.rag.embedding import HashingEmbedder
from app.rag.generation.extractive import ExtractiveAnswerer
from app.rag.pipeline import RagPipeline
from app.rag.retrieval.base import HybridRetriever
from app.rag.retrieval.postgres_keyword import PostgresKeywordRetriever
from app.worker.runner import Worker

URL = os.environ.get("INDEX_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="INDEX_TEST_DATABASE_URL not set")

TENANT_MODELS = [Workspace, Document, Chunk, IngestionJob, DocumentBlob, EvaluationDataset, EvaluationItem,
                 EvaluationRun, EvaluationResult]


@pytest.fixture(scope="module")
def engine():
    eng = create_engine(URL)
    yield eng
    eng.dispose()


def _tenant(name: str, secret: str) -> dict:
    """One organisation with a row in every tenant table."""
    org = Organization(id=uuid.uuid4(), name=name, slug=f"rls-{uuid.uuid4().hex[:8]}")
    ws = Workspace(id=uuid.uuid4(), organization_id=org.id, name="W", slug="w")
    doc = Document(id=uuid.uuid4(), workspace_id=ws.id, filename=f"{name}.md", content_hash=uuid.uuid4().hex,
                   size_bytes=1, chunk_count=1, status=DocumentStatus.INDEXED)
    chunk = Chunk(id=uuid.uuid4(), document_id=doc.id, workspace_id=ws.id, chunk_index=0,
                  text=f"Remote employees receive a stipend of {secret} euros.")
    ds = EvaluationDataset(id=uuid.uuid4(), workspace_id=ws.id, name="d")
    item = EvaluationItem(id=uuid.uuid4(), dataset_id=ds.id, question="q?")
    run = EvaluationRun(id=uuid.uuid4(), dataset_id=ds.id)
    rows = [[org], [ws], [doc], [chunk, ds,
            IngestionJob(document_id=doc.id, status=JobStatus.SUCCEEDED, attempts=1),
            DocumentBlob(document_id=doc.id, data=b"x")], [item, run],
            [EvaluationResult(run_id=run.id, item_id=item.id)]]
    return {"org": org.id, "ws": ws.id, "doc": doc.id, "chunk": chunk.id, "rows": rows}


@pytest.fixture
def two_orgs(engine):
    a, b = _tenant("acme", "500"), _tenant("globex", "9999")
    with rls.bypass(), Session(engine) as s:
        for t in (a, b):
            for layer in t["rows"]:
                s.add_all(layer)
                s.flush()
        s.commit()
    yield a, b
    with rls.bypass(), Session(engine) as s:
        s.execute(delete(Organization).where(Organization.id.in_([a["org"], b["org"]])))   # cascades
        s.commit()


def _count(s, model) -> int:
    return s.execute(select(func.count()).select_from(model)).scalar_one()


def test_an_org_sees_only_its_own_rows(engine, two_orgs):
    a, b = two_orgs
    with rls.as_org(a["org"]), Session(engine) as s:
        # no WHERE clause at all: the bug RLS is there to catch
        assert {m.__tablename__: _count(s, m) for m in TENANT_MODELS} == {m.__tablename__: 1 for m in TENANT_MODELS}
        assert s.get(Document, a["doc"]) is not None
        assert s.get(Document, b["doc"]) is None              # right id, wrong tenant
        texts = s.execute(select(Chunk.text)).scalars().all()
        assert texts == ["Remote employees receive a stipend of 500 euros."]


def test_nothing_is_visible_without_a_scope(engine, two_orgs):
    with Session(engine) as s:
        assert all(_count(s, m) == 0 for m in TENANT_MODELS)


def test_the_policies_hold_for_a_superuser_login(engine, two_orgs):
    """RLS ignores superusers and table owners. Each transaction switches to the
    index_app role, so the policies apply whatever the login role is."""
    a, _ = two_orgs
    with rls.as_org(a["org"]), Session(engine) as s:
        assert s.execute(text("SELECT current_user")).scalar_one() == rls.APP_ROLE
        assert _count(s, Workspace) == 1


def test_writes_into_another_org_are_refused(engine, two_orgs):
    a, b = two_orgs
    with rls.as_org(a["org"]):
        with Session(engine) as s, pytest.raises(ProgrammingError, match="row-level security"):
            s.add(Document(workspace_id=b["ws"], filename="planted.md", content_hash=uuid.uuid4().hex,
                           size_bytes=1, chunk_count=0, status=DocumentStatus.INDEXED))
            s.flush()
        with Session(engine) as s, pytest.raises(ProgrammingError, match="row-level security"):
            s.execute(update(Document).where(Document.id == a["doc"]).values(workspace_id=b["ws"]))
        with Session(engine) as s:
            assert s.execute(update(Chunk).where(Chunk.id == b["chunk"]).values(text="gone")).rowcount == 0
            assert s.execute(delete(Document).where(Document.id == b["doc"])).rowcount == 0
            s.commit()
    with rls.bypass(), Session(engine) as s:
        assert s.get(Document, b["doc"]) is not None
        assert "9999" in s.get(Chunk, b["chunk"]).text


def test_scope_carries_over_a_commit(engine, two_orgs):
    a, _ = two_orgs
    with rls.as_org(a["org"]), Session(engine) as s:
        assert _count(s, Document) == 1
        s.commit()                                            # the next transaction is set up again
        assert _count(s, Document) == 1


def test_keyword_search_with_the_wrong_workspace_finds_nothing(engine, two_orgs):
    a, b = two_orgs
    r = PostgresKeywordRetriever(engine)
    with rls.as_org(a["org"]):
        assert [h.text for h in r.search("stipend", 5, {"workspace_id": str(a["ws"])})]
        assert r.search("stipend", 5, {"workspace_id": str(b["ws"])}) == []   # a filter bug, caught


# --- the whole API on Postgres: every route runs under the policies ---------------------

@pytest.fixture
def pg_api(engine):
    async_url = URL.replace("+psycopg", "+asyncpg")
    # NullPool: TestClient serves requests on its own event loop
    Session = async_sessionmaker(create_async_engine(async_url, poolclass=NullPool), expire_on_commit=False)

    async def _db():
        async with Session() as s:
            yield s

    store, emb = QdrantChunkStore(QdrantClient(":memory:"), "rls", 256), HashingEmbedder(256)
    pipe = RagPipeline(HybridRetriever(dense=StoreDenseRetriever(store, emb),
                                       sparse=PostgresKeywordRetriever(engine)), ExtractiveAnswerer())
    app.dependency_overrides.update({get_db: _db, get_chunk_store: lambda: store, get_embedder: lambda: emb,
                                     get_pipeline: lambda: pipe})
    emails = []

    def drain():
        W = async_sessionmaker(create_async_engine(async_url, poolclass=NullPool), expire_on_commit=False)
        return asyncio.run(Worker(W, store, emb, worker_id="rls-test").drain())

    with TestClient(app) as c:
        yield c, emails, drain
    app.dependency_overrides.clear()
    with rls.bypass(), SyncSession(engine) as s:
        users = s.execute(select(User.id).where(User.email.in_(emails))).scalars().all()
        orgs = s.execute(select(Membership.organization_id).where(Membership.user_id.in_(users))).scalars().all()
        s.execute(delete(Organization).where(Organization.id.in_(orgs)))     # cascades to tenant rows
        s.execute(delete(User).where(User.id.in_(users)))
        s.commit()


def _register(c, emails, name):
    email = f"{name}-{uuid.uuid4().hex[:8]}@rls-test.io"
    emails.append(email)
    tok = c.post("/api/v1/auth/register", json={"email": email, "password": "a-long-password",
                                                "full_name": name, "organization_name": name}).json()["data"]
    h = {"Authorization": f"Bearer {tok['access_token']}"}
    org = c.get("/api/v1/organizations", headers=h).json()["data"][0]["id"]
    ws = c.get(f"/api/v1/organizations/{org}/workspaces", headers=h).json()["data"][0]["id"]
    return h, f"/api/v1/organizations/{org}/workspaces/{ws}"


def test_every_route_works_under_the_policies(pg_api):
    c, emails, drain = pg_api
    ha, a = _register(c, emails, "acme")
    hb, b = _register(c, emails, "globex")
    up = c.post(f"{a}/documents", headers=ha, files={"file": (
        "handbook.md", b"# Remote\nRemote staff receive a home-office stipend of 500 euros.\n")})
    assert up.status_code == 202, up.text
    assert c.post(f"{b}/documents", headers=hb, files={"file": (
        "secret.md", b"# Remote\nRemote staff receive a home-office stipend of 9999 euros.\n")}).status_code == 202
    assert drain() == ["indexed", "indexed"]                   # the worker sees every tenant

    docs = c.get(f"{a}/documents", headers=ha).json()["data"]
    assert [d["filename"] for d in docs] == ["handbook.md"] and docs[0]["status"] == "indexed"
    assert c.get(f"{a}/documents/{docs[0]['id']}", headers=ha).status_code == 200

    # keyword-only search runs in a threadpool: the tenant scope has to follow it there
    r = c.post(f"{a}/chat", headers=ha, json={"question": "home-office stipend", "mode": "sparse"})
    data = r.json()["data"]
    assert "500 euros" in data["answer"] and "9999" not in r.text
    assert data["citations"] and {x["filename"] for x in data["citations"]} == {"handbook.md"}
    r = c.post(f"{a}/chat/stream", headers=ha, json={"question": "home-office stipend", "mode": "sparse"})
    first = json.loads(r.text.split("\n\n")[0].split("data: ", 1)[1])
    assert {s["filename"] for s in first["sources"]} == {"handbook.md"} and "9999" not in r.text

    ds = c.post(f"{a}/evaluations/datasets", headers=ha, json={"name": "smoke", "items": [
        {"question": "How big is the stipend?", "relevant_refs": [
            {"filename": "handbook.md", "quote": "home-office stipend of 500"}]}]})
    assert ds.status_code == 201, ds.text
    run = c.post(f"{a}/evaluations/datasets/{ds.json()['data']['id']}/runs", headers=ha,
                 json={"mode": "sparse", "top_k": 5})
    assert run.status_code in (200, 201), run.text
    assert run.json()["data"]["status"] == "completed"

    assert c.delete(f"{a}/documents/{docs[0]['id']}", headers=ha).status_code == 204
    assert c.get(f"{a}/documents", headers=ha).json()["data"] == []
    assert [d["filename"] for d in c.get(f"{b}/documents", headers=hb).json()["data"]] == ["secret.md"]
