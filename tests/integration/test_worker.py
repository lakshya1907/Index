"""Crash tests for the ingestion worker: whatever point a worker dies at, another
worker or the reconciler brings Postgres and Qdrant back into agreement.

A "crash" raises a BaseException from inside the worker (the test hook in
app.worker.ingest.process), which the worker does not catch, so nothing after
that point runs: no rollback handling, no cleanup, the lease left in place.
That is what a killed process leaves behind."""
import asyncio
import datetime
import uuid

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import select

from app.api.v1.providers import get_chunk_store, get_embedder
from app.integrations.qdrant.chunk_store import ChunkPoint, QdrantChunkStore
from app.main import app
from app.models import Chunk, Document, IngestionJob
from app.models.enums import DocumentStatus, JobStatus
from app.rag.embedding import HashingEmbedder
from app.worker import ingest
from app.worker.reconcile import reconcile

DOC = (b"# Remote work\nRemote employees receive a home-office stipend of 500 euros per year.\n"
       b"# Leave\nEveryone gets 25 days of paid annual leave, accrued monthly.\n")
LEASE = 60


class Crash(BaseException):
    """The process died."""


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def env(client):
    store = QdrantChunkStore(QdrantClient(":memory:"), "crash", 256)
    emb = HashingEmbedder(256)
    app.dependency_overrides.update({get_chunk_store: lambda: store, get_embedder: lambda: emb})
    tok = client.post("/api/v1/auth/register", json={"email": "o@a.io", "password": "supersecret",
                                                      "full_name": "x", "organization_name": "A"}).json()["data"]
    tok = tok["access_token"]
    org = client.get("/api/v1/organizations", headers=_h(tok)).json()["data"][0]["id"]
    ws = client.post(f"/api/v1/organizations/{org}/workspaces", json={"name": "D", "slug": "d"},
                     headers=_h(tok)).json()["data"]["id"]
    base = f"/api/v1/organizations/{org}/workspaces/{ws}/documents"
    yield {"store": store, "emb": emb, "tok": tok, "base": base, "ws": ws}
    app.dependency_overrides.pop(get_chunk_store, None)
    app.dependency_overrides.pop(get_embedder, None)


def _upload(client, env, data=DOC, name="handbook.md"):
    r = client.post(env["base"], files={"file": (name, data)}, headers=_h(env["tok"]))
    assert r.status_code == 202, r.text
    return uuid.UUID(r.json()["data"]["id"])


def _at(seconds):
    return datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)


def _claim(Session, worker, now=None):
    return asyncio.run(ingest.claim(Session, worker, LEASE, now=now))


def _process(Session, env, c, worker, fault=None):
    return asyncio.run(ingest.process(Session, env["store"], env["emb"], c, worker, LEASE, fault=fault))


def _crash_at(stage):
    def fault(s):
        if s == stage:
            raise Crash(stage)
    return fault


def _state(Session, doc_id):
    async def _run():
        async with Session() as s:
            doc = await s.get(Document, doc_id)
            job = (await s.execute(select(IngestionJob).where(IngestionJob.document_id == doc_id))).scalar_one_or_none()
            ids = set((await s.execute(select(Chunk.id).where(Chunk.document_id == doc_id))).scalars())
            return doc, job, ids
    return asyncio.run(_run())


def _point_ids(store, doc_id):
    points, _ = store.client.scroll(store.collection, limit=1000, with_payload=True, with_vectors=False)
    return {uuid.UUID(str(p.id)) for p in points if p.payload["document_id"] == str(doc_id)}


def assert_consistent(Session, store, doc_id):
    """The invariant: an indexed document has exactly one vector per chunk row, with the
    same ids; any other document has no chunk rows (and, once settled, no vectors)."""
    doc, job, rows = _state(Session, doc_id)
    points = _point_ids(store, doc_id)
    if doc is not None and doc.status == DocumentStatus.INDEXED:
        assert rows and rows == points and doc.chunk_count == len(rows)
        assert job.status == JobStatus.SUCCEEDED and job.locked_until is None
    else:
        assert not rows


@pytest.mark.parametrize("stage", ["cleanup", "extract", "embed", "store", "index", "commit"])
def test_worker_dies_at_any_stage_and_another_finishes_the_job(client, env, Session, stage):
    doc_id = _upload(client, env)
    a = _claim(Session, "worker-a")
    with pytest.raises(Crash):
        _process(Session, env, a, "worker-a", fault=_crash_at(stage))

    doc, job, rows = _state(Session, doc_id)
    assert job.status == JobStatus.RUNNING and job.locked_by == "worker-a"
    assert not rows                                    # never rows without vectors
    assert _claim(Session, "worker-b") is None         # the lease still protects it

    b = _claim(Session, "worker-b", now=_at(LEASE + 1))   # lease expired: worker-a is gone
    assert b is not None and b.attempts == 2
    assert _process(Session, env, b, "worker-b") == "indexed"
    assert_consistent(Session, env["store"], doc_id)
    assert len(_point_ids(env["store"], doc_id)) == 2   # no duplicates from the dead attempt


def test_vectors_left_by_a_crash_are_overwritten_not_duplicated(client, env, Session):
    doc_id = _upload(client, env)
    a = _claim(Session, "worker-a")
    with pytest.raises(Crash):
        _process(Session, env, a, "worker-a", fault=_crash_at("commit"))
    left = _point_ids(env["store"], doc_id)
    assert len(left) == 2                              # vectors written, rows not committed

    b = _claim(Session, "worker-b", now=_at(LEASE + 1))
    assert _process(Session, env, b, "worker-b") == "indexed"
    _, _, rows = _state(Session, doc_id)
    assert rows == left == _point_ids(env["store"], doc_id)   # same deterministic ids


def test_a_worker_that_lost_its_lease_cannot_overwrite_the_result(client, env, Session):
    doc_id = _upload(client, env)
    slow = _claim(Session, "slow")
    fast = _claim(Session, "fast", now=_at(LEASE + 1))     # took over after slow's lease ran out
    assert _process(Session, env, fast, "fast") == "indexed"

    assert _process(Session, env, slow, "slow") == "lost"   # its commit is refused
    doc, job, _ = _state(Session, doc_id)
    assert doc.status == DocumentStatus.INDEXED and job.status == JobStatus.SUCCEEDED
    assert_consistent(Session, env["store"], doc_id)


def test_document_deleted_before_the_worker_runs(client, env, Session):
    doc_id = _upload(client, env)
    c = _claim(Session, "w")
    assert client.delete(f"{env['base']}/{doc_id}", headers=_h(env["tok"])).status_code == 204
    assert _process(Session, env, c, "w") == "lost"
    assert env["store"].count() == 0


def test_death_during_the_final_attempt_fails_the_job(client, env, Session):
    doc_id = _upload(client, env)
    for i, worker in enumerate(["w1", "w2", "w3"]):
        c = _claim(Session, worker, now=_at(i * (LEASE + 1)))
        with pytest.raises(Crash):
            _process(Session, env, c, worker, fault=_crash_at("commit"))
    assert len(_point_ids(env["store"], doc_id)) == 2

    c = _claim(Session, "w4", now=_at(3 * (LEASE + 1)))
    assert c.attempts == 4
    assert _process(Session, env, c, "w4") == "failed"
    doc, job, rows = _state(Session, doc_id)
    assert doc.status == DocumentStatus.FAILED and "final attempt" in job.error
    assert not rows and not _point_ids(env["store"], doc_id)


def test_reconciler_fails_abandoned_final_attempts(client, env, Session):
    doc_id = _upload(client, env)
    for i, worker in enumerate(["w1", "w2", "w3"]):
        c = _claim(Session, worker, now=_at(i * (LEASE + 1)))
        with pytest.raises(Crash):
            _process(Session, env, c, worker, fault=_crash_at("commit"))

    report = asyncio.run(reconcile(Session, env["store"], env["emb"], now=_at(4 * (LEASE + 1))))
    assert report["jobs_failed"] == 1 and report["orphans_deleted"] == 2
    doc, job, _ = _state(Session, doc_id)
    assert doc.status == DocumentStatus.FAILED and job.status == JobStatus.FAILED
    assert env["store"].count() == 0


def test_reconciler_removes_orphans_and_repairs_drift(client, env, Session, drain):
    keep = _upload(client, env)
    assert drain() == ["indexed"]
    store = env["store"]

    # An orphan: vectors for a document Postgres has never heard of.
    ghost = uuid.uuid4()
    store.upsert([ChunkPoint(id=uuid.uuid4(), vector=env["emb"].embed(["x"])[0], workspace_id=uuid.UUID(env["ws"]),
                             document_id=ghost, chunk_index=0, text="x")])
    # Drift: one of an indexed document's vectors went missing.
    lost = next(iter(_point_ids(store, keep)))
    store.client.delete(store.collection, points_selector=[str(lost)], wait=True)
    # In flight: a queued document's stray vector must be left to its worker.
    busy = _upload(client, env, data=b"# Other\nSomething else entirely.\n", name="other.md")
    store.upsert([ChunkPoint(id=ingest.chunk_id(busy, 0), vector=env["emb"].embed(["y"])[0],
                             workspace_id=uuid.UUID(env["ws"]), document_id=busy, chunk_index=0, text="y")])

    dry = asyncio.run(reconcile(Session, store, env["emb"], fix=False))
    assert dry["mismatched"] == [{"document_id": str(keep), "chunks": 2, "vectors": 1}]
    assert dry["orphans_deleted"] == 1 and dry["documents_repaired"] == 0
    assert len(_point_ids(store, keep)) == 1 and _point_ids(store, ghost)   # a dry run changes nothing

    auto = asyncio.run(reconcile(Session, store, env["emb"]))     # what the worker loop runs
    assert auto["orphans_deleted"] == 1 and auto["documents_repaired"] == 0 and len(auto["mismatched"]) == 1
    assert not _point_ids(store, ghost) and len(_point_ids(store, keep)) == 1   # no re-embedding unasked

    report = asyncio.run(reconcile(Session, store, env["emb"], repair_drift=True))
    assert report["documents_repaired"] == 1
    assert not _point_ids(store, ghost)
    assert_consistent(Session, store, keep)
    assert len(_point_ids(store, busy)) == 1            # untouched

    assert drain() == ["indexed"]
    assert_consistent(Session, store, busy)
    again = asyncio.run(reconcile(Session, store, env["emb"], repair_drift=True))
    assert again == {"jobs_failed": 0, "orphans_deleted": 0, "documents_repaired": 0, "documents_adopted": 0,
                     "mismatched": [], "refused": None}


def _indexed_doc(Session, ws, collection):
    async def _run():
        async with Session() as s:
            d = Document(workspace_id=uuid.UUID(ws), filename="elsewhere.md", content_hash=uuid.uuid4().hex,
                         size_bytes=1, chunk_count=3, status=DocumentStatus.INDEXED, vector_collection=collection)
            s.add(d)
            await s.commit()
            return d.id
    return asyncio.run(_run())


def test_reconciler_leaves_documents_from_other_collections_alone(client, env, Session):
    """Workspaces indexed with another embedder (or by a benchmark) keep their vectors in
    another collection. Their absence here is not drift and must not be 'repaired'."""
    other = _indexed_doc(Session, env["ws"], "some_other_collection")
    legacy = _indexed_doc(Session, env["ws"], None)       # indexed before the column existed
    report = asyncio.run(reconcile(Session, env["store"], env["emb"], repair_drift=True))
    assert report["mismatched"] == [] and report["documents_repaired"] == 0
    assert env["store"].count() == 0
    assert _state(Session, other)[0].vector_collection == "some_other_collection"
    assert _state(Session, legacy)[0].vector_collection is None


def test_legacy_document_with_vectors_here_is_adopted(client, env, Session):
    legacy = _indexed_doc(Session, env["ws"], None)
    env["store"].upsert([ChunkPoint(id=uuid.uuid4(), vector=env["emb"].embed([str(i)])[0],
                                    workspace_id=uuid.UUID(env["ws"]), document_id=legacy, chunk_index=i,
                                    text=str(i)) for i in range(3)])
    report = asyncio.run(reconcile(Session, env["store"], env["emb"]))
    assert report["documents_adopted"] == 1 and report["mismatched"] == []
    assert _state(Session, legacy)[0].vector_collection == env["store"].collection


def test_brake_refuses_to_delete_most_of_a_collection(client, env, Session):
    """Vectors from a database this one has never seen: probably the wrong deployment."""
    ws = uuid.uuid4()
    env["store"].upsert([ChunkPoint(id=uuid.uuid4(), vector=env["emb"].embed([str(i)])[0], workspace_id=ws,
                                    document_id=uuid.uuid4(), chunk_index=0, text=str(i)) for i in range(60)])
    report = asyncio.run(reconcile(Session, env["store"], env["emb"]))
    assert report["refused"] and report["orphans_deleted"] == 0
    assert env["store"].count() == 60
