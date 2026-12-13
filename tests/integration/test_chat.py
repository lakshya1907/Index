"""Workspace-scoped chat: auth, tenant scoping, streaming, and an offline upload-then-ask run."""
import json

import pytest
from qdrant_client import QdrantClient

from app.api.v1.providers import get_chunk_store, get_embedder, get_pipeline
from app.integrations.qdrant.chunk_store import QdrantChunkStore, StoreDenseRetriever
from app.main import app
from app.models.enums import Role
from app.rag.embedding import HashingEmbedder
from app.rag.generation.extractive import ExtractiveAnswerer
from app.rag.generation.schema import AnswerResult, Citation, RetrievalMeta
from app.rag.pipeline import RagPipeline
from app.rag.retrieval.base import HybridRetriever


class _FakePipeline:
    def __init__(self):
        self.calls = []

    def answer(self, question, **kw):
        self.calls.append(kw)
        return AnswerResult(
            answer="Escalate within 15 minutes.",
            citations=[Citation(chunk_id="c1", document_id="runbook", page_number=3, score=0.9)],
            retrieval=RetrievalMeta(mode=kw["mode"], top_k=kw["top_k"], candidates=1, reranked=True, latency_ms=2),
        )

    def stream(self, question, **kw):
        self.calls.append(kw)
        yield {"type": "sources", "data": {"sources": [{"n": 1, "chunk_id": "c1"}]}}
        for t in ["Escalate ", "in 15m [1]"]:
            yield {"type": "token", "data": {"text": t}}
        yield {"type": "done", "data": {"evidence_sufficient": True, "citations": [{"n": 1, "chunk_id": "c1"}]}}


def _register(client, email, org):
    return client.post("/api/v1/auth/register", json={
        "email": email, "password": "supersecret", "full_name": "u", "organization_name": org,
    }).json()["data"]


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


def _workspace(client, tok, slug):
    org = client.get("/api/v1/organizations", headers=_h(tok)).json()["data"][0]["id"]
    ws = client.post(f"/api/v1/organizations/{org}/workspaces", json={"name": slug, "slug": slug},
                     headers=_h(tok)).json()["data"]["id"]
    return org, ws


@pytest.fixture
def tenant(client):
    owner = _register(client, "u@index.io", "Acme")
    org, ws = _workspace(client, owner["access_token"], "handbook")
    return {"tok": owner["access_token"], "org": org, "ws": ws,
            "base": f"/api/v1/organizations/{org}/workspaces/{ws}"}


@pytest.fixture
def fake():
    pipe = _FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: pipe
    yield pipe
    app.dependency_overrides.pop(get_pipeline, None)


def test_chat_requires_auth(client, tenant):
    assert client.post(f"{tenant['base']}/chat", json={"question": "hi"}).status_code == 401


def test_chat_is_filtered_to_the_workspace_and_open_to_viewers(client, tenant, fake, add_membership):
    viewer = _register(client, "v@index.io", "Other")
    add_membership(viewer["user"]["id"], tenant["org"], Role.VIEWER)
    r = client.post(f"{tenant['base']}/chat", json={"question": "P1 escalation?", "top_k": 3},
                    headers=_h(viewer["access_token"]))
    assert r.status_code == 200, r.text
    assert "15 minutes" in r.json()["data"]["answer"]
    assert fake.calls[0]["filters"] == {"workspace_id": tenant["ws"]}
    assert fake.calls[0]["top_k"] == 3 and fake.calls[0]["candidate_k"] >= 3


def test_other_tenants_cannot_ask(client, tenant, fake):
    outsider = _register(client, "o@evil.io", "Evil")
    r = client.post(f"{tenant['base']}/chat", json={"question": "secrets?"}, headers=_h(outsider["access_token"]))
    assert r.status_code == 404 and fake.calls == []
    # Their own workspace id under our org is not found either.
    _, their_ws = _workspace(client, outsider["access_token"], "theirs")
    r = client.post(f"/api/v1/organizations/{tenant['org']}/workspaces/{their_ws}/chat",
                    json={"question": "x"}, headers=_h(tenant["tok"]))
    assert r.status_code == 404 and fake.calls == []


def test_chat_stream_emits_sse_events(client, tenant, fake):
    r = client.post(f"{tenant['base']}/chat/stream", json={"question": "P1 escalation?"}, headers=_h(tenant["tok"]))
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    for event in ("sources", "token", "done"):
        assert f"event: {event}" in r.text
    assert fake.calls[0]["filters"] == {"workspace_id": tenant["ws"]}


def test_chat_stream_reports_failures_in_band(client, tenant):
    class _Boom:
        def stream(self, question, **kw):
            yield {"type": "sources", "data": {"sources": []}}
            raise RuntimeError("llm down")
    app.dependency_overrides[get_pipeline] = lambda: _Boom()
    try:
        r = client.post(f"{tenant['base']}/chat/stream", json={"question": "x"}, headers=_h(tenant["tok"]))
        assert "event: error" in r.text and "llm down" not in r.text
    finally:
        app.dependency_overrides.pop(get_pipeline, None)


def _events(body: str) -> list[tuple[str, dict]]:
    out = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_upload_then_ask_cites_only_this_workspace(client, tenant, drain):
    """Offline end to end: real upload path, in-memory Qdrant, dense retrieval, extractive answers."""
    store = QdrantChunkStore(QdrantClient(":memory:"), "e2e", 256)
    emb = HashingEmbedder(256)
    pipe = RagPipeline(HybridRetriever(dense=StoreDenseRetriever(store, emb), sparse=None), ExtractiveAnswerer())
    app.dependency_overrides.update({get_chunk_store: lambda: store, get_embedder: lambda: emb,
                                     get_pipeline: lambda: pipe})
    try:
        up = client.post(f"{tenant['base']}/documents", headers=_h(tenant["tok"]), files={"file": (
            "handbook.md", b"# Remote\nRemote staff receive a home-office stipend of 500 euros.\n")})
        assert up.status_code == 202, up.text
        # Another tenant uploads a near-identical document with a different number.
        other = _register(client, "o@other.io", "Other")
        o_org, o_ws = _workspace(client, other["access_token"], "theirs")
        up2 = client.post(f"/api/v1/organizations/{o_org}/workspaces/{o_ws}/documents",
                          headers=_h(other["access_token"]), files={"file": (
                              "secret.md", b"# Remote\nRemote staff receive a home-office stipend of 9999 euros.\n")})
        assert up2.status_code == 202
        assert drain() == ["indexed", "indexed"]

        r = client.post(f"{tenant['base']}/chat", json={"question": "home-office stipend for remote staff",
                                                        "mode": "dense"}, headers=_h(tenant["tok"]))
        data = r.json()["data"]
        assert "500 euros" in data["answer"] and "9999" not in data["answer"]
        assert data["citations"] and all(c["filename"] == "handbook.md" for c in data["citations"])

        r = client.post(f"{tenant['base']}/chat/stream", json={"question": "home-office stipend",
                                                               "mode": "dense"}, headers=_h(tenant["tok"]))
        events = _events(r.text)
        sources = events[0][1]["sources"]
        assert events[0][0] == "sources" and {s["filename"] for s in sources} == {"handbook.md"}
        assert "9999" not in r.text
        done = events[-1]
        assert done[0] == "done" and done[1]["evidence_sufficient"] is True
        assert done[1]["citations"][0]["filename"] == "handbook.md"
    finally:
        for dep in (get_chunk_store, get_embedder, get_pipeline):
            app.dependency_overrides.pop(dep, None)
