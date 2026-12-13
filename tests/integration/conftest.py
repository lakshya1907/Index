"""Integration test harness: a fresh in-memory async SQLite DB per test, with
the app's get_db dependency overridden to use it."""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.db.session import get_db
from app.main import app
from app.models import Base


async def _init(engine):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


@pytest.fixture
def engine():
    eng = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    asyncio.run(_init(eng))
    yield eng
    asyncio.run(eng.dispose())


@pytest.fixture
def Session(engine):
    return async_sessionmaker(engine, expire_on_commit=False)


@pytest.fixture
def client(Session):
    async def _override():
        async with Session() as s:
            yield s

    app.dependency_overrides[get_db] = _override
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def add_membership(Session):
    """Seed a membership directly (there is no invite endpoint yet)."""
    from app.models import Membership
    from app.models.enums import Role

    def _add(user_id: str, org_id: str, role: Role):
        async def _run():
            async with Session() as s:
                import uuid
                s.add(Membership(user_id=uuid.UUID(user_id), organization_id=uuid.UUID(org_id), role=role))
                await s.commit()
        asyncio.run(_run())

    return _add


@pytest.fixture
def drain(Session):
    """Run the ingestion worker until no job is due, with the store and embedder the
    test installed as dependency overrides. Returns each job's outcome."""
    from app.api.v1.providers import get_chunk_store, get_embedder
    from app.worker.runner import Worker

    def _drain(now=None):
        store = app.dependency_overrides[get_chunk_store]()
        embedder = app.dependency_overrides[get_embedder]()
        return asyncio.run(Worker(Session, store, embedder, worker_id="test-worker").drain(now=now))

    return _drain
