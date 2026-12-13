"""Claiming on a real Postgres: concurrent workers never take the same job.

SQLite has no row locks, so this needs Postgres at `alembic upgrade head`:

    INDEX_TEST_DATABASE_URL=postgresql+psycopg://user@host:5432/db pytest tests/integration/test_worker_postgres.py

Skipped when the variable is unset; CI sets it."""
import asyncio
import os
import uuid

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db import rls
from app.models import Document, DocumentBlob, IngestionJob, Organization, Workspace
from app.models.enums import DocumentStatus, JobStatus
from app.worker import ingest

URL = os.environ.get("INDEX_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="INDEX_TEST_DATABASE_URL not set")


async def _scenario(n_jobs: int, n_workers: int):
    engine = create_async_engine(URL.replace("+psycopg", "+asyncpg"), pool_size=n_workers + 2)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    org = Organization(id=uuid.uuid4(), name="W", slug=f"w-{uuid.uuid4().hex[:8]}")
    ws = Workspace(id=uuid.uuid4(), organization_id=org.id, name="W", slug="w")
    with rls.bypass():
        await _seed(Session, org, ws, n_jobs)
    try:
        claims = await asyncio.gather(*[ingest.claim(Session, f"w{i}", 60) for i in range(n_workers)])
        return [c for c in claims if c is not None]
    finally:
        with rls.bypass():
            async with Session() as s:
                await s.execute(delete(Organization).where(Organization.id == org.id))   # cascades
                await s.commit()
        await engine.dispose()


async def _seed(Session, org, ws, n_jobs):
    async with Session() as s:
        s.add(org)
        await s.flush()
        s.add(ws)
        await s.flush()
        for i in range(n_jobs):
            d = Document(id=uuid.uuid4(), workspace_id=ws.id, filename=f"{i}.md", content_hash=uuid.uuid4().hex,
                         size_bytes=1, chunk_count=0, status=DocumentStatus.PROCESSING)
            s.add(d)
            await s.flush()
            s.add_all([DocumentBlob(document_id=d.id, data=b"x"),
                       IngestionJob(document_id=d.id, status=JobStatus.QUEUED, attempts=0, max_attempts=3,
                                    run_after=ingest.utcnow())])
        await s.commit()


def test_concurrent_claims_take_different_jobs():
    got = asyncio.run(_scenario(n_jobs=5, n_workers=5))
    assert len(got) == 5 and len({c.job_id for c in got}) == 5   # each worker got its own job


def test_one_job_goes_to_exactly_one_worker():
    got = asyncio.run(_scenario(n_jobs=1, n_workers=6))
    assert len(got) == 1
