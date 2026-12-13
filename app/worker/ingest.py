"""Claims ingestion jobs from Postgres and indexes their documents, safely repeatable.

Claiming: one transaction selects the next due job with FOR UPDATE SKIP LOCKED (so
concurrent workers never take the same one), records this worker in `locked_by`
and sets a lease. A job whose lease has expired belonged to a worker that died
and is claimed again like a queued one.

Every attempt can run twice without harm:

- it first deletes any vectors and chunk rows an earlier attempt left behind;
- chunk ids are uuid5(document id, chunk index), so two attempts write the same
  Qdrant points rather than two sets;
- the final commit only succeeds while this worker still holds the job
  (`locked_by` matches). A worker that lost its lease rolls back and, if the
  document was deleted meanwhile, removes the vectors it wrote.

Postgres stays the source of truth: chunk rows are committed only after their
vectors are written, so a crash between the two leaves vectors without rows,
which the next attempt overwrites or the reconciler deletes; never rows without
vectors. Failures are retried with backoff (extraction errors are not: the file
will not change) and marked FAILED after `max_attempts`."""
from __future__ import annotations

import datetime as dt
import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import and_, delete, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.concurrency import run_in_threadpool

from app.db import rls
from app.ingestion.extract import ExtractionError, chunk_pages, extract, file_type
from app.integrations.qdrant.chunk_store import ChunkPoint
from app.models import Chunk, Document, DocumentBlob, IngestionJob
from app.models.enums import DocumentStatus, JobStatus

log = logging.getLogger(__name__)

BACKOFF_SECONDS = (10, 60, 300)     # after the 1st, 2nd and later failed attempts


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def chunk_id(document_id: uuid.UUID, index: int) -> uuid.UUID:
    return uuid.uuid5(document_id, str(index))


class LeaseLost(Exception):
    """Another worker took the job over, or the document was deleted."""


@dataclass
class Claimed:
    job_id: uuid.UUID
    document_id: uuid.UUID
    attempts: int
    max_attempts: int


@rls.bypassing   # works across tenants by design
async def claim(Session: async_sessionmaker[AsyncSession], worker_id: str, lease_seconds: int,
                now: dt.datetime | None = None) -> Claimed | None:
    now = now or utcnow()
    async with Session() as db:
        job = (await db.execute(
            select(IngestionJob)
            .where(or_(and_(IngestionJob.status == JobStatus.QUEUED, IngestionJob.run_after <= now),
                       and_(IngestionJob.status == JobStatus.RUNNING, IngestionJob.locked_until < now)))
            .order_by(IngestionJob.run_after)
            .limit(1)
            .with_for_update(skip_locked=True))).scalar_one_or_none()
        if job is None:
            return None
        job.status, job.locked_by = JobStatus.RUNNING, worker_id
        job.locked_until = now + dt.timedelta(seconds=lease_seconds)
        job.attempts = (job.attempts or 0) + 1
        claimed = Claimed(job.id, job.document_id, job.attempts, job.max_attempts)
        await db.commit()
        return claimed


async def renew(Session, job_id: uuid.UUID, worker_id: str, lease_seconds: int) -> None:
    async with Session() as db:
        res = await db.execute(update(IngestionJob).where(
            IngestionJob.id == job_id, IngestionJob.locked_by == worker_id,
            IngestionJob.status == JobStatus.RUNNING).values(
            locked_until=utcnow() + dt.timedelta(seconds=lease_seconds)))
        await db.commit()
        if res.rowcount != 1:
            raise LeaseLost()


@rls.bypassing   # works across tenants by design
async def process(Session, store, embedder, c: Claimed, worker_id: str, lease_seconds: int,
                  fault=None) -> str:
    """Index one claimed document. Returns 'indexed', 'retry', 'failed' or 'lost'.

    `fault(stage)` is a test hook called at each stage boundary; it may raise."""
    if c.attempts > c.max_attempts:
        # A worker died during the last allowed attempt.
        return await _give_up(Session, store, c, worker_id, "store",
                              "the worker stopped during the final attempt")
    stage = "start"
    try:
        async with Session() as db:
            doc = await db.get(Document, c.document_id)
            blob = await db.get(DocumentBlob, c.document_id)
            if doc is None:
                raise LeaseLost()
            if blob is None:
                raise ExtractionError("The uploaded file is no longer stored; upload it again.")
            filename, workspace_id = doc.filename, doc.workspace_id

            stage = "cleanup"            # whatever an earlier attempt left behind
            if fault: fault(stage)
            # Confirm the job is still ours before deleting anything: a worker that
            # stalled past its lease must not wipe the vectors of the one that took over.
            await renew(Session, c.job_id, worker_id, lease_seconds)
            await run_in_threadpool(store.delete_document, c.document_id)
            await db.execute(delete(Chunk).where(Chunk.document_id == c.document_id))

            stage = "extract"
            if fault: fault(stage)
            pages = await run_in_threadpool(extract, filename, blob.data)
            specs = chunk_pages(filename, pages)
            if not specs:
                raise ExtractionError("No extractable text.")

            stage = "embed"
            if fault: fault(stage)
            await renew(Session, c.job_id, worker_id, lease_seconds)
            vectors = await run_in_threadpool(embedder.embed, [s.text for s in specs])
            if len(vectors) != len(specs) or any(len(v) != store.dim for v in vectors):
                raise RuntimeError("embedder returned the wrong number or size of vectors")

            stage = "store"
            if fault: fault(stage)
            rows = [Chunk(id=chunk_id(c.document_id, s.chunk_index), document_id=c.document_id,
                          workspace_id=workspace_id, chunk_index=s.chunk_index, page_number=s.page_number,
                          section_title=(s.section_title or None) and s.section_title[:512],
                          char_start=s.char_start, char_end=s.char_end, text=s.text) for s in specs]
            db.add_all(rows)
            await db.flush()

            stage = "index"
            if fault: fault(stage)
            await run_in_threadpool(store.upsert, [
                ChunkPoint(id=r.id, vector=v, workspace_id=workspace_id, document_id=c.document_id,
                           chunk_index=r.chunk_index, text=r.text, page_number=r.page_number,
                           section_title=r.section_title, filename=filename)
                for r, v in zip(rows, vectors)])

            stage = "commit"
            if fault: fault(stage)
            owned = await db.execute(update(IngestionJob).where(
                IngestionJob.id == c.job_id, IngestionJob.locked_by == worker_id,
                IngestionJob.status == JobStatus.RUNNING).values(
                status=JobStatus.SUCCEEDED, stage="done", error=None, locked_until=None,
                finished_at=utcnow()))
            if owned.rowcount != 1:
                raise LeaseLost()
            doc.status, doc.chunk_count = DocumentStatus.INDEXED, len(rows)
            doc.vector_collection = store.collection
            doc.page_count = len(pages) if file_type(filename) == ".pdf" else None
            await db.execute(delete(DocumentBlob).where(DocumentBlob.document_id == c.document_id))
            await db.commit()
            return "indexed"
    except LeaseLost:
        await _after_lost(Session, store, c)
        return "lost"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:1000]
        if isinstance(exc, ExtractionError) or c.attempts >= c.max_attempts:
            return await _give_up(Session, store, c, worker_id, stage, error)
        return await _retry_later(Session, store, c, worker_id, stage, error)


async def _cleanup_vectors(store, document_id) -> str:
    try:
        await run_in_threadpool(store.delete_document, document_id)
        return ""
    except Exception:
        log.exception("vector cleanup failed for document %s", document_id)
        return " | vector cleanup failed; left for reconciliation"


async def _retry_later(Session, store, c: Claimed, worker_id: str, stage: str, error: str) -> str:
    """Requeue with backoff. The job is updated first, and vectors cleaned only if it was
    still ours; the run_after delay keeps another worker away while we clean."""
    delay = BACKOFF_SECONDS[min(c.attempts, len(BACKOFF_SECONDS)) - 1]
    async with Session() as db:
        res = await db.execute(update(IngestionJob).where(
            IngestionJob.id == c.job_id, IngestionJob.locked_by == worker_id,
            IngestionJob.status == JobStatus.RUNNING).values(
            status=JobStatus.QUEUED, stage=stage, error=error, locked_by=None, locked_until=None,
            run_after=utcnow() + dt.timedelta(seconds=delay)))
        await db.commit()
    if res.rowcount != 1:
        await _after_lost(Session, store, c)
        return "lost"
    await _note_cleanup(Session, store, c)
    log.warning("document %s failed at %s (attempt %d of %d), retrying in %ds: %s",
                c.document_id, stage, c.attempts, c.max_attempts, delay, error)
    return "retry"


async def _give_up(Session, store, c: Claimed, worker_id: str, stage: str, error: str) -> str:
    async with Session() as db:
        res = await db.execute(update(IngestionJob).where(
            IngestionJob.id == c.job_id, IngestionJob.locked_by == worker_id,
            IngestionJob.status == JobStatus.RUNNING).values(
            status=JobStatus.FAILED, stage=stage, error=error, locked_by=None, locked_until=None,
            finished_at=utcnow()))
        if res.rowcount == 1:
            await db.execute(update(Document).where(Document.id == c.document_id).values(
                status=DocumentStatus.FAILED))
        await db.commit()
    if res.rowcount != 1:
        await _after_lost(Session, store, c)
        return "lost"
    await _note_cleanup(Session, store, c)
    log.warning("document %s failed at %s after %d attempt(s): %s", c.document_id, stage, c.attempts, error)
    return "failed"


async def _note_cleanup(Session, store, c: Claimed) -> None:
    """Remove the failed attempt's vectors; if Qdrant refuses, say so on the job."""
    note = await _cleanup_vectors(store, c.document_id)
    if note:
        async with Session() as db:
            job = await db.get(IngestionJob, c.job_id)
            if job is not None:
                job.error = ((job.error or "") + note)[:1100]
                await db.commit()


async def _after_lost(Session, store, c: Claimed) -> None:
    """Another worker owns the job, or the document is gone. In the first case its
    vectors equal ours (same ids, same text), so leave them; in the second, remove them."""
    async with Session() as db:
        exists = await db.get(Document, c.document_id) is not None
    if not exists:
        await _cleanup_vectors(store, c.document_id)
    log.info("job %s for document %s was taken over or cancelled", c.job_id, c.document_id)
