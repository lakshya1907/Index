"""Finds and fixes disagreements between Postgres (the source of truth) and Qdrant.

The worker never leaves chunk rows without vectors, but a crash or a failed
cleanup can leave vectors behind, and a Qdrant outage during a delete can too.
A pass looks only at the store's own collection and:

1. fails jobs whose worker died during their final attempt (expired lease and no
   attempts left); jobs with attempts left are simply claimed again by a worker;
2. deletes vectors whose document no longer exists or failed ("orphans");
3. finds indexed documents whose point count differs from their chunk count
   ("drift") and, only when asked (`repair_drift`), re-writes their vectors from
   the chunk text in Postgres. Re-embedding costs API calls, so the automatic pass
   in the worker loop reports drift and leaves repair to
   `python -m app.worker reconcile --repair`.

Only documents whose vectors belong in this collection are checked for drift:
those the worker indexed here (`vector_collection`). A document indexed before
that column existed is adopted if its vectors are found here; otherwise it lives
elsewhere (another embedder, a benchmark) and is left alone.

Safety brake: if the orphans would be most of the collection, the database and
the collection probably belong to different deployments (a local database
pointed at the production Qdrant, say). Nothing is deleted and the pass reports
`refused` instead.

Documents with a queued or running job are skipped: their worker owns them."""
from __future__ import annotations

import datetime as dt
import logging
import uuid

from sqlalchemy import select, update
from starlette.concurrency import run_in_threadpool

from app.db import rls
from app.integrations.qdrant.chunk_store import ChunkPoint
from app.models import Chunk, Document, IngestionJob
from app.models.enums import DocumentStatus, JobStatus
from app.worker.ingest import utcnow

log = logging.getLogger(__name__)

ORPHAN_BRAKE_SHARE = 0.2      # refuse to delete more than this share of the collection...
ORPHAN_BRAKE_MIN = 50         # ...once at least this many points would go


@rls.bypassing   # works across tenants by design
async def reconcile(Session, store, embedder, *, fix: bool = True, repair_drift: bool = False,
                    now: dt.datetime | None = None) -> dict:
    """One pass. With fix=False (a dry run) nothing changes and the counts mean
    "found", not "fixed". repair_drift re-embeds drifted documents (API calls)."""
    now = now or utcnow()
    report = {"jobs_failed": 0, "orphans_deleted": 0, "documents_repaired": 0, "documents_adopted": 0,
              "mismatched": [], "refused": None}
    async with Session() as db:
        dead = (await db.execute(select(IngestionJob).where(
            IngestionJob.status == JobStatus.RUNNING, IngestionJob.locked_until < now,
            IngestionJob.attempts >= IngestionJob.max_attempts))).scalars().all()
        for job in dead:
            job.status, job.stage, job.finished_at = JobStatus.FAILED, job.stage or "store", now
            job.error, job.locked_by, job.locked_until = "the worker stopped during the final attempt", None, None
            await db.execute(update(Document).where(Document.id == job.document_id).values(
                status=DocumentStatus.FAILED))
        report["jobs_failed"] = len(dead)
        if fix:
            await db.commit()

    counts = await run_in_threadpool(store.document_counts)
    async with Session() as db:
        docs = {str(d.id): d for d in (await db.execute(select(Document))).scalars()}
        busy = {str(j) for j in (await db.execute(select(IngestionJob.document_id).where(
            IngestionJob.status.in_([JobStatus.QUEUED, JobStatus.RUNNING])))).scalars()}

    orphans = {d: n for d, n in counts.items()
               if d not in busy and (d not in docs or docs[d].status == DocumentStatus.FAILED)}
    total, doomed = sum(counts.values()), sum(orphans.values())
    if doomed >= ORPHAN_BRAKE_MIN and doomed > ORPHAN_BRAKE_SHARE * total:
        report["refused"] = (f"{doomed} of {total} vectors in '{store.collection}' have no document in this "
                             "database; is it pointed at another deployment's collection? Nothing deleted.")
    else:
        for doc_id, n in orphans.items():
            if fix:
                await run_in_threadpool(store.delete_document, uuid.UUID(doc_id))
            report["orphans_deleted"] += n

    adopt = []
    for doc_id, doc in docs.items():
        if doc.status != DocumentStatus.INDEXED or doc_id in busy:
            continue
        here = counts.get(doc_id, 0)
        if doc.vector_collection is None:
            if not here:
                continue                 # indexed into some other collection: not ours to judge
            adopt.append(doc.id)
        elif doc.vector_collection != store.collection:
            continue
        if here != doc.chunk_count:
            report["mismatched"].append({"document_id": doc_id, "chunks": doc.chunk_count, "vectors": here})
            if fix and repair_drift:
                await _rewrite_vectors(Session, store, embedder, doc)
                report["documents_repaired"] += 1
    report["documents_adopted"] = len(adopt)
    if fix and adopt:
        async with Session() as db:
            await db.execute(update(Document).where(Document.id.in_(adopt)).values(
                vector_collection=store.collection))
            await db.commit()

    if report["refused"]:
        log.error("reconcile: %s", report["refused"])
    if report["jobs_failed"] or report["orphans_deleted"] or report["mismatched"]:
        log.warning("reconcile: %s", {k: (len(v) if k == "mismatched" else v) for k, v in report.items()})
    return report


async def _rewrite_vectors(Session, store, embedder, doc: Document) -> None:
    async with Session() as db:
        rows = (await db.execute(select(Chunk).where(Chunk.document_id == doc.id)
                                 .order_by(Chunk.chunk_index))).scalars().all()
    await run_in_threadpool(store.delete_document, doc.id)
    if not rows:
        return
    vectors = await run_in_threadpool(embedder.embed, [r.text for r in rows])
    await run_in_threadpool(store.upsert, [
        ChunkPoint(id=r.id, vector=v, workspace_id=r.workspace_id, document_id=doc.id,
                   chunk_index=r.chunk_index, text=r.text, page_number=r.page_number,
                   section_title=r.section_title, filename=doc.filename)
        for r, v in zip(rows, vectors)])
