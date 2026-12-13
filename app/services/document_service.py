"""Documents in a workspace: queue an upload for indexing, retry, list, delete.

An upload is validated, stored (its bytes in document_blobs) and queued as an
ingestion job in one transaction; the worker in app/worker does the indexing
and owns the consistency rules between Postgres and Qdrant. The response comes
back at once with the document PROCESSING."""
from __future__ import annotations

import hashlib
import logging
import uuid

from sqlalchemy import delete, desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.core.exceptions import AppError, ConflictError, NotFoundError, ValidationError
from app.ingestion.extract import SUPPORTED, ExtractionError, file_type
from app.integrations.qdrant.chunk_store import QdrantChunkStore
from app.models import Chunk, Document, DocumentBlob, IngestionJob
from app.models.enums import DocumentStatus, JobStatus
from app.worker.ingest import utcnow

log = logging.getLogger(__name__)


class IngestionFailed(AppError):
    status_code, code, message = 502, "ingestion_failed", "The document could not be indexed."


def _new_job(document_id: uuid.UUID) -> IngestionJob:
    return IngestionJob(document_id=document_id, status=JobStatus.QUEUED, stage="queued", attempts=0,
                        max_attempts=get_settings().ingestion_max_attempts, run_after=utcnow())


async def upload(db: AsyncSession, store: QdrantChunkStore, *, workspace_id: uuid.UUID,
                 user_id: uuid.UUID, filename: str, data: bytes) -> Document:
    try:
        ext = file_type(filename)
    except ExtractionError as exc:
        raise ValidationError(str(exc)) from exc
    if not data:
        raise ValidationError("The file is empty.")
    digest = hashlib.sha256(data).hexdigest()

    existing = (await db.execute(select(Document).where(
        Document.workspace_id == workspace_id, Document.content_hash == digest))).scalar_one_or_none()
    if existing is not None:
        if existing.status != DocumentStatus.FAILED:
            raise ConflictError("This file is already in the workspace.",
                                details={"document_id": str(existing.id)})
        await _remove(db, store, existing)   # a failed upload may be uploaded again

    doc = Document(workspace_id=workspace_id, filename=filename[:512], content_hash=digest,
                   mime_type=SUPPORTED[ext], size_bytes=len(data), chunk_count=0,
                   status=DocumentStatus.PROCESSING, created_by=user_id)
    db.add(doc)
    await db.flush()
    db.add(DocumentBlob(document_id=doc.id, data=data))
    db.add(_new_job(doc.id))
    try:
        await db.commit()
    except IntegrityError as exc:   # the same file uploaded concurrently
        await db.rollback()
        raise ConflictError("This file is already in the workspace.") from exc
    return doc


async def retry(db: AsyncSession, workspace_id: uuid.UUID, document_id: uuid.UUID) -> Document:
    """Queue a failed document again, from the file kept when it failed."""
    doc = await get_document(db, workspace_id, document_id)
    if doc.status != DocumentStatus.FAILED:
        raise ConflictError("Only a failed document can be retried.")
    if await db.get(DocumentBlob, doc.id) is None:
        raise ConflictError("The original file is no longer stored; upload it again.")
    doc.status = DocumentStatus.PROCESSING
    # One job per document: reset it rather than add a second.
    await db.execute(delete(IngestionJob).where(IngestionJob.document_id == doc.id))
    db.add(_new_job(doc.id))
    await db.commit()
    return doc


async def _remove(db: AsyncSession, store: QdrantChunkStore, doc: Document) -> None:
    """Vectors first: if Qdrant is down the rows stay, so nothing is orphaned and the
    delete can be retried. Deleting also cancels a queued or running job (its row
    goes too); a worker mid-job then finds it gone at commit and removes the vectors
    it wrote, and the reconciler catches anything left."""
    try:
        await run_in_threadpool(store.delete_document, doc.id)
    except Exception as exc:
        raise IngestionFailed("The document's vectors could not be deleted; try again.",
                              details={"document_id": str(doc.id)}) from exc
    # Explicit deletes (not only FK cascades) so SQLite test databases behave like Postgres.
    await db.execute(delete(Chunk).where(Chunk.document_id == doc.id))
    await db.execute(delete(IngestionJob).where(IngestionJob.document_id == doc.id))
    await db.execute(delete(DocumentBlob).where(DocumentBlob.document_id == doc.id))
    await db.delete(doc)
    await db.flush()


async def delete_document(db: AsyncSession, store: QdrantChunkStore, workspace_id: uuid.UUID,
                          document_id: uuid.UUID) -> None:
    doc = await get_document(db, workspace_id, document_id)
    await _remove(db, store, doc)
    await db.commit()


async def get_document(db: AsyncSession, workspace_id: uuid.UUID, document_id: uuid.UUID) -> Document:
    doc = await db.get(Document, document_id)
    if doc is None or doc.workspace_id != workspace_id:
        raise NotFoundError("Document not found.")
    return doc


async def list_documents(db: AsyncSession, workspace_id: uuid.UUID) -> list[tuple[Document, IngestionJob | None]]:
    docs = (await db.execute(select(Document).where(Document.workspace_id == workspace_id)
                             .order_by(desc(Document.created_at), Document.filename))).scalars().all()
    jobs: dict[uuid.UUID, IngestionJob] = {}
    if docs:
        rows = (await db.execute(select(IngestionJob).where(
            IngestionJob.document_id.in_([d.id for d in docs])).order_by(IngestionJob.created_at))).scalars()
        for j in rows:
            jobs[j.document_id] = j   # latest wins
    return [(d, jobs.get(d.id)) for d in docs]


async def latest_job(db: AsyncSession, document_id: uuid.UUID) -> IngestionJob | None:
    return (await db.execute(select(IngestionJob).where(IngestionJob.document_id == document_id)
                             .order_by(desc(IngestionJob.created_at)).limit(1))).scalar_one_or_none()
