"""Documents in a workspace: upload (PDF/TXT/MD), list, inspect, retry, delete.

An upload answers 202 at once with the document PROCESSING; the ingestion
worker indexes it, and listing shows its progress (`job_status`, `stage`,
`attempts`, and the error of the last failed attempt).

Reads need org membership; uploading and deleting need EDITOR."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.deps import get_org_membership, require_role
from app.api.v1.providers import get_chunk_store
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.responses import ok
from app.db.session import get_db
from app.models import Document, IngestionJob, Membership
from app.models.enums import Role
from app.services import document_service
from app.services.eval_service import get_workspace

router = APIRouter(prefix="/organizations/{org_id}/workspaces/{workspace_id}/documents",
                   tags=["documents"])


class PayloadTooLarge(AppError):
    status_code, code, message = 413, "payload_too_large", "File too large"


def _out(doc: Document, job: IngestionJob | None) -> dict:
    return {"id": str(doc.id), "filename": doc.filename, "status": doc.status.value,
            "mime_type": doc.mime_type, "size_bytes": doc.size_bytes, "page_count": doc.page_count,
            "chunk_count": doc.chunk_count,
            "job_status": job.status.value if job is not None else None,
            "attempts": job.attempts if job is not None else None,
            "error": job.error if job is not None else None,
            "stage": job.stage if job is not None else None,
            "created_at": doc.created_at.isoformat() if doc.created_at else None}


@router.post("", status_code=202)
async def upload_document(org_id: uuid.UUID, workspace_id: uuid.UUID, file: UploadFile = File(...),
                          m: Membership = Depends(require_role(Role.EDITOR)),
                          db: AsyncSession = Depends(get_db), store=Depends(get_chunk_store)):
    await get_workspace(db, org_id, workspace_id)
    limit = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLarge(f"Files may be at most {get_settings().max_upload_mb} MB.")
    doc = await document_service.upload(db, store, workspace_id=workspace_id, user_id=m.user_id,
                                        filename=file.filename or "upload", data=data)
    return ok(_out(doc, await document_service.latest_job(db, doc.id)))


@router.get("")
async def list_documents(org_id: uuid.UUID, workspace_id: uuid.UUID,
                         _m: Membership = Depends(get_org_membership), db: AsyncSession = Depends(get_db)):
    await get_workspace(db, org_id, workspace_id)
    return ok([_out(d, j) for d, j in await document_service.list_documents(db, workspace_id)])


@router.get("/{document_id}")
async def get_document(org_id: uuid.UUID, workspace_id: uuid.UUID, document_id: uuid.UUID,
                       _m: Membership = Depends(get_org_membership), db: AsyncSession = Depends(get_db)):
    await get_workspace(db, org_id, workspace_id)
    doc = await document_service.get_document(db, workspace_id, document_id)
    return ok(_out(doc, await document_service.latest_job(db, doc.id)))


@router.post("/{document_id}/retry", status_code=202)
async def retry_document(org_id: uuid.UUID, workspace_id: uuid.UUID, document_id: uuid.UUID,
                         _m: Membership = Depends(require_role(Role.EDITOR)), db: AsyncSession = Depends(get_db)):
    await get_workspace(db, org_id, workspace_id)
    doc = await document_service.retry(db, workspace_id, document_id)
    return ok(_out(doc, await document_service.latest_job(db, doc.id)))


@router.delete("/{document_id}", status_code=204)
async def delete_document(org_id: uuid.UUID, workspace_id: uuid.UUID, document_id: uuid.UUID,
                          _m: Membership = Depends(require_role(Role.EDITOR)),
                          db: AsyncSession = Depends(get_db), store=Depends(get_chunk_store)):
    await get_workspace(db, org_id, workspace_id)
    await document_service.delete_document(db, store, workspace_id, document_id)
