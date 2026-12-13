from __future__ import annotations

import datetime as _dt
import uuid

from sqlalchemy import DateTime, Enum, ForeignKey, Index, Integer, LargeBinary, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.enums import JobStatus
from app.models.mixins import TimestampMixin, UUIDMixin


class IngestionJob(UUIDMixin, TimestampMixin, Base):
    """Indexing work for one document, run by the worker (app/worker).

    A worker claims a job by setting `locked_by` and a lease, `locked_until`. A job
    whose lease ran out was held by a worker that died, and is claimed again. A
    failed attempt goes back to QUEUED with `run_after` pushed out (backoff) until
    `max_attempts` is reached; then it is FAILED for good, with the stage and error."""
    __tablename__ = "ingestion_jobs"
    __table_args__ = (Index("ix_ingestion_jobs_claim", "status", "run_after"),)

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus, name="job_status"), default=JobStatus.QUEUED, index=True
    )
    stage: Mapped[str | None] = mapped_column(String(64))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, server_default="3", nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    run_after: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(),
                                                    nullable=False)
    locked_by: Mapped[str | None] = mapped_column(String(64))
    locked_until: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[_dt.datetime | None] = mapped_column(DateTime(timezone=True))


class DocumentBlob(Base):
    """An uploaded file waiting to be indexed. Kept while indexing can still be
    retried (queued, running or failed) and deleted once the document is indexed."""
    __tablename__ = "document_blobs"

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"),
                                                   primary_key=True)
    data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[_dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(),
                                                     nullable=False)
