"""Queue ingestion jobs for a worker

Revision ID: b3e9d1f4a2c6
Revises: 8f3c2a1b9d47
Create Date: 2026-12-13

Uploads are no longer indexed inside the request. A job now carries a lease
(locked_by, locked_until) so a worker that dies mid-job loses it to another,
and run_after / max_attempts for retries with backoff. The uploaded bytes wait
in document_blobs until the document is indexed, and documents record which
Qdrant collection holds their vectors (NULL for documents indexed before this).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "b3e9d1f4a2c6"
down_revision: Union[str, Sequence[str], None] = "8f3c2a1b9d47"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("ingestion_jobs", sa.Column("max_attempts", sa.Integer(), server_default="3", nullable=False))
    op.add_column("ingestion_jobs", sa.Column("run_after", sa.DateTime(timezone=True),
                                              server_default=sa.func.now(), nullable=False))
    op.add_column("ingestion_jobs", sa.Column("locked_by", sa.String(length=64), nullable=True))
    op.add_column("ingestion_jobs", sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True))
    op.add_column("ingestion_jobs", sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("ix_ingestion_jobs_claim", "ingestion_jobs", ["status", "run_after"])
    op.add_column("documents", sa.Column("vector_collection", sa.String(length=255), nullable=True))
    op.create_table(
        "document_blobs",
        sa.Column("document_id", sa.Uuid(), sa.ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("data", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("document_blobs")
    op.drop_column("documents", "vector_collection")
    op.drop_index("ix_ingestion_jobs_claim", table_name="ingestion_jobs")
    for col in ("finished_at", "locked_until", "locked_by", "run_after", "max_attempts"):
        op.drop_column("ingestion_jobs", col)
