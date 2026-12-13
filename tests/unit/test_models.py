"""Verify the ORM schema builds and round-trips on an in-memory SQLite DB.
This proves FK/constraint wiring is valid without needing Postgres."""
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

from app.models import (
    Base, Chunk, Document, Membership, Organization, User, Workspace,
)
from app.models.enums import Role, DocumentStatus

EXPECTED_TABLES = {
    "users", "organizations", "memberships", "workspaces", "refresh_tokens",
    "documents", "chunks", "ingestion_jobs", "document_blobs",
    "evaluation_datasets", "evaluation_items", "evaluation_runs", "evaluation_results",
}


def test_metadata_has_exactly_the_used_tables():
    assert set(Base.metadata.tables.keys()) == EXPECTED_TABLES


def test_create_all_and_roundtrip():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    assert EXPECTED_TABLES.issubset(set(inspect(engine).get_table_names()))

    with Session(engine) as s:
        user = User(email="dev@index.io", hashed_password="x", full_name="Dev")
        org = Organization(name="Acme", slug="acme")
        s.add_all([user, org])
        s.flush()
        s.add(Membership(user_id=user.id, organization_id=org.id, role=Role.OWNER))
        ws = Workspace(organization_id=org.id, name="Default", slug="default")
        s.add(ws)
        s.flush()
        doc = Document(workspace_id=ws.id, filename="h.pdf", content_hash="abc123",
                       status=DocumentStatus.INDEXED, created_by=user.id)
        s.add(doc)
        s.flush()
        s.add(Chunk(document_id=doc.id, workspace_id=ws.id, chunk_index=0, text="hello"))
        s.commit()

        got = s.get(User, user.id)
        assert got.email == "dev@index.io"
        assert len(got.memberships) == 1
        assert got.memberships[0].role is Role.OWNER
        assert s.get(Document, doc.id).status is DocumentStatus.INDEXED
        assert s.query(Chunk).filter_by(document_id=doc.id).one().text == "hello"
