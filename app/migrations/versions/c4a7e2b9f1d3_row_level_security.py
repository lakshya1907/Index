"""Row-level security on tenant tables

Revision ID: c4a7e2b9f1d3
Revises: b3e9d1f4a2c6

Every tenant table gets a policy that shows only rows of the organisation in the
transaction setting `app.org_id`, or every row when `app.rls_bypass` is `on` (the
worker and admin scripts). FORCE makes the policies apply to the table owner too.
The app switches each transaction to the `index_app` role (app/db/rls.py), so the
policies hold even when the login role is a superuser, which ignores RLS.
"""
from alembic import op

revision = "c4a7e2b9f1d3"
down_revision = "b3e9d1f4a2c6"
branch_labels = None
depends_on = None

ROLE = "index_app"

_WS = "SELECT w.id FROM workspaces w WHERE w.organization_id = rls_org()"
_DOCS = f"SELECT d.id FROM documents d WHERE d.workspace_id IN ({_WS})"
_DATASETS = f"SELECT ds.id FROM evaluation_datasets ds WHERE ds.workspace_id IN ({_WS})"
_RUNS = f"SELECT r.id FROM evaluation_runs r WHERE r.dataset_id IN ({_DATASETS})"

POLICIES = {
    "workspaces": "organization_id = rls_org()",
    "documents": f"workspace_id IN ({_WS})",
    "chunks": f"workspace_id IN ({_WS})",
    "ingestion_jobs": f"document_id IN ({_DOCS})",
    "document_blobs": f"document_id IN ({_DOCS})",
    "evaluation_datasets": f"workspace_id IN ({_WS})",
    "evaluation_items": f"dataset_id IN ({_DATASETS})",
    "evaluation_runs": f"dataset_id IN ({_DATASETS})",
    "evaluation_results": f"run_id IN ({_RUNS})",
}


def upgrade() -> None:
    op.execute(f"""
        DO $$ BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{ROLE}') THEN
                CREATE ROLE {ROLE} NOLOGIN NOBYPASSRLS;
            END IF;
        END $$""")
    op.execute(f"GRANT {ROLE} TO CURRENT_USER")
    op.execute(f"GRANT USAGE ON SCHEMA public TO {ROLE}")
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {ROLE}")
    op.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {ROLE}")
    op.execute(f"ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {ROLE}")
    op.execute(f"ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO {ROLE}")

    op.execute("""CREATE FUNCTION rls_org() RETURNS uuid LANGUAGE sql STABLE
                  AS $$ SELECT nullif(current_setting('app.org_id', true), '')::uuid $$""")
    op.execute("""CREATE FUNCTION rls_bypass() RETURNS boolean LANGUAGE sql STABLE
                  AS $$ SELECT coalesce(current_setting('app.rls_bypass', true), '') = 'on' $$""")
    for table, rule in POLICIES.items():
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"CREATE POLICY tenant_isolation ON {table} USING (rls_bypass() OR {rule}) "
                   f"WITH CHECK (rls_bypass() OR {rule})")


def downgrade() -> None:
    for table in reversed(list(POLICIES)):
        op.execute(f"DROP POLICY tenant_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.execute("DROP FUNCTION rls_bypass()")
    op.execute("DROP FUNCTION rls_org()")
    # The role is shared by every database on the server, so it is left in place;
    # only this database's grants are removed.
    op.execute(f"ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON TABLES FROM {ROLE}")
    op.execute(f"ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON SEQUENCES FROM {ROLE}")
    op.execute(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {ROLE}")
    op.execute(f"REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {ROLE}")
    op.execute(f"REVOKE USAGE ON SCHEMA public FROM {ROLE}")
