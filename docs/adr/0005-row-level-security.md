# ADR 0005 — Row-level security as a second line of tenant isolation

## Status
Accepted — Milestone 8.

## Context
Tenant isolation was enforced only by the API: a membership check on every
organisation route, and every query filtered by workspace. One missed filter in a
new query would leak another organisation's documents, and nothing would notice.

## Decision
- **Policies on every tenant table** (`c4a7e2b9f1d3_row_level_security.py`):
  workspaces, documents, chunks, ingestion jobs, stored uploads, and the four
  evaluation tables. A row is visible, and writable, only if it belongs to the
  organisation in the transaction setting `app.org_id`. `WITH CHECK` uses the same
  rule, so a row cannot be inserted into, or moved to, another organisation.
  `FORCE ROW LEVEL SECURITY` applies the policies to the table owner too.
- **A restricted role for every transaction** (`app/db/rls.py`). Superusers and
  roles with `BYPASSRLS` ignore policies, and the login role differs between
  environments (a superuser locally and in CI). So each transaction switches to
  `index_app`, a `NOLOGIN NOBYPASSRLS` role, with `set_config('role', …, true)`. The
  policies then hold whatever the login role is, and the tests prove it on a
  superuser connection.
- **The scope comes from the membership check.** `get_org_membership` sets the
  organisation once membership is proven, in a context variable. A SQLAlchemy
  `after_begin` hook applies it to every transaction, so it survives commits, and it
  follows the request into threadpool calls (keyword search). The setting is
  transaction-local, so it cannot leak to the next user of a pooled connection.
- **Fail closed.** With no scope set, tenant tables look empty and writes are refused.
- **Explicit bypass for cross-tenant code.** The ingestion worker, the reconciler and
  the BEIR loader run under `rls.bypass()` (`app.rls_bypass = on`), visible in the
  code at each entry point.
- **Identity tables stay outside RLS.** Signing in looks up a user by email before
  any organisation is known, and listing your organisations reads memberships across
  organisations. Users, organisations, memberships and refresh tokens are protected
  by the API only.

## Consequences
- A query that forgets its workspace filter, or uses another tenant's id, now returns
  nothing instead of another organisation's rows. `tests/integration/test_rls_postgres.py`
  runs such queries on purpose, and runs every route on Postgres under the policies.
- Within one organisation the policies do not separate workspaces; the API's
  workspace filter still does that.
- One extra `set_config` call per transaction. Keyword search over 5,000 chunks
  went from 81.7 to 83.3 ms (median of 15 queries, local Postgres).
- New tenant tables need a policy in their migration, and data migrations rely on
  the bypass setting in `migrations/env.py`.
- The migration creates a role, so the migrating user needs `CREATEROLE` (Neon's
  owner role has it).
