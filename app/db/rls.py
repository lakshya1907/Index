"""Postgres row-level security: a second line of tenant isolation, under the checks
in the request dependencies.

Every transaction on Postgres switches to the `index_app` role, which the policies
apply to whatever the login role is (even a superuser, since RLS follows the current
role), and sets two transaction-local settings the policies read:

- `app.org_id`: the organisation whose rows are visible. A request sets it once
  membership is proven (`scope_to_org`); unset, tenant tables look empty.
- `app.rls_bypass`: `on` only inside `bypass()`, for code that works across tenants
  by design: the ingestion worker, the reconciler and admin scripts.

The scope lives in a context variable, so it follows the request into threadpool
calls (keyword search), and each new transaction picks it up again after a commit.
Identity tables (users, organisations, memberships, refresh tokens) are not under
RLS: signing in has to look users up before any organisation is known.

SQLite (the offline tests) has no RLS, so nothing is applied there."""
from __future__ import annotations

import functools
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from sqlalchemy import Connection, event, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

APP_ROLE = "index_app"


@dataclass(frozen=True)
class Scope:
    org_id: str = ""
    bypass: bool = False


_scope: ContextVar[Scope] = ContextVar("rls_scope", default=Scope())

_APPLY = text("SELECT set_config('role', :role, true), set_config('app.org_id', :org, true), "
              "set_config('app.rls_bypass', :bypass, true)")


def current() -> Scope:
    return _scope.get()


def apply(conn: Connection) -> None:
    """Switch this connection's transaction to the app role and the current scope."""
    if conn.dialect.name != "postgresql":
        return
    s = _scope.get()
    conn.execute(_APPLY, {"role": APP_ROLE, "org": s.org_id, "bypass": "on" if s.bypass else "off"})


@event.listens_for(Session, "after_begin")
def _after_begin(session, transaction, connection) -> None:
    apply(connection)


async def scope_to_org(db: AsyncSession, org_id: uuid.UUID) -> None:
    """Limit this request to one organisation's rows, from now on and in the
    transaction already open."""
    _scope.set(Scope(org_id=str(org_id)))
    if db.bind is not None and db.bind.dialect.name == "postgresql" and db.in_transaction():
        await db.execute(text("SELECT set_config('app.org_id', :org, true)"), {"org": str(org_id)})


@contextmanager
def bypass() -> Iterator[None]:
    """See every tenant's rows. Only for the worker, the reconciler and admin scripts."""
    token = _scope.set(Scope(bypass=True))
    try:
        yield
    finally:
        _scope.reset(token)


def bypassing(fn):
    """Run an async function with `bypass()` (the worker's entry points)."""
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        with bypass():
            return await fn(*args, **kwargs)
    return wrapper


@contextmanager
def as_org(org_id: uuid.UUID | str) -> Iterator[None]:
    """Scope a block of non-request code (scripts, tests) to one organisation."""
    token = _scope.set(Scope(org_id=str(org_id)))
    try:
        yield
    finally:
        _scope.reset(token)
