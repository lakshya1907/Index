"""Async SQLAlchemy engine/session wiring for the request path.

The engine is created lazily so importing this module never requires a live DB
driver — tests override get_db entirely, and the real engine is built only on
first request."""
from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.db import rls  # noqa: F401  (registers the per-transaction RLS scope)


@lru_cache
def get_engine() -> AsyncEngine:
    return create_async_engine(get_settings().database_url, pool_pre_ping=True, future=True)


@lru_cache
def get_sync_engine() -> Engine:
    """Sync engine for code that runs in worker threads (keyword retrieval)."""
    return create_engine(get_settings().sync_database_url, pool_pre_ping=True)


@lru_cache
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), class_=AsyncSession, expire_on_commit=False)


async def get_db() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        yield session
