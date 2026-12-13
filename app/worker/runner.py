"""The worker loop: claim a job, index it, repeat; reconcile the stores now and then."""
from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
import uuid

from app.worker.ingest import claim, process
from app.worker.reconcile import reconcile

log = logging.getLogger(__name__)


class Worker:
    def __init__(self, Session, store, embedder, *, poll_seconds: float = 2.0, lease_seconds: int = 900,
                 reconcile_seconds: float = 600, worker_id: str | None = None):
        self.Session, self.store, self.embedder = Session, store, embedder
        self.poll_seconds, self.lease_seconds, self.reconcile_seconds = poll_seconds, lease_seconds, reconcile_seconds
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"[:64]

    async def run_once(self, now=None) -> str | None:
        """Process the next due job, if any. Returns its outcome, or None when idle."""
        c = await claim(self.Session, self.worker_id, self.lease_seconds, now=now)
        if c is None:
            return None
        return await process(self.Session, self.store, self.embedder, c, self.worker_id, self.lease_seconds)

    async def drain(self, now=None) -> list[str]:
        """Run every job that is due now (used by tests and the CLI)."""
        outcomes = []
        while (o := await self.run_once(now=now)) is not None:
            outcomes.append(o)
        return outcomes

    async def run(self, stop: asyncio.Event) -> None:
        log.info("ingestion worker %s started", self.worker_id)
        next_reconcile = time.monotonic() + 30          # let the app settle first
        while not stop.is_set():
            try:
                if time.monotonic() >= next_reconcile:
                    next_reconcile = time.monotonic() + self.reconcile_seconds
                    await reconcile(self.Session, self.store, self.embedder)
                if await self.run_once() is not None:
                    continue                           # more may be waiting
            except Exception:
                log.exception("ingestion worker error")   # e.g. the database is briefly unreachable
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.poll_seconds)
            except asyncio.TimeoutError:
                pass
        log.info("ingestion worker %s stopped", self.worker_id)


def from_settings() -> Worker:
    from app.api.v1.providers import get_chunk_store, get_embedder
    from app.core.config import get_settings
    from app.db.session import get_sessionmaker
    s = get_settings()
    return Worker(get_sessionmaker(), get_chunk_store(), get_embedder(), poll_seconds=s.worker_poll_seconds,
                  lease_seconds=s.worker_lease_seconds, reconcile_seconds=s.reconcile_interval_seconds)
