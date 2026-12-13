"""Run the ingestion worker on its own, or one reconciliation pass.

    python -m app.worker              # process jobs until stopped (Ctrl-C)
    python -m app.worker reconcile             # fail dead jobs, delete orphaned vectors, report drift
    python -m app.worker reconcile --repair    # ...and re-embed drifted documents (uses API calls)
    python -m app.worker reconcile --dry-run   # change nothing, report what would be done
"""
from __future__ import annotations

import asyncio
import json
import signal
import sys

from app.core.logging import configure_logging
from app.worker.reconcile import reconcile
from app.worker.runner import from_settings


async def _run() -> None:
    worker, stop = from_settings(), asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    await worker.run(stop)


def main(argv: list[str]) -> int:
    configure_logging("INFO")
    if argv[:1] == ["reconcile"]:
        w = from_settings()
        report = asyncio.run(reconcile(w.Session, w.store, w.embedder, fix="--dry-run" not in argv,
                                       repair_drift="--repair" in argv))
        print(json.dumps(report, indent=2))
        return 0
    asyncio.run(_run())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
