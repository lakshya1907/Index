"""End-to-end smoke test against a running platform (local Docker or a deployment).

    python scripts/smoke.py http://localhost:8001
    python scripts/smoke.py https://your-app.onrender.com

It registers a throwaway user and organization, uploads a small document, asks
a question in both the plain and streaming form, checks the answer cites that
document, checks a second organization cannot see it, then deletes the document.
Exits non-zero on the first failed check. The throwaway accounts remain."""
from __future__ import annotations

import json
import sys
import time
import uuid

import httpx

DOC = (b"# Expenses\nMeals during business travel are reimbursed up to 60 euros per day.\n\n"
       b"# Equipment\nEach engineer may order one external monitor through the IT portal.\n")


def check(cond: bool, what: str) -> None:
    print(("  ok    " if cond else "  FAIL  ") + what)
    if not cond:
        sys.exit(1)


def register(c: httpx.Client, tag: str) -> dict:
    r = c.post("/api/v1/auth/register", json={
        "email": f"smoke-{tag}-{uuid.uuid4().hex[:8]}@example.com", "password": uuid.uuid4().hex,
        "organization_name": f"Smoke {tag}"})
    check(r.status_code == 201, f"register {tag} ({r.status_code})")
    tok = r.json()["data"]["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    org = c.get("/api/v1/organizations", headers=h).json()["data"][0]["id"]
    ws = c.get(f"/api/v1/organizations/{org}/workspaces", headers=h).json()["data"][0]["id"]
    return {"h": h, "base": f"/api/v1/organizations/{org}/workspaces/{ws}"}


def main(url: str) -> None:
    started = time.perf_counter()
    with httpx.Client(base_url=url.rstrip("/"), timeout=120) as c:
        r = c.get("/api/v1/health")
        check(r.status_code == 200, "health")
        check(c.get("/").status_code == 200, "web UI served at /")

        a, b = register(c, "a"), register(c, "b")
        r = c.post(f"{a['base']}/documents", headers=a["h"],
                   files={"file": (f"policy-{uuid.uuid4().hex[:6]}.md", DOC)})
        check(r.status_code == 202, f"upload accepted ({r.status_code} {r.text[:200] if r.status_code != 202 else ''})")
        doc = r.json()["data"]
        deadline = time.monotonic() + 120               # the worker indexes it in the background
        while doc["status"] == "processing" and time.monotonic() < deadline:
            time.sleep(1)
            doc = c.get(f"{a['base']}/documents/{doc['id']}", headers=a["h"]).json()["data"]
        check(doc["status"] == "indexed", f"worker indexed the upload ({doc['status']}: {doc.get('error')})")

        q = {"question": "How much are meals reimbursed per day when travelling?"}
        r = c.post(f"{a['base']}/chat", headers=a["h"], json=q)
        check(r.status_code == 200, f"chat ({r.status_code})")
        ans = r.json()["data"]
        print(f"        answer: {ans['answer'][:160]!r}")
        check(any(cit.get("filename") == doc["filename"] for cit in ans["citations"]), "answer cites the document")

        with c.stream("POST", f"{a['base']}/chat/stream", headers=a["h"], json=q) as s:
            events = [line[7:] for line in s.iter_lines() if line.startswith("event: ")]
        check(events[:1] == ["sources"] and events[-1] == "done" and "token" in events, "streamed chat events")

        r = c.post(f"{b['base']}/chat", headers=b["h"], json=q)
        check(r.status_code == 200 and not r.json()["data"]["citations"], "other organization sees nothing")
        check(c.get(f"{a['base']}/documents/{doc['id']}", headers=b["h"]).status_code == 404,
              "other organization cannot open the document")

        r = c.delete(f"{a['base']}/documents/{doc['id']}", headers=a["h"])
        check(r.status_code == 204, "delete")
        r = c.post(f"{a['base']}/chat", headers=a["h"], json=q)
        check(not r.json()["data"]["citations"], "deleted document is no longer cited")
    print(f"all checks passed in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001")
