"""Upload a folder of documents to a workspace, then create and run an evaluation dataset.

    INDEX_EMAIL=you@example.com INDEX_PASSWORD=... \\
    python scripts/load_corpus.py http://localhost:8001 corpus/kubernetes \\
        --workspace kubernetes --dataset benchmarks/kubernetes-concepts/questions.json

Signs in (or registers the account if it does not exist), creates the workspace
if needed, uploads every .md/.txt/.pdf file (files already there are skipped),
creates the dataset (its relevant_refs are resolved against the uploaded files),
runs it in each retrieval mode, and prints a results table. Credentials come
from the environment so they stay out of shell history."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

MODES = [("keyword (Postgres FTS)", {"mode": "sparse"}), ("dense (Qdrant)", {"mode": "dense"}),
         ("hybrid (RRF)", {"mode": "hybrid"}), ("hybrid + rerank", {"mode": "hybrid", "rerank": True})]


def fail(msg: str) -> None:
    sys.exit(f"error: {msg}")


def sign_in(c: httpx.Client, email: str, password: str) -> dict:
    r = c.post("/api/v1/auth/login", json={"email": email, "password": password})
    if r.status_code == 401:
        r = c.post("/api/v1/auth/register", json={"email": email, "password": password,
                                                   "organization_name": "Index demo"})
    if r.status_code not in (200, 201):
        fail(f"sign-in failed: {r.status_code} {r.text[:300]}")
    return {"Authorization": f"Bearer {r.json()['data']['access_token']}"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("folder")
    p.add_argument("--workspace", default="kubernetes")
    p.add_argument("--dataset")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--timeout", type=float, default=900,
                   help="seconds per request; the default leaves room for a free Gemini key's rate-limit waits")
    a = p.parse_args()
    email, password = os.environ.get("INDEX_EMAIL"), os.environ.get("INDEX_PASSWORD")
    if not email or not password:
        fail("set INDEX_EMAIL and INDEX_PASSWORD")

    with httpx.Client(base_url=a.url.rstrip("/"), timeout=a.timeout) as c:
        h = sign_in(c, email, password)
        org = c.get("/api/v1/organizations", headers=h).json()["data"][0]["id"]
        wss = c.get(f"/api/v1/organizations/{org}/workspaces", headers=h).json()["data"]
        ws = next((w for w in wss if w["slug"] == a.workspace), None)
        if ws is None:
            ws = c.post(f"/api/v1/organizations/{org}/workspaces", headers=h,
                        json={"name": a.workspace.title(), "slug": a.workspace}).json()["data"]
        base = f"/api/v1/organizations/{org}/workspaces/{ws['id']}"

        files = sorted(f for f in Path(a.folder).iterdir() if f.suffix.lower() in (".md", ".txt", ".pdf"))
        done = skipped = failed = 0
        started = time.perf_counter()
        for f in files:
            try:
                r = c.post(f"{base}/documents", headers=h, files={"file": (f.name, f.read_bytes())})
            except httpx.TransportError as e:  # a dropped connection or a timeout: count it, move on
                failed += 1
                print(f"  {f.name}: {type(e).__name__}; rerun to retry it")
                continue
            if r.status_code == 401:  # a slow run outlives the 30-minute access token
                h = sign_in(c, email, password)
                r = c.post(f"{base}/documents", headers=h, files={"file": (f.name, f.read_bytes())})
            if r.status_code == 202:
                done += 1
            elif r.status_code == 409:
                skipped += 1
            else:
                failed += 1
                print(f"  {f.name}: {r.status_code} {r.text[:200]}")
            n = done + skipped + failed
            if n % 25 == 0 or n == len(files):
                print(f"  {n}/{len(files)}: uploaded {done}, already there {skipped}, failed {failed}", flush=True)
        print(f"  upload took {time.perf_counter() - started:.0f}s; waiting for the worker to index them")
        # Uploads are indexed by the server's background worker, which retries failures itself.
        last = None
        while True:
            h = sign_in(c, email, password)
            docs = c.get(f"{base}/documents", headers=h).json()["data"]
            waiting = sum(d["status"] == "processing" for d in docs)
            if waiting != last:
                print(f"  {waiting} still being indexed", flush=True)
                last = waiting
            if not waiting:
                break
            time.sleep(10)
        for d in docs:
            if d["status"] == "failed":
                print(f"  {d['filename']}: failed at {d['stage']}: {(d.get('error') or '')[:200]}")
        if failed or any(d["status"] == "failed" for d in docs):
            print("  failed documents can be retried: run the same command again")
        indexed = [d for d in docs if d["status"] == "indexed"]
        print(f"  workspace has {len(indexed)} of {len(files)} documents indexed, "
              f"{sum(d['chunk_count'] for d in indexed)} chunks")

        if not a.dataset:
            return
        if len(indexed) < len(files):
            # Scores on a partial corpus are not comparable with full runs.
            print("  not running the evaluation until every document is indexed")
            return
        body = json.loads(Path(a.dataset).read_text())
        existing = c.get(f"{base}/evaluations/datasets", headers=h).json()["data"]
        ds = next((d for d in existing if d["name"] == body["name"]), None)
        if ds is None:
            r = c.post(f"{base}/evaluations/datasets", headers=h, json=body)
            if r.status_code != 201:
                fail(f"dataset: {r.status_code} {r.text[:1000]}")
            ds = r.json()["data"]

        k = a.top_k
        print(f"\n| config | recall@1 | recall@{k} | MRR | nDCG@{k} |\n|---|---:|---:|---:|---:|")
        for name, cfg in MODES:
            r = c.post(f"{base}/evaluations/datasets/{ds['id']}/runs", headers=h,
                       json={"top_k": k, "candidate_k": 40, "name": name, **cfg})
            if r.status_code != 201:
                print(f"| {name} | run failed: {r.status_code} {r.text[:120]} |")
                continue
            m = r.json()["data"]["metrics"] or {}
            print(f"| {name} | {m.get('recall@1', 0):.3f} | {m.get(f'recall@{k}', 0):.3f} | "
                  f"{m.get('mrr', 0):.3f} | {m.get(f'ndcg@{k}', 0):.3f} |")


if __name__ == "__main__":
    main()
