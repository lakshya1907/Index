"""Run Index's own retrieval on public BEIR datasets and write a comparison table.

    python scripts/beir_benchmark.py                       # scifact + nfcorpus, cohere + bge-small
    python scripts/beir_benchmark.py --datasets scifact --embedders bge-small

Each dataset is loaded into the real stores the product uses: one workspace per
dataset in Postgres (one document and one chunk per BEIR passage, so the stored
tsvector and BM25 scoring are the product's) and its vectors in Qdrant, one
collection per embedder. Searches then go through the product's retrievers:
PostgresKeywordRetriever, StoreDenseRetriever, HybridRetriever (RRF) and the
rerankers, scoped by workspace like any tenant's search.

Download the datasets first (each is a few MB) into --root, e.g.
    https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip

Vectors are cached under <root>/.vectors, so a rerun spends no API calls; Cohere
passages are saved every 10 calls, so an interrupted run resumes. Question
vectors are computed in batches before searching, which keeps Cohere usage to
about 100 calls for both datasets; latency figures therefore exclude embedding
the question. Only local stores are used unless --allow-remote is given."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere

import numpy as np
from sqlalchemy import create_engine, func, insert, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import rls
from app.evaluation.beir import BeirDataset, load_beir, score_run
from app.evaluation.metrics import percentile
from app.integrations.qdrant.chunk_store import ChunkPoint, QdrantChunkStore, StoreDenseRetriever
from app.models import Organization, Workspace
from app.models.enums import DocumentStatus
from app.models.knowledge import Chunk, Document
from app.rag.pipeline import RagPipeline
from app.rag.reranking.factory import build_reranker
from app.rag.retrieval.base import HybridRetriever
from app.rag.retrieval.postgres_keyword import PostgresKeywordRetriever

NS = uuid.UUID("6f1d3c2e-0b7a-4c55-9a43-5be1e7d0b1e1")   # fixed, so ids are the same on every run
ORG_SLUG = "beir-benchmark"
EMBEDDERS = {"cohere": "Cohere embed-v4.0 (1024-d, API)", "bge-small": "bge-small-en-v1.5 (384-d, local)"}

# Published results on the same test splits, for comparison. BEIR paper (Thakur et
# al., 2021): Anserini BM25 and BM25 + CE (the same ms-marco-MiniLM-L-6-v2 checkpoint
# Index uses), nDCG@10 from Table 2, Recall@100 from Table 9. BGE:
# the MTEB scores in the BAAI/bge-small-en-v1.5 model card.
REFERENCE = {
    "scifact": [("BM25, Anserini (BEIR paper)", {"ndcg@10": 0.665, "recall@100": 0.908}),
                ("BM25 + MiniLM-L6 cross-encoder, top 100 (BEIR paper)", {"ndcg@10": 0.688}),
                ("bge-small-en-v1.5 (MTEB, model card)", {"ndcg@10": 0.7128, "mrr@10": 0.6822,
                                                          "recall@100": 0.9417})],
    "nfcorpus": [("BM25, Anserini (BEIR paper)", {"ndcg@10": 0.325, "recall@100": 0.250}),
                 ("BM25 + MiniLM-L6 cross-encoder, top 100 (BEIR paper)", {"ndcg@10": 0.350}),
                 ("bge-small-en-v1.5 (MTEB, model card)", {"ndcg@10": 0.3431, "mrr@10": 0.5268,
                                                           "recall@100": 0.3114})],
}


def log(msg: str) -> None:
    print(msg, flush=True)


def ids_for(ds: BeirDataset) -> dict[str, uuid.UUID]:
    return {d: uuid.uuid5(NS, f"chunk/{ds.name}/{d}") for d in ds.corpus}


# ------------------------------------------------------------------ Postgres

def ensure_workspace(engine, ds: BeirDataset, chunk_ids: dict[str, uuid.UUID]) -> uuid.UUID:
    with Session(engine) as s:
        org = s.execute(select(Organization).where(Organization.slug == ORG_SLUG)).scalar_one_or_none()
        if org is None:
            org = Organization(name="BEIR benchmark", slug=ORG_SLUG)
            s.add(org)
            s.flush()
        slug = f"beir-{ds.name}"
        ws = s.execute(select(Workspace).where(Workspace.organization_id == org.id,
                                               Workspace.slug == slug)).scalar_one_or_none()
        if ws is None:
            ws = Workspace(organization_id=org.id, name=f"BEIR {ds.name}", slug=slug)
            s.add(ws)
            s.flush()
        have = s.execute(select(func.count()).select_from(Chunk).where(Chunk.workspace_id == ws.id)).scalar_one()
        if have != len(ds.corpus):
            if have:
                s.query(Document).filter(Document.workspace_id == ws.id).delete()   # chunks cascade
            log(f"  postgres: writing {len(ds.corpus):,} passages to workspace {slug}")
            docs, chunks = [], []
            for d, (title, body) in ds.corpus.items():
                text = BeirDataset.passage(title, body)
                doc_id = uuid.uuid5(NS, f"doc/{ds.name}/{d}")
                docs.append({"id": doc_id, "workspace_id": ws.id, "filename": d[:512],
                             "content_hash": hashlib.sha256(f"{d}\n{text}".encode()).hexdigest(),
                             "mime_type": "text/plain", "size_bytes": len(text.encode()), "chunk_count": 1,
                             "status": DocumentStatus.INDEXED})
                chunks.append({"id": chunk_ids[d], "document_id": doc_id, "workspace_id": ws.id,
                               "chunk_index": 0, "section_title": title[:512] or None, "char_start": 0,
                               "char_end": len(text), "text": text})
            for i in range(0, len(docs), 1000):
                s.execute(insert(Document), docs[i:i + 1000])
                s.execute(insert(Chunk), chunks[i:i + 1000])
        else:
            log(f"  postgres: workspace {slug} already holds all {have:,} passages")
        s.commit()
        return ws.id


# ------------------------------------------------------------------ embeddings

def make_embedder(key: str):
    if key == "cohere":
        from app.integrations.cohere.embedder import CohereEmbedder
        return CohereEmbedder()
    from app.integrations.local.embedder import LocalEmbedder
    return LocalEmbedder("BAAI/bge-small-en-v1.5")


def cached_vectors(path: Path, texts: list[str], embed, step: int) -> np.ndarray:
    """Embed `texts` in slices of `step`, saving after each slice so a crash loses one slice."""
    partial = path.with_suffix(".partial.npy")
    done = np.load(partial) if partial.exists() else np.zeros((0, 0), dtype=np.float32)
    if path.exists():
        out = np.load(path)
        if len(out) == len(texts):
            return out
    parts = [done] if len(done) else []
    start = len(done)
    for i in range(start, len(texts), step):
        parts.append(np.asarray(embed(texts[i:i + step]), dtype=np.float32))
        np.save(partial, np.concatenate(parts))
        log(f"    embedded {min(i + step, len(texts)):,}/{len(texts):,}")
    out = np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float32)
    np.save(path, out)
    partial.unlink(missing_ok=True)
    return out


class PrecomputedQueries:
    """Stands in for an embedder in StoreDenseRetriever, serving question vectors made in bulk."""

    def __init__(self, vectors: dict[str, list[float]], name: str, dim: int):
        self.vectors, self.name, self.dim = vectors, name, dim

    def embed_query(self, text: str) -> list[float]:
        return self.vectors[text]


def ensure_vectors(client, ds: BeirDataset, ws_id: uuid.UUID, chunk_ids, key: str, cache: Path):
    embedder = make_embedder(key)
    doc_ids = list(ds.corpus)
    q_ids = list(ds.queries)
    step = 960 if key == "cohere" else 256
    cache.mkdir(parents=True, exist_ok=True)
    log(f"  {key}: passage vectors")
    pv = cached_vectors(cache / f"{ds.name}-{key}-passages.npy",
                        [BeirDataset.passage(*ds.corpus[d]) for d in doc_ids], embedder.embed, step)
    log(f"  {key}: question vectors")
    qv = cached_vectors(cache / f"{ds.name}-{key}-queries.npy",
                        [ds.queries[q] for q in q_ids], embedder.embed_queries, step)
    store = QdrantChunkStore(client, f"beir_{key.replace('-', '_')}_{embedder.dim}", embedder.dim)
    store.ensure_collection()
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue
    in_ws = Filter(must=[FieldCondition(key="workspace_id", match=MatchValue(value=str(ws_id)))])
    have = client.count(store.collection, count_filter=in_ws, exact=True).count
    if have != len(doc_ids):
        if have:
            client.delete(store.collection, wait=True, points_selector=FilterSelector(filter=in_ws))
        log(f"  qdrant: writing {len(doc_ids):,} vectors to {store.collection}")
        for i in range(0, len(doc_ids), 256):
            store.upsert([ChunkPoint(id=chunk_ids[d], vector=pv[j].tolist(), workspace_id=ws_id,
                                     document_id=uuid.uuid5(NS, f"doc/{ds.name}/{d}"), chunk_index=0,
                                     text=BeirDataset.passage(*ds.corpus[d]), section_title=ds.corpus[d][0] or None,
                                     filename=d)
                          for j, d in enumerate(doc_ids[i:i + 256], start=i)])
    else:
        log(f"  qdrant: {store.collection} already holds all {have:,} vectors")
    queries = PrecomputedQueries({ds.queries[q]: qv[i].tolist() for i, q in enumerate(q_ids)},
                                 embedder.name, embedder.dim)
    return StoreDenseRetriever(store, queries)


# ------------------------------------------------------------------ running

def run_config(pipeline: RagPipeline, ds: BeirDataset, ws_id, back: dict[str, str], *, mode: str,
               depth: int, candidate_k: int, rerank: bool) -> dict:
    run, lat = {}, []
    filters = {"workspace_id": str(ws_id)}
    for qid, q in ds.queries.items():
        t = time.perf_counter()
        chunks, _ = pipeline.retrieve(q, top_k=depth, candidate_k=candidate_k, mode=mode,
                                      filters=filters, rerank=rerank)
        lat.append((time.perf_counter() - t) * 1000)
        run[qid] = [back[c.id] for c in chunks]
    return {**score_run(run, ds.qrels, depth), "latency_p50_ms": round(percentile(lat, 50), 1),
            "latency_p95_ms": round(percentile(lat, 95), 1)}


def benchmark(ds: BeirDataset, engine, client, embedders: list[str], cache: Path, cross_encoder: bool,
              rerank_depth: int = 30) -> list[dict]:
    chunk_ids = ids_for(ds)
    back = {str(v): k for k, v in chunk_ids.items()}
    ws_id = ensure_workspace(engine, ds, chunk_ids)
    keyword = PostgresKeywordRetriever(engine)
    ce = build_reranker("cross-encoder") if cross_encoder else None
    rows = []

    def add(name, pipeline, **kw):
        t = time.perf_counter()
        scores = run_config(pipeline, ds, ws_id, back, **kw)
        rows.append({"config": name, **scores})
        log(f"  {name:<52} nDCG@10 {scores['ndcg@10']:.3f}  ({time.perf_counter() - t:.0f}s)")

    add("Keyword: BM25 in Postgres", RagPipeline(HybridRetriever(None, keyword), None),
        mode="sparse", depth=100, candidate_k=100, rerank=False)
    for key in embedders:
        dense = ensure_vectors(client, ds, ws_id, chunk_ids, key, cache)
        label = EMBEDDERS[key]
        hybrid = HybridRetriever(dense, keyword)
        add(f"Dense: {label}", RagPipeline(hybrid, None), mode="dense", depth=100, candidate_k=100, rerank=False)
        add(f"Hybrid (RRF): BM25 + {key}", RagPipeline(hybrid, None),
            mode="hybrid", depth=100, candidate_k=100, rerank=False)
        if ce is not None:
            add(f"Hybrid + cross-encoder (top {rerank_depth}): BM25 + {key}", RagPipeline(hybrid, None, ce),
                mode="hybrid", depth=rerank_depth, candidate_k=rerank_depth, rerank=True)
        if key == "cohere":
            # What the live site runs: 10 candidates from each retriever, fused, lexical rerank.
            add("Live configuration: hybrid, 10 candidates, lexical rerank",
                RagPipeline(hybrid, None, build_reranker("lexical")),
                mode="hybrid", depth=10, candidate_k=10, rerank=True)
    return rows


def render(results: dict, meta: dict) -> str:
    cols = ["ndcg@10", "mrr@10", "recall@10", "recall@100", "latency_p50_ms"]
    head = ["nDCG@10", "MRR@10", "Recall@10", "Recall@100", "p50 ms"]
    out = ["# BEIR results", "",
           f"Test splits; {meta['note']}", ""]
    for name, block in results.items():
        out += [f"## {name} ({block['passages']:,} passages, {block['queries']} questions)", "",
                "| configuration | " + " | ".join(head) + " |", "|---|" + "---:|" * len(head)]
        for r in block["rows"]:
            out.append(f"| {r['config']} | " + " | ".join(
                "–" if r.get(c) is None else (f"{r[c]:.0f}" if c.endswith("_ms") else f"{r[c]:.3f}")
                for c in cols) + " |")
        for ref_name, ref in REFERENCE.get(name, []):
            out.append(f"| *Published: {ref_name}* | " + " | ".join(
                "–" if ref.get(c) is None else f"{ref[c]:.3f}" for c in cols) + " |")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("corpus/beir"))
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus"])
    p.add_argument("--embedders", nargs="*", choices=sorted(EMBEDDERS), default=["cohere", "bge-small"])
    p.add_argument("--no-cross-encoder", action="store_true", help="skip the cross-encoder rows")
    p.add_argument("--rerank-depth", type=int, default=30,
                   help="hybrid candidates the cross-encoder rescores (about 1 s per question at 30 on a laptop CPU)")
    p.add_argument("--out", type=Path, default=Path("benchmarks/beir"))
    p.add_argument("--allow-remote", action="store_true", help="permit non-local Postgres or Qdrant")
    args = p.parse_args(argv)

    s = get_settings()
    hosts = {urlparse(s.sync_database_url).hostname, urlparse(s.qdrant_url).hostname}
    if not args.allow_remote and not hosts <= {"localhost", "127.0.0.1"}:
        sys.exit(f"refusing to write benchmark data to {sorted(hosts)}; pass --allow-remote to do so")
    from qdrant_client import QdrantClient
    engine = create_engine(s.sync_database_url)
    client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=60)

    results = {}
    for name in args.datasets:
        ds = load_beir(args.root / name)
        log(f"{name}: {len(ds.corpus):,} passages, {len(ds.queries)} judged test questions")
        rows = benchmark(ds, engine, client, args.embedders, args.root / ".vectors", not args.no_cross_encoder,
                         args.rerank_depth)
        results[name] = {"passages": len(ds.corpus), "queries": len(ds.queries), "rows": rows}

    meta = {"note": "searches run through Index's Postgres and Qdrant retrievers; latency is "
                    "per question on a laptop with local Docker stores and excludes embedding the "
                    "question. The cross-encoder is cross-encoder/ms-marco-MiniLM-L-6-v2 on CPU.",
            "reference": REFERENCE}
    md = render(results, meta)
    print(md)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.md").write_text(md + "\n", encoding="utf-8")
    (args.out / "results.json").write_text(json.dumps({**meta, "results": results}, indent=2) + "\n",
                                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    with rls.bypass():   # an admin script: it creates its own organisation and workspaces
        sys.exit(main())
