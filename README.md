# Index: Knowledge Intelligence Platform

[![CI](https://github.com/lakshya1907/Index/actions/workflows/ci.yml/badge.svg)](https://github.com/lakshya1907/Index/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.20-DC244C?style=flat-square)](https://qdrant.tech/)

> Ask questions of your organisation's documents and get answers grounded in cited
> passages, with retrieval quality that is measured, not assumed.

**Index** is a multi-tenant retrieval-augmented generation (RAG) platform. Teams upload
documents into isolated workspaces, ask questions in a web UI or over the API, and get
streamed answers whose every citation is checked against the passages actually
retrieved. A built-in evaluation framework scores each retrieval configuration against
labelled questions, so changes to search are judged by numbers rather than by feel.

It runs entirely on free tiers: Cohere for embeddings, Gemini for answers, Postgres on
Neon, Qdrant Cloud and Render. Or it runs fully offline, with no keys at all.

**Live demo:** [index-9plj.onrender.com](https://index-9plj.onrender.com), with the
Kubernetes docs loaded. The free instance sleeps when idle, so the first request can
take about 30 seconds.

---

## Highlights

- **Hybrid retrieval.** BM25 keyword search implemented inside Postgres, vector search
  in Qdrant, merged with Reciprocal Rank Fusion, then reranked (lexical or
  cross-encoder).
- **Grounded answers.** Answers stream over SSE with `[n]` markers; any citation that
  does not point at a retrieved passage is dropped.
- **Multi-tenant by construction.** JWT auth with rotating, revocable refresh tokens;
  owner / admin / editor / viewer roles; every search is filtered to one workspace, and
  other tenants' resources answer `404`, not `403`.
- **Measured on a real corpus.** 40 labelled questions over 185 pages of the Kubernetes
  documentation (3,133 chunks), run through the live platform. Real embeddings take
  dense MRR from 0.333 to 0.512; hybrid search finds the answer in the top 5 for 72.5%
  of questions.
- **Comparable with published results.** On the public BEIR datasets SciFact and
  NFCorpus, Index's Postgres BM25 matches the BEIR paper's Anserini BM25 (nDCG@10 0.682
  vs 0.665, 0.328 vs 0.325) and its bge-small vectors reproduce the model card exactly,
  so the harness is trustworthy. With Cohere embeddings the live configuration reaches
  0.751 and 0.395.
- **Measurement that caught real bugs.** A keyword ranker with no IDF, a reranker that
  lowered recall, and a cross-encoder silently returning NaN were all found by the
  benchmarks, not by users.
- **Crash-safe ingestion.** Uploads are indexed by a worker that claims jobs from
  Postgres with leases and `SKIP LOCKED`, retries with backoff, and can be killed at any
  step: crash tests kill it at each stage and check the stores still agree, and a real
  `kill -9` mid-upload recovered on restart. A reconciler sweeps leftover vectors.
- **Tenant isolation enforced twice.** The API checks membership on every route, and
  Postgres row-level security filters every tenant table again, so a query that
  forgets its filter returns nothing. Tests run such queries on purpose.
- **Production hygiene.** Alembic migrations round-tripped in CI against Postgres 16,
  about 180 tests that run with no network, a non-root Docker image, structured JSON logs,
  request IDs and one response envelope for every endpoint.

---

## Contents

- [Results](#results)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Evaluation](#evaluation)
- [Deployment](#deployment)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Design decisions](#design-decisions)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Results

### Public benchmarks: BEIR

Two standard [BEIR](https://github.com/beir-cellar/beir) datasets, loaded into the real
stores (one workspace each in Postgres, vectors in Qdrant) and searched through the
product's own retrievers. Test splits, graded nDCG@10 as `trec_eval` computes it.
Published rows are other systems' reported results on the same splits.

| Retrieval | SciFact nDCG@10 | SciFact Recall@100 | NFCorpus nDCG@10 | NFCorpus Recall@100 |
|---|---:|---:|---:|---:|
| Keyword: BM25 in Postgres | 0.682 | 0.920 | 0.328 | 0.248 |
| Dense: bge-small-en-v1.5 (local, 384-d) | 0.713 | 0.942 | 0.343 | 0.311 |
| Dense: Cohere embed-v4.0 (1024-d) | **0.766** | 0.960 | **0.404** | **0.371** |
| Hybrid (RRF): BM25 + bge-small | 0.717 | 0.965 | 0.361 | 0.314 |
| Hybrid (RRF): BM25 + Cohere | 0.752 | **0.970** | 0.394 | 0.362 |
| Hybrid + cross-encoder (top 30): BM25 + Cohere | 0.702 | – | 0.370 | – |
| **Live configuration**: Cohere hybrid, 10 candidates, lexical rerank | 0.751 | – | 0.395 | – |
| *Published: BM25, Anserini (BEIR paper)* | *0.665* | *0.908* | *0.325* | *0.250* |
| *Published: BM25 + MiniLM cross-encoder (BEIR paper)* | *0.688* | – | *0.350* | – |
| *Published: bge-small-en-v1.5 (model card)* | *0.713* | *0.942* | *0.343* | *0.311* |

SciFact: 5,183 abstracts, 300 claims to verify. NFCorpus: 3,633 medical articles, 323
plain-language questions with graded judgements. Every configuration, with MRR@10,
Recall@10 and latency: [benchmarks/beir/results.md](benchmarks/beir/results.md).

**What the numbers show**

1. **The harness agrees with the literature.** Keyword search in Postgres scores within
   0.02 of Anserini BM25, and bge-small through Qdrant reproduces its published scores
   to three decimals. Numbers from this harness can be compared with published ones.
2. **The embedder matters most.** Cohere beats the 384-d local model by 0.05–0.06
   nDCG@10 on both sets, more than any fusion or reranking change.
3. **Fusion helps a weak embedder and slightly hurts a strong one.** RRF adds to
   bge-small on both sets (0.343 → 0.361 on NFCorpus) and costs Cohere about 0.01, while
   lifting Recall@100 on SciFact. The Kubernetes set showed the same pattern.
4. **The off-the-shelf cross-encoder lowers quality here.** ms-marco-MiniLM-L-6-v2 lands
   near its own published BEIR scores (0.70 vs 0.688, 0.37 vs 0.350) whatever it
   reranks, so on top of a stronger first stage it pulls results down, and it adds
   about 0.8 s per question on a laptop CPU. The live site's lexical rerank keeps hybrid
   quality at 30–115 ms.

### Kubernetes documentation (real corpus)

185 pages of the Kubernetes *Concepts* docs (3,133 chunks), uploaded through the API,
and 40 questions (22 that reuse the docs' own terms, 18 paraphrased) whose answers are
pinned to a passage by file and exact quote
([questions](benchmarks/kubernetes-concepts/questions.json)). Every number is measured
through the running platform (Postgres, Qdrant and the evaluation API) at top 5.

**Real embeddings:** Cohere `embed-v4.0`, 1024 dimensions.

| Retrieval | Recall@1 | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| Keyword (BM25 in Postgres) | 0.113 | 0.600 | 0.298 | 0.366 |
| Dense (Cohere) | **0.375** | 0.700 | **0.512** | **0.551** |
| Hybrid (RRF) | 0.275 | **0.725** | 0.458 | 0.511 |
| Hybrid + lexical rerank | 0.325 | 0.700 | 0.507 | 0.543 |

**By question type** (Recall@5 / MRR):

| Retrieval | Keyword questions (22) | Paraphrased questions (18) |
|---|---:|---:|
| Keyword (BM25) | 0.636 / 0.346 | 0.556 / 0.240 |
| Dense (Cohere) | **0.864 / 0.651** | 0.500 / 0.342 |
| Hybrid (RRF) | 0.818 / 0.528 | **0.611 / 0.372** |
| Hybrid + lexical rerank | 0.818 / 0.636 | 0.556 / 0.349 |

**Offline baseline:** hashed character n-gram vectors, no key needed.

| Retrieval | Recall@1 | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| Keyword, Postgres `ts_rank_cd` (before BM25) | 0.075 | 0.300 | 0.150 | 0.184 |
| Keyword, BM25 in Postgres | 0.113 | 0.600 | 0.298 | 0.366 |
| Dense (hashed n-grams) | 0.225 | 0.537 | 0.333 | 0.382 |
| Hybrid (RRF) | 0.200 | 0.613 | 0.376 | 0.434 |
| Hybrid + lexical rerank | 0.275 | 0.637 | 0.426 | 0.478 |

**What the numbers show**

1. **The real corpus exposed a ranking bug the small benchmark could not.** Postgres'
   built-in `ts_rank_cd` has no inverse document frequency, so a match on "pod"
   (present in about a thousand chunks) weighed as much as one on
   "PodDisruptionBudget". Keyword search was rewritten as BM25 over stored tsvectors,
   still inside Postgres: Recall@5 went from 0.300 to 0.600 at about 35 ms per query.
2. **Real embeddings lift dense retrieval the most** (Recall@5 0.537 → 0.700, MRR
   0.333 → 0.512), nearly all of it on keyword questions. Paraphrased questions remain
   the hard half: dense search finds their answer in the top 5 only half the time.
3. **Hybrid finds the most answers but ranks them below dense alone.** It has the best
   Recall@5 overall and on paraphrased questions, but RRF gives the weaker keyword
   ranking an equal vote and pushes the right passage out of first place (MRR 0.512 →
   0.458). The lexical reranker recovers part of that. Weighted fusion is the next
   thing to measure; the MiniLM cross-encoder lowered quality on BEIR (above).
4. **Latency.** Keyword queries take about 35 ms. Dense queries take about 400 ms
   (p50), almost all of it the embedding API call.
5. **The live deployment reproduces these numbers.** The same 40 questions, run on the
   Render deployment (Neon, Qdrant Cloud, Cohere), give identical keyword, dense and
   hybrid scores. Hybrid + rerank differs on one question, where two passages tie
   exactly and the tie is broken by chunk id, which is random per deployment (MRR
   0.520 live vs 0.507 locally). Live latency is higher on the free tier: keyword
   48 ms and dense 584 ms at p50, with a p95 near 3 s.

### Small benchmark: fictional company handbook

36 hand-labelled questions (keyword, paraphrase and multi-hop) over a fictional
handbook, measured offline. Reproduce with
`python -m app.evaluation.cli benchmarks/halcyon-handbook`.

| Retrieval | Recall@1 | Recall@5 | MRR |
|---|---:|---:|---:|
| Sparse (BM25) | 0.681 | 0.903 | 0.812 |
| Dense (hashed n-grams) | 0.653 | 0.875 | 0.801 |
| Hybrid (RRF) | 0.681 | 0.931 | 0.831 |
| Hybrid + lexical rerank | 0.708 | 0.931 | 0.850 |
| **Hybrid + cross-encoder rerank** (pool of 10) | **0.833** | **0.958** | **0.919** |

- The cross-encoder gives the largest gain, mostly on paraphrased questions, for about
  40 ms per query on CPU.
- This benchmark caught two bugs before they shipped: a Jaccard reranker that *lowered*
  Recall@5 to 0.806, and a cross-encoder silently returning NaN scores, which looked
  like "no improvement". Both are written up in
  [ADR-0004](docs/adr/0004-evaluation-framework.md).

Both benchmarks are small (one question moves Recall@5 by 0.025 to 0.03). They are
for comparing configurations and catching regressions, not for claims about other
corpora.

---

## Architecture

```mermaid
flowchart TB
    client["Web UI / API client"] -->|"HTTPS + JWT"| api["FastAPI platform<br/>auth · RBAC · workspace scoping"]

    subgraph ingest["Ingestion worker"]
        direction TB
        queue["Job queue in Postgres<br/>lease · retries · SKIP LOCKED"] --> extract
        extract["Extract text<br/>PDF pages · Markdown sections"] --> chunk["Chunk<br/>by section, about 1,000 chars"]
        chunk --> embedDocs["Embed passages<br/>Cohere · search_document"]
    end

    subgraph ask["Ask"]
        direction TB
        embedQ["Embed question<br/>Cohere · search_query"] --> dense["Vector search<br/>Qdrant"]
        bm25["BM25 keyword search<br/>Postgres tsvector + GIN"]
        dense --> rrf["Reciprocal Rank Fusion"]
        bm25 --> rrf
        rrf --> rerank["Rerank<br/>lexical or cross-encoder"]
        rerank --> answer["Answer with [n] citations<br/>Gemini · citations validated"]
    end

    api -->|"202, queued"| queue
    api --> embedQ
    api --> bm25
    chunk --> pg[("PostgreSQL<br/>users · orgs · documents<br/>chunks · eval runs")]
    embedDocs --> qdrant[("Qdrant<br/>one point per chunk")]
    pg -.-> bm25
    qdrant -.-> dense
```

- **PostgreSQL is the source of truth** and also runs keyword search: BM25 over a
  stored, GIN-indexed tsvector per chunk. **Qdrant holds only vectors**, and a point's
  id is its chunk's id, so both retrievers return the same ids for fusion
  ([ADR-0001](docs/adr/0001-backend-foundation.md),
  [ADR-0003](docs/adr/0003-rag-engine.md)).
- **Indexing happens in a worker, and any step can crash.** An upload stores the file
  and queues a job, and answers `202` at once. The worker (inside the API process, or
  `python -m app.worker` on its own) claims jobs with `FOR UPDATE SKIP LOCKED` and a
  lease; a worker that dies loses its job to another when the lease runs out. Each
  attempt can safely run twice: it clears what an earlier attempt left, chunk ids are
  derived from the document and position so a re-run overwrites rather than
  duplicates, and the final commit only lands while the worker still owns the job.
  Chunk rows commit after their vectors, so a crash can leave vectors without rows but
  never rows without vectors. Failures retry with backoff (10 s, 60 s), then the
  document is marked failed with the stage and error, and the page offers Retry.
- **A reconciler checks the two stores agree.** Every 10 minutes it fails jobs whose
  worker died on the last attempt and deletes vectors with no live document. Drifted
  documents are reported, and re-embedded only on request
  (`python -m app.worker reconcile --repair`), since that costs API calls. It refuses
  to delete most of a collection, which would mean it is pointed at the wrong one.
- **Tenant isolation is checked in the API, then again in Postgres.** A caller who is
  not a member of an organisation gets `404`, so other tenants' existence is never
  revealed, and both retrievers refuse to search without a workspace filter
  ([ADR-0002](docs/adr/0002-auth-rbac.md)). Under that, row-level security policies
  on every tenant table show a transaction only the organisation its membership check
  proved. Each transaction runs as a restricted role, so the policies hold even for a
  superuser login, and with no organisation set the tables look empty. The worker
  and reconciler, which work across tenants by design, opt out explicitly
  ([ADR-0005](docs/adr/0005-row-level-security.md)).
- **Passages and questions are embedded differently** (`search_document` vs
  `search_query`), the asymmetric setup the embedding model is trained for.
- **The pipeline is built from injected stages** (retriever, reranker, generator), so
  every stage is testable offline and swappable by configuration
  ([ADR-0003](docs/adr/0003-rag-engine.md)).

---

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI (async), Pydantic v2, SSE streaming |
| Data | PostgreSQL 16, SQLAlchemy 2.0 (asyncpg + psycopg), Alembic |
| Search | BM25 in Postgres (`tsvector`, GIN), Qdrant 1.20, Reciprocal Rank Fusion |
| Models | Cohere `embed-v4.0` (embeddings), Gemini `3.5-flash-lite` (answers), optional cross-encoder (sentence-transformers) |
| Auth | PyJWT access and refresh tokens, pbkdf2-sha256 password hashing |
| Frontend | One static page, no build step; all text set through text nodes |
| Ops | Docker (non-root), Docker Compose, GitHub Actions, Render, Neon, Qdrant Cloud |

Provider choice is configuration, not code: `EMBEDDER` and `GENERATOR` also accept
`openai`, and `hashing` / `extractive` run everything offline.

---

## Quick start

### With Docker

```bash
cp .env.example .env    # add COHERE_API_KEY and GEMINI_API_KEY (both free), or see "Offline" below
docker compose up --build postgres qdrant api-v2
python scripts/smoke.py http://localhost:8001    # end-to-end: sign up, upload, ask, isolation, delete
```

| Service | URL |
|---|---|
| Web UI (sign up, create a workspace, upload, ask) | http://localhost:8001 |
| Interactive API docs | http://localhost:8001/docs |
| Postgres (published on 5433 so it doesn't clash with a local one) | `localhost:5433` |

Migrations run when the container starts.

### Getting the free keys

- **Cohere** (embeddings): sign up at [dashboard.cohere.com](https://dashboard.cohere.com)
  and copy the trial key. Trial keys allow 40 calls a minute (up to 96 texts each) and 1,000 calls a month.
  Uploads and questions each cost about one call, so a trial key covers a corpus of
  this size plus a few hundred questions a month.
- **Gemini** (answers): in [Google AI Studio](https://aistudio.google.com), choose
  *Get API key*. No card is needed. Free-tier inputs may be used by Google to improve
  its products, so upload only documents you are happy to share.

### Without Docker

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements/dev.txt
cp .env.example .env                         # keys, plus DATABASE_URL for your Postgres

docker run -p 6333:6333 qdrant/qdrant        # vector store
alembic upgrade head                         # create the schema
uvicorn app.main:app --port 8001 --reload    # API and web UI
```

### Offline

```bash
EMBEDDER=hashing GENERATOR=extractive
```

runs the whole platform with no keys and no network: hashed character n-gram vectors
and answers that quote the best-matching sentence. Good for seeing every part work and
for tests, not for judging answer quality.

---

## Configuration

Settings are read from environment variables or `.env`; [.env.example](.env.example)
documents each one.

**Models and providers**

| Variable | Purpose | Default |
|---|---|---|
| `EMBEDDER` | `cohere`, `gemini`, `openai`, or `hashing` (offline) | `cohere` |
| `GENERATOR` | `gemini`, `openai`, or `extractive` (offline) | `gemini` |
| `COHERE_API_KEY` | Needed for `EMBEDDER=cohere` | unset |
| `GEMINI_API_KEY` | Needed for `GENERATOR=gemini` or `EMBEDDER=gemini` | unset |
| `OPENAI_API_KEY` | Needed for the `openai` options and the legacy console | unset |
| `COHERE_EMBED_MODEL` / `COHERE_EMBED_DIM` | Cohere model and vector size (256, 512, 1024 or 1536) | `embed-v4.0` / `1024` |
| `GEMINI_CHAT_MODEL` | Gemini model for answers | `gemini-3.5-flash-lite` |
| `GEMINI_EMBED_MODEL` / `GEMINI_EMBED_DIM` / `GEMINI_EMBED_BATCH` | Gemini embeddings (free tier: 1,000 texts a day) | `gemini-embedding-001` / `768` / `16` |
| `EMBED_MODEL` / `EMBED_DIM` / `CHAT_MODEL` | OpenAI models | `text-embedding-3-small` / `1536` / `gpt-4o-mini` |

**Retrieval**

| Variable | Purpose | Default |
|---|---|---|
| `RERANKER` | `none`, `lexical`, or `cross-encoder` (needs `requirements/rerank.txt`, which pulls in PyTorch) | `lexical` |
| `RERANK_CANDIDATE_K` | How many fused results the reranker scores | `10` |
| `DEFAULT_TOP_K` | Passages used for an answer | `5` |

**Data stores**

| Variable | Purpose | Default |
|---|---|---|
| `DATABASE_URL` | Postgres URL. A plain `postgresql://…` (as Neon gives it) works; driver-specific URLs are derived from it | local Postgres |
| `SYNC_DATABASE_URL` | Only to override the derived sync URL (Alembic, keyword search) | derived |
| `QDRANT_URL` / `QDRANT_API_KEY` | Vector store | `http://localhost:6333` |
| `QDRANT_COLLECTION` | Collection for chunk vectors. Its vector size is fixed, so use a new name when changing embedder (`.env.example` uses `index_chunks_cohere1024`) | `index_chunks` |

**Security and operation**

| Variable | Purpose | Default |
|---|---|---|
| `ENVIRONMENT` | `development`, `test`, or a deployed name | `development` |
| `JWT_SECRET` | Signing key; outside development it must be set and at least 32 bytes, or start-up fails | development-only value |
| `REGISTRATION_OPEN` | `false` closes sign-up; add accounts with `scripts/add_member.py` | `true` |
| `CORS_ORIGINS` | Comma-separated allowed origins | `*` |
| `MAX_UPLOAD_MB` | Upload size limit | `25` |

---

## API reference

Every response uses one envelope: `{"data": ...}` on success and
`{"error": {"code", "message", "details"?}}` on failure. Every response carries an
`X-Request-ID`. Interactive docs are served at `/docs`.

All paths below are under `/api/v1`.

| Method | Path | Access |
|---|---|---|
| `POST` | `/auth/register` | Public unless `REGISTRATION_OPEN=false`. Creates the user, an organisation, an owner membership and a default workspace |
| `POST` | `/auth/login` | Public |
| `POST` | `/auth/refresh` | Refresh token. Issues a new pair and revokes the old refresh token |
| `POST` | `/auth/logout` | Revokes the refresh token |
| `GET` | `/auth/me` | Signed in |
| `GET` | `/organizations` | Signed in; only the caller's organisations |
| `GET` / `POST` | `/organizations/{org}/workspaces` | Member / editor |
| `GET` / `POST` | `/organizations/{org}/workspaces/{ws}/documents` | Member / editor. Upload is multipart PDF, TXT or Markdown; answers `202` with the document `processing` |
| `GET` / `DELETE` | `…/documents/{doc}` | Member / editor. Status, the job's progress (`job_status`, `stage`, `attempts`), and the last error. Deleting cancels a pending job |
| `POST` | `…/documents/{doc}/retry` | Editor. Queues a failed document again from the stored file |
| `POST` | `/organizations/{org}/workspaces/{ws}/chat` | Member. A grounded answer with citations, searching only this workspace |
| `POST` | `…/chat/stream` | Member. SSE events: `sources`, then `token`…, then `done` with the parsed citations |
| `GET` / `POST` | `…/evaluations/datasets` | Member / editor. Items name relevant passages by chunk id or by `{"filename", "quote"}` |
| `GET` / `POST` | `…/datasets/{dataset}/runs` | Member / editor. A run scores retrieval, and answers too if `generate` is set |
| `GET` | `…/datasets/{dataset}/runs/{run}` | Member. Summary plus one result per question |
| `GET` | `/health` | Public |

```bash
# sign up (creates an organisation and a default workspace)
curl -s -X POST localhost:8001/api/v1/auth/register -H 'Content-Type: application/json' \
  -d '{"email":"ada@example.com","password":"a-long-password","full_name":"Ada","organization_name":"Acme"}'

# upload a document and ask about it
WS=localhost:8001/api/v1/organizations/$ORG/workspaces/$WORKSPACE
curl -s -X POST $WS/documents -H "Authorization: Bearer $TOKEN" -F file=@handbook.pdf   # 202, queued
curl -s $WS/documents -H "Authorization: Bearer $TOKEN"                                   # until "indexed"
curl -s -X POST $WS/chat -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"How fast must a SEV1 be escalated?","top_k":5}'
```

---

## Evaluation

[`app/evaluation/`](app/evaluation) scores any pipeline configuration against a
labelled dataset.

| Measures | Metrics |
|---|---|
| Retrieval | Recall@k, Precision@k, Hit@k, MRR, nDCG@k |
| Answers | Token F1 against a reference answer; citation precision and recall against the labelled passages; a lexical faithfulness proxy (share of answer sentences supported by the cited evidence) |
| Breakdown | Per question type, plus latency p50 / p95. A metric that exists for only some questions reports its own count |

Datasets and runs are stored per workspace with one row per question, so a weak score
can be traced to the exact questions and passages behind it. Runs only see their own
workspace's chunks.

**Labelling by quote, not by id.** A question can name the passage that answers it by
file name and an exact quote. The server resolves quotes to chunks when the dataset is
created and rejects any it cannot find, so a typo fails loudly instead of quietly
scoring zero, and labels survive re-chunking.

### Reproduce the BEIR results

```bash
pip install -r requirements/rerank.txt          # sentence-transformers, for bge-small and the cross-encoder
mkdir -p corpus/beir && cd corpus/beir
for d in scifact nfcorpus; do
  curl -LO https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$d.zip && unzip -q $d.zip
done
cd ../..
docker compose up -d postgres qdrant && alembic upgrade head
python scripts/beir_benchmark.py                # writes benchmarks/beir/results.{md,json}
```

It needs a local Postgres and Qdrant (it refuses remote ones unless `--allow-remote`)
and creates an organization `beir-benchmark` with one workspace per dataset. Cohere
embedding uses about 100 calls of a trial key's monthly 1,000, and is slow on a trial
key (about an hour for both sets); vectors are cached in `corpus/beir/.vectors`, so
later runs cost nothing. `--embedders bge-small` runs without any key. The datasets are not committed: SciFact is CC BY-NC 2.0 and NFCorpus is for
research use.

### Reproduce the Kubernetes results

```bash
# the Kubernetes Concepts docs at a pinned commit (CC BY 4.0; not committed here)
git clone --filter=blob:none --sparse https://github.com/kubernetes/website.git k8s-website
git -C k8s-website checkout 91e8a7cbcdccfc9139b4fcd967b16710e3fb7f50
git -C k8s-website sparse-checkout set content/en/docs/concepts
python scripts/prepare_k8s_corpus.py k8s-website corpus/kubernetes

# upload all 185 pages, create the 40-question dataset, run every retrieval mode
# (about 4 minutes with a Cohere trial key)
INDEX_EMAIL=you@example.com INDEX_PASSWORD='choose-one' \
  python scripts/load_corpus.py http://localhost:8001 corpus/kubernetes \
    --workspace kubernetes --dataset benchmarks/kubernetes-concepts/questions.json
```

The loader resumes where it stopped, and it runs the evaluation only once every
document is indexed, so partial results never get reported.

### Run the handbook benchmark offline

```bash
python -m app.evaluation.cli benchmarks/halcyon-handbook                        # no keys
python -m app.evaluation.cli benchmarks/halcyon-handbook --reranker cross-encoder
```

Full reports: [docs/eval/results.md](docs/eval/results.md) and
[docs/eval/results-cross-encoder.md](docs/eval/results-cross-encoder.md).

---

## Deployment

[render.yaml](render.yaml) deploys the platform as one Docker service on Render's free
plan, with Postgres on Neon and vectors on Qdrant Cloud. [docs/deploy.md](docs/deploy.md)
covers the whole process: creating the accounts, which secrets go where, the smoke test,
loading the corpus, closing sign-up and adding a read-only demo login.

- The start script applies migrations, then serves on `$PORT`. Render's health check
  calls `/api/v1/health`.
- `JWT_SECRET` is generated by Render, and the app refuses to start in production
  without a real one.
- Sign-up is closed by default on the deployment, so strangers cannot use up the
  free-tier quotas.

[docs/demo-script.md](docs/demo-script.md) is a three-minute walkthrough for recording
a demo.

---

## Project structure

```
app/
├── api/v1/          routes, auth and role dependencies, provider wiring
├── core/            settings, password hashing and JWTs, JSON logging, errors, response envelope
├── db/  models/     async SQLAlchemy session and the 13-table data model
├── migrations/      Alembic (verified on PostgreSQL 16, round-tripped in CI)
├── ingestion/       text extraction (PDF pages, Markdown sections) and upload chunking
├── rag/             chunking, embedding, retrieval (BM25, RRF, hybrid), reranking, generation, pipeline
├── evaluation/      metrics, runner, offline baselines, benchmark CLI
├── integrations/    Cohere, Gemini, OpenAI, Qdrant and cross-encoder adapters; shared retry logic
├── services/        auth, documents, evaluations
├── worker/          ingestion worker: job claiming, indexing, reconciliation (python -m app.worker)
├── repositories/
└── web/             the web UI (one static page, served at /)
benchmarks/
├── halcyon-handbook/        small labelled benchmark (corpus and questions)
└── kubernetes-concepts/     40 questions over the Kubernetes docs, answers pinned by quote
scripts/             start-platform, smoke test, corpus preparation and loading, add_member
docs/
├── adr/             architecture decision records
├── eval/            benchmark reports
├── deploy.md
└── demo-script.md
tests/               unit and integration tests (SQLite, in-memory Qdrant, optional Postgres)
main.py  data_loader.py  vector_db.py  frontend/     the original single-user console
```

---

## Testing

```bash
pip install -r requirements/dev.txt
python -m pytest -q
```

The tests need no network and no API keys. The API runs against in-memory SQLite,
the vector-store adapters against qdrant-client's in-memory engine, and the model
providers against faked HTTP responses. The suite also enforces a benchmark floor:
hybrid must reach Recall@5 ≥ 0.90 on the handbook, and reranking must never score below
plain hybrid.

Crash tests (`tests/integration/test_worker.py`) stop the worker at each stage of a job
the way a killed process would (no cleanup, lease still held), then check that another
worker or the reconciler brings the stores back into agreement, with no duplicate or
leftover vectors.

Row-level security tests (`tests/integration/test_rls_postgres.py`) query without a
filter, with another tenant's ids, and write into another tenant's workspace, and
expect nothing back or a refusal. They also run every route on Postgres under the
policies.

Keyword search, concurrent job claiming and row-level security need real Postgres, so
those tests are skipped without one:

```bash
docker compose exec postgres createdb -U index index_test
INDEX_TEST_DATABASE_URL=postgresql+psycopg://index:index@localhost:5433/index_test python -m pytest -q
```

[CI](.github/workflows/ci.yml) runs on every push and pull request. It starts
Postgres 16, applies, rolls back and re-applies every migration, checks that the
migrations match the models (`alembic check`), then runs the full suite including the
Postgres tests.

One test runs the real cross-encoder and is opt-in, because it downloads the model:

```bash
INDEX_RUN_MODEL_TESTS=1 python -m pytest -q tests/unit/rag/test_reranking.py
```

---

## Design decisions

Each major decision is recorded with its context, the alternatives considered and how
it was verified.

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-backend-foundation.md) | Modular `app/` package; PostgreSQL for state, Qdrant for vectors only |
| [0002](docs/adr/0002-auth-rbac.md) | JWT access and refresh tokens with rotation and revocation; RBAC; `404` for other tenants |
| [0003](docs/adr/0003-rag-engine.md) | Composable RAG engine: hybrid retrieval, BM25 in Postgres, reranking, validated citations, SSE |
| [0004](docs/adr/0004-evaluation-framework.md) | Evaluation framework, benchmarks, and the reranker findings |
| [0005](docs/adr/0005-row-level-security.md) | Postgres row-level security under the API's tenant checks; a restricted role per transaction |

---

## Known limitations

- **The worker shares the web process on the free deployment.** Indexing a large file
  competes with answering questions, and a redeploy interrupts the job (another attempt
  picks it up after the 15-minute lease). `python -m app.worker` runs it separately.
- **Uploaded files wait in Postgres** (up to 25 MB each) until indexed, and are kept
  after a failure so it can be retried. Fine on Neon's free 0.5 GB for a demo; object
  storage would hold them in production.
- **A job's lease is renewed between stages, not during one.** A single stage running
  longer than the lease (15 minutes) would let another worker start the same job.
  Harmless, since attempts are idempotent, but it wastes embedding calls.
- **Row-level security covers tenant data, not identity tables.** Users, organisations,
  memberships and refresh tokens are protected by the API alone, because signing in
  has to look users up before any organisation is known. Within an organisation the
  policies do not separate workspaces; the API's workspace filter does.
- **Evaluation runs also execute inside the request.** Fine for datasets of this size;
  larger ones belong on a job queue.
- **Datasets resolve their quotes once, at creation.** Re-uploading a document gives
  its chunks new ids, so recreate the dataset after the corpus changes.
- **Keyword search recomputes document frequencies on every query** (one index lookup
  per query word). Fine at thousands of chunks; caching them per workspace is planned.
- **BEIR coverage is two small datasets.** SciFact and NFCorpus fit a Cohere trial
  key; larger sets (FiQA, TREC-COVID) would need a paid key or the local model. The
  BEIR latency column excludes embedding the question, which was done in batches to
  save calls.
- **Free tiers have limits.** Cohere trial keys allow 40 calls a minute and 1,000 calls
  a month, shared by uploads and questions, so a busy demo runs out until the month
  resets. Gemini's free tier embeds only 1,000 texts a day (hence Cohere for
  embeddings), and its free inputs may be used to improve Google's products.
- **The free deployment** has 512 MB of memory, too little for the cross-encoder, and
  sleeps when idle, so the first request after a while takes about 30 seconds.
- **Answer-quality metrics** have so far been measured only with the offline
  extractive answerer; scoring Gemini's answers on the Kubernetes set is still to do.
- **The legacy console** (`main.py`, port 8000) keeps its own index and uses OpenAI.
  Documents uploaded there are not searchable from the platform.

---

## Roadmap

- **A fine-tuned retriever.** Train an embedding model on domain questions and measure
  it against the current one.
- **Performance.** Cache document frequencies, profile the query path, and tune fusion
  weights against the benchmarks.
- **Write-up.** A technical article on what the measurements showed.

---

## Acknowledgements

- The original single-user console (`main.py`, `frontend/`) was created by
  Samarth Chaudhary; the platform grew out of it.
- The evaluation corpus is the [Kubernetes documentation](https://github.com/kubernetes/website),
  © The Kubernetes Authors, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded at a
  pinned commit and not redistributed here.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
