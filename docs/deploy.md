# Deploying Index

The platform runs as one Docker service on Render, with Postgres on Neon and vectors
on Qdrant Cloud. Embeddings come from Cohere and answers from Google's Gemini API.
All five have free tiers, so the demo costs nothing to run.

You create the accounts and paste in the secrets. Nothing secret goes in the repo.

## 1. Cohere and Gemini

**Cohere (embeddings).** At [dashboard.cohere.com](https://dashboard.cohere.com), sign
up and copy the trial API key. Trial keys are free and allow 40 calls a minute (up to
96 texts each) and 1,000 calls a month. Each uploaded page and each question costs
about one call: loading and evaluating the Kubernetes docs uses about 300, which
leaves a few hundred questions for the month. The limits show in the response
headers `x-trial-endpoint-call-limit` and `x-endpoint-monthly-call-limit`.

**Gemini (answers).**

In [Google AI Studio](https://aistudio.google.com), click *Get API key* and create one.
No card is needed. The free tier is rate limited rather than billed: if the demo gets
busy, requests are refused, not charged. Two things to know:

- Google may use what you send on the free tier to improve its products, so only
  upload public documents (the Kubernetes docs are).
- Gemini can embed too (`EMBEDDER=gemini`), but its free tier embeds only 1,000
  texts a day, so a corpus this size would take four days. That is why embeddings
  come from Cohere.

## 2. Postgres on Neon

1. Create a project in the region closest to where you'll run Render (for India,
   AWS Asia Pacific (Singapore)). New Neon projects may run Postgres 18; the
   migrations and the full test suite have been run on both 16 and 18.
2. Copy the **direct** connection string, not the pooled one. The pooler runs in
   transaction mode, which breaks asyncpg's prepared statements. It looks like
   `postgresql://user:password@ep-....neon.tech/neondb?sslmode=require&channel_binding=require`.

Paste it unchanged: the app derives the asyncpg and psycopg URLs from it. If the
host contains `-pooler`, it is the pooled string: switch pooling off in Neon's
*Connect* dialog, or remove `-pooler` from the host.

## 3. Qdrant Cloud

Create a free cluster, then copy its URL (`https://<id>.<region>.cloud.qdrant.io`; the
client assumes port 6333) and create an API key for it.

- Qdrant asks for a payment method even for the free cluster, and says it won't
  charge it.
- Free clusters exist only in some regions. On AWS the nearest one to Singapore is
  Seoul (`ap-northeast-2`), which adds a cross-region hop to each vector search.
The app creates the `index_chunks_cohere1024` collection and its payload indexes on first upload.

## 4. Render

1. *New → Blueprint*, and pick this repository. Render reads [render.yaml](../render.yaml).
2. Fill in `DATABASE_URL`, `QDRANT_URL`, `QDRANT_API_KEY`, `COHERE_API_KEY` and `GEMINI_API_KEY`.
   `JWT_SECRET` is generated for you.
3. Deploy. The start script applies the migrations, then serves on `$PORT`. One
   migration creates the `index_app` role that row-level security runs under, so the
   database user needs `CREATEROLE` (Neon's owner role has it). Without it the
   migration fails and the new version does not start.
   The service is up when `https://<name>.onrender.com/api/v1/health` returns `ok`.

Free services sleep after 15 minutes idle; the first request after that takes ~30 s.

## 5. Check it, load the corpus, close sign-up

Sign-up starts closed. Open it while you set up:

1. In Render, set `REGISTRATION_OPEN=true` (it redeploys).
2. Run the smoke test. It registers two throwaway users and checks upload, cited
   answers, streaming, tenant isolation and delete:

   ```bash
   python scripts/smoke.py https://<name>.onrender.com
   ```

3. Load the Kubernetes corpus into your own account and run the evaluation
   (see the README's *Real corpus* section for building `corpus/kubernetes`):

   ```bash
   INDEX_EMAIL=you@example.com INDEX_PASSWORD='...' \
     python scripts/load_corpus.py https://<name>.onrender.com corpus/kubernetes \
       --workspace kubernetes --dataset benchmarks/kubernetes-concepts/questions.json
   ```

4. Set `REGISTRATION_OPEN=false` again.

## 6. A read-only demo account

Viewers can ask questions and browse documents and evaluation results, but cannot
upload, delete or start evaluation runs. Create one from your machine against the
Neon database. Find your organization's slug in the output if you get it wrong:

```bash
DATABASE_URL='postgresql://...neon.tech/neondb?sslmode=require' MEMBER_PASSWORD='...' \
  python scripts/add_member.py demo@example.com <your-org-slug> viewer
```

Share that login with the demo link.

## Limits of this setup

- 512 MB of memory: the cross-encoder reranker (PyTorch) does not fit, so the
  deployment uses the lexical reranker.
- The ingestion worker runs inside the web process (`WORKER_ENABLED=true`, the
  default), because Render's background workers are not free. A redeploy interrupts a
  job in progress; it is picked up again once its 15-minute lease expires. Run
  `python -m app.worker` as a separate service (and set `WORKER_ENABLED=false` on the
  web service) to separate them.
- Uploaded files wait in Postgres until indexed, so large uploads use Neon's 0.5 GB.
- One instance, so no zero-downtime deploys: a redeploy drops in-flight requests.
