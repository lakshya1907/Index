# Demo video script (about 3 minutes)

A screen recording of the live deployment, https://index-9plj.onrender.com, with
the 185-page Kubernetes Concepts docs loaded. Record at 1080p with the browser at
110–125% zoom. Each beat lists what is on screen and roughly what to say; use your
own words.

## Before recording

- **Wake the site** a minute early: the free instance sleeps and the first request
  takes about 30 seconds.
- **Sign in as the owner** (`INDEX_OWNER_EMAIL` in `.env.deploy`), not the demo
  viewer, so uploading and deleting work on camera. Sign in before you start
  recording, then sign out, so the password is never typed on screen.
- **Have the upload file ready:** `corpus/demo/team-runbook.md`, a short made-up
  runbook. It is not in the repository.
- **Mind the quota:** every question costs one call from the Cohere trial key's
  1,000 a month. A full take uses about 5; a few rehearsals are fine.

## 0:00 – The problem (15 s)
**Screen:** the sign-in page, with its three steps beside the form.
**Say:** "Index is a multi-tenant RAG platform. Teams upload their documents and
get answers that cite the exact passage, and every workspace's data stays
separate. I'll show it on the 185-page Kubernetes documentation."

## 0:15 – Asking, with evidence (45 s)
**Screen:** sign in → the *Ask* tab. Ask "What is a PodDisruptionBudget for?" Let the
answer stream. Click a numbered citation in the
answer: its passage opens in the *Evidence* panel on the right.
**Say:** "Search is hybrid: BM25 keyword search in Postgres and vector search in
Qdrant, fused with reciprocal rank fusion and reranked. The answer streams with
numbered citations. The panel shows every passage it was given, and the cited ones
are marked, so you can check each claim against its source. A citation the model
makes up is never shown as a source."
**Then:** switch the search mode to *Keyword* and ask "What is the default
NodePort range?" to show an exact-term question.

## 1:00 – Documents (30 s)
**Screen:** *Documents* tab: 185 documents, about 3,100 passages. Drop
`team-runbook.md` on the upload area and watch it reach *Indexed*. Back on *Ask*,
ask "Can we deploy on Fridays?" and point at the runbook in the Evidence panel.
**Say:** "The upload returns at once and a background worker indexes it: it claims
the job from a queue in Postgres, extracts, chunks and embeds it, and writes both
stores. Every step is safe to repeat, so if the worker crashes another one picks the
job up, failures retry with backoff, and a reconciler checks the two stores agree."
**Then:** delete the runbook (the bin icon, then *Delete* in the dialog) so the
demo corpus stays clean.

## 1:30 – Isolation (20 s)
**Screen:** open the workspace menu at the top left and switch to *Default*,
which is empty. Ask "What is a PodDisruptionBudget for?" again: nothing comes
back, because nothing in this workspace matches.
**Say:** "Every search is filtered by workspace in both stores, and a search
without a workspace filter is refused outright. Another organisation gets a 404,
not a 403, so it cannot even learn that a workspace exists."

## 1:50 – Measuring it (45 s)
**Screen:** switch back to *Kubernetes* → *Evaluations* → the 40-question dataset.
The runs table shows keyword, dense, hybrid and hybrid + rerank with a bar per
metric. Open *hybrid + rerank* and scroll the per-question results: each row shows
the five retrieved passages, lit where they were the right one.
**Say:** "Each question points at the passage that answers it, so search is
measured, not eyeballed. That is how I found a real bug: Postgres' built-in
ranking has no IDF, and on this corpus keyword recall@5 was 0.30. Reimplementing
it as BM25 over the stored tsvectors took it to 0.60. Hybrid now has the best
recall, 0.725, while dense alone has the best MRR, and the table makes trade-offs
like that visible."

## 2:35 – How it's built (20 s)
**Screen:** the README's architecture diagram, then a green GitHub Actions run.
**Say:** "FastAPI with async SQLAlchemy, Postgres for metadata and keyword search,
Qdrant for vectors, JWT auth with refresh-token rotation and role-based access. CI
runs the migrations both ways and about 180 tests against a real Postgres, and it
all runs on free tiers."

## 2:55 – Close (5 s)
**Say:** "The code, the benchmarks and how to run it are linked below."

If your own evaluation numbers differ from the ones above, say yours.
