# BEIR results

Test splits; searches run through Index's Postgres and Qdrant retrievers; latency is per question on a laptop with local Docker stores and excludes embedding the question. The cross-encoder is cross-encoder/ms-marco-MiniLM-L-6-v2 on CPU.

## scifact (5,183 passages, 300 questions)

| configuration | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p50 ms |
|---|---:|---:|---:|---:|---:|
| Keyword: BM25 in Postgres | 0.682 | 0.645 | 0.815 | 0.920 | 102 |
| Dense: Cohere embed-v4.0 (1024-d, API) | 0.766 | 0.729 | 0.890 | 0.960 | 8 |
| Hybrid (RRF): BM25 + cohere | 0.752 | 0.724 | 0.868 | 0.970 | 118 |
| Hybrid + cross-encoder (top 30): BM25 + cohere | 0.702 | 0.665 | 0.845 | – | 874 |
| Live configuration: hybrid, 10 candidates, lexical rerank | 0.751 | 0.713 | 0.891 | – | 115 |
| Dense: bge-small-en-v1.5 (384-d, local) | 0.713 | 0.682 | 0.836 | 0.942 | 6 |
| Hybrid (RRF): BM25 + bge-small | 0.717 | 0.683 | 0.850 | 0.965 | 111 |
| Hybrid + cross-encoder (top 30): BM25 + bge-small | 0.700 | 0.665 | 0.835 | – | 857 |
| *Published: BM25, Anserini (BEIR paper)* | 0.665 | – | – | 0.908 | – |
| *Published: BM25 + MiniLM-L6 cross-encoder, top 100 (BEIR paper)* | 0.688 | – | – | – | – |
| *Published: bge-small-en-v1.5 (MTEB, model card)* | 0.713 | 0.682 | – | 0.942 | – |

## nfcorpus (3,633 passages, 323 questions)

| configuration | nDCG@10 | MRR@10 | Recall@10 | Recall@100 | p50 ms |
|---|---:|---:|---:|---:|---:|
| Keyword: BM25 in Postgres | 0.328 | 0.526 | 0.157 | 0.248 | 20 |
| Dense: Cohere embed-v4.0 (1024-d, API) | 0.404 | 0.613 | 0.206 | 0.371 | 8 |
| Hybrid (RRF): BM25 + cohere | 0.394 | 0.612 | 0.197 | 0.362 | 37 |
| Hybrid + cross-encoder (top 30): BM25 + cohere | 0.370 | 0.598 | 0.180 | – | 808 |
| Live configuration: hybrid, 10 candidates, lexical rerank | 0.395 | 0.620 | 0.200 | – | 30 |
| Dense: bge-small-en-v1.5 (384-d, local) | 0.343 | 0.528 | 0.162 | 0.311 | 6 |
| Hybrid (RRF): BM25 + bge-small | 0.361 | 0.564 | 0.170 | 0.314 | 33 |
| Hybrid + cross-encoder (top 30): BM25 + bge-small | 0.360 | 0.581 | 0.171 | – | 844 |
| *Published: BM25, Anserini (BEIR paper)* | 0.325 | – | – | 0.250 | – |
| *Published: BM25 + MiniLM-L6 cross-encoder, top 100 (BEIR paper)* | 0.350 | – | – | – | – |
| *Published: bge-small-en-v1.5 (MTEB, model card)* | 0.343 | 0.527 | – | 0.311 | – |

