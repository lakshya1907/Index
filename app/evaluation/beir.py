"""BEIR datasets and the metrics BEIR reports, so Index's numbers compare with published ones.

A BEIR dataset is a folder with corpus.jsonl ({"_id", "title", "text"}),
queries.jsonl ({"_id", "text"}) and qrels/<split>.tsv (query-id, corpus-id,
score). Only queries that have relevance judgements in the split are evaluated.

Metrics follow trec_eval, which BEIR uses through pytrec_eval:

- nDCG@k uses graded relevance with linear gain (gain = the judged grade) and a
  log2(rank + 1) discount; the ideal ranking sorts every judged passage by grade.
  NFCorpus has grades 1 and 2, so this differs from the binary nDCG in metrics.py.
- Recall@k = judged-relevant passages in the top k / all judged-relevant passages.
- MRR@10 = 1 / rank of the first relevant passage within the top 10, else 0.

Grades of 0 or less count as not relevant."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass
class BeirDataset:
    name: str
    corpus: dict[str, tuple[str, str]]        # doc id -> (title, text)
    queries: dict[str, str]                    # query id -> text, judged queries only
    qrels: dict[str, dict[str, int]]           # query id -> {doc id: grade}

    @staticmethod
    def passage(title: str, text: str) -> str:
        """The text that gets indexed: BEIR's convention of title, then body."""
        return f"{title}\n{text}" if title.strip() else text


def load_beir(folder: Path, split: str = "test") -> BeirDataset:
    folder = Path(folder)
    corpus: dict[str, tuple[str, str]] = {}
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                corpus[str(d["_id"])] = (d.get("title") or "", d.get("text") or "")
    qrels: dict[str, dict[str, int]] = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)                                   # header: query-id corpus-id score
        for row in reader:
            if len(row) >= 3:
                qrels.setdefault(row[0], {})[row[1]] = int(row[2])
    queries: dict[str, str] = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                if str(q["_id"]) in qrels:
                    queries[str(q["_id"])] = q["text"]
    missing_q = set(qrels) - set(queries)
    missing_d = {d for judged in qrels.values() for d in judged} - set(corpus)
    if missing_q or missing_d:
        raise ValueError(f"{folder.name}: qrels name {len(missing_q)} unknown queries "
                         f"and {len(missing_d)} unknown passages")
    return BeirDataset(folder.name, corpus, queries, qrels)


def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    if not idcg:
        return 0.0
    dcg = sum(max(grades.get(d, 0), 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    return dcg / idcg


def recall_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    relevant = {d for d, g in grades.items() if g > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def mrr_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if grades.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def score_run(run: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, int]],
              depth: int) -> dict[str, float]:
    """Mean metrics over every judged query; a query missing from the run scores 0.

    Recall@100 is only reported when the run went at least 100 deep."""
    names = ["ndcg@10", "mrr@10", "recall@10"] + (["recall@100"] if depth >= 100 else [])
    totals = dict.fromkeys(names, 0.0)
    for qid, grades in qrels.items():
        ranked = list(run.get(qid, []))
        totals["ndcg@10"] += ndcg_at_k(ranked, grades, 10)
        totals["mrr@10"] += mrr_at_k(ranked, grades, 10)
        totals["recall@10"] += recall_at_k(ranked, grades, 10)
        if depth >= 100:
            totals["recall@100"] += recall_at_k(ranked, grades, 100)
    n = len(qrels) or 1
    return {name: round(v / n, 4) for name, v in totals.items()}
