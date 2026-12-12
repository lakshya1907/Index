import json
import math

import pytest

from app.evaluation import beir as B
from app.integrations.local.embedder import BGE_QUERY_INSTRUCTION, LocalEmbedder, LocalEmbeddingError


def _write(folder, corpus, queries, qrels):
    (folder / "qrels").mkdir(parents=True)
    (folder / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in corpus) + "\n")
    (folder / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries) + "\n")
    (folder / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n" + "".join(f"{q}\t{d}\t{s}\n" for q, d, s in qrels))


def test_load_keeps_only_judged_queries(tmp_path):
    _write(tmp_path / "tiny",
           [{"_id": "d1", "title": "Aspirin", "text": "reduces fever"}, {"_id": "d2", "title": "", "text": "x"}],
           [{"_id": "q1", "text": "what lowers fever"}, {"_id": "q2", "text": "unjudged"}],
           [("q1", "d1", 2), ("q1", "d2", 1)])
    ds = B.load_beir(tmp_path / "tiny")
    assert ds.name == "tiny"
    assert ds.queries == {"q1": "what lowers fever"}
    assert ds.qrels == {"q1": {"d1": 2, "d2": 1}}
    assert B.BeirDataset.passage(*ds.corpus["d1"]) == "Aspirin\nreduces fever"
    assert B.BeirDataset.passage(*ds.corpus["d2"]) == "x"


def test_load_rejects_qrels_for_unknown_passages(tmp_path):
    _write(tmp_path / "bad", [{"_id": "d1", "title": "", "text": "a"}], [{"_id": "q1", "text": "q"}],
           [("q1", "missing", 1)])
    with pytest.raises(ValueError, match="1 unknown passages"):
        B.load_beir(tmp_path / "bad")


def test_graded_ndcg_uses_linear_gain_like_trec_eval():
    grades = {"a": 2, "b": 1}
    # ranked b, x, a: DCG = 1/log2(2) + 2/log2(4) = 2; ideal a, b: 2 + 1/log2(3)
    assert B.ndcg_at_k(["b", "x", "a"], grades, 10) == pytest.approx(2 / (2 + 1 / math.log2(3)))
    assert B.ndcg_at_k(["a", "b"], grades, 10) == pytest.approx(1.0)
    assert B.ndcg_at_k(["x", "y"], grades, 10) == 0.0
    assert B.ndcg_at_k(["x", "a"], grades, 1) == 0.0          # cut at k


def test_zero_grades_are_not_relevant():
    grades = {"a": 0, "b": 1}
    assert B.recall_at_k(["a"], grades, 10) == 0.0
    assert B.mrr_at_k(["a", "x", "b"], grades) == pytest.approx(1 / 3)
    assert B.ndcg_at_k(["b"], grades, 10) == pytest.approx(1.0)


def test_mrr_only_counts_the_first_ten():
    assert B.mrr_at_k(["x"] * 10 + ["a"], {"a": 1}) == 0.0


def test_score_run_averages_and_counts_missing_queries_as_zero():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    scores = B.score_run({"q1": ["a"]}, qrels, depth=100)
    assert scores["ndcg@10"] == 0.5 and scores["recall@100"] == 0.5
    assert "recall@100" not in B.score_run({"q1": ["a"]}, qrels, depth=10)


class FakeModel:
    def __init__(self, value=1.0):
        self.value, self.seen = value, []

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **kw):
        self.seen.extend(texts)
        return [[self.value, 0.0] for _ in texts]


def test_local_embedder_prefixes_questions_not_passages():
    model = FakeModel()
    e = LocalEmbedder("BAAI/bge-small-en-v1.5", model=model)
    assert e.dim == 2 and e.name == "local-bge-small-en-v1.5-2"
    e.embed(["a passage"])
    e.embed_query("a question")
    assert model.seen == ["a passage", BGE_QUERY_INSTRUCTION + "a question"]
    assert LocalEmbedder("sentence-transformers/all-MiniLM-L6-v2", model=FakeModel()).query_instruction == ""


def test_local_embedder_refuses_nan():
    with pytest.raises(LocalEmbeddingError):
        LocalEmbedder(model=FakeModel(float("nan"))).embed(["x"])
