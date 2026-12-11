from app.rag.generation.citations import validate_citations
from app.rag.generation.generator import build_context_block
from app.rag.pipeline import RagPipeline
from app.rag.reranking.lexical import LexicalReranker
from app.rag.retrieval.base import HybridRetriever
from app.rag.retrieval.bm25 import BM25
from app.rag.types import RetrievedChunk


def _ctx():
    return [
        RetrievedChunk("c1", "Escalate a P1 incident to the on-call lead within 15 minutes.", 0.9,
                       {"document_id": "runbook", "page_number": 3}),
        RetrievedChunk("c2", "Coffee is served in the kitchen.", 0.2, {"document_id": "misc"}),
    ]


def test_validate_drops_unknown_and_ungrounded_citations():
    ctx = _ctx()
    cits = [
        {"chunk_id": "c1", "snippet": "Escalate a P1 incident"},   # valid
        {"chunk_id": "ghost"},                                     # unknown chunk
        {"chunk_id": "c2", "snippet": "totally fabricated text"},  # ungrounded snippet
    ]
    kept, dropped = validate_citations(cits, ctx)
    assert [k["chunk_id"] for k in kept] == ["c1"]
    assert kept[0]["document_id"] == "runbook" and kept[0]["page_number"] == 3
    assert len(dropped) == 2


def test_context_block_includes_chunk_ids():
    block = build_context_block(_ctx())
    assert "chunk_id=c1" in block and "page=3" in block


class _FakeLLM:
    def generate(self, question, contexts):
        top = contexts[0]
        return {
            "answer": "Escalate to the on-call lead within 15 minutes.",
            "citations": [{"chunk_id": top.id, "snippet": top.text[:30]},
                          {"chunk_id": "hallucinated"}],
            "usage": {"model": "fake", "prompt_tokens": 10, "completion_tokens": 5},
        }


def test_pipeline_end_to_end_with_rerank_and_citation_filtering():
    docs = [
        RetrievedChunk("c1", "Escalate a P1 incident to the on-call lead within 15 minutes.", 0,
                       {"document_id": "runbook", "page_number": 3}),
        RetrievedChunk("c2", "Coffee is served in the kitchen.", 0, {"document_id": "misc"}),
    ]
    retriever = HybridRetriever(dense=None, sparse=BM25(docs))
    pipe = RagPipeline(retriever=retriever, generator=_FakeLLM(), reranker=LexicalReranker())
    result = pipe.answer("How fast must a P1 incident be escalated?", top_k=2, mode="sparse")

    assert "15 minutes" in result.answer
    assert [c.chunk_id for c in result.citations] == ["c1"]   # hallucinated one dropped
    assert result.evidence_sufficient is True
    assert result.retrieval.reranked is True
    assert result.usage.model == "fake"


def test_pipeline_handles_no_results():
    retriever = HybridRetriever(dense=None, sparse=BM25([]))
    pipe = RagPipeline(retriever=retriever, generator=_FakeLLM())
    result = pipe.answer("anything", top_k=3, mode="sparse")
    assert result.evidence_sufficient is False
    assert result.retrieval.candidates == 0


class _FakeStream:
    def generate_stream(self, question, contexts):
        yield "Esc"
        yield "alate in 15m [1]. "
        yield "Also [7]."   # no source 7: not a citation


def test_pipeline_stream_emits_sources_tokens_done():
    from app.rag.pipeline import RagPipeline
    docs = [RetrievedChunk("c1", "Escalate a P1 incident within 15 minutes.", 0,
                           {"document_id": "runbook", "page_number": 3})]
    pipe = RagPipeline(HybridRetriever(dense=None, sparse=BM25(docs)), _FakeStream(), LexicalReranker())
    events = list(pipe.stream("How fast to escalate a P1?", top_k=1, mode="sparse"))
    assert events[0]["type"] == "sources"
    assert events[0]["data"]["sources"][0]["chunk_id"] == "c1"
    assert [e["data"]["text"] for e in events if e["type"] == "token"][:2] == ["Esc", "alate in 15m [1]. "]
    done = events[-1]
    assert done["type"] == "done" and done["data"]["evidence_sufficient"] is True
    assert [(c["n"], c["chunk_id"], c["page_number"]) for c in done["data"]["citations"]] == [(1, "c1", 3)]


def test_stream_without_markers_is_not_evidence():
    from app.rag.pipeline import RagPipeline

    class _NoCite:
        def generate_stream(self, question, contexts):
            yield "I think so."
    docs = [RetrievedChunk("c1", "Escalate a P1 incident within 15 minutes.", 0, {})]
    pipe = RagPipeline(HybridRetriever(dense=None, sparse=BM25(docs)), _NoCite())
    done = list(pipe.stream("escalate P1", top_k=1, mode="sparse"))[-1]
    assert done["data"] == {"evidence_sufficient": False, "citations": []}


def test_extractive_stream_cites_what_it_quotes():
    from app.rag.generation.extractive import ExtractiveAnswerer
    from app.rag.generation.generator import cited_sources
    ctx = [RetrievedChunk("a", "Leave is 25 days. Lunch is free.", 1.0, {}),
           RetrievedChunk("b", "Remote staff get a 500 euro stipend.", 0.5, {})]
    text = "".join(ExtractiveAnswerer().generate_stream("remote stipend amount", ctx))
    assert "500 euro stipend" in text and [c["chunk_id"] for c in cited_sources(text, ctx)] == ["b"]


def test_one_bracket_can_cite_several_sources():
    from app.rag.generation.generator import cited_sources
    ctx = [RetrievedChunk(c, "text", 1.0, {}) for c in ("a", "b", "c")]
    answer = "Restarted [1, 2]. Also [3][2], never [9] or [2,]."
    assert [c["chunk_id"] for c in cited_sources(answer, ctx)] == ["a", "b", "c"]
