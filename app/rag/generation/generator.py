from __future__ import annotations

import re
from typing import Protocol

from app.rag.types import RetrievedChunk


class LLMAnswerer(Protocol):
    def generate(self, question: str, contexts: list[RetrievedChunk]) -> dict:
        """Return {"answer": str, "citations": [ {chunk_id, snippet?} ], "usage": {...}}."""
        ...


def build_context_block(contexts: list[RetrievedChunk]) -> str:
    lines = []
    for c in contexts:
        page = c.metadata.get("page_number")
        tag = f"[chunk_id={c.id}" + (f" page={page}]" if page is not None else "]")
        lines.append(f"{tag}\n{c.text}")
    return "\n\n".join(lines)


SYSTEM_PROMPT = (
    "You answer strictly from the provided context. Cite each supporting chunk by its "
    "chunk_id. If the context is insufficient, say so explicitly and set the answer "
    "accordingly rather than guessing."
)


class StreamingLLMAnswerer(Protocol):
    def generate_stream(self, question: str, contexts: list[RetrievedChunk]):
        """Yield answer text fragments (tokens)."""
        ...


STREAM_SYSTEM_PROMPT = (
    "You answer strictly from the numbered sources provided. Write plain prose (no JSON). "
    "After each claim, cite the supporting source by its number in square brackets, e.g. [2]. "
    "If the sources do not contain the answer, say so plainly and do not guess."
)

# One bracket may name several sources: models write "[1, 2]" as well as "[1][2]".
_MARKER_RE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")


def build_numbered_context(contexts: list[RetrievedChunk]) -> str:
    """Sources numbered from 1, the numbers the streamed answer cites."""
    lines = []
    for n, c in enumerate(contexts, 1):
        page = c.metadata.get("page_number")
        name = c.metadata.get("filename") or c.metadata.get("document_id") or c.id
        lines.append(f"[{n}] ({name}" + (f", page {page})" if page is not None else ")") + f"\n{c.text}")
    return "\n\n".join(lines)


def cited_sources(answer: str, contexts: list[RetrievedChunk]) -> list[dict]:
    """Citations for every [n] marker in the answer that names a real source, in order."""
    seen, out = set(), []
    for n in (int(x) for m in _MARKER_RE.finditer(answer) for x in m.group(1).split(",")):
        if 1 <= n <= len(contexts) and n not in seen:
            seen.add(n)
            c = contexts[n - 1]
            out.append({"n": n, "chunk_id": c.id, "document_id": c.metadata.get("document_id"),
                        "filename": c.metadata.get("filename"), "page_number": c.metadata.get("page_number"),
                        "score": c.score})
    return out
