"""Token-aware recursive chunking."""

import re
from dataclasses import dataclass
import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    doc_name: str
    doc_id: str
    page: int
    chunk_id: str


def _count(text: str) -> int:
    return len(_enc.encode(text))


def _decode(ids: list[int]) -> str:
    return _enc.decode(ids)


def _hard_split(text: str, size: int) -> list[str]:
    ids = _enc.encode(text)
    return [_decode(ids[i : i + size]) for i in range(0, len(ids), size)]


def _split_small(text: str, size: int) -> list[str]:
    if _count(text) <= size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) > 1:
        out: list[str] = []
        for p in paragraphs:
            out.extend(_split_small(p, size))
        return out

    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    if len(sentences) > 1:
        out = []
        for s in sentences:
            out.extend(_split_small(s, size))
        return out

    words = text.split()
    if len(words) > 1:
        out = []
        cur: list[str] = []
        for w in words:
            if _count(" ".join(cur + [w])) <= size:
                cur.append(w)
            else:
                if cur:
                    out.append(" ".join(cur))
                cur = [w]
        if cur:
            out.append(" ".join(cur))
        return [piece for p in out for piece in ([p] if _count(p) <= size else _hard_split(p, size))]

    return _hard_split(text, size)


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    pieces = _split_small(text, chunk_size)
    chunks: list[str] = []
    cur = ""

    for piece in pieces:
        candidate = piece if not cur else f"{cur}\n{piece}"
        if _count(candidate) <= chunk_size:
            cur = candidate
            continue
        if cur:
            chunks.append(cur)
            tail = _decode(_enc.encode(cur)[-chunk_overlap:]) if chunk_overlap > 0 else ""
            merged = f"{tail}\n{piece}" if tail else piece
            cur = merged if _count(merged) <= chunk_size else piece
        else:
            cur = piece
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


def chunk_pages(
    pages: list,
    *,
    doc_name: str,
    doc_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    out: list[Chunk] = []
    for p in pages:
        for i, text in enumerate(chunk_text(p.text, chunk_size, chunk_overlap)):
            out.append(
                Chunk(
                    text=text,
                    doc_name=doc_name,
                    doc_id=doc_id,
                    page=p.page,
                    chunk_id=f"{doc_id[:12]}-{p.page}-{i}",
                )
            )
    return out
