"""Unit tests for token-aware chunking (no OpenAI, no network)."""

import tiktoken

from app.rag.chunking import Chunk, chunk_pages, chunk_text
from app.rag.parser import PageContent

_enc = tiktoken.get_encoding("cl100k_base")


def _count(text: str) -> int:
    return len(_enc.encode(text))


def test_no_empty_chunks_and_size_respected():
    text = "Short paragraph one.\n\n" + "word " * 3000
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    for c in chunks:
        assert c.strip()
        assert _count(c) <= 200


def test_overlap_is_respected():
    # Enough distinct sentences to force multiple chunks.
    text = " ".join(f"Sentence number {i} talks about finance topic {i}." for i in range(120))
    overlap = 30
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=overlap)
    assert len(chunks) >= 2
    # Second chunk must start with the token-tail of the first chunk.
    tail = _enc.decode(_enc.encode(chunks[0])[-overlap:])
    assert chunks[1].startswith(tail)


def test_long_text_splits_into_multiple_chunks():
    text = ("alpha beta gamma delta. " * 500).strip()
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 3


def test_chunk_pages_metadata_present():
    pages = [PageContent(page=2, text="Revenue was strong. " * 200),
             PageContent(page=5, text="Costs fell sharply.")]
    chunks = chunk_pages(
        pages, doc_name="report.pdf", doc_id="abc123", chunk_size=100, chunk_overlap=10
    )
    assert chunks
    for c in chunks:
        assert isinstance(c, Chunk)
        assert c.doc_name == "report.pdf"
        assert c.doc_id == "abc123"
        assert c.page in (2, 5)
        assert c.chunk_id
        # page-5 chunk must come from the short page -> exactly one chunk
    page5 = [c for c in chunks if c.page == 5]
    assert len(page5) == 1 and "Costs fell" in page5[0].text
