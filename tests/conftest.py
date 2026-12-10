"""Shared test fixtures: FakeLLM + FakeVectorStore."""

import hashlib
import math
import os
import re
import tempfile

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
os.environ.setdefault("CHROMA_PATH", tempfile.mkdtemp(prefix="findoc-test-"))

import pytest
from fastapi.testclient import TestClient
from app.config import get_settings
from app.deps import get_pipeline
from app.main import app
from app.rag.chunking import Chunk
from app.rag.pipeline import RagPipeline

DIM = 128
_WORD = re.compile(r"[a-z0-9]+")


def bag_of_words_vec(text: str) -> list[float]:
    v = [0.0] * DIM
    for tok in _WORD.findall(text.lower()):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class FakeLLM:
    def __init__(self) -> None:
        self.last_usage = {"prompt_tokens": 11, "completion_tokens": 4}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [bag_of_words_vec(t) for t in texts]

    async def chat_stream(self, messages, temperature: float = 0.1):
        for tok in ["Revenue ", "grew ", "12%."]:
            yield tok


class FakeVectorStore:
    def __init__(self) -> None:
        self.items: list[tuple[Chunk, list[float]]] = []
        self.revision = 0

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self.items.extend(zip(chunks, embeddings))
        self.revision += 1

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.items = [it for it in self.items if it[0].doc_id != doc_id]
        self.revision += 1

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def search(self, query_vec, k: int, where: dict | None = None) -> list[dict]:
        scored = sorted(
            ((self._cosine(query_vec, vec), c) for c, vec in self.items),
            key=lambda t: t[0],
            reverse=True,
        )[:k]
        return [
            {
                "text": c.text,
                "metadata": {
                    "doc_name": c.doc_name,
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                },
                "score": round(sim, 4),
            }
            for sim, c in scored
        ]

    def get_all(self) -> dict:
        return {
            "ids": [c.chunk_id for c, _ in self.items],
            "documents": [c.text for c, _ in self.items],
            "metadatas": [
                {
                    "doc_name": c.doc_name,
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                }
                for c, _ in self.items
            ],
        }


@pytest.fixture
def fake_store() -> FakeVectorStore:
    store = FakeVectorStore()
    chunk = Chunk(
        text=(
            "The company reported revenue growth of twelve percent year over "
            "year driven by subscription sales across all regions."
        ),
        doc_name="acme_annual_report.pdf",
        doc_id="doc-acme",
        page=3,
        chunk_id="doc-acme-3-0",
    )
    store.add_chunks([chunk], [bag_of_words_vec(chunk.text)])
    return store


@pytest.fixture
def client(fake_store: FakeVectorStore):
    pipeline = RagPipeline(
        llm=FakeLLM(),
        vector_store=fake_store,
        settings=get_settings(),
    )
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
