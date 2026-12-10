"""Retrieval: vector + BM25 hybrid with RRF."""

from __future__ import annotations
import re
from dataclasses import dataclass
from rank_bm25 import BM25Okapi
from app.config import Settings
from app.observability.logging import get_logger
from app.rag.vectorstore import VectorStore
from app.services.llm_client import LLMClient

log = get_logger("retriever")
RRF_K = 60
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    doc_name: str
    doc_id: str
    page: int
    chunk_id: str
    vector_score: float | None
    score: float


def _tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _to_chunk(hit: dict, score: float, vector_score: float | None) -> RetrievedChunk:
    m = hit["metadata"]
    return RetrievedChunk(
        text=hit["text"],
        doc_name=m.get("doc_name", ""),
        doc_id=m.get("doc_id", ""),
        page=int(m.get("page", 0)),
        chunk_id=m.get("chunk_id", ""),
        vector_score=vector_score,
        score=score,
    )


class Retriever:
    def __init__(
        self, vector_store: VectorStore, llm: LLMClient, settings: Settings
    ) -> None:
        self._vs = vector_store
        self._llm = llm
        self._settings = settings
        self._bm25_cache: tuple[int, list, list, list, BM25Okapi | None] | None = None

    async def retrieve(self, question: str) -> list[RetrievedChunk]:
        qvec = (await self._llm.embed([question]))[0]
        vec_hits = self._vs.search(qvec, k=self._settings.top_k)

        if self._settings.retrieval_mode != "hybrid":
            return [_to_chunk(h, h["score"], h["score"]) for h in vec_hits]

        bm25_hits = self._bm25_search(question, k=self._settings.top_k * 2)
        return self._rrf_merge(vec_hits, bm25_hits)

    def _bm25_index(self) -> tuple[list, list, list, BM25Okapi | None]:
        if self._bm25_cache and self._bm25_cache[0] == self._vs.revision:
            return self._bm25_cache[1], self._bm25_cache[2], self._bm25_cache[3], self._bm25_cache[4]
        data = self._vs.get_all()
        ids, docs, metas = data["ids"], data["documents"], data["metadatas"]
        index = BM25Okapi([_tokenize(d) for d in docs]) if docs else None
        self._bm25_cache = (self._vs.revision, ids, docs, metas, index)
        return ids, docs, metas, index

    def _bm25_search(self, question: str, k: int) -> list[dict]:
        ids, docs, metas, index = self._bm25_index()
        if index is None:
            return []
        scores = index.get_scores(_tokenize(question))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        hits = []
        for i in ranked:
            if scores[i] <= 0:
                continue
            hits.append(
                {
                    "id": ids[i],
                    "text": docs[i],
                    "metadata": metas[i],
                    "bm25_score": float(scores[i]),
                }
            )
        return hits

    def _rrf_merge(
        self, vec_hits: list[dict], bm25_hits: list[dict]
    ) -> list[RetrievedChunk]:
        fused: dict[str, dict] = {}

        def add(hit_id: str, rank: int, payload: dict) -> None:
            entry = fused.setdefault(hit_id, {"rrf": 0.0, "hit": payload, "vec": None})
            entry["rrf"] += 1.0 / (RRF_K + rank)

        for rank, h in enumerate(vec_hits, start=1):
            cid = h["metadata"].get("chunk_id", "")
            add(cid, rank, {"text": h["text"], "metadata": h["metadata"]})
            fused[cid]["vec"] = h["score"]

        for rank, h in enumerate(bm25_hits, start=1):
            cid = h["id"]
            if cid not in fused:
                fused[cid] = {
                    "rrf": 0.0,
                    "hit": {"text": h["text"], "metadata": h["metadata"]},
                    "vec": None,
                }
            fused[cid]["rrf"] += 1.0 / (RRF_K + rank)

        ordered = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)
        return [
            _to_chunk(e["hit"], e["rrf"], e["vec"]) for e in ordered[: self._settings.top_k]
        ]
