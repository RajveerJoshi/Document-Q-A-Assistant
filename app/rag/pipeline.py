"""RAG pipeline: retrieve -> threshold -> prompt -> stream -> sources."""

from __future__ import annotations
from collections.abc import AsyncIterator
from app.config import Settings
from app.guardrails.pii import mask_pii
from app.observability.logging import get_logger
from app.rag.prompts import build_messages
from app.rag.retriever import Retriever, RetrievedChunk
from app.rag.vectorstore import VectorStore
from app.services.llm_client import LLMClient

log = get_logger("pipeline")
FALLBACK = "I don't know based on the provided documents."


class RagPipeline:
    def __init__(
        self, llm: LLMClient, vector_store: VectorStore, settings: Settings
    ) -> None:
        self.llm = llm
        self.vector_store = vector_store
        self.settings = settings
        self.retriever = Retriever(vector_store, llm, settings)

    async def answer(self, question: str) -> AsyncIterator[dict]:
        masked_question, pii_hits = mask_pii(question)
        if pii_hits:
            log.info("pii_masked", extra={"pii_fields": pii_hits})

        chunks = await self.retriever.retrieve(masked_question)
        best_vector = max(
            (c.vector_score for c in chunks if c.vector_score is not None),
            default=-1.0,
        )
        log.info(
            "retrieval_complete",
            extra={
                "retrieved_count": len(chunks),
                "top_score": round(best_vector, 4),
            },
        )

        if not chunks or best_vector < self.settings.min_similarity:
            yield {"event": "token", "data": {"text": FALLBACK}}
            yield {"event": "sources", "data": {"sources": []}}
            yield {"event": "done", "data": {}}
            return

        messages = build_messages(masked_question, chunks)
        async for token in self.llm.chat_stream(messages):
            yield {"event": "token", "data": {"text": token}}

        sources = [self._source(c) for c in chunks]
        yield {"event": "sources", "data": {"sources": sources}}
        log.info(
            "generation_complete",
            extra={
                "prompt_tokens": self.llm.last_usage["prompt_tokens"],
                "completion_tokens": self.llm.last_usage["completion_tokens"],
            },
        )
        yield {"event": "done", "data": {}}

    @staticmethod
    def _source(c: RetrievedChunk) -> dict:
        return {"doc_name": c.doc_name, "page": c.page, "score": round(c.score, 4)}
