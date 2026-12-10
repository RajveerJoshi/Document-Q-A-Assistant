"""Batched embedding calls."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.services.llm_client import LLMClient


async def embed_texts(
    llm: "LLMClient", texts: list[str], batch_size: int = 64
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        vectors.extend(await llm.embed(texts[i : i + batch_size]))
    return vectors
