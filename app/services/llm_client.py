"""Async OpenAI wrapper with retry."""

from __future__ import annotations
import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
    RateLimitError,
)
from app.config import Settings


class LLMClient:
    def __init__(self, client: AsyncOpenAI, settings: Settings) -> None:
        self._client = client
        self._settings = settings
        self.last_usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    async def _call_with_retry(
        self, coro_factory: Callable[[], Awaitable[Any]]
    ) -> Any:
        delay = 1.0
        last_exc: Exception | None = None
        for attempt in range(self._settings.llm_max_retries):
            try:
                return await coro_factory()
            except (RateLimitError, APIConnectionError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code is not None and exc.status_code >= 500:
                    last_exc = exc
                else:
                    raise
            if attempt == self._settings.llm_max_retries - 1:
                raise last_exc  # type: ignore[misc]
            await asyncio.sleep(delay + random.uniform(0, delay * 0.25))
            delay = min(delay * 2, 30.0)
        raise last_exc  # type: ignore[misc]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        resp = await self._call_with_retry(
            lambda: self._client.embeddings.create(
                model=self._settings.embed_model, input=texts
            )
        )
        return [d.embedding for d in resp.data]

    async def chat_stream(
        self, messages: list[dict[str, str]], temperature: float = 0.1
    ) -> AsyncIterator[str]:
        stream = await self._call_with_retry(
            lambda: self._client.chat.completions.create(
                model=self._settings.chat_model,
                messages=messages,
                temperature=temperature,
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        async for chunk in stream:
            if chunk.usage:
                self.last_usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens or 0,
                    "completion_tokens": chunk.usage.completion_tokens or 0,
                }
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
