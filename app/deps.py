"""Dependency injection for FastAPI Depends()."""

from __future__ import annotations
from typing import TYPE_CHECKING, Annotated
from fastapi import Depends, Request
from app.config import Settings, get_settings
from app.services.llm_client import LLMClient
from app.rag.pipeline import RagPipeline
from app.rag.vectorstore import VectorStore

if TYPE_CHECKING:
    pass


def get_llm_client(request: Request) -> LLMClient:
    return request.app.state.llm


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_pipeline(request: Request) -> RagPipeline:
    return request.app.state.pipeline


SettingsDep = Annotated[Settings, Depends(get_settings)]
LLMClientDep = Annotated[LLMClient, Depends(get_llm_client)]
VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
PipelineDep = Annotated[RagPipeline, Depends(get_pipeline)]
