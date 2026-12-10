"""Pydantic models for POST /ingest."""

from pydantic import BaseModel


class IngestResponse(BaseModel):
    doc_id: str
    doc_name: str
    chunk_count: int
    pages: int
