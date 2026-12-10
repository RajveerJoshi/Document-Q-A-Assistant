"""Pydantic models for POST /ask."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class Source(BaseModel):
    doc_name: str
    page: int
    score: float
