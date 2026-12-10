"""Application settings from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    embed_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    min_similarity: float = 0.35

    chroma_path: str = "./chroma_data"
    embed_batch_size: int = 64

    max_upload_mb: int = 25
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 4

    retrieval_mode: str = "vector"


@lru_cache
def get_settings() -> Settings:
    return Settings()
