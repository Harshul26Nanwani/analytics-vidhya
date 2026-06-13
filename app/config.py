"""Application configuration via environment variables."""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # LLM
    ANTHROPIC_API_KEY: str = ""
    LLM_MODEL: str = "claude-sonnet-4-6"
    LLM_MAX_TOKENS: int = 1024

    # Embeddings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Vector store
    VECTOR_STORE_PATH: str = "./data/vectorstore"
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # Dataset
    DATA_PATH: str = "./data/stackoverflow"
    MAX_ROWS: int = 50_000   # rows to index (manageable for free tier)

    # API
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
