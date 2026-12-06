from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""
    openai_api_key: str = ""
    openai_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_path: Path = Path("./storage/chroma")
    collection_name: str = "rag_documents"
    data_dir: Path = Path("./data")
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    mcp_auth_token: str = ""
    mcp_allowed_hosts: str = "localhost:*,127.0.0.1:*,[::1]:*"
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
