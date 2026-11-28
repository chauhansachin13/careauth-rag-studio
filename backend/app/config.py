"""Application settings and path resolution."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for CareAuth RAG Studio."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    project_root: Path = Path(__file__).resolve().parents[2]
    careauth_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    careauth_lora_base_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    careauth_llm_provider: str = "offline"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    careauth_api_port: int = 8104
    careauth_use_hash_embeddings: bool = False

    @property
    def policies_dir(self) -> Path:
        return self.project_root / "data" / "policies"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def lora_adapter_dir(self) -> Path:
        return self.artifacts_dir / "lora_adapter"

    @property
    def lora_metrics_path(self) -> Path:
        return self.artifacts_dir / "lora_metrics.json"

    @property
    def rag_eval_path(self) -> Path:
        return self.artifacts_dir / "rag_eval.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton application settings."""
    return Settings()
