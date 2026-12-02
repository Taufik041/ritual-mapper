from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rm:rm@localhost:5432/rituals"
    session_gap_minutes: int = 10
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    min_cluster_size: int = 8
    llm_provider: str = "ollama/qwen2.5:7b"
    llm_samples: int = 3
    prompt_version: str = "v1"
    min_ari: float = 0.6


settings = Settings()
