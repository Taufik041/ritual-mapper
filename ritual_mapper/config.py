"""All settings come from the environment / .env, so switching backends (ngram <-> sbert,
mock <-> OpenAI <-> Ollama) never needs a code change."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rm:rm@localhost:5432/rituals"

    # sessionize
    session_gap_minutes: int = 10

    # embed: "ngram" (TF-IDF over steps, default) or "sbert" (needs `uv sync --group sbert`)
    embed_backend: str = "ngram"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # cluster
    min_session_events: int = 3
    min_cluster_size: int = 15
    cluster_merge_sim: float = 0.5       # cosine: merge variant clusters / attach outliers above this

    # label: "mock" (offline, deterministic) or "openai" (any OpenAI-compatible API, incl. Ollama)
    llm_backend: str = "mock"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None      # None = api.openai.com; Ollama: http://<host>:11434/v1
    llm_api_key: str | None = None       # falls back to OPENAI_API_KEY
    openai_api_key: str | None = None
    llm_mode: str = "tools"              # instructor mode: "tools" (OpenAI) or "json" (Ollama)
    llm_samples: int = 3
    llm_temperature: float = 0.3
    prompt_version: str = "v2"            # v2 = automation rubric

    # evaluate (CI gate)
    min_ari: float = 0.6


settings = Settings()
