"""Step 3: embed each session's activity sequence locally and store in pgvector."""


def embed_sessions(model_name: str, batch_size: int = 256) -> int:
    """Encode sessions.sequence (normalized) and upsert into session_embeddings."""
    raise NotImplementedError
