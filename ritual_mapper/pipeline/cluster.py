"""Step 4: group similar sessions with HDBSCAN (cluster -1 = noise)."""


def cluster_sessions(min_cluster_size: int) -> dict[int, int]:
    """Read embeddings, run sklearn HDBSCAN (cosine via normalized vectors), write session_clusters.
    Returns {cluster_id: size}.
    """
    raise NotImplementedError


def sample_cluster(cluster_id: int, k: int = 10) -> list[dict]:
    """Pick k representative sessions (closest to the centroid) with their redacted targets."""
    raise NotImplementedError
