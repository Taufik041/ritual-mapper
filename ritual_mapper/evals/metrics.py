"""Step 6: score discovered processes against the generator's ground truth.

Each session's true label = majority ground_truth.process of its events (NULL -> "noise").

| Metric              | Question it answers                                              |
| ------------------- | ---------------------------------------------------------------- |
| ARI                 | Do clusters match true processes overall? (adjusted_rand_score)  |
| purity              | Is each cluster mostly one process?                              |
| coverage            | How many of the 5 planted processes got their own cluster?       |
| label_match         | Does the LLM's name/steps describe the matched process? (judge)  |
| label_agreement     | How often did the N samples agree? (non-determinism)             |
| mixed_session_rate  | Share of sessions holding >1 run (the v1 one-run-per-session gap)|
"""


def session_truth() -> dict[int, str]:
    raise NotImplementedError


def ari(truth: dict[int, str], clusters: dict[int, int]) -> float:
    raise NotImplementedError


def purity(truth: dict[int, str], clusters: dict[int, int]) -> float:
    raise NotImplementedError


def coverage(truth: dict[int, str], clusters: dict[int, int]) -> tuple[int, int]:
    raise NotImplementedError


def label_match(cluster_labels: dict, cluster_to_truth: dict[int, str]) -> float:
    raise NotImplementedError


def mixed_session_rate() -> float:
    raise NotImplementedError


def run_all() -> dict:
    """Compute everything, store in eval_runs, return the metrics dict."""
    raise NotImplementedError
