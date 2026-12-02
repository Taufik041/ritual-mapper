import numpy as np

from ritual_mapper.pipeline.cluster import attach_outliers, by_size, merge_similar


def unit(*rows):
    X = np.array(rows, dtype=np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


# two variants of process A (similar directions) and one process B (orthogonal)
X = unit([1, 0.2, 0], [1, 0.25, 0], [1, 0, 0.2], [1, 0, 0.25], [0, 0, 1], [0, 0.05, 1], [0.9, 0.1, 0.1], [0, 1, -1])


def test_merge_joins_variants_not_processes():
    labels = np.array([0, 0, 1, 1, 2, 2, -1, -1])
    merged = merge_similar(X, labels, 0.5)
    assert merged[0] == merged[2]          # variants of A merged
    assert merged[0] != merged[4]          # A and B stay apart
    assert list(merged[6:]) == [-1, -1]    # merging never touches outliers


def test_attach_only_close_outliers():
    labels = np.array([0, 0, 0, 0, 1, 1, -1, -1])
    out = attach_outliers(X, labels, 0.5)
    assert out[6] == 0                     # near A -> attached
    assert out[7] == -1                    # far from everything -> stays noise


def test_by_size_renumbers_biggest_first():
    assert list(by_size(np.array([5, 7, 7, 7, -1, 5]))) == [1, 0, 0, 0, -1, 1]
