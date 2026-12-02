import numpy as np

from ritual_mapper.pipeline.embed import embed_ngram


def test_ngram_vectors_are_normalised_and_order_aware():
    a = "sap:search > sap:open > sap:approve"
    b = "sap:search > sap:open > sap:open > sap:approve"      # same process with rework
    c = "sap:approve > sap:open > sap:search"                  # same steps, reversed order
    X = embed_ngram([a, b, c])
    assert np.allclose(np.linalg.norm(X, axis=1), 1)
    assert X[0] @ X[1] > X[0] @ X[2]          # bigrams make order matter
