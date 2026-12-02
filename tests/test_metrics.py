from ritual_mapper.evals.metrics import ari, coverage, label_match, name_matches, purity

TRUTH = {1: "a", 2: "a", 3: "b", 4: "b", 5: "noise", 6: "a"}
CLUSTERS = {1: 0, 2: 0, 3: 1, 4: 1, 5: -1, 6: 1}


def test_ari_perfect_and_permutation_invariant():
    assert ari(TRUTH, {1: 5, 2: 5, 3: 9, 4: 9, 5: 2, 6: 5}) == 1.0


def test_purity_ignores_noise_cluster():
    assert purity(TRUTH, CLUSTERS) == 4 / 5      # cluster 1 = {b, b, a}


def test_coverage_counts_planted_majorities():
    assert coverage(TRUTH, CLUSTERS, {"a", "b", "c"}) == (2, 3)


def test_name_matches():
    assert name_matches("approve_vendor_invoices", "invoice_approval")
    assert name_matches("expense_claim_approval", "expense_claim_review")
    assert not name_matches("open_email_to_reply_email", "invoice_approval")


def test_label_match_skips_noise_clusters():
    assert label_match({0: "invoice_approval", 1: "chat"}, {0: "invoice_approval", 1: "noise"}) == 1.0
