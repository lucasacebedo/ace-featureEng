import numpy as np

from ace_feature_eng.quality import (
    choose_quality_survivors,
    rank_binary_features,
    stratified_sample_indices,
)


def test_stratified_sample_preserves_rare_class():
    y = np.array([0] * 990 + [1] * 10)
    idx = stratified_sample_indices(y, 100)
    assert len(idx) == 100
    assert y[idx].sum() >= 1


def test_stable_signal_ranks_above_noise():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 3000)
    signal = y + rng.normal(0, 0.15, len(y))
    noise = rng.normal(size=len(y))
    X = np.column_stack([noise, signal])
    quality = rank_binary_features(X, y, ["noise", "signal"])
    assert quality[0].name == "signal"
    survivors = choose_quality_survivors(quality, max_keep=1)
    assert survivors == {1}


def test_discrete_codes_are_scored_without_assuming_numeric_order():
    rng = np.random.default_rng(7)
    n = 4000
    category = rng.integers(0, 4, n)
    y = np.isin(category, [0, 3]).astype(int)
    # Scramble codes so ordinal AUC would be weak or misleading.
    lookup = np.array([1000.0, 5.0, 900.0, 10.0])
    encoded = lookup[category]
    noise = rng.normal(size=n)
    X = np.column_stack([noise, encoded])
    quality = rank_binary_features(
        X,
        y,
        ["noise", "category"],
        discrete=[False, True],
    )
    assert quality[0].name == "category"
    assert quality[0].stable_gini > 0.8


def test_ranker_handles_too_few_events_without_crashing():
    rng = np.random.default_rng(9)
    y = np.array([0] * 199 + [1])
    X = rng.normal(size=(200, 2))
    quality = rank_binary_features(X, y, ["a", "b"], folds=3)
    assert quality == []


def test_ranker_adapts_fold_count_to_rare_event_support():
    rng = np.random.default_rng(10)
    y = np.array([0] * 198 + [1, 1])
    signal = y + rng.normal(0, 0.05, len(y))
    noise = rng.normal(size=len(y))
    quality = rank_binary_features(
        np.column_stack([noise, signal]),
        y,
        ["noise", "signal"],
        folds=3,
    )
    assert quality
    assert quality[0].name == "signal"
    assert quality[0].valid_folds <= 2


def test_rank_sum_gini_matches_sklearn_auc_with_ties():
    from sklearn.metrics import roc_auc_score

    from ace_feature_eng.quality import _abs_gini_rank_sum

    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, 500)
    score = np.round(rng.normal(size=500), 1)
    expected = abs(2.0 * roc_auc_score(y, score) - 1.0)
    actual = _abs_gini_rank_sum(y, score)
    assert abs(actual - expected) < 1e-12



def test_complementary_selection_penalizes_duplicate_signal():
    rng = np.random.default_rng(20261209)
    y = rng.integers(0, 2, size=3000)
    strong = y + rng.normal(scale=0.25, size=len(y))
    duplicate = strong + rng.normal(scale=0.01, size=len(y))
    complementary = 0.45 * y + rng.normal(scale=0.55, size=len(y))
    noise = rng.normal(size=len(y))
    matrix = np.column_stack([strong, duplicate, complementary, noise])
    quality = rank_binary_features(
        matrix,
        y,
        ["strong", "duplicate", "complementary", "noise"],
        folds=3,
        random_state=7,
    )
    specs = [
        {"family": "shape", "inputs": [0]},
        {"family": "shape", "inputs": [0]},
        {"family": "ratio", "inputs": [1, 2]},
        {"family": "shape", "inputs": [3]},
    ]
    selected = select_complementary_features(
        matrix,
        quality,
        specs,
        max_keep=2,
    )
    assert 0 in selected
    assert 2 in selected
    assert 1 not in selected
