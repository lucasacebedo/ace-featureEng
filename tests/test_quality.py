import numpy as np

from ace_feature_eng.quality import (
    FeatureQuality,
    choose_quality_survivors,
    rank_binary_features,
    select_complementary_features,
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


def test_business_prior_enters_bounded_candidate_pool_without_forcing_selection():
    rng = np.random.default_rng(20261212)
    matrix = rng.normal(size=(500, 5))
    quality = [
        FeatureQuality(0, "a", 0.50, 0.0, 0.50, 3),
        FeatureQuality(1, "b", 0.40, 0.0, 0.40, 3),
        FeatureQuality(2, "c", 0.32, 0.0, 0.32, 3),
        FeatureQuality(3, "d", 0.30, 0.0, 0.30, 3),
        FeatureQuality(4, "business_ratio", 0.39, 0.0, 0.39, 3),
    ]
    specs = [
        {"family": "shape", "inputs": [0], "priority": 5.0},
        {"family": "shape", "inputs": [1], "priority": 5.0},
        {"family": "shape", "inputs": [2], "priority": 5.0},
        {"family": "shape", "inputs": [3], "priority": 5.0},
        {
            "family": "business_ratio",
            "inputs": [0, 1],
            "priority": 14.0,
        },
    ]
    selected = select_complementary_features(
        matrix,
        quality,
        specs,
        max_keep=2,
        candidate_pool_multiplier=1,
        correlation_penalty=0.0,
        input_overlap_penalty=0.0,
        family_penalty=0.0,
    )
    assert len(selected) == 2
    assert 4 in selected


def test_value_density_penalizes_high_cardinality_cross_on_near_tie():
    rng = np.random.default_rng(20261213)
    matrix = rng.normal(size=(400, 3))
    quality = [
        FeatureQuality(0, "business", 0.40, 0.0, 0.40, 3),
        FeatureQuality(1, "cross", 0.405, 0.0, 0.405, 3),
        FeatureQuality(2, "plain", 0.30, 0.0, 0.30, 3),
    ]
    specs = [
        {
            "family": "business_ratio",
            "inputs": [0, 1],
            "priority": 13.0,
            "output_kind": "numeric",
            "estimated_cardinality": 400,
        },
        {
            "family": "controlled_cross",
            "inputs": [0, 1],
            "priority": 8.0,
            "output_kind": "category_code",
            "estimated_cardinality": 4096,
        },
        {
            "family": "shape",
            "inputs": [2],
            "priority": 5.0,
            "output_kind": "numeric",
            "estimated_cardinality": 400,
        },
    ]
    selected = select_complementary_features(
        matrix,
        quality,
        specs,
        max_keep=1,
        candidate_pool_multiplier=2,
        correlation_penalty=0.0,
        input_overlap_penalty=0.0,
        family_penalty=0.0,
    )
    assert selected == [0]
