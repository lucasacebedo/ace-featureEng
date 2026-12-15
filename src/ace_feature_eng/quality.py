from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class FeatureQuality:
    index: int
    name: str
    mean_gini: float
    std_gini: float
    stable_gini: float
    valid_folds: int

    def as_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "mean_gini": self.mean_gini,
            "std_gini": self.std_gini,
            "stable_gini": self.stable_gini,
            "valid_folds": self.valid_folds,
        }


def stratified_sample_indices(
    y: np.ndarray,
    max_rows: int,
    *,
    random_state: int = 42,
) -> np.ndarray:
    y = np.asarray(y)
    n = len(y)
    if n <= max_rows:
        return np.arange(n)
    classes, inverse = np.unique(y, return_inverse=True)
    rng = np.random.default_rng(random_state)
    selected: list[np.ndarray] = []
    remaining = max_rows
    for class_id, _ in enumerate(classes):
        idx = np.flatnonzero(inverse == class_id)
        share = max(1, int(round(max_rows * len(idx) / n)))
        take = min(len(idx), share, remaining)
        if take:
            selected.append(rng.choice(idx, size=take, replace=False))
            remaining -= take
    if remaining > 0:
        used = np.concatenate(selected) if selected else np.empty(0, dtype=int)
        mask = np.ones(n, dtype=bool)
        mask[used] = False
        pool = np.flatnonzero(mask)
        if len(pool):
            selected.append(rng.choice(pool, size=min(remaining, len(pool)), replace=False))
    out = np.sort(np.concatenate(selected))
    return out[:max_rows]


def _abs_gini_rank_sum(y_binary: np.ndarray, score: np.ndarray) -> float:
    """Exact absolute binary Gini using Mann-Whitney rank sum.

    Avoids sklearn estimator validation/dispatch in the candidate hot loop while
    preserving average-rank handling for ties.
    """
    y = np.asarray(y_binary, dtype=np.int8)
    values = np.asarray(score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("both binary classes are required")
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    sorted_y = y[order]
    starts = np.r_[
        0,
        np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1,
    ]
    counts = np.diff(np.r_[starts, len(values)])
    positive_counts = np.add.reduceat(sorted_y, starts)
    average_ranks = starts + 0.5 * (counts + 1.0)
    positive_rank_sum = float(positive_counts @ average_ranks)
    auc = (
        positive_rank_sum - n_pos * (n_pos + 1) / 2.0
    ) / (n_pos * n_neg)
    return abs(2.0 * float(auc) - 1.0)


def _numeric_fold_ginis(
    values: np.ndarray, y_binary: np.ndarray, fold_indices: list[np.ndarray]
) -> list[float]:
    ginis: list[float] = []
    for test in fold_indices:
        x_fold = values[test]
        y_fold = y_binary[test]
        finite = np.isfinite(x_fold)
        if finite.sum() < 20 or len(np.unique(y_fold[finite])) != 2:
            continue
        x_valid = x_fold[finite]
        if np.nanmax(x_valid) - np.nanmin(x_valid) <= 1e-12:
            continue
        try:
            ginis.append(_abs_gini_rank_sum(y_fold[finite], x_valid))
        except ValueError:
            continue
    return ginis


def _categorical_fold_ginis(
    values: np.ndarray,
    y_binary: np.ndarray,
    fold_indices: list[np.ndarray],
    *,
    smoothing: float = 20.0,
) -> list[float]:
    finite = np.isfinite(values)
    if finite.sum() < 20:
        return []
    categories, inverse = np.unique(values[finite], return_inverse=True)
    if len(categories) <= 1:
        return []
    codes = np.full(len(values), -1, dtype=np.int32)
    codes[finite] = inverse.astype(np.int32, copy=False)
    k = len(categories)
    global_count = np.bincount(codes[finite], minlength=k).astype(np.float64)
    global_bad = np.bincount(
        codes[finite], weights=y_binary[finite], minlength=k
    ).astype(np.float64)
    prior = float(np.mean(y_binary))
    ginis: list[float] = []
    for test in fold_indices:
        valid_test = test[codes[test] >= 0]
        if len(valid_test) < 20 or len(np.unique(y_binary[valid_test])) != 2:
            continue
        test_codes = codes[valid_test]
        test_count = np.bincount(test_codes, minlength=k).astype(np.float64)
        test_bad = np.bincount(
            test_codes, weights=y_binary[valid_test], minlength=k
        ).astype(np.float64)
        train_count = global_count - test_count
        train_bad = global_bad - test_bad
        lookup = (train_bad + smoothing * prior) / (train_count + smoothing)
        try:
            ginis.append(
                _abs_gini_rank_sum(y_binary[valid_test], lookup[test_codes])
            )
        except ValueError:
            continue
    return ginis


def rank_binary_features(
    matrix: np.ndarray,
    y: np.ndarray,
    names: list[str],
    *,
    discrete: list[bool] | None = None,
    folds: int = 3,
    random_state: int = 42,
) -> list[FeatureQuality]:
    """Rank candidates by stable out-of-fold univariate discrimination.

    Continuous features use their raw held-out ordering. Discrete features use
    smoothed target-rate lookup tables fitted on the complementary folds, so
    arbitrary category codes are never treated as ordered numeric values.

    This is a discovery ranking signal, not an unbiased model-performance estimate.
    The transformer must still be fitted inside the outer model validation pipeline.
    """

    X = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] != len(y):
        raise ValueError("matrix and y have incompatible shapes")
    if X.shape[1] != len(names):
        raise ValueError("names length must match matrix width")
    if discrete is None:
        discrete = [False] * X.shape[1]
    if len(discrete) != X.shape[1]:
        raise ValueError("discrete length must match matrix width")
    unique = np.unique(y)
    if len(unique) != 2:
        return []
    y_binary = (y == unique[-1]).astype(np.float64)
    class_counts = np.bincount(y_binary.astype(np.int8), minlength=2)
    effective_folds = min(int(folds), int(class_counts.min()))
    if effective_folds < 2:
        return []

    splitter = StratifiedKFold(
        n_splits=effective_folds,
        shuffle=True,
        random_state=random_state,
    )
    fold_indices = [test for _, test in splitter.split(np.zeros(len(y)), y_binary)]
    scores: list[FeatureQuality] = []
    for j, name in enumerate(names):
        values = X[:, j]
        if discrete[j]:
            ginis = _categorical_fold_ginis(values, y_binary, fold_indices)
        else:
            ginis = _numeric_fold_ginis(values, y_binary, fold_indices)
        if not ginis:
            continue
        mean = float(np.mean(ginis))
        std = float(np.std(ginis))
        stable = mean - 0.5 * std
        scores.append(FeatureQuality(j, name, mean, std, stable, len(ginis)))
    scores.sort(key=lambda score: (score.stable_gini, score.mean_gini), reverse=True)
    return scores


def choose_quality_survivors(
    quality: list[FeatureQuality],
    *,
    max_keep: int,
    min_stable_gini: float = 0.002,
) -> set[int]:
    survivors = [q.index for q in quality if q.stable_gini >= min_stable_gini]
    return set(survivors[:max_keep])


def select_complementary_features(
    matrix: np.ndarray,
    quality: list[FeatureQuality],
    specs: list[dict[str, object]],
    *,
    max_keep: int,
    correlation_penalty: float = 0.20,
    input_overlap_penalty: float = 0.10,
    family_penalty: float = 0.04,
    candidate_pool_multiplier: int = 4,
    business_priority_weight: float = 0.003,
    business_pool_share: float = 0.25,
    cardinality_penalty: float = 0.0015,
    compute_input_penalty: float = 0.0004,
) -> list[int]:
    """Greedy quality-first selection with lightweight redundancy control.

    Stable OOF Gini remains the dominant score. The selector optimizes a bounded
    value-density score: predictive signal plus a small business-relevance prior
    minus redundancy, downstream categorical width and input-compute cost.
    This keeps expensive/high-cardinality candidates only when they demonstrate
    enough incremental signal to justify their footprint.
    """
    if max_keep <= 0 or not quality:
        return []

    X = np.asarray(matrix, dtype=np.float64)
    by_index = {item.index: item for item in quality}

    def static_adjustment(index: int) -> float:
        if index >= len(specs):
            return 0.0
        spec = specs[index]
        family = str(spec.get("family", ""))
        raw_priority = float(spec.get("priority", 0.0))
        business_bonus = (
            max(0.0, raw_priority - 8.0) * business_priority_weight
            if family.startswith("business_")
            else 0.0
        )
        output_kind = str(spec.get("output_kind", "numeric"))
        estimated_cardinality = max(
            1,
            int(spec.get("estimated_cardinality", 1) or 1),
        )
        width_cost = (
            cardinality_penalty * float(np.log2(1.0 + estimated_cardinality))
            if output_kind == "category_code"
            else 0.0
        )
        input_count = len(spec.get("inputs", []) or [])
        compute_cost = compute_input_penalty * max(0, input_count - 1)
        return float(business_bonus - width_cost - compute_cost)

    def static_score(index: int) -> float:
        item = by_index[index]
        return (
            float(item.stable_gini)
            + 0.15 * float(item.mean_gini)
            + static_adjustment(index)
        )

    ranked = sorted(by_index, key=static_score, reverse=True)
    pool_size = min(
        len(ranked),
        max(max_keep, int(max_keep) * max(1, int(candidate_pool_multiplier))),
    )
    pool = ranked[:pool_size]

    # Business-prior candidates get a bounded chance to compete even when their
    # univariate Gini is modest. This never forces them into the final set; it
    # only prevents a purely univariate pre-filter from hiding a defensible
    # relationship before complementarity is evaluated.
    business_slots = max(
        1,
        min(
            max_keep,
            int(np.ceil(pool_size * max(float(business_pool_share), 0.0))),
        ),
    )
    business_ranked = sorted(
        (
            index
            for index in by_index
            if index < len(specs)
            and str(specs[index].get("family", "")).startswith("business_")
        ),
        key=lambda index: float(specs[index].get("priority", 0.0)),
        reverse=True,
    )
    for feature in business_ranked[:business_slots]:
        if feature not in pool:
            pool.append(feature)

    if len(pool) <= max_keep:
        return pool

    values = X[:, pool].copy()
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    means = np.divide(
        np.where(finite, values, 0.0).sum(axis=0),
        np.maximum(counts, 1),
    )
    values = np.where(finite, values, means)
    scales = values.std(axis=0)
    scales = np.where(scales > 1e-12, scales, 1.0)
    values = (values - means) / scales
    denom = max(values.shape[0], 1)
    corr = np.clip((values.T @ values) / denom, -1.0, 1.0)
    corr = np.abs(corr)

    pool_position = {feature: pos for pos, feature in enumerate(pool)}
    inputs = {
        index: frozenset(int(v) for v in specs[index].get("inputs", []))
        for index in pool
        if index < len(specs)
    }
    families = {
        index: str(specs[index].get("family", ""))
        for index in pool
        if index < len(specs)
    }

    first_feature = pool[0]
    first_pos = pool_position[first_feature]
    first_inputs = inputs.get(first_feature, frozenset())
    first_family = families.get(first_feature, "")
    first_score = static_score(first_feature)

    # If two transformations of the same source are practically identical,
    # use the canonical earlier-planned representation unless the later one
    # has a material predictive advantage. This prevents sampling noise from
    # deciding which duplicate consumes the first selection slot.
    for candidate in pool[1:]:
        candidate_pos = pool_position[candidate]
        if (
            candidate < first_feature
            and families.get(candidate, "") == first_family
            and inputs.get(candidate, frozenset()) == first_inputs
            and float(corr[first_pos, candidate_pos]) >= 0.95
            and static_score(candidate) >= first_score - 0.02
        ):
            first_feature = candidate
            first_pos = candidate_pos
            first_score = static_score(candidate)

    selected: list[int] = [first_feature]
    remaining = set(pool)
    remaining.remove(first_feature)
    family_counts: dict[str, int] = {}
    first_family = families.get(first_feature, "")
    if first_family:
        family_counts[first_family] = 1

    while remaining and len(selected) < max_keep:
        best_feature = None
        best_score = -np.inf
        for feature in remaining:
            pos = pool_position[feature]
            selected_pos = [pool_position[item] for item in selected]
            max_corr = float(np.max(corr[pos, selected_pos])) if selected_pos else 0.0

            feature_inputs = inputs.get(feature, frozenset())
            max_overlap = 0.0
            if feature_inputs:
                for chosen in selected:
                    chosen_inputs = inputs.get(chosen, frozenset())
                    union = feature_inputs | chosen_inputs
                    if union:
                        max_overlap = max(
                            max_overlap,
                            len(feature_inputs & chosen_inputs) / len(union),
                        )

            family = families.get(feature, "")
            repeated_family = family_counts.get(family, 0) if family else 0

            # Do not spend a scarce slot on an effectively identical
            # transformation of the same source. Keep the duplicate only when
            # it has a material predictive advantage over every matching
            # selected representation; this preserves complementarity by
            # construction instead of relying on a soft penalty.
            exact_source_duplicate = False
            if max_corr >= 0.95 and feature_inputs:
                for chosen in selected:
                    if (
                        feature_inputs == inputs.get(chosen, frozenset())
                        and family == families.get(chosen, "")
                        and static_score(feature) <= static_score(chosen) + 0.02
                    ):
                        exact_source_duplicate = True
                        break
            if exact_source_duplicate:
                continue

            near_duplicate_penalty = 0.35 if max_corr >= 0.95 else 0.0
            score = (
                static_score(feature)
                - correlation_penalty * max_corr
                - near_duplicate_penalty
                - input_overlap_penalty * max_overlap
                - family_penalty * min(repeated_family, 3)
            )
            if score > best_score:
                best_score = score
                best_feature = feature

        if best_feature is None:
            break
        selected.append(best_feature)
        remaining.remove(best_feature)
        family = families.get(best_feature, "")
        if family:
            family_counts[family] = family_counts.get(family, 0) + 1

    return selected
