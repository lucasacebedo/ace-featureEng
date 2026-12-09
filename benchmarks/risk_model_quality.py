from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def _finite_numeric_matrix(values: Any) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("model matrix must be two-dimensional")
    finite = np.isfinite(matrix)
    if finite.all():
        return matrix
    medians = np.zeros(matrix.shape[1], dtype=np.float64)
    for j in range(matrix.shape[1]):
        observed = matrix[finite[:, j], j]
        medians[j] = float(np.median(observed)) if observed.size else 0.0
    return np.where(finite, matrix, medians)


def _standardize_train_test(
    train: np.ndarray,
    test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train = _finite_numeric_matrix(train)
    test = _finite_numeric_matrix(test)
    means = train.mean(axis=0)
    scales = train.std(axis=0)
    scales = np.where(scales > 1e-12, scales, 1.0)
    return (train - means) / scales, (test - means) / scales


def _gini(y_true: np.ndarray, probability: np.ndarray) -> float:
    return float(2.0 * roc_auc_score(y_true, probability) - 1.0)


def _fit_probability(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, LogisticRegression]:
    model = LogisticRegression(
        solver="lbfgs",
        max_iter=300,
        C=1.0,
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1], model


def conditional_forward_curve(
    train: np.ndarray,
    test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    univariate_gini: dict[str, float],
    *,
    seed: int,
    max_steps: int = 32,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Residual-forward ordering with holdout parsimony metrics.

    Candidate choice uses training residual correlation only. Test labels are
    used only for reporting after each predictor has been selected.
    """
    if train.shape[1] == 0:
        return pd.DataFrame(), {}

    X_train, X_test = _standardize_train_test(train, test)
    n_features = X_train.shape[1]
    max_steps = min(max_steps, n_features)
    remaining = set(range(n_features))
    selected: list[int] = []
    rows: list[dict[str, Any]] = []
    current_train_probability = np.full(
        len(y_train),
        float(np.mean(y_train)),
        dtype=np.float64,
    )
    previous_test_gini = 0.0

    for step in range(1, max_steps + 1):
        residual = np.asarray(y_train, dtype=np.float64) - current_train_probability
        residual_centered = residual - residual.mean()
        residual_scale = float(np.linalg.norm(residual_centered))
        best_feature: int | None = None
        best_score = -np.inf

        for feature in remaining:
            column = X_train[:, feature]
            centered = column - column.mean()
            denominator = float(np.linalg.norm(centered)) * max(residual_scale, 1e-12)
            score = (
                abs(float(centered @ residual_centered)) / denominator
                if denominator > 0
                else 0.0
            )
            if score > best_score:
                best_score = score
                best_feature = feature

        if best_feature is None:
            break

        selected.append(best_feature)
        remaining.remove(best_feature)
        test_probability, model = _fit_probability(
            X_train[:, selected],
            y_train,
            X_test[:, selected],
            seed=seed,
        )
        current_train_probability = model.predict_proba(
            X_train[:, selected]
        )[:, 1]
        test_gini = _gini(y_test, test_probability)
        test_auprc = float(average_precision_score(y_test, test_probability))
        name = feature_names[best_feature]
        individual_gini = float(univariate_gini.get(name, math.nan))
        increment = float(test_gini - previous_test_gini)
        rows.append(
            {
                "step": step,
                "variable": name,
                "individual_gini": individual_gini,
                "conditional_training_score": float(best_score),
                "model_gini": float(test_gini),
                "model_auprc": test_auprc,
                "incremental_gini": increment,
                "low_gini_synergy": bool(
                    np.isfinite(individual_gini)
                    and individual_gini < 0.05
                    and increment >= 0.005
                ),
            }
        )
        previous_test_gini = test_gini

    curve = pd.DataFrame(rows)
    if curve.empty:
        return curve, {}

    full_probability, _ = _fit_probability(
        X_train,
        y_train,
        X_test,
        seed=seed,
    )
    full_gini = _gini(y_test, full_probability)
    full_auprc = float(average_precision_score(y_test, full_probability))
    best_gini = float(max(curve["model_gini"].max(), full_gini))

    def first_k(fraction: float) -> int:
        threshold = fraction * best_gini
        reached = curve.loc[curve["model_gini"] >= threshold, "step"]
        return int(reached.iloc[0]) if len(reached) else int(n_features)

    summary = {
        "model_full_features": int(n_features),
        "model_full_gini": float(full_gini),
        "model_full_auprc": float(full_auprc),
        "model_best_forward_gini": float(curve["model_gini"].max()),
        "model_min_features_95pct_gini": first_k(0.95),
        "model_min_features_99pct_gini": first_k(0.99),
        "model_gini_1": float(curve.iloc[0]["model_gini"]),
        "model_gini_4": float(curve.loc[curve["step"] <= 4, "model_gini"].iloc[-1]),
        "model_gini_8": float(curve.loc[curve["step"] <= 8, "model_gini"].iloc[-1]),
        "model_gini_16": float(curve.loc[curve["step"] <= 16, "model_gini"].iloc[-1]),
        "model_low_gini_synergy_count": int(curve["low_gini_synergy"].sum()),
    }
    return curve, summary



def _fit_extra_trees(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int,
) -> ExtraTreesClassifier:
    model = ExtraTreesClassifier(
        n_estimators=96,
        max_features="sqrt",
        min_samples_leaf=3,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


def nonlinear_synergy_analysis(
    train: np.ndarray,
    test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    univariate_gini: dict[str, float],
    *,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Interaction-aware importance, permutation Gini drop and sparse curves."""
    if train.shape[1] == 0:
        return pd.DataFrame(), {}

    X_train, X_test = _standardize_train_test(train, test)
    full_model = _fit_extra_trees(X_train, y_train, seed=seed)
    full_probability = full_model.predict_proba(X_test)[:, 1]
    full_gini = _gini(y_test, full_probability)
    full_auprc = float(average_precision_score(y_test, full_probability))
    importance = np.asarray(full_model.feature_importances_, dtype=np.float64)
    importance_order = np.argsort(importance)[::-1]
    rng = np.random.default_rng(seed + 991)

    rows: list[dict[str, Any]] = []
    for feature in importance_order:
        permuted = X_test.copy()
        order = rng.permutation(len(permuted))
        permuted[:, feature] = permuted[order, feature]
        probability = full_model.predict_proba(permuted)[:, 1]
        permuted_gini = _gini(y_test, probability)
        drop = float(full_gini - permuted_gini)
        name = feature_names[int(feature)]
        individual = float(univariate_gini.get(name, math.nan))
        rows.append(
            {
                "variable": name,
                "individual_gini": individual,
                "tree_importance": float(importance[feature]),
                "permutation_gini_drop": drop,
                "low_gini_synergy": bool(
                    np.isfinite(individual)
                    and individual < 0.05
                    and drop >= 0.005
                ),
            }
        )

    details = pd.DataFrame(rows)
    ranked_features = [
        int(feature)
        for feature in details["variable"].map(
            {feature_names[i]: i for i in range(len(feature_names))}
        ).to_numpy()
    ]

    n_features = len(feature_names)
    grid = sorted(
        {
            min(k, n_features)
            for k in (1, 2, 4, 8, 12, 16, 24, 32, n_features)
            if min(k, n_features) >= 1
        }
    )
    curve: list[tuple[int, float, float]] = []
    for k in grid:
        subset = ranked_features[:k]
        model = _fit_extra_trees(X_train[:, subset], y_train, seed=seed + k)
        probability = model.predict_proba(X_test[:, subset])[:, 1]
        curve.append(
            (
                int(k),
                _gini(y_test, probability),
                float(average_precision_score(y_test, probability)),
            )
        )

    curve_frame = pd.DataFrame(curve, columns=["k", "gini", "auprc"])
    best_gini = float(max(curve_frame["gini"].max(), full_gini))

    def min_k(fraction: float) -> int:
        threshold = fraction * best_gini
        reached = curve_frame.loc[curve_frame["gini"] >= threshold, "k"]
        return int(reached.iloc[0]) if len(reached) else n_features

    summary = {
        "tree_model_full_gini": float(full_gini),
        "tree_model_full_auprc": float(full_auprc),
        "tree_model_best_sparse_gini": float(curve_frame["gini"].max()),
        "tree_min_features_95pct_gini": min_k(0.95),
        "tree_min_features_99pct_gini": min_k(0.99),
        "tree_low_gini_synergy_count": int(details["low_gini_synergy"].sum()),
        "tree_curve": curve_frame.to_dict(orient="records"),
    }
    return details, summary
