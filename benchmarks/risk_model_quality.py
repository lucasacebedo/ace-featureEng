from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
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
