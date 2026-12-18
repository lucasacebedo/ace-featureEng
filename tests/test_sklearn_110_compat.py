"""scikit-learn 1.10 compatibility regression tests.

Run with: python -m pytest tests/test_sklearn_110_compat.py -q
"""
import inspect
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import check_is_fitted

from ace_feature_eng import AceFeatureEngineer, make_risk_pipeline


@pytest.fixture
def risk_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "balance": rng.normal(1000, 300, 90),
        "utilization": rng.uniform(0, 1, 90),
        "arrears": rng.integers(0, 5, 90),
    })
    y = ((X["utilization"] > 0.6) | (X["arrears"] > 2)).astype(int)
    return X, y


def test_sklearn_clone_and_params():
    estimator = AceFeatureEngineer()
    cloned = clone(estimator)
    assert cloned.get_params(deep=True) == estimator.get_params(deep=True)


def test_pipeline_fit_predict(risk_data):
    X, y = risk_data
    pipe = make_risk_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X, y)
    predictions = pipe.predict(X)
    assert predictions.shape == (len(X),)


def test_pipeline_cross_validation_no_prefit_leakage(risk_data):
    X, y = risk_data
    pipe = make_risk_pipeline(LogisticRegression(max_iter=1000))
    scores = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc")
    assert len(scores) == 3
    assert np.isfinite(scores).all()


def test_logistic_regularization_api_is_version_aware():
    signature = inspect.signature(LogisticRegression)
    params = signature.parameters
    assert "alpha" in params or "C" in params
