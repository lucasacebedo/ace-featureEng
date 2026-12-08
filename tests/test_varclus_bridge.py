import importlib.util

import pytest
from sklearn.linear_model import LogisticRegression

from ace_feature_eng import make_risk_pipeline


def test_pipeline_without_varclus():
    pipe = make_risk_pipeline(LogisticRegression(), varclus=False)
    assert [name for name, _ in pipe.steps] == ["features", "model"]


@pytest.mark.skipif(importlib.util.find_spec("varclus_ace") is None, reason="ace-varclus not installed")
def test_native_family_composition_when_available():
    pipe = make_risk_pipeline(LogisticRegression(), varclus=True)
    assert [name for name, _ in pipe.steps][:2] == ["features", "varclus"]
