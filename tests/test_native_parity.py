import importlib.util
import json

import numpy as np
import pytest

from ace_feature_eng import _reference
from ace_feature_eng.temporal import TemporalGroup, transform_temporal_reference

native_available = importlib.util.find_spec("ace_feature_eng._native") is not None
pytestmark = pytest.mark.skipif(not native_available, reason="native extension not installed")


def native():
    from ace_feature_eng import _native

    return _native


def test_native_cross_hash_matches_reference():
    matrix = np.asarray([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]], dtype=np.float64)
    specs = [
        {
            "name": "x",
            "family": "controlled_cross",
            "operator": "cross_hash",
            "inputs": [0, 1],
            "depth": 2,
            "estimated_cardinality": 10,
            "output_kind": "category_code",
            "priority": 1.0,
        }
    ]
    expected = _reference.transform_reference(matrix, specs)
    actual = np.asarray(native().transform_cpu(matrix, json.dumps(specs)))
    np.testing.assert_array_equal(actual, expected)


def _ratio_spec():
    return [
        {
            "name": "ratio",
            "family": "ratios",
            "operator": "safe_ratio",
            "inputs": [0, 1],
            "depth": 2,
            "estimated_cardinality": 10,
            "output_kind": "numeric",
            "priority": 1.0,
        }
    ]


@pytest.mark.parametrize("layout", ["fortran", "strided", "transpose"])
def test_native_accepts_non_c_contiguous_layouts(layout):
    base = np.arange(1.0, 97.0, dtype=np.float64).reshape(12, 8)
    if layout == "fortran":
        matrix = np.asfortranarray(base[:, :4])
    elif layout == "strided":
        matrix = base[:, ::2]
    else:
        matrix = base.T
    assert not matrix.flags.c_contiguous
    specs = _ratio_spec()
    expected = _reference.transform_reference(matrix, specs)
    actual = np.asarray(native().transform_cpu(matrix, json.dumps(specs)))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0, equal_nan=True)


def test_native_temporal_accepts_fortran_layout():
    matrix = np.asfortranarray(
        np.asarray(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                [6.0, np.nan, 4.0, 3.0, 2.0, 1.0],
                [4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            ],
            dtype=np.float64,
        )
    )
    assert matrix.flags.f_contiguous and not matrix.flags.c_contiguous
    groups = [TemporalGroup("balance", tuple(range(6)), (6, 5, 4, 3, 2, 1))]
    expected = transform_temporal_reference(matrix, groups)
    actual = np.asarray(
        native().transform_temporal_cpu(matrix, json.dumps([groups[0].as_dict()]))
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)



def test_native_temporal_matches_reference_with_missing_values():
    matrix = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [6.0, np.nan, 4.0, 3.0, 2.0, 1.0],
            [4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        ],
        dtype=np.float64,
    )
    groups = [TemporalGroup("balance", tuple(range(6)), (6, 5, 4, 3, 2, 1))]
    expected = transform_temporal_reference(matrix, groups)
    actual = np.asarray(
        native().transform_temporal_cpu(matrix, json.dumps([groups[0].as_dict()]))
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_native_generic_grammar_matches_reference_shape():
    names = [f"Attr{i}" for i in range(1, 65)]
    roles = ["numeric"] * len(names)
    uniques = [5000] * len(names)
    expected = _reference.plan_feature_specs(names, roles, uniques, rows=5910)
    actual = json.loads(native().plan_feature_specs(names, roles, uniques, 5910))
    assert [item["name"] for item in actual] == [item["name"] for item in expected]
    assert [item["family"] for item in actual] == [item["family"] for item in expected]


def test_native_identity_matches_reference():
    matrix = np.asarray(
        [[1.0, 10.0], [np.nan, 20.0], [3.0, 30.0]],
        dtype=np.float64,
    )
    specs = [
        {
            "name": "x_identity",
            "family": "identity_fallback",
            "operator": "identity",
            "inputs": [0],
            "depth": 1,
            "estimated_cardinality": 3,
            "output_kind": "numeric",
            "priority": -100.0,
        }
    ]
    expected = _reference.transform_reference(matrix, specs)
    actual = np.asarray(native().transform_cpu(matrix, json.dumps(specs)))
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_native_business_window_operators_match_reference():
    matrix = np.asarray(
        [
            [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            [0.0, np.nan, 2.0, 5.0, 0.0, 5.0],
        ],
        dtype=np.float64,
    )
    specs = [
        {
            "name": "mean",
            "family": "business_window",
            "operator": "mean",
            "inputs": [0, 1, 2],
            "depth": 1,
            "estimated_cardinality": 10,
            "output_kind": "numeric",
            "priority": 1.0,
        },
        {
            "name": "ratio",
            "family": "business_window_ratio",
            "operator": "sum_ratio",
            "inputs": [0, 1, 2, 3, 4, 5],
            "depth": 2,
            "estimated_cardinality": 10,
            "output_kind": "numeric",
            "priority": 1.0,
        },
        {
            "name": "ge2",
            "family": "business_window",
            "operator": "count_ge_two",
            "inputs": [0, 1, 2],
            "depth": 1,
            "estimated_cardinality": 4,
            "output_kind": "numeric",
            "priority": 1.0,
        },
    ]
    expected = _reference.transform_reference(matrix, specs)
    actual = np.asarray(native().transform_cpu(matrix, json.dumps(specs)))
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_native_first_payment_default_matches_reference():
    matrix = np.asarray(
        [
            [1.0, 1.0],
            [0.0, 1.0],
            [2.0, 2.0],
            [np.nan, 1.0],
        ],
        dtype=np.float64,
    )
    specs = [
        {
            "name": "fpd",
            "family": "business_event",
            "operator": "first_payment_default",
            "inputs": [0, 1],
            "depth": 2,
            "estimated_cardinality": 2,
            "output_kind": "flag",
            "priority": 13.2,
        }
    ]
    expected = _reference.transform_reference(matrix, specs)
    actual = np.asarray(native().transform_cpu(matrix, json.dumps(specs)))
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_arrow_feature_state_matches_materialized_stats_without_output_table():
    pa = pytest.importorskip("pyarrow")
    table = pa.table(
        {
            "a": np.asarray([10.0, 9.0, 8.0], dtype=np.float64),
            "b": np.asarray([2.0, 3.0, 4.0], dtype=np.float64),
        }
    )
    recipe = {
        "expected_names": ["a", "b"],
        "specs": _ratio_spec(),
        "groups": [],
        "selected_temporal": [],
        "generated_names": ["ratio"],
        "keep_original": False,
    }
    state = json.loads(native().feature_stats_arrow(table, json.dumps(recipe)))
    assert state["rows"] == 3
    assert state["columns"] == 1
    summary = state["stats"][0]
    assert summary["observed"] == 3
    assert summary["missing"] == 0
    assert summary["sum"] == pytest.approx(10.0)
    assert summary["sum_sq"] == pytest.approx(38.0)


def test_arrow_stream_feature_state_matches_two_batch_materialization():
    pa = pytest.importorskip("pyarrow")
    batch1 = pa.record_batch(
        [
            pa.array([10.0, 9.0], type=pa.float64()),
            pa.array([2.0, 3.0], type=pa.float64()),
        ],
        names=["a", "b"],
    )
    batch2 = pa.record_batch(
        [
            pa.array([8.0], type=pa.float64()),
            pa.array([4.0], type=pa.float64()),
        ],
        names=["a", "b"],
    )
    reader = pa.RecordBatchReader.from_batches(batch1.schema, [batch1, batch2])
    recipe = {
        "expected_names": ["a", "b"],
        "specs": _ratio_spec(),
        "groups": [],
        "selected_temporal": [],
        "generated_names": ["ratio"],
        "keep_original": False,
    }
    state = json.loads(
        native().feature_stats_arrow_stream(reader, json.dumps(recipe))
    )
    assert state["rows"] == 3
    assert state["columns"] == 1
    summary = state["stats"][0]
    assert summary["observed"] == 3
    assert summary["missing"] == 0
    assert summary["sum"] == pytest.approx(10.0)
    assert summary["sum_sq"] == pytest.approx(38.0)


def test_priority_reservoir_merge_matches_full_scan():
    rng = np.random.default_rng(20261215)
    x = np.ascontiguousarray(rng.normal(size=(1000, 5)), dtype=np.float64)
    full_p, full_x = native().priority_reservoir_cpu(
        x,
        64,
        0,
        11,
    )
    left_p, left_x = native().priority_reservoir_cpu(
        x[:500],
        64,
        0,
        11,
    )
    right_p, right_x = native().priority_reservoir_cpu(
        x[500:],
        64,
        500,
        11,
    )
    merged_p, merged_x = native().merge_priority_reservoir(
        left_p,
        left_x,
        right_p,
        right_x,
        64,
    )
    np.testing.assert_array_equal(np.asarray(merged_p), np.asarray(full_p))
    np.testing.assert_allclose(np.asarray(merged_x), np.asarray(full_x), rtol=0, atol=0)
    assert np.asarray(full_x).shape == (64, 5)
