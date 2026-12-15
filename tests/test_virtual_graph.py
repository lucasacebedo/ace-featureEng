from ace_feature_eng.virtual import compile_virtual_graph


def test_virtual_graph_classifies_exact_discovery_aliases():
    specs = [
        {
            "name": "x_identity",
            "operator": "identity",
            "inputs": [0],
            "estimated_cardinality": 10_000,
        },
        {
            "name": "x_log",
            "operator": "signed_log1p",
            "inputs": [0],
            "estimated_cardinality": 10_000,
        },
        {
            "name": "segment_positive",
            "operator": "positive_flag",
            "inputs": [1],
            "estimated_cardinality": 2,
        },
        {
            "name": "ratio",
            "operator": "safe_ratio",
            "inputs": [0, 1],
            "estimated_cardinality": 10_000,
        },
    ]
    graph = compile_virtual_graph(
        specs,
        unique_counts=[10_000, 12],
        source_columns=2,
        dictionary_limit=4096,
    )
    result = graph.as_dict(target_rows=1_000_000_000)

    assert result["execution_classes"]["zero_copy_alias"] == 1
    assert result["execution_classes"]["monotonic_alias"] == 1
    assert result["execution_classes"]["dictionary_unary"] == 1
    assert result["execution_classes"]["fused_multi_input"] == 1
    assert result["virtualized_features"] == 2
    assert result["physical_discovery_features"] == 2
    assert result["logical_values"] == 4_000_000_000


def test_virtual_graph_can_represent_1b_by_500_without_dense_output():
    specs = [
        {
            "name": f"x{i}_log",
            "operator": "signed_log1p",
            "inputs": [i],
            "estimated_cardinality": 100_000,
        }
        for i in range(500)
    ]
    graph = compile_virtual_graph(
        specs,
        unique_counts=[100_000] * 500,
        source_columns=500,
    )
    result = graph.as_dict(target_rows=1_000_000_000)

    assert result["virtualized_features"] == 500
    assert result["physical_discovery_features"] == 0
    assert result["virtualized_fraction"] == 1.0
    assert result["logical_values"] == 500_000_000_000
    assert result["logical_float64_bytes"] == 4_000_000_000_000
