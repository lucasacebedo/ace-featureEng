from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping


ZERO_COPY_ALIASES = frozenset({"identity"})
MONOTONIC_ALIASES = frozenset({"signed_log1p"})
DICTIONARY_UNARY = frozenset(
    {
        "signed_log1p",
        "positive_flag",
        "missing_flag",
        "recency_bucket",
        "severity_bucket",
    }
)
VIRTUAL_DISCOVERY_CLASSES = frozenset(
    {"zero_copy_alias", "monotonic_alias"}
)


@dataclass(frozen=True)
class VirtualFeature:
    name: str
    operator: str
    inputs: tuple[int, ...]
    execution_class: str
    estimated_cardinality: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "operator": self.operator,
            "inputs": list(self.inputs),
            "execution_class": self.execution_class,
            "estimated_cardinality": self.estimated_cardinality,
        }


@dataclass(frozen=True)
class VirtualFeatureGraph:
    features: tuple[VirtualFeature, ...]
    source_columns: int
    dictionary_limit: int

    @property
    def counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for feature in self.features:
            result[feature.execution_class] = (
                result.get(feature.execution_class, 0) + 1
            )
        return result

    @property
    def virtual_discovery_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, feature in enumerate(self.features)
            if feature.execution_class in VIRTUAL_DISCOVERY_CLASSES
        )

    @property
    def physical_discovery_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, feature in enumerate(self.features)
            if feature.execution_class not in VIRTUAL_DISCOVERY_CLASSES
        )

    def as_dict(self, *, target_rows: int | None = None) -> dict[str, Any]:
        counts = self.counts
        logical_values = (
            None if target_rows is None else int(target_rows) * len(self.features)
        )
        logical_bytes = (
            None if logical_values is None else logical_values * 8
        )
        virtualized = len(self.virtual_discovery_indices)
        return {
            "source_columns": self.source_columns,
            "generated_features": len(self.features),
            "dictionary_limit": self.dictionary_limit,
            "execution_classes": counts,
            "virtualized_features": virtualized,
            "physical_discovery_features": len(self.physical_discovery_indices),
            "virtualized_fraction": (
                virtualized / len(self.features) if self.features else 1.0
            ),
            "logical_values": logical_values,
            "logical_float64_bytes": logical_bytes,
            "features": [feature.as_dict() for feature in self.features],
        }


def compile_virtual_graph(
    specs: Iterable[Mapping[str, Any]],
    *,
    unique_counts: Iterable[int],
    source_columns: int,
    dictionary_limit: int = 4096,
) -> VirtualFeatureGraph:
    unique = [max(0, int(value)) for value in unique_counts]
    features: list[VirtualFeature] = []
    for raw in specs:
        operator = str(raw.get("operator", ""))
        inputs = tuple(int(value) for value in raw.get("inputs", ()))
        cardinality = int(raw.get("estimated_cardinality", 0) or 0)

        if operator in ZERO_COPY_ALIASES and len(inputs) == 1:
            execution_class = "zero_copy_alias"
        elif operator in MONOTONIC_ALIASES and len(inputs) == 1:
            # Strictly monotonic transforms preserve held-out ordering and
            # therefore the continuous-feature Gini/AUC ranking used by ACE.
            execution_class = "monotonic_alias"
        elif (
            operator in DICTIONARY_UNARY
            and len(inputs) == 1
            and 0 <= inputs[0] < len(unique)
            and 0 < unique[inputs[0]] <= dictionary_limit
        ):
            execution_class = "dictionary_unary"
        elif len(inputs) <= 1:
            execution_class = "fused_unary"
        else:
            execution_class = "fused_multi_input"

        features.append(
            VirtualFeature(
                name=str(raw.get("name", "")),
                operator=operator,
                inputs=inputs,
                execution_class=execution_class,
                estimated_cardinality=cardinality,
            )
        )

    return VirtualFeatureGraph(
        features=tuple(features),
        source_columns=int(source_columns),
        dictionary_limit=int(dictionary_limit),
    )
