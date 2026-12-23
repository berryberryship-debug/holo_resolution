
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — Relational Contraction Extended Audit
Axiomes Base Labs — Xioranne Lessard

Audit :
- conservation du poids relationnel ;
- intégrité des partitions ;
- reconstruction avec et sans historique ;
- estimation mémoire ;
- métadonnées obligatoires ;
- ratios de séparation ;
- sensibilité au budget mémoire ;
- comparaison des reconstructions.

Les estimations mémoire Python et pickle sont descriptives.
Les graphes utilisés sont synthétiques.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import math
import pickle
import sys
import unittest

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from biofield_relational_contraction_benchmark import (
    Adjacency,
    CoarseGraph,
    ContractionResult,
    MergeRecord,
    contract_graph,
    generate_synthetic_graph,
    reconstruct_coarse_only,
    reconstruct_with_history,
)


Matrix = Tuple[Tuple[float, ...], ...]


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass(frozen=True)
class ReconstructionMetrics:
    valid: bool
    used_history: bool
    absolute_error: float
    relative_error: float
    mean_absolute_error: float
    max_absolute_error: float
    matrix_size: int


@dataclass(frozen=True)
class MemoryMetrics:
    original_bytes: int
    coarse_bytes: int
    history_bytes: int
    total_state_bytes: int
    serialized_history_bytes: int
    mandatory_metadata_bytes: int
    stored_split_ratios: int
    possible_split_ratios: int
    missing_split_ratios: int


@dataclass(frozen=True)
class AuditCase:
    number_of_nodes: int
    seed: int
    memory_budget: Optional[int]
    original_weight: float
    coarse_weight: float
    conservation_error: float
    partition_valid: bool
    history_reconstruction: ReconstructionMetrics
    coarse_reconstruction: ReconstructionMetrics
    memory: MemoryMetrics
    history_length: int
    coarse_nodes: int


@dataclass(frozen=True)
class AuditSummary:
    number_of_cases: int
    valid_partitions: int
    valid_history_reconstructions: int
    mean_conservation_error: float
    mean_history_relative_error: float
    mean_coarse_relative_error: float
    mean_total_state_bytes: float
    mean_serialized_history_bytes: float


# ============================================================
# GRAPH METRICS
# ============================================================

def graph_to_matrix(
    adjacency: Mapping[int, Mapping[int, float]],
    nodes: Optional[Sequence[int]] = None,
) -> Matrix:
    if nodes is None:
        nodes = sorted(adjacency)

    ordered = tuple(nodes)
    matrix = []

    for source in ordered:
        row = []
        edges = adjacency.get(source, {})

        for target in ordered:
            row.append(float(edges.get(target, 0.0)))

        matrix.append(tuple(row))

    return tuple(matrix)


def matrix_total_weight(matrix: Sequence[Sequence[float]]) -> float:
    return math.fsum(
        float(value)
        for row in matrix
        for value in row
    )


def graph_total_weight(
    adjacency: Mapping[int, Mapping[int, float]],
) -> float:
    return math.fsum(
        float(weight)
        for source, neighbors in adjacency.items()
        for target, weight in neighbors.items()
        if source < target
    )


def coarse_total_weight(coarse: CoarseGraph) -> float:
    external = graph_total_weight(coarse.adjacency)
    internal = math.fsum(
        float(value)
        for value in coarse.internal.values()
    )
    return external + internal


def relative_conservation_error(
    reference: float,
    observed: float,
) -> float:
    denominator = abs(reference)

    if denominator <= 1e-15:
        return 0.0 if abs(observed) <= 1e-15 else math.inf

    return abs(observed - reference) / denominator


def reconstruction_metrics(
    original: Mapping[int, Mapping[int, float]],
    reconstructed: Sequence[Sequence[float]],
    valid: bool,
    used_history: bool,
) -> ReconstructionMetrics:
    nodes = sorted(original)
    reference = graph_to_matrix(original, nodes)

    if len(reconstructed) != len(reference):
        raise ValueError("Dimension de reconstruction incorrecte.")

    if any(len(row) != len(reference) for row in reconstructed):
        raise ValueError("Matrice reconstruite non carrée.")

    errors = []

    for i in range(len(reference)):
        for j in range(len(reference)):
            errors.append(
                abs(
                    float(reference[i][j])
                    - float(reconstructed[i][j])
                )
            )

    absolute_error = math.fsum(errors)

    reference_norm = math.fsum(
        abs(value)
        for row in reference
        for value in row
    )

    if reference_norm > 1e-15:
        relative_error = absolute_error / reference_norm
    else:
        relative_error = (
            0.0 if absolute_error <= 1e-15 else math.inf
        )

    mean_error = (
        absolute_error / len(errors)
        if errors else 0.0
    )

    return ReconstructionMetrics(
        valid=bool(valid),
        used_history=bool(used_history),
        absolute_error=absolute_error,
        relative_error=relative_error,
        mean_absolute_error=mean_error,
        max_absolute_error=max(errors, default=0.0),
        matrix_size=len(reference),
    )


# ============================================================
# MEMORY ESTIMATION
# ============================================================

def deep_sizeof(obj: object, seen: Optional[set] = None) -> int:
    if seen is None:
        seen = set()

    object_id = id(obj)

    if object_id in seen:
        return 0

    seen.add(object_id)
    size = sys.getsizeof(obj)

    if isinstance(obj, dict):
        size += sum(
            deep_sizeof(key, seen) + deep_sizeof(value, seen)
            for key, value in obj.items()
        )

    elif isinstance(obj, (list, tuple, set, frozenset)):
        size += sum(deep_sizeof(item, seen) for item in obj)

    elif is_dataclass(obj) and not isinstance(obj, type):
        size += sum(
            deep_sizeof(getattr(obj, field.name), seen)
            for field in fields(obj)
        )

    return size


def mandatory_metadata_size(
    history: Sequence[MergeRecord],
) -> int:
    metadata = [
        (
            record.left,
            record.right,
            record.parent,
            tuple(record.left_members),
            tuple(record.right_members),
            float(record.cross_weight),
            float(record.internal_left_ratio),
        )
        for record in history
    ]

    return deep_sizeof(metadata)


def count_split_ratios(
    history: Sequence[MergeRecord],
) -> int:
    return sum(
        len(record.split_ratios)
        for record in history
    )


def count_possible_split_ratios(
    original: Mapping[int, Mapping[int, float]],
    history: Sequence[MergeRecord],
) -> int:
    """
    Estimation du nombre de ratios candidats.

    Un candidat correspond à un voisin relié aux deux composantes
    fusionnées. Ce décompte est une estimation structurelle et ne
    doit pas être assimilé directement au nombre de ratios exigés
    par le benchmark.
    """

    work: Dict[int, Dict[int, float]] = {
        node: {
            neighbor: float(weight)
            for neighbor, weight in neighbors.items()
        }
        for node, neighbors in original.items()
    }

    possible = 0

    for record in history:
        left = record.left
        right = record.right
        parent = record.parent

        left_neighbors = dict(work.get(left, {}))
        right_neighbors = dict(work.get(right, {}))

        neighbors = (
            set(left_neighbors)
            | set(right_neighbors)
        )

        neighbors.discard(left)
        neighbors.discard(right)
        neighbors.discard(parent)

        parent_row: Dict[int, float] = {}

        for neighbor in neighbors:
            left_weight = float(
                left_neighbors.get(neighbor, 0.0)
            )
            right_weight = float(
                right_neighbors.get(neighbor, 0.0)
            )

            combined = left_weight + right_weight

            if combined <= 0.0:
                continue

            if left_weight > 0.0 and right_weight > 0.0:
                possible += 1

            parent_row[neighbor] = combined

            neighbor_row = work.setdefault(neighbor, {})
            neighbor_row.pop(parent, None)

            if left_weight > 0.0:
                neighbor_row[left] = left_weight

            if right_weight > 0.0:
                neighbor_row[right] = right_weight

        work.pop(left, None)
        work.pop(right, None)
        work[parent] = parent_row

        for neighbor in neighbors:
            if neighbor in work:
                work[neighbor].pop(left, None)
                work[neighbor].pop(right, None)

    return possible


def memory_metrics(
    original: Mapping[int, Mapping[int, float]],
    contraction: ContractionResult,
) -> MemoryMetrics:
    original_bytes = deep_sizeof(original)
    coarse_bytes = deep_sizeof(contraction.coarse)
    history_bytes = deep_sizeof(contraction.history)

    total_state = deep_sizeof(
        (original, contraction.coarse, contraction.history)
    )

    try:
        serialized_history_bytes = len(
            pickle.dumps(
                contraction.history,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )
    except (pickle.PickleError, TypeError, AttributeError):
        serialized_history_bytes = 0

    mandatory_bytes = mandatory_metadata_size(
        contraction.history
    )

    stored = count_split_ratios(contraction.history)

    possible = count_possible_split_ratios(
        original,
        contraction.history,
    )

    # Une absence de limite signifie que le budget n'a pas
    # supprimé de ratios. L'écart entre candidats théoriques
    # et ratios stockés reste une estimation, pas une perte
    # imputable au budget.
    if contraction.memory_budget is None:
        missing = 0
    else:
        missing = max(0, possible - stored)

    return MemoryMetrics(
        original_bytes=original_bytes,
        coarse_bytes=coarse_bytes,
        history_bytes=history_bytes,
        total_state_bytes=total_state,
        serialized_history_bytes=serialized_history_bytes,
        mandatory_metadata_bytes=mandatory_bytes,
        stored_split_ratios=stored,
        possible_split_ratios=possible,
        missing_split_ratios=missing,
    )


# ============================================================
# STRUCTURAL VALIDATION
# ============================================================

def validate_contraction(
    original: Mapping[int, Mapping[int, float]],
    contraction: ContractionResult,
) -> bool:
    original_nodes = set(original)
    coarse = contraction.coarse

    flattened_members = [
        node
        for group in coarse.members.values()
        for node in group
    ]

    membership = set(flattened_members)

    partition_valid = (
        membership == original_nodes
        and len(flattened_members) == len(original_nodes)
    )

    if not partition_valid:
        return False

    if coarse.original_size != len(original_nodes):
        return False

    expected_merges = (
        len(original_nodes) - len(coarse.members)
    )

    if len(contraction.history) != expected_merges:
        return False

    for record in contraction.history:
        if record.left == record.right:
            return False

        if record.parent in (record.left, record.right):
            return False

        if not math.isfinite(float(record.cross_weight)):
            return False

        if not math.isfinite(
            float(record.internal_left_ratio)
        ):
            return False

        for ratio in record.split_ratios.values():
            value = float(ratio)

            if not math.isfinite(value):
                return False

            if not 0.0 <= value <= 1.0:
                return False

    return True


# ============================================================
# AUDIT CASE
# ============================================================

def audit_case(
    number_of_nodes: int,
    seed: int,
    memory_budget: Optional[int],
) -> AuditCase:
    original = generate_synthetic_graph(
        number_of_nodes=number_of_nodes,
        seed=seed,
    )

    contraction = contract_graph(
        original,
        memory_budget=memory_budget,
    )

    original_weight = graph_total_weight(original)
    aggregated_weight = coarse_total_weight(
        contraction.coarse
    )

    conservation_error = relative_conservation_error(
        original_weight,
        aggregated_weight,
    )

    partition_valid = validate_contraction(
        original,
        contraction,
    )

    history_result = reconstruct_with_history(
        contraction.coarse,
        contraction.history,
    )

    coarse_result = reconstruct_coarse_only(
        contraction.coarse
    )

    history_metrics = reconstruction_metrics(
        original,
        history_result.adjacency,
        history_result.valid,
        True,
    )

    coarse_metrics = reconstruction_metrics(
        original,
        coarse_result.adjacency,
        coarse_result.valid,
        False,
    )

    memory = memory_metrics(original, contraction)

    return AuditCase(
        number_of_nodes=number_of_nodes,
        seed=seed,
        memory_budget=memory_budget,
        original_weight=original_weight,
        coarse_weight=aggregated_weight,
        conservation_error=conservation_error,
        partition_valid=partition_valid,
        history_reconstruction=history_metrics,
        coarse_reconstruction=coarse_metrics,
        memory=memory,
        history_length=len(contraction.history),
        coarse_nodes=len(contraction.coarse.members),
    )


# ============================================================
# CAMPAIGNS
# ============================================================

def run_campaign(
    node_counts: Sequence[int] = (8, 12, 16, 24),
    seeds: Sequence[int] = (11, 23, 37),
    budgets: Sequence[Optional[int]] = (0, 8, 32, 128, None),
) -> List[AuditCase]:
    cases = []

    for number_of_nodes in node_counts:
        for seed in seeds:
            for budget in budgets:
                cases.append(
                    audit_case(
                        number_of_nodes,
                        seed,
                        budget,
                    )
                )

    return cases


def summarize_cases(
    cases: Sequence[AuditCase],
) -> AuditSummary:
    if not cases:
        return AuditSummary(
            number_of_cases=0,
            valid_partitions=0,
            valid_history_reconstructions=0,
            mean_conservation_error=0.0,
            mean_history_relative_error=0.0,
            mean_coarse_relative_error=0.0,
            mean_total_state_bytes=0.0,
            mean_serialized_history_bytes=0.0,
        )

    count = len(cases)

    return AuditSummary(
        number_of_cases=count,
        valid_partitions=sum(
            case.partition_valid for case in cases
        ),
        valid_history_reconstructions=sum(
            case.history_reconstruction.valid for case in cases
        ),
        mean_conservation_error=math.fsum(
            case.conservation_error for case in cases
        ) / count,
        mean_history_relative_error=math.fsum(
            case.history_reconstruction.relative_error
            for case in cases
        ) / count,
        mean_coarse_relative_error=math.fsum(
            case.coarse_reconstruction.relative_error
            for case in cases
        ) / count,
        mean_total_state_bytes=math.fsum(
            case.memory.total_state_bytes for case in cases
        ) / count,
        mean_serialized_history_bytes=math.fsum(
            case.memory.serialized_history_bytes
            for case in cases
        ) / count,
    )


def budget_sensitivity(
    number_of_nodes: int = 16,
    seed: int = 20261223,
    budgets: Sequence[Optional[int]] = (
        0, 4, 8, 16, 32, 64, None
    ),
) -> List[AuditCase]:
    return [
        audit_case(number_of_nodes, seed, budget)
        for budget in budgets
    ]


def compare_budget_monotonicity(
    cases: Sequence[AuditCase],
) -> bool:
    ordered = sorted(
        cases,
        key=lambda case: (
            math.inf
            if case.memory_budget is None
            else case.memory_budget
        ),
    )

    errors = [
        case.history_reconstruction.relative_error
        for case in ordered
    ]

    return all(
        errors[index + 1] <= errors[index] + 1e-12
        for index in range(len(errors) - 1)
    )


# ============================================================
# REPORT
# ============================================================

def display_case(case: AuditCase) -> None:
    print(
        f"\nN={case.number_of_nodes} "
        f"seed={case.seed} "
        f"budget={case.memory_budget}"
    )

    print(f"  poids initial       : {case.original_weight:.10f}")
    print(f"  poids coarse        : {case.coarse_weight:.10f}")
    print(f"  erreur conservation : {case.conservation_error:.10e}")
    print(f"  partition valide    : {case.partition_valid}")

    print(
        "  reconstruction historique : "
        f"{case.history_reconstruction.relative_error:.10e}"
    )

    print(
        "  reconstruction coarse    : "
        f"{case.coarse_reconstruction.relative_error:.10e}"
    )

    print(
        f"  mémoire totale      : "
        f"{case.memory.total_state_bytes} octets"
    )

    print(
        f"  historique pickle   : "
        f"{case.memory.serialized_history_bytes} octets"
    )

    print(
        f"  ratios stockés      : "
        f"{case.memory.stored_split_ratios}"
    )

    print(
        f"  ratios candidats    : "
        f"{case.memory.possible_split_ratios}"
    )

    print(
        f"  écart estimé        : "
        f"{case.memory.missing_split_ratios}"
    )


def display_summary(summary: AuditSummary) -> None:
    print("\n" + "=" * 64)
    print("RELATIONAL CONTRACTION — CAMPAIGN SUMMARY")
    print("=" * 64)

    print(f"Cas audités                 : {summary.number_of_cases}")
    print(f"Partitions valides          : {summary.valid_partitions}")

    print(
        "Reconstructions historiques : "
        f"{summary.valid_history_reconstructions}"
    )

    print(
        "Erreur moyenne conservation : "
        f"{summary.mean_conservation_error:.10e}"
    )

    print(
        "Erreur relative historique  : "
        f"{summary.mean_history_relative_error:.10e}"
    )

    print(
        "Erreur relative coarse-only : "
        f"{summary.mean_coarse_relative_error:.10e}"
    )

    print(
        "Mémoire totale moyenne      : "
        f"{summary.mean_total_state_bytes:.2f} octets"
    )

    print(
        "Historique sérialisé moyen  : "
        f"{summary.mean_serialized_history_bytes:.2f} octets"
    )


def display_report(cases: Sequence[AuditCase]) -> None:
    print("\n" + "=" * 64)
    print("BIOFIELD MODEL — RELATIONAL CONTRACTION AUDIT")
    print("=" * 64)

    for case in cases:
        display_case(case)

    display_summary(summarize_cases(cases))


# ============================================================
# UNIT TESTS — 19 TESTS
# ============================================================

class TestRelationalContractionAudit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.original = generate_synthetic_graph(
            number_of_nodes=10,
            seed=20261223,
        )

        cls.contraction = contract_graph(
            cls.original,
            memory_budget=None,
        )

    def test_graph_weight_is_positive(self):
        self.assertGreater(
            graph_total_weight(self.original),
            0.0,
        )

    def test_aggregate_weight_is_conserved(self):
        original_weight = graph_total_weight(self.original)
        aggregated_weight = coarse_total_weight(
            self.contraction.coarse
        )

        self.assertLess(
            relative_conservation_error(
                original_weight,
                aggregated_weight,
            ),
            1e-9,
        )

    def test_coarse_partition_contains_all_nodes(self):
        flattened = [
            node
            for group in self.contraction.coarse.members.values()
            for node in group
        ]

        self.assertEqual(
            set(flattened),
            set(self.original),
        )

    def test_history_has_expected_number_of_merges(self):
        expected = (
            len(self.original)
            - len(self.contraction.coarse.members)
        )

        self.assertEqual(
            len(self.contraction.history),
            expected,
        )

    def test_full_history_reconstructs_original(self):
        result = reconstruct_with_history(
            self.contraction.coarse,
            self.contraction.history,
        )

        self.assertTrue(result.valid)

        metrics = reconstruction_metrics(
            self.original,
            result.adjacency,
            result.valid,
            True,
        )

        self.assertLess(metrics.relative_error, 1e-9)

    def test_coarse_reconstruction_is_finite(self):
        result = reconstruct_coarse_only(
            self.contraction.coarse
        )

        values = [
            value
            for row in result.adjacency
            for value in row
        ]

        self.assertTrue(
            all(math.isfinite(value) for value in values)
        )

    def test_zero_budget_has_no_split_ratios(self):
        contraction = contract_graph(
            self.original,
            memory_budget=0,
        )

        self.assertEqual(
            count_split_ratios(contraction.history),
            0,
        )

    def test_zero_budget_keeps_mandatory_records(self):
        contraction = contract_graph(
            self.original,
            memory_budget=0,
        )

        self.assertEqual(
            len(contraction.history),
            max(
                0,
                len(self.original)
                - len(contraction.coarse.members),
            ),
        )

    def test_ratio_count_respects_budget(self):
        budget = 8

        contraction = contract_graph(
            self.original,
            memory_budget=budget,
        )

        self.assertLessEqual(
            count_split_ratios(contraction.history),
            budget,
        )

    def test_memory_metadata_is_nonzero(self):
        size = mandatory_metadata_size(
            self.contraction.history
        )

        self.assertGreater(size, 0)

    def test_serialized_history_is_nonzero(self):
        metrics = memory_metrics(
            self.original,
            self.contraction,
        )

        self.assertGreater(
            metrics.serialized_history_bytes,
            0,
        )

    def test_python_memory_is_nonzero(self):
        metrics = memory_metrics(
            self.original,
            self.contraction,
        )

        self.assertGreater(
            metrics.total_state_bytes,
            0,
        )

    def test_unlimited_history_has_no_missing_ratios(self):
        metrics = memory_metrics(
            self.original,
            self.contraction,
        )

        self.assertIsNone(
            self.contraction.memory_budget
        )

        self.assertEqual(
            metrics.missing_split_ratios,
            0,
        )

    def test_contraction_validation_passes(self):
        self.assertTrue(
            validate_contraction(
                self.original,
                self.contraction,
            )
        )

    def test_audit_case_returns_valid_metrics(self):
        case = audit_case(
            number_of_nodes=8,
            seed=91,
            memory_budget=None,
        )

        self.assertTrue(case.partition_valid)
        self.assertGreaterEqual(case.conservation_error, 0.0)
        self.assertGreater(case.memory.total_state_bytes, 0)

    def test_campaign_summary_counts_cases(self):
        cases = run_campaign(
            node_counts=(6,),
            seeds=(1, 2),
            budgets=(0, None),
        )

        summary = summarize_cases(cases)

        self.assertEqual(summary.number_of_cases, 4)

    def test_budget_sensitivity_returns_all_budgets(self):
        budgets = (0, 4, 8, None)

        cases = budget_sensitivity(
            number_of_nodes=8,
            seed=17,
            budgets=budgets,
        )

        self.assertEqual(len(cases), len(budgets))

        self.assertEqual(
            tuple(case.memory_budget for case in cases),
            budgets,
        )

    def test_reconstruction_errors_are_nonnegative(self):
        case = audit_case(
            number_of_nodes=8,
            seed=37,
            memory_budget=0,
        )

        self.assertGreaterEqual(
            case.history_reconstruction.absolute_error,
            0.0,
        )

        self.assertGreaterEqual(
            case.coarse_reconstruction.absolute_error,
            0.0,
        )

    def test_matrix_metric_rejects_wrong_dimensions(self):
        with self.assertRaises(ValueError):
            reconstruction_metrics(
                self.original,
                ((0.0, 1.0),),
                True,
                False,
            )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("\nRunning relational contraction campaign...")

    cases = run_campaign()
    display_report(cases)

    print("\nRunning budget sensitivity...")

    sensitivity = budget_sensitivity()

    for case in sensitivity:
        display_case(case)

    print(
        "\nBudget error monotonicity (descriptive): "
        f"{compare_budget_monotonicity(sensitivity)}"
    )


if __name__ == "__main__":
    main()
    unittest.main()
