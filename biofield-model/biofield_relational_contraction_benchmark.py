
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL
Relational Contraction — Extended Audit
========================================

Audit autonome de la contraction relationnelle hiérarchique.

Fichier source requis :
biofield_relational_contraction_benchmark.py

AXES D'AUDIT
------------
1. Conservation du poids relationnel total.
2. Conservation des poids internes et externes.
3. Reconstruction sans historique.
4. Reconstruction avec historique complet.
5. Reconstruction avec historique sous budget mémoire.
6. Perte relationnelle relative.
7. Erreur absolue et quadratique.
8. Mémoire des rapports de partage.
9. Mémoire des métadonnées obligatoires.
10. Taille sérialisée de l'historique.
11. Empreinte mémoire Python estimée.
12. Sensibilité à la taille du graphe.
13. Sensibilité à la graine.
14. Sensibilité au budget mémoire.
15. Vérification de cohérence des reconstructions.

LIMITES
-------
- Graphes synthétiques non orientés pondérés.
- Aucun jeu de données biologique.
- Les octets Python sont une estimation récursive.
- La sérialisation pickle mesure une représentation sérialisée,
  pas nécessairement la mémoire réellement utilisée à l'exécution.
- Les erreurs de reconstruction ne constituent pas une mesure
  directe de perte de conscience ou d'information biologique.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import math
import pickle
import random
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
# 1. STRUCTURES DE RÉSULTATS
# ============================================================

@dataclass(frozen=True)
class ReconstructionMetrics:
    relative_l1_error: float
    relative_l2_error: float
    maximum_absolute_error: float
    reconstructed_weight: float
    reference_weight: float
    relative_weight_error: float


@dataclass(frozen=True)
class MemoryMetrics:
    stored_split_ratios: int
    missing_split_ratios: int
    mandatory_records: int
    mandatory_metadata_bytes: int
    history_python_bytes: int
    coarse_python_bytes: int
    original_graph_python_bytes: int
    serialized_history_bytes: int
    total_audit_state_bytes: int


@dataclass(frozen=True)
class AuditCase:
    number_of_nodes: int
    seed: int
    memory_budget: Optional[int]
    coarse_nodes: int
    contraction_ratio: float
    aggregate_conservation_error: float
    coarse_metrics: ReconstructionMetrics
    history_metrics: ReconstructionMetrics
    memory: MemoryMetrics


@dataclass(frozen=True)
class AuditSummary:
    number_of_cases: int
    mean_coarse_error: float
    mean_history_error: float
    mean_memory_bytes: float
    maximum_conservation_error: float
    exact_history_cases: int


# ============================================================
# 2. MATRICES ET MESURES RELATIONNELLES
# ============================================================

def graph_to_matrix(graph: Adjacency, size: int) -> Matrix:
    matrix = [[0.0] * size for _ in range(size)]

    for i, row in graph.items():
        for j, weight in row.items():
            matrix[i][j] = weight

    return tuple(tuple(row) for row in matrix)


def matrix_total_weight(matrix: Matrix) -> float:
    return sum(
        matrix[i][j]
        for i in range(len(matrix))
        for j in range(i + 1, len(matrix))
    )


def graph_total_weight(graph: Adjacency) -> float:
    return sum(
        weight
        for row in graph.values()
        for weight in row.values()
    ) / 2.0


def coarse_total_weight(coarse: CoarseGraph) -> float:
    external = sum(
        weight
        for row in coarse.adjacency.values()
        for weight in row.values()
    ) / 2.0

    internal = sum(coarse.internal.values())

    return external + internal


def relative_conservation_error(
    reference: float,
    candidate: float,
) -> float:
    if reference == 0.0:
        return 0.0 if candidate == 0.0 else math.inf

    return abs(reference - candidate) / abs(reference)


def reconstruction_metrics(
    reference: Matrix,
    candidate: Matrix,
) -> ReconstructionMetrics:
    if len(reference) != len(candidate):
        raise ValueError("Matrix dimensions differ.")

    n = len(reference)

    squared_error = 0.0
    absolute_error = 0.0
    maximum_error = 0.0
    reference_squared = 0.0
    reference_absolute = 0.0

    for i in range(n):
        if len(reference[i]) != len(candidate[i]):
            raise ValueError("Matrix dimensions differ.")

        for j in range(n):
            difference = reference[i][j] - candidate[i][j]

            squared_error += difference * difference
            absolute_error += abs(difference)
            maximum_error = max(maximum_error, abs(difference))

            reference_squared += reference[i][j] ** 2
            reference_absolute += abs(reference[i][j])

    relative_l2 = (
        math.sqrt(squared_error / reference_squared)
        if reference_squared > 0.0
        else (0.0 if squared_error == 0.0 else math.inf)
    )

    relative_l1 = (
        absolute_error / reference_absolute
        if reference_absolute > 0.0
        else (0.0 if absolute_error == 0.0 else math.inf)
    )

    reference_weight = matrix_total_weight(reference)
    reconstructed_weight = matrix_total_weight(candidate)

    return ReconstructionMetrics(
        relative_l1_error=relative_l1,
        relative_l2_error=relative_l2,
        maximum_absolute_error=maximum_error,
        reconstructed_weight=reconstructed_weight,
        reference_weight=reference_weight,
        relative_weight_error=relative_conservation_error(
            reference_weight,
            reconstructed_weight,
        ),
    )


# ============================================================
# 3. MÉMOIRE
# ============================================================

def deep_sizeof(obj, seen=None) -> int:
    """
    Estimation récursive de la taille des objets Python.

    Les objets déjà rencontrés ne sont pas comptés une seconde fois.
    Cette estimation ne correspond pas à un profilage mémoire natif.
    """
    if seen is None:
        seen = set()

    object_id = id(obj)

    if object_id in seen:
        return 0

    seen.add(object_id)

    size = sys.getsizeof(obj)

    if is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            size += deep_sizeof(
                getattr(obj, field.name),
                seen,
            )

    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            size += deep_sizeof(key, seen)
            size += deep_sizeof(value, seen)

    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            size += deep_sizeof(item, seen)

    elif hasattr(obj, "__dict__"):
        size += deep_sizeof(vars(obj), seen)

    return size


def mandatory_metadata_size(
    history: Sequence[MergeRecord],
) -> int:
    """
    Estime les métadonnées de fusion hors dictionnaires split_ratios.

    Les tuples left_members/right_members sont inclus.
    """
    records = []

    for record in history:
        records.append(
            (
                record.left,
                record.right,
                record.parent,
                record.left_members,
                record.right_members,
                record.cross_weight,
                record.internal_left_ratio,
            )
        )

    return deep_sizeof(records)


def count_split_ratios(
    history: Sequence[MergeRecord],
) -> int:
    return sum(
        len(record.split_ratios)
        for record in history
    )


def count_possible_split_ratios(
    history: Sequence[MergeRecord],
    coarse: CoarseGraph,
) -> int:
    """
    Compte les rapports potentiellement nécessaires à la remontée.

    Cette valeur est une borne descriptive calculée sur les voisins
    présents dans chaque niveau reconstruit, pas une taille mémoire.
    """
    work = {
        node: dict(row)
        for node, row in coarse.adjacency.items()
    }

    total = 0

    for record in reversed(history):
        parent = record.parent

        if parent not in work:
            continue

        total += len(work[parent])

        parent_neighbors = list(work[parent].items())

        for neighbor, weight in parent_neighbors:
            ratio = record.split_ratios.get(neighbor, 0.5)

            left_weight = weight * ratio
            right_weight = weight - left_weight

            work[neighbor].pop(parent, None)

            if left_weight > 0.0:
                work[neighbor][record.left] = left_weight

            if right_weight > 0.0:
                work[neighbor][record.right] = right_weight

        del work[parent]
        work[record.left] = {}
        work[record.right] = {}

    return total


def memory_metrics(
    original: Adjacency,
    contraction: ContractionResult,
) -> MemoryMetrics:
    stored = count_split_ratios(contraction.history)

    possible = count_possible_split_ratios(
        contraction.history,
        contraction.coarse,
    )

    missing = max(0, possible - stored)

    metadata_bytes = mandatory_metadata_size(
        contraction.history
    )

    history_bytes = deep_sizeof(
        contraction.history
    )

    coarse_bytes = deep_sizeof(
        contraction.coarse
    )

    original_bytes = deep_sizeof(original)

    serialized_bytes = len(
        pickle.dumps(
            contraction.history,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    )

    total_state = (
        history_bytes
        + coarse_bytes
        + original_bytes
    )

    return MemoryMetrics(
        stored_split_ratios=stored,
        missing_split_ratios=missing,
        mandatory_records=len(contraction.history),
        mandatory_metadata_bytes=metadata_bytes,
        history_python_bytes=history_bytes,
        coarse_python_bytes=coarse_bytes,
        original_graph_python_bytes=original_bytes,
        serialized_history_bytes=serialized_bytes,
        total_audit_state_bytes=total_state,
    )


# ============================================================
# 4. VALIDATION STRUCTURELLE
# ============================================================

def validate_contraction(
    original: Adjacency,
    contraction: ContractionResult,
) -> Dict[str, bool]:
    coarse = contraction.coarse

    original_nodes = set(original)
    coarse_nodes = set(coarse.members)

    membership = set()

    for group in coarse.members.values():
        membership.update(group)

    partition_valid = membership == original_nodes

    aggregate_valid = math.isclose(
        graph_total_weight(original),
        coarse_total_weight(coarse),
        rel_tol=1e-10,
        abs_tol=1e-10,
    )

    history_valid = (
        len(contraction.history) == len(original_nodes) - 1
    )

    parent_ids = [
        record.parent
        for record in contraction.history
    ]

    parent_ids_valid = (
        len(parent_ids) == len(set(parent_ids))
    )

    ratios_valid = all(
        math.isfinite(ratio) and 0.0 <= ratio <= 1.0
        for record in contraction.history
        for ratio in record.split_ratios.values()
    )

    budget_valid = (
        contraction.memory_budget is None
        or contraction.memory_used <= contraction.memory_budget
    )

    coarse_nodes_valid = (
        len(coarse_nodes) == 1
        and len(coarse.members) == 1
    )

    return {
        "partition_valid": partition_valid,
        "aggregate_valid": aggregate_valid,
        "history_length_valid": history_valid,
        "parent_ids_valid": parent_ids_valid,
        "ratios_valid": ratios_valid,
        "budget_valid": budget_valid,
        "coarse_nodes_valid": coarse_nodes_valid,
    }


# ============================================================
# 5. AUDIT D'UN CAS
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

    reference = graph_to_matrix(
        original,
        number_of_nodes,
    )

    coarse_result = reconstruct_coarse_only(
        contraction.coarse
    )

    history_result = reconstruct_with_history(
        contraction.coarse,
        contraction.history,
    )

    coarse_metrics = reconstruction_metrics(
        reference,
        coarse_result.adjacency,
    )

    history_metrics = reconstruction_metrics(
        reference,
        history_result.adjacency,
    )

    conservation_error = relative_conservation_error(
        graph_total_weight(original),
        coarse_total_weight(contraction.coarse),
    )

    memory = memory_metrics(
        original,
        contraction,
    )

    return AuditCase(
        number_of_nodes=number_of_nodes,
        seed=seed,
        memory_budget=memory_budget,
        coarse_nodes=len(contraction.coarse.members),
        contraction_ratio=(
            len(contraction.coarse.members) / number_of_nodes
        ),
        aggregate_conservation_error=conservation_error,
        coarse_metrics=coarse_metrics,
        history_metrics=history_metrics,
        memory=memory,
    )


# ============================================================
# 6. CAMPAGNE MULTI-BUDGETS ET MULTI-GRAPHES
# ============================================================

def run_campaign(
    node_counts: Sequence[int] = (8, 12, 16, 24),
    seeds: Sequence[int] = (17, 41, 20261223),
    budgets: Sequence[Optional[int]] = (0, 5, 15, 30, None),
) -> List[AuditCase]:
    cases = []

    for number_of_nodes in node_counts:
        for seed in seeds:
            for budget in budgets:
                cases.append(
                    audit_case(
                        number_of_nodes=number_of_nodes,
                        seed=seed,
                        memory_budget=budget,
                    )
                )

    return cases


def summarize_cases(
    cases: Sequence[AuditCase],
) -> AuditSummary:
    if not cases:
        raise ValueError("At least one audit case is required.")

    count = len(cases)

    mean_coarse = sum(
        case.coarse_metrics.relative_l2_error
        for case in cases
    ) / count

    mean_history = sum(
        case.history_metrics.relative_l2_error
        for case in cases
    ) / count

    mean_memory = sum(
        case.memory.total_audit_state_bytes
        for case in cases
    ) / count

    maximum_conservation = max(
        case.aggregate_conservation_error
        for case in cases
    )

    exact_cases = sum(
        case.history_metrics.relative_l2_error < 1e-10
        for case in cases
    )

    return AuditSummary(
        number_of_cases=count,
        mean_coarse_error=mean_coarse,
        mean_history_error=mean_history,
        mean_memory_bytes=mean_memory,
        maximum_conservation_error=maximum_conservation,
        exact_history_cases=exact_cases,
    )


# ============================================================
# 7. ANALYSE DE SENSIBILITÉ AU BUDGET
# ============================================================

def budget_sensitivity(
    number_of_nodes: int = 16,
    seed: int = 20261223,
    budgets: Sequence[Optional[int]] = (0, 2, 5, 10, 20, None),
) -> List[AuditCase]:
    return [
        audit_case(
            number_of_nodes,
            seed,
            budget,
        )
        for budget in budgets
    ]


def compare_budget_monotonicity(
    cases: Sequence[AuditCase],
) -> Dict[str, bool]:
    """
    Vérifie les tendances observées.

    Une erreur de reconstruction n'est pas nécessairement monotone
    pour tous les graphes et toutes les répartitions de poids.
    La fonction rapporte donc les tendances sans les imposer.
    """
    ordered = sorted(
        cases,
        key=lambda case: (
            math.inf
            if case.memory_budget is None
            else case.memory_budget
        ),
    )

    errors = [
        case.history_metrics.relative_l2_error
        for case in ordered
    ]

    stored = [
        case.memory.stored_split_ratios
        for case in ordered
    ]

    return {
        "stored_ratios_non_decreasing": all(
            stored[i] <= stored[i + 1]
            for i in range(len(stored) - 1)
        ),
        "history_error_non_increasing": all(
            errors[i] >= errors[i + 1] - 1e-12
            for i in range(len(errors) - 1)
        ),
    }


# ============================================================
# 8. RAPPORT
# ============================================================

def display_case(case: AuditCase) -> None:
    budget = (
        "unlimited"
        if case.memory_budget is None
        else str(case.memory_budget)
    )

    print(
        f"N={case.number_of_nodes:3d} "
        f"seed={case.seed:10d} "
        f"budget={budget:9s} "
        f"coarse={case.coarse_nodes:3d} "
        f"ratios={case.memory.stored_split_ratios:5d} "
        f"missing={case.memory.missing_split_ratios:5d}"
    )

    print(
        f"    L1 coarse={case.coarse_metrics.relative_l1_error:.6e} "
        f"L2 coarse={case.coarse_metrics.relative_l2_error:.6e}"
    )

    print(
        f"    L1 history={case.history_metrics.relative_l1_error:.6e} "
        f"L2 history={case.history_metrics.relative_l2_error:.6e}"
    )

    print(
        f"    conservation={case.aggregate_conservation_error:.6e} "
        f"metadata={case.memory.mandatory_metadata_bytes} B "
        f"history={case.memory.history_python_bytes} B "
        f"pickle={case.memory.serialized_history_bytes} B"
    )


def display_summary(summary: AuditSummary) -> None:
    print()
    print("CAMPAIGN SUMMARY")
    print("=" * 60)
    print(f"Cases                         : {summary.number_of_cases}")
    print(f"Mean coarse reconstruction L2: {summary.mean_coarse_error:.8e}")
    print(f"Mean history reconstruction L2: {summary.mean_history_error:.8e}")
    print(f"Mean total state memory       : {summary.mean_memory_bytes:.2f} B")
    print(f"Maximum conservation error   : {summary.maximum_conservation_error:.8e}")
    print(f"Exact history cases           : {summary.exact_history_cases}")


def display_report(cases: Sequence[AuditCase]) -> None:
    print("BIOFIELD — RELATIONAL CONTRACTION EXTENDED AUDIT")
    print("=" * 76)

    for case in cases:
        display_case(case)

    display_summary(summarize_cases(cases))

    print()
    print("INTERPRETATION")
    print("- Conservation : poids agrégé conservé ou non.")
    print("- Coarse error : erreur sans historique.")
    print("- History error : erreur avec historique disponible.")
    print("- Metadata : coût estimé des métadonnées de fusion.")
    print("- History : estimation récursive des objets historiques.")
    print("- Pickle : taille sérialisée de l'historique.")
    print("- Total state : graphe initial + graphe contracté + historique.")
    print()
    print("Les erreurs mesurent la fidélité de reconstruction des poids.")
    print("Elles ne mesurent pas directement une quantité d'information")
    print("au sens de Shannon ni une propriété biologique.")


# ============================================================
# 9. TESTS UNITAIRES
# ============================================================

class TestRelationalContractionAudit(unittest.TestCase):

    def setUp(self):
        self.graph = generate_synthetic_graph(
            number_of_nodes=12,
            seed=731,
        )

        self.full = contract_graph(
            self.graph,
            memory_budget=None,
        )

        self.reference = graph_to_matrix(
            self.graph,
            len(self.graph),
        )

    def test_graph_weight_is_positive(self):
        self.assertGreater(
            graph_total_weight(self.graph),
            0.0,
        )

    def test_aggregate_weight_is_conserved(self):
        self.assertAlmostEqual(
            graph_total_weight(self.graph),
            coarse_total_weight(self.full.coarse),
            places=10,
        )

    def test_coarse_partition_contains_all_nodes(self):
        checks = validate_contraction(
            self.graph,
            self.full,
        )

        self.assertTrue(checks["partition_valid"])

    def test_history_has_expected_number_of_merges(self):
        self.assertEqual(
            len(self.full.history),
            len(self.graph) - 1,
        )

    def test_full_history_reconstructs_original(self):
        result = reconstruct_with_history(
            self.full.coarse,
            self.full.history,
        )

        metrics = reconstruction_metrics(
            self.reference,
            result.adjacency,
        )

        self.assertLess(
            metrics.relative_l2_error,
            1e-10,
        )

    def test_coarse_reconstruction_is_finite(self):
        result = reconstruct_coarse_only(
            self.full.coarse,
        )

        metrics = reconstruction_metrics(
            self.reference,
            result.adjacency,
        )

        self.assertTrue(
            math.isfinite(metrics.relative_l2_error)
        )

    def test_zero_budget_has_no_split_ratios(self):
        result = contract_graph(
            self.graph,
            memory_budget=0,
        )

        self.assertEqual(
            count_split_ratios(result.history),
            0,
        )

    def test_zero_budget_keeps_mandatory_records(self):
        result = contract_graph(
            self.graph,
            memory_budget=0,
        )

        self.assertEqual(
            len(result.history),
            len(self.graph) - 1,
        )

    def test_ratio_count_respects_budget(self):
        budget = 5

        result = contract_graph(
            self.graph,
            memory_budget=budget,
        )

        self.assertLessEqual(
            count_split_ratios(result.history),
            budget,
        )

    def test_memory_metadata_is_nonzero(self):
        metrics = memory_metrics(
            self.graph,
            self.full,
        )

        self.assertGreater(
            metrics.mandatory_metadata_bytes,
            0,
        )

    def test_serialized_history_is_nonzero(self):
        metrics = memory_metrics(
            self.graph,
            self.full,
        )

        self.assertGreater(
            metrics.serialized_history_bytes,
            0,
        )

    def test_python_memory_is_nonzero(self):
        metrics = memory_metrics(
            self.graph,
            self.full,
        )

        self.assertGreater(
            metrics.history_python_bytes,
            0,
        )

    def test_unlimited_history_has_no_missing_ratios(self):
        metrics = memory_metrics(
            self.graph,
            self.full,
        )

        self.assertEqual(
            metrics.missing_split_ratios,
            0,
        )

    def test_contraction_validation_passes(self):
        checks = validate_contraction(
            self.graph,
            self.full,
        )

        self.assertTrue(
            all(checks.values())
        )

    def test_audit_case_returns_valid_metrics(self):
        case = audit_case(
            number_of_nodes=12,
            seed=731,
            memory_budget=None,
        )

        self.assertTrue(
            math.isfinite(
                case.history_metrics.relative_l2_error
            )
        )

        self.assertGreater(
            case.memory.total_audit_state_bytes,
            0,
        )

    def test_campaign_summary_counts_cases(self):
        cases = run_campaign(
            node_counts=(8, 12),
            seeds=(11, 22),
            budgets=(0, None),
        )

        summary = summarize_cases(cases)

        self.assertEqual(
            summary.number_of_cases,
            8,
        )

    def test_budget_sensitivity_returns_all_budgets(self):
        budgets = (0, 2, 5, None)

        cases = budget_sensitivity(
            number_of_nodes=12,
            seed=731,
            budgets=budgets,
        )

        self.assertEqual(
            len(cases),
            len(budgets),
        )

    def test_reconstruction_errors_are_nonnegative(self):
        case = audit_case(
            number_of_nodes=12,
            seed=731,
            memory_budget=3,
        )

        self.assertGreaterEqual(
            case.coarse_metrics.relative_l2_error,
            0.0,
        )

        self.assertGreaterEqual(
            case.history_metrics.relative_l2_error,
            0.0,
        )

    def test_matrix_metric_rejects_wrong_dimensions(self):
        with self.assertRaises(ValueError):
            reconstruction_metrics(
                ((0.0, 1.0), (1.0, 0.0)),
                ((0.0,),),
            )


# ============================================================
# 10. EXÉCUTION
# ============================================================

if __name__ == "__main__":
    cases = run_campaign()

    display_report(cases)

    print()
    print("BUDGET SENSITIVITY")
    print("=" * 60)

    sensitivity = budget_sensitivity()

    for case in sensitivity:
        display_case(case)

    print(
        compare_budget_monotonicity(sensitivity)
    )

    print()
    unittest.main(verbosity=2)
