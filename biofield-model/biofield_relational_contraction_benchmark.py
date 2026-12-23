#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL
Relational Contraction Benchmark
=================================

Autonomous synthetic benchmark for testing whether a bounded, ordered
contraction history improves reconstruction of a weighted relational graph.

Scope
-----
- Synthetic undirected weighted graphs only.
- No biological data and no claim about consciousness or physical fields.
- The contraction history stores split ratios, not a copy of the initial
  adjacency matrix.
- A finite memory budget may omit split ratios; omitted ratios use 0.5.
- The coarse-only baseline distributes aggregate weights uniformly.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import unittest
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


Adjacency = Dict[int, Dict[int, float]]


@dataclass(frozen=True)
class MergeRecord:
    left: int
    right: int
    parent: int
    left_members: Tuple[int, ...]
    right_members: Tuple[int, ...]
    cross_weight: float
    internal_left_ratio: float
    split_ratios: Mapping[int, float]


@dataclass
class CoarseGraph:
    adjacency: Adjacency
    internal: Dict[int, float]
    members: Dict[int, Tuple[int, ...]]
    original_size: int


@dataclass
class ContractionResult:
    coarse: CoarseGraph
    history: List[MergeRecord]
    memory_budget: Optional[int]
    memory_used: int


@dataclass(frozen=True)
class ReconstructionResult:
    adjacency: Tuple[Tuple[float, ...], ...]
    valid: bool
    used_history: bool
    memory_used: int


def _validate_graph(adjacency: Adjacency) -> None:
    nodes = set(adjacency)
    for i, row in adjacency.items():
        for j, weight in row.items():
            if i == j or j not in nodes:
                raise ValueError("Invalid graph endpoint.")
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError("Weights must be finite and non-negative.")
            if not math.isclose(
                weight, adjacency[j].get(i, float("nan")),
                rel_tol=1e-10, abs_tol=1e-12
            ):
                raise ValueError("Graph must be undirected and symmetric.")


def generate_synthetic_graph(
    number_of_nodes: int = 12,
    seed: int = 20261223,
    edge_probability: float = 0.35,
) -> Adjacency:
    """Generate a reproducible weighted undirected graph."""
    if isinstance(number_of_nodes, bool) or number_of_nodes < 4:
        raise ValueError("number_of_nodes must be an integer >= 4.")
    if not 0.0 <= edge_probability <= 1.0:
        raise ValueError("edge_probability must be in [0, 1].")

    rng = random.Random(seed)
    graph: Adjacency = {i: {} for i in range(number_of_nodes)}

    # A ring prevents isolated vertices; additional edges add heterogeneity.
    for i in range(number_of_nodes):
        j = (i + 1) % number_of_nodes
        weight = 0.25 + rng.random()
        graph[i][j] = weight
        graph[j][i] = weight

    for i in range(number_of_nodes):
        for j in range(i + 2, number_of_nodes):
            if i == 0 and j == number_of_nodes - 1:
                continue
            if rng.random() < edge_probability:
                weight = 0.05 + 1.5 * rng.random()
                graph[i][j] = weight
                graph[j][i] = weight

    _validate_graph(graph)
    return graph


def _matrix_from_adjacency(
    adjacency: Adjacency, number_of_nodes: int
) -> Tuple[Tuple[float, ...], ...]:
    matrix = [[0.0] * number_of_nodes for _ in range(number_of_nodes)]
    for i, row in adjacency.items():
        if 0 <= i < number_of_nodes:
            for j, weight in row.items():
                if 0 <= j < number_of_nodes:
                    matrix[i][j] = weight
    return tuple(tuple(row) for row in matrix)


def _matrix_error(
    reference: Sequence[Sequence[float]],
    candidate: Sequence[Sequence[float]],
) -> float:
    numerator = 0.0
    denominator = 0.0
    for i in range(len(reference)):
        for j in range(len(reference)):
            difference = reference[i][j] - candidate[i][j]
            numerator += difference * difference
            denominator += reference[i][j] * reference[i][j]
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return math.sqrt(numerator / denominator)


def _merge_order(nodes: Sequence[int]) -> List[Tuple[int, int]]:
    """Balanced deterministic pairings, repeated until one cluster remains."""
    active = list(nodes)
    pairs: List[Tuple[int, int]] = []
    while len(active) > 1:
        next_level: List[int] = []
        index = 0
        while index + 1 < len(active):
            left, right = active[index], active[index + 1]
            pairs.append((left, right))
            next_level.append(max(nodes) + 1 + len(pairs))
            index += 2
        if index < len(active):
            next_level.append(active[index])
        active = next_level
    return pairs


def contract_graph(
    adjacency: Adjacency,
    memory_budget: Optional[int] = None,
) -> ContractionResult:
    """
    Contract a graph through a deterministic hierarchy.

    memory_budget counts stored external split-ratio entries. Merge metadata
    and the internal split ratio are mandatory structural bookkeeping.
    """
    _validate_graph(adjacency)
    if memory_budget is not None and (
        isinstance(memory_budget, bool)
        or not isinstance(memory_budget, int)
        or memory_budget < 0
    ):
        raise ValueError("memory_budget must be a non-negative integer or None.")

    original_nodes = sorted(adjacency)
    if original_nodes != list(range(len(original_nodes))):
        raise ValueError("Node identifiers must be consecutive integers from 0.")

    work: Adjacency = {i: dict(row) for i, row in adjacency.items()}
    internal: Dict[int, float] = {i: 0.0 for i in original_nodes}
    members: Dict[int, Tuple[int, ...]] = {i: (i,) for i in original_nodes}
    history: List[MergeRecord] = []
    next_id = len(original_nodes)
    memory_used = 0

    active = list(original_nodes)
    while len(active) > 1:
        next_level: List[int] = []
        index = 0
        while index + 1 < len(active):
            left, right = active[index], active[index + 1]
            parent = next_id
            next_id += 1

            cross_weight = work[left].get(right, 0.0)
            left_internal = internal[left]
            right_internal = internal[right]
            internal_sum = left_internal + right_internal
            internal_ratio = (
                left_internal / internal_sum if internal_sum > 0.0 else 0.5
            )

            neighbors = sorted(
                (set(work[left]) | set(work[right])) - {left, right}
            )
            candidates = []
            for neighbor in neighbors:
                left_weight = work[left].get(neighbor, 0.0)
                right_weight = work[right].get(neighbor, 0.0)
                total = left_weight + right_weight
                if total > 0.0:
                    candidates.append(
                        (neighbor, left_weight / total, total)
                    )

            remaining = (
                None if memory_budget is None
                else max(0, memory_budget - memory_used)
            )
            if remaining is None:
                selected = candidates
            else:
                selected = sorted(
                    candidates, key=lambda item: (-item[2], item[0])
                )[:remaining]

            ratios = {neighbor: ratio for neighbor, ratio, _ in selected}
            memory_used += len(ratios)

            history.append(
                MergeRecord(
                    left=left,
                    right=right,
                    parent=parent,
                    left_members=members[left],
                    right_members=members[right],
                    cross_weight=cross_weight,
                    internal_left_ratio=internal_ratio,
                    split_ratios=ratios,
                )
            )

            parent_row: Dict[int, float] = {}
            for neighbor in neighbors:
                total = (
                    work[left].get(neighbor, 0.0)
                    + work[right].get(neighbor, 0.0)
                )
                if total > 0.0:
                    parent_row[neighbor] = total
                    work[neighbor].pop(left, None)
                    work[neighbor].pop(right, None)
                    work[neighbor][parent] = total

            for neighbor in list(work[left]):
                work[neighbor].pop(left, None)
            for neighbor in list(work[right]):
                work[neighbor].pop(right, None)
            del work[left]
            del work[right]
            work[parent] = parent_row

            internal[parent] = internal_sum + cross_weight
            del internal[left]
            del internal[right]
            members[parent] = members[left] + members[right]
            del members[left]
            del members[right]

            next_level.append(parent)
            index += 2

        if index < len(active):
            next_level.append(active[index])
        active = next_level

    coarse = CoarseGraph(
        adjacency={node: dict(row) for node, row in work.items()},
        internal=dict(internal),
        members=dict(members),
        original_size=len(original_nodes),
    )
    return ContractionResult(coarse, history, memory_budget, memory_used)


def reconstruct_coarse_only(coarse: CoarseGraph) -> ReconstructionResult:
    """Baseline: distribute each aggregate weight uniformly over its members."""
    n = coarse.original_size
    matrix = [[0.0] * n for _ in range(n)]

    for node, total in coarse.internal.items():
        group = coarse.members[node]
        pairs = [
            (group[i], group[j])
            for i in range(len(group))
            for j in range(i + 1, len(group))
        ]
        if pairs:
            share = total / len(pairs)
            for i, j in pairs:
                matrix[i][j] += share
                matrix[j][i] += share

    visited = set()
    for left, row in coarse.adjacency.items():
        for right, weight in row.items():
            edge = tuple(sorted((left, right)))
            if edge in visited:
                continue
            visited.add(edge)
            left_members = coarse.members[left]
            right_members = coarse.members[right]
            denominator = len(left_members) * len(right_members)
            share = weight / denominator
            for i in left_members:
                for j in right_members:
                    matrix[i][j] += share
                    matrix[j][i] += share

    return ReconstructionResult(
        tuple(tuple(row) for row in matrix),
        valid=True,
        used_history=False,
        memory_used=0,
    )


def reconstruct_with_history(
    coarse: CoarseGraph,
    history: Sequence[MergeRecord],
) -> ReconstructionResult:
    """Reverse the merge sequence; missing split ratios default to 0.5."""
    work: Adjacency = {i: dict(row) for i, row in coarse.adjacency.items()}
    internal = dict(coarse.internal)
    members = dict(coarse.members)

    for record in reversed(history):
        parent = record.parent
        if parent not in work:
            raise ValueError(
                "History order is invalid: expected parent cluster is absent."
            )

        parent_neighbors = list(work[parent].items())
        left_row: Dict[int, float] = {}
        right_row: Dict[int, float] = {}

        for neighbor, total in parent_neighbors:
            ratio = record.split_ratios.get(neighbor, 0.5)
            if not 0.0 <= ratio <= 1.0:
                raise ValueError("Stored split ratio is outside [0, 1].")
            left_weight = total * ratio
            right_weight = total - left_weight
            if left_weight > 0.0:
                left_row[neighbor] = left_weight
                work[neighbor][record.left] = left_weight
            if right_weight > 0.0:
                right_row[neighbor] = right_weight
                work[neighbor][record.right] = right_weight
            work[neighbor].pop(parent, None)

        parent_internal = internal[parent]
        child_internal_total = parent_internal - record.cross_weight
        if child_internal_total < -1e-10:
            raise ValueError("Invalid history: negative recovered internal weight.")
        child_internal_total = max(0.0, child_internal_total)
        left_internal = child_internal_total * record.internal_left_ratio
        right_internal = child_internal_total - left_internal

        del work[parent]
        del internal[parent]
        del members[parent]

        work[record.left] = left_row
        work[record.right] = right_row
        if record.cross_weight > 0.0:
            work[record.left][record.right] = record.cross_weight
            work[record.right][record.left] = record.cross_weight

        internal[record.left] = left_internal
        internal[record.right] = right_internal
        members[record.left] = record.left_members
        members[record.right] = record.right_members

    expected = set(range(coarse.original_size))
    if set(work) != expected:
        raise ValueError("History did not restore the original node set.")

    return ReconstructionResult(
        _matrix_from_adjacency(work, coarse.original_size),
        valid=True,
        used_history=True,
        memory_used=sum(len(record.split_ratios) for record in history),
    )


def evaluate_benchmark(
    number_of_nodes: int = 12,
    seed: int = 20261223,
    memory_budget: Optional[int] = None,
) -> Dict[str, object]:
    """Run coarse-only and ordered-history reconstruction."""
    original = generate_synthetic_graph(number_of_nodes, seed)
    contraction = contract_graph(original, memory_budget)
    reference = _matrix_from_adjacency(original, number_of_nodes)

    baseline = reconstruct_coarse_only(contraction.coarse)
    ordered = reconstruct_with_history(
        contraction.coarse, contraction.history
    )

    return {
        "nodes_initial": number_of_nodes,
        "nodes_coarse": len(contraction.coarse.members),
        "contraction_ratio": (
            len(contraction.coarse.members) / number_of_nodes
        ),
        "memory_budget": memory_budget,
        "memory_used": contraction.memory_used,
        "coarse_only_error": _matrix_error(reference, baseline.adjacency),
        "ordered_history_error": _matrix_error(reference, ordered.adjacency),
        "ordered_history_valid": ordered.valid,
    }


def _display_report(report: Mapping[str, object]) -> None:
    print("BIOFIELD — RELATIONAL CONTRACTION BENCHMARK")
    print("=" * 48)
    for key, value in report.items():
        print(f"{key:24s}: {value}")


class TestRelationalContractionBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = generate_synthetic_graph(12, seed=12345)
        self.full = contract_graph(self.graph, memory_budget=None)

    def test_graph_generation_is_reproducible(self) -> None:
        self.assertEqual(
            generate_synthetic_graph(10, 7),
            generate_synthetic_graph(10, 7),
        )

    def test_contraction_reduces_node_count(self) -> None:
        self.assertLess(
            len(self.full.coarse.members), len(self.graph)
        )

    def test_aggregate_weight_is_conserved(self) -> None:
        original_total = sum(
            weight for row in self.graph.values() for weight in row.values()
        ) / 2.0
        coarse_total = (
            sum(self.full.coarse.internal.values())
            + sum(
                weight
                for row in self.full.coarse.adjacency.values()
                for weight in row.values()
            ) / 2.0
        )
        self.assertAlmostEqual(original_total, coarse_total, places=10)

    def test_full_ordered_history_reconstructs_exactly(self) -> None:
        result = reconstruct_with_history(
            self.full.coarse, self.full.history
        )
        reference = _matrix_from_adjacency(self.graph, len(self.graph))
        self.assertLess(_matrix_error(reference, result.adjacency), 1e-10)

    def test_coarse_only_reconstruction_is_valid(self) -> None:
        result = reconstruct_coarse_only(self.full.coarse)
        self.assertTrue(result.valid)
        self.assertFalse(result.used_history)
        self.assertTrue(math.isfinite(
            _matrix_error(
                _matrix_from_adjacency(self.graph, len(self.graph)),
                result.adjacency,
            )
        ))

    def test_zero_ratio_budget_is_reported(self) -> None:
        limited = contract_graph(self.graph, memory_budget=0)
        self.assertEqual(limited.memory_used, 0)
        self.assertEqual(limited.memory_budget, 0)

    def test_limited_memory_does_not_exceed_budget(self) -> None:
        limited = contract_graph(self.graph, memory_budget=5)
        self.assertLessEqual(limited.memory_used, 5)

    def test_shuffled_history_is_rejected(self) -> None:
        shuffled = list(self.full.history)
        if len(shuffled) > 1:
            shuffled = shuffled[1:] + shuffled[:1]
        with self.assertRaises(ValueError):
            reconstruct_with_history(self.full.coarse, shuffled)

    def test_invalid_memory_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            contract_graph(self.graph, memory_budget=-1)

    def test_invalid_graph_weight_is_rejected(self) -> None:
        invalid = {0: {1: -1.0}, 1: {0: -1.0}}
        with self.assertRaises(ValueError):
            contract_graph(invalid)


if __name__ == "__main__":
    _display_report(evaluate_benchmark())
    print()
    unittest.main(verbosity=2)
