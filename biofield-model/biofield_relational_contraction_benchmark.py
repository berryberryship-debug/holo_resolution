
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — Relational Contraction Benchmark
Axiomes Base Labs — Xioranne Lessard

Moteur de contraction relationnelle.

Fonctions principales
---------------------
- génération de graphes synthétiques pondérés ;
- contraction de supernoeuds ;
- conservation des poids relationnels ;
- historique de fusion avec métadonnées obligatoires ;
- stockage budgété des ratios de séparation ;
- reconstruction inverse avec historique ;
- reconstruction déterministe coarse-only.

Convention
----------
Pour une fusion L, R -> P :

    internal[P] = internal[L] + internal[R] + cross_weight

Pour un voisin commun ou exclusif X :

    w(P, X) = w(L, X) + w(R, X)

Le ratio stocké est :

    r_X = w(L, X) / w(P, X)

La reconstruction inverse utilise :

    w(L, X) = r_X * w(P, X)
    w(R, X) = (1-r_X) * w(P, X)

Le budget limite le nombre total de ratios stockés.
Les métadonnées structurelles des fusions restent obligatoires.

Les reconstructions utilisant des ratios manquants sont
déclarées approximatives par leur indicateur valid=False.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, Mapping, Optional, Tuple, List, Sequence


# ============================================================
# TYPES
# ============================================================

Adjacency = Dict[int, Dict[int, float]]


@dataclass(frozen=True)
class CoarseGraph:
    adjacency: Adjacency
    internal: Dict[int, float]
    members: Dict[int, Tuple[int, ...]]
    original_size: int


@dataclass(frozen=True)
class MergeRecord:
    left: int
    right: int
    parent: int
    left_members: Tuple[int, ...]
    right_members: Tuple[int, ...]
    cross_weight: float
    internal_left_ratio: float
    split_ratios: Mapping[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ContractionResult:
    coarse: CoarseGraph
    history: Tuple[MergeRecord, ...]
    memory_budget: Optional[int]


@dataclass(frozen=True)
class ReconstructionResult:
    valid: bool
    adjacency: Tuple[Tuple[float, ...], ...]
    nodes: Tuple[int, ...]


# ============================================================
# VALIDATION
# ============================================================

def _validate_budget(memory_budget: Optional[int]) -> None:
    if memory_budget is None:
        return

    if isinstance(memory_budget, bool) or not isinstance(
        memory_budget, int
    ):
        raise TypeError("memory_budget doit être un entier ou None.")

    if memory_budget < 0:
        raise ValueError("memory_budget doit être positif ou nul.")


def _normalize_graph(
    adjacency: Mapping[int, Mapping[int, float]],
) -> Adjacency:
    if not isinstance(adjacency, Mapping):
        raise TypeError("Le graphe doit être un Mapping.")

    nodes = set(adjacency)

    if any(
        isinstance(node, bool) or not isinstance(node, int)
        for node in nodes
    ):
        raise TypeError("Les identifiants des noeuds doivent être entiers.")

    normalized: Adjacency = {
        node: {} for node in nodes
    }

    for source, neighbors in adjacency.items():
        if not isinstance(neighbors, Mapping):
            raise TypeError("Chaque liste de voisins doit être un Mapping.")

        for target, raw_weight in neighbors.items():
            if target not in nodes:
                raise ValueError("Un voisin référencé est absent du graphe.")

            if source == target:
                raise ValueError("Les boucles sont interdites.")

            weight = float(raw_weight)

            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    "Les poids doivent être finis et non négatifs."
                )

            if weight == 0.0:
                continue

            normalized[source][target] = weight

    for source in nodes:
        for target, weight in normalized[source].items():
            reverse = normalized[target].get(source)

            if reverse is None:
                raise ValueError("Le graphe doit être symétrique.")

            if not math.isclose(
                weight,
                reverse,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise ValueError("Les poids du graphe ne sont pas symétriques.")

    return normalized


def _validate_internal(
    internal: Mapping[int, float],
    members: Mapping[int, Tuple[int, ...]],
) -> Dict[int, float]:
    result: Dict[int, float] = {}

    for node in members:
        value = float(internal.get(node, 0.0))

        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Poids interne invalide.")

        result[node] = value

    return result


# ============================================================
# SYNTHETIC GRAPH GENERATION
# ============================================================

def generate_synthetic_graph(
    number_of_nodes: int,
    seed: int,
) -> Adjacency:
    """
    Génère un graphe pondéré, symétrique et connecté.

    Une structure cyclique assure la connexité.
    Des arêtes supplémentaires sont ajoutées de manière
    déterministe à partir de la graine.
    """

    if isinstance(number_of_nodes, bool) or not isinstance(
        number_of_nodes, int
    ):
        raise TypeError("number_of_nodes doit être un entier.")

    if number_of_nodes < 1:
        raise ValueError("number_of_nodes doit être >= 1.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed doit être un entier.")

    rng = random.Random(seed)

    adjacency: Adjacency = {
        node: {} for node in range(number_of_nodes)
    }

    if number_of_nodes == 1:
        return adjacency

    def add_edge(left: int, right: int, weight: float) -> None:
        if left == right:
            return

        adjacency[left][right] = weight
        adjacency[right][left] = weight

    # Structure cyclique ou chaîne pour deux noeuds.
    if number_of_nodes == 2:
        add_edge(0, 1, rng.uniform(0.5, 2.0))
    else:
        for node in range(number_of_nodes):
            neighbor = (node + 1) % number_of_nodes
            add_edge(
                node,
                neighbor,
                rng.uniform(0.5, 2.0),
            )

    # Arêtes supplémentaires.
    for left in range(number_of_nodes):
        for right in range(left + 1, number_of_nodes):
            if right in adjacency[left]:
                continue

            if rng.random() < 0.28:
                add_edge(
                    left,
                    right,
                    rng.uniform(0.1, 1.5),
                )

    return adjacency


# ============================================================
# GRAPH HELPERS
# ============================================================

def _graph_weight(adjacency: Mapping[int, Mapping[int, float]]) -> float:
    return math.fsum(
        float(weight)
        for source, neighbors in adjacency.items()
        for target, weight in neighbors.items()
        if source < target
    )


def _copy_adjacency(
    adjacency: Mapping[int, Mapping[int, float]],
) -> Adjacency:
    return {
        node: {
            neighbor: float(weight)
            for neighbor, weight in neighbors.items()
        }
        for node, neighbors in adjacency.items()
    }


def _set_edge(
    adjacency: Adjacency,
    left: int,
    right: int,
    weight: float,
) -> None:
    if left == right:
        raise ValueError("Une arête ne peut relier un noeud à lui-même.")

    if weight <= 0.0:
        adjacency.get(left, {}).pop(right, None)
        adjacency.get(right, {}).pop(left, None)
        return

    adjacency.setdefault(left, {})[right] = float(weight)
    adjacency.setdefault(right, {})[left] = float(weight)


def _remove_node(adjacency: Adjacency, node: int) -> None:
    for neighbor in tuple(adjacency.get(node, {})):
        adjacency.get(neighbor, {}).pop(node, None)

    adjacency.pop(node, None)


# ============================================================
# CONTRACTION
# ============================================================

def _select_merge_pair(
    adjacency: Mapping[int, Mapping[int, float]],
) -> Tuple[int, int]:
    """
    Sélection déterministe.

    Priorité à l'arête de poids maximal.
    En l'absence d'arête, fusion des deux identifiants
    disponibles les plus petits.
    """

    candidates = []

    for left, neighbors in adjacency.items():
        for right, weight in neighbors.items():
            if left < right:
                candidates.append(
                    (float(weight), left, right)
                )

    if candidates:
        _, left, right = max(
            candidates,
            key=lambda item: (item[0], -item[1], -item[2]),
        )
        return left, right

    nodes = sorted(adjacency)

    if len(nodes) < 2:
        raise ValueError("Aucune paire disponible pour la fusion.")

    return nodes[0], nodes[1]


def _build_merge_record(
    left: int,
    right: int,
    parent: int,
    left_members: Tuple[int, ...],
    right_members: Tuple[int, ...],
    cross_weight: float,
    internal_left: float,
    internal_right: float,
    parent_neighbors: Mapping[int, float],
    left_weights: Mapping[int, float],
) -> Tuple[MergeRecord, Dict[int, float]]:
    """
    Construit les ratios exacts nécessaires à l'inversion.
    Les ratios sont calculés pour tous les voisins ayant
    un poids combiné strictement positif.
    """

    total_internal = internal_left + internal_right

    if total_internal > 0.0:
        internal_ratio = internal_left / total_internal
    else:
        internal_ratio = 0.5

    ratios: Dict[int, float] = {}

    for neighbor, combined in parent_neighbors.items():
        if combined <= 0.0:
            continue

        left_weight = float(left_weights.get(neighbor, 0.0))
        ratios[neighbor] = left_weight / float(combined)

    record = MergeRecord(
        left=left,
        right=right,
        parent=parent,
        left_members=left_members,
        right_members=right_members,
        cross_weight=float(cross_weight),
        internal_left_ratio=float(internal_ratio),
        split_ratios=dict(ratios),
    )

    return record, ratios


def contract_graph(
    original: Mapping[int, Mapping[int, float]],
    memory_budget: Optional[int] = None,
) -> ContractionResult:
    """
    Contracte le graphe jusqu'à un seul supernoeud.

    Le budget s'applique globalement aux ratios de séparation.
    Les enregistrements obligatoires sont toujours conservés.
    """

    _validate_budget(memory_budget)

    adjacency = _normalize_graph(original)
    original_nodes = tuple(sorted(adjacency))
    original_size = len(original_nodes)

    if original_size == 0:
        raise ValueError("Le graphe ne peut pas être vide.")

    initial_weight = _graph_weight(adjacency)

    internal: Dict[int, float] = {
        node: 0.0 for node in adjacency
    }

    members: Dict[int, Tuple[int, ...]] = {
        node: (node,) for node in adjacency
    }

    next_parent = max(adjacency) + 1
    full_history: List[MergeRecord] = []

    while len(adjacency) > 1:
        left, right = _select_merge_pair(adjacency)
        parent = next_parent
        next_parent += 1

        left_neighbors = dict(adjacency[left])
        right_neighbors = dict(adjacency[right])

        cross_weight = float(
            left_neighbors.get(right, 0.0)
        )

        neighbors = (
            set(left_neighbors)
            | set(right_neighbors)
        )

        neighbors.discard(left)
        neighbors.discard(right)

        parent_row: Dict[int, float] = {}
        left_weights: Dict[int, float] = {}

        for neighbor in sorted(neighbors):
            left_weight = float(
                left_neighbors.get(neighbor, 0.0)
            )
            right_weight = float(
                right_neighbors.get(neighbor, 0.0)
            )

            combined = left_weight + right_weight

            if combined <= 0.0:
                continue

            parent_row[neighbor] = combined
            left_weights[neighbor] = left_weight

        left_members = members[left]
        right_members = members[right]

        record, _ = _build_merge_record(
            left=left,
            right=right,
            parent=parent,
            left_members=left_members,
            right_members=right_members,
            cross_weight=cross_weight,
            internal_left=internal[left],
            internal_right=internal[right],
            parent_neighbors=parent_row,
            left_weights=left_weights,
        )

        new_internal = (
            internal[left]
            + internal[right]
            + cross_weight
        )

        # Retrait des deux noeuds fusionnés.
        _remove_node(adjacency, left)
        _remove_node(adjacency, right)

        internal.pop(left)
        internal.pop(right)
        members.pop(left)
        members.pop(right)

        # Création du nouveau supernoeud.
        adjacency[parent] = {}

        for neighbor, weight in parent_row.items():
            _set_edge(adjacency, parent, neighbor, weight)

        internal[parent] = new_internal
        members[parent] = tuple(
            sorted(left_members + right_members)
        )

        full_history.append(record)

    # Allocation globale du budget.
    remaining = memory_budget
    stored_history: List[MergeRecord] = []

    for record in full_history:
        ratios = dict(record.split_ratios)

        if remaining is None:
            selected = ratios
        elif remaining <= 0:
            selected = {}
        else:
            selected_keys = sorted(ratios)[:remaining]
            selected = {
                key: ratios[key]
                for key in selected_keys
            }
            remaining -= len(selected)

        stored_history.append(
            MergeRecord(
                left=record.left,
                right=record.right,
                parent=record.parent,
                left_members=record.left_members,
                right_members=record.right_members,
                cross_weight=record.cross_weight,
                internal_left_ratio=record.internal_left_ratio,
                split_ratios=selected,
            )
        )

    coarse = CoarseGraph(
        adjacency=_copy_adjacency(adjacency),
        internal=dict(internal),
        members=dict(members),
        original_size=original_size,
    )

    result = ContractionResult(
        coarse=coarse,
        history=tuple(stored_history),
        memory_budget=memory_budget,
    )

    final_weight = (
        _graph_weight(coarse.adjacency)
        + math.fsum(coarse.internal.values())
    )

    if not math.isclose(
        initial_weight,
        final_weight,
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):
        raise ArithmeticError(
            "La contraction ne conserve pas le poids relationnel."
        )

    return result


# ============================================================
# COARSE GRAPH VALIDATION
# ============================================================

def _validate_coarse(coarse: CoarseGraph) -> None:
    if not isinstance(coarse, CoarseGraph):
        raise TypeError("coarse doit être un CoarseGraph.")

    adjacency = _normalize_graph(coarse.adjacency)

    if set(adjacency) != set(coarse.members):
        raise ValueError(
            "Les noeuds coarse et les partitions sont incompatibles."
        )

    if coarse.original_size < 1:
        raise ValueError("original_size invalide.")

    flattened = [
        node
        for group in coarse.members.values()
        for node in group
    ]

    if len(flattened) != coarse.original_size:
        raise ValueError("La partition ne couvre pas correctement les noeuds.")

    if len(set(flattened)) != len(flattened):
        raise ValueError("La partition contient des doublons.")

    if any(not group for group in coarse.members.values()):
        raise ValueError("Une partition ne peut pas être vide.")

    _validate_internal(coarse.internal, coarse.members)


# ============================================================
# RECONSTRUCTION WITH HISTORY
# ============================================================

def reconstruct_with_history(
    coarse: CoarseGraph,
    history: Sequence[MergeRecord],
) -> ReconstructionResult:
    """
    Inverse les fusions dans l'ordre chronologique inverse.

    Sans ratio manquant, la reconstruction est exacte.
    En présence d'un ratio manquant, une répartition 50/50
    est utilisée et valid=False est retourné.
    """

    _validate_coarse(coarse)

    adjacency = _copy_adjacency(coarse.adjacency)
    internal = _validate_internal(
        coarse.internal,
        coarse.members,
    )
    members = dict(coarse.members)

    complete = True

    for record in reversed(tuple(history)):
        left = record.left
        right = record.right
        parent = record.parent

        if parent not in adjacency:
            raise ValueError(
                "L'historique ne correspond pas au graphe coarse."
            )

        if left in adjacency or right in adjacency:
            raise ValueError(
                "Identifiant enfant déjà présent pendant l'inversion."
            )

        if tuple(record.left_members + record.right_members) != tuple(
            members[parent]
        ):
            if set(record.left_members + record.right_members) != set(
                members[parent]
            ):
                raise ValueError("Métadonnées de partition incohérentes.")

        parent_neighbors = dict(adjacency[parent])
        parent_internal = float(internal[parent])

        cross_weight = float(record.cross_weight)

        if not math.isfinite(cross_weight) or cross_weight < 0.0:
            raise ValueError("cross_weight invalide.")

        internal_ratio = float(record.internal_left_ratio)

        if (
            not math.isfinite(internal_ratio)
            or not 0.0 <= internal_ratio <= 1.0
        ):
            raise ValueError("internal_left_ratio invalide.")

        child_internal_total = parent_internal - cross_weight

        tolerance = 1e-10 * max(1.0, abs(parent_internal))

        if child_internal_total < -tolerance:
            raise ValueError(
                "Le poids interne est incompatible avec cross_weight."
            )

        child_internal_total = max(0.0, child_internal_total)

        internal_left = child_internal_total * internal_ratio
        internal_right = child_internal_total - internal_left

        _remove_node(adjacency, parent)
        internal.pop(parent)
        members.pop(parent)

        adjacency[left] = {}
        adjacency[right] = {}

        internal[left] = internal_left
        internal[right] = internal_right

        members[left] = tuple(record.left_members)
        members[right] = tuple(record.right_members)

        _set_edge(
            adjacency,
            left,
            right,
            cross_weight,
        )

        for neighbor, combined in parent_neighbors.items():
            if neighbor not in adjacency:
                raise ValueError(
                    "Voisin absent pendant la reconstruction."
                )

            ratio = record.split_ratios.get(neighbor)

            if ratio is None:
                ratio = 0.5
                complete = False
            else:
                ratio = float(ratio)

                if (
                    not math.isfinite(ratio)
                    or not 0.0 <= ratio <= 1.0
                ):
                    raise ValueError("Ratio de séparation invalide.")

            left_weight = combined * ratio
            right_weight = combined - left_weight

            if left_weight > 0.0:
                _set_edge(
                    adjacency,
                    left,
                    neighbor,
                    left_weight,
                )

            if right_weight > 0.0:
                _set_edge(
                    adjacency,
                    right,
                    neighbor,
                    right_weight,
                )

    expected_nodes = sorted(
        node
        for group in members.values()
        for node in group
    )

    if len(expected_nodes) != coarse.original_size:
        raise ValueError(
            "La reconstruction ne retrouve pas le nombre initial de noeuds."
        )

    if len(adjacency) != coarse.original_size:
        raise ValueError(
            "Nombre de noeuds reconstruits incorrect."
        )

    matrix = _adjacency_to_matrix(adjacency, expected_nodes)

    return ReconstructionResult(
        valid=complete,
        adjacency=matrix,
        nodes=tuple(expected_nodes),
    )


# ============================================================
# COARSE-ONLY RECONSTRUCTION
# ============================================================

def reconstruct_coarse_only(
    coarse: CoarseGraph,
) -> ReconstructionResult:
    """
    Produit une reconstruction déterministe sans historique.

    Les poids externes sont répartis uniformément entre les
    paires de membres des deux supernoeuds.

    Les poids internes sont répartis uniformément entre les
    paires de membres appartenant au même supernoeud.

    Cette reconstruction est une représentation distribuée,
    pas une récupération des arêtes originales.
    """

    _validate_coarse(coarse)

    nodes = tuple(sorted(
        node
        for group in coarse.members.values()
        for node in group
    ))

    index = {
        node: position
        for position, node in enumerate(nodes)
    }

    size = len(nodes)

    matrix = [
        [0.0 for _ in range(size)]
        for _ in range(size)
    ]

    # Distribution des poids externes.
    for left, neighbors in coarse.adjacency.items():
        left_members = coarse.members[left]

        for right, weight in neighbors.items():
            if left >= right:
                continue

            right_members = coarse.members[right]

            denominator = (
                len(left_members) * len(right_members)
            )

            if denominator <= 0:
                continue

            distributed = float(weight) / denominator

            for source in left_members:
                for target in right_members:
                    i = index[source]
                    j = index[target]

                    matrix[i][j] += distributed
                    matrix[j][i] += distributed

    # Distribution des poids internes.
    for supernode, weight in coarse.internal.items():
        group = coarse.members[supernode]
        pair_count = len(group) * (len(group) - 1) // 2

        if weight <= 0.0:
            continue

        if pair_count == 0:
            # Aucun lien interne représentable pour un singleton.
            continue

        distributed = float(weight) / pair_count

        for position, source in enumerate(group):
            for target in group[position + 1:]:
                i = index[source]
                j = index[target]

                matrix[i][j] += distributed
                matrix[j][i] += distributed

    result = tuple(
        tuple(float(value) for value in row)
        for row in matrix
    )

    finite = all(
        math.isfinite(value)
        for row in result
        for value in row
    )

    return ReconstructionResult(
        valid=finite,
        adjacency=result,
        nodes=nodes,
    )


# ============================================================
# MATRIX CONVERSION
# ============================================================

def _adjacency_to_matrix(
    adjacency: Mapping[int, Mapping[int, float]],
    nodes: Sequence[int],
) -> Tuple[Tuple[float, ...], ...]:
    ordered = tuple(nodes)

    matrix = []

    for source in ordered:
        row = []

        for target in ordered:
            row.append(
                float(adjacency.get(source, {}).get(target, 0.0))
            )

        matrix.append(tuple(row))

    return tuple(matrix)


# ============================================================
# ADDITIONAL PUBLIC METRICS
# ============================================================

def contraction_weight(coarse: CoarseGraph) -> float:
    """Poids total externe et interne du graphe contracté."""

    return (
        _graph_weight(coarse.adjacency)
        + math.fsum(coarse.internal.values())
    )


def contraction_ratio(
    original_nodes: int,
    coarse_nodes: int,
) -> float:
    """Fraction de réduction du nombre de noeuds."""

    if original_nodes < 1:
        raise ValueError("original_nodes doit être >= 1.")

    if not 0 <= coarse_nodes <= original_nodes:
        raise ValueError("coarse_nodes invalide.")

    return 1.0 - coarse_nodes / original_nodes


# ============================================================
# SELF-TESTS
# ============================================================

if __name__ == "__main__":
    import unittest

    class TestRelationalContractionBenchmark(unittest.TestCase):

        def test_synthetic_graph_is_connected(self):
            graph = generate_synthetic_graph(12, 41)

            visited = set()
            stack = [0]

            while stack:
                node = stack.pop()

                if node in visited:
                    continue

                visited.add(node)
                stack.extend(
                    neighbor
                    for neighbor in graph[node]
                    if neighbor not in visited
                )

            self.assertEqual(len(visited), 12)

        def test_single_node(self):
            graph = generate_synthetic_graph(1, 1)
            result = contract_graph(graph)

            self.assertEqual(len(result.coarse.members), 1)
            self.assertEqual(len(result.history), 0)

        def test_two_nodes(self):
            graph = generate_synthetic_graph(2, 2)
            result = contract_graph(graph)

            self.assertEqual(len(result.coarse.members), 1)
            self.assertEqual(len(result.history), 1)

        def test_weight_conservation(self):
            graph = generate_synthetic_graph(16, 12)
            result = contract_graph(graph)

            self.assertAlmostEqual(
                _graph_weight(graph),
                contraction_weight(result.coarse),
                places=9,
            )

        def test_full_history_reconstruction(self):
            graph = generate_synthetic_graph(12, 17)
            result = contract_graph(graph)

            reconstructed = reconstruct_with_history(
                result.coarse,
                result.history,
            )

            reference = _adjacency_to_matrix(
                graph,
                sorted(graph),
            )

            self.assertTrue(reconstructed.valid)
            self.assertEqual(reconstructed.adjacency, reference)

        def test_zero_budget(self):
            graph = generate_synthetic_graph(10, 23)
            result = contract_graph(graph, memory_budget=0)

            self.assertEqual(
                sum(len(r.split_ratios) for r in result.history),
                0,
            )

        def test_budget_limit(self):
            graph = generate_synthetic_graph(14, 31)
            result = contract_graph(graph, memory_budget=8)

            stored = sum(
                len(record.split_ratios)
                for record in result.history
            )

            self.assertLessEqual(stored, 8)

        def test_missing_ratios_are_reported(self):
            graph = generate_synthetic_graph(10, 37)
            result = contract_graph(graph, memory_budget=0)

            reconstructed = reconstruct_with_history(
                result.coarse,
                result.history,
            )

            self.assertFalse(reconstructed.valid)

        def test_coarse_reconstruction_is_finite(self):
            graph = generate_synthetic_graph(10, 43)
            result = contract_graph(graph)

            reconstructed = reconstruct_coarse_only(
                result.coarse
            )

            self.assertTrue(reconstructed.valid)

            self.assertTrue(
                all(
                    math.isfinite(value)
                    for row in reconstructed.adjacency
                    for value in row
                )
            )

        def test_partition_is_complete(self):
            graph = generate_synthetic_graph(15, 47)
            result = contract_graph(graph)

            flattened = [
                node
                for group in result.coarse.members.values()
                for node in group
            ]

            self.assertEqual(set(flattened), set(graph))
            self.assertEqual(len(flattened), len(graph))

        def test_merge_count(self):
            graph = generate_synthetic_graph(11, 53)
            result = contract_graph(graph)

            self.assertEqual(
                len(result.history),
                len(graph) - len(result.coarse.members),
            )

        def test_invalid_budget(self):
            graph = generate_synthetic_graph(5, 59)

            with self.assertRaises(ValueError):
                contract_graph(graph, memory_budget=-1)

        def test_asymmetric_graph_rejected(self):
            graph = {
                0: {1: 1.0},
                1: {},
            }

            with self.assertRaises(ValueError):
                contract_graph(graph)

        def test_deterministic_generation(self):
            first = generate_synthetic_graph(10, 61)
            second = generate_synthetic_graph(10, 61)

            self.assertEqual(first, second)

        def test_deterministic_contraction(self):
            graph = generate_synthetic_graph(10, 67)

            first = contract_graph(graph)
            second = contract_graph(graph)

            self.assertEqual(first, second)

    unittest.main()
