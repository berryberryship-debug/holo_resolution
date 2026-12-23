
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — INTEGRATED RELATIONAL ENGINE
==============================================

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Fichier :
biofield_integrated_relational_engine.py

Noyau intégré :
1. États possibles, accessibles, intégrés et latents.
2. Mémoire historique et dépendance au chemin.
3. Réactivation et kickback probabiliste exploratoire.
4. Comptabilité ouverte : organisme, interface, environnement.
5. Conservation et transferts entre compartiments.
6. Contraction relationnelle de graphes pondérés.
7. Reconstruction avec historique de contraction.
8. Information mutuelle discrète.
9. Géométrie relationnelle SPD et volume riemannien.
10. Audits numériques et tests autonomes.

Dépendances : bibliothèque standard Python uniquement.

LIMITES
-------
Ce moteur est une architecture mathématique et computationnelle.
Il ne constitue pas une mesure validée de la conscience, de la
présence phénoménologique ou d'un champ extracérébral.

Les données phénoménologiques doivent être recueillies séparément.
Les paramètres exploratoires doivent être estimés expérimentalement.
"""

from __future__ import annotations

import argparse
import math
import unittest

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


EPS = 1e-12
COMPARTMENTS = ("organism", "interface", "environment")


# ============================================================
# 1. VALIDATION NUMÉRIQUE
# ============================================================

def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _unit_interval(value: float, name: str) -> float:
    value = _finite(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def _nonnegative(value: float, name: str) -> float:
    value = _finite(value, name)
    if value < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return value


# ============================================================
# 2. CONFIGURATION RELATIONNELLE
# ============================================================

@dataclass
class RelationalState:
    """
    Scores opérationnels distincts.

    possible:
        admissibilité structurelle.

    accessible:
        disponibilité probabiliste ou opérationnelle.

    integrated:
        degré d'intégration relationnelle.

    latent:
        persistance sans mobilisation actuelle.

    Ces dimensions ne sont pas nécessairement exclusives.
    """

    possible: float = 1.0
    accessible: float = 0.0
    integrated: float = 0.0
    latent: float = 0.0

    def __post_init__(self):
        self.validate()

    def validate(self):
        for name in (
            "possible",
            "accessible",
            "integrated",
            "latent",
        ):
            setattr(
                self,
                name,
                _unit_interval(getattr(self, name), name),
            )

    def integrate_step(
        self,
        dt: float,
        alpha: float,
        beta: float,
    ) -> None:
        """
        di/dt = alpha*a*(1-i) - beta*(1-a)*i

        Intégration explicite avec projection sur [0, 1].
        """

        dt = _nonnegative(dt, "dt")
        alpha = _nonnegative(alpha, "alpha")
        beta = _nonnegative(beta, "beta")

        derivative = (
            alpha * self.accessible * (1.0 - self.integrated)
            - beta * (1.0 - self.accessible) * self.integrated
        )

        self.integrated = min(
            1.0,
            max(0.0, self.integrated + dt * derivative),
        )

    def reactivate(
        self,
        activation: float,
        integration_gain: float = 0.0,
    ) -> None:
        """
        Mobilise une trace latente vers l'accessibilité.

        L'intégration demeure une opération distincte.
        """

        activation = _unit_interval(activation, "activation")
        integration_gain = _unit_interval(
            integration_gain,
            "integration_gain",
        )

        released = self.latent * activation

        self.latent -= released
        self.accessible = min(1.0, self.accessible + released)

        integrated_amount = self.accessible * integration_gain

        self.accessible -= integrated_amount
        self.integrated = min(
            1.0,
            self.integrated + integrated_amount,
        )


# ============================================================
# 3. HISTORIQUE ET DÉPENDANCE AU CHEMIN
# ============================================================

@dataclass(frozen=True)
class HistoryEvent:
    time: float
    input_vector: Tuple[float, ...]
    label: str = ""

    def __post_init__(self):
        _finite(self.time, "time")

        if not self.input_vector:
            raise ValueError("input_vector cannot be empty")

        for value in self.input_vector:
            _finite(value, "input_vector element")


@dataclass
class PathHistory:
    events: List[HistoryEvent] = field(default_factory=list)

    def append(
        self,
        time: float,
        input_vector: Sequence[float],
        label: str = "",
    ) -> None:
        event = HistoryEvent(
            time=float(time),
            input_vector=tuple(float(x) for x in input_vector),
            label=label,
        )

        if self.events and event.time < self.events[-1].time:
            raise ValueError("History time must be nondecreasing")

        self.events.append(event)

    @property
    def dimension(self) -> int:
        if not self.events:
            return 0

        return len(self.events[-1].input_vector)

    def cumulative_signature(self) -> Tuple[float, ...]:
        """
        Signature cumulative pondérée par l'ordre historique.

        Ce résumé n'est pas une représentation exhaustive
        de l'histoire.
        """

        if not self.events:
            return ()

        dimension = self.dimension
        result = [0.0] * dimension

        for index, event in enumerate(self.events, start=1):
            if len(event.input_vector) != dimension:
                raise ValueError("Inconsistent history dimensions")

            for j, value in enumerate(event.input_vector):
                result[j] += index * value

        return tuple(result)

    def compare(self, other: "PathHistory") -> float:
        """
        Distance euclidienne entre signatures historiques.
        """

        a = self.cumulative_signature()
        b = other.cumulative_signature()

        if len(a) != len(b):
            raise ValueError("History dimensions differ")

        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ============================================================
# 4. MÉMOIRE LATENTE ET KICKBACK EXPLORATOIRE
# ============================================================

@dataclass
class MemoryTrace:
    trace_id: str
    vector: Tuple[float, ...]
    persistence: float = 1.0
    availability: float = 0.0
    integrated: float = 0.0
    gain: float = 1.0

    def __post_init__(self):
        if not self.trace_id:
            raise ValueError("trace_id cannot be empty")

        if not self.vector:
            raise ValueError("vector cannot be empty")

        self.vector = tuple(
            _finite(x, "trace vector") for x in self.vector
        )

        self.persistence = _unit_interval(
            self.persistence, "persistence"
        )
        self.availability = _unit_interval(
            self.availability, "availability"
        )
        self.integrated = _unit_interval(
            self.integrated, "integrated"
        )
        self.gain = _nonnegative(self.gain, "gain")


def kickback_probability(
    trace: MemoryTrace,
    stimulus: Sequence[float],
    coupling_scale: float = 1.0,
) -> float:
    """
    Opérateur probabiliste exploratoire.

    Proximité :
        exp(-distance / coupling_scale)

    Réponse :
        gain * persistence * proximity

    Probabilité :
        availability * (1 - exp(-response))

    Ce calcul ne démontre pas un signal physique extracérébral.
    """

    coupling_scale = _finite(
        coupling_scale, "coupling_scale"
    )

    if coupling_scale <= 0.0:
        raise ValueError("coupling_scale must be positive")

    stimulus = tuple(
        _finite(x, "stimulus") for x in stimulus
    )

    if len(stimulus) != len(trace.vector):
        raise ValueError("Stimulus and trace dimensions differ")

    distance = math.sqrt(
        sum(
            (a - b) ** 2
            for a, b in zip(trace.vector, stimulus)
        )
    )

    proximity = math.exp(-distance / coupling_scale)

    response = (
        trace.gain
        * trace.persistence
        * proximity
    )

    probability = (
        trace.availability
        * (1.0 - math.exp(-response))
    )

    return _unit_interval(probability, "kickback probability")


# ============================================================
# 5. COMPTABILITÉ OUVERTE
# ============================================================

@dataclass
class LedgerResult:
    initial_total: float
    final_total: float
    expected_total: float
    residual: float
    compartment_values: Dict[str, float]


@dataclass
class OpenLedger:
    """
    Comptabilité de trois compartiments.

    Les quantités doivent partager une unité commune.
    """

    organism: float
    interface: float
    environment: float

    def __post_init__(self):
        for name in COMPARTMENTS:
            setattr(
                self,
                name,
                _nonnegative(getattr(self, name), name),
            )

    def values(self) -> Dict[str, float]:
        return {
            "organism": self.organism,
            "interface": self.interface,
            "environment": self.environment,
        }

    @property
    def total(self) -> float:
        return sum(self.values().values())

    def advance(
        self,
        dt: float,
        flows: Mapping[Tuple[str, str], float],
        sources: Optional[Mapping[str, float]] = None,
        losses: Optional[Mapping[str, float]] = None,
    ) -> LedgerResult:
        """
        Les flux internes sont exprimés en unités par unité de temps.

        flows[(source, destination)] = débit >= 0
        sources[name] = apport par unité de temps
        losses[name] = sortie par unité de temps
        """

        dt = _nonnegative(dt, "dt")

        sources = dict(sources or {})
        losses = dict(losses or {})

        initial_total = self.total
        delta = {name: 0.0 for name in COMPARTMENTS}

        for (source, destination), rate in flows.items():
            if source not in delta or destination not in delta:
                raise ValueError("Unknown compartment")

            if source == destination:
                raise ValueError("Self-transfer is not permitted")

            rate = _nonnegative(rate, "flow rate")
            amount = rate * dt

            delta[source] -= amount
            delta[destination] += amount

        external_net = 0.0

        for name, rate in sources.items():
            if name not in delta:
                raise ValueError("Unknown source compartment")

            amount = _nonnegative(rate, "source rate") * dt
            delta[name] += amount
            external_net += amount

        for name, rate in losses.items():
            if name not in delta:
                raise ValueError("Unknown loss compartment")

            amount = _nonnegative(rate, "loss rate") * dt
            delta[name] -= amount
            external_net -= amount

        updated = {}

        for name in COMPARTMENTS:
            value = self.values()[name] + delta[name]

            if value < -EPS:
                raise ValueError(
                    f"Negative compartment balance: {name}"
                )

            updated[name] = max(0.0, value)

        self.organism = updated["organism"]
        self.interface = updated["interface"]
        self.environment = updated["environment"]

        final_total = self.total
        expected_total = initial_total + external_net

        return LedgerResult(
            initial_total=initial_total,
            final_total=final_total,
            expected_total=expected_total,
            residual=final_total - expected_total,
            compartment_values=self.values(),
        )


# ============================================================
# 6. CONTRACTION RELATIONNELLE
# ============================================================

@dataclass
class WeightedGraph:
    adjacency: Dict[str, Dict[str, float]]
    internal: Dict[str, float] = field(default_factory=dict)
    members: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self):
        nodes = set(self.adjacency)

        normalized = {
            node: {} for node in nodes
        }

        for node, neighbors in self.adjacency.items():
            for neighbor, weight in neighbors.items():
                if neighbor == node:
                    raise ValueError("Self-loops are not supported")

                if neighbor not in nodes:
                    raise ValueError("Unknown graph neighbor")

                weight = _nonnegative(weight, "edge weight")

                if weight > 0.0:
                    normalized[node][neighbor] = weight

        for node in nodes:
            for neighbor, weight in normalized[node].items():
                reverse = normalized[neighbor].get(node)

                if reverse is None:
                    raise ValueError("Graph must be symmetric")

                if not math.isclose(
                    weight, reverse, rel_tol=1e-10, abs_tol=1e-12
                ):
                    raise ValueError("Asymmetric edge weights")

        self.adjacency = normalized

        for node in nodes:
            self.internal[node] = _nonnegative(
                self.internal.get(node, 0.0),
                "internal weight",
            )

            if node not in self.members:
                self.members[node] = (node,)

    def clone(self) -> "WeightedGraph":
        return WeightedGraph(
            adjacency={
                node: dict(neighbors)
                for node, neighbors in self.adjacency.items()
            },
            internal=dict(self.internal),
            members={
                node: tuple(values)
                for node, values in self.members.items()
            },
        )

    @property
    def nodes(self) -> Tuple[str, ...]:
        return tuple(sorted(self.adjacency))

    @property
    def total_weight(self) -> float:
        external = sum(
            sum(neighbors.values())
            for neighbors in self.adjacency.values()
        ) / 2.0

        return external + sum(self.internal.values())

    def validate_partition(self, original_nodes: Sequence[str]) -> bool:
        flattened = [
            member
            for group in self.members.values()
            for member in group
        ]

        return (
            len(flattened) == len(set(flattened))
            and set(flattened) == set(original_nodes)
        )


@dataclass
class MergeRecord:
    left: str
    right: str
    parent: str

    left_members: Tuple[str, ...]
    right_members: Tuple[str, ...]

    cross_weight: float
    internal_left: float
    internal_right: float

    split_ratios: Dict[str, float]


@dataclass
class ContractionResult:
    coarse: WeightedGraph
    history: List[MergeRecord]
    original_nodes: Tuple[str, ...]
    original_weight: float


def contract_graph(
    graph: WeightedGraph,
    target_nodes: int = 1,
) -> ContractionResult:
    """
    Contraction greedy par poids d'arête maximal.

    Les ratios de séparation sont conservés pour permettre
    une reconstruction exacte, à la précision numérique près.
    """

    if target_nodes < 1:
        raise ValueError("target_nodes must be >= 1")

    if target_nodes > len(graph.nodes):
        raise ValueError("target_nodes exceeds graph size")

    coarse = graph.clone()
    original_nodes = coarse.nodes
    original_weight = coarse.total_weight

    history: List[MergeRecord] = []
    step = 0

    while len(coarse.adjacency) > target_nodes:
        edges = []

        for node, neighbors in coarse.adjacency.items():
            for neighbor, weight in neighbors.items():
                if node < neighbor:
                    edges.append((weight, node, neighbor))

        if not edges:
            raise ValueError(
                "Cannot contract disconnected graph without edges"
            )

        _, left, right = max(
            edges,
            key=lambda item: (item[0], item[1], item[2]),
        )

        cross_weight = coarse.adjacency[left][right]

        neighbors = (
            set(coarse.adjacency[left])
            | set(coarse.adjacency[right])
        ) - {left, right}

        parent = f"__merge_{step}_{left}_{right}"

        if parent in coarse.adjacency:
            raise ValueError("Generated parent identifier collision")

        split_ratios = {}

        for neighbor in sorted(neighbors):
            w_left = coarse.adjacency[left].get(neighbor, 0.0)
            w_right = coarse.adjacency[right].get(neighbor, 0.0)
            total = w_left + w_right

            split_ratios[neighbor] = (
                w_left / total if total > 0.0 else 0.5
            )

        record = MergeRecord(
            left=left,
            right=right,
            parent=parent,
            left_members=coarse.members[left],
            right_members=coarse.members[right],
            cross_weight=cross_weight,
            internal_left=coarse.internal[left],
            internal_right=coarse.internal[right],
            split_ratios=split_ratios,
        )

        new_neighbors = {}

        for neighbor in neighbors:
            weight = (
                coarse.adjacency[left].get(neighbor, 0.0)
                + coarse.adjacency[right].get(neighbor, 0.0)
            )

            if weight > 0.0:
                new_neighbors[neighbor] = weight

        for neighbor in neighbors:
            coarse.adjacency[neighbor].pop(left, None)
            coarse.adjacency[neighbor].pop(right, None)

        del coarse.adjacency[left]
        del coarse.adjacency[right]

        del coarse.internal[left]
        del coarse.internal[right]

        del coarse.members[left]
        del coarse.members[right]

        coarse.adjacency[parent] = {}

        for neighbor, weight in new_neighbors.items():
            coarse.adjacency[parent][neighbor] = weight
            coarse.adjacency[neighbor][parent] = weight

        coarse.internal[parent] = (
            record.internal_left
            + record.internal_right
            + cross_weight
        )

        coarse.members[parent] = (
            record.left_members + record.right_members
        )

        history.append(record)
        step += 1

    if not math.isclose(
        original_weight,
        coarse.total_weight,
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):
        raise ArithmeticError("Contraction weight not conserved")

    return ContractionResult(
        coarse=coarse,
        history=history,
        original_nodes=original_nodes,
        original_weight=original_weight,
    )


def reconstruct_with_history(
    result: ContractionResult,
) -> WeightedGraph:
    """
    Reconstruction inverse de toutes les fusions.
    """

    graph = result.coarse.clone()

    for record in reversed(result.history):
        parent = record.parent

        if parent not in graph.adjacency:
            raise ValueError("Missing merge parent")

        parent_neighbors = dict(graph.adjacency[parent])
        parent_internal = graph.internal[parent]

        del graph.adjacency[parent]
        del graph.internal[parent]
        del graph.members[parent]

        graph.adjacency[record.left] = {}
        graph.adjacency[record.right] = {}

        graph.internal[record.left] = record.internal_left
        graph.internal[record.right] = record.internal_right

        graph.members[record.left] = record.left_members
        graph.members[record.right] = record.right_members

        for neighbor, total in parent_neighbors.items():
            ratio = record.split_ratios.get(neighbor, 0.5)

            left_weight = total * ratio
            right_weight = total - left_weight

            if left_weight > 0.0:
                graph.adjacency[record.left][neighbor] = left_weight
                graph.adjacency[neighbor][record.left] = left_weight

            if right_weight > 0.0:
                graph.adjacency[record.right][neighbor] = right_weight
                graph.adjacency[neighbor][record.right] = right_weight

        if record.cross_weight > 0.0:
            graph.adjacency[record.left][record.right] = (
                record.cross_weight
            )
            graph.adjacency[record.right][record.left] = (
                record.cross_weight
            )

    if not graph.validate_partition(result.original_nodes):
        raise ArithmeticError("Invalid reconstructed partition")

    if not math.isclose(
        graph.total_weight,
        result.original_weight,
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):
        raise ArithmeticError("Reconstruction weight mismatch")

    return graph


def graph_reconstruction_error(
    original: WeightedGraph,
    reconstructed: WeightedGraph,
) -> float:
    """
    Erreur relative L1 sur les poids d'arêtes et les poids internes.
    """

    if set(original.nodes) != set(reconstructed.nodes):
        return math.inf

    numerator = 0.0
    denominator = 0.0

    for node in original.nodes:
        denominator += abs(original.internal[node])
        numerator += abs(
            original.internal[node] - reconstructed.internal[node]
        )

        for neighbor in original.nodes:
            if node < neighbor:
                a = original.adjacency[node].get(neighbor, 0.0)
                b = reconstructed.adjacency[node].get(neighbor, 0.0)

                denominator += abs(a)
                numerator += abs(a - b)

    if denominator <= EPS:
        return 0.0 if numerator <= EPS else math.inf

    return numerator / denominator


# ============================================================
# 7. INFORMATION MUTUELLE DISCRÈTE
# ============================================================

def mutual_information(
    joint: Mapping[Tuple[str, str], float],
) -> float:
    """
    Information mutuelle en bits.

    joint[(x, y)] = probabilité conjointe.
    """

    if not joint:
        raise ValueError("Joint distribution cannot be empty")

    px: Dict[str, float] = {}
    py: Dict[str, float] = {}

    total = 0.0

    for (x, y), probability in joint.items():
        probability = _nonnegative(
            probability, "joint probability"
        )

        px[x] = px.get(x, 0.0) + probability
        py[y] = py.get(y, 0.0) + probability

        total += probability

    if not math.isclose(total, 1.0, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Joint distribution must sum to one")

    information = 0.0

    for (x, y), probability in joint.items():
        if probability <= 0.0:
            continue

        denominator = px[x] * py[y]

        information += probability * math.log2(
            probability / denominator
        )

    return max(0.0, information)


# ============================================================
# 8. GÉOMÉTRIE RIEMANNIENNE SPD
# ============================================================

def _validate_square_matrix(
    matrix: Sequence[Sequence[float]],
) -> List[List[float]]:
    matrix = [
        [_finite(x, "matrix element") for x in row]
        for row in matrix
    ]

    n = len(matrix)

    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("Matrix must be nonempty and square")

    for i in range(n):
        for j in range(n):
            if not math.isclose(
                matrix[i][j],
                matrix[j][i],
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise ValueError("Matrix must be symmetric")

    return matrix


def cholesky_logdet(
    matrix: Sequence[Sequence[float]],
) -> float:
    """
    log(det(G)) par décomposition de Cholesky.

    Rejette les matrices non définies positives.
    """

    matrix = _validate_square_matrix(matrix)
    n = len(matrix)

    lower = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1):
            value = matrix[i][j]

            for k in range(j):
                value -= lower[i][k] * lower[j][k]

            if i == j:
                if value <= 0.0:
                    raise ValueError(
                        "Metric must be positive definite"
                    )

                lower[i][j] = math.sqrt(value)

            else:
                lower[i][j] = value / lower[j][j]

    return 2.0 * sum(
        math.log(lower[i][i])
        for i in range(n)
    )


def riemannian_volume_element(
    metric: Sequence[Sequence[float]],
) -> float:
    """
    sqrt(det(G)).

    L'élément de volume complet exige également d^n theta.
    """

    logdet = cholesky_logdet(metric)

    return math.exp(0.5 * logdet)


def riemannian_volume(
    metric: Sequence[Sequence[float]],
    coordinate_volume: float,
) -> float:
    coordinate_volume = _nonnegative(
        coordinate_volume, "coordinate_volume"
    )

    return (
        riemannian_volume_element(metric)
        * coordinate_volume
    )


# ============================================================
# 9. AUDIT GLOBAL
# ============================================================

@dataclass
class EngineAudit:
    ledger_residual: float
    graph_weight_residual: float
    reconstruction_error: float
    mutual_information_bits: float
    relational_volume: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "ledger_residual": self.ledger_residual,
            "graph_weight_residual": self.graph_weight_residual,
            "reconstruction_error": self.reconstruction_error,
            "mutual_information_bits": self.mutual_information_bits,
            "relational_volume": self.relational_volume,
        }


def run_reference_audit() -> EngineAudit:
    """
    Cas de référence synthétique.
    Les nombres ne constituent pas des données biologiques.
    """

    ledger = OpenLedger(
        organism=10.0,
        interface=2.0,
        environment=8.0,
    )

    ledger_result = ledger.advance(
        dt=1.0,
        flows={
            ("organism", "interface"): 1.0,
            ("interface", "environment"): 0.5,
            ("environment", "organism"): 0.25,
        },
    )

    graph = WeightedGraph(
        adjacency={
            "A": {"B": 4.0, "C": 1.0},
            "B": {"A": 4.0, "C": 2.0},
            "C": {"A": 1.0, "B": 2.0},
        }
    )

    contraction = contract_graph(graph, target_nodes=1)
    reconstructed = reconstruct_with_history(contraction)

    graph_error = graph_reconstruction_error(
        graph, reconstructed
    )

    joint = {
        ("0", "0"): 0.4,
        ("0", "1"): 0.1,
        ("1", "0"): 0.1,
        ("1", "1"): 0.4,
    }

    information = mutual_information(joint)

    metric = [
        [2.0, 0.25],
        [0.25, 1.5],
    ]

    volume = riemannian_volume(
        metric,
        coordinate_volume=1.0,
    )

    return EngineAudit(
        ledger_residual=ledger_result.residual,
        graph_weight_residual=(
            contraction.coarse.total_weight
            - contraction.original_weight
        ),
        reconstruction_error=graph_error,
        mutual_information_bits=information,
        relational_volume=volume,
    )


# ============================================================
# 10. TESTS
# ============================================================

class TestRelationalState(unittest.TestCase):

    def test_integration_stays_bounded(self):
        state = RelationalState(
            possible=1.0,
            accessible=0.8,
            integrated=0.2,
        )

        for _ in range(100):
            state.integrate_step(
                dt=0.1,
                alpha=0.5,
                beta=0.2,
            )

        self.assertGreaterEqual(state.integrated, 0.0)
        self.assertLessEqual(state.integrated, 1.0)

    def test_reactivation(self):
        state = RelationalState(latent=0.8)

        state.reactivate(activation=0.5)

        self.assertAlmostEqual(state.latent, 0.4)
        self.assertGreater(state.accessible, 0.0)


class TestHistory(unittest.TestCase):

    def test_path_order_matters(self):
        first = PathHistory()
        second = PathHistory()

        first.append(0.0, (1.0, 0.0))
        first.append(1.0, (0.0, 1.0))

        second.append(0.0, (0.0, 1.0))
        second.append(1.0, (1.0, 0.0))

        self.assertGreater(first.compare(second), 0.0)

    def test_time_order_validation(self):
        history = PathHistory()
        history.append(2.0, (1.0,))

        with self.assertRaises(ValueError):
            history.append(1.0, (2.0,))


class TestKickback(unittest.TestCase):

    def test_probability_is_bounded(self):
        trace = MemoryTrace(
            trace_id="T1",
            vector=(0.0, 0.0),
            persistence=0.9,
            availability=0.8,
            gain=2.0,
        )

        probability = kickback_probability(
            trace,
            stimulus=(0.1, 0.1),
        )

        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_distance_reduces_response(self):
        trace = MemoryTrace(
            trace_id="T2",
            vector=(0.0, 0.0),
            availability=1.0,
            gain=1.0,
        )

        near = kickback_probability(
            trace, (0.1, 0.1)
        )

        far = kickback_probability(
            trace, (5.0, 5.0)
        )

        self.assertGreater(near, far)


class TestOpenLedger(unittest.TestCase):

    def test_internal_conservation(self):
        ledger = OpenLedger(10.0, 2.0, 8.0)

        result = ledger.advance(
            dt=1.0,
            flows={
                ("organism", "interface"): 1.0,
                ("interface", "environment"): 0.5,
            },
        )

        self.assertAlmostEqual(result.residual, 0.0)
        self.assertAlmostEqual(result.initial_total, 20.0)
        self.assertAlmostEqual(result.final_total, 20.0)

    def test_open_system_balance(self):
        ledger = OpenLedger(10.0, 0.0, 0.0)

        result = ledger.advance(
            dt=2.0,
            flows={},
            sources={"interface": 3.0},
            losses={"organism": 1.0},
        )

        self.assertAlmostEqual(result.expected_total, 14.0)
        self.assertAlmostEqual(result.final_total, 14.0)
        self.assertAlmostEqual(result.residual, 0.0)

    def test_negative_balance_rejected(self):
        ledger = OpenLedger(1.0, 0.0, 0.0)

        with self.assertRaises(ValueError):
            ledger.advance(
                dt=2.0,
                flows={
                    ("organism", "interface"): 2.0
                },
            )


class TestGraphContraction(unittest.TestCase):

    def setUp(self):
        self.graph = WeightedGraph(
            adjacency={
                "A": {"B": 4.0, "C": 1.0, "D": 0.5},
                "B": {"A": 4.0, "C": 2.0, "D": 1.0},
                "C": {"A": 1.0, "B": 2.0, "D": 3.0},
                "D": {"A": 0.5, "B": 1.0, "C": 3.0},
            }
        )

    def test_weight_conservation(self):
        result = contract_graph(self.graph, target_nodes=1)

        self.assertAlmostEqual(
            result.coarse.total_weight,
            result.original_weight,
        )

    def test_partition_conservation(self):
        result = contract_graph(self.graph, target_nodes=2)

        self.assertTrue(
            result.coarse.validate_partition(
                result.original_nodes
            )
        )

    def test_exact_reconstruction(self):
        result = contract_graph(self.graph, target_nodes=1)

        reconstructed = reconstruct_with_history(result)

        error = graph_reconstruction_error(
            self.graph,
            reconstructed,
        )

        self.assertLess(error, 1e-10)

    def test_single_node_graph(self):
        graph = WeightedGraph(
            adjacency={"A": {}}
        )

        result = contract_graph(graph, target_nodes=1)

        self.assertEqual(len(result.history), 0)


class TestInformationGeometry(unittest.TestCase):

    def test_mutual_information_independent(self):
        joint = {
            ("0", "0"): 0.25,
            ("0", "1"): 0.25,
            ("1", "0"): 0.25,
            ("1", "1"): 0.25,
        }

        self.assertAlmostEqual(
            mutual_information(joint), 0.0
        )

    def test_mutual_information_correlated(self):
        joint = {
            ("0", "0"): 0.5,
            ("0", "1"): 0.0,
            ("1", "0"): 0.0,
            ("1", "1"): 0.5,
        }

        self.assertAlmostEqual(
            mutual_information(joint), 1.0
        )

    def test_spd_volume(self):
        metric = [
            [2.0, 0.0],
            [0.0, 8.0],
        ]

        self.assertAlmostEqual(
            riemannian_volume_element(metric),
            4.0,
        )

    def test_non_spd_rejected(self):
        metric = [
            [1.0, 2.0],
            [2.0, 1.0],
        ]

        with self.assertRaises(ValueError):
            riemannian_volume_element(metric)


class TestReferenceAudit(unittest.TestCase):

    def test_reference_audit(self):
        audit = run_reference_audit()

        self.assertAlmostEqual(
            audit.ledger_residual, 0.0
        )

        self.assertAlmostEqual(
            audit.graph_weight_residual, 0.0
        )

        self.assertLess(
            audit.reconstruction_error, 1e-10
        )

        self.assertGreater(
            audit.mutual_information_bits, 0.0
        )

        self.assertGreater(
            audit.relational_volume, 0.0
        )


# ============================================================
# 11. RAPPORT
# ============================================================

def print_report():
    audit = run_reference_audit()

    print("=" * 68)
    print("BIOFIELD MODEL — INTEGRATED RELATIONAL ENGINE")
    print("Axiomes Base Labs — Xioranne Lessard")
    print("=" * 68)

    print("\nREFERENCE AUDIT")

    for name, value in audit.as_dict().items():
        print(f"{name:32s}: {value:.12g}")

    print("\nINTERPRETATION")
    print("- Conservation : bilan comptable des compartiments.")
    print("- Contraction  : conservation du poids relationnel.")
    print("- Reconstruction : inversion par historique.")
    print("- Information : dépendance statistique discrète.")
    print("- Volume : élément géométrique d'une métrique SPD.")

    print("\nLIMITES")
    print("- Données de démonstration synthétiques.")
    print("- Aucune validation biologique ou phénoménologique.")
    print("- Kickback : opérateur probabiliste exploratoire.")
    print("=" * 68)


# ============================================================
# 12. CLI
# ============================================================

def run_tests() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromModule(
        __import__(__name__)
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    return result.wasSuccessful()


def main():
    parser = argparse.ArgumentParser(
        description="BIOFIELD Integrated Relational Engine"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the integrated unit tests",
    )

    parser.add_argument(
        "--report",
        action="store_true",
        help="Run the reference audit report",
    )

    args = parser.parse_args()

    if args.test:
        success = run_tests()
        raise SystemExit(0 if success else 1)

    if args.report:
        print_report()
        return

    parser.print_help()


if __name__ == "__main__":
    main()
