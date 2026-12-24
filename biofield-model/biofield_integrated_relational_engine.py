
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — INTEGRATED RELATIONAL ENGINE
==============================================

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Fichier :
biofield_integrated_relational_engine.py

NOYAU INTÉGRÉ
-------------
1. États possibles, accessibles, intégrés et latents.
2. Mémoire historique et dépendance au chemin.
3. Réactivation et kickback probabiliste exploratoire.
4. Comptabilité ouverte : organisme, interface, environnement.
5. Conservation et transferts entre compartiments.
6. Contraction relationnelle de graphes pondérés.
7. Reconstruction inverse avec historique.
8. Information mutuelle discrète.
9. Géométrie relationnelle SPD.
10. Audits numériques et tests de robustesse.

Dépendances : bibliothèque standard Python uniquement.

CONVENTIONS
-----------
- Les flux du ledger sont simultanés sur chaque intervalle.
- Les sorties sont limitées par les stocks initiaux.
- Les entrées du même intervalle ne financent pas les sorties.
- La mise à jour du ledger est atomique.
- "possible" module l'accessibilité effective.
- "integrated" dans MemoryTrace reste descriptif.
- Le kickback retourne une probabilité déterministe.
- L'échantillonnage aléatoire est distinct.
- Les distances sont calculées après normalisation explicite
  par une échelle positive fournie pour chaque dimension.
- La reconstruction utilise les ratios historiques.

LIMITES
-------
Architecture mathématique et computationnelle exploratoire.
Aucune validation biologique ou phénoménologique n'est établie.
Les variables phénoménologiques doivent être recueillies
et analysées séparément des variables biophysiques.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import unittest

from dataclasses import dataclass, field
from typing import (
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)


EPS = 1e-12
REL_TOL = 1e-10
ABS_FLOOR = 1e-12

COMPARTMENTS = (
    "organism",
    "interface",
    "environment",
)


# ============================================================
# 1. OUTILS NUMÉRIQUES
# ============================================================

def _finite(value: float, name: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be a finite number"
        ) from exc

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


def close_scaled(
    a: float,
    b: float,
    rel_tol: float = REL_TOL,
    abs_floor: float = ABS_FLOOR,
) -> bool:
    """Comparaison numérique avec tolérances relative et absolue."""

    a = _finite(a, "a")
    b = _finite(b, "b")
    rel_tol = _nonnegative(rel_tol, "rel_tol")
    abs_floor = _nonnegative(abs_floor, "abs_floor")

    tolerance = max(
        abs_floor,
        rel_tol * max(abs(a), abs(b)),
    )

    return abs(a - b) <= tolerance


def _vector(
    values: Sequence[float],
    name: str,
) -> Tuple[float, ...]:
    try:
        result = tuple(
            _finite(value, name)
            for value in values
        )
    except TypeError as exc:
        raise ValueError(
            f"{name} must be a sequence"
        ) from exc

    if not result:
        raise ValueError(f"{name} cannot be empty")

    return result


def _coordinate_scales(
    scales: Sequence[float],
    dimension: int,
) -> Tuple[float, ...]:
    """
    Valide les échelles de normalisation dimensionnelles.

    Chaque coordonnée est divisée par son échelle avant
    le calcul de la distance euclidienne.

    Les échelles doivent être positives, finies et exprimées
    dans les unités correspondant à chaque coordonnée.
    """

    values = _vector(scales, "coordinate_scales")

    if len(values) != dimension:
        raise ValueError(
            "Coordinate scales must match vector dimension"
        )

    if any(value <= 0.0 for value in values):
        raise ValueError(
            "Coordinate scales must be strictly positive"
        )

    return values


# ============================================================
# 2. ÉTATS RELATIONNELS
# ============================================================

@dataclass
class RelationalState:
    """
    Dimensions opérationnelles distinctes.

    possible:
        admissibilité structurelle.

    accessible:
        disponibilité opérationnelle.

    integrated:
        degré d'intégration relationnelle.

    latent:
        persistance sans mobilisation actuelle.

    Accessibilité effective :
        a_eff = possible * accessible

    Les quatre scores ne forment pas une partition additive.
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
                _unit_interval(
                    getattr(self, name),
                    name,
                ),
            )

    @property
    def effective_accessible(self) -> float:
        return self.possible * self.accessible

    def integrate_step(
        self,
        dt: float,
        alpha: float,
        beta: float,
    ) -> None:
        """
        Euler explicite :

        di/dt =
            alpha*a_eff*(1-i)
            - beta*(1-a_eff)*i

        Les paramètres sont des coefficients de modèle,
        pas des constantes biologiques établies.
        """

        dt = _nonnegative(dt, "dt")
        alpha = _nonnegative(alpha, "alpha")
        beta = _nonnegative(beta, "beta")

        a_eff = self.effective_accessible

        derivative = (
            alpha * a_eff * (1.0 - self.integrated)
            - beta * (1.0 - a_eff) * self.integrated
        )

        updated = self.integrated + dt * derivative

        if not math.isfinite(updated):
            raise ArithmeticError(
                "Non-finite integration update"
            )

        self.integrated = min(
            1.0,
            max(0.0, updated),
        )

    def reactivate(
        self,
        activation: float,
        integration_gain: float = 0.0,
    ) -> None:
        """
        Réactivation latente vers accessibilité.

        Une possibilité nulle interdit le transfert.

        integration_gain représente une fraction de
        l'accessibilité effective transférée vers l'intégration.
        """

        activation = _unit_interval(
            activation,
            "activation",
        )

        integration_gain = _unit_interval(
            integration_gain,
            "integration_gain",
        )

        if self.possible <= 0.0:
            return

        released = self.latent * activation
        self.latent -= released

        self.accessible = min(
            1.0,
            self.accessible + released,
        )

        effective = self.effective_accessible
        integrated_amount = effective * integration_gain

        self.integrated = min(
            1.0,
            self.integrated + integrated_amount,
        )

        self.accessible = max(
            0.0,
            self.accessible
            - integrated_amount / self.possible,
        )


# ============================================================
# 3. HISTORIQUE
# ============================================================

@dataclass(frozen=True)
class HistoryEvent:
    time: float
    input_vector: Tuple[float, ...]
    label: str = ""

    def __post_init__(self):
        object.__setattr__(
            self,
            "time",
            _finite(self.time, "time"),
        )

        object.__setattr__(
            self,
            "input_vector",
            _vector(
                self.input_vector,
                "input_vector",
            ),
        )

        if not isinstance(self.label, str):
            raise ValueError("label must be a string")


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
            time=time,
            input_vector=tuple(input_vector),
            label=label,
        )

        if self.events:
            previous = self.events[-1]

            if event.time < previous.time:
                raise ValueError(
                    "History time must be nondecreasing"
                )

            if len(event.input_vector) != len(previous.input_vector):
                raise ValueError(
                    "History input dimensions must remain constant"
                )

        self.events.append(event)

    @property
    def dimension(self) -> int:
        if not self.events:
            return 0

        return len(self.events[0].input_vector)

    def cumulative_signature(self) -> Tuple[float, ...]:
        """
        Signature cumulative pondérée par l'ordre historique.

        Résumé opérationnel non exhaustif de l'histoire.
        """

        if not self.events:
            return ()

        result = [0.0] * self.dimension

        for index, event in enumerate(self.events, start=1):
            for j, value in enumerate(event.input_vector):
                result[j] += index * value

        return tuple(result)

    def compare(self, other: "PathHistory") -> float:
        if not isinstance(other, PathHistory):
            raise ValueError("other must be a PathHistory")

        a = self.cumulative_signature()
        b = other.cumulative_signature()

        if len(a) != len(b):
            raise ValueError("History dimensions differ")

        return math.sqrt(
            math.fsum(
                (x - y) ** 2
                for x, y in zip(a, b)
            )
        )


# ============================================================
# 4. MÉMOIRE LATENTE ET KICKBACK
# ============================================================

@dataclass
class MemoryTrace:
    """
    Trace mémorielle.

    integrated reste une variable descriptive.
    Elle ne module pas implicitement le kickback.

    Les coordonnées doivent être exprimées dans un système
    cohérent et normalisées avant le calcul de distance.
    """

    trace_id: str
    vector: Tuple[float, ...]
    persistence: float = 1.0
    availability: float = 0.0
    integrated: float = 0.0
    gain: float = 1.0

    def __post_init__(self):

        if (
            not isinstance(self.trace_id, str)
            or not self.trace_id.strip()
        ):
            raise ValueError("trace_id cannot be empty")

        self.vector = _vector(
            self.vector,
            "trace vector",
        )

        self.persistence = _unit_interval(
            self.persistence,
            "persistence",
        )

        self.availability = _unit_interval(
            self.availability,
            "availability",
        )

        self.integrated = _unit_interval(
            self.integrated,
            "integrated",
        )

        self.gain = _nonnegative(
            self.gain,
            "gain",
        )


def euclidean_distance(
    a: Sequence[float],
    b: Sequence[float],
    coordinate_scales: Sequence[float],
) -> float:
    """
    Distance euclidienne après normalisation explicite.

    Pour chaque dimension i :

        delta_normalized[i] = (a[i] - b[i]) / scale[i]

    La distance est ensuite :

        d = sqrt(sum(delta_normalized[i] ** 2))

    coordinate_scales doit contenir une échelle positive
    pour chaque dimension.

    Les échelles doivent être définies en amont à partir
    des unités ou plages caractéristiques des variables.
    """

    a = _vector(a, "a")
    b = _vector(b, "b")

    if len(a) != len(b):
        raise ValueError("Vector dimensions differ")

    scales = _coordinate_scales(
        coordinate_scales,
        len(a),
    )

    normalized_differences = (
        (x - y) / scale
        for x, y, scale in zip(a, b, scales)
    )

    distance = math.sqrt(
        math.fsum(
            value * value
            for value in normalized_differences
        )
    )

    return _finite(distance, "distance")


def kickback_probability(
    trace: MemoryTrace,
    stimulus: Sequence[float],
    coordinate_scales: Sequence[float],
    coupling_scale: float = 1.0,
) -> float:
    """
    Probabilité déterministe de kickback.

    distance = distance_euclidienne_normalisée

    proximity = exp(-distance / coupling_scale)

    response =
        gain * persistence * proximity

    probability =
        availability * (1 - exp(-response))

    integrated n'intervient pas dans cette équation.

    coupling_scale est exprimé dans l'espace normalisé.
    """

    if not isinstance(trace, MemoryTrace):
        raise ValueError("trace must be a MemoryTrace")

    coupling_scale = _finite(
        coupling_scale,
        "coupling_scale",
    )

    if coupling_scale <= 0.0:
        raise ValueError(
            "coupling_scale must be positive"
        )

    distance = euclidean_distance(
        trace.vector,
        stimulus,
        coordinate_scales,
    )

    proximity = math.exp(
        -distance / coupling_scale
    )

    response = (
        trace.gain
        * trace.persistence
        * proximity
    )

    probability = (
        trace.availability
        * (-math.expm1(-response))
    )

    return _unit_interval(
        probability,
        "kickback probability",
    )


def sample_kickback(
    trace: MemoryTrace,
    stimulus: Sequence[float],
    coordinate_scales: Sequence[float],
    coupling_scale: float = 1.0,
    rng: Optional[random.Random] = None,
) -> bool:
    """
    Tirage stochastique séparé du calcul de probabilité.

    Un générateur fourni par l'appelant permet la reproductibilité.
    """

    generator = (
        rng
        if rng is not None
        else random.Random()
    )

    probability = kickback_probability(
        trace=trace,
        stimulus=stimulus,
        coordinate_scales=coordinate_scales,
        coupling_scale=coupling_scale,
    )

    return generator.random() < probability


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
    Comptabilité simultanée par bilan d'Euler explicite.

    Convention :
        Q(t+dt) = Q(t) + dt*(entrées-sorties+sources-pertes)

    Les sorties internes et externes cumulées d'un compartiment
    ne peuvent dépasser son stock initial pendant l'intervalle.

    Les entrées simultanées ne financent pas les sorties.

    La mutation de l'objet n'a lieu qu'après validation complète.
    Les unités doivent être communes aux trois compartiments.
    """

    organism: float
    interface: float
    environment: float

    def __post_init__(self):
        for name in COMPARTMENTS:
            setattr(
                self,
                name,
                _nonnegative(
                    getattr(self, name),
                    name,
                ),
            )

    def values(self) -> Dict[str, float]:
        return {
            "organism": self.organism,
            "interface": self.interface,
            "environment": self.environment,
        }

    @property
    def total(self) -> float:
        return math.fsum(self.values().values())

    def advance(
        self,
        dt: float,
        flows: Mapping[Tuple[str, str], float],
        sources: Optional[Mapping[str, float]] = None,
        losses: Optional[Mapping[str, float]] = None,
    ) -> LedgerResult:

        dt = _nonnegative(dt, "dt")

        if not isinstance(flows, Mapping):
            raise ValueError("flows must be a mapping")

        sources = dict(sources or {})
        losses = dict(losses or {})

        initial_values = self.values()
        initial_total = self.total

        delta = {
            name: 0.0
            for name in COMPARTMENTS
        }

        outgoing = {
            name: 0.0
            for name in COMPARTMENTS
        }

        external_net = 0.0

        # Validation et agrégation des flux internes.
        for key, raw_rate in flows.items():

            if (
                not isinstance(key, tuple)
                or len(key) != 2
            ):
                raise ValueError(
                    "Flow keys must be (source, destination) pairs"
                )

            source, destination = key

            if (
                source not in delta
                or destination not in delta
            ):
                raise ValueError("Unknown compartment")

            if source == destination:
                raise ValueError(
                    "Self-transfer is not permitted"
                )

            rate = _nonnegative(
                raw_rate,
                "flow rate",
            )

            amount = _finite(
                rate * dt,
                "flow amount",
            )

            outgoing[source] += amount
            delta[source] -= amount
            delta[destination] += amount

        # Sources externes.
        for name, raw_rate in sources.items():

            if name not in delta:
                raise ValueError(
                    "Unknown source compartment"
                )

            rate = _nonnegative(
                raw_rate,
                "source rate",
            )

            amount = _finite(
                rate * dt,
                "source amount",
            )

            delta[name] += amount
            external_net += amount

        # Pertes externes.
        for name, raw_rate in losses.items():

            if name not in delta:
                raise ValueError(
                    "Unknown loss compartment"
                )

            rate = _nonnegative(
                raw_rate,
                "loss rate",
            )

            amount = _finite(
                rate * dt,
                "loss amount",
            )

            outgoing[name] += amount
            delta[name] -= amount
            external_net -= amount

        # Validation des stocks avant toute mutation.
        for name in COMPARTMENTS:

            available = initial_values[name]
            requested = outgoing[name]

            tolerance = max(
                ABS_FLOOR,
                REL_TOL * max(
                    abs(available),
                    abs(requested),
                ),
            )

            if requested > available + tolerance:
                raise ValueError(
                    "Outgoing flow exceeds initial stock: "
                    f"{name}"
                )

        # Calcul complet des nouveaux soldes.
        updated = {}

        for name in COMPARTMENTS:

            value = initial_values[name] + delta[name]

            if not math.isfinite(value):
                raise ArithmeticError(
                    f"Non-finite final balance: {name}"
                )

            if value < -ABS_FLOOR:
                raise ArithmeticError(
                    f"Negative final balance: {name}"
                )

            updated[name] = max(0.0, value)

        final_total = math.fsum(updated.values())
        expected_total = initial_total + external_net
        residual = final_total - expected_total

        if not close_scaled(
            final_total,
            expected_total,
            rel_tol=REL_TOL,
            abs_floor=ABS_FLOOR,
        ):
            raise ArithmeticError(
                "Ledger global balance is not conserved"
            )

        # Mutation atomique après validation.
        self.organism = updated["organism"]
        self.interface = updated["interface"]
        self.environment = updated["environment"]

        return LedgerResult(
            initial_total=initial_total,
            final_total=final_total,
            expected_total=expected_total,
            residual=residual,
            compartment_values=self.values(),
        )


# ============================================================
# 6. GRAPHE RELATIONNEL
# ============================================================

@dataclass
class WeightedGraph:
    """
    Graphe non orienté pondéré.

    adjacency :
        poids des relations externes.

    internal :
        poids agrégé interne aux super-nœuds.

    members :
        partition des nœuds originaux représentés.
    """

    adjacency: Dict[str, Dict[str, float]]
    internal: Dict[str, float] = field(default_factory=dict)
    members: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self):

        if (
            not isinstance(self.adjacency, Mapping)
            or not self.adjacency
        ):
            raise ValueError(
                "Graph must contain at least one node"
            )

        if not isinstance(self.internal, Mapping):
            raise ValueError("internal must be a mapping")

        if not isinstance(self.members, Mapping):
            raise ValueError("members must be a mapping")

        nodes = set(self.adjacency)

        if any(
            not isinstance(node, str) or not node
            for node in nodes
        ):
            raise ValueError(
                "Node identifiers must be nonempty strings"
            )

        if set(self.internal) - nodes:
            raise ValueError(
                "Unknown internal-weight nodes"
            )

        if set(self.members) - nodes:
            raise ValueError(
                "Unknown member nodes"
            )

        normalized = {
            node: {}
            for node in nodes
        }

        for node, neighbors in self.adjacency.items():

            if not isinstance(neighbors, Mapping):
                raise ValueError(
                    "Adjacency entries must be mappings"
                )

            for neighbor, raw_weight in neighbors.items():

                if neighbor == node:
                    raise ValueError(
                        "Self-loops are not supported"
                    )

                if neighbor not in nodes:
                    raise ValueError(
                        f"Unknown graph neighbor: {neighbor}"
                    )

                weight = _nonnegative(
                    raw_weight,
                    "edge weight",
                )

                if weight > 0.0:
                    normalized[node][neighbor] = weight

        # Symétrie obligatoire.
        for node in nodes:
            for neighbor, weight in normalized[node].items():

                # dict.get reçoit une clé positionnelle.
                reverse = normalized[neighbor].get(node)

                if reverse is None:
                    raise ValueError(
                        "Graph must be symmetric"
                    )

                if not close_scaled(weight, reverse):
                    raise ValueError(
                        "Asymmetric edge weights"
                    )

        self.adjacency = normalized

        self.internal = {
            node: _nonnegative(
                self.internal.get(node, 0.0),
                "internal weight",
            )
            for node in nodes
        }

        normalized_members = {}

        for node in nodes:

            values = tuple(
                self.members.get(node, (node,))
            )

            if not values:
                raise ValueError(
                    "Member groups cannot be empty"
                )

            if any(
                not isinstance(value, str) or not value
                for value in values
            ):
                raise ValueError(
                    "Member identifiers must be nonempty strings"
                )

            if len(values) != len(set(values)):
                raise ValueError(
                    "Duplicate member within a group"
                )

            normalized_members[node] = values

        flattened = [
            member
            for values in normalized_members.values()
            for member in values
        ]

        if len(flattened) != len(set(flattened)):
            raise ValueError(
                "Member groups must form a disjoint partition"
            )

        self.members = normalized_members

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
        external = math.fsum(
            math.fsum(neighbors.values())
            for neighbors in self.adjacency.values()
        ) / 2.0

        internal = math.fsum(
            self.internal.values()
        )

        return external + internal

    def validate_partition(
        self,
        original_nodes: Sequence[str],
    ) -> bool:

        original = tuple(original_nodes)

        if any(
            not isinstance(node, str) or not node
            for node in original
        ):
            return False

        if len(original) != len(set(original)):
            return False

        flattened = [
            member
            for group in self.members.values()
            for member in group
        ]

        return (
            len(flattened) == len(set(flattened))
            and set(flattened) == set(original)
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


# ============================================================
# 7. CONTRACTION
# ============================================================

def contract_graph(
    graph: WeightedGraph,
    target_nodes: int = 1,
) -> ContractionResult:

    if not isinstance(graph, WeightedGraph):
        raise ValueError("graph must be a WeightedGraph")

    if (
        not isinstance(target_nodes, int)
        or isinstance(target_nodes, bool)
    ):
        raise ValueError("target_nodes must be an integer")

    if target_nodes < 1:
        raise ValueError(
            "target_nodes must be >= 1"
        )

    if target_nodes > len(graph.nodes):
        raise ValueError(
            "target_nodes exceeds graph size"
        )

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
                    edges.append(
                        (weight, node, neighbor)
                    )

        if not edges:
            raise ValueError(
                "Cannot contract disconnected graph without edges"
            )

        _, left, right = max(
            edges,
            key=lambda item: (
                item[0],
                item[1],
                item[2],
            ),
        )

        cross_weight = coarse.adjacency[left][right]

        neighbors = (
            set(coarse.adjacency[left])
            | set(coarse.adjacency[right])
        ) - {left, right}

        parent = f"__merge_{step}_{left}_{right}"

        if parent in coarse.adjacency:
            raise ValueError(
                "Generated parent identifier collision"
            )

        new_neighbors = {}
        split_ratios = {}

        for neighbor in sorted(neighbors):

            w_left = coarse.adjacency[left].get(
                neighbor, 0.0
            )

            w_right = coarse.adjacency[right].get(
                neighbor, 0.0
            )

            total = w_left + w_right

            if total > 0.0:
                new_neighbors[neighbor] = total
                split_ratios[neighbor] = w_left / total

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
            + record.cross_weight
        )

        coarse.members[parent] = (
            record.left_members
            + record.right_members
        )

        history.append(record)
        step += 1

    if not close_scaled(
        original_weight,
        coarse.total_weight,
    ):
        raise ArithmeticError(
            "Contraction weight not conserved"
        )

    if not coarse.validate_partition(original_nodes):
        raise ArithmeticError(
            "Contraction partition is invalid"
        )

    return ContractionResult(
        coarse=coarse,
        history=history,
        original_nodes=original_nodes,
        original_weight=original_weight,
    )


# ============================================================
# 8. RECONSTRUCTION
# ============================================================

def reconstruct_with_history(
    result: ContractionResult,
) -> WeightedGraph:

    if not isinstance(result, ContractionResult):
        raise ValueError(
            "result must be a ContractionResult"
        )

    graph = result.coarse.clone()

    for record in reversed(result.history):

        parent = record.parent

        if parent not in graph.adjacency:
            raise ValueError(
                "Missing merge parent"
            )

        if (
            record.left in graph.adjacency
            or record.right in graph.adjacency
        ):
            raise ArithmeticError(
                "Merge child already exists before reconstruction"
            )

        parent_neighbors = dict(
            graph.adjacency[parent]
        )

        parent_internal = graph.internal[parent]

        expected_parent_internal = (
            record.internal_left
            + record.internal_right
            + record.cross_weight
        )

        if not close_scaled(
            parent_internal,
            expected_parent_internal,
        ):
            raise ArithmeticError(
                "Merge parent internal weight is inconsistent"
            )

        expected_members = (
            record.left_members
            + record.right_members
        )

        if graph.members[parent] != expected_members:
            raise ArithmeticError(
                "Merge parent member partition is inconsistent"
            )

        if set(parent_neighbors) != set(record.split_ratios):
            raise ArithmeticError(
                "Merge history neighbor set is inconsistent"
            )

        if (
            record.left_members
            and record.right_members
            and set(record.left_members) & set(record.right_members)
        ):
            raise ArithmeticError(
                "Merge child member groups overlap"
            )

        checked_ratios = {}

        for neighbor in parent_neighbors:

            ratio = _unit_interval(
                record.split_ratios[neighbor],
                "split ratio",
            )

            checked_ratios[neighbor] = ratio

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

            ratio = checked_ratios[neighbor]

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
        raise ArithmeticError(
            "Invalid reconstructed partition"
        )

    if not close_scaled(
        graph.total_weight,
        result.original_weight,
    ):
        raise ArithmeticError(
            "Reconstruction weight mismatch"
        )

    return graph


def graph_reconstruction_error(
    original: WeightedGraph,
    reconstructed: WeightedGraph,
) -> float:

    if set(original.nodes) != set(reconstructed.nodes):
        return math.inf

    numerator_terms = []
    denominator_terms = []

    for node in original.nodes:

        a_internal = original.internal[node]
        b_internal = reconstructed.internal[node]

        numerator_terms.append(
            abs(a_internal - b_internal)
        )

        denominator_terms.append(
            abs(a_internal)
        )

        for neighbor in original.nodes:

            if node >= neighbor:
                continue

            a = original.adjacency[node].get(
                neighbor, 0.0
            )

            b = reconstructed.adjacency[node].get(
                neighbor, 0.0
            )

            numerator_terms.append(abs(a - b))
            denominator_terms.append(abs(a))

    numerator = math.fsum(numerator_terms)
    denominator = math.fsum(denominator_terms)

    if denominator <= ABS_FLOOR:
        return (
            0.0
            if numerator <= ABS_FLOOR
            else math.inf
        )

    return numerator / denominator


# ============================================================
# 9. INFORMATION MUTUELLE
# ============================================================

def mutual_information(
    joint: Mapping[Tuple[str, str], float],
) -> float:
    """
    Information mutuelle discrète en bits.

    Les états de probabilité nulle sont autorisés.
    La distribution doit être normalisée.
    """

    if not isinstance(joint, Mapping) or not joint:
        raise ValueError(
            "Joint distribution cannot be empty"
        )

    px: Dict[str, float] = {}
    py: Dict[str, float] = {}
    probabilities = {}
    total = 0.0

    for key, raw_probability in joint.items():

        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(
                "Joint keys must be pairs"
            )

        x, y = key

        probability = _nonnegative(
            raw_probability,
            "joint probability",
        )

        probabilities[key] = probability
        px[x] = px.get(x, 0.0) + probability
        py[y] = py.get(y, 0.0) + probability
        total += probability

    if not close_scaled(total, 1.0):
        raise ValueError(
            "Joint distribution must sum to one"
        )

    if abs(total - 1.0) > 1e-14:
        raise ValueError(
            "Joint distribution normalization error"
        )

    information = 0.0

    for (x, y), probability in probabilities.items():

        if probability <= 0.0:
            continue

        denominator = px[x] * py[y]

        if denominator <= 0.0:
            raise ArithmeticError(
                "Positive joint probability with zero marginal"
            )

        information += probability * math.log2(
            probability / denominator
        )

    if information < -1e-10:
        raise ArithmeticError(
            "Mutual information unexpectedly negative"
        )

    return max(0.0, information)


# ============================================================
# 10. GÉOMÉTRIE RIEMANNIENNE SPD
# ============================================================

def _validate_square_matrix(
    matrix: Sequence[Sequence[float]],
) -> List[List[float]]:

    try:
        result = [
            [
                _finite(value, "matrix element")
                for value in row
            ]
            for row in matrix
        ]
    except TypeError as exc:
        raise ValueError(
            "Matrix must be a sequence of rows"
        ) from exc

    n = len(result)

    if n == 0:
        raise ValueError(
            "Matrix cannot be empty"
        )

    if any(len(row) != n for row in result):
        raise ValueError(
            "Matrix must be square"
        )

    for i in range(n):
        for j in range(i + 1, n):

            if not close_scaled(
                result[i][j],
                result[j][i],
            ):
                raise ValueError(
                    "Matrix must be symmetric"
                )

    # Symétrisation après validation de la tolérance.
    for i in range(n):
        for j in range(i + 1, n):
            average = (
                result[i][j] + result[j][i]
            ) / 2.0

            result[i][j] = average
            result[j][i] = average

    return result


def cholesky_logdet(
    matrix: Sequence[Sequence[float]],
) -> float:
    """
    log(det(G)) par décomposition de Cholesky.

    Une matrice strictement positive définie est exigée.
    """

    matrix = _validate_square_matrix(matrix)
    n = len(matrix)

    lower = [
        [0.0] * n
        for _ in range(n)
    ]

    for i in range(n):

        for j in range(i + 1):

            value = matrix[i][j]

            for k in range(j):
                value -= (
                    lower[i][k]
                    * lower[j][k]
                )

            if i == j:

                if value <= 0.0 or not math.isfinite(value):
                    raise ValueError(
                        "Metric must be positive definite"
                    )

                lower[i][j] = math.sqrt(value)

            else:

                if lower[j][j] <= 0.0:
                    raise ValueError(
                        "Invalid Cholesky diagonal"
                    )

                lower[i][j] = (
                    value / lower[j][j]
                )

    return 2.0 * math.fsum(
        math.log(lower[i][i])
        for i in range(n)
    )


def riemannian_volume_element(
    metric: Sequence[Sequence[float]],
) -> float:

    logdet = cholesky_logdet(metric)

    try:
        value = math.exp(0.5 * logdet)
    except OverflowError as exc:
        raise ArithmeticError(
            "Riemannian volume element overflow"
        ) from exc

    return _finite(value, "volume element")


def riemannian_volume(
    metric: Sequence[Sequence[float]],
    coordinate_volume: float,
) -> float:

    coordinate_volume = _nonnegative(
        coordinate_volume,
        "coordinate_volume",
    )

    return (
        riemannian_volume_element(metric)
        * coordinate_volume
    )


# ============================================================
# 11. AUDIT DE RÉFÉRENCE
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
            "A": {
                "B": 4.0,
                "C": 1.0,
            },
            "B": {
                "A": 4.0,
                "C": 2.0,
            },
            "C": {
                "A": 1.0,
                "B": 2.0,
            },
        }
    )

    contraction = contract_graph(
        graph,
        target_nodes=1,
    )

    reconstructed = reconstruct_with_history(
        contraction
    )

    reconstruction_error = graph_reconstruction_error(
        graph,
        reconstructed,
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
        reconstruction_error=reconstruction_error,
        mutual_information_bits=information,
        relational_volume=volume,
    )


# ============================================================
# 12. TESTS
# ============================================================

class TestRelationalState(unittest.TestCase):

    def test_possible_blocks_accessibility(self):
        state = RelationalState(
            possible=0.0,
            accessible=1.0,
            integrated=0.0,
        )

        state.integrate_step(
            dt=1.0,
            alpha=1.0,
            beta=0.0,
        )

        self.assertEqual(state.integrated, 0.0)

    def test_integration_bounded(self):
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
        state = RelationalState(
            possible=1.0,
            latent=0.8,
        )

        state.reactivate(activation=0.5)

        self.assertAlmostEqual(state.latent, 0.4)
        self.assertGreater(state.accessible, 0.0)

    def test_impossible_state_does_not_reactivate(self):
        state = RelationalState(
            possible=0.0,
            latent=0.8,
        )

        state.reactivate(activation=1.0)

        self.assertAlmostEqual(state.latent, 0.8)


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

    def test_inconsistent_dimension_rejected_at_append(self):
        history = PathHistory()
        history.append(0.0, (1.0, 2.0))

        with self.assertRaises(ValueError):
            history.append(1.0, (3.0,))

    def test_empty_history(self):
        history = PathHistory()
        self.assertEqual(history.cumulative_signature(), ())


class TestKickback(unittest.TestCase):

    def setUp(self):
        self.trace = MemoryTrace(
            trace_id="T1",
            vector=(0.0, 0.0),
            persistence=0.9,
            availability=0.8,
            gain=2.0,
        )

        self.scales = (1.0, 1.0)

    def test_probability_bounded(self):
        probability = kickback_probability(
            self.trace,
            stimulus=(0.1, 0.1),
            coordinate_scales=self.scales,
        )

        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_distance_reduces_response(self):
        near = kickback_probability(
            self.trace,
            (0.1, 0.1),
            coordinate_scales=self.scales,
        )

        far = kickback_probability(
            self.trace,
            (5.0, 5.0),
            coordinate_scales=self.scales,
        )

        self.assertGreater(near, far)

    def test_integrated_is_descriptive(self):
        a = MemoryTrace(
            trace_id="A",
            vector=(0.0,),
            availability=1.0,
            integrated=0.0,
        )

        b = MemoryTrace(
            trace_id="B",
            vector=(0.0,),
            availability=1.0,
            integrated=1.0,
        )

        self.assertAlmostEqual(
            kickback_probability(
                a,
                (0.0,),
                coordinate_scales=(1.0,),
            ),
            kickback_probability(
                b,
                (0.0,),
                coordinate_scales=(1.0,),
            ),
        )

    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            kickback_probability(
                self.trace,
                (1.0,),
                coordinate_scales=(1.0,),
            )

    def test_missing_coordinate_scales_rejected(self):
        with self.assertRaises(TypeError):
            kickback_probability(
                self.trace,
                (0.0, 0.0),
            )

    def test_invalid_coordinate_scale_rejected(self):
        with self.assertRaises(ValueError):
            euclidean_distance(
                (0.0, 0.0),
                (1.0, 1.0),
                coordinate_scales=(1.0, 0.0),
            )

    def test_scale_normalization(self):
        distance = euclidean_distance(
            (0.0, 0.0),
            (3.0, 4.0),
            coordinate_scales=(3.0, 4.0),
        )

        self.assertAlmostEqual(
            distance,
            math.sqrt(2.0),
        )

    def test_stochastic_sampling_reproducible(self):
        rng_a = random.Random(123)
        rng_b = random.Random(123)

        result_a = sample_kickback(
            self.trace,
            (0.0, 0.0),
            coordinate_scales=self.scales,
            rng=rng_a,
        )

        result_b = sample_kickback(
            self.trace,
            (0.0, 0.0),
            coordinate_scales=self.scales,
            rng=rng_b,
        )

        self.assertEqual(result_a, result_b)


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

    def test_simultaneous_flow_convention(self):
        """
        Les sorties simultanées ne peuvent pas emprunter au stock
        qui sera reçu pendant le même intervalle.

        L'environnement possède 1 unité mais tente d'en sortir 2.
        L'opération doit échouer sans modifier le ledger.
        """

        ledger = OpenLedger(
            organism=1.0,
            interface=0.0,
            environment=1.0,
        )

        before = ledger.values()

        with self.assertRaises(ValueError):
            ledger.advance(
                dt=1.0,
                flows={
                    ("organism", "interface"): 1.0,
                    ("environment", "organism"): 2.0,
                },
            )

        self.assertEqual(ledger.values(), before)

    def test_valid_simultaneous_transfers(self):
        ledger = OpenLedger(
            organism=3.0,
            interface=0.0,
            environment=2.0,
        )

        result = ledger.advance(
            dt=1.0,
            flows={
                ("organism", "interface"): 2.0,
                ("environment", "organism"): 2.0,
            },
        )

        self.assertAlmostEqual(
            result.compartment_values["organism"],
            3.0,
        )

        self.assertAlmostEqual(
            result.compartment_values["interface"],
            2.0,
        )

        self.assertAlmostEqual(
            result.compartment_values["environment"],
            0.0,
        )

        self.assertAlmostEqual(
            result.final_total,
            result.initial_total,
        )

    def test_negative_source_rejected(self):
        ledger = OpenLedger(1.0, 1.0, 1.0)

        with self.assertRaises(ValueError):
            ledger.advance(
                dt=1.0,
                flows={},
                sources={"organism": -1.0},
            )

    def test_negative_loss_rejected(self):
        ledger = OpenLedger(1.0, 1.0, 1.0)

        with self.assertRaises(ValueError):
            ledger.advance(
                dt=1.0,
                flows={},
                losses={"organism": -1.0},
            )

    def test_zero_dt(self):
        ledger = OpenLedger(1.0, 2.0, 3.0)

        result = ledger.advance(
            dt=0.0,
            flows={
                ("organism", "interface"): 100.0,
            },
        )

        self.assertAlmostEqual(result.final_total, 6.0)

    def test_very_small_and_large_rates(self):
        small = OpenLedger(1.0, 1.0, 1.0)

        result_small = small.advance(
            dt=1e-15,
            flows={
                ("organism", "interface"): 1e-15,
            },
        )

        self.assertTrue(math.isfinite(result_small.residual))

        large = OpenLedger(1e12, 1e12, 1e12)

        result_large = large.advance(
            dt=1.0,
            flows={
                ("organism", "interface"): 1e6,
            },
        )

        self.assertTrue(math.isfinite(result_large.final_total))

    def test_failed_operation_is_atomic(self):
        ledger = OpenLedger(1.0, 2.0, 3.0)
        before = ledger.values()

        with self.assertRaises(ValueError):
            ledger.advance(
                dt=1.0,
                flows={
                    ("organism", "interface"): 2.0,
                },
            )

        self.assertEqual(ledger.values(), before)


class TestWeightedGraph(unittest.TestCase):

    def test_asymmetric_edge_rejected(self):
        with self.assertRaises(ValueError):
            WeightedGraph(
                adjacency={
                    "A": {"B": 1.0},
                    "B": {"A": 2.0},
                }
            )

    def test_unknown_neighbor_rejected(self):
        with self.assertRaises(ValueError):
            WeightedGraph(
                adjacency={
                    "A": {"ghost": 1.0},
                }
            )

    def test_negative_weight_rejected(self):
        with self.assertRaises(ValueError):
            WeightedGraph(
                adjacency={
                    "A": {"B": -1.0},
                    "B": {"A": -1.0},
                }
            )

    def test_foreign_internal_key_rejected(self):
        with self.assertRaises(ValueError):
            WeightedGraph(
                adjacency={"A": {}},
                internal={
                    "A": 1.0,
                    "ghost": 2.0,
                },
            )

    def test_foreign_member_key_rejected(self):
        with self.assertRaises(ValueError):
            WeightedGraph(
                adjacency={"A": {}},
                members={
                    "A": ("A",),
                    "ghost": ("G",),
                },
            )

    def test_duplicate_members_rejected(self):
        with self.assertRaises(ValueError):
            WeightedGraph(
                adjacency={
                    "A": {},
                    "B": {},
                },
                members={
                    "A": ("X",),
                    "B": ("X",),
                },
            )

    def test_internal_weights_conserved(self):
        graph = WeightedGraph(
            adjacency={
                "A": {"B": 2.0},
                "B": {"A": 2.0},
            },
            internal={
                "A": 3.0,
                "B": 4.0,
            },
        )

        result = contract_graph(graph, target_nodes=1)
        reconstructed = reconstruct_with_history(result)

        self.assertLess(
            graph_reconstruction_error(graph, reconstructed),
            1e-10,
        )

    def test_invalid_history_detected(self):
        graph = WeightedGraph(
            adjacency={
                "A": {"B": 2.0},
                "B": {"A": 2.0},
            }
        )

        result = contract_graph(graph, target_nodes=1)
        result.history[0].cross_weight = 5.0

        with self.assertRaises(ArithmeticError):
            reconstruct_with_history(result)

    def test_non_mapping_internal_rejected(self):
        with self.assertRaises(ValueError):
            WeightedGraph(
                adjacency={"A": {}},
                internal=[],
            )

    def test_non_mapping_members_rejected(self):
        with self.assertRaises(ValueError):
            WeightedGraph(
                adjacency={"A": {}},
                members=[],
            )


class TestGraphContraction(unittest.TestCase):

    def setUp(self):
        self.graph = WeightedGraph(
            adjacency={
                "A": {
                    "B": 4.0,
                    "C": 1.0,
                    "D": 0.5,
                },
                "B": {
                    "A": 4.0,
                    "C": 2.0,
                    "D": 1.0,
                },
                "C": {
                    "A": 1.0,
                    "B": 2.0,
                    "D": 3.0,
                },
                "D": {
                    "A": 0.5,
                    "B": 1.0,
                    "C": 3.0,
                },
            }
        )

    def test_weight_conservation(self):
        result = contract_graph(
            self.graph,
            target_nodes=1,
        )

        self.assertTrue(
            close_scaled(
                result.coarse.total_weight,
                result.original_weight,
            )
        )

    def test_partition_conservation(self):
        result = contract_graph(
            self.graph,
            target_nodes=2,
        )

        self.assertTrue(
            result.coarse.validate_partition(
                result.original_nodes
            )
        )

    def test_exact_reconstruction(self):
        result = contract_graph(
            self.graph,
            target_nodes=1,
        )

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

        result = contract_graph(
            graph,
            target_nodes=1,
        )

        self.assertEqual(len(result.history), 0)

    def test_invalid_target_rejected(self):
        with self.assertRaises(ValueError):
            contract_graph(
                self.graph,
                target_nodes=0,
            )


class TestInformationMutual(unittest.TestCase):

    def test_independent_distribution(self):
        joint = {
            ("0", "0"): 0.25,
            ("0", "1"): 0.25,
            ("1", "0"): 0.25,
            ("1", "1"): 0.25,
        }

        self.assertAlmostEqual(
            mutual_information(joint),
            0.0,
        )

    def test_correlated_distribution(self):
        joint = {
            ("0", "0"): 0.5,
            ("0", "1"): 0.0,
            ("1", "0"): 0.0,
            ("1", "1"): 0.5,
        }

        self.assertAlmostEqual(
            mutual_information(joint),
            1.0,
        )

    def test_reference_distribution(self):
        joint = {
            ("0", "0"): 0.4,
            ("0", "1"): 0.1,
            ("1", "0"): 0.1,
            ("1", "1"): 0.4,
        }

        self.assertAlmostEqual(
            mutual_information(joint),
            0.2780719051,
            places=9,
        )

    def test_invalid_normalization_rejected(self):
        joint = {
            ("0", "0"): 0.3,
            ("0", "1"): 0.3,
            ("1", "0"): 0.3,
            ("1", "1"): 0.3,
        }

        with self.assertRaises(ValueError):
            mutual_information(joint)

    def test_nonfinite_probability_rejected(self):
        joint = {
            ("0", "0"): float("nan"),
            ("0", "1"): 0.0,
            ("1", "0"): 0.0,
            ("1", "1"): 1.0,
        }

        with self.assertRaises(ValueError):
            mutual_information(joint)


class TestInformationGeometry(unittest.TestCase):

    def test_one_dimensional_spd(self):
        metric = [[4.0]]

        self.assertAlmostEqual(
            riemannian_volume_element(metric),
            2.0,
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

    def test_reference_metric(self):
        metric = [
            [2.0, 0.25],
            [0.25, 1.5],
        ]

        self.assertAlmostEqual(
            riemannian_volume_element(metric),
            math.sqrt(2.9375),
        )

    def test_non_spd_rejected(self):
        metric = [
            [1.0, 2.0],
            [2.0, 1.0],
        ]

        with self.assertRaises(ValueError):
            riemannian_volume_element(metric)

    def test_near_singular_spd(self):
        metric = [
            [1.0, 0.0],
            [0.0, 1e-14],
        ]

        value = riemannian_volume_element(metric)

        self.assertGreater(value, 0.0)
        self.assertTrue(math.isfinite(value))

    def test_symmetric_within_tolerance(self):
        metric = [
            [2.0, 0.5],
            [0.50000000001, 2.0],
        ]

        value = riemannian_volume_element(metric)

        self.assertGreater(value, 0.0)

    def test_large_spd_matrix(self):
        metric = [
            [1e6, 0.0, 0.0],
            [0.0, 2e6, 0.0],
            [0.0, 0.0, 3e6],
        ]

        value = riemannian_volume_element(metric)

        self.assertTrue(math.isfinite(value))
        self.assertGreater(value, 0.0)


class TestReferenceAudit(unittest.TestCase):

    def test_reference_audit(self):
        audit = run_reference_audit()

        self.assertAlmostEqual(
            audit.ledger_residual,
            0.0,
            places=10,
        )

        self.assertAlmostEqual(
            audit.graph_weight_residual,
            0.0,
            places=10,
        )

        self.assertLess(
            audit.reconstruction_error,
            1e-10,
        )

        self.assertAlmostEqual(
            audit.mutual_information_bits,
            0.2780719051,
            places=9,
        )

        self.assertAlmostEqual(
            audit.relational_volume,
            math.sqrt(2.9375),
            places=10,
        )


# ============================================================
# 13. EXÉCUTION DES TESTS
# ============================================================

def run_tests() -> bool:
    """
    Utilise le module actuellement chargé.

    Fonctionne aussi lorsque le fichier est importé sous
    un nom qualifié dans un paquetage.
    """

    module = sys.modules[__name__]

    suite = unittest.defaultTestLoader.loadTestsFromModule(
        module
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    return result.wasSuccessful()


# ============================================================
# 14. RAPPORT
# ============================================================

def print_report() -> None:

    audit = run_reference_audit()

    print("=" * 72)
    print("BIOFIELD MODEL — INTEGRATED RELATIONAL ENGINE")
    print("Axiomes Base Labs — Xioranne Lessard")
    print("=" * 72)

    print("\nREFERENCE AUDIT")

    for name, value in audit.as_dict().items():
        print(f"{name:34s}: {value:.12g}")

    print("\nMODEL CONVENTIONS")
    print("- Ledger : flux simultanés, sorties limitées au stock initial.")
    print("- Ledger : les entrées simultanées ne financent pas les sorties.")
    print("- Ledger : validation atomique avant mutation.")
    print("- Possible : contrainte de l'accessibilité effective.")
    print("- MemoryTrace.integrated : champ descriptif.")
    print("- Kickback : probabilité déterministe.")
    print("- Kickback : coordonnées normalisées par échelles explicites.")
    print("- Sampling : opération stochastique séparée.")
    print("- Graph : contraction et reconstruction historiques.")
    print("- Geometry : métrique symétrique définie positive.")

    print("\nSCIENTIFIC LIMITS")
    print("- Données de démonstration synthétiques.")
    print("- Aucun résultat biologique n'est inféré.")
    print("- Aucune présence phénoménologique n'est calculée.")
    print("- Le kickback n'établit aucun signal extracérébral.")
    print("- Le volume riemannien dépend de la métrique et")
    print("  des coordonnées définies pour le domaine étudié.")

    print("=" * 72)


# ============================================================
# 15. CLI
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description="BIOFIELD Integrated Relational Engine"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run integrated unit tests",
    )

    parser.add_argument(
        "--report",
        action="store_true",
        help="Run reference audit report",
    )

    args = parser.parse_args()

    if args.test:
        return 0 if run_tests() else 1

    if args.report:
        print_report()
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
