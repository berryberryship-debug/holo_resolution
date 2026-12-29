
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
HCT / EHC — Holonymic Contraction and Falsifiability Audit

Xioranne Lessard — Axioms Base Labs

Module exploratoire autonome.

Composantes :
- télémétrie et validation des entrées ;
- graphe holonymique ;
- volumétrie intermodale ;
- contraction et kickback ;
- critères falsifiables Q1, Q2, Q3 ;
- concordance inter-évaluateurs ICC(2,1) ;
- audit attentionnel ;
- persistance Vietoris–Rips H0/H1 ;
- tests unitaires intégrés.

Dépendances : bibliothèque standard Python uniquement.

Limites :
Les sorties sont des résultats numériques de modèles.
Elles ne constituent ni une mesure de conscience,
ni une validation biologique ou ontologique de BIOFIELD.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import unittest

from dataclasses import dataclass, asdict
from itertools import combinations
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


EPS = 1e-12


# ============================================================
# VALIDATION NUMÉRIQUE
# ============================================================

def finite_number(value: Any, name: str = "value") -> float:
    """Convertit en float et rejette NaN et infini."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} doit être numérique.") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def positive(value: Any, name: str = "value") -> float:
    result = finite_number(value, name)

    if result <= 0:
        raise ValueError(f"{name} doit être strictement positif.")

    return result


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Une série vide ne possède pas de moyenne.")
    return statistics.fmean(values)


def safe_ratio(a: float, b: float) -> Optional[float]:
    if abs(b) <= EPS:
        return None
    return a / b


# ============================================================
# TÉLÉMÉTRIE
# ============================================================

@dataclass(frozen=True)
class Telemetry:
    timestamp: float
    values: Dict[str, float]
    source: str = "synthetic"

    def validate(self) -> None:
        finite_number(self.timestamp, "timestamp")

        if not self.values:
            raise ValueError("La télémétrie ne peut être vide.")

        for key, value in self.values.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Nom de variable invalide.")
            finite_number(value, key)


def validate_telemetry(
    records: Sequence[Telemetry],
) -> List[Telemetry]:

    if len(records) < 2:
        raise ValueError("Au moins deux observations sont nécessaires.")

    validated = list(records)

    for record in validated:
        record.validate()

    timestamps = [r.timestamp for r in validated]

    if any(
        timestamps[i] >= timestamps[i + 1]
        for i in range(len(timestamps) - 1)
    ):
        raise ValueError("Les timestamps doivent être strictement croissants.")

    common = set(validated[0].values)

    for record in validated[1:]:
        if set(record.values) != common:
            raise ValueError("Les variables doivent être identiques.")

    return validated


# ============================================================
# GRAPHE HOLONYMIQUE
# ============================================================

@dataclass
class HolonymicGraph:
    nodes: List[str]
    edges: List[Tuple[str, str]]

    def validate(self) -> None:
        if len(self.nodes) != len(set(self.nodes)):
            raise ValueError("Les nœuds doivent être uniques.")

        node_set = set(self.nodes)

        for a, b in self.edges:
            if a not in node_set or b not in node_set:
                raise ValueError("Une arête référence un nœud inconnu.")
            if a == b:
                raise ValueError("Les boucles réflexives sont interdites.")

    def adjacency(self) -> Dict[str, set]:
        self.validate()

        graph = {node: set() for node in self.nodes}

        for a, b in self.edges:
            graph[a].add(b)
            graph[b].add(a)

        return graph

    def components(self) -> List[List[str]]:
        graph = self.adjacency()
        unseen = set(self.nodes)
        result = []

        while unseen:
            start = next(iter(unseen))
            stack = [start]
            component = []
            unseen.remove(start)

            while stack:
                node = stack.pop()
                component.append(node)

                for neighbor in graph[node]:
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        stack.append(neighbor)

            result.append(component)

        return result

    def density(self) -> float:
        n = len(self.nodes)

        if n < 2:
            return 0.0

        possible = n * (n - 1) / 2
        actual = len({
            tuple(sorted(edge))
            for edge in self.edges
        })

        return actual / possible

    def degree_mean(self) -> float:
        if not self.nodes:
            return 0.0

        graph = self.adjacency()

        return mean([
            float(len(graph[node]))
            for node in self.nodes
        ])


# ============================================================
# VOLUMÉTRIE INTERMODALE
# ============================================================

def normalized_weights(
    weights: Sequence[float],
) -> List[float]:

    if not weights:
        raise ValueError("Les poids ne peuvent être vides.")

    values = [positive(w, "weight") for w in weights]
    total = sum(values)

    if total <= EPS:
        raise ValueError("Somme des poids nulle.")

    return [w / total for w in values]


def effective_volume(
    probabilities: Sequence[float],
    cell_volumes: Sequence[float],
) -> float:
    """
    V_P = 1 / sum(p_k² / ΔV_k)

    Les probabilités sont normalisées.
    Les volumes doivent être strictement positifs.
    """

    if len(probabilities) != len(cell_volumes):
        raise ValueError("Dimensions incompatibles.")

    p = normalized_weights(probabilities)
    volumes = [positive(v, "cell_volume") for v in cell_volumes]

    denominator = sum(
        (pk * pk) / volume
        for pk, volume in zip(p, volumes)
    )

    if denominator <= EPS:
        raise ValueError("Dénominateur volumétrique nul.")

    return 1.0 / denominator


def intermodal_profile(
    modalities: Dict[str, Sequence[float]],
) -> Dict[str, Any]:

    if not modalities:
        raise ValueError("Aucune modalité fournie.")

    output = {}

    for name, values in modalities.items():
        if not values:
            raise ValueError(f"Modalité vide : {name}")

        clean = [
            finite_number(v, name)
            for v in values
        ]

        output[name] = {
            "mean": mean(clean),
            "variance": statistics.pvariance(clean),
            "samples": len(clean),
        }

    return output


# ============================================================
# CONTRACTION ET KICKBACK
# ============================================================

def contraction_ratio(
    initial_distance: float,
    final_distance: float,
) -> float:

    initial = positive(initial_distance, "initial_distance")
    final = finite_number(final_distance, "final_distance")

    if final < 0:
        raise ValueError("La distance finale ne peut être négative.")

    return final / initial


def kickback_score(
    baseline: float,
    perturbed: float,
    recovered: float,
) -> float:
    """
    Score de récupération relatif.

    1 = retour à la valeur initiale.
    0 = aucune récupération depuis la perturbation.
    """

    baseline = finite_number(baseline, "baseline")
    perturbed = finite_number(perturbed, "perturbed")
    recovered = finite_number(recovered, "recovered")

    disturbance = abs(baseline - perturbed)

    if disturbance <= EPS:
        return 1.0 if abs(recovered - baseline) <= EPS else 0.0

    score = 1.0 - abs(recovered - baseline) / disturbance

    return max(0.0, min(1.0, score))


# ============================================================
# CRITÈRES FALSIFIABLES Q1 / Q2 / Q3
# ============================================================

@dataclass
class CriterionResult:
    name: str
    value: Optional[float]
    threshold: float
    passed: bool
    interpretation: str


def evaluate_q1(
    initial_distance: float,
    final_distance: float,
    maximum_ratio: float = 1.0,
) -> CriterionResult:

    ratio = contraction_ratio(
        initial_distance,
        final_distance,
    )

    threshold = positive(maximum_ratio, "maximum_ratio")

    return CriterionResult(
        name="Q1_contraction",
        value=ratio,
        threshold=threshold,
        passed=ratio <= threshold,
        interpretation="Rapport des distances finales et initiales.",
    )


def evaluate_q2(
    recovery: float,
    minimum_recovery: float = 0.5,
) -> CriterionResult:

    value = finite_number(recovery, "recovery")
    threshold = finite_number(minimum_recovery, "minimum_recovery")

    if not 0 <= value <= 1:
        raise ValueError("La récupération doit être comprise entre 0 et 1.")

    if not 0 <= threshold <= 1:
        raise ValueError("Le seuil Q2 doit être compris entre 0 et 1.")

    return CriterionResult(
        name="Q2_recovery",
        value=value,
        threshold=threshold,
        passed=value >= threshold,
        interpretation="Fraction de récupération après perturbation.",
    )


def evaluate_q3(
    observed: float,
    reference: float,
    tolerance: float = 0.1,
) -> CriterionResult:

    observed = finite_number(observed, "observed")
    reference = finite_number(reference, "reference")
    tolerance = positive(tolerance, "tolerance")

    error = abs(observed - reference)
    passed = error <= tolerance

    return CriterionResult(
        name="Q3_reference_deviation",
        value=error,
        threshold=tolerance,
        passed=passed,
        interpretation="Écart absolu à la référence définie.",
    )


# ============================================================
# ICC(2,1) — ACCORD ABSOLU
# ============================================================

def icc_2_1(
    ratings: Sequence[Sequence[float]],
) -> float:
    """
    ICC(2,1), modèle à deux facteurs aléatoires,
    accord absolu, mesure unique.

    Convention :
    lignes = évaluateurs / réplicats
    colonnes = cibles.

    Formule :
    (MS_targets - MS_error) /
    (
        MS_targets
        + (n_targets - 1) * MS_error
        + n_targets * (MS_raters - MS_error) / n_raters
    )
    """

    if len(ratings) < 2:
        raise ValueError("Deux évaluateurs au minimum.")

    matrix = [
        [finite_number(x, "rating") for x in row]
        for row in ratings
    ]

    n_raters = len(matrix)
    n_targets = len(matrix[0])

    if n_targets < 2:
        raise ValueError("Deux cibles au minimum.")

    if any(len(row) != n_targets for row in matrix):
        raise ValueError("La matrice doit être rectangulaire.")

    grand_mean = mean([
        x for row in matrix for x in row
    ])

    row_means = [
        mean(row)
        for row in matrix
    ]

    column_means = [
        mean([
            matrix[i][j]
            for i in range(n_raters)
        ])
        for j in range(n_targets)
    ]

    ss_rows = n_targets * sum(
        (value - grand_mean) ** 2
        for value in row_means
    )

    ss_columns = n_raters * sum(
        (value - grand_mean) ** 2
        for value in column_means
    )

    ss_total = sum(
        (matrix[i][j] - grand_mean) ** 2
        for i in range(n_raters)
        for j in range(n_targets)
    )

    ss_error = ss_total - ss_rows - ss_columns

    # Protection contre les petites erreurs d'arrondi.
    if ss_error < 0 and abs(ss_error) < 1e-9:
        ss_error = 0.0

    if ss_error < 0:
        raise ArithmeticError("Somme des carrés résiduelle négative.")

    ms_rows = ss_rows / (n_raters - 1)
    ms_columns = ss_columns / (n_targets - 1)

    ms_error = ss_error / (
        (n_raters - 1) * (n_targets - 1)
    )

    numerator = ms_columns - ms_error

    denominator = (
        ms_columns
        + (n_targets - 1) * ms_error
        + n_targets * (ms_rows - ms_error) / n_raters
    )

    if abs(denominator) <= EPS:
        raise ValueError("ICC indéfini : variance totale nulle.")

    return numerator / denominator


# ============================================================
# AUDIT ATTENTIONNEL
# ============================================================

def attention_continuity(
    signal: Sequence[float],
    threshold: float,
) -> Dict[str, float]:

    if not signal:
        raise ValueError("Signal attentionnel vide.")

    values = [
        finite_number(x, "attention_signal")
        for x in signal
    ]

    threshold = finite_number(threshold, "threshold")

    active = [x >= threshold for x in values]
    active_count = sum(active)

    transitions = sum(
        active[i] != active[i - 1]
        for i in range(1, len(active))
    )

    longest = 0
    current = 0

    for state in active:
        if state:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return {
        "active_fraction": active_count / len(active),
        "transition_count": float(transitions),
        "longest_active_run": float(longest),
        "sample_count": float(len(active)),
    }


# ============================================================
# PERSISTANCE VIETORIS–RIPS H0 / H1
# Réduction de la matrice des frontières sur F2.
# Jusqu'aux triangles : H0 et H1 uniquement.
# ============================================================

Simplex = Tuple[int, ...]


def euclidean_distance(
    a: Sequence[float],
    b: Sequence[float],
) -> float:

    if len(a) != len(b) or not a:
        raise ValueError("Coordonnées incompatibles.")

    return math.sqrt(sum(
        (finite_number(x) - finite_number(y)) ** 2
        for x, y in zip(a, b)
    ))


def simplex_boundary(simplex: Simplex) -> List[Simplex]:
    return [
        simplex[:i] + simplex[i + 1:]
        for i in range(len(simplex))
    ]


def persistent_homology_h0_h1(
    points: Sequence[Sequence[float]],
    max_radius: Optional[float] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Vietoris–Rips jusqu'aux triangles.
    Calcul sur le corps F2.

    H0 : composantes.
    H1 : cycles.

    Les intervalles vivants au cutoff sont explicitement
    indiqués comme alive_at_cutoff.
    """

    if len(points) < 2:
        raise ValueError("Au moins deux points sont nécessaires.")

    clean_points = []

    for point in points:
        if not point:
            raise ValueError("Coordonnée vide.")
        clean_points.append([
            finite_number(x, "coordinate")
            for x in point
        ])

    dimension = len(clean_points[0])

    if any(len(p) != dimension for p in clean_points):
        raise ValueError("Dimensions des points incompatibles.")

    n = len(clean_points)

    distances = {}

    for i, j in combinations(range(n), 2):
        distances[(i, j)] = euclidean_distance(
            clean_points[i],
            clean_points[j],
        )

    if max_radius is None:
        cutoff = max(distances.values(), default=0.0)
    else:
        cutoff = finite_number(max_radius, "max_radius")

        if cutoff < 0:
            raise ValueError("Le cutoff ne peut être négatif.")

    simplices = []

    # Sommets.
    for i in range(n):
        simplices.append((0.0, (i,)))

    # Arêtes.
    for (i, j), distance in distances.items():
        if distance <= cutoff:
            simplices.append((distance, (i, j)))

    # Triangles.
    for i, j, k in combinations(range(n), 3):
        d = max(
            distances[(i, j)],
            distances[(i, k)],
            distances[(j, k)],
        )

        if d <= cutoff:
            simplices.append((d, (i, j, k)))

    # Ordre filtration : dimension croissante en cas d'égalité.
    simplices.sort(
        key=lambda item: (
            item[0],
            len(item[1]),
            item[1],
        )
    )

    index = {
        simplex: i
        for i, (_, simplex) in enumerate(simplices)
    }

    reduced_columns = {}
    pivot_to_column = {}
    births = {}
    paired_births = set()

    for column_index, (birth_time, simplex) in enumerate(simplices):

        dimension_simplex = len(simplex) - 1

        if dimension_simplex == 0:
            births[column_index] = {
                "dimension": 0,
                "birth": birth_time,
                "simplex": simplex,
            }
            reduced_columns[column_index] = set()
            continue

        boundary = {
            index[face]
            for face in simplex_boundary(simplex)
        }

        column = set(boundary)

        while column:
            pivot = max(column)

            if pivot not in pivot_to_column:
                break

            previous = reduced_columns[pivot_to_column[pivot]]
            column.symmetric_difference_update(previous)

        reduced_columns[column_index] = column

        if column:
            pivot = max(column)
            pivot_to_column[pivot] = column_index

            if pivot in births:
                paired_births.add(pivot)

                births[pivot]["death"] = birth_time
                births[pivot]["death_simplex"] = simplex

    h0 = []
    h1 = []

    for birth_index, data in births.items():

        dimension_birth = data["dimension"]

        if dimension_birth not in (0, 1):
            continue

        death = data.get("death")

        interval = {
            "birth": data["birth"],
            "death": death,
            "alive_at_cutoff": death is None,
            "birth_simplex": data["simplex"],
        }

        if death is not None:
            interval["persistence"] = max(
                0.0,
                death - data["birth"],
            )
        else:
            interval["persistence"] = None

        if dimension_birth == 0:
            h0.append(interval)
        else:
            h1.append(interval)

    return {
        "H0": h0,
        "H1": h1,
        "cutoff": cutoff,
        "point_count": n,
        "simplex_count": len(simplices),
        "method": "Vietoris-Rips over F2, triangles included",
    }


# ============================================================
# AUDIT GLOBAL
# ============================================================

def run_audit() -> Dict[str, Any]:

    telemetry = [
        Telemetry(0.0, {"V": 0.8, "A": 0.7, "K": 0.6}),
        Telemetry(1.0, {"V": 0.7, "A": 0.8, "K": 0.65}),
        Telemetry(2.0, {"V": 0.75, "A": 0.78, "K": 0.7}),
    ]

    validate_telemetry(telemetry)

    graph = HolonymicGraph(
        nodes=["A", "B", "C", "D"],
        edges=[
            ("A", "B"),
            ("B", "C"),
            ("C", "D"),
            ("D", "A"),
        ],
    )

    volume = effective_volume(
        [0.4, 0.35, 0.25],
        [1.0, 1.0, 1.0],
    )

    q1 = evaluate_q1(1.0, 0.65)
    recovery = kickback_score(1.0, 0.2, 0.85)
    q2 = evaluate_q2(recovery)
    q3 = evaluate_q3(0.92, 1.0, 0.1)

    icc = icc_2_1([
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
    ])

    attention = attention_continuity(
        [0.2, 0.8, 0.9, 0.7, 0.1, 0.8],
        threshold=0.5,
    )

    topology = persistent_homology_h0_h1([
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
    ])

    return {
        "module": "BIOFIELD HCT/EHC",
        "status": "exploratory_audit",
        "telemetry": {
            "observations": len(telemetry),
            "variables": list(telemetry[0].values),
        },
        "holonymic_graph": {
            "components": graph.components(),
            "density": graph.density(),
            "mean_degree": graph.degree_mean(),
        },
        "intermodal_volume": volume,
        "criteria": [
            asdict(q1),
            asdict(q2),
            asdict(q3),
        ],
        "kickback": recovery,
        "icc_2_1": icc,
        "attention": attention,
        "topology": topology,
        "scientific_limit": (
            "Résultats numériques exploratoires. "
            "Aucune validation biologique ou mesure de conscience."
        ),
    }


# ============================================================
# TESTS UNITAIRES
# ============================================================

class TestBiofieldHCT(unittest.TestCase):

    def test_01_finite_number(self):
        self.assertEqual(finite_number(2), 2.0)

    def test_02_reject_nan(self):
        with self.assertRaises(ValueError):
            finite_number(float("nan"))

    def test_03_telemetry_valid(self):
        records = [
            Telemetry(0, {"x": 1}),
            Telemetry(1, {"x": 2}),
        ]
        self.assertEqual(len(validate_telemetry(records)), 2)

    def test_04_telemetry_reject_time_order(self):
        records = [
            Telemetry(1, {"x": 1}),
            Telemetry(0, {"x": 2}),
        ]
        with self.assertRaises(ValueError):
            validate_telemetry(records)

    def test_05_graph_components(self):
        graph = HolonymicGraph(
            ["A", "B", "C"],
            [("A", "B")],
        )
        self.assertEqual(len(graph.components()), 2)

    def test_06_graph_density(self):
        graph = HolonymicGraph(
            ["A", "B", "C"],
            [("A", "B"), ("B", "C"), ("A", "C")],
        )
        self.assertAlmostEqual(graph.density(), 1.0)

    def test_07_weights(self):
        weights = normalized_weights([2, 2])
        self.assertAlmostEqual(sum(weights), 1.0)

    def test_08_effective_volume(self):
        value = effective_volume([0.5, 0.5], [1, 1])
        self.assertAlmostEqual(value, 2.0)

    def test_09_contraction(self):
        self.assertAlmostEqual(contraction_ratio(2, 1), 0.5)

    def test_10_kickback(self):
        value = kickback_score(1, 0, 1)
        self.assertAlmostEqual(value, 1.0)

    def test_11_q1(self):
        result = evaluate_q1(1, 0.5)
        self.assertTrue(result.passed)

    def test_12_q2(self):
        result = evaluate_q2(0.8, 0.5)
        self.assertTrue(result.passed)

    def test_13_icc_perfect_agreement(self):
        ratings = [
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 2, 3, 4],
        ]
        self.assertAlmostEqual(icc_2_1(ratings), 1.0)

    def test_14_attention(self):
        result = attention_continuity(
            [0.1, 0.9, 0.8, 0.1],
            0.5,
        )
        self.assertAlmostEqual(result["active_fraction"], 0.5)


# ============================================================
# INTERFACE CLI
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description="BIOFIELD HCT/EHC — audit exploratoire"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Exécute les tests unitaires.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Affiche le rapport JSON.",
    )

    args = parser.parse_args()

    if args.test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(
            TestBiofieldHCT
        )

        result = unittest.TextTestRunner(
            verbosity=2
        ).run(suite)

        return 0 if result.wasSuccessful() else 1

    report = run_audit()

    if args.json:
        print(json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ))
    else:
        print("BIOFIELD HCT/EHC — AUDIT")
        print("=" * 48)
        print(json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ))

    return 0


if __name__ == "__main__":
    sys.exit(main())
