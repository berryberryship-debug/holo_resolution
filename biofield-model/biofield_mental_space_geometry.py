#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
Mental Space Geometry and Volumetric Engine
Version 1.2

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Moteur géométrique autonome de l'espace mental configuratif,
complémentaire au volet biologique de BIOFIELD MODEL.

Les données synthétiques de démonstration ne constituent pas
des observations physiologiques ni une mesure de la conscience.

Dépendances : bibliothèque standard Python uniquement.

Changements depuis la v1.0 :
  - seuil de définie-positivité relatif à l'échelle de la métrique ;
  - tolérance de symétrie relative, puis symétrisation ;
  - volume calculé par Cholesky ;
  - volume nul ou non fini refusé avec un message clair.
"""

from __future__ import annotations

import math
import random
import unittest

from dataclasses import dataclass
from typing import Tuple


VERSION = "1.2"
SYMMETRY_RTOL = 1e-10
PIVOT_RTOL = 1e-14
MODEL = "BIOFIELD MODEL"
MODULE = "MENTAL SPACE GEOMETRY"


class GeometryError(ValueError):
    """Erreur de définition géométrique."""


class NonEstimableError(ValueError):
    """Configuration non estimable."""


@dataclass(frozen=True)
class ConfigurationCell:
    probability: float
    widths: Tuple[float, ...]
    metric: Tuple[Tuple[float, ...], ...]


@dataclass(frozen=True)
class CellResult:
    probability: float
    geometric_volume: float
    information_density: float


@dataclass(frozen=True)
class GeometryResult:
    dimension: int
    cell_count: int
    geometric_volume: float
    effective_volume: float
    entropy_bits: float
    normalized_probabilities: Tuple[float, ...]
    cells: Tuple[CellResult, ...]
    estimable: bool
    synthetic: bool


def determinant(matrix):
    """Déterminant par élimination de Gauss."""

    n = len(matrix)
    if n == 0:
        raise GeometryError("Matrice vide.")
    if any(len(row) != n for row in matrix):
        raise GeometryError("La matrice doit être carrée.")

    a = [list(map(float, row)) for row in matrix]
    det = 1.0

    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(a[r][i]))
        if a[pivot][i] == 0.0:
            return 0.0
        if pivot != i:
            a[pivot], a[i] = a[i], a[pivot]
            det *= -1.0

        value = a[i][i]
        det *= value

        for r in range(i + 1, n):
            factor = a[r][i] / value
            for c in range(i + 1, n):
                a[r][c] -= factor * a[i][c]

    return det


def cholesky_factor(metric):
    """Valide la métrique et retourne son facteur de Cholesky."""

    n = len(metric)
    if n == 0:
        raise GeometryError("Métrique vide.")
    if any(len(row) != n for row in metric):
        raise GeometryError("Métrique non carrée.")

    a = [[float(x) for x in row] for row in metric]

    if not all(math.isfinite(x) for row in a for x in row):
        raise GeometryError("Valeur métrique non finie.")
    if any(a[i][i] <= 0 for i in range(n)):
        raise GeometryError("Métrique non définie-positive.")

    for i in range(n):
        for j in range(i):
            scale = math.sqrt(a[i][i]) * math.sqrt(a[j][j])
            if abs(a[i][j] - a[j][i]) > SYMMETRY_RTOL * scale:
                raise GeometryError("Métrique non symétrique.")
            a[i][j] = a[j][i] = 0.5 * a[i][j] + 0.5 * a[j][i]

    lower = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1):
            value = a[i][j] - math.fsum(
                lower[i][k] * lower[j][k] for k in range(j)
            )
            if i == j:
                if not value > PIVOT_RTOL * a[i][i]:
                    raise GeometryError(
                        "Métrique non définie-positive."
                    )
                lower[i][j] = math.sqrt(value)
            else:
                lower[i][j] = value / lower[j][j]

    return lower


def validate_metric(metric):
    """Vérifie la symétrie et la définie-positivité."""

    cholesky_factor(metric)
    return True


def metric_volume(metric, widths):
    """Volume riemannien local : sqrt(det(G)) * produit des largeurs."""

    lower = cholesky_factor(metric)

    if len(widths) != len(lower):
        raise GeometryError(
            "Dimensions incompatibles entre métrique et cellule."
        )

    for width in widths:
        if not math.isfinite(width) or width <= 0:
            raise GeometryError(
                "Chaque largeur doit être strictement positive."
            )

    volume = math.prod(
        lower[i][i] * widths[i] for i in range(len(widths))
    )
    if not math.isfinite(volume) or volume <= 0:
        raise GeometryError("Volume hors des limites numériques.")

    return volume


def normalize_probabilities(values):
    """Normalise une suite de poids positifs ou nuls."""

    values = tuple(float(x) for x in values)
    if not values:
        raise NonEstimableError("Distribution vide.")

    for value in values:
        if not math.isfinite(value) or value < 0:
            raise NonEstimableError("Poids probabiliste invalide.")

    total = math.fsum(values)
    if total <= 0:
        raise NonEstimableError("Masse probabiliste totale nulle.")

    return tuple(x / total for x in values)


def shannon_entropy(probabilities):
    """Entropie discrète de Shannon en bits."""

    return -math.fsum(
        p * math.log2(p) for p in probabilities if p > 0
    )


def compute_geometry(cells, synthetic=False):
    """
    Calcule :
      V_G = somme_k DeltaV_k
      V_P = 1 / somme_k(p_k**2 / DeltaV_k)
      H   = -somme_k p_k log2(p_k)

    Les poids bruts sont normalisés avant le calcul.
    """

    cells = tuple(cells)
    if not cells:
        raise NonEstimableError("Aucune cellule configurative.")

    dimension = len(cells[0].widths)
    if dimension == 0:
        raise GeometryError("Dimension nulle.")

    raw_probabilities = []
    volumes = []

    for cell in cells:
        if len(cell.widths) != dimension:
            raise GeometryError("Dimensions hétérogènes.")

        volume = metric_volume(cell.metric, cell.widths)

        if not math.isfinite(cell.probability) or cell.probability < 0:
            raise NonEstimableError("Poids probabiliste invalide.")

        raw_probabilities.append(cell.probability)
        volumes.append(volume)

    probabilities = normalize_probabilities(raw_probabilities)
    geometric_volume = math.fsum(volumes)

    denominator = math.fsum(
        (p * p) / volume
        for p, volume in zip(probabilities, volumes)
    )
    if denominator <= 0:
        raise NonEstimableError(
            "Volume informationnel non estimable."
        )

    effective_volume = 1.0 / denominator
    entropy = shannon_entropy(probabilities)

    cell_results = tuple(
        CellResult(
            probability=p,
            geometric_volume=v,
            information_density=p / v,
        )
        for p, v in zip(probabilities, volumes)
    )

    return GeometryResult(
        dimension=dimension,
        cell_count=len(cells),
        geometric_volume=geometric_volume,
        effective_volume=effective_volume,
        entropy_bits=entropy,
        normalized_probabilities=probabilities,
        cells=cell_results,
        estimable=True,
        synthetic=bool(synthetic),
    )


def generate_synthetic_space(grid_size=5, dimension=2, seed=20261222):
    """Construit un espace configuratif synthétique reproductible."""

    if grid_size < 2:
        raise ValueError("grid_size doit être >= 2.")
    if dimension < 1:
        raise ValueError("dimension doit être >= 1.")

    rng = random.Random(seed)
    cells = []
    total = grid_size ** dimension

    for index in range(total):
        coordinates = []
        remainder = index

        for _ in range(dimension):
            coordinates.append(remainder % grid_size)
            remainder //= grid_size

        normalized = [(x + 0.5) / grid_size for x in coordinates]

        distance_a = math.fsum((x - 0.30) ** 2 for x in normalized)
        distance_b = math.fsum((x - 0.72) ** 2 for x in normalized)

        weight_a = math.exp(-distance_a / 0.045)
        weight_b = math.exp(-distance_b / 0.075)
        probability = (weight_a + 0.65 * weight_b)
        probability *= 1.0 + 0.02 * rng.random()

        local_scale = 1.0 + 0.25 * math.fsum(
            x * x for x in normalized
        )

        metric = tuple(
            tuple(
                local_scale if i == j else 0.0
                for j in range(dimension)
            )
            for i in range(dimension)
        )
        widths = tuple(1.0 / grid_size for _ in range(dimension))

        cells.append(
            ConfigurationCell(
                probability=probability,
                widths=widths,
                metric=metric,
            )
        )

    return tuple(cells)


def run_demo():
    cells = generate_synthetic_space(
        grid_size=5,
        dimension=2,
        seed=20261222,
    )
    result = compute_geometry(cells, synthetic=True)

    print("=" * 58)
    print(MODEL, "-", MODULE)
    print("Version :", VERSION)
    print("=" * 58)
    print("Nature des données : SYNTHÉTIQUES")
    print("Dimension :", result.dimension)
    print("Nombre de cellules :", result.cell_count)
    print("Volume géométrique V_G :", f"{result.geometric_volume:.12f}")
    print("Volume informationnel V_P :", f"{result.effective_volume:.12f}")
    print("Entropie H (bits) :", f"{result.entropy_bits:.12f}")
    print("Estimable :", result.estimable)
    print("=" * 58)
    return result


class TestMentalSpaceGeometry(unittest.TestCase):

    def test_identity_metric_volume(self):
        metric = ((1.0, 0.0), (0.0, 1.0))
        self.assertAlmostEqual(metric_volume(metric, (2.0, 3.0)), 6.0)

    def test_metric_determinant(self):
        metric = ((2.0, 0.0), (0.0, 3.0))
        self.assertAlmostEqual(determinant(metric), 6.0)

    def test_non_positive_metric_rejected(self):
        metric = ((1.0, 0.0), (0.0, -1.0))
        with self.assertRaises(GeometryError):
            validate_metric(metric)

    def test_probability_normalization(self):
        p = normalize_probabilities((2.0, 3.0, 5.0))
        self.assertAlmostEqual(math.fsum(p), 1.0)

    def test_uniform_distribution(self):
        metric = ((1.0,),)
        cells = [
            ConfigurationCell(1.0, (1.0,), metric)
            for _ in range(4)
        ]
        result = compute_geometry(cells)
        self.assertAlmostEqual(result.effective_volume, 4.0)

    def test_effective_volume_bounded(self):
        result = compute_geometry(
            generate_synthetic_space(grid_size=4, dimension=2)
        )
        self.assertGreater(result.effective_volume, 0)
        self.assertLessEqual(
            result.effective_volume,
            result.geometric_volume + 1e-10,
        )

    def test_subdivision_invariance(self):
        metric = ((1.0,),)
        original = [
            ConfigurationCell(0.4, (2.0,), metric),
            ConfigurationCell(0.6, (3.0,), metric),
        ]
        subdivided = [
            ConfigurationCell(0.2, (1.0,), metric),
            ConfigurationCell(0.2, (1.0,), metric),
            ConfigurationCell(0.6, (3.0,), metric),
        ]
        a = compute_geometry(original)
        b = compute_geometry(subdivided)
        self.assertAlmostEqual(a.effective_volume, b.effective_volume)

    def test_entropy_nonnegative(self):
        self.assertGreaterEqual(
            shannon_entropy((0.2, 0.3, 0.5)), 0.0
        )

    def test_zero_probability_allowed(self):
        p = normalize_probabilities((0.0, 2.0, 3.0))
        self.assertAlmostEqual(p[0], 0.0)

    def test_zero_total_rejected(self):
        with self.assertRaises(NonEstimableError):
            normalize_probabilities((0.0, 0.0))

    def test_dimension_mismatch_rejected(self):
        metric = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaises(GeometryError):
            metric_volume(metric, (1.0,))

    def test_synthetic_reproducibility(self):
        a = compute_geometry(
            generate_synthetic_space(3, 2, 123)
        )
        b = compute_geometry(
            generate_synthetic_space(3, 2, 123)
        )
        self.assertAlmostEqual(a.effective_volume, b.effective_volume)

    def test_synthetic_flag(self):
        result = compute_geometry(
            generate_synthetic_space(), synthetic=True
        )
        self.assertTrue(result.synthetic)

    def test_geometric_volume_positive(self):
        result = compute_geometry(generate_synthetic_space())
        self.assertGreater(result.geometric_volume, 0)

    def test_probability_sum(self):
        result = compute_geometry(generate_synthetic_space())
        self.assertAlmostEqual(
            math.fsum(result.normalized_probabilities), 1.0
        )


    def test_small_scale_metric_accepted(self):
        metric = ((1e-14, 0.0), (0.0, 1e-14))
        volume = metric_volume(metric, (1.0, 1.0))
        self.assertTrue(math.isclose(volume, 1e-14, rel_tol=1e-12))

    def test_singular_metric_rejected(self):
        with self.assertRaises(GeometryError):
            validate_metric(((1.0, 1.0), (1.0, 1.0)))

    def test_asymmetric_metric_rejected(self):
        with self.assertRaises(GeometryError):
            validate_metric(((1.0, 0.500001), (0.5, 1.0)))

    def test_near_symmetry_order_independent(self):
        g = ((1.0, 0.5 + 1e-12), (0.5, 1.0))
        t = ((1.0, 0.5), (0.5 + 1e-12, 1.0))
        self.assertEqual(
            metric_volume(g, (1.0, 1.0)), metric_volume(t, (1.0, 1.0))
        )

    def test_volume_underflow_rejected(self):
        metric = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaises(GeometryError):
            metric_volume(metric, (1e-200, 1e-200))


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestMentalSpaceGeometry
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    import sys

    if "--test" in sys.argv:
        sys.exit(0 if run_tests() else 1)

    run_demo()
