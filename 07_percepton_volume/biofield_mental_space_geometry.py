
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
Mental Space Geometry and Volumetric Engine
Version 1.3

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Moteur géométrique autonome de l'espace mental configuratif,
complémentaire au volet biologique de BIOFIELD MODEL.

Les données synthétiques ne constituent pas des observations
physiologiques ni une mesure expérimentale de la conscience.

Dépendances : bibliothèque standard Python uniquement.

Corrections v1.3 :
  - normalisation probabiliste résistante au débordement ;
  - contrôles numériques renforcés ;
  - calcul volumétrique par Cholesky et logarithmes ;
  - contrôle des résultats non finis ;
  - validation stricte des distributions de Shannon ;
  - invariance par permutation des coordonnées ;
  - conservation des propriétés mathématiques de la v1.2.
"""

from __future__ import annotations

import math
import random
import sys
import unittest

from dataclasses import dataclass
from typing import Tuple


VERSION = "1.3"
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


def _finite_float(value, message):
    """Convertit une valeur numérique en flottant fini."""

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryError(message) from exc

    if not math.isfinite(result):
        raise GeometryError(message)

    return result


def determinant(matrix):
    """Déterminant par élimination de Gauss avec pivot partiel."""

    try:
        a = [[_finite_float(x, "Matrice non finie.") for x in row]
             for row in matrix]
    except TypeError as exc:
        raise GeometryError("Matrice invalide.") from exc

    n = len(a)

    if n == 0:
        raise GeometryError("Matrice vide.")

    if any(len(row) != n for row in a):
        raise GeometryError("La matrice doit être carrée.")

    det = 1.0

    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(a[r][i]))

        if a[pivot][i] == 0.0:
            return 0.0

        if pivot != i:
            a[pivot], a[i] = a[i], a[pivot]
            det = -det

        value = a[i][i]
        det *= value

        if not math.isfinite(det):
            raise GeometryError("Déterminant hors limites numériques.")

        for r in range(i + 1, n):
            factor = a[r][i] / value

            for c in range(i + 1, n):
                a[r][c] -= factor * a[i][c]

                if not math.isfinite(a[r][c]):
                    raise GeometryError(
                        "Élimination hors limites numériques."
                    )

    return det


def cholesky_factor(metric):
    """
    Valide une métrique symétrique définie-positive.

    Retourne L tel que G = L L^T.

    Le seuil de pivot est relatif à la diagonale initiale.
    Les métriques extrêmement mal conditionnées peuvent être
    rejetées afin de préserver la stabilité numérique.
    """

    try:
        a = [
            [_finite_float(x, "Valeur métrique non finie.")
             for x in row]
            for row in metric
        ]
    except TypeError as exc:
        raise GeometryError("Métrique invalide.") from exc

    n = len(a)

    if n == 0:
        raise GeometryError("Métrique vide.")

    if any(len(row) != n for row in a):
        raise GeometryError("Métrique non carrée.")

    if any(a[i][i] <= 0.0 for i in range(n)):
        raise GeometryError("Métrique non définie-positive.")

    for i in range(n):
        for j in range(i):
            scale = math.sqrt(a[i][i]) * math.sqrt(a[j][j])

            if not math.isfinite(scale) or scale <= 0.0:
                raise GeometryError(
                    "Échelle métrique hors limites numériques."
                )

            if abs(a[i][j] - a[j][i]) > SYMMETRY_RTOL * scale:
                raise GeometryError("Métrique non symétrique.")

            symmetric_value = 0.5 * a[i][j] + 0.5 * a[j][i]
            a[i][j] = symmetric_value
            a[j][i] = symmetric_value

    lower = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1):

            try:
                correction = math.fsum(
                    lower[i][k] * lower[j][k]
                    for k in range(j)
                )
            except (OverflowError, ValueError) as exc:
                raise GeometryError(
                    "Factorisation hors limites numériques."
                ) from exc

            value = a[i][j] - correction

            if not math.isfinite(value):
                raise GeometryError(
                    "Pivot métrique non fini."
                )

            if i == j:

                threshold = PIVOT_RTOL * a[i][i]

                if not value > threshold:
                    raise GeometryError(
                        "Métrique non définie-positive "
                        "ou insuffisamment conditionnée."
                    )

                lower[i][j] = math.sqrt(value)

            else:

                if lower[j][j] <= 0.0:
                    raise GeometryError("Pivot de Cholesky nul.")

                lower[i][j] = value / lower[j][j]

                if not math.isfinite(lower[i][j]):
                    raise GeometryError(
                        "Facteur de Cholesky non fini."
                    )

    return lower


def validate_metric(metric):
    """Vérifie la symétrie et la définie-positivité."""

    cholesky_factor(metric)
    return True


def metric_volume(metric, widths):
    """
    Volume riemannien local :

        DeltaV = sqrt(det(G)) * produit(widths)

    Calcul par logarithmes pour limiter les débordements
    et sous-débordements intermédiaires.
    """

    lower = cholesky_factor(metric)

    try:
        widths = tuple(
            _finite_float(width, "Largeur non finie.")
            for width in widths
        )
    except TypeError as exc:
        raise GeometryError("Largeurs invalides.") from exc

    if len(widths) != len(lower):
        raise GeometryError(
            "Dimensions incompatibles entre métrique et cellule."
        )

    if any(width <= 0.0 for width in widths):
        raise GeometryError(
            "Chaque largeur doit être strictement positive."
        )

    log_volume = math.fsum(
        math.log(lower[i][i]) + math.log(widths[i])
        for i in range(len(widths))
    )

    if not math.isfinite(log_volume):
        raise GeometryError("Volume logarithmique non fini.")

    if log_volume > math.log(sys.float_info.max):
        raise GeometryError("Débordement du volume géométrique.")

    min_positive = math.nextafter(0.0, 1.0)

    if log_volume < math.log(min_positive):
        raise GeometryError("Sous-débordement du volume géométrique.")

    try:
        volume = math.exp(log_volume)
    except OverflowError as exc:
        raise GeometryError(
            "Volume hors des limites numériques."
        ) from exc

    if not math.isfinite(volume) or volume <= 0.0:
        raise GeometryError("Volume hors des limites numériques.")

    return volume


def normalize_probabilities(values):
    """Normalise des poids positifs ou nuls sans débordement."""

    try:
        values = tuple(float(x) for x in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise NonEstimableError(
            "Poids probabiliste invalide."
        ) from exc

    if not values:
        raise NonEstimableError("Distribution vide.")

    for value in values:
        if not math.isfinite(value) or value < 0.0:
            raise NonEstimableError("Poids probabiliste invalide.")

    maximum = max(values)

    if maximum <= 0.0:
        raise NonEstimableError("Masse probabiliste totale nulle.")

    scaled = tuple(value / maximum for value in values)
    total = math.fsum(scaled)

    if not math.isfinite(total) or total <= 0.0:
        raise NonEstimableError("Normalisation impossible.")

    probabilities = tuple(value / total for value in scaled)

    if not all(math.isfinite(p) and p >= 0.0
               for p in probabilities):
        raise NonEstimableError("Distribution normalisée invalide.")

    return probabilities


def shannon_entropy(probabilities):
    """Entropie discrète de Shannon en bits."""

    probabilities = normalize_probabilities(probabilities)

    entropy = -math.fsum(
        p * math.log2(p)
        for p in probabilities
        if p > 0.0
    )

    if not math.isfinite(entropy) or entropy < 0.0:
        raise NonEstimableError("Entropie non estimable.")

    return entropy


def _effective_volume(probabilities, volumes):
    """
    Calcule :

        V_P = 1 / somme(p_k² / DeltaV_k)

    Utilise log-sum-exp pour éviter les débordements
    intermédiaires dans le dénominateur.
    """

    log_terms = []

    for p, volume in zip(probabilities, volumes):

        if p == 0.0:
            continue

        log_terms.append(
            2.0 * math.log(p) - math.log(volume)
        )

    if not log_terms:
        raise NonEstimableError(
            "Volume informationnel non estimable."
        )

    maximum = max(log_terms)

    scaled_sum = math.fsum(
        math.exp(value - maximum)
        for value in log_terms
    )

    log_denominator = maximum + math.log(scaled_sum)

    if not math.isfinite(log_denominator):
        raise NonEstimableError(
            "Dénominateur informationnel non fini."
        )

    log_effective_volume = -log_denominator

    if log_effective_volume > math.log(sys.float_info.max):
        raise NonEstimableError(
            "Débordement du volume informationnel."
        )

    if log_effective_volume < math.log(
        math.nextafter(0.0, 1.0)
    ):
        raise NonEstimableError(
            "Sous-débordement du volume informationnel."
        )

    effective_volume = math.exp(log_effective_volume)

    if not math.isfinite(effective_volume):
        raise NonEstimableError(
            "Volume informationnel non fini."
        )

    if effective_volume <= 0.0:
        raise NonEstimableError(
            "Volume informationnel nul."
        )

    return effective_volume


def compute_geometry(cells, synthetic=False):
    """
    Calcule :

        V_G = somme(DeltaV_k)

        V_P = 1 / somme(p_k² / DeltaV_k)

        H = -somme(p_k log2(p_k))

    Les poids bruts sont normalisés avant le calcul.
    """

    try:
        cells = tuple(cells)
    except TypeError as exc:
        raise NonEstimableError(
            "Collection de cellules invalide."
        ) from exc

    if not cells:
        raise NonEstimableError("Aucune cellule configurative.")

    try:
        dimension = len(cells[0].widths)
    except (AttributeError, TypeError) as exc:
        raise GeometryError("Cellule initiale invalide.") from exc

    if dimension == 0:
        raise GeometryError("Dimension nulle.")

    raw_probabilities = []
    volumes = []

    for cell in cells:

        if not isinstance(cell, ConfigurationCell):
            raise GeometryError("Type de cellule invalide.")

        if len(cell.widths) != dimension:
            raise GeometryError("Dimensions hétérogènes.")

        volume = metric_volume(cell.metric, cell.widths)

        try:
            probability = float(cell.probability)
        except (TypeError, ValueError, OverflowError) as exc:
            raise NonEstimableError(
                "Poids probabiliste invalide."
            ) from exc

        if not math.isfinite(probability) or probability < 0.0:
            raise NonEstimableError("Poids probabiliste invalide.")

        raw_probabilities.append(probability)
        volumes.append(volume)

    probabilities = normalize_probabilities(raw_probabilities)

    try:
        geometric_volume = math.fsum(volumes)
    except OverflowError as exc:
        raise GeometryError(
            "Débordement du volume géométrique total."
        ) from exc

    if not math.isfinite(geometric_volume):
        raise GeometryError(
            "Volume géométrique total non fini."
        )

    if geometric_volume <= 0.0:
        raise GeometryError(
            "Volume géométrique total nul."
        )

    effective_volume = _effective_volume(
        probabilities,
        volumes,
    )

    entropy = shannon_entropy(probabilities)

    cell_results = []

    for p, volume in zip(probabilities, volumes):

        density = p / volume

        if not math.isfinite(density):
            raise NonEstimableError(
                "Densité informationnelle non finie."
            )

        cell_results.append(
            CellResult(
                probability=p,
                geometric_volume=volume,
                information_density=density,
            )
        )

    return GeometryResult(
        dimension=dimension,
        cell_count=len(cells),
        geometric_volume=geometric_volume,
        effective_volume=effective_volume,
        entropy_bits=entropy,
        normalized_probabilities=probabilities,
        cells=tuple(cell_results),
        estimable=True,
        synthetic=bool(synthetic),
    )


def generate_synthetic_space(
    grid_size=5,
    dimension=2,
    seed=20261222,
):
    """Construit un espace configuratif synthétique reproductible."""

    if isinstance(grid_size, bool) or not isinstance(grid_size, int):
        raise ValueError("grid_size doit être un entier.")

    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise ValueError("dimension doit être un entier.")

    if grid_size < 2:
        raise ValueError("grid_size doit être >= 2.")

    if dimension < 1:
        raise ValueError("dimension doit être >= 1.")

    if grid_size ** dimension > 1_000_000:
        raise ValueError("Espace synthétique trop volumineux.")

    rng = random.Random(seed)
    cells = []

    total = grid_size ** dimension

    for index in range(total):

        coordinates = []
        remainder = index

        for _ in range(dimension):
            coordinates.append(remainder % grid_size)
            remainder //= grid_size

        normalized = [
            (x + 0.5) / grid_size
            for x in coordinates
        ]

        distance_a = math.fsum(
            (x - 0.30) ** 2 for x in normalized
        )

        distance_b = math.fsum(
            (x - 0.72) ** 2 for x in normalized
        )

        weight_a = math.exp(-distance_a / 0.045)
        weight_b = math.exp(-distance_b / 0.075)

        probability = weight_a + 0.65 * weight_b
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

        widths = tuple(
            1.0 / grid_size
            for _ in range(dimension)
        )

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
    print(
        "Volume géométrique V_G :",
        f"{result.geometric_volume:.12f}",
    )
    print(
        "Volume informationnel V_P :",
        f"{result.effective_volume:.12f}",
    )
    print(
        "Entropie H (bits) :",
        f"{result.entropy_bits:.12f}",
    )
    print("Estimable :", result.estimable)
    print("=" * 58)

    return result


class TestMentalSpaceGeometry(unittest.TestCase):

    def test_identity_metric_volume(self):
        self.assertAlmostEqual(
            metric_volume(
                ((1.0, 0.0), (0.0, 1.0)),
                (2.0, 3.0),
            ),
            6.0,
        )

    def test_metric_determinant(self):
        self.assertAlmostEqual(
            determinant(((2.0, 0.0), (0.0, 3.0))),
            6.0,
        )

    def test_non_positive_metric_rejected(self):
        with self.assertRaises(GeometryError):
            validate_metric(((1.0, 0.0), (0.0, -1.0)))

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
            generate_synthetic_space(4, 2)
        )

        self.assertGreater(result.effective_volume, 0.0)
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

        self.assertAlmostEqual(
            a.effective_volume,
            b.effective_volume,
        )

    def test_entropy_nonnegative(self):
        self.assertGreaterEqual(
            shannon_entropy((0.2, 0.3, 0.5)),
            0.0,
        )

    def test_zero_probability_allowed(self):
        p = normalize_probabilities((0.0, 2.0, 3.0))
        self.assertEqual(p[0], 0.0)

    def test_zero_total_rejected(self):
        with self.assertRaises(NonEstimableError):
            normalize_probabilities((0.0, 0.0))

    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(GeometryError):
            metric_volume(
                ((1.0, 0.0), (0.0, 1.0)),
                (1.0,),
            )

    def test_synthetic_reproducibility(self):
        a = compute_geometry(generate_synthetic_space(3, 2, 123))
        b = compute_geometry(generate_synthetic_space(3, 2, 123))

        self.assertEqual(
            a.effective_volume,
            b.effective_volume,
        )

    def test_synthetic_flag(self):
        result = compute_geometry(
            generate_synthetic_space(),
            synthetic=True,
        )
        self.assertTrue(result.synthetic)

    def test_geometric_volume_positive(self):
        result = compute_geometry(generate_synthetic_space())
        self.assertGreater(result.geometric_volume, 0.0)

    def test_probability_sum(self):
        result = compute_geometry(generate_synthetic_space())

        self.assertAlmostEqual(
            math.fsum(result.normalized_probabilities),
            1.0,
        )

    def test_small_scale_metric_accepted(self):
        metric = (
            (1e-14, 0.0),
            (0.0, 1e-14),
        )

        volume = metric_volume(metric, (1.0, 1.0))

        self.assertTrue(
            math.isclose(volume, 1e-14, rel_tol=1e-12)
        )

    def test_singular_metric_rejected(self):
        with self.assertRaises(GeometryError):
            validate_metric(((1.0, 1.0), (1.0, 1.0)))

    def test_asymmetric_metric_rejected(self):
        with self.assertRaises(GeometryError):
            validate_metric(
                ((1.0, 0.500001), (0.5, 1.0))
            )

    def test_near_symmetry_order_independent(self):
        g = ((1.0, 0.5 + 1e-12), (0.5, 1.0))
        t = ((1.0, 0.5), (0.5 + 1e-12, 1.0))

        self.assertTrue(
            math.isclose(
                metric_volume(g, (1.0, 1.0)),
                metric_volume(t, (1.0, 1.0)),
                rel_tol=1e-14,
            )
        )

    def test_volume_underflow_rejected(self):
        with self.assertRaises(GeometryError):
            metric_volume(
                ((1.0, 0.0), (0.0, 1.0)),
                (1e-200, 1e-200),
            )

    def test_probability_overflow_resistance(self):
        p = normalize_probabilities((1e308, 1e308))

        self.assertAlmostEqual(p[0], 0.5)
        self.assertAlmostEqual(p[1], 0.5)

    def test_probability_invalid_nan(self):
        with self.assertRaises(NonEstimableError):
            normalize_probabilities((1.0, float("nan")))

    def test_probability_invalid_infinity(self):
        with self.assertRaises(NonEstimableError):
            normalize_probabilities((1.0, float("inf")))

    def test_entropy_rejects_negative_probability(self):
        with self.assertRaises(NonEstimableError):
            shannon_entropy((0.5, -0.5))

    def test_entropy_rejects_empty_distribution(self):
        with self.assertRaises(NonEstimableError):
            shannon_entropy(())

    def test_entropy_normalizes_weights(self):
        self.assertAlmostEqual(
            shannon_entropy((2.0, 2.0)),
            1.0,
        )

    def test_coordinate_permutation_invariance(self):
        g = (
            (2.0, 0.5),
            (0.5, 3.0),
        )

        permuted = (
            (3.0, 0.5),
            (0.5, 2.0),
        )

        a = metric_volume(g, (2.0, 4.0))
        b = metric_volume(permuted, (4.0, 2.0))

        self.assertAlmostEqual(a, b)

    def test_anisotropic_metric(self):
        metric = (
            (1e-8, 0.0),
            (0.0, 1e8),
        )

        volume = metric_volume(metric, (1.0, 1.0))

        self.assertTrue(
            math.isclose(volume, 1.0, rel_tol=1e-12)
        )

    def test_effective_volume_finite(self):
        result = compute_geometry(generate_synthetic_space())

        self.assertTrue(math.isfinite(result.effective_volume))

    def test_zero_probability_cell_density(self):
        metric = ((1.0,),)

        result = compute_geometry([
            ConfigurationCell(0.0, (1.0,), metric),
            ConfigurationCell(1.0, (2.0,), metric),
        ])

        self.assertEqual(
            result.cells[0].information_density,
            0.0,
        )

    def test_invalid_width_rejected(self):
        with self.assertRaises(GeometryError):
            metric_volume(((1.0,),), (0.0,))

    def test_nonfinite_metric_rejected(self):
        with self.assertRaises(GeometryError):
            validate_metric(((float("inf"),),))

    def test_geometric_total_overflow_rejected(self):
        metric = ((1.0,),)

        cells = [
            ConfigurationCell(0.5, (1e308,), metric),
            ConfigurationCell(0.5, (1e308,), metric),
        ]

        with self.assertRaises(GeometryError):
            compute_geometry(cells)

    def test_probability_dimension_consistency(self):
        metric = ((1.0,),)

        cells = [
            ConfigurationCell(1.0, (1.0,), metric),
            ConfigurationCell(1.0, (1.0, 1.0), ((1.0, 0.0), (0.0, 1.0))),
        ]

        with self.assertRaises(GeometryError):
            compute_geometry(cells)


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestMentalSpaceGeometry
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    print()
    print("=" * 58)
    print("BIOFIELD MODEL — MENTAL SPACE GEOMETRY")
    print("VERSION :", VERSION)
    print("TESTS :", result.testsRun)
    print("SUCCÈS :", result.testsRun - len(result.failures) - len(result.errors))
    print("ÉCHECS :", len(result.failures))
    print("ERREURS :", len(result.errors))
    print("=" * 58)

    return result.wasSuccessful()


if __name__ == "__main__":

    if "--test" in sys.argv:
        sys.exit(0 if run_tests() else 1)

    run_demo()
