
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — AUDIT DE CONVERGENCE SPATIALE DU KICKBACK

Auteur : Xioranne Lessard — Axiomes Base Labs

Objet
-----
Évaluer la stabilité du volume effectif de participation lorsque
la résolution spatiale change.

Le même champ géométrique est échantillonné à plusieurs tailles
de voxels. Les paramètres du kickback restent constants.

Méthode
-------
1. Définition de trajectoires actives et d'un chemin de retour.
2. Reconstruction d'un champ spatial continu par noyaux gaussiens.
3. Échantillonnage du champ sur une grille voxelisée.
4. Calcul du volume effectif :
       V_eff = (integrale rho)^2 / integrale(rho^2)
5. Comparaison des volumes selon la résolution.

Portée
------
Audit numérique exploratoire. Le champ gaussien est un choix
de reconstruction mathématique, pas une mesure physiologique.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from itertools import product
from typing import Sequence


Point3D = tuple[float, float, float]
Path3D = tuple[Point3D, ...]


@dataclass(frozen=True)
class SpatialPath:
    name: str
    points: Path3D
    amplitude: float
    sigma: float

    def validate(self) -> None:
        if len(self.points) < 2:
            raise ValueError("Une trajectoire doit contenir au moins deux points.")

        if not math.isfinite(self.amplitude) or self.amplitude < 0.0:
            raise ValueError("Amplitude invalide.")

        if not math.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValueError("sigma doit être strictement positif.")

        for point in self.points:
            if len(point) != 3 or not all(math.isfinite(v) for v in point):
                raise ValueError("Coordonnée spatiale invalide.")


@dataclass(frozen=True)
class ResolutionResult:
    voxel_size: float
    voxel_count: int
    integral_density: float
    integral_density_squared: float
    effective_volume: float


@dataclass(frozen=True)
class ConvergenceReport:
    results: tuple[ResolutionResult, ...]
    absolute_difference: float
    relative_difference: float
    finest_resolution: float
    converged: bool


def point_segment_distance_squared(
    point: Point3D,
    start: Point3D,
    end: Point3D,
) -> float:
    """Distance au carré entre un point et un segment 3D."""

    direction = tuple(end[i] - start[i] for i in range(3))
    relative = tuple(point[i] - start[i] for i in range(3))

    length_squared = sum(v * v for v in direction)

    if length_squared == 0.0:
        return sum(v * v for v in relative)

    projection = sum(
        relative[i] * direction[i] for i in range(3)
    ) / length_squared

    projection = max(0.0, min(1.0, projection))

    closest = tuple(
        start[i] + projection * direction[i]
        for i in range(3)
    )

    return sum(
        (point[i] - closest[i]) ** 2
        for i in range(3)
    )


def distance_to_path_squared(
    point: Point3D,
    path: SpatialPath,
) -> float:
    """Distance minimale au carré à une polyligne."""

    distances = [
        point_segment_distance_squared(
            point,
            path.points[index],
            path.points[index + 1],
        )
        for index in range(len(path.points) - 1)
    ]

    return min(distances)


def path_density(
    point: Point3D,
    path: SpatialPath,
) -> float:
    """Contribution gaussienne d'une trajectoire au champ spatial."""

    distance_squared = distance_to_path_squared(point, path)

    return path.amplitude * math.exp(
        -distance_squared / (2.0 * path.sigma ** 2)
    )


def total_density(
    point: Point3D,
    paths: Sequence[SpatialPath],
) -> float:
    """Somme des contributions spatiales."""

    return sum(path_density(point, path) for path in paths)


def build_reference_paths(
    kickback_probability: float = 0.30,
) -> tuple[SpatialPath, ...]:
    """Construit un cas spatial reproductible."""

    if not 0.0 <= kickback_probability <= 1.0:
        raise ValueError("La probabilité de kickback doit appartenir à [0, 1].")

    active_1 = SpatialPath(
        name="active_1",
        points=(
            (-0.8, 0.0, 0.0),
            (0.4, 0.2, 0.1),
            (1.4, 0.4, 0.2),
        ),
        amplitude=1.0,
        sigma=0.28,
    )

    active_2 = SpatialPath(
        name="active_2",
        points=(
            (-0.5, 1.0, 0.0),
            (0.5, 0.9, 0.2),
            (1.5, 0.8, 0.4),
        ),
        amplitude=0.65,
        sigma=0.32,
    )

    kickback = SpatialPath(
        name="kickback",
        points=(
            (1.4, 0.4, 0.2),
            (1.0, 0.9, 0.5),
            (0.5, 1.4, 0.8),
        ),
        amplitude=kickback_probability,
        sigma=0.24,
    )

    paths = (active_1, active_2, kickback)

    for path in paths:
        path.validate()

    return paths


def _axis_centers(
    lower: float,
    upper: float,
    voxel_size: float,
) -> tuple[float, ...]:
    """Centres des voxels couvrant un intervalle."""

    count = math.ceil((upper - lower) / voxel_size)

    return tuple(
        lower + (index + 0.5) * voxel_size
        for index in range(count)
    )


def sample_spatial_field(
    paths: Sequence[SpatialPath],
    voxel_size: float,
    bounds: tuple[Point3D, Point3D] = (
        (-1.5, -0.8, -0.8),
        (2.2, 2.0, 1.5),
    ),
) -> ResolutionResult:
    """
    Échantillonne le champ sur une grille régulière.

    Les intégrales sont approximées par des sommes de Riemann :
        I1 = somme(rho_k * voxel_volume)
        I2 = somme(rho_k^2 * voxel_volume)
    """

    if not math.isfinite(voxel_size) or voxel_size <= 0.0:
        raise ValueError("voxel_size doit être strictement positif.")

    if not paths:
        raise ValueError("Au moins une trajectoire est requise.")

    for path in paths:
        path.validate()

    lower, upper = bounds

    for axis in range(3):
        if upper[axis] <= lower[axis]:
            raise ValueError("Bornes spatiales invalides.")

    axes = tuple(
        _axis_centers(lower[i], upper[i], voxel_size)
        for i in range(3)
    )

    voxel_volume = voxel_size ** 3
    integral = 0.0
    integral_squared = 0.0
    voxel_count = 0

    for x, y, z in product(*axes):
        density = total_density((x, y, z), paths)

        integral += density * voxel_volume
        integral_squared += density ** 2 * voxel_volume
        voxel_count += 1

    if integral <= 0.0 or integral_squared <= 0.0:
        raise ValueError("Le champ spatial intégré est nul.")

    effective = integral ** 2 / integral_squared

    return ResolutionResult(
        voxel_size=voxel_size,
        voxel_count=voxel_count,
        integral_density=integral,
        integral_density_squared=integral_squared,
        effective_volume=effective,
    )


def audit_resolution_convergence(
    resolutions: Sequence[float] = (0.40, 0.20, 0.10),
    kickback_probability: float = 0.30,
    tolerance: float = 0.08,
) -> ConvergenceReport:
    """
    Compare les deux résolutions les plus fines.

    La tolérance est une différence relative symétrique :
        |V_fine - V_previous| / V_fine
    """

    if len(resolutions) < 2:
        raise ValueError("Au moins deux résolutions sont nécessaires.")

    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise ValueError("Tolérance invalide.")

    ordered = tuple(sorted(resolutions, reverse=True))

    if any(value <= 0.0 or not math.isfinite(value) for value in ordered):
        raise ValueError("Résolution invalide.")

    if len(set(ordered)) != len(ordered):
        raise ValueError("Les résolutions doivent être distinctes.")

    paths = build_reference_paths(kickback_probability)

    results = tuple(
        sample_spatial_field(paths, resolution)
        for resolution in ordered
    )

    previous = results[-2]
    finest = results[-1]

    absolute_difference = abs(
        finest.effective_volume - previous.effective_volume
    )

    relative_difference = (
        absolute_difference / finest.effective_volume
    )

    return ConvergenceReport(
        results=results,
        absolute_difference=absolute_difference,
        relative_difference=relative_difference,
        finest_resolution=finest.voxel_size,
        converged=relative_difference <= tolerance,
    )


def compare_kickback_effect(
    voxel_size: float = 0.20,
) -> tuple[float, float, float]:
    """
    Compare le volume effectif avec et sans contribution kickback.

    Retourne :
        volume_sans_kickback,
        volume_avec_kickback,
        différence.
    """

    without = sample_spatial_field(
        build_reference_paths(0.0),
        voxel_size,
    ).effective_volume

    with_kickback = sample_spatial_field(
        build_reference_paths(0.30),
        voxel_size,
    ).effective_volume

    return without, with_kickback, with_kickback - without


class TestKickbackResolutionAudit(unittest.TestCase):

    def test_segment_distance_zero_on_segment(self):
        distance = point_segment_distance_squared(
            (0.5, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(distance, 0.0, places=12)

    def test_segment_distance_outside_projection(self):
        distance = point_segment_distance_squared(
            (2.0, 1.0, 0.0),
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(distance, 2.0, places=12)

    def test_degenerate_segment(self):
        distance = point_segment_distance_squared(
            (1.0, 2.0, 2.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(distance, 9.0, places=12)

    def test_path_density_positive(self):
        path = build_reference_paths()[0]
        density = path_density((0.0, 0.0, 0.0), path)
        self.assertGreater(density, 0.0)

    def test_density_sum(self):
        paths = build_reference_paths()
        point = (0.0, 0.0, 0.0)

        expected = sum(path_density(point, path) for path in paths)

        self.assertAlmostEqual(
            total_density(point, paths),
            expected,
            places=12,
        )

    def test_zero_kickback_amplitude(self):
        paths = build_reference_paths(0.0)
        self.assertEqual(paths[2].amplitude, 0.0)

    def test_invalid_kickback_probability(self):
        with self.assertRaises(ValueError):
            build_reference_paths(1.5)

    def test_invalid_voxel_size(self):
        with self.assertRaises(ValueError):
            sample_spatial_field(build_reference_paths(), 0.0)

    def test_invalid_sigma(self):
        path = SpatialPath(
            "invalid",
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            1.0,
            0.0,
        )

        with self.assertRaises(ValueError):
            path.validate()

    def test_invalid_empty_paths(self):
        with self.assertRaises(ValueError):
            sample_spatial_field((), 0.2)

    def test_integrals_positive(self):
        result = sample_spatial_field(
            build_reference_paths(),
            0.25,
        )

        self.assertGreater(result.integral_density, 0.0)
        self.assertGreater(result.integral_density_squared, 0.0)

    def test_effective_volume_positive(self):
        result = sample_spatial_field(
            build_reference_paths(),
            0.25,
        )

        self.assertGreater(result.effective_volume, 0.0)

    def test_voxel_count_increases_with_resolution(self):
        coarse = sample_spatial_field(
            build_reference_paths(),
            0.40,
        )

        fine = sample_spatial_field(
            build_reference_paths(),
            0.20,
        )

        self.assertGreater(fine.voxel_count, coarse.voxel_count)

    def test_convergence_report_has_ordered_resolutions(self):
        report = audit_resolution_convergence(
            resolutions=(0.40, 0.20, 0.10),
        )

        sizes = [result.voxel_size for result in report.results]

        self.assertEqual(sizes, [0.40, 0.20, 0.10])

    def test_convergence_difference_nonnegative(self):
        report = audit_resolution_convergence()

        self.assertGreaterEqual(report.absolute_difference, 0.0)
        self.assertGreaterEqual(report.relative_difference, 0.0)

    def test_kickback_comparison_finite(self):
        values = compare_kickback_effect()

        for value in values:
            self.assertTrue(math.isfinite(value))

    def test_resolution_validation(self):
        with self.assertRaises(ValueError):
            audit_resolution_convergence((0.2, 0.2))

    def test_tolerance_validation(self):
        with self.assertRaises(ValueError):
            audit_resolution_convergence(tolerance=-0.1)


def main() -> None:
    print("=" * 76)
    print("BIOFIELD — AUDIT DE CONVERGENCE SPATIALE DU KICKBACK")
    print("=" * 76)

    report = audit_resolution_convergence()

    print("\nCONVERGENCE SELON LA RÉSOLUTION")
    print("-" * 76)
    print(
        f"{'Voxel':>10s} {'Nombre':>12s} "
        f"{'Intégrale':>16s} {'Intégrale²':>16s} {'V_eff':>16s}"
    )

    for result in report.results:
        print(
            f"{result.voxel_size:10.4f} "
            f"{result.voxel_count:12d} "
            f"{result.integral_density:16.8e} "
            f"{result.integral_density_squared:16.8e} "
            f"{result.effective_volume:16.8e}"
        )

    print("\nCOMPARAISON DES DEUX RÉSOLUTIONS LES PLUS FINES")
    print("-" * 76)
    print(f"Résolution fine       : {report.finest_resolution:.6f}")
    print(f"Différence absolue    : {report.absolute_difference:.8e}")
    print(f"Différence relative   : {report.relative_difference:.8%}")
    print(f"Convergence (tol. 8%) : {report.converged}")

    without, with_kickback, difference = compare_kickback_effect()

    print("\nEFFET DE LA CONTRIBUTION KICKBACK")
    print("-" * 76)
    print(f"V_eff sans kickback   : {without:.10e}")
    print(f"V_eff avec kickback   : {with_kickback:.10e}")
    print(f"Différence            : {difference:+.10e}")

    print("\nLANCEMENT DES TESTS")
    print("-" * 76)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestKickbackResolutionAudit
    )

    result = unittest.TextTestRunner(verbosity=2).run(suite)

    print("\n" + "=" * 76)

    if result.wasSuccessful():
        print("AUDIT : SUCCÈS")
    else:
        print("AUDIT : ÉCHEC")

    print(f"Tests exécutés : {result.testsRun}")
    print(f"Échecs         : {len(result.failures)}")
    print(f"Erreurs        : {len(result.errors)}")
    print("=" * 76)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
