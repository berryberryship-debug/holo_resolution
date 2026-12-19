cd /storage/emulated/0/Download/biofield_model
cat > biofield_magnetic_boundary.py <<'PY'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — FRONTIÈRE MAGNÉTIQUE OPÉRATIONNELLE

Version Python native : aucune lecture CSV.

Les mesures sont représentées par des objets MagneticMeasurement.
Le module estime le franchissement d'un seuil magnétique sur chaque rayon,
puis permet de prolonger géométriquement la frontière d'une distance donnée.

Unités :
- coordonnées : mètres
- champ magnétique : teslas
- seuil : teslas
- extension : mètres

L'extension géométrique ne démontre pas la présence d'information au-delà
de la frontière magnétique.
"""

from __future__ import annotations

import math
import unittest

from dataclasses import dataclass
from typing import Iterable


EPSILON = 1e-10


@dataclass(frozen=True)
class MagneticMeasurement:
    """Une mesure magnétique en un point de l'espace."""

    ray_id: str
    x_m: float
    y_m: float
    z_m: float
    bx_t: float
    by_t: float
    bz_t: float

    def __post_init__(self):
        if not self.ray_id.strip():
            raise ValueError("ray_id ne peut pas être vide.")

        values = (
            self.x_m, self.y_m, self.z_m,
            self.bx_t, self.by_t, self.bz_t,
        )

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Toutes les valeurs doivent être finies.")

        if self.radius_m <= 0:
            raise ValueError("La position doit être à distance positive.")

    @property
    def radius_m(self) -> float:
        return math.sqrt(
            self.x_m**2 + self.y_m**2 + self.z_m**2
        )

    @property
    def field_magnitude_t(self) -> float:
        return math.sqrt(
            self.bx_t**2 + self.by_t**2 + self.bz_t**2
        )


@dataclass(frozen=True)
class MagneticBoundaryPoint:
    """Point estimé de franchissement du seuil magnétique."""

    ray_id: str
    x_m: float
    y_m: float
    z_m: float
    radius_m: float
    threshold_t: float


@dataclass(frozen=True)
class ExtendedBoundaryPoint:
    """Point obtenu après extension radiale de la frontière."""

    ray_id: str
    x_m: float
    y_m: float
    z_m: float
    radius_m: float
    extension_m: float


def validate_threshold(threshold_t: float) -> None:
    if not math.isfinite(threshold_t) or threshold_t <= 0:
        raise ValueError("Le seuil doit être fini et positif.")


def validate_depth(depth_m: float) -> None:
    if not math.isfinite(depth_m) or depth_m <= 0:
        raise ValueError("La profondeur doit être finie et positive.")


def validate_collinear_ray(
    measurements: list[MagneticMeasurement],
) -> None:
    """Vérifie que les mesures appartiennent à une même direction radiale."""

    if len(measurements) < 2:
        raise ValueError("Chaque rayon exige au moins deux mesures.")

    first = measurements[0]
    norm = first.radius_m

    ux = first.x_m / norm
    uy = first.y_m / norm
    uz = first.z_m / norm

    for point in measurements[1:]:
        r = point.radius_m

        px = point.x_m / r
        py = point.y_m / r
        pz = point.z_m / r

        alignment = ux * px + uy * py + uz * pz

        if alignment < 1.0 - EPSILON:
            raise ValueError(
                f"Rayon {point.ray_id} : mesures non colinéaires."
            )


def interpolate_crossing(
    first: MagneticMeasurement,
    second: MagneticMeasurement,
    threshold_t: float,
) -> MagneticBoundaryPoint:
    """Interpolation linéaire entre deux mesures encadrant le seuil."""

    b1 = first.field_magnitude_t
    b2 = second.field_magnitude_t

    if not (b1 > threshold_t and b2 < threshold_t):
        raise ValueError("Les mesures n'encadrent pas le seuil.")

    fraction = (b1 - threshold_t) / (b1 - b2)

    x = first.x_m + fraction * (second.x_m - first.x_m)
    y = first.y_m + fraction * (second.y_m - first.y_m)
    z = first.z_m + fraction * (second.z_m - first.z_m)

    radius = math.sqrt(x*x + y*y + z*z)

    return MagneticBoundaryPoint(
        ray_id=first.ray_id,
        x_m=x,
        y_m=y,
        z_m=z,
        radius_m=radius,
        threshold_t=threshold_t,
    )


def estimate_ray_boundary(
    measurements: Iterable[MagneticMeasurement],
    threshold_t: float,
) -> MagneticBoundaryPoint:
    """Estime un unique franchissement décroissant du seuil sur un rayon."""

    validate_threshold(threshold_t)

    points = sorted(
        measurements,
        key=lambda point: point.radius_m,
    )

    if len(points) < 2:
        raise ValueError("Au moins deux mesures sont nécessaires.")

    ray_ids = {point.ray_id for point in points}

    if len(ray_ids) != 1:
        raise ValueError("Les mesures doivent appartenir à un seul rayon.")

    validate_collinear_ray(points)

    magnitudes = [
        point.field_magnitude_t for point in points
    ]

    candidates = []

    for index in range(len(points) - 1):
        first = points[index]
        second = points[index + 1]

        b1 = magnitudes[index]
        b2 = magnitudes[index + 1]

        if b1 > threshold_t and b2 < threshold_t:
            candidates.append(
                interpolate_crossing(first, second, threshold_t)
            )

        elif b1 < threshold_t and b2 > threshold_t:
            raise ValueError(
                "Franchissement dans le sens croissant."
            )

    for index in range(1, len(points) - 1):
        if magnitudes[index] == threshold_t:
            if (
                magnitudes[index - 1] > threshold_t
                and magnitudes[index + 1] < threshold_t
            ):
                point = points[index]

                candidates.append(
                    MagneticBoundaryPoint(
                        ray_id=point.ray_id,
                        x_m=point.x_m,
                        y_m=point.y_m,
                        z_m=point.z_m,
                        radius_m=point.radius_m,
                        threshold_t=threshold_t,
                    )
                )
            else:
                raise ValueError(
                    "Mesure au seuil sans encadrement décroissant non ambigu."
                )

    if len(candidates) != 1:
        raise ValueError(
            "Un unique franchissement décroissant est requis. "
            f"Nombre trouvé : {len(candidates)}."
        )

    return candidates[0]


def estimate_boundaries(
    measurements: Iterable[MagneticMeasurement],
    threshold_t: float,
) -> list[MagneticBoundaryPoint]:
    """Estime une frontière ponctuelle pour chaque rayon."""

    validate_threshold(threshold_t)

    grouped: dict[str, list[MagneticMeasurement]] = {}

    for point in measurements:
        grouped.setdefault(point.ray_id, []).append(point)

    if not grouped:
        raise ValueError("Aucune mesure fournie.")

    return [
        estimate_ray_boundary(group, threshold_t)
        for _, group in sorted(grouped.items())
    ]


def extend_boundary(
    boundaries: Iterable[MagneticBoundaryPoint],
    depth_m: float = 1.0,
) -> list[ExtendedBoundaryPoint]:
    """
    Prolonge chaque point radialement au-delà de la frontière.

    depth_m est une extension géométrique, non une mesure physique
    de la portée du champ ou de la distribution informationnelle.
    """

    validate_depth(depth_m)

    points = list(boundaries)

    if not points:
        raise ValueError("La frontière ne contient aucun point.")

    extended = []

    for point in points:
        if not math.isfinite(point.radius_m) or point.radius_m <= 0:
            raise ValueError("Rayon de frontière invalide.")

        scale = (point.radius_m + depth_m) / point.radius_m

        extended.append(
            ExtendedBoundaryPoint(
                ray_id=point.ray_id,
                x_m=point.x_m * scale,
                y_m=point.y_m * scale,
                z_m=point.z_m * scale,
                radius_m=point.radius_m + depth_m,
                extension_m=depth_m,
            )
        )

    return extended


# ---------------------------------------------------------------------
# EXEMPLE PYTHON NATIF — DONNÉES SYNTHÉTIQUES
# ---------------------------------------------------------------------

def example_measurements() -> list[MagneticMeasurement]:
    """
    Exemple de trois mesures sur un rayon.

    Les valeurs sont synthétiques et ne représentent pas une mesure
    expérimentale du champ magnétique humain.
    """

    return [
        MagneticMeasurement(
            ray_id="R1",
            x_m=0.10, y_m=0.0, z_m=0.0,
            bx_t=3e-12, by_t=0.0, bz_t=0.0,
        ),
        MagneticMeasurement(
            ray_id="R1",
            x_m=0.20, y_m=0.0, z_m=0.0,
            bx_t=2e-12, by_t=0.0, bz_t=0.0,
        ),
        MagneticMeasurement(
            ray_id="R1",
            x_m=0.30, y_m=0.0, z_m=0.0,
            bx_t=1e-12, by_t=0.0, bz_t=0.0,
        ),
    ]


def main() -> None:
    print("=" * 72)
    print("BIOFIELD MODEL — FRONTIÈRE MAGNÉTIQUE")
    print("VERSION PYTHON NATIVE")
    print("=" * 72)

    measurements = example_measurements()

    # Seuil illustratif uniquement.
    threshold_t = 1.5e-12

    boundaries = estimate_boundaries(
        measurements,
        threshold_t,
    )

    extended = extend_boundary(
        boundaries,
        depth_m=1.0,
    )

    print("\nDONNÉES SYNTHÉTIQUES")
    print(f"Nombre de mesures : {len(measurements)}")
    print(f"Seuil illustratif : {threshold_t:.3e} T")

    print("\nFRONTIÈRE ESTIMÉE")

    for point in boundaries:
        print(f"Rayon : {point.ray_id}")
        print(f"Distance : {point.radius_m:.6f} m")
        print(f"Coordonnées : ({point.x_m:.6f}, "
              f"{point.y_m:.6f}, {point.z_m:.6f}) m")

    print("\nEXTENSION GÉOMÉTRIQUE")

    for point in extended:
        print(f"Extension : {point.extension_m:.3f} m")
        print(f"Rayon prolongé : {point.radius_m:.6f} m")

    print("\nATTENTION")
    print("Exemple synthétique : aucune mesure humaine réelle.")
    print("Le seuil doit provenir d'un protocole instrumental.")
    print("L'extension ne prouve pas une présence informationnelle.")


# ---------------------------------------------------------------------
# TESTS UNITAIRES
# ---------------------------------------------------------------------

def synthetic_ray(
    ray_id="R1",
    magnitudes=(3e-12, 2e-12, 1e-12),
    radii=(0.1, 0.2, 0.3),
    direction=(1.0, 0.0, 0.0),
):
    return [
        MagneticMeasurement(
            ray_id=ray_id,
            x_m=r * direction[0],
            y_m=r * direction[1],
            z_m=r * direction[2],
            bx_t=b,
            by_t=0.0,
            bz_t=0.0,
        )
        for r, b in zip(radii, magnitudes)
    ]


class TestMagneticBoundary(unittest.TestCase):

    def test_01_field_magnitude(self):
        point = MagneticMeasurement("A", 0.1, 0, 0, 3, 4, 0)
        self.assertAlmostEqual(point.field_magnitude_t, 5.0)

    def test_02_radius(self):
        point = MagneticMeasurement("A", 0.3, 0.4, 0, 1, 0, 0)
        self.assertAlmostEqual(point.radius_m, 0.5)

    def test_03_interpolation(self):
        result = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        self.assertAlmostEqual(result.radius_m, 0.25)

    def test_04_threshold(self):
        result = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        self.assertEqual(result.threshold_t, 1.5e-12)

    def test_05_coordinates(self):
        result = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        self.assertAlmostEqual(result.x_m, 0.25)
        self.assertAlmostEqual(result.y_m, 0.0)

    def test_06_extension_radius(self):
        boundary = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        result = extend_boundary([boundary], 1.0)
        self.assertAlmostEqual(result[0].radius_m, 1.25)

    def test_07_extension_coordinates(self):
        boundary = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        result = extend_boundary([boundary], 1.0)[0]
        self.assertAlmostEqual(result.x_m, 1.25)

    def test_08_multiple_rays(self):
        ray1 = synthetic_ray("R1")
        ray2 = synthetic_ray(
            "R2",
            direction=(0.0, 1.0, 0.0),
        )
        result = estimate_boundaries(ray1 + ray2, 1.5e-12)
        self.assertEqual(len(result), 2)

    def test_09_no_crossing(self):
        points = synthetic_ray(
            magnitudes=(3e-12, 2e-12, 1.8e-12)
        )
        with self.assertRaises(ValueError):
            estimate_ray_boundary(points, 1.5e-12)

    def test_10_multiple_crossings(self):
        points = synthetic_ray(
            magnitudes=(3e-12, 1e-12, 3e-12, 1e-12),
            radii=(0.1, 0.2, 0.3, 0.4),
        )
        with self.assertRaises(ValueError):
            estimate_ray_boundary(points, 1.5e-12)

    def test_11_non_collinear_ray(self):
        points = synthetic_ray()
        points.append(
            MagneticMeasurement(
                "R1", 0.0, 0.4, 0.0,
                0.5e-12, 0.0, 0.0,
            )
        )
        with self.assertRaises(ValueError):
            estimate_ray_boundary(points, 1.5e-12)

    def test_12_invalid_threshold(self):
        with self.assertRaises(ValueError):
            estimate_ray_boundary(synthetic_ray(), 0.0)

    def test_13_invalid_extension(self):
        boundary = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        with self.assertRaises(ValueError):
            extend_boundary([boundary], 0.0)

    def test_14_exact_threshold(self):
        points = synthetic_ray(
            magnitudes=(3e-12, 1.5e-12, 1e-12),
            radii=(0.1, 0.2, 0.3),
        )
        result = estimate_ray_boundary(points, 1.5e-12)
        self.assertAlmostEqual(result.radius_m, 0.2)

    def test_15_empty_extension(self):
        with self.assertRaises(ValueError):
            extend_boundary([], 1.0)


if __name__ == "__main__":
    main()
PY
