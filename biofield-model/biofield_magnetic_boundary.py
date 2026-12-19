
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — FRONTIÈRE MAGNÉTIQUE OPÉRATIONNELLE

Estimation du franchissement d'un seuil magnétique sur plusieurs
directions radiales et prolongement géométrique paramétrable.

Unités :
- coordonnées : mètres
- champ magnétique : teslas
- seuil : teslas
- extension : mètres

Limite :
Le prolongement géométrique ne démontre pas une présence
d'information au-delà de la frontière magnétique.
"""

from __future__ import annotations

import csv
import math
import unittest

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


EPSILON = 1e-10


@dataclass(frozen=True)
class MagneticMeasurement:
    ray_id: str
    x_m: float
    y_m: float
    z_m: float
    bx_t: float
    by_t: float
    bz_t: float

    def __post_init__(self) -> None:
        if not self.ray_id.strip():
            raise ValueError("ray_id ne peut pas être vide.")

        values = (
            self.x_m, self.y_m, self.z_m,
            self.bx_t, self.by_t, self.bz_t,
        )

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Toutes les valeurs doivent être finies.")

        if self.radius_m <= 0.0:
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
    ray_id: str
    x_m: float
    y_m: float
    z_m: float
    radius_m: float
    threshold_t: float


@dataclass(frozen=True)
class ExtendedBoundaryPoint:
    ray_id: str
    x_m: float
    y_m: float
    z_m: float
    radius_m: float
    extension_m: float


def _validate_threshold(threshold_t: float) -> None:
    if not math.isfinite(threshold_t) or threshold_t <= 0.0:
        raise ValueError("Le seuil doit être fini et positif.")


def _validate_depth(depth_m: float) -> None:
    if not math.isfinite(depth_m) or depth_m <= 0.0:
        raise ValueError("La profondeur doit être finie et positive.")


def _validate_collinear_ray(
    measurements: list[MagneticMeasurement],
) -> None:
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
                f"Rayon {point.ray_id}: mesures non colinéaires."
            )


def _interpolate_crossing(
    first: MagneticMeasurement,
    second: MagneticMeasurement,
    threshold_t: float,
) -> MagneticBoundaryPoint:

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

    _validate_threshold(threshold_t)

    points = sorted(
        measurements,
        key=lambda item: item.radius_m,
    )

    if len(points) < 2:
        raise ValueError("Au moins deux mesures sont nécessaires.")

    ray_ids = {point.ray_id for point in points}

    if len(ray_ids) != 1:
        raise ValueError("Les mesures doivent appartenir à un seul rayon.")

    _validate_collinear_ray(points)

    magnitudes = [p.field_magnitude_t for p in points]
    candidates: list[MagneticBoundaryPoint] = []

    for first, second, b1, b2 in zip(
        points[:-1],
        points[1:],
        magnitudes[:-1],
        magnitudes[1:],
    ):
        if b1 > threshold_t and b2 < threshold_t:
            candidates.append(
                _interpolate_crossing(first, second, threshold_t)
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
                    "Mesure au seuil sans encadrement décroissant."
                )

    if len(candidates) != 1:
        raise ValueError(
            "Un unique franchissement décroissant est requis; "
            f"{len(candidates)} trouvé(s)."
        )

    return candidates[0]


def estimate_boundaries(
    measurements: Iterable[MagneticMeasurement],
    threshold_t: float,
) -> list[MagneticBoundaryPoint]:

    _validate_threshold(threshold_t)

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

    _validate_depth(depth_m)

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


def load_measurements_csv(
    path: str | Path,
) -> list[MagneticMeasurement]:

    required = {
        "ray_id", "x_m", "y_m", "z_m",
        "bx_t", "by_t", "bz_t",
    }

    measurements = []

    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)

        if reader.fieldnames is None:
            raise ValueError("Le CSV ne contient pas d'en-tête.")

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                "Colonnes manquantes : " + ", ".join(sorted(missing))
            )

        for line_number, row in enumerate(reader, start=2):
            try:
                measurements.append(
                    MagneticMeasurement(
                        ray_id=row["ray_id"],
                        x_m=float(row["x_m"]),
                        y_m=float(row["y_m"]),
                        z_m=float(row["z_m"]),
                        bx_t=float(row["bx_t"]),
                        by_t=float(row["by_t"]),
                        bz_t=float(row["bz_t"]),
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Erreur CSV à la ligne {line_number}: {error}"
                ) from error

    if not measurements:
        raise ValueError("Le CSV ne contient aucune mesure.")

    return measurements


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

    def test_03_linear_interpolation(self):
        result = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        self.assertAlmostEqual(result.radius_m, 0.25)

    def test_04_boundary_threshold(self):
        result = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        self.assertEqual(result.threshold_t, 1.5e-12)

    def test_05_boundary_direction(self):
        result = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        self.assertAlmostEqual(result.x_m, 0.25)
        self.assertAlmostEqual(result.y_m, 0.0)

    def test_06_extension_one_metre(self):
        boundary = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        result = extend_boundary([boundary], 1.0)
        self.assertAlmostEqual(result[0].radius_m, 1.25)

    def test_07_extension_coordinates(self):
        boundary = estimate_ray_boundary(synthetic_ray(), 1.5e-12)
        result = extend_boundary([boundary], 1.0)[0]
        self.assertAlmostEqual(result.x_m, 1.25)

    def test_08_multiple_rays(self):
        ray1 = synthetic_ray("R1")
        ray2 = synthetic_ray("R2", direction=(0.0, 1.0, 0.0))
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
            MagneticMeasurement("R1", 0.0, 0.4, 0.0, 0.5e-12, 0, 0)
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

    def test_14_exact_threshold_sample(self):
        points = synthetic_ray(
            magnitudes=(3e-12, 1.5e-12, 1e-12),
            radii=(0.1, 0.2, 0.3),
        )
        result = estimate_ray_boundary(points, 1.5e-12)
        self.assertAlmostEqual(result.radius_m, 0.2)

    def test_15_empty_extension(self):
        with self.assertRaises(ValueError):
            extend_boundary([], 1.0)


def main():
    print("=" * 72)
    print("BIOFIELD MODEL — FRONTIÈRE MAGNÉTIQUE OPÉRATIONNELLE")
    print("=" * 72)
    print("Exemple synthétique :")
    measurements = synthetic_ray()
    threshold = 1.5e-12
    boundary = estimate_boundaries(measurements, threshold)
    extended = extend_boundary(boundary, depth_m=1.0)

    for point, extension in zip(boundary, extended):
        print(f"Rayon : {point.ray_id}")
        print(f"Seuil : {point.threshold_t:.3e} T")
        print(f"Frontière : {point.radius_m:.4f} m")
        print(f"Extension géométrique : {extension.radius_m:.4f} m")

    print()
    print("Données synthétiques uniquement.")
    print("L'extension ne démontre aucune présence informationnelle.")


if __name__ == "__main__":
    main()
