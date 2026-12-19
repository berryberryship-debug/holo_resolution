
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — BRIDGE FRONTIÈRE / ENFOUISSEMENT

Relie les points de frontière magnétique aux couches géométriques
du module biofield_enfouissement_geometry.py.

Les rayons sont traités individuellement.
Les couches sphériques équivalentes ne sont PAS additionnées :
plusieurs rayons peuvent décrire la même région spatiale.

Aucune présence d'information au-delà de la frontière magnétique
n'est déduite de cette opération géométrique.
"""

from __future__ import annotations

import math
import unittest

from dataclasses import dataclass
from typing import Iterable

from biofield_magnetic_boundary import MagneticBoundaryPoint
from biofield_enfouissement_geometry import (
    DetectionBoundary,
    EnfouissementLayer,
    build_enfouissement_layer,
)


DEFAULT_DEPTH_M = 1.0
EPSILON = 1e-12


@dataclass(frozen=True)
class RayEnfouissementLink:
    """Association entre une frontière mesurée et une couche radiale."""

    ray_id: str
    threshold_t: float
    boundary_radius_m: float
    layer: EnfouissementLayer


def validate_depth(depth_m: float) -> None:
    if not math.isfinite(depth_m) or depth_m <= 0.0:
        raise ValueError(
            "La profondeur doit être finie et strictement positive."
        )


def validate_boundary(
    point: MagneticBoundaryPoint,
) -> None:
    if not point.ray_id.strip():
        raise ValueError("Identifiant de rayon vide.")

    if (
        not math.isfinite(point.radius_m)
        or point.radius_m <= 0.0
    ):
        raise ValueError("Rayon de frontière invalide.")

    if (
        not math.isfinite(point.x_m)
        or not math.isfinite(point.y_m)
        or not math.isfinite(point.z_m)
    ):
        raise ValueError("Coordonnées non finies.")

    if (
        not math.isfinite(point.threshold_t)
        or point.threshold_t <= 0.0
    ):
        raise ValueError("Seuil magnétique invalide.")


def build_ray_links(
    boundaries: Iterable[MagneticBoundaryPoint],
    depth_m: float = DEFAULT_DEPTH_M,
) -> list[RayEnfouissementLink]:
    """
    Construit une couche d'enfouissement pour chaque rayon.

    Chaque couche commence au rayon de frontière mesuré et se termine
    à une distance depth_m au-delà de cette frontière.
    """

    validate_depth(depth_m)

    points = list(boundaries)

    if not points:
        raise ValueError("Aucune frontière magnétique fournie.")

    ray_ids = [point.ray_id for point in points]

    if len(ray_ids) != len(set(ray_ids)):
        raise ValueError("Identifiants de rayons dupliqués.")

    links = []

    for point in sorted(points, key=lambda item: item.ray_id):
        validate_boundary(point)

        detection = DetectionBoundary(
            radius_m=point.radius_m,
            threshold_tesla=point.threshold_t,
        )

        layer = build_enfouissement_layer(
            detection,
            depth_m=depth_m,
        )

        expected_outer = point.radius_m + depth_m

        if not math.isclose(
            layer.inner_radius_m,
            point.radius_m,
            rel_tol=EPSILON,
            abs_tol=EPSILON,
        ):
            raise RuntimeError(
                "Le rayon intérieur de la couche ne correspond "
                "pas à la frontière magnétique."
            )

        if not math.isclose(
            layer.outer_radius_m,
            expected_outer,
            rel_tol=EPSILON,
            abs_tol=EPSILON,
        ):
            raise RuntimeError(
                "Le rayon extérieur de la couche est incohérent."
            )

        links.append(
            RayEnfouissementLink(
                ray_id=point.ray_id,
                threshold_t=point.threshold_t,
                boundary_radius_m=point.radius_m,
                layer=layer,
            )
        )

    return links


def display_links(
    links: Iterable[RayEnfouissementLink],
) -> None:
    links = list(links)

    print("=" * 72)
    print("BIOFIELD MODEL — BRIDGE FRONTIÈRE / ENFOUISSEMENT")
    print("=" * 72)

    if not links:
        print("Aucune couche à afficher.")
        return

    for link in links:
        layer = link.layer

        print()
        print(f"Rayon : {link.ray_id}")
        print(f"Seuil magnétique : {link.threshold_t:.6e} T")
        print(
            f"Frontière mesurée : "
            f"{link.boundary_radius_m:.6f} m"
        )
        print(
            f"Rayon intérieur : "
            f"{layer.inner_radius_m:.6f} m"
        )
        print(
            f"Rayon extérieur : "
            f"{layer.outer_radius_m:.6f} m"
        )
        print(f"Épaisseur : {layer.depth_m:.6f} m")
        print(
            f"Volume sphérique équivalent : "
            f"{layer.volume_m3:.9f} m³"
        )
        print(
            f"Volume sphérique équivalent : "
            f"{layer.volume_mm3:.3f} mm³"
        )

    print()
    print("INTERPRÉTATION")
    print(
        "Chaque couche représente une construction géométrique "
        "radiale individuelle."
    )
    print(
        "Les volumes des rayons ne doivent pas être additionnés."
    )
    print(
        "Aucune distribution informationnelle au-delà du seuil "
        "magnétique n'est démontrée."
    )


def synthetic_boundaries() -> list[MagneticBoundaryPoint]:
    """Données synthétiques destinées aux tests et à la démonstration."""

    return [
        MagneticBoundaryPoint(
            ray_id="R1",
            x_m=0.25,
            y_m=0.0,
            z_m=0.0,
            radius_m=0.25,
            threshold_t=1.5e-12,
        ),
        MagneticBoundaryPoint(
            ray_id="R2",
            x_m=0.0,
            y_m=0.30,
            z_m=0.0,
            radius_m=0.30,
            threshold_t=1.5e-12,
        ),
        MagneticBoundaryPoint(
            ray_id="R3",
            x_m=0.0,
            y_m=0.0,
            z_m=0.20,
            radius_m=0.20,
            threshold_t=1.5e-12,
        ),
    ]


class TestBoundaryEnfouissementBridge(unittest.TestCase):

    def test_01_single_boundary(self):
        links = build_ray_links(
            synthetic_boundaries()[:1]
        )
        self.assertEqual(len(links), 1)

    def test_02_multiple_boundaries(self):
        links = build_ray_links(
            synthetic_boundaries()
        )
        self.assertEqual(len(links), 3)

    def test_03_inner_radius(self):
        links = build_ray_links(
            synthetic_boundaries()
        )
        self.assertAlmostEqual(
            links[0].layer.inner_radius_m,
            0.25,
        )

    def test_04_outer_radius(self):
        links = build_ray_links(
            synthetic_boundaries()
        )
        self.assertAlmostEqual(
            links[0].layer.outer_radius_m,
            1.25,
        )

    def test_05_custom_depth(self):
        links = build_ray_links(
            synthetic_boundaries()[:1],
            depth_m=0.5,
        )
        self.assertAlmostEqual(
            links[0].layer.outer_radius_m,
            0.75,
        )

    def test_06_empty_boundaries(self):
        with self.assertRaises(ValueError):
            build_ray_links([])

    def test_07_invalid_depth(self):
        with self.assertRaises(ValueError):
            build_ray_links(
                synthetic_boundaries(),
                depth_m=0.0,
            )

    def test_08_duplicate_ray_ids(self):
        points = synthetic_boundaries()
        duplicate = points[0]

        with self.assertRaises(ValueError):
            build_ray_links(
                points + [duplicate]
            )

    def test_09_invalid_radius(self):
        point = MagneticBoundaryPoint(
            ray_id="BAD",
            x_m=0.0,
            y_m=0.0,
            z_m=0.0,
            radius_m=-0.1,
            threshold_t=1.5e-12,
        )

        with self.assertRaises(ValueError):
            build_ray_links([point])

    def test_10_invalid_threshold(self):
        point = MagneticBoundaryPoint(
            ray_id="BAD",
            x_m=0.2,
            y_m=0.0,
            z_m=0.0,
            radius_m=0.2,
            threshold_t=0.0,
        )

        with self.assertRaises(ValueError):
            build_ray_links([point])


def main() -> None:
    links = build_ray_links(
        synthetic_boundaries(),
        depth_m=DEFAULT_DEPTH_M,
    )
    display_links(links)


if __name__ == "__main__":
    main()
