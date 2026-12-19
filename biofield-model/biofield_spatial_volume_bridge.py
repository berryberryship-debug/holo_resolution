
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — PONT SPATIAL MAGNÉTIQUE / MÉMORIEL

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Rôle :
- relier les frontières magnétiques estimées aux trajectoires mémorielles ;
- prolonger géométriquement les frontières ;
- classer les points mémoriels sur les directions effectivement mesurées ;
- calculer séparément les volumes issus des trajectoires.

Important :
- aucune enveloppe 3D fermée n'est inférée à partir de rayons incomplets ;
- aucune présence informationnelle n'est déduite du champ magnétique ;
- les coordonnées mémorielles doivent être converties explicitement en mètres ;
- l'énergie reste une comptabilité indépendante ;
- les événements latents sont exclus par défaut de la reconstruction active.

Dépendances locales :
    biofield_magnetic_boundary.py
    biofield_memory_trajectories.py
"""

from __future__ import annotations

import argparse
import math
import unittest

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

from biofield_magnetic_boundary import (
    MagneticMeasurement,
    MagneticBoundaryPoint,
    ExtendedBoundaryPoint,
    estimate_boundaries,
    extend_boundary,
    load_measurements_csv,
    synthetic_ray,
)

from biofield_memory_trajectories import (
    MemoryEvent,
    VolumeAudit,
    example_events,
    reconstruct_volume,
    _candidate_voxels,
)


# ============================================================
# 1. STRUCTURES DE RÉSULTAT
# ============================================================

@dataclass(frozen=True)
class PointClassification:
    event_id: str
    point_index: int
    radial_distance_m: float
    matched_ray_id: str | None
    angular_difference_deg: float | None
    classification: str


@dataclass(frozen=True)
class SpatialVolumeAudit:
    voxel_size_m: float
    voxel_count: int
    geometric_support_m3: float
    expected_occupied_m3: float
    effective_participation_m3: float


@dataclass(frozen=True)
class BridgeAudit:
    threshold_t: float
    extension_m: float
    angular_tolerance_deg: float
    boundary_points: tuple[MagneticBoundaryPoint, ...]
    extended_points: tuple[ExtendedBoundaryPoint, ...]
    classifications: tuple[PointClassification, ...]
    volume: SpatialVolumeAudit
    closed_envelope_volume_m3: float | None


# ============================================================
# 2. VALIDATION ET CONVERSION
# ============================================================

def _positive_finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} doit être fini et strictement positif.")
    return value


def _angle_between(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))

    if na == 0.0 or nb == 0.0:
        raise ValueError("Une direction nulle ne définit pas d'angle.")

    cosine = sum(a[i] * b[i] for i in range(3)) / (na * nb)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def _scale_events_to_meters(
    events: Sequence[MemoryEvent],
    coordinate_scale_m: float,
) -> tuple[MemoryEvent, ...]:
    """
    coordinate_scale_m :
        nombre de mètres par unité de coordonnée d'origine.

    Exemple :
        1.0  : une unité d'origine vaut un mètre ;
        0.01 : une unité d'origine vaut un centimètre.
    """
    scale = _positive_finite(
        coordinate_scale_m,
        "coordinate_scale_m",
    )

    converted = []

    for event in events:
        trajectory_m = tuple(
            tuple(coordinate * scale for coordinate in point)
            for point in event.trajectory
        )

        converted.append(
            replace(
                event,
                trajectory=trajectory_m,
                tube_radius=event.tube_radius * scale,
            )
        )

    return tuple(converted)


# ============================================================
# 3. CONSTRUCTION DU JEU MAGNÉTIQUE SYNTHÉTIQUE
# ============================================================

def synthetic_measurements() -> list[MagneticMeasurement]:
    """
    Six directions orthogonales synthétiques.

    Elles servent à tester le raccordement logiciel.
    Elles ne constituent pas des mesures physiques.
    """
    directions = (
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
    )

    measurements = []

    for index, direction in enumerate(directions):
        measurements.extend(
            synthetic_ray(
                ray_id=f"R{index + 1}",
                direction=direction,
            )
        )

    return measurements


# ============================================================
# 4. CLASSIFICATION DES POINTS MÉMORIELS
# ============================================================

def classify_trajectory_points(
    events: Sequence[MemoryEvent],
    boundaries: Sequence[MagneticBoundaryPoint],
    extensions: Sequence[ExtendedBoundaryPoint],
    angular_tolerance_deg: float = 5.0,
) -> tuple[PointClassification, ...]:

    tolerance = float(angular_tolerance_deg)

    if not math.isfinite(tolerance) or not 0.0 <= tolerance <= 180.0:
        raise ValueError(
            "angular_tolerance_deg doit être compris entre 0 et 180."
        )

    extension_by_ray = {
        point.ray_id: point
        for point in extensions
    }

    if not boundaries:
        raise ValueError("Aucune frontière magnétique fournie.")

    results = []

    for event in events:
        for point_index, point in enumerate(event.trajectory):

            radius = math.sqrt(sum(value * value for value in point))

            if radius == 0.0:
                results.append(
                    PointClassification(
                        event_id=event.event_id,
                        point_index=point_index,
                        radial_distance_m=0.0,
                        matched_ray_id=None,
                        angular_difference_deg=None,
                        classification="origin",
                    )
                )
                continue

            candidates = []

            for boundary in boundaries:
                direction = (
                    boundary.x_m,
                    boundary.y_m,
                    boundary.z_m,
                )

                angle = _angle_between(point, direction)
                candidates.append((angle, boundary))

            angle, nearest = min(
                candidates,
                key=lambda item: item[0],
            )

            if angle > tolerance:
                results.append(
                    PointClassification(
                        event_id=event.event_id,
                        point_index=point_index,
                        radial_distance_m=radius,
                        matched_ray_id=None,
                        angular_difference_deg=angle,
                        classification="unmatched_direction",
                    )
                )
                continue

            extension = extension_by_ray[nearest.ray_id]

            if radius <= nearest.radius_m:
                status = "within_magnetic_boundary"
            elif radius <= extension.radius_m:
                status = "within_geometric_extension"
            else:
                status = "outside_geometric_extension"

            results.append(
                PointClassification(
                    event_id=event.event_id,
                    point_index=point_index,
                    radial_distance_m=radius,
                    matched_ray_id=nearest.ray_id,
                    angular_difference_deg=angle,
                    classification=status,
                )
            )

    return tuple(results)


# ============================================================
# 5. VOLUMES MÉMORIELS
# ============================================================

def audit_spatial_volumes(
    events: Sequence[MemoryEvent],
    voxel_size_m: float,
    include_latent: bool = False,
) -> SpatialVolumeAudit:

    size = _positive_finite(voxel_size_m, "voxel_size_m")

    selected = tuple(
        event
        for event in events
        if include_latent or not event.buried
    )

    # Le support géométrique est construit indépendamment
    # de la probabilité d'apparition.
    #
    # Ainsi, une trajectoire avec q = 0 peut appartenir
    # au support géométrique sans contribuer au volume occupé attendu.

    geometric_voxels = set()

    for event in selected:
        geometric_voxels.update(
            _candidate_voxels(event, size)
        )

    # Le module de trajectoires fournit les probabilités
    # d'occupation et le volume effectif de participation.
    probability_audit: VolumeAudit = reconstruct_volume(
        events,
        voxel_size=size,
        include_latent=include_latent,
    )

    cell_volume = size ** 3

    geometric_volume = len(geometric_voxels) * cell_volume

    return SpatialVolumeAudit(
        voxel_size_m=size,
        voxel_count=len(geometric_voxels),
        geometric_support_m3=geometric_volume,
        expected_occupied_m3=(
            probability_audit.expected_occupied_volume
        ),
        effective_participation_m3=(
            probability_audit.effective_participation_volume
        ),
    )


# ============================================================
# 6. PONT INTÉGRÉ
# ============================================================

def run_bridge(
    measurements: Iterable[MagneticMeasurement],
    events: Sequence[MemoryEvent],
    threshold_t: float,
    extension_m: float,
    coordinate_scale_m: float,
    voxel_size_m: float,
    angular_tolerance_deg: float = 5.0,
    include_latent: bool = False,
) -> BridgeAudit:

    threshold = _positive_finite(threshold_t, "threshold_t")
    extension_depth = _positive_finite(extension_m, "extension_m")

    converted_events = _scale_events_to_meters(
        events,
        coordinate_scale_m,
    )

    measurement_list = list(measurements)

    boundaries = estimate_boundaries(
        measurement_list,
        threshold,
    )

    extensions = extend_boundary(
        boundaries,
        depth_m=extension_depth,
    )

    classifications = classify_trajectory_points(
        converted_events,
        boundaries,
        extensions,
        angular_tolerance_deg=angular_tolerance_deg,
    )

    volume = audit_spatial_volumes(
        converted_events,
        voxel_size_m=voxel_size_m,
        include_latent=include_latent,
    )

    return BridgeAudit(
        threshold_t=threshold,
        extension_m=extension_depth,
        angular_tolerance_deg=angular_tolerance_deg,
        boundary_points=tuple(boundaries),
        extended_points=tuple(extensions),
        classifications=classifications,
        volume=volume,
        # Une enveloppe fermée exige une reconstruction de surface
        # à partir d'une couverture angulaire suffisante.
        closed_envelope_volume_m3=None,
    )


# ============================================================
# 7. RAPPORT
# ============================================================

def print_report(audit: BridgeAudit) -> None:

    print("=" * 76)
    print("BIOFIELD MODEL — PONT SPATIAL MAGNÉTIQUE / MÉMORIEL")
    print("=" * 76)

    print("\nFRONTIÈRES MAGNÉTIQUES")

    for boundary, extension in zip(
        audit.boundary_points,
        audit.extended_points,
    ):
        print(
            f"{boundary.ray_id}: "
            f"frontière={boundary.radius_m:.6f} m | "
            f"extension={extension.radius_m:.6f} m"
        )

    print("\nCLASSIFICATION DES TRAJECTOIRES")

    counts = {}

    for item in audit.classifications:
        counts[item.classification] = (
            counts.get(item.classification, 0) + 1
        )

    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")

    print("\nVOLUMES MÉMORIELS")

    volume = audit.volume

    print(f"Pas voxel : {volume.voxel_size_m:.6f} m")
    print(f"Nombre de voxels géométriques : {volume.voxel_count}")
    print(
        "Support géométrique : "
        f"{volume.geometric_support_m3:.9f} m³"
    )
    print(
        "Volume occupé attendu : "
        f"{volume.expected_occupied_m3:.9f} m³"
    )
    print(
        "Volume effectif de participation : "
        f"{volume.effective_participation_m3:.9f} m³"
    )

    print("\nENVELOPPE MAGNÉTIQUE")

    print(
        "Volume fermé : non calculé — "
        "couverture angulaire et surface 3D non établies."
    )

    print("\nLIMITES")

    print("- Les rayons non mesurés ne sont pas interpolés.")
    print("- Les directions non appariées restent non classées.")
    print("- L'extension est géométrique, pas informationnelle.")
    print("- Les volumes mémoriels dépendent des trajectoires fournies.")
    print("- Les données synthétiques ne constituent pas des mesures humaines.")


# ============================================================
# 8. TESTS
# ============================================================

class TestSpatialBridge(unittest.TestCase):

    def setUp(self):
        self.measurements = synthetic_measurements()
        self.events = example_events()

    def test_six_magnetic_directions(self):
        result = estimate_boundaries(
            self.measurements,
            1.5e-12,
        )
        self.assertEqual(len(result), 6)

    def test_boundary_radius(self):
        result = estimate_boundaries(
            self.measurements,
            1.5e-12,
        )
        self.assertAlmostEqual(result[0].radius_m, 0.25)

    def test_extension_radius(self):
        boundaries = estimate_boundaries(
            self.measurements,
            1.5e-12,
        )
        extensions = extend_boundary(boundaries, 1.0)
        self.assertAlmostEqual(extensions[0].radius_m, 1.25)

    def test_origin_is_classified(self):
        boundaries = estimate_boundaries(
            self.measurements,
            1.5e-12,
        )
        extensions = extend_boundary(boundaries, 1.0)
        result = classify_trajectory_points(
            self.events,
            boundaries,
            extensions,
        )
        self.assertEqual(result[0].classification, "origin")

    def test_unmatched_direction_is_preserved(self):
        event = MemoryEvent(
            "diagonal",
            ((0, 0, 0), (1, 1, 1)),
            0.5,
            0.1,
        )
        boundaries = estimate_boundaries(
            self.measurements,
            1.5e-12,
        )
        extensions = extend_boundary(boundaries, 1.0)
        result = classify_trajectory_points(
            (event,),
            boundaries,
            extensions,
            angular_tolerance_deg=5.0,
        )
        self.assertEqual(
            result[1].classification,
            "unmatched_direction",
        )

    def test_coordinate_conversion(self):
        converted = _scale_events_to_meters(
            self.events,
            0.01,
        )
        self.assertAlmostEqual(
            converted[0].endpoint[0],
            0.02,
        )
        self.assertAlmostEqual(
            converted[0].tube_radius,
            0.002,
        )

    def test_zero_probability_keeps_geometric_support(self):
        event = MemoryEvent(
            "zero",
            ((0, 0, 0), (1, 0, 0)),
            0.0,
            0.2,
        )
        result = audit_spatial_volumes(
            (event,),
            voxel_size_m=0.1,
        )
        self.assertGreater(result.geometric_support_m3, 0.0)
        self.assertEqual(result.expected_occupied_m3, 0.0)

    def test_latent_events_excluded_by_default(self):
        latent = MemoryEvent(
            "latent",
            ((0, 0, 0), (1, 0, 0)),
            0.8,
            0.2,
            buried=True,
        )
        result = audit_spatial_volumes(
            (latent,),
            voxel_size_m=0.1,
            include_latent=False,
        )
        self.assertEqual(result.geometric_support_m3, 0.0)

    def test_latent_events_can_be_included(self):
        latent = MemoryEvent(
            "latent",
            ((0, 0, 0), (1, 0, 0)),
            0.8,
            0.2,
            buried=True,
        )
        result = audit_spatial_volumes(
            (latent,),
            voxel_size_m=0.1,
            include_latent=True,
        )
        self.assertGreater(result.geometric_support_m3, 0.0)

    def test_no_closed_envelope_is_claimed(self):
        result = run_bridge(
            self.measurements,
            self.events,
            threshold_t=1.5e-12,
            extension_m=1.0,
            coordinate_scale_m=0.01,
            voxel_size_m=0.0025,
        )
        self.assertIsNone(result.closed_envelope_volume_m3)

    def test_invalid_coordinate_scale(self):
        with self.assertRaises(ValueError):
            _scale_events_to_meters(self.events, 0.0)

    def test_invalid_angular_tolerance(self):
        boundaries = estimate_boundaries(
            self.measurements,
            1.5e-12,
        )
        extensions = extend_boundary(boundaries, 1.0)
        with self.assertRaises(ValueError):
            classify_trajectory_points(
                self.events,
                boundaries,
                extensions,
                angular_tolerance_deg=181.0,
            )


# ============================================================
# 9. EXÉCUTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Pont spatial magnétique et mémoriel."
    )

    parser.add_argument(
        "--csv",
        help="CSV des mesures magnétiques.",
    )
    parser.add_argument(
        "--threshold-t",
        type=float,
        default=1.5e-12,
    )
    parser.add_argument(
        "--extension-m",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--coordinate-scale-m",
        type=float,
        required=True,
        help="Mètres par unité des coordonnées mémorielles.",
    )
    parser.add_argument(
        "--voxel-size-m",
        type=float,
        default=0.0025,
    )
    parser.add_argument(
        "--angular-tolerance-deg",
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--include-latent",
        action="store_true",
    )

    args = parser.parse_args()

    if args.csv:
        measurements = load_measurements_csv(args.csv)
        print("Source magnétique : CSV fourni.")
    else:
        measurements = synthetic_measurements()
        print("Source magnétique : directions synthétiques.")

    events = example_events()

    audit = run_bridge(
        measurements=measurements,
        events=events,
        threshold_t=args.threshold_t,
        extension_m=args.extension_m,
        coordinate_scale_m=args.coordinate_scale_m,
        voxel_size_m=args.voxel_size_m,
        angular_tolerance_deg=args.angular_tolerance_deg,
        include_latent=args.include_latent,
    )

    print_report(audit)


if __name__ == "__main__":
    main()
