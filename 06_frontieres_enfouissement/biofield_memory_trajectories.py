#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — TRAJECTOIRES SPATIALES DES MÉMOIRES

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Statut :
Prototype mathématique exploratoire. Les événements de mémoire, leurs
probabilités et leurs trajectoires sont des entrées du modèle, non des
mesures physiologiques établies.

Convention énergétique :
20 W pendant 0,5 s = 10 J. Cette référence sert uniquement de base
comptable. Aucune loi énergie-distance, aucun mécanisme de propagation
et aucun champ physique ne sont postulés par ce module.

Géométrie :
Chaque événement possède une trajectoire discrétisée en points 3D.
Le volume est reconstruit à partir de l'union des tubes voxelisés autour
des trajectoires retenues. Les événements latents restent enregistrés,
mais sont exclus de la reconstruction active par défaut.

Probabilités :
Pour chaque événement i, q_i est sa probabilité d'apparition.
Conditionnellement à son apparition, sa position est répartie entre les
voxels traversés selon une loi uniforme par défaut. La probabilité
d'occupation d'un voxel k par au moins un événement indépendant est :

    P_k = 1 - produit_i (1 - q_i r_ik)

où r_ik est la probabilité conditionnelle que l'événement i occupe k,
avec somme_k r_ik = 1 pour chaque événement i.

Le volume géométrique, le volume occupé attendu et le volume effectif
de participation sont trois quantités distinctes.
"""

from __future__ import annotations

import argparse
import math
import unittest
from dataclasses import dataclass
from typing import Iterable, Sequence

Point3D = tuple[float, float, float]

REFERENCE_POWER_W = 20.0
REFERENCE_DURATION_S = 0.5
REFERENCE_ENERGY_J = REFERENCE_POWER_W * REFERENCE_DURATION_S


def _point3(value: Sequence[float]) -> Point3D:
    if len(value) != 3:
        raise ValueError("Chaque point doit avoir exactement trois coordonnées.")
    point = (float(value[0]), float(value[1]), float(value[2]))
    if not all(math.isfinite(x) for x in point):
        raise ValueError("Les coordonnées doivent être finies.")
    return point


@dataclass(frozen=True)
class MemoryEvent:
    """Un événement de mémoire représenté par une trajectoire spatiale."""

    event_id: str
    trajectory: tuple[Point3D, ...]
    appearance_probability: float
    tube_radius: float = 0.25
    buried: bool = False
    energy_fraction: float = 0.0
    potential_volts: float | None = None

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event_id ne peut pas être vide.")
        normalized = tuple(_point3(p) for p in self.trajectory)
        if len(normalized) < 2:
            raise ValueError("Une trajectoire doit contenir au moins deux points.")
        object.__setattr__(self, "trajectory", normalized)

        q = float(self.appearance_probability)
        if not math.isfinite(q) or not 0.0 <= q <= 1.0:
            raise ValueError("appearance_probability doit être dans [0, 1].")
        object.__setattr__(self, "appearance_probability", q)

        radius = float(self.tube_radius)
        if not math.isfinite(radius) or radius < 0.0:
            raise ValueError("tube_radius doit être fini et positif ou nul.")
        object.__setattr__(self, "tube_radius", radius)

        fraction = float(self.energy_fraction)
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("energy_fraction doit être dans [0, 1].")
        object.__setattr__(self, "energy_fraction", fraction)

        if self.potential_volts is not None:
            voltage = float(self.potential_volts)
            if not math.isfinite(voltage):
                raise ValueError("potential_volts doit être fini.")
            object.__setattr__(self, "potential_volts", voltage)

    @property
    def origin(self) -> Point3D:
        return self.trajectory[0]

    @property
    def endpoint(self) -> Point3D:
        return self.trajectory[-1]

    @property
    def direct_distance(self) -> float:
        return _distance(self.origin, self.endpoint)

    @property
    def path_length(self) -> float:
        return sum(
            _distance(a, b)
            for a, b in zip(self.trajectory[:-1], self.trajectory[1:])
        )

    @property
    def state(self) -> str:
        return "latent" if self.buried else "active"


def _distance(a: Point3D, b: Point3D) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def _point_segment_distance(p: Point3D, a: Point3D, b: Point3D) -> float:
    ab = tuple(b[i] - a[i] for i in range(3))
    ap = tuple(p[i] - a[i] for i in range(3))
    denominator = sum(x * x for x in ab)
    if denominator == 0.0:
        return _distance(p, a)
    t = sum(ap[i] * ab[i] for i in range(3)) / denominator
    t = max(0.0, min(1.0, t))
    closest = tuple(a[i] + t * ab[i] for i in range(3))
    return _distance(p, closest)  # type: ignore[arg-type]


def _point_polyline_distance(p: Point3D, path: Sequence[Point3D]) -> float:
    return min(
        _point_segment_distance(p, a, b)
        for a, b in zip(path[:-1], path[1:])
    )


Voxel = tuple[int, int, int]


@dataclass(frozen=True)
class VolumeAudit:
    voxel_size: float
    voxel_count: int
    geometric_support_volume: float
    expected_occupied_volume: float
    effective_participation_volume: float
    occupancy_probabilities: dict[Voxel, float]
    normalized_contributions: dict[Voxel, float]
    included_event_ids: tuple[str, ...]
    excluded_latent_ids: tuple[str, ...]


def _candidate_voxels(
    event: MemoryEvent, voxel_size: float
) -> Iterable[Voxel]:
    radius = event.tube_radius
    points = event.trajectory
    half = voxel_size / 2.0

    mins = [
        min(p[i] for p in points) - radius - half
        for i in range(3)
    ]
    maxs = [
        max(p[i] for p in points) + radius + half
        for i in range(3)
    ]

    # A voxel is indexed by the integer coordinates of its center.
    ranges = []
    for axis in range(3):
        low = math.floor(mins[axis] / voxel_size - 0.5)
        high = math.ceil(maxs[axis] / voxel_size - 0.5)
        ranges.append(range(low, high + 1))

    tolerance = math.sqrt(3.0) * half
    for ix in ranges[0]:
        for iy in ranges[1]:
            for iz in ranges[2]:
                center = (
                    (ix + 0.5) * voxel_size,
                    (iy + 0.5) * voxel_size,
                    (iz + 0.5) * voxel_size,
                )
                # Conservative voxel intersection test: center distance
                # no greater than tube radius plus half the voxel diagonal.
                if _point_polyline_distance(center, points) <= radius + tolerance:
                    yield (ix, iy, iz)


def reconstruct_volume(
    events: Sequence[MemoryEvent],
    voxel_size: float = 0.25,
    include_latent: bool = False,
) -> VolumeAudit:
    """Reconstruit les volumes à partir des trajectoires voxelisées."""

    size = float(voxel_size)
    if not math.isfinite(size) or size <= 0.0:
        raise ValueError("voxel_size doit être strictement positif et fini.")

    selected = [event for event in events if include_latent or not event.buried]
    excluded = tuple(event.event_id for event in events if event.buried and not include_latent)

    # Pour chaque voxel, multiplication des probabilités de non-occupation.
    non_occupation: dict[Voxel, float] = {}
    contribution_mass: dict[Voxel, float] = {}

    for event in selected:
        voxels = sorted(set(_candidate_voxels(event, size)))
        if not voxels or event.appearance_probability == 0.0:
            continue

        conditional_position_probability = 1.0 / len(voxels)
        for voxel in voxels:
            event_voxel_probability = (
                event.appearance_probability * conditional_position_probability
            )
            non_occupation[voxel] = (
                non_occupation.get(voxel, 1.0) * (1.0 - event_voxel_probability)
            )
            contribution_mass[voxel] = (
                contribution_mass.get(voxel, 0.0) + event_voxel_probability
            )

    occupancy = {
        voxel: 1.0 - probability
        for voxel, probability in non_occupation.items()
    }
    cell_volume = size ** 3
    geometric_volume = len(occupancy) * cell_volume
    expected_volume = sum(occupancy.values()) * cell_volume

    total_mass = sum(contribution_mass.values())
    if total_mass > 0.0:
        normalized = {
            voxel: mass / total_mass
            for voxel, mass in contribution_mass.items()
        }
        concentration = sum(value * value for value in normalized.values())
        effective_volume = cell_volume / concentration if concentration > 0.0 else 0.0
    else:
        normalized = {}
        effective_volume = 0.0

    return VolumeAudit(
        voxel_size=size,
        voxel_count=len(occupancy),
        geometric_support_volume=geometric_volume,
        expected_occupied_volume=expected_volume,
        effective_participation_volume=effective_volume,
        occupancy_probabilities=occupancy,
        normalized_contributions=normalized,
        included_event_ids=tuple(event.event_id for event in selected),
        excluded_latent_ids=excluded,
    )


@dataclass(frozen=True)
class BurialAudit:
    active_ids: tuple[str, ...]
    latent_ids: tuple[str, ...]
    total_events: int


def audit_burial(events: Sequence[MemoryEvent]) -> BurialAudit:
    """Conserve l'identité des événements enfouis dans l'état latent."""
    active = tuple(event.event_id for event in events if not event.buried)
    latent = tuple(event.event_id for event in events if event.buried)
    return BurialAudit(active, latent, len(events))


@dataclass(frozen=True)
class EnergyAudit:
    reference_power_w: float
    reference_duration_s: float
    reference_energy_j: float
    allocated_fraction: float
    allocated_energy_j: float
    remaining_energy_j: float
    within_reference_budget: bool


def audit_energy(
    events: Sequence[MemoryEvent],
    reference_energy_j: float = REFERENCE_ENERGY_J,
) -> EnergyAudit:
    """Comptabilité énergétique seulement; aucune causalité n'est inférée."""
    energy = float(reference_energy_j)
    if not math.isfinite(energy) or energy < 0.0:
        raise ValueError("reference_energy_j doit être fini et positif ou nul.")
    fraction = sum(event.energy_fraction for event in events)
    allocated = fraction * energy
    return EnergyAudit(
        reference_power_w=REFERENCE_POWER_W,
        reference_duration_s=REFERENCE_DURATION_S,
        reference_energy_j=energy,
        allocated_fraction=fraction,
        allocated_energy_j=allocated,
        remaining_energy_j=energy - allocated,
        within_reference_budget=fraction <= 1.0 + 1e-12,
    )


def example_events() -> tuple[MemoryEvent, ...]:
    """Données synthétiques destinées à vérifier le fonctionnement du prototype."""
    return (
        MemoryEvent(
            "M01", ((0, 0, 0), (1, 0, 0), (2, 0.3, 0)),
            0.80, 0.20, False, 0.20
        ),
        MemoryEvent(
            "M02", ((0, 0, 0), (0, 1, 0), (0, 2, 0)),
            0.65, 0.20, True, 0.15
        ),
        MemoryEvent(
            "M03", ((1, 1, 0), (1, 1, 1), (1.5, 1.5, 1.5)),
            0.55, 0.25, True, 0.10
        ),
        MemoryEvent(
            "M04", ((-1, 0, 0), (-1, 1, 0), (-1, 2, 0)),
            0.40, 0.20, True, 0.10
        ),
    )


def print_report(events: Sequence[MemoryEvent], voxel_size: float) -> None:
    burial = audit_burial(events)
    energy = audit_energy(events)
    volume = reconstruct_volume(events, voxel_size=voxel_size)

    print("=" * 72)
    print("BIOFIELD MODEL — TRAJECTOIRES SPATIALES DES MÉMOIRES")
    print("=" * 72)
    print(f"Référence comptable : {energy.reference_power_w:.1f} W × "
          f"{energy.reference_duration_s:.3f} s = {energy.reference_energy_j:.3f} J")
    print("Cette référence n'est pas une loi de propagation.")
    print()
    print(f"Événements : {burial.total_events}")
    print(f"Actifs : {len(burial.active_ids)} — {', '.join(burial.active_ids) or 'aucun'}")
    print(f"Latents : {len(burial.latent_ids)} — {', '.join(burial.latent_ids) or 'aucun'}")
    print()
    print("TRAJECTOIRES")
    for event in events:
        print(
            f"{event.event_id}: état={event.state}, "
            f"origine={event.origin}, extrémité={event.endpoint}, "
            f"distance directe={event.direct_distance:.4f}, "
            f"longueur de trajectoire={event.path_length:.4f}, "
            f"probabilité={event.appearance_probability:.3f}"
        )
    print()
    print("RECONSTRUCTION ACTIVE")
    print(f"Pas voxel : {volume.voxel_size:g}")
    print(f"Nombre de voxels : {volume.voxel_count}")
    print(f"Support géométrique : {volume.geometric_support_volume:.6f} unités³")
    print(f"Volume occupé attendu : {volume.expected_occupied_volume:.6f} unités³")
    print(f"Volume effectif de participation : "
          f"{volume.effective_participation_volume:.6f} unités³")
    print(f"Événements latents exclus : {', '.join(volume.excluded_latent_ids) or 'aucun'}")
    print()
    print("COMPTABILITÉ ÉNERGÉTIQUE")
    print(f"Fraction allouée : {energy.allocated_fraction:.3f}")
    print(f"Énergie allouée : {energy.allocated_energy_j:.4f} J")
    print(f"Solde : {energy.remaining_energy_j:.4f} J")
    print(f"Dans le budget de référence : {energy.within_reference_budget}")
    print()
    print("NOTE : données synthétiques; unités spatiales arbitraires;")
    print("aucune mesure physiologique ni loi énergie-distance n'est établie.")


class TestMemoryEvent(unittest.TestCase):
    def test_origin_and_endpoint(self):
        event = example_events()[0]
        self.assertEqual(event.origin, (0.0, 0.0, 0.0))
        self.assertEqual(event.endpoint, (2.0, 0.3, 0.0))

    def test_direct_distance(self):
        event = MemoryEvent("x", ((0, 0, 0), (3, 4, 0)), 1.0)
        self.assertAlmostEqual(event.direct_distance, 5.0)

    def test_polyline_length(self):
        event = MemoryEvent("x", ((0, 0, 0), (3, 0, 0), (3, 4, 0)), 1.0)
        self.assertAlmostEqual(event.path_length, 7.0)

    def test_latent_state(self):
        self.assertEqual(example_events()[1].state, "latent")

    def test_reject_empty_id(self):
        with self.assertRaises(ValueError):
            MemoryEvent(" ", ((0, 0, 0), (1, 0, 0)), 0.5)

    def test_reject_short_trajectory(self):
        with self.assertRaises(ValueError):
            MemoryEvent("x", ((0, 0, 0),), 0.5)

    def test_reject_wrong_dimension(self):
        with self.assertRaises(ValueError):
            MemoryEvent("x", ((0, 0), (1, 0)), 0.5)

    def test_reject_nonfinite_coordinate(self):
        with self.assertRaises(ValueError):
            MemoryEvent("x", ((0, 0, 0), (math.inf, 0, 0)), 0.5)

    def test_reject_probability_out_of_range(self):
        with self.assertRaises(ValueError):
            MemoryEvent("x", ((0, 0, 0), (1, 0, 0)), 1.1)

    def test_reject_negative_radius(self):
        with self.assertRaises(ValueError):
            MemoryEvent("x", ((0, 0, 0), (1, 0, 0)), 0.5, -0.1)

    def test_reject_energy_fraction_out_of_range(self):
        with self.assertRaises(ValueError):
            MemoryEvent("x", ((0, 0, 0), (1, 0, 0)), 0.5, energy_fraction=1.2)

    def test_zero_radius_is_allowed(self):
        event = MemoryEvent("x", ((0, 0, 0), (1, 0, 0)), 0.5, 0.0)
        self.assertEqual(event.tube_radius, 0.0)


class TestGeometry(unittest.TestCase):
    def test_point_segment_distance(self):
        self.assertAlmostEqual(
            _point_segment_distance((1, 1, 0), (0, 0, 0), (2, 0, 0)),
            1.0,
        )

    def test_degenerate_segment_distance(self):
        self.assertAlmostEqual(
            _point_segment_distance((1, 0, 0), (0, 0, 0), (0, 0, 0)),
            1.0,
        )

    def test_reject_zero_voxel_size(self):
        with self.assertRaises(ValueError):
            reconstruct_volume(example_events(), 0.0)

    def test_reject_negative_voxel_size(self):
        with self.assertRaises(ValueError):
            reconstruct_volume(example_events(), -0.1)

    def test_active_reconstruction_excludes_latent(self):
        result = reconstruct_volume(example_events(), 0.5)
        self.assertEqual(result.included_event_ids, ("M01",))
        self.assertEqual(set(result.excluded_latent_ids), {"M02", "M03", "M04"})

    def test_include_latent(self):
        result = reconstruct_volume(example_events(), 0.5, include_latent=True)
        self.assertEqual(len(result.included_event_ids), 4)
        self.assertEqual(result.excluded_latent_ids, ())

    def test_geometric_volume_nonnegative(self):
        result = reconstruct_volume(example_events(), 0.5)
        self.assertGreaterEqual(result.geometric_support_volume, 0.0)

    def test_expected_volume_not_above_geometric_support(self):
        result = reconstruct_volume(example_events(), 0.5, include_latent=True)
        self.assertLessEqual(
            result.expected_occupied_volume,
            result.geometric_support_volume + 1e-12,
        )

    def test_occupancy_probabilities_in_unit_interval(self):
        result = reconstruct_volume(example_events(), 0.5, include_latent=True)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in result.occupancy_probabilities.values()))

    def test_normalized_contributions_sum_to_one(self):
        result = reconstruct_volume(example_events(), 0.5, include_latent=True)
        self.assertAlmostEqual(sum(result.normalized_contributions.values()), 1.0)

    def test_effective_volume_nonnegative(self):
        result = reconstruct_volume(example_events(), 0.5, include_latent=True)
        self.assertGreaterEqual(result.effective_participation_volume, 0.0)

    def test_empty_event_list(self):
        result = reconstruct_volume([], 0.5)
        self.assertEqual(result.voxel_count, 0)
        self.assertEqual(result.expected_occupied_volume, 0.0)
        self.assertEqual(result.effective_participation_volume, 0.0)


class TestAudits(unittest.TestCase):
    def test_burial_preserves_all_events(self):
        result = audit_burial(example_events())
        self.assertEqual(result.total_events, 4)
        self.assertEqual(len(result.active_ids) + len(result.latent_ids), 4)

    def test_energy_reference_is_ten_joules(self):
        self.assertAlmostEqual(REFERENCE_ENERGY_J, 10.0)

    def test_energy_fraction_accounting(self):
        result = audit_energy(example_events())
        self.assertAlmostEqual(result.allocated_fraction, 0.55)
        self.assertAlmostEqual(result.allocated_energy_j, 5.5)
        self.assertAlmostEqual(result.remaining_energy_j, 4.5)

    def test_energy_budget_flag(self):
        self.assertTrue(audit_energy(example_events()).within_reference_budget)

    def test_energy_over_budget_flag(self):
        events = (
            MemoryEvent("a", ((0, 0, 0), (1, 0, 0)), 0.5, energy_fraction=0.7),
            MemoryEvent("b", ((0, 0, 0), (1, 0, 0)), 0.5, energy_fraction=0.6),
        )
        self.assertFalse(audit_energy(events).within_reference_budget)

    def test_reject_negative_reference_energy(self):
        with self.assertRaises(ValueError):
            audit_energy([], -1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voxel-size", type=float, default=0.25)
    parser.add_argument("--include-latent", action="store_true")
    args = parser.parse_args()

    events = example_events()
    if args.include_latent:
        print("Option --include-latent : les événements latents sont inclus.")
        volume = reconstruct_volume(events, args.voxel_size, include_latent=True)
        print(f"Volume avec événements latents : "
              f"{volume.expected_occupied_volume:.6f} unités³")
        print(f"Support géométrique : {volume.geometric_support_volume:.6f} unités³")
    else:
        print_report(events, args.voxel_size)


if __name__ == "__main__":
    main()
