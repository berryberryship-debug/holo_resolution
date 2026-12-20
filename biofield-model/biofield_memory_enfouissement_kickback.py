
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — GÉOMÉTRIE MÉMORIELLE, ENFOUISSEMENT ET KICKBACK

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

MODULE INTÉGRÉ
--------------
Ce module rassemble les fondations de :

1. TRAJECTOIRES SPATIALES DES MÉMOIRES
   - trajectoires 3D ;
   - événements actifs et latents ;
   - probabilités d'apparition ;
   - reconstruction voxelisée ;
   - volume géométrique et volume effectif.

2. GÉOMÉTRIE DE L'ENFOUISSEMENT
   - frontière de référence ;
   - couche d'enfouissement ;
   - subdivision radiale ;
   - distribution des contributions dans les couches.

3. KICKBACK MÉMORIEL
   - charge latente expressive et identitaire ;
   - sollicitation depuis le réseau actif ;
   - réponse rétroactive depuis l'extrémité latente ;
   - couplage des trajectoires ;
   - probabilité de réactivation.

4. VOLUME PROBABILISTE ÉMERGENT
   - distribution spatiale des probabilités ;
   - occupation probabiliste des voxels ;
   - volume effectif de participation ;
   - distribution radiale des contributions.

PRINCIPE
--------
Le volume n'est pas imposé comme un contenant physique préexistant.
Il est reconstruit à partir des distributions probabilistes spatiales.

Le kickback est un mécanisme mathématique exploratoire.
Il ne constitue pas une preuve d'un signal biologique extracérébral.

UNITÉS
------
Les coordonnées sont exprimées en unités spatiales abstraites (u).
Les volumes sont exprimés en u³.

La frontière sphérique est une référence géométrique paramétrable.
Elle ne représente pas une frontière biologique démontrée.

ÉNERGIE
-------
La référence 20 W × 0,5 s = 10 J est conservée comme comptabilité.
Elle n'intervient pas dans le calcul du kickback.

Dépendances : bibliothèque standard Python uniquement.
"""

from __future__ import annotations

import argparse
import math
import unittest

from dataclasses import dataclass, field
from typing import Iterable, Sequence


# ============================================================
# CONSTANTES
# ============================================================

REFERENCE_POWER_W = 20.0
REFERENCE_DURATION_S = 0.5
REFERENCE_ENERGY_J = REFERENCE_POWER_W * REFERENCE_DURATION_S

DEFAULT_VOXEL_SIZE = 0.25
DEFAULT_BOUNDARY_RADIUS = 0.15
DEFAULT_BURIAL_DEPTH = 1.0
DEFAULT_RADIAL_CELLS = 10
DEFAULT_COUPLING_SCALE = 0.50

EPSILON = 1e-12

Point3D = tuple[float, float, float]
Voxel = tuple[int, int, int]


# ============================================================
# VALIDATION ET GÉOMÉTRIE ÉLÉMENTAIRE
# ============================================================

def _point3(value: Sequence[float]) -> Point3D:
    if len(value) != 3:
        raise ValueError(
            "Chaque point doit avoir exactement trois coordonnées."
        )

    point = (
        float(value[0]),
        float(value[1]),
        float(value[2]),
    )

    if not all(math.isfinite(x) for x in point):
        raise ValueError("Les coordonnées doivent être finies.")

    return point


def _distance(a: Point3D, b: Point3D) -> float:
    return math.sqrt(
        sum((a[i] - b[i]) ** 2 for i in range(3))
    )


def _closest_point_on_segment(
    p: Point3D,
    a: Point3D,
    b: Point3D,
) -> Point3D:

    ab = tuple(b[i] - a[i] for i in range(3))
    ap = tuple(p[i] - a[i] for i in range(3))

    denominator = sum(x * x for x in ab)

    if denominator <= EPSILON:
        return a

    t = sum(
        ap[i] * ab[i]
        for i in range(3)
    ) / denominator

    t = max(0.0, min(1.0, t))

    return tuple(
        a[i] + t * ab[i]
        for i in range(3)
    )  # type: ignore[return-value]


def _point_segment_distance(
    p: Point3D,
    a: Point3D,
    b: Point3D,
) -> float:

    closest = _closest_point_on_segment(p, a, b)

    return _distance(p, closest)


def _point_polyline_distance(
    p: Point3D,
    path: Sequence[Point3D],
) -> float:

    return min(
        _point_segment_distance(p, a, b)
        for a, b in zip(path[:-1], path[1:])
    )


def _closest_point_on_polyline(
    p: Point3D,
    path: Sequence[Point3D],
) -> Point3D:

    best_point = path[0]
    best_distance = math.inf

    for a, b in zip(path[:-1], path[1:]):

        candidate = _closest_point_on_segment(p, a, b)
        distance = _distance(p, candidate)

        if distance < best_distance:
            best_distance = distance
            best_point = candidate

    return best_point


def _logistic(value: float) -> float:

    if value >= 0.0:
        z = math.exp(-min(value, 700.0))
        return 1.0 / (1.0 + z)

    z = math.exp(max(value, -700.0))
    return z / (1.0 + z)


# ============================================================
# INVESTISSEMENT EXPRESSIF ET IDENTITAIRE
# ============================================================

@dataclass(frozen=True)
class IdentityInvestment:
    """
    Représentation paramétrique de l'investissement latent.

    Les valeurs sont des paramètres abstraits compris entre 0 et 1.
    Elles ne constituent pas des mesures psychologiques validées.
    """

    expression: float = 0.0
    intention: float = 0.0
    conceptual_richness: float = 0.0
    vision: float = 0.0
    identity_relation: float = 0.0

    def __post_init__(self):

        for name in (
            "expression",
            "intention",
            "conceptual_richness",
            "vision",
            "identity_relation",
        ):

            value = float(getattr(self, name))

            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} doit être compris entre 0 et 1."
                )

            object.__setattr__(self, name, value)

    @property
    def latent_charge(self) -> float:
        """
        Charge latente pondérée.

        Les poids égaux constituent une convention initiale.
        Ils pourront être modifiés ou estimés ultérieurement.
        """

        values = (
            self.expression,
            self.intention,
            self.conceptual_richness,
            self.vision,
            self.identity_relation,
        )

        return sum(values) / len(values)


# ============================================================
# ÉVÉNEMENT MÉMORIEL
# ============================================================

@dataclass(frozen=True)
class MemoryEvent:
    event_id: str
    trajectory: tuple[Point3D, ...]

    appearance_probability: float

    tube_radius: float = 0.25
    buried: bool = False

    energy_fraction: float = 0.0
    potential_volts: float | None = None

    investment: IdentityInvestment = field(
        default_factory=IdentityInvestment
    )

    kickback_gain: float = 1.0

    def __post_init__(self):

        if not self.event_id.strip():
            raise ValueError("event_id ne peut pas être vide.")

        normalized = tuple(
            _point3(point)
            for point in self.trajectory
        )

        if len(normalized) < 2:
            raise ValueError(
                "Une trajectoire doit contenir au moins deux points."
            )

        object.__setattr__(
            self,
            "trajectory",
            normalized,
        )

        q = float(self.appearance_probability)

        if not math.isfinite(q) or not 0.0 <= q <= 1.0:
            raise ValueError(
                "appearance_probability doit être dans [0, 1]."
            )

        object.__setattr__(
            self,
            "appearance_probability",
            q,
        )

        radius = float(self.tube_radius)

        if not math.isfinite(radius) or radius < 0.0:
            raise ValueError(
                "tube_radius doit être positif ou nul."
            )

        object.__setattr__(
            self,
            "tube_radius",
            radius,
        )

        fraction = float(self.energy_fraction)

        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError(
                "energy_fraction doit être dans [0, 1]."
            )

        object.__setattr__(
            self,
            "energy_fraction",
            fraction,
        )

        gain = float(self.kickback_gain)

        if not math.isfinite(gain) or gain < 0.0:
            raise ValueError(
                "kickback_gain doit être positif ou nul."
            )

        object.__setattr__(
            self,
            "kickback_gain",
            gain,
        )

        if self.potential_volts is not None:

            voltage = float(self.potential_volts)

            if not math.isfinite(voltage):
                raise ValueError(
                    "potential_volts doit être fini."
                )

            object.__setattr__(
                self,
                "potential_volts",
                voltage,
            )

        if not isinstance(self.investment, IdentityInvestment):
            raise TypeError(
                "investment doit être un IdentityInvestment."
            )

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
            for a, b in zip(
                self.trajectory[:-1],
                self.trajectory[1:],
            )
        )

    @property
    def state(self) -> str:
        return "latent" if self.buried else "active"

    @property
    def latent_charge(self) -> float:
        return self.investment.latent_charge


# ============================================================
# GÉOMÉTRIE D'ENFOUISSEMENT
# ============================================================

@dataclass(frozen=True)
class DetectionBoundary:
    radius: float
    threshold: float | None = None

    def __post_init__(self):

        radius = float(self.radius)

        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError(
                "Le rayon doit être positif et fini."
            )

        object.__setattr__(self, "radius", radius)

        if self.threshold is not None:

            threshold = float(self.threshold)

            if not math.isfinite(threshold) or threshold <= 0.0:
                raise ValueError(
                    "Le seuil doit être positif et fini."
                )

            object.__setattr__(
                self,
                "threshold",
                threshold,
            )


@dataclass(frozen=True)
class EnfouissementLayer:

    inner_radius: float
    outer_radius: float

    @property
    def depth(self) -> float:
        return self.outer_radius - self.inner_radius

    @property
    def volume(self) -> float:

        return (
            4.0 * math.pi / 3.0
            * (
                self.outer_radius ** 3
                - self.inner_radius ** 3
            )
        )


@dataclass(frozen=True)
class RadialCell:

    index: int
    inner_radius: float
    outer_radius: float

    @property
    def volume(self) -> float:

        return (
            4.0 * math.pi / 3.0
            * (
                self.outer_radius ** 3
                - self.inner_radius ** 3
            )
        )


def build_enfouissement_layer(
    boundary: DetectionBoundary,
    depth: float = DEFAULT_BURIAL_DEPTH,
) -> EnfouissementLayer:

    depth = float(depth)

    if not math.isfinite(depth) or depth <= 0.0:
        raise ValueError(
            "La profondeur doit être positive et finie."
        )

    return EnfouissementLayer(
        inner_radius=boundary.radius,
        outer_radius=boundary.radius + depth,
    )


def subdivide_layer(
    layer: EnfouissementLayer,
    number_of_cells: int = DEFAULT_RADIAL_CELLS,
) -> tuple[RadialCell, ...]:

    if (
        not isinstance(number_of_cells, int)
        or number_of_cells < 1
    ):
        raise ValueError(
            "Le nombre de cellules doit être un entier >= 1."
        )

    cells = []

    for i in range(number_of_cells):

        inner = (
            layer.inner_radius
            + layer.depth * i / number_of_cells
        )

        outer = (
            layer.inner_radius
            + layer.depth * (i + 1) / number_of_cells
        )

        cells.append(
            RadialCell(
                index=i,
                inner_radius=inner,
                outer_radius=outer,
            )
        )

    return tuple(cells)


# ============================================================
# KICKBACK MÉMORIEL
# ============================================================

@dataclass(frozen=True)
class KickbackResult:

    latent_event_id: str
    active_event_id: str

    latent_charge: float
    approach_probability: float

    coupling_distance: float
    kickback_probability: float

    origin: Point3D
    destination: Point3D

    trajectory: tuple[Point3D, ...]

    @property
    def path_length(self) -> float:

        return sum(
            _distance(a, b)
            for a, b in zip(
                self.trajectory[:-1],
                self.trajectory[1:],
            )
        )


def calculate_kickbacks(
    events: Sequence[MemoryEvent],
    coupling_scale: float = DEFAULT_COUPLING_SCALE,
) -> tuple[KickbackResult, ...]:
    """
    Calcule les réponses rétroactives des événements enfouis.

    Mécanisme exploratoire :

    1. Une trajectoire active constitue une sollicitation.
    2. La distance entre cette trajectoire et l'extrémité latente
       détermine un facteur de couplage.
    3. La charge latente contribue à la réponse.
    4. Une trajectoire de retour relie l'extrémité enfouie au
       point le plus proche du réseau actif.

    La formule n'est pas une loi biologique établie.
    """

    scale = float(coupling_scale)

    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            "coupling_scale doit être positif et fini."
        )

    active_events = [
        event for event in events
        if not event.buried
    ]

    latent_events = [
        event for event in events
        if event.buried
    ]

    results = []

    for latent in latent_events:

        if not active_events:
            continue

        best_active = None
        best_point = None
        best_distance = math.inf

        approach_nonresponse = 1.0

        for active in active_events:

            distance = _point_polyline_distance(
                latent.endpoint,
                active.trajectory,
            )

            proximity = math.exp(
                -distance / scale
            )

            approach = (
                active.appearance_probability
                * proximity
            )

            approach_nonresponse *= (
                1.0 - approach
            )

            if distance < best_distance:

                best_distance = distance
                best_active = active

                best_point = _closest_point_on_polyline(
                    latent.endpoint,
                    active.trajectory,
                )

        if best_active is None or best_point is None:
            continue

        approach_probability = (
            1.0 - approach_nonresponse
        )

        latent_charge = latent.latent_charge

        # Réponse rétroactive dépendant de la charge latente
        # et de la sollicitation du réseau actif.
        response_strength = (
            latent.kickback_gain
            * latent_charge
            * approach_probability
        )

        kickback_probability = (
            latent.appearance_probability
            * (
                1.0
                - math.exp(-response_strength)
            )
        )

        kickback_probability = max(
            0.0,
            min(1.0, kickback_probability),
        )

        results.append(
            KickbackResult(
                latent_event_id=latent.event_id,
                active_event_id=best_active.event_id,
                latent_charge=latent_charge,
                approach_probability=approach_probability,
                coupling_distance=best_distance,
                kickback_probability=kickback_probability,
                origin=latent.endpoint,
                destination=best_point,
                trajectory=(
                    latent.endpoint,
                    best_point,
                ),
            )
        )

    return tuple(results)


# ============================================================
# VOXÉLISATION DES TRAJECTOIRES
# ============================================================

@dataclass(frozen=True)
class ProbabilisticPath:

    path_id: str
    trajectory: tuple[Point3D, ...]
    probability: float
    tube_radius: float


def _candidate_voxels(
    path: Sequence[Point3D],
    radius: float,
    voxel_size: float,
) -> Iterable[Voxel]:

    half = voxel_size / 2.0

    mins = [
        min(p[i] for p in path) - radius - half
        for i in range(3)
    ]

    maxs = [
        max(p[i] for p in path) + radius + half
        for i in range(3)
    ]

    ranges = []

    for axis in range(3):

        low = math.floor(
            mins[axis] / voxel_size - 0.5
        )

        high = math.ceil(
            maxs[axis] / voxel_size - 0.5
        )

        ranges.append(
            range(low, high + 1)
        )

    tolerance = math.sqrt(3.0) * half

    for ix in ranges[0]:
        for iy in ranges[1]:
            for iz in ranges[2]:

                center = (
                    (ix + 0.5) * voxel_size,
                    (iy + 0.5) * voxel_size,
                    (iz + 0.5) * voxel_size,
                )

                if (
                    _point_polyline_distance(center, path)
                    <= radius + tolerance
                ):
                    yield (ix, iy, iz)


# ============================================================
# RECONSTRUCTION DU VOLUME PROBABILISTE
# ============================================================

@dataclass(frozen=True)
class VolumeAudit:

    voxel_size: float
    voxel_count: int

    geometric_support_volume: float
    expected_occupied_volume: float
    effective_participation_volume: float

    occupancy_probabilities: dict[Voxel, float]
    normalized_contributions: dict[Voxel, float]

    included_path_ids: tuple[str, ...]


def reconstruct_probability_volume(
    paths: Sequence[ProbabilisticPath],
    voxel_size: float = DEFAULT_VOXEL_SIZE,
) -> VolumeAudit:
    """
    Reconstruit le volume à partir des probabilités spatiales.

    P(k) = 1 - produit_i (1 - q_i r_ik)

    Le volume est donc une conséquence de la distribution
    probabiliste des trajectoires retenues.
    """

    size = float(voxel_size)

    if not math.isfinite(size) or size <= 0.0:
        raise ValueError(
            "voxel_size doit être positif et fini."
        )

    non_occupation: dict[Voxel, float] = {}
    contribution_mass: dict[Voxel, float] = {}

    included_ids = []

    for path in paths:

        probability = float(path.probability)

        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                "Une probabilité de trajectoire doit être dans [0, 1]."
            )

        if probability == 0.0:
            continue

        voxels = sorted(
            set(
                _candidate_voxels(
                    path.trajectory,
                    path.tube_radius,
                    size,
                )
            )
        )

        if not voxels:
            continue

        included_ids.append(path.path_id)

        conditional_probability = (
            1.0 / len(voxels)
        )

        for voxel in voxels:

            event_probability = (
                probability * conditional_probability
            )

            non_occupation[voxel] = (
                non_occupation.get(voxel, 1.0)
                * (1.0 - event_probability)
            )

            contribution_mass[voxel] = (
                contribution_mass.get(voxel, 0.0)
                + event_probability
            )

    occupancy = {
        voxel: 1.0 - probability
        for voxel, probability in non_occupation.items()
    }

    cell_volume = size ** 3

    geometric_volume = (
        len(occupancy) * cell_volume
    )

    expected_volume = (
        sum(occupancy.values()) * cell_volume
    )

    total_mass = sum(
        contribution_mass.values()
    )

    if total_mass > 0.0:

        normalized = {
            voxel: mass / total_mass
            for voxel, mass in contribution_mass.items()
        }

        concentration = sum(
            value ** 2
            for value in normalized.values()
        )

        effective_volume = (
            cell_volume / concentration
            if concentration > 0.0
            else 0.0
        )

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
        included_path_ids=tuple(included_ids),
    )


# ============================================================
# DISTRIBUTION PROBABILISTE PAR COUCHE RADIALE
# ============================================================

@dataclass(frozen=True)
class RadialDistribution:

    cell_indices: tuple[int, ...]
    contribution_probabilities: tuple[float, ...]
    voxel_counts: tuple[int, ...]


def compute_radial_distribution(
    volume: VolumeAudit,
    cells: Sequence[RadialCell],
) -> RadialDistribution:
    """
    Projette les contributions voxelisées dans les couches radiales.

    La distribution obtenue indique comment les contributions
    normalisées se répartissent dans les cellules.

    Elle ne suppose pas que chaque cellule contient physiquement
    une mémoire.
    """

    masses = [0.0 for _ in cells]
    counts = [0 for _ in cells]

    size = volume.voxel_size

    for voxel, contribution in (
        volume.normalized_contributions.items()
    ):

        center = (
            (voxel[0] + 0.5) * size,
            (voxel[1] + 0.5) * size,
            (voxel[2] + 0.5) * size,
        )

        radius = math.sqrt(
            sum(x * x for x in center)
        )

        for cell in cells:

            if (
                cell.inner_radius
                <= radius
                < cell.outer_radius
            ):

                masses[cell.index] += contribution
                counts[cell.index] += 1
                break

    return RadialDistribution(
        cell_indices=tuple(
            cell.index for cell in cells
        ),
        contribution_probabilities=tuple(masses),
        voxel_counts=tuple(counts),
    )


# ============================================================
# AUDITS
# ============================================================

@dataclass(frozen=True)
class BurialAudit:

    active_ids: tuple[str, ...]
    latent_ids: tuple[str, ...]
    total_events: int


def audit_burial(
    events: Sequence[MemoryEvent],
) -> BurialAudit:

    active = tuple(
        event.event_id
        for event in events
        if not event.buried
    )

    latent = tuple(
        event.event_id
        for event in events
        if event.buried
    )

    return BurialAudit(
        active_ids=active,
        latent_ids=latent,
        total_events=len(events),
    )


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

    energy = float(reference_energy_j)

    if not math.isfinite(energy) or energy < 0.0:
        raise ValueError(
            "reference_energy_j doit être positif ou nul."
        )

    fraction = sum(
        event.energy_fraction
        for event in events
    )

    allocated = fraction * energy

    return EnergyAudit(
        reference_power_w=REFERENCE_POWER_W,
        reference_duration_s=REFERENCE_DURATION_S,
        reference_energy_j=energy,
        allocated_fraction=fraction,
        allocated_energy_j=allocated,
        remaining_energy_j=energy - allocated,
        within_reference_budget=(
            fraction <= 1.0 + EPSILON
        ),
    )


def validate_event_ids(
    events: Sequence[MemoryEvent],
) -> None:

    ids = [
        event.event_id
        for event in events
    ]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Les event_id doivent être uniques."
        )


# ============================================================
# CONSTRUCTION DES CHEMINS DU MODÈLE
# ============================================================

def build_probability_paths(
    events: Sequence[MemoryEvent],
    kickbacks: Sequence[KickbackResult],
    include_latent_directly: bool = False,
) -> tuple[ProbabilisticPath, ...]:
    """
    Construit les chemins utilisés pour la géométrie probabiliste.

    Par défaut :
    - les trajectoires actives sont incluses ;
    - les événements enfouis interviennent par leur kickback ;
    - les trajectoires latentes originales ne sont pas ajoutées
      directement au volume actif.

    include_latent_directly permet de comparer avec une
    reconstruction incluant directement les trajectoires enfouies.
    """

    paths = []

    for event in events:

        if not event.buried:

            paths.append(
                ProbabilisticPath(
                    path_id=event.event_id,
                    trajectory=event.trajectory,
                    probability=event.appearance_probability,
                    tube_radius=event.tube_radius,
                )
            )

        elif include_latent_directly:

            paths.append(
                ProbabilisticPath(
                    path_id=f"{event.event_id}_latent",
                    trajectory=event.trajectory,
                    probability=event.appearance_probability,
                    tube_radius=event.tube_radius,
                )
            )

    for kickback in kickbacks:

        if kickback.kickback_probability <= 0.0:
            continue

        latent_event = next(
            event
            for event in events
            if event.event_id == kickback.latent_event_id
        )

        paths.append(
            ProbabilisticPath(
                path_id=f"KICKBACK_{kickback.latent_event_id}",
                trajectory=kickback.trajectory,
                probability=kickback.kickback_probability,
                tube_radius=latent_event.tube_radius,
            )
        )

    return tuple(paths)


# ============================================================
# DONNÉES SYNTHÉTIQUES
# ============================================================

def example_events() -> tuple[MemoryEvent, ...]:

    return (

        MemoryEvent(
            event_id="M01",
            trajectory=(
                (0, 0, 0),
                (1, 0, 0),
                (2, 0.3, 0),
            ),
            appearance_probability=0.80,
            tube_radius=0.20,
            buried=False,
            energy_fraction=0.20,
            investment=IdentityInvestment(
                expression=0.8,
                intention=0.7,
                conceptual_richness=0.6,
                vision=0.7,
                identity_relation=0.8,
            ),
        ),

        MemoryEvent(
            event_id="M02",
            trajectory=(
                (0, 0, 0),
                (0, 1, 0),
                (0, 2, 0),
            ),
            appearance_probability=0.65,
            tube_radius=0.20,
            buried=True,
            energy_fraction=0.15,
            investment=IdentityInvestment(
                expression=0.9,
                intention=0.8,
                conceptual_richness=0.9,
                vision=0.8,
                identity_relation=1.0,
            ),
            kickback_gain=1.0,
        ),

        MemoryEvent(
            event_id="M03",
            trajectory=(
                (1, 1, 0),
                (1, 1, 1),
                (1.5, 1.5, 1.5),
            ),
            appearance_probability=0.55,
            tube_radius=0.25,
            buried=True,
            energy_fraction=0.10,
            investment=IdentityInvestment(
                expression=0.7,
                intention=0.8,
                conceptual_richness=0.8,
                vision=0.9,
                identity_relation=0.8,
            ),
            kickback_gain=1.0,
        ),

        MemoryEvent(
            event_id="M04",
            trajectory=(
                (-1, 0, 0),
                (-1, 1, 0),
                (-1, 2, 0),
            ),
            appearance_probability=0.40,
            tube_radius=0.20,
            buried=True,
            energy_fraction=0.10,
            investment=IdentityInvestment(
                expression=0.6,
                intention=0.7,
                conceptual_richness=0.7,
                vision=0.6,
                identity_relation=0.9,
            ),
            kickback_gain=1.0,
        ),
    )


# ============================================================
# RAPPORT
# ============================================================

def print_report(
    events: Sequence[MemoryEvent],
    voxel_size: float,
    boundary_radius: float,
    burial_depth: float,
    coupling_scale: float,
    include_latent_directly: bool = False,
) -> None:

    validate_event_ids(events)

    boundary = DetectionBoundary(
        radius=boundary_radius
    )

    layer = build_enfouissement_layer(
        boundary,
        burial_depth,
    )

    cells = subdivide_layer(
        layer,
        DEFAULT_RADIAL_CELLS,
    )

    burial = audit_burial(events)
    energy = audit_energy(events)

    kickbacks = calculate_kickbacks(
        events,
        coupling_scale,
    )

    paths = build_probability_paths(
        events,
        kickbacks,
        include_latent_directly,
    )

    volume = reconstruct_probability_volume(
        paths,
        voxel_size,
    )

    radial = compute_radial_distribution(
        volume,
        cells,
    )

    print("=" * 76)
    print("BIOFIELD MODEL — ENFOUISSEMENT ET KICKBACK MÉMORIEL")
    print("=" * 76)

    print("\n[1] STRUCTURE MÉMORIELLE")

    print(f"Nombre d'événements : {burial.total_events}")

    print(
        f"Actifs : {len(burial.active_ids)} — "
        f"{', '.join(burial.active_ids) or 'aucun'}"
    )

    print(
        f"Latents : {len(burial.latent_ids)} — "
        f"{', '.join(burial.latent_ids) or 'aucun'}"
    )

    print("\n[2] INVESTISSEMENT LATENT")

    for event in events:

        print(
            f"{event.event_id} | "
            f"état={event.state} | "
            f"charge latente={event.latent_charge:.4f}"
        )

    print("\n[3] GÉOMÉTRIE D'ENFOUISSEMENT")

    print(
        f"Frontière de référence : "
        f"{boundary.radius:.4f} u"
    )

    print(
        f"Profondeur : {layer.depth:.4f} u"
    )

    print(
        f"Rayon extérieur : "
        f"{layer.outer_radius:.4f} u"
    )

    print(
        f"Volume géométrique de la couche : "
        f"{layer.volume:.6f} u³"
    )

    print(
        f"Nombre de cellules radiales : "
        f"{len(cells)}"
    )

    print("\n[4] KICKBACK MÉMORIEL")

    print(
        f"Échelle de couplage : "
        f"{coupling_scale:.4f} u"
    )

    if not kickbacks:
        print("Aucune réponse rétroactive calculée.")

    for result in kickbacks:

        print(
            f"{result.latent_event_id} → "
            f"{result.active_event_id}"
        )

        print(
            f"  Charge latente : "
            f"{result.latent_charge:.4f}"
        )

        print(
            f"  Distance de couplage : "
            f"{result.coupling_distance:.4f} u"
        )

        print(
            f"  Sollicitation : "
            f"{result.approach_probability:.4f}"
        )

        print(
            f"  Probabilité de kickback : "
            f"{result.kickback_probability:.4f}"
        )

        print(
            f"  Longueur du retour : "
            f"{result.path_length:.4f} u"
        )

    print("\n[5] RECONSTRUCTION DU VOLUME PROBABILISTE")

    print(
        f"Pas voxel : {volume.voxel_size:.4f} u"
    )

    print(
        f"Nombre de voxels : {volume.voxel_count}"
    )

    print(
        f"Support géométrique : "
        f"{volume.geometric_support_volume:.6f} u³"
    )

    print(
        f"Volume occupé attendu : "
        f"{volume.expected_occupied_volume:.6f} u³"
    )

    print(
        f"Volume effectif de participation : "
        f"{volume.effective_participation_volume:.6f} u³"
    )

    print("\n[6] DISTRIBUTION PAR COUCHE RADIALE")

    for index, probability, count in zip(
        radial.cell_indices,
        radial.contribution_probabilities,
        radial.voxel_counts,
    ):

        print(
            f"Couche {index + 1:02d} | "
            f"contribution={probability:.6f} | "
            f"voxels={count}"
        )

    print("\n[7] COMPTABILITÉ ÉNERGÉTIQUE")

    print(
        f"Référence : "
        f"{energy.reference_power_w:.1f} W × "
        f"{energy.reference_duration_s:.3f} s = "
        f"{energy.reference_energy_j:.3f} J"
    )

    print(
        f"Fraction allouée : "
        f"{energy.allocated_fraction:.4f}"
    )

    print(
        f"Énergie allouée : "
        f"{energy.allocated_energy_j:.4f} J"
    )

    print(
        f"Solde : "
        f"{energy.remaining_energy_j:.4f} J"
    )

    print(
        f"Dans le budget de référence : "
        f"{energy.within_reference_budget}"
    )

    print("\n[8] INTERPRÉTATION")

    print(
        "Le volume est reconstruit à partir des probabilités "
        "spatiales."
    )

    print(
        "Les événements enfouis peuvent contribuer au volume "
        "par leurs trajectoires de kickback."
    )

    print(
        "La charge identitaire est un paramètre exploratoire, "
        "non une mesure physiologique."
    )

    print(
        "Les unités spatiales sont abstraites."
    )

    print(
        "Le modèle ne démontre pas un stockage extracérébral "
        "de la mémoire."
    )

    print("=" * 76)


# ============================================================
# TESTS — ÉVÉNEMENTS
# ============================================================

class TestMemoryEvent(unittest.TestCase):

    def test_origin(self):

        event = example_events()[0]

        self.assertEqual(
            event.origin,
            (0.0, 0.0, 0.0),
        )

    def test_endpoint(self):

        event = example_events()[0]

        self.assertEqual(
            event.endpoint,
            (2.0, 0.3, 0.0),
        )

    def test_latent_state(self):

        self.assertEqual(
            example_events()[1].state,
            "latent",
        )

    def test_path_length(self):

        event = MemoryEvent(
            "x",
            ((0, 0, 0), (3, 0, 0), (3, 4, 0)),
            1.0,
        )

        self.assertAlmostEqual(
            event.path_length,
            7.0,
        )

    def test_invalid_probability(self):

        with self.assertRaises(ValueError):

            MemoryEvent(
                "x",
                ((0, 0, 0), (1, 0, 0)),
                1.5,
            )

    def test_invalid_trajectory(self):

        with self.assertRaises(ValueError):

            MemoryEvent(
                "x",
                ((0, 0, 0),),
                0.5,
            )

    def test_identity_charge(self):

        investment = IdentityInvestment(
            expression=1.0,
            intention=1.0,
            conceptual_richness=1.0,
            vision=1.0,
            identity_relation=1.0,
        )

        self.assertAlmostEqual(
            investment.latent_charge,
            1.0,
        )

    def test_zero_identity_charge(self):

        investment = IdentityInvestment()

        self.assertEqual(
            investment.latent_charge,
            0.0,
        )


# ============================================================
# TESTS — ENFOUISSEMENT
# ============================================================

class TestEnfouissement(unittest.TestCase):

    def test_layer_depth(self):

        boundary = DetectionBoundary(0.15)

        layer = build_enfouissement_layer(
            boundary,
            1.0,
        )

        self.assertAlmostEqual(
            layer.depth,
            1.0,
        )

    def test_layer_volume_positive(self):

        layer = build_enfouissement_layer(
            DetectionBoundary(0.15),
            1.0,
        )

        self.assertGreater(
            layer.volume,
            0.0,
        )

    def test_subdivision_conserves_volume(self):

        layer = build_enfouissement_layer(
            DetectionBoundary(0.15),
            1.0,
        )

        cells = subdivide_layer(layer, 10)

        self.assertAlmostEqual(
            sum(cell.volume for cell in cells),
            layer.volume,
            places=10,
        )

    def test_invalid_depth(self):

        with self.assertRaises(ValueError):

            build_enfouissement_layer(
                DetectionBoundary(0.15),
                0.0,
            )


# ============================================================
# TESTS — KICKBACK
# ============================================================

class TestKickback(unittest.TestCase):

    def test_kickback_is_generated(self):

        results = calculate_kickbacks(
            example_events()
        )

        self.assertEqual(
            len(results),
            3,
        )

    def test_kickback_probability_bounds(self):

        results = calculate_kickbacks(
            example_events()
        )

        for result in results:

            self.assertGreaterEqual(
                result.kickback_probability,
                0.0,
            )

            self.assertLessEqual(
                result.kickback_probability,
                1.0,
            )

    def test_zero_identity_charge_zeroes_kickback(self):

        events = (
            MemoryEvent(
                "active",
                ((0, 0, 0), (1, 0, 0)),
                1.0,
                buried=False,
            ),

            MemoryEvent(
                "latent",
                ((1, 1, 0), (2, 1, 0)),
                1.0,
                buried=True,
                investment=IdentityInvestment(),
            ),
        )

        results = calculate_kickbacks(events)

        self.assertAlmostEqual(
            results[0].kickback_probability,
            0.0,
        )

    def test_no_active_event_no_kickback(self):

        events = (
            MemoryEvent(
                "latent",
                ((0, 0, 0), (1, 0, 0)),
                1.0,
                buried=True,
            ),
        )

        results = calculate_kickbacks(events)

        self.assertEqual(
            results,
            (),
        )

    def test_invalid_coupling_scale(self):

        with self.assertRaises(ValueError):

            calculate_kickbacks(
                example_events(),
                0.0,
            )


# ============================================================
# TESTS — VOLUME PROBABILISTE
# ============================================================

class TestProbabilityVolume(unittest.TestCase):

    def test_empty_paths(self):

        result = reconstruct_probability_volume(
            [],
            0.5,
        )

        self.assertEqual(
            result.voxel_count,
            0,
        )

        self.assertEqual(
            result.expected_occupied_volume,
            0.0,
        )

    def test_positive_geometric_volume(self):

        paths = build_probability_paths(
            example_events(),
            calculate_kickbacks(example_events()),
        )

        result = reconstruct_probability_volume(
            paths,
            0.5,
        )

        self.assertGreater(
            result.geometric_support_volume,
            0.0,
        )

    def test_expected_volume_bound(self):

        paths = build_probability_paths(
            example_events(),
            calculate_kickbacks(example_events()),
        )

        result = reconstruct_probability_volume(
            paths,
            0.5,
        )

        self.assertLessEqual(
            result.expected_occupied_volume,
            result.geometric_support_volume + EPSILON,
        )

    def test_occupancy_probability_bounds(self):

        paths = build_probability_paths(
            example_events(),
            calculate_kickbacks(example_events()),
        )

        result = reconstruct_probability_volume(
            paths,
            0.5,
        )

        for probability in (
            result.occupancy_probabilities.values()
        ):

            self.assertGreaterEqual(
                probability,
                0.0,
            )

            self.assertLessEqual(
                probability,
                1.0,
            )

    def test_normalized_contributions(self):

        paths = build_probability_paths(
            example_events(),
            calculate_kickbacks(example_events()),
        )

        result = reconstruct_probability_volume(
            paths,
            0.5,
        )

        if result.normalized_contributions:

            self.assertAlmostEqual(
                sum(
                    result.normalized_contributions.values()
                ),
                1.0,
            )

    def test_invalid_voxel_size(self):

        with self.assertRaises(ValueError):

            reconstruct_probability_volume(
                [],
                0.0,
            )


# ============================================================
# TESTS — AUDITS
# ============================================================

class TestAudits(unittest.TestCase):

    def test_burial_conservation(self):

        result = audit_burial(
            example_events()
        )

        self.assertEqual(
            len(result.active_ids) + len(result.latent_ids),
            result.total_events,
        )

    def test_energy_reference(self):

        self.assertAlmostEqual(
            REFERENCE_ENERGY_J,
            10.0,
        )

    def test_duplicate_ids_rejected(self):

        events = (
            MemoryEvent(
                "same",
                ((0, 0, 0), (1, 0, 0)),
                0.5,
            ),

            MemoryEvent(
                "same",
                ((0, 1, 0), (1, 1, 0)),
                0.5,
            ),
        )

        with self.assertRaises(ValueError):

            validate_event_ids(events)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--voxel-size",
        type=float,
        default=DEFAULT_VOXEL_SIZE,
    )

    parser.add_argument(
        "--boundary-radius",
        type=float,
        default=DEFAULT_BOUNDARY_RADIUS,
    )

    parser.add_argument(
        "--burial-depth",
        type=float,
        default=DEFAULT_BURIAL_DEPTH,
    )

    parser.add_argument(
        "--coupling-scale",
        type=float,
        default=DEFAULT_COUPLING_SCALE,
    )

    parser.add_argument(
        "--include-latent-directly",
        action="store_true",
        help=(
            "Inclut aussi les trajectoires latentes originales "
            "dans la reconstruction."
        ),
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Exécute les tests unitaires.",
    )

    args = parser.parse_args()

    if args.test:

        suite = unittest.defaultTestLoader.loadTestsFromModule(
            __import__(__name__)
        )

        unittest.TextTestRunner(
            verbosity=2
        ).run(suite)

        return

    events = example_events()

    print_report(
        events=events,
        voxel_size=args.voxel_size,
        boundary_radius=args.boundary_radius,
        burial_depth=args.burial_depth,
        coupling_scale=args.coupling_scale,
        include_latent_directly=args.include_latent_directly,
    )


if __name__ == "__main__":
    main()
