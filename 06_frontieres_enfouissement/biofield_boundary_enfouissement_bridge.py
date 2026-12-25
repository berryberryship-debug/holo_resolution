
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — BRIDGE FRONTIÈRE / ENFOUISSEMENT

Version étendue :
- conserve le raccordement à biofield_magnetic_boundary.py ;
- conserve le raccordement à biofield_enfouissement_geometry.py ;
- conserve les couches radiales individuelles ;
- représente les trajectoires directes et arborisées ;
- permet des contraintes et substrats variables ;
- conserve les coordonnées tridimensionnelles ;
- autorise les ramifications de plusieurs ordres ;
- conserve l'historique structurel des embranchements.

IMPORTANT
---------
Les couches sphériques équivalentes ne sont pas additionnées.

Les trajectoires sont des constructions géométriques exploratoires.
Les profils de substrat et de contraintes sont des paramètres descriptifs.
Ils ne démontrent aucun mécanisme biologique de propagation mémorielle.

Aucune présence d'information au-delà d'une frontière magnétique
n'est déduite de cette opération.

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs
"""

from __future__ import annotations

import math
import unittest

from dataclasses import dataclass
from typing import Iterable


# ============================================================
# DÉPENDANCES EXISTANTES — À CONSERVER
# ============================================================

from biofield_magnetic_boundary import MagneticBoundaryPoint

from biofield_enfouissement_geometry import (
    DetectionBoundary,
    EnfouissementLayer,
    build_enfouissement_layer,
)


# ============================================================
# CONSTANTES
# ============================================================

DEFAULT_DEPTH_M = 1.0
EPSILON = 1e-12

Vector3 = tuple[float, float, float]


# ============================================================
# 1. LIEN FRONTIÈRE / ENFOUISSEMENT
# ============================================================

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

    if not all(
        math.isfinite(value)
        for value in (
            point.x_m,
            point.y_m,
            point.z_m,
        )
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
    Construit une couche géométrique pour chaque rayon.

    Conserve l'interface de la version précédente.

    Les couches sphériques équivalentes sont individuelles :
    elles ne doivent pas être additionnées.
    """

    validate_depth(depth_m)

    points = list(boundaries)

    if not points:
        raise ValueError(
            "Aucune frontière magnétique fournie."
        )

    ray_ids = [point.ray_id for point in points]

    if len(ray_ids) != len(set(ray_ids)):
        raise ValueError(
            "Identifiants de rayons dupliqués."
        )

    links = []

    for point in sorted(
        points,
        key=lambda item: item.ray_id,
    ):

        validate_boundary(point)

        detection = DetectionBoundary(
            radius_m=point.radius_m,
            threshold_tesla=point.threshold_t,
        )

        layer = build_enfouissement_layer(
            detection,
            depth_m=depth_m,
        )

        expected_outer = (
            point.radius_m + depth_m
        )

        if not math.isclose(
            layer.inner_radius_m,
            point.radius_m,
            rel_tol=EPSILON,
            abs_tol=EPSILON,
        ):
            raise RuntimeError(
                "Le rayon intérieur ne correspond pas "
                "à la frontière magnétique."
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


# ============================================================
# 2. OUTILS VECTORIELS
# ============================================================

def vector_add(
    a: Vector3,
    b: Vector3,
) -> Vector3:

    return (
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
    )


def vector_subtract(
    a: Vector3,
    b: Vector3,
) -> Vector3:

    return (
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
    )


def vector_scale(
    vector: Vector3,
    scalar: float,
) -> Vector3:

    return (
        vector[0] * scalar,
        vector[1] * scalar,
        vector[2] * scalar,
    )


def vector_norm(
    vector: Vector3,
) -> float:

    return math.sqrt(
        sum(component * component for component in vector)
    )


def normalize_vector(
    vector: Vector3,
) -> Vector3:

    norm = vector_norm(vector)

    if not math.isfinite(norm) or norm <= EPSILON:
        raise ValueError(
            "Direction vectorielle nulle ou invalide."
        )

    return (
        vector[0] / norm,
        vector[1] / norm,
        vector[2] / norm,
    )


def boundary_position(
    point: MagneticBoundaryPoint,
) -> Vector3:

    return (
        point.x_m,
        point.y_m,
        point.z_m,
    )


def boundary_direction(
    point: MagneticBoundaryPoint,
) -> Vector3:

    return normalize_vector(
        boundary_position(point)
    )


# ============================================================
# 3. SUBSTRATS ET CONTRAINTES VARIABLES
# ============================================================

@dataclass(frozen=True)
class SubstrateProfile:
    """
    Profil descriptif d'un substrat.

    Les coefficients sont normalisés entre 0 et 1.

    Ils décrivent des conditions associées à une trajectoire.
    Ils ne produisent pas automatiquement une ramification.
    """

    substrate_id: str

    constraint_intensity: float = 0.0

    heterogeneity: float = 0.0

    branching_pressure: float = 0.0

    def validate(self) -> None:

        if not self.substrate_id.strip():
            raise ValueError(
                "Identifiant de substrat vide."
            )

        values = (
            self.constraint_intensity,
            self.heterogeneity,
            self.branching_pressure,
        )

        for value in values:

            if (
                not math.isfinite(value)
                or value < 0.0
                or value > 1.0
            ):
                raise ValueError(
                    "Les paramètres du substrat "
                    "doivent appartenir à [0, 1]."
                )


# ============================================================
# 4. SPÉCIFICATION DES RAMIFICATIONS
# ============================================================

@dataclass(frozen=True)
class BranchSpec:
    """
    Décrit un embranchement géométrique.

    parent_branch_id :
        Identifiant de la branche à partir de laquelle
        le nouvel embranchement commence.

    start_distance_m :
        Distance depuis le début de la branche parente.

    direction_xyz :
        Direction tridimensionnelle du prolongement.

    length_m :
        Longueur du nouveau segment.

    substrate_id :
        Substrat associé à cette formation.
    """

    ray_id: str

    branch_id: str

    parent_branch_id: str

    start_distance_m: float

    direction_xyz: Vector3

    length_m: float

    substrate_id: str


# ============================================================
# 5. TRAJECTOIRES CONSTRUITES
# ============================================================

@dataclass(frozen=True)
class TrajectoryBranch:
    """
    Segment de trajectoire dans l'espace tridimensionnel.
    """

    ray_id: str

    branch_id: str

    parent_branch_id: str | None

    start_xyz: Vector3

    end_xyz: Vector3

    length_m: float

    branch_order: int

    substrate_id: str | None

    constraint_intensity: float | None

    heterogeneity: float | None

    branching_pressure: float | None


@dataclass(frozen=True)
class TrajectoryNetwork:
    """
    Réseau géométrique associé aux frontières.

    links :
        Couches radiales équivalentes.

    branches :
        Segments directs et ramifiés.

    Les volumes des couches et les longueurs des trajectoires
    représentent des objets différents.
    """

    links: tuple[RayEnfouissementLink, ...]

    branches: tuple[TrajectoryBranch, ...]


# ============================================================
# 6. CONSTRUCTION DES TRAJECTOIRES DIRECTES
# ============================================================

def build_root_branch(
    point: MagneticBoundaryPoint,
    depth_m: float,
) -> TrajectoryBranch:
    """
    Construit la trajectoire directe initiale d'un rayon.

    Cette trajectoire constitue la racine de l'arborescence.
    """

    validate_boundary(point)
    validate_depth(depth_m)

    start = boundary_position(point)

    direction = boundary_direction(point)

    displacement = vector_scale(
        direction,
        depth_m,
    )

    end = vector_add(
        start,
        displacement,
    )

    return TrajectoryBranch(
        ray_id=point.ray_id,
        branch_id=f"{point.ray_id}:root",
        parent_branch_id=None,
        start_xyz=start,
        end_xyz=end,
        length_m=depth_m,
        branch_order=0,
        substrate_id=None,
        constraint_intensity=None,
        heterogeneity=None,
        branching_pressure=None,
    )


# ============================================================
# 7. CONSTRUCTION DES BRANCHEMENTS
# ============================================================

def build_child_branch(
    specification: BranchSpec,
    parent: TrajectoryBranch,
    substrate: SubstrateProfile | None,
) -> TrajectoryBranch:
    """
    Construit un segment fils à partir d'un segment parent.

    La position de départ est déterminée sur la trajectoire
    parente.

    L'orientation du segment fils est indépendante de celle
    du segment parent.

    Cela permet :
    - les prolongements directs ;
    - les bifurcations ;
    - les trajectoires multidirectionnelles ;
    - les ramifications de plusieurs ordres.
    """

    if specification.ray_id != parent.ray_id:
        raise ValueError(
            "Une branche ne peut pas dépendre "
            "d'un rayon différent."
        )

    if (
        not math.isfinite(specification.start_distance_m)
        or specification.start_distance_m < 0.0
        or specification.start_distance_m
        > parent.length_m + EPSILON
    ):
        raise ValueError(
            "Position de ramification hors du segment parent."
        )

    if (
        not math.isfinite(specification.length_m)
        or specification.length_m <= 0.0
    ):
        raise ValueError(
            "Longueur de branche invalide."
        )

    direction = normalize_vector(
        specification.direction_xyz
    )

    parent_direction = normalize_vector(
        vector_subtract(
            parent.end_xyz,
            parent.start_xyz,
        )
    )

    start = vector_add(
        parent.start_xyz,
        vector_scale(
            parent_direction,
            specification.start_distance_m,
        ),
    )

    end = vector_add(
        start,
        vector_scale(
            direction,
            specification.length_m,
        ),
    )

    if substrate is None:

        constraint_intensity = None
        heterogeneity = None
        branching_pressure = None

    else:

        substrate.validate()

        constraint_intensity = (
            substrate.constraint_intensity
        )

        heterogeneity = substrate.heterogeneity

        branching_pressure = (
            substrate.branching_pressure
        )

    return TrajectoryBranch(
        ray_id=specification.ray_id,
        branch_id=specification.branch_id,
        parent_branch_id=specification.parent_branch_id,
        start_xyz=start,
        end_xyz=end,
        length_m=specification.length_m,
        branch_order=parent.branch_order + 1,
        substrate_id=specification.substrate_id or None,
        constraint_intensity=constraint_intensity,
        heterogeneity=heterogeneity,
        branching_pressure=branching_pressure,
    )


# ============================================================
# 8. VALIDATION DES SPÉCIFICATIONS
# ============================================================

def validate_branch_specification(
    specification: BranchSpec,
) -> None:

    if not specification.ray_id.strip():
        raise ValueError("Rayon de branche vide.")

    if not specification.branch_id.strip():
        raise ValueError("Identifiant de branche vide.")

    if not specification.parent_branch_id.strip():
        raise ValueError("Identifiant parent vide.")

    if (
        not math.isfinite(specification.start_distance_m)
        or specification.start_distance_m < 0.0
    ):
        raise ValueError(
            "Distance de départ invalide."
        )

    if (
        not math.isfinite(specification.length_m)
        or specification.length_m <= 0.0
    ):
        raise ValueError(
            "Longueur de branche invalide."
        )

    if not specification.substrate_id:
        raise ValueError(
            "Identifiant de substrat invalide."
        )

    if len(specification.direction_xyz) != 3:
        raise ValueError(
            "Une direction doit posséder trois composantes."
        )

    if not all(
        math.isfinite(value)
        for value in specification.direction_xyz
    ):
        raise ValueError(
            "Direction contenant une valeur non finie."
        )

    if vector_norm(specification.direction_xyz) <= EPSILON:
        raise ValueError(
            "Direction de branche nulle."
        )


# ============================================================
# 9. CONSTRUCTION DU RÉSEAU COMPLET
# ============================================================

def build_trajectory_network(
    boundaries: Iterable[MagneticBoundaryPoint],
    branch_specs: Iterable[BranchSpec] = (),
    substrates: Iterable[SubstrateProfile] = (),
    depth_m: float = DEFAULT_DEPTH_M,
) -> TrajectoryNetwork:
    """
    Construit le réseau complet.

    Étape 1 :
        Conserve les liens frontière / enfouissement.

    Étape 2 :
        Construit une trajectoire directe par rayon.

    Étape 3 :
        Ajoute les embranchements explicitement décrits.

    Étape 4 :
        Associe les substrats et contraintes.

    Les branches peuvent elles-mêmes devenir parentes
    d'autres branches.

    Aucun mécanisme de ramification automatique n'est imposé.
    """

    points = list(boundaries)
    specifications = list(branch_specs)
    substrate_profiles = list(substrates)

    links = build_ray_links(
        points,
        depth_m=depth_m,
    )

    point_by_id = {
        point.ray_id: point
        for point in points
    }

    substrate_by_id = {}

    for substrate in substrate_profiles:

        substrate.validate()

        if substrate.substrate_id in substrate_by_id:
            raise ValueError(
                "Identifiants de substrats dupliqués."
            )

        substrate_by_id[
            substrate.substrate_id
        ] = substrate

    branch_ids = set()

    for specification in specifications:

        validate_branch_specification(
            specification
        )

        if specification.ray_id not in point_by_id:
            raise ValueError(
                "Branche associée à un rayon inconnu."
            )

        if specification.branch_id in branch_ids:
            raise ValueError(
                "Identifiants de branches dupliqués."
            )

        branch_ids.add(
            specification.branch_id
        )

        if (
            specification.substrate_id
            not in substrate_by_id
        ):
            raise ValueError(
                "Substrat de branche non fourni : "
                f"{specification.substrate_id}"
            )

    branches = {}

    # Création des trajectoires racines.

    for point in sorted(
        points,
        key=lambda item: item.ray_id,
    ):

        root = build_root_branch(
            point,
            depth_m,
        )

        branches[root.branch_id] = root

    # Les branches sont construites dans l'ordre de dépendance.
    # Une branche peut être parent d'une autre branche.

    pending = list(specifications)

    while pending:

        remaining = []
        progress = False

        for specification in pending:

            parent = branches.get(
                specification.parent_branch_id
            )

            if parent is None:
                remaining.append(specification)
                continue

            if parent.ray_id != specification.ray_id:
                raise ValueError(
                    "Le parent appartient à un autre rayon."
                )

            substrate = substrate_by_id[
                specification.substrate_id
            ]

            child = build_child_branch(
                specification,
                parent,
                substrate,
            )

            if child.branch_id in branches:
                raise ValueError(
                    "Identifiant de branche déjà utilisé."
                )

            branches[child.branch_id] = child

            progress = True

        if not progress:
            unresolved = [
                item.branch_id
                for item in remaining
            ]

            raise ValueError(
                "Dépendance parentale impossible à résoudre "
                "ou cycle détecté : "
                + ", ".join(unresolved)
            )

        pending = remaining

    ordered_branches = tuple(
        sorted(
            branches.values(),
            key=lambda item: (
                item.ray_id,
                item.branch_order,
                item.branch_id,
            ),
        )
    )

    return TrajectoryNetwork(
        links=tuple(links),
        branches=ordered_branches,
    )


# ============================================================
# 10. EXEMPLE DE STRUCTURE DIRECTE ET ARBORISÉE
# ============================================================

def synthetic_boundaries() -> list[MagneticBoundaryPoint]:
    """Frontières synthétiques pour démonstration."""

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


def synthetic_substrates() -> list[SubstrateProfile]:

    return [
        SubstrateProfile(
            substrate_id="SUBSTRATE_DIRECT",
            constraint_intensity=0.10,
            heterogeneity=0.10,
            branching_pressure=0.10,
        ),
        SubstrateProfile(
            substrate_id="SUBSTRATE_COMPLEX",
            constraint_intensity=0.80,
            heterogeneity=0.90,
            branching_pressure=0.85,
        ),
        SubstrateProfile(
            substrate_id="SUBSTRATE_MIXED",
            constraint_intensity=0.45,
            heterogeneity=0.55,
            branching_pressure=0.50,
        ),
    ]


def synthetic_branch_specs() -> list[BranchSpec]:
    """
    Exemple de réseau comportant :

    - une trajectoire directe ;
    - deux ramifications issues d'une même racine ;
    - une ramification secondaire.

    Les valeurs sont synthétiques.
    """

    return [
        BranchSpec(
            ray_id="R1",
            branch_id="R1:B1",
            parent_branch_id="R1:root",
            start_distance_m=0.40,
            direction_xyz=(0.0, 1.0, 0.0),
            length_m=0.45,
            substrate_id="SUBSTRATE_COMPLEX",
        ),
        BranchSpec(
            ray_id="R1",
            branch_id="R1:B2",
            parent_branch_id="R1:root",
            start_distance_m=0.40,
            direction_xyz=(0.0, -1.0, 0.0),
            length_m=0.30,
            substrate_id="SUBSTRATE_MIXED",
        ),
        BranchSpec(
            ray_id="R1",
            branch_id="R1:B1:A",
            parent_branch_id="R1:B1",
            start_distance_m=0.20,
            direction_xyz=(0.0, 0.0, 1.0),
            length_m=0.20,
            substrate_id="SUBSTRATE_COMPLEX",
        ),
    ]


# ============================================================
# 11. AFFICHAGE DES COUCHES RADIALES
# ============================================================

def display_links(
    links: Iterable[RayEnfouissementLink],
) -> None:

    links = list(links)

    print("=" * 72)
    print("BIOFIELD MODEL — FRONTIÈRE / ENFOUISSEMENT")
    print("=" * 72)

    if not links:
        print("Aucune couche à afficher.")
        return

    for link in links:

        layer = link.layer

        print()
        print(f"Rayon : {link.ray_id}")

        print(
            f"Seuil magnétique : "
            f"{link.threshold_t:.6e} T"
        )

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

        print(
            f"Épaisseur : "
            f"{layer.depth_m:.6f} m"
        )

        print(
            f"Volume sphérique équivalent : "
            f"{layer.volume_m3:.9f} m³"
        )

        print(
            f"Volume sphérique équivalent : "
            f"{layer.volume_mm3:.3f} mm³"
        )

    print()
    print(
        "Les volumes sphériques équivalents ne sont pas additionnés."
    )


# ============================================================
# 12. AFFICHAGE DU RÉSEAU DE TRAJECTOIRES
# ============================================================

def display_trajectory_network(
    network: TrajectoryNetwork,
) -> None:

    print()
    print("=" * 72)
    print("BIOFIELD MODEL — ARCHITECTURE DES TRAJECTOIRES")
    print("=" * 72)

    print(
        f"Nombre de frontières : {len(network.links)}"
    )

    print(
        f"Nombre de segments : {len(network.branches)}"
    )

    for branch in network.branches:

        print()
        print(f"Rayon : {branch.ray_id}")
        print(f"Branche : {branch.branch_id}")

        print(
            f"Parent : "
            f"{branch.parent_branch_id or 'ORIGINE'}"
        )

        print(
            f"Ordre de ramification : "
            f"{branch.branch_order}"
        )

        print(
            f"Longueur : "
            f"{branch.length_m:.6f} m"
        )

        print(
            f"Départ : {branch.start_xyz}"
        )

        print(
            f"Arrivée : {branch.end_xyz}"
        )

        print(
            f"Substrat : "
            f"{branch.substrate_id or 'NON SPÉCIFIÉ'}"
        )

        if branch.constraint_intensity is not None:

            print(
                f"Contrainte : "
                f"{branch.constraint_intensity:.3f}"
            )

            print(
                f"Hétérogénéité : "
                f"{branch.heterogeneity:.3f}"
            )

            print(
                f"Pression de ramification : "
                f"{branch.branching_pressure:.3f}"
            )

    print()
    print("INTERPRÉTATION")
    print(
        "Les segments directs et ramifiés sont conservés "
        "individuellement."
    )

    print(
        "Les conditions de substrat peuvent varier "
        "d'un segment à l'autre."
    )

    print(
        "Les paramètres de contraintes ne constituent "
        "pas une preuve de causalité biologique."
    )

    print(
        "Aucun volume global n'est calculé par addition "
        "des volumes sphériques équivalents."
    )


# ============================================================
# 13. TESTS — FRONTIÈRE / ENFOUISSEMENT
# ============================================================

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

        with self.assertRaises(ValueError):

            build_ray_links(
                points + [points[0]]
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


# ============================================================
# 14. TESTS — TRAJECTOIRES ET RAMIFICATIONS
# ============================================================

class TestTrajectoryNetwork(unittest.TestCase):

    def setUp(self):

        self.boundaries = synthetic_boundaries()

        self.substrates = synthetic_substrates()

    def test_11_root_trajectories(self):

        network = build_trajectory_network(
            self.boundaries
        )

        self.assertEqual(
            len(network.branches),
            len(self.boundaries),
        )

    def test_12_root_branch_is_direct(self):

        network = build_trajectory_network(
            self.boundaries
        )

        root = next(
            branch
            for branch in network.branches
            if branch.branch_id == "R1:root"
        )

        self.assertEqual(root.branch_order, 0)

        self.assertIsNone(
            root.parent_branch_id
        )

    def test_13_single_branch(self):

        specifications = synthetic_branch_specs()[:1]

        network = build_trajectory_network(
            self.boundaries,
            specifications,
            self.substrates,
        )

        self.assertEqual(
            len(network.branches),
            4,
        )

    def test_14_multiple_branches(self):

        network = build_trajectory_network(
            self.boundaries,
            synthetic_branch_specs(),
            self.substrates,
        )

        self.assertEqual(
            len(network.branches),
            6,
        )

    def test_15_secondary_branch_order(self):

        network = build_trajectory_network(
            self.boundaries,
            synthetic_branch_specs(),
            self.substrates,
        )

        secondary = next(
            branch
            for branch in network.branches
            if branch.branch_id == "R1:B1:A"
        )

        self.assertEqual(
            secondary.branch_order,
            2,
        )

    def test_16_substrate_association(self):

        network = build_trajectory_network(
            self.boundaries,
            synthetic_branch_specs(),
            self.substrates,
        )

        branch = next(
            branch
            for branch in network.branches
            if branch.branch_id == "R1:B1"
        )

        self.assertEqual(
            branch.substrate_id,
            "SUBSTRATE_COMPLEX",
        )

        self.assertAlmostEqual(
            branch.constraint_intensity,
            0.80,
        )

    def test_17_variable_substrate_constraints(self):

        network = build_trajectory_network(
            self.boundaries,
            synthetic_branch_specs(),
            self.substrates,
        )

        first = next(
            branch
            for branch in network.branches
            if branch.branch_id == "R1:B1"
        )

        second = next(
            branch
            for branch in network.branches
            if branch.branch_id == "R1:B2"
        )

        self.assertNotEqual(
            first.constraint_intensity,
            second.constraint_intensity,
        )

    def test_18_unknown_parent(self):

        invalid = BranchSpec(
            ray_id="R1",
            branch_id="R1:INVALID",
            parent_branch_id="UNKNOWN",
            start_distance_m=0.1,
            direction_xyz=(0.0, 1.0, 0.0),
            length_m=0.2,
            substrate_id="SUBSTRATE_DIRECT",
        )

        with self.assertRaises(ValueError):

            build_trajectory_network(
                self.boundaries,
                [invalid],
                self.substrates,
            )

    def test_19_invalid_parent_distance(self):

        invalid = BranchSpec(
            ray_id="R1",
            branch_id="R1:INVALID",
            parent_branch_id="R1:root",
            start_distance_m=2.0,
            direction_xyz=(0.0, 1.0, 0.0),
            length_m=0.2,
            substrate_id="SUBSTRATE_DIRECT",
        )

        with self.assertRaises(ValueError):

            build_trajectory_network(
                self.boundaries,
                [invalid],
                self.substrates,
            )

    def test_20_duplicate_branch_ids(self):

        specifications = synthetic_branch_specs()

        invalid = specifications[0]

        with self.assertRaises(ValueError):

            build_trajectory_network(
                self.boundaries,
                specifications + [invalid],
                self.substrates,
            )

    def test_21_missing_substrate(self):

        specifications = synthetic_branch_specs()[:1]

        with self.assertRaises(ValueError):

            build_trajectory_network(
                self.boundaries,
                specifications,
                [],
            )

    def test_22_invalid_substrate_parameter(self):

        invalid = SubstrateProfile(
            substrate_id="BAD",
            constraint_intensity=1.5,
        )

        with self.assertRaises(ValueError):
            invalid.validate()

    def test_23_zero_branch_direction(self):

        invalid = BranchSpec(
            ray_id="R1",
            branch_id="R1:ZERO",
            parent_branch_id="R1:root",
            start_distance_m=0.1,
            direction_xyz=(0.0, 0.0, 0.0),
            length_m=0.2,
            substrate_id="SUBSTRATE_DIRECT",
        )

        with self.assertRaises(ValueError):

            build_trajectory_network(
                self.boundaries,
                [invalid],
                self.substrates,
            )

    def test_24_parent_ray_mismatch(self):

        invalid = BranchSpec(
            ray_id="R2",
            branch_id="R2:INVALID",
            parent_branch_id="R1:root",
            start_distance_m=0.1,
            direction_xyz=(0.0, 1.0, 0.0),
            length_m=0.2,
            substrate_id="SUBSTRATE_DIRECT",
        )

        with self.assertRaises(ValueError):

            build_trajectory_network(
                self.boundaries,
                [invalid],
                self.substrates,
            )

    def test_25_network_keeps_radial_links(self):

        network = build_trajectory_network(
            self.boundaries,
            synthetic_branch_specs(),
            self.substrates,
        )

        self.assertEqual(
            len(network.links),
            3,
        )

        self.assertAlmostEqual(
            network.links[0].layer.inner_radius_m,
            0.25,
        )

    def test_26_branch_endpoint(self):

        network = build_trajectory_network(
            self.boundaries,
            synthetic_branch_specs()[:1],
            self.substrates,
        )

        branch = next(
            branch
            for branch in network.branches
            if branch.branch_id == "R1:B1"
        )

        self.assertAlmostEqual(
            branch.end_xyz[0],
            0.65,
        )

        self.assertAlmostEqual(
            branch.end_xyz[1],
            0.45,
        )

    def test_27_independent_root_directions(self):

        network = build_trajectory_network(
            self.boundaries
        )

        roots = {
            branch.ray_id: branch
            for branch in network.branches
        }

        self.assertNotEqual(
            roots["R1"].end_xyz,
            roots["R2"].end_xyz,
        )


# ============================================================
# 15. EXÉCUTION
# ============================================================

def main() -> None:

    boundaries = synthetic_boundaries()

    substrates = synthetic_substrates()

    specifications = synthetic_branch_specs()

    network = build_trajectory_network(
        boundaries=boundaries,
        branch_specs=specifications,
        substrates=substrates,
        depth_m=DEFAULT_DEPTH_M,
    )

    display_links(
        network.links
    )

    display_trajectory_network(
        network
    )


if __name__ == "__main__":
    main()
