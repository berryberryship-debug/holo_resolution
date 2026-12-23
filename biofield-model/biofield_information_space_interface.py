
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
biofield_information_space_interface.py
=======================================

BIOFIELD MODEL
Interface des configurations informationnelles 1A / 0A / 0B / 1B.

Author: Xioranne Lessard
Laboratory: Axiomes Base Labs

ARCHITECTURE
------------
1A : Réalité 4D — espace des possibilités.
0A : Opérateur directionnel — conversion et sélection.
0B : Champ informationnel — distributions probabilistes,
     relations, ramifications et extension.
1B : Projection 3D — reconstruction géométrique.

PRINCIPES
---------
1. Aucun volume géométrique préalable n'est imposé.
2. L'extension informationnelle est issue des configurations.
3. La distribution peut dépasser le domaine anatomique.
4. L'organisation arborescente est conservée.
5. Les conversions exploratoires ne sont pas bloquées
   par l'absence de validation empirique.
6. Les résultats mathématiques et les hypothèses physiques
   possèdent des statuts distincts.
7. Une projection ondulatoire exige une information de phase.
   Les probabilités seules ne déterminent pas cette phase.
8. Le volume perceptif effectif est une mesure dérivée,
   non une frontière imposée.

DÉPENDANCES
-----------
Bibliothèque standard Python uniquement.
"""

from __future__ import annotations

from dataclasses import dataclass
import cmath
import math
import unittest

from typing import Optional, Sequence


EPSILON = 1e-12

CONFIGURATIONS = ("1A", "0A", "0B", "1B")

EPISTEMIC_STATUSES = (
    "exploratory",
    "formalized",
    "empirically_supported",
)

# Les transitions conceptuelles restent ouvertes
# dans les deux directions entre configurations adjacentes.
TRANSITIONS = (
    ("1A", "0A"),
    ("0A", "1A"),
    ("0A", "0B"),
    ("0B", "0A"),
    ("0B", "1B"),
    ("1B", "0B"),
)


# ---------------------------------------------------------------------
# 1A — ESPACE DES POSSIBILITÉS 4D
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class PossibilityPoint:
    """
    Configuration possible dans un espace à quatre dimensions.

    probability :
        Poids probabiliste non négatif.

    parent_ids :
        Relations arborescentes facultatives.
    """

    identifier: str
    coordinates: tuple[float, float, float, float]
    probability: float
    parent_ids: tuple[str, ...] = ()

    def __post_init__(self):

        if not self.identifier:
            raise ValueError("Identifiant obligatoire.")

        if len(self.coordinates) != 4:
            raise ValueError("1A exige quatre coordonnées.")

        if not all(math.isfinite(x) for x in self.coordinates):
            raise ValueError("Coordonnées non finies.")

        if not math.isfinite(self.probability):
            raise ValueError("Probabilité non finie.")

        if self.probability < 0:
            raise ValueError("Probabilité négative interdite.")


# ---------------------------------------------------------------------
# 0A — OPÉRATEUR DIRECTIONNEL
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class DirectionalOperator:
    """
    Transformation directionnelle 4D -> 3D.

    matrix :
        Matrice 3 x 4.

    Les trois lignes correspondent aux trois axes
    de projection spatiale.

    Cet opérateur définit une transformation mathématique.
    Il ne prétend pas démontrer un mécanisme physique.
    """

    matrix: tuple[
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]

    def __post_init__(self):

        if len(self.matrix) != 3:
            raise ValueError("La matrice doit avoir trois lignes.")

        for row in self.matrix:

            if len(row) != 4:
                raise ValueError("Chaque ligne doit avoir quatre éléments.")

            if not all(math.isfinite(x) for x in row):
                raise ValueError("Matrice non finie.")

    def project(
        self,
        coordinates: tuple[float, float, float, float],
    ) -> tuple[float, float, float]:

        if len(coordinates) != 4:
            raise ValueError("L'entrée doit être de dimension 4.")

        return tuple(
            sum(a * b for a, b in zip(row, coordinates))
            for row in self.matrix
        )


DEFAULT_OPERATOR = DirectionalOperator(
    matrix=(
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
    )
)


# ---------------------------------------------------------------------
# 0B — DISTRIBUTION INFORMATIONNELLE
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class InformationNode:
    """
    Point informationnel dans l'espace 0B.

    coordinates :
        Position reconstruite en trois dimensions.

    probability :
        Contribution probabiliste normalisée.

    parent_ids :
        Relations structurelles entre configurations.

    phase :
        Phase facultative, lorsqu'elle est disponible.
        Elle n'est jamais déduite automatiquement
        d'une simple probabilité.
    """

    identifier: str
    coordinates: tuple[float, float, float]
    probability: float
    parent_ids: tuple[str, ...] = ()
    phase: Optional[float] = None

    def __post_init__(self):

        if not self.identifier:
            raise ValueError("Identifiant obligatoire.")

        if len(self.coordinates) != 3:
            raise ValueError("0B exige trois coordonnées.")

        if not all(math.isfinite(x) for x in self.coordinates):
            raise ValueError("Coordonnées non finies.")

        if not math.isfinite(self.probability):
            raise ValueError("Probabilité non finie.")

        if self.probability < 0:
            raise ValueError("Probabilité négative.")

        if self.phase is not None:
            if not math.isfinite(self.phase):
                raise ValueError("Phase non finie.")


@dataclass(frozen=True)
class InformationSpace:
    """
    Ensemble informationnel 0B.

    Aucun rayon, aucune sphère et aucune frontière
    volumique ne sont imposés à cet ensemble.
    """

    nodes: tuple[InformationNode, ...]

    def __post_init__(self):

        if not self.nodes:
            raise ValueError("L'espace informationnel est vide.")

        identifiers = [node.identifier for node in self.nodes]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Identifiants dupliqués.")

        total = sum(node.probability for node in self.nodes)

        if not math.isfinite(total) or total <= 0:
            raise ValueError("Masse probabiliste totale invalide.")

        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError("Les probabilités doivent être normalisées.")

        validate_arborescence(self.nodes)

    @property
    def total_probability(self) -> float:
        return sum(node.probability for node in self.nodes)

    @property
    def spatial_extension(self) -> tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]:

        """
        Étendue descriptive des points.

        Cette enveloppe statistique n'est pas une frontière
        physique ni un volume délimitant l'information.
        """

        return tuple(
            (
                min(node.coordinates[axis] for node in self.nodes),
                max(node.coordinates[axis] for node in self.nodes),
            )
            for axis in range(3)
        )


def validate_arborescence(
    nodes: Sequence[InformationNode],
) -> None:

    """
    Vérifie les références et l'absence de cycles.

    Plusieurs parents sont permis : le réseau peut donc
    être arborescent ou réticulaire.
    """

    identifiers = {node.identifier for node in nodes}

    for node in nodes:
        for parent in node.parent_ids:
            if parent not in identifiers:
                raise ValueError(
                    f"Parent inconnu : {parent}"
                )

    visited = set()
    active = set()

    adjacency = {
        node.identifier: node.parent_ids
        for node in nodes
    }

    def visit(identifier):

        if identifier in active:
            raise ValueError("Cycle détecté dans le réseau.")

        if identifier in visited:
            return

        active.add(identifier)

        for parent in adjacency[identifier]:
            visit(parent)

        active.remove(identifier)
        visited.add(identifier)

    for identifier in identifiers:
        visit(identifier)


def build_information_space(
    possibilities: Sequence[PossibilityPoint],
    operator: DirectionalOperator = DEFAULT_OPERATOR,
) -> InformationSpace:

    """
    Conversion 1A -> 0A -> 0B.

    Les positions passent par l'opérateur directionnel.
    Les probabilités sont normalisées.
    Les relations arborescentes sont préservées.
    """

    if not possibilities:
        raise ValueError("Aucune possibilité fournie.")

    total = sum(point.probability for point in possibilities)

    if not math.isfinite(total) or total <= 0:
        raise ValueError("Somme probabiliste invalide.")

    identifiers = [point.identifier for point in possibilities]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Identifiants 1A dupliqués.")

    nodes = []

    for point in possibilities:

        position = operator.project(point.coordinates)

        nodes.append(
            InformationNode(
                identifier=point.identifier,
                coordinates=position,
                probability=point.probability / total,
                parent_ids=point.parent_ids,
            )
        )

    return InformationSpace(nodes=tuple(nodes))


# ---------------------------------------------------------------------
# 1B — PROJECTION 3D
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class ProjectedPoint:

    identifier: str
    coordinates: tuple[float, float, float]
    probability: float
    parent_ids: tuple[str, ...]
    phase: Optional[float]


@dataclass(frozen=True)
class Projection3D:

    points: tuple[ProjectedPoint, ...]
    source_configuration: str = "0B"

    @property
    def number_of_points(self) -> int:
        return len(self.points)


def project_information_space(
    information_space: InformationSpace,
) -> Projection3D:

    """
    Conversion 0B -> 1B.

    La projection conserve :
    - les positions ;
    - les probabilités ;
    - les ramifications ;
    - les phases disponibles.
    """

    points = tuple(
        ProjectedPoint(
            identifier=node.identifier,
            coordinates=node.coordinates,
            probability=node.probability,
            parent_ids=node.parent_ids,
            phase=node.phase,
        )
        for node in information_space.nodes
    )

    return Projection3D(points=points)


# ---------------------------------------------------------------------
# PROJECTION ONDULATOIRE / CHAMP DE RECONSTRUCTION
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class FieldEvaluation:

    value: complex | float
    mode: str
    phase_available: bool


def evaluate_projected_field(
    projection: Projection3D,
    position: tuple[float, float, float],
    bandwidth: float,
) -> FieldEvaluation:

    """
    Évalue un champ reconstruit par noyaux gaussiens.

    Sans phases :
        reconstruction d'un champ de densité pondéré.

    Avec phases :
        reconstruction d'une amplitude complexe.

    ATTENTION :
        Ce calcul est une représentation mathématique.
        Il ne constitue pas une démonstration d'onde
        physique ou de champ électromagnétique.
    """

    if len(position) != 3:
        raise ValueError("Position de dimension 3 requise.")

    if not all(math.isfinite(x) for x in position):
        raise ValueError("Position non finie.")

    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Largeur de noyau invalide.")

    has_all_phases = all(
        point.phase is not None
        for point in projection.points
    )

    contributions = []

    for point in projection.points:

        distance_squared = sum(
            (a - b) ** 2
            for a, b in zip(position, point.coordinates)
        )

        kernel = math.exp(
            -distance_squared / (2.0 * bandwidth ** 2)
        )

        if has_all_phases:

            amplitude = math.sqrt(point.probability)

            contribution = (
                amplitude
                * cmath.exp(1j * point.phase)
                * kernel
            )

        else:

            contribution = point.probability * kernel

        contributions.append(contribution)

    result = sum(contributions)

    if has_all_phases:

        return FieldEvaluation(
            value=complex(result),
            mode="complex_amplitude",
            phase_available=True,
        )

    return FieldEvaluation(
        value=float(result),
        mode="probability_density_projection",
        phase_available=False,
    )


# ---------------------------------------------------------------------
# VOLUME PERCEPTIF EFFECTIF — MESURE DÉRIVÉE
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class EffectiveVolumeResult:

    effective_volume: float
    total_quadrature_volume: float
    spatial_efficiency: float


def compute_effective_volume(
    probabilities: Sequence[float],
    quadrature_volumes: Sequence[float],
) -> EffectiveVolumeResult:

    """
    Volume de participation inverse :

        V_eff = 1 / sum(p_k² / DeltaV_k)

    Les volumes de quadrature sont des poids numériques
    fournis par une méthode de reconstruction.

    Ils ne définissent pas une frontière préalable
    de l'espace informationnel.
    """

    if len(probabilities) != len(quadrature_volumes):
        raise ValueError("Longueurs incompatibles.")

    if not probabilities:
        raise ValueError("Données vides.")

    if any(
        not math.isfinite(p) or p < 0
        for p in probabilities
    ):
        raise ValueError("Probabilités invalides.")

    if any(
        not math.isfinite(v) or v <= 0
        for v in quadrature_volumes
    ):
        raise ValueError("Volumes de quadrature invalides.")

    total_probability = sum(probabilities)

    if total_probability <= 0:
        raise ValueError("Probabilité totale nulle.")

    normalized = tuple(
        p / total_probability
        for p in probabilities
    )

    denominator = sum(
        p ** 2 / volume
        for p, volume in zip(normalized, quadrature_volumes)
    )

    if denominator <= 0:
        raise ArithmeticError("Dénominateur invalide.")

    effective = 1.0 / denominator
    total_volume = sum(quadrature_volumes)

    return EffectiveVolumeResult(
        effective_volume=effective,
        total_quadrature_volume=total_volume,
        spatial_efficiency=effective / total_volume,
    )


# ---------------------------------------------------------------------
# GESTION DES CONVERSIONS ET STATUTS ÉPISTÉMIQUES
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class TransitionRecord:

    source: str
    destination: str
    permitted: bool
    epistemic_status: str


def transition_is_permitted(
    source: str,
    destination: str,
) -> bool:

    """
    L'incertitude empirique ne bloque pas une conversion
    mathématique ou exploratoire.

    Seule une transition absente de l'architecture
    est refusée par ce registre.
    """

    if source not in CONFIGURATIONS:
        return False

    if destination not in CONFIGURATIONS:
        return False

    return (source, destination) in TRANSITIONS


def create_transition_record(
    source: str,
    destination: str,
    epistemic_status: str = "exploratory",
) -> TransitionRecord:

    if epistemic_status not in EPISTEMIC_STATUSES:
        raise ValueError("Statut épistémique inconnu.")

    permitted = transition_is_permitted(
        source,
        destination,
    )

    return TransitionRecord(
        source=source,
        destination=destination,
        permitted=permitted,
        epistemic_status=epistemic_status,
    )


# ---------------------------------------------------------------------
# AFFICHAGE
# ---------------------------------------------------------------------

def display_model(
    possibilities: Sequence[PossibilityPoint],
    information_space: InformationSpace,
    projection: Projection3D,
) -> None:

    print("=" * 72)
    print("BIOFIELD MODEL")
    print("INFORMATION SPACE INTERFACE")
    print("=" * 72)

    print("\n[1] ARCHITECTURE CONFIGURATIONNELLE")

    for config in CONFIGURATIONS:
        print(f"Configuration : {config}")

    print("\n[2] 1A — POSSIBILITÉS")

    print(f"Nombre de configurations : {len(possibilities)}")

    print("\n[3] 0B — ESPACE INFORMATIONNEL")

    print(f"Nombre de points : {len(information_space.nodes)}")
    print(f"Masse probabiliste : {information_space.total_probability:.9f}")

    print("Extension spatiale descriptive :")

    for axis, bounds in zip(
        ("X", "Y", "Z"),
        information_space.spatial_extension,
    ):
        print(
            f"  {axis} : {bounds[0]:.6f} à {bounds[1]:.6f}"
        )

    print("\n[4] ARBORESCENCE")

    for node in information_space.nodes:
        print(
            f"{node.identifier} | "
            f"P={node.probability:.6f} | "
            f"parents={node.parent_ids}"
        )

    print("\n[5] 1B — PROJECTION")

    print(f"Points reconstruits : {projection.number_of_points}")

    print("\n[6] STATUT SCIENTIFIQUE")

    print("Transformation mathématique : implémentée.")
    print("Distribution empirique : non fournie.")
    print("Phase physique : non présumée.")
    print("Frontière volumique préalable : aucune.")
    print("Extension : issue des configurations.")

    print("=" * 72)


# ---------------------------------------------------------------------
# TESTS
# ---------------------------------------------------------------------

class TestInformationSpaceInterface(unittest.TestCase):

    def setUp(self):

        self.possibilities = (
            PossibilityPoint(
                "A",
                (0.0, 0.0, 0.0, 0.0),
                0.5,
            ),
            PossibilityPoint(
                "B",
                (1.0, 2.0, 3.0, 4.0),
                0.3,
                ("A",),
            ),
            PossibilityPoint(
                "C",
                (2.0, 4.0, 6.0, 8.0),
                0.2,
                ("B",),
            ),
        )

        self.space = build_information_space(
            self.possibilities
        )

        self.projection = project_information_space(
            self.space
        )

    def test_01_four_configurations(self):
        self.assertEqual(
            CONFIGURATIONS,
            ("1A", "0A", "0B", "1B"),
        )

    def test_02_directional_projection(self):

        result = DEFAULT_OPERATOR.project(
            (1.0, 2.0, 3.0, 4.0)
        )

        self.assertEqual(result, (1.0, 2.0, 3.0))

    def test_03_information_space_creation(self):
        self.assertEqual(len(self.space.nodes), 3)

    def test_04_probability_normalization(self):
        self.assertAlmostEqual(
            self.space.total_probability,
            1.0,
        )

    def test_05_first_probability(self):
        self.assertAlmostEqual(
            self.space.nodes[0].probability,
            0.5,
        )

    def test_06_tree_preservation(self):
        self.assertEqual(
            self.space.nodes[2].parent_ids,
            ("B",),
        )

    def test_07_spatial_extension(self):

        bounds = self.space.spatial_extension

        self.assertEqual(bounds[0], (0.0, 2.0))
        self.assertEqual(bounds[1], (0.0, 4.0))
        self.assertEqual(bounds[2], (0.0, 6.0))

    def test_08_projection_count(self):
        self.assertEqual(
            self.projection.number_of_points,
            3,
        )

    def test_09_projection_preserves_probabilities(self):

        original = [
            node.probability
            for node in self.space.nodes
        ]

        projected = [
            point.probability
            for point in self.projection.points
        ]

        self.assertEqual(original, projected)

    def test_10_projection_preserves_relations(self):

        self.assertEqual(
            self.projection.points[1].parent_ids,
            ("A",),
        )

    def test_11_density_without_phase(self):

        result = evaluate_projected_field(
            self.projection,
            (0.0, 0.0, 0.0),
            1.0,
        )

        self.assertEqual(
            result.mode,
            "probability_density_projection",
        )

        self.assertIsInstance(result.value, float)

    def test_12_amplitude_with_phase(self):

        phased_nodes = tuple(
            InformationNode(
                node.identifier,
                node.coordinates,
                node.probability,
                node.parent_ids,
                phase=0.0,
            )
            for node in self.space.nodes
        )

        phased_space = InformationSpace(phased_nodes)

        projection = project_information_space(
            phased_space
        )

        result = evaluate_projected_field(
            projection,
            (0.0, 0.0, 0.0),
            1.0,
        )

        self.assertEqual(
            result.mode,
            "complex_amplitude",
        )

        self.assertIsInstance(result.value, complex)

    def test_13_effective_volume(self):

        result = compute_effective_volume(
            [0.5, 0.3, 0.2],
            [100.0, 200.0, 300.0],
        )

        self.assertGreater(
            result.effective_volume,
            0,
        )

    def test_14_effective_volume_bound(self):

        result = compute_effective_volume(
            [0.5, 0.3, 0.2],
            [100.0, 200.0, 300.0],
        )

        self.assertLessEqual(
            result.effective_volume,
            result.total_quadrature_volume + EPSILON,
        )

    def test_15_transition_forward(self):

        self.assertTrue(
            transition_is_permitted("1A", "0A")
        )

    def test_16_transition_reverse(self):

        self.assertTrue(
            transition_is_permitted("0B", "0A")
        )

    def test_17_transition_chain(self):

        self.assertTrue(
            transition_is_permitted("0A", "0B")
        )

        self.assertTrue(
            transition_is_permitted("0B", "1B")
        )

    def test_18_empirical_uncertainty_does_not_block(self):

        record = create_transition_record(
            "1A",
            "0A",
            "exploratory",
        )

        self.assertTrue(record.permitted)

    def test_19_invalid_transition(self):

        self.assertFalse(
            transition_is_permitted("1A", "1B")
        )

    def test_20_negative_probability(self):

        with self.assertRaises(ValueError):

            PossibilityPoint(
                "X",
                (0.0, 0.0, 0.0, 0.0),
                -0.1,
            )

    def test_21_invalid_normalization(self):

        with self.assertRaises(ValueError):

            InformationSpace(
                (
                    InformationNode(
                        "A",
                        (0.0, 0.0, 0.0),
                        0.5,
                    ),
                )
            )

    def test_22_invalid_parent(self):

        with self.assertRaises(ValueError):

            InformationSpace(
                (
                    InformationNode(
                        "A",
                        (0.0, 0.0, 0.0),
                        0.5,
                        ("UNKNOWN",),
                    ),
                    InformationNode(
                        "B",
                        (1.0, 0.0, 0.0),
                        0.5,
                    ),
                )
            )

    def test_23_cycle_detection(self):

        with self.assertRaises(ValueError):

            InformationSpace(
                (
                    InformationNode(
                        "A",
                        (0.0, 0.0, 0.0),
                        0.5,
                        ("B",),
                    ),
                    InformationNode(
                        "B",
                        (1.0, 0.0, 0.0),
                        0.5,
                        ("A",),
                    ),
                )
            )

    def test_24_invalid_bandwidth(self):

        with self.assertRaises(ValueError):

            evaluate_projected_field(
                self.projection,
                (0.0, 0.0, 0.0),
                0.0,
            )

    def test_25_invalid_quadrature(self):

        with self.assertRaises(ValueError):

            compute_effective_volume(
                [0.5, 0.5],
                [100.0, 0.0],
            )


# ---------------------------------------------------------------------
# EXÉCUTION
# ---------------------------------------------------------------------

def main():

    possibilities = (
        PossibilityPoint(
            "A",
            (0.0, 0.0, 0.0, 0.0),
            0.5,
        ),
        PossibilityPoint(
            "B",
            (1.0, 2.0, 3.0, 4.0),
            0.3,
            ("A",),
        ),
        PossibilityPoint(
            "C",
            (2.0, 4.0, 6.0, 8.0),
            0.2,
            ("B",),
        ),
    )

    information_space = build_information_space(
        possibilities,
        DEFAULT_OPERATOR,
    )

    projection = project_information_space(
        information_space
    )

    display_model(
        possibilities,
        information_space,
        projection,
    )


if __name__ == "__main__":
    main()
