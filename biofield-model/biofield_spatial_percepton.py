
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
biofield_spatial_percepton.py
=============================

BIOFIELD MODEL
Raccordement entre information de Shapley et géométrie spatiale.

Auteur : Xioranne Lessard — Axiomes Base Labs

Architecture :
1. Constantes
2. Structure SpatialCell
3. Validation géométrique tridimensionnelle
4. Structure SpatialPerceptonResult
5. Normalisation et calcul du volume perceptif effectif
6. Raccordement avec GaussianShapleyAllocator
7. Affichage détaillé
8. Démonstration synthétique
9. Tests unitaires
10. Exécution autonome

Fondement mathématique :

    p_k = phi_k / sum(phi_j)

    rho_k = p_k / Delta_V_k

    V_P = 1 / sum(p_k**2 / Delta_V_k)

    N_P = V_P / V_reference

Les contributions phi_k sont des attributions informationnelles.
Leur association à des cellules spatiales est une hypothèse de
correspondance expérimentale, et non une propriété fournie par
le calcul de Shapley lui-même.

Le volume V_P est une définition opérationnelle construite à
partir de cette correspondance.

Invariant :

    0 < V_P <= V_spatial

L'égalité est obtenue lorsque la densité p_k / Delta_V_k
est uniforme sur les cellules.

Convention :
    1 percepton = 1 mm³ par défaut.

Cette unité est conventionnelle et ne constitue pas un
étalonnage physiologique.

Géométrie :
    - Cellules parallélépipédiques rectangles.
    - Coordonnées cartésiennes x, y, z.
    - Dimensions en millimètres.
    - Chevauchements volumiques interdits.
    - Frontières communes autorisées.
    - Tolérance géométrique absolue configurable en mm.

Dépendances : bibliothèque standard Python uniquement.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import fsum, isfinite, prod
from typing import Optional, Sequence
import unittest


# ============================================================
# 1. CONSTANTES
# ============================================================

GEOMETRY_TOL = 1e-9
DEFAULT_PERCEPTON_MM3 = 1.0

AXIS_COUNT = 3
AXES = ("x", "y", "z")

NUMERICAL_TOL = 1e-12


# ============================================================
# 2. STRUCTURE D'UNE CELLULE SPATIALE
# ============================================================

@dataclass(frozen=True)
class SpatialCell:
    """
    Cellule spatiale parallélépipédique.

    name :
        Identifiant unique de la cellule.

    origin_mm :
        Coordonnées du coin inférieur (x, y, z).

    size_mm :
        Dimensions physiques (longueur, largeur, hauteur).

    Toutes les coordonnées et dimensions sont exprimées en mm.
    """

    name: str
    origin_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]

    def validate(self) -> None:
        """Valide la structure et les paramètres géométriques."""

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Le nom d'une cellule ne peut pas être vide.")

        for attribute_name, values in (
            ("origin_mm", self.origin_mm),
            ("size_mm", self.size_mm),
        ):
            try:
                count = len(values)
            except TypeError as exc:
                raise ValueError(
                    f"{self.name}: {attribute_name} doit être une séquence."
                ) from exc

            if count != AXIS_COUNT:
                raise ValueError(
                    f"{self.name}: {attribute_name} doit contenir "
                    "trois valeurs."
                )

        for axis, value in enumerate(self.origin_mm):
            try:
                numeric_value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"{self.name}: coordonnée invalide "
                    f"sur l'axe {AXES[axis]}."
                ) from exc

            if not isfinite(numeric_value):
                raise ValueError(
                    f"{self.name}: coordonnée non finie "
                    f"sur l'axe {AXES[axis]}."
                )

        for axis, value in enumerate(self.size_mm):
            try:
                numeric_value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"{self.name}: dimension invalide "
                    f"sur l'axe {AXES[axis]}."
                ) from exc

            if not isfinite(numeric_value) or numeric_value <= 0.0:
                raise ValueError(
                    f"{self.name}: dimension invalide "
                    f"sur l'axe {AXES[axis]}."
                )

        for axis in range(AXIS_COUNT):
            upper = (
                float(self.origin_mm[axis])
                + float(self.size_mm[axis])
            )

            if not isfinite(upper):
                raise ValueError(
                    f"{self.name}: débordement géométrique "
                    f"sur l'axe {AXES[axis]}."
                )

    @property
    def volume_mm3(self) -> float:
        """Retourne le volume physique de la cellule en mm³."""

        self.validate()

        volume = prod(float(value) for value in self.size_mm)

        if not isfinite(volume) or volume <= 0.0:
            raise ArithmeticError(
                f"{self.name}: volume physique non représentable."
            )

        return volume

    @property
    def upper_mm(self) -> tuple[float, float, float]:
        """Retourne les coordonnées du coin supérieur."""

        self.validate()

        upper = tuple(
            float(origin) + float(size)
            for origin, size in zip(self.origin_mm, self.size_mm)
        )

        if not all(isfinite(value) for value in upper):
            raise ArithmeticError(
                f"{self.name}: coordonnées supérieures non représentables."
            )

        return upper


# ============================================================
# 3. VALIDATION GÉOMÉTRIQUE
# ============================================================

def validate_geometry_tolerance(
    tolerance: float = GEOMETRY_TOL,
) -> float:
    """
    Valide la tolérance géométrique absolue exprimée en mm.

    Une tolérance plus grande peut ignorer des chevauchements
    dont l'épaisseur est inférieure ou égale à cette valeur.

    La tolérance ne doit donc pas être interprétée comme une
    incertitude physique universelle.
    """

    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "La tolérance géométrique doit être numérique."
        ) from exc

    if not isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            "La tolérance géométrique doit être finie "
            "et positive ou nulle."
        )

    return tolerance


def cells_overlap(
    cell_a: SpatialCell,
    cell_b: SpatialCell,
    tolerance: float = GEOMETRY_TOL,
) -> bool:
    """
    Détecte un chevauchement volumique entre deux cellules.

    Un contact sur une frontière, une arête ou un sommet
    n'est pas considéré comme un chevauchement volumique.

    La tolérance est absolue et exprimée en mm.
    Un chevauchement inférieur ou égal à la tolérance
    sur au moins un axe n'est pas retenu.
    """

    tolerance = validate_geometry_tolerance(tolerance)

    if not isinstance(cell_a, SpatialCell):
        raise TypeError("cell_a doit être une SpatialCell.")

    if not isinstance(cell_b, SpatialCell):
        raise TypeError("cell_b doit être une SpatialCell.")

    cell_a.validate()
    cell_b.validate()

    upper_a = cell_a.upper_mm
    upper_b = cell_b.upper_mm

    for axis in range(AXIS_COUNT):
        lower_a = float(cell_a.origin_mm[axis])
        lower_b = float(cell_b.origin_mm[axis])

        overlap_length = (
            min(upper_a[axis], upper_b[axis])
            - max(lower_a, lower_b)
        )

        if overlap_length <= tolerance:
            return False

    return True


def validate_spatial_cells(
    cells: Sequence[SpatialCell],
    tolerance: float = GEOMETRY_TOL,
) -> None:
    """
    Valide l'ensemble spatial.

    Contrôles :
        - présence de cellules ;
        - type et validité de chaque cellule ;
        - unicité des noms ;
        - absence de chevauchement volumique.
    """

    tolerance = validate_geometry_tolerance(tolerance)

    try:
        cell_list = tuple(cells)
    except TypeError as exc:
        raise ValueError(
            "Les cellules spatiales doivent former une séquence."
        ) from exc

    if len(cell_list) == 0:
        raise ValueError("Aucune cellule spatiale fournie.")

    for cell in cell_list:
        if not isinstance(cell, SpatialCell):
            raise TypeError(
                "Chaque élément doit être une instance de SpatialCell."
            )
        cell.validate()

    names = [cell.name for cell in cell_list]

    if len(names) != len(set(names)):
        raise ValueError(
            "Les noms des cellules doivent être uniques."
        )

    for cell_a, cell_b in combinations(cell_list, 2):
        if cells_overlap(
            cell_a,
            cell_b,
            tolerance=tolerance,
        ):
            raise ValueError(
                "Chevauchement spatial détecté entre "
                f"{cell_a.name} et {cell_b.name}."
            )


# ============================================================
# 4. STRUCTURE DU RÉSULTAT
# ============================================================

@dataclass(frozen=True)
class SpatialPerceptonResult:
    """
    Résultat complet du calcul spatial.

    Les champs initiaux sont conservés pour préserver
    la compatibilité avec les utilisateurs du module.

    shapley_player_to_cell :
        Nom de la cellule associée à chaque joueur Shapley,
        dans l'ordre des contributions fournies.

    mapping_is_explicit :
        False signifie que l'association positionnelle
        entre joueurs et cellules a été utilisée.
        True signifie qu'un mapping a été fourni explicitement.
    """

    information_bits: float
    probabilities: tuple[float, ...]
    densities_per_mm3: tuple[float, ...]
    cell_volumes_mm3: tuple[float, ...]
    total_spatial_volume_mm3: float
    effective_volume_mm3: float
    percepton_reference_mm3: float
    percepton_count: float
    spatial_efficiency: float

    shapley_player_to_cell: tuple[str, ...] = ()
    mapping_is_explicit: bool = False

    @property
    def information_density_uniformity(self) -> float:
        """
        Ratio descriptif min(rho_k) / max(rho_k).

        Valeur comprise entre 0 et 1.
        Une valeur de 1 indique des densités égales
        parmi les cellules représentées.

        Ce ratio n'est pas un indice biologique universel.
        """

        if not self.densities_per_mm3:
            return 0.0

        maximum = max(self.densities_per_mm3)

        if maximum <= 0.0:
            return 0.0

        minimum = min(self.densities_per_mm3)

        return minimum / maximum

    @property
    def effective_volume_ratio(self) -> float:
        """Rapport du volume effectif au volume spatial total."""

        return self.spatial_efficiency


# ============================================================
# 5. NORMALISATION ET CALCUL DU VOLUME PERCEPTIF
# ============================================================

def _normalize_contributions(
    phi: Sequence[float],
) -> tuple[list[float], float]:
    """
    Normalise les contributions informationnelles.

    Les contributions doivent être finies et non négatives.
    Une information totale nulle est rejetée : aucun volume
    effectif n'est estimable dans ce cas.

    Retour :
        probabilities
        total_information
    """

    try:
        values = tuple(phi)
    except TypeError as exc:
        raise ValueError(
            "Les contributions doivent former une séquence."
        ) from exc

    if len(values) == 0:
        raise ValueError(
            "Aucune contribution informationnelle fournie."
        )

    contributions = []

    for k, value in enumerate(values):
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"La contribution phi[{k}] est invalide."
            ) from exc

        if not isfinite(value):
            raise ValueError(
                f"La contribution phi[{k}] n'est pas finie."
            )

        if value < 0.0:
            raise ValueError(
                f"La contribution phi[{k}] est négative."
            )

        contributions.append(value)

    maximum = max(contributions)

    if maximum <= 0.0:
        raise ValueError(
            "Information totale nulle : aucun volume effectif "
            "ne peut être estimé."
        )

    scaled = [
        value / maximum
        for value in contributions
    ]

    scaled_total = fsum(scaled)

    if not isfinite(scaled_total) or scaled_total <= 0.0:
        raise ArithmeticError(
            "Impossible de normaliser les contributions."
        )

    probabilities = [
        value / scaled_total
        for value in scaled
    ]

    try:
        total_information = fsum(contributions)
    except OverflowError as exc:
        raise ArithmeticError(
            "L'information totale dépasse la capacité numérique."
        ) from exc

    if not isfinite(total_information):
        raise ArithmeticError(
            "L'information totale n'est pas représentable."
        )

    return probabilities, total_information


def _resolve_mapping(
    cells: Sequence[SpatialCell],
    mapping: Optional[Sequence[str]],
) -> tuple[tuple[str, ...], bool]:
    """
    Détermine la correspondance joueur Shapley -> cellule.

    Sans mapping explicite, l'ordre positionnel est conservé.
    Avec mapping, chaque nom désigne la cellule associée au
    joueur Shapley correspondant.

    Le mapping doit être une permutation exacte des noms
    des cellules fournies.
    """

    cell_names = tuple(cell.name for cell in cells)

    if mapping is None:
        return cell_names, False

    try:
        mapping_names = tuple(mapping)
    except TypeError as exc:
        raise ValueError(
            "Le mapping doit être une séquence de noms de cellules."
        ) from exc

    if len(mapping_names) != len(cell_names):
        raise ValueError(
            "Le mapping doit contenir un nom par joueur Shapley."
        )

    if any(
        not isinstance(name, str) or not name.strip()
        for name in mapping_names
    ):
        raise ValueError(
            "Chaque entrée du mapping doit être un nom non vide."
        )

    if len(set(mapping_names)) != len(mapping_names):
        raise ValueError(
            "Le mapping contient des noms de cellules dupliqués."
        )

    if set(mapping_names) != set(cell_names):
        raise ValueError(
            "Le mapping doit correspondre exactement aux noms "
            "des cellules fournies."
        )

    return mapping_names, True


def compute_spatial_percepton(
    phi: Sequence[float],
    cells: Sequence[SpatialCell],
    percepton_reference_mm3: float = DEFAULT_PERCEPTON_MM3,
    *,
    mapping: Optional[Sequence[str]] = None,
    geometry_tolerance_mm: float = GEOMETRY_TOL,
) -> SpatialPerceptonResult:
    """
    Calcule le volume perceptif effectif.

    Entrées :
        phi :
            Contributions informationnelles de Shapley en bits.

        cells :
            Cellules spatiales physiques.

        percepton_reference_mm3 :
            Volume conventionnel d'un percepton.

        mapping :
            Noms des cellules associées aux joueurs Shapley,
            dans l'ordre des contributions phi.

            Si None, l'ordre positionnel est utilisé et signalé
            dans le résultat comme mapping non explicite.

        geometry_tolerance_mm :
            Tolérance géométrique absolue en mm.

    Formules :

        p_k = phi_k / somme(phi)

        rho_k = p_k / Delta_V_k

        V_P = 1 / somme(p_k² / Delta_V_k)

        N_P = V_P / V_reference

    Le passage de Shapley à une distribution spatiale dépend
    de la correspondance joueur-cellule déclarée par le protocole.

    Le calcul ne constitue pas, à lui seul, une validation
    physiologique de cette correspondance.
    """

    try:
        phi_values = tuple(phi)
        cell_values = tuple(cells)
    except TypeError as exc:
        raise ValueError(
            "phi et cells doivent être des séquences."
        ) from exc

    if len(phi_values) != len(cell_values):
        raise ValueError(
            "Le nombre de contributions Shapley doit correspondre "
            "au nombre de cellules spatiales."
        )

    if len(phi_values) == 0:
        raise ValueError(
            "Aucune contribution informationnelle fournie."
        )

    try:
        reference = float(percepton_reference_mm3)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Le volume de référence doit être numérique."
        ) from exc

    if not isfinite(reference) or reference <= 0.0:
        raise ValueError(
            "Le volume de référence du percepton doit être "
            "strictement positif et fini."
        )

    tolerance = validate_geometry_tolerance(
        geometry_tolerance_mm
    )

    validate_spatial_cells(
        cell_values,
        tolerance=tolerance,
    )

    mapping_names, mapping_is_explicit = _resolve_mapping(
        cell_values,
        mapping,
    )

    player_probabilities, total_information = (
        _normalize_contributions(phi_values)
    )

    # Les probabilités sont réordonnées selon l'ordre des cellules.
    probability_by_cell = {
        name: probability
        for name, probability in zip(
            mapping_names,
            player_probabilities,
        )
    }

    probabilities = [
        probability_by_cell[cell.name]
        for cell in cell_values
    ]

    volumes = [
        cell.volume_mm3
        for cell in cell_values
    ]

    try:
        total_spatial_volume = fsum(volumes)
    except OverflowError as exc:
        raise ArithmeticError(
            "Le volume spatial total dépasse la capacité numérique."
        ) from exc

    if (
        not isfinite(total_spatial_volume)
        or total_spatial_volume <= 0.0
    ):
        raise ArithmeticError(
            "Le volume spatial total est invalide."
        )

    densities = []

    for probability, volume in zip(probabilities, volumes):
        density = probability / volume

        if not isfinite(density):
            raise ArithmeticError(
                "Densité informationnelle non représentable."
            )

        densities.append(density)

    inverse_terms = []

    for probability, volume in zip(probabilities, volumes):
        term = (probability * probability) / volume

        if not isfinite(term):
            raise ArithmeticError(
                "Terme de concentration non fini."
            )

        inverse_terms.append(term)

    try:
        inverse_effective_volume = fsum(inverse_terms)
    except OverflowError as exc:
        raise ArithmeticError(
            "La somme des termes de concentration déborde."
        ) from exc

    if (
        not isfinite(inverse_effective_volume)
        or inverse_effective_volume <= 0.0
    ):
        raise ArithmeticError(
            "Impossible de calculer le volume effectif."
        )

    effective_volume = 1.0 / inverse_effective_volume

    if (
        not isfinite(effective_volume)
        or effective_volume <= 0.0
    ):
        raise ArithmeticError(
            "Volume perceptif effectif non représentable."
        )

    percepton_count = effective_volume / reference

    if not isfinite(percepton_count):
        raise ArithmeticError(
            "Nombre de perceptons non représentable."
        )

    spatial_efficiency = (
        effective_volume / total_spatial_volume
    )

    if not isfinite(spatial_efficiency):
        raise ArithmeticError(
            "Efficacité spatiale non représentable."
        )

    if spatial_efficiency > 1.0 + NUMERICAL_TOL:
        raise ArithmeticError(
            "Violation de l'invariant V_P <= V_spatial."
        )

    spatial_efficiency = min(
        1.0,
        max(0.0, spatial_efficiency),
    )

    return SpatialPerceptonResult(
        information_bits=total_information,
        probabilities=tuple(probabilities),
        densities_per_mm3=tuple(densities),
        cell_volumes_mm3=tuple(volumes),
        total_spatial_volume_mm3=total_spatial_volume,
        effective_volume_mm3=effective_volume,
        percepton_reference_mm3=reference,
        percepton_count=percepton_count,
        spatial_efficiency=spatial_efficiency,
        shapley_player_to_cell=mapping_names,
        mapping_is_explicit=mapping_is_explicit,
    )


# ============================================================
# 6. RACCORDEMENT DIRECT AVEC SHAPLEY
# ============================================================

def estimate_from_allocator(
    allocator,
    cells: Sequence[SpatialCell],
    percepton_reference_mm3: float = DEFAULT_PERCEPTON_MM3,
    *,
    mapping: Optional[Sequence[str]] = None,
    geometry_tolerance_mm: float = GEOMETRY_TOL,
) -> SpatialPerceptonResult:
    """
    Utilise un GaussianShapleyAllocator existant.

    L'allocateur doit fournir :

        compute_shapley_values()

    Chaque joueur Shapley doit être associé à une cellule.

    Si mapping n'est pas fourni, l'association positionnelle
    est utilisée et signalée comme hypothèse dans le résultat.

    L'allocateur original n'est ni modifié ni reconstruit.
    """

    if not hasattr(allocator, "compute_shapley_values"):
        raise TypeError(
            "L'allocateur doit fournir compute_shapley_values()."
        )

    method = allocator.compute_shapley_values

    if not callable(method):
        raise TypeError(
            "compute_shapley_values doit être appelable."
        )

    phi = method()

    return compute_spatial_percepton(
        phi=phi,
        cells=cells,
        percepton_reference_mm3=percepton_reference_mm3,
        mapping=mapping,
        geometry_tolerance_mm=geometry_tolerance_mm,
    )


# ============================================================
# 7. AFFICHAGE DÉTAILLÉ DES RÉSULTATS
# ============================================================

def print_result(
    result: SpatialPerceptonResult,
    cells: Sequence[SpatialCell],
) -> None:
    """Affiche les résultats géométriques et informationnels."""

    cell_values = tuple(cells)

    if len(cell_values) != len(result.probabilities):
        raise ValueError(
            "Les cellules ne correspondent pas au résultat fourni."
        )

    if tuple(cell.name for cell in cell_values) != (
        tuple(
            name
            for name in result.shapley_player_to_cell
            if name in {cell.name for cell in cell_values}
        )
        if not result.mapping_is_explicit
        else tuple(cell.name for cell in cell_values)
    ):
        # La validation détaillée ci-dessous couvre les mappings
        # explicites et les résultats construits avec l'ordre initial.
        if set(cell.name for cell in cell_values) != set(
            result.shapley_player_to_cell
        ):
            raise ValueError(
                "Les cellules ne correspondent pas au mapping du résultat."
            )

    print("=" * 72)
    print("BIOFIELD MODEL")
    print("VOLUME PERCEPTIF SPATIAL — PERCEPTON")
    print("=" * 72)

    print(
        f"\nInformation totale : "
        f"{result.information_bits:.12g} bits"
    )

    print(
        "\nCorrespondance joueur Shapley -> cellule : "
        f"{'explicite' if result.mapping_is_explicit else 'positionnelle'}"
    )

    for index, name in enumerate(result.shapley_player_to_cell):
        print(f"  Joueur {index} -> {name}")

    print("\nCELLULES SPATIALES")

    cell_by_name = {cell.name: cell for cell in cell_values}

    for index, cell in enumerate(cell_values):
        print(f"\n  Cellule : {cell.name}")
        print(f"    Origine (mm) : {cell.origin_mm}")
        print(f"    Dimensions (mm) : {cell.size_mm}")
        print(
            f"    Volume physique : "
            f"{result.cell_volumes_mm3[index]:.9f} mm³"
        )
        print(
            f"    Probabilité informationnelle : "
            f"{result.probabilities[index]:.12f}"
        )
        print(
            f"    Densité informationnelle : "
            f"{result.densities_per_mm3[index]:.12g} mm⁻³"
        )

    print("\nRÉSULTAT VOLUMIQUE")
    print(
        f"  Volume spatial total : "
        f"{result.total_spatial_volume_mm3:.9f} mm³"
    )
    print(
        f"  Volume perceptif effectif : "
        f"{result.effective_volume_mm3:.12f} mm³"
    )
    print(
        f"  Référence : 1 percepton = "
        f"{result.percepton_reference_mm3:.9f} mm³"
    )
    print(
        f"  Nombre de perceptons : "
        f"{result.percepton_count:.12f}"
    )
    print(
        f"  Efficacité spatiale : "
        f"{result.spatial_efficiency:.12f}"
    )
    print(
        f"  Ratio descriptif d'uniformité : "
        f"{result.information_density_uniformity:.12f}"
    )

    print("\nINVARIANTS")
    print(
        f"  V_P > 0 : "
        f"{result.effective_volume_mm3 > 0.0}"
    )
    print(
        f"  V_P <= V_spatial : "
        f"{result.effective_volume_mm3 "
        f"<= result.total_spatial_volume_mm3 * (1.0 + NUMERICAL_TOL)}"
    )

    print("\n" + "=" * 72)


# ============================================================
# 8. DÉMONSTRATION SYNTHÉTIQUE
# ============================================================

def run_demo() -> None:
    """
    Démonstration synthétique avec deux cellules contiguës.

    Les coordonnées et contributions sont fictives.
    Elles ne constituent pas des mesures biologiques.
    """

    cells = [
        SpatialCell(
            name="cellule_A",
            origin_mm=(0.0, 0.0, 0.0),
            size_mm=(10.0, 10.0, 10.0),
        ),
        SpatialCell(
            name="cellule_B",
            origin_mm=(10.0, 0.0, 0.0),
            size_mm=(10.0, 10.0, 10.0),
        ),
    ]

    phi = [0.5, 0.5]

    result = compute_spatial_percepton(
        phi=phi,
        cells=cells,
        percepton_reference_mm3=1.0,
        mapping=("cellule_A", "cellule_B"),
    )

    print(
        "\nDÉMONSTRATION SYNTHÉTIQUE "
        "— PAS UNE MESURE RÉELLE"
    )

    print_result(result, cells)


# ============================================================
# 9. TESTS UNITAIRES
# ============================================================

class TestSpatialPercepton(unittest.TestCase):
    """Tests du calcul spatial et informationnel."""

    def setUp(self):
        self.cells = [
            SpatialCell(
                "A",
                (0.0, 0.0, 0.0),
                (10.0, 10.0, 10.0),
            ),
            SpatialCell(
                "B",
                (10.0, 0.0, 0.0),
                (10.0, 10.0, 10.0),
            ),
        ]

    # --------------------------------------------------------
    # Tests fondamentaux
    # --------------------------------------------------------

    def test_uniform_distribution(self):
        result = compute_spatial_percepton(
            [0.5, 0.5],
            self.cells,
        )
        self.assertAlmostEqual(
            result.effective_volume_mm3,
            2000.0,
        )

    def test_concentrated_distribution(self):
        result = compute_spatial_percepton(
            [1.0, 0.0],
            self.cells,
        )
        self.assertAlmostEqual(
            result.effective_volume_mm3,
            1000.0,
        )

    def test_total_information_conservation(self):
        result = compute_spatial_percepton(
            [0.2, 0.8],
            self.cells,
        )
        self.assertAlmostEqual(
            fsum(result.probabilities),
            1.0,
        )

    def test_physical_volume(self):
        self.assertAlmostEqual(
            self.cells[0].volume_mm3,
            1000.0,
        )

    def test_reference_unit(self):
        result = compute_spatial_percepton(
            [0.5, 0.5],
            self.cells,
            percepton_reference_mm3=10.0,
        )
        self.assertAlmostEqual(
            result.percepton_count,
            200.0,
        )

    # --------------------------------------------------------
    # Tests géométriques
    # --------------------------------------------------------

    def test_overlap_rejected(self):
        overlapping = [
            SpatialCell(
                "A",
                (0.0, 0.0, 0.0),
                (10.0, 10.0, 10.0),
            ),
            SpatialCell(
                "B",
                (5.0, 0.0, 0.0),
                (10.0, 10.0, 10.0),
            ),
        ]
        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [0.5, 0.5],
                overlapping,
            )

    def test_shared_boundary_allowed(self):
        self.assertFalse(
            cells_overlap(
                self.cells[0],
                self.cells[1],
            )
        )

    def test_duplicate_names_rejected(self):
        invalid = [
            SpatialCell(
                "A",
                (0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
            ),
            SpatialCell(
                "A",
                (2.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
            ),
        ]
        with self.assertRaises(ValueError):
            validate_spatial_cells(invalid)

    def test_invalid_cell_dimension_rejected(self):
        invalid_cells = [
            SpatialCell(
                "A",
                (0.0, 0.0, 0.0),
                (10.0, 0.0, 10.0),
            ),
        ]
        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [1.0],
                invalid_cells,
            )

    def test_invalid_non_finite_coordinate_rejected(self):
        invalid = SpatialCell(
            "A",
            (float("inf"), 0.0, 0.0),
            (1.0, 1.0, 1.0),
        )
        with self.assertRaises(ValueError):
            invalid.validate()

    def test_invalid_tolerance_rejected(self):
        with self.assertRaises(ValueError):
            cells_overlap(
                self.cells[0],
                self.cells[1],
                tolerance=-1.0,
            )

    def test_configurable_tolerance(self):
        a = SpatialCell(
            "A",
            (0.0, 0.0, 0.0),
            (10.0, 10.0, 10.0),
        )
        b = SpatialCell(
            "B",
            (9.9995, 0.0, 0.0),
            (10.0, 10.0, 10.0),
        )

        self.assertTrue(
            cells_overlap(a, b, tolerance=1e-5)
        )
        self.assertFalse(
            cells_overlap(a, b, tolerance=1e-3)
        )

    def test_tolerance_zero_detects_positive_overlap(self):
        a = SpatialCell(
            "A",
            (0.0, 0.0, 0.0),
            (10.0, 10.0, 10.0),
        )
        b = SpatialCell(
            "B",
            (9.999999, 0.0, 0.0),
            (10.0, 10.0, 10.0),
        )
        self.assertTrue(
            cells_overlap(a, b, tolerance=0.0)
        )

    def test_invalid_cell_type_rejected(self):
        with self.assertRaises(TypeError):
            validate_spatial_cells([object()])

    # --------------------------------------------------------
    # Tests informationnels
    # --------------------------------------------------------

    def test_invalid_negative_information(self):
        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [-0.1, 1.1],
                self.cells,
            )

    def test_zero_information_rejected(self):
        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [0.0, 0.0],
                self.cells,
            )

    def test_mismatched_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [1.0],
                self.cells,
            )

    def test_zero_contribution_has_zero_density(self):
        result = compute_spatial_percepton(
            [1.0, 0.0],
            self.cells,
        )
        self.assertEqual(
            result.densities_per_mm3[1],
            0.0,
        )

    def test_probability_scaling_invariance(self):
        result_a = compute_spatial_percepton(
            [0.2, 0.8],
            self.cells,
        )
        result_b = compute_spatial_percepton(
            [2.0, 8.0],
            self.cells,
        )
        self.assertAlmostEqual(
            result_a.effective_volume_mm3,
            result_b.effective_volume_mm3,
        )

    def test_large_contributions_normalization(self):
        result = compute_spatial_percepton(
            [1e300, 1e300],
            self.cells,
        )
        self.assertAlmostEqual(
            result.probabilities[0],
            0.5,
        )
        self.assertAlmostEqual(
            result.probabilities[1],
            0.5,
        )

    def test_information_total_overflow_rejected(self):
        with self.assertRaises(ArithmeticError):
            compute_spatial_percepton(
                [1e308, 1e308],
                self.cells,
            )

    # --------------------------------------------------------
    # Tests de volume et d'invariants
    # --------------------------------------------------------

    def test_effective_volume_upper_bound(self):
        result = compute_spatial_percepton(
            [0.15, 0.85],
            self.cells,
        )
        self.assertLessEqual(
            result.effective_volume_mm3,
            result.total_spatial_volume_mm3,
        )

    def test_effective_volume_positive(self):
        result = compute_spatial_percepton(
            [0.3, 0.7],
            self.cells,
        )
        self.assertGreater(
            result.effective_volume_mm3,
            0.0,
        )

    def test_uniform_density_with_unequal_cells(self):
        cells = [
            SpatialCell(
                "A",
                (0.0, 0.0, 0.0),
                (10.0, 10.0, 10.0),
            ),
            SpatialCell(
                "B",
                (10.0, 0.0, 0.0),
                (20.0, 10.0, 10.0),
            ),
        ]

        result = compute_spatial_percepton(
            [1.0, 2.0],
            cells,
        )

        self.assertAlmostEqual(
            result.effective_volume_mm3,
            3000.0,
        )
        self.assertAlmostEqual(
            result.information_density_uniformity,
            1.0,
        )

    def test_uniform_probability_unequal_volumes(self):
        cells = [
            SpatialCell(
                "A",
                (0.0, 0.0, 0.0),
                (10.0, 10.0, 10.0),
            ),
            SpatialCell(
                "B",
                (10.0, 0.0, 0.0),
                (20.0, 10.0, 10.0),
            ),
        ]

        result = compute_spatial_percepton(
            [1.0, 1.0],
            cells,
        )

        self.assertLess(
            result.effective_volume_mm3,
            result.total_spatial_volume_mm3,
        )

    # --------------------------------------------------------
    # Tests d'invariance géométrique
    # --------------------------------------------------------

    def test_spatial_scale_invariance(self):
        original = compute_spatial_percepton(
            [0.3, 0.7],
            self.cells,
        )

        scale = 2.0

        scaled_cells = [
            SpatialCell(
                cell.name,
                tuple(
                    coordinate * scale
                    for coordinate in cell.origin_mm
                ),
                tuple(
                    dimension * scale
                    for dimension in cell.size_mm
                ),
            )
            for cell in self.cells
        ]

        scaled = compute_spatial_percepton(
            [0.3, 0.7],
            scaled_cells,
            geometry_tolerance_mm=GEOMETRY_TOL,
        )

        self.assertAlmostEqual(
            scaled.effective_volume_mm3,
            original.effective_volume_mm3 * scale**3,
        )
        self.assertAlmostEqual(
            scaled.spatial_efficiency,
            original.spatial_efficiency,
        )

    def test_translation_invariance(self):
        original = compute_spatial_percepton(
            [0.3, 0.7],
            self.cells,
        )

        translated_cells = [
            SpatialCell(
                cell.name,
                tuple(
                    coordinate + 100.0
                    for coordinate in cell.origin_mm
                ),
                cell.size_mm,
            )
            for cell in self.cells
        ]

        translated = compute_spatial_percepton(
            [0.3, 0.7],
            translated_cells,
        )

        self.assertAlmostEqual(
            original.effective_volume_mm3,
            translated.effective_volume_mm3,
        )

    # --------------------------------------------------------
    # Tests différentiels
    # --------------------------------------------------------

    def test_concentration_reduces_effective_volume(self):
        uniform = compute_spatial_percepton(
            [0.5, 0.5],
            self.cells,
        )
        concentrated = compute_spatial_percepton(
            [0.9, 0.1],
            self.cells,
        )
        self.assertLess(
            concentrated.effective_volume_mm3,
            uniform.effective_volume_mm3,
        )

    def test_volume_symmetry_for_equal_cells(self):
        result_a = compute_spatial_percepton(
            [0.8, 0.2],
            self.cells,
        )
        result_b = compute_spatial_percepton(
            [0.2, 0.8],
            self.cells,
        )
        self.assertAlmostEqual(
            result_a.effective_volume_mm3,
            result_b.effective_volume_mm3,
        )

    def test_density_uniformity_is_one(self):
        result = compute_spatial_percepton(
            [0.5, 0.5],
            self.cells,
        )
        self.assertAlmostEqual(
            result.information_density_uniformity,
            1.0,
        )

    def test_density_uniformity_decreases(self):
        result = compute_spatial_percepton(
            [0.9, 0.1],
            self.cells,
        )
        self.assertLess(
            result.information_density_uniformity,
            1.0,
        )

    # --------------------------------------------------------
    # Tests du mapping Shapley -> cellule
    # --------------------------------------------------------

    def test_default_mapping_is_positionally_declared(self):
        result = compute_spatial_percepton(
            [0.5, 0.5],
            self.cells,
        )
        self.assertEqual(
            result.shapley_player_to_cell,
            ("A", "B"),
        )
        self.assertFalse(result.mapping_is_explicit)

    def test_explicit_mapping_is_recorded(self):
        result = compute_spatial_percepton(
            [0.5, 0.5],
            self.cells,
            mapping=("B", "A"),
        )
        self.assertEqual(
            result.shapley_player_to_cell,
            ("B", "A"),
        )
        self.assertTrue(result.mapping_is_explicit)

    def test_explicit_mapping_reorders_probabilities(self):
        result = compute_spatial_percepton(
            [0.8, 0.2],
            self.cells,
            mapping=("B", "A"),
        )

        # Les probabilités du résultat suivent l'ordre des cellules
        # fourni à compute_spatial_percepton : A puis B.
        self.assertAlmostEqual(result.probabilities[0], 0.2)
        self.assertAlmostEqual(result.probabilities[1], 0.8)

    def test_invalid_mapping_rejected(self):
        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [0.5, 0.5],
                self.cells,
                mapping=("A", "C"),
            )

    def test_duplicate_mapping_rejected(self):
        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [0.5, 0.5],
                self.cells,
                mapping=("A", "A"),
            )

    # --------------------------------------------------------
    # Tests de raccordement Shapley
    # --------------------------------------------------------

    def test_allocator_connection(self):
        class MockAllocator:
            def compute_shapley_values(self):
                return [0.5, 0.5]

        result = estimate_from_allocator(
            MockAllocator(),
            self.cells,
        )
        self.assertAlmostEqual(
            result.effective_volume_mm3,
            2000.0,
        )

    def test_allocator_connection_explicit_mapping(self):
        class MockAllocator:
            def compute_shapley_values(self):
                return [0.8, 0.2]

        result = estimate_from_allocator(
            MockAllocator(),
            self.cells,
            mapping=("B", "A"),
        )

        self.assertAlmostEqual(result.probabilities[0], 0.2)
        self.assertAlmostEqual(result.probabilities[1], 0.8)
        self.assertTrue(result.mapping_is_explicit)

    def test_invalid_allocator_rejected(self):
        class InvalidAllocator:
            pass

        with self.assertRaises(TypeError):
            estimate_from_allocator(
                InvalidAllocator(),
                self.cells,
            )

    def test_allocator_invalid_method_rejected(self):
        class InvalidAllocator:
            compute_shapley_values = 42

        with self.assertRaises(TypeError):
            estimate_from_allocator(
                InvalidAllocator(),
                self.cells,
            )

    # --------------------------------------------------------
    # Tests du volume de référence
    # --------------------------------------------------------

    def test_invalid_reference_rejected(self):
        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [0.5, 0.5],
                self.cells,
                percepton_reference_mm3=0.0,
            )

    def test_percepton_count_consistency(self):
        result = compute_spatial_percepton(
            [0.4, 0.6],
            self.cells,
            percepton_reference_mm3=5.0,
        )
        self.assertAlmostEqual(
            result.percepton_count * 5.0,
            result.effective_volume_mm3,
        )


# ============================================================
# 10. EXÉCUTION AUTONOME
# ============================================================

def run_tests() -> None:
    """Exécute la suite complète des tests unitaires."""

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestSpatialPercepton
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)


def main() -> None:
    """Point d'entrée autonome du module."""

    run_demo()

    print("\nTESTS UNITAIRES")
    run_tests()


if __name__ == "__main__":
    main()
