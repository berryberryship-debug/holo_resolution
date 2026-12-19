
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
biofield_spatial_percepton.py
=============================

BIOFIELD MODEL
Raccordement entre information de Shapley et géométrie spatiale physique.

Objectifs :
1. Associer une contribution informationnelle phi_k à chaque cellule.
2. Définir chaque cellule par sa position et ses dimensions en mm.
3. Calculer son volume physique en mm³.
4. Vérifier que les cellules ne se chevauchent pas.
5. Calculer le volume perceptif effectif V_P.
6. Exprimer V_P en perceptons selon une unité de référence choisie.

Convention géométrique :
- Cellules parallélépipédiques rectangles.
- Axes cartésiens x, y, z.
- Coordonnées et dimensions en millimètres.
- Cellules non chevauchantes.
- Les frontières communes sont permises.

IMPORTANT :
La démonstration intégrée utilise des données synthétiques.
Pour une mesure empirique, les coordonnées et dimensions doivent
provenir d'un dispositif de mesure réel.

Dépendances : bibliothèque standard Python uniquement.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import fsum, isfinite, prod
from typing import Sequence
import unittest


# ============================================================
# 1. CONSTANTES
# ============================================================

GEOMETRY_TOL = 1e-9

# Définition conventionnelle initiale :
# 1 percepton = 1 mm³ de volume de référence.
#
# Cette valeur est une convention d'unité, pas un étalonnage
# biologique ou physiologique.
DEFAULT_PERCEPTON_MM3 = 1.0


# ============================================================
# 2. STRUCTURE D'UNE CELLULE SPATIALE
# ============================================================

@dataclass(frozen=True)
class SpatialCell:
    """
    Cellule spatiale parallélépipédique.

    origin_mm :
        Coordonnées du coin inférieur de la cellule (x, y, z).

    size_mm :
        Dimensions physiques (longueur, largeur, hauteur).

    Les coordonnées sont exprimées en mm.
    """

    name: str
    origin_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("Le nom d'une cellule ne peut pas être vide.")

        if len(self.origin_mm) != 3:
            raise ValueError(
                f"{self.name}: origin_mm doit contenir trois coordonnées."
            )

        if len(self.size_mm) != 3:
            raise ValueError(
                f"{self.name}: size_mm doit contenir trois dimensions."
            )

        for axis, value in enumerate(self.origin_mm):
            if not isfinite(float(value)):
                raise ValueError(
                    f"{self.name}: coordonnée non finie sur l'axe {axis}."
                )

        for axis, value in enumerate(self.size_mm):
            value = float(value)

            if not isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"{self.name}: dimension invalide sur l'axe {axis}."
                )

    @property
    def volume_mm3(self) -> float:
        self.validate()
        return prod(float(v) for v in self.size_mm)

    @property
    def upper_mm(self) -> tuple[float, float, float]:
        self.validate()

        return tuple(
            float(origin) + float(size)
            for origin, size in zip(self.origin_mm, self.size_mm)
        )


# ============================================================
# 3. VALIDATION GÉOMÉTRIQUE
# ============================================================

def cells_overlap(
    cell_a: SpatialCell,
    cell_b: SpatialCell,
    tolerance: float = GEOMETRY_TOL,
) -> bool:
    """
    Détecte un chevauchement volumique entre deux cellules.

    Un contact sur une frontière ou une arête n'est pas
    considéré comme un chevauchement volumique.
    """

    cell_a.validate()
    cell_b.validate()

    upper_a = cell_a.upper_mm
    upper_b = cell_b.upper_mm

    for axis in range(3):
        lower_a = float(cell_a.origin_mm[axis])
        lower_b = float(cell_b.origin_mm[axis])

        overlap_length = min(
            upper_a[axis],
            upper_b[axis],
        ) - max(lower_a, lower_b)

        if overlap_length <= tolerance:
            return False

    return True


def validate_spatial_cells(
    cells: Sequence[SpatialCell],
) -> None:
    if not cells:
        raise ValueError("Aucune cellule spatiale fournie.")

    for cell in cells:
        cell.validate()

    names = [cell.name for cell in cells]

    if len(names) != len(set(names)):
        raise ValueError("Les noms des cellules doivent être uniques.")

    for cell_a, cell_b in combinations(cells, 2):
        if cells_overlap(cell_a, cell_b):
            raise ValueError(
                "Chevauchement spatial détecté entre "
                f"{cell_a.name} et {cell_b.name}."
            )


# ============================================================
# 4. RÉSULTAT DU CALCUL
# ============================================================

@dataclass(frozen=True)
class SpatialPerceptonResult:
    information_bits: float
    probabilities: tuple[float, ...]
    densities_per_mm3: tuple[float, ...]
    cell_volumes_mm3: tuple[float, ...]
    total_spatial_volume_mm3: float
    effective_volume_mm3: float
    percepton_reference_mm3: float
    percepton_count: float
    spatial_efficiency: float


# ============================================================
# 5. CALCUL DU VOLUME PERCEPTIF
# ============================================================

def compute_spatial_percepton(
    phi: Sequence[float],
    cells: Sequence[SpatialCell],
    percepton_reference_mm3: float = DEFAULT_PERCEPTON_MM3,
) -> SpatialPerceptonResult:
    """
    Calcule le volume perceptif effectif à partir de :

        phi_k : contribution informationnelle de Shapley en bits.
        cells : cellules spatiales physiques.
        percepton_reference_mm3 : volume de référence d'un percepton.

    Formules :

        p_k = phi_k / somme(phi)

        rho_k = p_k / delta_V_k

        V_P = 1 / somme(p_k² / delta_V_k)

        N_P = V_P / V_reference

    Résultat volumique exprimé en mm³.
    """

    if len(phi) != len(cells):
        raise ValueError(
            "Le nombre de contributions Shapley doit correspondre "
            "au nombre de cellules spatiales."
        )

    if not phi:
        raise ValueError("Aucune contribution informationnelle fournie.")

    reference = float(percepton_reference_mm3)

    if not isfinite(reference) or reference <= 0.0:
        raise ValueError(
            "Le volume de référence du percepton doit être "
            "strictement positif et fini."
        )

    validate_spatial_cells(cells)

    contributions = []

    for k, value in enumerate(phi):
        value = float(value)

        if not isfinite(value):
            raise ValueError(
                f"La contribution phi[{k}] n'est pas finie."
            )

        if value < 0.0:
            raise ValueError(
                f"La contribution phi[{k}] est négative."
            )

        contributions.append(value)

    total_information = fsum(contributions)

    if not isfinite(total_information) or total_information <= 0.0:
        raise ValueError(
            "L'information totale doit être strictement positive."
        )

    volumes = [
        cell.volume_mm3
        for cell in cells
    ]

    total_spatial_volume = fsum(volumes)

    probabilities = [
        value / total_information
        for value in contributions
    ]

    densities = [
        probability / volume
        for probability, volume in zip(probabilities, volumes)
    ]

    inverse_effective_volume = fsum(
        (probability * probability) / volume
        for probability, volume in zip(probabilities, volumes)
    )

    if (
        not isfinite(inverse_effective_volume)
        or inverse_effective_volume <= 0.0
    ):
        raise ArithmeticError(
            "Impossible de calculer le volume effectif."
        )

    effective_volume = 1.0 / inverse_effective_volume

    percepton_count = effective_volume / reference

    spatial_efficiency = (
        effective_volume / total_spatial_volume
    )

    if not isfinite(effective_volume):
        raise ArithmeticError("Volume effectif non fini.")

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
    )


# ============================================================
# 6. RACCORDEMENT DIRECT AVEC SHAPLEY
# ============================================================

def estimate_from_allocator(
    allocator,
    cells: Sequence[SpatialCell],
    percepton_reference_mm3: float = DEFAULT_PERCEPTON_MM3,
) -> SpatialPerceptonResult:
    """
    Utilise directement un GaussianShapleyAllocator existant.

    L'allocateur doit fournir :
        compute_shapley_values()

    Chaque joueur Shapley doit correspondre à une cellule spatiale.

    Cette fonction ne modifie pas l'estimateur original.
    """

    if not hasattr(allocator, "compute_shapley_values"):
        raise TypeError(
            "L'allocateur doit fournir compute_shapley_values()."
        )

    phi = allocator.compute_shapley_values()

    return compute_spatial_percepton(
        phi=phi,
        cells=cells,
        percepton_reference_mm3=percepton_reference_mm3,
    )


# ============================================================
# 7. AFFICHAGE DES RÉSULTATS
# ============================================================

def print_result(
    result: SpatialPerceptonResult,
    cells: Sequence[SpatialCell],
) -> None:

    print("=" * 68)
    print("BIOFIELD MODEL")
    print("VOLUME PERCEPTIF SPATIAL — PERCEPTON")
    print("=" * 68)

    print(
        f"\nInformation totale : "
        f"{result.information_bits:.9f} bits"
    )

    print("\nCELLULES SPATIALES")

    for index, cell in enumerate(cells):
        print(f"\n  Cellule : {cell.name}")
        print(f"    Origine (mm) : {cell.origin_mm}")
        print(f"    Dimensions (mm) : {cell.size_mm}")
        print(
            f"    Volume : "
            f"{result.cell_volumes_mm3[index]:.6f} mm³"
        )
        print(
            f"    Probabilité : "
            f"{result.probabilities[index]:.9f}"
        )
        print(
            f"    Densité : "
            f"{result.densities_per_mm3[index]:.9f} mm⁻³"
        )

    print("\nRÉSULTAT VOLUMIQUE")

    print(
        f"  Volume spatial total : "
        f"{result.total_spatial_volume_mm3:.6f} mm³"
    )

    print(
        f"  Volume perceptif effectif : "
        f"{result.effective_volume_mm3:.9f} mm³"
    )

    print(
        f"  Référence : "
        f"1 percepton = "
        f"{result.percepton_reference_mm3:.6f} mm³"
    )

    print(
        f"  Nombre de perceptons : "
        f"{result.percepton_count:.9f}"
    )

    print(
        f"  Efficacité spatiale : "
        f"{result.spatial_efficiency:.9f}"
    )

    print("\n" + "=" * 68)


# ============================================================
# 8. DÉMONSTRATION SYNTHÉTIQUE
# ============================================================

def run_demo() -> None:
    """
    Démonstration avec deux cellules fictives.

    Ces coordonnées ne sont pas des mesures biologiques.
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

    # Contributions synthétiques en bits.
    phi = [0.5, 0.5]

    result = compute_spatial_percepton(
        phi=phi,
        cells=cells,
        percepton_reference_mm3=1.0,
    )

    print("\nDÉMONSTRATION SYNTHÉTIQUE — PAS UNE MESURE RÉELLE")
    print_result(result, cells)


# ============================================================
# 9. TESTS UNITAIRES
# ============================================================

class TestSpatialPercepton(unittest.TestCase):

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
            sum(result.probabilities),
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


# ============================================================
# 10. EXÉCUTION
# ============================================================

def run_tests() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestSpatialPercepton
    )

    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    run_demo()
    print("\nTESTS UNITAIRES")
    run_tests()
