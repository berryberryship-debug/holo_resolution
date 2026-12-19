
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL
INTEGRATION — INFORMATION, GÉOMÉTRIE ET PERCEPTON

Relie :
1. GaussianShapleyAllocator
2. SpatialCell
3. compute_spatial_percepton

Démonstration synthétique avec trois blocs de capteurs.
Unité conventionnelle :
    1 percepton = 1 mm³

Aucune donnée physiologique réelle n'est simulée comme mesure.
"""

from __future__ import annotations

import math
import unittest

from biofield_percepton_estimator import GaussianShapleyAllocator
from biofield_spatial_percepton import (
    SpatialCell,
    estimate_from_allocator,
    print_result,
    validate_spatial_cells,
)


# ============================================================
# 1. UNITÉ DE RÉFÉRENCE
# ============================================================

PERCEPTON_REFERENCE_MM3 = 1.0


def percepton_unit_definition() -> str:
    return (
        "1 percepton (P) = "
        f"{PERCEPTON_REFERENCE_MM3:g} mm³"
    )


# ============================================================
# 2. MODÈLE SYNTHÉTIQUE DE COVARIANCE
# ============================================================

def build_demo_covariance():
    """
    Ordre des variables :
        X1 : capteur / bloc 1
        X2 : capteur / bloc 2
        X3 : capteur / bloc 3
        E  : cible

    Covariance :
        Var(X1) = Var(X2) = Var(X3) = Var(E) = 1

    Corrélations avec la cible :
        Cov(X1,E) = 0.5
        Cov(X2,E) = 0.3
        Cov(X3,E) = 0.2

    La matrice est définie positive :
        1 - (0.5² + 0.3² + 0.2²) = 0.62 > 0

    Il s'agit exclusivement d'un jeu de données synthétique.
    """

    return [
        [1.0, 0.0, 0.0, 0.5],
        [0.0, 1.0, 0.0, 0.3],
        [0.0, 0.0, 1.0, 0.2],
        [0.5, 0.3, 0.2, 1.0],
    ]


# ============================================================
# 3. BLOCS ET CELLULES SPATIALES
# ============================================================

def build_demo_sensor_blocks():
    """
    Chaque joueur Shapley correspond à un bloc de variables.
    """

    return [
        [0],
        [1],
        [2],
    ]


def build_demo_target_indices():
    return [3]


def build_demo_cells():
    """
    Trois cellules physiques fictives, non chevauchantes.

    Chaque cellule :
        10 mm × 10 mm × 10 mm = 1000 mm³

    Les positions sont contiguës sur l'axe X.
    """

    return [
        SpatialCell(
            name="region_A",
            origin_mm=(0.0, 0.0, 0.0),
            size_mm=(10.0, 10.0, 10.0),
        ),
        SpatialCell(
            name="region_B",
            origin_mm=(10.0, 0.0, 0.0),
            size_mm=(10.0, 10.0, 10.0),
        ),
        SpatialCell(
            name="region_C",
            origin_mm=(20.0, 0.0, 0.0),
            size_mm=(10.0, 10.0, 10.0),
        ),
    ]


# ============================================================
# 4. CONSTRUCTION DE L'ALLOCATEUR
# ============================================================

def build_demo_allocator():
    return GaussianShapleyAllocator(
        cov=build_demo_covariance(),
        sensor_blocks=build_demo_sensor_blocks(),
        target_indices=build_demo_target_indices(),
    )


# ============================================================
# 5. CHAÎNE INTÉGRÉE
# ============================================================

def compute_integrated_percepton(
    allocator,
    cells,
    reference_mm3: float = PERCEPTON_REFERENCE_MM3,
):
    """
    Chaîne complète :

        covariance
            ↓
        information mutuelle
            ↓
        contributions Shapley
            ↓
        association aux cellules spatiales
            ↓
        densité informationnelle
            ↓
        volume effectif en mm³
            ↓
        nombre de perceptons
    """

    if len(allocator.blocks) != len(cells):
        raise ValueError(
            "Chaque bloc Shapley doit correspondre "
            "à exactement une cellule spatiale."
        )

    validate_spatial_cells(cells)

    return estimate_from_allocator(
        allocator=allocator,
        cells=cells,
        percepton_reference_mm3=reference_mm3,
    )


# ============================================================
# 6. AFFICHAGE DE L'UNITÉ
# ============================================================

def display_integrated_result(allocator, cells, result):
    phi = allocator.compute_shapley_values()
    total_information = allocator.mutual_info(
        tuple(range(allocator.K))
    )

    print("\n" + "=" * 72)
    print("BIOFIELD MODEL — CHAÎNE INTÉGRÉE")
    print("=" * 72)

    print("\nÉTAPE 1 — ATTRIBUTION INFORMATIONNELLE")

    for index, value in enumerate(phi):
        print(
            f"  Bloc {index + 1} : "
            f"{value:.10f} bits"
        )

    print(
        f"  Information totale : "
        f"{total_information:.10f} bits"
    )

    print("\nÉTAPE 2 — GÉOMÉTRIE SPATIALE")

    for cell in cells:
        print(
            f"  {cell.name} : "
            f"origine={cell.origin_mm} mm ; "
            f"dimensions={cell.size_mm} mm ; "
            f"volume={cell.volume_mm3:.3f} mm³"
        )

    print("\nÉTAPE 3 — UNITÉ DE MESURE")

    print(f"  Définition : {percepton_unit_definition()}")

    print(
        f"  Volume perceptif effectif : "
        f"{result.effective_volume_mm3:.9f} mm³"
    )

    print(
        f"  Mesure numérique : "
        f"{result.percepton_count:.9f} P"
    )

    print(
        f"  Efficacité spatiale : "
        f"{result.spatial_efficiency:.9f}"
    )

    print("\n" + "=" * 72)
    print(
        "FIN — DÉMONSTRATION SYNTHÉTIQUE, "
        "PAS UNE MESURE PHYSIOLOGIQUE."
    )
    print("=" * 72)


# ============================================================
# 7. TESTS D'INTÉGRATION
# ============================================================

class TestPerceptonIntegration(unittest.TestCase):

    def setUp(self):
        self.allocator = build_demo_allocator()
        self.cells = build_demo_cells()

    def test_covariance_is_valid(self):
        # La construction de l'allocateur valide la covariance.
        self.assertEqual(self.allocator.K, 3)

    def test_shapley_contributions_nonnegative(self):
        phi = self.allocator.compute_shapley_values()

        self.assertEqual(len(phi), 3)
        self.assertTrue(all(value >= 0.0 for value in phi))

    def test_shapley_efficiency(self):
        phi = self.allocator.compute_shapley_values()

        total = self.allocator.mutual_info((0, 1, 2))

        self.assertAlmostEqual(
            math.fsum(phi),
            total,
            places=9,
        )

    def test_integrated_volume_is_positive(self):
        result = compute_integrated_percepton(
            self.allocator,
            self.cells,
        )

        self.assertGreater(result.effective_volume_mm3, 0.0)

    def test_effective_volume_within_spatial_bounds(self):
        result = compute_integrated_percepton(
            self.allocator,
            self.cells,
        )

        self.assertLessEqual(
            result.effective_volume_mm3,
            result.total_spatial_volume_mm3 + 1e-9,
        )

        self.assertGreaterEqual(
            result.effective_volume_mm3,
            min(result.cell_volumes_mm3) - 1e-9,
        )

    def test_percepton_conversion(self):
        result = compute_integrated_percepton(
            self.allocator,
            self.cells,
            reference_mm3=1.0,
        )

        self.assertAlmostEqual(
            result.percepton_count,
            result.effective_volume_mm3,
        )

    def test_custom_reference_unit(self):
        result = compute_integrated_percepton(
            self.allocator,
            self.cells,
            reference_mm3=10.0,
        )

        self.assertAlmostEqual(
            result.percepton_count,
            result.effective_volume_mm3 / 10.0,
        )

    def test_cell_block_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            compute_integrated_percepton(
                self.allocator,
                self.cells[:2],
            )


# ============================================================
# 8. EXÉCUTION
# ============================================================

def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestPerceptonIntegration
    )

    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)


def main():
    allocator = build_demo_allocator()
    cells = build_demo_cells()

    result = compute_integrated_percepton(
        allocator,
        cells,
    )

    display_integrated_result(
        allocator,
        cells,
        result,
    )

    print("\nRAPPORT DÉTAILLÉ")
    print_result(result, cells)

    print("\nTESTS D'INTÉGRATION")
    run_tests()


if __name__ == "__main__":
    main()
