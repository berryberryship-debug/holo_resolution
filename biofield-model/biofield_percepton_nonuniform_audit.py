
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — AUDIT DU PERCEPTON NON UNIFORME

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Objet :
Auditer le volume effectif du percepton lorsque les contributions
informationnelles sont distribuées de manière uniforme ou non uniforme
dans des cellules spatiales de volumes éventuellement différents.

Définition :
    p_k = phi_k / sum(phi_i)

    V_P = 1 / sum(p_k**2 / DeltaV_k)

Convention :
    DeltaV_k en mm³
    V_P en mm³

Ce module est indépendant de l'audit géométrique riemannien.
Il ne modifie aucun module existant.
"""

from math import isclose, isfinite
import unittest


def normalize_contributions(contributions):
    """Convertit des contributions positives en probabilités normalisées."""
    values = list(contributions)

    if not values:
        raise ValueError("La liste des contributions est vide.")

    if any(not isfinite(x) or x < 0 for x in values):
        raise ValueError("Les contributions doivent être finies et positives ou nulles.")

    total = sum(values)

    if total <= 0:
        raise ValueError("La somme des contributions doit être strictement positive.")

    return [x / total for x in values]


def probabilities_from_density(densities, cell_volumes):
    """
    Convertit une densité informationnelle par cellule en probabilités.

    phi_k est ici proportionnel à rho_k * DeltaV_k.
    """
    densities = list(densities)
    volumes = list(cell_volumes)

    if len(densities) != len(volumes) or not densities:
        raise ValueError("Les listes doivent avoir la même longueur non nulle.")

    if any(not isfinite(x) or x < 0 for x in densities):
        raise ValueError("Les densités doivent être finies et positives ou nulles.")

    if any(not isfinite(v) or v <= 0 for v in volumes):
        raise ValueError("Les volumes doivent être finis et strictement positifs.")

    contributions = [
        density * volume
        for density, volume in zip(densities, volumes)
    ]

    return normalize_contributions(contributions)


def percepton_volume(probabilities, cell_volumes):
    """
    Calcule le volume effectif :

        V_P = 1 / sum(p_k² / DeltaV_k)
    """
    probabilities = list(probabilities)
    volumes = list(cell_volumes)

    if not probabilities or len(probabilities) != len(volumes):
        raise ValueError("Probabilités et volumes doivent avoir la même longueur non nulle.")

    if any(not isfinite(p) or p < 0 for p in probabilities):
        raise ValueError("Les probabilités doivent être finies et positives ou nulles.")

    if any(not isfinite(v) or v <= 0 for v in volumes):
        raise ValueError("Les volumes doivent être finis et strictement positifs.")

    total_probability = sum(probabilities)

    if not isclose(total_probability, 1.0, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Les probabilités doivent être normalisées à 1.")

    denominator = sum(
        (p ** 2) / volume
        for p, volume in zip(probabilities, volumes)
    )

    if denominator <= 0:
        raise ValueError("Le dénominateur doit être strictement positif.")

    return 1.0 / denominator


def audit_scenarios():
    """Produit les résultats des scénarios de référence."""

    equal_cells = [500.0, 500.0]
    unequal_cells = [200.0, 800.0]

    scenarios = {
        "Uniforme — cellules égales": (
            [0.5, 0.5],
            equal_cells,
        ),
        "Concentration — cellules égales": (
            [0.9, 0.1],
            equal_cells,
        ),
        "Information dans une cellule": (
            [1.0, 0.0],
            equal_cells,
        ),
        "Uniformité spatiale — volumes inégaux": (
            [0.2, 0.8],
            unequal_cells,
        ),
        "Concentration — volumes inégaux": (
            [0.8, 0.2],
            unequal_cells,
        ),
    }

    results = {}

    for name, (probabilities, volumes) in scenarios.items():
        results[name] = percepton_volume(probabilities, volumes)

    return results


class TestPerceptonNonuniformAudit(unittest.TestCase):

    def test_uniform_equal_cells_returns_total_volume(self):
        result = percepton_volume(
            [0.5, 0.5],
            [500.0, 500.0],
        )
        self.assertAlmostEqual(result, 1000.0)

    def test_nonuniform_distribution_reduces_effective_volume(self):
        uniform = percepton_volume(
            [0.5, 0.5],
            [500.0, 500.0],
        )
        concentrated = percepton_volume(
            [0.9, 0.1],
            [500.0, 500.0],
        )
        self.assertLess(concentrated, uniform)
        self.assertAlmostEqual(concentrated, 609.7560975609756)

    def test_single_occupied_cell(self):
        result = percepton_volume(
            [1.0, 0.0],
            [500.0, 500.0],
        )
        self.assertAlmostEqual(result, 500.0)

    def test_unequal_cells_uniform_spatial_density(self):
        probabilities = probabilities_from_density(
            [1.0, 1.0],
            [200.0, 800.0],
        )
        self.assertAlmostEqual(probabilities[0], 0.2)
        self.assertAlmostEqual(probabilities[1], 0.8)

        result = percepton_volume(
            probabilities,
            [200.0, 800.0],
        )
        self.assertAlmostEqual(result, 1000.0)

    def test_unequal_cells_nonuniform_density(self):
        result = percepton_volume(
            [0.8, 0.2],
            [200.0, 800.0],
        )
        self.assertAlmostEqual(result, 307.6923076923077)

    def test_volume_scales_with_cell_geometry(self):
        base = percepton_volume(
            [0.5, 0.5],
            [500.0, 500.0],
        )
        doubled = percepton_volume(
            [0.5, 0.5],
            [1000.0, 1000.0],
        )
        self.assertAlmostEqual(doubled, 2.0 * base)

    def test_contribution_normalization(self):
        probabilities = normalize_contributions([2.0, 3.0, 5.0])
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertEqual(probabilities, [0.2, 0.3, 0.5])

    def test_invalid_probability_sum_is_rejected(self):
        with self.assertRaises(ValueError):
            percepton_volume(
                [0.4, 0.4],
                [500.0, 500.0],
            )


def main():
    print("=" * 72)
    print("BIOFIELD MODEL — AUDIT DU PERCEPTON NON UNIFORME")
    print("=" * 72)

    print("\nDÉFINITION")
    print("V_P = 1 / somme(p_k² / DeltaV_k)")
    print("Unité : mm³")

    print("\nSCÉNARIOS")
    for name, value in audit_scenarios().items():
        print(f"{name:<48} {value:>14.6f} mm³")

    print("\nINTERPRÉTATION")
    print("- Une distribution proportionnelle aux volumes donne le volume total.")
    print("- Une concentration informationnelle réduit le volume effectif.")
    print("- Le résultat dépend de la distribution et de la géométrie des cellules.")

    print("\nAUDIT DES TESTS")
    print("=" * 72)
    unittest.main(argv=["biofield_percepton_nonuniform_audit.py"], exit=False)


if __name__ == "__main__":
    main()
