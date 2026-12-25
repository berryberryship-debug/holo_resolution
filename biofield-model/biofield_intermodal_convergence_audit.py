
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
Intermodal Convergence and Inverse Effectiveness Audit
======================================================

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Fichier :
    biofield_intermodal_convergence_audit.py

STATUT :
    Prototype mathématique autonome.
    Aucun module HCT/HAR importé ou modifié.
    Aucune prétention de validation empirique.

OBJECTIFS
---------
1. Mesurer la convergence spatiale V/A/K.
2. Calculer un volume effectif informationnel.
3. Distinguer convergence et gain multisensoriel.
4. Fournir une fonction d'inférence causale bayésienne
   à partir de vraisemblances explicitement fournies.
5. Mesurer la relation entre efficacité unimodale et
   gain multisensoriel relatif.
6. Vérifier les propriétés mathématiques par tests.

CONVENTIONS
-----------
Les distributions P_V, P_A et P_K sont des densités
normalisées sur un même domaine spatial discrétisé.

Pour chaque cellule i :
    integral(P_m) = sum(P_m[i] * deltaV[i]) = 1

Convergence brute :
    H[i] = (P_V[i] * P_A[i] * P_K[i]) ** (1/3)

Affinité intermodale :
    Z = sum(H[i] * deltaV[i])

Distribution convergente normalisée :
    q[i] = H[i] / Z

Volume effectif de Rényi-2 :
    V_eff = 1 / sum(q[i]**2 * deltaV[i])

Le volume effectif est exprimé dans la même unité
volumique que deltaV.

LIMITES
-------
- Les distributions sont des entrées du modèle.
- Leur normalisation ne démontre pas leur validité empirique.
- Le produit géométrique suppose une convention de
  combinaison précise ; il ne constitue pas une probabilité
  jointe sans hypothèses supplémentaires.
- Le modèle causal reçoit des vraisemblances externes.
- Le principe d'efficacité inverse est évalué comme relation
  statistique, et non imposé comme loi universelle.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean
from typing import Sequence
import unittest


# ============================================================
# CONSTANTES NUMÉRIQUES
# ============================================================

NORMALIZATION_TOLERANCE = 1e-9
NUMERICAL_EPSILON = 1e-15


# ============================================================
# EXCEPTIONS
# ============================================================

class IntermodalAuditError(ValueError):
    """Erreur de cohérence dans les entrées intermodales."""


# ============================================================
# STRUCTURES DE RÉSULTATS
# ============================================================

@dataclass(frozen=True)
class ConvergenceResult:
    affinity: float
    normalized_density: tuple[float, ...]
    effective_volume: float | None
    overlap_detected: bool


@dataclass(frozen=True)
class MultisensoryGain:
    absolute_gain: float
    relative_gain: float


@dataclass(frozen=True)
class CausalInference:
    common_cause_posterior: float
    separate_causes_posterior: float


@dataclass(frozen=True)
class InverseEffectivenessResult:
    slope: float
    correlation: float
    condition_count: int
    inverse_trend: bool


# ============================================================
# VALIDATION DES DISTRIBUTIONS
# ============================================================

def _validate_vector(
    values: Sequence[float],
    name: str,
) -> tuple[float, ...]:
    if not values:
        raise IntermodalAuditError(
            f"{name}: distribution vide."
        )

    result = tuple(float(value) for value in values)

    for index, value in enumerate(result):
        if not isfinite(value):
            raise IntermodalAuditError(
                f"{name}[{index}]: valeur non finie."
            )

        if value < 0.0:
            raise IntermodalAuditError(
                f"{name}[{index}]: valeur négative."
            )

    return result


def _validate_cell_volumes(
    cell_volumes: Sequence[float],
    expected_length: int,
) -> tuple[float, ...]:
    volumes = _validate_vector(
        cell_volumes,
        "cell_volumes",
    )

    if len(volumes) != expected_length:
        raise IntermodalAuditError(
            "Les distributions et les volumes cellulaires "
            "doivent avoir la même longueur."
        )

    for index, volume in enumerate(volumes):
        if volume <= 0.0:
            raise IntermodalAuditError(
                f"cell_volumes[{index}] doit être strictement positif."
            )

    return volumes


def validate_probability_density(
    density: Sequence[float],
    cell_volumes: Sequence[float],
    name: str,
) -> tuple[float, ...]:
    """
    Vérifie qu'une densité est normalisée sur le domaine.

    La normalisation utilise les volumes cellulaires :
        sum(density[i] * cell_volumes[i]) == 1
    """

    values = _validate_vector(density, name)
    volumes = _validate_cell_volumes(
        cell_volumes,
        len(values),
    )

    integral = sum(
        value * volume
        for value, volume in zip(values, volumes)
    )

    if not isfinite(integral):
        raise IntermodalAuditError(
            f"{name}: intégrale non finie."
        )

    if abs(integral - 1.0) > NORMALIZATION_TOLERANCE:
        raise IntermodalAuditError(
            f"{name}: densité non normalisée "
            f"(intégrale={integral:.12g})."
        )

    return values


# ============================================================
# CONVERGENCE INTERMODALE V/A/K
# ============================================================

def compute_intermodal_convergence(
    visual_density: Sequence[float],
    auditory_density: Sequence[float],
    kinesthetic_density: Sequence[float],
    cell_volumes: Sequence[float],
) -> ConvergenceResult:
    """
    Calcule l'affinité intermodale et le volume effectif.

    Les trois modalités doivent être présentes et normalisées.

    Une absence totale de recouvrement produit :
        affinity = 0
        effective_volume = None
        normalized_density = (0, ..., 0)
    """

    volumes = _validate_cell_volumes(
        cell_volumes,
        len(visual_density),
    )

    visual = validate_probability_density(
        visual_density,
        volumes,
        "visual_density",
    )

    auditory = validate_probability_density(
        auditory_density,
        volumes,
        "auditory_density",
    )

    kinesthetic = validate_probability_density(
        kinesthetic_density,
        volumes,
        "kinesthetic_density",
    )

    if not (
        len(visual) == len(auditory) == len(kinesthetic)
    ):
        raise IntermodalAuditError(
            "Les trois modalités doivent utiliser "
            "le même nombre de cellules."
        )

    geometric_density = tuple(
        (v * a * k) ** (1.0 / 3.0)
        for v, a, k in zip(
            visual,
            auditory,
            kinesthetic,
        )
    )

    affinity = sum(
        value * volume
        for value, volume in zip(
            geometric_density,
            volumes,
        )
    )

    if affinity <= NUMERICAL_EPSILON:
        return ConvergenceResult(
            affinity=0.0,
            normalized_density=tuple(
                0.0 for _ in geometric_density
            ),
            effective_volume=None,
            overlap_detected=False,
        )

    normalized = tuple(
        value / affinity
        for value in geometric_density
    )

    squared_integral = sum(
        density ** 2 * volume
        for density, volume in zip(
            normalized,
            volumes,
        )
    )

    if (
        not isfinite(squared_integral)
        or squared_integral <= 0.0
    ):
        raise IntermodalAuditError(
            "Intégrale quadratique invalide."
        )

    effective_volume = 1.0 / squared_integral

    return ConvergenceResult(
        affinity=affinity,
        normalized_density=normalized,
        effective_volume=effective_volume,
        overlap_detected=True,
    )


# ============================================================
# GAIN MULTISENSORIEL
# ============================================================

def compute_multisensory_gain(
    visual_response: float,
    auditory_response: float,
    kinesthetic_response: float,
    multisensory_response: float,
) -> MultisensoryGain:
    """
    Calcule le gain absolu et relatif.

    Référence :
        R_max = max(R_V, R_A, R_K)

    Gain absolu :
        G_abs = R_VAK - R_max

    Gain relatif :
        G_rel = (R_VAK - R_max) / R_max

    Les réponses doivent être exprimées dans une unité
    commune et être non négatives.
    """

    responses = (
        visual_response,
        auditory_response,
        kinesthetic_response,
        multisensory_response,
    )

    values = tuple(float(value) for value in responses)

    if any(not isfinite(value) for value in values):
        raise IntermodalAuditError(
            "Les réponses doivent être finies."
        )

    if any(value < 0.0 for value in values):
        raise IntermodalAuditError(
            "Les réponses ne peuvent pas être négatives."
        )

    reference = max(values[:3])

    if reference <= 0.0:
        raise IntermodalAuditError(
            "La réponse unimodale de référence doit être positive."
        )

    absolute_gain = values[3] - reference
    relative_gain = absolute_gain / reference

    return MultisensoryGain(
        absolute_gain=absolute_gain,
        relative_gain=relative_gain,
    )


# ============================================================
# INFÉRENCE CAUSALE BAYÉSIENNE
# ============================================================

def compute_causal_inference(
    prior_common_cause: float,
    likelihood_common_cause: float,
    likelihood_separate_causes: float,
) -> CausalInference:
    """
    Calcule P(C=1 | données) à partir de deux vraisemblances.

    P(C=1 | D) =
        P(D | C=1) P(C=1)
        -----------------------------------------------
        P(D | C=1)P(C=1) + P(D | C=2)P(C=2)

    Les vraisemblances doivent être fournies par le modèle
    ou le protocole expérimental.
    """

    prior = float(prior_common_cause)
    likelihood_common = float(likelihood_common_cause)
    likelihood_separate = float(likelihood_separate_causes)

    values = (
        prior,
        likelihood_common,
        likelihood_separate,
    )

    if any(not isfinite(value) for value in values):
        raise IntermodalAuditError(
            "Les paramètres causaux doivent être finis."
        )

    if not 0.0 <= prior <= 1.0:
        raise IntermodalAuditError(
            "Le prior doit appartenir à [0, 1]."
        )

    if likelihood_common < 0.0 or likelihood_separate < 0.0:
        raise IntermodalAuditError(
            "Les vraisemblances ne peuvent pas être négatives."
        )

    numerator = prior * likelihood_common

    denominator = (
        numerator
        + (1.0 - prior) * likelihood_separate
    )

    if denominator <= 0.0:
        raise IntermodalAuditError(
            "Impossible de calculer le posterior : "
            "les deux vraisemblances pondérées sont nulles."
        )

    posterior_common = numerator / denominator

    return CausalInference(
        common_cause_posterior=posterior_common,
        separate_causes_posterior=1.0 - posterior_common,
    )


# ============================================================
# AUDIT DU PRINCIPE D'EFFICACITÉ INVERSE
# ============================================================

def audit_inverse_effectiveness(
    unimodal_effectiveness: Sequence[float],
    relative_gains: Sequence[float],
) -> InverseEffectivenessResult:
    """
    Évalue la relation linéaire entre efficacité unimodale
    définie a priori et gain multisensoriel relatif.

    Une pente négative est compatible avec une tendance
    d'efficacité inverse dans les conditions observées.

    Elle ne démontre pas un mécanisme causal.
    """

    x = _validate_vector(
        unimodal_effectiveness,
        "unimodal_effectiveness",
    )

    y = tuple(float(value) for value in relative_gains)

    if len(x) != len(y) or len(x) < 3:
        raise IntermodalAuditError(
            "Au moins trois conditions appariées sont requises."
        )

    if any(not isfinite(value) for value in y):
        raise IntermodalAuditError(
            "Les gains relatifs doivent être finis."
        )

    mean_x = mean(x)
    mean_y = mean(y)

    centered_x = tuple(value - mean_x for value in x)
    centered_y = tuple(value - mean_y for value in y)

    sum_x2 = sum(value ** 2 for value in centered_x)
    sum_y2 = sum(value ** 2 for value in centered_y)

    if sum_x2 <= NUMERICAL_EPSILON:
        raise IntermodalAuditError(
            "L'efficacité unimodale ne varie pas."
        )

    if sum_y2 <= NUMERICAL_EPSILON:
        raise IntermodalAuditError(
            "Les gains relatifs ne varient pas."
        )

    covariance = sum(
        dx * dy
        for dx, dy in zip(centered_x, centered_y)
    )

    slope = covariance / sum_x2

    correlation = covariance / sqrt(
        sum_x2 * sum_y2
    )

    return InverseEffectivenessResult(
        slope=slope,
        correlation=correlation,
        condition_count=len(x),
        inverse_trend=slope < 0.0,
    )


# ============================================================
# TESTS UNITAIRES
# ============================================================

class TestIntermodalConvergence(unittest.TestCase):

    def test_01_identical_distributions(self):
        volumes = (1.0, 1.0, 1.0)
        density = (0.5, 0.3, 0.2)

        result = compute_intermodal_convergence(
            density,
            density,
            density,
            volumes,
        )

        self.assertAlmostEqual(result.affinity, 1.0)
        self.assertTrue(result.overlap_detected)
        self.assertAlmostEqual(
            result.effective_volume,
            1.0 / sum(value ** 2 for value in density),
        )

    def test_02_permutation_invariance(self):
        volumes = (1.0, 1.0, 1.0)

        visual = (0.7, 0.2, 0.1)
        auditory = (0.2, 0.7, 0.1)
        kinesthetic = (0.2, 0.1, 0.7)

        first = compute_intermodal_convergence(
            visual, auditory, kinesthetic, volumes
        )

        second = compute_intermodal_convergence(
            kinesthetic, visual, auditory, volumes
        )

        self.assertAlmostEqual(
            first.affinity,
            second.affinity,
        )

        self.assertAlmostEqual(
            first.effective_volume,
            second.effective_volume,
        )

    def test_03_disjoint_support(self):
        volumes = (1.0, 1.0, 1.0)

        result = compute_intermodal_convergence(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            volumes,
        )

        self.assertEqual(result.affinity, 0.0)
        self.assertFalse(result.overlap_detected)
        self.assertIsNone(result.effective_volume)

    def test_04_partial_overlap(self):
        volumes = (1.0, 1.0, 1.0)

        result = compute_intermodal_convergence(
            (0.8, 0.2, 0.0),
            (0.5, 0.5, 0.0),
            (0.6, 0.4, 0.0),
            volumes,
        )

        self.assertGreater(result.affinity, 0.0)
        self.assertTrue(result.overlap_detected)
        self.assertIsNotNone(result.effective_volume)

    def test_05_nonuniform_cell_volumes(self):
        volumes = (1.0, 2.0, 1.0)

        density = (0.25, 0.25, 0.25)

        result = compute_intermodal_convergence(
            density,
            density,
            density,
            volumes,
        )

        self.assertAlmostEqual(
            sum(
                value * volume
                for value, volume in zip(
                    result.normalized_density,
                    volumes,
                )
            ),
            1.0,
        )

    def test_06_subdivision_invariance(self):
        original_volumes = (1000.0,)
        original_density = (0.001,)

        original = compute_intermodal_convergence(
            original_density,
            original_density,
            original_density,
            original_volumes,
        )

        subdivided_volumes = (500.0, 500.0)
        subdivided_density = (0.001, 0.001)

        subdivided = compute_intermodal_convergence(
            subdivided_density,
            subdivided_density,
            subdivided_density,
            subdivided_volumes,
        )

        self.assertAlmostEqual(
            original.affinity,
            subdivided.affinity,
        )

        self.assertAlmostEqual(
            original.effective_volume,
            subdivided.effective_volume,
        )

    def test_07_invalid_normalization(self):
        with self.assertRaises(IntermodalAuditError):
            compute_intermodal_convergence(
                (0.5, 0.5),
                (0.2, 0.2),
                (0.5, 0.5),
                (1.0, 1.0),
            )

    def test_08_negative_density_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            compute_intermodal_convergence(
                (-0.1, 1.1),
                (0.5, 0.5),
                (0.5, 0.5),
                (1.0, 1.0),
            )

    def test_09_zero_cell_volume_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            compute_intermodal_convergence(
                (0.5, 0.5),
                (0.5, 0.5),
                (0.5, 0.5),
                (0.0, 2.0),
            )

    def test_10_effective_volume_positive(self):
        volumes = (1.0, 1.0)

        result = compute_intermodal_convergence(
            (0.5, 0.5),
            (0.5, 0.5),
            (0.5, 0.5),
            volumes,
        )

        self.assertGreater(result.effective_volume, 0.0)


class TestMultisensoryGain(unittest.TestCase):

    def test_11_positive_gain(self):
        result = compute_multisensory_gain(
            4.0, 5.0, 3.0, 8.0
        )

        self.assertAlmostEqual(result.absolute_gain, 3.0)
        self.assertAlmostEqual(result.relative_gain, 0.6)

    def test_12_negative_gain(self):
        result = compute_multisensory_gain(
            4.0, 5.0, 3.0, 4.0
        )

        self.assertAlmostEqual(result.absolute_gain, -1.0)
        self.assertAlmostEqual(result.relative_gain, -0.2)

    def test_13_zero_reference_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            compute_multisensory_gain(
                0.0, 0.0, 0.0, 1.0
            )


class TestCausalInference(unittest.TestCase):

    def test_14_equal_likelihoods_preserve_prior(self):
        result = compute_causal_inference(
            0.7, 0.8, 0.8
        )

        self.assertAlmostEqual(
            result.common_cause_posterior,
            0.7,
        )

    def test_15_common_cause_favored(self):
        result = compute_causal_inference(
            0.5, 0.9, 0.1
        )

        self.assertAlmostEqual(
            result.common_cause_posterior,
            0.9,
        )

    def test_16_separate_causes_favored(self):
        result = compute_causal_inference(
            0.5, 0.1, 0.9
        )

        self.assertAlmostEqual(
            result.common_cause_posterior,
            0.1,
        )

    def test_17_posterior_sums_to_one(self):
        result = compute_causal_inference(
            0.4, 0.7, 0.3
        )

        self.assertAlmostEqual(
            result.common_cause_posterior
            + result.separate_causes_posterior,
            1.0,
        )


class TestInverseEffectiveness(unittest.TestCase):

    def test_18_negative_inverse_trend(self):
        result = audit_inverse_effectiveness(
            (1.0, 2.0, 3.0, 4.0),
            (0.8, 0.6, 0.4, 0.2),
        )

        self.assertLess(result.slope, 0.0)
        self.assertTrue(result.inverse_trend)
        self.assertAlmostEqual(result.correlation, -1.0)

    def test_19_positive_trend_not_inverse(self):
        result = audit_inverse_effectiveness(
            (1.0, 2.0, 3.0),
            (0.2, 0.4, 0.6),
        )

        self.assertGreater(result.slope, 0.0)
        self.assertFalse(result.inverse_trend)

    def test_20_constant_effectiveness_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            audit_inverse_effectiveness(
                (2.0, 2.0, 2.0),
                (0.8, 0.5, 0.2),
            )

    def test_21_insufficient_conditions_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            audit_inverse_effectiveness(
                (1.0, 2.0),
                (0.8, 0.4),
            )


# ============================================================
# EXÉCUTION AUTONOME
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
