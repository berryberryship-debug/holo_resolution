
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — AUDIT DIFFÉRENTIEL DU KICKBACK MÉMORIEL

Auteur : Xioranne Lessard — Axiomes Base Labs

Objet
-----
Vérifier numériquement les sensibilités différentielles du kickback
mémoriel et leur propagation vers le volume effectif de participation.

Le module est autonome et utilise uniquement la bibliothèque standard.

Modèle
------
Pour les trajectoires actives a :

    x_a = q_a * exp(-d_a / lambda)
    P_app = 1 - prod_a(1 - x_a)

    S = g * C_L * P_app
    q_K = q_L * (1 - exp(-S))

Volume effectif
---------------
    m_k = b_k + q_K * r_k
    w_k = m_k / sum(m_j)
    V_eff = voxel_size**3 / sum(w_k**2)

Les distributions r_k sont supposées normalisées et fixes pendant
la différentiation. Le support spatial est donc considéré fixe.

Portée
------
Cet audit vérifie la cohérence mathématique et numérique du modèle.
Il ne constitue pas une validation physiologique du kickback mémoriel.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from typing import Sequence


EPSILON = 1e-8


def _require_probability(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} doit appartenir à [0, 1].")


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} doit être strictement positif et fini.")


def _normalize(
    values: Sequence[float],
    name: str,
) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} ne peut pas être vide.")

    if any(not math.isfinite(v) or v < 0.0 for v in values):
        raise ValueError(
            f"{name} doit contenir des valeurs positives ou nulles."
        )

    total = sum(values)

    if total <= 0.0:
        raise ValueError(f"La somme de {name} doit être positive.")

    return tuple(v / total for v in values)


@dataclass(frozen=True)
class KickbackParameters:
    """Paramètres du couplage latent-actif."""

    q_latent: float
    latent_charge: float
    gain: float
    active_probabilities: tuple[float, ...]
    distances: tuple[float, ...]
    coupling_scale: float

    def validate(self) -> None:
        _require_probability(self.q_latent, "q_latent")
        _require_probability(self.latent_charge, "latent_charge")

        if not math.isfinite(self.gain) or self.gain < 0.0:
            raise ValueError("gain doit être positif ou nul.")

        if not self.active_probabilities:
            raise ValueError("Au moins une trajectoire active est requise.")

        if len(self.active_probabilities) != len(self.distances):
            raise ValueError(
                "Les probabilités et distances doivent avoir la même taille."
            )

        for probability in self.active_probabilities:
            _require_probability(probability, "active_probability")

        for distance in self.distances:
            if not math.isfinite(distance) or distance < 0.0:
                raise ValueError(
                    "Les distances doivent être positives ou nulles."
                )

        _require_positive(self.coupling_scale, "coupling_scale")


@dataclass(frozen=True)
class KickbackDifferential:
    """Résultats du calcul différentiel."""

    approach_probability: float
    response_strength: float
    kickback_probability: float
    d_qk_d_q_latent: float
    d_qk_d_latent_charge: float
    d_qk_d_gain: float
    d_qk_d_approach: float
    d_qk_d_distances: tuple[float, ...]
    d_qk_d_coupling_scale: float


def calculate_approach_probability(
    active_probabilities: Sequence[float],
    distances: Sequence[float],
    coupling_scale: float,
) -> float:
    """Calcule la probabilité d'approche combinée."""

    _require_positive(coupling_scale, "coupling_scale")

    if not active_probabilities or len(active_probabilities) != len(distances):
        raise ValueError("Entrées actives incompatibles.")

    survival = 1.0

    for q_a, distance in zip(active_probabilities, distances):
        _require_probability(q_a, "active_probability")

        if not math.isfinite(distance) or distance < 0.0:
            raise ValueError("Distance invalide.")

        contribution = q_a * math.exp(-distance / coupling_scale)
        survival *= 1.0 - contribution

    return 1.0 - survival


def calculate_kickback_differential(
    parameters: KickbackParameters,
) -> KickbackDifferential:
    """Calcule qK et ses dérivées analytiques."""

    parameters.validate()

    q_latent = parameters.q_latent
    charge = parameters.latent_charge
    gain = parameters.gain
    scale = parameters.coupling_scale

    probabilities = parameters.active_probabilities
    distances = parameters.distances

    approach = calculate_approach_probability(
        probabilities,
        distances,
        scale,
    )

    response = gain * charge * approach
    exponential = math.exp(-response)

    q_k = q_latent * (1.0 - exponential)

    # Dérivées directes.
    d_qk_d_q_latent = 1.0 - exponential

    d_qk_d_charge = (
        gain * q_latent * approach * exponential
    )

    d_qk_d_gain = (
        charge * q_latent * approach * exponential
    )

    d_qk_d_approach = (
        gain * charge * q_latent * exponential
    )

    # Dérivées par rapport à chaque distance active.
    distance_derivatives = []

    for index, (q_a, distance) in enumerate(
        zip(probabilities, distances)
    ):
        survival_other = 1.0

        for other_index, (q_b, distance_b) in enumerate(
            zip(probabilities, distances)
        ):
            if other_index == index:
                continue

            x_b = q_b * math.exp(-distance_b / scale)
            survival_other *= 1.0 - x_b

        x_a = q_a * math.exp(-distance / scale)

        d_approach_d_distance = (
            -x_a / scale
        ) * survival_other

        d_qk_d_distance = (
            d_qk_d_approach * d_approach_d_distance
        )

        distance_derivatives.append(d_qk_d_distance)

    # Dérivée de P_app par rapport à lambda.
    d_approach_d_scale = 0.0

    for index, (q_a, distance) in enumerate(
        zip(probabilities, distances)
    ):
        survival_other = 1.0

        for other_index, (q_b, distance_b) in enumerate(
            zip(probabilities, distances)
        ):
            if other_index == index:
                continue

            x_b = q_b * math.exp(-distance_b / scale)
            survival_other *= 1.0 - x_b

        x_a = q_a * math.exp(-distance / scale)

        d_approach_d_scale += (
            distance / (scale ** 2)
        ) * x_a * survival_other

    d_qk_d_scale = (
        d_qk_d_approach * d_approach_d_scale
    )

    return KickbackDifferential(
        approach_probability=approach,
        response_strength=response,
        kickback_probability=q_k,
        d_qk_d_q_latent=d_qk_d_q_latent,
        d_qk_d_latent_charge=d_qk_d_charge,
        d_qk_d_gain=d_qk_d_gain,
        d_qk_d_approach=d_qk_d_approach,
        d_qk_d_distances=tuple(distance_derivatives),
        d_qk_d_coupling_scale=d_qk_d_scale,
    )


def effective_volume(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """
    Volume effectif après ajout de la contribution du kickback.

    Les masses de base et la distribution du kickback sont
    considérées indépendantes de qK.
    """

    _require_positive(voxel_size, "voxel_size")
    _require_probability(kickback_probability, "kickback_probability")

    if len(base_masses) != len(kickback_distribution):
        raise ValueError(
            "Les vecteurs spatiaux doivent avoir la même taille."
        )

    if not base_masses:
        raise ValueError("Le support spatial ne peut pas être vide.")

    if any(not math.isfinite(m) or m < 0.0 for m in base_masses):
        raise ValueError(
            "Les masses de base doivent être positives ou nulles."
        )

    distribution = _normalize(
        kickback_distribution,
        "kickback_distribution",
    )

    masses = [
        base + kickback_probability * contribution
        for base, contribution in zip(base_masses, distribution)
    ]

    total_mass = sum(masses)

    if total_mass <= 0.0:
        raise ValueError("La masse totale doit être positive.")

    weights = [mass / total_mass for mass in masses]
    concentration = sum(weight ** 2 for weight in weights)

    if concentration <= 0.0:
        raise ValueError("Concentration invalide.")

    return voxel_size ** 3 / concentration


def volume_derivative_qk(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """Dérivée analytique de V_eff par rapport à qK."""

    _require_positive(voxel_size, "voxel_size")
    _require_probability(kickback_probability, "kickback_probability")

    if len(base_masses) != len(kickback_distribution):
        raise ValueError("Vecteurs spatiaux incompatibles.")

    if not base_masses:
        raise ValueError("Le support spatial ne peut pas être vide.")

    if any(not math.isfinite(m) or m < 0.0 for m in base_masses):
        raise ValueError("Masses de base invalides.")

    distribution = _normalize(
        kickback_distribution,
        "kickback_distribution",
    )

    masses = [
        base + kickback_probability * contribution
        for base, contribution in zip(base_masses, distribution)
    ]

    total_mass = sum(masses)

    if total_mass <= 0.0:
        raise ValueError("Masse totale nulle.")

    weights = [mass / total_mass for mass in masses]
    concentration = sum(weight ** 2 for weight in weights)

    volume = voxel_size ** 3 / concentration

    overlap = sum(
        weight * contribution
        for weight, contribution in zip(weights, distribution)
    )

    return (
        2.0 * volume ** 2
        / (voxel_size ** 3 * total_mass)
        * (concentration - overlap)
    )


def volume_derivative_distance(
    parameters: KickbackParameters,
    distance_index: int,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """
    Chaîne différentielle :

        dV_eff/dd_a = dV_eff/dqK * dqK/dd_a
    """

    differential = calculate_kickback_differential(parameters)

    if not 0 <= distance_index < len(parameters.distances):
        raise IndexError("Indice de distance invalide.")

    d_volume_d_qk = volume_derivative_qk(
        base_masses,
        differential.kickback_probability,
        kickback_distribution,
        voxel_size,
    )

    d_qk_d_distance = differential.d_qk_d_distances[distance_index]

    return d_volume_d_qk * d_qk_d_distance


def central_difference(
    function,
    value: float,
    step: float = 1e-6,
) -> float:
    """Approximation numérique d'une dérivée par différence centrale."""

    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step doit être positif et fini.")

    return (
        function(value + step) - function(value - step)
    ) / (2.0 * step)


def replace_parameter(
    parameters: KickbackParameters,
    **changes,
) -> KickbackParameters:
    """Construit un nouvel ensemble de paramètres sans mutation."""

    values = {
        "q_latent": parameters.q_latent,
        "latent_charge": parameters.latent_charge,
        "gain": parameters.gain,
        "active_probabilities": parameters.active_probabilities,
        "distances": parameters.distances,
        "coupling_scale": parameters.coupling_scale,
    }

    values.update(changes)

    return KickbackParameters(**values)


def audit_reference_case() -> dict[str, float]:
    """Cas de référence reproductible pour l'audit."""

    parameters = KickbackParameters(
        q_latent=0.72,
        latent_charge=0.68,
        gain=1.15,
        active_probabilities=(0.82, 0.64, 0.47),
        distances=(0.35, 0.80, 1.10),
        coupling_scale=0.75,
    )

    differential = calculate_kickback_differential(parameters)

    base_masses = (0.30, 0.22, 0.18, 0.12, 0.08)
    kickback_distribution = (0.05, 0.10, 0.20, 0.30, 0.35)
    voxel_size = 0.25

    volume = effective_volume(
        base_masses,
        differential.kickback_probability,
        kickback_distribution,
        voxel_size,
    )

    volume_gradient = volume_derivative_distance(
        parameters,
        0,
        base_masses,
        kickback_distribution,
        voxel_size,
    )

    return {
        "approach_probability": differential.approach_probability,
        "response_strength": differential.response_strength,
        "kickback_probability": differential.kickback_probability,
        "effective_volume": volume,
        "dqk_ddistance_0": differential.d_qk_d_distances[0],
        "dqk_dscale": differential.d_qk_d_coupling_scale,
        "dvolume_ddistance_0": volume_gradient,
    }


class TestKickbackDifferential(unittest.TestCase):

    def setUp(self):
        self.parameters = KickbackParameters(
            q_latent=0.72,
            latent_charge=0.68,
            gain=1.15,
            active_probabilities=(0.82, 0.64, 0.47),
            distances=(0.35, 0.80, 1.10),
            coupling_scale=0.75,
        )

    def test_approach_probability_bounds(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.approach_probability, 0.0)
        self.assertLessEqual(result.approach_probability, 1.0)

    def test_kickback_probability_bounds(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.kickback_probability, 0.0)
        self.assertLessEqual(result.kickback_probability, 1.0)

    def test_derivative_q_latent(self):
        analytic = calculate_kickback_differential(
            self.parameters
        ).d_qk_d_q_latent

        numeric = central_difference(
            lambda value: calculate_kickback_differential(
                replace_parameter(self.parameters, q_latent=value)
            ).kickback_probability,
            self.parameters.q_latent,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_derivative_latent_charge(self):
        analytic = calculate_kickback_differential(
            self.parameters
        ).d_qk_d_latent_charge

        numeric = central_difference(
            lambda value: calculate_kickback_differential(
                replace_parameter(self.parameters, latent_charge=value)
            ).kickback_probability,
            self.parameters.latent_charge,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_derivative_gain(self):
        analytic = calculate_kickback_differential(
            self.parameters
        ).d_qk_d_gain

        numeric = central_difference(
            lambda value: calculate_kickback_differential(
                replace_parameter(self.parameters, gain=value)
            ).kickback_probability,
            self.parameters.gain,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_derivatives_all_active_distances(self):
        analytic = calculate_kickback_differential(
            self.parameters
        ).d_qk_d_distances

        for index, expected in enumerate(analytic):

            def evaluate(value):
                distances = list(self.parameters.distances)
                distances[index] = value

                updated = replace_parameter(
                    self.parameters,
                    distances=tuple(distances),
                )

                return calculate_kickback_differential(
                    updated
                ).kickback_probability

            numeric = central_difference(
                evaluate,
                self.parameters.distances[index],
            )

            self.assertAlmostEqual(expected, numeric, places=7)

    def test_derivative_coupling_scale(self):
        analytic = calculate_kickback_differential(
            self.parameters
        ).d_qk_d_coupling_scale

        numeric = central_difference(
            lambda value: calculate_kickback_differential(
                replace_parameter(
                    self.parameters,
                    coupling_scale=value,
                )
            ).kickback_probability,
            self.parameters.coupling_scale,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_derivative_qk(self):
        base = (0.30, 0.22, 0.18, 0.12, 0.08)
        distribution = (0.05, 0.10, 0.20, 0.30, 0.35)
        q_k = 0.35
        voxel_size = 0.25

        analytic = volume_derivative_qk(
            base, q_k, distribution, voxel_size
        )

        numeric = central_difference(
            lambda value: effective_volume(
                base, value, distribution, voxel_size
            ),
            q_k,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_distance_chain_rule(self):
        base = (0.30, 0.22, 0.18, 0.12, 0.08)
        distribution = (0.05, 0.10, 0.20, 0.30, 0.35)
        voxel_size = 0.25

        analytic = volume_derivative_distance(
            self.parameters,
            0,
            base,
            distribution,
            voxel_size,
        )

        def evaluate(distance):
            distances = list(self.parameters.distances)
            distances[0] = distance

            updated = replace_parameter(
                self.parameters,
                distances=tuple(distances),
            )

            q_k = calculate_kickback_differential(
                updated
            ).kickback_probability

            return effective_volume(
                base, q_k, distribution, voxel_size
            )

        numeric = central_difference(
            evaluate,
            self.parameters.distances[0],
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_distance_derivative_is_nonpositive(self):
        result = calculate_kickback_differential(self.parameters)

        for derivative in result.d_qk_d_distances:
            self.assertLessEqual(derivative, 0.0)

    def test_scale_derivative_is_nonnegative(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.d_qk_d_coupling_scale, 0.0)

    def test_invalid_scale_rejected(self):
        with self.assertRaises(ValueError):
            calculate_approach_probability(
                (0.5,), (0.2,), 0.0
            )

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            KickbackParameters(
                q_latent=1.2,
                latent_charge=0.5,
                gain=1.0,
                active_probabilities=(0.5,),
                distances=(0.2,),
                coupling_scale=0.5,
            ).validate()

    def test_distribution_normalization(self):
        normalized = _normalize((2.0, 3.0, 5.0), "test")
        self.assertAlmostEqual(sum(normalized), 1.0, places=12)


def main() -> None:
    print("=" * 72)
    print("BIOFIELD — AUDIT DIFFÉRENTIEL DU KICKBACK")
    print("=" * 72)

    results = audit_reference_case()

    for name, value in results.items():
        print(f"{name:32s} : {value:.12e}")

    print("\nLancement des tests différentiels...")
    print("-" * 72)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestKickbackDifferential
    )

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 72)

    if result.wasSuccessful():
        print("AUDIT : SUCCÈS")
    else:
        print("AUDIT : ÉCHEC")

    print(f"Tests exécutés : {result.testsRun}")
    print(f"Échecs : {len(result.failures)}")
    print(f"Erreurs : {len(result.errors)}")
    print("=" * 72)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
