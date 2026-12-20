
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — AUDIT DIFFÉRENTIEL DU KICKBACK MÉMORIEL
ET DE SA RÉSERVE LATENTE DE RETOUR

Auteur : Xioranne Lessard — Axiomes Base Labs

Objet
-----
Formaliser et auditer une chaîne à préparation latente préalable :

    enfouissement
        -> interaction environnementale
        -> accumulation / conservation d'une réserve latente
        -> sollicitation active
        -> relais de transition
        -> activation latente
        -> kickback de retour
        -> reconfiguration du volume effectif

Distinction des variables
-------------------------
E : réserve latente disponible, dans [0, 1].
R : état du relais de transition, dans [0, 1].
S : intensité de la sollicitation active.
A : activation effective.
q_K : réponse de kickback.

E et R sont deux variables indépendantes :
- E représente une disponibilité préparée ou conservée ;
- R représente la transmission par le relais.

Dynamique exploratoire de la réserve
------------------------------------
La réserve est représentée par :

    dE/dt = k_in * u * (1 - E) - k_out * E

où :
- u est une intensité environnementale normalisée ;
- k_in est un taux d'accumulation ;
- k_out est un taux de dissipation.

La solution analytique est utilisée pour éviter une intégration
numérique dépendante du pas de temps.

Sollicitation
-------------
Pour les trajectoires actives a :

    x_a = q_a * exp(-d_a / lambda)
    P_app = 1 - prod_a(1 - x_a)

    S = g * C_L * P_app

Activation et kickback
----------------------
    A = E * R * (1 - exp(-S))
    q_K = q_L * A

Volume effectif
---------------
    m_k = b_k + q_K * r_k
    w_k = m_k / sum(m_j)
    V_eff = voxel_size**3 / sum(w_k**2)

Dérivées
--------
Les sensibilités analytiques couvrent :
- q_latent
- latent_charge
- gain
- P_app
- chaque distance active
- coupling_scale
- relay_state
- latent_reserve
- V_eff par rapport à q_K
- V_eff par rapport aux distances
- V_eff par rapport au relais
- V_eff par rapport à la réserve latente

Portée
------
Audit mathématique et numérique exploratoire.
E est une variable d'état normalisée, pas une mesure d'énergie
physique ou quantique.
Aucune validation physiologique ou mesure directe de conscience.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from typing import Sequence


# ============================================================
# VALIDATION
# ============================================================

def _require_probability(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} doit appartenir à [0, 1].")


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"{name} doit être strictement positif et fini."
        )


def _require_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} doit être positif ou nul.")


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

    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(
            f"La somme de {name} doit être positive et finie."
        )

    return tuple(v / total for v in values)


# ============================================================
# DYNAMIQUE DE LA RÉSERVE LATENTE
# ============================================================

def evolve_latent_reserve(
    initial_reserve: float,
    environmental_drive: float,
    burial_duration: float,
    uptake_rate: float,
    dissipation_rate: float,
) -> float:
    """
    Fait évoluer la réserve latente sous interaction environnementale.

    Équation :
        dE/dt = k_in * u * (1 - E) - k_out * E

    Solution :
        E(t) = E_eq + (E0 - E_eq) * exp(-k_total * t)

    avec :
        k_in_effectif = uptake_rate * environmental_drive
        k_total = k_in_effectif + dissipation_rate

    Cette dynamique est une représentation phénoménologique
    bornée. Elle ne mesure pas une énergie physique.
    """

    _require_probability(initial_reserve, "initial_reserve")
    _require_probability(environmental_drive, "environmental_drive")

    _require_nonnegative(burial_duration, "burial_duration")
    _require_nonnegative(uptake_rate, "uptake_rate")
    _require_nonnegative(dissipation_rate, "dissipation_rate")

    effective_uptake = uptake_rate * environmental_drive
    total_rate = effective_uptake + dissipation_rate

    if total_rate == 0.0 or burial_duration == 0.0:
        return initial_reserve

    equilibrium = effective_uptake / total_rate

    decay = math.exp(-total_rate * burial_duration)

    reserve = (
        equilibrium
        + (initial_reserve - equilibrium) * decay
    )

    # Protection contre les écarts numériques d'arrondi.
    return min(1.0, max(0.0, reserve))


# ============================================================
# PARAMÈTRES
# ============================================================

@dataclass(frozen=True)
class KickbackParameters:
    """Paramètres de sollicitation, réserve, relais et réponse."""

    q_latent: float
    latent_charge: float
    gain: float
    active_probabilities: tuple[float, ...]
    distances: tuple[float, ...]
    coupling_scale: float

    # Transmission du relais.
    relay_state: float = 1.0

    # Disponibilité latente préparée ou conservée.
    latent_reserve: float = 1.0

    def validate(self) -> None:
        _require_probability(self.q_latent, "q_latent")
        _require_probability(self.latent_charge, "latent_charge")
        _require_probability(self.relay_state, "relay_state")
        _require_probability(self.latent_reserve, "latent_reserve")

        _require_nonnegative(self.gain, "gain")

        if not self.active_probabilities:
            raise ValueError(
                "Au moins une trajectoire active est requise."
            )

        if len(self.active_probabilities) != len(self.distances):
            raise ValueError(
                "Probabilités et distances doivent avoir la même taille."
            )

        for probability in self.active_probabilities:
            _require_probability(probability, "active_probability")

        for distance in self.distances:
            _require_nonnegative(distance, "distance")

        _require_positive(self.coupling_scale, "coupling_scale")


# ============================================================
# RÉSULTATS DIFFÉRENTIELS
# ============================================================

@dataclass(frozen=True)
class KickbackDifferential:
    """Résultats de l'activation et de ses sensibilités."""

    approach_probability: float
    response_strength: float
    activation_probability: float
    kickback_probability: float

    d_qk_d_q_latent: float
    d_qk_d_latent_charge: float
    d_qk_d_gain: float
    d_qk_d_approach: float
    d_qk_d_distances: tuple[float, ...]
    d_qk_d_coupling_scale: float
    d_qk_d_relay_state: float
    d_qk_d_latent_reserve: float


# ============================================================
# SOLLICITATION ACTIVE
# ============================================================

def calculate_approach_probability(
    active_probabilities: Sequence[float],
    distances: Sequence[float],
    coupling_scale: float,
) -> float:
    """Calcule la sollicitation combinée des trajectoires actives."""

    _require_positive(coupling_scale, "coupling_scale")

    if not active_probabilities:
        raise ValueError("Au moins une trajectoire active est requise.")

    if len(active_probabilities) != len(distances):
        raise ValueError("Entrées actives incompatibles.")

    survival = 1.0

    for q_a, distance in zip(active_probabilities, distances):
        _require_probability(q_a, "active_probability")
        _require_nonnegative(distance, "distance")

        contribution = q_a * math.exp(-distance / coupling_scale)
        survival *= 1.0 - contribution

    return 1.0 - survival


# ============================================================
# ACTIVATION ET KICKBACK
# ============================================================

def calculate_kickback_differential(
    parameters: KickbackParameters,
) -> KickbackDifferential:
    """
    Calcule l'activation, le kickback et les dérivées analytiques.

    L'activation dépend de trois composantes distinctes :

        A = E * R * (1 - exp(-S))

    E : réserve latente.
    R : transmission du relais.
    S : sollicitation active.
    """

    parameters.validate()

    q_latent = parameters.q_latent
    charge = parameters.latent_charge
    gain = parameters.gain
    scale = parameters.coupling_scale

    relay = parameters.relay_state
    reserve = parameters.latent_reserve

    probabilities = parameters.active_probabilities
    distances = parameters.distances

    approach = calculate_approach_probability(
        probabilities,
        distances,
        scale,
    )

    response = gain * charge * approach
    exponential = math.exp(-response)

    activation_base = 1.0 - exponential

    activation = (
        reserve
        * relay
        * activation_base
    )

    q_k = q_latent * activation

    # --------------------------------------------------------
    # Sensibilités directes
    # --------------------------------------------------------

    d_qk_d_q_latent = activation

    d_qk_d_charge = (
        q_latent
        * reserve
        * relay
        * gain
        * approach
        * exponential
    )

    d_qk_d_gain = (
        q_latent
        * reserve
        * relay
        * charge
        * approach
        * exponential
    )

    d_qk_d_approach = (
        q_latent
        * reserve
        * relay
        * gain
        * charge
        * exponential
    )

    # Sensibilité au relais.
    d_qk_d_relay = (
        q_latent
        * reserve
        * activation_base
    )

    # Sensibilité à la réserve latente.
    d_qk_d_reserve = (
        q_latent
        * relay
        * activation_base
    )

    # --------------------------------------------------------
    # Dérivées par rapport aux distances actives
    # --------------------------------------------------------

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

        distance_derivatives.append(
            d_qk_d_approach * d_approach_d_distance
        )

    # --------------------------------------------------------
    # Dérivée par rapport à l'échelle de couplage
    # --------------------------------------------------------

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
        activation_probability=activation,
        kickback_probability=q_k,
        d_qk_d_q_latent=d_qk_d_q_latent,
        d_qk_d_latent_charge=d_qk_d_charge,
        d_qk_d_gain=d_qk_d_gain,
        d_qk_d_approach=d_qk_d_approach,
        d_qk_d_distances=tuple(distance_derivatives),
        d_qk_d_coupling_scale=d_qk_d_scale,
        d_qk_d_relay_state=d_qk_d_relay,
        d_qk_d_latent_reserve=d_qk_d_reserve,
    )


# ============================================================
# VOLUME EFFECTIF
# ============================================================

def effective_volume(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """Volume effectif après redistribution par le kickback."""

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

    if not math.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError("La masse totale doit être positive et finie.")

    weights = [mass / total_mass for mass in masses]
    concentration = sum(weight ** 2 for weight in weights)

    if concentration <= 0.0:
        raise ValueError("Concentration invalide.")

    return voxel_size ** 3 / concentration


# ============================================================
# DÉRIVÉE DU VOLUME PAR RAPPORT À qK
# ============================================================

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

    if not math.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError("Masse totale nulle ou invalide.")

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


# ============================================================
# DÉRIVÉES COMPOSÉES DU VOLUME
# ============================================================

def volume_derivative_distance(
    parameters: KickbackParameters,
    distance_index: int,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """Chaîne : dV_eff/dd_a = dV_eff/dqK * dqK/dd_a."""

    differential = calculate_kickback_differential(parameters)

    if not 0 <= distance_index < len(parameters.distances):
        raise IndexError("Indice de distance invalide.")

    d_volume_d_qk = volume_derivative_qk(
        base_masses,
        differential.kickback_probability,
        kickback_distribution,
        voxel_size,
    )

    return (
        d_volume_d_qk
        * differential.d_qk_d_distances[distance_index]
    )


def volume_derivative_relay(
    parameters: KickbackParameters,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """Chaîne : dV_eff/dR = dV_eff/dqK * dqK/dR."""

    differential = calculate_kickback_differential(parameters)

    d_volume_d_qk = volume_derivative_qk(
        base_masses,
        differential.kickback_probability,
        kickback_distribution,
        voxel_size,
    )

    return (
        d_volume_d_qk
        * differential.d_qk_d_relay_state
    )


def volume_derivative_reserve(
    parameters: KickbackParameters,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """Chaîne : dV_eff/dE = dV_eff/dqK * dqK/dE."""

    differential = calculate_kickback_differential(parameters)

    d_volume_d_qk = volume_derivative_qk(
        base_masses,
        differential.kickback_probability,
        kickback_distribution,
        voxel_size,
    )

    return (
        d_volume_d_qk
        * differential.d_qk_d_latent_reserve
    )


# ============================================================
# OUTILS DE DIFFÉRENCES FINIES
# ============================================================

def central_difference(
    function,
    value: float,
    step: float = 1e-6,
) -> float:
    """Approximation d'une dérivée par différence centrale."""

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
        "relay_state": parameters.relay_state,
        "latent_reserve": parameters.latent_reserve,
    }

    values.update(changes)

    return KickbackParameters(**values)


# ============================================================
# CAS DE RÉFÉRENCE
# ============================================================

def audit_reference_case() -> dict[str, float]:
    """Cas de référence reproductible."""

    parameters = KickbackParameters(
        q_latent=0.72,
        latent_charge=0.68,
        gain=1.15,
        active_probabilities=(0.82, 0.64, 0.47),
        distances=(0.35, 0.80, 1.10),
        coupling_scale=0.75,
        relay_state=0.80,
        latent_reserve=0.85,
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

    return {
        "approach_probability": differential.approach_probability,
        "response_strength": differential.response_strength,
        "relay_state": parameters.relay_state,
        "latent_reserve": parameters.latent_reserve,
        "activation_probability": differential.activation_probability,
        "kickback_probability": differential.kickback_probability,
        "effective_volume": volume,
        "dqk_d_distance_0": differential.d_qk_d_distances[0],
        "dqk_d_coupling_scale": differential.d_qk_d_coupling_scale,
        "dqk_d_relay_state": differential.d_qk_d_relay_state,
        "dqk_d_latent_reserve": differential.d_qk_d_latent_reserve,
        "dvolume_d_distance_0": volume_derivative_distance(
            parameters,
            0,
            base_masses,
            kickback_distribution,
            voxel_size,
        ),
        "dvolume_d_relay": volume_derivative_relay(
            parameters,
            base_masses,
            kickback_distribution,
            voxel_size,
        ),
        "dvolume_d_reserve": volume_derivative_reserve(
            parameters,
            base_masses,
            kickback_distribution,
            voxel_size,
        ),
    }


# ============================================================
# TESTS
# ============================================================

class TestKickbackDifferential(unittest.TestCase):

    def setUp(self):
        self.parameters = KickbackParameters(
            q_latent=0.72,
            latent_charge=0.68,
            gain=1.15,
            active_probabilities=(0.82, 0.64, 0.47),
            distances=(0.35, 0.80, 1.10),
            coupling_scale=0.75,
            relay_state=0.80,
            latent_reserve=0.85,
        )

        self.base = (0.30, 0.22, 0.18, 0.12, 0.08)
        self.distribution = (0.05, 0.10, 0.20, 0.30, 0.35)
        self.voxel_size = 0.25

    # --------------------------------------------------------
    # Tests existants : probabilités et activation
    # --------------------------------------------------------

    def test_approach_probability_bounds(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.approach_probability, 0.0)
        self.assertLessEqual(result.approach_probability, 1.0)

    def test_activation_probability_bounds(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.activation_probability, 0.0)
        self.assertLessEqual(result.activation_probability, 1.0)

    def test_kickback_probability_bounds(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.kickback_probability, 0.0)
        self.assertLessEqual(result.kickback_probability, 1.0)

    def test_closed_relay_blocks_activation(self):
        closed = replace_parameter(self.parameters, relay_state=0.0)
        result = calculate_kickback_differential(closed)

        self.assertGreater(result.approach_probability, 0.0)
        self.assertEqual(result.activation_probability, 0.0)
        self.assertEqual(result.kickback_probability, 0.0)

    def test_open_relay_transmits_activation(self):
        opened = replace_parameter(self.parameters, relay_state=1.0)
        result = calculate_kickback_differential(opened)

        self.assertGreater(result.activation_probability, 0.0)
        self.assertGreater(result.kickback_probability, 0.0)

    def test_no_approach_means_no_activation(self):
        inactive = replace_parameter(
            self.parameters,
            active_probabilities=(0.0, 0.0, 0.0),
        )

        result = calculate_kickback_differential(inactive)

        self.assertEqual(result.approach_probability, 0.0)
        self.assertEqual(result.activation_probability, 0.0)
        self.assertEqual(result.kickback_probability, 0.0)

    # --------------------------------------------------------
    # Tests existants : dérivées du kickback
    # --------------------------------------------------------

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

    def test_derivative_relay_state(self):
        analytic = calculate_kickback_differential(
            self.parameters
        ).d_qk_d_relay_state

        numeric = central_difference(
            lambda value: calculate_kickback_differential(
                replace_parameter(
                    self.parameters,
                    relay_state=value,
                )
            ).kickback_probability,
            self.parameters.relay_state,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    # --------------------------------------------------------
    # Nouveaux tests : réserve latente
    # --------------------------------------------------------

    def test_zero_reserve_blocks_kickback(self):
        depleted = replace_parameter(
            self.parameters,
            latent_reserve=0.0,
        )

        result = calculate_kickback_differential(depleted)

        self.assertGreater(result.approach_probability, 0.0)
        self.assertGreater(result.response_strength, 0.0)
        self.assertEqual(result.activation_probability, 0.0)
        self.assertEqual(result.kickback_probability, 0.0)

    def test_full_reserve_allows_activation(self):
        full = replace_parameter(
            self.parameters,
            latent_reserve=1.0,
        )

        result = calculate_kickback_differential(full)

        self.assertGreater(result.activation_probability, 0.0)
        self.assertGreater(result.kickback_probability, 0.0)

    def test_derivative_latent_reserve(self):
        analytic = calculate_kickback_differential(
            self.parameters
        ).d_qk_d_latent_reserve

        numeric = central_difference(
            lambda value: calculate_kickback_differential(
                replace_parameter(
                    self.parameters,
                    latent_reserve=value,
                )
            ).kickback_probability,
            self.parameters.latent_reserve,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_reserve_derivative_nonnegative(self):
        result = calculate_kickback_differential(self.parameters)

        self.assertGreaterEqual(
            result.d_qk_d_latent_reserve,
            0.0,
        )

    # --------------------------------------------------------
    # Tests existants : dérivées du volume
    # --------------------------------------------------------

    def test_volume_derivative_qk(self):
        q_k = 0.35

        analytic = volume_derivative_qk(
            self.base,
            q_k,
            self.distribution,
            self.voxel_size,
        )

        numeric = central_difference(
            lambda value: effective_volume(
                self.base,
                value,
                self.distribution,
                self.voxel_size,
            ),
            q_k,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_distance_chain_rule(self):
        analytic = volume_derivative_distance(
            self.parameters,
            0,
            self.base,
            self.distribution,
            self.voxel_size,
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
                self.base,
                q_k,
                self.distribution,
                self.voxel_size,
            )

        numeric = central_difference(
            evaluate,
            self.parameters.distances[0],
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_relay_chain_rule(self):
        analytic = volume_derivative_relay(
            self.parameters,
            self.base,
            self.distribution,
            self.voxel_size,
        )

        def evaluate(relay):
            updated = replace_parameter(
                self.parameters,
                relay_state=relay,
            )

            q_k = calculate_kickback_differential(
                updated
            ).kickback_probability

            return effective_volume(
                self.base,
                q_k,
                self.distribution,
                self.voxel_size,
            )

        numeric = central_difference(
            evaluate,
            self.parameters.relay_state,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_reserve_chain_rule(self):
        analytic = volume_derivative_reserve(
            self.parameters,
            self.base,
            self.distribution,
            self.voxel_size,
        )

        def evaluate(reserve):
            updated = replace_parameter(
                self.parameters,
                latent_reserve=reserve,
            )

            q_k = calculate_kickback_differential(
                updated
            ).kickback_probability

            return effective_volume(
                self.base,
                q_k,
                self.distribution,
                self.voxel_size,
            )

        numeric = central_difference(
            evaluate,
            self.parameters.latent_reserve,
        )

        self.assertAlmostEqual(analytic, numeric, places=7)

    # --------------------------------------------------------
    # Tests existants : propriétés et validations
    # --------------------------------------------------------

    def test_distance_derivative_nonpositive(self):
        result = calculate_kickback_differential(self.parameters)

        for derivative in result.d_qk_d_distances:
            self.assertLessEqual(derivative, 0.0)

    def test_scale_derivative_nonnegative(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.d_qk_d_coupling_scale, 0.0)

    def test_relay_derivative_nonnegative(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.d_qk_d_relay_state, 0.0)

    def test_invalid_relay_rejected(self):
        with self.assertRaises(ValueError):
            replace_parameter(
                self.parameters,
                relay_state=1.5,
            ).validate()

    def test_invalid_scale_rejected(self):
        with self.assertRaises(ValueError):
            calculate_approach_probability(
                (0.5,),
                (0.2,),
                0.0,
            )

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            replace_parameter(
                self.parameters,
                q_latent=1.2,
            ).validate()

    def test_invalid_reserve_rejected(self):
        with self.assertRaises(ValueError):
            replace_parameter(
                self.parameters,
                latent_reserve=1.2,
            ).validate()

    def test_distribution_normalization(self):
        normalized = _normalize((2.0, 3.0, 5.0), "test")
        self.assertAlmostEqual(sum(normalized), 1.0, places=12)


class TestLatentReserveDynamics(unittest.TestCase):

    def test_environmental_accumulation(self):
        initial = 0.20

        result = evolve_latent_reserve(
            initial_reserve=initial,
            environmental_drive=0.80,
            burial_duration=2.0,
            uptake_rate=0.50,
            dissipation_rate=0.05,
        )

        self.assertGreater(result, initial)
        self.assertLessEqual(result, 1.0)

    def test_dissipation_without_environmental_drive(self):
        initial = 0.80

        result = evolve_latent_reserve(
            initial_reserve=initial,
            environmental_drive=0.0,
            burial_duration=2.0,
            uptake_rate=0.50,
            dissipation_rate=0.20,
        )

        self.assertLess(result, initial)
        self.assertGreaterEqual(result, 0.0)

    def test_zero_rates_preserve_reserve(self):
        initial = 0.45

        result = evolve_latent_reserve(
            initial_reserve=initial,
            environmental_drive=0.80,
            burial_duration=10.0,
            uptake_rate=0.0,
            dissipation_rate=0.0,
        )

        self.assertAlmostEqual(result, initial, places=12)

    def test_zero_duration_preserves_reserve(self):
        initial = 0.45

        result = evolve_latent_reserve(
            initial_reserve=initial,
            environmental_drive=0.80,
            burial_duration=0.0,
            uptake_rate=0.50,
            dissipation_rate=0.20,
        )

        self.assertAlmostEqual(result, initial, places=12)

    def test_reserve_remains_bounded(self):
        result = evolve_latent_reserve(
            initial_reserve=0.95,
            environmental_drive=1.0,
            burial_duration=1000.0,
            uptake_rate=10.0,
            dissipation_rate=0.01,
        )

        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_invalid_initial_reserve_rejected(self):
        with self.assertRaises(ValueError):
            evolve_latent_reserve(
                initial_reserve=1.5,
                environmental_drive=0.5,
                burial_duration=1.0,
                uptake_rate=0.5,
                dissipation_rate=0.1,
            )

    def test_invalid_environmental_drive_rejected(self):
        with self.assertRaises(ValueError):
            evolve_latent_reserve(
                initial_reserve=0.5,
                environmental_drive=-0.1,
                burial_duration=1.0,
                uptake_rate=0.5,
                dissipation_rate=0.1,
            )


# ============================================================
# EXÉCUTION
# ============================================================

def main() -> None:
    print("=" * 76)
    print("BIOFIELD — RÉSERVE LATENTE ET KICKBACK MÉMORIEL")
    print("=" * 76)

    results = audit_reference_case()

    print("\nCAS DE RÉFÉRENCE")
    print("-" * 76)

    for name, value in results.items():
        print(f"{name:32s} : {value:.12e}")

    print("\nEXEMPLE D'ÉVOLUTION DE LA RÉSERVE")
    print("-" * 76)

    initial_reserve = 0.20

    prepared_reserve = evolve_latent_reserve(
        initial_reserve=initial_reserve,
        environmental_drive=0.80,
        burial_duration=2.0,
        uptake_rate=0.50,
        dissipation_rate=0.05,
    )

    print(f"Réserve initiale                : {initial_reserve:.12e}")
    print(f"Réserve après enfouissement     : {prepared_reserve:.12e}")
    print(
        f"Variation de réserve            : "
        f"{prepared_reserve - initial_reserve:.12e}"
    )

    print("\nLANCEMENT DES TESTS")
    print("-" * 76)

    suite = unittest.TestSuite()

    suite.addTests(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            TestKickbackDifferential
        )
    )

    suite.addTests(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            TestLatentReserveDynamics
        )
    )

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 76)

    if result.wasSuccessful():
        print("AUDIT : SUCCÈS")
    else:
        print("AUDIT : ÉCHEC")

    print(f"Tests exécutés : {result.testsRun}")
    print(f"Échecs         : {len(result.failures)}")
    print(f"Erreurs        : {len(result.errors)}")
    print("=" * 76)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
