#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — AUDIT DIFFÉRENTIEL DU KICKBACK MÉMORIEL
ET DE SA RÉSERVE LATENTE DE RETOUR

Auteur : Xioranne Lessard — Axiomes Base Labs

Statut : prototype mathématique exploratoire, non validé physiologiquement.

Architecture :
    préparation environnementale -> réserve E(t)
    sollicitation active S(t) + relais R(t)
    -> activation A(t) -> kickback q_K(t) -> volume effectif V_eff(t)

E et R sont des états distincts. E représente une disponibilité latente
normalisée ; R représente un relais de transition. Aucun des deux n'est une
mesure directe d'énergie physique, électromagnétique ou quantique.

Dynamique de réserve :
    dE/dt = k_in*u*(1-E) - k_out*E

Sollicitation :
    x_a = q_a exp(-d_a/lambda)
    P_app = 1 - produit_a(1-x_a)
    S = gain * charge * P_app

Activation / kickback :
    A = E*R*(1-exp(-S))
    q_K = q_latent*A

Volume effectif :
    m_k = b_k + q_K*r_k
    w_k = m_k / somme_j(m_j)
    V_eff = voxel_size**3 / somme_k(w_k**2)

Le script conserve les fonctions et signatures historiques et ajoute :
- dérivées analytiques de la dynamique temporelle de E ;
- orchestration temporelle E(t)->q_K(t)->V_eff(t) ;
- sensibilités composées ;
- dérivées spatiales supplémentaires ;
- différences finies adaptatives aux bornes ;
- calcul stable de la probabilité d'approche ;
- diagnostics, scénarios et tests inter-couches.

Les quantités calculées sont celles du modèle mathématique défini ici. Elles ne
constituent pas en elles-mêmes des observations biologiques ni une validation
expérimentale d'un mécanisme mémoriel.
"""

from __future__ import annotations

import math
import statistics
import unittest
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Mapping, Sequence


# ============================================================================
# CONSTANTES ET VALIDATION
# ============================================================================

_FLOAT_EPS = math.ulp(1.0)
_DEFAULT_FD_STEP = 1.0e-6


def _require_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} doit être fini.")


def _require_probability(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} doit appartenir à [0, 1].")


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} doit être strictement positif et fini.")


def _require_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} doit être positif ou nul et fini.")


def _validate_spatial_inputs(
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
    kickback_probability: float | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Valide et normalise les vecteurs utilisés par la couche spatiale."""
    _require_positive(voxel_size, "voxel_size")
    if kickback_probability is not None:
        _require_probability(kickback_probability, "kickback_probability")
    if not base_masses:
        raise ValueError("Le support spatial ne peut pas être vide.")
    if len(base_masses) != len(kickback_distribution):
        raise ValueError("Vecteurs spatiaux incompatibles.")
    masses = tuple(float(v) for v in base_masses)
    if any(not math.isfinite(v) or v < 0.0 for v in masses):
        raise ValueError("Masses de base invalides.")
    distribution = _normalize(kickback_distribution, "kickback_distribution")
    if not any(v > 0.0 for v in masses):
        # Une masse de base nulle partout est permise uniquement si qK>0,
        # puisque la distribution normalisée fournit alors le support.
        if kickback_probability is None or kickback_probability == 0.0:
            raise ValueError("La masse totale doit être strictement positive.")
    return masses, distribution


def _normalize(values: Sequence[float], name: str) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} ne peut pas être vide.")
    converted = tuple(float(v) for v in values)
    if any(not math.isfinite(v) or v < 0.0 for v in converted):
        raise ValueError(f"{name} doit contenir des valeurs positives ou nulles.")
    total = math.fsum(converted)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"La somme de {name} doit être positive et finie.")
    return tuple(v / total for v in converted)


def _validate_same_length(*vectors: Sequence[float], names: Sequence[str] | None = None) -> None:
    if not vectors:
        return
    lengths = {len(vector) for vector in vectors}
    if len(lengths) != 1:
        labels = names or tuple(f"vecteur_{i}" for i in range(len(vectors)))
        raise ValueError(f"Longueurs incompatibles : {', '.join(labels)}.")


def _safe_exp_negative(value: float) -> float:
    """Calcule exp(-value), value étant attendu positif ou nul."""
    _require_nonnegative(value, "exposant")
    return math.exp(-value) if value < 746.0 else 0.0


# ============================================================================
# DYNAMIQUE DE LA RÉSERVE LATENTE — API HISTORIQUE PRÉSERVÉE
# ============================================================================

@dataclass(frozen=True)
class LatentReserveParameters:
    initial_reserve: float
    environmental_drive: float
    burial_duration: float
    uptake_rate: float
    dissipation_rate: float

    def validate(self) -> None:
        _require_probability(self.initial_reserve, "initial_reserve")
        _require_probability(self.environmental_drive, "environmental_drive")
        _require_nonnegative(self.burial_duration, "burial_duration")
        _require_nonnegative(self.uptake_rate, "uptake_rate")
        _require_nonnegative(self.dissipation_rate, "dissipation_rate")


@dataclass(frozen=True)
class LatentReserveDifferential:
    reserve: float
    equilibrium: float
    effective_uptake_rate: float
    total_rate: float
    d_reserve_d_initial: float
    d_reserve_d_environmental_drive: float
    d_reserve_d_duration: float
    d_reserve_d_uptake_rate: float
    d_reserve_d_dissipation_rate: float


def evolve_latent_reserve(
    initial_reserve: float,
    environmental_drive: float,
    burial_duration: float,
    uptake_rate: float,
    dissipation_rate: float,
) -> float:
    """Évolution analytique de E(t), signature historique inchangée."""
    _require_probability(initial_reserve, "initial_reserve")
    _require_probability(environmental_drive, "environmental_drive")
    _require_nonnegative(burial_duration, "burial_duration")
    _require_nonnegative(uptake_rate, "uptake_rate")
    _require_nonnegative(dissipation_rate, "dissipation_rate")

    a = uptake_rate * environmental_drive
    total_rate = a + dissipation_rate
    if total_rate == 0.0 or burial_duration == 0.0:
        return initial_reserve

    # E(t) = E0 + (Eeq-E0)*(1-exp(-K*t)); expm1 évite la perte
    # de précision lorsque K*t est petit.
    one_minus_decay = -math.expm1(-total_rate * burial_duration)
    equilibrium = a / total_rate
    reserve = initial_reserve + (equilibrium - initial_reserve) * one_minus_decay
    return min(1.0, max(0.0, reserve))


def latent_reserve_differential(
    initial_reserve: float,
    environmental_drive: float,
    burial_duration: float,
    uptake_rate: float,
    dissipation_rate: float,
) -> LatentReserveDifferential:
    """Valeur de E(t) et dérivées analytiques par rapport aux cinq entrées."""
    _require_probability(initial_reserve, "initial_reserve")
    _require_probability(environmental_drive, "environmental_drive")
    _require_nonnegative(burial_duration, "burial_duration")
    _require_nonnegative(uptake_rate, "uptake_rate")
    _require_nonnegative(dissipation_rate, "dissipation_rate")

    t = burial_duration
    a = uptake_rate * environmental_drive
    b = dissipation_rate
    k = a + b

    if t == 0.0:
        return LatentReserveDifferential(
            initial_reserve, initial_reserve, a, k,
            1.0, 0.0, 0.0, 0.0, 0.0,
        )

    if k == 0.0:
        # Limites exactes des dérivées lorsque les deux taux sont nuls.
        return LatentReserveDifferential(
            initial_reserve, initial_reserve, a, k,
            1.0,
            uptake_rate * t * (1.0 - initial_reserve),
            0.0,
            environmental_drive * t * (1.0 - initial_reserve),
            -t * initial_reserve,
        )

    decay = _safe_exp_negative(k * t)
    one_minus_decay = -math.expm1(-k * t)
    equilibrium = a / k
    reserve = initial_reserve + (equilibrium - initial_reserve) * one_minus_decay

    # dE/da et dE/db, avec a = uptake_rate * environmental_drive.
    d_e_da = (b / (k * k)) * one_minus_decay + (equilibrium - initial_reserve) * t * decay
    d_e_db = -(a / (k * k)) * one_minus_decay - (initial_reserve - equilibrium) * t * decay
    d_e_dt = (equilibrium - initial_reserve) * k * decay

    return LatentReserveDifferential(
        reserve=min(1.0, max(0.0, reserve)),
        equilibrium=equilibrium,
        effective_uptake_rate=a,
        total_rate=k,
        d_reserve_d_initial=decay,
        d_reserve_d_environmental_drive=uptake_rate * d_e_da,
        d_reserve_d_duration=d_e_dt,
        d_reserve_d_uptake_rate=environmental_drive * d_e_da,
        d_reserve_d_dissipation_rate=d_e_db,
    )


def latent_reserve_trajectory(
    initial_reserve: float,
    environmental_drive: float,
    times: Sequence[float],
    uptake_rate: float,
    dissipation_rate: float,
) -> tuple[float, ...]:
    """Évalue E(t) sur une suite de temps non négatifs et croissants."""
    if not times:
        raise ValueError("La trajectoire temporelle ne peut pas être vide.")
    converted = tuple(float(t) for t in times)
    if any(not math.isfinite(t) or t < 0.0 for t in converted):
        raise ValueError("Les temps doivent être finis et positifs ou nuls.")
    if any(b < a for a, b in zip(converted, converted[1:])):
        raise ValueError("Les temps doivent être ordonnés de façon croissante.")
    return tuple(
        evolve_latent_reserve(
            initial_reserve, environmental_drive, t, uptake_rate, dissipation_rate
        )
        for t in converted
    )


def reserve_time_constant(uptake_rate: float, environmental_drive: float, dissipation_rate: float) -> float:
    """Constante de temps 1/(k_in*u+k_out), infinie si le taux total est nul."""
    _require_nonnegative(uptake_rate, "uptake_rate")
    _require_probability(environmental_drive, "environmental_drive")
    _require_nonnegative(dissipation_rate, "dissipation_rate")
    total = uptake_rate * environmental_drive + dissipation_rate
    return math.inf if total == 0.0 else 1.0 / total


# ============================================================================
# PARAMÈTRES ET RÉSULTATS DU KICKBACK
# ============================================================================

@dataclass(frozen=True)
class KickbackParameters:
    """Paramètres de sollicitation, réserve, relais et réponse."""
    q_latent: float
    latent_charge: float
    gain: float
    active_probabilities: tuple[float, ...]
    distances: tuple[float, ...]
    coupling_scale: float
    relay_state: float = 1.0
    latent_reserve: float = 1.0

    def validate(self) -> None:
        _require_probability(self.q_latent, "q_latent")
        _require_probability(self.latent_charge, "latent_charge")
        _require_probability(self.relay_state, "relay_state")
        _require_probability(self.latent_reserve, "latent_reserve")
        _require_nonnegative(self.gain, "gain")
        if not self.active_probabilities:
            raise ValueError("Au moins une trajectoire active est requise.")
        if len(self.active_probabilities) != len(self.distances):
            raise ValueError("Probabilités et distances doivent avoir la même taille.")
        for probability in self.active_probabilities:
            _require_probability(probability, "active_probability")
        for distance in self.distances:
            _require_nonnegative(distance, "distance")
        _require_positive(self.coupling_scale, "coupling_scale")


@dataclass(frozen=True)
class KickbackDifferential:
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
    d_qk_d_active_probabilities: tuple[float, ...] = ()


@dataclass(frozen=True)
class VolumeDiagnostics:
    volume: float
    total_mass: float
    concentration: float
    normalized_weights: tuple[float, ...]
    effective_support: float
    minimum_weight: float
    maximum_weight: float


# ============================================================================
# SOLLICITATION ACTIVE — CALCUL STABLE
# ============================================================================

def _approach_components(
    active_probabilities: Sequence[float],
    distances: Sequence[float],
    coupling_scale: float,
) -> tuple[float, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    _require_positive(coupling_scale, "coupling_scale")
    if not active_probabilities:
        raise ValueError("Au moins une trajectoire active est requise.")
    if len(active_probabilities) != len(distances):
        raise ValueError("Entrées actives incompatibles.")

    contributions: list[float] = []
    exponentials: list[float] = []
    for q_a, distance in zip(active_probabilities, distances):
        _require_probability(q_a, "active_probability")
        _require_nonnegative(distance, "distance")
        attenuation = _safe_exp_negative(distance / coupling_scale)
        exponentials.append(attenuation)
        contributions.append(q_a * attenuation)

    # Produit de survie calculé en logarithmes. Si x=1, P_app vaut exactement 1.
    if any(x >= 1.0 for x in contributions):
        approach = 1.0
    else:
        log_survival = math.fsum(math.log1p(-x) for x in contributions)
        approach = -math.expm1(log_survival)
    return approach, tuple(contributions), tuple(exponentials), tuple(1.0 - x for x in contributions)


def calculate_approach_probability(
    active_probabilities: Sequence[float],
    distances: Sequence[float],
    coupling_scale: float,
) -> float:
    """P_app = 1 - produit(1-x_a), évalué de façon stable."""
    approach, _, _, _ = _approach_components(active_probabilities, distances, coupling_scale)
    return min(1.0, max(0.0, approach))


def approach_derivatives(
    active_probabilities: Sequence[float],
    distances: Sequence[float],
    coupling_scale: float,
) -> dict[str, tuple[float, ...] | float]:
    """Dérivées de P_app par rapport à q_a, d_a et lambda."""
    approach, xs, exponentials, survivals = _approach_components(
        active_probabilities, distances, coupling_scale
    )
    del approach
    n = len(xs)
    d_p_d_q: list[float] = []
    d_p_d_d: list[float] = []
    d_p_d_lambda: list[float] = []
    for i in range(n):
        other_survival = math.prod(survivals[j] for j in range(n) if j != i)
        d_p_d_q.append(exponentials[i] * other_survival)
        x_i = xs[i]
        d_p_d_d.append(-(x_i / coupling_scale) * other_survival)
        d_p_d_lambda.append(
            active_probabilities[i]
            * exponentials[i]
            * distances[i]
            / (coupling_scale ** 2)
            * other_survival
        )
    return {
        "d_approach_d_active_probabilities": tuple(d_p_d_q),
        "d_approach_d_distances": tuple(d_p_d_d),
        "d_approach_d_coupling_scale": math.fsum(d_p_d_lambda),
    }


# ============================================================================
# ACTIVATION ET KICKBACK — DÉRIVÉES ANALYTIQUES
# ============================================================================

def calculate_kickback_differential(parameters: KickbackParameters) -> KickbackDifferential:
    """Calcule A, qK et les sensibilités analytiques directes."""
    parameters.validate()
    q_latent = parameters.q_latent
    charge = parameters.latent_charge
    gain = parameters.gain
    scale = parameters.coupling_scale
    relay = parameters.relay_state
    reserve = parameters.latent_reserve
    probabilities = parameters.active_probabilities
    distances = parameters.distances

    approach = calculate_approach_probability(probabilities, distances, scale)
    response = gain * charge * approach
    exp_response = _safe_exp_negative(response)
    activation_base = -math.expm1(-response)
    activation = reserve * relay * activation_base
    q_k = q_latent * activation

    d_qk_d_q_latent = activation
    d_qk_d_charge = q_latent * reserve * relay * gain * approach * exp_response
    d_qk_d_gain = q_latent * reserve * relay * charge * approach * exp_response
    d_qk_d_approach = q_latent * reserve * relay * gain * charge * exp_response
    d_qk_d_relay = q_latent * reserve * activation_base
    d_qk_d_reserve = q_latent * relay * activation_base

    p_derivatives = approach_derivatives(probabilities, distances, scale)
    d_approach_distances = p_derivatives["d_approach_d_distances"]
    assert isinstance(d_approach_distances, tuple)
    distance_derivatives = tuple(d_qk_d_approach * v for v in d_approach_distances)
    d_approach_scale = p_derivatives["d_approach_d_coupling_scale"]
    assert isinstance(d_approach_scale, float)
    d_qk_scale = d_qk_d_approach * d_approach_scale

    d_approach_probabilities = p_derivatives["d_approach_d_active_probabilities"]
    assert isinstance(d_approach_probabilities, tuple)
    d_qk_probabilities = tuple(d_qk_d_approach * v for v in d_approach_probabilities)

    return KickbackDifferential(
        approach_probability=approach,
        response_strength=response,
        activation_probability=activation,
        kickback_probability=q_k,
        d_qk_d_q_latent=d_qk_d_q_latent,
        d_qk_d_latent_charge=d_qk_d_charge,
        d_qk_d_gain=d_qk_d_gain,
        d_qk_d_approach=d_qk_d_approach,
        d_qk_d_distances=distance_derivatives,
        d_qk_d_coupling_scale=d_qk_scale,
        d_qk_d_relay_state=d_qk_d_relay,
        d_qk_d_latent_reserve=d_qk_d_reserve,
        d_qk_d_active_probabilities=d_qk_probabilities,
    )


def replace_parameter(parameters: KickbackParameters, **changes: object) -> KickbackParameters:
    """Construit un nouvel objet immuable, sans modifier l'original."""
    return replace(parameters, **changes)


# ============================================================================
# VOLUME EFFECTIF ET DIAGNOSTICS SPATIAUX
# ============================================================================

def volume_diagnostics(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> VolumeDiagnostics:
    masses_base, distribution = _validate_spatial_inputs(
        base_masses, kickback_distribution, voxel_size, kickback_probability
    )
    masses = tuple(b + kickback_probability * r for b, r in zip(masses_base, distribution))
    total_mass = math.fsum(masses)
    if not math.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError("La masse totale doit être positive et finie.")
    weights = tuple(m / total_mass for m in masses)
    concentration = math.fsum(w * w for w in weights)
    if not math.isfinite(concentration) or concentration <= 0.0:
        raise ValueError("Concentration invalide.")
    volume = voxel_size ** 3 / concentration
    return VolumeDiagnostics(
        volume=volume,
        total_mass=total_mass,
        concentration=concentration,
        normalized_weights=weights,
        effective_support=1.0 / concentration,
        minimum_weight=min(weights),
        maximum_weight=max(weights),
    )


def effective_volume(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """API historique : retourne uniquement le volume effectif."""
    return volume_diagnostics(
        base_masses, kickback_probability, kickback_distribution, voxel_size
    ).volume


def volume_derivative_qk(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """Dérivée analytique dV_eff/dqK."""
    diagnostics = volume_diagnostics(base_masses, kickback_probability, kickback_distribution, voxel_size)
    distribution = _normalize(kickback_distribution, "kickback_distribution")
    overlap = math.fsum(w * r for w, r in zip(diagnostics.normalized_weights, distribution))
    return (
        2.0 * diagnostics.volume ** 2
        / (voxel_size ** 3 * diagnostics.total_mass)
        * (diagnostics.concentration - overlap)
    )


def volume_derivative_base_mass(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
    mass_index: int,
) -> float:
    """Dérivée partielle de V par rapport à une masse de base b_i."""
    diagnostics = volume_diagnostics(base_masses, kickback_probability, kickback_distribution, voxel_size)
    if not 0 <= mass_index < len(base_masses):
        raise IndexError("Indice de masse invalide.")
    w_i = diagnostics.normalized_weights[mass_index]
    c = diagnostics.concentration
    return 2.0 * diagnostics.volume ** 2 / (voxel_size ** 3 * diagnostics.total_mass) * (c - w_i)


def volume_derivative_distribution_component(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
    component_index: int,
) -> float:
    """Dérivée par rapport à une composante brute, après renormalisation de r."""
    diagnostics = volume_diagnostics(base_masses, kickback_probability, kickback_distribution, voxel_size)
    if not 0 <= component_index < len(kickback_distribution):
        raise IndexError("Indice de distribution invalide.")
    raw_total = math.fsum(float(v) for v in kickback_distribution)
    normalized = _normalize(kickback_distribution, "kickback_distribution")
    weights = diagnostics.normalized_weights
    c = diagnostics.concentration
    q = kickback_probability
    prefactor = 2.0 * q * diagnostics.volume ** 2 / (voxel_size ** 3 * diagnostics.total_mass)
    ambient = tuple(prefactor * (c - w) for w in weights)
    # dr_j_normalisé / d(raw_i) = (delta_ij - r_j_normalisé) / somme(raw).
    return math.fsum(
        ambient[j] * ((1.0 if j == component_index else 0.0) - normalized[j]) / raw_total
        for j in range(len(normalized))
    )


def volume_derivative_voxel_size(
    base_masses: Sequence[float],
    kickback_probability: float,
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    """Comme V est proportionnel à voxel_size**3, dV/dv = 3V/v."""
    volume = effective_volume(base_masses, kickback_probability, kickback_distribution, voxel_size)
    return 3.0 * volume / voxel_size


def volume_derivative_parameter(
    parameters: KickbackParameters,
    parameter_name: str,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
    index: int | None = None,
) -> float:
    """Dérivée composée de V pour un paramètre du modèle de kickback."""
    differential = calculate_kickback_differential(parameters)
    d_v_d_qk = volume_derivative_qk(
        base_masses, differential.kickback_probability, kickback_distribution, voxel_size
    )
    derivatives: dict[str, float] = {
        "q_latent": differential.d_qk_d_q_latent,
        "latent_charge": differential.d_qk_d_latent_charge,
        "gain": differential.d_qk_d_gain,
        "coupling_scale": differential.d_qk_d_coupling_scale,
        "relay_state": differential.d_qk_d_relay_state,
        "latent_reserve": differential.d_qk_d_latent_reserve,
    }
    if parameter_name == "distance":
        if index is None or not 0 <= index < len(differential.d_qk_d_distances):
            raise IndexError("Un index de distance valide est requis.")
        d_qk = differential.d_qk_d_distances[index]
    elif parameter_name == "active_probability":
        if index is None or not 0 <= index < len(differential.d_qk_d_active_probabilities):
            raise IndexError("Un index de probabilité active valide est requis.")
        d_qk = differential.d_qk_d_active_probabilities[index]
    elif parameter_name in derivatives:
        d_qk = derivatives[parameter_name]
    else:
        raise KeyError(f"Paramètre non pris en charge : {parameter_name}")
    return d_v_d_qk * d_qk


# Fonctions historiques de dérivées composées conservées.
def volume_derivative_distance(
    parameters: KickbackParameters,
    distance_index: int,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    return volume_derivative_parameter(
        parameters, "distance", base_masses, kickback_distribution, voxel_size, distance_index
    )


def volume_derivative_relay(
    parameters: KickbackParameters,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    return volume_derivative_parameter(
        parameters, "relay_state", base_masses, kickback_distribution, voxel_size
    )


def volume_derivative_reserve(
    parameters: KickbackParameters,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> float:
    return volume_derivative_parameter(
        parameters, "latent_reserve", base_masses, kickback_distribution, voxel_size
    )


# ============================================================================
# DIFFÉRENCES FINIES — CENTRALES ET ADAPTATIVES AUX BORNES
# ============================================================================

def central_difference(
    function: Callable[[float], float],
    value: float,
    step: float = _DEFAULT_FD_STEP,
) -> float:
    """Différence centrale historique, avec validation et typage Callable."""
    _require_finite(value, "value")
    _require_positive(step, "step")
    return (function(value + step) - function(value - step)) / (2.0 * step)


def forward_difference(
    function: Callable[[float], float], value: float, step: float = _DEFAULT_FD_STEP
) -> float:
    _require_finite(value, "value")
    _require_positive(step, "step")
    return (function(value + step) - function(value)) / step


def backward_difference(
    function: Callable[[float], float], value: float, step: float = _DEFAULT_FD_STEP
) -> float:
    _require_finite(value, "value")
    _require_positive(step, "step")
    return (function(value) - function(value - step)) / step


def adaptive_difference(
    function: Callable[[float], float],
    value: float,
    step: float = _DEFAULT_FD_STEP,
    bounds: tuple[float | None, float | None] = (None, None),
) -> float:
    """Choisit centrale, avant ou arrière selon les bornes autorisées."""
    _require_finite(value, "value")
    _require_positive(step, "step")
    lower, upper = bounds
    if lower is not None and value < lower:
        raise ValueError("value est inférieur à la borne minimale.")
    if upper is not None and value > upper:
        raise ValueError("value est supérieur à la borne maximale.")
    can_left = lower is None or value - step >= lower
    can_right = upper is None or value + step <= upper
    if can_left and can_right:
        return central_difference(function, value, step)
    if can_right:
        return forward_difference(function, value, step)
    if can_left:
        return backward_difference(function, value, step)
    # À proximité d'une borne avec un pas trop grand, réduire le pas disponible.
    available = math.inf
    if lower is not None:
        available = min(available, value - lower)
    if upper is not None:
        available = min(available, upper - value)
    reduced = min(step, available)
    if reduced <= 0.0 or not math.isfinite(reduced):
        raise ValueError("Impossible de construire une différence finie à cette borne.")
    if lower is not None and value == lower:
        return forward_difference(function, value, reduced)
    if upper is not None and value == upper:
        return backward_difference(function, value, reduced)
    return central_difference(function, value, reduced)


def finite_difference_convergence(
    function: Callable[[float], float], value: float, steps: Sequence[float]
) -> tuple[tuple[float, float], ...]:
    """Retourne les estimations centrales pour plusieurs pas décroissants."""
    if not steps:
        raise ValueError("Au moins un pas est requis.")
    results = []
    for step in steps:
        results.append((step, central_difference(function, value, step)))
    return tuple(results)


# ============================================================================
# ORCHESTRATION TEMPORELLE : E(t) -> KICKBACK -> VOLUME
# ============================================================================

@dataclass(frozen=True)
class BiofieldTemporalParameters:
    kickback: KickbackParameters
    initial_reserve: float
    environmental_drive: float
    uptake_rate: float
    dissipation_rate: float
    elapsed_time: float

    def validate(self) -> None:
        self.kickback.validate()
        _require_probability(self.initial_reserve, "initial_reserve")
        _require_probability(self.environmental_drive, "environmental_drive")
        _require_nonnegative(self.uptake_rate, "uptake_rate")
        _require_nonnegative(self.dissipation_rate, "dissipation_rate")
        _require_nonnegative(self.elapsed_time, "elapsed_time")


@dataclass(frozen=True)
class TemporalKickbackResult:
    reserve: float
    approach_probability: float
    response_strength: float
    activation_probability: float
    kickback_probability: float
    effective_volume: float
    reserve_differential: LatentReserveDifferential
    kickback_differential: KickbackDifferential
    d_qk_d_time: float
    d_volume_d_time: float
    d_qk_d_environmental_drive: float
    d_volume_d_environmental_drive: float
    d_qk_d_uptake_rate: float
    d_volume_d_uptake_rate: float
    d_qk_d_dissipation_rate: float
    d_volume_d_dissipation_rate: float
    d_qk_d_initial_reserve: float
    d_volume_d_initial_reserve: float


def calculate_temporal_kickback(
    temporal: BiofieldTemporalParameters,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> TemporalKickbackResult:
    """Calcule E(t), l'injecte dans les paramètres, puis qK et V_eff."""
    temporal.validate()
    reserve_diff = latent_reserve_differential(
        temporal.initial_reserve,
        temporal.environmental_drive,
        temporal.elapsed_time,
        temporal.uptake_rate,
        temporal.dissipation_rate,
    )
    time_parameters = replace_parameter(temporal.kickback, latent_reserve=reserve_diff.reserve)
    kickback_diff = calculate_kickback_differential(time_parameters)
    volume = effective_volume(
        base_masses, kickback_diff.kickback_probability, kickback_distribution, voxel_size
    )
    d_v_d_qk = volume_derivative_qk(
        base_masses, kickback_diff.kickback_probability, kickback_distribution, voxel_size
    )
    d_qk_d_e = kickback_diff.d_qk_d_latent_reserve
    d_qk_dt = d_qk_d_e * reserve_diff.d_reserve_d_duration
    d_qk_du = d_qk_d_e * reserve_diff.d_reserve_d_environmental_drive
    d_qk_dkin = d_qk_d_e * reserve_diff.d_reserve_d_uptake_rate
    d_qk_dkout = d_qk_d_e * reserve_diff.d_reserve_d_dissipation_rate
    d_qk_de0 = d_qk_d_e * reserve_diff.d_reserve_d_initial
    return TemporalKickbackResult(
        reserve=reserve_diff.reserve,
        approach_probability=kickback_diff.approach_probability,
        response_strength=kickback_diff.response_strength,
        activation_probability=kickback_diff.activation_probability,
        kickback_probability=kickback_diff.kickback_probability,
        effective_volume=volume,
        reserve_differential=reserve_diff,
        kickback_differential=kickback_diff,
        d_qk_d_time=d_qk_dt,
        d_volume_d_time=d_v_d_qk * d_qk_dt,
        d_qk_d_environmental_drive=d_qk_du,
        d_volume_d_environmental_drive=d_v_d_qk * d_qk_du,
        d_qk_d_uptake_rate=d_qk_dkin,
        d_volume_d_uptake_rate=d_v_d_qk * d_qk_dkin,
        d_qk_d_dissipation_rate=d_qk_dkout,
        d_volume_d_dissipation_rate=d_v_d_qk * d_qk_dkout,
        d_qk_d_initial_reserve=d_qk_de0,
        d_volume_d_initial_reserve=d_v_d_qk * d_qk_de0,
    )


def temporal_trajectory(
    temporal: BiofieldTemporalParameters,
    times: Sequence[float],
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> tuple[TemporalKickbackResult, ...]:
    """Évalue toute la chaîne à plusieurs instants, sans mutation d'état."""
    if not times:
        raise ValueError("Au moins un instant est requis.")
    converted = tuple(float(t) for t in times)
    if any(not math.isfinite(t) or t < 0.0 for t in converted):
        raise ValueError("Les instants doivent être finis et non négatifs.")
    if any(b < a for a, b in zip(converted, converted[1:])):
        raise ValueError("Les instants doivent être croissants.")
    results = []
    for time_value in converted:
        current = replace(temporal, elapsed_time=time_value)
        results.append(calculate_temporal_kickback(
            current, base_masses, kickback_distribution, voxel_size
        ))
    return tuple(results)


# ============================================================================
# AUDITS DE PROPRIÉTÉS, SCÉNARIOS ET RAPPORTS
# ============================================================================

def audit_reference_case() -> dict[str, float]:
    """Cas de référence reproductible, conservant les paramètres historiques."""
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
    distribution = (0.05, 0.10, 0.20, 0.30, 0.35)
    voxel_size = 0.25
    volume = effective_volume(base_masses, differential.kickback_probability, distribution, voxel_size)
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
        "dvolume_d_distance_0": volume_derivative_distance(parameters, 0, base_masses, distribution, voxel_size),
        "dvolume_d_relay": volume_derivative_relay(parameters, base_masses, distribution, voxel_size),
        "dvolume_d_reserve": volume_derivative_reserve(parameters, base_masses, distribution, voxel_size),
    }


def audit_temporal_reference_case() -> dict[str, float]:
    kickback = KickbackParameters(
        q_latent=0.72, latent_charge=0.68, gain=1.15,
        active_probabilities=(0.82, 0.64, 0.47),
        distances=(0.35, 0.80, 1.10), coupling_scale=0.75,
        relay_state=0.80, latent_reserve=0.20,
    )
    temporal = BiofieldTemporalParameters(
        kickback=kickback, initial_reserve=0.20,
        environmental_drive=0.80, uptake_rate=0.50,
        dissipation_rate=0.05, elapsed_time=2.0,
    )
    result = calculate_temporal_kickback(
        temporal, (0.30, 0.22, 0.18, 0.12, 0.08),
        (0.05, 0.10, 0.20, 0.30, 0.35), 0.25,
    )
    return {
        "reserve_t": result.reserve,
        "approach_probability": result.approach_probability,
        "activation_probability": result.activation_probability,
        "kickback_probability": result.kickback_probability,
        "effective_volume": result.effective_volume,
        "dqk_dt": result.d_qk_d_time,
        "dvolume_dt": result.d_volume_d_time,
        "dqk_du": result.d_qk_d_environmental_drive,
        "dqk_dkin": result.d_qk_d_uptake_rate,
        "dqk_dkout": result.d_qk_d_dissipation_rate,
    }


def monotonicity_audit(
    parameters: KickbackParameters,
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> dict[str, bool]:
    """Contrôle les signes analytiques attendus, sans imposer le signe de dV/dqK."""
    diff = calculate_kickback_differential(parameters)
    return {
        "distance_derivatives_nonpositive": all(v <= 1e-14 for v in diff.d_qk_d_distances),
        "active_probability_derivatives_nonnegative": all(v >= -1e-14 for v in diff.d_qk_d_active_probabilities),
        "relay_derivative_nonnegative": diff.d_qk_d_relay_state >= -1e-14,
        "reserve_derivative_nonnegative": diff.d_qk_d_latent_reserve >= -1e-14,
        "volume_finite": math.isfinite(effective_volume(base_masses, diff.kickback_probability, kickback_distribution, voxel_size)),
    }


def run_parameter_scenarios(
    base_parameters: KickbackParameters,
    scenarios: Mapping[str, Mapping[str, object]],
    base_masses: Sequence[float],
    kickback_distribution: Sequence[float],
    voxel_size: float,
) -> dict[str, dict[str, float]]:
    """Évalue un ensemble nommé de perturbations de paramètres."""
    output: dict[str, dict[str, float]] = {}
    for scenario_name, changes in scenarios.items():
        updated = replace_parameter(base_parameters, **dict(changes))
        diff = calculate_kickback_differential(updated)
        volume = effective_volume(base_masses, diff.kickback_probability, kickback_distribution, voxel_size)
        output[scenario_name] = {
            "approach_probability": diff.approach_probability,
            "response_strength": diff.response_strength,
            "activation_probability": diff.activation_probability,
            "kickback_probability": diff.kickback_probability,
            "effective_volume": volume,
        }
    return output


def summarize_scenario_spread(scenarios: Mapping[str, Mapping[str, float]], metric: str) -> dict[str, float]:
    """Résumé descriptif min/max/moyenne/écart-type d'une métrique scénarisée."""
    values = [float(result[metric]) for result in scenarios.values() if metric in result]
    if not values:
        raise ValueError(f"Aucune valeur disponible pour la métrique {metric}.")
    return {
        "count": float(len(values)),
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.fmean(values),
        "population_std": statistics.pstdev(values),
    }


def finite_difference_audit(
    parameters: KickbackParameters,
    step: float = 1.0e-6,
) -> dict[str, float]:
    """Compare les dérivées analytiques centrales à des estimations numériques."""
    analytic = calculate_kickback_differential(parameters)
    numeric_q = central_difference(
        lambda v: calculate_kickback_differential(replace_parameter(parameters, q_latent=v)).kickback_probability,
        parameters.q_latent, step,
    )
    numeric_charge = central_difference(
        lambda v: calculate_kickback_differential(replace_parameter(parameters, latent_charge=v)).kickback_probability,
        parameters.latent_charge, step,
    )
    numeric_gain = central_difference(
        lambda v: calculate_kickback_differential(replace_parameter(parameters, gain=v)).kickback_probability,
        parameters.gain, step,
    )
    numeric_relay = adaptive_difference(
        lambda v: calculate_kickback_differential(replace_parameter(parameters, relay_state=v)).kickback_probability,
        parameters.relay_state, step, (0.0, 1.0),
    )
    numeric_reserve = adaptive_difference(
        lambda v: calculate_kickback_differential(replace_parameter(parameters, latent_reserve=v)).kickback_probability,
        parameters.latent_reserve, step, (0.0, 1.0),
    )
    return {
        "q_latent_abs_error": abs(analytic.d_qk_d_q_latent - numeric_q),
        "latent_charge_abs_error": abs(analytic.d_qk_d_latent_charge - numeric_charge),
        "gain_abs_error": abs(analytic.d_qk_d_gain - numeric_gain),
        "relay_abs_error": abs(analytic.d_qk_d_relay_state - numeric_relay),
        "reserve_abs_error": abs(analytic.d_qk_d_latent_reserve - numeric_reserve),
    }


def build_audit_report() -> dict[str, object]:
    """Construit un rapport structuré compact pour l'exécution en ligne de commande."""
    reference = audit_reference_case()
    temporal = audit_temporal_reference_case()
    params = KickbackParameters(
        0.72, 0.68, 1.15, (0.82, 0.64, 0.47), (0.35, 0.80, 1.10), 0.75, 0.80, 0.85
    )
    scenarios = run_parameter_scenarios(
        params,
        {
            "relay_closed": {"relay_state": 0.0},
            "relay_open": {"relay_state": 1.0},
            "reserve_depleted": {"latent_reserve": 0.0},
            "reserve_full": {"latent_reserve": 1.0},
            "lower_gain": {"gain": 0.5},
            "higher_gain": {"gain": 1.8},
        },
        (0.30, 0.22, 0.18, 0.12, 0.08),
        (0.05, 0.10, 0.20, 0.30, 0.35),
        0.25,
    )
    return {
        "reference": reference,
        "temporal_reference": temporal,
        "monotonicity": monotonicity_audit(
            params, (0.30, 0.22, 0.18, 0.12, 0.08),
            (0.05, 0.10, 0.20, 0.30, 0.35), 0.25,
        ),
        "finite_difference_errors": finite_difference_audit(params),
        "scenario_results": scenarios,
        "scenario_volume_spread": summarize_scenario_spread(scenarios, "effective_volume"),
    }


# ============================================================================
# TESTS HISTORIQUES — CONSERVÉS ET ÉTENDUS
# ============================================================================

class TestKickbackDifferential(unittest.TestCase):
    def setUp(self) -> None:
        self.parameters = KickbackParameters(
            q_latent=0.72, latent_charge=0.68, gain=1.15,
            active_probabilities=(0.82, 0.64, 0.47),
            distances=(0.35, 0.80, 1.10), coupling_scale=0.75,
            relay_state=0.80, latent_reserve=0.85,
        )
        self.base = (0.30, 0.22, 0.18, 0.12, 0.08)
        self.distribution = (0.05, 0.10, 0.20, 0.30, 0.35)
        self.voxel_size = 0.25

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
        result = calculate_kickback_differential(replace_parameter(self.parameters, relay_state=0.0))
        self.assertGreater(result.approach_probability, 0.0)
        self.assertEqual(result.activation_probability, 0.0)
        self.assertEqual(result.kickback_probability, 0.0)

    def test_open_relay_transmits_activation(self):
        result = calculate_kickback_differential(replace_parameter(self.parameters, relay_state=1.0))
        self.assertGreater(result.activation_probability, 0.0)
        self.assertGreater(result.kickback_probability, 0.0)

    def test_no_approach_means_no_activation(self):
        inactive = replace_parameter(self.parameters, active_probabilities=(0.0, 0.0, 0.0))
        result = calculate_kickback_differential(inactive)
        self.assertEqual(result.approach_probability, 0.0)
        self.assertEqual(result.activation_probability, 0.0)
        self.assertEqual(result.kickback_probability, 0.0)

    def test_derivative_q_latent(self):
        analytic = calculate_kickback_differential(self.parameters).d_qk_d_q_latent
        numeric = central_difference(
            lambda value: calculate_kickback_differential(replace_parameter(self.parameters, q_latent=value)).kickback_probability,
            self.parameters.q_latent,
        )
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_derivative_latent_charge(self):
        analytic = calculate_kickback_differential(self.parameters).d_qk_d_latent_charge
        numeric = central_difference(
            lambda value: calculate_kickback_differential(replace_parameter(self.parameters, latent_charge=value)).kickback_probability,
            self.parameters.latent_charge,
        )
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_derivative_gain(self):
        analytic = calculate_kickback_differential(self.parameters).d_qk_d_gain
        numeric = central_difference(
            lambda value: calculate_kickback_differential(replace_parameter(self.parameters, gain=value)).kickback_probability,
            self.parameters.gain,
        )
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_derivatives_all_active_distances(self):
        analytic = calculate_kickback_differential(self.parameters).d_qk_d_distances
        for index, expected in enumerate(analytic):
            def evaluate(value: float) -> float:
                distances = list(self.parameters.distances)
                distances[index] = value
                updated = replace_parameter(self.parameters, distances=tuple(distances))
                return calculate_kickback_differential(updated).kickback_probability
            numeric = central_difference(evaluate, self.parameters.distances[index])
            self.assertAlmostEqual(expected, numeric, places=7)

    def test_derivative_coupling_scale(self):
        analytic = calculate_kickback_differential(self.parameters).d_qk_d_coupling_scale
        numeric = central_difference(
            lambda value: calculate_kickback_differential(replace_parameter(self.parameters, coupling_scale=value)).kickback_probability,
            self.parameters.coupling_scale,
        )
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_derivative_relay_state(self):
        analytic = calculate_kickback_differential(self.parameters).d_qk_d_relay_state
        numeric = central_difference(
            lambda value: calculate_kickback_differential(replace_parameter(self.parameters, relay_state=value)).kickback_probability,
            self.parameters.relay_state,
        )
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_zero_reserve_blocks_kickback(self):
        result = calculate_kickback_differential(replace_parameter(self.parameters, latent_reserve=0.0))
        self.assertGreater(result.approach_probability, 0.0)
        self.assertGreater(result.response_strength, 0.0)
        self.assertEqual(result.activation_probability, 0.0)
        self.assertEqual(result.kickback_probability, 0.0)

    def test_full_reserve_allows_activation(self):
        result = calculate_kickback_differential(replace_parameter(self.parameters, latent_reserve=1.0))
        self.assertGreater(result.activation_probability, 0.0)
        self.assertGreater(result.kickback_probability, 0.0)

    def test_derivative_latent_reserve(self):
        analytic = calculate_kickback_differential(self.parameters).d_qk_d_latent_reserve
        numeric = central_difference(
            lambda value: calculate_kickback_differential(replace_parameter(self.parameters, latent_reserve=value)).kickback_probability,
            self.parameters.latent_reserve,
        )
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_reserve_derivative_nonnegative(self):
        result = calculate_kickback_differential(self.parameters)
        self.assertGreaterEqual(result.d_qk_d_latent_reserve, 0.0)

    def test_volume_derivative_qk(self):
        q_k = 0.35
        analytic = volume_derivative_qk(self.base, q_k, self.distribution, self.voxel_size)
        numeric = central_difference(
            lambda value: effective_volume(self.base, value, self.distribution, self.voxel_size), q_k
        )
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_distance_chain_rule(self):
        analytic = volume_derivative_distance(self.parameters, 0, self.base, self.distribution, self.voxel_size)
        def evaluate(distance: float) -> float:
            distances = list(self.parameters.distances)
            distances[0] = distance
            updated = replace_parameter(self.parameters, distances=tuple(distances))
            q_k = calculate_kickback_differential(updated).kickback_probability
            return effective_volume(self.base, q_k, self.distribution, self.voxel_size)
        numeric = central_difference(evaluate, self.parameters.distances[0])
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_relay_chain_rule(self):
        analytic = volume_derivative_relay(self.parameters, self.base, self.distribution, self.voxel_size)
        def evaluate(relay: float) -> float:
            updated = replace_parameter(self.parameters, relay_state=relay)
            q_k = calculate_kickback_differential(updated).kickback_probability
            return effective_volume(self.base, q_k, self.distribution, self.voxel_size)
        numeric = central_difference(evaluate, self.parameters.relay_state)
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_reserve_chain_rule(self):
        analytic = volume_derivative_reserve(self.parameters, self.base, self.distribution, self.voxel_size)
        def evaluate(reserve: float) -> float:
            updated = replace_parameter(self.parameters, latent_reserve=reserve)
            q_k = calculate_kickback_differential(updated).kickback_probability
            return effective_volume(self.base, q_k, self.distribution, self.voxel_size)
        numeric = central_difference(evaluate, self.parameters.latent_reserve)
        self.assertAlmostEqual(analytic, numeric, places=7)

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
            replace_parameter(self.parameters, relay_state=1.5).validate()

    def test_invalid_scale_rejected(self):
        with self.assertRaises(ValueError):
            calculate_approach_probability((0.5,), (0.2,), 0.0)

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            replace_parameter(self.parameters, q_latent=1.2).validate()

    def test_invalid_reserve_rejected(self):
        with self.assertRaises(ValueError):
            replace_parameter(self.parameters, latent_reserve=1.2).validate()

    def test_distribution_normalization(self):
        normalized = _normalize((2.0, 3.0, 5.0), "test")
        self.assertAlmostEqual(sum(normalized), 1.0, places=12)

    # Extensions : bornes et cohérence des probabilités.
    def test_probability_one_gives_approach_one(self):
        self.assertEqual(calculate_approach_probability((1.0,), (0.0,), 0.5), 1.0)

    def test_zero_gain_gives_zero_kickback(self):
        result = calculate_kickback_differential(replace_parameter(self.parameters, gain=0.0))
        self.assertEqual(result.kickback_probability, 0.0)

    def test_zero_charge_gives_zero_kickback(self):
        result = calculate_kickback_differential(replace_parameter(self.parameters, latent_charge=0.0))
        self.assertEqual(result.kickback_probability, 0.0)

    def test_zero_q_latent_gives_zero_kickback(self):
        result = calculate_kickback_differential(replace_parameter(self.parameters, q_latent=0.0))
        self.assertEqual(result.kickback_probability, 0.0)

    def test_active_probability_derivatives_match_finite_difference(self):
        result = calculate_kickback_differential(self.parameters)
        for index, expected in enumerate(result.d_qk_d_active_probabilities):
            def evaluate(value: float) -> float:
                probabilities = list(self.parameters.active_probabilities)
                probabilities[index] = value
                updated = replace_parameter(self.parameters, active_probabilities=tuple(probabilities))
                return calculate_kickback_differential(updated).kickback_probability
            numeric = central_difference(evaluate, self.parameters.active_probabilities[index])
            self.assertAlmostEqual(expected, numeric, places=7)

    def test_volume_derivative_voxel_size(self):
        analytic = volume_derivative_voxel_size(self.base, 0.35, self.distribution, self.voxel_size)
        numeric = central_difference(
            lambda v: effective_volume(self.base, 0.35, self.distribution, v), self.voxel_size
        )
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_derivative_base_mass(self):
        index = 2
        analytic = volume_derivative_base_mass(self.base, 0.35, self.distribution, self.voxel_size, index)
        def evaluate(value: float) -> float:
            masses = list(self.base)
            masses[index] = value
            return effective_volume(masses, 0.35, self.distribution, self.voxel_size)
        numeric = central_difference(evaluate, self.base[index])
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_volume_derivative_distribution_component(self):
        index = 2
        analytic = volume_derivative_distribution_component(self.base, 0.35, self.distribution, self.voxel_size, index)
        def evaluate(value: float) -> float:
            distribution = list(self.distribution)
            distribution[index] = value
            return effective_volume(self.base, 0.35, distribution, self.voxel_size)
        numeric = central_difference(evaluate, self.distribution[index])
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_replace_parameter_does_not_mutate_original(self):
        updated = replace_parameter(self.parameters, relay_state=0.1)
        self.assertEqual(self.parameters.relay_state, 0.80)
        self.assertEqual(updated.relay_state, 0.1)

    def test_spatial_mismatched_vectors_rejected(self):
        with self.assertRaises(ValueError):
            effective_volume((1.0, 2.0), 0.2, (1.0,), 0.1)

    def test_spatial_empty_vector_rejected(self):
        with self.assertRaises(ValueError):
            effective_volume((), 0.2, (), 0.1)

    def test_nonfinite_mass_rejected(self):
        with self.assertRaises(ValueError):
            effective_volume((1.0, math.nan), 0.2, (0.5, 0.5), 0.1)


class TestLatentReserveDynamics(unittest.TestCase):
    def test_environmental_accumulation(self):
        initial = 0.20
        result = evolve_latent_reserve(initial, 0.80, 2.0, 0.50, 0.05)
        self.assertGreater(result, initial)
        self.assertLessEqual(result, 1.0)

    def test_dissipation_without_environmental_drive(self):
        initial = 0.80
        result = evolve_latent_reserve(initial, 0.0, 2.0, 0.50, 0.20)
        self.assertLess(result, initial)
        self.assertGreaterEqual(result, 0.0)

    def test_zero_rates_preserve_reserve(self):
        initial = 0.45
        result = evolve_latent_reserve(initial, 0.80, 10.0, 0.0, 0.0)
        self.assertAlmostEqual(result, initial, places=12)

    def test_zero_duration_preserves_reserve(self):
        initial = 0.45
        result = evolve_latent_reserve(initial, 0.80, 0.0, 0.50, 0.20)
        self.assertAlmostEqual(result, initial, places=12)

    def test_reserve_remains_bounded(self):
        result = evolve_latent_reserve(0.95, 1.0, 1000.0, 10.0, 0.01)
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_invalid_initial_reserve_rejected(self):
        with self.assertRaises(ValueError):
            evolve_latent_reserve(1.5, 0.5, 1.0, 0.5, 0.1)

    def test_invalid_environmental_drive_rejected(self):
        with self.assertRaises(ValueError):
            evolve_latent_reserve(0.5, -0.1, 1.0, 0.5, 0.1)

    def test_reserve_derivative_initial_matches_numeric(self):
        args = (0.2, 0.8, 2.0, 0.5, 0.05)
        analytic = latent_reserve_differential(*args).d_reserve_d_initial
        numeric = central_difference(lambda v: evolve_latent_reserve(v, *args[1:]), args[0])
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_reserve_derivative_drive_matches_numeric(self):
        args = (0.2, 0.8, 2.0, 0.5, 0.05)
        analytic = latent_reserve_differential(*args).d_reserve_d_environmental_drive
        numeric = central_difference(lambda v: evolve_latent_reserve(args[0], v, *args[2:]), args[1])
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_reserve_derivative_duration_matches_numeric(self):
        args = (0.2, 0.8, 2.0, 0.5, 0.05)
        analytic = latent_reserve_differential(*args).d_reserve_d_duration
        numeric = central_difference(lambda v: evolve_latent_reserve(args[0], args[1], v, *args[3:]), args[2])
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_reserve_derivative_uptake_matches_numeric(self):
        args = (0.2, 0.8, 2.0, 0.5, 0.05)
        analytic = latent_reserve_differential(*args).d_reserve_d_uptake_rate
        numeric = central_difference(lambda v: evolve_latent_reserve(*args[:3], v, args[4]), args[3])
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_reserve_derivative_dissipation_matches_numeric(self):
        args = (0.2, 0.8, 2.0, 0.5, 0.05)
        analytic = latent_reserve_differential(*args).d_reserve_d_dissipation_rate
        numeric = central_difference(lambda v: evolve_latent_reserve(*args[:4], v), args[4])
        self.assertAlmostEqual(analytic, numeric, places=7)

    def test_zero_rate_limit_derivatives(self):
        result = latent_reserve_differential(0.4, 0.8, 2.0, 0.0, 0.0)
        self.assertAlmostEqual(result.d_reserve_d_uptake_rate, 0.8 * 2.0 * 0.6)
        self.assertAlmostEqual(result.d_reserve_d_dissipation_rate, -2.0 * 0.4)

    def test_trajectory_is_monotone_in_time_for_accumulation_case(self):
        values = latent_reserve_trajectory(0.1, 0.9, (0.0, 0.5, 1.0, 2.0), 0.7, 0.02)
        self.assertEqual(tuple(sorted(values)), values)

    def test_time_constant_positive(self):
        self.assertGreater(reserve_time_constant(0.5, 0.8, 0.1), 0.0)


class TestTemporalCoupling(unittest.TestCase):
    def setUp(self) -> None:
        kickback = KickbackParameters(
            0.72, 0.68, 1.15, (0.82, 0.64, 0.47),
            (0.35, 0.80, 1.10), 0.75, 0.80, 0.20,
        )
        self.temporal = BiofieldTemporalParameters(kickback, 0.20, 0.80, 0.50, 0.05, 2.0)
        self.base = (0.30, 0.22, 0.18, 0.12, 0.08)
        self.distribution = (0.05, 0.10, 0.20, 0.30, 0.35)
        self.voxel = 0.25

    def test_reserve_is_injected_into_kickback(self):
        result = calculate_temporal_kickback(self.temporal, self.base, self.distribution, self.voxel)
        self.assertAlmostEqual(result.reserve, result.reserve_differential.reserve)
        expected_parameters = replace_parameter(self.temporal.kickback, latent_reserve=result.reserve)
        expected = calculate_kickback_differential(expected_parameters)
        self.assertAlmostEqual(result.kickback_probability, expected.kickback_probability)

    def test_temporal_volume_is_finite(self):
        result = calculate_temporal_kickback(self.temporal, self.base, self.distribution, self.voxel)
        self.assertTrue(math.isfinite(result.effective_volume))
        self.assertGreater(result.effective_volume, 0.0)

    def test_temporal_derivative_matches_time_difference(self):
        result = calculate_temporal_kickback(self.temporal, self.base, self.distribution, self.voxel)
        h = 1.0e-5
        plus = calculate_temporal_kickback(replace(self.temporal, elapsed_time=self.temporal.elapsed_time + h), self.base, self.distribution, self.voxel)
        minus = calculate_temporal_kickback(replace(self.temporal, elapsed_time=self.temporal.elapsed_time - h), self.base, self.distribution, self.voxel)
        numeric = (plus.kickback_probability - minus.kickback_probability) / (2.0 * h)
        self.assertAlmostEqual(result.d_qk_d_time, numeric, places=7)

    def test_temporal_volume_derivative_matches_time_difference(self):
        result = calculate_temporal_kickback(self.temporal, self.base, self.distribution, self.voxel)
        h = 1.0e-5
        plus = calculate_temporal_kickback(replace(self.temporal, elapsed_time=self.temporal.elapsed_time + h), self.base, self.distribution, self.voxel)
        minus = calculate_temporal_kickback(replace(self.temporal, elapsed_time=self.temporal.elapsed_time - h), self.base, self.distribution, self.voxel)
        numeric = (plus.effective_volume - minus.effective_volume) / (2.0 * h)
        self.assertAlmostEqual(result.d_volume_d_time, numeric, places=7)

    def test_temporal_trajectory_length(self):
        results = temporal_trajectory(self.temporal, (0.0, 1.0, 2.0), self.base, self.distribution, self.voxel)
        self.assertEqual(len(results), 3)

    def test_preparation_does_not_change_relay(self):
        result = calculate_temporal_kickback(self.temporal, self.base, self.distribution, self.voxel)
        self.assertEqual(self.temporal.kickback.relay_state, 0.80)
        self.assertEqual(result.kickback_differential.d_qk_d_relay_state,
                         result.kickback_differential.activation_probability * self.temporal.kickback.q_latent / self.temporal.kickback.relay_state)


class TestNumericalToolsAndAudits(unittest.TestCase):
    def test_adaptive_difference_at_lower_bound(self):
        derivative = adaptive_difference(lambda x: x * x, 0.0, 1.0e-5, (0.0, 1.0))
        self.assertAlmostEqual(derivative, 1.0e-5, places=9)

    def test_adaptive_difference_at_upper_bound(self):
        derivative = adaptive_difference(lambda x: x * x, 1.0, 1.0e-5, (0.0, 1.0))
        self.assertAlmostEqual(derivative, 2.0 - 1.0e-5, places=9)

    def test_finite_difference_convergence_shape(self):
        result = finite_difference_convergence(math.sin, 0.4, (1.0e-3, 1.0e-4, 1.0e-5))
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(result[-1][1], math.cos(0.4), places=9)

    def test_scenario_spread(self):
        values = {"a": {"v": 1.0}, "b": {"v": 3.0}}
        spread = summarize_scenario_spread(values, "v")
        self.assertEqual(spread["minimum"], 1.0)
        self.assertEqual(spread["maximum"], 3.0)
        self.assertEqual(spread["mean"], 2.0)

    def test_reference_report_has_sections(self):
        report = build_audit_report()
        self.assertIn("reference", report)
        self.assertIn("temporal_reference", report)
        self.assertIn("scenario_results", report)


# ============================================================================
# EXÉCUTION
# ============================================================================

def _print_mapping(title: str, values: Mapping[str, object]) -> None:
    print(f"\n{title}")
    print("-" * 76)
    for name, value in values.items():
        if isinstance(value, float):
            print(f"{name:38s} : {value:.12e}")
        else:
            print(f"{name:38s} : {value}")


def main() -> None:
    print("=" * 76)
    print("BIOFIELD — RÉSERVE LATENTE, KICKBACK ET VOLUME EFFECTIF")
    print("=" * 76)
    report = build_audit_report()
    _print_mapping("CAS DE RÉFÉRENCE HISTORIQUE", report["reference"])
    _print_mapping("CHAÎNE TEMPORELLE INTÉGRÉE", report["temporal_reference"])
    _print_mapping("AUDIT DE MONOTONICITÉ", report["monotonicity"])
    _print_mapping("ERREURS DES DIFFÉRENCES FINIES", report["finite_difference_errors"])
    _print_mapping("DISPERSION DES SCÉNARIOS — VOLUME", report["scenario_volume_spread"])

    print("\nSCÉNARIOS")
    print("-" * 76)
    for name, values in report["scenario_results"].items():
        print(f"{name:20s} : qK={values['kickback_probability']:.8e} | V={values['effective_volume']:.8e}")

    print("\nLANCEMENT DES TESTS")
    print("-" * 76)
    suite = unittest.TestSuite()
    for test_case in (
        TestKickbackDifferential,
        TestLatentReserveDynamics,
        TestTemporalCoupling,
        TestNumericalToolsAndAudits,
    ):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(test_case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("\n" + "=" * 76)
    print("AUDIT : SUCCÈS" if result.wasSuccessful() else "AUDIT : ÉCHEC")
    print(f"Tests exécutés : {result.testsRun}")
    print(f"Échecs         : {len(result.failures)}")
    print(f"Erreurs        : {len(result.errors)}")
    print("=" * 76)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
