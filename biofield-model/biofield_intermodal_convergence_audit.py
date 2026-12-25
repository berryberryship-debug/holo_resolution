
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
Intermodal Convergence, HCT Coupling and Inverse Effectiveness Audit
=====================================================================

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Fichier :
    biofield_intermodal_convergence_audit.py

STATUT
------
Prototype mathématique autonome.
Aucun module HCT/HAR importé ou modifié.
Aucune prétention de validation empirique.

OBJECTIFS
---------
1. Mesurer la convergence spatiale V/A/K.
2. Calculer un volume effectif informationnel.
3. Distinguer convergence et gain multisensoriel.
4. Fournir une inférence causale bayésienne.
5. Examiner l'efficacité inverse.
6. Reproduire les lois géométriques HCT utiles.
7. Auditer les variations relatives VAK/HCT.
8. Vérifier les propriétés mathématiques par tests.

CONVERGENCE V/A/K
-----------------
Densités normalisées :
    sum(P_m[i] * deltaV[i]) = 1

Affinité géométrique :
    H[i] = (P_V[i] * P_A[i] * P_K[i]) ** (1/3)

    Z = sum(H[i] * deltaV[i])

Distribution normalisée :
    q[i] = H[i] / Z

Volume effectif de Rényi-2 :
    V_eff = 1 / sum(q[i]**2 * deltaV[i])

HCT
---
Résolution :
    h(r) = h0 * exp(k * r)

Volume de cellule :
    V_cell(r) = h(r) ** dimensions

Contraction :
    C_H(r) = exp(-lambda * r)

Échelles contractées :
    s_i(r) = s_i(0) * C_H(r)

Étendue :
    L_H(r) = sqrt(sum(s_i(r)**2))

AUDIT CROISÉ
------------
Comparaison des dérivées logarithmiques discrètes :

    d ln(V_eff) / dr
    d ln(V_cell) / dr
    d ln(C_H) / dr

Une divergence est déclarée uniquement lorsque
les deux tendances ont des signes strictement opposés.

LIMITES
-------
- Les distributions VAK sont des entrées externes.
- L'affinité géométrique n'est pas une probabilité
  jointe démontrée.
- Les vraisemblances causales sont fournies en entrée.
- Les lois HCT sont reproduites sans importer le module HCT.
- Le couplage compare des évolutions numériques :
  il ne démontre pas une relation causale ou physique.
- L'efficacité inverse est évaluée statistiquement,
  sans être imposée comme loi universelle.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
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


@dataclass(frozen=True)
class HCTGeometryResult:
    distance_m: float
    resolution_m: float
    cell_volume: float
    contraction_factor: float
    contracted_scales: tuple[float, ...]
    structure_extent: float


@dataclass(frozen=True)
class HCTVAKCouplingResult:
    distances_m: tuple[float, ...]
    effective_volumes: tuple[float, ...]
    hct_cell_volumes: tuple[float, ...]
    contraction_factors: tuple[float, ...]
    vak_log_slopes: tuple[float, ...]
    cell_log_slopes: tuple[float, ...]
    contraction_log_slopes: tuple[float, ...]
    vak_cell_divergence: tuple[bool, ...]
    vak_contraction_divergence: tuple[bool, ...]
    sample_count: int
    interval_count: int


# ============================================================
# VALIDATION GÉNÉRALE
# ============================================================

def _as_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise IntermodalAuditError(
            f"{name}: une valeur booléenne n'est pas acceptée."
        )

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise IntermodalAuditError(
            f"{name}: valeur numérique invalide."
        ) from exc

    if not isfinite(result):
        raise IntermodalAuditError(
            f"{name}: valeur non finie."
        )

    return result


def _validate_vector(
    values: Sequence[float],
    name: str,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise IntermodalAuditError(
            f"{name}: une séquence numérique est requise."
        )

    try:
        if len(values) == 0:
            raise IntermodalAuditError(
                f"{name}: séquence vide."
            )
    except TypeError as exc:
        raise IntermodalAuditError(
            f"{name}: séquence invalide."
        ) from exc

    result = tuple(
        _as_finite_float(value, f"{name}[{index}]")
        for index, value in enumerate(values)
    )

    for index, value in enumerate(result):
        if value < 0.0:
            raise IntermodalAuditError(
                f"{name}[{index}]: valeur négative."
            )

    return result


def _validate_positive_vector(
    values: Sequence[float],
    name: str,
) -> tuple[float, ...]:
    result = _validate_vector(values, name)

    for index, value in enumerate(result):
        if value <= 0.0:
            raise IntermodalAuditError(
                f"{name}[{index}] doit être strictement positif."
            )

    return result


def _validate_cell_volumes(
    cell_volumes: Sequence[float],
    expected_length: int,
) -> tuple[float, ...]:
    volumes = _validate_positive_vector(
        cell_volumes,
        "cell_volumes",
    )

    if len(volumes) != expected_length:
        raise IntermodalAuditError(
            "Les distributions et les volumes cellulaires "
            "doivent avoir la même longueur."
        )

    return volumes


def _safe_exp(value: float, name: str) -> float:
    """
    Exponentielle contrôlée.

    Refuse les résultats nuls par sous-débordement
    ainsi que les résultats non finis.
    """

    exponent = _as_finite_float(value, name)

    try:
        result = exp(exponent)
    except OverflowError as exc:
        raise IntermodalAuditError(
            f"{name}: dépassement de capacité exponentielle."
        ) from exc

    if not isfinite(result) or result <= 0.0:
        raise IntermodalAuditError(
            f"{name}: résultat exponentiel nul ou non fini."
        )

    return result


def _logsumexp(values: Sequence[float]) -> float:
    """
    Calcul stable de log(sum(exp(values))).

    Les valeurs -inf représentent les cellules hors support.
    Les valeurs NaN et +inf sont refusées.
    """

    if not values:
        raise IntermodalAuditError(
            "logsumexp: séquence vide."
        )

    for value in values:
        if value != float("-inf") and not isfinite(value):
            raise IntermodalAuditError(
                "logsumexp: valeur non finie invalide."
            )

    finite_values = [
        value for value in values
        if value != float("-inf")
    ]

    if not finite_values:
        return float("-inf")

    maximum = max(finite_values)

    total = sum(
        exp(value - maximum)
        for value in finite_values
        if value != float("-inf")
    )

    if total <= 0.0 or not isfinite(total):
        raise IntermodalAuditError(
            "logsumexp: somme numérique invalide."
        )

    return maximum + log(total)


# ============================================================
# VALIDATION DES DENSITÉS
# ============================================================

def validate_probability_density(
    density: Sequence[float],
    cell_volumes: Sequence[float],
    name: str,
) -> tuple[float, ...]:
    """
    Vérifie la normalisation :

        sum(density[i] * cell_volumes[i]) = 1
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
    Calcule l'affinité géométrique V/A/K et le volume effectif.

    Support commun :
        P_V[i] > 0 et P_A[i] > 0 et P_K[i] > 0

    Affinité :
        Z = sum((P_V * P_A * P_K)**(1/3) * deltaV)

    Volume effectif :
        V_eff = 1 / sum(q[i]**2 * deltaV[i])

    Le calcul du volume effectif utilise directement
    les logarithmes de q afin d'éviter un sous-débordement
    intermédiaire lors de la mise au carré des densités.

    Si l'affinité est mathématiquement positive mais
    non représentable en float, une erreur explicite
    est levée plutôt que de retourner une fausse absence
    de recouvrement.
    """

    visual_raw = _validate_vector(
        visual_density,
        "visual_density",
    )

    auditory_raw = _validate_vector(
        auditory_density,
        "auditory_density",
    )

    kinesthetic_raw = _validate_vector(
        kinesthetic_density,
        "kinesthetic_density",
    )

    if not (
        len(visual_raw)
        == len(auditory_raw)
        == len(kinesthetic_raw)
    ):
        raise IntermodalAuditError(
            "Les trois modalités doivent utiliser "
            "le même nombre de cellules."
        )

    volumes = _validate_cell_volumes(
        cell_volumes,
        len(visual_raw),
    )

    visual = validate_probability_density(
        visual_raw,
        volumes,
        "visual_density",
    )

    auditory = validate_probability_density(
        auditory_raw,
        volumes,
        "auditory_density",
    )

    kinesthetic = validate_probability_density(
        kinesthetic_raw,
        volumes,
        "kinesthetic_density",
    )

    log_geometric: list[float] = []

    for v, a, k in zip(visual, auditory, kinesthetic):
        if v == 0.0 or a == 0.0 or k == 0.0:
            log_geometric.append(float("-inf"))
        else:
            log_geometric.append(
                (log(v) + log(a) + log(k)) / 3.0
            )

    support_indices = [
        index
        for index, value in enumerate(log_geometric)
        if value != float("-inf")
    ]

    if not support_indices:
        return ConvergenceResult(
            affinity=0.0,
            normalized_density=tuple(
                0.0 for _ in visual
            ),
            effective_volume=None,
            overlap_detected=False,
        )

    log_weighted_terms = [
        log_geometric[index] + log(volumes[index])
        for index in support_indices
    ]

    log_affinity = _logsumexp(log_weighted_terms)

    try:
        affinity = exp(log_affinity)
    except OverflowError as exc:
        raise IntermodalAuditError(
            "Affinité intermodale hors capacité numérique."
        ) from exc

    if not isfinite(affinity) or affinity <= 0.0:
        raise IntermodalAuditError(
            "Affinité positive mais non représentable en float."
        )

    # Calcul de log(q[i]) sans dépendre de la représentation
    # intermédiaire de q[i].
    log_normalized: list[float] = []

    for value in log_geometric:
        if value == float("-inf"):
            log_normalized.append(float("-inf"))
        else:
            log_normalized.append(value - log_affinity)

    normalized: list[float] = []

    for value in log_normalized:
        if value == float("-inf"):
            normalized.append(0.0)
        else:
            try:
                normalized.append(exp(value))
            except OverflowError as exc:
                raise IntermodalAuditError(
                    "Densité normalisée hors capacité numérique."
                ) from exc

    # Calcul direct de log(integrale(q**2)).
    # Évite log(0) lorsqu'une valeur q sous-déborde en float.
    log_squared_terms = [
        2.0 * log_normalized[index] + log(volumes[index])
        for index in support_indices
    ]

    log_squared_integral = _logsumexp(
        log_squared_terms
    )

    effective_volume = _safe_exp(
        -log_squared_integral,
        "effective_volume_exponent",
    )

    return ConvergenceResult(
        affinity=affinity,
        normalized_density=tuple(normalized),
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
    Gain absolu :
        G_abs = R_VAK - R_max

    Gain relatif :
        G_rel = (R_VAK - R_max) / R_max

    Les réponses doivent être exprimées dans une unité
    commune et être non négatives.
    """

    values = tuple(
        _as_finite_float(value, "response")
        for value in (
            visual_response,
            auditory_response,
            kinesthetic_response,
            multisensory_response,
        )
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

    if not isfinite(relative_gain):
        raise IntermodalAuditError(
            "Gain relatif non représentable."
        )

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
    Calcule :

        P(C=1 | D) =
            P(D | C=1) P(C=1)
            -----------------------------------------
            P(D | C=1)P(C=1) + P(D | C=2)P(C=2)

    Les vraisemblances sont fournies par le protocole
    ou le modèle expérimental.
    """

    prior = _as_finite_float(
        prior_common_cause,
        "prior_common_cause",
    )

    likelihood_common = _as_finite_float(
        likelihood_common_cause,
        "likelihood_common_cause",
    )

    likelihood_separate = _as_finite_float(
        likelihood_separate_causes,
        "likelihood_separate_causes",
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

    if denominator <= 0.0 or not isfinite(denominator):
        raise IntermodalAuditError(
            "Impossible de calculer le posterior : "
            "les vraisemblances pondérées sont nulles "
            "ou non représentables."
        )

    posterior_common = numerator / denominator

    if not isfinite(posterior_common):
        raise IntermodalAuditError(
            "Posterior causal non représentable."
        )

    posterior_common = min(1.0, max(0.0, posterior_common))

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
    et gain multisensoriel relatif.

    Une pente négative est compatible avec une tendance
    inverse dans les conditions observées.

    La pente et la corrélation décrivent une association
    statistique, sans démontrer un mécanisme causal.
    """

    x = _validate_vector(
        unimodal_effectiveness,
        "unimodal_effectiveness",
    )

    y = tuple(
        _as_finite_float(value, f"relative_gains[{index}]")
        for index, value in enumerate(relative_gains)
    )

    if len(x) != len(y) or len(x) < 3:
        raise IntermodalAuditError(
            "Au moins trois conditions appariées sont requises."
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

    if not isfinite(slope) or not isfinite(correlation):
        raise IntermodalAuditError(
            "Statistique d'efficacité inverse non finie."
        )

    # Protection contre les légers dépassements de [-1, 1]
    # dus aux arrondis flottants.
    correlation = min(1.0, max(-1.0, correlation))

    return InverseEffectivenessResult(
        slope=slope,
        correlation=correlation,
        condition_count=len(x),
        inverse_trend=slope < 0.0,
    )


# ============================================================
# GÉOMÉTRIE HCT
# ============================================================

def compute_hct_geometry(
    distance_m: float,
    initial_resolution_m: float,
    gradient_per_m: float,
    initial_scales: Sequence[float],
    contraction_rate_per_m: float,
    dimensions: int = 3,
) -> HCTGeometryResult:
    """
    Reproduit les lois géométriques HCT à gradient constant.

    Résolution :
        h(r) = h0 * exp(k * r)

    Volume de cellule :
        V_cell(r) = h(r) ** dimensions

    Contraction :
        C_H(r) = exp(-lambda * r)

    Échelles :
        s_i(r) = s_i(0) * C_H(r)

    Étendue :
        L_H(r) = sqrt(sum(s_i(r)**2))
    """

    distance = _as_finite_float(
        distance_m,
        "distance_m",
    )

    h0 = _as_finite_float(
        initial_resolution_m,
        "initial_resolution_m",
    )

    gradient = _as_finite_float(
        gradient_per_m,
        "gradient_per_m",
    )

    rate = _as_finite_float(
        contraction_rate_per_m,
        "contraction_rate_per_m",
    )

    if distance < 0.0:
        raise IntermodalAuditError(
            "distance_m doit être non négative."
        )

    if h0 <= 0.0:
        raise IntermodalAuditError(
            "initial_resolution_m doit être positive."
        )

    if rate < 0.0:
        raise IntermodalAuditError(
            "contraction_rate_per_m doit être non négatif."
        )

    if isinstance(dimensions, bool) or not isinstance(dimensions, int):
        raise IntermodalAuditError(
            "dimensions doit être un entier positif."
        )

    if dimensions <= 0:
        raise IntermodalAuditError(
            "dimensions doit être un entier positif."
        )

    scales = _validate_positive_vector(
        initial_scales,
        "initial_scales",
    )

    resolution = h0 * _safe_exp(
        gradient * distance,
        "telemetry_exponent",
    )

    if not isfinite(resolution) or resolution <= 0.0:
        raise IntermodalAuditError(
            "Résolution télémétrique invalide."
        )

    try:
        cell_volume = resolution ** dimensions
    except OverflowError as exc:
        raise IntermodalAuditError(
            "Volume de cellule hors capacité numérique."
        ) from exc

    if not isfinite(cell_volume) or cell_volume <= 0.0:
        raise IntermodalAuditError(
            "Volume de cellule nul ou non fini."
        )

    contraction_factor = _safe_exp(
        -rate * distance,
        "contraction_exponent",
    )

    contracted_scales = tuple(
        scale * contraction_factor
        for scale in scales
    )

    if any(
        not isfinite(scale) or scale <= 0.0
        for scale in contracted_scales
    ):
        raise IntermodalAuditError(
            "Échelle contractée invalide."
        )

    try:
        squared_extent = sum(
            scale ** 2 for scale in contracted_scales
        )
        structure_extent = sqrt(squared_extent)
    except OverflowError as exc:
        raise IntermodalAuditError(
            "Étendue structurelle hors capacité numérique."
        ) from exc

    if not isfinite(structure_extent) or structure_extent <= 0.0:
        raise IntermodalAuditError(
            "Étendue structurelle invalide."
        )

    return HCTGeometryResult(
        distance_m=distance,
        resolution_m=resolution,
        cell_volume=cell_volume,
        contraction_factor=contraction_factor,
        contracted_scales=contracted_scales,
        structure_extent=structure_extent,
    )


# ============================================================
# DÉRIVÉES LOGARITHMIQUES DISCRÈTES
# ============================================================

def _logarithmic_slopes(
    distances: tuple[float, ...],
    values: tuple[float, ...],
    name: str,
) -> tuple[float, ...]:
    """
    Dérivée logarithmique discrète :

        [ln(y[i+1]) - ln(y[i])] / [r[i+1] - r[i]]

    Unité : m^-1 lorsque r est exprimé en mètres.
    """

    slopes: list[float] = []

    for index in range(len(distances) - 1):
        delta_r = distances[index + 1] - distances[index]

        if delta_r <= 0.0:
            raise IntermodalAuditError(
                "Les distances doivent être strictement croissantes."
            )

        slope = (
            log(values[index + 1]) - log(values[index])
        ) / delta_r

        if not isfinite(slope):
            raise IntermodalAuditError(
                f"{name}: dérivée logarithmique non finie."
            )

        slopes.append(slope)

    return tuple(slopes)


def _opposite_trends(
    first: float,
    second: float,
) -> bool:
    """
    Détecte exclusivement des signes strictement opposés.

    Positif / négatif : divergence.
    Négatif / positif : divergence.
    Zéro / positif ou zéro / négatif : pas de divergence.
    """

    return (
        (first < 0.0 and second > 0.0)
        or (first > 0.0 and second < 0.0)
    )


# ============================================================
# AUDIT CROISÉ HCT / VAK
# ============================================================

def audit_hct_vak_coupling(
    distances_m: Sequence[float],
    effective_volumes: Sequence[float],
    hct_cell_volumes: Sequence[float],
    contraction_factors: Sequence[float],
) -> HCTVAKCouplingResult:
    """
    Compare les évolutions logarithmiques VAK et HCT.

    Entrées :
        distances_m :
            distances en mètres, strictement croissantes.

        effective_volumes :
            volumes effectifs VAK strictement positifs.

        hct_cell_volumes :
            volumes cellulaires HCT strictement positifs.

        contraction_factors :
            facteurs de contraction HCT strictement positifs.

    Sorties :
        vak_log_slopes :
            d ln(V_eff) / dr

        cell_log_slopes :
            d ln(V_cell) / dr

        contraction_log_slopes :
            d ln(C_H) / dr

        vak_cell_divergence :
            divergence stricte des signes VAK / volume HCT.

        vak_contraction_divergence :
            divergence stricte des signes VAK / contraction HCT.

    Une divergence indique seulement des tendances
    numériques opposées. Elle ne démontre pas une
    relation causale ou une réfutation physique.
    """

    distances = tuple(
        _as_finite_float(value, f"distances_m[{index}]")
        for index, value in enumerate(distances_m)
    )

    if len(distances) < 2:
        raise IntermodalAuditError(
            "Au moins deux distances sont requises."
        )

    if any(value < 0.0 for value in distances):
        raise IntermodalAuditError(
            "Les distances doivent être non négatives."
        )

    if any(
        distances[index + 1] <= distances[index]
        for index in range(len(distances) - 1)
    ):
        raise IntermodalAuditError(
            "Les distances doivent être strictement croissantes."
        )

    effective = _validate_positive_vector(
        effective_volumes,
        "effective_volumes",
    )

    cell_volumes = _validate_positive_vector(
        hct_cell_volumes,
        "hct_cell_volumes",
    )

    contractions = _validate_positive_vector(
        contraction_factors,
        "contraction_factors",
    )

    expected_length = len(distances)

    if not (
        len(effective)
        == len(cell_volumes)
        == len(contractions)
        == expected_length
    ):
        raise IntermodalAuditError(
            "Les quatre séries doivent avoir la même longueur."
        )

    vak_slopes = _logarithmic_slopes(
        distances,
        effective,
        "effective_volumes",
    )

    cell_slopes = _logarithmic_slopes(
        distances,
        cell_volumes,
        "hct_cell_volumes",
    )

    contraction_slopes = _logarithmic_slopes(
        distances,
        contractions,
        "contraction_factors",
    )

    vak_cell_divergence = tuple(
        _opposite_trends(vak, cell)
        for vak, cell in zip(vak_slopes, cell_slopes)
    )

    vak_contraction_divergence = tuple(
        _opposite_trends(vak, contraction)
        for vak, contraction in zip(
            vak_slopes,
            contraction_slopes,
        )
    )

    return HCTVAKCouplingResult(
        distances_m=distances,
        effective_volumes=effective,
        hct_cell_volumes=cell_volumes,
        contraction_factors=contractions,
        vak_log_slopes=vak_slopes,
        cell_log_slopes=cell_slopes,
        contraction_log_slopes=contraction_slopes,
        vak_cell_divergence=vak_cell_divergence,
        vak_contraction_divergence=vak_contraction_divergence,
        sample_count=expected_length,
        interval_count=expected_length - 1,
    )


# ============================================================
# TESTS UNITAIRES : CONVERGENCE V/A/K
# ============================================================

class TestIntermodalConvergence(unittest.TestCase):

    def test_01_identical_distributions(self):
        volumes = (1.0, 1.0, 1.0)
        density = (0.5, 0.3, 0.2)

        result = compute_intermodal_convergence(
            density, density, density, volumes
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
            density, density, density, volumes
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
        original = compute_intermodal_convergence(
            (0.001,),
            (0.001,),
            (0.001,),
            (1000.0,),
        )

        subdivided = compute_intermodal_convergence(
            (0.001, 0.001),
            (0.001, 0.001),
            (0.001, 0.001),
            (500.0, 500.0),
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
        result = compute_intermodal_convergence(
            (0.5, 0.5),
            (0.5, 0.5),
            (0.5, 0.5),
            (1.0, 1.0),
        )

        self.assertGreater(result.effective_volume, 0.0)

    def test_22_tiny_positive_overlap_is_detected(self):
        result = compute_intermodal_convergence(
            (1.0, 1e-12),
            (1e-12, 1.0),
            (1e-12, 1.0),
            (1.0, 1.0),
        )

        self.assertTrue(result.overlap_detected)
        self.assertGreater(result.affinity, 0.0)
        self.assertIsNotNone(result.effective_volume)


# ============================================================
# TESTS UNITAIRES : GAIN MULTISENSORIEL
# ============================================================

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


# ============================================================
# TESTS UNITAIRES : INFÉRENCE CAUSALE
# ============================================================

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


# ============================================================
# TESTS UNITAIRES : EFFICACITÉ INVERSE
# ============================================================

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
# TESTS UNITAIRES : GÉOMÉTRIE HCT
# ============================================================

class TestHCTGeometry(unittest.TestCase):

    def test_23_zero_distance_preserves_initial_state(self):
        result = compute_hct_geometry(
            distance_m=0.0,
            initial_resolution_m=0.01,
            gradient_per_m=0.2,
            initial_scales=(1.0, 2.0, 2.0),
            contraction_rate_per_m=0.5,
        )

        self.assertAlmostEqual(result.resolution_m, 0.01)
        self.assertAlmostEqual(result.cell_volume, 1e-6)
        self.assertAlmostEqual(result.contraction_factor, 1.0)

        self.assertEqual(
            result.contracted_scales,
            (1.0, 2.0, 2.0),
        )

        self.assertAlmostEqual(result.structure_extent, 3.0)

    def test_24_constant_gradient_resolution(self):
        result = compute_hct_geometry(
            distance_m=2.0,
            initial_resolution_m=1.0,
            gradient_per_m=0.5,
            initial_scales=(1.0,),
            contraction_rate_per_m=0.0,
        )

        self.assertAlmostEqual(
            result.resolution_m,
            exp(1.0),
        )

        self.assertAlmostEqual(
            result.cell_volume,
            exp(3.0),
        )

    def test_25_structural_contraction(self):
        result = compute_hct_geometry(
            distance_m=2.0,
            initial_resolution_m=1.0,
            gradient_per_m=0.0,
            initial_scales=(2.0, 1.0),
            contraction_rate_per_m=0.5,
        )

        self.assertAlmostEqual(
            result.contraction_factor,
            exp(-1.0),
        )

        self.assertAlmostEqual(
            result.contracted_scales[0],
            2.0 * exp(-1.0),
        )

    def test_26_negative_distance_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            compute_hct_geometry(
                -1.0, 1.0, 0.0, (1.0,), 0.5
            )

    def test_27_negative_contraction_rate_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            compute_hct_geometry(
                1.0, 1.0, 0.0, (1.0,), -0.5
            )


# ============================================================
# TESTS UNITAIRES : COUPLAGE HCT / VAK
# ============================================================

class TestHCTVAKCoupling(unittest.TestCase):

    def test_28_matching_increasing_trends(self):
        result = audit_hct_vak_coupling(
            distances_m=(0.0, 1.0, 2.0),
            effective_volumes=(1.0, 2.0, 4.0),
            hct_cell_volumes=(1.0, 2.0, 4.0),
            contraction_factors=(1.0, 0.8, 0.64),
        )

        self.assertEqual(result.sample_count, 3)
        self.assertEqual(result.interval_count, 2)

        self.assertAlmostEqual(
            result.vak_log_slopes[0],
            log(2.0),
        )

        self.assertTrue(
            all(not value for value in result.vak_cell_divergence)
        )

        self.assertTrue(
            all(result.vak_contraction_divergence)
        )

    def test_29_opposite_vak_cell_trends(self):
        result = audit_hct_vak_coupling(
            distances_m=(0.0, 1.0, 2.0),
            effective_volumes=(4.0, 2.0, 1.0),
            hct_cell_volumes=(1.0, 2.0, 4.0),
            contraction_factors=(1.0, 0.8, 0.64),
        )

        self.assertTrue(
            all(result.vak_cell_divergence)
        )

    def test_30_equal_series_have_zero_log_slopes(self):
        result = audit_hct_vak_coupling(
            distances_m=(0.0, 1.0, 2.0),
            effective_volumes=(2.0, 2.0, 2.0),
            hct_cell_volumes=(3.0, 3.0, 3.0),
            contraction_factors=(1.0, 1.0, 1.0),
        )

        self.assertEqual(
            result.vak_log_slopes,
            (0.0, 0.0),
        )

        self.assertEqual(
            result.cell_log_slopes,
            (0.0, 0.0),
        )

        self.assertEqual(
            result.contraction_log_slopes,
            (0.0, 0.0),
        )

        self.assertFalse(any(result.vak_cell_divergence))
        self.assertFalse(any(result.vak_contraction_divergence))

    def test_31_mismatched_series_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            audit_hct_vak_coupling(
                (0.0, 1.0),
                (1.0, 2.0),
                (1.0,),
                (1.0, 0.8),
            )

    def test_32_non_increasing_distances_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            audit_hct_vak_coupling(
                (0.0, 1.0, 1.0),
                (1.0, 2.0, 3.0),
                (1.0, 2.0, 3.0),
                (1.0, 0.8, 0.6),
            )

    def test_33_zero_effective_volume_rejected(self):
        with self.assertRaises(IntermodalAuditError):
            audit_hct_vak_coupling(
                (0.0, 1.0),
                (1.0, 0.0),
                (1.0, 2.0),
                (1.0, 0.8),
            )


# ============================================================
# EXÉCUTION AUTONOME
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
