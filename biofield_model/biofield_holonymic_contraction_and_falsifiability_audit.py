
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD — HCT/EHC, volumétrie et falsifiabilité.

Révision candidate autonome.
Ne modifie aucun autre fichier.

Les résultats sont des résultats opérationnels du code.
Ils ne constituent pas une validation biologique, clinique,
neuronale ou ontologique.

IMPORTANT :
- is_falsified désigne ici un critère opérationnel non atteint.
- Cela ne signifie pas que l'hypothèse scientifique est réfutée.
- La persistance calculée porte sur H0 et H1 du complexe
  Vietoris-Rips jusqu'aux triangles.
- La signature holonymique décrit la structure combinatoire,
  pas les coordonnées géométriques.
"""

from __future__ import annotations

import hashlib
import json
import math
import unittest

from dataclasses import dataclass
from typing import Sequence


EPS = 1e-12


# ============================================================
# VALIDATION NUMÉRIQUE
# ============================================================

def _finite(x: float, name: str) -> None:
    try:
        valid = math.isfinite(x)
    except (TypeError, ValueError):
        valid = False

    if not valid:
        raise ValueError(f"{name} doit être un nombre fini")


def _all_finite(values, name: str) -> None:
    for value in values:
        _finite(value, name)


def _nonneg(x: float, name: str) -> None:
    _finite(x, name)

    if x < 0:
        raise ValueError(f"{name} doit être positif ou nul")


def _pos(x: float, name: str) -> None:
    _finite(x, name)

    if x <= 0:
        raise ValueError(f"{name} doit être strictement positif")


def _safe_exp(x: float, name: str = "exposant") -> float:
    _finite(x, name)

    try:
        result = math.exp(x)
    except OverflowError as exc:
        raise ValueError(f"{name} : dépassement numérique") from exc

    _finite(result, name)
    return result


def _same(a, b, name: str) -> None:
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(
            f"{name} : dimensions incompatibles ou séquence vide"
        )


# ============================================================
# HCT / EHC HISTORIQUE
# ============================================================

@dataclass(frozen=True)
class PiecewiseLogGradient:
    segments: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if not self.segments:
            raise ValueError("segments vide")

        for length, gradient in self.segments:
            _pos(length, "longueur")
            _finite(gradient, "gradient")

    @property
    def total_length(self) -> float:
        return sum(length for length, _ in self.segments)

    def integral(self, distance_m: float) -> float:
        _nonneg(distance_m, "distance")

        if distance_m > self.total_length + EPS:
            raise ValueError("distance hors domaine")

        remaining = distance_m
        result = 0.0

        for length, gradient in self.segments:
            covered = min(remaining, length)
            result += covered * gradient
            remaining -= covered

            if remaining <= EPS:
                break

        _finite(result, "intégrale du gradient")
        return result

    def scale(self, distance_m: float) -> float:
        return _safe_exp(self.integral(distance_m))


def telemetry_resolution(
    initial: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
    d: float,
) -> tuple[float, ...]:

    _nonneg(d, "distance")

    if len(initial) != len(gradients):
        raise ValueError("dimensions incompatibles")

    for value in initial:
        _pos(value, "résolution")

    return tuple(
        value * gradient.scale(d)
        for value, gradient in zip(initial, gradients)
    )


def telemetry_cell_volume(
    resolution: Sequence[float],
) -> float:

    if not resolution:
        raise ValueError("résolution vide")

    result = 1.0

    for value in resolution:
        _pos(value, "résolution")
        result *= value

    _pos(result, "volume de cellule")
    return result


def contracted_scales(
    initial: Sequence[float],
    rates: Sequence[float],
    d: float,
) -> tuple[float, ...]:

    _nonneg(d, "distance")

    if len(initial) != len(rates):
        raise ValueError("dimensions incompatibles")

    result = []

    for value, rate in zip(initial, rates):
        _pos(value, "étendue")
        _finite(rate, "taux")

        factor = _safe_exp(-rate * d)
        result.append(value * factor)

    _all_finite(result, "échelle contractée")
    return tuple(result)


# ============================================================
# GRAPHE HOLONYMIQUE
# ============================================================

@dataclass(frozen=True)
class HolonymicGraph:
    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    labels: tuple[tuple[str, str], ...]
    coordinates: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self):

        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("nœuds dupliqués")

        if any(not isinstance(node, str) for node in self.nodes):
            raise ValueError("les nœuds doivent être des chaînes")

        node_set = set(self.nodes)

        for edge in self.edges:
            if len(edge) != 2:
                raise ValueError("arête invalide")

            a, b = edge

            if a not in node_set or b not in node_set:
                raise ValueError("arête reliée à un nœud absent")

        if any(len(label) != 2 for label in self.labels):
            raise ValueError("label invalide")

        if len({a for a, _ in self.labels}) != len(self.labels):
            raise ValueError("labels dupliqués")

        if any(a not in node_set for a, _ in self.labels):
            raise ValueError("label associé à un nœud absent")

        if self.coordinates:

            if len(self.coordinates) != len(self.nodes):
                raise ValueError("coordonnées incompatibles")

            dimension = len(self.coordinates[0])

            if dimension == 0:
                raise ValueError("dimension géométrique nulle")

            if any(
                len(point) != dimension
                for point in self.coordinates
            ):
                raise ValueError("dimensions géométriques incohérentes")

            for point in self.coordinates:
                _all_finite(point, "coordonnée")

    def canonical_payload(self) -> dict:
        """
        Signature combinatoire :
        les coordonnées ne sont volontairement pas incluses.
        """

        return {
            "nodes": sorted(self.nodes),
            "edges": sorted(map(list, self.edges)),
            "labels": sorted(map(list, self.labels)),
        }

    def signature(self) -> str:
        payload = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def contract_graph_barycentric(
    graph: HolonymicGraph,
    rates: Sequence[float],
    d: float,
) -> HolonymicGraph:

    _nonneg(d, "distance")
    _all_finite(rates, "taux")

    if not graph.coordinates:
        if rates:
            raise ValueError(
                "taux fournis pour un graphe sans coordonnées"
            )
        return graph

    dimension = len(graph.coordinates[0])

    if len(rates) != dimension:
        raise ValueError("taux incompatibles avec la dimension")

    barycenter = [
        sum(point[k] for point in graph.coordinates)
        / len(graph.coordinates)
        for k in range(dimension)
    ]

    factors = [
        _safe_exp(-rate * d)
        for rate in rates
    ]

    coordinates = tuple(
        tuple(
            barycenter[k]
            + (point[k] - barycenter[k]) * factors[k]
            for k in range(dimension)
        )
        for point in graph.coordinates
    )

    return HolonymicGraph(
        graph.nodes,
        graph.edges,
        graph.labels,
        coordinates,
    )


# ============================================================
# DOMAINES RADIAUX ET ÉNERGIES
# ============================================================

@dataclass(frozen=True)
class RadialDomain:
    start_m: float
    end_m: float

    def __post_init__(self):
        _nonneg(self.start_m, "début")
        _nonneg(self.end_m, "fin")

        if self.end_m < self.start_m:
            raise ValueError("domaine inversé")


def radial_overlap_length(
    a: RadialDomain,
    b: RadialDomain,
) -> float:

    return max(
        0.0,
        min(a.end_m, b.end_m)
        - max(a.start_m, b.start_m),
    )


def latent_availability(
    depth_m: float,
    decay_rate_per_m: float,
) -> float:

    _nonneg(depth_m, "profondeur")
    _nonneg(decay_rate_per_m, "taux")

    return _safe_exp(-decay_rate_per_m * depth_m)


def formation_energy(
    depth_m: float,
    base_energy_j: float,
    cost_j_per_m: float,
) -> float:

    _nonneg(depth_m, "profondeur")
    _nonneg(base_energy_j, "énergie")
    _nonneg(cost_j_per_m, "coût")

    result = base_energy_j + cost_j_per_m * depth_m

    _nonneg(result, "énergie de formation")
    return result


def reactivation_energy(
    depth_m: float,
    base: float,
    reconstruction: float,
    learning_rate: float,
    repetitions: float,
) -> float:
    """
    Modèle phénoménologique de réactivation.

    La profondeur est validée mais n'intervient pas dans cette
    relation particulière. Aucun couplage profondeur-énergie
    n'est introduit sans paramètre ou hypothèse supplémentaire.

    E = base + reconstruction / (1 + learning_rate * repetitions)
    """

    for value, name in [
        (depth_m, "profondeur"),
        (base, "base"),
        (reconstruction, "reconstruction"),
        (learning_rate, "apprentissage"),
        (repetitions, "répétitions"),
    ]:
        _nonneg(value, name)

    denominator = 1.0 + learning_rate * repetitions

    _pos(denominator, "dénominateur")

    result = base + reconstruction / denominator

    _nonneg(result, "énergie de réactivation")
    return result


# ============================================================
# VOLUMÉTRIE INTERMODALE
# ============================================================

@dataclass(frozen=True)
class IntermodalVolumetryResult:
    support_volume_m3: float
    effective_volume_m3: float
    overlap_volume_m3: float
    delta_v_kick_m3: float | None
    spatial_overlap_l1: float
    mutual_information_bits: float


def effective_volume(
    amplitudes: Sequence[float],
    voxel_volume_m3: float,
) -> float:
    """
    Volume effectif :

        V_eff = V_voxel / sum(p_i²)

        p_i = |a_i| / sum(|a_j|)

    La normalisation préalable par l'amplitude maximale
    évite les pertes de précision pour les signaux très petits
    ou très grands.

    Le résultat est invariant à une multiplication globale
    non nulle des amplitudes.
    """

    _pos(voxel_volume_m3, "volume voxel")

    if not amplitudes:
        raise ValueError("amplitudes vides")

    _all_finite(amplitudes, "amplitude")

    scale = max(abs(value) for value in amplitudes)

    if scale == 0:
        return 0.0

    normalized = [
        abs(value) / scale
        for value in amplitudes
    ]

    total = sum(normalized)

    probabilities = [
        value / total
        for value in normalized
    ]

    concentration = sum(
        probability ** 2
        for probability in probabilities
    )

    _pos(concentration, "concentration")

    result = voxel_volume_m3 / concentration

    _pos(result, "volume effectif")
    return result


def _support(
    amplitudes: Sequence[float],
    threshold: float,
) -> list[bool]:

    return [
        abs(value) > threshold
        for value in amplitudes
    ]


def _volume(
    mask: Sequence[bool],
    voxel_volume_m3: float,
) -> float:

    return sum(mask) * voxel_volume_m3


def audit_intermodal_volumetry(
    visual,
    auditory,
    voxel_volume_m3,
    theta_vis=0.0,
    theta_aud=0.0,
    pre_kickback=None,
    post_kickback=None,
) -> IntermodalVolumetryResult:
    """
    Comparaison descriptive de deux cartes alignées sur une
    même grille spatiale.

    spatial_overlap_l1 est un coefficient de recouvrement
    d'amplitude normalisé dans [0,1], et non une distance L1.

    L'information mutuelle est calculée sur les supports binaires.
    Elle ne démontre aucune causalité.
    """

    _same(visual, auditory, "modalités")

    _pos(voxel_volume_m3, "volume voxel")
    _nonneg(theta_vis, "seuil visuel")
    _nonneg(theta_aud, "seuil auditif")

    _all_finite(visual, "visuel")
    _all_finite(auditory, "auditif")

    if pre_kickback is not None or post_kickback is not None:

        if pre_kickback is None or post_kickback is None:
            raise ValueError(
                "cartes pré/post requises ensemble"
            )

        _same(pre_kickback, post_kickback, "kickback")
        _same(visual, pre_kickback, "kickback/modalités")

        _all_finite(pre_kickback, "kickback pré")
        _all_finite(post_kickback, "kickback post")

    visual_mask = _support(visual, theta_vis)
    auditory_mask = _support(auditory, theta_aud)

    union = [
        v or a
        for v, a in zip(visual_mask, auditory_mask)
    ]

    overlap = [
        v and a
        for v, a in zip(visual_mask, auditory_mask)
    ]

    total_amplitude = (
        sum(abs(x) for x in visual)
        + sum(abs(x) for x in auditory)
    )

    common_amplitude = sum(
        min(abs(v), abs(a))
        for v, a in zip(visual, auditory)
    )

    coefficient = (
        2.0 * common_amplitude / total_amplitude
        if total_amplitude > 0
        else 0.0
    )

    coefficient = min(1.0, max(0.0, coefficient))

    # Information mutuelle discrète 2x2.
    table = [[0, 0], [0, 0]]

    for v, a in zip(visual_mask, auditory_mask):
        table[int(v)][int(a)] += 1

    n = len(visual_mask)
    mutual_information = 0.0

    for i in range(2):
        for j in range(2):

            count = table[i][j]

            if count == 0:
                continue

            p = count / n
            pi = sum(table[i]) / n
            pj = sum(table[k][j] for k in range(2)) / n

            if pi > 0 and pj > 0:
                mutual_information += (
                    p * math.log2(p / (pi * pj))
                )

    delta_kickback = None

    if pre_kickback is not None:

        pre_volume = _volume(
            [abs(x) > 0 for x in pre_kickback],
            voxel_volume_m3,
        )

        post_volume = _volume(
            [abs(x) > 0 for x in post_kickback],
            voxel_volume_m3,
        )

        delta_kickback = post_volume - pre_volume

    result = IntermodalVolumetryResult(
        support_volume_m3=_volume(union, voxel_volume_m3),

        effective_volume_m3=(
            effective_volume(visual, voxel_volume_m3)
            + effective_volume(auditory, voxel_volume_m3)
        ) / 2.0,

        overlap_volume_m3=_volume(overlap, voxel_volume_m3),

        delta_v_kick_m3=delta_kickback,

        spatial_overlap_l1=coefficient,

        mutual_information_bits=mutual_information,
    )

    _finite(result.support_volume_m3, "volume support")
    _finite(result.effective_volume_m3, "volume effectif")
    _finite(result.overlap_volume_m3, "volume intersection")
    _finite(result.spatial_overlap_l1, "coefficient")
    _finite(result.mutual_information_bits, "information mutuelle")

    return result


# ============================================================
# Q1 — VOLUME EFFECTIF ET RÉPLICABILITÉ
# ============================================================

@dataclass(frozen=True)
class Q1Result:
    v_measured_m3: float
    null_mean_m3: float
    null_std_m3: float
    z_score: float
    empirical_p_value: float
    icc: float | None
    is_inconclusive: bool
    is_falsified: bool
    verdict: str


def q1_audit(
    signal,
    voxel_volume_m3,
    labels,
    surrogates,
    replicates=None,
    min_icc=0.70,
    z_threshold=2.0,
) -> Q1Result:

    _same(signal, labels, "signal/labels")

    _pos(min_icc, "ICC minimal")
    _pos(z_threshold, "seuil z")

    if len(surrogates) < 2:
        raise ValueError("au moins deux substituts requis")

    for surrogate in surrogates:
        _same(signal, surrogate, "substitut")
        _all_finite(surrogate, "substitut")

    _all_finite(signal, "signal")

    real = effective_volume(signal, voxel_volume_m3)

    null = [
        effective_volume(surrogate, voxel_volume_m3)
        for surrogate in surrogates
    ]

    mean = sum(null) / len(null)

    sd = math.sqrt(
        sum((value - mean) ** 2 for value in null)
        / (len(null) - 1)
    )

    degenerate = sd <= EPS * max(1.0, abs(mean))

    z_score = (
        float("nan")
        if degenerate
        else (real - mean) / sd
    )

    empirical_p = (
        1 + sum(value >= real for value in null)
    ) / (len(null) + 1)

    icc = None

    if replicates is not None:

        if len(replicates) < 2:
            raise ValueError("au moins deux réplicats requis")

        for row in replicates:
            _same(signal, row, "réplicat")
            _all_finite(row, "réplicat")

        icc = compute_icc_2_1(replicates)

    inconclusive = True
    criterion_not_met = False

    if icc is None:

        verdict = "INDETERMINE_REPLICATS_ABSENTS"

    elif degenerate:

        verdict = "INDETERMINE_SUBSTITUTS_SANS_VARIANCE"

    else:

        informative = len(set(labels)) > 1

        inconclusive = False

        criterion_not_met = not (
            abs(z_score) >= z_threshold
            and informative
            and icc >= min_icc
        )

        verdict = (
            "CRITERE_Q1_NON_ATTEINT"
            if criterion_not_met
            else "PERTINENCE_OPERATIONNELLE"
        )

    return Q1Result(
        v_measured_m3=real,
        null_mean_m3=mean,
        null_std_m3=sd,
        z_score=z_score,
        empirical_p_value=empirical_p,
        icc=icc,
        is_inconclusive=inconclusive,
        is_falsified=criterion_not_met,
        verdict=verdict,
    )


def compute_icc_2_1(data) -> float:
    """
    ICC(2,1), modèle à deux facteurs aléatoires,
    accord absolu, mesure individuelle.

    Convention :
    lignes = évaluateurs / réplicats
    colonnes = cibles.
    """

    k = len(data)
    n = len(data[0]) if data else 0

    if k < 2 or n < 2:
        raise ValueError("matrice ICC insuffisante")

    if any(len(row) != n for row in data):
        raise ValueError("matrice ICC irrégulière")

    for row in data:
        _all_finite(row, "réplicat")

    grand_mean = sum(map(sum, data)) / (k * n)

    target_means = [
        sum(data[j][i] for j in range(k)) / k
        for i in range(n)
    ]

    rater_means = [
        sum(row) / n
        for row in data
    ]

    ss_targets = k * sum(
        (value - grand_mean) ** 2
        for value in target_means
    )

    ss_raters = n * sum(
        (value - grand_mean) ** 2
        for value in rater_means
    )

    ss_total = sum(
        (data[j][i] - grand_mean) ** 2
        for j in range(k)
        for i in range(n)
    )

    mse = max(
        0.0,
        ss_total - ss_targets - ss_raters,
    ) / ((n - 1) * (k - 1))

    ms_targets = ss_targets / (n - 1)
    ms_raters = ss_raters / (k - 1)

    denominator = (
        ms_targets
        + (k - 1) * mse
        + (k / n) * (ms_raters - mse)
    )

    if abs(denominator) < EPS:
        return 0.0

    result = (ms_targets - mse) / denominator

    _finite(result, "ICC")
    return result


# ============================================================
# Q2 — RÉSOLUTION MÉTROLOGIQUE
# ============================================================

@dataclass(frozen=True)
class Q2Result:
    radius_m: float
    u_dispersion_m: float
    u_gradient_m: float
    u_instrument_m: float
    u_total_m: float
    is_falsified: bool
    verdict: str


def q2_audit(
    radii,
    threshold_t,
    noise_t,
    gradient_t_per_m,
    nominal_resolution_m,
    cross_session,
) -> Q2Result:

    if len(radii) < 2 or len(cross_session) < 2:
        raise ValueError("mesures insuffisantes")

    for radius in list(radii) + list(cross_session):
        _pos(radius, "rayon")

    for value, name in [
        (threshold_t, "seuil"),
        (noise_t, "bruit"),
        (gradient_t_per_m, "gradient"),
        (nominal_resolution_m, "résolution"),
    ]:
        _pos(value, name)

    mean_radius = sum(radii) / len(radii)

    dispersion = math.sqrt(
        sum((x - mean_radius) ** 2 for x in radii)
        / (len(radii) - 1)
    )

    uncertainty_gradient = noise_t / gradient_t_per_m

    uncertainty_instrument = (
        nominal_resolution_m / math.sqrt(12.0)
    )

    uncertainty_total = math.sqrt(
        dispersion ** 2
        + uncertainty_gradient ** 2
        + uncertainty_instrument ** 2
    )

    cross_mean = sum(cross_session) / len(cross_session)

    relative_error = abs(
        mean_radius - cross_mean
    ) / mean_radius

    snr_db = (
        20.0 * (
            math.log10(threshold_t)
            - math.log10(noise_t)
        )
    )

    criterion_met = (
        snr_db >= 9.54
        and uncertainty_total < 0.25 * mean_radius
        and relative_error <= 0.20
    )

    for value, name in [
        (uncertainty_gradient, "incertitude gradient"),
        (uncertainty_instrument, "incertitude instrument"),
        (uncertainty_total, "incertitude totale"),
    ]:
        _finite(value, name)

    return Q2Result(
        radius_m=mean_radius,
        u_dispersion_m=dispersion,
        u_gradient_m=uncertainty_gradient,
        u_instrument_m=uncertainty_instrument,
        u_total_m=uncertainty_total,
        is_falsified=not criterion_met,
        verdict=(
            "MESURABLE_METROLOGIQUEMENT"
            if criterion_met
            else "CRITERE_Q2_NON_ATTEINT"
        ),
    )


# ============================================================
# Q3 — ASSOCIATION COMPORTEMENTALE
# ============================================================

@dataclass(frozen=True)
class Q3Result:
    r: float
    p_value: float
    delta_aicc: float
    is_inconclusive: bool
    is_falsified: bool
    verdict: str


def q3_audit(vp, reports) -> Q3Result:
    """
    Comparaison descriptive :
    modèle nul avec intercept versus modèle linéaire.

    delta_aicc = AICc_nul - AICc_linéaire.
    Une valeur positive favorise le modèle linéaire.

    La p-value n'est pas calculée.
    """

    _same(vp, reports, "Q3")

    _all_finite(vp, "vp")
    _all_finite(reports, "rapport")

    n = len(vp)

    if n < 6:
        raise ValueError("au moins 6 observations")

    mean_vp = sum(vp) / n
    mean_reports = sum(reports) / n

    covariance = sum(
        (x - mean_vp) * (y - mean_reports)
        for x, y in zip(vp, reports)
    )

    variance_vp = sum(
        (x - mean_vp) ** 2
        for x in vp
    )

    variance_reports = sum(
        (y - mean_reports) ** 2
        for y in reports
    )

    if variance_vp > 0 and variance_reports > 0:
        correlation = covariance / math.sqrt(
            variance_vp * variance_reports
        )
    else:
        correlation = 0.0

    slope = (
        covariance / variance_vp
        if variance_vp > 0
        else 0.0
    )

    predictions = [
        mean_reports + slope * (x - mean_vp)
        for x in vp
    ]

    residual_null = sum(
        (y - mean_reports) ** 2
        for y in reports
    )

    residual_linear = sum(
        (y - prediction) ** 2
        for y, prediction in zip(reports, predictions)
    )

    # AICc gaussien :
    # k=2 pour intercept + variance
    # k=3 pour intercept + pente + variance

    aicc_null = (
        n * math.log(max(residual_null / n, EPS))
        + 4
        + 12 / (n - 3)
    )

    aicc_linear = (
        n * math.log(max(residual_linear / n, EPS))
        + 6
        + 24 / (n - 4)
    )

    delta_aicc = aicc_null - aicc_linear

    _finite(correlation, "corrélation")
    _finite(delta_aicc, "delta AICc")

    return Q3Result(
        r=correlation,
        p_value=float("nan"),
        delta_aicc=delta_aicc,
        is_inconclusive=True,
        is_falsified=False,
        verdict=(
            "ASSOCIATION_COMPORTEMENTALE_NON_CONCLUSIVE_SANS_NEURONAL"
        ),
    )


# ============================================================
# ATTENTION
# ============================================================

def audit_attention(
    state,
    weights,
    gains,
    threshold_actualized=0.05,
    threshold_latent=0.05,
):

    _same(state, weights, "attention")
    _same(state, gains, "attention")

    _nonneg(threshold_actualized, "seuil actualisé")
    _nonneg(threshold_latent, "seuil latent")

    _all_finite(state, "état")
    _all_finite(weights, "poids")
    _all_finite(gains, "gain")

    for weight in weights:
        if not 0 <= weight <= 1:
            raise ValueError("poids hors [0,1]")

    for gain in gains:
        _nonneg(gain, "gain")

    actualized = [
        weight * value
        for weight, value in zip(weights, state)
    ]

    latent = [
        (1.0 - weight) * value
        for weight, value in zip(weights, state)
    ]

    norm_actualized_sq = sum(
        value ** 2
        for value in actualized
    )

    norm_latent_sq = sum(
        value ** 2
        for value in latent
    )

    maintenance_energy = sum(
        gain * value ** 2
        for gain, value in zip(gains, latent)
    )

    return {
        "norm_actualized_sq": norm_actualized_sq,
        "norm_latent_sq": norm_latent_sq,
        "maintenance_model_energy": maintenance_energy,
        "coexisting": (
            norm_actualized_sq > threshold_actualized
            and maintenance_energy > threshold_latent
        ),
    }


# ============================================================
# PERSISTANCE TOPOLOGIQUE H0 / H1
# ============================================================

def persistence_h0_h1(points):
    """
    Persistance Vietoris-Rips sur un nuage de points.

    Simplices inclus :
    - sommets ;
    - arêtes ;
    - triangles.

    Homologie calculée :
    - H0 : composantes connexes ;
    - H1 : cycles.

    Coefficients dans F2.

    H2 n'est pas calculé.
    """

    if not points:
        return {0: [], 1: []}

    dimension = len(points[0])

    if dimension == 0:
        raise ValueError("dimension des coordonnées nulle")

    if any(len(point) != dimension for point in points):
        raise ValueError("coordonnées incohérentes")

    for point in points:
        _all_finite(point, "coordonnée")

    n = len(points)

    if n < 2:
        return {
            0: [(0.0, math.inf)] if n == 1 else [],
            1: [],
        }

    def distance(a, b):
        result = math.sqrt(
            sum(
                (a[k] - b[k]) ** 2
                for k in range(dimension)
            )
        )
        _finite(result, "distance")
        return result

    simplices = []

    # Sommets
    for i in range(n):
        simplices.append(((i,), 0.0))

    # Arêtes
    edge_distances = {}

    for i in range(n):
        for j in range(i + 1, n):
            value = distance(points[i], points[j])
            edge_distances[(i, j)] = value
            simplices.append(((i, j), value))

    # Triangles : filtration de Vietoris-Rips.
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):

                filtration = max(
                    edge_distances[(i, j)],
                    edge_distances[(i, k)],
                    edge_distances[(j, k)],
                )

                simplices.append(
                    ((i, j, k), filtration)
                )

    # Les faces précèdent leurs cofaces.
    simplices.sort(
        key=lambda item: (
            item[1],
            len(item[0]),
            item[0],
        )
    )

    index = {
        simplex: i
        for i, (simplex, _) in enumerate(simplices)
    }

    boundaries = []

    for simplex, _ in simplices:

        if len(simplex) == 1:
            boundaries.append(set())

        elif len(simplex) == 2:

            i, j = simplex

            boundaries.append({
                index[(i,)],
                index[(j,)],
            })

        elif len(simplex) == 3:

            i, j, k = simplex

            boundaries.append({
                index[(i, j)],
                index[(i, k)],
                index[(j, k)],
            })

    # Réduction matricielle sur F2.
    reduced_columns = {}
    pivot_to_column = {}

    births = set()

    for column_index, boundary in enumerate(boundaries):

        column = set(boundary)

        while column:

            pivot = max(column)

            if pivot not in pivot_to_column:

                pivot_to_column[pivot] = column_index
                reduced_columns[column_index] = column
                break

            column ^= reduced_columns[pivot_to_column[pivot]]

        if not column:
            births.add(column_index)

    intervals = {
        0: [],
        1: [],
    }

    # Intervalles finis.
    for birth_index, death_index in pivot_to_column.items():

        homology_dimension = (
            len(simplices[birth_index][0]) - 1
        )

        if homology_dimension not in intervals:
            continue

        birth_time = simplices[birth_index][1]
        death_time = simplices[death_index][1]

        if death_time > birth_time + EPS:

            intervals[homology_dimension].append(
                (birth_time, death_time)
            )

    # Intervalles encore vivants à la fin de la filtration.
    for birth_index in births:

        if birth_index in pivot_to_column:
            continue

        homology_dimension = (
            len(simplices[birth_index][0]) - 1
        )

        if homology_dimension not in intervals:
            continue

        birth_time = simplices[birth_index][1]

        intervals[homology_dimension].append(
            (birth_time, math.inf)
        )

    for homology_dimension in intervals:
        intervals[homology_dimension].sort(
            key=lambda pair: (pair[0], pair[1])
        )

    return intervals


# ============================================================
# TESTS UNITAIRES
# ============================================================

class TestAudit(unittest.TestCase):

    def test_telemetry_resolution(self):

        gradient = PiecewiseLogGradient(
            ((1.0, 0.5), (2.0, 0.25))
        )

        result = telemetry_resolution(
            [2.0],
            [gradient],
            2.0,
        )

        expected = 2.0 * math.exp(0.75)

        self.assertAlmostEqual(result[0], expected)

    def test_telemetry_invalid_distance(self):

        gradient = PiecewiseLogGradient(
            ((1.0, 0.5),)
        )

        with self.assertRaises(ValueError):
            telemetry_resolution([1.0], [gradient], 2.0)

    def test_effective_volume_scale_invariance(self):

        a = effective_volume([1.0, 2.0, 3.0], 1.0)
        b = effective_volume([1e-100, 2e-100, 3e-100], 1.0)

        self.assertAlmostEqual(a, b)

    def test_effective_volume_zero(self):

        self.assertEqual(
            effective_volume([0.0, 0.0], 1.0),
            0.0,
        )

    def test_volumetry(self):

        result = audit_intermodal_volumetry(
            [1, 0, 1],
            [1, 1, 0],
            1.0,
        )

        self.assertEqual(result.overlap_volume_m3, 1.0)

        self.assertGreaterEqual(
            result.spatial_overlap_l1,
            0.0,
        )

        self.assertLessEqual(
            result.spatial_overlap_l1,
            1.0,
        )

    def test_negative_amplitudes(self):

        result = audit_intermodal_volumetry(
            [-1, 0],
            [1, 0],
            1.0,
        )

        self.assertEqual(result.overlap_volume_m3, 1.0)
        self.assertAlmostEqual(result.spatial_overlap_l1, 1.0)

    def test_non_finite_amplitudes(self):

        with self.assertRaises(ValueError):
            audit_intermodal_volumetry(
                [math.nan],
                [1.0],
                1.0,
            )

        with self.assertRaises(ValueError):
            effective_volume(
                [math.inf],
                1.0,
            )

    def test_kickback(self):

        result = audit_intermodal_volumetry(
            [1, 0, 1],
            [0, 1, 0],
            1.0,
            pre_kickback=[1, 0, 0],
            post_kickback=[1, 1, 0],
        )

        self.assertEqual(result.delta_v_kick_m3, 1.0)

    def test_q1_dimensions_and_indeterminate(self):

        result = q1_audit(
            [1, 2],
            1.0,
            [1, 0],
            [[1, 1], [2, 2]],
        )

        self.assertTrue(result.is_inconclusive)
        self.assertFalse(result.is_falsified)

        with self.assertRaises(ValueError):
            q1_audit(
                [1, 2],
                1.0,
                [1, 0],
                [[1, 1, 1], [2, 2, 2]],
            )

    def test_q1_null_without_variance(self):

        result = q1_audit(
            [1, 2],
            1.0,
            [1, 0],
            [[1, 1], [2, 2]],
            replicates=[[1, 2], [1, 2]],
        )

        self.assertEqual(
            result.verdict,
            "INDETERMINE_SUBSTITUTS_SANS_VARIANCE",
        )

    def test_q2_validation(self):

        with self.assertRaises(ValueError):
            q2_audit(
                [0, 1],
                1,
                1,
                1,
                1,
                [1, 1],
            )

    def test_q3_not_falsified(self):

        result = q3_audit(
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 5, 6],
        )

        self.assertFalse(result.is_falsified)
        self.assertTrue(result.is_inconclusive)
        self.assertTrue(math.isnan(result.p_value))
        self.assertGreater(result.delta_aicc, 0)

    def test_attention_bounds(self):

        with self.assertRaises(ValueError):
            audit_attention(
                [1],
                [1.1],
                [1],
            )

    def test_translation_invariance(self):

        graph_a = HolonymicGraph(
            ("a", "b"),
            (("a", "b"),),
            (),
            ((0, 0), (2, 0)),
        )

        graph_b = HolonymicGraph(
            ("a", "b"),
            (("a", "b"),),
            (),
            ((100, 0), (102, 0)),
        )

        result_a = contract_graph_barycentric(
            graph_a,
            (0.5, 0.5),
            1.0,
        )

        result_b = contract_graph_barycentric(
            graph_b,
            (0.5, 0.5),
            1.0,
        )

        distance_a = (
            result_a.coordinates[1][0]
            - result_a.coordinates[0][0]
        )

        distance_b = (
            result_b.coordinates[1][0]
            - result_b.coordinates[0][0]
        )

        self.assertAlmostEqual(distance_a, distance_b)

    def test_signature_ignores_coordinates(self):

        graph_a = HolonymicGraph(
            ("a", "b"),
            (("a", "b"),),
            (),
            ((0, 0), (1, 0)),
        )

        graph_b = HolonymicGraph(
            ("a", "b"),
            (("a", "b"),),
            (),
            ((100, 0), (200, 0)),
        )

        self.assertEqual(
            graph_a.signature(),
            graph_b.signature(),
        )

    def test_square_h0_and_h1(self):

        points = [
            (0, 0),
            (1, 0),
            (1, 1),
            (0, 1),
        ]

        result = persistence_h0_h1(points)

        expected_h0 = (
            [(0.0, 1.0)] * 3
            + [(0.0, math.inf)]
        )

        self.assertEqual(
            sorted(result[0]),
            sorted(expected_h0),
        )

        self.assertEqual(len(result[1]), 1)

        birth, death = result[1][0]

        self.assertAlmostEqual(birth, 1.0)
        self.assertAlmostEqual(death, math.sqrt(2.0))

    def test_regular_hexagon_cycle(self):

        points = [
            (
                math.cos(i * math.pi / 3),
                math.sin(i * math.pi / 3),
            )
            for i in range(6)
        ]

        h1 = persistence_h0_h1(points)[1]

        self.assertEqual(len(h1), 1)

        self.assertAlmostEqual(h1[0][0], 1.0)
        self.assertAlmostEqual(h1[0][1], math.sqrt(3.0))

    def test_single_point(self):

        result = persistence_h0_h1([(0, 0)])

        self.assertEqual(
            result[0],
            [(0.0, math.inf)],
        )

        self.assertEqual(result[1], [])

    def test_empty_persistence(self):

        self.assertEqual(
            persistence_h0_h1([]),
            {0: [], 1: []},
        )


# ============================================================
# EXÉCUTION
# ============================================================

if __name__ == "__main__":

    result = unittest.main(
        verbosity=2,
        exit=False,
    )

    raise SystemExit(
        0 if result.result.wasSuccessful() else 1
    )
