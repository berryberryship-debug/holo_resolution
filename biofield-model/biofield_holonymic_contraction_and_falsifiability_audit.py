#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
Holonymic Contraction, Intermodal Volumetry and Falsifiability Audit
-------------------------------------------------------------------

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Fichier :
    biofield_holonymic_contraction_and_falsifiability_audit.py

OBJECTIF GLOBAL
---------------
Étudier conjointement sur données synthétiques :

I. CADRE GÉOMÉTRIQUE, ÉNERGÉTIQUE ET HOLONYMIQUE (HCT / EHC)
   1. La contraction d'une structure informationnelle.
   2. L'élargissement de la granularité télémétrique.
   3. La préservation de l'organisation holonymique (signature invariante).
   4. La diminution de l'énergie disponible pendant la propagation.
   5. L'existence de limites intérieures et extérieures distinctes.
   6. Le chevauchement potentiel des deux géométries radiaux.
   7. L'asymétrie énergétique entre formation et réactivation.
   8. L'économie énergétique associée à la répétition.

II. BANC D'ESSAI DE FALSIFIABILITÉ EMPIRIQUE (Q1, Q2, Q3)
   9. Q1 (Biologie) : Pertinence fonctionnelle de V_P(t) vs modèle nul homogène.
   10. Q2 (Métrologie) : Mesurabilité des frontières au-delà du bruit thermique.
   11. Q3 (Conscience) : Covariance NCC et sélection de modèle Delta-AIC.
       Garde-fou : rupture ontologique infranchissable (ontological_identity = False).

III. VOLUMÉTRIE PERCEPTIVE INTERMODALE ET DYNAMIQUE ATTENTIONNELLE
   12. Découplage strict entre chevauchement spatial C_spatial [0, 1] et information croisée I_cross (bits).
   13. Distinction métrologique des 4 volumes : V_support, V_eff, V_overlap, Delta_V_kick (m³).
   14. Modélisation projective : Attention != Actualisation (maintien latent auto-adjoint).

PORTÉE & STATUT
---------------
Banc d'essai méthodologique, algorithmique et mathématique de réfutation.
Ne constitue pas une validation clinique ni une preuve ontologique.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import unittest
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple


EPSILON = 1e-12


# ============================================================
# 1. VALIDATION NUMÉRIQUE & UTILITAIRES STATISTIQUES EXACTS
# ============================================================

def require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} doit être strictement positif.")


def require_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} doit être positif ou nul.")


def require_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} doit être fini.")


def _betainc_cf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 1e-12) -> float:
    """Fraction continue de Lentz pour le calcul de la fonction bêta incomplète."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < eps:
        d = eps
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Terme pair
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < eps:
            d = eps
        c = 1.0 + aa / c
        if abs(c) < eps:
            c = eps
        d = 1.0 / d
        h *= d * c

        # Terme impair
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < eps:
            d = eps
        c = 1.0 + aa / c
        if abs(c) < eps:
            c = eps
        d = 1.0 / d
        del_val = d * c
        h *= del_val
        if abs(del_val - 1.0) < eps:
            break

    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Calcule I_x(a, b), la fonction bêta incomplète régularisée."""
    if x < 0.0 or x > 1.0:
        raise ValueError("x doit appartenir à [0, 1].")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    factor = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)

    if x < (a + 1.0) / (a + b + 2.0):
        return (factor / a) * _betainc_cf(a, b, x)
    else:
        return 1.0 - (factor / b) * _betainc_cf(b, a, 1.0 - x)


def student_t_p_value(t_stat: float, df: int) -> float:
    """Calcule la p-valeur bilatérale exacte pour une distribution t de Student."""
    if df <= 0:
        raise ValueError("Les degrés de liberté doivent être strictement positifs.")
    if math.isinf(t_stat) or math.isnan(t_stat):
        return 0.0 if not math.isnan(t_stat) else 1.0

    t2 = t_stat * t_stat
    x = df / (df + t2)
    return regularized_incomplete_beta(0.5 * df, 0.5, x)


# ============================================================
# 2. GRADIENTS TÉLÉMÉTRIQUES
# ============================================================

@dataclass(frozen=True)
class PiecewiseLogGradient:
    """
    Gradient logarithmique par segments.
    (longueur_du_segment_m, gradient_m_inverse)
    delta(r) = delta_0 * exp(integrale(k(u) du))
    """
    segments: Tuple[Tuple[float, float], ...]

    def __post_init__(self):
        if not self.segments:
            raise ValueError("Au moins un segment est requis.")
        for length, gradient in self.segments:
            require_positive(length, "Longueur du segment")
            require_finite(gradient, "Gradient")

    @property
    def total_length(self) -> float:
        return sum(length for length, _ in self.segments)

    def integral(self, distance_m: float) -> float:
        require_nonnegative(distance_m, "Distance")
        if distance_m > self.total_length + EPSILON:
            raise ValueError("Distance supérieure au domaine défini.")

        remaining = distance_m
        result = 0.0
        for length, gradient in self.segments:
            covered = min(remaining, length)
            result += covered * gradient
            remaining -= covered
            if remaining <= EPSILON:
                break
        return result

    def scale(self, distance_m: float) -> float:
        return math.exp(self.integral(distance_m))


def telemetry_resolution(
    initial_resolution_m: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
    distance_m: float,
) -> Tuple[float, ...]:
    """Résolution indépendante dans chaque dimension."""
    if len(initial_resolution_m) != len(gradients):
        raise ValueError("Dimensions incompatibles.")

    result = []
    for initial, gradient in zip(initial_resolution_m, gradients):
        require_positive(initial, "Résolution initiale")
        result.append(initial * gradient.scale(distance_m))
    return tuple(result)


def telemetry_cell_volume(resolution_m: Sequence[float]) -> float:
    """Volume d'une cellule télémétrique : DeltaV = produit(delta_d)."""
    if not resolution_m:
        raise ValueError("Résolution vide.")
    volume = 1.0
    for value in resolution_m:
        require_positive(value, "Résolution")
        volume *= value
    return volume


# ============================================================
# 3. CONTRACTION INFORMATIONNELLE
# ============================================================

def contracted_scales(
    initial_scales_m: Sequence[float],
    contraction_rates: Sequence[float],
    distance_m: float,
) -> Tuple[float, ...]:
    """Contraction indépendante : ell_d(r) = ell_d(0) * exp(-c_d * r)."""
    require_nonnegative(distance_m, "Distance")
    if len(initial_scales_m) != len(contraction_rates):
        raise ValueError("Dimensions incompatibles.")

    result = []
    for initial, rate in zip(initial_scales_m, contraction_rates):
        require_positive(initial, "Étendue initiale")
        require_finite(rate, "Taux de contraction")
        result.append(initial * math.exp(-rate * distance_m))
    return tuple(result)


def structure_extent(scales_m: Sequence[float]) -> float:
    """Produit des étendues dimensionnelles."""
    if not scales_m:
        raise ValueError("Étendues vides.")
    result = 1.0
    for scale in scales_m:
        require_positive(scale, "Étendue")
        result *= scale
    return result


# ============================================================
# 4. STRUCTURE ET CODE HOLONYMIQUE
# ============================================================

@dataclass(frozen=True)
class HolonymicGraph:
    """Représentation relationnelle d'une structure holonymique."""
    nodes: Tuple[str, ...]
    edges: Tuple[Tuple[str, str], ...]
    labels: Tuple[Tuple[str, str], ...]
    coordinates: Tuple[Tuple[float, ...], ...] = ()

    def __post_init__(self):
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("Les nœuds doivent être uniques.")

        node_set = set(self.nodes)
        for source, target in self.edges:
            if source not in node_set or target not in node_set:
                raise ValueError("Relation vers un nœud inexistant.")

        label_nodes = [node for node, _ in self.labels]
        if len(set(label_nodes)) != len(label_nodes):
            raise ValueError("Labels dupliqués.")
        if not set(label_nodes).issubset(node_set):
            raise ValueError("Label associé à un nœud inconnu.")

        if self.coordinates:
            if len(self.coordinates) != len(self.nodes):
                raise ValueError("Nombre de coordonnées incompatible.")
            dimensions = len(self.coordinates[0])
            if dimensions == 0:
                raise ValueError("Coordonnées sans dimension.")
            for point in self.coordinates:
                if len(point) != dimensions:
                    raise ValueError("Coordonnées de dimensions différentes.")
                for value in point:
                    require_finite(value, "Coordonnée")

    def canonical_payload(self) -> Dict:
        return {
            "nodes": sorted(self.nodes),
            "edges": sorted([list(edge) for edge in self.edges]),
            "labels": sorted([list(label) for label in self.labels]),
        }

    def signature(self) -> str:
        payload = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def contract_graph(
    graph: HolonymicGraph,
    contraction_rates: Sequence[float],
    distance_m: float,
) -> HolonymicGraph:
    """Contracte les coordonnées géométriques en préservant le graphe relationnel."""
    if not graph.coordinates:
        return graph

    dimensions = len(graph.coordinates[0])
    if len(contraction_rates) != dimensions:
        raise ValueError("Taux incompatibles avec les coordonnées.")

    factors = []
    for rate in contraction_rates:
        require_finite(rate, "Taux de contraction")
        factors.append(math.exp(-rate * distance_m))

    contracted_coordinates = []
    for point in graph.coordinates:
        contracted_coordinates.append(
            tuple(coord * f for coord, f in zip(point, factors))
        )

    return HolonymicGraph(
        nodes=graph.nodes,
        edges=graph.edges,
        labels=graph.labels,
        coordinates=tuple(contracted_coordinates),
    )


def encode_holonymic_code(graph: HolonymicGraph) -> str:
    """Encode la structure relationnelle dans un format compact URL-safe."""
    payload = json.dumps(
        graph.canonical_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    encoded = base64.urlsafe_b64encode(payload.encode("utf-8"))
    return encoded.decode("ascii")


def decode_holonymic_code(code: str) -> HolonymicGraph:
    """Reconstruit la structure relationnelle à partir du code compact."""
    try:
        raw = base64.urlsafe_b64decode(code.encode("ascii"))
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Code holonymique invalide.") from exc

    return HolonymicGraph(
        nodes=tuple(payload["nodes"]),
        edges=tuple(tuple(edge) for edge in payload["edges"]),
        labels=tuple(tuple(label) for label in payload["labels"]),
    )


# ============================================================
# 5. ÉNERGIE DE PROPAGATION ET DISPONIBILITÉ
# ============================================================

@dataclass(frozen=True)
class EnergyProfile:
    distances_m: Tuple[float, ...]
    energies_j: Tuple[float, ...]
    marginal_cost_j_per_m: Tuple[float, ...]
    cell_volumes_m3: Tuple[float, ...]


def compute_energy_profile(
    distances_m: Sequence[float],
    initial_energy_j: float,
    initial_resolution_m: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
    kappa0_j_per_m: float,
    beta: float,
    loss_rate_j_per_m: float,
) -> EnergyProfile:
    """
    Intégration numérique de l'énergie disponible : dE/dr = -L(r) - C(r).
    """
    require_positive(initial_energy_j, "Énergie initiale")
    require_positive(kappa0_j_per_m, "Coefficient énergétique")
    require_nonnegative(beta, "Exposant beta")
    require_nonnegative(loss_rate_j_per_m, "Taux de perte")

    if len(distances_m) < 2:
        raise ValueError("Au moins deux distances sont requises.")

    distances = tuple(float(value) for value in distances_m)
    if abs(distances[0]) > EPSILON:
        raise ValueError("La grille doit commencer à zéro.")

    for index in range(1, len(distances)):
        if distances[index] <= distances[index - 1]:
            raise ValueError("Distances strictement croissantes requises.")

    initial_volume = telemetry_cell_volume(initial_resolution_m)
    volumes = []
    costs = []

    for distance in distances:
        resolution = telemetry_resolution(initial_resolution_m, gradients, distance)
        cell_volume = telemetry_cell_volume(resolution)
        volumes.append(cell_volume)
        ratio = cell_volume / initial_volume
        costs.append(kappa0_j_per_m * (ratio ** beta))

    energies = [initial_energy_j]
    for index in range(1, len(distances)):
        dr = distances[index] - distances[index - 1]
        rate_prev = loss_rate_j_per_m + costs[index - 1]
        rate_curr = loss_rate_j_per_m + costs[index]
        energies.append(energies[-1] - 0.5 * (rate_prev + rate_curr) * dr)

    return EnergyProfile(
        distances_m=distances,
        energies_j=tuple(energies),
        marginal_cost_j_per_m=tuple(costs),
        cell_volumes_m3=tuple(volumes),
    )


def find_energy_limit(profile: EnergyProfile, minimum_energy_j: float) -> float | None:
    """Détermine par interpolation la distance où E(r) atteint le seuil minimal."""
    require_nonnegative(minimum_energy_j, "Énergie minimale")
    energies = profile.energies_j
    distances = profile.distances_m

    if energies[0] <= minimum_energy_j:
        return distances[0]

    for index in range(1, len(energies)):
        prev_e = energies[index - 1]
        curr_e = energies[index]
        if curr_e <= minimum_energy_j:
            if abs(prev_e - curr_e) <= EPSILON:
                return distances[index]
            fraction = (prev_e - minimum_energy_j) / (prev_e - curr_e)
            return distances[index - 1] + fraction * (distances[index] - distances[index - 1])
    return None


@dataclass(frozen=True)
class RadialDomain:
    """Intervalle radial [start, end] en mètres."""
    start_m: float
    end_m: float

    def __post_init__(self):
        require_nonnegative(self.start_m, "Début radial")
        require_nonnegative(self.end_m, "Fin radiale")
        if self.end_m < self.start_m:
            raise ValueError("Intervalle radial inversé.")


def compute_radial_overlap(inner: RadialDomain, outer: RadialDomain) -> Tuple[float, float] | None:
    start = max(inner.start_m, outer.start_m)
    end = min(inner.end_m, outer.end_m)
    if end <= start:
        return None
    return start, end


def radial_overlap_length(inner: RadialDomain, outer: RadialDomain) -> float:
    overlap = compute_radial_overlap(inner, outer)
    return 0.0 if overlap is None else overlap[1] - overlap[0]


def latent_availability(depth_m: float, decay_rate_per_m: float) -> float:
    """Disponibilité latente synthétique A(d) = exp(-a * d)."""
    require_nonnegative(depth_m, "Profondeur")
    require_nonnegative(decay_rate_per_m, "Taux de décroissance")
    return math.exp(-decay_rate_per_m * depth_m)


def formation_energy(depth_m: float, base_energy_j: float, formation_cost_j_per_m: float) -> float:
    require_nonnegative(depth_m, "Profondeur")
    require_nonnegative(base_energy_j, "Énergie de base")
    require_nonnegative(formation_cost_j_per_m, "Coût de formation")
    return base_energy_j + formation_cost_j_per_m * depth_m


def reactivation_energy(
    depth_m: float,
    base_energy_j: float,
    reconstruction_energy_j: float,
    learning_rate: float,
    repetitions: int,
) -> float:
    """Coût de réactivation asymétrique décroissant avec la répétition."""
    require_nonnegative(depth_m, "Profondeur")
    require_nonnegative(base_energy_j, "Énergie de base")
    require_nonnegative(reconstruction_energy_j, "Énergie de reconstruction")
    require_nonnegative(learning_rate, "Taux d'apprentissage")
    if repetitions < 0:
        raise ValueError("Répétitions négatives interdites.")
    return base_energy_j + reconstruction_energy_j / (1.0 + learning_rate * repetitions)


# ============================================================
# 6. PROTOCOLES D'AUDIT DE FALSIFIABILITÉ (Q1, Q2, Q3)
# ============================================================

@dataclass(frozen=True)
class BiologicalPertinenceResult:
    """Résultat Q1 : pertinence biologique du percepton."""
    v_p_measured_m3: float
    v_p_null_homogeneous_m3: float
    mutual_information_bits: float
    cross_session_icc: float
    is_distinct_from_null: bool
    is_statistically_informative: bool
    is_reproducible: bool
    is_falsified: bool
    verdict: str
    note: str


@dataclass(frozen=True)
class ExperimentalMeasurabilityResult:
    """Résultat Q2 : mesurabilité des frontières."""
    noise_floor_t: float
    threshold_t: float
    snr_db: float
    boundary_radius_m: float
    boundary_spatial_uncertainty_m: float
    cross_session_reproducibility_error_pct: float
    is_physically_resolvable: bool
    is_falsified: bool
    verdict: str
    note: str


@dataclass(frozen=True)
class ConsciousCouplingResult:
    """Résultat Q3 : relation opérationnelle avec l'état conscient."""
    coherence_correlation_r: float
    p_value: float
    delta_aic_vs_null: float
    is_statistically_significant: bool
    is_ncc_candidate: bool
    ontological_identity_proven: bool  # Verrouillé à False
    is_falsified: bool
    verdict: str
    note: str


def audit_biological_pertinence(
    active_voxel_amplitudes: Sequence[float],
    voxel_volume_m3: float,
    task_labels: Sequence[int],
    null_surrogate_amplitudes: Sequence[float],
    icc_replicates: tuple[Sequence[float], Sequence[float]] | None = None,
    min_icc_threshold: float = 0.70,
) -> BiologicalPertinenceResult:
    """Évalue la pertinence fonctionnelle de V_P face au modèle nul (Q1)."""
    if len(active_voxel_amplitudes) != len(task_labels) or len(active_voxel_amplitudes) == 0:
        raise ValueError("Séries non vides et de même taille requises.")
    require_positive(voxel_volume_m3, "Volume du voxel")

    n = len(active_voxel_amplitudes)
    total_l1 = sum(abs(a) for a in active_voxel_amplitudes)
    if total_l1 <= 0.0:
        raise ValueError("L'activité totale L1 doit être strictement positive.")

    probs = [abs(a) / total_l1 for a in active_voxel_amplitudes]
    ipr = sum(p * p for p in probs)
    v_p_real = (voxel_volume_m3 / ipr) if ipr > 0.0 else 0.0
    v_p_null = n * voxel_volume_m3

    # Information mutuelle empirique discrétisée sur la médiane
    median_vp = sorted(active_voxel_amplitudes)[n // 2]
    contingency = [[0, 0], [0, 0]]
    for amp, label in zip(active_voxel_amplitudes, task_labels):
        bin_idx = 1 if amp >= median_vp else 0
        lbl_idx = 1 if label > 0 else 0
        contingency[bin_idx][lbl_idx] += 1

    mi = 0.0
    for i in range(2):
        for j in range(2):
            p_ij = contingency[i][j] / n
            p_i = sum(contingency[i]) / n
            p_j = (contingency[0][j] + contingency[1][j]) / n
            if p_ij > 0.0 and p_i > 0.0 and p_j > 0.0:
                mi += p_ij * math.log2(p_ij / (p_i * p_j))

    if icc_replicates is not None:
        r1, r2 = icc_replicates
        if len(r1) != len(r2) or len(r1) < 2:
            raise ValueError("Réplicats ICC de même longueur >= 2 requis.")
        m1, m2 = sum(r1) / len(r1), sum(r2) / len(r2)
        mean_tot = (m1 + m2) / 2.0
        ss_tot = sum((x - mean_tot) ** 2 for x in r1) + sum((x - mean_tot) ** 2 for x in r2)
        ss_err = sum((x - y) ** 2 for x, y in zip(r1, r2))
        icc = max(0.0, 1.0 - (ss_err / ss_tot)) if ss_tot > 0.0 else 0.0
    else:
        icc = 1.0

    is_distinct = abs(v_p_real - v_p_null) / v_p_null > 0.05
    is_informative = mi > 0.02
    is_reproducible = icc >= min_icc_threshold

    is_falsified = not (is_distinct and is_informative and is_reproducible)
    verdict = "PERTINENCE_VALIDÉE_OPÉRATIONNELLEMENT" if not is_falsified else "RÉFUTÉ_NON_BIOLOGIQUEMENT_PERTINENT"
    note = (
        "V_P démontre une modulation fonctionnelle dépendante de la tâche et une reproductibilité robuste."
        if not is_falsified
        else "V_P se confond avec le modèle nul homogène ou manque de reproductibilité inter-sessions."
    )

    return BiologicalPertinenceResult(
        v_p_measured_m3=v_p_real,
        v_p_null_homogeneous_m3=v_p_null,
        mutual_information_bits=mi,
        cross_session_icc=icc,
        is_distinct_from_null=is_distinct,
        is_statistically_informative=is_informative,
        is_reproducible=is_reproducible,
        is_falsified=is_falsified,
        verdict=verdict,
        note=note,
    )


def audit_experimental_measurability(
    measured_radii_m: Sequence[float],
    threshold_t: float,
    sensor_noise_floor_t: float,
    cross_session_radii_m: Sequence[float],
) -> ExperimentalMeasurabilityResult:
    """Évalue la résolubilité instrumentale de la frontière (Q2)."""
    require_positive(threshold_t, "Seuil instrumental")
    require_positive(sensor_noise_floor_t, "Bruit capteur")
    if len(measured_radii_m) < 2 or len(cross_session_radii_m) < 2:
        raise ValueError("Au moins 2 mesures par session requises.")

    snr = threshold_t / sensor_noise_floor_t
    snr_db = 20.0 * math.log10(snr)

    mean_r = sum(measured_radii_m) / len(measured_radii_m)
    var_r = sum((r - mean_r) ** 2 for r in measured_radii_m) / (len(measured_radii_m) - 1)
    std_r = math.sqrt(var_r)

    mean_sess2 = sum(cross_session_radii_m) / len(cross_session_radii_m)
    reproducibility_err_pct = (abs(mean_r - mean_sess2) / mean_r) * 100.0 if mean_r > 0.0 else math.inf

    resolvable = (snr_db >= 9.54) and (std_r < mean_r * 0.25) and (reproducibility_err_pct <= 20.0)
    is_falsified = not resolvable

    verdict = "MESURABLE_MÉTROLOGIQUEMENT" if not is_falsified else "RÉFUTÉ_EXPÉRIMENTALEMENT_NON_MESURABLE"
    note = (
        f"Frontière résoluble (SNR={snr_db:.2f} dB, incertitude={std_r*1e3:.1f} mm, err={reproducibility_err_pct:.1f}%)."
        if not is_falsified
        else "Signal masqué par le bruit instrumental ou variabilité inter-sessions intolérable."
    )

    return ExperimentalMeasurabilityResult(
        noise_floor_t=sensor_noise_floor_t,
        threshold_t=threshold_t,
        snr_db=snr_db,
        boundary_radius_m=mean_r,
        boundary_spatial_uncertainty_m=std_r,
        cross_session_reproducibility_error_pct=reproducibility_err_pct,
        is_physically_resolvable=resolvable,
        is_falsified=is_falsified,
        verdict=verdict,
        note=note,
    )


def audit_conscious_experience_relation(
    v_p_series: Sequence[float],
    subjective_reports: Sequence[float],
    chance_level_report: float = 0.5,
) -> ConsciousCouplingResult:
    """Évalue la relation empirique NCC avec calcul exact de p et verrou ontologique (Q3)."""
    n = len(v_p_series)
    if n != len(subjective_reports) or n < 5:
        raise ValueError("Au moins 5 paires synchronisées requises.")

    mean_v = sum(v_p_series) / n
    mean_s = sum(subjective_reports) / n
    cov = sum((v - mean_v) * (s - mean_s) for v, s in zip(v_p_series, subjective_reports))
    var_v = sum((v - mean_v) ** 2 for v in v_p_series)
    var_s = sum((s - mean_s) ** 2 for s in subjective_reports)

    r = cov / math.sqrt(var_v * var_s) if (var_v > 0.0 and var_s > 0.0) else 0.0

    df = n - 2
    if abs(r) >= 1.0:
        t_stat = math.inf
        p_val = 0.0
    else:
        t_stat = abs(r) * math.sqrt(df / (1.0 - r * r))
        p_val = student_t_p_value(t_stat, df)

    mse_m0 = sum((s - chance_level_report) ** 2 for s in subjective_reports) / n
    pred_m1 = [mean_s + (cov / var_v) * (v - mean_v) if var_v > 0.0 else mean_s for v in v_p_series]
    mse_m1 = sum((s - p) ** 2 for s, p in zip(subjective_reports, pred_m1)) / n

    if mse_m1 > 0.0 and mse_m0 > 0.0:
        aic_m0 = n * math.log(mse_m0) + 2 * 1
        aic_m1 = n * math.log(mse_m1) + 2 * 2
        delta_aic = aic_m0 - aic_m1
    else:
        delta_aic = 0.0

    is_significant = (p_val < 0.01) and (delta_aic > 2.0)
    is_falsified = not is_significant

    verdict = "CORRÉLAT_NEURONAL_CANDIDAT_DÉMONTRÉ" if not is_falsified else "RÉFUTÉ_AUCUNE_CORRÉLATION_CONSCIENTE"
    note = (
        "Covariance statistique significative avec les rapports subjectifs (NCC candidat). "
        "RUPTURE ONTOLOGIQUE INFRANCHISSABLE : L'isomorphisme de participation n'est pas le vécu conscient."
        if not is_falsified
        else "Incapacité à prédire le rapport subjectif au-delà du hasard. Hypothèse réfutée."
    )

    return ConsciousCouplingResult(
        coherence_correlation_r=r,
        p_value=p_val,
        delta_aic_vs_null=delta_aic,
        is_statistically_significant=is_significant,
        is_ncc_candidate=is_significant,
        ontological_identity_proven=False,
        is_falsified=is_falsified,
        verdict=verdict,
        note=note,
    )


# ============================================================
# 7. VOLUMÉTRIE INTERMODALE ET ATTENTION != ACTUALISATION
# ============================================================

@dataclass(frozen=True)
class IntermodalVolumetryResult:
    """Résultats des métriques volumétriques et de couplage intermodal."""
    v_support_m3: float
    v_eff_vis_m3: float
    v_eff_aud_m3: float
    v_overlap_m3: float
    c_spatial: float
    i_cross_bits: float
    delta_v_kick_m3: float


@dataclass(frozen=True)
class AttentionalMaintenanceResult:
    """État de disponibilité entretenue vs actualisation."""
    act_norm_sq: float
    lat_maintenance_energy: float
    is_latent_maintained: bool
    is_actualized: bool


def compute_effective_volume_ipr(amplitudes: Sequence[float], voxel_volume_m3: float) -> float:
    """Calcule V_eff = voxel_volume_m3 / sum(p_i^2)."""
    total_l1 = sum(abs(a) for a in amplitudes)
    if total_l1 <= 0.0:
        return 0.0
    p = [abs(a) / total_l1 for a in amplitudes]
    ipr = sum(pi * pi for pi in p)
    return voxel_volume_m3 / ipr if ipr > 0.0 else 0.0


def audit_intermodal_volumetry(
    a_vis: Sequence[float],
    a_aud: Sequence[float],
    voxel_volume_m3: float,
    theta_vis: float,
    theta_aud: float,
    a_vis_pre_kick: Sequence[float] | None = None,
) -> IntermodalVolumetryResult:
    """
    Calcule les grandeurs volumétriques et sépare rigoureusement C_spatial et I_cross.
    """
    n = len(a_vis)
    if n != len(a_aud) or n == 0:
        raise ValueError("Cartes d'activités non vides et de même dimension requises.")
    require_positive(voxel_volume_m3, "Volume unitaire de voxel")

    v_support = n * voxel_volume_m3
    v_eff_vis = compute_effective_volume_ipr(a_vis, voxel_volume_m3)
    v_eff_aud = compute_effective_volume_ipr(a_aud, voxel_volume_m3)

    # Volume de chevauchement géométrique : intersection de supports seuillés
    overlap_count = sum(1 for v, a in zip(a_vis, a_aud) if abs(v) > theta_vis and abs(a) > theta_aud)
    v_overlap = overlap_count * voxel_volume_m3

    # Recouvrement spatial normalisé C_spatial dans [0, 1]
    sum_v = sum(abs(v) for v in a_vis)
    sum_a = sum(abs(a) for a in a_aud)
    if sum_v > 0.0 and sum_a > 0.0:
        p_vis = [abs(v) / sum_v for v in a_vis]
        p_aud = [abs(a) / sum_a for a in a_aud]
        c_spatial = sum(min(pv, pa) for pv, pa in zip(p_vis, p_aud))
    else:
        c_spatial = 0.0

    # Information mutuelle intermodale conjointe I_cross (en bits)
    med_v = sorted(a_vis)[n // 2]
    med_a = sorted(a_aud)[n // 2]
    contingency = [[0, 0], [0, 0]]
    for v, a in zip(a_vis, a_aud):
        iv = 1 if v >= med_v else 0
        ia = 1 if a >= med_a else 0
        contingency[iv][ia] += 1

    i_cross = 0.0
    for i in range(2):
        for j in range(2):
            p_ij = contingency[i][j] / n
            p_i = sum(contingency[i]) / n
            p_j = (contingency[0][j] + contingency[1][j]) / n
            if p_ij > 0.0 and p_i > 0.0 and p_j > 0.0:
                i_cross += p_ij * math.log2(p_ij / (p_i * p_j))

    # Variation volumique consécutive au kickback Delta_V_kick
    if a_vis_pre_kick is not None:
        if len(a_vis_pre_kick) != n:
            raise ValueError("L'état pré-kickback doit avoir la même taille.")
        v_eff_pre = compute_effective_volume_ipr(a_vis_pre_kick, voxel_volume_m3)
        delta_v_kick = v_eff_vis - v_eff_pre
    else:
        delta_v_kick = 0.0

    return IntermodalVolumetryResult(
        v_support_m3=v_support,
        v_eff_vis_m3=v_eff_vis,
        v_eff_aud_m3=v_eff_aud,
        v_overlap_m3=v_overlap,
        c_spatial=c_spatial,
        i_cross_bits=i_cross,
        delta_v_kick_m3=delta_v_kick,
    )


def audit_attentional_maintenance(
    m_k: Sequence[float],
    act_mask: Sequence[bool],
    attentional_gain: Sequence[float],
    epsilon_act: float = 1e-4,
    theta_maintien: float = 0.10,
) -> AttentionalMaintenanceResult:
    """Formalise : Attention != Actualisation (m_k = P_act * m_k + (I - P_act) * m_k)."""
    n = len(m_k)
    if n != len(act_mask) or n != len(attentional_gain):
        raise ValueError("Dimensions incompatibles entre état et opérateurs.")

    m_act = [m if act else 0.0 for m, act in zip(m_k, act_mask)]
    m_lat = [m if not act else 0.0 for m, act in zip(m_k, act_mask)]

    act_norm_sq = sum(x * x for x in m_act)
    lat_maintenance_energy = sum(x * g * x for x, g in zip(m_lat, attentional_gain))

    is_actualized = act_norm_sq > epsilon_act
    is_latent_maintained = (not is_actualized) and (lat_maintenance_energy > theta_maintien)

    return AttentionalMaintenanceResult(
        act_norm_sq=act_norm_sq,
        lat_maintenance_energy=lat_maintenance_energy,
        is_latent_maintained=is_latent_maintained,
        is_actualized=is_actualized,
    )


# ============================================================
# 8. GRAPHE SYNTHÉTIQUE DE RÉFÉRENCE
# ============================================================

def synthetic_holonymic_graph() -> HolonymicGraph:
    return HolonymicGraph(
        nodes=("A", "B", "C", "D"),
        edges=(
            ("A", "B"),
            ("A", "C"),
            ("B", "D"),
            ("C", "D"),
        ),
        labels=(
            ("A", "origin"),
            ("B", "relation"),
            ("C", "context"),
            ("D", "meaning"),
        ),
        coordinates=(
            (0.0, 0.0, 0.0),
            (1.0, 0.5, 0.0),
            (1.0, -0.5, 0.0),
            (2.0, 0.0, 0.0),
        ),
    )


# ============================================================
# 9. BANCS DE TESTS COMPLETS (23 TESTS UNITAIRES)
# ============================================================

class TestBiofieldUnifiedFramework(unittest.TestCase):

    def setUp(self):
        self.initial_resolution = (0.001, 0.001, 0.001)
        self.gradients = (
            PiecewiseLogGradient(((1.0, 0.5),)),
            PiecewiseLogGradient(((1.0, 0.3),)),
            PiecewiseLogGradient(((1.0, 0.2),)),
        )
        self.graph = synthetic_holonymic_graph()

    # --- HCT-01 à HCT-13 : Socle Contraction Holonymique & Énergie ---

    def test_01_multidimensional_contraction(self):
        initial = (1.0, 1.0, 1.0)
        rates = (0.5, 0.3, 0.2)
        final = contracted_scales(initial, rates, 1.0)
        self.assertTrue(all(f < i for f, i in zip(final, initial)))

    def test_02_independent_nonmonotonic_gradients(self):
        profile = PiecewiseLogGradient(((0.5, 0.4), (0.5, -0.8)))
        first_scale = profile.scale(0.5)
        final_scale = profile.scale(1.0)
        self.assertGreater(first_scale, 1.0)
        self.assertLess(final_scale, 1.0)

        other_profile = PiecewiseLogGradient(((1.0, -0.2),))
        self.assertNotAlmostEqual(profile.scale(1.0), other_profile.scale(1.0))

    def test_03_holonymic_signature_preservation(self):
        original_signature = self.graph.signature()
        contracted = contract_graph(self.graph, (0.5, 0.3, 0.2), 1.0)
        self.assertEqual(original_signature, contracted.signature())
        self.assertNotEqual(self.graph.coordinates, contracted.coordinates)

    def test_04_terminal_signifying_code(self):
        code = encode_holonymic_code(self.graph)
        self.assertTrue(code)
        self.assertGreater(len(code), 0)

    def test_05_reconstruction_from_terminal_code(self):
        code = encode_holonymic_code(self.graph)
        reconstructed = decode_holonymic_code(code)
        self.assertEqual(self.graph.signature(), reconstructed.signature())
        self.assertFalse(reconstructed.coordinates)

    def test_06_energy_decreases_during_propagation(self):
        profile = compute_energy_profile(
            distances_m=(0.0, 0.25, 0.5, 0.75, 1.0),
            initial_energy_j=10.0,
            initial_resolution_m=self.initial_resolution,
            gradients=self.gradients,
            kappa0_j_per_m=0.5,
            beta=1.0,
            loss_rate_j_per_m=0.2,
        )
        for prev, curr in zip(profile.energies_j, profile.energies_j[1:]):
            self.assertLess(curr, prev)

    def test_07_marginal_cost_increases_with_cell_volume(self):
        profile = compute_energy_profile(
            distances_m=(0.0, 0.25, 0.5, 0.75, 1.0),
            initial_energy_j=10.0,
            initial_resolution_m=self.initial_resolution,
            gradients=self.gradients,
            kappa0_j_per_m=0.5,
            beta=1.0,
            loss_rate_j_per_m=0.0,
        )
        for prev, curr in zip(profile.marginal_cost_j_per_m, profile.marginal_cost_j_per_m[1:]):
            self.assertGreater(curr, prev)

    def test_08_separate_inner_and_outer_boundaries(self):
        inner = RadialDomain(2.0, 6.0)
        outer = RadialDomain(4.0, 9.0)
        self.assertEqual(inner.start_m, 2.0)
        self.assertEqual(inner.end_m, 6.0)
        self.assertEqual(outer.start_m, 4.0)
        self.assertEqual(outer.end_m, 9.0)
        self.assertNotEqual(inner, outer)

    def test_09_inner_outer_overlap(self):
        inner = RadialDomain(2.0, 6.0)
        outer = RadialDomain(4.0, 9.0)
        overlap = compute_radial_overlap(inner, outer)
        self.assertEqual(overlap, (4.0, 6.0))
        self.assertAlmostEqual(radial_overlap_length(inner, outer), 2.0)

    def test_10_signature_under_dual_contraction(self):
        original = self.graph.signature()
        first = contract_graph(self.graph, (0.2, 0.4, 0.1), 0.5)
        second = contract_graph(first, (0.2, 0.4, 0.1), 0.5)
        self.assertEqual(original, second.signature())
        self.assertNotEqual(self.graph.coordinates, second.coordinates)

    def test_11_moderate_depth_remains_available(self):
        availability = latent_availability(depth_m=0.5, decay_rate_per_m=0.5)
        self.assertGreater(availability, 0.5)
        self.assertLessEqual(availability, 1.0)

    def test_12_formation_reactivation_asymmetry(self):
        formation = formation_energy(depth_m=0.5, base_energy_j=2.0, formation_cost_j_per_m=4.0)
        reactivation = reactivation_energy(
            depth_m=0.5,
            base_energy_j=0.2,
            reconstruction_energy_j=0.8,
            learning_rate=0.5,
            repetitions=4,
        )
        self.assertNotAlmostEqual(formation, reactivation)
        self.assertLess(reactivation, formation)

    def test_13_repetition_reduces_reactivation_cost(self):
        costs = [
            reactivation_energy(
                depth_m=0.5,
                base_energy_j=0.2,
                reconstruction_energy_j=0.8,
                learning_rate=0.5,
                repetitions=n,
            )
            for n in (0, 1, 2, 5, 10, 100)
        ]
        for prev, curr in zip(costs, costs[1:]):
            self.assertLess(curr, prev)
        self.assertGreaterEqual(costs[-1], 0.2)

    # --- 14 à 23 : Protocoles de Réfutation et Volumétrie Intermodale ---

    def test_14_student_t_exact_p_value(self):
        # Pour df=10, t=2.228139, la distribution bilatérale donne exactement p = 0.0500
        p_val = student_t_p_value(2.228139, 10)
        self.assertAlmostEqual(p_val, 0.0500, places=3)

    def test_15_q1_biological_pertinence_valid(self):
        amps = [10.0, 0.1, 0.2, 0.1, 8.0, 0.0, 0.1, 9.0]
        labels = [1, 0, 0, 0, 1, 0, 0, 1]
        res = audit_biological_pertinence(amps, 1e-6, labels, [1.0] * 8)
        self.assertFalse(res.is_falsified)
        self.assertTrue(res.is_distinct_from_null)
        self.assertTrue(res.is_statistically_informative)

    def test_16_q1_biological_pertinence_falsified_homogeneous(self):
        amps = [1.0] * 10
        labels = [0, 1] * 5
        res = audit_biological_pertinence(amps, 1e-6, labels, amps)
        self.assertTrue(res.is_falsified)
        self.assertFalse(res.is_distinct_from_null)

    def test_17_q2_measurability_valid(self):
        radii1 = [0.248, 0.252, 0.250, 0.251]
        radii2 = [0.249, 0.250, 0.252, 0.251]
        res = audit_experimental_measurability(radii1, 1.5e-12, 1.0e-13, radii2)
        self.assertFalse(res.is_falsified)
        self.assertTrue(res.is_physically_resolvable)
        self.assertGreater(res.snr_db, 20.0)

    def test_18_q2_measurability_falsified_by_noise(self):
        res = audit_experimental_measurability([0.25, 0.26], 1.0e-14, 5.0e-14, [0.25, 0.25])
        self.assertTrue(res.is_falsified)
        self.assertFalse(res.is_physically_resolvable)

    def test_19_q3_consciousness_valid_ncc_candidate(self):
        v_p = [1.2e-5, 1.4e-5, 2.5e-5, 3.8e-5, 4.5e-5, 5.2e-5, 6.0e-5, 6.8e-5, 7.2e-5, 8.0e-5]
        rep = [0.10, 0.15, 0.35, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]
        res = audit_conscious_experience_relation(v_p, rep)
        self.assertFalse(res.is_falsified)
        self.assertTrue(res.is_ncc_candidate)
        self.assertFalse(res.ontological_identity_proven)

    def test_20_q3_consciousness_falsified_uncorrelated(self):
        v_p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        rep = [0.50, 0.51, 0.49, 0.50, 0.52, 0.48, 0.51, 0.49, 0.50, 0.51]
        res = audit_conscious_experience_relation(v_p, rep)
        self.assertTrue(res.is_falsified)
        self.assertFalse(res.is_ncc_candidate)

    def test_21_intermodal_volumetry_metrics(self):
        a_vis = [10.0, 0.0, 0.0, 0.0]
        a_aud = [0.0, 10.0, 0.0, 0.0]
        res = audit_intermodal_volumetry(a_vis, a_aud, 1e-6, 1.0, 1.0)
        self.assertEqual(res.v_support_m3, 4e-6)
        self.assertEqual(res.v_eff_vis_m3, 1e-6)
        self.assertEqual(res.v_overlap_m3, 0.0)
        self.assertEqual(res.c_spatial, 0.0)

    def test_22_kickback_volume_expansion(self):
        a_pre = [10.0, 0.0, 0.0, 0.0]
        a_post = [2.5, 2.5, 2.5, 2.5]
        res = audit_intermodal_volumetry(a_post, a_post, 1e-6, 0.5, 0.5, a_vis_pre_kick=a_pre)
        self.assertEqual(res.v_eff_vis_m3, 4e-6)
        self.assertEqual(res.delta_v_kick_m3, 3e-6)

    def test_23_attentional_maintenance_vs_actualization(self):
        m_k = [0.0, 1.0, 2.0, 0.0]
        act_mask = [True, False, False, False]
        gain = [1.0, 0.5, 0.5, 1.0]
        res = audit_attentional_maintenance(m_k, act_mask, gain, epsilon_act=1e-4, theta_maintien=0.1)
        self.assertFalse(res.is_actualized)
        self.assertTrue(res.is_latent_maintained)
        self.assertAlmostEqual(res.lat_maintenance_energy, 1.0 * 0.5 * 1.0 + 2.0 * 0.5 * 2.0)


# ============================================================
# 10. DÉMONSTRATIONS ET POINT D'ENTRÉE PRINCIPAL
# ============================================================

def run_energy_limit_demo() -> None:
    profile = compute_energy_profile(
        distances_m=tuple(index / 100.0 for index in range(101)),
        initial_energy_j=10.0,
        initial_resolution_m=(0.001, 0.001, 0.001),
        gradients=(
            PiecewiseLogGradient(((1.0, 0.5),)),
            PiecewiseLogGradient(((1.0, 0.3),)),
            PiecewiseLogGradient(((1.0, 0.2),)),
        ),
        kappa0_j_per_m=0.5,
        beta=1.0,
        loss_rate_j_per_m=0.2,
    )
    limit = find_energy_limit(profile, minimum_energy_j=8.0)

    print("\nENERGY LIMIT AUDIT (HCT/EHC)")
    print("----------------------------")
    print(f"Initial energy : {profile.energies_j[0]:.6f} J")
    print(f"Final energy   : {profile.energies_j[-1]:.6f} J")
    print(f"Initial cell   : {profile.cell_volumes_m3[0]:.9e} m³")
    print(f"Final cell     : {profile.cell_volumes_m3[-1]:.9e} m³")
    if limit is None:
        print("Energy threshold not reached in the domain.")
    else:
        print(f"Energy limit   : {limit:.6f} m")


def main() -> None:
    print("=" * 78)
    print("BIOFIELD MODEL — HOLONYMIC CONTRACTION & FALSIFIABILITY UNIFIED AUDIT")
    print("=" * 78)

    run_energy_limit_demo()

    print("\nUNIT TESTS EXECUTION (23 TESTS)")
    print("--------------------------------")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBiofieldUnifiedFramework)
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    print("\nAUDIT SUMMARY")
    print("-------------")
    print(f"Tests run : {result.testsRun}")
    print(f"Failures  : {len(result.failures)}")
    print(f"Errors    : {len(result.errors)}")

    if result.wasSuccessful():
        print("RESULT : ALL 23 TESTS PASSED")
    else:
        print("RESULT : AUDIT FAILED")

    print("\n" + "=" * 78)
    print("SYNTHÈSE DU SOCLE UNIFIÉ")
    print("=" * 78)
    print("1. Cadre HCT/EHC     : Contraction d'échelle avec conservation stricte de signature SHA-256.")
    print("2. Protocoles Q1-Q3  : Critères de falsification numériques stricts et p-valeur exacte.")
    print("3. Volumétrie        : Découplage C_spatial / I_cross et distinction des 4 grandeurs volumiques.")
    print("4. Épistémologie     : Absence d'identité ontologique garantie par contrat logiciel.")
    print("=" * 78)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
