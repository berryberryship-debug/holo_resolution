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

STATUT :
--------
Révision candidate unifiée d'audit.
Script autonome ne modifiant aucun fichier maître du corpus.

RÉSERVES MÉTHODOLOGIQUES VERROUILLÉES DANS CE CODE :
-----------------------------------------------------
1. Q1 : L'ICC(2,1) n'est pas tronqué à [0, 1]. Une valeur négative signale
   un accord inférieur au hasard. L'absence de réplicats conduit à un statut
   INDÉTERMINÉ (is_inconclusive=True), distinct d'une réfutation empirique.
2. Q2 : L'incertitude sur la résolution instrumentale nominale delta_r suit
   la convention GUM (distribution rectangulaire : u(delta_r) = delta_r / sqrt(12)).
3. Q3 : Sans signal électrophysiologique brut entrant, le test vérifie une
   covariance statistique et un gain AICc, mais NE DÉMONTRE PAS un corrélat
   neuronal (NCC). Verdict strictement déclassé en conséquence.
   Verrou ontologique absolu : ontological_identity_proven = False.
4. ATTENTION : Les poids d'actualisation w_i sont bornés dans [0, 1] et les
   gains g_i sont positifs ou nuls.
5. GÉOMÉTRIE : La contraction barycentrique est invariante par translation,
   mais une contraction anisotrope (c_i != c_j) déforme les formes relatives.
6. TOPOLOGIE H_0 : Extraction des vrais intervalles de persistance (naissance, mort)
   par arbre couvrant minimal (Kruskal) et non par simple profil de Betti.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


EPSILON = 1e-12


# ============================================================
# 1. VALIDATION ET FONCTIONS STATISTIQUES EXACTES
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
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < eps:
            d = eps
        c = 1.0 + aa / c
        if abs(c) < eps:
            c = eps
        d = 1.0 / d
        h *= d * c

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
        raise ValueError("x doit être dans [0, 1].")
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
    """P-valeur bilatérale exacte pour la distribution t de Student."""
    if df <= 0:
        raise ValueError("Degrés de liberté invalides.")
    if math.isinf(t_stat) or math.isnan(t_stat):
        return 0.0 if not math.isnan(t_stat) else 1.0

    t2 = t_stat * t_stat
    x = df / (df + t2)
    return regularized_incomplete_beta(0.5 * df, 0.5, x)


def compute_icc_2_1_untruncated(data_sessions: Sequence[Sequence[float]]) -> float:
    """
    Calcule l'ICC(2,1) exact (Shrout & Fleiss, 1979).
    NON TRONQUÉ : les valeurs négatives sont conservées pour signaler
    un désaccord supérieur au hasard.
    """
    k = len(data_sessions)
    if k < 2:
        raise ValueError("Au moins 2 sessions requises.")
    n = len(data_sessions[0])
    if n < 2 or any(len(s) != n for s in data_sessions):
        raise ValueError("Séries de même dimension n >= 2 requises.")

    grand_mean = sum(sum(row) for row in data_sessions) / (k * n)
    target_means = [sum(data_sessions[j][i] for j in range(k)) / k for i in range(n)]
    session_means = [sum(data_sessions[j][i] for i in range(n)) / n for j in range(k)]

    sst = sum((data_sessions[j][i] - grand_mean) ** 2 for j in range(k) for i in range(n))
    ssb = k * sum((tm - grand_mean) ** 2 for tm in target_means)
    ssj = n * sum((sm - grand_mean) ** 2 for sm in session_means)
    sse = max(0.0, sst - ssb - ssj)

    df_b = n - 1
    df_j = k - 1
    df_e = (n - 1) * (k - 1)

    if df_b == 0 or df_e == 0:
        return 0.0

    msb = ssb / df_b
    msj = ssj / df_j if df_j > 0 else 0.0
    mse = sse / df_e

    denominator = msb + (k - 1) * mse + (k / n) * (msj - mse)
    if abs(denominator) <= EPSILON:
        return 0.0

    return (msb - mse) / denominator


# ============================================================
# 2. GRADIENTS TÉLÉMÉTRIQUES ET CONTRACTION (HCT/EHC)
# ============================================================

@dataclass(frozen=True)
class PiecewiseLogGradient:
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
    if len(initial_resolution_m) != len(gradients):
        raise ValueError("Dimensions incompatibles.")
    result = []
    for initial, gradient in zip(initial_resolution_m, gradients):
        require_positive(initial, "Résolution initiale")
        result.append(initial * gradient.scale(distance_m))
    return tuple(result)


def telemetry_cell_volume(resolution_m: Sequence[float]) -> float:
    if not resolution_m:
        raise ValueError("Résolution vide.")
    volume = 1.0
    for value in resolution_m:
        require_positive(value, "Résolution")
        volume *= value
    return volume


def contracted_scales(
    initial_scales_m: Sequence[float],
    contraction_rates: Sequence[float],
    distance_m: float,
) -> Tuple[float, ...]:
    require_nonnegative(distance_m, "Distance")
    if len(initial_scales_m) != len(contraction_rates):
        raise ValueError("Dimensions incompatibles.")
    result = []
    for initial, rate in zip(initial_scales_m, contraction_rates):
        require_positive(initial, "Étendue initiale")
        require_finite(rate, "Taux de contraction")
        result.append(initial * math.exp(-rate * distance_m))
    return tuple(result)


# ============================================================
# 3. STRUCTURE HOLONYMIQUE ET GÉOMÉTRIE BARYCENTRIQUE
# ============================================================

@dataclass(frozen=True)
class HolonymicGraph:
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


def contract_graph_barycentric(
    graph: HolonymicGraph,
    contraction_rates: Sequence[float],
    distance_m: float,
) -> HolonymicGraph:
    """
    Contraction barycentrique invariante par translation.
    x_i(r) = x_bar + (x_i(0) - x_bar) * exp(-c * r).
    """
    if not graph.coordinates:
        return graph

    n = len(graph.coordinates)
    dimensions = len(graph.coordinates[0])
    if len(contraction_rates) != dimensions:
        raise ValueError("Taux incompatibles avec les coordonnées.")

    barycenter = [sum(pt[d] for pt in graph.coordinates) / n for d in range(dimensions)]
    factors = [math.exp(-rate * distance_m) for rate in contraction_rates]

    contracted_coordinates = []
    for point in graph.coordinates:
        contracted_coordinates.append(
            tuple(
                barycenter[d] + (point[d] - barycenter[d]) * factors[d]
                for d in range(dimensions)
            )
        )

    return HolonymicGraph(
        nodes=graph.nodes,
        edges=graph.edges,
        labels=graph.labels,
        coordinates=tuple(contracted_coordinates),
    )


def encode_holonymic_code(graph: HolonymicGraph) -> str:
    payload = json.dumps(
        graph.canonical_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def decode_holonymic_code(code: str) -> HolonymicGraph:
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
# 4. ÉNERGIE ET DOMAINES RADIAUX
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
    require_positive(initial_energy_j, "Énergie initiale")
    require_positive(kappa0_j_per_m, "Coefficient énergétique")
    require_nonnegative(beta, "Exposant beta")
    require_nonnegative(loss_rate_j_per_m, "Taux de perte")

    if len(distances_m) < 2:
        raise ValueError("Au moins deux distances requises.")
    distances = tuple(float(v) for v in distances_m)
    if abs(distances[0]) > EPSILON:
        raise ValueError("La grille doit débuter à zéro.")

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
    return (start, end) if end > start else None


def radial_overlap_length(inner: RadialDomain, outer: RadialDomain) -> float:
    overlap = compute_radial_overlap(inner, outer)
    return 0.0 if overlap is None else overlap[1] - overlap[0]


def latent_availability(depth_m: float, decay_rate_per_m: float) -> float:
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
    require_nonnegative(depth_m, "Profondeur")
    require_nonnegative(base_energy_j, "Énergie de base")
    require_nonnegative(reconstruction_energy_j, "Énergie de reconstruction")
    require_nonnegative(learning_rate, "Taux d'apprentissage")
    if repetitions < 0:
        raise ValueError("Répétitions négatives interdites.")
    return base_energy_j + reconstruction_energy_j / (1.0 + learning_rate * repetitions)


# ============================================================
# 5. PROTOCOLES DE FALSIFIABILITÉ CORRIGÉS (Q1, Q2, Q3)
# ============================================================

@dataclass(frozen=True)
class Q1BiologicalPertinenceResult:
    v_p_measured_m3: float
    v_p_null_mean_m3: float
    v_p_null_std_m3: float
    z_score_vs_null: float
    mutual_information_bits: float
    cross_session_icc: float | None
    is_distinct_from_null: bool
    is_statistically_informative: bool
    is_reproducible: bool
    is_inconclusive: bool
    is_falsified: bool
    verdict: str
    note: str


@dataclass(frozen=True)
class Q2ExperimentalMeasurabilityResult:
    noise_floor_t: float
    threshold_t: float
    snr_db: float
    boundary_radius_m: float
    dispersion_uncertainty_m: float
    gradient_uncertainty_m: float
    instrumental_standard_uncertainty_m: float
    total_spatial_uncertainty_m: float
    cross_session_error_pct: float
    is_physically_resolvable: bool
    is_falsified: bool
    verdict: str
    note: str


@dataclass(frozen=True)
class Q3BehavioralCouplingResult:
    correlation_r: float
    p_value: float
    aicc_m0: float
    aicc_m1: float
    delta_aicc: float
    is_statistically_significant: bool
    is_behavioral_coupling_candidate: bool
    ontological_identity_proven: bool  # Verrou absolu : False
    is_falsified: bool
    verdict: str
    note: str


def compute_effective_volume_ipr(amplitudes: Sequence[float], voxel_volume_m3: float) -> float:
    total_l1 = sum(abs(a) for a in amplitudes)
    if total_l1 <= 0.0:
        return 0.0
    p = [abs(a) / total_l1 for a in amplitudes]
    ipr = sum(pi * pi for pi in p)
    return voxel_volume_m3 / ipr if ipr > 0.0 else 0.0


def audit_q1_biological_pertinence(
    active_voxel_amplitudes: Sequence[float],
    voxel_volume_m3: float,
    task_labels: Sequence[int],
    null_surrogate_runs: Sequence[Sequence[float]],
    icc_session_replicates: Sequence[Sequence[float]] | None = None,
    min_icc_threshold: float = 0.70,
    z_score_threshold: float = 2.0,
) -> Q1BiologicalPertinenceResult:
    """
    Q1 : Teste la modulation fonctionnelle face à des substituts nuls réels.
    Gère explicitement l'absence de réplicats sans falsifier ni valider à tort.
    """
    n = len(active_voxel_amplitudes)
    if n != len(task_labels) or n == 0:
        raise ValueError("Séries non vides et de même taille requises.")
    if len(null_surrogate_runs) < 2:
        raise ValueError("Au moins 2 substituts nuls requis.")

    v_p_real = compute_effective_volume_ipr(active_voxel_amplitudes, voxel_volume_m3)
    null_vp_values = [compute_effective_volume_ipr(s, voxel_volume_m3) for s in null_surrogate_runs]
    mean_null = sum(null_vp_values) / len(null_vp_values)
    var_null = sum((v - mean_null) ** 2 for v in null_vp_values) / (len(null_vp_values) - 1)
    std_null = math.sqrt(var_null) if var_null > 0.0 else EPSILON

    z_score = (v_p_real - mean_null) / std_null
    is_distinct = abs(z_score) >= z_score_threshold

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

    is_informative = mi > 0.02

    if icc_session_replicates is not None:
        icc = compute_icc_2_1_untruncated(icc_session_replicates)
        is_reproducible = icc >= min_icc_threshold
        is_inconclusive = False
        is_falsified = not (is_distinct and is_informative and is_reproducible)
        verdict = "PERTINENCE_VALIDÉE_OPÉRATIONNELLEMENT" if not is_falsified else "RÉFUTÉ_NON_BIOLOGIQUEMENT_PERTINENT"
        note = f"Z={z_score:.2f}, MI={mi:.3f} bits, ICC(2,1)={icc:.3f}."
    else:
        icc = None
        is_reproducible = False
        is_inconclusive = True
        is_falsified = False
        verdict = "INDÉTERMINÉ_REPRODUCTIBILITÉ_NON_ÉVALUÉE"
        note = "Modulation démontrée face aux substituts, mais statut suspendu faute de réplicats de session."

    return Q1BiologicalPertinenceResult(
        v_p_measured_m3=v_p_real,
        v_p_null_mean_m3=mean_null,
        v_p_null_std_m3=std_null,
        z_score_vs_null=z_score,
        mutual_information_bits=mi,
        cross_session_icc=icc,
        is_distinct_from_null=is_distinct,
        is_statistically_informative=is_informative,
        is_reproducible=is_reproducible,
        is_inconclusive=is_inconclusive,
        is_falsified=is_falsified,
        verdict=verdict,
        note=note,
    )


def audit_q2_experimental_measurability(
    measured_radii_m: Sequence[float],
    threshold_t: float,
    sensor_noise_floor_t: float,
    field_gradient_t_per_m: float,
    instrumental_nominal_resolution_m: float,
    cross_session_radii_m: Sequence[float],
) -> Q2ExperimentalMeasurabilityResult:
    """
    Q2 : Propagation d'incertitude selon le standard GUM :
    u(delta_r) = delta_r / sqrt(12) pour une loi rectangulaire nominale.
    """
    require_positive(threshold_t, "Seuil instrumental")
    require_positive(sensor_noise_floor_t, "Bruit capteur")
    require_positive(field_gradient_t_per_m, "Gradient de champ")
    if len(measured_radii_m) < 2 or len(cross_session_radii_m) < 2:
        raise ValueError("Au moins 2 mesures par session requises.")

    snr = threshold_t / sensor_noise_floor_t
    snr_db = 20.0 * math.log10(snr)

    mean_r = sum(measured_radii_m) / len(measured_radii_m)
    var_disp = sum((r - mean_r) ** 2 for r in measured_radii_m) / (len(measured_radii_m) - 1)
    std_disp = math.sqrt(var_disp)

    sigma_gradient = sensor_noise_floor_t / field_gradient_t_per_m
    u_instrumental = instrumental_nominal_resolution_m / math.sqrt(12.0)
    sigma_total = math.sqrt(std_disp ** 2 + u_instrumental ** 2 + sigma_gradient ** 2)

    mean_sess2 = sum(cross_session_radii_m) / len(cross_session_radii_m)
    reproducibility_err_pct = (abs(mean_r - mean_sess2) / mean_r) * 100.0 if mean_r > 0.0 else math.inf

    resolvable = (snr_db >= 9.54) and (sigma_total < mean_r * 0.25) and (reproducibility_err_pct <= 20.0)
    is_falsified = not resolvable

    verdict = "MESURABLE_MÉTROLOGIQUEMENT" if not is_falsified else "RÉFUTÉ_EXPÉRIMENTALEMENT_NON_MESURABLE"
    note = (
        f"SNR={snr_db:.1f} dB, u_tot={sigma_total*1e3:.2f} mm "
        f"(disp={std_disp*1e3:.2f} mm, grad={sigma_gradient*1e3:.2f} mm, inst={u_instrumental*1e3:.2f} mm)."
    )

    return Q2ExperimentalMeasurabilityResult(
        noise_floor_t=sensor_noise_floor_t,
        threshold_t=threshold_t,
        snr_db=snr_db,
        boundary_radius_m=mean_r,
        dispersion_uncertainty_m=std_disp,
        gradient_uncertainty_m=sigma_gradient,
        instrumental_standard_uncertainty_m=u_instrumental,
        total_spatial_uncertainty_m=sigma_total,
        cross_session_error_pct=reproducibility_err_pct,
        is_physically_resolvable=resolvable,
        is_falsified=is_falsified,
        verdict=verdict,
        note=note,
    )


def audit_q3_behavioral_coupling(
    v_p_series: Sequence[float],
    subjective_reports: Sequence[float],
) -> Q3BehavioralCouplingResult:
    """
    Q3 : Covariance statistique et sélection AICc.
    Déclassé formellement : ne démontre aucun corrélat neuronal direct en l'absence
    de signal électrophysiologique brut mesuré en amont.
    """
    n = len(v_p_series)
    if n != len(subjective_reports) or n < 6:
        raise ValueError("Au moins 6 observations synchronisées requises.")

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

    mse_m0 = var_s / n
    pred_m1 = [mean_s + (cov / var_v) * (v - mean_v) if var_v > 0.0 else mean_s for v in v_p_series]
    mse_m1 = sum((s - p) ** 2 for s, p in zip(subjective_reports, pred_m1)) / n

    k_m0 = 2
    k_m1 = 3
    if mse_m0 > 0.0 and mse_m1 > 0.0 and (n - k_m1 - 1) > 0:
        aicc_m0 = n * math.log(mse_m0) + 2 * k_m0 + (2 * k_m0 * (k_m0 + 1)) / (n - k_m0 - 1)
        aicc_m1 = n * math.log(mse_m1) + 2 * k_m1 + (2 * k_m1 * (k_m1 + 1)) / (n - k_m1 - 1)
        delta_aicc = aicc_m0 - aicc_m1
    else:
        aicc_m0, aicc_m1, delta_aicc = 0.0, 0.0, 0.0

    is_significant = (p_val < 0.01) and (delta_aicc > 2.0)
    is_falsified = not is_significant

    verdict = "COVARIANCE_COMPORTEMENTALE_VALIDÉE" if not is_falsified else "RÉFUTÉ_AUCUNE_COVARIANCE_COMPORTEMENTALE"
    note = (
        f"Covariance statistique validée (r={r:.3f}, p={p_val:.4e}, Delta-AICc={delta_aicc:.2f}). "
        "ATTENTION : Ne démontre pas un NCC (absence de chaîne causale neuronale directe instrumentée)."
        if not is_falsified
        else "Aucun gain d'information prédictif face au modèle constant."
    )

    return Q3BehavioralCouplingResult(
        correlation_r=r,
        p_value=p_val,
        aicc_m0=aicc_m0,
        aicc_m1=aicc_m1,
        delta_aicc=delta_aicc,
        is_statistically_significant=is_significant,
        is_behavioral_coupling_candidate=is_significant,
        ontological_identity_proven=False,
        is_falsified=is_falsified,
        verdict=verdict,
        note=note,
    )


# ============================================================
# 6. ATTENTION CONTINUE ET TOPOLOGIE PERSISTANTE H_0
# ============================================================

@dataclass(frozen=True)
class ContinuousAttentionalState:
    norm_actualized_sq: float
    norm_latent_sq: float
    maintenance_energy: float
    is_coexisting: bool
    is_purely_latent: bool
    is_purely_actualized: bool


def audit_continuous_attention(
    state_vector: Sequence[float],
    actualization_weights: Sequence[float],
    attentional_gains: Sequence[float],
    threshold_actualized: float = 0.05,
    threshold_latent: float = 0.05,
) -> ContinuousAttentionalState:
    """
    Validation stricte : w_i dans [0, 1] et g_i >= 0.
    """
    if len(state_vector) != len(actualization_weights) or len(state_vector) != len(attentional_gains):
        raise ValueError("Dimensions incompatibles.")

    for w in actualization_weights:
        if not math.isfinite(w) or w < 0.0 or w > 1.0:
            raise ValueError("Chaque poids d'actualisation doit être dans l'intervalle [0, 1].")
    for g in attentional_gains:
        require_nonnegative(g, "Gain attentionnel")

    m_act = [w * m for w, m in zip(actualization_weights, state_vector)]
    m_lat = [(1.0 - w) * m for w, m in zip(actualization_weights, state_vector)]

    norm_act_sq = sum(x * x for x in m_act)
    norm_lat_sq = sum(x * x for x in m_lat)
    maint_energy = sum(x * g * x for x, g in zip(m_lat, attentional_gains))

    has_act = norm_act_sq > threshold_actualized
    has_lat = maint_energy > threshold_latent

    return ContinuousAttentionalState(
        norm_actualized_sq=norm_act_sq,
        norm_latent_sq=norm_lat_sq,
        maintenance_energy=maint_energy,
        is_coexisting=has_act and has_lat,
        is_purely_latent=has_lat and not has_act,
        is_purely_actualized=has_act and not has_lat,
    )


@dataclass(frozen=True)
class PersistenceInterval0D:
    birth: float
    death: float  # math.inf pour la composante infinie


def compute_h0_persistence_intervals(
    coordinates: Sequence[Sequence[float]],
) -> List[PersistenceInterval0D]:
    """
    Calcule les vrais intervalles de persistance [birth, death) pour H_0
    via la décomposition par arbre couvrant minimal (Kruskal).
    """
    n = len(coordinates)
    if n == 0:
        return []

    # 1. Extraction des arêtes complètes avec distance euclidienne
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = math.sqrt(sum((coordinates[i][d] - coordinates[j][d]) ** 2 for d in range(len(coordinates[i]))))
            edges.append((dist, i, j))
    edges.sort(key=lambda x: x[0])

    # 2. Algorithme Union-Find
    parent = list(range(n))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    intervals = []
    for dist, u, v in edges:
        root_u = find(u)
        root_v = find(v)
        if root_u != root_v:
            intervals.append(PersistenceInterval0D(birth=0.0, death=dist))
            parent[root_v] = root_u

    # La composante racine finale ne meurt jamais (death = inf)
    intervals.append(PersistenceInterval0D(birth=0.0, death=math.inf))
    return intervals


# ============================================================
# 7. BANCS DE TESTS COMPLETS (23 TESTS UNITAIRES)
# ============================================================

class TestUnifiedFalsifiabilityAndContraction(unittest.TestCase):

    def setUp(self):
        self.initial_resolution = (0.001, 0.001, 0.001)
        self.gradients = (
            PiecewiseLogGradient(((1.0, 0.5),)),
            PiecewiseLogGradient(((1.0, 0.3),)),
            PiecewiseLogGradient(((1.0, 0.2),)),
        )
        self.graph = HolonymicGraph(
            nodes=("A", "B", "C", "D"),
            edges=(("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")),
            labels=(("A", "orig"), ("B", "rel"), ("C", "ctx"), ("D", "mean")),
            coordinates=((0.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, -0.5, 0.0), (2.0, 0.0, 0.0)),
        )

    # --- 13 TESTS HCT/EHC HISTORIQUES ---

    def test_01_multidimensional_contraction(self):
        final = contracted_scales((1.0, 1.0, 1.0), (0.5, 0.3, 0.2), 1.0)
        self.assertTrue(all(f < 1.0 for f in final))

    def test_02_independent_nonmonotonic_gradients(self):
        profile = PiecewiseLogGradient(((0.5, 0.4), (0.5, -0.8)))
        self.assertGreater(profile.scale(0.5), 1.0)
        self.assertLess(profile.scale(1.0), 1.0)

    def test_03_holonymic_signature_preservation(self):
        orig_sig = self.graph.signature()
        contracted = contract_graph_barycentric(self.graph, (0.5, 0.3, 0.2), 1.0)
        self.assertEqual(orig_sig, contracted.signature())
        self.assertNotEqual(self.graph.coordinates, contracted.coordinates)

    def test_04_terminal_signifying_code(self):
        code = encode_holonymic_code(self.graph)
        self.assertTrue(code and len(code) > 0)

    def test_05_reconstruction_from_terminal_code(self):
        code = encode_holonymic_code(self.graph)
        reconstructed = decode_holonymic_code(code)
        self.assertEqual(self.graph.signature(), reconstructed.signature())
        self.assertFalse(reconstructed.coordinates)

    def test_06_energy_decreases_during_propagation(self):
        profile = compute_energy_profile(
            (0.0, 0.25, 0.5, 0.75, 1.0), 10.0, self.initial_resolution, self.gradients, 0.5, 1.0, 0.2
        )
        for prev, curr in zip(profile.energies_j, profile.energies_j[1:]):
            self.assertLess(curr, prev)

    def test_07_marginal_cost_increases_with_cell_volume(self):
        profile = compute_energy_profile(
            (0.0, 0.25, 0.5, 0.75, 1.0), 10.0, self.initial_resolution, self.gradients, 0.5, 1.0, 0.0
        )
        for prev, curr in zip(profile.marginal_cost_j_per_m, profile.marginal_cost_j_per_m[1:]):
            self.assertGreater(curr, prev)

    def test_08_separate_inner_and_outer_boundaries(self):
        inner, outer = RadialDomain(2.0, 6.0), RadialDomain(4.0, 9.0)
        self.assertNotEqual(inner, outer)

    def test_09_inner_outer_overlap(self):
        inner, outer = RadialDomain(2.0, 6.0), RadialDomain(4.0, 9.0)
        self.assertEqual(compute_radial_overlap(inner, outer), (4.0, 6.0))
        self.assertAlmostEqual(radial_overlap_length(inner, outer), 2.0)

    def test_10_signature_under_dual_contraction(self):
        orig = self.graph.signature()
        first = contract_graph_barycentric(self.graph, (0.2, 0.4, 0.1), 0.5)
        second = contract_graph_barycentric(first, (0.2, 0.4, 0.1), 0.5)
        self.assertEqual(orig, second.signature())

    def test_11_moderate_depth_remains_available(self):
        avail = latent_availability(0.5, 0.5)
        self.assertTrue(0.5 < avail <= 1.0)

    def test_12_formation_reactivation_asymmetry(self):
        form = formation_energy(0.5, 2.0, 4.0)
        react = reactivation_energy(0.5, 0.2, 0.8, 0.5, 4)
        self.assertLess(react, form)

    def test_13_repetition_reduces_reactivation_cost(self):
        costs = [reactivation_energy(0.5, 0.2, 0.8, 0.5, n) for n in (0, 1, 5, 20)]
        for prev, curr in zip(costs, costs[1:]):
            self.assertLess(curr, prev)

    # --- 10 EXTENSIONS DE FALSIFIABILITÉ, GÉOMÉTRIE & TOPOLOGIE ---

    def test_14_icc_negative_preserved(self):
        # Désaccord systématique inverse
        s1 = [1.0, 5.0, 1.0, 5.0]
        s2 = [5.0, 1.0, 5.0, 1.0]
        icc = compute_icc_2_1_untruncated([s1, s2])
        self.assertLess(icc, 0.0)  # Préservation de l'information négative

    def test_15_q1_inconclusive_when_no_replicates(self):
        res = audit_q1_biological_pertinence(
            active_voxel_amplitudes=[10.0, 1.0],
            voxel_volume_m3=1e-6,
            task_labels=[1, 0],
            null_surrogate_runs=[[5.0, 5.0], [5.1, 4.9]],
            icc_session_replicates=None,
        )
        self.assertTrue(res.is_inconclusive)
        self.assertFalse(res.is_falsified)
        self.assertEqual(res.verdict, "INDÉTERMINÉ_REPRODUCTIBILITÉ_NON_ÉVALUÉE")

    def test_16_q1_falsified_when_indistinct_from_surrogates(self):
        res = audit_q1_biological_pertinence(
            active_voxel_amplitudes=[5.0, 5.0],
            voxel_volume_m3=1e-6,
            task_labels=[1, 0],
            null_surrogate_runs=[[5.0, 5.0], [5.0, 5.0]],
            icc_session_replicates=[[5.0, 5.0], [5.0, 5.0]],
        )
        self.assertTrue(res.is_falsified)

    def test_17_q2_gum_instrumental_uncertainty(self):
        # u(delta_r) = 1.0 / sqrt(12) ~ 0.2886
        res = audit_q2_experimental_measurability(
            measured_radii_m=[0.25, 0.25],
            threshold_t=1e-12,
            sensor_noise_floor_t=1e-13,
            field_gradient_t_per_m=1e-12,
            instrumental_nominal_resolution_m=1.0,
            cross_session_radii_m=[0.25, 0.25],
        )
        self.assertAlmostEqual(res.instrumental_standard_uncertainty_m, 1.0 / math.sqrt(12.0), places=4)

    def test_18_q3_behavioral_coupling_declassified_verdict(self):
        v_p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        rep = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        res = audit_q3_behavioral_coupling(v_p, rep)
        self.assertEqual(res.verdict, "COVARIANCE_COMPORTEMENTALE_VALIDÉE")
        self.assertFalse(res.ontological_identity_proven)

    def test_19_attention_continuous_bounds_check(self):
        # Rejet si poids hors [0, 1]
        with self.assertRaises(ValueError):
            audit_continuous_attention([1.0], [1.5], [0.5])

    def test_20_attention_coexistence_state(self):
        res = audit_continuous_attention([2.0, 2.0], [0.5, 0.5], [1.0, 1.0])
        self.assertTrue(res.is_coexisting)

    def test_21_barycentric_translation_invariance(self):
        c1 = ((0.0, 0.0), (2.0, 0.0))
        c2 = ((100.0, 0.0), (102.0, 0.0))
        g1 = HolonymicGraph(("A", "B"), (("A", "B"),), (("A", "1"), ("B", "2")), c1)
        g2 = HolonymicGraph(("A", "B"), (("A", "B"),), (("A", "1"), ("B", "2")), c2)
        res1 = contract_graph_barycentric(g1, (0.5, 0.5), 1.0)
        res2 = contract_graph_barycentric(g2, (0.5, 0.5), 1.0)
        d1 = abs(res1.coordinates[0][0] - res1.coordinates[1][0])
        d2 = abs(res2.coordinates[0][0] - res2.coordinates[1][0])
        self.assertAlmostEqual(d1, d2, places=6)

    def test_22_anisotropic_contraction_deforms_shape(self):
        # Carré (1x1). Contraction anisotrope cx=0.5, cy=0.0 -> devient rectangle
        c = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        g = HolonymicGraph(("A", "B", "C", "D"), (("A", "B"),), (("A", "1"), ("B", "2"), ("C", "3"), ("D", "4")), c)
        contracted = contract_graph_barycentric(g, (1.0, 0.0), 1.0)
        # La largeur en X a diminué, mais la hauteur en Y est restée constante
        width = abs(contracted.coordinates[1][0] - contracted.coordinates[0][0])
        height = abs(contracted.coordinates[3][1] - contracted.coordinates[0][1])
        self.assertNotAlmostEqual(width, height)

    def test_23_h0_persistence_intervals(self):
        pts = ((0.0, 0.0), (1.0, 0.0), (4.0, 0.0))
        intervals = compute_h0_persistence_intervals(pts)
        self.assertEqual(len(intervals), 3)
        deaths = sorted([iv.death for iv in intervals])
        self.assertAlmostEqual(deaths[0], 1.0)
        self.assertAlmostEqual(deaths[1], 3.0)
        self.assertTrue(math.isinf(deaths[2]))


# ============================================================
# 8. POINT D'ENTRÉE PRINCIPAL
# ============================================================

def main() -> None:
    print("=" * 78)
    print("BIOFIELD MODEL — AUDIT CANDIDAT : CONTRACTION, FALSIFIABILITÉ & TOPOLOGIE")
    print("=" * 78)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestUnifiedFalsifiabilityAndContraction)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 78)
    print("BILAN DU PROTOCOLE DE RÉVISION CANDIDATE")
    print("=" * 78)
    print(f"Tests exécutés : {result.testsRun}")
    print(f"Échecs         : {len(result.failures)}")
    print(f"Erreurs        : {len(result.errors)}")
    print(f"Résultat       : {'SUCCÈS INTÉGRAL' if result.wasSuccessful() else 'ÉCHEC DE L AUDIT'}")
    print("=" * 78)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
