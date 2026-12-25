#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
Holonymic Contraction, Intermodal Volumetry and Falsifiability Audit
-------------------------------------------------------------------

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs
Version : Unified Falsifiability Audit v2.3-aligned (Hardened)

Fichier :
    biofield_holonymic_contraction_and_falsifiability_audit.py

STATUT :
--------
Révision candidate durcie et alignée sur les conventions de
`biofield_holonymic_contraction_audit.py` v2.3.
Script autonome ne modifiant aucun fichier maître du corpus.

ALIGNEMENTS AVEC biofield_holonymic_contraction_audit.py v2.3 :
---------------------------------------------------------------
1. PiecewiseLogGradient : paires (distance_start_m, gradient_per_m) débutant
   à 0.0 (méthode `from_segment_lengths` fournie pour conversion).
2. EnergyProfile : structure de paramètres d'entrée identique à v2.3.
   Les grilles échantillonnées en sortie utilisent `EnergySampledProfile`.
3. Propagation énergétique : intégration analytique exacte par morceaux
   (avec branche de Taylor et court-circuit kappa0 == 0.0), énergie
   échantillonnée bornée à >= 0.0, et détection de racine exacte par
   bissection avant troncature (`find_energy_limit_exact[_multidim]`).
4. HolonymicGraph : `labels=()` et `coordinates=()` optionnels. Lorsque
   `labels` est vide, `canonical_payload()` et le SHA-256 coïncident
   exactement avec v2.3.
5. Signatures de `latent_availability(depth, depth_scale, baseline=1.0)` et
   `reactivation_energy(depth, minimum_energy, reconstruction_energy,
   repetition_count, learning_rate)` alignées sur v2.3.

RÉSERVES MÉTHODOLOGIQUES VERROUILLÉES DANS CE CODE :
-----------------------------------------------------
1. Q1 : L'ICC(2,1) n'est pas tronqué à [0, 1]. Une valeur négative signale
   un accord inférieur au hasard. Un cas mathématiquement indéfini (variance
   nulle ou dénominateur nul) retourne `math.nan`. L'absence de réplicats
   conduit à un statut INDÉTERMINÉ (is_inconclusive=True), distinct d'une
   réfutation empirique. L'information mutuelle est corrigée du biais de
   Miller-Madow (estimation brute conservée dans `raw_mutual_information_bits`).
2. Q2 : L'incertitude sur la résolution instrumentale nominale delta_r suit
   la convention GUM (distribution rectangulaire : u(delta_r) = delta_r / sqrt(12)).
   L'incertitude de type A rapportée est celle de la moyenne (s / sqrt(n)).
3. Q3 : Sans signal électrophysiologique brut entrant, le test vérifie une
   covariance statistique et un gain AICc (en supposant l'indépendance des
   observations), mais NE DÉMONTRE PAS un corrélat neuronal (NCC).
   Verrou ontologique absolu : ontological_identity_proven = False.
4. ATTENTION : Les poids d'actualisation w_i sont bornés dans [0, 1] et les
   gains g_i (ainsi que les seuils) sont positifs ou nuls.
5. GÉOMÉTRIE : La contraction barycentrique est invariante par translation,
   mais une contraction anisotrope (c_i != c_j) déforme les formes relatives.
6. TOPOLOGIE H_0 : Extraction des vrais intervalles de persistance (naissance,
   mort) par arbre couvrant minimal (Kruskal) et distances `math.hypot`.
7. IPR (compute_effective_volume_ipr) : normalisation L1 (|a_i| / sum |a_j|),
   distincte d'une normalisation énergétique L2 (a_i^2 / sum a_j^2).

Exécution :
    python biofield_holonymic_contraction_and_falsifiability_audit.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


_EPS: float = 1e-12
EPSILON: float = _EPS
_TAYLOR_TOL: float = 1e-7
_SAFE_MAX_EXP: float = 709.0  # Limite IEEE 754 double précision pour math.exp
_BETAINC_FPMIN: float = 1e-30  # Protection de division pour Lentz (sans débordement)


# ============================================================
# 1. VALIDATION ET FONCTIONS STATISTIQUES EXACTES
# ============================================================

def require_not_bool(value: object, name: str) -> None:
    """Rejette les booléens déguisés en valeurs numériques."""
    if isinstance(value, bool):
        raise TypeError(f"{name} ne doit pas être un booléen.")


def require_finite(value: float, name: str) -> float:
    """Valide et convertit en float fini (rejette bool, str, bytes, NaN, inf)."""
    require_not_bool(value, name)
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} doit être numérique, reçu {type(value).__name__}.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} doit être numérique, reçu {type(value).__name__}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} doit être fini, reçu {val}.")
    return val


def require_positive(value: float, name: str) -> float:
    """Valide un scalaire fini strictement positif (> 0)."""
    val = require_finite(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} doit être strictement positif (> 0), reçu {val}.")
    return val


def require_nonnegative(value: float, name: str) -> float:
    """Valide un scalaire fini positif ou nul (>= 0)."""
    val = require_finite(value, name)
    if val < 0.0:
        raise ValueError(f"{name} doit être positif ou nul (>= 0), reçu {val}.")
    return val


def require_probability(value: float, name: str) -> float:
    """Valide un scalaire fini dans l'intervalle fermé [0, 1]."""
    val = require_finite(value, name)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} doit être dans [0, 1], reçu {val}.")
    return val


def require_int_nonnegative(value: int, name: str) -> int:
    """Valide un entier positif ou nul en rejetant les booléens."""
    require_not_bool(value, name)
    if not isinstance(value, int):
        raise TypeError(f"{name} doit être un entier (int), reçu {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} doit être positif ou nul (>= 0), reçu {value}.")
    return value


def require_int_positive(value: int, name: str) -> int:
    """Valide un entier strictement positif en rejetant les booléens."""
    require_not_bool(value, name)
    if not isinstance(value, int):
        raise TypeError(f"{name} doit être un entier (int), reçu {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"{name} doit être strictement positif (> 0), reçu {value}.")
    return value


def require_sequence_not_bytes(value: object, name: str) -> None:
    """Rejette str, bytes, bytearray et les objets non-séquences."""
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} doit être une séquence non-textuelle, reçu {type(value).__name__}.")


def _checked_neg_product(rate: float, distance: float, name: str) -> float:
    """Calcule -(rate * distance) en rejetant proprement tout débordement."""
    product = rate * distance
    if not math.isfinite(product):
        raise OverflowError(f"{name} a débordé pour rate={rate}, distance={distance}.")
    return 0.0 if product == 0.0 else -product


def safe_exp(exponent: float, name: str = "exponent") -> float:
    """Évalue exp(x) avec garde-fou de débordement supérieur et sous-débordement."""
    val = require_finite(exponent, name)
    if val > _SAFE_MAX_EXP:
        raise OverflowError(f"{name} dépasse la borne numérique sûre ({val} > {_SAFE_MAX_EXP}).")
    if val < -_SAFE_MAX_EXP:
        return 0.0
    return math.exp(val)


def safe_expm1(exponent: float, name: str = "exponent") -> float:
    """Évalue exp(x) - 1 avec protection de débordement et précision près de 0."""
    val = require_finite(exponent, name)
    if val > _SAFE_MAX_EXP:
        raise OverflowError(f"{name} dépasse la borne numérique sûre ({val} > {_SAFE_MAX_EXP}).")
    if val < -_SAFE_MAX_EXP:
        return -1.0
    return math.expm1(val)


def _betainc_cf(
    a: float,
    b: float,
    x: float,
    max_iter: int = 500,
    eps: float = 1e-14,
) -> float:
    """Fraction continue modifiée de Lentz pour la fonction bêta incomplète."""
    a_val = require_positive(a, "a")
    b_val = require_positive(b, "b")
    x_val = require_probability(x, "x")
    iters = require_int_positive(max_iter, "max_iter")
    tol = require_positive(eps, "eps")

    qab = a_val + b_val
    qap = a_val + 1.0
    qam = a_val - 1.0
    c = 1.0
    d = 1.0 - qab * x_val / qap
    if abs(d) < _BETAINC_FPMIN:
        d = _BETAINC_FPMIN
    d = 1.0 / d
    h = d

    converged = False
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b_val - m) * x_val / ((qam + m2) * (a_val + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETAINC_FPMIN:
            d = _BETAINC_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETAINC_FPMIN:
            c = _BETAINC_FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a_val + m) * (qab + m) * x_val / ((a_val + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETAINC_FPMIN:
            d = _BETAINC_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETAINC_FPMIN:
            c = _BETAINC_FPMIN
        d = 1.0 / d
        del_val = d * c
        h *= del_val
        if abs(del_val - 1.0) <= tol:
            converged = True
            break

    if not converged:
        raise RuntimeError(
            f"Fraction continue de Lentz non convergée après {iters} itérations "
            f"(a={a_val}, b={b_val}, x={x_val})."
        )
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Calcule I_x(a, b), la fonction bêta incomplète régularisée."""
    a_val = require_positive(a, "a")
    b_val = require_positive(b, "b")
    x_val = require_probability(x, "x")
    if x_val == 0.0:
        return 0.0
    if x_val == 1.0:
        return 1.0

    lbeta = math.lgamma(a_val) + math.lgamma(b_val) - math.lgamma(a_val + b_val)
    log_prefactor = a_val * math.log(x_val) + b_val * math.log1p(-x_val) - lbeta

    if x_val < (a_val + 1.0) / (a_val + b_val + 2.0):
        front = safe_exp(log_prefactor - math.log(a_val), "beta prefactor")
        if front == 0.0:
            return 0.0
        result = front * _betainc_cf(a_val, b_val, x_val)
    else:
        front = safe_exp(log_prefactor - math.log(b_val), "beta complementary prefactor")
        if front == 0.0:
            return 1.0
        result = 1.0 - front * _betainc_cf(b_val, a_val, 1.0 - x_val)

    return min(1.0, max(0.0, result))


def student_t_p_value(t_stat: float, df: int) -> float:
    """P-valeur bilatérale exacte pour la distribution t de Student."""
    df_val = require_int_positive(df, "df")
    require_not_bool(t_stat, "t_stat")
    if isinstance(t_stat, (str, bytes, bytearray)):
        raise TypeError(f"t_stat doit être numérique, reçu {type(t_stat).__name__}.")
    try:
        t_num = float(t_stat)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"t_stat doit être numérique, reçu {type(t_stat).__name__}.") from exc
    if math.isnan(t_num):
        raise ValueError("t_stat ne doit pas être NaN.")
    if math.isinf(t_num):
        return 0.0

    abs_t = abs(t_num)
    if abs_t == 0.0:
        return 1.0
    if abs_t > 1e100:
        inv_t = 1.0 / abs_t
        ratio_sq = df_val * inv_t * inv_t
        x = (ratio_sq / (1.0 + ratio_sq)) if ratio_sq > 0.0 else 0.0
    else:
        t2 = abs_t * abs_t
        x = df_val / (df_val + t2)

    return regularized_incomplete_beta(0.5 * df_val, 0.5, x)


def compute_icc_2_1_untruncated(data_sessions: Sequence[Sequence[float]]) -> float:
    """
    Calcule l'ICC(2,1) exact (Shrout & Fleiss, 1979) avec résidus doublement
    centrés (résistant à l'annulation numérique).

    NON TRONQUÉ : les valeurs négatives sont conservées pour signaler un
    désaccord supérieur au hasard.
    CAS INDÉFINIS : renvoie `math.nan` lorsque la variance totale est nulle
    ou que le dénominateur analytique s'annule (ex. k=2, n=2 en opposition
    parfaite).
    """
    require_sequence_not_bytes(data_sessions, "data_sessions")
    k = len(data_sessions)
    if k < 2:
        raise ValueError("Au moins 2 sessions requises.")

    matrix: List[List[float]] = []
    n: Optional[int] = None
    for j, row in enumerate(data_sessions):
        require_sequence_not_bytes(row, f"data_sessions[{j}]")
        if n is None:
            n = len(row)
            if n < 2:
                raise ValueError("Séries de même dimension n >= 2 requises.")
        elif len(row) != n:
            raise ValueError("Séries de même dimension n >= 2 requises.")
        matrix.append([require_finite(val, f"data_sessions[{j}][{i}]") for i, val in enumerate(row)])

    assert n is not None
    total_count = k * n
    grand_mean = math.fsum(val for row in matrix for val in row) / total_count
    target_means = [math.fsum(matrix[j][i] for j in range(k)) / k for i in range(n)]
    session_means = [math.fsum(matrix[j][i] for i in range(n)) / n for j in range(k)]

    ssb = k * math.fsum((tm - grand_mean) ** 2 for tm in target_means)
    ssj = n * math.fsum((sm - grand_mean) ** 2 for sm in session_means)
    sse = math.fsum(
        (matrix[j][i] - target_means[i] - session_means[j] + grand_mean) ** 2
        for j in range(k)
        for i in range(n)
    )

    df_b = n - 1
    df_j = k - 1
    df_e = (n - 1) * (k - 1)

    msb = ssb / df_b
    msj = ssj / df_j
    mse = sse / df_e

    scale = max(msb, msj, mse)
    if scale == 0.0:
        return math.nan

    denominator = msb + (k - 1) * mse + (k / n) * (msj - mse)
    if abs(denominator) <= _EPS * scale:
        return math.nan

    icc = (msb - mse) / denominator
    if not math.isfinite(icc):
        return math.nan
    return icc


# ============================================================
# 2. GRADIENTS TÉLÉMÉTRIQUES ET CONTRACTION (ALIGNÉS v2.3)
# ============================================================

@dataclass(frozen=True)
class PiecewiseLogGradient:
    """
    Gradient logarithmique de granularité constant par morceaux k(r).
    Convention v2.3 : chaque segment est (distance_start_m, gradient_per_m),
    débutant à 0.0 avec des positions strictement croissantes.
    """
    segments: Tuple[Tuple[float, float], ...]

    def __post_init__(self) -> None:
        require_sequence_not_bytes(self.segments, "segments")
        if not self.segments:
            raise ValueError("segments ne doit pas être vide.")
        normalized: List[Tuple[float, float]] = []
        prev_start = -math.inf
        for segment in self.segments:
            require_sequence_not_bytes(segment, "segment")
            if len(segment) != 2:
                raise ValueError("chaque segment doit être une paire (distance_start_m, gradient_per_m).")
            start, gradient = segment
            s_norm = require_nonnegative(start, "segment start")
            g_norm = require_finite(gradient, "segment gradient")
            if s_norm <= prev_start:
                raise ValueError("les positions de début de segment doivent être strictement croissantes.")
            prev_start = s_norm
            normalized.append((s_norm, g_norm))
        if abs(normalized[0][0]) > _EPS:
            raise ValueError("le premier segment doit débuter à la distance 0.0.")
        object.__setattr__(self, "segments", tuple(normalized))

    @classmethod
    def from_segment_lengths(
        cls,
        length_segments: Sequence[Tuple[float, float]],
    ) -> "PiecewiseLogGradient":
        """Convertit d'anciens segments (longueur_m, gradient) vers la convention v2.3."""
        require_sequence_not_bytes(length_segments, "length_segments")
        if not length_segments:
            raise ValueError("length_segments ne doit pas être vide.")
        converted: List[Tuple[float, float]] = []
        cursor = 0.0
        for segment in length_segments:
            require_sequence_not_bytes(segment, "segment")
            if len(segment) != 2:
                raise ValueError("chaque segment doit être une paire (length_m, gradient_per_m).")
            length, gradient = segment
            len_val = require_positive(length, "longueur du segment")
            grad_val = require_finite(gradient, "gradient du segment")
            converted.append((cursor, grad_val))
            cursor += len_val
            if not math.isfinite(cursor):
                raise OverflowError("la longueur cumulée des segments a débordé.")
        return cls(segments=tuple(converted))

    def integral(self, distance_m: float) -> float:
        """Évalue l'intégrale de k(u) de u=0 à u=distance_m."""
        dist = require_nonnegative(distance_m, "distance_m")
        total = 0.0
        n_segs = len(self.segments)
        for i, (start, grad) in enumerate(self.segments):
            if dist <= start:
                break
            end = self.segments[i + 1][0] if i + 1 < n_segs else dist
            width = max(0.0, min(dist, end) - start)
            contribution = grad * width
            if not math.isfinite(contribution):
                raise OverflowError("l'intégrale d'un segment de granularité a débordé.")
            total += contribution
            if not math.isfinite(total):
                raise OverflowError("l'intégrale de granularité a débordé.")
            if dist <= end:
                break
        return total

    def gradient_at(self, distance_m: float) -> float:
        """Renvoie le gradient continu à droite k(r) à une distance donnée."""
        dist = require_nonnegative(distance_m, "distance_m")
        active_grad = self.segments[0][1]
        for start, grad in self.segments:
            if dist >= start:
                active_grad = grad
            else:
                break
        return active_grad

    def scale(self, distance_m: float) -> float:
        """Facteur d'échelle exp(integral_0^r k(u) du), protégé contre le débordement."""
        factor = safe_exp(self.integral(distance_m), "facteur de granularité")
        if not math.isfinite(factor) or factor <= 0.0:
            raise OverflowError("le facteur de granularité a sous-débordé ou n'est pas fini.")
        return factor


def telemetry_resolution(
    distance_m: float,
    h0_m: float,
    profile: PiecewiseLogGradient,
) -> float:
    """Convention v2.3 : h(r) = h0 * exp(integral_0^r k(u) du)."""
    if not isinstance(profile, PiecewiseLogGradient):
        raise TypeError("profile doit être une instance de PiecewiseLogGradient.")
    dist = require_nonnegative(distance_m, "distance_m")
    h0 = require_positive(h0_m, "h0_m")
    res = h0 * safe_exp(profile.integral(dist), "telemetry exponent")
    if not math.isfinite(res) or res <= 0.0:
        raise OverflowError("la résolution télémétrique doit être strictement positive et finie.")
    return res


def telemetry_cell_volume(
    distance_m: float,
    h0_m: float,
    profile: PiecewiseLogGradient,
    dimensions: int = 3,
) -> float:
    """Convention v2.3 : volume isotrope V(r) = [h(r)]^dimensions."""
    dims = require_int_positive(dimensions, "dimensions")
    h = telemetry_resolution(distance_m, h0_m, profile)
    try:
        volume = h ** dims
    except OverflowError as exc:
        raise OverflowError(
            f"le volume de cellule a débordé pour h={h}, dimensions={dims}."
        ) from exc
    if not math.isfinite(volume) or volume <= 0.0:
        raise OverflowError("le volume de cellule doit être strictement positif et fini.")
    return volume


def telemetry_resolution_multidim(
    initial_resolution_m: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
    distance_m: float,
) -> Tuple[float, ...]:
    """Résolution télémétrique anisotrope (un profil k_j par dimension)."""
    require_sequence_not_bytes(initial_resolution_m, "initial_resolution_m")
    require_sequence_not_bytes(gradients, "gradients")
    dist = require_nonnegative(distance_m, "distance_m")
    if not initial_resolution_m or len(initial_resolution_m) != len(gradients):
        raise ValueError("Dimensions non vides et compatibles requises.")
    result: List[float] = []
    for initial, gradient in zip(initial_resolution_m, gradients):
        res_j = telemetry_resolution(dist, initial, gradient)
        result.append(res_j)
    return tuple(result)


def telemetry_cell_volume_from_sides(resolution_m: Sequence[float]) -> float:
    """Volume de cellule anisotrope : produit des résolutions axiales."""
    require_sequence_not_bytes(resolution_m, "resolution_m")
    if not resolution_m:
        raise ValueError("resolution_m ne doit pas être vide.")
    volume = 1.0
    for idx, value in enumerate(resolution_m):
        side = require_positive(value, f"resolution_m[{idx}]")
        volume *= side
        if not math.isfinite(volume) or volume <= 0.0:
            raise OverflowError("le volume de cellule anisotrope a débordé ou sous-débordé.")
    return volume


def contracted_scales(
    initial_scales_m: Sequence[float],
    contraction_rates: Sequence[float],
    distance_m: float,
) -> Tuple[float, ...]:
    """Contraction dimensionnelle anisotrope protégée contre le débordement."""
    require_sequence_not_bytes(initial_scales_m, "initial_scales_m")
    require_sequence_not_bytes(contraction_rates, "contraction_rates")
    dist = require_nonnegative(distance_m, "distance_m")
    if not initial_scales_m or len(initial_scales_m) != len(contraction_rates):
        raise ValueError("Dimensions non vides et compatibles requises.")
    result: List[float] = []
    for idx, (initial, rate) in enumerate(zip(initial_scales_m, contraction_rates)):
        init_val = require_positive(initial, f"initial_scales_m[{idx}]")
        rate_val = require_finite(rate, f"contraction_rates[{idx}]")
        exponent = _checked_neg_product(rate_val, dist, f"contraction exponent[{idx}]")
        factor = safe_exp(exponent, f"contraction factor[{idx}]")
        scaled = init_val * factor
        if not math.isfinite(scaled) or scaled <= 0.0:
            raise OverflowError(f"échelle contractée[{idx}] nulle ou non finie.")
        result.append(scaled)
    return tuple(result)


# ============================================================
# 3. STRUCTURE HOLONYMIQUE ET GÉOMÉTRIE BARYCENTRIQUE (ALIGNÉES v2.3)
# ============================================================

@dataclass(frozen=True)
class HolonymicGraph:
    """
    Multigraphe orienté étiqueté canonique, compatible octet pour octet avec v2.3
    lorsque `labels` est vide.
    """
    nodes: Tuple[str, ...]
    edges: Tuple[Tuple[str, str], ...]
    labels: Tuple[Tuple[str, str], ...] = ()
    coordinates: Tuple[Tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        require_sequence_not_bytes(self.nodes, "nodes")
        require_sequence_not_bytes(self.edges, "edges")
        require_sequence_not_bytes(self.labels, "labels")
        require_sequence_not_bytes(self.coordinates, "coordinates")

        if not self.nodes:
            raise ValueError("le graphe doit contenir au moins un nœud.")
        clean_nodes: List[str] = []
        for node in self.nodes:
            if not isinstance(node, str) or not node.strip():
                raise ValueError("les identifiants de nœuds doivent être des chaînes non vides.")
            clean_nodes.append(node.strip())
        if len(set(clean_nodes)) != len(clean_nodes):
            raise ValueError("les nœuds doivent être uniques.")
        node_set = set(clean_nodes)

        clean_edges: List[Tuple[str, str]] = []
        for edge in self.edges:
            if not isinstance(edge, tuple) or len(edge) != 2:
                raise ValueError("chaque arête doit être un 2-tuple de nœuds déclarés.")
            src, tgt = edge
            if not isinstance(src, str) or not isinstance(tgt, str):
                raise ValueError("les extrémités d'une arête doivent être des chaînes.")
            src_c, tgt_c = src.strip(), tgt.strip()
            if src_c not in node_set or tgt_c not in node_set:
                raise ValueError("chaque arête doit relier deux nœuds déclarés.")
            clean_edges.append((src_c, tgt_c))

        clean_labels: List[Tuple[str, str]] = []
        seen_label_nodes = set()
        for entry in self.labels:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError("chaque label doit être un 2-tuple (nœud, étiquette).")
            node, text = entry
            if not isinstance(node, str) or not isinstance(text, str):
                raise ValueError("le nœud et l'étiquette d'un label doivent être des chaînes.")
            node_c, text_c = node.strip(), text.strip()
            if not text_c:
                raise ValueError("le texte d'un label ne doit pas être vide.")
            if node_c not in node_set:
                raise ValueError(f"label associé à un nœud inconnu : {node_c}.")
            if node_c in seen_label_nodes:
                raise ValueError(f"labels dupliqués pour le nœud : {node_c}.")
            seen_label_nodes.add(node_c)
            clean_labels.append((node_c, text_c))

        clean_coords: List[Tuple[float, ...]] = []
        if self.coordinates:
            if len(self.coordinates) != len(clean_nodes):
                raise ValueError("nombre de coordonnées incompatible avec les nœuds.")
            dimensions: Optional[int] = None
            for i, point in enumerate(self.coordinates):
                require_sequence_not_bytes(point, f"coordinates[{i}]")
                if dimensions is None:
                    dimensions = len(point)
                    if dimensions == 0:
                        raise ValueError("coordonnées sans dimension.")
                elif len(point) != dimensions:
                    raise ValueError("coordonnées de dimensions différentes.")
                clean_coords.append(
                    tuple(require_finite(val, f"coordinates[{i}][{d}]") for d, val in enumerate(point))
                )

        object.__setattr__(self, "nodes", tuple(clean_nodes))
        object.__setattr__(self, "edges", tuple(clean_edges))
        object.__setattr__(self, "labels", tuple(clean_labels))
        object.__setattr__(self, "coordinates", tuple(clean_coords))

    def canonical_payload(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "nodes": sorted(self.nodes),
            "edges": sorted([list(edge) for edge in self.edges]),
        }
        if self.labels:
            payload["labels"] = sorted([list(label) for label in self.labels])
        return payload

    def signature(self) -> str:
        payload = json.dumps(
            self.canonical_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def contract_graph_barycentric(
    graph: HolonymicGraph,
    contraction_rates: Sequence[float],
    distance_m: float,
) -> HolonymicGraph:
    """
    Contraction barycentrique invariante par translation :
      x_i(r) = x_bar + (x_i(0) - x_bar) * exp(-c * r)
    """
    if not isinstance(graph, HolonymicGraph):
        raise TypeError("graph doit être une instance de HolonymicGraph.")
    require_sequence_not_bytes(contraction_rates, "contraction_rates")
    dist = require_nonnegative(distance_m, "distance_m")
    if not graph.coordinates:
        return graph

    n = len(graph.coordinates)
    dimensions = len(graph.coordinates[0])
    if len(contraction_rates) != dimensions:
        raise ValueError("taux incompatibles avec la dimension des coordonnées.")

    barycenter = [
        math.fsum(pt[d] for pt in graph.coordinates) / n
        for d in range(dimensions)
    ]
    factors: List[float] = []
    for d, rate in enumerate(contraction_rates):
        rate_val = require_finite(rate, f"contraction_rates[{d}]")
        exponent = _checked_neg_product(rate_val, dist, f"barycentric exponent[{d}]")
        factors.append(safe_exp(exponent, f"barycentric factor[{d}]"))

    contracted_coordinates: List[Tuple[float, ...]] = []
    for i, point in enumerate(graph.coordinates):
        coords: List[float] = []
        for d in range(dimensions):
            val = barycenter[d] + (point[d] - barycenter[d]) * factors[d]
            if not math.isfinite(val):
                raise OverflowError(f"coordonnée contractée non finie pour le point {i}, axe {d}.")
            coords.append(val)
        contracted_coordinates.append(tuple(coords))

    return HolonymicGraph(
        nodes=graph.nodes,
        edges=graph.edges,
        labels=graph.labels,
        coordinates=tuple(contracted_coordinates),
    )


def encode_holonymic_code(graph: HolonymicGraph) -> str:
    """Encode le payload canonique du graphe en base64 URL-safe."""
    if not isinstance(graph, HolonymicGraph):
        raise TypeError("graph doit être une instance de HolonymicGraph.")
    raw = json.dumps(
        graph.canonical_payload(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_holonymic_code(code: str) -> HolonymicGraph:
    """Décode et valide strictement un code holonymique (schéma v2.3 ou étendu avec labels)."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code doit être une chaîne non vide.")
    code_clean = code.strip()
    try:
        raw = base64.b64decode(code_clean.encode("ascii"), altchars=b"-_", validate=True)
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeEncodeError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("encodage base64 holonymique invalide ou corrompu.") from exc

    if not isinstance(payload, dict):
        raise ValueError("schéma de payload holonymique invalide (dict attendu).")
    keys = set(payload.keys())
    if keys not in ({"nodes", "edges"}, {"nodes", "edges", "labels"}):
        raise ValueError("schéma de payload holonymique invalide.")

    nodes = payload["nodes"]
    edges = payload["edges"]
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("nodes et edges doivent être des listes JSON.")
    if any(not isinstance(n, str) for n in nodes):
        raise ValueError("tous les nœuds doivent être des chaînes.")

    normalized_edges: List[Tuple[str, str]] = []
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or not all(isinstance(x, str) for x in edge):
            raise ValueError("chaque arête doit être une liste de deux chaînes.")
        normalized_edges.append((edge[0], edge[1]))

    normalized_labels: List[Tuple[str, str]] = []
    if "labels" in payload:
        labels = payload["labels"]
        if not isinstance(labels, list):
            raise ValueError("labels doit être une liste JSON.")
        for entry in labels:
            if not isinstance(entry, list) or len(entry) != 2 or not all(isinstance(x, str) for x in entry):
                raise ValueError("chaque label doit être une liste de deux chaînes.")
            normalized_labels.append((entry[0], entry[1]))

    return HolonymicGraph(
        nodes=tuple(nodes),
        edges=tuple(normalized_edges),
        labels=tuple(normalized_labels),
    )


# ============================================================
# 4. ÉNERGIE (ALIGNÉE v2.3 + MULTIDIM) ET DOMAINES RADIAUX
# ============================================================

@dataclass(frozen=True)
class EnergyProfile:
    """
    Paramètres du profil énergétique de propagation (convention exacte v2.3) :
      dE/dr = - (baseline_loss_per_m + kappa0 * (V(r) / V0)^beta)
    """
    initial_energy: float
    baseline_loss_per_m: float
    kappa0: float
    initial_cell_volume: Optional[float] = None
    beta: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_energy", require_nonnegative(self.initial_energy, "initial_energy"))
        object.__setattr__(self, "baseline_loss_per_m", require_nonnegative(self.baseline_loss_per_m, "baseline_loss_per_m"))
        object.__setattr__(self, "kappa0", require_nonnegative(self.kappa0, "kappa0"))
        if self.initial_cell_volume is not None:
            object.__setattr__(self, "initial_cell_volume", require_positive(self.initial_cell_volume, "initial_cell_volume"))
        object.__setattr__(self, "beta", require_nonnegative(self.beta, "beta"))


@dataclass(frozen=True)
class EnergySampledProfile:
    """Sortie échantillonnée d'une propagation énergétique (bornée à >= 0.0)."""
    distances_m: Tuple[float, ...]
    energies_j: Tuple[float, ...]
    marginal_cost_j_per_m: Tuple[float, ...]
    cell_volumes_m3: Tuple[float, ...]
    exact_analytical: bool = True
    clamped: bool = False


def _validate_distances_grid(distances_m: Sequence[float]) -> List[float]:
    require_sequence_not_bytes(distances_m, "distances_m")
    if not distances_m:
        raise ValueError("distances_m ne doit pas être vide.")
    distances = [require_nonnegative(d, f"distances_m[{i}]") for i, d in enumerate(distances_m)]
    if abs(distances[0]) > _EPS:
        raise ValueError("distances_m doit débuter à 0.0.")
    for prev, curr in zip(distances, distances[1:]):
        if curr <= prev:
            raise ValueError("distances_m doit être strictement croissante.")
    return distances


def _effective_initial_cell_volume_multidim(
    profile: EnergyProfile,
    initial_resolution_m: Sequence[float],
) -> float:
    geometric_v0 = telemetry_cell_volume_from_sides(initial_resolution_m)
    supplied_v0 = profile.initial_cell_volume
    if supplied_v0 is not None and not math.isclose(
        supplied_v0,
        geometric_v0,
        rel_tol=1e-12,
        abs_tol=0.0,
    ):
        raise ValueError(
            "initial_cell_volume doit égaler le produit géométrique des résolutions initiales."
        )
    return geometric_v0


def _checked_cell_ratio_power(
    cell_volume: float,
    effective_v0: float,
    beta: float,
) -> float:
    ratio = cell_volume / effective_v0
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise OverflowError("le rapport de volume cellulaire doit être strictement positif et fini.")
    try:
        powered = ratio ** beta
    except OverflowError as exc:
        raise OverflowError("la puissance du rapport de volume cellulaire a débordé.") from exc
    if not math.isfinite(powered) or powered < 0.0:
        raise OverflowError("la puissance du rapport de volume cellulaire doit être finie et >= 0.")
    return powered


def _union_breakpoints(
    r_start: float,
    r_end: float,
    gradients: Sequence[PiecewiseLogGradient],
) -> List[float]:
    pts = {r_start, r_end}
    for g in gradients:
        for seg_start, _ in g.segments:
            if r_start < seg_start < r_end:
                pts.add(seg_start)
    return sorted(pts)


def _integrate_loss_subinterval_multidim(
    r_start: float,
    r_end: float,
    profile: EnergyProfile,
    initial_resolution_m: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
) -> float:
    """
    Intégration analytique exacte par morceaux de la perte énergétique pour des
    gradients potentiellement anisotropes sur [r_start, r_end].
    """
    if r_end <= r_start:
        return 0.0

    effective_v0 = _effective_initial_cell_volume_multidim(profile, initial_resolution_m)
    break_points = _union_breakpoints(r_start, r_end, gradients)

    total_loss = 0.0
    for u0, u1 in zip(break_points, break_points[1:]):
        du = u1 - u0
        baseline_cost = profile.baseline_loss_per_m * du
        if not math.isfinite(baseline_cost):
            raise OverflowError("la perte énergétique de base a débordé.")

        if profile.kappa0 == 0.0:
            total_loss += baseline_cost
            if not math.isfinite(total_loss):
                raise OverflowError("la perte énergétique totale a débordé.")
            continue

        # Rapport exact (V(u0) / V0)^beta via somme des intégrales logarithmiques
        log_ratio_sum = math.fsum(g.integral(u0) for g in gradients)
        if not math.isfinite(log_ratio_sum):
            raise OverflowError("l'exposant de volume à u0 a débordé.")
        ratio_0 = safe_exp(profile.beta * log_ratio_sum, "rapport de volume initial du sous-intervalle")
        # Cohérence géométrique implicite si initial_resolution_m est valide
        if not math.isfinite(effective_v0) or effective_v0 <= 0.0:
            raise OverflowError("volume initial effectif invalide.")

        k_sum = math.fsum(g.gradient_at(u0) for g in gradients)
        gamma = profile.beta * k_sum
        if not math.isfinite(gamma):
            raise OverflowError("le taux exponentiel gamma a débordé.")

        x = gamma * du
        if not math.isfinite(x):
            raise OverflowError("l'exposant gamma * du a débordé.")

        if gamma == 0.0:
            kappa_cost = profile.kappa0 * ratio_0 * du
        elif abs(x) < _TAYLOR_TOL:
            kappa_cost = profile.kappa0 * ratio_0 * du * (1.0 + 0.5 * x)
        else:
            exp_term = safe_expm1(x, "gamma integration")
            kappa_cost = (profile.kappa0 * ratio_0 / gamma) * exp_term

        if not math.isfinite(kappa_cost) or kappa_cost < -_EPS:
            raise OverflowError("la perte énergétique liée à la granularité est invalide.")
        total_loss += baseline_cost + max(0.0, kappa_cost)
        if not math.isfinite(total_loss):
            raise OverflowError("la perte énergétique totale a débordé.")

    return total_loss


def compute_energy_profile_multidim(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    initial_resolution_m: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
    exact_analytical: bool = True,
) -> EnergySampledProfile:
    """
    Calcule un profil énergétique échantillonné pour des gradients potentiellement
    anisotropes. Par défaut : intégration analytique exacte par morceaux.
    """
    if not isinstance(profile, EnergyProfile):
        raise TypeError("profile doit être une instance de EnergyProfile.")
    if not isinstance(exact_analytical, bool):
        raise TypeError("exact_analytical doit être un booléen.")
    require_sequence_not_bytes(initial_resolution_m, "initial_resolution_m")
    require_sequence_not_bytes(gradients, "gradients")
    if not initial_resolution_m or len(initial_resolution_m) != len(gradients):
        raise ValueError("initial_resolution_m et gradients doivent être non vides et de même taille.")
    for idx, g in enumerate(gradients):
        if not isinstance(g, PiecewiseLogGradient):
            raise TypeError(f"gradients[{idx}] doit être une instance de PiecewiseLogGradient.")

    distances = _validate_distances_grid(distances_m)
    effective_v0 = _effective_initial_cell_volume_multidim(profile, initial_resolution_m)

    volumes: List[float] = []
    costs: List[float] = []
    for dist in distances:
        res_vec = telemetry_resolution_multidim(initial_resolution_m, gradients, dist)
        cell_vol = telemetry_cell_volume_from_sides(res_vec)
        volumes.append(cell_vol)
        if profile.kappa0 == 0.0:
            costs.append(0.0)
        else:
            ratio_pow = _checked_cell_ratio_power(cell_vol, effective_v0, profile.beta)
            cost_val = profile.kappa0 * ratio_pow
            if not math.isfinite(cost_val):
                raise OverflowError("le coût énergétique marginal a débordé.")
            costs.append(cost_val)

    energies: List[float] = [profile.initial_energy]
    energy = profile.initial_energy
    clamped = False
    for idx in range(1, len(distances)):
        prev_d, curr_d = distances[idx - 1], distances[idx]
        if exact_analytical:
            loss = _integrate_loss_subinterval_multidim(
                prev_d, curr_d, profile, initial_resolution_m, gradients
            )
        else:
            rate_prev = profile.baseline_loss_per_m + costs[idx - 1]
            rate_curr = profile.baseline_loss_per_m + costs[idx]
            loss = 0.5 * (rate_prev + rate_curr) * (curr_d - prev_d)
            if not math.isfinite(loss):
                raise OverflowError("la perte trapézoïdale a débordé.")
        raw_next = energy - loss
        if raw_next < 0.0:
            clamped = True
            energy = 0.0
        else:
            energy = raw_next
        energies.append(energy)

    return EnergySampledProfile(
        distances_m=tuple(distances),
        energies_j=tuple(energies),
        marginal_cost_j_per_m=tuple(costs),
        cell_volumes_m3=tuple(volumes),
        exact_analytical=exact_analytical,
        clamped=clamped,
    )


def compute_energy_profile(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    h0_m: float,
    granularity: PiecewiseLogGradient,
    dimensions: int = 3,
    exact_analytical: bool = True,
) -> Tuple[Tuple[float, float, float], ...]:
    """
    Interface isotrope alignée exactement sur biofield_holonymic_contraction_audit.py v2.3.
    Renvoie des lignes (distance_m, cell_volume, non_negative_energy).
    """
    dims = require_int_positive(dimensions, "dimensions")
    h0 = require_positive(h0_m, "h0_m")
    if not isinstance(granularity, PiecewiseLogGradient):
        raise TypeError("granularity doit être une instance de PiecewiseLogGradient.")
    sampled = compute_energy_profile_multidim(
        distances_m=distances_m,
        profile=profile,
        initial_resolution_m=(h0,) * dims,
        gradients=(granularity,) * dims,
        exact_analytical=exact_analytical,
    )
    return tuple(zip(sampled.distances_m, sampled.cell_volumes_m3, sampled.energies_j))


def find_energy_limit_exact_multidim(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    initial_resolution_m: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """Racine continue exacte (indépendante de la grille) par bissection avant troncature."""
    if not isinstance(profile, EnergyProfile):
        raise TypeError("profile doit être une instance de EnergyProfile.")
    require_sequence_not_bytes(initial_resolution_m, "initial_resolution_m")
    require_sequence_not_bytes(gradients, "gradients")
    if not initial_resolution_m or len(initial_resolution_m) != len(gradients):
        raise ValueError("initial_resolution_m et gradients doivent être non vides et de même taille.")
    for idx, g in enumerate(gradients):
        if not isinstance(g, PiecewiseLogGradient):
            raise TypeError(f"gradients[{idx}] doit être une instance de PiecewiseLogGradient.")

    min_e = require_nonnegative(minimum_energy, "minimum_energy")
    distances = _validate_distances_grid(distances_m)
    _effective_initial_cell_volume_multidim(profile, initial_resolution_m)

    energy = profile.initial_energy
    prev_d = distances[0]
    if energy <= min_e:
        return prev_d

    for curr_d in distances[1:]:
        interval_loss = _integrate_loss_subinterval_multidim(
            prev_d, curr_d, profile, initial_resolution_m, gradients
        )
        end_energy = energy - interval_loss
        if end_energy <= min_e:
            required_loss = energy - min_e
            if required_loss <= _EPS:
                return prev_d
            lower, upper = prev_d, curr_d
            for _ in range(80):
                midpoint = lower + 0.5 * (upper - lower)
                if midpoint == lower or midpoint == upper:
                    break
                partial_loss = _integrate_loss_subinterval_multidim(
                    prev_d, midpoint, profile, initial_resolution_m, gradients
                )
                if partial_loss >= required_loss:
                    upper = midpoint
                else:
                    lower = midpoint
            return lower + 0.5 * (upper - lower)
        energy = end_energy
        prev_d = curr_d

    return None


def find_energy_limit_exact(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    h0_m: float,
    granularity: PiecewiseLogGradient,
    dimensions: int = 3,
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """Interface isotrope exacte alignée sur v2.3."""
    dims = require_int_positive(dimensions, "dimensions")
    h0 = require_positive(h0_m, "h0_m")
    if not isinstance(granularity, PiecewiseLogGradient):
        raise TypeError("granularity doit être une instance de PiecewiseLogGradient.")
    return find_energy_limit_exact_multidim(
        distances_m=distances_m,
        profile=profile,
        initial_resolution_m=(h0,) * dims,
        gradients=(granularity,) * dims,
        minimum_energy=minimum_energy,
    )


def _validate_profile_row(row: object) -> Tuple[float, float, float]:
    if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, (tuple, list)) or len(row) != 3:
        raise ValueError("chaque ligne doit être un triplet (distance, cell_volume, energy).")
    dist, cell, energy = row
    return (
        require_nonnegative(dist, "distance"),
        require_nonnegative(cell, "cell_volume"),
        require_nonnegative(energy, "energy"),
    )


def find_energy_limit(
    profile_rows: Sequence[Tuple[float, float, float]],
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """Convention v2.3 : première distance échantillonnée où energy <= minimum_energy."""
    require_sequence_not_bytes(profile_rows, "profile_rows")
    min_e = require_nonnegative(minimum_energy, "minimum_energy")
    if not profile_rows:
        raise ValueError("profile_rows ne doit pas être vide.")
    prev_d = -math.inf
    prev_e = math.inf
    for row in profile_rows:
        dist, _cell, e_val = _validate_profile_row(row)
        if dist <= prev_d:
            raise ValueError("les distances du profil doivent être strictement croissantes.")
        if e_val > prev_e + _EPS:
            raise ValueError("le profil énergétique doit être monotone décroissant.")
        if e_val <= min_e:
            return dist
        prev_d = dist
        prev_e = e_val
    return None


def find_energy_limit_interpolated(
    profile_rows: Sequence[Tuple[float, float, float]],
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """Estimation linéaire par morceaux entre points échantillonnés (convention v2.3)."""
    require_sequence_not_bytes(profile_rows, "profile_rows")
    min_e = require_nonnegative(minimum_energy, "minimum_energy")
    if not profile_rows:
        raise ValueError("profile_rows ne doit pas être vide.")
    prev_d: Optional[float] = None
    prev_e: Optional[float] = None
    for row in profile_rows:
        dist, _cell, e_val = _validate_profile_row(row)
        if prev_d is not None and prev_e is not None:
            if dist <= prev_d:
                raise ValueError("les distances du profil doivent être strictement croissantes.")
            if e_val > prev_e + _EPS:
                raise ValueError("le profil énergétique doit être monotone décroissant.")
            if e_val <= min_e:
                drop = prev_e - e_val
                if drop <= _EPS:
                    return dist
                frac = (prev_e - min_e) / drop
                est = prev_d + frac * (dist - prev_d)
                if not math.isfinite(est):
                    raise OverflowError("la limite énergétique interpolée n'est pas finie.")
                return est
        elif e_val <= min_e:
            return dist
        prev_d = dist
        prev_e = e_val
    return None


@dataclass(frozen=True)
class RadialDomain:
    """Intervalle radial 1D [start_m, end_m] (convention v2.3)."""
    start_m: float
    end_m: float

    def __post_init__(self) -> None:
        start = require_nonnegative(self.start_m, "start_m")
        end = require_nonnegative(self.end_m, "end_m")
        if end < start:
            raise ValueError("end_m doit être >= start_m.")
        object.__setattr__(self, "start_m", start)
        object.__setattr__(self, "end_m", end)

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m


def compute_radial_overlap(first: RadialDomain, second: RadialDomain) -> Optional[Tuple[float, float]]:
    if not isinstance(first, RadialDomain) or not isinstance(second, RadialDomain):
        raise TypeError("les arguments doivent être des instances de RadialDomain.")
    start = max(first.start_m, second.start_m)
    end = min(first.end_m, second.end_m)
    return (start, end) if end > start else None


def radial_overlap_length(first: RadialDomain, second: RadialDomain) -> float:
    if not isinstance(first, RadialDomain) or not isinstance(second, RadialDomain):
        raise TypeError("les arguments doivent être des instances de RadialDomain.")
    return max(0.0, min(first.end_m, second.end_m) - max(first.start_m, second.start_m))


def radial_overlap_fraction(first: RadialDomain, second: RadialDomain) -> float:
    """Indice de Jaccard 1D : Intersection / Union (convention v2.3)."""
    overlap = radial_overlap_length(first, second)
    union = first.length_m + second.length_m - overlap
    if union <= _EPS:
        return 1.0 if abs(first.start_m - second.start_m) <= _EPS else 0.0
    return overlap / union


def latent_availability(
    depth: float,
    depth_scale: float,
    baseline: float = 1.0,
) -> float:
    """Convention v2.3 : A(d) = baseline * exp(-depth / depth_scale)."""
    d = require_nonnegative(depth, "depth")
    s = require_positive(depth_scale, "depth_scale")
    b = require_probability(baseline, "baseline")
    exponent = -d / s
    if not math.isfinite(exponent):
        raise OverflowError("l'exposant de décroissance de disponibilité a débordé.")
    return min(1.0, max(0.0, b * safe_exp(exponent, "availability decay")))


def formation_energy(
    depth: float,
    base_energy: float,
    formation_cost_per_depth: float,
) -> float:
    """Convention v2.3 : E_form = E_base + c_form * depth."""
    d = require_nonnegative(depth, "depth")
    e_base = require_nonnegative(base_energy, "base_energy")
    c_form = require_nonnegative(formation_cost_per_depth, "formation_cost_per_depth")
    result = e_base + c_form * d
    if not math.isfinite(result):
        raise OverflowError("l'énergie de formation a débordé.")
    return result


def reactivation_energy(
    depth: float,
    minimum_energy: float,
    reconstruction_energy: float,
    repetition_count: int,
    learning_rate: float,
) -> float:
    """
    Convention v2.3 :
      E_react(n) = E_min + E_reconstruction / (1 + learning_rate * n).

    `depth` est validé mais n'intervient pas directement dans cette équation.
    """
    require_nonnegative(depth, "depth")
    e_min = require_nonnegative(minimum_energy, "minimum_energy")
    e_rec = require_nonnegative(reconstruction_energy, "reconstruction_energy")
    n = require_int_nonnegative(repetition_count, "repetition_count")
    lr = require_nonnegative(learning_rate, "learning_rate")
    denom = 1.0 + lr * n
    if not math.isfinite(denom):
        return e_min
    result = e_min + e_rec / denom
    if not math.isfinite(result):
        raise OverflowError("l'énergie de réactivation a débordé.")
    return result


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
    cross_session_icc: Optional[float]
    is_distinct_from_null: bool
    is_statistically_informative: bool
    is_reproducible: bool
    is_inconclusive: bool
    is_falsified: bool
    verdict: str
    note: str
    raw_mutual_information_bits: float = 0.0
    mi_bias_correction_bits: float = 0.0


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
    sample_std_m: float = 0.0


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


def compute_effective_volume_ipr(
    amplitudes: Sequence[float],
    voxel_volume_m3: float,
) -> float:
    """
    Volume effectif via ratio de participation inverse normalisé en L1 :
      p_i = |a_i| / sum_j |a_j|,  V_eff = V_voxel / sum_i p_i^2.
    (Distinct d'une normalisation énergétique L2 en p_i = a_i^2 / sum_j a_j^2.)
    """
    require_sequence_not_bytes(amplitudes, "amplitudes")
    vox_vol = require_positive(voxel_volume_m3, "voxel_volume_m3")
    if not amplitudes:
        raise ValueError("amplitudes ne doit pas être vide.")
    abs_vals = [abs(require_finite(a, f"amplitudes[{i}]")) for i, a in enumerate(amplitudes)]
    total_l1 = math.fsum(abs_vals)
    if total_l1 <= 0.0:
        return 0.0
    ipr = math.fsum((a / total_l1) ** 2 for a in abs_vals)
    return vox_vol / ipr if ipr > 0.0 else 0.0


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def audit_q1_biological_pertinence(
    active_voxel_amplitudes: Sequence[float],
    voxel_volume_m3: float,
    task_labels: Sequence[int],
    null_surrogate_runs: Sequence[Sequence[float]],
    icc_session_replicates: Optional[Sequence[Sequence[float]]] = None,
    min_icc_threshold: float = 0.70,
    z_score_threshold: float = 2.0,
) -> Q1BiologicalPertinenceResult:
    """
    Q1 : Teste la modulation fonctionnelle face à des substituts nuls réels.
    - Rejette le faux z-score par division par EPSILON quand var_null == 0.
    - Applique la correction de biais de Miller-Madow sur l'information mutuelle
      du tableau 2x2 (et conserve la valeur brute dans `raw_mutual_information_bits`).
    - Distingue absence de réplicats / ICC indéfini d'une réfutation empirique.
    """
    require_sequence_not_bytes(active_voxel_amplitudes, "active_voxel_amplitudes")
    require_sequence_not_bytes(task_labels, "task_labels")
    require_sequence_not_bytes(null_surrogate_runs, "null_surrogate_runs")
    vox_vol = require_positive(voxel_volume_m3, "voxel_volume_m3")
    min_icc = require_finite(min_icc_threshold, "min_icc_threshold")
    if min_icc > 1.0:
        raise ValueError("min_icc_threshold ne peut pas dépasser 1.0.")
    z_thr = require_positive(z_score_threshold, "z_score_threshold")

    n = len(active_voxel_amplitudes)
    if n == 0 or len(task_labels) != n:
        raise ValueError("Séries non vides et de même taille requises.")
    amps = [require_finite(a, f"active_voxel_amplitudes[{i}]") for i, a in enumerate(active_voxel_amplitudes)]
    labels = [require_int_nonnegative(lbl, f"task_labels[{i}]") for i, lbl in enumerate(task_labels)]

    if len(null_surrogate_runs) < 2:
        raise ValueError("Au moins 2 substituts nuls requis.")
    for idx, run in enumerate(null_surrogate_runs):
        require_sequence_not_bytes(run, f"null_surrogate_runs[{idx}]")
        if len(run) != n:
            raise ValueError(f"null_surrogate_runs[{idx}] doit avoir la même longueur que active_voxel_amplitudes.")

    v_p_real = compute_effective_volume_ipr(amps, vox_vol)
    null_vp_values = [compute_effective_volume_ipr(s, vox_vol) for s in null_surrogate_runs]
    mean_null = math.fsum(null_vp_values) / len(null_vp_values)
    var_null = math.fsum((v - mean_null) ** 2 for v in null_vp_values) / (len(null_vp_values) - 1)

    if var_null > 0.0:
        std_null = math.sqrt(var_null)
        z_score = (v_p_real - mean_null) / std_null
        is_distinct = abs(z_score) >= z_thr
    else:
        std_null = 0.0
        diff = v_p_real - mean_null
        tol = _EPS * max(1.0, abs(mean_null))
        if abs(diff) <= tol:
            z_score = 0.0
            is_distinct = False
        else:
            z_score = math.copysign(math.inf, diff)
            is_distinct = True

    median_amp = _median(amps)
    contingency = [[0, 0], [0, 0]]
    for amp, label in zip(amps, labels):
        bin_idx = 1 if amp > median_amp else 0
        lbl_idx = 1 if label > 0 else 0
        contingency[bin_idx][lbl_idx] += 1

    raw_mi = 0.0
    row_totals = [contingency[0][0] + contingency[0][1], contingency[1][0] + contingency[1][1]]
    col_totals = [contingency[0][0] + contingency[1][0], contingency[0][1] + contingency[1][1]]
    for i in range(2):
        for j in range(2):
            count_ij = contingency[i][j]
            if count_ij > 0:
                p_ij = count_ij / n
                p_i = row_totals[i] / n
                p_j = col_totals[j] / n
                raw_mi += p_ij * math.log2(p_ij / (p_i * p_j))

    non_empty_rows = sum(1 for r_sum in row_totals if r_sum > 0)
    non_empty_cols = sum(1 for c_sum in col_totals if c_sum > 0)
    dof_mi = max(0, (non_empty_rows - 1) * (non_empty_cols - 1))
    mi_bias = dof_mi / (2.0 * n * math.log(2.0))
    mi_corrected = max(0.0, raw_mi - mi_bias)
    is_informative = mi_corrected > 0.02

    z_label = f"{z_score:.2f}" if math.isfinite(z_score) else ("+inf" if z_score > 0 else "-inf")

    if icc_session_replicates is None:
        icc_val: Optional[float] = None
        is_reproducible = False
        is_inconclusive = True
        is_falsified = False
        verdict = "INDÉTERMINÉ_REPRODUCTIBILITÉ_NON_ÉVALUÉE"
        if is_distinct and is_informative:
            note = (
                f"Modulation distincte et informative (Z={z_label}, MI_corr={mi_corrected:.3f} bits, "
                f"MI_brute={raw_mi:.3f} bits), statut suspendu faute de réplicats de session."
            )
        else:
            note = (
                f"Modulation non établie face aux substituts (Z={z_label}, MI_corr={mi_corrected:.3f} bits, "
                f"MI_brute={raw_mi:.3f} bits) et reproductibilité non évaluée faute de réplicats de session."
            )
    else:
        icc_raw = compute_icc_2_1_untruncated(icc_session_replicates)
        icc_val = icc_raw
        if math.isnan(icc_raw):
            is_reproducible = False
            if is_distinct and is_informative:
                is_inconclusive = True
                is_falsified = False
                verdict = "INDÉTERMINÉ_ICC_INDÉFINI"
                note = (
                    f"Modulation distincte et informative (Z={z_label}, MI_corr={mi_corrected:.3f} bits), "
                    "mais ICC(2,1) mathématiquement indéfini (variance nulle ou dénominateur nul)."
                )
            else:
                is_inconclusive = False
                is_falsified = True
                verdict = "RÉFUTÉ_NON_BIOLOGIQUEMENT_PERTINENT"
                note = (
                    f"Z={z_label}, MI_corr={mi_corrected:.3f} bits (MI_brute={raw_mi:.3f} bits), "
                    "ICC(2,1) indéfini (variance nulle ou dénominateur nul)."
                )
        else:
            is_reproducible = icc_raw >= min_icc
            is_inconclusive = False
            is_falsified = not (is_distinct and is_informative and is_reproducible)
            verdict = (
                "PERTINENCE_VALIDÉE_OPÉRATIONNELLEMENT"
                if not is_falsified
                else "RÉFUTÉ_NON_BIOLOGIQUEMENT_PERTINENT"
            )
            note = (
                f"Z={z_label}, MI_corr={mi_corrected:.3f} bits (MI_brute={raw_mi:.3f} bits), "
                f"ICC(2,1)={icc_raw:.3f}."
            )

    return Q1BiologicalPertinenceResult(
        v_p_measured_m3=v_p_real,
        v_p_null_mean_m3=mean_null,
        v_p_null_std_m3=std_null,
        z_score_vs_null=z_score,
        mutual_information_bits=mi_corrected,
        cross_session_icc=icc_val,
        is_distinct_from_null=is_distinct,
        is_statistically_informative=is_informative,
        is_reproducible=is_reproducible,
        is_inconclusive=is_inconclusive,
        is_falsified=is_falsified,
        verdict=verdict,
        note=note,
        raw_mutual_information_bits=raw_mi,
        mi_bias_correction_bits=mi_bias,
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
    - u_A(r_bar) = s / sqrt(n) (dispersion sur la moyenne) ;
    - u(delta_r) = delta_r / sqrt(12) (loi rectangulaire nominale) ;
    - u_grad = bruit / gradient ;
    - Écart inter-sessions symétrique ;
    - Seuil SNR exact : threshold_t / sensor_noise_floor_t >= 3.0.
    """
    require_sequence_not_bytes(measured_radii_m, "measured_radii_m")
    require_sequence_not_bytes(cross_session_radii_m, "cross_session_radii_m")
    thr = require_positive(threshold_t, "threshold_t")
    noise = require_positive(sensor_noise_floor_t, "sensor_noise_floor_t")
    grad = require_positive(field_gradient_t_per_m, "field_gradient_t_per_m")
    res_nom = require_nonnegative(instrumental_nominal_resolution_m, "instrumental_nominal_resolution_m")

    if len(measured_radii_m) < 2 or len(cross_session_radii_m) < 2:
        raise ValueError("Au moins 2 mesures par session requises.")
    radii_1 = [require_nonnegative(r, f"measured_radii_m[{i}]") for i, r in enumerate(measured_radii_m)]
    radii_2 = [require_nonnegative(r, f"cross_session_radii_m[{i}]") for i, r in enumerate(cross_session_radii_m)]

    snr = thr / noise
    snr_db = 20.0 * math.log10(snr)

    mean_r = math.fsum(radii_1) / len(radii_1)
    var_disp = math.fsum((r - mean_r) ** 2 for r in radii_1) / (len(radii_1) - 1)
    sample_std = math.sqrt(var_disp)
    u_disp_mean = sample_std / math.sqrt(len(radii_1))

    sigma_gradient = noise / grad
    u_instrumental = res_nom / math.sqrt(12.0)
    sigma_total = math.hypot(u_disp_mean, u_instrumental, sigma_gradient)

    mean_sess2 = math.fsum(radii_2) / len(radii_2)
    sym_ref = 0.5 * (abs(mean_r) + abs(mean_sess2))
    reproducibility_err_pct = 0.0 if sym_ref == 0.0 else (abs(mean_r - mean_sess2) / sym_ref) * 100.0

    resolvable = (
        (mean_r > 0.0)
        and (snr >= 3.0)
        and (sigma_total < mean_r * 0.25)
        and (reproducibility_err_pct <= 20.0)
    )
    is_falsified = not resolvable

    verdict = "MESURABLE_MÉTROLOGIQUEMENT" if not is_falsified else "RÉFUTÉ_EXPÉRIMENTALEMENT_NON_MESURABLE"
    note = (
        f"SNR={snr_db:.2f} dB (ratio={snr:.3f}), u_tot={sigma_total*1e3:.2f} mm "
        f"(u_A_moy={u_disp_mean*1e3:.2f} mm [s={sample_std*1e3:.2f} mm], "
        f"grad={sigma_gradient*1e3:.2f} mm, inst={u_instrumental*1e3:.2f} mm), "
        f"err_sym={reproducibility_err_pct:.2f}%."
    )

    return Q2ExperimentalMeasurabilityResult(
        noise_floor_t=noise,
        threshold_t=thr,
        snr_db=snr_db,
        boundary_radius_m=mean_r,
        dispersion_uncertainty_m=u_disp_mean,
        gradient_uncertainty_m=sigma_gradient,
        instrumental_standard_uncertainty_m=u_instrumental,
        total_spatial_uncertainty_m=sigma_total,
        cross_session_error_pct=reproducibility_err_pct,
        is_physically_resolvable=resolvable,
        is_falsified=is_falsified,
        verdict=verdict,
        note=note,
        sample_std_m=sample_std,
    )


def audit_q3_behavioral_coupling(
    v_p_series: Sequence[float],
    subjective_reports: Sequence[float],
) -> Q3BehavioralCouplingResult:
    """
    Q3 : Covariance statistique et sélection AICc (sous hypothèse d'observations
    indépendantes — aucune correction d'autocorrélation temporelle).
    Verrou ontologique absolu : ontological_identity_proven = False.
    """
    require_sequence_not_bytes(v_p_series, "v_p_series")
    require_sequence_not_bytes(subjective_reports, "subjective_reports")
    n = len(v_p_series)
    if n != len(subjective_reports) or n < 6:
        raise ValueError("Au moins 6 observations synchronisées requises.")

    vp = [require_finite(v, f"v_p_series[{i}]") for i, v in enumerate(v_p_series)]
    rep = [require_finite(s, f"subjective_reports[{i}]") for i, s in enumerate(subjective_reports)]

    mean_v = math.fsum(vp) / n
    mean_s = math.fsum(rep) / n
    cov = math.fsum((v - mean_v) * (s - mean_s) for v, s in zip(vp, rep))
    var_v = math.fsum((v - mean_v) ** 2 for v in vp)
    var_s = math.fsum((s - mean_s) ** 2 for s in rep)

    k_m0 = 2
    k_m1 = 3
    if var_v == 0.0 or var_s == 0.0:
        r = 0.0
        p_val = 1.0
        aicc_m0, aicc_m1, delta_aicc = 0.0, 0.0, 0.0
    else:
        r_raw = cov / math.sqrt(var_v * var_s)
        r = min(1.0, max(-1.0, r_raw))
        df = n - 2
        one_minus_r2 = 1.0 - r * r
        if one_minus_r2 <= _EPS * _EPS:
            p_val = 0.0
        else:
            t_stat = abs(r) * math.sqrt(df / one_minus_r2)
            p_val = student_t_p_value(t_stat, df)

        mse_m0 = var_s / n
        slope = cov / var_v
        mse_m1 = math.fsum((s - (mean_s + slope * (v - mean_v))) ** 2 for v, s in zip(vp, rep)) / n
        aicc_m0 = n * math.log(mse_m0) + 2 * k_m0 + (2 * k_m0 * (k_m0 + 1)) / (n - k_m0 - 1)

        if mse_m1 <= (_EPS * _EPS) * mse_m0:
            # Relation linéaire exacte (y compris si mse_m1 == 0.0 en binaire)
            aicc_m1 = -math.inf
            delta_aicc = math.inf
        else:
            aicc_m1 = n * math.log(mse_m1) + 2 * k_m1 + (2 * k_m1 * (k_m1 + 1)) / (n - k_m1 - 1)
            delta_aicc = aicc_m0 - aicc_m1

    is_significant = (p_val < 0.01) and (delta_aicc > 2.0)
    is_falsified = not is_significant

    verdict = (
        "COVARIANCE_COMPORTEMENTALE_VALIDÉE"
        if not is_falsified
        else "RÉFUTÉ_AUCUNE_COVARIANCE_COMPORTEMENTALE"
    )
    daicc_txt = "+inf" if math.isinf(delta_aicc) and delta_aicc > 0 else f"{delta_aicc:.2f}"
    note = (
        f"Covariance statistique validée (r={r:.3f}, p={p_val:.4e}, Delta-AICc={daicc_txt}; "
        "observations supposées indépendantes). ATTENTION : ne démontre pas un NCC "
        "(absence de chaîne causale neuronale directe instrumentée)."
        if not is_falsified
        else f"Aucun gain d'information prédictif face au modèle constant (r={r:.3f}, p={p_val:.4e}, Delta-AICc={daicc_txt})."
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
    """Validation stricte : w_i dans [0, 1], g_i >= 0 et seuils >= 0."""
    require_sequence_not_bytes(state_vector, "state_vector")
    require_sequence_not_bytes(actualization_weights, "actualization_weights")
    require_sequence_not_bytes(attentional_gains, "attentional_gains")
    if (
        not state_vector
        or len(state_vector) != len(actualization_weights)
        or len(state_vector) != len(attentional_gains)
    ):
        raise ValueError("Dimensions non vides et compatibles requises.")

    thr_act = require_nonnegative(threshold_actualized, "threshold_actualized")
    thr_lat = require_nonnegative(threshold_latent, "threshold_latent")

    states = [require_finite(m, f"state_vector[{i}]") for i, m in enumerate(state_vector)]
    weights = [require_probability(w, f"actualization_weights[{i}]") for i, w in enumerate(actualization_weights)]
    gains = [require_nonnegative(g, f"attentional_gains[{i}]") for i, g in enumerate(attentional_gains)]

    m_act = [w * m for w, m in zip(weights, states)]
    m_lat = [(1.0 - w) * m for w, m in zip(weights, states)]

    norm_act_sq = math.fsum(x * x for x in m_act)
    norm_lat_sq = math.fsum(x * x for x in m_lat)
    maint_energy = math.fsum(x * g * x for x, g in zip(m_lat, gains))

    has_act = norm_act_sq > thr_act
    has_lat = maint_energy > thr_lat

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
    Calcule les vrais intervalles de persistance [birth, death) pour H_0 via
    l'arbre couvrant minimal (Kruskal) et distances euclidiennes `math.hypot`.
    """
    require_sequence_not_bytes(coordinates, "coordinates")
    n = len(coordinates)
    if n == 0:
        return []

    clean_pts: List[Tuple[float, ...]] = []
    dims: Optional[int] = None
    for i, point in enumerate(coordinates):
        require_sequence_not_bytes(point, f"coordinates[{i}]")
        if dims is None:
            dims = len(point)
            if dims == 0:
                raise ValueError("Les points doivent avoir au moins une dimension.")
        elif len(point) != dims:
            raise ValueError("Tous les points doivent avoir la même dimension.")
        clean_pts.append(tuple(require_finite(val, f"coordinates[{i}][{d}]") for d, val in enumerate(point)))

    edges: List[Tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = math.hypot(*(a - b for a, b in zip(clean_pts[i], clean_pts[j])))
            edges.append((dist, i, j))
    edges.sort(key=lambda item: (item[0], item[1], item[2]))

    parent = list(range(n))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    intervals: List[PersistenceInterval0D] = []
    for dist, u, v in edges:
        root_u = find(u)
        root_v = find(v)
        if root_u != root_v:
            intervals.append(PersistenceInterval0D(birth=0.0, death=dist))
            parent[root_v] = root_u

    intervals.append(PersistenceInterval0D(birth=0.0, death=math.inf))
    return intervals


# ============================================================
# 7. BANC DE TESTS PRINCIPAL (23 TESTS PRÉSERVÉS & ALIGNÉS v2.3)
# ============================================================

class TestUnifiedFalsifiabilityAndContraction(unittest.TestCase):

    def setUp(self) -> None:
        self.initial_resolution = (0.001, 0.001, 0.001)
        self.gradients = (
            PiecewiseLogGradient(((0.0, 0.5),)),
            PiecewiseLogGradient(((0.0, 0.3),)),
            PiecewiseLogGradient(((0.0, 0.2),)),
        )
        self.graph = HolonymicGraph(
            nodes=("A", "B", "C", "D"),
            edges=(("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")),
            labels=(("A", "orig"), ("B", "rel"), ("C", "ctx"), ("D", "mean")),
            coordinates=((0.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, -0.5, 0.0), (2.0, 0.0, 0.0)),
        )

    # --- 13 TESTS HCT/EHC HISTORIQUES ---

    def test_01_multidimensional_contraction(self) -> None:
        final = contracted_scales((1.0, 1.0, 1.0), (0.5, 0.3, 0.2), 1.0)
        self.assertTrue(all(f < 1.0 for f in final))

    def test_02_independent_nonmonotonic_gradients(self) -> None:
        profile = PiecewiseLogGradient(((0.0, 0.4), (0.5, -0.8)))
        self.assertGreater(profile.scale(0.5), 1.0)
        self.assertLess(profile.scale(1.0), 1.0)

    def test_03_holonymic_signature_preservation(self) -> None:
        orig_sig = self.graph.signature()
        contracted = contract_graph_barycentric(self.graph, (0.5, 0.3, 0.2), 1.0)
        self.assertEqual(orig_sig, contracted.signature())
        self.assertNotEqual(self.graph.coordinates, contracted.coordinates)

    def test_04_terminal_signifying_code(self) -> None:
        code = encode_holonymic_code(self.graph)
        self.assertTrue(code and len(code) > 0)

    def test_05_reconstruction_from_terminal_code(self) -> None:
        code = encode_holonymic_code(self.graph)
        reconstructed = decode_holonymic_code(code)
        self.assertEqual(self.graph.signature(), reconstructed.signature())
        self.assertFalse(reconstructed.coordinates)

    def test_06_energy_decreases_during_propagation(self) -> None:
        ep = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.2, kappa0=0.5, beta=1.0)
        profile = compute_energy_profile_multidim(
            (0.0, 0.25, 0.5, 0.75, 1.0), ep, self.initial_resolution, self.gradients
        )
        for prev, curr in zip(profile.energies_j, profile.energies_j[1:]):
            self.assertLess(curr, prev)

    def test_07_marginal_cost_increases_with_cell_volume(self) -> None:
        ep = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.0, kappa0=0.5, beta=1.0)
        profile = compute_energy_profile_multidim(
            (0.0, 0.25, 0.5, 0.75, 1.0), ep, self.initial_resolution, self.gradients
        )
        for prev, curr in zip(profile.marginal_cost_j_per_m, profile.marginal_cost_j_per_m[1:]):
            self.assertGreater(curr, prev)

    def test_08_separate_inner_and_outer_boundaries(self) -> None:
        inner, outer = RadialDomain(2.0, 6.0), RadialDomain(4.0, 9.0)
        self.assertNotEqual(inner, outer)

    def test_09_inner_outer_overlap(self) -> None:
        inner, outer = RadialDomain(2.0, 6.0), RadialDomain(4.0, 9.0)
        self.assertEqual(compute_radial_overlap(inner, outer), (4.0, 6.0))
        self.assertAlmostEqual(radial_overlap_length(inner, outer), 2.0)

    def test_10_signature_under_dual_contraction(self) -> None:
        orig = self.graph.signature()
        first = contract_graph_barycentric(self.graph, (0.2, 0.4, 0.1), 0.5)
        second = contract_graph_barycentric(first, (0.2, 0.4, 0.1), 0.5)
        self.assertEqual(orig, second.signature())

    def test_11_moderate_depth_remains_available(self) -> None:
        # Convention v2.3 : depth_scale = 2.0 (équivalent à decay_rate = 0.5)
        avail = latent_availability(0.5, 2.0)
        self.assertTrue(0.5 < avail <= 1.0)

    def test_12_formation_reactivation_asymmetry(self) -> None:
        form = formation_energy(0.5, 2.0, 4.0)
        # Convention v2.3 : (depth, minimum_energy, reconstruction_energy, repetition_count, learning_rate)
        react = reactivation_energy(0.5, 0.2, 0.8, 4, 0.5)
        self.assertLess(react, form)

    def test_13_repetition_reduces_reactivation_cost(self) -> None:
        costs = [reactivation_energy(0.5, 0.2, 0.8, n, 0.5) for n in (0, 1, 5, 20)]
        for prev, curr in zip(costs, costs[1:]):
            self.assertLess(curr, prev)

    # --- 10 EXTENSIONS DE FALSIFIABILITÉ, GÉOMÉTRIE & TOPOLOGIE ---

    def test_14_icc_negative_preserved(self) -> None:
        s1 = [1.0, 5.0, 1.0, 5.0]
        s2 = [5.0, 1.0, 5.0, 1.0]
        icc = compute_icc_2_1_untruncated([s1, s2])
        self.assertLess(icc, 0.0)

    def test_15_q1_inconclusive_when_no_replicates(self) -> None:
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

    def test_16_q1_falsified_when_indistinct_from_surrogates(self) -> None:
        res = audit_q1_biological_pertinence(
            active_voxel_amplitudes=[5.0, 5.0],
            voxel_volume_m3=1e-6,
            task_labels=[1, 0],
            null_surrogate_runs=[[5.0, 5.0], [5.0, 5.0]],
            icc_session_replicates=[[5.0, 5.0], [5.0, 5.0]],
        )
        self.assertTrue(res.is_falsified)

    def test_17_q2_gum_instrumental_uncertainty(self) -> None:
        res = audit_q2_experimental_measurability(
            measured_radii_m=[0.25, 0.25],
            threshold_t=1e-12,
            sensor_noise_floor_t=1e-13,
            field_gradient_t_per_m=1e-12,
            instrumental_nominal_resolution_m=1.0,
            cross_session_radii_m=[0.25, 0.25],
        )
        self.assertAlmostEqual(res.instrumental_standard_uncertainty_m, 1.0 / math.sqrt(12.0), places=4)

    def test_18_q3_behavioral_coupling_declassified_verdict(self) -> None:
        v_p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        rep = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        res = audit_q3_behavioral_coupling(v_p, rep)
        self.assertEqual(res.verdict, "COVARIANCE_COMPORTEMENTALE_VALIDÉE")
        self.assertFalse(res.ontological_identity_proven)

    def test_19_attention_continuous_bounds_check(self) -> None:
        with self.assertRaises(ValueError):
            audit_continuous_attention([1.0], [1.5], [0.5])

    def test_20_attention_coexistence_state(self) -> None:
        res = audit_continuous_attention([2.0, 2.0], [0.5, 0.5], [1.0, 1.0])
        self.assertTrue(res.is_coexisting)

    def test_21_barycentric_translation_invariance(self) -> None:
        c1 = ((0.0, 0.0), (2.0, 0.0))
        c2 = ((100.0, 0.0), (102.0, 0.0))
        g1 = HolonymicGraph(("A", "B"), (("A", "B"),), (("A", "1"), ("B", "2")), c1)
        g2 = HolonymicGraph(("A", "B"), (("A", "B"),), (("A", "1"), ("B", "2")), c2)
        res1 = contract_graph_barycentric(g1, (0.5, 0.5), 1.0)
        res2 = contract_graph_barycentric(g2, (0.5, 0.5), 1.0)
        d1 = abs(res1.coordinates[0][0] - res1.coordinates[1][0])
        d2 = abs(res2.coordinates[0][0] - res2.coordinates[1][0])
        self.assertAlmostEqual(d1, d2, places=6)

    def test_22_anisotropic_contraction_deforms_shape(self) -> None:
        c = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        g = HolonymicGraph(("A", "B", "C", "D"), (("A", "B"),), (("A", "1"), ("B", "2"), ("C", "3"), ("D", "4")), c)
        contracted = contract_graph_barycentric(g, (1.0, 0.0), 1.0)
        width = abs(contracted.coordinates[1][0] - contracted.coordinates[0][0])
        height = abs(contracted.coordinates[3][1] - contracted.coordinates[0][1])
        self.assertNotAlmostEqual(width, height)

    def test_23_h0_persistence_intervals(self) -> None:
        pts = ((0.0, 0.0), (1.0, 0.0), (4.0, 0.0))
        intervals = compute_h0_persistence_intervals(pts)
        self.assertEqual(len(intervals), 3)
        deaths = sorted([iv.death for iv in intervals])
        self.assertAlmostEqual(deaths[0], 1.0)
        self.assertAlmostEqual(deaths[1], 3.0)
        self.assertTrue(math.isinf(deaths[2]))


# ============================================================
# 8. TESTS COMPLÉMENTAIRES : DURCISSEMENT & ALIGNEMENT v2.3
# ============================================================

class TestHardeningAndV23Alignment(unittest.TestCase):

    @staticmethod
    def _encode_json(obj: object) -> str:
        raw = json.dumps(obj).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii")

    def test_24_v23_piecewise_from_lengths_and_energy_parity(self) -> None:
        g_len = PiecewiseLogGradient.from_segment_lengths(((0.5, 0.2), (0.5, 0.35)))
        g_v23 = PiecewiseLogGradient(((0.0, 0.2), (0.5, 0.35)))
        self.assertEqual(g_len.segments, g_v23.segments)

        ep = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.1, kappa0=0.4, initial_cell_volume=8.0, beta=0.5)
        dists = (0.0, 0.5, 1.0)
        rows_v23 = compute_energy_profile(dists, ep, h0_m=2.0, granularity=g_v23, dimensions=3)
        sampled_md = compute_energy_profile_multidim(dists, ep, (2.0, 2.0, 2.0), (g_v23, g_v23, g_v23))
        for (d1, v1, e1), d2, v2, e2 in zip(
            rows_v23, sampled_md.distances_m, sampled_md.cell_volumes_m3, sampled_md.energies_j
        ):
            self.assertAlmostEqual(d1, d2, places=12)
            self.assertAlmostEqual(v1, v2, places=12)
            self.assertAlmostEqual(e1, e2, places=12)

        self.assertIsNone(find_energy_limit(rows_v23, minimum_energy=0.0))
        self.assertEqual(find_energy_limit(rows_v23, minimum_energy=rows_v23[-1][2]), 1.0)
        self.assertAlmostEqual(
            find_energy_limit_interpolated(((0.0, 1.0, 1.5), (0.7, 1.0, 0.8), (1.4, 1.0, 0.1)), 0.5),
            1.0,
            places=12,
        )

    def test_25_v23_holonymic_graph_signature_parity(self) -> None:
        g = HolonymicGraph(nodes=("whole", "part"), edges=(("whole", "part"),))
        self.assertEqual(set(g.canonical_payload().keys()), {"nodes", "edges"})
        expected_raw = json.dumps(
            {"edges": [["whole", "part"]], "nodes": ["part", "whole"]},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.assertEqual(g.signature(), hashlib.sha256(expected_raw).hexdigest())

        decoded_v23 = decode_holonymic_code(encode_holonymic_code(g))
        self.assertEqual(decoded_v23.signature(), g.signature())
        self.assertEqual(decoded_v23.labels, ())

    def test_26_multidim_energy_exact_breakpoints_taylor_and_kappa_zero(self) -> None:
        g1 = PiecewiseLogGradient(((0.0, 0.2), (0.5, 0.4)))
        g2 = PiecewiseLogGradient(((0.0, 0.1), (0.3, 0.5)))
        ep = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.1, kappa0=0.6, beta=0.5)
        res = compute_energy_profile_multidim((0.0, 1.0), ep, (1.0, 1.0), (g1, g2))

        g_0, g_1, g_2 = 0.5 * 0.3, 0.5 * 0.7, 0.5 * 0.9
        r_0, r_1, r_2 = 1.0, math.exp(g_0 * 0.3), math.exp(g_0 * 0.3 + g_1 * 0.2)
        loss_k = 0.6 * (
            (r_0 / g_0) * math.expm1(g_0 * 0.3)
            + (r_1 / g_1) * math.expm1(g_1 * 0.2)
            + (r_2 / g_2) * math.expm1(g_2 * 0.5)
        )
        self.assertAlmostEqual(res.energies_j[-1], 10.0 - (0.1 + loss_k), places=12)

        # Branche Taylor (|gamma * du| < 1e-7)
        g_tiny = PiecewiseLogGradient(((0.0, 1e-9),))
        ep_tiny = EnergyProfile(initial_energy=5.0, baseline_loss_per_m=0.0, kappa0=2.0, beta=1.0)
        res_tiny = compute_energy_profile_multidim((0.0, 1.0), ep_tiny, (1.0, 1.0, 1.0), (g_tiny,) * 3)
        gamma_t = 3e-9
        self.assertAlmostEqual(5.0 - res_tiny.energies_j[-1], (2.0 / gamma_t) * math.expm1(gamma_t), places=12)

        # Court-circuit kappa0 == 0.0 avec gradient fort sans faux OverflowError
        g_steep = PiecewiseLogGradient(((0.0, 300.0),))
        ep_zero_k = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.5, kappa0=0.0, beta=1.0)
        self.assertAlmostEqual(
            _integrate_loss_subinterval_multidim(0.0, 1.0, ep_zero_k, (1.0, 1.0, 1.0), (g_steep,) * 3),
            0.5,
            places=12,
        )

    def test_27_q3_exact_binary_linear_fit_not_refuted(self) -> None:
        v_p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        rep = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]  # Exactement représentable en binaire -> mse_m1 == 0.0
        res = audit_q3_behavioral_coupling(v_p, rep)
        self.assertEqual(res.correlation_r, 1.0)
        self.assertEqual(res.p_value, 0.0)
        self.assertTrue(math.isinf(res.delta_aicc) and res.delta_aicc > 0.0)
        self.assertEqual(res.verdict, "COVARIANCE_COMPORTEMENTALE_VALIDÉE")
        self.assertFalse(res.ontological_identity_proven)
        self.assertFalse(res.is_falsified)

    def test_28_q3_uncorrelated_and_constant_series_refuted(self) -> None:
        v_p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        rep_uncorr = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0]  # cov == 0.0 exactement
        res_u = audit_q3_behavioral_coupling(v_p, rep_uncorr)
        self.assertAlmostEqual(res_u.correlation_r, 0.0, places=12)
        self.assertTrue(res_u.is_falsified)

        res_c = audit_q3_behavioral_coupling(v_p, [2.0] * 6)
        self.assertEqual(res_c.correlation_r, 0.0)
        self.assertTrue(res_c.is_falsified)

    def test_29_q1_constant_null_tiny_rounding_not_false_positive(self) -> None:
        # Bruit numérique de ~1e-13 autour d'un substitut nul constant -> non distinct
        base = 5.0
        res = audit_q1_biological_pertinence(
            active_voxel_amplitudes=[base * (1.0 + 1e-13), base],
            voxel_volume_m3=1e-6,
            task_labels=[1, 0],
            null_surrogate_runs=[[base, base], [base, base]],
            icc_session_replicates=None,
        )
        self.assertEqual(res.v_p_null_std_m3, 0.0)
        self.assertEqual(res.z_score_vs_null, 0.0)
        self.assertFalse(res.is_distinct_from_null)

    def test_30_q1_miller_madow_bias_and_dynamic_note(self) -> None:
        amps = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        labels = [1, 0, 1, 0, 1, 0, 1, 0, 0, 1]
        res = audit_q1_biological_pertinence(
            active_voxel_amplitudes=amps,
            voxel_volume_m3=1e-6,
            task_labels=labels,
            null_surrogate_runs=[amps, amps],
            icc_session_replicates=None,
        )
        # L'estimation brute (~0.029 bits) dépasserait 0.02 à tort sans Miller-Madow
        self.assertGreater(res.raw_mutual_information_bits, 0.02)
        self.assertEqual(res.mutual_information_bits, 0.0)
        self.assertFalse(res.is_informative if hasattr(res, "is_informative") else res.is_statistically_informative)
        self.assertIn("non établie", res.note)
        self.assertNotIn("démontrée", res.note)

    def test_31_q1_validated_operational_case(self) -> None:
        amps = [10.0, 10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0]
        labels = [1, 1, 1, 1, 0, 0, 0, 0]
        nulls = [[5.0] * 8, [5.2, 4.8] * 4]
        reps = [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]
        res = audit_q1_biological_pertinence(amps, 1e-6, labels, nulls, reps)
        self.assertTrue(res.is_distinct_from_null)
        self.assertTrue(res.is_statistically_informative)
        self.assertTrue(res.is_reproducible)
        self.assertFalse(res.is_inconclusive)
        self.assertFalse(res.is_falsified)
        self.assertEqual(res.verdict, "PERTINENCE_VALIDÉE_OPÉRATIONNELLEMENT")

    def test_32_icc_offset_stability_and_undefined_cases(self) -> None:
        # Stabilité face à un grand décalage additif
        offset = 1e6
        icc_off = compute_icc_2_1_untruncated([
            [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0],
            [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0],
        ])
        self.assertAlmostEqual(icc_off, 1.0, places=10)

        # Cas indéfinis : variance nulle et opposition exacte k=2, n=2
        self.assertTrue(math.isnan(compute_icc_2_1_untruncated([[5.0, 5.0], [5.0, 5.0]])))
        self.assertTrue(math.isnan(compute_icc_2_1_untruncated([[1.0, 5.0], [5.0, 1.0]])))

        # Quand signal distinct + informatif mais ICC indéfini -> INDÉTERMINÉ_ICC_INDÉFINI
        res_undef = audit_q1_biological_pertinence(
            active_voxel_amplitudes=[10.0, 10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0],
            voxel_volume_m3=1e-6,
            task_labels=[1, 1, 1, 1, 0, 0, 0, 0],
            null_surrogate_runs=[[5.0] * 8, [5.2, 4.8] * 4],
            icc_session_replicates=[[5.0, 5.0], [5.0, 5.0]],
        )
        self.assertTrue(res_undef.is_inconclusive)
        self.assertFalse(res_undef.is_falsified)
        self.assertEqual(res_undef.verdict, "INDÉTERMINÉ_ICC_INDÉFINI")

    def test_33_q2_validated_case_symmetry_and_validation(self) -> None:
        r1 = [0.20, 0.202, 0.198, 0.20]
        r2 = [0.205, 0.205]
        res = audit_q2_experimental_measurability(r1, 1e-12, 1e-13, 1e-10, 0.01, r2)
        self.assertEqual(res.verdict, "MESURABLE_MÉTROLOGIQUEMENT")
        self.assertTrue(res.is_physically_resolvable)
        self.assertAlmostEqual(res.dispersion_uncertainty_m, res.sample_std_m / math.sqrt(len(r1)), places=12)

        res_swap = audit_q2_experimental_measurability(r2, 1e-12, 1e-13, 1e-10, 0.01, r1)
        self.assertAlmostEqual(res.cross_session_error_pct, res_swap.cross_session_error_pct, places=12)

        # SNR = 2.999 doit être refusé (seuil exact >= 3.0)
        res_low_snr = audit_q2_experimental_measurability(r1, 2.999e-13, 1e-13, 1e-10, 0.01, r2)
        self.assertFalse(res_low_snr.is_physically_resolvable)

        with self.assertRaises(ValueError):
            audit_q2_experimental_measurability(r1, 1e-12, 1e-13, 1e-10, -0.01, r2)

    def test_34_beta_and_student_t_exact_references(self) -> None:
        self.assertAlmostEqual(student_t_p_value(0.0, 2), 1.0, places=12)
        self.assertAlmostEqual(student_t_p_value(1.0, 1), 0.5, places=12)
        self.assertAlmostEqual(student_t_p_value(math.sqrt(3.0), 1), 1.0 / 3.0, places=12)
        self.assertAlmostEqual(student_t_p_value(math.sqrt(2.0), 2), 1.0 - 1.0 / math.sqrt(2.0), places=12)
        self.assertAlmostEqual(student_t_p_value(1e200, 5), 0.0, places=12)
        self.assertEqual(student_t_p_value(math.inf, 5), 0.0)
        with self.assertRaises(ValueError):
            student_t_p_value(math.nan, 5)
        with self.assertRaises(ValueError):
            regularized_incomplete_beta(0.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            regularized_incomplete_beta(1.0, 1.0, 1.2)

    def test_35_decode_holonymic_code_strict_rejection(self) -> None:
        bad_codes = (
            "",
            "   ",
            "not!base64@",
            base64.urlsafe_b64encode(b"\xff\xfe").decode("ascii"),
            base64.urlsafe_b64encode(b"{invalid").decode("ascii"),
            self._encode_json({"nodes": ["A"]}),
            self._encode_json({"nodes": ["A"], "edges": [], "extra": 1}),
            self._encode_json({"nodes": "A", "edges": []}),
            self._encode_json({"nodes": ["A", "A"], "edges": []}),
            self._encode_json({"nodes": ["A"], "edges": [["A", "Z"]]}),
            self._encode_json({"nodes": ["A"], "edges": [], "labels": [["Z", "lbl"]]}),
            self._encode_json({"nodes": ["A"], "edges": [], "labels": [["A", "1"], ["A", "2"]]}),
        )
        for bad in bad_codes:
            with self.assertRaises(ValueError):
                decode_holonymic_code(bad)

        # Rejet explicite des types non-chaîne
        with self.assertRaises(ValueError):
            decode_holonymic_code(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decode_holonymic_code(123)  # type: ignore[arg-type]


# ============================================================
# 9. POINT D'ENTRÉE
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
