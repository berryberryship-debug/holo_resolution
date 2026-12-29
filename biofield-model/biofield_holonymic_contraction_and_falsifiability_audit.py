
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — Holonymic Contraction, Intermodal Volumetry & Falsifiability Audit
------------------------------------------------------------------------------------
Auteur   : Xioranne Lessard
Labo     : Axiomes Base Labs
Fichier  : biofield_holonymic_contraction_and_falsifiability_audit.py
Statut   : v2.3-aligned (Hardened) + Physical Rigor Overlay 1.1

==================================================================================
SYSTEME D'UNITES (SI, CODATA 2018) :
    longueur : m    energie : J    volume : m^3    champ mag. : T
    gradient : T/m  temperature : K    temps via taux [1/m]

CONVENTIONS DIMENSIONNELLES (verifiables) :
    [h(r)]   = m     ==>  [integral k du] = 1  ==>  [k] = 1/m
    [V(r)]   = m^3
    [dE/dr]  = J/m   ==>  [baseline_loss] = J/m,  [kappa0] = J/m
    [beta]   = 1     (exposant, sans dimension)
    [A(d)]   = 1     ==>  [depth_scale] = m       (loi exponentielle phenomenologique)
    [u(dr)]  = m     (delta_r / sqrt(12), rectangulaire GUM)
    [u_grad] = m
    [SNR]    = 1

VERROUS PHYSIQUES (invariants exiges) :
    - Dissipation irreversible : baseline_loss >= 0, kappa0 >= 0
    - Monotonie energetique    : dE/dr <= 0  (E decroissante)
    - Monotonie disponibilite  : dA/dd <= 0
    - Contraction positive     : exp(-c*r) in (0, 1] pour c*r >= 0
    - Conservation (hors saturation) : E_init = E_rest + E_diss
==================================================================================

ALIGNEMENTS AVEC biofield_holonymic_contraction_audit.py v2.3 :
    1. PiecewiseLogGradient : paires (distance_start_m, gradient_per_m) debutant a 0.0
    2. EnergyProfile : structure identique ; sortie via EnergySampledProfile
    3. Propagation : integration analytique exacte par morceaux + Taylor + kappa0==0
    4. HolonymicGraph : labels=() et coordinates=() optionnels
    5. Signatures latent_availability et reactivation_energy alignees

AMELIORATIONS PHYSIQUES (overlay 1.0) :
    A. Bloc de conventions dimensionnelles SI + constantes CODATA 2018
    B. EnergyBudget explicite : conservation E_init = E_rest + E_diss verifiable
    C. GUM complet : Welch-Satterthwaite DoF effectifs + facteur k_95 + U_95
    D. Reference thermique Johnson-Nyquist (k_B * T * B, puissance en W) dans Q2
    E. Hypotheses H0/H1 explicites dans les docstrings Q1/Q2/Q3
    F. Marqueurs de famille _VERSION_FAMILY / _VERSION_PHYS
    G. Tests 36-42 verrouillant les proprietes physiques nouvelles

RESERVES METHODOLOGIQUES VERROUILLEES :
    1. Q1 : ICC(2,1) NON TRONQUE ; NaN = indetermine != refutation ;
       Miller-Madow sur MI
    2. Q2 : GUM rectangulaire delta_r / sqrt(12) ; u_A = s / sqrt(n) sur la moyenne
    3. Q3 : ontological_identity_proven = False (verrou absolu NCC)
    4. Bornes : w_i in [0,1], g_i >= 0, seuils >= 0
    5. Geometrie : contraction anisotrope deforme les formes
    6. Topologie H_0 : Kruskal + math.hypot (vrais intervalles)
    7. IPR : normalisation L1 (|a_i|/sum|a_j|), pas L2

Execution :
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


# ============================================================
# 0. CONSTANTES PHYSIQUES, CONVENTIONS, MARQUEURS DE FAMILLE
# ============================================================

# Constantes fondamentales (CODATA 2018 / SI 2019)
_K_BOLTZMANN: float = 1.380649e-23      # J/K
_PLANCK: float = 6.62607015e-34          # J*s
_SPEED_OF_LIGHT: float = 299792458.0     # m/s
_T_ROOM_K: float = 293.15                # K (20 degres C)

# Marqueurs de famille (audit corpus)
_VERSION_FAMILY: str = "biofield-holonymic-v2.3-aligned"
_VERSION_PHYS: str = "physically-rigorous-1.0"

_EPS: float = 1e-12
EPSILON: float = _EPS
_TAYLOR_TOL: float = 1e-7
_SAFE_MAX_EXP: float = 709.0
_BETAINC_FPMIN: float = 1e-30


# ============================================================
# 1. VALIDATION ET FONCTIONS STATISTIQUES EXACTES
# ============================================================

def require_not_bool(value: object, name: str) -> None:
    """Rejette les booleens deguises en valeurs numeriques."""
    if isinstance(value, bool):
        raise TypeError(f"{name} ne doit pas etre un booleen.")


def require_finite(value: float, name: str) -> float:
    """Valide et convertit en float fini (rejette bool, str, bytes, NaN, inf)."""
    require_not_bool(value, name)
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} doit etre numerique, recu {type(value).__name__}.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} doit etre numerique, recu {type(value).__name__}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} doit etre fini, recu {val}.")
    return val


def require_positive(value: float, name: str) -> float:
    val = require_finite(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} doit etre strictement positif (> 0), recu {val}.")
    return val


def require_nonnegative(value: float, name: str) -> float:
    val = require_finite(value, name)
    if val < 0.0:
        raise ValueError(f"{name} doit etre positif ou nul (>= 0), recu {val}.")
    return val


def require_probability(value: float, name: str) -> float:
    val = require_finite(value, name)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} doit etre dans [0, 1], recu {val}.")
    return val


def require_int_nonnegative(value: int, name: str) -> int:
    require_not_bool(value, name)
    if not isinstance(value, int):
        raise TypeError(f"{name} doit etre un entier (int), recu {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} doit etre positif ou nul (>= 0), recu {value}.")
    return value


def require_int_positive(value: int, name: str) -> int:
    require_not_bool(value, name)
    if not isinstance(value, int):
        raise TypeError(f"{name} doit etre un entier (int), recu {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"{name} doit etre strictement positif (> 0), recu {value}.")
    return value


def require_sequence_not_bytes(value: object, name: str) -> None:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} doit etre une sequence non-textuelle, recu {type(value).__name__}.")


def _checked_neg_product(rate: float, distance: float, name: str) -> float:
    product = rate * distance
    if not math.isfinite(product):
        raise OverflowError(f"{name} a deborde pour rate={rate}, distance={distance}.")
    return 0.0 if product == 0.0 else -product


def safe_exp(exponent: float, name: str = "exponent") -> float:
    val = require_finite(exponent, name)
    if val > _SAFE_MAX_EXP:
        raise OverflowError(f"{name} depasse la borne numerique sure ({val} > {_SAFE_MAX_EXP}).")
    if val < -_SAFE_MAX_EXP:
        return 0.0
    return math.exp(val)


def safe_expm1(exponent: float, name: str = "exponent") -> float:
    val = require_finite(exponent, name)
    if val > _SAFE_MAX_EXP:
        raise OverflowError(f"{name} depasse la borne numerique sure ({val} > {_SAFE_MAX_EXP}).")
    if val < -_SAFE_MAX_EXP:
        return -1.0
    return math.expm1(val)


def _betainc_cf(a: float, b: float, x: float, max_iter: int = 500, eps: float = 1e-14) -> float:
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
            f"Fraction continue de Lentz non convergee apres {iters} iterations "
            f"(a={a_val}, b={b_val}, x={x_val})."
        )
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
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


def student_t_p_value(t_stat: float, df: float) -> float:
    """
    P-valeur bilaterale pour la distribution t de Student.

    Accepte un df reel strictement positif (Welch-Satterthwaite peut
    produire des degres de liberte effectifs non entiers).
    """
    df_val = require_positive(df, "df")
    require_not_bool(t_stat, "t_stat")
    if isinstance(t_stat, (str, bytes, bytearray)):
        raise TypeError(f"t_stat doit etre numerique, recu {type(t_stat).__name__}.")
    try:
        t_num = float(t_stat)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"t_stat doit etre numerique, recu {type(t_stat).__name__}.") from exc
    if math.isnan(t_num):
        raise ValueError("t_stat ne doit pas etre NaN.")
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


def welch_satterthwaite_dof(
    u_components: Sequence[float],
    dof_components: Sequence[float],
) -> float:
    """
    Degres de liberte effectifs (Welch-Satterthwaite, JCGM 100:2008, G.4.1) :
        nu_eff = u_c^4 / sum_i (u_i^4 / nu_i)
    avec u_c^2 = sum_i u_i^2.

    dof_components[i] = math.inf pour les composantes de Type B
    (distribution rectangulaire, sans incertitude sur l'incertitude).

    Retourne math.inf si toutes les composantes de Type B dominent.
    """
    require_sequence_not_bytes(u_components, "u_components")
    require_sequence_not_bytes(dof_components, "dof_components")
    if not u_components or len(u_components) != len(dof_components):
        raise ValueError("Dimensions non vides et compatibles requises.")

    u_vals = [require_nonnegative(u, f"u_components[{i}]")
              for i, u in enumerate(u_components)]
    dofs: List[float] = []
    for i, nu in enumerate(dof_components):
        require_not_bool(nu, f"dof_components[{i}]")
        try:
            nu_f = float(nu)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"dof_components[{i}] doit etre numerique.") from exc
        if math.isnan(nu_f) or nu_f <= 0.0:
            raise ValueError(f"dof_components[{i}] doit etre > 0 ou +infini.")
        dofs.append(nu_f)

    u_c_sq = math.fsum(u * u for u in u_vals)
    if u_c_sq == 0.0:
        return math.inf

    denom = 0.0
    for u, nu in zip(u_vals, dofs):
        if u == 0.0 or math.isinf(nu):
            continue
        denom += (u ** 4) / nu

    if denom == 0.0:
        return math.inf
    return (u_c_sq ** 2) / denom


def gum_expanded_uncertainty(
    u_components: Sequence[float],
    dof_components: Sequence[float],
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Incertitude elargie U = k * u_c selon GUM (JCGM 100:2008), avec k
    determine par Welch-Satterthwaite et la loi t de Student.

    Retourne (U, nu_eff, k).
    """
    require_probability(confidence, "confidence")
    if confidence <= 0.5:
        raise ValueError("confidence doit etre > 0.5.")

    u_vals = [require_nonnegative(u, f"u_components[{i}]")
              for i, u in enumerate(u_components)]
    u_c = math.sqrt(math.fsum(u * u for u in u_vals))
    nu_eff = welch_satterthwaite_dof(u_components, dof_components)

    if u_c == 0.0:
        return 0.0, nu_eff, 2.0

    target_two_tailed = 1.0 - confidence

    if math.isinf(nu_eff) or nu_eff > 1e6:
        # Quantile normal (grand DoF) : resolution de erfc(k/sqrt(2)) = target
        lower, upper = 0.0, 10.0
        for _ in range(100):
            mid = 0.5 * (lower + upper)
            if math.erfc(mid / math.sqrt(2.0)) > target_two_tailed:
                lower = mid
            else:
                upper = mid
        k = 0.5 * (lower + upper)
    else:
        # Utiliser nu_eff reel (Welch-Satterthwaite) sans arrondi.
        lower, upper = 0.0, 1.0
        # Etendre la borne superieure jusqu'a ce que p(upper) < target
        for _ in range(60):
            if student_t_p_value(upper, nu_eff) <= target_two_tailed:
                break
            upper *= 2.0
            if upper > 1e10:
                break
        for _ in range(100):
            mid = 0.5 * (lower + upper)
            if student_t_p_value(mid, nu_eff) > target_two_tailed:
                lower = mid
            else:
                upper = mid
        k = 0.5 * (lower + upper)

    return k * u_c, nu_eff, k


def compute_icc_2_1_untruncated(data_sessions: Sequence[Sequence[float]]) -> float:
    """
    ICC(2,1) exact (Shrout & Fleiss, 1979), residus doublement centres.

    NON TRONQUE : valeurs negatives conservees (desaccord > hasard).
    CAS INDEFINIS : math.nan (variance nulle ou denominateur nul).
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
                raise ValueError("Series de meme dimension n >= 2 requises.")
        elif len(row) != n:
            raise ValueError("Series de meme dimension n >= 2 requises.")
        matrix.append([require_finite(val, f"data_sessions[{j}][{i}]")
                       for i, val in enumerate(row)])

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
# 2. GRADIENTS TELEMETRIQUES ET CONTRACTION (ALIGNES v2.3)
# ============================================================

@dataclass(frozen=True)
class PiecewiseLogGradient:
    """Gradient logarithmique de granularite k(r) par morceaux."""
    segments: Tuple[Tuple[float, float], ...]

    def __post_init__(self) -> None:
        require_sequence_not_bytes(self.segments, "segments")
        if not self.segments:
            raise ValueError("segments ne doit pas etre vide.")
        normalized: List[Tuple[float, float]] = []
        prev_start = -math.inf
        for segment in self.segments:
            require_sequence_not_bytes(segment, "segment")
            if len(segment) != 2:
                raise ValueError("chaque segment doit etre une paire (distance_start_m, gradient_per_m).")
            start, gradient = segment
            s_norm = require_nonnegative(start, "segment start")
            g_norm = require_finite(gradient, "segment gradient")
            if s_norm <= prev_start:
                raise ValueError("les positions de debut de segment doivent etre strictement croissantes.")
            prev_start = s_norm
            normalized.append((s_norm, g_norm))
        if abs(normalized[0][0]) > _EPS:
            raise ValueError("le premier segment doit debuter a la distance 0.0.")
        object.__setattr__(self, "segments", tuple(normalized))

    @classmethod
    def from_segment_lengths(cls, length_segments: Sequence[Tuple[float, float]]) -> "PiecewiseLogGradient":
        require_sequence_not_bytes(length_segments, "length_segments")
        if not length_segments:
            raise ValueError("length_segments ne doit pas etre vide.")
        converted: List[Tuple[float, float]] = []
        cursor = 0.0
        for segment in length_segments:
            require_sequence_not_bytes(segment, "segment")
            if len(segment) != 2:
                raise ValueError("chaque segment doit etre une paire (length_m, gradient_per_m).")
            length, gradient = segment
            len_val = require_positive(length, "longueur du segment")
            grad_val = require_finite(gradient, "gradient du segment")
            converted.append((cursor, grad_val))
            cursor += len_val
            if not math.isfinite(cursor):
                raise OverflowError("la longueur cumulee des segments a deborde.")
        return cls(segments=tuple(converted))

    def integral(self, distance_m: float) -> float:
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
                raise OverflowError("l'integrale d'un segment de granularite a deborde.")
            total += contribution
            if not math.isfinite(total):
                raise OverflowError("l'integrale de granularite a deborde.")
            if dist <= end:
                break
        return total

    def gradient_at(self, distance_m: float) -> float:
        dist = require_nonnegative(distance_m, "distance_m")
        active_grad = self.segments[0][1]
        for start, grad in self.segments:
            if dist >= start:
                active_grad = grad
            else:
                break
        return active_grad

    def scale(self, distance_m: float) -> float:
        factor = safe_exp(self.integral(distance_m), "facteur de granularite")
        if not math.isfinite(factor) or factor <= 0.0:
            raise OverflowError("le facteur de granularite a sous-deborde ou n'est pas fini.")
        return factor


def telemetry_resolution(distance_m: float, h0_m: float, profile: PiecewiseLogGradient) -> float:
    if not isinstance(profile, PiecewiseLogGradient):
        raise TypeError("profile doit etre une instance de PiecewiseLogGradient.")
    dist = require_nonnegative(distance_m, "distance_m")
    h0 = require_positive(h0_m, "h0_m")
    res = h0 * safe_exp(profile.integral(dist), "telemetry exponent")
    if not math.isfinite(res) or res <= 0.0:
        raise OverflowError("la resolution telemetrique doit etre strictement positive et finie.")
    return res


def telemetry_cell_volume(distance_m: float, h0_m: float, profile: PiecewiseLogGradient, dimensions: int = 3) -> float:
    dims = require_int_positive(dimensions, "dimensions")
    h = telemetry_resolution(distance_m, h0_m, profile)
    try:
        volume = h ** dims
    except OverflowError as exc:
        raise OverflowError(f"le volume de cellule a deborde pour h={h}, dimensions={dims}.") from exc
    if not math.isfinite(volume) or volume <= 0.0:
        raise OverflowError("le volume de cellule doit etre strictement positif et fini.")
    return volume


def telemetry_resolution_multidim(
    initial_resolution_m: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
    distance_m: float,
) -> Tuple[float, ...]:
    require_sequence_not_bytes(initial_resolution_m, "initial_resolution_m")
    require_sequence_not_bytes(gradients, "gradients")
    dist = require_nonnegative(distance_m, "distance_m")
    if not initial_resolution_m or len(initial_resolution_m) != len(gradients):
        raise ValueError("Dimensions non vides et compatibles requises.")
    result: List[float] = []
    for initial, gradient in zip(initial_resolution_m, gradients):
        result.append(telemetry_resolution(dist, initial, gradient))
    return tuple(result)


def telemetry_cell_volume_from_sides(resolution_m: Sequence[float]) -> float:
    require_sequence_not_bytes(resolution_m, "resolution_m")
    if not resolution_m:
        raise ValueError("resolution_m ne doit pas etre vide.")
    volume = 1.0
    for idx, value in enumerate(resolution_m):
        side = require_positive(value, f"resolution_m[{idx}]")
        volume *= side
        if not math.isfinite(volume) or volume <= 0.0:
            raise OverflowError("le volume de cellule anisotrope a deborde ou sous-deborde.")
    return volume


def contracted_scales(
    initial_scales_m: Sequence[float],
    contraction_rates: Sequence[float],
    distance_m: float,
) -> Tuple[float, ...]:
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
            raise OverflowError(f"echelle contractee[{idx}] nulle ou non finie.")
        result.append(scaled)
    return tuple(result)


# ============================================================
# 3. STRUCTURE HOLONYMIQUE ET GEOMETRIE BARYCENTRIQUE (v2.3)
# ============================================================

@dataclass(frozen=True)
class HolonymicGraph:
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
            raise ValueError("le graphe doit contenir au moins un noeud.")
        clean_nodes: List[str] = []
        for node in self.nodes:
            if not isinstance(node, str) or not node.strip():
                raise ValueError("les identifiants de noeuds doivent etre des chaines non vides.")
            clean_nodes.append(node.strip())
        if len(set(clean_nodes)) != len(clean_nodes):
            raise ValueError("les noeuds doivent etre uniques.")
        node_set = set(clean_nodes)

        clean_edges: List[Tuple[str, str]] = []
        for edge in self.edges:
            if not isinstance(edge, tuple) or len(edge) != 2:
                raise ValueError("chaque arete doit etre un 2-tuple de noeuds declares.")
            src, tgt = edge
            if not isinstance(src, str) or not isinstance(tgt, str):
                raise ValueError("les extremites d'une arete doivent etre des chaines.")
            src_c, tgt_c = src.strip(), tgt.strip()
            if src_c not in node_set or tgt_c not in node_set:
                raise ValueError("chaque arete doit relier deux noeuds declares.")
            clean_edges.append((src_c, tgt_c))

        clean_labels: List[Tuple[str, str]] = []
        seen_label_nodes = set()
        for entry in self.labels:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError("chaque label doit etre un 2-tuple (noeud, etiquette).")
            node, text = entry
            if not isinstance(node, str) or not isinstance(text, str):
                raise ValueError("le noeud et l'etiquette d'un label doivent etre des chaines.")
            node_c, text_c = node.strip(), text.strip()
            if not text_c:
                raise ValueError("le texte d'un label ne doit pas etre vide.")
            if node_c not in node_set:
                raise ValueError(f"label associe a un noeud inconnu : {node_c}.")
            if node_c in seen_label_nodes:
                raise ValueError(f"labels dupliques pour le noeud : {node_c}.")
            seen_label_nodes.add(node_c)
            clean_labels.append((node_c, text_c))

        clean_coords: List[Tuple[float, ...]] = []
        if self.coordinates:
            if len(self.coordinates) != len(clean_nodes):
                raise ValueError("nombre de coordonnees incompatible avec les noeuds.")
            dimensions: Optional[int] = None
            for i, point in enumerate(self.coordinates):
                require_sequence_not_bytes(point, f"coordinates[{i}]")
                if dimensions is None:
                    dimensions = len(point)
                    if dimensions == 0:
                        raise ValueError("coordonnees sans dimension.")
                elif len(point) != dimensions:
                    raise ValueError("coordonnees de dimensions differentes.")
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
            self.canonical_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def contract_graph_barycentric(
    graph: HolonymicGraph,
    contraction_rates: Sequence[float],
    distance_m: float,
) -> HolonymicGraph:
    if not isinstance(graph, HolonymicGraph):
        raise TypeError("graph doit etre une instance de HolonymicGraph.")
    require_sequence_not_bytes(contraction_rates, "contraction_rates")
    dist = require_nonnegative(distance_m, "distance_m")
    if not graph.coordinates:
        return graph

    n = len(graph.coordinates)
    dimensions = len(graph.coordinates[0])
    if len(contraction_rates) != dimensions:
        raise ValueError("taux incompatibles avec la dimension des coordonnees.")

    barycenter = [math.fsum(pt[d] for pt in graph.coordinates) / n for d in range(dimensions)]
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
                raise OverflowError(f"coordonnee contractee non finie pour le point {i}, axe {d}.")
            coords.append(val)
        contracted_coordinates.append(tuple(coords))

    return HolonymicGraph(
        nodes=graph.nodes, edges=graph.edges, labels=graph.labels,
        coordinates=tuple(contracted_coordinates),
    )


def encode_holonymic_code(graph: HolonymicGraph) -> str:
    if not isinstance(graph, HolonymicGraph):
        raise TypeError("graph doit etre une instance de HolonymicGraph.")
    raw = json.dumps(
        graph.canonical_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_holonymic_code(code: str) -> HolonymicGraph:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code doit etre une chaine non vide.")
    code_clean = code.strip()
    try:
        raw = base64.b64decode(code_clean.encode("ascii"), altchars=b"-_", validate=True)
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeEncodeError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("encodage base64 holonymique invalide ou corrompu.") from exc

    if not isinstance(payload, dict):
        raise ValueError("schema de payload holonymique invalide (dict attendu).")
    keys = set(payload.keys())
    if keys not in ({"nodes", "edges"}, {"nodes", "edges", "labels"}):
        raise ValueError("schema de payload holonymique invalide.")

    nodes = payload["nodes"]
    edges = payload["edges"]
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("nodes et edges doivent etre des listes JSON.")
    if any(not isinstance(n, str) for n in nodes):
        raise ValueError("tous les noeuds doivent etre des chaines.")

    normalized_edges: List[Tuple[str, str]] = []
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or not all(isinstance(x, str) for x in edge):
            raise ValueError("chaque arete doit etre une liste de deux chaines.")
        normalized_edges.append((edge[0], edge[1]))

    normalized_labels: List[Tuple[str, str]] = []
    if "labels" in payload:
        labels = payload["labels"]
        if not isinstance(labels, list):
            raise ValueError("labels doit etre une liste JSON.")
        for entry in labels:
            if not isinstance(entry, list) or len(entry) != 2 or not all(isinstance(x, str) for x in entry):
                raise ValueError("chaque label doit etre une liste de deux chaines.")
            normalized_labels.append((entry[0], entry[1]))

    return HolonymicGraph(
        nodes=tuple(nodes), edges=tuple(normalized_edges), labels=tuple(normalized_labels),
    )


# ============================================================
# 4. ENERGIE (ALIGNEE v2.3 + MULTIDIM + BUDGET PHYSIQUE)
# ============================================================

@dataclass(frozen=True)
class EnergyProfile:
    """
    Parametres du profil energetique :
      dE/dr = - (baseline_loss_per_m + kappa0 * (V(r) / V0)^beta)

    Dimensions SI :
      [initial_energy] = J
      [baseline_loss_per_m] = J/m
      [kappa0] = J/m
      [initial_cell_volume] = m^3
      [beta] = 1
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
class EnergyBudget:
    """
    Bilan energetique explicite d'une propagation.

    Conservation (avant saturation) :
        initial_j = remaining_j + dissipated_j

    Si `clamped` est True, l'integrale du taux de perte a depasse
    l'energie disponible dans le dernier sous-intervalle : le champ
    s'est epuise AVANT la fin de la grille.

    Verrou physique :
        is_physically_valid = True  ==> le champ ne depasse jamais 0
        is_physically_valid = False ==> extrapolation non-physique
    """
    initial_j: float
    remaining_j: float
    dissipated_j: float
    clamped: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_j", require_nonnegative(self.initial_j, "initial_j"))
        object.__setattr__(self, "remaining_j", require_nonnegative(self.remaining_j, "remaining_j"))
        object.__setattr__(self, "dissipated_j", require_nonnegative(self.dissipated_j, "dissipated_j"))
        # FIX : `clamped` est LEGITIMEMENT un booleen (drapeau de statut).
        # On exige donc qu'il SOIT un bool, au lieu de rejeter les bools.
        if not isinstance(self.clamped, bool):
            raise TypeError(
                f"clamped doit etre un booleen (bool), recu {type(self.clamped).__name__}."
            )

    @property
    def is_physically_valid(self) -> bool:
        return not self.clamped

    @property
    def conservation_residual_j(self) -> float:
        return abs(self.initial_j - (self.remaining_j + self.dissipated_j))

    @property
    def dissipation_fraction(self) -> float:
        if self.initial_j <= 0.0:
            return 0.0
        return self.dissipated_j / self.initial_j


@dataclass(frozen=True)
class EnergySampledProfile:
    distances_m: Tuple[float, ...]
    energies_j: Tuple[float, ...]
    marginal_cost_j_per_m: Tuple[float, ...]
    cell_volumes_m3: Tuple[float, ...]
    exact_analytical: bool = True
    clamped: bool = False
    energy_budget: Optional[EnergyBudget] = None


def _validate_distances_grid(distances_m: Sequence[float]) -> List[float]:
    require_sequence_not_bytes(distances_m, "distances_m")
    if not distances_m:
        raise ValueError("distances_m ne doit pas etre vide.")
    distances = [require_nonnegative(d, f"distances_m[{i}]") for i, d in enumerate(distances_m)]
    if abs(distances[0]) > _EPS:
        raise ValueError("distances_m doit debuter a 0.0.")
    for prev, curr in zip(distances, distances[1:]):
        if curr <= prev:
            raise ValueError("distances_m doit etre strictement croissante.")
    return distances


def _effective_initial_cell_volume_multidim(
    profile: EnergyProfile, initial_resolution_m: Sequence[float],
) -> float:
    geometric_v0 = telemetry_cell_volume_from_sides(initial_resolution_m)
    supplied_v0 = profile.initial_cell_volume
    if supplied_v0 is not None and not math.isclose(supplied_v0, geometric_v0, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("initial_cell_volume doit egaler le produit geometrique des resolutions initiales.")
    return geometric_v0


def _checked_cell_ratio_power(cell_volume: float, effective_v0: float, beta: float) -> float:
    ratio = cell_volume / effective_v0
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise OverflowError("le rapport de volume cellulaire doit etre strictement positif et fini.")
    try:
        powered = ratio ** beta
    except OverflowError as exc:
        raise OverflowError("la puissance du rapport de volume cellulaire a deborde.") from exc
    if not math.isfinite(powered) or powered < 0.0:
        raise OverflowError("la puissance du rapport de volume cellulaire doit etre finie et >= 0.")
    return powered


def _union_breakpoints(r_start: float, r_end: float, gradients: Sequence[PiecewiseLogGradient]) -> List[float]:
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
    if r_end <= r_start:
        return 0.0

    effective_v0 = _effective_initial_cell_volume_multidim(profile, initial_resolution_m)
    break_points = _union_breakpoints(r_start, r_end, gradients)

    total_loss = 0.0
    for u0, u1 in zip(break_points, break_points[1:]):
        du = u1 - u0
        baseline_cost = profile.baseline_loss_per_m * du
        if not math.isfinite(baseline_cost):
            raise OverflowError("la perte energetique de base a deborde.")

        if profile.kappa0 == 0.0:
            total_loss += baseline_cost
            if not math.isfinite(total_loss):
                raise OverflowError("la perte energetique totale a deborde.")
            continue

        log_ratio_sum = math.fsum(g.integral(u0) for g in gradients)
        if not math.isfinite(log_ratio_sum):
            raise OverflowError("l'exposant de volume a u0 a deborde.")
        ratio_0 = safe_exp(profile.beta * log_ratio_sum, "rapport de volume initial du sous-intervalle")
        if not math.isfinite(effective_v0) or effective_v0 <= 0.0:
            raise OverflowError("volume initial effectif invalide.")

        k_sum = math.fsum(g.gradient_at(u0) for g in gradients)
        gamma = profile.beta * k_sum
        if not math.isfinite(gamma):
            raise OverflowError("le taux exponentiel gamma a deborde.")

        x = gamma * du
        if not math.isfinite(x):
            raise OverflowError("l'exposant gamma * du a deborde.")

        if gamma == 0.0:
            kappa_cost = profile.kappa0 * ratio_0 * du
        elif abs(x) < _TAYLOR_TOL:
            kappa_cost = profile.kappa0 * ratio_0 * du * (1.0 + 0.5 * x)
        else:
            exp_term = safe_expm1(x, "gamma integration")
            kappa_cost = (profile.kappa0 * ratio_0 / gamma) * exp_term

        if not math.isfinite(kappa_cost) or kappa_cost < -_EPS:
            raise OverflowError("la perte energetique liee a la granularite est invalide.")
        total_loss += baseline_cost + max(0.0, kappa_cost)
        if not math.isfinite(total_loss):
            raise OverflowError("la perte energetique totale a deborde.")

    return total_loss


def compute_energy_profile_multidim(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    initial_resolution_m: Sequence[float],
    gradients: Sequence[PiecewiseLogGradient],
    exact_analytical: bool = True,
) -> EnergySampledProfile:
    if not isinstance(profile, EnergyProfile):
        raise TypeError("profile doit etre une instance de EnergyProfile.")
    if not isinstance(exact_analytical, bool):
        raise TypeError("exact_analytical doit etre un booleen.")
    require_sequence_not_bytes(initial_resolution_m, "initial_resolution_m")
    require_sequence_not_bytes(gradients, "gradients")
    if not initial_resolution_m or len(initial_resolution_m) != len(gradients):
        raise ValueError("initial_resolution_m et gradients doivent etre non vides et de meme taille.")
    for idx, g in enumerate(gradients):
        if not isinstance(g, PiecewiseLogGradient):
            raise TypeError(f"gradients[{idx}] doit etre une instance de PiecewiseLogGradient.")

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
                raise OverflowError("le cout energetique marginal a deborde.")
            costs.append(cost_val)

    energies: List[float] = [profile.initial_energy]
    energy = profile.initial_energy
    clamped = False
    total_dissipated = 0.0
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
                raise OverflowError("la perte trapezoidale a deborde.")
        total_dissipated += loss
        raw_next = energy - loss
        if raw_next < 0.0:
            clamped = True
            energy = 0.0
        else:
            energy = raw_next
        energies.append(energy)

    budget = EnergyBudget(
        initial_j=profile.initial_energy,
        remaining_j=energies[-1],
        dissipated_j=total_dissipated,
        clamped=clamped,
    )

    return EnergySampledProfile(
        distances_m=tuple(distances),
        energies_j=tuple(energies),
        marginal_cost_j_per_m=tuple(costs),
        cell_volumes_m3=tuple(volumes),
        exact_analytical=exact_analytical,
        clamped=clamped,
        energy_budget=budget,
    )


def compute_energy_profile(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    h0_m: float,
    granularity: PiecewiseLogGradient,
    dimensions: int = 3,
    exact_analytical: bool = True,
) -> Tuple[Tuple[float, float, float], ...]:
    dims = require_int_positive(dimensions, "dimensions")
    h0 = require_positive(h0_m, "h0_m")
    if not isinstance(granularity, PiecewiseLogGradient):
        raise TypeError("granularity doit etre une instance de PiecewiseLogGradient.")
    sampled = compute_energy_profile_multidim(
        distances_m=distances_m, profile=profile,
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
    if not isinstance(profile, EnergyProfile):
        raise TypeError("profile doit etre une instance de EnergyProfile.")
    require_sequence_not_bytes(initial_resolution_m, "initial_resolution_m")
    require_sequence_not_bytes(gradients, "gradients")
    if not initial_resolution_m or len(initial_resolution_m) != len(gradients):
        raise ValueError("initial_resolution_m et gradients doivent etre non vides et de meme taille.")
    for idx, g in enumerate(gradients):
        if not isinstance(g, PiecewiseLogGradient):
            raise TypeError(f"gradients[{idx}] doit etre une instance de PiecewiseLogGradient.")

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
    dims = require_int_positive(dimensions, "dimensions")
    h0 = require_positive(h0_m, "h0_m")
    if not isinstance(granularity, PiecewiseLogGradient):
        raise TypeError("granularity doit etre une instance de PiecewiseLogGradient.")
    return find_energy_limit_exact_multidim(
        distances_m=distances_m, profile=profile,
        initial_resolution_m=(h0,) * dims,
        gradients=(granularity,) * dims,
        minimum_energy=minimum_energy,
    )


def _validate_profile_row(row: object) -> Tuple[float, float, float]:
    if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, (tuple, list)) or len(row) != 3:
        raise ValueError("chaque ligne doit etre un triplet (distance, cell_volume, energy).")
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
    require_sequence_not_bytes(profile_rows, "profile_rows")
    min_e = require_nonnegative(minimum_energy, "minimum_energy")
    if not profile_rows:
        raise ValueError("profile_rows ne doit pas etre vide.")
    prev_d = -math.inf
    prev_e = math.inf
    for row in profile_rows:
        dist, _cell, e_val = _validate_profile_row(row)
        if dist <= prev_d:
            raise ValueError("les distances du profil doivent etre strictement croissantes.")
        if e_val > prev_e + _EPS:
            raise ValueError("le profil energetique doit etre monotone decroissant.")
        if e_val <= min_e:
            return dist
        prev_d = dist
        prev_e = e_val
    return None


def find_energy_limit_interpolated(
    profile_rows: Sequence[Tuple[float, float, float]],
    minimum_energy: float = 0.0,
) -> Optional[float]:
    require_sequence_not_bytes(profile_rows, "profile_rows")
    min_e = require_nonnegative(minimum_energy, "minimum_energy")
    if not profile_rows:
        raise ValueError("profile_rows ne doit pas etre vide.")
    prev_d: Optional[float] = None
    prev_e: Optional[float] = None
    for row in profile_rows:
        dist, _cell, e_val = _validate_profile_row(row)
        if prev_d is not None and prev_e is not None:
            if dist <= prev_d:
                raise ValueError("les distances du profil doivent etre strictement croissantes.")
            if e_val > prev_e + _EPS:
                raise ValueError("le profil energetique doit etre monotone decroissant.")
            if e_val <= min_e:
                drop = prev_e - e_val
                if drop <= _EPS:
                    return dist
                frac = (prev_e - min_e) / drop
                est = prev_d + frac * (dist - prev_d)
                if not math.isfinite(est):
                    raise OverflowError("la limite energetique interpolee n'est pas finie.")
                return est
        elif e_val <= min_e:
            return dist
        prev_d = dist
        prev_e = e_val
    return None


@dataclass(frozen=True)
class RadialDomain:
    start_m: float
    end_m: float

    def __post_init__(self) -> None:
        start = require_nonnegative(self.start_m, "start_m")
        end = require_nonnegative(self.end_m, "end_m")
        if end < start:
            raise ValueError("end_m doit etre >= start_m.")
        object.__setattr__(self, "start_m", start)
        object.__setattr__(self, "end_m", end)

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m


def compute_radial_overlap(first: RadialDomain, second: RadialDomain) -> Optional[Tuple[float, float]]:
    if not isinstance(first, RadialDomain) or not isinstance(second, RadialDomain):
        raise TypeError("les arguments doivent etre des instances de RadialDomain.")
    start = max(first.start_m, second.start_m)
    end = min(first.end_m, second.end_m)
    return (start, end) if end > start else None


def radial_overlap_length(first: RadialDomain, second: RadialDomain) -> float:
    if not isinstance(first, RadialDomain) or not isinstance(second, RadialDomain):
        raise TypeError("les arguments doivent etre des instances de RadialDomain.")
    return max(0.0, min(first.end_m, second.end_m) - max(first.start_m, second.start_m))


def radial_overlap_fraction(first: RadialDomain, second: RadialDomain) -> float:
    overlap = radial_overlap_length(first, second)
    union = first.length_m + second.length_m - overlap
    if union <= _EPS:
        return 1.0 if abs(first.start_m - second.start_m) <= _EPS else 0.0
    return overlap / union


def latent_availability(depth: float, depth_scale: float, baseline: float = 1.0) -> float:
    """
    Convention v2.3 : A(d) = baseline * exp(-depth / depth_scale).

    Loi exponentielle phenomenologique de disponibilite latente.
    Aucune energie d'activation, temperature ou constante de Boltzmann
    n'intervient dans cette expression ; [depth_scale] = m.
    """
    d = require_nonnegative(depth, "depth")
    s = require_positive(depth_scale, "depth_scale")
    b = require_probability(baseline, "baseline")
    exponent = -d / s
    if not math.isfinite(exponent):
        raise OverflowError("l'exposant de decroissance de disponibilite a deborde.")
    return min(1.0, max(0.0, b * safe_exp(exponent, "availability decay")))


def formation_energy(depth: float, base_energy: float, formation_cost_per_depth: float) -> float:
    d = require_nonnegative(depth, "depth")
    e_base = require_nonnegative(base_energy, "base_energy")
    c_form = require_nonnegative(formation_cost_per_depth, "formation_cost_per_depth")
    result = e_base + c_form * d
    if not math.isfinite(result):
        raise OverflowError("l'energie de formation a deborde.")
    return result


def reactivation_energy(
    depth: float,
    minimum_energy: float,
    reconstruction_energy: float,
    repetition_count: int,
    learning_rate: float,
) -> float:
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
        raise OverflowError("l'energie de reactivation a deborde.")
    return result


# ============================================================
# 5. PROTOCOLES DE FALSIFIABILITE (Q1, Q2, Q3)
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
    expanded_uncertainty_95_m: float = 0.0
    effective_dof: float = 0.0
    coverage_factor_k: float = 2.0
    relative_expanded_uncertainty_pct: float = 0.0
    thermal_noise_power_w: float = 0.0
    # None : comparaison W (thermique) vs T (capteur) non definie
    # sans modele de couplage ; ne pas conclure a un "battement" du plancher.
    sensor_beats_thermal_floor: Optional[bool] = None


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
    require_sequence_not_bytes(amplitudes, "amplitudes")
    vox_vol = require_positive(voxel_volume_m3, "voxel_volume_m3")
    if not amplitudes:
        raise ValueError("amplitudes ne doit pas etre vide.")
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
    Q1 : Teste la modulation fonctionnelle face a des substituts nuls reels.

    Hypotheses (criteres operationnels du modele) :
        H0 (non-pertinent) : V_p_mesure ~ V_p_nul  OU  MI_corrigee <= 0.02 bit
                             OU  ICC(2,1) < 0.70
        H1 (pertinent)     : V_p_mesure distinct des nuls  ET  MI > 0.02  ET  ICC >= 0.70

    Verrous :
        - Var(null) == 0 : pas de faux z-score par /EPSILON (tolerance)
        - MI : correction de biais Miller-Madow (raw conservee)
        - Absence de replicats : statut INDETERMINE (pas REFUTE)
        - Validation statistique operationnelle != preuve ontologique
    """
    require_sequence_not_bytes(active_voxel_amplitudes, "active_voxel_amplitudes")
    require_sequence_not_bytes(task_labels, "task_labels")
    require_sequence_not_bytes(null_surrogate_runs, "null_surrogate_runs")
    vox_vol = require_positive(voxel_volume_m3, "voxel_volume_m3")
    min_icc = require_finite(min_icc_threshold, "min_icc_threshold")
    if min_icc > 1.0:
        raise ValueError("min_icc_threshold ne peut pas depasser 1.0.")
    z_thr = require_positive(z_score_threshold, "z_score_threshold")

    n = len(active_voxel_amplitudes)
    if n == 0 or len(task_labels) != n:
        raise ValueError("Series non vides et de meme taille requises.")
    amps = [require_finite(a, f"active_voxel_amplitudes[{i}]") for i, a in enumerate(active_voxel_amplitudes)]
    labels = [require_int_nonnegative(lbl, f"task_labels[{i}]") for i, lbl in enumerate(task_labels)]

    if len(null_surrogate_runs) < 2:
        raise ValueError("Au moins 2 substituts nuls requis.")
    for idx, run in enumerate(null_surrogate_runs):
        require_sequence_not_bytes(run, f"null_surrogate_runs[{idx}]")
        if len(run) != n:
            raise ValueError(f"null_surrogate_runs[{idx}] doit avoir la meme longueur que active_voxel_amplitudes.")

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
        verdict = "INDETERMINE_REPRODUCTIBILITE_NON_EVALUEE"
        if is_distinct and is_informative:
            note = (
                f"Modulation distincte et informative (Z={z_label}, MI_corr={mi_corrected:.3f} bits, "
                f"MI_brute={raw_mi:.3f} bits), statut suspendu faute de replicats de session."
            )
        else:
            note = (
                f"Modulation non etablie face aux substituts (Z={z_label}, MI_corr={mi_corrected:.3f} bits, "
                f"MI_brute={raw_mi:.3f} bits) et reproductibilite non evaluee faute de replicats de session."
            )
    else:
        icc_raw = compute_icc_2_1_untruncated(icc_session_replicates)
        icc_val = icc_raw
        if math.isnan(icc_raw):
            is_reproducible = False
            if is_distinct and is_informative:
                is_inconclusive = True
                is_falsified = False
                verdict = "INDETERMINE_ICC_INDEFINI"
                note = (
                    f"Modulation distincte et informative (Z={z_label}, MI_corr={mi_corrected:.3f} bits), "
                    "mais ICC(2,1) mathematiquement indefini (variance nulle ou denominateur nul)."
                )
            else:
                is_inconclusive = False
                is_falsified = True
                verdict = "REFUTE_NON_BIOLOGIQUEMENT_PERTINENT"
                note = (
                    f"Z={z_label}, MI_corr={mi_corrected:.3f} bits (MI_brute={raw_mi:.3f} bits), "
                    "ICC(2,1) indefini (variance nulle ou denominateur nul)."
                )
        else:
            is_reproducible = icc_raw >= min_icc
            is_inconclusive = False
            is_falsified = not (is_distinct and is_informative and is_reproducible)
            verdict = (
                "PERTINENCE_VALIDEE_OPERATIONNELLEMENT"
                if not is_falsified
                else "REFUTE_NON_BIOLOGIQUEMENT_PERTINENT"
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
    bandwidth_hz: Optional[float] = None,
    temperature_k: float = _T_ROOM_K,
) -> Q2ExperimentalMeasurabilityResult:
    """
    Q2 : Propagation d'incertitude selon GUM (JCGM 100:2008).

    Hypotheses (criteres operationnels, niveau de confiance 95 %) :
        H0 (non-mesurable) : U_95 >= r/4  OU  SNR < 3  OU  err > 20 %
        H1 (mesurable)     : U_95 <  r/4  ET  SNR >= 3  ET  err <= 20 %

    Composantes :
        u_A(r_bar)       = s / sqrt(n)          [DoF = n-1]
        u_instrumentale  = delta_r / sqrt(12)   [DoF = infini, rectangulaire]
        u_gradient       = noise / gradient     [DoF = infini]
        U_95             = k_95 * u_c           [Welch-Satterthwaite]

    Le seuil spatial porte sur l'incertitude elargie U_95 (coherent avec
    le niveau de confiance 95 % annonce), et non sur l'incertitude-type u_c.

    Reference thermique (Johnson-Nyquist) :
        Si bandwidth_hz fourni : P_therm = k_B * T * B (W) est calcule
        et expose dans `thermal_noise_power_w` comme reference de *puissance*
        theorique uniquement. Cette grandeur (watts) n'est PAS directement
        comparable au bruit magnetique du capteur (teslas). Aucune conclusion
        du type "le capteur bat le plancher thermique" n'est tiree sans
        modele de couplage et conversion d'unites.

    Seuils operationnels du modele (pas une impossibilite universelle) :
        SNR >= 3, U_95/r < 0.25, err <= 20%
    """
    require_sequence_not_bytes(measured_radii_m, "measured_radii_m")
    require_sequence_not_bytes(cross_session_radii_m, "cross_session_radii_m")
    thr = require_positive(threshold_t, "threshold_t")
    noise = require_positive(sensor_noise_floor_t, "sensor_noise_floor_t")
    grad = require_positive(field_gradient_t_per_m, "field_gradient_t_per_m")
    res_nom = require_nonnegative(instrumental_nominal_resolution_m,
                                  "instrumental_nominal_resolution_m")
    temp_k = require_positive(temperature_k, "temperature_k")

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

    # --- GUM etendu : Welch-Satterthwaite + facteur k_95 ---
    n_disp = len(radii_1)
    u_c_expanded, nu_eff, k_95 = gum_expanded_uncertainty(
        u_components=(u_disp_mean, u_instrumental, sigma_gradient),
        dof_components=(float(n_disp - 1), math.inf, math.inf),
        confidence=0.95,
    )

    # --- Reference thermique (Johnson-Nyquist) ---
    # P = k_B * T * B : puissance en watts (pas une energie en joules).
    # Reference theorique uniquement ; pas de comparaison directe avec T.
    thermal_noise_w = 0.0
    if bandwidth_hz is not None:
        b_hz = require_positive(bandwidth_hz, "bandwidth_hz")
        thermal_noise_w = _K_BOLTZMANN * temp_k * b_hz
    # Indetermine : conversion W <-> T non definie sans modele de couplage.
    sensor_beats_thermal: Optional[bool] = None

    mean_sess2 = math.fsum(radii_2) / len(radii_2)
    sym_ref = 0.5 * (abs(mean_r) + abs(mean_sess2))
    reproducibility_err_pct = (0.0 if sym_ref == 0.0
                               else (abs(mean_r - mean_sess2) / sym_ref) * 100.0)

    # Critere spatial sur U_95 (coherent avec le niveau de confiance 95 %).
    resolvable = (
        (mean_r > 0.0)
        and (snr >= 3.0)
        and (u_c_expanded < mean_r * 0.25)
        and (reproducibility_err_pct <= 20.0)
    )
    is_falsified = not resolvable

    relative_U_pct = (100.0 * u_c_expanded / mean_r) if mean_r > 0.0 else math.inf

    # Verdict operationnel (conditions testees), pas impossibilite universelle.
    verdict = ("MESURABLE_METROLOGIQUEMENT" if not is_falsified
               else "MESURABILITE_NON_ETABLIE")
    note = (
        f"SNR={snr_db:.2f} dB (ratio={snr:.3f}), u_c={sigma_total*1e3:.2f} mm, "
        f"U_95={u_c_expanded*1e3:.2f} mm (k={k_95:.2f}, nu_eff={nu_eff:.1f}), "
        f"u_A_moy={u_disp_mean*1e3:.2f} mm [s={sample_std*1e3:.2f} mm], "
        f"grad={sigma_gradient*1e3:.2f} mm, inst={u_instrumental*1e3:.2f} mm, "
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
        expanded_uncertainty_95_m=u_c_expanded,
        effective_dof=nu_eff,
        coverage_factor_k=k_95,
        relative_expanded_uncertainty_pct=relative_U_pct,
        thermal_noise_power_w=thermal_noise_w,
        sensor_beats_thermal_floor=sensor_beats_thermal,
    )


def audit_q3_behavioral_coupling(
    v_p_series: Sequence[float],
    subjective_reports: Sequence[float],
) -> Q3BehavioralCouplingResult:
    """
    Q3 : Covariance statistique V_p <-> rapports subjectifs.

    Hypotheses (criteres operationnels du modele) :
        H0 (pas de couplage) : r = 0  OU  p >= 0.01  OU  Delta-AICc <= 2
        H1 (couplage candidat) : r != 0  ET  p < 0.01  ET  Delta-AICc > 2

    Verrou ontologique ABSOLU :
        ontological_identity_proven = False
        (une covariance n'est PAS un correlat neuronal - NCC ;
         ne demontre jamais une preuve de conscience)

    Limites :
        - Observations supposees independantes (pas de correction d'autocorrelation)
        - AICc suppose des residus gaussiens (non verifie)
        - n >= 6 requis (minimum pour DoF AICc)
        - Couplage statistique candidat != identite ontologique
    """
    require_sequence_not_bytes(v_p_series, "v_p_series")
    require_sequence_not_bytes(subjective_reports, "subjective_reports")
    n = len(v_p_series)
    if n != len(subjective_reports) or n < 6:
        raise ValueError("Au moins 6 observations synchronisees requises.")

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
            aicc_m1 = -math.inf
            delta_aicc = math.inf
        else:
            aicc_m1 = n * math.log(mse_m1) + 2 * k_m1 + (2 * k_m1 * (k_m1 + 1)) / (n - k_m1 - 1)
            delta_aicc = aicc_m0 - aicc_m1

    is_significant = (p_val < 0.01) and (delta_aicc > 2.0)
    is_falsified = not is_significant

    verdict = ("COVARIANCE_COMPORTEMENTALE_VALIDEE"
               if not is_falsified else "REFUTE_AUCUNE_COVARIANCE_COMPORTEMENTALE")
    daicc_txt = "+inf" if math.isinf(delta_aicc) and delta_aicc > 0 else f"{delta_aicc:.2f}"
    note = (
        f"Covariance statistique validee (r={r:.3f}, p={p_val:.4e}, Delta-AICc={daicc_txt}; "
        "observations supposees independantes). ATTENTION : ne demontre pas un NCC "
        "(absence de chaine causale neuronale directe instrumentee)."
        if not is_falsified
        else f"Aucun gain d'information predictif face au modele constant (r={r:.3f}, p={p_val:.4e}, Delta-AICc={daicc_txt})."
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
    require_sequence_not_bytes(state_vector, "state_vector")
    require_sequence_not_bytes(actualization_weights, "actualization_weights")
    require_sequence_not_bytes(attentional_gains, "attentional_gains")
    if (not state_vector
            or len(state_vector) != len(actualization_weights)
            or len(state_vector) != len(attentional_gains)):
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


def compute_h0_persistence_intervals(coordinates: Sequence[Sequence[float]]) -> List[PersistenceInterval0D]:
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
            raise ValueError("Tous les points doivent avoir la meme dimension.")
        clean_pts.append(tuple(require_finite(val, f"coordinates[{i}][{d}]")
                               for d, val in enumerate(point)))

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
# 7. BANC DE TESTS PRINCIPAL (23 TESTS PRESERVES & ALIGNES v2.3)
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
        avail = latent_availability(0.5, 2.0)
        self.assertTrue(0.5 < avail <= 1.0)

    def test_12_formation_reactivation_asymmetry(self) -> None:
        form = formation_energy(0.5, 2.0, 4.0)
        react = reactivation_energy(0.5, 0.2, 0.8, 4, 0.5)
        self.assertLess(react, form)

    def test_13_repetition_reduces_reactivation_cost(self) -> None:
        costs = [reactivation_energy(0.5, 0.2, 0.8, n, 0.5) for n in (0, 1, 5, 20)]
        for prev, curr in zip(costs, costs[1:]):
            self.assertLess(curr, prev)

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
        self.assertEqual(res.verdict, "INDETERMINE_REPRODUCTIBILITE_NON_EVALUEE")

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
        self.assertEqual(res.verdict, "COVARIANCE_COMPORTEMENTALE_VALIDEE")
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
        g = HolonymicGraph(("A", "B", "C", "D"), (("A", "B"),),
                           (("A", "1"), ("B", "2"), ("C", "3"), ("D", "4")), c)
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
# 8. TESTS COMPLEMENTAIRES : DURCISSEMENT + PHYSIQUE + v2.3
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

        ep = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.1, kappa0=0.4,
                           initial_cell_volume=8.0, beta=0.5)
        dists = (0.0, 0.5, 1.0)
        rows_v23 = compute_energy_profile(dists, ep, h0_m=2.0, granularity=g_v23, dimensions=3)
        sampled_md = compute_energy_profile_multidim(dists, ep, (2.0, 2.0, 2.0),
                                                     (g_v23, g_v23, g_v23))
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
            1.0, places=12,
        )

    def test_25_v23_holonymic_graph_signature_parity(self) -> None:
        g = HolonymicGraph(nodes=("whole", "part"), edges=(("whole", "part"),))
        self.assertEqual(set(g.canonical_payload().keys()), {"nodes", "edges"})
        expected_raw = json.dumps(
            {"edges": [["whole", "part"]], "nodes": ["part", "whole"]},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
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

        g_tiny = PiecewiseLogGradient(((0.0, 1e-9),))
        ep_tiny = EnergyProfile(initial_energy=5.0, baseline_loss_per_m=0.0, kappa0=2.0, beta=1.0)
        res_tiny = compute_energy_profile_multidim((0.0, 1.0), ep_tiny,
                                                    (1.0, 1.0, 1.0), (g_tiny,) * 3)
        gamma_t = 3e-9
        self.assertAlmostEqual(5.0 - res_tiny.energies_j[-1],
                               (2.0 / gamma_t) * math.expm1(gamma_t), places=12)

        g_steep = PiecewiseLogGradient(((0.0, 300.0),))
        ep_zero_k = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.5,
                                  kappa0=0.0, beta=1.0)
        self.assertAlmostEqual(
            _integrate_loss_subinterval_multidim(0.0, 1.0, ep_zero_k,
                                                  (1.0, 1.0, 1.0), (g_steep,) * 3),
            0.5, places=12,
        )

    def test_27_q3_exact_binary_linear_fit_not_refuted(self) -> None:
        v_p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        rep = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
        res = audit_q3_behavioral_coupling(v_p, rep)
        self.assertEqual(res.correlation_r, 1.0)
        self.assertEqual(res.p_value, 0.0)
        self.assertTrue(math.isinf(res.delta_aicc) and res.delta_aicc > 0.0)
        self.assertEqual(res.verdict, "COVARIANCE_COMPORTEMENTALE_VALIDEE")
        self.assertFalse(res.ontological_identity_proven)
        self.assertFalse(res.is_falsified)

    def test_28_q3_uncorrelated_and_constant_series_refuted(self) -> None:
        v_p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        rep_uncorr = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0]
        res_u = audit_q3_behavioral_coupling(v_p, rep_uncorr)
        self.assertAlmostEqual(res_u.correlation_r, 0.0, places=12)
        self.assertTrue(res_u.is_falsified)

        res_c = audit_q3_behavioral_coupling(v_p, [2.0] * 6)
        self.assertEqual(res_c.correlation_r, 0.0)
        self.assertTrue(res_c.is_falsified)

    def test_29_q1_constant_null_tiny_rounding_not_false_positive(self) -> None:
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
        self.assertGreater(res.raw_mutual_information_bits, 0.02)
        self.assertEqual(res.mutual_information_bits, 0.0)
        self.assertFalse(res.is_statistically_informative)
        self.assertIn("non etablie", res.note)
        self.assertNotIn("demontree", res.note)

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
        self.assertEqual(res.verdict, "PERTINENCE_VALIDEE_OPERATIONNELLEMENT")

    def test_32_icc_offset_stability_and_undefined_cases(self) -> None:
        offset = 1e6
        icc_off = compute_icc_2_1_untruncated([
            [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0],
            [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0],
        ])
        self.assertAlmostEqual(icc_off, 1.0, places=10)

        self.assertTrue(math.isnan(compute_icc_2_1_untruncated([[5.0, 5.0], [5.0, 5.0]])))
        self.assertTrue(math.isnan(compute_icc_2_1_untruncated([[1.0, 5.0], [5.0, 1.0]])))

        res_undef = audit_q1_biological_pertinence(
            active_voxel_amplitudes=[10.0, 10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0],
            voxel_volume_m3=1e-6,
            task_labels=[1, 1, 1, 1, 0, 0, 0, 0],
            null_surrogate_runs=[[5.0] * 8, [5.2, 4.8] * 4],
            icc_session_replicates=[[5.0, 5.0], [5.0, 5.0]],
        )
        self.assertTrue(res_undef.is_inconclusive)
        self.assertFalse(res_undef.is_falsified)
        self.assertEqual(res_undef.verdict, "INDETERMINE_ICC_INDEFINI")

    def test_33_q2_validated_case_symmetry_and_validation(self) -> None:
        r1 = [0.20, 0.202, 0.198, 0.20]
        r2 = [0.205, 0.205]
        res = audit_q2_experimental_measurability(r1, 1e-12, 1e-13, 1e-10, 0.01, r2)
        self.assertEqual(res.verdict, "MESURABLE_METROLOGIQUEMENT")
        self.assertTrue(res.is_physically_resolvable)
        self.assertAlmostEqual(res.dispersion_uncertainty_m,
                               res.sample_std_m / math.sqrt(len(r1)), places=12)

        res_swap = audit_q2_experimental_measurability(r2, 1e-12, 1e-13, 1e-10, 0.01, r1)
        self.assertAlmostEqual(res.cross_session_error_pct, res_swap.cross_session_error_pct, places=12)

        res_low_snr = audit_q2_experimental_measurability(r1, 2.999e-13, 1e-13, 1e-10, 0.01, r2)
        self.assertFalse(res_low_snr.is_physically_resolvable)
        self.assertEqual(res_low_snr.verdict, "MESURABILITE_NON_ETABLIE")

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
            "", "   ", "not!base64@",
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

        with self.assertRaises(ValueError):
            decode_holonymic_code(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decode_holonymic_code(123)  # type: ignore[arg-type]

    # --- 7 NOUVEAUX TESTS PHYSIQUES (overlay 1.0) ---

    def test_36_energy_budget_conservation_and_physical_validity(self) -> None:
        """Verrou : conservation E_init = E_rest + E_diss (hors saturation)."""
        g = PiecewiseLogGradient(((0.0, 0.3),))
        ep = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.5,
                           kappa0=0.2, beta=1.0)
        res = compute_energy_profile_multidim(
            (0.0, 0.5, 1.0), ep, (1.0, 1.0, 1.0), (g, g, g)
        )
        budget = res.energy_budget
        assert budget is not None
        self.assertTrue(budget.is_physically_valid)
        self.assertAlmostEqual(budget.conservation_residual_j, 0.0, places=10)
        self.assertAlmostEqual(budget.dissipated_j, 10.0 - res.energies_j[-1], places=10)

    def test_37_energy_budget_detects_unphysical_extrapolation(self) -> None:
        """Verrou : clamp = extrapolation non-physique (E < 0 modelise)."""
        g = PiecewiseLogGradient(((0.0, 0.0),))
        ep = EnergyProfile(initial_energy=1.0, baseline_loss_per_m=10.0,
                           kappa0=0.0, beta=1.0)
        res = compute_energy_profile_multidim(
            (0.0, 0.5, 1.0), ep, (1.0, 1.0, 1.0), (g, g, g)
        )
        self.assertTrue(res.clamped)
        assert res.energy_budget is not None
        self.assertFalse(res.energy_budget.is_physically_valid)
        # Conservation non satisfaite : le modele a extrapole au-dela de E=0
        self.assertGreater(res.energy_budget.conservation_residual_j, 0.0)

    def test_38_gum_welch_satterthwaite_and_coverage_factor(self) -> None:
        """Verrou : GUM etendu avec nu_eff et k_95 (DoF reels, sans arrondi)."""
        u_large, nu_large, k_large = gum_expanded_uncertainty(
            (1.0, 1.0), (math.inf, math.inf), confidence=0.95
        )
        self.assertAlmostEqual(k_large, 1.95996398454, places=4)
        self.assertTrue(math.isinf(nu_large))

        u_small, nu_small, k_small = gum_expanded_uncertainty(
            (1.0, 0.0), (3.0, math.inf), confidence=0.95
        )
        self.assertGreater(k_small, k_large)
        self.assertAlmostEqual(nu_small, 3.0, places=6)
        self.assertAlmostEqual(u_small, k_small * 1.0, places=6)

        # DoF non entier (Welch-Satterthwaite) : pas d'arrondi
        u_frac, nu_frac, k_frac = gum_expanded_uncertainty(
            (1.0, 0.5), (4.5, 7.0), confidence=0.95
        )
        self.assertFalse(nu_frac == int(nu_frac))  # non entier
        self.assertGreater(nu_frac, 0.0)
        self.assertGreater(k_frac, k_large)
        # student_t_p_value accepte df reel
        self.assertAlmostEqual(student_t_p_value(0.0, 3.7), 1.0, places=12)

    def test_39_q2_includes_expanded_uncertainty_and_thermal_power(self) -> None:
        """Verrou : Q2 expose U_95, nu_eff, k ; reference thermique en W (puissance)."""
        r1 = [0.20, 0.202, 0.198, 0.20]
        r2 = [0.205, 0.205]
        res = audit_q2_experimental_measurability(
            r1, 1e-12, 1e-13, 1e-10, 0.01, r2, bandwidth_hz=1.0,
        )
        self.assertGreater(res.expanded_uncertainty_95_m, 0.0)
        self.assertGreater(res.effective_dof, 0.0)
        self.assertGreaterEqual(res.coverage_factor_k, 1.9)
        self.assertGreater(res.thermal_noise_power_w, 0.0)
        expected_thermal_w = 1.380649e-23 * 293.15 * 1.0  # k_B * T * B [W]
        self.assertAlmostEqual(res.thermal_noise_power_w, expected_thermal_w, places=25)
        # Pas de comparaison W vs T : indicateur indetermine
        self.assertIsNone(res.sensor_beats_thermal_floor)

    def test_40_q2_backward_compat_no_bandwidth(self) -> None:
        """Compatibilite : sans bandwidth_hz, thermal_noise_power_w == 0.0."""
        r1 = [0.20, 0.202, 0.198, 0.20]
        r2 = [0.205, 0.205]
        res = audit_q2_experimental_measurability(
            r1, 1e-12, 1e-13, 1e-10, 0.01, r2
        )
        self.assertEqual(res.thermal_noise_power_w, 0.0)
        self.assertGreater(res.expanded_uncertainty_95_m, 0.0)
        self.assertIsNone(res.sensor_beats_thermal_floor)

    def test_41_version_family_markers_present(self) -> None:
        """Verrou : marqueurs de famille presents pour audit corpus."""
        self.assertTrue(_VERSION_FAMILY.startswith("biofield-holonymic"))
        self.assertIn("v2.3", _VERSION_FAMILY)
        self.assertIn("physically", _VERSION_PHYS)

    def test_42_phenomenological_latent_availability(self) -> None:
        """Verrou : A(d) = baseline * exp(-d/scale) — loi exponentielle phenomenologique."""
        self.assertAlmostEqual(latent_availability(0.0, 2.0, 1.0), 1.0)
        self.assertAlmostEqual(latent_availability(2.0, 2.0, 1.0), math.exp(-1.0), places=12)
        self.assertLess(latent_availability(3.0, 2.0), latent_availability(1.0, 2.0))
        # Monotonie et bornes (pas d'assimilation Boltzmann/Arrhenius)
        self.assertTrue(0.0 <= latent_availability(10.0, 2.0) <= 1.0)

    def test_43_q2_verdict_non_etablie_not_absolute_refutation(self) -> None:
        """Verdict Q2 : echec operationnel, pas impossibilite universelle."""
        r1 = [0.20, 0.202, 0.198, 0.20]
        r2 = [0.50, 0.50]  # erreur cross-session elevee
        res = audit_q2_experimental_measurability(
            r1, 1e-12, 1e-13, 1e-10, 0.01, r2
        )
        self.assertTrue(res.is_falsified)
        self.assertEqual(res.verdict, "MESURABILITE_NON_ETABLIE")
        self.assertNotIn("REFUTE_EXPERIMENTALEMENT", res.verdict)

    def test_44_student_t_accepts_real_df(self) -> None:
        """student_t_p_value accepte des df reels (Welch-Satterthwaite)."""
        p_int = student_t_p_value(1.0, 5)
        p_real = student_t_p_value(1.0, 5.3)
        self.assertTrue(0.0 < p_real < 1.0)
        self.assertNotAlmostEqual(p_int, p_real, places=6)
        with self.assertRaises(ValueError):
            student_t_p_value(1.0, 0.0)
        with self.assertRaises(ValueError):
            student_t_p_value(1.0, -1.0)

    def test_45_q3_ontological_lock_preserved(self) -> None:
        """Verrou ontologique Q3 : jamais de preuve de conscience."""
        v_p = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        rep = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        res = audit_q3_behavioral_coupling(v_p, rep)
        self.assertFalse(res.ontological_identity_proven)
        self.assertTrue(res.is_behavioral_coupling_candidate)


# ============================================================
# 9. POINT D'ENTREE
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
