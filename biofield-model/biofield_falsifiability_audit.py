#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — AUDIT DE FALSIFIABILITÉ EMPIRIQUE
=================================================

Auteur : Xioranne Lessard — Axiomes Base Labs
Fichier : biofield_falsifiability_audit.py
Statut : protocole méthodologique autonome, exploratoire et réfutable.

OBJET
-----
Formaliser trois mises à l'épreuve distinctes du volume opérationnel :

Q1 — Pertinence biologique : apporte-t-il une information associée à une
     condition fonctionnelle au-delà d'un modèle nul construit par substitution ?
Q2 — Mesurabilité : une frontière de champ est-elle détectable au-dessus du
     bruit et sa localisation est-elle reproductible/incertaine ?
Q3 — Corrélats phénoménologiques : le volume opérationnel covarie-t-il avec
     des rapports subjectifs recueillis dans un protocole contrôlé ?

PRÉCAUTIONS
-----------
- Ce module n'établit aucune mesure biologique réelle à partir de données
  synthétiques.
- Une association statistique ne démontre ni causalité ni identité entre une
  grandeur physique et une expérience consciente.
- Une absence de données, de réplication ou de puissance ne vaut pas réfutation.
- Les seuils d'effet, le plan d'échantillonnage et les contrôles doivent être
  préenregistrés pour une étude empirique.
- Les six tests intégrés vérifient le comportement logiciel sur des données
  synthétiques uniquement.

DÉPENDANCE
----------
NumPy.

Exécution des tests :
    python biofield_falsifiability_audit.py

API principale :
    audit_q1_biological_relevance(...)
    audit_q2_magnetic_boundary(...)
    audit_q3_phenomenological_correlates(...)

Unités de volume : cohérentes avec celles fournies dans cell_volumes.
Aucune unité physique n'est imposée par ce module.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import permutations
from typing import Any, Dict, Optional
import math
import unittest

import numpy as np


# ---------------------------------------------------------------------------
# VERDICTS ET EXCEPTIONS
# ---------------------------------------------------------------------------

COMPATIBLE = "compatible_avec_hypothese"
INCOMPATIBLE = "incompatible_avec_hypothese"
NON_CONCLUANT = "non_concluant"
PROTOCOLE_INVALIDE = "protocole_invalide"


class AuditInputError(ValueError):
    """Entrées insuffisantes, incohérentes ou de dimensions invalides."""


# ---------------------------------------------------------------------------
# STRUCTURES DE RÉSULTATS
# ---------------------------------------------------------------------------

@dataclass
class Q1Result:
    verdict: str
    n_trials: int
    n_cells: int
    observed_mutual_information_bits: float
    surrogate_mutual_information_mean_bits: Optional[float]
    surrogate_mutual_information_sd_bits: Optional[float]
    empirical_p_value: Optional[float]
    n_surrogates: int
    scale_invariance_relative_error: Optional[float]
    scale_invariance_tested: bool
    icc_absolute_agreement: Optional[float]
    icc_available: bool
    interpretation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Q2Result:
    verdict: str
    n_radii: int
    n_repeats: int
    boundary_radius_m: Optional[float]
    boundary_sd_m: Optional[float]
    boundary_uncertainty_m: Optional[float]
    detectable_radius_count: int
    snr_min: float
    threshold_t: float
    interpretation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Q3Result:
    verdict: str
    n_observations: int
    pearson_r: Optional[float]
    permutation_p_value: Optional[float]
    permutation_count: int
    baseline_aic: Optional[float]
    extended_aic: Optional[float]
    delta_aic_extended_minus_baseline: Optional[float]
    interpretation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# VALIDATION ET GÉOMÉTRIE OPÉRATIONNELLE
# ---------------------------------------------------------------------------

def _as_float_array(value: Any, name: str, ndim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if ndim is not None and arr.ndim != ndim:
        raise AuditInputError(f"{name} doit avoir {ndim} dimension(s).")
    if not np.all(np.isfinite(arr)):
        raise AuditInputError(f"{name} contient des valeurs non finies.")
    return arr


def operational_volume(information_weights: Any, cell_volumes: Any) -> float:
    """Calcule V_op = 1 / sum(p_k² / ΔV_k), avec p_k normalisés.

    Les poids d'information doivent être non négatifs et les volumes cellulaires
    strictement positifs. Le résultat est exprimé dans l'unité de cell_volumes.
    """
    weights = _as_float_array(information_weights, "information_weights", 1)
    volumes = _as_float_array(cell_volumes, "cell_volumes", 1)
    if weights.size == 0 or weights.shape != volumes.shape:
        raise AuditInputError("Poids et volumes doivent être non vides et de même taille.")
    if np.any(weights < 0) or np.any(volumes <= 0):
        raise AuditInputError("Poids >= 0 et volumes strictement positifs requis.")
    total = float(np.sum(weights))
    if total <= 0:
        raise AuditInputError("La somme des poids d'information doit être positive.")
    p = weights / total
    denominator = float(np.sum((p * p) / volumes))
    if denominator <= 0 or not math.isfinite(denominator):
        raise AuditInputError("Dénominateur invalide pour le volume opérationnel.")
    return 1.0 / denominator


def _mutual_information_bits(values: np.ndarray, labels: np.ndarray, bins: int = 5) -> float:
    """Information mutuelle empirique entre une variable continue et des labels.

    La variable continue est discrétisée par quantiles. Les ex-aequo peuvent
    réduire le nombre effectif de classes, ce qui est accepté explicitement.
    """
    x = np.asarray(values, dtype=float).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if x.size != y.size or x.size < 2:
        raise AuditInputError("Valeurs et labels doivent avoir la même taille (>= 2).")
    if bins < 2:
        raise AuditInputError("bins doit être >= 2.")
    if np.unique(y).size < 2:
        return 0.0
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size <= 2:
        x_class = np.zeros(x.size, dtype=int)
    else:
        x_class = np.digitize(x, edges[1:-1], right=True)
    _, xi = np.unique(x_class, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    joint = np.zeros((int(xi.max()) + 1, int(yi.max()) + 1), dtype=float)
    np.add.at(joint, (xi, yi), 1.0)
    joint /= float(x.size)
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    expected = px @ py
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log2(joint[mask] / expected[mask])))


def _icc_absolute_agreement(replicates: np.ndarray) -> Optional[float]:
    """ICC(A,1), approximation ANOVA à deux facteurs, accord absolu.

    Matrice : lignes = sujets/cibles, colonnes = sessions/évaluateurs.
    Il faut au moins deux lignes et deux colonnes. L'ICC peut être négatif.
    """
    x = np.asarray(replicates, dtype=float)
    if x.ndim != 2 or min(x.shape) < 2 or not np.all(np.isfinite(x)):
        return None
    n, k = x.shape
    grand = float(x.mean())
    row_means = x.mean(axis=1)
    col_means = x.mean(axis=0)
    ss_rows = k * float(np.sum((row_means - grand) ** 2))
    ss_cols = n * float(np.sum((col_means - grand) ** 2))
    residual = x - row_means[:, None] - col_means[None, :] + grand
    ss_error = float(np.sum(residual ** 2))
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + (k * (ms_cols - ms_error) / n)
    if abs(denominator) < 1e-15:
        return None
    return float((ms_rows - ms_error) / denominator)


# ---------------------------------------------------------------------------
# Q1 — PERTINENCE BIOLOGIQUE
# ---------------------------------------------------------------------------

def audit_q1_biological_relevance(
    amplitudes: Any,
    task_labels: Any,
    cell_volumes: Any,
    null_surrogate_amplitudes: Any,
    *,
    replicate_volumes: Optional[Any] = None,
    scale_factors: tuple = (0.1, 0.5, 2.0, 10.0),
    bins: int = 5,
    alpha: float = 0.05,
) -> Q1Result:
    """Compare l'information observée à une distribution de substituts nuls.

    amplitudes : matrice (essais, cellules), valeurs >= 0.
    task_labels : une étiquette par essai.
    null_surrogate_amplitudes : tenseur (substituts, essais, cellules).
    replicate_volumes : matrice facultative (cibles, sessions) pour ICC(A,1).

    Le test d'invariance porte sur une multiplication globale des poids
    d'information : V_op doit rester invariant. Il ne prétend pas tester une
    invariance sous toute transformation spatiale ou biologique.
    """
    a = _as_float_array(amplitudes, "amplitudes", 2)
    labels = np.asarray(task_labels).reshape(-1)
    v = _as_float_array(cell_volumes, "cell_volumes", 1)
    nulls = _as_float_array(null_surrogate_amplitudes, "null_surrogate_amplitudes", 3)
    if a.shape[0] != labels.size or a.shape[1] != v.size:
        raise AuditInputError("Dimensions incompatibles entre amplitudes, labels et volumes.")
    if nulls.shape[1:] != a.shape or nulls.shape[0] < 1:
        raise AuditInputError("Les substituts doivent avoir la forme (B, essais, cellules), B >= 1.")
    if np.any(a < 0) or np.any(nulls < 0) or np.any(v <= 0):
        raise AuditInputError("Amplitudes >= 0 et volumes cellulaires > 0 requis.")
    if np.unique(labels).size < 2:
        raise AuditInputError("Au moins deux conditions de tâche sont requises.")
    if not (0 < alpha < 1):
        raise AuditInputError("alpha doit être compris entre 0 et 1.")

    observed_volumes = np.array([operational_volume(row, v) for row in a])
    observed_mi = _mutual_information_bits(observed_volumes, labels, bins)

    surrogate_mi = []
    for surrogate in nulls:
        surrogate_volumes = np.array([operational_volume(row, v) for row in surrogate])
        surrogate_mi.append(_mutual_information_bits(surrogate_volumes, labels, bins))
    surrogate_mi = np.asarray(surrogate_mi, dtype=float)
    p_value = float((1 + np.count_nonzero(surrogate_mi >= observed_mi)) / (len(surrogate_mi) + 1))

    base_volume = operational_volume(a[0], v)
    errors = []
    for factor in scale_factors:
        if not math.isfinite(float(factor)) or float(factor) <= 0:
            raise AuditInputError("Tous les facteurs d'échelle doivent être positifs et finis.")
        scaled = operational_volume(a[0] * float(factor), v)
        errors.append(abs(scaled - base_volume) / max(abs(base_volume), 1e-15))
    scale_error = float(max(errors)) if errors else None

    icc = None
    if replicate_volumes is not None:
        rv = _as_float_array(replicate_volumes, "replicate_volumes", 2)
        icc = _icc_absolute_agreement(rv)

    # L'absence de réplication n'est pas convertie en ICC=1.
    if p_value < alpha:
        verdict = COMPATIBLE
        interpretation = (
            "L'information mutuelle observée dépasse la distribution des substituts "
            "au seuil choisi. Résultat compatible avec une association fonctionnelle, "
            "à confirmer sur données indépendantes et avec contrôles préenregistrés."
        )
    else:
        verdict = NON_CONCLUANT
        interpretation = (
            "L'information observée ne dépasse pas la distribution des substituts au "
            "seuil choisi. Cela ne suffit pas à réfuter l'utilité du volume : puissance, "
            "qualité des substituts et adéquation des mesures restent à examiner."
        )
    if icc is None:
        interpretation += " Reproductibilité inter-sessions non estimable : réplicats absents ou insuffisants."
    return Q1Result(
        verdict=verdict,
        n_trials=int(a.shape[0]),
        n_cells=int(a.shape[1]),
        observed_mutual_information_bits=observed_mi,
        surrogate_mutual_information_mean_bits=float(surrogate_mi.mean()),
        surrogate_mutual_information_sd_bits=float(surrogate_mi.std(ddof=1)) if len(surrogate_mi) > 1 else 0.0,
        empirical_p_value=p_value,
        n_surrogates=int(len(surrogate_mi)),
        scale_invariance_relative_error=scale_error,
        scale_invariance_tested=bool(len(errors) > 0),
        icc_absolute_agreement=icc,
        icc_available=icc is not None,
        interpretation=interpretation,
    )


# ---------------------------------------------------------------------------
# Q2 — MESURABILITÉ DE LA FRONTIÈRE MAGNÉTIQUE
# ---------------------------------------------------------------------------

def audit_q2_magnetic_boundary(
    radial_distances_m: Any,
    signal_field_t: Any,
    noise_field_t: Any,
    *,
    threshold_t: float,
    snr_min: float = 3.0,
    radial_position_uncertainty_m: Optional[Any] = None,
) -> Q2Result:
    """Estime la plus grande distance détectable selon seuil et rapport signal/bruit.

    signal_field_t : matrice (répétitions, rayons), en teslas.
    noise_field_t : vecteur (rayons,) ou matrice (répétitions, rayons), en teslas.
    Les valeurs sont des amplitudes signées ou non ; le calcul utilise leur
    amplitude absolue moyenne pour le signal et RMS pour le bruit.

    La localisation est la plus grande position radiale satisfaisant les deux
    critères. L'incertitude combine la dispersion entre répétitions et, si
    fourni, l'incertitude instrumentale radiale au rayon retenu.
    """
    radii = _as_float_array(radial_distances_m, "radial_distances_m", 1)
    signal = _as_float_array(signal_field_t, "signal_field_t", 2)
    noise = _as_float_array(noise_field_t, "noise_field_t")
    if radii.size < 2 or np.any(radii < 0) or np.any(np.diff(radii) <= 0):
        raise AuditInputError("Les rayons doivent être strictement croissants, non négatifs, et au moins deux.")
    if signal.shape[1] != radii.size or signal.shape[0] < 1:
        raise AuditInputError("signal_field_t doit avoir la forme (répétitions, nombre de rayons).")
    if noise.ndim == 1:
        if noise.size != radii.size:
            raise AuditInputError("Le bruit vectoriel doit avoir une valeur par rayon.")
        noise = np.broadcast_to(noise[None, :], signal.shape)
    elif noise.ndim == 2:
        if noise.shape != signal.shape:
            raise AuditInputError("La matrice de bruit doit avoir la même forme que le signal.")
    else:
        raise AuditInputError("noise_field_t doit être un vecteur ou une matrice.")
    if np.any(threshold_t < 0) or not math.isfinite(float(threshold_t)):
        raise AuditInputError("threshold_t doit être positif ou nul et fini.")
    if snr_min <= 0 or not math.isfinite(float(snr_min)):
        raise AuditInputError("snr_min doit être positif et fini.")

    noise_rms = np.sqrt(np.mean(noise ** 2, axis=0))
    signal_mean = np.mean(np.abs(signal), axis=0)
    detectable = (signal_mean >= float(threshold_t)) & (signal_mean >= float(snr_min) * noise_rms)
    detectable_indices = np.flatnonzero(detectable)

    per_repeat_boundaries = []
    for i in range(signal.shape[0]):
        local_detectable = (np.abs(signal[i]) >= float(threshold_t)) & (
            np.abs(signal[i]) >= float(snr_min) * np.sqrt(np.mean(noise ** 2, axis=0))
        )
        idx = np.flatnonzero(local_detectable)
        per_repeat_boundaries.append(float(radii[idx[-1]]) if idx.size else float("nan"))
    finite_boundaries = np.asarray(per_repeat_boundaries, dtype=float)
    finite_boundaries = finite_boundaries[np.isfinite(finite_boundaries)]

    if detectable_indices.size == 0:
        boundary = None
        sd = None
        uncertainty = None
        verdict = NON_CONCLUANT
        interpretation = (
            "Aucun rayon ne satisfait simultanément le seuil absolu et le critère SNR. "
            "La frontière n'est pas détectée dans ces données ; cela ne démontre pas "
            "l'absence du champ ou d'une frontière physique."
        )
    else:
        boundary_index = int(detectable_indices[-1])
        boundary = float(radii[boundary_index])
        sd = float(np.std(finite_boundaries, ddof=1)) if finite_boundaries.size >= 2 else None
        instrument_uncertainty = 0.0
        if radial_position_uncertainty_m is not None:
            position_uncertainty = _as_float_array(
                radial_position_uncertainty_m, "radial_position_uncertainty_m", 1
            )
            if position_uncertainty.size != radii.size or np.any(position_uncertainty < 0):
                raise AuditInputError("L'incertitude radiale doit être non négative et définie à chaque rayon.")
            instrument_uncertainty = float(position_uncertainty[boundary_index])
        uncertainty = (
            float(math.sqrt((sd or 0.0) ** 2 + instrument_uncertainty ** 2))
            if sd is not None or radial_position_uncertainty_m is not None else None
        )
        if signal.shape[0] >= 2 and finite_boundaries.size >= 2:
            verdict = COMPATIBLE
            interpretation = (
                "Une zone détectable est présente selon les seuils spécifiés et une "
                "dispersion inter-répétitions est estimable. La reproductibilité doit "
                "encore être évaluée sur acquisitions indépendantes et calibrées."
            )
        else:
            verdict = NON_CONCLUANT
            interpretation = (
                "Un rayon détectable est identifié, mais les répétitions indépendantes "
                "sont insuffisantes pour caractériser la reproductibilité."
            )
    return Q2Result(
        verdict=verdict,
        n_radii=int(radii.size),
        n_repeats=int(signal.shape[0]),
        boundary_radius_m=boundary,
        boundary_sd_m=sd,
        boundary_uncertainty_m=uncertainty,
        detectable_radius_count=int(detectable_indices.size),
        snr_min=float(snr_min),
        threshold_t=float(threshold_t),
        interpretation=interpretation,
    )


# ---------------------------------------------------------------------------
# Q3 — CORRÉLATS PHÉNOMÉNOLOGIQUES
# ---------------------------------------------------------------------------

def _design_matrix(predictors: Optional[np.ndarray], n: int) -> np.ndarray:
    if predictors is None:
        return np.ones((n, 1), dtype=float)
    x = _as_float_array(predictors, "baseline_predictors")
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] != n:
        raise AuditInputError("baseline_predictors doit avoir une ligne par observation.")
    return np.column_stack((np.ones(n), x))


def _aic_gaussian(y: np.ndarray, design: np.ndarray) -> Optional[float]:
    try:
        beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    residuals = y - design @ beta
    rss = float(np.sum(residuals ** 2))
    if rank < design.shape[1] or rss <= 0 or not math.isfinite(rss):
        return None
    n = y.size
    # k inclut les coefficients de régression et le paramètre de variance.
    k = int(rank + 1)
    return float(n * math.log(rss / n) + 2 * k)


def _permutation_correlation_p(x: np.ndarray, y: np.ndarray, n_permutations: int, seed: int) -> tuple:
    observed = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(observed):
        return None, 0
    n = x.size
    if n <= 8:
        permuted = (float(np.corrcoef(x, np.asarray(p))[0, 1]) for p in permutations(y.tolist()))
        values = np.fromiter(permuted, dtype=float)
        values = values[np.isfinite(values)]
        p = float(np.count_nonzero(np.abs(values) >= abs(observed) - 1e-15) / max(values.size, 1))
        return p, int(values.size)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_permutations):
        yp = rng.permutation(y)
        r = float(np.corrcoef(x, yp)[0, 1])
        if math.isfinite(r) and abs(r) >= abs(observed) - 1e-15:
            count += 1
    return float((count + 1) / (n_permutations + 1)), int(n_permutations)


def audit_q3_phenomenological_correlates(
    operational_volumes: Any,
    subjective_reports: Any,
    *,
    baseline_predictors: Optional[Any] = None,
    n_permutations: int = 9999,
    seed: int = 20261220,
    alpha: float = 0.05,
) -> Q3Result:
    """Teste une association non ajustée et compare deux modèles par AIC.

    Modèle de base : rapport subjectif ~ intercept + covariables de référence.
    Modèle étendu : modèle de base + volume opérationnel.

    Le test de permutation porte sur la corrélation de Pearson brute ; il ne
    constitue pas un test ajusté des covariables. La comparaison AIC est
    conditionnelle aux modèles linéaires gaussiens spécifiés ici.
    """
    x = _as_float_array(operational_volumes, "operational_volumes", 1)
    y = _as_float_array(subjective_reports, "subjective_reports", 1)
    if x.size != y.size or x.size < 4:
        raise AuditInputError("Au moins quatre observations appariées sont requises.")
    if np.std(x) == 0 or np.std(y) == 0:
        raise AuditInputError("Les deux variables doivent présenter une variance non nulle.")
    if n_permutations < 99:
        raise AuditInputError("n_permutations doit être >= 99 pour l'approximation Monte-Carlo.")
    if not (0 < alpha < 1):
        raise AuditInputError("alpha doit être compris entre 0 et 1.")

    r = float(np.corrcoef(x, y)[0, 1])
    p_value, n_perm = _permutation_correlation_p(x, y, int(n_permutations), int(seed))
    baseline = _design_matrix(
        None if baseline_predictors is None else _as_float_array(baseline_predictors, "baseline_predictors"),
        x.size,
    )
    extended = np.column_stack((baseline, x))
    aic_base = _aic_gaussian(y, baseline)
    aic_extended = _aic_gaussian(y, extended)
    delta = (
        float(aic_extended - aic_base)
        if aic_base is not None and aic_extended is not None else None
    )

    if p_value is not None and p_value < alpha and delta is not None and delta < 0:
        verdict = COMPATIBLE
        interpretation = (
            "Une association brute est détectée par permutation et le modèle étendu "
            "présente un AIC inférieur au modèle de référence. Résultat compatible "
            "avec un apport associatif du volume, sans démontrer causalité ni corrélat "
            "spécifique de la conscience."
        )
    elif p_value is not None and p_value >= alpha and (delta is None or delta >= 0):
        verdict = NON_CONCLUANT
        interpretation = (
            "Les analyses ne montrent pas d'amélioration associative selon les critères "
            "choisis. La non-significativité n'est pas une réfutation sans analyse de "
            "puissance, fiabilité des rapports et adéquation du modèle de référence."
        )
    else:
        verdict = NON_CONCLUANT
        interpretation = (
            "Les critères statistiques donnent des indications discordantes ou "
            "incomplètes. Le résultat est non concluant et requiert un protocole "
            "préenregistré, des covariables justifiées et une réplication indépendante."
        )
    return Q3Result(
        verdict=verdict,
        n_observations=int(x.size),
        pearson_r=r,
        permutation_p_value=p_value,
        permutation_count=int(n_perm),
        baseline_aic=aic_base,
        extended_aic=aic_extended,
        delta_aic_extended_minus_baseline=delta,
        interpretation=interpretation,
    )


# ---------------------------------------------------------------------------
# SIX TESTS SYNTHÉTIQUES — VALIDATION LOGICIELLE, NON EMPIRIQUE
# ---------------------------------------------------------------------------

class TestFalsifiabilityAudit(unittest.TestCase):
    def test_01_operational_volume_invariant_to_global_weight_scale(self):
        w = np.array([1.0, 2.0, 4.0])
        dv = np.array([2.0, 3.0, 5.0])
        reference = operational_volume(w, dv)
        for factor in (0.1, 0.5, 2.0, 10.0):
            self.assertAlmostEqual(operational_volume(w * factor, dv), reference, places=12)

    def test_02_q1_uses_surrogates_and_returns_empirical_p(self):
        rng = np.random.default_rng(12)
        labels = np.array([0] * 20 + [1] * 20)
        amplitudes = rng.uniform(0.1, 1.0, (40, 4))
        amplitudes[20:, :] *= 2.0
        nulls = rng.uniform(0.1, 1.0, (49, 40, 4))
        result = audit_q1_biological_relevance(
            amplitudes, labels, np.ones(4), nulls
        )
        self.assertEqual(result.n_surrogates, 49)
        self.assertGreaterEqual(result.empirical_p_value, 1 / 50)
        self.assertLessEqual(result.empirical_p_value, 1.0)
        self.assertIsNotNone(result.surrogate_mutual_information_mean_bits)

    def test_03_q1_does_not_invent_icc_without_replicates(self):
        rng = np.random.default_rng(13)
        labels = np.array([0, 1] * 10)
        amplitudes = rng.uniform(0.2, 1.0, (20, 3))
        nulls = rng.uniform(0.2, 1.0, (9, 20, 3))
        result = audit_q1_biological_relevance(amplitudes, labels, np.ones(3), nulls)
        self.assertIsNone(result.icc_absolute_agreement)
        self.assertFalse(result.icc_available)

    def test_04_q2_rejects_signal_below_noise_criterion(self):
        radii = np.array([0.1, 0.2, 0.3, 0.4])
        signal = np.full((3, 4), 1e-12)
        noise = np.full((3, 4), 1e-12)
        result = audit_q2_magnetic_boundary(
            radii, signal, noise, threshold_t=0.5e-12, snr_min=3.0
        )
        self.assertEqual(result.detectable_radius_count, 0)
        self.assertIsNone(result.boundary_radius_m)
        self.assertEqual(result.verdict, NON_CONCLUANT)

    def test_05_q2_estimates_repeatable_detectable_boundary(self):
        radii = np.array([0.1, 0.2, 0.3, 0.4])
        signal = np.array([
            [9e-12, 8e-12, 6e-12, 1e-12],
            [9e-12, 8e-12, 5e-12, 1e-12],
            [8e-12, 7e-12, 6e-12, 1e-12],
        ])
        noise = np.full((3, 4), 1e-12)
        result = audit_q2_magnetic_boundary(
            radii, signal, noise, threshold_t=2e-12, snr_min=3.0,
            radial_position_uncertainty_m=np.full(4, 0.005),
        )
        self.assertAlmostEqual(result.boundary_radius_m, 0.3)
        self.assertIsNotNone(result.boundary_uncertainty_m)
        self.assertEqual(result.verdict, COMPATIBLE)

    def test_06_q3_detects_synthetic_association_and_reports_models(self):
        rng = np.random.default_rng(14)
        x = np.linspace(0.1, 2.0, 30)
        y = 0.7 * x + rng.normal(0, 0.08, 30)
        result = audit_q3_phenomenological_correlates(
            x, y, n_permutations=499, seed=14
        )
        self.assertGreater(result.pearson_r, 0.8)
        self.assertIsNotNone(result.permutation_p_value)
        self.assertIsNotNone(result.baseline_aic)
        self.assertIsNotNone(result.extended_aic)


def run_tests() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestFalsifiabilityAudit)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return bool(result.wasSuccessful())


if __name__ == "__main__":
    success = run_tests()
    raise SystemExit(0 if success else 1)
