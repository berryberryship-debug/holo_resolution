#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — CRITERES DE FALSIFICATION EMPIRIQUE

Auteur : Xioranne Lessard — Axiomes Base Labs
Module : biofield_falsification_criteria.py

Statut
------
Module autonome de formalisation des critères de décision Q1, Q2 et Q3.

Objectifs
---------
Q1 : pertinence biologique et invariance du volume opérationnel.
Q2 : détectabilité, continuité et reproductibilité d'une frontière.
Q3 : association conditionnelle et apport indépendant du volume opérationnel.
Q4 : synthèse des résultats en un verdict global.

Verdicts possibles
------------------
compatible
incompatible
non_concluant

Distinction complémentaire
--------------------------
Chaque résultat précise si la conclusion est limitée par :
- des données insuffisantes ;
- un résultat défavorable ;
- une incertitude statistique ;
- une hypothèse méthodologique non satisfaite.

Précautions
-----------
Les tests intégrés utilisent des données synthétiques.
Ils vérifient le fonctionnement logiciel et ne constituent
pas une validation biologique ou phénoménologique.

La permutation de résidus de Freedman-Lane est une procédure
approximative dont la validité dépend du plan expérimental,
des hypothèses d'erreur et de la structure des observations.

Dépendance
----------
NumPy uniquement.
"""

from __future__ import annotations

import math
import unittest

from dataclasses import dataclass, field
from typing import Optional, Sequence, Dict, Any

import numpy as np


# ===========================================================================
# 1. CONSTANTES ET VERDICTS
# ===========================================================================

COMPATIBLE = "compatible"
INCOMPATIBLE = "incompatible"
NON_CONCLUANT = "non_concluant"

STATUTS_VALIDES = {
    COMPATIBLE,
    INCOMPATIBLE,
    NON_CONCLUANT,
}


# ===========================================================================
# 2. VALIDATION DES SEUILS
# ===========================================================================

class ThresholdValidationError(ValueError):
    """Seuil incohérent ou hors domaine admissible."""


@dataclass(frozen=True)
class Thresholds:
    """Paramètres préétablis des audits BIOFIELD."""

    # Paramètre commun
    alpha: float = 0.05

    # Q1 — Pertinence biologique
    min_surrogates: int = 1000
    min_trials: int = 2
    max_scale_invariance_error: float = 1e-8
    min_icc: float = 0.60

    # Q2 — Frontière magnétique
    min_detectable_proportion: float = 0.80
    max_relative_boundary_sd: float = 0.20

    # Q3 — Corrélats phénoménologiques
    min_observations: int = 30
    sesoi_partial_r: float = 0.20
    equivalence_margin_r: float = 0.10
    delta_aicc_support: float = -2.0
    min_permutations: int = 1000


def validate_thresholds(thresholds: Thresholds) -> Thresholds:
    """
    Vérifie la cohérence interne et les domaines admissibles.

    Lève ThresholdValidationError dès la première incohérence.
    Retourne l'objet inchangé lorsqu'il est valide.

    Règles :
    - alpha appartient à ]0, 1[ ;
    - les effectifs sont des entiers admissibles ;
    - les proportions appartiennent à [0, 1] ;
    - SESOI >= marge d'équivalence >= 0 ;
    - les erreurs sont non négatives ;
    - delta_aicc_support <= 0 ;
    - les valeurs numériques sont finies.
    """

    if not isinstance(thresholds, Thresholds):
        raise ThresholdValidationError(
            "thresholds doit être une instance de Thresholds."
        )

    t = thresholds

    def check(condition: bool, message: str) -> None:
        if not condition:
            raise ThresholdValidationError(message)

    def finite(name: str, value: float) -> None:
        check(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value),
            f"{name} doit être un nombre réel fini."
        )

    def integer(name: str, value: int, minimum: int) -> None:
        check(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= minimum,
            f"{name} doit être un entier >= {minimum}."
        )

    # Commun
    finite("alpha", t.alpha)
    check(
        0.0 < t.alpha < 1.0,
        "alpha doit être strictement compris entre 0 et 1."
    )

    # Q1
    integer("min_surrogates", t.min_surrogates, 1)
    integer("min_trials", t.min_trials, 2)

    finite(
        "max_scale_invariance_error",
        t.max_scale_invariance_error
    )
    check(
        t.max_scale_invariance_error >= 0.0,
        "max_scale_invariance_error doit être >= 0."
    )

    finite("min_icc", t.min_icc)
    check(
        0.0 <= t.min_icc <= 1.0,
        "min_icc doit appartenir à [0, 1]."
    )

    # Q2
    finite(
        "min_detectable_proportion",
        t.min_detectable_proportion
    )
    check(
        0.0 <= t.min_detectable_proportion <= 1.0,
        "min_detectable_proportion doit appartenir à [0, 1]."
    )

    finite(
        "max_relative_boundary_sd",
        t.max_relative_boundary_sd
    )
    check(
        t.max_relative_boundary_sd >= 0.0,
        "max_relative_boundary_sd doit être >= 0."
    )

    # Q3
    integer("min_observations", t.min_observations, 3)

    finite("sesoi_partial_r", t.sesoi_partial_r)
    finite("equivalence_margin_r", t.equivalence_margin_r)

    check(
        t.equivalence_margin_r >= 0.0,
        "equivalence_margin_r doit être >= 0."
    )
    check(
        t.sesoi_partial_r >= t.equivalence_margin_r,
        "sesoi_partial_r doit être >= equivalence_margin_r."
    )
    check(
        t.sesoi_partial_r <= 1.0,
        "sesoi_partial_r doit être <= 1."
    )
    check(
        t.equivalence_margin_r <= 1.0,
        "equivalence_margin_r doit être <= 1."
    )

    finite("delta_aicc_support", t.delta_aicc_support)
    check(
        t.delta_aicc_support <= 0.0,
        "delta_aicc_support doit être <= 0."
    )

    integer("min_permutations", t.min_permutations, 100)

    return t


# ===========================================================================
# 3. STRUCTURE COMMUNE DES RÉSULTATS
# ===========================================================================

@dataclass
class AuditResult:
    """Résultat normalisé d'une composante d'audit."""

    question: str
    verdict: str
    reason: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verdict not in STATUTS_VALIDES:
            raise ValueError(
                f"Verdict invalide : {self.verdict}"
            )


# ===========================================================================
# 4. Q1 — PERTINENCE BIOLOGIQUE
# ===========================================================================

def audit_q1_criteria(
    effect_size: float,
    p_value: float,
    n_surrogates: int,
    scale_invariance_error: float,
    icc: Optional[float],
    thresholds: Thresholds,
    confidence_interval_upper: Optional[float] = None,
    surrogate_structure_validated: bool = False,
) -> AuditResult:
    """
    Évalue les critères de pertinence biologique Q1.

    Paramètres
    ----------
    effect_size :
        Taille d'effet observée, exprimée dans une unité définie
        par le protocole.

    p_value :
        Valeur p empirique ou statistique obtenue par la procédure
        de substitution préétablie.

    n_surrogates :
        Nombre de substituts effectivement calculés.

    scale_invariance_error :
        Erreur maximale d'invariance à une multiplication globale
        des poids informationnels.

    icc :
        Coefficient de corrélation intraclasse facultatif.

    confidence_interval_upper :
        Borne supérieure d'un intervalle de confiance valide
        pour l'effet observé. Elle sert uniquement à une règle
        de réfutation lorsque son interprétation est adaptée
        à la taille d'effet utilisée.

    surrogate_structure_validated :
        Indique si la construction des substituts a été validée
        pour le plan expérimental concerné.

    Limites
    -------
    La fonction ne vérifie pas elle-même l'autocorrélation,
    la dépendance spatiale ou les effets individuels.
    La validation de la structure des substituts doit être
    documentée séparément.
    """

    validate_thresholds(thresholds)

    values = [
        effect_size,
        p_value,
        scale_invariance_error,
    ]

    if confidence_interval_upper is not None:
        values.append(confidence_interval_upper)

    for value in values:
        if not math.isfinite(float(value)):
            raise ValueError("Q1 : valeur numérique non finie.")

    if effect_size < 0.0:
        raise ValueError("Q1 : effect_size doit être >= 0.")

    if not 0.0 <= p_value <= 1.0:
        raise ValueError("Q1 : p_value doit appartenir à [0, 1].")

    if n_surrogates < 0:
        raise ValueError("Q1 : n_surrogates doit être >= 0.")

    if scale_invariance_error < 0.0:
        raise ValueError(
            "Q1 : scale_invariance_error doit être >= 0."
        )

    if icc is not None:
        if not math.isfinite(float(icc)):
            raise ValueError("Q1 : ICC non fini.")
        if not -1.0 <= icc <= 1.0:
            raise ValueError("Q1 : ICC hors domaine admissible.")

    enough_surrogates = (
        n_surrogates >= thresholds.min_surrogates
    )

    invariance_ok = (
        scale_invariance_error
        <= thresholds.max_scale_invariance_error
    )

    icc_available = icc is not None
    icc_ok = (
        icc_available
        and icc >= thresholds.min_icc
    )

    sufficient = (
        enough_surrogates
        and invariance_ok
        and icc_available
        and surrogate_structure_validated
    )

    if not sufficient:
        return AuditResult(
            question="Q1",
            verdict=NON_CONCLUANT,
            reason=(
                "Données ou contrôles méthodologiques insuffisants "
                "pour établir la pertinence biologique."
            ),
            metrics={
                "effect_size": effect_size,
                "p_value": p_value,
                "n_surrogates": n_surrogates,
                "enough_surrogates": enough_surrogates,
                "scale_invariance_error": scale_invariance_error,
                "invariance_ok": invariance_ok,
                "icc": icc,
                "icc_ok": icc_ok,
                "surrogate_structure_validated":
                    surrogate_structure_validated,
            },
        )

    # Compatibilité : effet minimal atteint et résultat significatif.
    compatible = (
        effect_size > 0.0
        and p_value < thresholds.alpha
        and icc_ok
    )

    if compatible:
        return AuditResult(
            question="Q1",
            verdict=COMPATIBLE,
            reason=(
                "Les critères préétablis de pertinence et de "
                "reproductibilité sont satisfaits."
            ),
            metrics={
                "effect_size": effect_size,
                "p_value": p_value,
                "icc": icc,
                "scale_invariance_error": scale_invariance_error,
            },
        )

    # Réfutation uniquement si la borne supérieure de l'IC
    # est inférieure à une SESOI définie dans le protocole.
    # Q1 n'a pas de SESOI dédiée dans Thresholds : aucun seuil
    # de réfutation d'effet n'est donc inventé ici.
    return AuditResult(
        question="Q1",
        verdict=NON_CONCLUANT,
        reason=(
            "Les critères de compatibilité ne sont pas tous satisfaits. "
            "Une non-significativité ou une faible reproductibilité "
            "ne suffit pas à établir une incompatibilité."
        ),
        metrics={
            "effect_size": effect_size,
            "p_value": p_value,
            "icc": icc,
            "confidence_interval_upper": confidence_interval_upper,
        },
    )


# ===========================================================================
# 5. Q2 — FRONTIÈRE MAGNÉTIQUE
# ===========================================================================

def audit_q2_criteria(
    boundary_radii: Sequence[Optional[float]],
    thresholds: Thresholds,
    radial_continuity_validated: bool,
    instrument_domain_validated: bool = False,
    minimum_relevant_radius: Optional[float] = None,
    upper_confidence_bound: Optional[float] = None,
) -> AuditResult:
    """
    Évalue la détectabilité et la reproductibilité d'une frontière.

    boundary_radii :
        Rayon détecté à chaque répétition.
        Utiliser None pour une répétition sans détection.

    radial_continuity_validated :
        Indique si un critère de continuité radiale a été vérifié.

    instrument_domain_validated :
        Indique si le domaine instrumental de mesure est documenté.

    minimum_relevant_radius :
        Rayon minimal d'intérêt défini avant l'analyse.

    upper_confidence_bound :
        Borne supérieure d'un intervalle de confiance adapté
        à l'estimation du rayon maximal détectable.

    Important
    ---------
    L'absence de détection dans le domaine instrumenté ne prouve
    pas l'absence physique d'une frontière hors de ce domaine.
    L'écart-type entre répétitions n'est pas un intervalle de confiance.
    """

    validate_thresholds(thresholds)

    if len(boundary_radii) == 0:
        return AuditResult(
            question="Q2",
            verdict=NON_CONCLUANT,
            reason="Aucune répétition fournie.",
        )

    radii = []

    for value in boundary_radii:
        if value is None:
            continue

        value = float(value)

        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                "Q2 : les rayons doivent être finis et >= 0."
            )

        radii.append(value)

    total = len(boundary_radii)
    detected = len(radii)
    proportion = detected / total

    enough_detection = (
        proportion >= thresholds.min_detectable_proportion
    )

    if detected >= 2:
        mean_radius = float(np.mean(radii))
        sd_radius = float(np.std(radii, ddof=1))

        relative_sd = (
            sd_radius / mean_radius
            if mean_radius > 0.0
            else math.inf
        )
    elif detected == 1:
        mean_radius = float(radii[0])
        sd_radius = None
        relative_sd = None
    else:
        mean_radius = None
        sd_radius = None
        relative_sd = None

    dispersion_ok = (
        relative_sd is not None
        and relative_sd <= thresholds.max_relative_boundary_sd
    )

    sufficient_repeats = detected >= 2

    if (
        enough_detection
        and sufficient_repeats
        and dispersion_ok
        and radial_continuity_validated
        and instrument_domain_validated
    ):
        return AuditResult(
            question="Q2",
            verdict=COMPATIBLE,
            reason=(
                "La frontière satisfait les critères préétablis "
                "de détection, continuité et reproductibilité "
                "dans le domaine instrumental étudié."
            ),
            metrics={
                "total_repetitions": total,
                "detected_repetitions": detected,
                "detectable_proportion": proportion,
                "mean_radius": mean_radius,
                "sd_radius": sd_radius,
                "relative_sd": relative_sd,
                "radial_continuity_validated":
                    radial_continuity_validated,
                "instrument_domain_validated":
                    instrument_domain_validated,
            },
        )

    # Une non-détection ne permet une conclusion défavorable
    # que si le domaine instrumental et le seuil d'intérêt
    # ont été définis préalablement.
    if minimum_relevant_radius is not None:
        if not math.isfinite(float(minimum_relevant_radius)):
            raise ValueError(
                "Q2 : minimum_relevant_radius non fini."
            )

        if minimum_relevant_radius < 0.0:
            raise ValueError(
                "Q2 : minimum_relevant_radius doit être >= 0."
            )

    if upper_confidence_bound is not None:
        if not math.isfinite(float(upper_confidence_bound)):
            raise ValueError(
                "Q2 : upper_confidence_bound non fini."
            )

        if upper_confidence_bound < 0.0:
            raise ValueError(
                "Q2 : upper_confidence_bound doit être >= 0."
            )

    if (
        instrument_domain_validated
        and minimum_relevant_radius is not None
        and upper_confidence_bound is not None
        and upper_confidence_bound < minimum_relevant_radius
    ):
        return AuditResult(
            question="Q2",
            verdict=INCOMPATIBLE,
            reason=(
                "La borne supérieure de l'estimation est inférieure "
                "au rayon minimal d'intérêt préétabli dans le domaine "
                "instrumental validé. Cette conclusion concerne "
                "uniquement ce domaine de mesure."
            ),
            metrics={
                "upper_confidence_bound": upper_confidence_bound,
                "minimum_relevant_radius": minimum_relevant_radius,
                "instrument_domain_validated": True,
            },
        )

    return AuditResult(
        question="Q2",
        verdict=NON_CONCLUANT,
        reason=(
            "Les critères de détection, de continuité ou de "
            "reproductibilité ne sont pas tous satisfaits, "
            "ou les données ne permettent pas une réfutation."
        ),
        metrics={
            "total_repetitions": total,
            "detected_repetitions": detected,
            "detectable_proportion": proportion,
            "mean_radius": mean_radius,
            "sd_radius": sd_radius,
            "relative_sd": relative_sd,
            "enough_detection": enough_detection,
            "dispersion_ok": dispersion_ok,
            "radial_continuity_validated":
                radial_continuity_validated,
            "instrument_domain_validated":
                instrument_domain_validated,
        },
    )


# ===========================================================================
# 6. OUTILS STATISTIQUES Q3
# ===========================================================================

def _as_2d(values: np.ndarray) -> np.ndarray:
    """Convertit un vecteur ou une matrice en matrice 2D."""

    array = np.asarray(values, dtype=float)

    if array.ndim == 1:
        array = array.reshape(-1, 1)

    if array.ndim != 2:
        raise ValueError("Les données doivent être vectorielles ou 2D.")

    if not np.all(np.isfinite(array)):
        raise ValueError("Les données contiennent NaN ou infini.")

    return array


def _design_matrix(covariates: np.ndarray) -> np.ndarray:
    """Construit une matrice de régression avec intercept."""

    x = _as_2d(covariates)

    intercept = np.ones((x.shape[0], 1))

    return np.column_stack((intercept, x))


def _ols(
    y: np.ndarray,
    design: np.ndarray,
) -> Dict[str, Any]:
    """Régression OLS et statistiques associées."""

    y = np.asarray(y, dtype=float).reshape(-1)
    x = np.asarray(design, dtype=float)

    if x.ndim != 2:
        raise ValueError("La matrice de design doit être 2D.")

    if len(y) != x.shape[0]:
        raise ValueError("Dimensions incompatibles entre X et Y.")

    if not np.all(np.isfinite(y)):
        raise ValueError("Y contient NaN ou infini.")

    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)

    fitted = x @ beta
    residuals = y - fitted

    n = len(y)
    p = x.shape[1]
    df = n - rank

    if df <= 0:
        raise ValueError(
            "Degrés de liberté insuffisants pour la régression."
        )

    rss = float(np.sum(residuals ** 2))

    sigma2 = rss / df

    xtx_inverse = np.linalg.pinv(x.T @ x)

    covariance = sigma2 * xtx_inverse

    standard_errors = np.sqrt(
        np.maximum(np.diag(covariance), 0.0)
    )

    return {
        "beta": beta,
        "fitted": fitted,
        "residuals": residuals,
        "rss": rss,
        "sigma2": sigma2,
        "df": df,
        "rank": rank,
        "standard_errors": standard_errors,
    }


def _coefficient_t(
    model: Dict[str, Any],
    coefficient_index: int,
) -> float:
    """Calcule une statistique t pour un coefficient OLS."""

    beta = model["beta"]
    se = model["standard_errors"]

    if se[coefficient_index] <= 0.0:
        return 0.0

    return float(
        beta[coefficient_index] / se[coefficient_index]
    )


def _aicc(rss: float, n: int, k: int) -> Optional[float]:
    """
    Calcule l'AICc gaussien.

    k inclut les paramètres de régression et le paramètre
    de variance résiduelle.

    Retourne None lorsque n <= k + 1.
    """

    if n <= k + 1:
        return None

    if rss <= 0.0:
        return None

    aic = (
        n * math.log(rss / n)
        + 2.0 * k
    )

    correction = (
        2.0 * k * (k + 1)
        / (n - k - 1)
    )

    return float(aic + correction)


def _restricted_permutation(
    residuals: np.ndarray,
    blocks: Optional[Sequence[Any]],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Permute les résidus globalement ou à l'intérieur de blocs.

    Les permutations par blocs préservent l'appartenance aux blocs.
    Elles ne garantissent pas, à elles seules, l'échangeabilité.
    """

    result = np.asarray(residuals, dtype=float).copy()

    if blocks is None:
        return rng.permutation(result)

    labels = np.asarray(blocks)

    if len(labels) != len(result):
        raise ValueError(
            "Le nombre de blocs doit correspondre au nombre "
            "d'observations."
        )

    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)

        if len(indices) > 1:
            result[indices] = rng.permutation(
                result[indices]
            )

    return result


# ===========================================================================
# 7. Q3 — ASSOCIATION CONDITIONNELLE
# ===========================================================================

def conditional_permutation_test(
    y: Sequence[float],
    vop: Sequence[float],
    covariates: Sequence[Sequence[float]],
    thresholds: Thresholds,
    permutation_blocks: Optional[Sequence[Any]] = None,
    random_seed: int = 20261220,
) -> Dict[str, Any]:
    """
    Teste l'apport conditionnel du volume opérationnel.

    Modèle réduit :
        Y = X beta + epsilon

    Modèle complet :
        Y = X beta + gamma Vop + epsilon

    Procédure :
        1. Ajustement du modèle réduit.
        2. Extraction des résidus.
        3. Permutation des résidus selon le plan retenu.
        4. Reconstruction Y* = Yhat_reduit + epsilon_permuté.
        5. Réajustement du modèle complet.
        6. Calcul de la statistique t de gamma.

    Il s'agit d'une procédure de Freedman-Lane.

    La p-valeur empirique utilise la correction +1 :

        p = (1 + nombre de statistiques aussi extrêmes)
            / (1 + nombre de permutations)

    Limites
    -------
    Cette procédure n'est pas universellement exacte.
    La validité dépend notamment de l'échangeabilité des erreurs,
    du plan expérimental, de l'hétéroscédasticité et de la
    structure des mesures répétées.

    Les permutations par blocs ne corrigent pas automatiquement
    l'hétéroscédasticité ou toutes les dépendances temporelles.
    """

    validate_thresholds(thresholds)

    y_array = np.asarray(y, dtype=float).reshape(-1)
    v_array = np.asarray(vop, dtype=float).reshape(-1)
    x_cov = _as_2d(np.asarray(covariates, dtype=float))

    n = len(y_array)

    if len(v_array) != n or x_cov.shape[0] != n:
        raise ValueError(
            "Y, Vop et covariables doivent avoir le même effectif."
        )

    if n < thresholds.min_observations:
        raise ValueError(
            "Effectif inférieur à min_observations."
        )

    if not np.all(np.isfinite(y_array)):
        raise ValueError("Y contient NaN ou infini.")

    if not np.all(np.isfinite(v_array)):
        raise ValueError("Vop contient NaN ou infini.")

    if np.std(v_array) == 0.0:
        raise ValueError("Vop est constant.")

    if permutation_blocks is not None:
        if len(permutation_blocks) != n:
            raise ValueError(
                "Longueur de permutation_blocks incorrecte."
            )

    x_reduced = _design_matrix(x_cov)

    x_full = np.column_stack((x_reduced, v_array))

    reduced = _ols(y_array, x_reduced)
    full = _ols(y_array, x_full)

    if full["rank"] <= reduced["rank"]:
        raise ValueError(
            "Vop n'ajoute aucun degré de liberté au modèle."
        )

    observed_t = _coefficient_t(
        full,
        x_full.shape[1] - 1
    )

    rng = np.random.default_rng(random_seed)

    extreme = 0
    n_permutations = thresholds.min_permutations

    for _ in range(n_permutations):

        permuted_residuals = _restricted_permutation(
            reduced["residuals"],
            permutation_blocks,
            rng,
        )

        y_star = (
            reduced["fitted"]
            + permuted_residuals
        )

        permuted_model = _ols(y_star, x_full)

        permuted_t = _coefficient_t(
            permuted_model,
            x_full.shape[1] - 1,
        )

        if abs(permuted_t) >= abs(observed_t):
            extreme += 1

    p_value = (
        1.0 + extreme
    ) / (
        1.0 + n_permutations
    )

    # Corrélation partielle calculée par double residualisation.
    y_residuals = reduced["residuals"]

    v_reduced = _ols(v_array, x_reduced)
    v_residuals = v_reduced["residuals"]

    denominator = (
        np.linalg.norm(y_residuals)
        * np.linalg.norm(v_residuals)
    )

    if denominator == 0.0:
        partial_r = 0.0
    else:
        partial_r = float(
            np.dot(y_residuals, v_residuals)
            / denominator
        )

    aicc_reduced = _aicc(
        reduced["rss"],
        n,
        x_reduced.shape[1] + 1,
    )

    aicc_full = _aicc(
        full["rss"],
        n,
        x_full.shape[1] + 1,
    )

    if aicc_reduced is None or aicc_full is None:
        delta_aicc = None
    else:
        delta_aicc = aicc_full - aicc_reduced

    return {
        "n_observations": n,
        "observed_t": observed_t,
        "partial_r": partial_r,
        "p_conditional": p_value,
        "n_permutations": n_permutations,
        "permutation_blocks_used": (
            permutation_blocks is not None
        ),
        "aicc_reduced": aicc_reduced,
        "aicc_full": aicc_full,
        "delta_aicc": delta_aicc,
        "coefficient_vop": float(full["beta"][-1]),
        "residual_degrees_of_freedom": full["df"],
        "permutation_method": "Freedman-Lane",
        "permutation_warning": (
            "Validité conditionnelle aux hypothèses "
            "d'échangeabilité et au plan expérimental."
        ),
    }


# ===========================================================================
# 8. DÉCISION Q3
# ===========================================================================

def audit_q3_criteria(
    statistics: Dict[str, Any],
    thresholds: Thresholds,
    equivalence_ci: Optional[tuple[float, float]] = None,
    equivalence_test_passed: bool = False,
) -> AuditResult:
    """
    Évalue la contribution indépendante de Vop.

    Compatibilité :
        - p conditionnelle < alpha ;
        - taille d'effet absolue >= SESOI ;
        - ΔAICc <= delta_aicc_support.

    Incompatibilité :
        - test d'équivalence explicitement passé ;
        - intervalle fourni entièrement contenu dans la marge
          d'équivalence préétablie.

    Dans les autres cas : non_concluant.

    Attention :
        L'intervalle d'équivalence doit être un intervalle
        statistiquement valide pour la taille d'effet concernée.
        Le module ne le calcule pas automatiquement.
    """

    validate_thresholds(thresholds)

    required = {
        "n_observations",
        "partial_r",
        "p_conditional",
        "n_permutations",
        "delta_aicc",
    }

    missing = required.difference(statistics)

    if missing:
        raise ValueError(
            f"Statistiques Q3 manquantes : {sorted(missing)}"
        )

    n = int(statistics["n_observations"])
    r = float(statistics["partial_r"])
    p = float(statistics["p_conditional"])
    n_perm = int(statistics["n_permutations"])
    delta = statistics["delta_aicc"]

    if not all(math.isfinite(v) for v in (r, p)):
        raise ValueError("Q3 : statistiques non finies.")

    if not -1.0 <= r <= 1.0:
        raise ValueError("Q3 : partial_r hors domaine.")

    if not 0.0 <= p <= 1.0:
        raise ValueError("Q3 : p_conditional hors domaine.")

    if n < thresholds.min_observations:
        return AuditResult(
            question="Q3",
            verdict=NON_CONCLUANT,
            reason="Effectif inférieur au minimum préétabli.",
            metrics=statistics,
        )

    if n_perm < thresholds.min_permutations:
        return AuditResult(
            question="Q3",
            verdict=NON_CONCLUANT,
            reason="Nombre de permutations insuffisant.",
            metrics=statistics,
        )

    aicc_available = (
        delta is not None
        and math.isfinite(float(delta))
    )

    aicc_support = (
        aicc_available
        and float(delta) <= thresholds.delta_aicc_support
    )

    compatible = (
        p < thresholds.alpha
        and abs(r) >= thresholds.sesoi_partial_r
        and aicc_support
    )

    if compatible:
        return AuditResult(
            question="Q3",
            verdict=COMPATIBLE,
            reason=(
                "L'association conditionnelle atteint la taille "
                "d'effet minimale, le test conditionnel est "
                "significatif et le modèle étendu présente "
                "un soutien AICc préétabli."
            ),
            metrics=statistics,
        )

    # L'équivalence doit être explicitement démontrée.
    if equivalence_ci is not None:
        lower, upper = map(float, equivalence_ci)

        if not (
            math.isfinite(lower)
            and math.isfinite(upper)
            and lower <= upper
        ):
            raise ValueError(
                "Intervalle d'équivalence invalide."
            )

        margin = thresholds.equivalence_margin_r

        interval_inside_margin = (
            lower > -margin
            and upper < margin
        )

        if equivalence_test_passed and interval_inside_margin:
            return AuditResult(
                question="Q3",
                verdict=INCOMPATIBLE,
                reason=(
                    "Le test d'équivalence est passé et "
                    "l'intervalle fourni est entièrement contenu "
                    "dans la marge d'équivalence préétablie. "
                    "L'effet est inférieur à la marge d'intérêt "
                    "dans les conditions étudiées."
                ),
                metrics={
                    **statistics,
                    "equivalence_ci": (lower, upper),
                    "equivalence_margin": margin,
                },
            )

    return AuditResult(
        question="Q3",
        verdict=NON_CONCLUANT,
        reason=(
            "Les critères de compatibilité ne sont pas tous "
            "satisfaits et les conditions nécessaires à une "
            "conclusion d'équivalence ne sont pas réunies."
        ),
        metrics={
            **statistics,
            "aicc_support": aicc_support,
            "equivalence_test_passed": equivalence_test_passed,
            "equivalence_ci": equivalence_ci,
        },
    )


# ===========================================================================
# 9. DÉCISION GLOBALE
# ===========================================================================

def global_decision(
    q1: AuditResult,
    q2: AuditResult,
    q3: AuditResult,
) -> AuditResult:
    """
    Produit un verdict global unique.

    Règle :
    - au moins une composante incompatible :
      verdict global incompatible ;
    - toutes les composantes compatibles :
      verdict global compatible ;
    - toute autre combinaison :
      verdict global non_concluant.

    Une composante non concluante ne peut pas être assimilée
    à une preuve d'incompatibilité.
    """

    results = [q1, q2, q3]

    if any(
        result.verdict == INCOMPATIBLE
        for result in results
    ):
        verdict = INCOMPATIBLE
        reason = (
            "Au moins une composante satisfait une règle "
            "de réfutation préétablie."
        )

    elif all(
        result.verdict == COMPATIBLE
        for result in results
    ):
        verdict = COMPATIBLE
        reason = (
            "Les trois composantes satisfont leurs critères "
            "de compatibilité respectifs."
        )

    else:
        verdict = NON_CONCLUANT
        reason = (
            "Les données ou les résultats ne permettent pas "
            "une conclusion globale."
        )

    return AuditResult(
        question="GLOBAL",
        verdict=verdict,
        reason=reason,
        metrics={
            "Q1": q1.verdict,
            "Q2": q2.verdict,
            "Q3": q3.verdict,
        },
    )


# ===========================================================================
# 10. TESTS UNITAIRES SYNTHÉTIQUES
# ===========================================================================

class TestThresholdValidation(unittest.TestCase):

    def test_default_thresholds_valid(self):
        t = Thresholds()
        self.assertIs(validate_thresholds(t), t)

    def test_invalid_alpha(self):
        t = Thresholds(alpha=1.0)

        with self.assertRaises(ThresholdValidationError):
            validate_thresholds(t)

    def test_invalid_nan(self):
        t = Thresholds(alpha=float("nan"))

        with self.assertRaises(ThresholdValidationError):
            validate_thresholds(t)

    def test_invalid_surrogate_count(self):
        t = Thresholds(min_surrogates=0)

        with self.assertRaises(ThresholdValidationError):
            validate_thresholds(t)

    def test_invalid_boolean_count(self):
        t = Thresholds(min_trials=True)

        with self.assertRaises(ThresholdValidationError):
            validate_thresholds(t)

    def test_invalid_equivalence_margin(self):
        t = Thresholds(
            sesoi_partial_r=0.10,
            equivalence_margin_r=0.20,
        )

        with self.assertRaises(ThresholdValidationError):
            validate_thresholds(t)


class TestQ1(unittest.TestCase):

    def setUp(self):
        self.thresholds = Thresholds(
            min_surrogates=100,
        )

    def test_q1_compatible(self):
        result = audit_q1_criteria(
            effect_size=0.50,
            p_value=0.01,
            n_surrogates=1000,
            scale_invariance_error=1e-10,
            icc=0.85,
            surrogate_structure_validated=True,
            thresholds=self.thresholds,
        )

        self.assertEqual(result.verdict, COMPATIBLE)

    def test_q1_insufficient_surrogates(self):
        result = audit_q1_criteria(
            effect_size=0.50,
            p_value=0.01,
            n_surrogates=10,
            scale_invariance_error=1e-10,
            icc=0.85,
            surrogate_structure_validated=True,
            thresholds=self.thresholds,
        )

        self.assertEqual(result.verdict, NON_CONCLUANT)

    def test_q1_invalid_p_value(self):
        with self.assertRaises(ValueError):
            audit_q1_criteria(
                effect_size=0.50,
                p_value=1.5,
                n_surrogates=1000,
                scale_invariance_error=1e-10,
                icc=0.85,
                surrogate_structure_validated=True,
                thresholds=self.thresholds,
            )


class TestQ2(unittest.TestCase):

    def setUp(self):
        self.thresholds = Thresholds(
            min_detectable_proportion=0.80,
            max_relative_boundary_sd=0.20,
        )

    def test_q2_compatible(self):
        result = audit_q2_criteria(
            boundary_radii=[
                0.25, 0.251, 0.249, 0.252, 0.250
            ],
            thresholds=self.thresholds,
            radial_continuity_validated=True,
            instrument_domain_validated=True,
        )

        self.assertEqual(result.verdict, COMPATIBLE)

    def test_q2_insufficient_detection(self):
        result = audit_q2_criteria(
            boundary_radii=[
                0.25, None, None, None, 0.25
            ],
            thresholds=self.thresholds,
            radial_continuity_validated=True,
            instrument_domain_validated=True,
        )

        self.assertEqual(result.verdict, NON_CONCLUANT)

    def test_q2_no_repetitions(self):
        result = audit_q2_criteria(
            boundary_radii=[],
            thresholds=self.thresholds,
            radial_continuity_validated=False,
        )

        self.assertEqual(result.verdict, NON_CONCLUANT)

    def test_q2_incompatible_with_validated_domain(self):
        result = audit_q2_criteria(
            boundary_radii=[None, None, None, None],
            thresholds=self.thresholds,
            radial_continuity_validated=False,
            instrument_domain_validated=True,
            minimum_relevant_radius=0.20,
            upper_confidence_bound=0.10,
        )

        self.assertEqual(result.verdict, INCOMPATIBLE)


class TestQ3(unittest.TestCase):

    def setUp(self):
        self.thresholds = Thresholds(
            min_observations=30,
            min_permutations=100,
        )

    def test_q3_conditional_permutation(self):
        rng = np.random.default_rng(1234)

        n = 100

        x = rng.normal(size=n)
        vop = rng.normal(size=n)

        y = (
            0.8 * x
            + 0.7 * vop
            + rng.normal(scale=0.5, size=n)
        )

        statistics = conditional_permutation_test(
            y=y,
            vop=vop,
            covariates=x,
            thresholds=self.thresholds,
            random_seed=1234,
        )

        self.assertEqual(
            statistics["n_observations"],
            n,
        )

        self.assertGreaterEqual(
            statistics["p_conditional"],
            0.0,
        )

        self.assertLessEqual(
            statistics["p_conditional"],
            1.0,
        )

    def test_q3_restricted_blocks(self):
        rng = np.random.default_rng(5678)

        n = 100

        x = rng.normal(size=n)
        vop = rng.normal(size=n)

        y = (
            0.5 * x
            + 0.6 * vop
            + rng.normal(size=n)
        )

        blocks = np.repeat(
            np.arange(10),
            10,
        )

        statistics = conditional_permutation_test(
            y=y,
            vop=vop,
            covariates=x,
            thresholds=self.thresholds,
            permutation_blocks=blocks,
            random_seed=5678,
        )

        self.assertTrue(
            statistics["permutation_blocks_used"]
        )

    def test_q3_insufficient_sample(self):
        statistics = {
            "n_observations": 10,
            "partial_r": 0.5,
            "p_conditional": 0.01,
            "n_permutations": 100,
            "delta_aicc": -5.0,
        }

        result = audit_q3_criteria(
            statistics,
            self.thresholds,
        )

        self.assertEqual(result.verdict, NON_CONCLUANT)

    def test_q3_equivalence(self):
        statistics = {
            "n_observations": 100,
            "partial_r": 0.02,
            "p_conditional": 0.80,
            "n_permutations": 1000,
            "delta_aicc": 0.5,
        }

        result = audit_q3_criteria(
            statistics,
            self.thresholds,
            equivalence_ci=(-0.04, 0.05),
            equivalence_test_passed=True,
        )

        self.assertEqual(result.verdict, INCOMPATIBLE)


class TestGlobalDecision(unittest.TestCase):

    def test_global_compatible(self):
        q1 = AuditResult("Q1", COMPATIBLE, "OK")
        q2 = AuditResult("Q2", COMPATIBLE, "OK")
        q3 = AuditResult("Q3", COMPATIBLE, "OK")

        result = global_decision(q1, q2, q3)

        self.assertEqual(result.verdict, COMPATIBLE)

    def test_global_incompatible(self):
        q1 = AuditResult("Q1", COMPATIBLE, "OK")
        q2 = AuditResult("Q2", INCOMPATIBLE, "Échec")
        q3 = AuditResult("Q3", NON_CONCLUANT, "Incertain")

        result = global_decision(q1, q2, q3)

        self.assertEqual(result.verdict, INCOMPATIBLE)

    def test_global_non_conclusive(self):
        q1 = AuditResult("Q1", COMPATIBLE, "OK")
        q2 = AuditResult("Q2", NON_CONCLUANT, "Insuffisant")
        q3 = AuditResult("Q3", COMPATIBLE, "OK")

        result = global_decision(q1, q2, q3)

        self.assertEqual(result.verdict, NON_CONCLUANT)


# ===========================================================================
# 11. EXÉCUTION DES TESTS
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
