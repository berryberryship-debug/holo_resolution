
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — CRITÈRES DE FALSIFICATION EMPIRIQUE

Auteur : Xioranne Lessard — Axiomes Base Labs
Module : biofield_falsification_criteria.py

Objet
-----
Définir des critères explicites et prudents pour l'évaluation empirique
des trois axes du protocole BIOFIELD :

    Q1 — Pertinence biologique du volume opérationnel.
    Q2 — Détectabilité et stabilité d'une frontière magnétique.
    Q3 — Association phénoménologique indépendante des covariables.

Ce module est autonome. Il ne modifie aucun autre module BIOFIELD.

PRINCIPE MÉTHODOLOGIQUE
-----------------------
Une absence de résultat statistiquement significatif ne constitue pas
une preuve d'absence d'effet.

De même, une détection insuffisante ne constitue pas automatiquement
une réfutation d'une hypothèse de frontière : la sensibilité instrumentale,
la puissance et la validité du protocole doivent être établies.

Les verdicts distinguent :

    COMPATIBLE
    INCOMPATIBLE
    NON_CONCLUANT
    PROTOCOLE_INVALIDE

La compatibilité signifie uniquement que les critères opérationnels
définis dans ce module sont satisfaits. Elle ne démontre ni l'existence
d'un champ biologique particulier ni une mesure de la conscience.

Dépendances
-----------
Bibliothèque standard Python uniquement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite, sqrt
from typing import Optional, Tuple, Dict, List
import unittest


# ---------------------------------------------------------------------------
# VERDICTS
# ---------------------------------------------------------------------------

class Verdict(str, Enum):
    COMPATIBLE = "compatible_avec_hypothese"
    INCOMPATIBLE = "incompatible_avec_hypothese"
    NON_CONCLUANT = "non_concluant"
    PROTOCOLE_INVALIDE = "protocole_invalide"


# ---------------------------------------------------------------------------
# EXCEPTIONS
# ---------------------------------------------------------------------------

class ThresholdValidationError(ValueError):
    """Seuil incohérent ou hors domaine admissible."""


# ---------------------------------------------------------------------------
# SEUILS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Thresholds:
    """
    Paramètres préspécifiés des critères de décision.

    Les valeurs par défaut sont des paramètres méthodologiques de départ.
    Elles ne constituent pas des seuils biologiques universels.
    """

    alpha: float = 0.05

    min_surrogates: int = 1000
    min_trials: int = 20

    max_scale_invariance_error: float = 1e-6
    min_icc: float = 0.60

    min_detectable_proportion: float = 0.80
    max_relative_boundary_sd: float = 0.25
    require_radial_continuity: bool = True
    min_boundary_repeats: int = 3

    min_observations: int = 30
    sesoi_partial_r: float = 0.20
    equivalence_margin_r: float = 0.10
    delta_aicc_support: float = -2.0
    min_permutations: int = 5000

    def __post_init__(self) -> None:
        validate_thresholds(self)


def validate_thresholds(thresholds: Thresholds) -> Thresholds:
    """
    Vérifie la cohérence interne et les domaines admissibles des seuils.

    Lève ThresholdValidationError dès la première incohérence détectée.
    Retourne l'objet Thresholds inchangé si les seuils sont valides.
    """

    if not 0.0 < thresholds.alpha < 1.0:
        raise ThresholdValidationError(
            "alpha doit être strictement compris entre 0 et 1."
        )

    if thresholds.min_surrogates < 1:
        raise ThresholdValidationError(
            "min_surrogates doit être supérieur ou égal à 1."
        )

    if thresholds.min_trials < 1:
        raise ThresholdValidationError(
            "min_trials doit être supérieur ou égal à 1."
        )

    if thresholds.min_boundary_repeats < 3:
        raise ThresholdValidationError(
            "min_boundary_repeats doit être supérieur ou égal à 3."
        )

    if thresholds.min_observations < 3:
        raise ThresholdValidationError(
            "min_observations doit être supérieur ou égal à 3."
        )

    if thresholds.min_permutations < 1:
        raise ThresholdValidationError(
            "min_permutations doit être supérieur ou égal à 1."
        )

    if not 0.0 <= thresholds.max_scale_invariance_error:
        raise ThresholdValidationError(
            "max_scale_invariance_error doit être positif ou nul."
        )

    if not 0.0 <= thresholds.min_icc <= 1.0:
        raise ThresholdValidationError(
            "min_icc doit être compris entre 0 et 1."
        )

    if not 0.0 < thresholds.min_detectable_proportion <= 1.0:
        raise ThresholdValidationError(
            "min_detectable_proportion doit être dans ]0, 1]."
        )

    if thresholds.max_relative_boundary_sd < 0.0:
        raise ThresholdValidationError(
            "max_relative_boundary_sd doit être positif ou nul."
        )

    if not 0.0 < thresholds.sesoi_partial_r <= 1.0:
        raise ThresholdValidationError(
            "sesoi_partial_r doit être dans ]0, 1]."
        )

    if not 0.0 < thresholds.equivalence_margin_r < 1.0:
        raise ThresholdValidationError(
            "equivalence_margin_r doit être dans ]0, 1[."
        )

    if thresholds.equivalence_margin_r >= thresholds.sesoi_partial_r:
        raise ThresholdValidationError(
            "La marge d'équivalence doit être inférieure au SESOI."
        )

    if thresholds.delta_aicc_support >= 0.0:
        raise ThresholdValidationError(
            "delta_aicc_support doit être négatif."
        )

    return thresholds


# ---------------------------------------------------------------------------
# STRUCTURES DE RÉSULTATS
# ---------------------------------------------------------------------------

@dataclass
class CriterionResult:
    """Résultat d'un critère individuel."""

    criterion: str
    verdict: Verdict
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, object] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


@dataclass
class OverallDecision:
    """Décision globale issue des trois critères."""

    verdict: Verdict
    q1: CriterionResult
    q2: CriterionResult
    q3: CriterionResult
    reasons: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# UTILITAIRES NUMÉRIQUES
# ---------------------------------------------------------------------------

def _finite(value: Optional[float]) -> bool:
    """Vérifie qu'une valeur numérique est finie et non None."""

    return (
        value is not None
        and isinstance(value, (int, float))
        and isfinite(float(value))
    )


def _wilson_interval(
    successes: int,
    trials: int,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """
    Intervalle de Wilson bilatéral pour une proportion binomiale.

    Approximation normale pour le quantile associé à alpha.
    Le quantile 1.96 correspond à alpha = 0.05.
    Pour d'autres valeurs de alpha, une approximation normale
    est calculée sans dépendance externe.
    """

    if trials <= 0:
        raise ValueError("trials doit être strictement positif.")

    if not 0 <= successes <= trials:
        raise ValueError("successes doit être compris entre 0 et trials.")

    # Approximation de l'inverse de la loi normale standard.
    z = _normal_quantile(1.0 - alpha / 2.0)

    p = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials

    center = (p + z2 / (2.0 * trials)) / denominator

    half_width = (
        z
        * sqrt(
            (p * (1.0 - p) / trials)
            + (z2 / (4.0 * trials * trials))
        )
        / denominator
    )

    return (
        max(0.0, center - half_width),
        min(1.0, center + half_width),
    )


def _normal_quantile(probability: float) -> float:
    """
    Approximation numérique de l'inverse de la loi normale standard.

    Algorithme de Peter J. Acklam.
    Précision suffisante pour les intervalles de proportion de ce module.
    """

    if not 0.0 < probability < 1.0:
        raise ValueError("La probabilité doit être comprise entre 0 et 1.")

    a = (
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239,
    )

    b = (
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    )

    c = (
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    )

    d = (
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    )

    low = 0.02425
    high = 1.0 - low

    if probability < low:
        q = sqrt(-2.0 * __import__("math").log(probability))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4])
             * q + c[5])
            /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    if probability > high:
        q = sqrt(-2.0 * __import__("math").log(1.0 - probability))
        return -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4])
             * q + c[5])
            /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    q = probability - 0.5
    r = q * q

    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4])
         * r + a[5])
        * q
        /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4])
         * r + 1.0)
    )


# ---------------------------------------------------------------------------
# Q1 — PERTINENCE BIOLOGIQUE DU VOLUME OPÉRATIONNEL
# ---------------------------------------------------------------------------

def decide_q1(
    *,
    n_trials: int,
    n_surrogates: int,
    p_value: float,
    scale_invariance_error: Optional[float] = None,
    icc: Optional[float] = None,
    thresholds: Thresholds = Thresholds(),
) -> CriterionResult:
    """
    Évalue la pertinence biologique opérationnelle du volume.

    Conditions de compatibilité :
    - nombre d'essais suffisant ;
    - nombre de substituts suffisant ;
    - p-value inférieure à alpha ;
    - invariance d'échelle respectée si elle est fournie.

    L'ICC est rapporté comme indicateur complémentaire.
    Il ne constitue pas à lui seul un critère de réfutation.
    """

    validate_thresholds(thresholds)

    reasons: List[str] = []
    warnings: List[str] = []
    metrics: Dict[str, object] = {
        "n_trials": n_trials,
        "n_surrogates": n_surrogates,
        "p_value": p_value,
        "scale_invariance_error": scale_invariance_error,
        "icc": icc,
    }

    if n_trials < 0 or n_surrogates < 0:
        return CriterionResult(
            "Q1",
            Verdict.PROTOCOLE_INVALIDE,
            ["Les effectifs ne peuvent pas être négatifs."],
            metrics,
        )

    if not _finite(p_value) or not 0.0 <= p_value <= 1.0:
        return CriterionResult(
            "Q1",
            Verdict.PROTOCOLE_INVALIDE,
            ["La p-value doit être comprise entre 0 et 1."],
            metrics,
        )

    if n_trials < thresholds.min_trials:
        return CriterionResult(
            "Q1",
            Verdict.PROTOCOLE_INVALIDE,
            ["Nombre d'essais inférieur au minimum préspécifié."],
            metrics,
        )

    if n_surrogates < thresholds.min_surrogates:
        return CriterionResult(
            "Q1",
            Verdict.PROTOCOLE_INVALIDE,
            ["Nombre de substituts inférieur au minimum préspécifié."],
            metrics,
        )

    if scale_invariance_error is not None:
        if not _finite(scale_invariance_error):
            return CriterionResult(
                "Q1",
                Verdict.PROTOCOLE_INVALIDE,
                ["Erreur d'invariance d'échelle non finie."],
                metrics,
            )

        if scale_invariance_error < 0.0:
            return CriterionResult(
                "Q1",
                Verdict.PROTOCOLE_INVALIDE,
                ["Erreur d'invariance d'échelle négative."],
                metrics,
            )

        if scale_invariance_error > thresholds.max_scale_invariance_error:
            return CriterionResult(
                "Q1",
                Verdict.INCOMPATIBLE,
                [
                    "L'invariance d'échelle dépasse la tolérance "
                    "préspécifiée."
                ],
                metrics,
            )

    else:
        warnings.append(
            "L'invariance d'échelle n'a pas été évaluée."
        )

    if icc is not None:
        if not _finite(icc) or not -1.0 <= icc <= 1.0:
            return CriterionResult(
                "Q1",
                Verdict.PROTOCOLE_INVALIDE,
                ["L'ICC doit être compris entre -1 et 1."],
                metrics,
            )

        if icc < thresholds.min_icc:
            warnings.append(
                "ICC inférieur au seuil indicatif ; "
                "la reproductibilité mérite un examen distinct."
            )
    else:
        warnings.append("ICC non fourni.")

    if p_value < thresholds.alpha:
        reasons.append(
            "Association statistique détectée selon le test spécifié."
        )
        return CriterionResult(
            "Q1",
            Verdict.COMPATIBLE,
            reasons,
            metrics,
            warnings,
        )

    reasons.append(
        "Le test ne met pas en évidence une association suffisante."
    )
    warnings.append(
        "Une p-value non significative ne démontre pas l'absence "
        "de pertinence biologique."
    )

    return CriterionResult(
        "Q1",
        Verdict.NON_CONCLUANT,
        reasons,
        metrics,
        warnings,
    )


# ---------------------------------------------------------------------------
# Q2 — FRONTIÈRE MAGNÉTIQUE
# ---------------------------------------------------------------------------

def decide_q2(
    *,
    n_repeats: int,
    n_detected: int,
    mean_radius: Optional[float],
    boundary_sd: Optional[float],
    radial_continuity: Optional[bool],
    detection_protocol_validated: bool = False,
    thresholds: Thresholds = Thresholds(),
) -> CriterionResult:
    """
    Évalue la détectabilité et la stabilité d'une frontière.

    Principe essentiel :
    une faible proportion de détection ne suffit pas à déclarer
    l'hypothèse incompatible.

    Une incompatibilité fondée sur une faible détectabilité n'est
    admissible que si :
    - le protocole de détection est déclaré validé ;
    - le nombre de répétitions est suffisant ;
    - la borne supérieure de Wilson de la proportion détectée
      est inférieure au minimum préspécifié.

    En l'absence de validation instrumentale, le résultat reste
    non concluant.

    La continuité radiale et la dispersion sont également évaluées.
    """

    validate_thresholds(thresholds)

    metrics: Dict[str, object] = {
        "n_repeats": n_repeats,
        "n_detected": n_detected,
        "mean_radius": mean_radius,
        "boundary_sd": boundary_sd,
        "radial_continuity": radial_continuity,
        "detection_protocol_validated": detection_protocol_validated,
    }

    if n_repeats < 0 or n_detected < 0:
        return CriterionResult(
            "Q2",
            Verdict.PROTOCOLE_INVALIDE,
            ["Les effectifs ne peuvent pas être négatifs."],
            metrics,
        )

    if n_detected > n_repeats:
        return CriterionResult(
            "Q2",
            Verdict.PROTOCOLE_INVALIDE,
            ["Le nombre de détections dépasse le nombre de répétitions."],
            metrics,
        )

    if n_repeats < thresholds.min_boundary_repeats:
        return CriterionResult(
            "Q2",
            Verdict.PROTOCOLE_INVALIDE,
            ["Nombre de répétitions inférieur au minimum requis."],
            metrics,
        )

    if not isinstance(detection_protocol_validated, bool):
        return CriterionResult(
            "Q2",
            Verdict.PROTOCOLE_INVALIDE,
            ["Le statut de validation du protocole doit être booléen."],
            metrics,
        )

    if radial_continuity is not None and not isinstance(
        radial_continuity, bool
    ):
        return CriterionResult(
            "Q2",
            Verdict.PROTOCOLE_INVALIDE,
            ["radial_continuity doit être booléen ou None."],
            metrics,
        )

    proportion = n_detected / n_repeats
    lower, upper = _wilson_interval(
        n_detected,
        n_repeats,
        thresholds.alpha,
    )

    metrics.update({
        "detectable_proportion": proportion,
        "detection_interval_lower": lower,
        "detection_interval_upper": upper,
    })

    # Aucun résultat exploitable lorsque la frontière n'est jamais détectée.
    if n_detected == 0:
        if detection_protocol_validated and (
            upper < thresholds.min_detectable_proportion
        ):
            return CriterionResult(
                "Q2",
                Verdict.INCOMPATIBLE,
                [
                    "La borne supérieure de Wilson de la détectabilité "
                    "reste sous le minimum préspécifié avec un protocole "
                    "de détection validé."
                ],
                metrics,
            )

        return CriterionResult(
            "Q2",
            Verdict.NON_CONCLUANT,
            [
                "Aucune frontière détectée ; les données ne permettent "
                "pas de caractériser sa stabilité."
            ],
            metrics,
            [
                "L'absence de détection ne démontre pas l'absence "
                "d'une frontière physique."
            ],
        )

    # Détectabilité insuffisante : ne pas conclure automatiquement.
    if proportion < thresholds.min_detectable_proportion:
        if (
            detection_protocol_validated
            and upper < thresholds.min_detectable_proportion
        ):
            return CriterionResult(
                "Q2",
                Verdict.INCOMPATIBLE,
                [
                    "La borne supérieure de Wilson de la détectabilité "
                    "est inférieure au minimum préspécifié."
                ],
                metrics,
            )

        return CriterionResult(
            "Q2",
            Verdict.NON_CONCLUANT,
            [
                "La proportion de détection est inférieure au seuil "
                "préspécifié, mais les données ne permettent pas "
                "une réfutation robuste."
            ],
            metrics,
            [
                "Vérifier la sensibilité instrumentale, le bruit, "
                "la puissance et la couverture spatiale."
            ],
        )

    # Les mesures de rayon et de dispersion sont nécessaires
    # pour évaluer la stabilité géométrique.
    if not _finite(mean_radius) or float(mean_radius) <= 0.0:
        return CriterionResult(
            "Q2",
            Verdict.NON_CONCLUANT,
            ["Rayon moyen absent ou non positif."],
            metrics,
            ["La détectabilité seule ne caractérise pas une frontière stable."],
        )

    if not _finite(boundary_sd) or float(boundary_sd) < 0.0:
        return CriterionResult(
            "Q2",
            Verdict.NON_CONCLUANT,
            ["Dispersion radiale absente ou invalide."],
            metrics,
        )

    relative_sd = float(boundary_sd) / float(mean_radius)
    metrics["relative_boundary_sd"] = relative_sd

    if (
        thresholds.require_radial_continuity
        and radial_continuity is None
    ):
        return CriterionResult(
            "Q2",
            Verdict.NON_CONCLUANT,
            ["La continuité radiale n'a pas été évaluée."],
            metrics,
        )

    failures: List[str] = []

    if (
        thresholds.require_radial_continuity
        and radial_continuity is False
    ):
        failures.append(
            "La continuité radiale requise n'est pas observée."
        )

    if relative_sd > thresholds.max_relative_boundary_sd:
        failures.append(
            "La dispersion radiale relative dépasse le seuil préspécifié."
        )

    if failures:
        if detection_protocol_validated:
            return CriterionResult(
                "Q2",
                Verdict.INCOMPATIBLE,
                failures,
                metrics,
                [
                    "Cette conclusion reste conditionnelle à la validité "
                    "du protocole instrumental et aux hypothèses "
                    "de mesure."
                ],
            )

        return CriterionResult(
            "Q2",
            Verdict.NON_CONCLUANT,
            failures,
            metrics,
            [
                "Le protocole instrumental n'est pas déclaré validé ; "
                "ces écarts ne suffisent pas à établir une réfutation."
            ],
        )

    return CriterionResult(
        "Q2",
        Verdict.COMPATIBLE,
        [
            "Détectabilité, continuité et dispersion satisfont "
            "les critères opérationnels."
        ],
        metrics,
        [
            "La compatibilité opérationnelle ne démontre pas "
            "à elle seule la nature biologique de la frontière."
        ],
    )


# ---------------------------------------------------------------------------
# Q3 — CORRÉLATS PHÉNOMÉNOLOGIQUES ET CONTRIBUTION INDÉPENDANTE
# ---------------------------------------------------------------------------

def decide_q3(
    *,
    n_observations: int,
    partial_r: float,
    permutation_p: float,
    n_permutations: int,
    aicc_base: Optional[float],
    aicc_extended: Optional[float],
    partial_r_ci: Optional[Tuple[float, float]] = None,
    covariate_adjustment_validated: bool = False,
    thresholds: Thresholds = Thresholds(),
) -> CriterionResult:
    """
    Évalue la contribution conditionnelle du volume opérationnel.

    Les entrées doivent provenir d'une analyse ajustée sur les
    covariables pertinentes.

    Conditions de compatibilité :
    - effectif suffisant ;
    - procédure de permutation suffisamment documentée ;
    - association conditionnelle atteignant le SESOI ;
    - p-value sous alpha ;
    - soutien du modèle étendu selon AICc.

    L'équivalence n'est déclarée que si un intervalle de confiance
    complet est fourni et inclus dans la marge d'équivalence.

    Une simple absence de significativité ne constitue pas
    une preuve d'équivalence.
    """

    validate_thresholds(thresholds)

    metrics: Dict[str, object] = {
        "n_observations": n_observations,
        "partial_r": partial_r,
        "permutation_p": permutation_p,
        "n_permutations": n_permutations,
        "aicc_base": aicc_base,
        "aicc_extended": aicc_extended,
        "partial_r_ci": partial_r_ci,
        "covariate_adjustment_validated": covariate_adjustment_validated,
    }

    if n_observations < 0 or n_permutations < 0:
        return CriterionResult(
            "Q3",
            Verdict.PROTOCOLE_INVALIDE,
            ["Les effectifs ne peuvent pas être négatifs."],
            metrics,
        )

    if n_observations < thresholds.min_observations:
        return CriterionResult(
            "Q3",
            Verdict.PROTOCOLE_INVALIDE,
            ["Nombre d'observations inférieur au minimum préspécifié."],
            metrics,
        )

    if not _finite(partial_r) or not -1.0 <= partial_r <= 1.0:
        return CriterionResult(
            "Q3",
            Verdict.PROTOCOLE_INVALIDE,
            ["partial_r doit être compris entre -1 et 1."],
            metrics,
        )

    if not _finite(permutation_p) or not 0.0 <= permutation_p <= 1.0:
        return CriterionResult(
            "Q3",
            Verdict.PROTOCOLE_INVALIDE,
            ["La p-value doit être comprise entre 0 et 1."],
            metrics,
        )

    if (
        not _finite(aicc_base)
        or not _finite(aicc_extended)
    ):
        return CriterionResult(
            "Q3",
            Verdict.NON_CONCLUANT,
            ["Les deux valeurs AICc sont nécessaires."],
            metrics,
        )

    if not isinstance(covariate_adjustment_validated, bool):
        return CriterionResult(
            "Q3",
            Verdict.PROTOCOLE_INVALIDE,
            ["Le statut d'ajustement des covariables doit être booléen."],
            metrics,
        )

    if partial_r_ci is not None:
        if (
            not isinstance(partial_r_ci, tuple)
            or len(partial_r_ci) != 2
            or not _finite(partial_r_ci[0])
            or not _finite(partial_r_ci[1])
        ):
            return CriterionResult(
                "Q3",
                Verdict.PROTOCOLE_INVALIDE,
                ["L'intervalle de confiance est invalide."],
                metrics,
            )

        ci_low, ci_high = partial_r_ci

        if not -1.0 <= ci_low <= ci_high <= 1.0:
            return CriterionResult(
                "Q3",
                Verdict.PROTOCOLE_INVALIDE,
                ["Les bornes de l'intervalle sont incohérentes."],
                metrics,
            )

    delta_aicc = float(aicc_extended) - float(aicc_base)
    metrics["delta_aicc"] = delta_aicc

    warnings: List[str] = []

    if n_permutations < thresholds.min_permutations:
        warnings.append(
            "Nombre de permutations inférieur au minimum préspécifié."
        )

    if not covariate_adjustment_validated:
        return CriterionResult(
            "Q3",
            Verdict.NON_CONCLUANT,
            [
                "L'ajustement des covariables n'est pas déclaré validé."
            ],
            metrics,
            warnings,
        )

    # Équivalence : l'intervalle entier doit se trouver dans
    # la marge d'équivalence préspécifiée.
    if partial_r_ci is not None:
        ci_low, ci_high = partial_r_ci

        if (
            ci_low > -thresholds.equivalence_margin_r
            and ci_high < thresholds.equivalence_margin_r
        ):
            return CriterionResult(
                "Q3",
                Verdict.INCOMPATIBLE,
                [
                    "L'intervalle de confiance de l'association "
                    "conditionnelle est entièrement inclus dans "
                    "la marge d'équivalence préspécifiée."
                ],
                metrics,
                [
                    "Cette conclusion concerne uniquement l'effet "
                    "conditionnel estimé dans le modèle spécifié."
                ],
            )

    # Une association non significative sans preuve d'équivalence
    # demeure non concluante.
    if permutation_p >= thresholds.alpha:
        return CriterionResult(
            "Q3",
            Verdict.NON_CONCLUANT,
            [
                "L'association conditionnelle ne franchit pas "
                "le seuil statistique préspécifié."
            ],
            metrics,
            warnings + [
                "La non-significativité ne démontre pas l'absence "
                "d'une contribution indépendante."
            ],
        )

    if abs(partial_r) < thresholds.sesoi_partial_r:
        return CriterionResult(
            "Q3",
            Verdict.NON_CONCLUANT,
            [
                "L'association conditionnelle est inférieure "
                "au SESOI préspécifié."
            ],
            metrics,
            warnings + [
                "Une estimation inférieure au SESOI n'est pas "
                "une preuve d'équivalence sans intervalle adapté."
            ],
        )

    if delta_aicc > thresholds.delta_aicc_support:
        return CriterionResult(
            "Q3",
            Verdict.NON_CONCLUANT,
            [
                "Le modèle étendu ne bénéficie pas du soutien AICc "
                "minimal préspécifié."
            ],
            metrics,
            warnings + [
                "La significativité seule ne suffit pas à établir "
                "une contribution indépendante robuste."
            ],
        )

    if n_permutations < thresholds.min_permutations:
        return CriterionResult(
            "Q3",
            Verdict.NON_CONCLUANT,
            [
                "Le nombre de permutations est insuffisant "
                "pour satisfaire le protocole préspécifié."
            ],
            metrics,
            warnings,
        )

    return CriterionResult(
        "Q3",
        Verdict.COMPATIBLE,
        [
            "Association conditionnelle supérieure au SESOI.",
            "Test de permutation sous le seuil alpha.",
            "Soutien AICc du modèle étendu."
        ],
        metrics,
        [
            "La conclusion dépend de la spécification des covariables, "
            "du modèle et des hypothèses d'échangeabilité "
            "de la procédure de permutation."
        ],
    )


# ---------------------------------------------------------------------------
# DÉCISION GLOBALE
# ---------------------------------------------------------------------------

def overall_decision(
    q1: CriterionResult,
    q2: CriterionResult,
    q3: CriterionResult,
) -> OverallDecision:
    """
    Agrège les trois résultats sans transformer un résultat
    non concluant en réfutation.

    Priorité :
    1. Protocole invalide.
    2. Incompatibilité établie sur au moins un axe.
    3. Compatibilité uniquement si les trois axes sont compatibles.
    4. Sinon : non concluant.
    """

    results = (q1, q2, q3)

    if any(
        result.verdict == Verdict.PROTOCOLE_INVALIDE
        for result in results
    ):
        return OverallDecision(
            Verdict.PROTOCOLE_INVALIDE,
            q1,
            q2,
            q3,
            ["Au moins un protocole individuel est invalide."],
        )

    if any(
        result.verdict == Verdict.INCOMPATIBLE
        for result in results
    ):
        return OverallDecision(
            Verdict.INCOMPATIBLE,
            q1,
            q2,
            q3,
            [
                "Au moins un critère présente une incompatibilité "
                "selon ses conditions opérationnelles."
            ],
        )

    if all(
        result.verdict == Verdict.COMPATIBLE
        for result in results
    ):
        return OverallDecision(
            Verdict.COMPATIBLE,
            q1,
            q2,
            q3,
            [
                "Les trois axes satisfont leurs critères opérationnels."
            ],
        )

    return OverallDecision(
        Verdict.NON_CONCLUANT,
        q1,
        q2,
        q3,
        [
            "Au moins un axe demeure non concluant ; "
            "la compatibilité globale n'est pas établie."
        ],
    )


# ---------------------------------------------------------------------------
# TESTS UNITAIRES SYNTHÉTIQUES
# ---------------------------------------------------------------------------

class TestThresholdValidation(unittest.TestCase):

    def test_default_thresholds_valid(self):
        self.assertIsInstance(Thresholds(), Thresholds)

    def test_invalid_alpha(self):
        with self.assertRaises(ThresholdValidationError):
            Thresholds(alpha=1.0)

    def test_invalid_equivalence_margin(self):
        with self.assertRaises(ThresholdValidationError):
            Thresholds(
                sesoi_partial_r=0.10,
                equivalence_margin_r=0.20,
            )


class TestQ1(unittest.TestCase):

    def test_q1_compatible(self):
        result = decide_q1(
            n_trials=100,
            n_surrogates=2000,
            p_value=0.01,
            scale_invariance_error=1e-8,
            icc=0.85,
        )
        self.assertEqual(result.verdict, Verdict.COMPATIBLE)

    def test_q1_insufficient_trials(self):
        result = decide_q1(
            n_trials=10,
            n_surrogates=2000,
            p_value=0.01,
        )
        self.assertEqual(
            result.verdict,
            Verdict.PROTOCOLE_INVALIDE,
        )

    def test_q1_non_significant_is_not_incompatible(self):
        result = decide_q1(
            n_trials=100,
            n_surrogates=2000,
            p_value=0.40,
        )
        self.assertEqual(
            result.verdict,
            Verdict.NON_CONCLUANT,
        )

    def test_q1_scale_invariance_failure(self):
        result = decide_q1(
            n_trials=100,
            n_surrogates=2000,
            p_value=0.01,
            scale_invariance_error=1e-2,
        )
        self.assertEqual(
            result.verdict,
            Verdict.INCOMPATIBLE,
        )


class TestQ2(unittest.TestCase):

    def test_q2_compatible(self):
        result = decide_q2(
            n_repeats=100,
            n_detected=95,
            mean_radius=0.25,
            boundary_sd=0.02,
            radial_continuity=True,
            detection_protocol_validated=True,
        )
        self.assertEqual(result.verdict, Verdict.COMPATIBLE)

    def test_q2_low_detection_without_validation_is_inconclusive(self):
        result = decide_q2(
            n_repeats=100,
            n_detected=10,
            mean_radius=None,
            boundary_sd=None,
            radial_continuity=None,
            detection_protocol_validated=False,
        )
        self.assertEqual(
            result.verdict,
            Verdict.NON_CONCLUANT,
        )

    def test_q2_low_detection_with_validated_protocol(self):
        result = decide_q2(
            n_repeats=100,
            n_detected=10,
            mean_radius=None,
            boundary_sd=None,
            radial_continuity=None,
            detection_protocol_validated=True,
        )
        self.assertEqual(
            result.verdict,
            Verdict.INCOMPATIBLE,
        )

    def test_q2_insufficient_repeats(self):
        result = decide_q2(
            n_repeats=2,
            n_detected=2,
            mean_radius=0.25,
            boundary_sd=0.01,
            radial_continuity=True,
            detection_protocol_validated=True,
        )
        self.assertEqual(
            result.verdict,
            Verdict.PROTOCOLE_INVALIDE,
        )

    def test_q2_missing_radial_continuity(self):
        result = decide_q2(
            n_repeats=100,
            n_detected=95,
            mean_radius=0.25,
            boundary_sd=0.02,
            radial_continuity=None,
            detection_protocol_validated=True,
        )
        self.assertEqual(
            result.verdict,
            Verdict.NON_CONCLUANT,
        )


class TestQ3(unittest.TestCase):

    def test_q3_compatible(self):
        result = decide_q3(
            n_observations=200,
            partial_r=0.35,
            permutation_p=0.001,
            n_permutations=10000,
            aicc_base=500.0,
            aicc_extended=490.0,
            covariate_adjustment_validated=True,
        )
        self.assertEqual(result.verdict, Verdict.COMPATIBLE)

    def test_q3_non_significant_is_not_equivalence(self):
        result = decide_q3(
            n_observations=200,
            partial_r=0.05,
            permutation_p=0.50,
            n_permutations=10000,
            aicc_base=500.0,
            aicc_extended=499.0,
            covariate_adjustment_validated=True,
        )
        self.assertEqual(
            result.verdict,
            Verdict.NON_CONCLUANT,
        )

    def test_q3_equivalence_interval(self):
        result = decide_q3(
            n_observations=200,
            partial_r=0.01,
            permutation_p=0.80,
            n_permutations=10000,
            aicc_base=500.0,
            aicc_extended=500.0,
            partial_r_ci=(-0.05, 0.06),
            covariate_adjustment_validated=True,
        )
        self.assertEqual(
            result.verdict,
            Verdict.INCOMPATIBLE,
        )

    def test_q3_aicc_support_is_required(self):
        result = decide_q3(
            n_observations=200,
            partial_r=0.35,
            permutation_p=0.001,
            n_permutations=10000,
            aicc_base=500.0,
            aicc_extended=499.0,
            covariate_adjustment_validated=True,
        )
        self.assertEqual(
            result.verdict,
            Verdict.NON_CONCLUANT,
        )

    def test_q3_insufficient_permutations(self):
        result = decide_q3(
            n_observations=200,
            partial_r=0.35,
            permutation_p=0.001,
            n_permutations=100,
            aicc_base=500.0,
            aicc_extended=490.0,
            covariate_adjustment_validated=True,
        )
        self.assertEqual(
            result.verdict,
            Verdict.NON_CONCLUANT,
        )


class TestOverallDecision(unittest.TestCase):

    def test_global_compatible(self):
        q1 = CriterionResult("Q1", Verdict.COMPATIBLE)
        q2 = CriterionResult("Q2", Verdict.COMPATIBLE)
        q3 = CriterionResult("Q3", Verdict.COMPATIBLE)

        result = overall_decision(q1, q2, q3)

        self.assertEqual(result.verdict, Verdict.COMPATIBLE)

    def test_global_incompatible(self):
        q1 = CriterionResult("Q1", Verdict.COMPATIBLE)
        q2 = CriterionResult("Q2", Verdict.INCOMPATIBLE)
        q3 = CriterionResult("Q3", Verdict.COMPATIBLE)

        result = overall_decision(q1, q2, q3)

        self.assertEqual(result.verdict, Verdict.INCOMPATIBLE)

    def test_global_non_conclusive(self):
        q1 = CriterionResult("Q1", Verdict.COMPATIBLE)
        q2 = CriterionResult("Q2", Verdict.NON_CONCLUANT)
        q3 = CriterionResult("Q3", Verdict.COMPATIBLE)

        result = overall_decision(q1, q2, q3)

        self.assertEqual(result.verdict, Verdict.NON_CONCLUANT)

    def test_invalid_protocol_has_priority(self):
        q1 = CriterionResult("Q1", Verdict.INCOMPATIBLE)
        q2 = CriterionResult("Q2", Verdict.PROTOCOLE_INVALIDE)
        q3 = CriterionResult("Q3", Verdict.COMPATIBLE)

        result = overall_decision(q1, q2, q3)

        self.assertEqual(
            result.verdict,
            Verdict.PROTOCOLE_INVALIDE,
        )


# ---------------------------------------------------------------------------
# EXÉCUTION DES TESTS
# ---------------------------------------------------------------------------

def run_tests() -> unittest.result.TestResult:
    """Exécute la suite de tests intégrée."""

    suite = unittest.defaultTestLoader.loadTestsFromModule(
        __import__(__name__)
    )

    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


# ---------------------------------------------------------------------------
# DÉMONSTRATION SYNTHÉTIQUE
# ---------------------------------------------------------------------------

def demo() -> OverallDecision:
    """
    Démonstration sur données synthétiques.

    Ces valeurs ne constituent pas des observations biologiques.
    """

    q1 = decide_q1(
        n_trials=100,
        n_surrogates=2000,
        p_value=0.01,
        scale_invariance_error=1e-8,
        icc=0.82,
    )

    q2 = decide_q2(
        n_repeats=100,
        n_detected=92,
        mean_radius=0.25,
        boundary_sd=0.03,
        radial_continuity=True,
        detection_protocol_validated=True,
    )

    q3 = decide_q3(
        n_observations=200,
        partial_r=0.32,
        permutation_p=0.002,
        n_permutations=10000,
        aicc_base=520.0,
        aicc_extended=508.0,
        covariate_adjustment_validated=True,
    )

    result = overall_decision(q1, q2, q3)

    print("\nBIOFIELD — DÉMONSTRATION SYNTHÉTIQUE")
    print("-----------------------------------")
    print("Q1 :", q1.verdict.value)
    print("Q2 :", q2.verdict.value)
    print("Q3 :", q3.verdict.value)
    print("GLOBAL :", result.verdict.value)
    print("\nAttention : données synthétiques, sans validation empirique.")

    return result


# ---------------------------------------------------------------------------
# POINT D'ENTRÉE
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_result = run_tests()

    if not test_result.wasSuccessful():
        raise SystemExit(1)

    demo()
