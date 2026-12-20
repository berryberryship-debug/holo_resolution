#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — CRITÈRES DE FALSIFICATION
==========================================

Fichier : biofield_falsification_criteria.py
Auteur  : Xioranne Lessard — Axiomes Base Labs
Statut  : Module autonome de décision préenregistrée
Version : 0.1.0 (exploratoire)

OBJET
-----
Formaliser les critères de réfutation pour les trois questions
du protocole de falsifiabilité :

    Q1 — Pertinence biologique
    Q2 — Frontière magnétique (détectabilité + reproductibilité)
    Q3 — Corrélats phénoménologiques (apport indépendant)

Le module distingue explicitement :
    - résultat compatible avec l'hypothèse
    - résultat incompatible (réfutation)
    - résultat non concluant (données insuffisantes ou puissance trop faible)

Il n'effectue aucun calcul sur des données réelles.
Il reçoit des statistiques déjà calculées (p-valeurs, effets, AIC, etc.)
et applique des règles de décision préenregistrées.

DÉPENDANCES
-----------
Bibliothèque standard + NumPy (optionnel, uniquement pour les tests).

USAGE
-----
    from biofield_falsification_criteria import (
        decide_q1, decide_q2, decide_q3, overall_decision
    )
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, Optional, Sequence
import math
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
# SEUILS PAR DÉFAUT (préenregistrés — à ajuster avant étude réelle)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Thresholds:
    """Seuils de décision préenregistrés."""

    # Commun
    alpha: float = 0.05

    # Q1
    min_surrogates: int = 1000
    min_trials: int = 20
    max_scale_invariance_error: float = 1e-6
    min_icc: float = 0.60          # reproductibilité minimale souhaitée

    # Q2
    min_detectable_proportion: float = 0.80   # ≥ 80 % des répétitions détectables
    max_relative_boundary_sd: float = 0.25    # σ / rayon ≤ 25 %
    require_radial_continuity: bool = True

    # Q3
    min_observations: int = 30
    sesoi_partial_r: float = 0.20             # taille d'effet minimale d'intérêt
    equivalence_margin_r: float = 0.10        # marge d'équivalence autour de 0
    delta_aicc_support: float = -2.0          # ΔAICc ≤ -2 en faveur du modèle étendu
    min_permutations: int = 5000


DEFAULT_THRESHOLDS = Thresholds()


# ---------------------------------------------------------------------------
# STRUCTURES DE RÉSULTATS
# ---------------------------------------------------------------------------

@dataclass
class CriterionResult:
    question: str
    verdict: Verdict
    reasons: list[str]
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


@dataclass
class OverallDecision:
    final_verdict: Verdict
    q1: CriterionResult
    q2: CriterionResult
    q3: CriterionResult
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_verdict": self.final_verdict.value,
            "q1": self.q1.to_dict(),
            "q2": self.q2.to_dict(),
            "q3": self.q3.to_dict(),
            "summary": self.summary,
        }


# ---------------------------------------------------------------------------
# Q1 — PERTINENCE BIOLOGIQUE
# ---------------------------------------------------------------------------

def decide_q1(
    empirical_p_value: Optional[float],
    n_trials: int,
    n_surrogates: int,
    scale_invariance_error: Optional[float] = None,
    icc: Optional[float] = None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> CriterionResult:
    """
    Critères de décision pour Q1.

    Hypothèse testée :
        Le volume opérationnel apporte une information mutuelle
        supérieure à celle attendue sous un modèle nul de substituts
        structurellement valides.

    Réfutation possible si :
        - p ≥ alpha ET puissance suffisante (n_trials et n_surrogates adéquats)
          ET invariance d'échelle respectée
          → alors résultat non favorable (non_concluant ou incompatible selon
            la force de l'évidence nulle).

    Note : une p élevée ne prouve jamais l'absence d'effet.
    """
    reasons: list[str] = []
    details: Dict[str, Any] = {
        "empirical_p_value": empirical_p_value,
        "n_trials": n_trials,
        "n_surrogates": n_surrogates,
        "scale_invariance_error": scale_invariance_error,
        "icc": icc,
    }

    # Validité du protocole
    if n_trials < thresholds.min_trials:
        reasons.append(
            f"Nombre d'essais insuffisant ({n_trials} < {thresholds.min_trials})."
        )
        return CriterionResult("Q1", Verdict.NON_CONCLUANT, reasons, details)

    if n_surrogates < thresholds.min_surrogates:
        reasons.append(
            f"Nombre de substituts insuffisant ({n_surrogates} < {thresholds.min_surrogates})."
        )
        return CriterionResult("Q1", Verdict.NON_CONCLUANT, reasons, details)

    if empirical_p_value is None or not (0.0 <= empirical_p_value <= 1.0):
        reasons.append("p-valeur empirique manquante ou invalide.")
        return CriterionResult("Q1", Verdict.PROTOCOLE_INVALIDE, reasons, details)

    # Invariance d'échelle (contrôle de cohérence interne)
    if scale_invariance_error is not None:
        if scale_invariance_error > thresholds.max_scale_invariance_error:
            reasons.append(
                f"Échec de l'invariance d'échelle "
                f"(erreur relative = {scale_invariance_error:.2e})."
            )
            return CriterionResult("Q1", Verdict.PROTOCOLE_INVALIDE, reasons, details)

    # Décision principale
    if empirical_p_value < thresholds.alpha:
        reasons.append(
            f"p = {empirical_p_value:.4f} < α = {thresholds.alpha} "
            "→ association supérieure aux substituts."
        )
        verdict = Verdict.COMPATIBLE

        if icc is not None and icc < thresholds.min_icc:
            reasons.append(
                f"ICC = {icc:.3f} < {thresholds.min_icc} "
                "(reproductibilité inter-sessions faible)."
            )
            # On reste compatible mais on signale la limite
    else:
        reasons.append(
            f"p = {empirical_p_value:.4f} ≥ α = {thresholds.alpha}. "
            "L'association n'est pas supérieure aux substituts au seuil choisi."
        )
        # Sans estimation de puissance / SESOI, on ne peut pas conclure
        # à une incompatibilité stricte.
        verdict = Verdict.NON_CONCLUANT
        reasons.append(
            "Absence d'effet détectable au seuil choisi. "
            "Sans taille d'effet minimale préenregistrée et sans analyse de "
            "puissance, ce résultat reste non concluant."
        )

    return CriterionResult("Q1", verdict, reasons, details)


# ---------------------------------------------------------------------------
# Q2 — FRONTIÈRE MAGNÉTIQUE
# ---------------------------------------------------------------------------

def decide_q2(
    detectable_proportion: Optional[float],
    boundary_radius_m: Optional[float],
    boundary_sd_m: Optional[float],
    radial_continuity_ok: Optional[bool] = None,
    n_repeats: int = 0,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> CriterionResult:
    """
    Critères de décision pour Q2.

    Exigences :
        1. Proportion minimale de répétitions avec frontière détectable.
        2. Continuité radiale (si exigée).
        3. Stabilité relative de la localisation (σ / rayon).
    """
    reasons: list[str] = []
    details: Dict[str, Any] = {
        "detectable_proportion": detectable_proportion,
        "boundary_radius_m": boundary_radius_m,
        "boundary_sd_m": boundary_sd_m,
        "radial_continuity_ok": radial_continuity_ok,
        "n_repeats": n_repeats,
    }

    if n_repeats < 3:
        reasons.append("Nombre de répétitions trop faible pour évaluer la reproductibilité.")
        return CriterionResult("Q2", Verdict.NON_CONCLUANT, reasons, details)

    if detectable_proportion is None:
        reasons.append("Proportion de détection non fournie.")
        return CriterionResult("Q2", Verdict.PROTOCOLE_INVALIDE, reasons, details)

    if detectable_proportion < thresholds.min_detectable_proportion:
        reasons.append(
            f"Proportion de répétitions détectables trop faible "
            f"({detectable_proportion:.2%} < {thresholds.min_detectable_proportion:.0%})."
        )
        return CriterionResult("Q2", Verdict.INCOMPATIBLE, reasons, details)

    reasons.append(
        f"Proportion de détection acceptable ({detectable_proportion:.2%})."
    )

    if thresholds.require_radial_continuity:
        if radial_continuity_ok is None:
            reasons.append("Continuité radiale non évaluée.")
            return CriterionResult("Q2", Verdict.NON_CONCLUANT, reasons, details)
        if not radial_continuity_ok:
            reasons.append("Continuité radiale non satisfaite (trous dans le profil).")
            return CriterionResult("Q2", Verdict.INCOMPATIBLE, reasons, details)
        reasons.append("Continuité radiale satisfaite.")

    if boundary_radius_m is None or boundary_radius_m <= 0:
        reasons.append("Rayon de frontière non disponible ou non positif.")
        return CriterionResult("Q2", Verdict.NON_CONCLUANT, reasons, details)

    if boundary_sd_m is not None and boundary_radius_m > 0:
        rel_sd = boundary_sd_m / boundary_radius_m
        details["relative_boundary_sd"] = rel_sd
        if rel_sd > thresholds.max_relative_boundary_sd:
            reasons.append(
                f"Dispersion relative trop élevée "
                f"(σ/rayon = {rel_sd:.2%} > {thresholds.max_relative_boundary_sd:.0%})."
            )
            return CriterionResult("Q2", Verdict.INCOMPATIBLE, reasons, details)
        reasons.append(f"Stabilité relative acceptable (σ/rayon = {rel_sd:.2%}).")

    return CriterionResult("Q2", Verdict.COMPATIBLE, reasons, details)


# ---------------------------------------------------------------------------
# Q3 — CORRÉLATS PHÉNOMÉNOLOGIQUES (apport indépendant)
# ---------------------------------------------------------------------------

def decide_q3(
    partial_r: Optional[float],
    conditional_p_value: Optional[float],
    delta_aicc: Optional[float],
    n_observations: int,
    n_permutations: int = 0,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> CriterionResult:
    """
    Critères de décision pour Q3.

    Teste l'apport *indépendant* de V_op après ajustement des covariables
    (double residualisation + permutation conditionnelle).

    Règles :
        - Compatible  : p_cond < α  ET  |r_partiel| ≥ SESOI  ET  ΔAICc ≤ seuil
        - Incompatible: preuves convergentes d'absence d'effet au-delà
                        de la marge d'équivalence (avec puissance suffisante)
        - Non concluant: dans tous les autres cas
    """
    reasons: list[str] = []
    details: Dict[str, Any] = {
        "partial_r": partial_r,
        "conditional_p_value": conditional_p_value,
        "delta_aicc": delta_aicc,
        "n_observations": n_observations,
        "n_permutations": n_permutations,
    }

    if n_observations < thresholds.min_observations:
        reasons.append(
            f"Taille d'échantillon insuffisante "
            f"({n_observations} < {thresholds.min_observations})."
        )
        return CriterionResult("Q3", Verdict.NON_CONCLUANT, reasons, details)

    if conditional_p_value is None or partial_r is None:
        reasons.append("Statistiques conditionnelles manquantes (r partiel ou p).")
        return CriterionResult("Q3", Verdict.PROTOCOLE_INVALIDE, reasons, details)

    if n_permutations < thresholds.min_permutations:
        reasons.append(
            f"Nombre de permutations conditionnelles faible "
            f"({n_permutations} < {thresholds.min_permutations})."
        )
        # On continue mais on note la limitation

    abs_r = abs(partial_r)
    details["abs_partial_r"] = abs_r

    # --- Cas favorable ---
    support_from_p = conditional_p_value < thresholds.alpha
    support_from_effect = abs_r >= thresholds.sesoi_partial_r
    support_from_aicc = (
        delta_aicc is not None and delta_aicc <= thresholds.delta_aicc_support
    )

    if support_from_p and support_from_effect:
        reasons.append(
            f"p conditionnelle = {conditional_p_value:.4f} < α "
            f"et |r_partiel| = {abs_r:.3f} ≥ SESOI ({thresholds.sesoi_partial_r})."
        )
        if support_from_aicc:
            reasons.append(f"ΔAICc = {delta_aicc:.2f} favorable au modèle étendu.")
        elif delta_aicc is not None:
            reasons.append(
                f"ΔAICc = {delta_aicc:.2f} (soutien AIC limité ou absent)."
            )
        return CriterionResult("Q3", Verdict.COMPATIBLE, reasons, details)

    # --- Cas d'équivalence / absence d'effet détectable ---
    inside_equivalence = abs_r < thresholds.equivalence_margin_r
    if inside_equivalence and conditional_p_value >= thresholds.alpha:
        reasons.append(
            f"|r_partiel| = {abs_r:.3f} < marge d'équivalence "
            f"({thresholds.equivalence_margin_r}) "
            f"et p = {conditional_p_value:.4f} ≥ α."
        )
        reasons.append(
            "Résultat compatible avec une absence d'effet au-delà de la marge "
            "d'équivalence. Sans analyse de puissance formelle préenregistrée, "
            "le verdict reste non concluant plutôt qu'une réfutation stricte."
        )
        return CriterionResult("Q3", Verdict.NON_CONCLUANT, reasons, details)

    # --- Autres cas ---
    reasons.append(
        f"p = {conditional_p_value:.4f}, |r_partiel| = {abs_r:.3f}. "
        "Les critères de soutien (p + SESOI) ne sont pas simultanément remplis."
    )
    if delta_aicc is not None:
        reasons.append(f"ΔAICc = {delta_aicc:.2f}.")

    return CriterionResult("Q3", Verdict.NON_CONCLUANT, reasons, details)


# ---------------------------------------------------------------------------
# DÉCISION GLOBALE
# ---------------------------------------------------------------------------

def overall_decision(
    q1: CriterionResult,
    q2: CriterionResult,
    q3: CriterionResult,
) -> OverallDecision:
    """
    Agrège les trois verdicts.

    Règle conservative :
        - INCOMPATIBLE si au moins une question est clairement incompatible
          et qu'aucune autre n'est en échec de protocole.
        - COMPATIBLE seulement si les trois sont compatibles.
        - NON_CONCLUANT dans tous les autres cas.
    """
    verdicts = [q1.verdict, q2.verdict, q3.verdict]

    if any(v == Verdict.PROTOCOLE_INVALIDE for v in verdicts):
        final = Verdict.PROTOCOLE_INVALIDE
        summary = (
            "Au moins un axe présente un protocole invalide. "
            "Les conclusions substantielles sont suspendues."
        )
    elif any(v == Verdict.INCOMPATIBLE for v in verdicts):
        final = Verdict.INCOMPATIBLE
        summary = (
            "Au moins un axe produit un résultat incompatible avec l'hypothèse "
            "sous les critères préenregistrés."
        )
    elif all(v == Verdict.COMPATIBLE for v in verdicts):
        final = Verdict.COMPATIBLE
        summary = (
            "Les trois axes sont compatibles avec l'hypothèse "
            "sous les critères préenregistrés."
        )
    else:
        final = Verdict.NON_CONCLUANT
        summary = (
            "Résultats mixtes ou insuffisants. "
            "Aucune réfutation ni confirmation robuste n'est possible à ce stade."
        )

    return OverallDecision(
        final_verdict=final,
        q1=q1,
        q2=q2,
        q3=q3,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# TESTS SYNTHÉTIQUES
# ---------------------------------------------------------------------------

class TestFalsificationCriteria(unittest.TestCase):

    def test_q1_compatible(self):
        res = decide_q1(
            empirical_p_value=0.01,
            n_trials=40,
            n_surrogates=2000,
            scale_invariance_error=1e-9,
            icc=0.75,
        )
        self.assertEqual(res.verdict, Verdict.COMPATIBLE)

    def test_q1_insufficient_trials(self):
        res = decide_q1(
            empirical_p_value=0.01,
            n_trials=10,
            n_surrogates=2000,
        )
        self.assertEqual(res.verdict, Verdict.NON_CONCLUANT)

    def test_q2_low_detection(self):
        res = decide_q2(
            detectable_proportion=0.50,
            boundary_radius_m=0.12,
            boundary_sd_m=0.01,
            radial_continuity_ok=True,
            n_repeats=8,
        )
        self.assertEqual(res.verdict, Verdict.INCOMPATIBLE)

    def test_q2_compatible(self):
        res = decide_q2(
            detectable_proportion=0.90,
            boundary_radius_m=0.15,
            boundary_sd_m=0.02,
            radial_continuity_ok=True,
            n_repeats=10,
        )
        self.assertEqual(res.verdict, Verdict.COMPATIBLE)

    def test_q3_compatible(self):
        res = decide_q3(
            partial_r=0.35,
            conditional_p_value=0.008,
            delta_aicc=-4.2,
            n_observations=45,
            n_permutations=10000,
        )
        self.assertEqual(res.verdict, Verdict.COMPATIBLE)

    def test_q3_equivalence_zone(self):
        res = decide_q3(
            partial_r=0.05,
            conditional_p_value=0.40,
            delta_aicc=1.5,
            n_observations=50,
            n_permutations=8000,
        )
        self.assertEqual(res.verdict, Verdict.NON_CONCLUANT)

    def test_overall_compatible(self):
        q1 = decide_q1(0.01, 40, 2000, 1e-9, 0.7)
        q2 = decide_q2(0.90, 0.15, 0.02, True, 10)
        q3 = decide_q3(0.32, 0.01, -3.5, 40, 10000)
        overall = overall_decision(q1, q2, q3)
        self.assertEqual(overall.final_verdict, Verdict.COMPATIBLE)

    def test_overall_incompatible(self):
        q1 = decide_q1(0.01, 40, 2000, 1e-9, 0.7)
        q2 = decide_q2(0.40, 0.15, 0.02, True, 10)  # détection trop faible
        q3 = decide_q3(0.32, 0.01, -3.5, 40, 10000)
        overall = overall_decision(q1, q2, q3)
        self.assertEqual(overall.final_verdict, Verdict.INCOMPATIBLE)


def run_tests() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestFalsificationCriteria)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


# ---------------------------------------------------------------------------
# DÉMONSTRATION
# ---------------------------------------------------------------------------

def demo() -> None:
    print("=" * 72)
    print("BIOFIELD MODEL — Démonstration des critères de falsification")
    print("=" * 72)

    q1 = decide_q1(
        empirical_p_value=0.012,
        n_trials=48,
        n_surrogates=5000,
        scale_invariance_error=3.2e-10,
        icc=0.68,
    )
    q2 = decide_q2(
        detectable_proportion=0.875,
        boundary_radius_m=0.142,
        boundary_sd_m=0.018,
        radial_continuity_ok=True,
        n_repeats=8,
    )
    q3 = decide_q3(
        partial_r=0.28,
        conditional_p_value=0.009,
        delta_aicc=-3.8,
        n_observations=52,
        n_permutations=10000,
    )

    overall = overall_decision(q1, q2, q3)

    for res in (q1, q2, q3):
        print(f"\n--- {res.question} ---")
        print(f"Verdict : {res.verdict.value}")
        for r in res.reasons:
            print(f"  • {r}")

    print("\n" + "=" * 72)
    print(f"VERDICT GLOBAL : {overall.final_verdict.value}")
    print(overall.summary)
    print("=" * 72)


if __name__ == "__main__":
    import sys
    success = run_tests()
    print()
    demo()
    sys.exit(0 if success else 1)
