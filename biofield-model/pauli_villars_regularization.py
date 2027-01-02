
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
MODULE: PAULI_VILLARS_REGULARIZATION

Intégrale euclidienne à une boucle, moment externe nul :

    I(m; Λ) = ∫ d⁴k/(2π)⁴  1/(k² + m²)²

Coupure ultraviolette nette, régularisation Pauli-Villars,
partie finie dimensionnelle MS-barre et soustraction à masse
de référence.

Portée : noyau scalaire euclidien logarithmiquement divergent.
Ce module ne constitue pas un calcul général de self-energy
ni un test d'invariance de jauge.
"""

import math
import numpy as np


# ============================================================
# 1. PARAMÈTRES
# ============================================================

DIM = 4
PREFACTOR = 1.0 / (16.0 * np.pi**2)

M_PHYS = 1.0
M_SUB = 2.0
M_REG = 50.0

CUTOFFS = (1e1, 1e2, 1e3, 1e4, 1e5)
REGULATOR_MASSES = (10.0, 50.0, 200.0, 1_000.0, 10_000.0)


# ============================================================
# 2. VALIDATION DES ENTRÉES
# ============================================================

class ValidationError(Exception):
    """Échec explicite d'un contrôle numérique ou analytique."""


def _mass(m):
    try:
        value = float(m)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("La masse doit être un réel positif.") from exc

    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"Masse strictement positive et finie requise : {m!r}"
        )

    return value


def _cutoff(lam):
    try:
        value = np.asarray(lam, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Coupure numérique invalide.") from exc

    if np.any(np.isnan(value)) or np.any(value < 0.0):
        raise ValueError("La coupure doit être positive ou nulle.")

    return value


def _out(value):
    return float(value) if np.ndim(value) == 0 else value


# ============================================================
# 3. INTÉGRALE ANALYTIQUE À COUPURE
# ============================================================

def _bracket(m, lam):
    """
    Calcule :

        ln(1 + Λ²/m²) - Λ²/(Λ² + m²)

    Sans former Λ².

    Développement stable pour u petit :

        -ln(1-u)-u = Σ(u^n/n), n >= 2

    avec u = Λ²/(Λ²+m²).
    """
    h = np.hypot(lam, m)
    finite = np.isfinite(lam)

    r = np.divide(
        lam,
        h,
        out=np.ones_like(h),
        where=finite
    )

    u = r * r

    direct = 2.0 * (np.log(h) - math.log(m)) - u

    series = sum(
        u**n / n
        for n in range(2, 12)
    )

    return np.where(u < 1e-2, series, direct)


def exact_cutoff_integral(m, lambda_cutoff):
    """
    Intégrale brute :

        I(m; Λ) = 1/(16π²)
        * [ln(1+Λ²/m²) - Λ²/(Λ²+m²)]

    Λ = inf donne +inf.
    """
    m = _mass(m)
    lam = _cutoff(lambda_cutoff)

    return _out(PREFACTOR * _bracket(m, lam))


# ============================================================
# 4. PAULI-VILLARS
# ============================================================

def exact_pv_integral(m, big_m, lambda_cutoff=np.inf):
    """
    Régularisation de la boucle entière :

        I_PV(m,M;Λ) = I(m;Λ) - I(M;Λ)

    Limite :

        I_PV(m,M;inf) = ln(M²/m²)/(16π²)

    Fonctionne avec des tableaux de coupures contenant inf.
    """
    m = _mass(m)
    big_m = _mass(big_m)
    lam = _cutoff(lambda_cutoff)

    finite = np.isfinite(lam)
    safe = np.where(finite, lam, 0.0)

    diff = _bracket(m, safe) - _bracket(big_m, safe)

    limit = 2.0 * (
        math.log(big_m) - math.log(m)
    )

    result = PREFACTOR * np.where(finite, diff, limit)

    return _out(result)


# ============================================================
# 5. SOUSTRACTION À MASSE DE RÉFÉRENCE
# ============================================================

def exact_renormalized_subtraction(m, m0):
    """
    Soustraction à masse de référence :

        I_ren(m;m0) = ln(m0²/m²)/(16π²)

    Aucune condition on-shell n'est supposée.
    """
    m = _mass(m)
    m0 = _mass(m0)

    return PREFACTOR * 2.0 * (
        math.log(m0) - math.log(m)
    )


def exact_finite_cutoff_subtraction(m, m0, cutoff):
    """
    Soustraction directe à coupure finie :

        I(m;Λ) - I(m0;Λ)

    Identique à la différence des deux intégrales PV,
    indépendamment de la masse M du régulateur.
    """
    return (
        exact_cutoff_integral(m, cutoff)
        - exact_cutoff_integral(m0, cutoff)
    )


# ============================================================
# 6. RÉGULARISATION DIMENSIONNELLE
# ============================================================

def exact_dim_reg_subtracted(m, mu):
    """
    Partie finie MS-barre, avec la convention retenue :

        I_MSbar = ln(μ²/m²)/(16π²)
    """
    m = _mass(m)
    mu = _mass(mu)

    return PREFACTOR * 2.0 * (
        math.log(mu) - math.log(m)
    )


def dim_reg_at_eps(m, mu, eps):
    """
    Expression fermée en d = 4 - 2ε :

        [exp(γε) Γ(ε) (μ/m)^(2ε) - 1/ε]/(16π²)

    Convention d'échelle absorbant le facteur 4π.

    La fonction évalue cette expression sous la forme
    numériquement stable :

        expm1(γε + ln Γ(1+ε) + 2ε ln(μ/m))/ε
    """
    m = _mass(m)
    mu = _mass(mu)

    try:
        eps = float(eps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("epsilon doit être un réel positif.") from exc

    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("epsilon doit être positif et fini.")

    expo = (
        np.euler_gamma * eps
        + math.lgamma(1.0 + eps)
        + 2.0 * eps * (math.log(mu) - math.log(m))
    )

    try:
        result = PREFACTOR * math.expm1(expo) / eps
    except OverflowError as exc:
        raise ValueError("Expression dimensionnelle hors domaine numérique.") from exc

    if not math.isfinite(result):
        raise ValueError("Résultat dimensionnel non fini.")

    return result


# ============================================================
# 7. QUADRATURE LOGARITHMIQUE INDÉPENDANTE
# ============================================================

_trapezoid = getattr(np, "trapezoid", None)

if _trapezoid is None:
    _trapezoid = np.trapz


def _quadrature(shifts_signs, s_hi, n_points=400_001):
    """
    Variable :

        s = ln(x/m²)

    Chaque terme :

        x dx/(x+M²)²

    devient :

        ds / (1 + exp(ln(M²/m²)-s))²

    Intégration trapézoïdale sur une maille logarithmique.
    """
    if not isinstance(n_points, int) or n_points < 1001:
        raise ValueError("n_points doit être un entier >= 1001.")

    if not math.isfinite(s_hi):
        raise ValueError("Borne supérieure logarithmique invalide.")

    s_lo = min(0.0, s_hi) - 40.0

    s = np.linspace(s_lo, s_hi, n_points)

    y = np.zeros_like(s)

    for shift, sign in shifts_signs:
        y += sign * np.exp(
            -2.0 * np.logaddexp(0.0, shift - s)
        )

    result = PREFACTOR * float(_trapezoid(y, s))

    if not math.isfinite(result):
        raise ValidationError("Quadrature : résultat non fini.")

    return result


def _s_max(m, lam):
    m = _mass(m)

    try:
        lam = float(lam)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Coupure invalide pour la quadrature.") from exc

    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError("La quadrature exige 0 < Λ < inf.")

    return 2.0 * (math.log(lam) - math.log(m))


def loop_bare_numeric(m, lambda_cutoff, n_points=400_001):
    m = _mass(m)

    return _quadrature(
        [(0.0, 1)],
        _s_max(m, lambda_cutoff),
        n_points
    )


def loop_pv_numeric(m, big_m, lambda_cutoff, n_points=400_001):
    m = _mass(m)
    big_m = _mass(big_m)

    shift = 2.0 * (
        math.log(big_m) - math.log(m)
    )

    return _quadrature(
        [(0.0, 1), (shift, -1)],
        _s_max(m, lambda_cutoff),
        n_points
    )


# ============================================================
# 8. TESTS EXPLICITES
# ============================================================

def check(name, value, ref, rtol=0.0, atol=0.0):
    """
    Comparaison explicite : active même avec python -O.
    """
    value = float(value)
    ref = float(ref)

    if not math.isclose(
        value,
        ref,
        rel_tol=rtol,
        abs_tol=atol
    ):
        raise ValidationError(
            f"{name} : obtenu {value!r}, attendu {ref!r}"
        )


def check_invalid_inputs():
    invalid_masses = (0.0, -1.0, np.inf, np.nan)

    for m in invalid_masses:
        try:
            exact_cutoff_integral(m, 10.0)
        except ValueError:
            continue

        raise ValidationError(
            f"Masse invalide acceptée : {m!r}"
        )

    for lam in (-1.0, np.nan, -np.inf):
        try:
            exact_cutoff_integral(1.0, lam)
        except ValueError:
            continue

        raise ValidationError(
            f"Coupure invalide acceptée : {lam!r}"
        )

    for eps in (0.0, -0.1, np.inf, np.nan):
        try:
            dim_reg_at_eps(1.0, 2.0, eps)
        except ValueError:
            continue

        raise ValidationError(
            f"epsilon invalide accepté : {eps!r}"
        )


def run_tests():
    # --------------------------------------------------------
    # A. Quadrature contre formule analytique
    # --------------------------------------------------------

    cases = [
        (1.2, 5e3),
        (1e-8, 10.0),
        (1.0, 1e-4),
        (1e3, 10.0),
    ]

    for m, lam in cases:
        check(
            "Quadrature nue",
            loop_bare_numeric(m, lam),
            exact_cutoff_integral(m, lam),
            rtol=1e-6
        )

    check(
        "Quadrature PV",
        loop_pv_numeric(1.2, 120.0, 5e3),
        exact_pv_integral(1.2, 120.0, 5e3),
        rtol=1e-6
    )

    # --------------------------------------------------------
    # B. Convergence de la résolution numérique
    # --------------------------------------------------------

    q1 = loop_bare_numeric(1.2, 5e3, 200_001)
    q2 = loop_bare_numeric(1.2, 5e3, 400_001)

    check(
        "Convergence quadrature",
        q1,
        q2,
        rtol=2e-7
    )

    # --------------------------------------------------------
    # C. Infini et très grandes coupures
    # --------------------------------------------------------

    check(
        "I(inf)",
        exact_cutoff_integral(1.0, np.inf),
        math.inf
    )

    arr = exact_pv_integral(
        1.0,
        50.0,
        np.array([10.0, 1e200, np.inf])
    )

    if not np.all(np.isfinite(arr)):
        raise ValidationError(
            f"Tableau PV non fini : {arr}"
        )

    check(
        "Grande coupure",
        arr[1],
        arr[2],
        rtol=1e-12
    )

    # --------------------------------------------------------
    # D. Identité exacte d'annulation du régulateur
    # --------------------------------------------------------

    for m, m0 in [
        (1.0, 2.0),
        (1.2, 2.4),
        (0.5, 3.0),
    ]:
        for lam in (10.0, 100.0, 1000.0):
            bare_difference = exact_finite_cutoff_subtraction(
                m, m0, lam
            )

            for regulator in (10.0, 100.0, 1e4):
                pv_difference = (
                    exact_pv_integral(m, regulator, lam)
                    - exact_pv_integral(m0, regulator, lam)
                )

                check(
                    "Annulation exacte du régulateur",
                    pv_difference,
                    bare_difference,
                    rtol=2e-11,
                    atol=2e-14
                )

    # --------------------------------------------------------
    # E. Indépendance de M et limite renormalisée
    # --------------------------------------------------------

    m, m0 = 1.0, 2.0

    target = exact_renormalized_subtraction(m, m0)

    for lam in (100.0, 1000.0):
        values = [
            exact_pv_integral(m, M, lam)
            - exact_pv_integral(m0, M, lam)
            for M in (10.0, 1e4)
        ]

        check(
            "Indépendance de M",
            values[0],
            values[1],
            rtol=1e-10,
            atol=2e-14
        )

        law = (
            PREFACTOR
            * 2.0
            * (m**2 - m0**2)
            / lam**2
        )

        check(
            "Loi asymptotique 1/Lambda²",
            values[0] - target,
            law,
            rtol=1e-2
        )

    # --------------------------------------------------------
    # F. Régularisation dimensionnelle
    # --------------------------------------------------------

    m, mu = 1.2, 120.0

    check(
        "MS-barre à epsilon fini",
        dim_reg_at_eps(m, mu, 1e-7),
        exact_dim_reg_subtracted(m, mu),
        rtol=1e-5
    )

    # --------------------------------------------------------
    # G. Validation des entrées
    # --------------------------------------------------------

    check_invalid_inputs()

    return True


# ============================================================
# 9. RAPPORT
# ============================================================

def main():
    print("=" * 68)
    print("PAULI-VILLARS REGULARIZATION")
    print("EUCLIDEAN ONE-LOOP SCALAR INTEGRAL")
    print("=" * 68)

    print("\nPARAMÈTRES")
    print("Dimension :", DIM)
    print("Préfacteur :", f"{PREFACTOR:.10e}")
    print("Masse physique :", M_PHYS)
    print("Masse de référence :", M_SUB)
    print("Masse régulateur :", M_REG)

    print("\nCOMPORTEMENT UV")
    print(
        f"{'Lambda':>10} | {'Nue':>12} | "
        f"{'PV numérique':>14} | {'PV analytique':>14}"
    )
    print("-" * 62)

    for lam in CUTOFFS:
        bare = exact_cutoff_integral(M_PHYS, lam)

        pv_num = loop_pv_numeric(
            M_PHYS, M_REG, lam
        )

        pv_exact = exact_pv_integral(
            M_PHYS, M_REG, lam
        )

        print(
            f"{lam:10.0e} | {bare:12.7f} | "
            f"{pv_num:14.9f} | {pv_exact:14.9f}"
        )

    print("\nSOUSTRACTION À MASSE DE RÉFÉRENCE")

    target = exact_renormalized_subtraction(
        M_PHYS, M_SUB
    )

    print(
        "Valeur cible ln(m0²/m²)/(16π²) :",
        f"{target:.12f}"
    )

    for M in REGULATOR_MASSES:
        value = (
            exact_pv_integral(M_PHYS, M, np.inf)
            - exact_pv_integral(M_SUB, M, np.inf)
        )

        print(
            f"M = {M:10.1f} | "
            f"I_ren = {value:.12f} | "
            f"écart = {abs(value-target):.3e}"
        )

    print("\nRÉGULARISATION DIMENSIONNELLE")

    dim_value = dim_reg_at_eps(
        M_PHYS, M_REG, 1e-7
    )

    ms_value = exact_dim_reg_subtracted(
        M_PHYS, M_REG
    )

    print("Convention : d = 4 - 2 epsilon")
    print("epsilon = 1e-7")
    print(f"Expression à epsilon fini : {dim_value:.12f}")
    print(f"Partie finie MS-barre     : {ms_value:.12f}")

    print("\nVALIDATION")

    run_tests()

    print("Tous les contrôles ont réussi.")
    print("=" * 68)


if __name__ == "__main__":
    main()
