
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HOLO-RESOLUTION — ETAPE 4
Robustesse de la geometrie de Fisher aux correlations neuronales.

Axiomes Base Labs
Auteur : Xioranne Lessard
Statut : Recherche mathematique exploratoire

Fichier autonome :
    holo_step4_correlations.py

Modeles :
    P0  : Poisson independant
    G0  : Gaussien independant
    Grho: Gaussien avec correlations equicorrelees

Sorties :
    holo_step4_results/
        01_invariants_vs_rho.png
        02_ellipses_discrimination.png
        03_seuils_directionnels_2afc.png
        04_convergence_locale.png
        rapport_validation.txt

Dependances :
    numpy
    scipy
    matplotlib

IMPORTANT :
- P0 et G0 ont la meme metrique de Fisher au point de reference.
- Cette identite n'est pas imposee hors de ce point.
- Les performances Monte-Carlo Poisson et gaussiennes
  sont evaluees separement.
- Les resultats sont des simulations, pas des mesures biologiques.
"""

from pathlib import Path
import sys
import traceback

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.special import ndtr, ndtri


# ============================================================
# 1. CONFIGURATION GENERALE
# ============================================================

SEED = 20261216

N = 16

Q_STAR = np.array([0.35, -0.25], dtype=float)

N_TRIALS = 20000

RHO_MIN = -0.06
RHO_MAX = 0.80
N_RHO = 87

RHO_MC = [0.0, 0.1, 0.3, 0.6]

P_CORRECT_TARGET = 0.75

DELTA_MC = np.array([0.05, 0.03], dtype=float)

OUTPUT_DIR = Path("holo_step4_results")

TOL_SPECTRAL = 1e-12
TOL_INVERSE = 1e-11
TOL_P0_G0 = 1e-14
TOL_LOCAL = 1e-5

EPS = 1e-12

rng = np.random.default_rng(SEED)

REPORT = []


def log(message=""):
    print(message)
    REPORT.append(str(message))


# ============================================================
# 2. CONSTRUCTION DE LA POPULATION
# ============================================================

def build_population(n):
    """
    Construit une population deterministe de champs recepteurs.

    Chaque unite possede :
        - une position preferee ;
        - une amplitude ;
        - une activite de base ;
        - une matrice de largeur et orientation.
    """

    if n != 16:
        raise ValueError(
            "La premiere version utilise exactement N=16."
        )

    positions = [-2.0, -0.7, 0.7, 2.0]

    centers = np.array(
        [(x, y) for y in positions for x in positions],
        dtype=float
    )

    params = []

    for i, center in enumerate(centers):

        angle = (i % 8) * np.pi / 8.0

        sx = 0.72 + 0.035 * (i % 4)
        sy = 0.95 + 0.025 * (i % 3)

        rotation = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle),  np.cos(angle)]
        ])

        covariance_rf = (
            rotation
            @ np.diag([sx**2, sy**2])
            @ rotation.T
        )

        inverse_rf = np.linalg.inv(covariance_rf)

        params.append({
            "center": center,
            "amplitude": 8.0 + 0.3 * (i % 5),
            "baseline": 0.5 + 0.05 * (i % 3),
            "inverse_rf": inverse_rf
        })

    return params


PARAMS = build_population(N)


# ============================================================
# 3. FONCTIONS DE REPONSE ET JACOBIEN
# ============================================================

def tuning_curves(q, params=PARAMS):
    """
    Calcule :
        mu(q) : vecteur des moyennes
        J(q)  : jacobien N x 2

    mu_i(q) = b_i + a_i exp[-1/2 d_i.T S_i^-1 d_i]
    """

    q = np.asarray(q, dtype=float)

    mu = np.zeros(N, dtype=float)
    jacobian = np.zeros((N, 2), dtype=float)

    for i, p in enumerate(params):

        d = q - p["center"]
        inv_rf = p["inverse_rf"]

        exponent = -0.5 * d @ inv_rf @ d

        response = p["amplitude"] * np.exp(exponent)

        mu[i] = p["baseline"] + response

        jacobian[i] = -response * (inv_rf @ d)

    if np.any(mu <= 0):
        raise ValueError("Une moyenne de reponse est non positive.")

    return mu, jacobian


# ============================================================
# 4. COVARIANCE EQUICORRELEE
# ============================================================

def build_correlation_matrix(rho, n=N):
    """
    C_rho = (1-rho) I + rho 11.T
    """

    lower = -1.0 / (n - 1)

    if not lower < rho < 1.0:
        raise ValueError(
            f"rho={rho} hors domaine admissible "
            f"({lower}, 1)."
        )

    return (
        (1.0 - rho) * np.eye(n)
        + rho * np.ones((n, n))
    )


def build_covariance(q_reference, rho):
    """
    Les variances marginales sont fixees au point q_reference :

        sigma_i^2 = mu_i(q_reference)

    Sigma_rho = D C_rho D
    """

    mu_reference, _ = tuning_curves(q_reference)

    sigma = np.sqrt(mu_reference)

    D = np.diag(sigma)

    C = build_correlation_matrix(rho)

    covariance = D @ C @ D

    # Verification stricte par Cholesky.
    np.linalg.cholesky(covariance)

    inverse = np.linalg.inv(covariance)

    return {
        "mu_reference": mu_reference,
        "sigma": sigma,
        "D": D,
        "C": C,
        "covariance": covariance,
        "inverse": inverse
    }


# ============================================================
# 5. METRIQUE DE FISHER
# ============================================================

def fisher_poisson(q):
    """
    Fisher du modele Poisson independant :

        g_ab = sum_i d_a(mu_i) d_b(mu_i) / mu_i
    """

    mu, J = tuning_curves(q)

    return J.T @ (J / mu[:, None])


def fisher_gaussian(J, covariance_inverse):
    """
    Fisher gaussien a covariance constante :

        g = J.T Sigma^-1 J
    """

    return J.T @ covariance_inverse @ J


def fisher_invariants(g):
    """
    Invariants de la metrique 2D.
    """

    g = 0.5 * (g + g.T)

    eigenvalues = np.linalg.eigvalsh(g)

    eigen_min = float(eigenvalues[0])
    eigen_max = float(eigenvalues[1])

    determinant = float(np.linalg.det(g))
    trace = float(np.trace(g))

    if eigen_min > EPS:
        anisotropy = eigen_max / eigen_min
    else:
        anisotropy = np.inf

    return {
        "det": determinant,
        "trace": trace,
        "lambda_min": eigen_min,
        "lambda_max": eigen_max,
        "anisotropy": anisotropy
    }


# ============================================================
# 6. INVERSE ANALYTIQUE
# ============================================================

def analytic_inverse_correlation(rho, n=N):
    """
    Sherman-Morrison :

    C^-1 = 1/(1-rho) *
        [ I - rho/(1+(N-1)rho) 11.T ]
    """

    C_inverse = (
        np.eye(n)
        - (rho / (1.0 + (n - 1) * rho))
        * np.ones((n, n))
    ) / (1.0 - rho)

    return C_inverse


def analytic_inverse_covariance(sigma, rho):
    """
    Sigma^-1 = D^-1 C^-1 D^-1
    """

    inverse_sigma = 1.0 / sigma

    C_inverse = analytic_inverse_correlation(rho)

    return (
        inverse_sigma[:, None]
        * C_inverse
        * inverse_sigma[None, :]
    )


# ============================================================
# 7. DISCRIMINABILITE GAUSSIENNE
# ============================================================

def direct_dprime_gaussian(q_minus, q_plus, covariance_inverse):
    """
    Deux distributions gaussiennes de covariance commune :

    d'^2 = (mu_plus-mu_minus).T
           Sigma^-1
           (mu_plus-mu_minus)
    """

    mu_minus, _ = tuning_curves(q_minus)
    mu_plus, _ = tuning_curves(q_plus)

    delta_mu = mu_plus - mu_minus

    d2 = delta_mu @ covariance_inverse @ delta_mu

    return float(np.sqrt(max(d2, 0.0)))


def local_dprime_squared(delta_q, fisher):
    delta_q = np.asarray(delta_q, dtype=float)

    return float(delta_q @ fisher @ delta_q)


# ============================================================
# 8. SEUIL DIRECTIONNEL 2AFC
# ============================================================

def dprime_from_2afc(p_correct):
    if not 0.5 < p_correct < 1.0:
        raise ValueError("P_correct doit etre entre 0.5 et 1.")

    return float(np.sqrt(2.0) * ndtri(p_correct))


DPRIME_TARGET = dprime_from_2afc(P_CORRECT_TARGET)


def directional_threshold(fisher, angles, dprime_target):
    """
    delta_alpha(psi) =
        d'_alpha / sqrt(e.T g e)
    """

    thresholds = []

    for psi in angles:

        direction = np.array([
            np.cos(psi),
            np.sin(psi)
        ])

        sensitivity = direction @ fisher @ direction

        if sensitivity <= 0:
            thresholds.append(np.inf)
        else:
            thresholds.append(
                dprime_target / np.sqrt(sensitivity)
            )

    return np.asarray(thresholds)


# ============================================================
# 9. MONTE-CARLO 2AFC : POISSON
# ============================================================

def monte_carlo_2afc_poisson(
    q_minus,
    q_plus,
    n_trials=N_TRIALS
):
    """
    Deux intervalles :
        A contient q_minus
        B contient q_plus

    Le decodeur compare les deux ordres possibles.

    Log-vraisemblance :

        L = sum_i (A_i-B_i) log(mu_minus/mu_plus)

    La decision correcte correspond a L > 0.
    """

    mu_minus, _ = tuning_curves(q_minus)
    mu_plus, _ = tuning_curves(q_plus)

    A = rng.poisson(
        mu_minus,
        size=(n_trials, N)
    )

    B = rng.poisson(
        mu_plus,
        size=(n_trials, N)
    )

    log_ratio = np.log(mu_minus / mu_plus)

    likelihood_difference = np.sum(
        (A - B) * log_ratio[None, :],
        axis=1
    )

    correct = likelihood_difference > 0

    p_correct = float(np.mean(correct))

    standard_error = np.sqrt(
        p_correct * (1.0 - p_correct) / n_trials
    )

    return {
        "p_correct": p_correct,
        "standard_error": float(standard_error),
        "trials": n_trials
    }


# ============================================================
# 10. MONTE-CARLO 2AFC : GAUSSIEN
# ============================================================

def monte_carlo_2afc_gaussian(
    q_minus,
    q_plus,
    covariance,
    covariance_inverse,
    n_trials=N_TRIALS
):
    """
    Decodeur optimal pour deux distributions gaussiennes
    de covariance commune.

    L'ordre correct est :
        A ~ N(mu_minus, Sigma)
        B ~ N(mu_plus, Sigma)

    Le rapport de vraisemblance compare :
        (minus, plus)
    a :
        (plus, minus)
    """

    mu_minus, _ = tuning_curves(q_minus)
    mu_plus, _ = tuning_curves(q_plus)

    A = rng.multivariate_normal(
        mu_minus,
        covariance,
        size=n_trials
    )

    B = rng.multivariate_normal(
        mu_plus,
        covariance,
        size=n_trials
    )

    difference = mu_plus - mu_minus

    # Le score optimal est proportionnel a :
    # (B-A).T Sigma^-1 (mu_plus-mu_minus)
    score = (B - A) @ covariance_inverse @ difference

    correct = score > 0

    p_correct = float(np.mean(correct))

    standard_error = np.sqrt(
        p_correct * (1.0 - p_correct) / n_trials
    )

    dprime = direct_dprime_gaussian(
        q_minus,
        q_plus,
        covariance_inverse
    )

    theoretical = float(ndtr(dprime / np.sqrt(2.0)))

    return {
        "p_correct": p_correct,
        "standard_error": float(standard_error),
        "p_theoretical": theoretical,
        "dprime": dprime,
        "trials": n_trials
    }


# ============================================================
# 11. TESTS MATHEMATIQUES
# ============================================================

def run_tests():
    log()
    log("=" * 68)
    log("TESTS MATHEMATIQUES")
    log("=" * 68)

    # Test spectral
    rho_test = 0.3

    C = build_correlation_matrix(rho_test)

    eigenvalues = np.linalg.eigvalsh(C)

    expected = np.array([
        1.0 - rho_test
    ] * (N - 1) + [
        1.0 + (N - 1) * rho_test
    ])

    spectral_error = np.max(
        np.abs(eigenvalues - expected)
    )

    assert spectral_error < TOL_SPECTRAL

    log(
        f"[OK] Spectre C_rho : erreur = "
        f"{spectral_error:.3e}"
    )

    # Test inversion
    covariance_data = build_covariance(
        Q_STAR,
        rho_test
    )

    covariance = covariance_data["covariance"]

    inverse_numeric = np.linalg.inv(covariance)

    inverse_analytic = analytic_inverse_covariance(
        covariance_data["sigma"],
        rho_test
    )

    inverse_error = np.linalg.norm(
        inverse_analytic @ covariance - np.eye(N),
        ord=np.inf
    )

    inverse_formula_error = np.linalg.norm(
        inverse_numeric - inverse_analytic,
        ord=np.inf
    )

    assert inverse_error < TOL_INVERSE

    log(
        f"[OK] Inversion analytique : "
        f"erreur = {inverse_error:.3e}"
    )

    log(
        f"[OK] Inversion numerique/analytique : "
        f"erreur = {inverse_formula_error:.3e}"
    )

    # Identite P0 = G0
    fisher_p0 = fisher_poisson(Q_STAR)

    covariance_g0 = build_covariance(
        Q_STAR,
        0.0
    )

    _, J = tuning_curves(Q_STAR)

    fisher_g0 = fisher_gaussian(
        J,
        covariance_g0["inverse"]
    )

    p0_g0_error = np.linalg.norm(
        fisher_p0 - fisher_g0,
        ord=np.inf
    )

    assert p0_g0_error < TOL_P0_G0

    log(
        f"[OK] Identite P0 = G0 au point de reference : "
        f"erreur = {p0_g0_error:.3e}"
    )

    # Convergence locale
    delta = np.array([1e-4, -0.6e-4])

    q_minus = Q_STAR - delta / 2.0
    q_plus = Q_STAR + delta / 2.0

    d2_direct = (
        direct_dprime_gaussian(
            q_minus,
            q_plus,
            covariance_g0["inverse"]
        ) ** 2
    )

    d2_local = local_dprime_squared(
        delta,
        fisher_g0
    )

    local_error = abs(d2_direct / d2_local - 1.0)

    assert local_error < TOL_LOCAL

    log(
        f"[OK] Convergence locale : "
        f"erreur relative = {local_error:.3e}"
    )

    # Positivite des matrices sur la plage
    rho_values = np.linspace(
        RHO_MIN,
        RHO_MAX,
        N_RHO
    )

    min_eigenvalue = np.inf

    for rho in rho_values:

        C_rho = build_correlation_matrix(rho)

        eigen_min = np.min(
            np.linalg.eigvalsh(C_rho)
        )

        min_eigenvalue = min(
            min_eigenvalue,
            eigen_min
        )

        np.linalg.cholesky(C_rho)

    assert min_eigenvalue > 0

    log(
        f"[OK] Positivite des covariances : "
        f"lambda_min minimal = {min_eigenvalue:.6e}"
    )

    log()
    log("TOUS LES TESTS MATHEMATIQUES SONT PASSES.")


# ============================================================
# 12. CALCUL DES INVARIANTS EN FONCTION DE RHO
# ============================================================

def calculate_rho_sweep():
    rho_values = np.linspace(
        RHO_MIN,
        RHO_MAX,
        N_RHO
    )

    _, J = tuning_curves(Q_STAR)

    results = {
        "rho": [],
        "det": [],
        "trace": [],
        "lambda_min": [],
        "lambda_max": [],
        "anisotropy": []
    }

    for rho in rho_values:

        data = build_covariance(Q_STAR, rho)

        fisher = fisher_gaussian(
            J,
            data["inverse"]
        )

        inv = fisher_invariants(fisher)

        for key in results:
            if key == "rho":
                results[key].append(rho)
            else:
                results[key].append(inv[key])

    return {
        key: np.asarray(value)
        for key, value in results.items()
    }


# ============================================================
# 13. GRAPHIQUE 1 : INVARIANTS VS RHO
# ============================================================

def plot_invariants(results):

    rho = results["rho"]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9)
    )

    axes[0, 0].plot(
        rho,
        results["det"]
    )
    axes[0, 0].set_title("Determinant de Fisher")
    axes[0, 0].set_ylabel("det(gF)")
    axes[0, 0].set_xlabel("Correlation rho")
    axes[0, 0].grid(True)

    axes[0, 1].plot(
        rho,
        results["lambda_min"],
        label="lambda_min"
    )

    axes[0, 1].plot(
        rho,
        results["lambda_max"],
        label="lambda_max"
    )

    axes[0, 1].set_title("Valeurs propres")
    axes[0, 1].set_xlabel("Correlation rho")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].plot(
        rho,
        results["trace"]
    )

    axes[1, 0].set_title("Trace de Fisher")
    axes[1, 0].set_xlabel("Correlation rho")
    axes[1, 0].grid(True)

    axes[1, 1].plot(
        rho,
        results["anisotropy"]
    )

    axes[1, 1].set_title("Rapport d'anisotropie")
    axes[1, 1].set_xlabel("Correlation rho")
    axes[1, 1].grid(True)

    fig.suptitle(
        "HOLO-RESOLUTION — Invariants de Fisher",
        fontsize=14
    )

    fig.tight_layout()

    path = OUTPUT_DIR / "01_invariants_vs_rho.png"

    fig.savefig(path, dpi=180)
    plt.close(fig)

    log(f"[PNG] {path}")


# ============================================================
# 14. GRAPHIQUE 2 : ELLIPSES DE DISCRIMINATION
# ============================================================

def plot_discrimination_ellipses():

    _, J = tuning_curves(Q_STAR)

    rho_values = [0.0, 0.1, 0.3, 0.6]

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        500
    )

    circle = np.vstack([
        np.cos(angles),
        np.sin(angles)
    ])

    fig, ax = plt.subplots(figsize=(9, 8))

    for rho in rho_values:

        data = build_covariance(Q_STAR, rho)

        fisher = fisher_gaussian(
            J,
            data["inverse"]
        )

        eigenvalues, eigenvectors = np.linalg.eigh(fisher)

        if np.min(eigenvalues) <= 0:
            continue

        transform = (
            eigenvectors
            @ np.diag(1.0 / np.sqrt(eigenvalues))
        )

        ellipse = transform @ circle

        ax.plot(
            ellipse[0],
            ellipse[1],
            label=f"rho={rho:.2f}"
        )

    ax.set_title(
        "Ellipses locales de discrimination : d'=1"
    )

    ax.set_xlabel("Delta x")
    ax.set_ylabel("Delta y")

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    path = OUTPUT_DIR / "02_ellipses_discrimination.png"

    fig.savefig(path, dpi=180)
    plt.close(fig)

    log(f"[PNG] {path}")


# ============================================================
# 15. GRAPHIQUE 3 : SEUILS DIRECTIONNELS 2AFC
# ============================================================

def plot_directional_thresholds():

    _, J = tuning_curves(Q_STAR)

    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        361
    )

    rho_values = [0.0, 0.1, 0.3, 0.6]

    fig, ax = plt.subplots(figsize=(10, 6))

    for rho in rho_values:

        data = build_covariance(Q_STAR, rho)

        fisher = fisher_gaussian(
            J,
            data["inverse"]
        )

        thresholds = directional_threshold(
            fisher,
            angles,
            DPRIME_TARGET
        )

        ax.plot(
            np.degrees(angles),
            thresholds,
            label=f"rho={rho:.2f}"
        )

    ax.set_title(
        "Seuil directionnel 2AFC "
        f"(Pcorrect={P_CORRECT_TARGET:.2f})"
    )

    ax.set_xlabel("Direction psi (degres)")
    ax.set_ylabel("Separation seuil (degres visuels)")

    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    path = OUTPUT_DIR / "03_seuils_directionnels_2afc.png"

    fig.savefig(path, dpi=180)
    plt.close(fig)

    log(f"[PNG] {path}")


# ============================================================
# 16. GRAPHIQUE 4 : CONVERGENCE LOCALE
# ============================================================

def plot_local_convergence():

    rho_values = [0.0, 0.3, 0.6]

    distances = np.logspace(
        -4,
        -0.5,
        50
    )

    direction = np.array([1.0, 0.6])
    direction /= np.linalg.norm(direction)

    fig, ax = plt.subplots(figsize=(10, 6))

    for rho in rho_values:

        data = build_covariance(Q_STAR, rho)

        _, J = tuning_curves(Q_STAR)

        fisher = fisher_gaussian(
            J,
            data["inverse"]
        )

        errors = []

        for distance in distances:

            delta = distance * direction

            q_minus = Q_STAR - delta / 2.0
            q_plus = Q_STAR + delta / 2.0

            d2_direct = (
                direct_dprime_gaussian(
                    q_minus,
                    q_plus,
                    data["inverse"]
                ) ** 2
            )

            d2_local = local_dprime_squared(
                delta,
                fisher
            )

            relative_error = abs(
                d2_direct / d2_local - 1.0
            )

            errors.append(relative_error)

        ax.loglog(
            distances,
            errors,
            label=f"rho={rho:.2f}"
        )

    ax.set_title(
        "Convergence de Fisher vers la discriminabilite directe"
    )

    ax.set_xlabel("Norme de Delta q")
    ax.set_ylabel("Erreur relative")

    ax.grid(True, which="both")
    ax.legend()

    fig.tight_layout()

    path = OUTPUT_DIR / "04_convergence_locale.png"

    fig.savefig(path, dpi=180)
    plt.close(fig)

    log(f"[PNG] {path}")


# ============================================================
# 17. MONTE-CARLO 2AFC
# ============================================================

def run_monte_carlo():

    log()
    log("=" * 68)
    log("SIMULATIONS MONTE-CARLO 2AFC")
    log("=" * 68)

    q_minus = Q_STAR - DELTA_MC / 2.0
    q_plus = Q_STAR + DELTA_MC / 2.0

    log(f"Nombre d'essais par condition : {N_TRIALS}")
    log(f"Delta q : {DELTA_MC.tolist()}")

    log()
    log("MODELE P0 — POISSON INDEPENDANT")

    poisson_result = monte_carlo_2afc_poisson(
        q_minus,
        q_plus
    )

    log(
        f"Pcorrect = {poisson_result['p_correct']:.6f} "
        f"+/- {poisson_result['standard_error']:.6f}"
    )

    log()
    log("MODELES GAUSSIENS")

    _, J = tuning_curves(Q_STAR)

    for rho in RHO_MC:

        data = build_covariance(Q_STAR, rho)

        result = monte_carlo_2afc_gaussian(
            q_minus,
            q_plus,
            data["covariance"],
            data["inverse"]
        )

        log(
            f"rho={rho:.2f} | "
            f"d'={result['dprime']:.6f} | "
            f"Pcorrect MC={result['p_correct']:.6f} "
            f"+/- {result['standard_error']:.6f} | "
            f"Pcorrect theorique={result['p_theoretical']:.6f}"
        )

    return poisson_result


# ============================================================
# 18. TABLEAU DE SYNTHESE
# ============================================================

def print_summary(results):

    log()
    log("=" * 68)
    log("SYNTHESE NUMERIQUE")
    log("=" * 68)

    log(
        f"{'rho':>8} "
        f"{'det(gF)':>14} "
        f"{'lambda_min':>14} "
        f"{'lambda_max':>14} "
        f"{'anisotropie':>14}"
    )

    _, J = tuning_curves(Q_STAR)

    for rho in [0.0, 0.1, 0.3, 0.6]:

        data = build_covariance(Q_STAR, rho)

        fisher = fisher_gaussian(
            J,
            data["inverse"]
        )

        inv = fisher_invariants(fisher)

        log(
            f"{rho:8.3f} "
            f"{inv['det']:14.6e} "
            f"{inv['lambda_min']:14.6e} "
            f"{inv['lambda_max']:14.6e} "
            f"{inv['anisotropy']:14.6f}"
        )


# ============================================================
# 19. RAPPORT FINAL
# ============================================================

def write_report():

    path = OUTPUT_DIR / "rapport_validation.txt"

    path.write_text(
        "\n".join(REPORT) + "\n",
        encoding="utf-8"
    )

    print()
    print(f"Rapport sauvegarde : {path}")


# ============================================================
# 20. EXECUTION PRINCIPALE
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    log("=" * 68)
    log("HOLO-RESOLUTION — ETAPE 4")
    log("Robustesse de Fisher aux correlations neuronales")
    log("=" * 68)

    log(f"N = {N}")
    log(f"Q_STAR = {Q_STAR.tolist()}")
    log(f"Seed = {SEED}")
    log(f"rho min = {RHO_MIN}")
    log(f"rho max = {RHO_MAX}")
    log(f"Nombre de valeurs rho = {N_RHO}")
    log(f"Essais Monte-Carlo = {N_TRIALS}")
    log(f"Critere 2AFC = {P_CORRECT_TARGET}")
    log(f"d'_alpha = {DPRIME_TARGET:.8f}")

    log()
    log("Hypotheses :")
    log("- Poisson independant pour P0.")
    log("- Gaussien independant pour G0.")
    log("- Gaussien equicorrele pour Grho.")
    log("- Covariance gaussienne constante.")
    log("- Variances marginales fixees au point de reference.")
    log("- Resultats numeriques exploratoires.")

    run_tests()

    results = calculate_rho_sweep()

    plot_invariants(results)

    plot_discrimination_ellipses()

    plot_directional_thresholds()

    plot_local_convergence()

    run_monte_carlo()

    print_summary(results)

    log()
    log("=" * 68)
    log("EXECUTION TERMINEE")
    log("=" * 68)

    log("Fichiers graphiques :")
    log("01_invariants_vs_rho.png")
    log("02_ellipses_discrimination.png")
    log("03_seuils_directionnels_2afc.png")
    log("04_convergence_locale.png")

    log()
    log("Aucune conclusion biologique n'est deduite automatiquement.")
    log("Les simulations ne constituent pas des mesures de V1 humain.")

    write_report()


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print()
        print("ERREUR D'EXECUTION")
        print(str(exc))
        traceback.print_exc()

        sys.exit(1)
