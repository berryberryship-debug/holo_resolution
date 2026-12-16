
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HOLO-RESOLUTION — PHASE II
TEST DE GENERALISATION DU COEFFICIENT ASYMPTOTIQUE

Axiomes Base Labs
Auteur : Xioranne Lessard
Statut : Recherche mathematique exploratoire

Objectifs :
1. Changer la famille d'etats.
2. Introduire un Hamiltonien non diagonal.
3. Appliquer une reparametrisation non lineaire.
4. Comparer le coefficient asymptotique analytique et numerique.
5. Verifier l'invariance sous changement de coordonnees.

Aucune modification des fichiers existants.
"""

import numpy as np

from scipy.optimize import brentq
from scipy.special import roots_legendre


# ============================================================
# PARAMETRES
# ============================================================

E1 = 1.0
E2 = 2.0
E3 = 3.0

KAPPA = 0.8

EPSILONS = [1e-3, 3e-4, 1e-4, 3e-5]

N_ANGLES = 256
N_RADIAL = 48

R_BRACKET = 0.5


# ============================================================
# ROTATION ORTHOGONALE DETERMINISTE
# ============================================================

def rotation_orthogonale(n):
    """
    Construit une matrice orthogonale deterministe.
    Elle rend le Hamiltonien non diagonal sans modifier
    son spectre.
    """

    M = np.eye(n)

    for i in range(n):
        for j in range(n):
            if i != j:
                M[i, j] += 0.17 / (1 + i + 2 * j)

    Q, R = np.linalg.qr(M)

    signes = np.sign(np.diag(R))
    signes[signes == 0] = 1.0

    return Q @ np.diag(signes)


# ============================================================
# FAMILLES D'ETATS ET JACOBIEN
# ============================================================

def famille_base(u, v):
    """
    Famille projective de dimension 3 :
        (1, x, y)
    """

    raw = np.array([1.0, u, v])

    jac = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    return raw, jac


def famille_etendue(u, v):
    """
    Famille projective de dimension 4 :
        (1, x, y, kappa*x*y)

    Le terme supplementaire intervient a partir
    de l'ordre quadratique dans l'amplitude.
    """

    raw = np.array([
        1.0,
        u,
        v,
        KAPPA * u * v
    ])

    jac = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [KAPPA * v, KAPPA * u]
    ])

    return raw, jac


def famille_reparametree(u, v):
    """
    Reparametrisation non lineaire et anisotrope :

        x = 1.7u + 0.25u^2 + 0.10uv
        y = 0.65v + 0.15v^2 + 0.08uv

    Le determinant du Jacobien a l'origine est non nul.
    """

    x = 1.7 * u + 0.25 * u**2 + 0.10 * u * v
    y = 0.65 * v + 0.15 * v**2 + 0.08 * u * v

    dx_du = 1.7 + 0.50 * u + 0.10 * v
    dx_dv = 0.10 * u

    dy_du = 0.08 * v
    dy_dv = 0.65 + 0.30 * v + 0.08 * u

    raw = np.array([
        1.0,
        x,
        y,
        KAPPA * x * y
    ])

    jac_xy = np.array([
        [dx_du, dx_dv],
        [dy_du, dy_dv]
    ])

    jac_raw_xy = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [KAPPA * y, KAPPA * x]
    ])

    jac = jac_raw_xy @ jac_xy

    return raw, jac


# ============================================================
# HAMILTONIEN
# ============================================================

def construire_hamiltonien(n):
    """
    Hamiltonien a spectre positif avec etat fondamental
    non diagonal dans la base de calcul.

    H = U diag(0, E1, E2, E3) U^T
    """

    valeurs = [0.0, E1, E2, E3][:n]

    U = rotation_orthogonale(n)

    H_diag = np.diag(valeurs)

    H = U @ H_diag @ U.T

    return H, U, H_diag


# ============================================================
# GEOMETRIE ET ENERGIE
# ============================================================

def etat_et_derivees(raw, jac, U):
    """
    Etat normalise et derivees dans la base tournee.
    """

    raw_tourne = U @ raw
    jac_tourne = U @ jac

    norme = np.linalg.norm(raw_tourne)

    psi = raw_tourne / norme

    projection = raw_tourne @ jac_tourne

    dpsi = (
        jac_tourne / norme
        - np.outer(raw_tourne, projection) / norme**3
    )

    return psi, dpsi


def metrique_fubini_study(raw, jac, U):
    """
    Metrique FS pour les etats reels normalises.
    """

    psi, dpsi = etat_et_derivees(raw, jac, U)

    g = dpsi.T @ dpsi

    composante_phase = psi @ dpsi

    g -= np.outer(composante_phase, composante_phase)

    g = 0.5 * (g + g.T)

    det_g = float(np.linalg.det(g))

    if det_g <= 0.0:
        raise ValueError(
            f"Metrique non definie positive : det(g)={det_g}"
        )

    rho = np.sqrt(det_g)

    return g, rho


def energie(raw, U, H):
    """
    Energie moyenne de l'etat normalise.
    """

    psi = U @ raw
    psi = psi / np.linalg.norm(psi)

    return float(psi @ H @ psi)


# ============================================================
# CONFIGURATION D'UN CAS
# ============================================================

def construire_cas(nom):
    if nom == "base":
        fonction = famille_base
        n = 3

    elif nom == "etendue":
        fonction = famille_etendue
        n = 4

    elif nom == "reparametree":
        fonction = famille_reparametree
        n = 4

    else:
        raise ValueError(f"Cas inconnu : {nom}")

    H, U, H_diag = construire_hamiltonien(n)

    return fonction, H, U, H_diag


# ============================================================
# COEFFICIENT ANALYTIQUE LOCAL
# ============================================================

def coefficient_analytique(fonction, H, U, H_diag):
    """
    Au minimum z=0 :

        E(z)-E(0) = z^T A z + O(||z||^3)

    A = J(0)^T H_diag J(0)

    C = pi * rho(0) / sqrt(det(A))
    """

    raw, jac = fonction(0.0, 0.0)

    _, rho = metrique_fubini_study(raw, jac, U)

    A = jac.T @ H_diag @ jac

    A = 0.5 * (A + A.T)

    det_A = float(np.linalg.det(A))

    if det_A <= 0.0:
        raise ValueError(
            f"Hessienne locale non definie positive : det(A)={det_A}"
        )

    C = np.pi * rho / np.sqrt(det_A)

    return C, rho, A


# ============================================================
# QUADRATURE POLAIRE DU VOLUME
# ============================================================

def volume_sous_niveau(
    epsilon,
    fonction,
    H,
    U,
    n_angles=N_ANGLES,
    n_radial=N_RADIAL
):
    """
    Calcule :

        V(epsilon) = integral_{E(z)<=epsilon} rho(z) du dv

    Integration polaire avec recherche numerique de la
    frontiere radiale, puis quadrature de Gauss-Legendre.
    """

    raw0, _ = fonction(0.0, 0.0)
    E0 = energie(raw0, U, H)

    angles = (
        2.0 * np.pi
        * np.arange(n_angles)
        / n_angles
    )

    nodes, weights = roots_legendre(n_radial)

    total = 0.0

    for theta in angles:

        ct = np.cos(theta)
        st = np.sin(theta)

        def point(r):
            return fonction(r * ct, r * st)

        def equation(r):
            raw, _ = point(r)
            return energie(raw, U, H) - E0 - epsilon

        fmax = equation(R_BRACKET)

        if fmax <= 0.0:
            raise ValueError(
                "La borne radiale est insuffisante. "
                "Augmenter R_BRACKET."
            )

        rmax = brentq(
            equation,
            0.0,
            R_BRACKET,
            xtol=1e-13,
            rtol=1e-13
        )

        # Transformation des noeuds [-1,1] vers [0,rmax]
        radii = 0.5 * rmax * (nodes + 1.0)
        radial_weights = 0.5 * rmax * weights

        integral_radiale = 0.0

        for r, w in zip(radii, radial_weights):

            raw, jac = point(r)

            _, rho = metrique_fubini_study(raw, jac, U)

            integral_radiale += w * rho * r

        total += integral_radiale

    return total * (2.0 * np.pi / n_angles)


# ============================================================
# AUDIT D'UN CAS
# ============================================================

def auditer_cas(nom):

    fonction, H, U, H_diag = construire_cas(nom)

    C_theorique, rho0, A = coefficient_analytique(
        fonction,
        H,
        U,
        H_diag
    )

    print("\n" + "=" * 72)
    print(f"CAS : {nom.upper()}")
    print("=" * 72)

    print("\nHamiltonien non diagonal :")
    print(np.array2string(H, precision=6, suppress_small=True))

    print("\nMatrice quadratique locale A :")
    print(np.array2string(A, precision=8, suppress_small=True))

    print(f"\ndet(A)             : {np.linalg.det(A):.12f}")
    print(f"rho(0)             : {rho0:.12f}")
    print(f"C analytique       : {C_theorique:.12f}")

    print("\nConvergence numerique :")
    print("epsilon          V(epsilon)       V/epsilon       erreur relative")

    resultats = []

    for eps in EPSILONS:

        V = volume_sous_niveau(
            eps,
            fonction,
            H,
            U
        )

        C_num = V / eps

        erreur = abs(C_num - C_theorique) / abs(C_theorique)

        resultats.append((eps, V, C_num, erreur))

        print(
            f"{eps:10.3e}   "
            f"{V:14.10f}   "
            f"{C_num:14.10f}   "
            f"{erreur:12.4e}"
        )

    return C_theorique, resultats


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 72)
    print("HOLO-RESOLUTION — TEST DE GENERALISATION")
    print("=" * 72)

    print("\nHypotheses :")
    print("- Minimum isole a l'origine.")
    print("- Hessienne locale definie positive.")
    print("- Densite metrique reguliere.")
    print("- Sous-niveaux suffisamment petits.")
    print("- Familles d'etats reelles dans un espace complexe.")

    cas = [
        "base",
        "etendue",
        "reparametree"
    ]

    coefficients = {}

    for nom in cas:
        C, resultats = auditer_cas(nom)
        coefficients[nom] = C

    print("\n" + "=" * 72)
    print("COMPARAISON DES COEFFICIENTS")
    print("=" * 72)

    reference = coefficients["base"]

    for nom, C in coefficients.items():

        ecart = abs(C - reference) / abs(reference)

        print(
            f"{nom:18s} "
            f"C={C:.12f} "
            f"ecart relatif={ecart:.4e}"
        )

    print("\n" + "=" * 72)
    print("INTERPRETATION AUTOMATIQUE")
    print("=" * 72)

    ecart_max = max(
        abs(C - reference) / abs(reference)
        for C in coefficients.values()
    )

    if ecart_max < 1e-9:
        print(
            "Les coefficients analytiques coincident "
            "a la precision numerique."
        )
    else:
        print(
            "Une difference analytique apparait entre les cas. "
            "Examiner les transformations et les jacobiens."
        )

    print(
        "\nATTENTION : la coincidence des coefficients dans ces cas "
        "ne constitue pas une preuve d'universalite pour toutes "
        "les familles d'etats."
    )

    print("\nFIN DE L'AUDIT")


if __name__ == "__main__":
    main()
