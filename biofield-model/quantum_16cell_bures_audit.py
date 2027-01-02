#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS

16-CELL — BURES ANALYTIQUE
REDUCTION PAR ANGLES PRINCIPAUX

Numerotation originale du calcul thermique.

8 sommets :
    0 <-> 4
    1 <-> 5
    2 <-> 6
    3 <-> 7

24 aretes.
Perturbation simple : (0,1).
Perturbation antipodale : (0,1) et (4,5).

Comparaison :
    1. Formule analytique par valeurs singulieres.
    2. Calcul direct par projecteurs.
    3. Comparaison aux resultats thermiques historiques.

Les valeurs cibles ne sont jamais injectees dans les calculs.
"""

import numpy as np
from itertools import combinations
from numpy.linalg import matrix_rank


# ============================================================
# PARAMETRES
# ============================================================

DELTA = 0.1
TOL = 1e-10
SPECTRAL_TOL = 1e-12

TARGET_ONE = 0.010402144779
TARGET_PAIR = 0.014644281102


# ============================================================
# 1. GEOMETRIE ORIGINALE DU 16-CELL
# ============================================================

def build_edges():
    edges = []

    for i, j in combinations(range(8), 2):
        if j - i != 4:
            edges.append((i, j))

    return edges


def incidence_matrix(edges):
    B = np.zeros((8, len(edges)), dtype=float)

    for k, (i, j) in enumerate(edges):
        B[i, k] = -1.0
        B[j, k] = 1.0

    return B


def edge_index(edges, a, b):
    target = tuple(sorted((a, b)))

    for k, edge in enumerate(edges):
        if edge == target:
            return k

    raise ValueError(
        "Arete introuvable : " + str(target)
    )


# ============================================================
# 2. INVERSE DE RACINE CARREE
# ============================================================

def inverse_sqrt(A):
    A = 0.5 * (A + A.T)

    values, vectors = np.linalg.eigh(A)

    if np.min(values) <= 0.0:
        raise ValueError(
            "Matrice non definie positive : "
            + str(np.min(values))
        )

    result = (
        vectors * (1.0 / np.sqrt(values))
    ) @ vectors.T

    return 0.5 * (result + result.T)


# ============================================================
# 3. SOUS-ESPACES PONDERES
# ============================================================

def build_U(weights, Bred):

    L = Bred @ np.diag(weights ** 2) @ Bred.T

    Linv = inverse_sqrt(L)

    U = (
        np.diag(weights)
        @ Bred.T
        @ Linv
    )

    return U, L


# ============================================================
# 4. DISTANCE ANALYTIQUE
# ============================================================

def analytic_bures(Bred, w0, w1):

    U0, L0 = build_U(w0, Bred)
    U1, L1 = build_U(w1, Bred)

    M = U0.T @ U1

    sigma = np.linalg.svd(
        M,
        compute_uv=False
    )

    if np.min(sigma) < -1e-9:
        raise AssertionError(
            "Valeur singuliere negative."
        )

    if np.max(sigma) > 1.0 + 1e-8:
        raise AssertionError(
            "Valeur singuliere superieure a 1."
        )

    # Correction des seuls residus d'arrondi aux bornes.
    sigma = np.clip(sigma, 0.0, 1.0)

    total = float(np.sum(sigma))

    # Formule analytique :
    # d_B^2 = (7 - somme(sigma)) / 9
    residual = 7.0 - total

    if residual < -SPECTRAL_TOL:
        raise AssertionError(
            "Residuel spectral negatif significatif : "
            + str(residual)
        )

    # Identite numerique :
    # neutralisation d'un residu d'arrondi uniquement.
    if abs(residual) < SPECTRAL_TOL:
        residual = 0.0

    d2 = residual / 9.0

    distance = np.sqrt(max(0.0, d2))

    return distance, sigma, U0, U1, L0, L1


# ============================================================
# 5. PROJECTEURS
# ============================================================

def projector(U):
    P = np.eye(24) - U @ U.T
    return 0.5 * (P + P.T)


def direct_projector_bures(U0, U1):

    P0 = projector(U0)
    P1 = projector(U1)

    A = P0 @ P1 @ P0
    A = 0.5 * (A + A.T)

    values = np.linalg.eigvalsh(A)

    if np.min(values) < -1e-8:
        raise AssertionError(
            "Valeur propre negative significative."
        )

    values[
        np.abs(values) < SPECTRAL_TOL
    ] = 0.0

    values = np.clip(values, 0.0, 1.0)

    trace_edge = float(np.sum(np.sqrt(values)))

    # Contribution du bloc sommets : 1.
    trace_total = 1.0 + trace_edge

    d2 = 2.0 * (1.0 - trace_total / 18.0)

    # Protection contre les residus numeriques.
    if abs(d2) < SPECTRAL_TOL:
        d2 = 0.0

    distance = np.sqrt(max(0.0, d2))

    return distance, trace_edge, values


# ============================================================
# 6. CONTROLES STRUCTURELS
# ============================================================

def structural_audit(B, Bred, edges):

    assert len(edges) == 24
    assert B.shape == (8, 24)
    assert Bred.shape == (7, 24)

    assert matrix_rank(B) == 7
    assert matrix_rank(Bred) == 7

    degrees = np.sum(np.abs(B), axis=1)

    assert np.all(degrees == 6.0)

    assert np.allclose(
        np.ones(8) @ B,
        np.zeros(24),
        atol=TOL
    )

    antipodal_pairs = [
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7)
    ]

    for a, b in antipodal_pairs:
        assert tuple(sorted((a, b))) not in edges

    print("\nGEOMETRIE")
    print("Sommets :", 8)
    print("Aretes :", 24)
    print("Rang B :", matrix_rank(B))
    print("Degres :", degrees.astype(int).tolist())
    print("Antipodes : OK")


# ============================================================
# 7. AUDIT D'UNE PERTURBATION
# ============================================================

def run_case(name, Bred, w0, w1, target):

    d_analytic, sigma, U0, U1, L0, L1 = (
        analytic_bures(Bred, w0, w1)
    )

    d_projector, trace_edge, eigenvalues = (
        direct_projector_bures(U0, U1)
    )

    # Orthonormalite
    assert np.allclose(
        U0.T @ U0,
        np.eye(7),
        atol=1e-9
    )

    assert np.allclose(
        U1.T @ U1,
        np.eye(7),
        atol=1e-9
    )

    # Projecteurs
    P0 = projector(U0)
    P1 = projector(U1)

    assert np.allclose(
        P0 @ P0,
        P0,
        atol=1e-9
    )

    assert np.allclose(
        P1 @ P1,
        P1,
        atol=1e-9
    )

    assert matrix_rank(P0, tol=1e-8) == 17
    assert matrix_rank(P1, tol=1e-8) == 17

    difference = abs(d_analytic - d_projector)

    print("\n" + "=" * 64)
    print(name)
    print("=" * 64)

    print("\nVALEURS SINGULIERES")

    for i, value in enumerate(sigma, 1):
        print(
            "sigma",
            i,
            "=",
            f"{value:.12f}"
        )

    print("\nSOMME SIGMA")
    print(f"{np.sum(sigma):.12f}")

    print("\nDISTANCES")
    print("Analytique       :", f"{d_analytic:.12f}")
    print("Projecteurs      :", f"{d_projector:.12f}")
    print("Cible historique :", f"{target:.12f}")

    print("\nECARTS")
    print(
        "Analytique / projecteurs :",
        f"{difference:.3e}"
    )

    print(
        "Analytique / cible       :",
        f"{abs(d_analytic - target):.3e}"
    )

    print("\nTRACE")
    print("Bloc aretes :", f"{trace_edge:.12f}")
    print("Bloc total  :", f"{1.0 + trace_edge:.12f}")

    print("\nVALEURS PROPRES DU PRODUIT DES PROJECTEURS")

    print(np.array2string(
        eigenvalues,
        precision=8,
        suppress_small=True
    ))

    if difference < 1e-8:
        print(
            "\nACCORD ANALYTIQUE / PROJECTEURS : OK"
        )
    else:
        print(
            "\nACCORD ANALYTIQUE / PROJECTEURS : ECHEC"
        )

    if abs(d_analytic - target) < 1e-8:
        print("CIBLE HISTORIQUE : RETROUVEE")
    else:
        print("CIBLE HISTORIQUE : NON RETROUVEE")

    return d_analytic, difference


# ============================================================
# 8. TEST D'IDENTITE
# ============================================================

def identity_audit(Bred, weights):

    distance, sigma, *_ = analytic_bures(
        Bred,
        weights,
        weights
    )

    residual = abs(
        7.0 - float(np.sum(sigma))
    )

    print("\n" + "=" * 68)
    print("TEST IDENTITE")
    print("=" * 68)

    print("Residuel spectral :", f"{residual:.3e}")
    print("Distance calculee :", f"{distance:.3e}")

    assert residual < 1e-12

    assert np.allclose(
        sigma,
        np.ones(7),
        atol=1e-10
    )

    assert distance == 0.0

    print("Valeurs singulieres unitaires : OK")
    print("Identite spectrale : OK")


# ============================================================
# 9. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 68)
    print("16-CELL — BURES ANALYTIQUE / ANGLES PRINCIPAUX")
    print("=" * 68)

    edges = build_edges()
    B = incidence_matrix(edges)

    # Suppression de la derniere ligne.
    Bred = B[:-1, :]

    structural_audit(
        B,
        Bred,
        edges
    )

    w0 = np.ones(24, dtype=float)

    # Perturbation originale : une arete (0,1).
    k1 = edge_index(edges, 0, 1)

    w_one = w0.copy()
    w_one[k1] += DELTA

    # Paire antipodale originale : (0,1) et (4,5).
    k2 = edge_index(edges, 4, 5)

    w_pair = w0.copy()
    w_pair[k1] += DELTA
    w_pair[k2] += DELTA

    print("\nPARAMETRES")
    print("Delta :", DELTA)
    print("Arete unique :", edges[k1])
    print(
        "Paire antipodale :",
        edges[k1],
        edges[k2]
    )

    # Audit des deux cas.
    d1, err1 = run_case(
        "UNE ARETE (0,1)",
        Bred,
        w0,
        w_one,
        TARGET_ONE
    )

    d2, err2 = run_case(
        "PAIRE ANTIPODALE (0,1) / (4,5)",
        Bred,
        w0,
        w_pair,
        TARGET_PAIR
    )

    # Test d'identite numeriquement robuste.
    identity_audit(
        Bred,
        w0
    )

    # Rapport comparatif.
    print("\n" + "=" * 68)
    print("COMPARAISON FINALE")
    print("=" * 68)

    print("Distance une arete :", f"{d1:.12f}")
    print("Distance paire     :", f"{d2:.12f}")

    if d1 > 0.0:
        print(
            "Rapport paire/arete :",
            f"{d2 / d1:.12f}"
        )

    print("Erreur comparaison 1 :", f"{err1:.3e}")
    print("Erreur comparaison 2 :", f"{err2:.3e}")

    print("\nAUDIT TERMINE")


if __name__ == "__main__":
    main()
