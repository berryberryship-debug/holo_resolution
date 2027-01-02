
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BURES — ETATS THERMIQUES DU 16-CELL

Comparaison de D² et D'² sur le 1-squelette du 16-cell.
B' = B W.

Les poids sont des perturbations mathématiques de test,
sans interprétation physique.
"""

from itertools import combinations
import numpy as np


# ============================================================
# I. GEOMETRIE DU 16-CELL
# ============================================================

EDGES = [
    (i, j)
    for i, j in combinations(range(8), 2)
    if j - i != 4
]

B = np.zeros((8, 24), dtype=float)

for k, (i, j) in enumerate(EDGES):
    B[i, k] = -1.0
    B[j, k] = 1.0


# ============================================================
# II. OPERATEURS
# ============================================================

def blocks(w):
    """Blocs sommets et arêtes de l'opérateur pondéré."""
    Bw = B * np.asarray(w)[None, :]
    return Bw @ Bw.T, Bw.T @ Bw


def d_squared(w):
    """Construction de D'^2, dimension 32."""
    V, E = blocks(w)
    Z = np.zeros((8, 24))
    return np.block([
        [V, Z],
        [Z.T, E]
    ])


def comm(a, b):
    """Norme de Frobenius du commutateur."""
    return np.linalg.norm(a @ b - b @ a)


# ============================================================
# III. ETATS THERMIQUES
# ============================================================

def thermal(H, t):
    """
    Retourne l'état thermique normalisé et sa racine carrée.
    H doit être symétrique et t strictement positif.
    """
    if t <= 0:
        raise ValueError("t doit être strictement positif.")

    lam, U = np.linalg.eigh(H)

    p = np.exp(-t * (lam - lam.min()))
    p /= p.sum()

    rho = (U * p) @ U.T
    sqrt_rho = (U * np.sqrt(p)) @ U.T

    return rho, sqrt_rho


# ============================================================
# IV. DISTANCE DE BURES — PROCRUSTES
# ============================================================

def bures(a, b):
    """
    Distance de Bures par Procrustes.

    a et b sont les racines carrées des états.

    Minimise :
        ||a - b Q||_F

    Q est la transformation orthogonale optimale.
    """
    U, _, Vh = np.linalg.svd(a.T @ b)

    Q = Vh.T @ U.T

    return np.linalg.norm(a - b @ Q)


# ============================================================
# V. PERTURBATIONS DES POIDS
# ============================================================

def antipodal(v):
    return (v + 4) % 8


def symmetric_weights(eps):
    """Perturbation d'une arête et de son image antipodale."""
    w = np.ones(24)

    target = {
        (0, 1),
        tuple(sorted((
            antipodal(0),
            antipodal(1)
        )))
    }

    for k, edge in enumerate(EDGES):
        if edge in target:
            w[k] += eps

    return w


def one_edge(eps):
    """Perturbation d'une seule arête."""
    w = np.ones(24)
    w[EDGES.index((0, 1))] += eps
    return w


# ============================================================
# VI. CONTROLES NUMERIQUES
# ============================================================

def require(condition, message):
    if not condition:
        raise RuntimeError("ECHEC : " + message)


def main(t=0.3):

    print("=" * 68)
    print("16-CELL — BURES / PROCRUSTES")
    print("=" * 68)

    require(len(EDGES) == 24, "nombre d'arêtes")
    require(B.shape == (8, 24), "dimension de B")

    one = np.ones(24)

    V0, E0 = blocks(one)
    H0 = d_squared(one)

    rho, sr = thermal(H0, t)

    require(
        np.isclose(np.trace(rho), 1.0, atol=1e-12),
        "trace de l'état initial"
    )

    require(
        np.allclose(H0, H0.T, atol=1e-12),
        "symétrie de D²"
    )

    require(
        np.linalg.eigvalsh(H0).min() >= -1e-10,
        "positivité de D²"
    )

    print("\nGEOMETRIE")
    print("Sommets :", B.shape[0])
    print("Aretes  :", B.shape[1])
    print("Dimension D² :", H0.shape[0])

    print("\nETATS THERMIQUES")
    print("t =", t)
    print("Trace rho =", f"{np.trace(rho):.12f}")

    for name, family in (
        ("Une arête", one_edge),
        ("Paire antipodale", symmetric_weights)
    ):

        print(f"\n{name}")
        print(
            "eps       comm.V       comm.E"
            "       comm.rho     d_B"
        )

        for eps in (0.0, 0.01, 0.1, 0.5):

            w = family(eps)

            require(
                np.all(w > 0),
                "positivité des poids"
            )

            V, E = blocks(w)
            H = d_squared(w)

            sigma, ss = thermal(H, t)

            cv = comm(V0, V)
            ce = comm(E0, E)
            cr = comm(rho, sigma)
            db = bures(sr, ss)

            require(
                np.isclose(np.trace(sigma), 1.0, atol=1e-12),
                "normalisation de sigma"
            )

            require(
                db >= -1e-12,
                "positivité de la distance"
            )

            require(
                np.isfinite(db),
                "distance de Bures finie"
            )

            if eps == 0.0:
                require(
                    db < 1e-7,
                    "distance nulle pour eps=0"
                )

            print(
                f"{eps:<9.2f}"
                f"{cv:<13.3e}"
                f"{ce:<13.3e}"
                f"{cr:<13.3e}"
                f"{db:.9f}"
            )

    print("\n" + "=" * 68)
    print("CONTROLES TERMINES")
    print("=" * 68)


if __name__ == "__main__":
    main()
