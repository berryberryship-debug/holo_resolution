#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HOLO-RESOLUTION
MODELE HILBERTIEN DE LA TELEMETRIE VOLUMIQUE

Fichier 1 / 2 : CONSTRUCTION

Auteur : Xioranne Lessard
Projet : Axiomes Base Labs
Statut : Recherche mathematique exploratoire

Famille d'etats :
    |psi(x,y)> = (|0> + x|1> + y|2>) / sqrt(1+x²+y²)

Espace :
    H = C³

Geometrie :
    Q_ab = <d_a psi | (I - |psi><psi|) | d_b psi>
    g_ab = Re(Q_ab)
    rho_g = sqrt(det(g))

Energie :
    H = diag(0,e1,e2)
    E(x,y) = <psi|H|psi>

Le fichier distingue :
    - les expressions analytiques ;
    - les evaluations numeriques ;
    - les projections sur des sous-espaces.

Aucune interpretation phenomenologique n'est imposee.
"""

import numpy as np


DIM = 3
TOLERANCE = 1e-10


# ==============================================================
# 1. FAMILLE D'ETATS
# ==============================================================

def etat(x, y):
    """
    Retourne l'etat normalise |psi(x,y)> dans C³.
    """
    norme = np.sqrt(1.0 + x*x + y*y)

    return np.array(
        [1.0, x, y],
        dtype=complex
    ) / norme


def projecteur(psi):
    """
    Projecteur orthogonal |psi><psi|.
    """
    psi = np.asarray(psi, dtype=complex)

    return np.outer(psi, psi.conj())


def normalisation(x, y):
    """
    Calcule <psi|psi>.
    """
    psi = etat(x, y)

    return float(np.real(np.vdot(psi, psi)))


# ==============================================================
# 2. DERIVEES DE LA FAMILLE D'ETATS
# ==============================================================

def derivees_analytique(x, y):
    """
    Derivees partielles analytiques de |psi>.

    psi = (1,x,y) / sqrt(D)
    D = 1+x²+y²
    """

    D = 1.0 + x*x + y*y
    D32 = D ** 1.5

    dpsi_dx = np.array(
        [
            -x,
            1.0 + y*y,
            -x*y
        ],
        dtype=complex
    ) / D32

    dpsi_dy = np.array(
        [
            -y,
            -x*y,
            1.0 + x*x
        ],
        dtype=complex
    ) / D32

    return dpsi_dx, dpsi_dy


def derivees_numeriques(x, y, h=1e-6):
    """
    Derivees centrales numeriques.
    Utilisees pour controler les derivees analytiques.
    """

    d0 = (etat(x + h, y) - etat(x - h, y)) / (2.0*h)
    d1 = (etat(x, y + h) - etat(x, y - h)) / (2.0*h)

    return d0, d1


# ==============================================================
# 3. TENSEUR GEOMETRIQUE QUANTIQUE
# ==============================================================

def tenseur(x, y, analytique=True, h=1e-6):
    """
    Calcule :

        Q_ab = <d_a psi | (I - |psi><psi|) | d_b psi>

    """

    psi = etat(x, y)

    if analytique:
        derivees = derivees_analytique(x, y)
    else:
        derivees = derivees_numeriques(x, y, h)

    P_perp = np.eye(DIM, dtype=complex) - projecteur(psi)

    Q = np.zeros((2, 2), dtype=complex)

    for a in range(2):
        for b in range(2):
            Q[a, b] = np.vdot(
                derivees[a],
                P_perp @ derivees[b]
            )

    return Q


def metrique(x, y):
    """
    Metrique de Fubini-Study induite par la famille d'etats.
    """

    Q = tenseur(x, y, analytique=True)

    return np.real(Q)


def metrique_analytique(x, y):
    """
    Expression analytique exacte de la metrique.
    """

    D = 1.0 + x*x + y*y

    return np.array(
        [
            [1.0 + y*y, -x*y],
            [-x*y, 1.0 + x*x]
        ],
        dtype=float
    ) / (D*D)


def determinant_metrique(x, y):
    """
    Determinant analytique :
        det(g) = (1+x²+y²)^(-3)
    """

    return (1.0 + x*x + y*y) ** -3


def densite_analytique(x, y):
    """
    Densite volumique :
        sqrt(det(g)) = (1+x²+y²)^(-3/2)
    """

    return (1.0 + x*x + y*y) ** -1.5


def densite(x, y):
    """
    Densite calculee depuis la metrique.
    """

    g = metrique(x, y)
    det = float(np.linalg.det(g))

    if det < -TOLERANCE:
        raise ValueError("Determinant negatif : metrique non positive.")

    return float(np.sqrt(max(det, 0.0)))


def densite_grille(X, Y):
    """
    Version vectorisee de la densite analytique.
    """

    return (1.0 + X*X + Y*Y) ** -1.5


# ==============================================================
# 4. VOLUME GEOMETRIQUE DU DISQUE
# ==============================================================

def volume_analytique(R):
    """
    Volume exact sur le disque de rayon R :

        V(R) = 2*pi*(1 - 1/sqrt(1+R²))
    """

    if R <= 0:
        raise ValueError("Le rayon R doit etre strictement positif.")

    return float(
        2.0 * np.pi *
        (1.0 - 1.0 / np.sqrt(1.0 + R*R))
    )


def volume_numerique(R, n=400):
    """
    Integration numerique en coordonnees polaires.
    """

    if R <= 0 or n < 2:
        raise ValueError("Parametres invalides.")

    dr = R / n
    dt = 2.0 * np.pi / n

    r = (np.arange(n) + 0.5) * dr

    densite_r = (1.0 + r*r) ** -1.5

    integrale = np.sum(
        densite_r * r * dr * dt
    )

    return float(integrale)


# ==============================================================
# 5. HAMILTONIEN ET ENERGIE
# ==============================================================

def hamiltonien(e1, e2):
    """
    Hamiltonien auto-adjoint :

        H = diag(0,e1,e2)

    Convention :
        0 < e1 < e2
    """

    if not (0.0 < e1 < e2):
        raise ValueError("Il faut respecter 0 < e1 < e2.")

    return np.diag(
        np.array([0.0, e1, e2], dtype=complex)
    )


def verifier_hamiltonien(H):
    """
    Verifie la dimension et l'auto-adjonction.
    """

    H = np.asarray(H, dtype=complex)

    if H.shape != (DIM, DIM):
        raise ValueError("H doit etre une matrice 3x3.")

    if not np.allclose(H, H.conj().T, atol=TOLERANCE):
        raise ValueError("H doit etre auto-adjoint.")

    return H


def energie(x, y, H):
    """
    Energie moyenne :

        E = <psi|H|psi>
    """

    H = verifier_hamiltonien(H)
    psi = etat(x, y)

    valeur = np.vdot(psi, H @ psi)

    return float(np.real(valeur))


def energie_relative(x, y, H):
    """
    Energie relative au niveau fondamental :

        Delta E = <psi|H|psi> - E0

    E0 est la plus petite valeur propre de H.
    """

    H = verifier_hamiltonien(H)

    E0 = float(np.linalg.eigvalsh(H).min())

    return max(0.0, energie(x, y, H) - E0)


def energie_grille(X, Y, H):
    """
    Energie vectorisee.

    Cette expression est generale pour un Hamiltonien 3x3
    auto-adjoint, y compris avec des termes hors diagonale.
    """

    H = verifier_hamiltonien(H)

    psi0 = 1.0 / np.sqrt(1.0 + X*X + Y*Y)
    psi1 = X * psi0
    psi2 = Y * psi0

    # Les coordonnees de la famille sont reelles.
    # Le calcul vectorise conserve les termes complexes de H.
    p = np.stack(
        [psi0, psi1, psi2],
        axis=-1
    ).astype(complex)

    valeurs = np.einsum(
        "...i,ij,...j->...",
        p.conj(),
        H,
        p
    )

    return np.real(valeurs)


def energie_relative_grille(X, Y, H):
    """
    Energie relative vectorisee.
    """

    E0 = float(np.linalg.eigvalsh(verifier_hamiltonien(H)).min())

    return np.maximum(
        energie_grille(X, Y, H) - E0,
        0.0
    )


# ==============================================================
# 6. SOUS-ESPACES ET PROJECTIONS
# ==============================================================

def base_orthonormale(base, tolerance=TOLERANCE):
    """
    Construit une base orthonormale du sous-espace engendre
    par les vecteurs fournis.

    Utilise une SVD pour traiter les bases dependantes.
    """

    A = np.asarray(base, dtype=complex)

    if A.ndim == 1:
        A = A.reshape(-1, 1)

    if A.ndim != 2 or A.shape[0] != DIM:
        raise ValueError("La base doit etre une matrice 3 x k.")

    if A.shape[1] == 0:
        return np.empty((DIM, 0), dtype=complex)

    U, S, _ = np.linalg.svd(A, full_matrices=False)

    if len(S) == 0 or S[0] == 0:
        return np.empty((DIM, 0), dtype=complex)

    rang = int(np.sum(S > tolerance * S[0]))

    return U[:, :rang]


def projecteur_sous_espace(base):
    """
    Projection orthogonale sur le sous-espace engendre.
    """

    Q = base_orthonormale(base)

    return Q @ Q.conj().T


def base_depuis_projecteur(P, tolerance=TOLERANCE):
    """
    Extrait une base orthonormale depuis un projecteur.
    """

    P = np.asarray(P, dtype=complex)

    if P.shape != (DIM, DIM):
        raise ValueError("Le projecteur doit etre de dimension 3x3.")

    if not np.allclose(P, P.conj().T, atol=tolerance):
        raise ValueError("Le projecteur doit etre hermitien.")

    if not np.allclose(P @ P, P, atol=tolerance):
        raise ValueError("La matrice fournie n'est pas un projecteur.")

    valeurs, vecteurs = np.linalg.eigh(P)

    masque = valeurs > 0.5

    return vecteurs[:, masque]


def dimension_intersection(P1, P2, tolerance=1e-8):
    """
    Dimension de H1 inter H2.

    Pour deux bases orthonormales Q1 et Q2, les valeurs
    singulieres de Q1†Q2 sont les cosinus des angles principaux.

    Une valeur singuliere egale a 1 indique une direction commune.
    """

    Q1 = base_depuis_projecteur(P1)
    Q2 = base_depuis_projecteur(P2)

    if Q1.shape[1] == 0 or Q2.shape[1] == 0:
        return 0

    recouvrement = Q1.conj().T @ Q2

    valeurs = np.linalg.svd(
        recouvrement,
        compute_uv=False
    )

    return int(np.sum(np.abs(valeurs - 1.0) <= tolerance))


# ==============================================================
# 7. CONTROLES INTERNES
# ==============================================================

def controle_geometrie(x=0.45, y=-0.70):
    """
    Compare les expressions analytiques et numeriques.
    """

    g_num = metrique(x, y)
    g_exact = metrique_analytique(x, y)

    rho_num = densite(x, y)
    rho_exact = densite_analytique(x, y)

    d_num = derivees_numeriques(x, y)
    d_exact = derivees_analytique(x, y)

    ecart_derivees = max(
        np.linalg.norm(d_num[k] - d_exact[k])
        for k in range(2)
    )

    return {
        "metrique_ecart": float(np.max(np.abs(g_num - g_exact))),
        "densite_numerique": rho_num,
        "densite_analytique": rho_exact,
        "densite_ecart": abs(rho_num - rho_exact),
        "derivees_ecart": float(ecart_derivees),
    }


# ==============================================================
# 8. EXECUTION AUTONOME
# ==============================================================

def main():

    print("HOLO-RESOLUTION - fichier 1/2 - construction")
    print("=" * 68)

    x, y = 0.45, -0.70

    H = hamiltonien(1.0, 2.0)

    print("\n[1] Famille d'etats")
    print(f"  dimension de H       : {DIM}")
    print(f"  normalisation        : {normalisation(x, y):.12f}")

    print("\n[2] Geometrie")
    audit = controle_geometrie(x, y)

    print(f"  ecart metrique       : {audit['metrique_ecart']:.3e}")
    print(f"  ecart densite        : {audit['densite_ecart']:.3e}")
    print(f"  ecart derivees       : {audit['derivees_ecart']:.3e}")

    print("\n[3] Volume du disque")
    R = 3.0

    vn = volume_numerique(R)
    va = volume_analytique(R)

    print(f"  rayon                : {R:.3f}")
    print(f"  volume numerique     : {vn:.10f}")
    print(f"  volume analytique    : {va:.10f}")
    print(f"  erreur relative      : {abs(vn-va)/va:.3e}")

    print("\n[4] Energie")
    print(f"  spectre H            : {np.linalg.eigvalsh(H)}")
    print(f"  energie E(x,y)       : {energie(x, y, H):.10f}")
    print(f"  energie relative     : {energie_relative(x, y, H):.10f}")

    print("\n[5] Intersection des sous-espaces")

    H1 = projecteur_sous_espace(
        [[1, 0, 0], [0, 1, 0]]
    )

    H2 = projecteur_sous_espace(
        [[0, 1, 0], [0, 0, 1]]
    )

    print(
        "  dim(H1 inter H2)     : "
        f"{dimension_intersection(H1, H2)}"
    )

    # Controle d'un cas sans direction commune.
    H3 = projecteur_sous_espace(
        [[1, 0, 0]]
    )

    H4 = projecteur_sous_espace(
        [[0, 1, 0]]
    )

    print(
        "  dim(H3 inter H4)     : "
        f"{dimension_intersection(H3, H4)}"
    )

    print("\n[6] Statut")
    print("  Construction analytique disponible.")
    print("  Comparaisons numeriques executees.")
    print("  Aucune conclusion phenomenologique.")

    print("=" * 68)


if __name__ == "__main__":
    main()
