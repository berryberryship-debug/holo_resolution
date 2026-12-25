#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HOLO-RESOLUTION
Fichier 2 / 2 : TEST ENERGIE-VOLUME

Auteur : Xioranne Lessard
Projet : Axiomes Base Labs
Statut : Recherche mathematique exploratoire

QUESTION

Pour une meme famille d'etats, quelle est la forme de :

    V(epsilon) = integral_{E(x,y) <= epsilon} sqrt(det(g)) dx dy

Le test examine :

1. La convergence du volume numerique.
2. La distribution volumique des niveaux d'energie.
3. La comparaison grille / integration analytique angulaire.
4. La stabilite de l'exposant local.
5. La sensibilite au spectre et au domaine.
6. L'invariance sous changement lineaire de coordonnees.

IMPORTANT

Un ajustement log-log satisfaisant ne prouve pas une loi universelle.
Les resultats concernent la famille d'etats et le Hamiltonien choisis.

Execution :

    python holo_test.py

Dependances :

    numpy
    matplotlib (facultatif pour les graphiques)
"""

import numpy as np

from holo_construction import (
    hamiltonien,
    densite_grille,
    energie_relative_grille,
    volume_analytique,
)


# ==============================================================
# 1. PARAMETRES
# ==============================================================

E1 = 1.0
E2 = 2.0

R = 3.0
N = 300
M = 40

Q_MIN = 0.05
Q_MAX = 0.95

RESOLUTIONS_CONVERGENCE = (50, 100, 200, 400)

SPECTRES_STABILITE = (
    (1.0, 2.0),
    (1.0, 3.0),
    (0.5, 2.0),
)

RAYONS_STABILITE = (2.0, 3.0, 4.0)
RESOLUTIONS_STABILITE = (150, 300)

# Parametres du changement de coordonnees.
SCALE_X = 1.7
SCALE_Y = 0.65
N_REPARAMETRISATION = 400


# ==============================================================
# 2. GRILLE DU DISQUE
# ==============================================================

def grille(H, R=R, n=N):
    """
    Construit une grille cartesienne sur le disque.

    Retourne :
        E : energie relative par cellule
        w : poids volumique par cellule

    La couverture estime la fraction de chaque cellule
    contenue dans le disque.
    """

    if R <= 0 or n < 2:
        raise ValueError("Parametres de grille invalides.")

    h = 2.0 * R / n

    c = -R + (np.arange(n) + 0.5) * h

    X, Y = np.meshgrid(c, c, indexing="ij")

    r = np.sqrt(X*X + Y*Y)

    couverture = np.clip(
        (R - r) / h + 0.5,
        0.0,
        1.0
    )

    garde = couverture > 0.0

    rho = densite_grille(X, Y)

    w = h*h * couverture * rho

    E = energie_relative_grille(X, Y, H)

    return E[garde], w[garde]


# ==============================================================
# 3. VOLUME NUMERIQUE DES SOUS-NIVEAUX
# ==============================================================

def volumes_sous_niveaux(E, w, seuils):
    """
    Calcule :

        V(epsilon) = somme des poids des cellules
                     dont E <= epsilon

    Utilise un tri energetique et un cumul.
    """

    E = np.asarray(E, dtype=float)
    w = np.asarray(w, dtype=float)
    seuils = np.asarray(seuils, dtype=float)

    if E.size != w.size:
        raise ValueError("E et w doivent avoir la meme taille.")

    if np.any(w < 0):
        raise ValueError("Les poids volumiques doivent etre positifs.")

    ordre = np.argsort(E)

    E_trie = E[ordre]
    cumul = np.cumsum(w[ordre])

    indices = np.searchsorted(
        E_trie,
        seuils,
        side="right"
    ) - 1

    V = np.zeros_like(seuils, dtype=float)

    masque = indices >= 0

    V[masque] = cumul[indices[masque]]

    return V


# ==============================================================
# 4. QUANTILES VOLUMIQUES
# ==============================================================

def quantile_volumique(E, w, q):
    """
    Energie correspondant au quantile volumique q.

    Exemple :
        q = 0.05 : 5 % du volume est sous ce niveau d'energie.
    """

    if not 0.0 < q < 1.0:
        raise ValueError("Le quantile doit etre entre 0 et 1.")

    ordre = np.argsort(E)

    E_trie = E[ordre]
    w_trie = w[ordre]

    cumul = np.cumsum(w_trie)

    total = cumul[-1]

    if total <= 0:
        raise ValueError("Volume total nul.")

    cumul = cumul / total

    return float(
        np.interp(q, cumul, E_trie)
    )


def seuils_provisoires(
    E,
    w,
    q_min=Q_MIN,
    q_max=Q_MAX,
    m=M
):
    """
    Construit une grille logarithmique de seuils energetiques
    a partir des quantiles volumiques.

    Les quantiles sont des criteres de travail provisoires.
    """

    if not 0.0 < q_min < q_max < 1.0:
        raise ValueError("Quantiles invalides.")

    if m < 3:
        raise ValueError("Il faut au moins trois seuils.")

    lo = quantile_volumique(E, w, q_min)
    hi = quantile_volumique(E, w, q_max)

    if lo <= 0:
        raise ValueError("Le seuil inferieur doit etre positif.")

    if hi <= lo:
        raise ValueError("Intervalle energetique insuffisant.")

    seuils = np.geomspace(lo, hi, m)

    return seuils, lo, hi


# ==============================================================
# 5. INTEGRATION ANALYTIQUE ANGULAIRE
# ==============================================================

def volume_sous_niveau_analytique(
    epsilon,
    R,
    e1,
    e2,
    n_theta=20000
):
    """
    Calcule le volume des sous-niveaux energetiques par
    integration angulaire.

    Famille :
        psi = (1,x,y) / sqrt(1+x²+y²)

    Energie :
        E = (e1*x² + e2*y²)/(1+x²+y²)

    En coordonnees polaires :

        a(theta) = e1*cos²(theta) + e2*sin²(theta)

        E(r,theta) = a(theta)*r²/(1+r²)

    Le rayon admissible est :

        r_max² = epsilon/(a-epsilon)

    lorsque epsilon < a et que cette valeur est inferieure
    a R². Sinon, le rayon admissible est R.

    L'integrale radiale est exacte.
    Seule l'integration angulaire est discretisee.
    """

    if R <= 0:
        raise ValueError("R doit etre positif.")

    if e1 <= 0 or e2 <= 0:
        raise ValueError("e1 et e2 doivent etre positifs.")

    if epsilon <= 0:
        return 0.0

    theta = (
        2.0 * np.pi *
        np.arange(n_theta) / n_theta
    )

    a = (
        e1 * np.cos(theta)**2
        + e2 * np.sin(theta)**2
    )

    r2 = np.full_like(a, R*R)

    masque = epsilon < a

    r2_admissible = (
        epsilon / np.maximum(a[masque] - epsilon, 1e-300)
    )

    r2[masque] = np.minimum(
        R*R,
        r2_admissible
    )

    integrande = (
        1.0 - 1.0 / np.sqrt(1.0 + r2)
    )

    return float(
        2.0 * np.pi * np.mean(integrande)
    )


def volumes_sous_niveaux_analytiques(
    seuils,
    R,
    e1,
    e2,
    n_theta=20000
):
    """
    Calcule V(epsilon) analytiquement pour chaque seuil.
    """

    return np.array(
        [
            volume_sous_niveau_analytique(
                eps,
                R,
                e1,
                e2,
                n_theta
            )
            for eps in seuils
        ],
        dtype=float
    )


# ==============================================================
# 6. AJUSTEMENT LOG-LOG
# ==============================================================

def ajustement_puissance(seuils, V):
    """
    Ajuste :

        V = C * epsilon^alpha

    sous la forme :

        ln(V) = alpha*ln(epsilon) + b

    Retourne :
        alpha
        b
        R²
    """

    seuils = np.asarray(seuils, dtype=float)
    V = np.asarray(V, dtype=float)

    masque = (
        np.isfinite(seuils)
        & np.isfinite(V)
        & (seuils > 0)
        & (V > 0)
    )

    if np.sum(masque) < 3:
        raise ValueError("Pas assez de points positifs pour l'ajustement.")

    lx = np.log(seuils[masque])
    ly = np.log(V[masque])

    alpha, b = np.polyfit(lx, ly, 1)

    prediction = alpha * lx + b

    ss_res = float(
        np.sum((ly - prediction)**2)
    )

    ss_tot = float(
        np.sum((ly - np.mean(ly))**2)
    )

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else float("nan")
    )

    return float(alpha), float(b), float(r2)


def exposant_local(seuils, V):
    """
    Exposant local :

        alpha(epsilon) = d ln(V) / d ln(epsilon)

    Utilise une derivee numerique centree.
    """

    seuils = np.asarray(seuils, dtype=float)
    V = np.asarray(V, dtype=float)

    if np.any(seuils <= 0) or np.any(V <= 0):
        raise ValueError("Seuils et volumes doivent etre positifs.")

    ls = np.log(seuils)
    lv = np.log(V)

    alpha = np.gradient(lv, ls)

    return seuils, alpha


# ==============================================================
# 7. TEST PRINCIPAL
# ==============================================================

def test(H, R=R, n=N, m=M, q_min=Q_MIN, q_max=Q_MAX):
    """
    Test energie-volume sur une famille d'etats.
    """

    E, w = grille(H, R, n)

    seuils, lo, hi = seuils_provisoires(
        E,
        w,
        q_min,
        q_max,
        m
    )

    V_grille = volumes_sous_niveaux(
        E,
        w,
        seuils
    )

    e1 = float(np.real(H[1, 1] - H[0, 0]))
    e2 = float(np.real(H[2, 2] - H[0, 0]))

    V_analytique = volumes_sous_niveaux_analytiques(
        seuils,
        R,
        e1,
        e2
    )

    alpha, b, r2 = ajustement_puissance(
        seuils,
        V_grille
    )

    local_E, local_alpha = exposant_local(
        seuils,
        V_grille
    )

    erreur_relative = np.abs(
        V_grille - V_analytique
    ) / np.maximum(V_analytique, 1e-15)

    return {
        "alpha": alpha,
        "b": b,
        "r2": r2,

        "alpha_local_min": float(local_alpha.min()),
        "alpha_local_max": float(local_alpha.max()),

        "seuils": (lo, hi),
        "seuils_grille": seuils,

        "V_grille": V_grille,
        "V_analytique": V_analytique,

        "erreur_volume_max": float(erreur_relative.max()),

        "E": E,
        "w": w,

        "n": n,
        "R": R,

        "local_E": local_E,
        "local_alpha": local_alpha,
    }


# ==============================================================
# 8. CONTROLE DE CONVERGENCE
# ==============================================================

def controle_convergence(
    H,
    R=R,
    resolutions=RESOLUTIONS_CONVERGENCE
):
    """
    Compare le volume numerique au volume analytique exact.
    """

    va = volume_analytique(R)

    lignes = []

    for n in resolutions:

        _, w = grille(H, R, n)

        vn = float(np.sum(w))

        erreur = abs(vn - va) / va

        lignes.append(
            (n, vn, va, erreur)
        )

    return va, lignes


# ==============================================================
# 9. CONTROLE DE STABILITE
# ==============================================================

def controle_stabilite():
    """
    Etudie l'exposant sous variation :
        - du spectre ;
        - du rayon ;
        - de la resolution.
    """

    lignes = []

    for e1, e2 in SPECTRES_STABILITE:

        H = hamiltonien(e1, e2)

        for rayon in RAYONS_STABILITE:

            for resolution in RESOLUTIONS_STABILITE:

                res = test(
                    H,
                    rayon,
                    resolution
                )

                lignes.append(
                    (
                        e1,
                        e2,
                        rayon,
                        resolution,
                        res["alpha"],
                        res["r2"],
                        res["alpha_local_min"],
                        res["alpha_local_max"],
                        res["erreur_volume_max"],
                    )
                )

    return lignes


# ==============================================================
# 10. INVARIANCE SOUS CHANGEMENT DE COORDONNEES
# ==============================================================

def controle_reparametrisation(
    R=R,
    sx=SCALE_X,
    sy=SCALE_Y,
    n=N_REPARAMETRISATION
):
    """
    Changement lineaire de coordonnees :

        x = sx*u
        y = sy*v

    Le domaine circulaire en (x,y) devient elliptique en (u,v).

    La metrique se transforme par :

        g_uv = J^T g_xy J

    ou :

        J = diag(sx,sy)

    Donc :

        sqrt(det(g_uv)) = sx*sy*sqrt(det(g_xy))

    Le calcul numerique doit retrouver le meme volume.
    """

    if sx <= 0 or sy <= 0:
        raise ValueError("Les facteurs d'echelle doivent etre positifs.")

    if n < 2:
        raise ValueError("Resolution insuffisante.")

    # Volume de reference.
    V_reference = volume_analytique(R)

    # Domaine transforme.
    Ru = R / sx
    Rv = R / sy

    hu = 2.0 * Ru / n
    hv = 2.0 * Rv / n

    u = -Ru + (np.arange(n) + 0.5) * hu
    v = -Rv + (np.arange(n) + 0.5) * hv

    U, V = np.meshgrid(u, v, indexing="ij")

    X = sx * U
    Y = sy * V

    domaine = X*X + Y*Y <= R*R

    # Determinant de la transformation.
    jacobien = sx * sy

    # Densite transformee.
    rho_uv = (
        jacobien *
        densite_grille(X, Y)
    )

    V_transformee = float(
        np.sum(rho_uv[domaine]) * hu * hv
    )

    erreur = abs(
        V_transformee - V_reference
    ) / V_reference

    return {
        "volume_reference": V_reference,
        "volume_transformee": V_transformee,
        "erreur_relative": erreur,
        "sx": sx,
        "sy": sy,
        "resolution": n,
    }


# ==============================================================
# 11. GRAPHIQUES
# ==============================================================

def trace(res):
    """
    Produit trois graphiques :
        1. V(epsilon), grille et integration angulaire ;
        2. exposant local ;
        3. ecart relatif entre les deux methodes.

    Fichier :
        holo_volume_energie.png
    """

    try:
        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

    except ImportError:

        print(
            "\nMatplotlib absent : "
            "les graphiques ne seront pas produits."
        )

        return

    seuils = res["seuils_grille"]

    fig, ax = plt.subplots(
        1,
        3,
        figsize=(15, 4.2)
    )

    # ----------------------------------------------------------
    # Graphe 1 : volume des sous-niveaux
    # ----------------------------------------------------------

    ax[0].loglog(
        seuils,
        res["V_grille"],
        "o-",
        ms=3,
        lw=1,
        label="Grille"
    )

    ax[0].loglog(
        seuils,
        res["V_analytique"],
        "s--",
        ms=3,
        lw=1,
        label="Integration angulaire"
    )

    ax[0].set_xlabel("Epsilon")
    ax[0].set_ylabel("V(epsilon)")
    ax[0].set_title("Volume des sous-niveaux")
    ax[0].legend()

    # ----------------------------------------------------------
    # Graphe 2 : exposant local
    # ----------------------------------------------------------

    ax[1].semilogx(
        res["local_E"],
        res["local_alpha"],
        "o-",
        ms=3,
        lw=1
    )

    ax[1].set_xlabel("Epsilon")
    ax[1].set_ylabel("Alpha local")
    ax[1].set_title("Variation de l'exposant local")

    # ----------------------------------------------------------
    # Graphe 3 : ecart relatif
    # ----------------------------------------------------------

    ecart = (
        np.abs(
            res["V_grille"] - res["V_analytique"]
        )
        / np.maximum(res["V_analytique"], 1e-15)
    )

    ax[2].semilogy(
        seuils,
        np.maximum(ecart, 1e-16),
        "o-",
        ms=3,
        lw=1
    )

    ax[2].set_xlabel("Epsilon")
    ax[2].set_ylabel("Erreur relative")
    ax[2].set_title("Grille / integration angulaire")

    fig.tight_layout()

    fig.savefig(
        "holo_volume_energie.png",
        dpi=180
    )

    plt.close(fig)

    print(
        "\nFigure produite : holo_volume_energie.png"
    )


# ==============================================================
# 12. EXECUTION PRINCIPALE
# ==============================================================

def main():

    H = hamiltonien(E1, E2)

    print()
    print("=" * 76)
    print("HOLO-RESOLUTION - FICHIER 2/2 - TEST ENERGIE-VOLUME")
    print("=" * 76)

    print("\n[1] Structure commune")

    print(
        "  Famille : |psi> = (1,x,y)/sqrt(1+x²+y²)"
    )

    print(
        "  Geometrie : g_ab = Re <da psi|(I-|psi><psi|)|db psi>"
    )

    print(
        f"  Hamiltonien : diag(0,{E1:.3f},{E2:.3f})"
    )

    print(
        "  Energie : E = <psi|H|psi> - E0"
    )

    # ----------------------------------------------------------
    # Controle 1 : convergence du volume total
    # ----------------------------------------------------------

    print("\n[2] Convergence du volume total")

    va, lignes = controle_convergence(H, R)

    print(f"  Volume analytique : {va:.10f}")

    print(
        "  N       Volume numerique       Erreur relative"
    )

    for n, vn, _, err in lignes:

        print(
            f"  {n:4d}    {vn:.10f}          {err:.3e}"
        )

    erreurs = [ligne[3] for ligne in lignes]

    convergence_observee = all(
        erreurs[i+1] <= erreurs[i] + 1e-12
        for i in range(len(erreurs)-1)
    )

    print(
        "  Erreur strictement decroissante : "
        f"{convergence_observee}"
    )

    print(
        "  Note : la monotonie de l'erreur n'est pas une exigence "
        "mathematique generale."
    )

    # ----------------------------------------------------------
    # Test principal
    # ----------------------------------------------------------

    print("\n[3] Distribution volumique de l'energie")

    res = test(H, R, N, M)

    lo, hi = res["seuils"]

    print(
        f"  Quantiles volumique : {Q_MIN:.0%} et {Q_MAX:.0%}"
    )

    print(
        f"  Intervalle energetique : [{lo:.8f}, {hi:.8f}]"
    )

    print(
        f"  Cellules retenues : {res['E'].size}"
    )

    print(
        f"  Volume reconstruit : {np.sum(res['w']):.10f}"
    )

    print(
        f"  Volume analytique : {volume_analytique(R):.10f}"
    )

    # ----------------------------------------------------------
    # Ajustement de puissance
    # ----------------------------------------------------------

    print("\n[4] Ajustement log-log")

    print(
        f"  Exposant ajuste alpha : {res['alpha']:.8f}"
    )

    print(
        f"  R² : {res['r2']:.8f}"
    )

    print(
        "  Exposant local min : "
        f"{res['alpha_local_min']:.8f}"
    )

    print(
        "  Exposant local max : "
        f"{res['alpha_local_max']:.8f}"
    )

    # ----------------------------------------------------------
    # Comparaison analytique / numerique
    # ----------------------------------------------------------

    print("\n[5] Comparaison grille / integration angulaire")

    print(
        "  Erreur relative maximale : "
        f"{res['erreur_volume_max']:.3e}"
    )

    print(
        "  epsilon          V grille          V analytique"
    )

    for k in range(0, M, 5):

        print(
            f"  {res['seuils_grille'][k]:.7f}    "
            f"{res['V_grille'][k]:.8f}    "
            f"{res['V_analytique'][k]:.8f}"
        )

    # ----------------------------------------------------------
    # Controle 3 : stabilite
    # ----------------------------------------------------------

    print("\n[6] Stabilite sous variation du spectre, de R et de N")

    lignes_stab = controle_stabilite()

    print(
        "  e1    e2    R      N      alpha       R²"
        "         alpha local"
    )

    for ligne in lignes_stab:

        (
            e1,
            e2,
            rayon,
            n,
            alpha,
            r2,
            amin,
            amax,
            err
        ) = ligne

        print(
            f"  {e1:.1f}   {e2:.1f}   {rayon:.1f}   "
            f"{n:4d}   {alpha: .6f}   {r2:.5f}   "
            f"[{amin:.4f},{amax:.4f}]"
        )

    alphas = np.array(
        [ligne[4] for ligne in lignes_stab]
    )

    print(
        f"\n  Etendue des alpha : "
        f"{alphas.min():.6f} -> {alphas.max():.6f}"
    )

    print(
        f"  Amplitude totale : "
        f"{alphas.max() - alphas.min():.6f}"
    )

    # ----------------------------------------------------------
    # Controle 4 : reparametrisation
    # ----------------------------------------------------------

    print("\n[7] Invariance sous changement lineaire de coordonnees")

    rep = controle_reparametrisation()

    print(
        f"  x = {rep['sx']:.3f} u"
    )

    print(
        f"  y = {rep['sy']:.3f} v"
    )

    print(
        f"  Resolution : {rep['resolution']}"
    )

    print(
        f"  Volume de reference : "
        f"{rep['volume_reference']:.10f}"
    )

    print(
        f"  Volume transforme : "
        f"{rep['volume_transformee']:.10f}"
    )

    print(
        f"  Erreur relative : "
        f"{rep['erreur_relative']:.3e}"
    )

    # ----------------------------------------------------------
    # Verdict
    # ----------------------------------------------------------

    print("\n[8] VERDICT DU TEST")

    print(
        "  Le programme a mesure la distribution volumique "
        "des sous-niveaux energetiques."
    )

    print(
        "  La famille d'etats induit a la fois la metrique "
        "et l'energie."
    )

    print(
        "  La comparaison analytique / numerique controle "
        "la coherence du calcul."
    )

    print(
        "  La stabilite de l'exposant doit etre interpretee "
        "dans le domaine de parametres explore."
    )

    print(
        "  Le test ne conclut pas a une loi universelle."
    )

    print(
        "  Aucune conclusion phenomenologique n'est tiree."
    )

    # ----------------------------------------------------------
    # Graphiques
    # ----------------------------------------------------------

    trace(res)

    print("\n" + "=" * 76)
    print("FIN DU TEST")
    print("=" * 76)

    return res


if __name__ == "__main__":
    main()
