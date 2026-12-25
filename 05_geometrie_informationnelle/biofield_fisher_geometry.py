#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
biofield_fisher_geometry.py  (version corrigée)
===============================================

Géométrie de Fisher du modèle binaire symétrique.
Autonome : bibliothèque standard Python uniquement (math, argparse, json, sys).
Aucun fichier n'est lu, créé ou modifié (sauf --json CHEMIN, explicite,
qui refuse d'écraser un fichier existant).

MODÈLE
------
Deux variables binaires : X (système), Y (environnement).
    X ~ Bernoulli(q)                      q = P(X=1)
    Y = X avec probabilité 1-p, inversé avec probabilité p   (canal binaire symétrique)
Loi jointe :
    P(x,y) = pi_q(x) * W_p(y|x),   W_p(y|x) = 1-p si y=x, p sinon.

Paramètres : theta = (q, p) dans ]0,1[^2.   Cas 1D : q = 1/2 fixé, theta = (p).
(Nouvelle paramétrisation : elle ne reprend pas le modèle antérieur à deux
paramètres d'interaction.)

RÉSULTATS ANALYTIQUES (vérifiés numériquement par ce script)
-----------------------------------------------------------
Matrice de Fisher :  g(q,p) = diag( 1/(q(1-q)), 1/(p(1-p)) )
   - terme croisé nul : E[s_q * s_p] = sum_x pi(x) s_q(x) E[s_p | x] = 0.
Élément de volume (Jeffreys) : sqrt(det g) dq dp = dq dp / sqrt(q(1-q) p(1-p)).
Coordonnée plate : phi(x) = 2*arcsin(sqrt(x)), d(phi) = dx / sqrt(x(1-x)),
   d'où  ds^2 = d(phi_q)^2 + d(phi_p)^2  (métrique euclidienne).
Longueur totale 1D (p) : pi.      Volume total 2D : pi^2.
Distance de Fisher-Rao 1D : d(p1,p2) = 2 |arcsin(sqrt p1) - arcsin(sqrt p2)|.
Distance 2D : norme euclidienne en coordonnées (phi_q, phi_p).
Courbure gaussienne 2D : K = 0 (variété plate).

CONTRÔLES
---------
Test principal de platitude : défaut d'isométrie entre la métrique de Fisher
ESTIMÉE (différences finies sur la loi jointe) et le tiré en arrière de la
métrique euclidienne par phi. Ce test ne dépend pas de la formule analytique.
Contrôle secondaire : courbure gaussienne calculée sur une métrique elle-même
estimée par différences finies (double approximation) ; l'incertitude est
explicitée et la tolérance adaptée.

RÉFÉRENCES
----------
- C. R. Rao (1945), Bull. Calcutta Math. Soc. 37, 81-91.
- S. Amari (2016), "Information Geometry and Its Applications", Springer.
- H. Jeffreys (1946), Proc. R. Soc. A 186, 453-461.

PORTÉE
------
Ce script établit des propriétés mathématiques d'un modèle statistique.
Il ne mesure aucun phénomène perceptif et ne définit aucun étalon de "percepton".
"""

import argparse
import json
import math
import sys

EPS = 1e-12


# ----------------------------------------------------------------------------
# 1. Modèle
# ----------------------------------------------------------------------------
def joint(q, p):
    """Loi jointe P(x,y) sous forme de liste [(x,y,prob), ...]."""
    out = []
    for x in (0, 1):
        px = q if x == 1 else 1.0 - q
        for y in (0, 1):
            w = (1.0 - p) if y == x else p
            out.append((x, y, px * w))
    return out


def log_joint_vec(theta):
    q, p = theta
    return [math.log(pr) for (_, _, pr) in joint(q, p)]


# ----------------------------------------------------------------------------
# 2. Fisher : analytique et numérique
# ----------------------------------------------------------------------------
def fisher_analytic(q, p):
    return [[1.0 / (q * (1.0 - q)), 0.0],
            [0.0, 1.0 / (p * (1.0 - p))]]


def fisher_numeric(q, p, h=1e-6):
    """F_ij = sum_k P_k (d_i log P_k)(d_j log P_k), dérivées centrées.
    Pas adaptatif : reste dans ]0,1[ même près des bords."""
    theta = [q, p]
    probs = [pr for (_, _, pr) in joint(q, p)]
    scores = []  # scores[i][k]
    for i in range(2):
        hi = min(h, 1e-3 * min(theta[i], 1.0 - theta[i]))
        tp = list(theta)
        tm = list(theta)
        tp[i] += hi
        tm[i] -= hi
        lp = log_joint_vec(tp)
        lm = log_joint_vec(tm)
        scores.append([(a - b) / (2.0 * hi) for a, b in zip(lp, lm)])
    F = [[0.0, 0.0], [0.0, 0.0]]
    for i in range(2):
        for j in range(2):
            F[i][j] = sum(pk * scores[i][k] * scores[j][k]
                          for k, pk in enumerate(probs))
    return F


def det2(M):
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def fisher_1d_numeric(p, h=1e-6):
    """Fisher en p seul, q = 1/2 fixé."""
    return fisher_numeric(0.5, p, h)[1][1]


# ----------------------------------------------------------------------------
# 3. Volumes (quadrature du point milieu après changement de variable)
#    p = (1 - cos t)/2, t dans ]0, pi[, dp = sin(t)/2 dt
#    Supprime les singularités aux bords.
# ----------------------------------------------------------------------------
def _node(t):
    return (1.0 - math.cos(t)) / 2.0, math.sin(t) / 2.0  # p, dp/dt


def volume_1d(n=4000):
    """Longueur de Jeffreys sur p dans ]0,1[, q = 1/2. Attendu : pi."""
    total = 0.0
    dt = math.pi / n
    for k in range(n):
        t = (k + 0.5) * dt
        p, jac = _node(t)
        g = fisher_1d_numeric(p)
        total += math.sqrt(g) * jac * dt
    return total


def volume_2d(n=300):
    """Volume de Jeffreys sur ]0,1[^2 (q,p). Attendu : pi^2."""
    total = 0.0
    dt = math.pi / n
    for a in range(n):
        q, jq = _node((a + 0.5) * dt)
        for b in range(n):
            p, jp = _node((b + 0.5) * dt)
            F = fisher_numeric(q, p)
            total += math.sqrt(max(det2(F), 0.0)) * jq * jp * dt * dt
    return total


# ----------------------------------------------------------------------------
# 4. Coordonnées plates, distances, géodésiques
# ----------------------------------------------------------------------------
def phi(x):
    """Coordonnée plate : phi = 2 arcsin(sqrt(x))."""
    return 2.0 * math.asin(math.sqrt(x))


def phi_inv(f):
    """Inverse : x = sin^2(phi/2)."""
    return math.sin(f / 2.0) ** 2


def distance_1d(p1, p2):
    """Distance de Fisher-Rao sur p : 2 |arcsin sqrt p1 - arcsin sqrt p2|."""
    return 2.0 * abs(math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def distance_2d(a, b):
    """Distance de Fisher-Rao sur (q,p) : euclidienne en coordonnées phi."""
    return math.hypot(phi(a[0]) - phi(b[0]), phi(a[1]) - phi(b[1]))


def distance_bhattacharyya_1d(p1, p2):
    """Vérification indépendante : d = 2 arccos(BC), BC = coefficient de Bhattacharyya."""
    bc = math.sqrt(p1 * p2) + math.sqrt((1 - p1) * (1 - p2))
    return 2.0 * math.acos(min(1.0, bc))


def geodesic_length_numeric(p1, p2, n=20000):
    """Longueur 1D le long du segment p1 -> p2 par intégration de sqrt(g_num(p))."""
    dp = (p2 - p1) / n
    s = 0.0
    for k in range(n):
        p = p1 + (k + 0.5) * dp
        s += math.sqrt(fisher_1d_numeric(p)) * abs(dp)
    return s


def geodesic_length_2d_numeric(a, b, n=4000):
    """Longueur 2D, métrique de Fisher ESTIMÉE, le long du segment droit
    en coordonnées (phi_q, phi_p). La variété étant plate, ce segment est
    une géodésique. Longueur = int sqrt(theta'^T F theta') dtau."""
    fa = (phi(a[0]), phi(a[1]))
    fb = (phi(b[0]), phi(b[1]))
    s = 0.0
    for k in range(n):
        tau = (k + 0.5) / n
        fq = fa[0] + tau * (fb[0] - fa[0])
        fp = fa[1] + tau * (fb[1] - fa[1])
        q, p = phi_inv(fq), phi_inv(fp)
        # theta'(tau) = d(theta)/d(phi) * d(phi)/d(tau), d(theta)/d(phi) = sin(phi/2)cos(phi/2)
        dq = math.sin(fq / 2.0) * math.cos(fq / 2.0) * (fb[0] - fa[0])
        dp = math.sin(fp / 2.0) * math.cos(fp / 2.0) * (fb[1] - fa[1])
        F = fisher_numeric(q, p)
        quad = F[0][0] * dq * dq + 2.0 * F[0][1] * dq * dp + F[1][1] * dp * dp
        s += math.sqrt(max(quad, 0.0)) / n
    return s


# ----------------------------------------------------------------------------
# 5. Platitude : test principal (isométrie) et contrôle secondaire (courbure)
# ----------------------------------------------------------------------------
def flatness_defect(q, p):
    """Défaut d'isométrie : compare la métrique de Fisher ESTIMÉE au tiré en
    arrière de la métrique euclidienne par phi (dphi/dx = 1/sqrt(x(1-x)))."""
    Fn = fisher_numeric(q, p)
    jq2 = 1.0 / (q * (1.0 - q))
    jp2 = 1.0 / (p * (1.0 - p))
    return max(abs(Fn[0][0] - jq2) / jq2,
               abs(Fn[1][1] - jp2) / jp2,
               abs(Fn[0][1]))


def gaussian_curvature(q, p, h=1e-3):
    """Courbure gaussienne de ds^2 = E du^2 + G dv^2 :
       K = -1/(2 sqrt(EG)) [ d_u( G_u / sqrt(EG) ) + d_v( E_v / sqrt(EG) ) ].
    ATTENTION : E et G sont eux-mêmes estimés par différences finies ; K est
    donc une dérivée seconde d'une quantité bruitée (double approximation).
    Bruit observé à h=1e-3 : ~1e-6 ; tolérance prudente 5e-3 (le pas h=1e-4
    donnait ~3e-4). Contrôle secondaire seulement."""
    def E(u, v):
        return fisher_numeric(u, v)[0][0]

    def G(u, v):
        return fisher_numeric(u, v)[1][1]

    def W(u, v):
        return math.sqrt(E(u, v) * G(u, v))

    def Gu(u, v):
        return (G(u + h, v) - G(u - h, v)) / (2 * h)

    def Ev(u, v):
        return (E(u, v + h) - E(u, v - h)) / (2 * h)

    t1 = (Gu(q + h, p) / W(q + h, p) - Gu(q - h, p) / W(q - h, p)) / (2 * h)
    t2 = (Ev(q, p + h) / W(q, p + h) - Ev(q, p - h) / W(q, p - h)) / (2 * h)
    return -(t1 + t2) / (2.0 * W(q, p))


# ----------------------------------------------------------------------------
# 6. Audit
# ----------------------------------------------------------------------------
class Audit:
    def __init__(self):
        self.rows = []

    def check(self, name, value, expected, tol):
        err = abs(value - expected)
        ok = err <= tol
        self.rows.append({"test": name, "valeur": value, "attendu": expected,
                          "erreur": err, "tolerance": tol, "ok": ok})
        flag = "OK   " if ok else "ÉCHEC"
        print(f"[{flag}] {name}")
        print(f"        valeur   = {value:.10f}")
        print(f"        attendu  = {expected:.10f}")
        print(f"        erreur   = {err:.3e}  (tol {tol:.1e})")
        return ok

    def all_ok(self):
        return all(r["ok"] for r in self.rows)


def run(n1, n2):
    A = Audit()
    pts = [(0.1, 0.1), (0.3, 0.7), (0.5, 0.5), (0.9, 0.2), (0.02, 0.98)]
    interior = [(0.3, 0.6), (0.5, 0.5), (0.8, 0.25)]

    print("=" * 66)
    print("AUDIT — géométrie de Fisher, modèle binaire symétrique")
    print("=" * 66)

    print("\n-- 1. Fisher numérique vs analytique (5 points) --")
    worst = 0.0
    for (q, p) in pts:
        Fn, Fa = fisher_numeric(q, p), fisher_analytic(q, p)
        for i in range(2):
            for j in range(2):
                scale = max(1.0, abs(Fa[i][j]))
                worst = max(worst, abs(Fn[i][j] - Fa[i][j]) / scale)
    A.check("Erreur relative max sur F_ij", worst, 0.0, 1e-5)

    print("\n-- 2. Terme croisé nul --")
    cross = max(abs(fisher_numeric(q, p)[0][1]) for (q, p) in pts)
    A.check("max |F_qp|", cross, 0.0, 1e-5)

    print("\n-- 3. Fisher 1D : 1/(p(1-p)) --")
    p0 = 0.3
    A.check("I(p=0.3) numérique vs 1/(p(1-p))",
            fisher_1d_numeric(p0), 1.0 / (p0 * (1 - p0)), 1e-5)

    print("\n-- 4. Volume de Jeffreys 1D (attendu pi) --")
    A.check(f"V_1D (n={n1})", volume_1d(n1), math.pi, 1e-3)

    print("\n-- 5. Volume de Jeffreys 2D (attendu pi^2) --")
    A.check(f"V_2D (n={n2})", volume_2d(n2), math.pi ** 2, 2e-2)

    print("\n-- 6. Distance de Fisher-Rao 1D : trois voies --")
    p1, p2 = 0.1, 0.8
    d_formula = distance_1d(p1, p2)
    A.check("formule fermée vs Bhattacharyya",
            d_formula, distance_bhattacharyya_1d(p1, p2), 1e-12)
    A.check("formule fermée vs intégration numérique",
            d_formula, geodesic_length_numeric(p1, p2), 1e-6)

    print("\n-- 7. Longueur totale 1D = distance(0+, 1-) --")
    A.check("d(1e-12, 1-1e-12) vs pi",
            distance_1d(EPS, 1 - EPS), math.pi, 1e-5)

    print("\n-- 8. TEST PRINCIPAL de platitude : défaut d'isométrie --")
    print("   (métrique estimée vs tiré en arrière de la métrique euclidienne)")
    iso = max(flatness_defect(q, p) for (q, p) in pts)
    A.check("max défaut d'isométrie (5 points)", iso, 0.0, 1e-6)

    print("\n-- 9. Contrôle secondaire : courbure gaussienne (double approximation) --")
    print("   (K = dérivée seconde d'une métrique estimée ; tolérance prudente)")
    kmax = max(abs(gaussian_curvature(q, p)) for (q, p) in interior)
    A.check("max |K| (3 points intérieurs)", kmax, 0.0, 5e-3)

    print("\n-- 10. Distance 2D analytique vs longueur numérique de la géodésique --")
    print("   (segment droit en coordonnées phi, métrique de Fisher estimée)")
    a, b = (0.2, 0.3), (0.7, 0.9)
    A.check("d2D((0.2,0.3),(0.7,0.9))",
            distance_2d(a, b), geodesic_length_2d_numeric(a, b), 1e-6)

    print("\n" + "=" * 66)
    n_ok = sum(r["ok"] for r in A.rows)
    print(f"BILAN : {n_ok}/{len(A.rows)} tests réussis")
    print("PORTÉE : propriétés d'un modèle statistique. Aucun étalon du percepton,")
    print("         aucune mesure d'un système perceptif.")
    print("=" * 66)
    return A


# ----------------------------------------------------------------------------
# 7. Interface
# ----------------------------------------------------------------------------
def pos_int(s):
    """Entier >= 2, sinon erreur d'argument explicite."""
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{s}' n'est pas un entier")
    if v < 2:
        raise argparse.ArgumentTypeError("doit être un entier >= 2")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description="Géométrie de Fisher du canal binaire symétrique.")
    ap.add_argument("--n1", type=pos_int, default=4000,
                    help="nœuds quadrature 1D, entier >= 2 (défaut 4000 ; "
                         "sous ~50 les tolérances de volume peuvent échouer)")
    ap.add_argument("--n2", type=pos_int, default=300,
                    help="nœuds par axe quadrature 2D, entier >= 2 (défaut 300 ; "
                         "sous ~50 les tolérances de volume peuvent échouer)")
    ap.add_argument("--json", metavar="CHEMIN", default=None,
                    help="optionnel : écrit le bilan dans un NOUVEAU fichier JSON")
    args = ap.parse_args(argv)

    audit = run(args.n1, args.n2)

    if args.json:
        try:
            with open(args.json, "x", encoding="utf-8") as f:  # 'x' : refuse d'écraser
                json.dump(audit.rows, f, ensure_ascii=False, indent=2)
            print(f"Bilan écrit dans {args.json}")
        except FileExistsError:
            print(f"Refus : {args.json} existe déjà (aucun écrasement).", file=sys.stderr)
            return 2
    return 0 if audit.all_ok() else 1


if __name__ == "__main__":
    sys.exit(main())
