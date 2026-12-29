
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMES BASE LABS
VORTEX OPTIQUE — Destruction, propagation et récupération topologique

Modèle :
- faisceau Laguerre-Gauss scalaire paraxial ;
- enroulement initial l ;
- masque angulaire partiel ;
- propagation libre par FFT ;
- mesure de la charge topologique sur plusieurs contours ;
- mesure de la pureté modale ;
- contrôle de convergence numérique.

Hypothèses :
- approximation paraxiale ;
- domaine périodique numérique ;
- propagation sans bruit ni turbulence ;
- masque idéal ;
- aucune mesure instrumentale réelle.

Distinction fondamentale :
La propagation libre conserve les puissances des modes
azimutaux. La charge topologique mesurée sur un contour
peut néanmoins dépendre de ce contour.

Dépendance : NumPy uniquement.

Usage :
    python vortex_optique.py
"""

import numpy as np


# ============================================================
# 1. PARAMÈTRES
# ============================================================

N = 512
L = 32.0
K = 2.0

W0 = 1.0

ENROULEMENTS = (1, 3)
MASQUES = (0.0, 0.1, 0.3, 0.5, 0.8)
DISTANCES = (0.0, 1.0, 3.0)

FACTEURS_RAYON = (0.7, 1.0, 1.4)

N_ANGLE_CONTOUR = 720

EPSILON = 1e-12

# Intégration polaire de la puissance modale.
R_MAX = 15.5
N_RADIAL = 512
N_ANGLE = 1024

# Contrôle de convergence.
CONVERGENCE_CONFIGS = (
    (256, 512),
    (512, 1024),
    (768, 1536),
)


# ============================================================
# 2. GRILLE CARTÉSIENNE
# ============================================================

DX = L / N

x = (np.arange(N) - N // 2) * DX

X, Y = np.meshgrid(x, x)

R = np.hypot(X, Y)
PHI = np.arctan2(Y, X)

kx = 2.0 * np.pi * np.fft.fftfreq(N, d=DX)

KX = kx[None, :]
KY = kx[:, None]

K2 = KX**2 + KY**2


# ============================================================
# 3. VALIDATION
# ============================================================

def verifier(condition, message):
    if not condition:
        raise ValueError(message)


def verifier_enroulement(l):
    verifier(
        isinstance(l, (int, np.integer)) and l != 0,
        "L'enroulement doit être un entier non nul."
    )


def verifier_fraction(fraction):
    verifier(
        np.isfinite(fraction) and 0.0 <= fraction <= 1.0,
        "La fraction masquée doit appartenir à [0, 1]."
    )


def verifier_champ(u):
    verifier(
        isinstance(u, np.ndarray)
        and u.shape == (N, N)
        and np.iscomplexobj(u)
        and np.all(np.isfinite(u)),
        "Champ optique invalide."
    )


# ============================================================
# 4. FAISCEAU LAGUERRE-GAUSS
# ============================================================

def faisceau(l):
    """
    Faisceau Laguerre-Gauss radial p=0.

    Phase :
        exp(i*l*phi)

    Enroulement initial :
        l
    """

    verifier_enroulement(l)

    u = (
        (np.sqrt(2.0) * R / W0) ** abs(l)
        * np.exp(-(R**2) / W0**2)
        * np.exp(1j * l * PHI)
    )

    norme = np.linalg.norm(u)

    verifier(norme > EPSILON, "Norme initiale nulle.")

    return u / norme


# ============================================================
# 5. PROPAGATION PARAAXIALE
# ============================================================

def propager(u, z):
    """
    Propagation libre dans le domaine de Fourier.

    Équation paraxiale :
        dU/dz = i/(2K) * laplacien_transversal(U)

    La propagation est unitaire dans le domaine FFT périodique.
    """

    verifier_champ(u)

    verifier(
        np.isfinite(z) and z >= 0.0,
        "La distance de propagation doit être positive ou nulle."
    )

    transfert = np.exp(-1j * z * K2 / (2.0 * K))

    return np.fft.ifft2(np.fft.fft2(u) * transfert)


# ============================================================
# 6. MASQUE ANGULAIRE
# ============================================================

def masquer(u, fraction):
    """
    Bloque un secteur angulaire de fraction donnée.

    fraction = 0 : aucun masquage
    fraction = 1 : faisceau entièrement bloqué
    """

    verifier_champ(u)
    verifier_fraction(fraction)

    masque = (PHI + np.pi) >= 2.0 * np.pi * fraction

    return np.where(masque, u, 0.0)


# ============================================================
# 7. INTERPOLATION BILINÉAIRE
# ============================================================

def interpoler(u, px, py):
    """
    Interpolation bilinéaire complexe.

    Les coordonnées doivent rester dans le domaine.
    """

    verifier_champ(u)

    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)

    verifier(
        np.all(np.isfinite(px)) and np.all(np.isfinite(py)),
        "Coordonnées non finies."
    )

    i = (px - x[0]) / DX
    j = (py - x[0]) / DX

    i0 = np.floor(i).astype(int)
    j0 = np.floor(j).astype(int)

    di = i - i0
    dj = j - j0

    verifier(
        np.all(i0 >= 0)
        and np.all(j0 >= 0)
        and np.all(i0 + 1 < N)
        and np.all(j0 + 1 < N),
        "Interpolation hors du domaine."
    )

    return (
        (1.0 - di) * (1.0 - dj) * u[j0, i0]
        + di * (1.0 - dj) * u[j0, i0 + 1]
        + (1.0 - di) * dj * u[j0 + 1, i0]
        + di * dj * u[j0 + 1, i0 + 1]
    )


# ============================================================
# 8. EXTRACTION SUR UN CERCLE
# ============================================================

def cercle(u, rayon, n=N_ANGLE_CONTOUR):
    verifier(
        np.isfinite(rayon)
        and rayon > 0.0
        and rayon < (L / 2.0 - 2.0 * DX),
        "Rayon de contour invalide."
    )

    t = np.linspace(-np.pi, np.pi, n, endpoint=False)

    px = rayon * np.cos(t)
    py = rayon * np.sin(t)

    return interpoler(u, px, py)


# ============================================================
# 9. NOMBRE DE TOURS ET VALIDITÉ DU CONTOUR
# ============================================================

def tours(u, rayon):
    """
    Calcule le degré d'enroulement de la phase sur un contour.

    Retour :
        nombre de tours, diagnostic

    Le résultat est refusé si :
    - le champ s'annule ou devient trop faible sur le contour ;
    - un saut de phase est trop important ;
    - le contour est insuffisamment résolu.
    """

    v = cercle(u, rayon)

    amplitudes = np.abs(v)

    maximum = np.max(amplitudes)

    if maximum <= EPSILON:
        return None, "champ nul"

    seuil = max(EPSILON, maximum * 1e-8)

    if np.min(amplitudes) <= seuil:
        return None, "amplitude insuffisante"

    increments = np.angle(np.roll(v, -1) * np.conj(v))

    if np.max(np.abs(increments)) >= 0.95 * np.pi:
        return None, "échantillonnage angulaire insuffisant"

    somme = np.sum(increments)

    valeur = somme / (2.0 * np.pi)

    entier = int(np.rint(valeur))

    if abs(valeur - entier) > 1e-5:
        return None, "degré numérique non entier"

    return entier, "valide"


# ============================================================
# 10. PUISSANCE TOTALE
# ============================================================

def puissance(u):
    verifier_champ(u)

    return float(np.sum(np.abs(u)**2))


# ============================================================
# 11. PURETÉ MODALE PAR INTÉGRATION POLAIRE
# ============================================================

def purete_modale(
    u,
    l,
    n_radial=N_RADIAL,
    n_angle=N_ANGLE,
    r_max=R_MAX
):
    """
    Fraction de puissance du mode azimutal l.

    Pour chaque rayon :
        a_m(r) = Fourier_angulaire[u(r,phi)]

    Puis :
        P_m = intégrale |a_m(r)|² r dr

    La pureté vaut :
        P_l / somme_m(P_m)

    L'intégration est effectuée sur le domaine polaire
    numérique spécifié.

    Cette mesure ne doit pas être confondue avec
    la charge topologique sur un contour.
    """

    verifier_champ(u)
    verifier_enroulement(l)

    verifier(n_radial >= 2, "Résolution radiale insuffisante.")
    verifier(n_angle > 2 * abs(l), "Résolution angulaire insuffisante.")
    verifier(0.0 < r_max < L / 2.0, "Rayon maximal invalide.")

    rayons = np.linspace(0.0, r_max, n_radial)

    angles = np.linspace(
        -np.pi,
        np.pi,
        n_angle,
        endpoint=False
    )

    PX = rayons[:, None] * np.cos(angles)[None, :]
    PY = rayons[:, None] * np.sin(angles)[None, :]

    valeurs = interpoler(u, PX, PY)

    coefficients = np.fft.fft(valeurs, axis=1) / n_angle

    index = l % n_angle

    densite_cible = np.abs(coefficients[:, index])**2

    densite_totale = np.sum(
        np.abs(coefficients)**2,
        axis=1
    )

    integrande_cible = densite_cible * rayons
    integrande_total = densite_totale * rayons

    p_cible = np.trapezoid(integrande_cible, rayons)
    p_total = np.trapezoid(integrande_total, rayons)

    if p_total <= EPSILON:
        return float("nan")

    return float(p_cible / p_total)


# ============================================================
# 12. CONTRÔLE DE CONVERGENCE
# ============================================================

def audit_convergence(u, l):
    """
    Compare la pureté modale à plusieurs résolutions
    radiales et angulaires.

    Une variation faible entre les dernières résolutions
    indique une convergence numérique plus satisfaisante.
    """

    resultats = []

    for nr, na in CONVERGENCE_CONFIGS:

        valeur = purete_modale(
            u,
            l,
            n_radial=nr,
            n_angle=na
        )

        resultats.append((nr, na, valeur))

    return resultats


# ============================================================
# 13. VALEUR ANALYTIQUE ATTENDUE
# ============================================================

def purete_attendue_masque(fraction):
    """
    Pour un masque angulaire idéal et une propagation libre
    conservant les modes azimutaux :

        P_l / P_total = 1 - fraction

    Cette expression correspond à la fraction de puissance
    modale initiale conservée relativement à la puissance
    totale restante.
    """

    verifier_fraction(fraction)

    return 1.0 - fraction


# ============================================================
# 14. MESURES SUR PLUSIEURS CONTOURS
# ============================================================

def mesurer_contours(u, l, z):
    """
    Mesure la charge sur trois contours.

    Le rayon de référence correspond à l'anneau
    du faisceau Laguerre-Gauss intact.
    """

    rayon_reference = np.sqrt(
        abs(l) / 2.0 * (1.0 + z**2)
    )

    resultats = []

    for facteur in FACTEURS_RAYON:

        rayon = rayon_reference * facteur

        valeur, diagnostic = tours(u, rayon)

        resultats.append({
            "facteur": facteur,
            "rayon": rayon,
            "tours": valeur,
            "diagnostic": diagnostic
        })

    return resultats


# ============================================================
# 15. EXPÉRIENCE PRINCIPALE
# ============================================================

def experience(l, fraction, z):
    """
    Une condition déterministe :
    faisceau -> masque -> propagation -> mesures.
    """

    initial = faisceau(l)

    masque = masquer(initial, fraction)

    final = propager(masque, z)

    contours = mesurer_contours(final, l, z)

    purete = purete_modale(final, l)

    puissance_relative = puissance(final)

    return {
        "l": l,
        "fraction": fraction,
        "z": z,
        "contours": contours,
        "purete": purete,
        "purete_attendue": purete_attendue_masque(fraction),
        "puissance": puissance_relative,
        "champ": final
    }


# ============================================================
# 16. AFFICHAGE DES RÉSULTATS
# ============================================================

def afficher_resultat(resultat):

    print(
        f"\nMasque={resultat['fraction']:.0%}"
        f" | z={resultat['z']:.1f}"
    )

    print(
        f"Pureté modale={resultat['purete']:.6f}"
        f" | valeur analytique={resultat['purete_attendue']:.6f}"
    )

    print(
        f"Puissance restante={resultat['puissance']:.6f}"
    )

    print("Mesures topologiques :")

    for item in resultat["contours"]:

        if item["tours"] is None:
            valeur = "indéterminé"
        else:
            valeur = str(item["tours"])

        print(
            f"  facteur={item['facteur']:.1f}"
            f" | rayon={item['rayon']:.5f}"
            f" | tours={valeur}"
            f" | état={item['diagnostic']}"
        )


# ============================================================
# 17. AUDIT DE CONVERGENCE
# ============================================================

def afficher_convergence(u, l):

    print("\nAUDIT DE CONVERGENCE DE LA PURETÉ")

    resultats = audit_convergence(u, l)

    for nr, na, valeur in resultats:

        print(
            f"  radial={nr:4d}"
            f" | angulaire={na:4d}"
            f" | pureté={valeur:.8f}"
        )

    if len(resultats) >= 2:

        delta = abs(
            resultats[-1][2] - resultats[-2][2]
        )

        print(
            f"Écart entre les deux dernières résolutions : "
            f"{delta:.8e}"
        )


# ============================================================
# 18. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 72)
    print("VORTEX OPTIQUE — DESTRUCTION ET RECONSTITUTION")
    print("=" * 72)

    print("\nModèle paraxial scalaire déterministe.")
    print("Aucun bruit, turbulence ou appareil réel.")

    for l in ENROULEMENTS:

        print("\n" + "=" * 72)
        print(f"ENROULEMENT INITIAL l = {l}")
        print("=" * 72)

        for fraction in MASQUES:

            print("\n" + "-" * 72)
            print(f"SECTEUR MASQUÉ : {fraction:.0%}")
            print("-" * 72)

            for z in DISTANCES:

                resultat = experience(l, fraction, z)

                afficher_resultat(resultat)

                if z == 3.0 and fraction in (0.3, 0.5):
                    afficher_convergence(
                        resultat["champ"],
                        l
                    )

    print("\n" + "=" * 72)
    print("FIN DE L'EXPÉRIENCE")
    print("=" * 72)

    print(
        "\nInterprétation : retrouver un tour sur un contour "
        "ne signifie pas retrouver le mode optique initial."
    )

    print(
        "La charge mesurée dépend du contour ; "
        "la pureté modale décrit une distribution de puissance."
    )


if __name__ == "__main__":
    main()
