#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HOLO-RESOLUTION
TEMPORAL QUANTUM FOUNDATIONS
=============================================

Xioranne Lessard — Axiomes Base Labs

Statut :
Recherche exploratoire, formalisation numérique non publiée.

Objectif :
Étudier quatre structures de l'information quantique :

1. Intrication temporelle — Megidish et al. (2013)
2. Corrélations temporelles — Leggett-Garg (1985)
3. Pseudo-matrices de densité — Fitzsimons et al. (2015)
4. Ordre causal indéfini — Quantum Switch (2013)

Cadre philosophique :
Panpsychisme informationnel.
Distinction heuristique Vacuité / Plénitude.

IMPORTANT :
Les simulations ne démontrent aucune propriété ontologique
de la conscience. Elles étudient des modèles mathématiques
de systèmes quantiques.

Dépendance :
    numpy

Exécution :
    python src/temporal_quantum_foundations.py

Références :
Megidish et al. (2013), PRL 110, 210403.
Leggett & Garg (1985), PRL 54, 857.
Fitzsimons, Jones & Vedral (2015), Scientific Reports 5, 18281.
Chiribella et al. (2013), PRA 88, 022318.
"""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np


# ============================================================
# 0. CONSTANTES ET OUTILS DE VALIDATION
# ============================================================

EPS = 1e-12
PROB_EPS = 1e-15

I2 = np.eye(2, dtype=np.complex128)

X = np.array(
    [[0, 1], [1, 0]],
    dtype=np.complex128
)

Y = np.array(
    [[0, -1j], [1j, 0]],
    dtype=np.complex128
)

Z = np.array(
    [[1, 0], [0, -1]],
    dtype=np.complex128
)

H = np.array(
    [[1, 1], [1, -1]],
    dtype=np.complex128
) / np.sqrt(2.0)

PAULIS = {
    "I": I2,
    "X": X,
    "Y": Y,
    "Z": Z,
}

KET_0 = np.array(
    [1, 0],
    dtype=np.complex128
)

KET_1 = np.array(
    [0, 1],
    dtype=np.complex128
)

KET_PLUS = (KET_0 + KET_1) / np.sqrt(2.0)
KET_MINUS = (KET_0 - KET_1) / np.sqrt(2.0)


BELL_STATES = {
    "Phi+": np.array([1, 0, 0, 1], dtype=np.complex128)
    / np.sqrt(2.0),

    "Phi-": np.array([1, 0, 0, -1], dtype=np.complex128)
    / np.sqrt(2.0),

    "Psi+": np.array([0, 1, 1, 0], dtype=np.complex128)
    / np.sqrt(2.0),

    "Psi-": np.array([0, 1, -1, 0], dtype=np.complex128)
    / np.sqrt(2.0),
}


def validate_matrix(
    matrix: np.ndarray,
    shape: Optional[tuple[int, ...]] = None,
    name: str = "matrix",
) -> np.ndarray:
    """Valide les dimensions et la finitude d'une matrice."""

    matrix = np.asarray(matrix, dtype=np.complex128)

    if shape is not None and matrix.shape != shape:
        raise ValueError(
            f"{name}: dimensions attendues {shape}, "
            f"obtenues {matrix.shape}."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name}: valeurs non finies.")

    return matrix


def validate_density_matrix(
    rho: np.ndarray,
    dimension: int = 2,
    atol: float = 1e-9,
) -> np.ndarray:
    """Vérifie les propriétés élémentaires d'une matrice densité."""

    rho = validate_matrix(
        rho,
        (dimension, dimension),
        "density_matrix",
    )

    if not np.allclose(rho, rho.conj().T, atol=atol):
        raise ValueError("La matrice densité doit être hermitienne.")

    if not np.isclose(np.trace(rho), 1.0, atol=atol):
        raise ValueError("La trace doit être égale à 1.")

    eigenvalues = np.linalg.eigvalsh(rho)

    if np.min(eigenvalues) < -atol:
        raise ValueError("La matrice densité doit être positive.")

    return rho


def validate_unitary(
    operator: np.ndarray,
    dimension: int = 2,
    atol: float = 1e-9,
) -> np.ndarray:
    """Vérifie U†U = I."""

    operator = validate_matrix(
        operator,
        (dimension, dimension),
        "unitary",
    )

    if not np.allclose(
        operator.conj().T @ operator,
        np.eye(dimension),
        atol=atol,
    ):
        raise ValueError("L'opérateur n'est pas unitaire.")

    return operator


def eigenbasis_pauli(
    op: np.ndarray,
) -> list[tuple[float, np.ndarray]]:
    """
    Retourne les couples (valeur propre, vecteur propre)
    d'un observable hermitien 2x2.
    """

    op = validate_matrix(op, (2, 2), "observable")

    if not np.allclose(op, op.conj().T, atol=EPS):
        raise ValueError("L'observable doit être hermitien.")

    vals, vecs = np.linalg.eigh(op)

    return [
        (float(np.real(vals[i])), vecs[:, i])
        for i in range(len(vals))
    ]


# ============================================================
# 1. MEGIDISH ET AL. (2013)
# INTRICATION ENTRE PHOTONS QUI N'ONT PAS COEXISTÉ
# ============================================================

def _etat_photon_4_apres_echange(
    v1: np.ndarray,
    bell_23: np.ndarray,
) -> tuple[float, Optional[np.ndarray]]:
    """
    Séquence temporelle :

    t1 : création de la paire 1-2.
    t2 : mesure du photon 1.
    t3 : création de la paire 3-4.
    t4 : projection de Bell sur 2-3.
    t5 : état conditionnel du photon 4.

    Aucun état conjoint 1-4 n'est construit.

    Retour :
        probabilité conjointe des deux résultats,
        état normalisé conditionnel du photon 4.
    """

    v1 = validate_matrix(v1, (2,), "v1")
    bell_23 = validate_matrix(bell_23, (4,), "bell_23")

    phi_plus_12 = BELL_STATES["Phi+"].reshape(2, 2)

    # Projection du photon 1.
    psi_2_non_norm = np.conj(v1) @ phi_plus_12

    p_m1 = float(
        np.real(np.vdot(psi_2_non_norm, psi_2_non_norm))
    )

    if p_m1 < PROB_EPS:
        return 0.0, None

    psi_2 = psi_2_non_norm / np.sqrt(p_m1)

    # État des photons 2, 3 et 4.
    psi_234 = np.kron(
        psi_2,
        BELL_STATES["Phi+"],
    ).reshape(4, 2)

    # Projection de Bell sur les photons 2 et 3.
    psi_4_non_norm = np.conj(bell_23) @ psi_234

    p_bell_given_m1 = float(
        np.real(np.vdot(psi_4_non_norm, psi_4_non_norm))
    )

    if p_bell_given_m1 < PROB_EPS:
        return 0.0, None

    p_joint = p_m1 * p_bell_given_m1

    psi_4 = (
        psi_4_non_norm
        / np.sqrt(p_bell_given_m1)
    )

    return p_joint, psi_4


def correlateur_temporel(
    op1: np.ndarray,
    op4: np.ndarray,
    bell_label: Optional[str] = "Phi+",
) -> float:
    """
    Corrélation conditionnelle entre deux mesures temporelles.

    bell_label = "Phi+" :
        corrélation conditionnée au résultat de Bell Phi+.

    bell_label = None :
        moyenne sur les quatre résultats de Bell,
        sans sélection de résultat.

    Cette quantité conditionnelle ne constitue pas,
    à elle seule, un test de Bell sans hypothèses
    supplémentaires sur la sélection des événements.
    """

    if bell_label is not None and bell_label not in BELL_STATES:
        raise ValueError("Résultat de Bell inconnu.")

    cibles = (
        [bell_label]
        if bell_label is not None
        else list(BELL_STATES.keys())
    )

    numerateur = 0.0
    denominateur = 0.0

    for m1, v1 in eigenbasis_pauli(op1):

        for label in cibles:

            p_joint, psi_4 = _etat_photon_4_apres_echange(
                v1,
                BELL_STATES[label],
            )

            if psi_4 is None:
                continue

            exp_4 = float(
                np.real(np.vdot(psi_4, op4 @ psi_4))
            )

            numerateur += p_joint * m1 * exp_4
            denominateur += p_joint

    if denominateur < PROB_EPS:
        raise ZeroDivisionError(
            "Probabilité conditionnelle totale nulle."
        )

    return numerateur / denominateur


def simuler_megidish_2013() -> dict[str, float]:
    """Simulation des corrélations conditionnelles."""

    xx = correlateur_temporel(X, X, "Phi+")
    yy = correlateur_temporel(Y, Y, "Phi+")
    zz = correlateur_temporel(Z, Z, "Phi+")

    # Fidélité avec l'état Phi+.
    fidelite = (
        1.0 + xx - yy + zz
    ) / 4.0

    a0 = Z
    a1 = X

    b0 = (Z + X) / np.sqrt(2.0)
    b1 = (Z - X) / np.sqrt(2.0)

    def chsh(selection: Optional[str]) -> float:

        return abs(
            correlateur_temporel(a0, b0, selection)
            + correlateur_temporel(a0, b1, selection)
            + correlateur_temporel(a1, b0, selection)
            - correlateur_temporel(a1, b1, selection)
        )

    s_trie = chsh("Phi+")
    s_sans_tri = chsh(None)

    assert np.isclose(fidelite, 1.0, atol=EPS)
    assert np.isclose(s_trie, 2.0 * np.sqrt(2.0), atol=EPS)
    assert np.isclose(s_sans_tri, 0.0, atol=EPS)

    return {
        "XX_Phi+": xx,
        "YY_Phi+": yy,
        "ZZ_Phi+": zz,
        "fidelite_Phi+": fidelite,
        "CHSH_conditionnel_Phi+": s_trie,
        "CHSH_sans_selection": s_sans_tri,
    }


# ============================================================
# 2. LEGGETT-GARG (1985)
# CORRÉLATIONS TEMPORELLES
# ============================================================

def _u_precession_x(theta: float) -> np.ndarray:
    """Évolution unitaire exp(-i theta X / 2)."""

    return (
        np.cos(theta / 2.0) * I2
        - 1j * np.sin(theta / 2.0) * X
    )


def _correlateur_lgi(
    rho0: np.ndarray,
    t_i: float,
    t_j: float,
    omega: float,
) -> float:
    """
    Corrélation de deux mesures projectives successives
    de Z aux instants ti et tj.

    Le premier résultat est conservé dans la moyenne.
    La mesure intermédiaire modifie donc l'état.
    """

    rho0 = validate_density_matrix(rho0)

    if t_j < t_i:
        raise ValueError("Il faut t_j >= t_i.")

    if omega < 0:
        raise ValueError("omega doit être positif ou nul.")

    projecteurs = {
        +1: np.array(
            [[1, 0], [0, 0]],
            dtype=np.complex128,
        ),
        -1: np.array(
            [[0, 0], [0, 1]],
            dtype=np.complex128,
        ),
    }

    u_i = _u_precession_x(omega * t_i)
    u_ij = _u_precession_x(omega * (t_j - t_i))

    rho_i = u_i @ rho0 @ u_i.conj().T

    corr = 0.0

    for q_i, pi_i in projecteurs.items():

        p_i = float(
            np.real(np.trace(pi_i @ rho_i))
        )

        if p_i < PROB_EPS:
            continue

        rho_post = (
            pi_i @ rho_i @ pi_i
        ) / p_i

        rho_j = (
            u_ij @ rho_post @ u_ij.conj().T
        )

        for q_j, pi_j in projecteurs.items():

            p_j = float(
                np.real(np.trace(pi_j @ rho_j))
            )

            corr += q_i * q_j * p_i * p_j

    return corr


def simuler_leggett_garg_1985(
    theta: float = np.pi / 3.0,
) -> dict[str, float]:
    """
    Calcule :

        K3 = C12 + C23 - C13

    La borne classique de Leggett-Garg considérée ici
    est K3 <= 1, avec -3 <= K3.

    Le modèle classique est une chaîne de Markov
    symétrique avec une probabilité de bascule identique
    à celle d'une transition quantique sur un intervalle.
    """

    if not np.isfinite(theta):
        raise ValueError("theta doit être fini.")

    rho0 = np.array(
        [[1, 0], [0, 0]],
        dtype=np.complex128,
    )

    omega = 1.0
    tau = theta / omega

    c12 = _correlateur_lgi(
        rho0, 0.0, tau, omega
    )

    c23 = _correlateur_lgi(
        rho0, tau, 2.0 * tau, omega
    )

    c13 = _correlateur_lgi(
        rho0, 0.0, 2.0 * tau, omega
    )

    k3_quantique = c12 + c23 - c13

    # Modèle classique de Markov.
    p_flip = float(
        np.sin(theta / 2.0) ** 2
    )

    c12_classique = 1.0 - 2.0 * p_flip
    c13_classique = c12_classique ** 2

    k3_classique = (
        2.0 * c12_classique
        - c13_classique
    )

    # Test NSIT.
    u_tau = _u_precession_x(theta)
    u_2tau = _u_precession_x(2.0 * theta)

    rho_t3_sans_t2 = (
        u_2tau @ rho0 @ u_2tau.conj().T
    )

    p_plus_sans_t2 = float(
        np.real(rho_t3_sans_t2[0, 0])
    )

    rho_t2 = (
        u_tau @ rho0 @ u_tau.conj().T
    )

    p_plus_avec_t2 = 0.0

    for idx in (0, 1):

        p_t2 = float(
            np.real(rho_t2[idx, idx])
        )

        proj = np.zeros(
            (2, 2),
            dtype=np.complex128,
        )

        proj[idx, idx] = 1.0

        rho_t3_cond = (
            u_tau @ proj @ u_tau.conj().T
        )

        p_plus_avec_t2 += (
            p_t2
            * float(np.real(rho_t3_cond[0, 0]))
        )

    if np.isclose(theta, np.pi / 3.0):

        assert np.isclose(k3_quantique, 1.5)
        assert np.isclose(k3_classique, 0.75)

        assert np.isclose(
            p_plus_sans_t2, 0.25
        )

        assert np.isclose(
            p_plus_avec_t2, 0.625
        )

    return {
        "theta_rad": float(theta),
        "C12": c12,
        "C23": c23,
        "C13": c13,
        "K3_quantique": k3_quantique,
        "K3_markov_classique": k3_classique,
        "P_plus_t3_sans_mesure_t2": p_plus_sans_t2,
        "P_plus_t3_avec_mesure_t2": p_plus_avec_t2,
        "NSIT_ecart": abs(
            p_plus_sans_t2 - p_plus_avec_t2
        ),
    }


# ============================================================
# 3. FITZSIMONS, JONES ET VEDRAL (2015)
# PSEUDO-MATRICES DE DENSITÉ
# ============================================================

def canal_depolarisant(
    rho: np.ndarray,
    p: float,
) -> np.ndarray:
    """
    Canal dépolarisant CPTP :

        E(rho) = (1-p)rho + p Tr(rho) I/2

    p appartient à [0,1].
    """

    if not 0.0 <= p <= 1.0:
        raise ValueError("p doit appartenir à [0,1].")

    rho = validate_matrix(
        rho,
        (2, 2),
        "rho",
    )

    return (
        (1.0 - p) * rho
        + p * np.trace(rho) * I2 / 2.0
    )


def construire_pdm_temporelle(
    rho0: np.ndarray,
    canal: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """
    Construit la pseudo-matrice de densité à deux instants :

        R = 1/4 sum_ij
            <sigma_i(t1) sigma_j(t2)>
            sigma_i tensor sigma_j

    La corrélation temporelle utilise l'instrument
    projectif de Lüders.

    Pour un observable de Pauli sigma_i :

        sum_a a P_a rho P_a
        = 1/2 {sigma_i, rho}

    Le canal agit après la première mesure.

    R n'est pas nécessairement positive.
    Cette non-positivité est une propriété attendue
    des corrélations temporelles.
    """

    rho0 = validate_density_matrix(rho0)

    r_mat = np.zeros(
        (4, 4),
        dtype=np.complex128,
    )

    cles = ("I", "X", "Y", "Z")

    for ki in cles:

        si = PAULIS[ki]

        for kj in cles:

            sj = PAULIS[kj]

            if ki == "I" and kj == "I":

                exp_val = 1.0

            elif kj == "I":

                exp_val = float(
                    np.real(np.trace(si @ rho0))
                )

            elif ki == "I":

                rho_final = validate_density_matrix(
                    canal(rho0),
                    dimension=2,
                )

                exp_val = float(
                    np.real(np.trace(sj @ rho_final))
                )

            else:

                exp_val = 0.0

                for a in (+1, -1):

                    proj_i = (
                        I2 + a * si
                    ) / 2.0

                    rho_branche = (
                        proj_i @ rho0 @ proj_i
                    )

                    p_a = float(
                        np.real(np.trace(rho_branche))
                    )

                    if p_a < PROB_EPS:
                        continue

                    rho_conditionnelle = (
                        rho_branche / p_a
                    )

                    rho_t2 = validate_density_matrix(
                        canal(rho_conditionnelle),
                        dimension=2,
                    )

                    exp_val += (
                        a * p_a
                        * float(
                            np.real(
                                np.trace(sj @ rho_t2)
                            )
                        )
                    )

            r_mat += (
                exp_val * np.kron(si, sj)
            )

    r_mat /= 4.0

    return r_mat


def mesure_causalite_f(
    r_mat: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    Calcule :

        f(R) = ||R||_1 - 1
             = somme_k |lambda_k| - 1

    où lambda_k sont les valeurs propres de R.

    Cette quantité correspond à l'excès de norme trace
    de la pseudo-matrice par rapport à une matrice
    densité positive de trace 1.

    f = 0 n'implique pas l'absence de toute
    corrélation temporelle.
    """

    r_mat = validate_matrix(
        r_mat,
        (4, 4),
        "PDM",
    )

    if not np.allclose(
        r_mat,
        r_mat.conj().T,
        atol=1e-9,
    ):
        raise ValueError(
            "La pseudo-matrice doit être hermitienne."
        )

    if not np.isclose(
        np.trace(r_mat),
        1.0,
        atol=1e-9,
    ):
        raise ValueError(
            "La trace de la PDM doit être égale à 1."
        )

    vals = np.linalg.eigvalsh(r_mat)

    f_value = float(
        np.sum(np.abs(vals)) - 1.0
    )

    # Protection contre les résidus numériques.
    if abs(f_value) < EPS:
        f_value = 0.0

    return f_value, vals


def simuler_pseudo_densite_2015(
) -> dict[str, dict[str, object]]:
    """Compare une PDM spatiale et plusieurs PDM temporelles."""

    phi = BELL_STATES["Phi+"]

    rho_bell = np.outer(
        phi,
        phi.conj(),
    )

    f_bell, v_bell = mesure_causalite_f(
        rho_bell
    )

    rho_mixte = I2 / 2.0

    r_id = construire_pdm_temporelle(
        rho_mixte,
        lambda rho: rho,
    )

    f_id, v_id = mesure_causalite_f(r_id)

    r_dep50 = construire_pdm_temporelle(
        rho_mixte,
        lambda rho: canal_depolarisant(rho, 0.5),
    )

    f_dep50, v_dep50 = mesure_causalite_f(
        r_dep50
    )

    r_dep80 = construire_pdm_temporelle(
        rho_mixte,
        lambda rho: canal_depolarisant(rho, 0.8),
    )

    f_dep80, v_dep80 = mesure_causalite_f(
        r_dep80
    )

    rho_0 = np.outer(
        KET_0,
        KET_0.conj(),
    )

    r_had = construire_pdm_temporelle(
        rho_0,
        lambda rho: H @ rho @ H.conj().T,
    )

    f_had, v_had = mesure_causalite_f(
        r_had
    )

    # Assertions de référence.
    assert np.isclose(f_bell, 0.0)
    assert np.isclose(f_id, 1.0)
    assert np.isclose(f_dep50, 0.25)
    assert np.isclose(f_dep80, 0.0)
    assert np.isclose(f_had, 1.0)

    for mat in (r_id, r_dep50, r_dep80, r_had):

        assert np.isclose(
            np.trace(mat),
            1.0,
        )

        assert np.allclose(
            mat,
            mat.conj().T,
        )

    def resultat(
        f: float,
        vals: np.ndarray,
    ) -> dict[str, object]:

        return {
            "f": float(f),
            "valeurs_propres": np.round(
                vals, 8
            ).tolist(),
        }

    return {
        "spatial_Bell": resultat(
            f_bell, v_bell
        ),

        "temporel_identite": resultat(
            f_id, v_id
        ),

        "temporel_depol_0.5": resultat(
            f_dep50, v_dep50
        ),

        "temporel_depol_0.8": resultat(
            f_dep80, v_dep80
        ),

        "temporel_Hadamard": resultat(
            f_had, v_had
        ),
    }


# ============================================================
# 4. QUANTUM SWITCH
# ORDRE CAUSAL INDÉFINI
# ============================================================

def operateur_quantum_switch(
    a_gate: np.ndarray,
    b_gate: np.ndarray,
) -> np.ndarray:
    """
    Quantum switch pour deux portes unitaires :

        S(A,B) =
          |0><0| tensor (BA)
          +
          |1><1| tensor (AB)

    Le premier qubit est le contrôle.
    Le second est le système cible.

    Ce prototype porte sur des portes unitaires,
    et non sur la caractérisation générale
    des processus à ordre causal indéfini.
    """

    a_gate = validate_unitary(a_gate)
    b_gate = validate_unitary(b_gate)

    proj_0 = np.array(
        [[1, 0], [0, 0]],
        dtype=np.complex128,
    )

    proj_1 = np.array(
        [[0, 0], [0, 1]],
        dtype=np.complex128,
    )

    return (
        np.kron(proj_0, b_gate @ a_gate)
        +
        np.kron(proj_1, a_gate @ b_gate)
    )


def trace_partielle_cible(
    rho_ct: np.ndarray,
) -> np.ndarray:
    """Trace sur la cible : conservation du contrôle."""

    rho_ct = validate_matrix(
        rho_ct,
        (4, 4),
        "rho_ct",
    )

    return np.einsum(
        "ikjk->ij",
        rho_ct.reshape(2, 2, 2, 2),
    )


def trace_partielle_controle(
    rho_ct: np.ndarray,
) -> np.ndarray:
    """Trace sur le contrôle : conservation de la cible."""

    rho_ct = validate_matrix(
        rho_ct,
        (4, 4),
        "rho_ct",
    )

    return np.einsum(
        "ikil->kl",
        rho_ct.reshape(2, 2, 2, 2),
    )


def simuler_quantum_switch(
) -> dict[str, dict[str, float]]:
    """
    Compare :

    1. Ordre fixe.
    2. Mélange classique des ordres.
    3. Superposition cohérente des ordres.

    L'observable est la probabilité du résultat
    |-> sur le qubit de contrôle.

    L'égalité des états réduits de la cible est
    également vérifiée pour les deux dernières
    configurations.
    """

    rho_t = np.outer(
        KET_0,
        KET_0.conj(),
    )

    rho_c_plus = np.outer(
        KET_PLUS,
        KET_PLUS.conj(),
    )

    rho_c_mixte = I2 / 2.0

    proj_minus = np.outer(
        KET_MINUS,
        KET_MINUS.conj(),
    )

    resultats = {}

    cas = (
        ("anti_commutent_X_Z", X, Z),
        ("commutent_X_X", X, X),
    )

    for nom, a_gate, b_gate in cas:

        s_ab = operateur_quantum_switch(
            a_gate,
            b_gate,
        )

        # ----------------------------------------------------
        # Ordre fixe : A puis B.
        # ----------------------------------------------------

        u_fixe = np.kron(
            I2,
            b_gate @ a_gate,
        )

        rho_initial_fixe = np.kron(
            rho_c_plus,
            rho_t,
        )

        rho_fixe = (
            u_fixe
            @ rho_initial_fixe
            @ u_fixe.conj().T
        )

        rho_controle_fixe = trace_partielle_cible(
            rho_fixe
        )

        p_minus_fixe = float(
            np.real(
                np.trace(
                    proj_minus @ rho_controle_fixe
                )
            )
        )

        # ----------------------------------------------------
        # Mélange classique des ordres.
        # ----------------------------------------------------

        rho_initial_classique = np.kron(
            rho_c_mixte,
            rho_t,
        )

        rho_classique = (
            s_ab
            @ rho_initial_classique
            @ s_ab.conj().T
        )

        rho_controle_classique = trace_partielle_cible(
            rho_classique
        )

        p_minus_classique = float(
            np.real(
                np.trace(
                    proj_minus @ rho_controle_classique
                )
            )
        )

        # ----------------------------------------------------
        # Superposition quantique des ordres.
        # ----------------------------------------------------

        rho_initial_quantique = np.kron(
            rho_c_plus,
            rho_t,
        )

        rho_quantique = (
            s_ab
            @ rho_initial_quantique
            @ s_ab.conj().T
        )

        rho_controle_quantique = trace_partielle_cible(
            rho_quantique
        )

        p_minus_quantique = float(
            np.real(
                np.trace(
                    proj_minus @ rho_controle_quantique
                )
            )
        )

        # ----------------------------------------------------
        # Marginale de la cible.
        # ----------------------------------------------------

        cible_quantique = trace_partielle_controle(
            rho_quantique
        )

        cible_classique = trace_partielle_controle(
            rho_classique
        )

        ecart_cible = float(
            np.linalg.norm(
                cible_quantique - cible_classique
            )
        )

        assert np.isclose(
            ecart_cible,
            0.0,
            atol=EPS,
        )

        resultats[nom] = {
            "P_minus_ordre_fixe": p_minus_fixe,
            "P_minus_melange_classique": p_minus_classique,
            "P_minus_quantum_switch": p_minus_quantique,
            "ecart_marginal_cible": ecart_cible,
        }

    # Vérifications analytiques des cas de référence.
    assert np.isclose(
        resultats["anti_commutent_X_Z"][
            "P_minus_ordre_fixe"
        ],
        0.0,
    )

    assert np.isclose(
        resultats["anti_commutent_X_Z"][
            "P_minus_melange_classique"
        ],
        0.5,
    )

    assert np.isclose(
        resultats["anti_commutent_X_Z"][
            "P_minus_quantum_switch"
        ],
        1.0,
    )

    assert np.isclose(
        resultats["commutent_X_X"][
            "P_minus_quantum_switch"
        ],
        0.0,
    )

    return resultats


# ============================================================
# 5. TESTS TRANSVERSAUX
# ============================================================

def executer_tests_transversaux() -> dict[str, bool]:
    """
    Tests élémentaires indépendants des simulations.

    Vérifie :
    - matrices de Pauli ;
    - normalisation des états de Bell ;
    - unitarité de Hadamard ;
    - positivité du canal dépolarisant ;
    - complétude de la base de Bell ;
    - hermiticité des PDM.
    """

    tests = {}

    for name, op in PAULIS.items():

        tests[f"pauli_{name}_hermitien"] = bool(
            np.allclose(op, op.conj().T)
        )

    tests["hadamard_unitaire"] = bool(
        np.allclose(
            H.conj().T @ H,
            I2,
        )
    )

    for name, state in BELL_STATES.items():

        tests[f"bell_{name}_normalise"] = bool(
            np.isclose(
                np.vdot(state, state).real,
                1.0,
            )
        )

    completeness = sum(
        np.outer(state, state.conj())
        for state in BELL_STATES.values()
    )

    tests["base_bell_complete"] = bool(
        np.allclose(
            completeness,
            np.eye(4),
        )
    )

    rho = np.outer(
        KET_PLUS,
        KET_PLUS.conj(),
    )

    for p in (0.0, 0.25, 0.5, 0.8, 1.0):

        rho_out = canal_depolarisant(
            rho,
            p,
        )

        tests[f"canal_depolarisant_{p}"] = bool(
            np.isclose(np.trace(rho_out), 1.0)
            and np.min(
                np.linalg.eigvalsh(rho_out)
            ) >= -EPS
        )

    for value in tests.values():

        if not value:
            raise AssertionError(
                "Échec d'un test transversal."
            )

    return tests


# ============================================================
# 6. RAPPORT PRINCIPAL
# ============================================================

def main() -> None:

    print("=" * 68)
    print("HOLO-RESOLUTION")
    print("TEMPORAL QUANTUM FOUNDATIONS")
    print("=" * 68)

    print("\n[1] TESTS TRANSVERSAUX")

    tests = executer_tests_transversaux()

    for name, passed in tests.items():

        print(
            f"  {name}: "
            f"{'OK' if passed else 'ECHEC'}"
        )

    print(
        f"\n  Total : {len(tests)} tests réussis."
    )

    print("\n[2] MEGIDISH — INTRICATION TEMPORELLE")

    for key, value in simuler_megidish_2013().items():

        print(f"  {key}: {value:.8f}")

    print("\n[3] LEGGETT-GARG — CORRELATIONS TEMPORELLES")

    for key, value in simuler_leggett_garg_1985().items():

        print(f"  {key}: {value:.8f}")

    print("\n[4] PSEUDO-MATRICES DE DENSITE")

    for case, details in simuler_pseudo_densite_2015().items():

        print(f"\n  {case}")

        print(
            f"    f(R): {details['f']:.8f}"
        )

        print(
            f"    Valeurs propres: "
            f"{details['valeurs_propres']}"
        )

    print("\n[5] QUANTUM SWITCH")

    for case, details in simuler_quantum_switch().items():

        print(f"\n  {case}")

        for key, value in details.items():

            print(f"    {key}: {value:.8f}")

    print("\n" + "=" * 68)
    print("AUDIT NUMERIQUE TERMINE")
    print("Les assertions internes ont été satisfaites.")
    print("Aucune conclusion ontologique n'est déduite.")
    print("=" * 68)


if __name__ == "__main__":
    main()
