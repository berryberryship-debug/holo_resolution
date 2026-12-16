"""
pure_state_geometry.py

Géométrie quantique des états purs.

Objets :
    - Tenseur géométrique quantique (QGT).
    - Métrique de Fubini-Study.
    - Courbure de Berry.

Convention :
    Q_mu_nu = <d_mu psi | (I - |psi><psi|) | d_nu psi>

    g_mu_nu = Re(Q_mu_nu)

    F_mu_nu = -2 Im(Q_mu_nu)

Les états sont des vecteurs normalisés dans un espace
de Hilbert de dimension finie.

Les dérivées paramétriques sont fournies explicitement.
Aucune différentiation numérique n'est effectuée.

Dépendance :
    NumPy
"""

from __future__ import annotations

import numpy as np


DEFAULT_ATOL = 1e-10


def _validate_state(
    psi: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """Vérifie et retourne un vecteur d'état pur normalisé."""
    state = np.asarray(psi, dtype=np.complex128)

    if state.ndim != 1 or state.size == 0:
        raise ValueError("psi doit être un vecteur non vide.")

    if not np.all(np.isfinite(state)):
        raise ValueError("psi contient des valeurs non finies.")

    norm_squared = float(np.vdot(state, state).real)

    if not np.isclose(
        norm_squared,
        1.0,
        atol=atol,
        rtol=0.0,
    ):
        raise ValueError("psi doit être normalisé.")

    return state


def _validate_derivatives(
    derivatives: np.ndarray,
    dimension: int,
) -> np.ndarray:
    """
    Vérifie une collection de dérivées paramétriques.

    Convention de forme :
        (nombre de paramètres, dimension de Hilbert)
    """
    matrix = np.asarray(
        derivatives,
        dtype=np.complex128,
    )

    if matrix.ndim == 1:
        matrix = matrix[np.newaxis, :]

    if matrix.ndim != 2:
        raise ValueError(
            "Les dérivées doivent former une matrice 2D."
        )

    if matrix.shape[0] == 0:
        raise ValueError("Au moins une dérivée est nécessaire.")

    if matrix.shape[1] != dimension:
        raise ValueError(
            "La dimension des dérivées ne correspond pas à psi."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Les dérivées contiennent des valeurs non finies."
        )

    return matrix


def quantum_geometric_tensor(
    psi: np.ndarray,
    derivatives: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Calcule le tenseur géométrique quantique.

    Q_mu_nu =
        <d_mu psi |
        (I - |psi><psi|) |
        d_nu psi>

    La projection élimine la composante parallèle à psi,
    rendant le tenseur invariant sous changement de phase
    locale de l'état.

    Retour :
        Matrice complexe de dimension n_paramètres x n_paramètres.
    """
    state = _validate_state(psi, atol)

    derivative_matrix = _validate_derivatives(
        derivatives,
        state.size,
    )

    # Projection orthogonale au vecteur d'état.
    overlaps = derivative_matrix @ state.conj()

    projected = (
        derivative_matrix
        - overlaps[:, np.newaxis] * state[np.newaxis, :]
    )

    # Q_mu_nu = <projected_mu | projected_nu>
    qgt = projected.conj() @ projected.T

    # Réduit les faibles défauts d'hermiticité numériques.
    qgt = 0.5 * (qgt + qgt.conj().T)

    return qgt


def fubini_study_metric(
    psi: np.ndarray,
    derivatives: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Calcule la métrique réelle de Fubini-Study :

        g_mu_nu = Re(Q_mu_nu)
    """
    qgt = quantum_geometric_tensor(
        psi,
        derivatives,
        atol,
    )

    metric = np.real(qgt)

    return 0.5 * (metric + metric.T)


def berry_curvature(
    psi: np.ndarray,
    derivatives: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Calcule la courbure de Berry paramétrique :

        F_mu_nu = -2 Im(Q_mu_nu)

    Convention de signe explicitement fixée.
    """
    qgt = quantum_geometric_tensor(
        psi,
        derivatives,
        atol,
    )

    curvature = -2.0 * np.imag(qgt)

    return 0.5 * (curvature - curvature.T)


def pure_state_geometry(
    psi: np.ndarray,
    derivatives: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> dict[str, np.ndarray]:
    """
    Calcule les trois objets géométriques simultanément.

    Retour :
        {
            "qgt": tenseur géométrique quantique,
            "metric": métrique de Fubini-Study,
            "berry_curvature": courbure de Berry
        }
    """
    qgt = quantum_geometric_tensor(
        psi,
        derivatives,
        atol,
    )

    metric = 0.5 * (
        np.real(qgt) + np.real(qgt).T
    )

    curvature = -2.0 * np.imag(qgt)
    curvature = 0.5 * (curvature - curvature.T)

    return {
        "qgt": qgt,
        "metric": metric,
        "berry_curvature": curvature,
    }


__all__ = [
    "quantum_geometric_tensor",
    "fubini_study_metric",
    "berry_curvature",
    "pure_state_geometry",
]
