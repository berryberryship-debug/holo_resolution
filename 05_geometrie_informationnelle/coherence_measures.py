"""
coherence_measures.py

Mesures de cohérence quantique dans une base de référence fixée.

Mesures implémentées :
    S(rho)   : entropie de von Neumann, en bits.
    C_r      : cohérence relative à l'entropie.
    C_l1     : norme l1 de cohérence.

Convention :
    La base de référence est la base de calcul.
    La déphasing Delta supprime les termes hors diagonale.

Dépendance :
    NumPy
"""

from __future__ import annotations

import numpy as np


DEFAULT_ATOL = 1e-10


def validate_density_matrix(
    rho: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Vérifie qu'une matrice est une matrice de densité valide.

    Conditions :
        - matrice carrée non vide ;
        - coefficients finis ;
        - hermiticité ;
        - trace égale à 1 ;
        - semi-définie positive.
    """
    matrix = np.asarray(rho, dtype=np.complex128)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("rho doit être une matrice carrée.")

    if matrix.shape[0] == 0:
        raise ValueError("rho ne peut pas être vide.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("rho contient des valeurs non finies.")

    if not np.allclose(
        matrix,
        matrix.conj().T,
        atol=atol,
        rtol=0.0,
    ):
        raise ValueError("rho doit être hermitienne.")

    trace = np.trace(matrix)

    if abs(trace.imag) > atol or not np.isclose(
        trace.real,
        1.0,
        atol=atol,
        rtol=0.0,
    ):
        raise ValueError("La trace de rho doit être égale à 1.")

    hermitian = 0.5 * (matrix + matrix.conj().T)
    eigenvalues = np.linalg.eigvalsh(hermitian)

    if np.min(eigenvalues) < -atol:
        raise ValueError("rho doit être semi-définie positive.")

    return hermitian


def _entropy_from_probabilities(
    probabilities: np.ndarray,
) -> float:
    """
    Calcule l'entropie de Shannon en bits.

    Les probabilités nulles ne contribuent pas à l'entropie.
    """
    probabilities = np.asarray(probabilities, dtype=float)

    positive = probabilities[probabilities > 0.0]

    if positive.size == 0:
        return 0.0

    return float(-np.sum(positive * np.log2(positive)))


def von_neumann_entropy(
    rho: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Entropie de von Neumann :

        S(rho) = -Tr(rho log2(rho))

    Le calcul est effectué à partir des valeurs propres.
    """
    matrix = validate_density_matrix(rho, atol=atol)

    eigenvalues = np.linalg.eigvalsh(matrix)

    eigenvalues = np.clip(eigenvalues, 0.0, 1.0)

    return _entropy_from_probabilities(eigenvalues)


def relative_entropy_coherence(
    rho: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Cohérence relative à l'entropie :

        C_r(rho) = S(Delta(rho)) - S(rho)

    Delta(rho) désigne le déphasage complet
    dans la base de référence.
    """
    matrix = validate_density_matrix(rho, atol=atol)

    diagonal_probabilities = np.real(np.diag(matrix))

    diagonal_entropy = _entropy_from_probabilities(
        diagonal_probabilities
    )

    quantum_entropy = von_neumann_entropy(matrix, atol=atol)

    coherence = diagonal_entropy - quantum_entropy

    if coherence < -atol:
        raise ArithmeticError(
            "Cohérence relative négative au-delà de la tolérance."
        )

    return float(max(0.0, coherence))


def l1_coherence(
    rho: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Norme l1 de cohérence :

        C_l1(rho) = somme_{i != j} |rho_ij|

    La somme porte sur tous les termes hors diagonale.
    """
    matrix = validate_density_matrix(rho, atol=atol)

    off_diagonal = matrix - np.diag(np.diag(matrix))

    return float(np.sum(np.abs(off_diagonal)))


def coherence_profile(
    rho: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> dict[str, float]:
    """
    Produit un profil regroupant les mesures principales.

    Retour :
        {
            "von_neumann_entropy": ...,
            "relative_entropy_coherence": ...,
            "l1_coherence": ...
        }
    """
    matrix = validate_density_matrix(rho, atol=atol)

    return {
        "von_neumann_entropy": von_neumann_entropy(
            matrix,
            atol=atol,
        ),
        "relative_entropy_coherence": relative_entropy_coherence(
            matrix,
            atol=atol,
        ),
        "l1_coherence": l1_coherence(
            matrix,
            atol=atol,
        ),
    }


__all__ = [
    "validate_density_matrix",
    "von_neumann_entropy",
    "relative_entropy_coherence",
    "l1_coherence",
    "coherence_profile",
]
