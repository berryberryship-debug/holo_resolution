"""
quantum_channels.py

Canal quantique CPTP de fuite d'amplitude :
    H_in  = C²
    H_out = C³

Le module fournit :
    - les opérateurs de Kraus ;
    - l'application du canal ;
    - la vérification de complétude ;
    - un audit numérique de la covariance par déphasage.

Convention :
    base d'entrée  : |0>, |1>
    base de sortie : |0>, |1>, |2>

Le troisième niveau représente le niveau de fuite.
"""

from __future__ import annotations

import numpy as np


DEFAULT_ATOL = 1e-10


def _validate_probability(p: float) -> float:
    """Vérifie que p est une probabilité réelle dans [0, 1]."""
    if isinstance(p, (bool, np.bool_)):
        raise TypeError("p doit être une valeur numérique réelle.")

    if not isinstance(p, (int, float, np.integer, np.floating)):
        raise TypeError("p doit être une valeur numérique réelle.")

    p = float(p)

    if not np.isfinite(p):
        raise ValueError("p doit être fini.")

    if not 0.0 <= p <= 1.0:
        raise ValueError("p doit appartenir à l'intervalle [0, 1].")

    return p


def _validate_density_matrix(
    rho: np.ndarray,
    dimension: int,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Vérifie la validité d'une matrice de densité.

    Conditions :
        - dimension correcte ;
        - coefficients finis ;
        - hermiticité ;
        - trace égale à 1 ;
        - semi-définie positive.
    """
    matrix = np.asarray(rho, dtype=np.complex128)

    if matrix.shape != (dimension, dimension):
        raise ValueError(
            f"La matrice doit être de dimension "
            f"{dimension}x{dimension}."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError("La matrice contient des valeurs non finies.")

    if not np.allclose(
        matrix,
        matrix.conj().T,
        atol=atol,
        rtol=0.0,
    ):
        raise ValueError("La matrice doit être hermitienne.")

    trace = np.trace(matrix)

    if abs(trace.imag) > atol or not np.isclose(
        trace.real,
        1.0,
        atol=atol,
        rtol=0.0,
    ):
        raise ValueError("La matrice doit avoir une trace égale à 1.")

    hermitian = 0.5 * (matrix + matrix.conj().T)
    eigenvalues = np.linalg.eigvalsh(hermitian)

    if np.min(eigenvalues) < -atol:
        raise ValueError("La matrice doit être semi-définie positive.")

    return matrix


def amplitude_leakage_kraus(
    p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construit les opérateurs de Kraus du canal de fuite.

    K0 = [[1, 0],
          [0, sqrt(1-p)],
          [0, 0]]

    K1 = [[0, 0],
          [0, 0],
          [0, sqrt(p)]]

    Ils satisfont :
        K0† K0 + K1† K1 = I_2

    Le canal est donc complètement positif et préserve la trace.
    """
    p = _validate_probability(p)

    k0 = np.array(
        [
            [1.0, 0.0],
            [0.0, np.sqrt(1.0 - p)],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    k1 = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, np.sqrt(p)],
        ],
        dtype=np.complex128,
    )

    return k0, k1


def trace_preservation_residual(p: float) -> float:
    """
    Calcule le résidu de complétude des opérateurs de Kraus.

    Résultat attendu :
        || somme(K†K) - I ||_F = 0
    """
    kraus = amplitude_leakage_kraus(p)

    completeness = sum(
        (k.conj().T @ k for k in kraus),
        start=np.zeros((2, 2), dtype=np.complex128),
    )

    identity = np.eye(2, dtype=np.complex128)

    return float(np.linalg.norm(completeness - identity, ord="fro"))


def apply_amplitude_leakage(
    rho: np.ndarray,
    p: float,
) -> np.ndarray:
    """
    Applique le canal à une matrice de densité 2x2.

    Phi(rho) = somme_k K_k rho K_k†

    Retour :
        matrice de densité 3x3.
    """
    rho = _validate_density_matrix(rho, dimension=2)
    kraus = amplitude_leakage_kraus(p)

    output = sum(
        (k @ rho @ k.conj().T for k in kraus),
        start=np.zeros((3, 3), dtype=np.complex128),
    )

    return _validate_density_matrix(output, dimension=3)


def dephase(rho: np.ndarray) -> np.ndarray:
    """
    Applique le déphasage complet dans la base de calcul.
    """
    matrix = np.asarray(rho, dtype=np.complex128)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("rho doit être une matrice carrée.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("rho contient des valeurs non finies.")

    return np.diag(np.diag(matrix)).astype(np.complex128)


def dio_covariance_residual(
    rho: np.ndarray,
    p: float,
) -> float:
    """
    Évalue numériquement la relation de covariance :

        Delta_3(Phi(rho)) = Phi(Delta_2(rho))

    Un résidu nul indique la covariance sur l'état testé.
    """
    rho = _validate_density_matrix(rho, dimension=2)

    left = dephase(apply_amplitude_leakage(rho, p))
    right = apply_amplitude_leakage(dephase(rho), p)

    return float(np.linalg.norm(left - right, ord="fro"))


__all__ = [
    "amplitude_leakage_kraus",
    "trace_preservation_residual",
    "apply_amplitude_leakage",
    "dephase",
    "dio_covariance_residual",
]
