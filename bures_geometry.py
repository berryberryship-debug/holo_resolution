"""
bures_geometry.py

Géométrie de Bures pour les états quantiques mixtes.

Fonctions :
    - uhlmann_fidelity(rho, sigma)
    - bures_distance(rho, sigma)
    - bures_metric_component(rho, dmu, dnu)
    - bures_metric_matrix(rho, derivatives)

Convention :
    g_B = F_Q / 4

La fidélité d'Uhlmann renvoyée est la fidélité au carré :
    F(rho, sigma) = [Tr sqrt(sqrt(rho) sigma sqrt(rho))]²

La distance de Bures est :
    D_B = sqrt(2 * (1 - sqrt(F)))

Dépendance :
    NumPy

Validation :
    Les matrices d'état sont vérifiées comme matrices de densité.
    Les dérivées doivent être hermitiennes et de trace nulle.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from coherence_measures import validate_density_matrix


DEFAULT_ATOL = 1e-10


def _validate_tolerance(atol: float) -> float:
    """Vérifie la tolérance numérique."""
    if isinstance(atol, (bool, np.bool_)):
        raise TypeError("atol doit être numérique.")

    atol = float(atol)

    if not np.isfinite(atol) or atol <= 0.0:
        raise ValueError("atol doit être positif et fini.")

    return atol


def _matrix_sqrt_psd(
    matrix: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Racine carrée hermitienne d'une matrice semi-définie positive.

    La décomposition spectrale est utilisée.
    Les petites valeurs propres négatives dues aux erreurs
    d'arrondi sont ramenées à zéro.
    """
    atol = _validate_tolerance(atol)

    hermitian = 0.5 * (matrix + matrix.conj().T)

    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)

    if np.min(eigenvalues) < -atol:
        raise ValueError(
            "La matrice n'est pas semi-définie positive."
        )

    eigenvalues = np.clip(eigenvalues, 0.0, None)

    return (
        eigenvectors
        * np.sqrt(eigenvalues)[np.newaxis, :]
    ) @ eigenvectors.conj().T


def _validate_pair(
    rho: np.ndarray,
    sigma: np.ndarray,
    atol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vérifie deux matrices de densité de même dimension."""
    rho = validate_density_matrix(rho, atol=atol)
    sigma = validate_density_matrix(sigma, atol=atol)

    if rho.shape != sigma.shape:
        raise ValueError(
            "Les deux matrices doivent avoir la même dimension."
        )

    return rho, sigma


def _validate_tangent(
    derivative: np.ndarray,
    dimension: int,
    atol: float,
) -> np.ndarray:
    """
    Vérifie une dérivée de matrice de densité.

    Une dérivée physique doit être :
        - de dimension correcte ;
        - finie ;
        - hermitienne ;
        - de trace nulle.
    """
    matrix = np.asarray(derivative, dtype=np.complex128)

    if matrix.shape != (dimension, dimension):
        raise ValueError(
            "La dérivée doit avoir la même dimension que rho."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "La dérivée contient des valeurs non finies."
        )

    if not np.allclose(
        matrix,
        matrix.conj().T,
        atol=atol,
        rtol=0.0,
    ):
        raise ValueError(
            "La dérivée doit être hermitienne."
        )

    if abs(np.trace(matrix)) > atol:
        raise ValueError(
            "La trace de la dérivée doit être nulle."
        )

    return 0.5 * (matrix + matrix.conj().T)


def uhlmann_fidelity(
    rho: np.ndarray,
    sigma: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Fidélité d'Uhlmann au carré :

        F(rho, sigma) =
        [Tr sqrt(sqrt(rho) sigma sqrt(rho))]²

    Calcul stable par valeurs singulières :

        F = ||sqrt(rho) sqrt(sigma)||_1²

    Cette formulation évite l'amplification numérique
    des très petites valeurs propres positives parasites.
    """
    atol = _validate_tolerance(atol)
    rho, sigma = _validate_pair(rho, sigma, atol)

    sqrt_rho = _matrix_sqrt_psd(rho, atol)
    sqrt_sigma = _matrix_sqrt_psd(sigma, atol)

    product = sqrt_rho @ sqrt_sigma

    singular_values = np.linalg.svd(
        product,
        compute_uv=False,
    )

    root_fidelity = float(np.sum(singular_values))
    fidelity = root_fidelity ** 2

    return float(np.clip(fidelity, 0.0, 1.0))

def bures_distance(
    rho: np.ndarray,
    sigma: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Distance de Bures :

        D_B(rho, sigma) = sqrt(2 * (1 - sqrt(F)))

    F est la fidélité d'Uhlmann au carré.
    """
    fidelity = uhlmann_fidelity(rho, sigma, atol)

    radicand = 2.0 * (1.0 - np.sqrt(fidelity))

    # Supprime les résidus d'arrondi au voisinage de zéro.
    rounding_tolerance = 32.0 * np.finfo(float).eps

    if radicand <= rounding_tolerance:
        return 0.0

    return float(np.sqrt(radicand))


def bures_metric_component(
    rho: np.ndarray,
    derivative_mu: np.ndarray,
    derivative_nu: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Composante de la métrique de Bures :

        g_mu_nu = 1/2 sum_ij
                  Re[(d_mu rho)_ij (d_nu rho)_ji]
                  / (lambda_i + lambda_j)

    Les dérivées sont exprimées dans la base propre de rho.

    Les termes dont le dénominateur est nul sont omis,
    conformément à la formule spectrale sur le support
    de l'état.

    Cette convention demande une attention particulière
    aux points de changement de rang.
    """
    atol = _validate_tolerance(atol)

    matrix = validate_density_matrix(rho, atol=atol)
    dimension = matrix.shape[0]

    d_mu = _validate_tangent(
        derivative_mu,
        dimension,
        atol,
    )

    d_nu = _validate_tangent(
        derivative_nu,
        dimension,
        atol,
    )

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    d_mu_eigen = (
        eigenvectors.conj().T
        @ d_mu
        @ eigenvectors
    )

    d_nu_eigen = (
        eigenvectors.conj().T
        @ d_nu
        @ eigenvectors
    )

    denominators = (
        eigenvalues[:, np.newaxis]
        + eigenvalues[np.newaxis, :]
    )

    valid = denominators > atol

    contributions = np.zeros_like(
        denominators,
        dtype=float,
    )

    products = np.real(
        d_mu_eigen * np.conjugate(d_nu_eigen)
    )

    contributions[valid] = (
        products[valid] / denominators[valid]
    )

    result = 0.5 * np.sum(contributions)

    return float(result)


def bures_metric_matrix(
    rho: np.ndarray,
    derivatives: Sequence[np.ndarray] | np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Construit la matrice métrique de Bures associée
    à une séquence ou un tableau NumPy de dérivées paramétriques.

    Si :
        derivatives = [d_rho/dx1, ..., d_rho/dxn]

    alors le résultat est une matrice n x n :

        G[i,j] = g_B(d_i, d_j)
    """
    if isinstance(derivatives, np.ndarray):
        if derivatives.ndim != 3:
            raise ValueError(
                "Un tableau NumPy de dérivées doit avoir la forme (n, d, d)."
            )

        derivative_items = [
            derivatives[index]
            for index in range(derivatives.shape[0])
        ]

    elif isinstance(derivatives, Sequence):
        derivative_items = list(derivatives)

    else:
        raise TypeError(
            "derivatives doit être une séquence ou un tableau NumPy "
            "de matrices."
        )

    if len(derivative_items) == 0:
        raise ValueError(
            "Il faut fournir au moins une dérivée."
        )

    matrix = validate_density_matrix(rho, atol=atol)

    dimension = len(derivative_items)

    validated = [
        _validate_tangent(
            derivative,
            matrix.shape[0],
            atol,
        )
        for derivative in derivative_items
    ]

    metric = np.zeros(
        (dimension, dimension),
        dtype=float,
    )

    for i in range(dimension):
        for j in range(i, dimension):
            value = bures_metric_component(
                matrix,
                validated[i],
                validated[j],
                atol,
            )

            metric[i, j] = value
            metric[j, i] = value

    return metric


__all__ = [
    "uhlmann_fidelity",
    "bures_distance",
    "bures_metric_component",
    "bures_metric_matrix",
]
