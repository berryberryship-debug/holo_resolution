
"""
bures_geometry.py

Géométrie de Bures pour états quantiques mixtes.

Fonctions publiques :
    uhlmann_fidelity(rho, sigma)
    bures_distance(rho, sigma)
    bures_metric_component(rho, dmu, dnu)
    bures_metric_matrix(rho, derivatives)

Conventions :
    Fidélité Uhlmann au carré :

        F(rho, sigma) =
            [Tr(sqrt(sqrt(rho) sigma sqrt(rho)))]**2

    Distance de Bures :

        D_B(rho, sigma) = sqrt(2 * (1 - sqrt(F)))

    Métrique de Bures :

        g_B = F_Q / 4

    Composante spectrale :

        g_B(A, B) =
            1/2 sum_ij Re(A_ij * conjugate(B_ij))
            / (lambda_i + lambda_j)

    Les contributions dont le dénominateur est exactement nul
    sont omises. La formule décrit la métrique sur les directions
    tangentes compatibles avec le support de l'état.

Précautions :
    - Les matrices de densité sont validées par
      coherence_measures.validate_density_matrix.
    - Les petites valeurs propres négatives admises par la tolérance
      sont projetées à zéro pour les calculs spectraux.
    - Les petites valeurs propres positives sont conservées.
    - Aux frontières de l'espace des états, les directions qui
      modifient le rang peuvent ne pas avoir une métrique finie.

Dépendances :
    NumPy
    coherence_measures.py
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from coherence_measures import validate_density_matrix


DEFAULT_ATOL = 1e-10


def _validate_tolerance(atol: float) -> float:
    """
    Vérifie la tolérance numérique.

    Une tolérance doit être réelle, finie et strictement positive.
    Les booléens sont refusés explicitement.
    """
    if isinstance(atol, (bool, np.bool_)):
        raise ValueError("atol doit être une valeur numérique réelle.")

    try:
        tolerance = float(atol)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "atol doit être une valeur numérique réelle."
        ) from exc

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(
            "atol doit être finie et strictement positive."
        )

    return tolerance


def _validated_density_spectrum(
    rho: np.ndarray,
    atol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Valide un état quantique et calcule sa décomposition spectrale.

    Les valeurs propres négatives tolérées par la validation sont
    ramenées à zéro.

    Les valeurs propres positives ne sont pas supprimées par un
    seuil absolu : les petites valeurs positives sont conservées.

    Retour :
        matrix : matrice hermitienne validée ;
        eigenvalues : valeurs propres corrigées ;
        eigenvectors : vecteurs propres.
    """
    tolerance = _validate_tolerance(atol)

    matrix = validate_density_matrix(
        rho,
        atol=tolerance,
    )

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    if not np.all(np.isfinite(eigenvalues)):
        raise ArithmeticError(
            "La décomposition spectrale contient des valeurs non finies."
        )

    if np.min(eigenvalues) < -tolerance:
        raise ValueError(
            "La matrice possède une valeur propre négative "
            "au-delà de la tolérance."
        )

    eigenvalues = np.maximum(eigenvalues, 0.0)

    return matrix, eigenvalues, eigenvectors


def _matrix_sqrt_psd(
    matrix: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Calcule la racine carrée hermitienne d'une matrice PSD.

    Les petites valeurs propres négatives tolérées sont projetées
    à zéro. Les valeurs propres positives sont conservées.
    """
    tolerance = _validate_tolerance(atol)

    array = np.asarray(
        matrix,
        dtype=np.complex128,
    )

    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(
            "La matrice doit être carrée."
        )

    if array.shape[0] == 0:
        raise ValueError(
            "La matrice ne peut pas être vide."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "La matrice contient des valeurs non finies."
        )

    if not np.allclose(
        array,
        array.conj().T,
        atol=tolerance,
        rtol=0.0,
    ):
        raise ValueError(
            "La matrice doit être hermitienne."
        )

    hermitian = 0.5 * (
        array + array.conj().T
    )

    eigenvalues, eigenvectors = np.linalg.eigh(
        hermitian
    )

    if np.min(eigenvalues) < -tolerance:
        raise ValueError(
            "La matrice n'est pas semi-définie positive."
        )

    eigenvalues = np.maximum(
        eigenvalues,
        0.0,
    )

    square_roots = np.sqrt(eigenvalues)

    result = (
        eigenvectors
        * square_roots[np.newaxis, :]
    ) @ eigenvectors.conj().T

    return 0.5 * (
        result + result.conj().T
    )


def _validate_pair(
    rho: np.ndarray,
    sigma: np.ndarray,
    atol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Valide deux matrices de densité de même dimension.
    """
    tolerance = _validate_tolerance(atol)

    matrix_rho = validate_density_matrix(
        rho,
        atol=tolerance,
    )

    matrix_sigma = validate_density_matrix(
        sigma,
        atol=tolerance,
    )

    if matrix_rho.shape != matrix_sigma.shape:
        raise ValueError(
            "rho et sigma doivent avoir la même dimension."
        )

    return matrix_rho, matrix_sigma


def _validate_tangent(
    tangent: np.ndarray,
    dimension: int,
    atol: float,
    name: str,
) -> np.ndarray:
    """
    Valide une matrice tangente hermitienne et de trace nulle.
    """
    tolerance = _validate_tolerance(atol)

    matrix = np.asarray(
        tangent,
        dtype=np.complex128,
    )

    if matrix.ndim != 2:
        raise ValueError(
            f"{name} doit être une matrice bidimensionnelle."
        )

    if matrix.shape != (dimension, dimension):
        raise ValueError(
            f"{name} doit avoir la forme "
            f"({dimension}, {dimension})."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            f"{name} contient des valeurs non finies."
        )

    if not np.allclose(
        matrix,
        matrix.conj().T,
        atol=tolerance,
        rtol=0.0,
    ):
        raise ValueError(
            f"{name} doit être hermitienne."
        )

    trace = np.trace(matrix)

    if abs(trace) > tolerance:
        raise ValueError(
            f"{name} doit être de trace nulle."
        )

    return 0.5 * (
        matrix + matrix.conj().T
    )


def uhlmann_fidelity(
    rho: np.ndarray,
    sigma: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Calcule la fidélité Uhlmann au carré.

        F(rho, sigma) =
            [Tr(sqrt(sqrt(rho) sigma sqrt(rho)))]**2

    Une formulation par valeurs singulières est utilisée :

        F = ||sqrt(rho) sqrt(sigma)||_1**2

    Cette formulation évite une multiplication supplémentaire
    de matrices et fournit une méthode numériquement robuste.
    """
    tolerance = _validate_tolerance(atol)

    matrix_rho, matrix_sigma = _validate_pair(
        rho,
        sigma,
        tolerance,
    )

    sqrt_rho = _matrix_sqrt_psd(
        matrix_rho,
        tolerance,
    )

    sqrt_sigma = _matrix_sqrt_psd(
        matrix_sigma,
        tolerance,
    )

    product = sqrt_rho @ sqrt_sigma

    singular_values = np.linalg.svd(
        product,
        compute_uv=False,
    )

    fidelity = float(
        np.sum(singular_values) ** 2
    )

    if not np.isfinite(fidelity):
        raise ArithmeticError(
            "La fidélité calculée n'est pas finie."
        )

    numerical_slack = 128.0 * np.finfo(float).eps

    if fidelity < -numerical_slack:
        raise ArithmeticError(
            "La fidélité calculée est négative."
        )

    if fidelity > 1.0 + numerical_slack:
        raise ArithmeticError(
            "La fidélité calculée dépasse 1 au-delà "
            "de la marge numérique."
        )

    return float(
        np.clip(fidelity, 0.0, 1.0)
    )


def bures_distance(
    rho: np.ndarray,
    sigma: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Calcule la distance de Bures.

        D_B(rho, sigma) =
            sqrt(2 * (1 - sqrt(F(rho, sigma))))

    Les petites erreurs d'arrondi négatives du radicand
    sont ramenées à zéro.

    Les petites valeurs positives sont conservées.
    """
    tolerance = _validate_tolerance(atol)

    fidelity = uhlmann_fidelity(
        rho,
        sigma,
        atol=tolerance,
    )

    radicand = 2.0 * (
        1.0 - np.sqrt(fidelity)
    )

    numerical_slack = 128.0 * np.finfo(float).eps

    if radicand < -numerical_slack:
        raise ArithmeticError(
            "Le radicand de la distance de Bures "
            "est négatif au-delà de la marge numérique."
        )

    radicand = max(
        0.0,
        radicand,
    )

    return float(
        np.sqrt(radicand)
    )


def bures_metric_component(
    rho: np.ndarray,
    dmu: np.ndarray,
    dnu: np.ndarray,
    atol: float = DEFAULT_ATOL,
) -> float:
    """
    Calcule une composante de la métrique de Bures.

    Convention :

        g_B = F_Q / 4

    Formule spectrale :

        g_B(A, B) =
            1/2 sum_ij
            Re(A_ij * conjugate(B_ij))
            / (lambda_i + lambda_j)

    Les matrices tangentes doivent être hermitiennes
    et de trace nulle.

    Les contributions avec lambda_i + lambda_j = 0
    sont omises conformément à la convention de
    pseudoinverse sur le support spectral.

    Domaine :
        Cette expression correspond aux directions tangentes
        compatibles avec la structure de support de l'état.
        Elle ne garantit pas une métrique finie pour toutes
        les directions aux frontières de l'espace des états.
    """
    tolerance = _validate_tolerance(atol)

    _, eigenvalues, eigenvectors = (
        _validated_density_spectrum(
            rho,
            tolerance,
        )
    )

    dimension = eigenvalues.size

    tangent_mu = _validate_tangent(
        dmu,
        dimension,
        tolerance,
        "dmu",
    )

    tangent_nu = _validate_tangent(
        dnu,
        dimension,
        tolerance,
        "dnu",
    )

    transformed_mu = (
        eigenvectors.conj().T
        @ tangent_mu
        @ eigenvectors
    )

    transformed_nu = (
        eigenvectors.conj().T
        @ tangent_nu
        @ eigenvectors
    )

    denominators = (
        eigenvalues[:, np.newaxis]
        + eigenvalues[np.newaxis, :]
    )

    valid = denominators > 0.0

    if not np.any(valid):
        return 0.0

    products = np.real(
        transformed_mu
        * np.conjugate(transformed_nu)
    )

    contributions = np.zeros_like(
        denominators,
        dtype=float,
    )

    contributions[valid] = (
        products[valid]
        / denominators[valid]
    )

    result = 0.5 * float(
        np.sum(contributions)
    )

    if not np.isfinite(result):
        raise ArithmeticError(
            "La composante de la métrique de Bures "
            "n'est pas finie."
        )

    return result


def bures_metric_matrix(
    rho: np.ndarray,
    derivatives: Sequence[np.ndarray],
    atol: float = DEFAULT_ATOL,
) -> np.ndarray:
    """
    Construit la matrice de la métrique de Bures.

    Pour des dérivées :

        derivatives = [d_rho/dtheta_1, ..., d_rho/dtheta_n]

    La matrice retournée est :

        G[i, j] = g_B(d_i, d_j)

    Elle est symétrique par construction.

    Les dérivées doivent être hermitiennes et de trace nulle.
    """
    tolerance = _validate_tolerance(atol)

    _, eigenvalues, eigenvectors = (
        _validated_density_spectrum(
            rho,
            tolerance,
        )
    )

    if isinstance(
        derivatives,
        (str, bytes),
    ):
        raise TypeError(
            "derivatives doit être une séquence de matrices."
        )

    if isinstance(derivatives, np.ndarray):
        if derivatives.ndim != 3:
            raise ValueError(
                "Un tableau NumPy de dérivées doit être "
                "de dimension 3."
            )

        derivative_list = [
            derivatives[index]
            for index in range(derivatives.shape[0])
        ]

    elif isinstance(derivatives, Sequence):
        derivative_list = list(derivatives)

    else:
        raise TypeError(
            "derivatives doit être une séquence de matrices "
            "ou un tableau NumPy tridimensionnel."
        )

    if len(derivative_list) == 0:
        raise ValueError(
            "La séquence derivatives ne peut pas être vide."
        )

    dimension = eigenvalues.size

    validated_derivatives = [
        _validate_tangent(
            derivative,
            dimension,
            tolerance,
            f"derivatives[{index}]",
        )
        for index, derivative in enumerate(derivative_list)
    ]

    transformed_derivatives = [
        eigenvectors.conj().T
        @ derivative
        @ eigenvectors
        for derivative in validated_derivatives
    ]

    denominators = (
        eigenvalues[:, np.newaxis]
        + eigenvalues[np.newaxis, :]
    )

    valid = denominators > 0.0

    parameter_count = len(
        transformed_derivatives
    )

    metric = np.zeros(
        (parameter_count, parameter_count),
        dtype=float,
    )

    for i in range(parameter_count):
        for j in range(i, parameter_count):

            products = np.real(
                transformed_derivatives[i]
                * np.conjugate(
                    transformed_derivatives[j]
                )
            )

            contributions = np.zeros_like(
                denominators,
                dtype=float,
            )

            contributions[valid] = (
                products[valid]
                / denominators[valid]
            )

            value = 0.5 * float(
                np.sum(contributions)
            )

            if not np.isfinite(value):
                raise ArithmeticError(
                    "La matrice de métrique contient "
                    "une valeur non finie."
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
