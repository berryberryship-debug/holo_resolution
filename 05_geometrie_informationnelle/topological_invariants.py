"""
topological_invariants.py

Calcul numérique d'invariants topologiques associés
à une courbure de Berry sur une surface paramétrique.

Définitions :

    Flux = integral integral F(theta, phi) dtheta dphi

    C = Flux / (2*pi)

Convention :
    La courbure de Berry est celle définie dans
    pure_state_geometry.py :

        F_mu_nu = -2 Im(Q_mu_nu)

Le signe de C dépend de cette convention et de
l'orientation des coordonnées.

IMPORTANT :
    Le programme calcule une intégrale numérique.
    L'interprétation comme nombre de Chern entier
    suppose une variété fermée et un fibré en droites
    correctement défini sur cette variété.

Dépendance :
    NumPy
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DEFAULT_ATOL = 1e-10


@dataclass(frozen=True)
class ChernAudit:
    """Résultat numérique de l'intégration topologique."""

    curvature_flux: float
    chern_number: float
    nearest_integer: int
    quantization_residual: float

    def as_dict(self) -> dict[str, float | int]:
        """Retourne les résultats sous forme de dictionnaire."""
        return {
            "curvature_flux": self.curvature_flux,
            "chern_number": self.chern_number,
            "nearest_integer": self.nearest_integer,
            "quantization_residual": self.quantization_residual,
        }


def _validate_grid(
    values: np.ndarray,
    name: str,
) -> np.ndarray:
    """Vérifie un axe paramétrique strictement croissant."""
    grid = np.asarray(values, dtype=float)

    if grid.ndim != 1:
        raise ValueError(f"{name} doit être un tableau 1D.")

    if grid.size < 2:
        raise ValueError(f"{name} doit contenir au moins deux points.")

    if not np.all(np.isfinite(grid)):
        raise ValueError(f"{name} contient des valeurs non finies.")

    if np.any(np.diff(grid) <= 0.0):
        raise ValueError(f"{name} doit être strictement croissant.")

    return grid


def _trapezoidal_integral(
    values: np.ndarray,
    coordinates: np.ndarray,
    axis: int,
) -> np.ndarray | float:
    """
    Intégration composite par la méthode des trapèzes.

    Implémentation indépendante de np.trapezoid
    pour conserver la compatibilité NumPy.
    """
    values = np.asarray(values, dtype=float)

    differences = np.diff(coordinates)

    lower = np.take(values, indices=range(len(coordinates) - 1), axis=axis)
    upper = np.take(values, indices=range(1, len(coordinates)), axis=axis)

    shape = [1] * values.ndim
    shape[axis] = differences.size

    weighted = 0.5 * (lower + upper) * differences.reshape(shape)

    return np.sum(weighted, axis=axis)


def integrate_berry_curvature(
    theta: np.ndarray,
    phi: np.ndarray,
    curvature: np.ndarray,
) -> float:
    """
    Intègre une composante de courbure F_theta_phi.

    Paramètres :
        theta :
            Axe du premier paramètre.

        phi :
            Axe du second paramètre.

        curvature :
            Tableau de forme (len(theta), len(phi)).

    Retour :
        Flux numérique de courbure.

    L'ordre des axes fixe l'orientation :
        dtheta ^ dphi.
    """
    theta = _validate_grid(theta, "theta")
    phi = _validate_grid(phi, "phi")

    raw = np.asarray(curvature)

    if np.iscomplexobj(raw):
        if np.max(np.abs(np.imag(raw))) > DEFAULT_ATOL:
            raise ValueError(
                "La composante de courbure doit être réelle."
            )
        raw = np.real(raw)

    values = np.asarray(raw, dtype=float)

    expected_shape = (theta.size, phi.size)

    if values.shape != expected_shape:
        raise ValueError(
            f"La courbure doit avoir la forme {expected_shape}."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "La courbure contient des valeurs non finies."
        )

    # Intégration selon phi, puis selon theta.
    integral_phi = _trapezoidal_integral(
        values,
        phi,
        axis=1,
    )

    flux = _trapezoidal_integral(
        integral_phi,
        theta,
        axis=0,
    )

    return float(flux)


def chern_number_from_curvature(
    theta: np.ndarray,
    phi: np.ndarray,
    curvature: np.ndarray,
) -> float:
    """
    Calcule l'estimation numérique du nombre de Chern :

        C = (1 / 2*pi) integral F

    Le résultat reste une approximation numérique.
    """
    flux = integrate_berry_curvature(
        theta,
        phi,
        curvature,
    )

    return float(flux / (2.0 * np.pi))


def audit_chern_number(
    theta: np.ndarray,
    phi: np.ndarray,
    curvature: np.ndarray,
) -> ChernAudit:
    """
    Produit un audit de quantification.

    Calcule :
        - le flux de courbure ;
        - le nombre de Chern numérique ;
        - l'entier le plus proche ;
        - le résidu de quantification.

    Le résidu permet d'évaluer la convergence numérique.
    """
    flux = integrate_berry_curvature(
        theta,
        phi,
        curvature,
    )

    chern = flux / (2.0 * np.pi)

    nearest = int(np.rint(chern))

    residual = abs(chern - nearest)

    return ChernAudit(
        curvature_flux=float(flux),
        chern_number=float(chern),
        nearest_integer=nearest,
        quantization_residual=float(residual),
    )


__all__ = [
    "ChernAudit",
    "integrate_berry_curvature",
    "chern_number_from_curvature",
    "audit_chern_number",
]
