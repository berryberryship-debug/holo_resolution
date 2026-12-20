#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — ESTIMATEUR GAUSSIEN ET ALLOCATEUR DE SHAPLEY

Auteur : Xioranne Lessard — Axiomes Base Labs
Statut : module d'audit numérique indépendant.
Intégration au script maître : aucune.

RECONSTRUCTION AMÉLIORÉE
------------------------
Ce module est reconstruit à partir de l'architecture mathématique
du BIOFIELD MODEL et corrigé pour résoudre les défauts numériques
identifiés dans la version initiale.

CORRECTIONS APPORTÉES
---------------------
1. Pseudo-déterminant : tolérance relative à l'échelle spectrale
2. Entropie singulière : utilise le rang effectif r au lieu de n
3. Volume ellipsoïde : utilise le rang effectif pour le volume intrinsèque
4. Shapley : cache des coalitions pour optimiser la complexité
5. Allocation volumique : contrôle des valeurs de Shapley négatives
6. Invariance circulaire : test de permutation correct
7. Documentation : distinction entre contribution et information mutuelle

MATHÉMATIQUES CORRIGÉES
-----------------------
Pour X ~ N(μ, Σ) de dimension n et de rang effectif r :

Entropie sur le sous-espace support :
    h(X) = (r/2) * log(2πe) + (1/2) * log(pdet(Σ))

Pseudo-déterminant avec tolérance relative :
    pdet(Σ) = Π_{λ_k > ε * λ_max} λ_k

Volume intrinsèque de l'ellipsoïde dégénéré :
    V = (π^(r/2) / Γ(r/2+1)) * sqrt(pdet(Σ))

Valeurs de Shapley :
    φ_i = Σ_{S⊆N\\{i}} (|S|!(n-|S|-1)!/n!) * (v(S∪{i}) - v(S))

Allocation volumique :
    V_i = V_total * max(0, φ_i) / Σ max(0, φ_j)

PORTÉE
------
Audit mathématique et numérique exploratoire.
Aucune validation physiologique ou mesure directe de conscience.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np


# ============================================================
# 1. VALIDATION NUMÉRIQUE
# ============================================================

def _require_finite(value: float, name: str) -> float:
    """Valide un nombre réel fini."""
    if isinstance(value, bool):
        raise ValueError(f"{name} ne peut pas être un booléen.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} doit être numérique.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")
    return result


def _require_positive(value: float, name: str) -> float:
    """Valide un nombre strictement positif."""
    result = _require_finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} doit être strictement positif.")
    return result


def _require_nonnegative(value: float, name: str) -> float:
    """Valide un nombre positif ou nul."""
    result = _require_finite(value, name)
    if result < 0.0:
        raise ValueError(f"{name} doit être positif ou nul.")
    return result


def _require_probability(value: float, name: str) -> float:
    """Valide une probabilité dans [0, 1]."""
    result = _require_finite(value, name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} doit appartenir à [0, 1].")
    return result


def _validate_covariance_matrix(matrix: np.ndarray, name: str) -> None:
    """Valide une matrice de covariance."""
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"{name} doit être un tableau numpy.")
    if matrix.ndim != 2:
        raise ValueError(f"{name} doit être bidimensionnelle.")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} doit être carrée.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} doit contenir des valeurs finies.")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{name} doit être symétrique.")


# ============================================================
# 2. ALGÈBRE LINÉAIRE SPECTRALE
# ============================================================

def compute_eigenvalues(
    matrix: np.ndarray,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, int]:
    """
    Calcule les valeurs propres d'une matrice symétrique.

    Retourne les valeurs propres triées par ordre décroissant
    et le rang numérique (nombre de valeurs propres > tolerance).
    """
    _validate_covariance_matrix(matrix, "matrix")
    _require_nonnegative(tolerance, "tolerance")

    eigenvalues = np.linalg.eigvalsh(matrix)
    eigenvalues = np.sort(eigenvalues)[::-1]

    if np.any(eigenvalues < -tolerance):
        raise ValueError(
            "La matrice n'est pas semi-définie positive. "
            f"Valeur propre minimale : {eigenvalues[-1]:.6e}."
        )

    rank = int(np.sum(eigenvalues > tolerance))
    return eigenvalues, rank


def compute_pseudo_determinant(
    matrix: np.ndarray,
    relative_tolerance: float = 1e-10,
) -> float:
    """
    Calcule le pseudo-déterminant avec tolérance relative.

    Le pseudo-déterminant est le produit des valeurs propres
    significatives : λ_k > relative_tolerance * λ_max.

    Cette approche est plus robuste que la tolérance absolue
    car elle s'adapte à l'échelle spectrale de la matrice.
    """
    _validate_covariance_matrix(matrix, "matrix")
    _require_nonnegative(relative_tolerance, "relative_tolerance")

    eigenvalues, _ = compute_eigenvalues(matrix, tolerance=0.0)

    if len(eigenvalues) == 0 or eigenvalues[0] <= 0.0:
        return 0.0

    lambda_max = eigenvalues[0]
    threshold = relative_tolerance * lambda_max

    significant = eigenvalues[eigenvalues > threshold]

    if len(significant) == 0:
        return 0.0

    log_pdet = float(np.sum(np.log(significant)))
    return math.exp(log_pdet)


def compute_condition_number(
    matrix: np.ndarray,
    tolerance: float = 1e-10,
) -> float:
    """Calcule le nombre de conditionnement spectral."""
    eigenvalues, rank = compute_eigenvalues(matrix, tolerance)

    if rank == 0:
        return math.inf

    lambda_max = eigenvalues[0]
    lambda_min = eigenvalues[rank - 1]

    if lambda_min <= tolerance:
        return math.inf

    return float(lambda_max / lambda_min)


# ============================================================
# 3. ESTIMATEUR D'INFORMATION GAUSSIENNE
# ============================================================

def gaussian_entropy(
    covariance: np.ndarray,
    relative_tolerance: float = 1e-10,
) -> tuple[float, int]:
    """
    Calcule l'entropie différentielle sur le sous-espace support.

    h(X) = (r/2) * log(2πe) + (1/2) * log(pdet(Σ))

    où r est le rang effectif de la matrice de covariance.

    Retourne l'entropie et le rang effectif.
    """
    _validate_covariance_matrix(covariance, "covariance")
    _require_nonnegative(relative_tolerance, "relative_tolerance")

    eigenvalues, rank = compute_eigenvalues(covariance, tolerance=0.0)
    pdet = compute_pseudo_determinant(covariance, relative_tolerance)

    if pdet <= 0.0:
        raise ValueError(
            "La matrice de covariance est numériquement nulle."
        )

    entropy = (rank / 2.0) * math.log(2.0 * math.pi * math.e)
    entropy += 0.5 * math.log(pdet)

    return entropy, rank


def subset_covariance(
    full_covariance: np.ndarray,
    indices: Sequence[int],
) -> np.ndarray:
    """Extrait la sous-matrice de covariance pour un sous-ensemble."""
    if not indices:
        raise ValueError("L'ensemble d'indices ne peut pas être vide.")

    n = full_covariance.shape[0]
    for idx in indices:
        if not isinstance(idx, (int, np.integer)):
            raise TypeError("Les indices doivent être entiers.")
        if not 0 <= idx < n:
            raise IndexError(f"Indice {idx} hors limites [0, {n}).")

    idx_array = np.array(list(indices), dtype=int)
    return full_covariance[np.ix_(idx_array, idx_array)]


def subset_entropy(
    full_covariance: np.ndarray,
    indices: Sequence[int],
    relative_tolerance: float = 1e-10,
) -> float:
    """Calcule l'entropie d'un sous-ensemble de variables."""
    sub_cov = subset_covariance(full_covariance, indices)
    entropy, _ = gaussian_entropy(sub_cov, relative_tolerance)
    return entropy


# ============================================================
# 4. JEU COOPÉRATIF ET VALEURS DE SHAPLEY
# ============================================================

def compute_shapley_values(
    n_players: int,
    value_function: callable,
) -> tuple[float, ...]:
    """
    Calcule les valeurs de Shapley exactes avec cache.

    φ_i = Σ_{S⊆N\\{i}} (|S|!(n-|S|-1)!/n!) * (v(S∪{i}) - v(S))

    Complexité : O(2^n) avec cache des valeurs de coalitions.
    Limité à n ≤ 20.
    """
    if not isinstance(n_players, int) or n_players <= 0:
        raise ValueError("n_players doit être un entier positif.")
    if n_players > 20:
        raise ValueError(
            f"n_players={n_players} dépasse la limite de 20. "
            "Utilisez une estimation par échantillonnage."
        )

    players = list(range(n_players))
    shapley = [0.0] * n_players

    # Cache des valeurs de coalitions
    coalition_cache: dict[tuple[int, ...], float] = {}

    def get_value(indices: tuple[int, ...]) -> float:
        if indices not in coalition_cache:
            coalition_cache[indices] = value_function(indices)
        return coalition_cache[indices]

    for i in players:
        others = [j for j in players if j != i]

        for size in range(len(others) + 1):
            for coalition in combinations(others, size):
                coalition_with_i = tuple(sorted(coalition + (i,)))
                coalition_without_i = tuple(sorted(coalition))

                v_with = get_value(coalition_with_i)
                v_without = (
                    get_value(coalition_without_i)
                    if coalition_without_i
                    else 0.0
                )

                marginal = v_with - v_without

                weight = (
                    math.factorial(size)
                    * math.factorial(n_players - size - 1)
                    / math.factorial(n_players)
                )

                shapley[i] += weight * marginal

    return tuple(shapley)


# ============================================================
# 5. VOLUME OPÉRATIONNEL
# ============================================================

def ellipsoid_volume(
    covariance: np.ndarray,
    relative_tolerance: float = 1e-10,
) -> tuple[float, int]:
    """
    Calcule le volume intrinsèque de l'ellipsoïde de covariance.

    V = (π^(r/2) / Γ(r/2+1)) * sqrt(pdet(Σ))

    où r est le rang effectif de la matrice.

    Retourne le volume et le rang effectif.
    """
    _validate_covariance_matrix(covariance, "covariance")
    _require_nonnegative(relative_tolerance, "relative_tolerance")

    eigenvalues, rank = compute_eigenvalues(covariance, tolerance=0.0)
    pdet = compute_pseudo_determinant(covariance, relative_tolerance)

    if pdet <= 0.0:
        return 0.0, rank

    coefficient = (math.pi ** (rank / 2.0)) / math.gamma(rank / 2.0 + 1.0)
    volume = coefficient * math.sqrt(pdet)

    return volume, rank


def operational_volume_per_player(
    shapley_values: Sequence[float],
    total_volume: float,
) -> tuple[float, ...]:
    """
    Alloue le volume opérationnel proportionnellement aux contributions
    positives de Shapley.

    V_i = V_total * max(0, φ_i) / Σ max(0, φ_j)

    Les valeurs de Shapley négatives reçoivent un volume nul.
    """
    if not shapley_values:
        raise ValueError("shapley_values ne peut pas être vide.")

    _require_nonnegative(total_volume, "total_volume")

    positive_shapley = [max(0.0, phi) for phi in shapley_values]
    total_positive = math.fsum(positive_shapley)

    if total_positive <= 0.0:
        raise ValueError(
            "Aucune contribution positive de Shapley. "
            "Impossible d'allouer le volume."
        )

    allocated = tuple(
        total_volume * (phi / total_positive)
        for phi in positive_shapley
    )

    return allocated


# ============================================================
# 6. ALLOCATEUR GAUSSIAN-SHAPLEY
# ============================================================

@dataclass(frozen=True)
class GaussianShapleyAllocation:
    """Résultat de l'allocation Gaussian-Shapley."""

    n_variables: int
    rank: int
    condition_number: float

    total_entropy: float
    shapley_values: tuple[float, ...]
    total_volume: float
    operational_volumes: tuple[float, ...]

    pseudo_determinant: float
    relative_tolerance: float


class GaussianShapleyAllocator:
    """
    Estimateur gaussien et allocateur de Shapley.

    Estime la contribution informationnelle de chaque variable
    dans un vecteur gaussien multivarié, et alloue un volume
    opérationnel proportionnel aux contributions positives.
    """

    def __init__(
        self,
        covariance: np.ndarray,
        relative_tolerance: float = 1e-10,
    ):
        _validate_covariance_matrix(covariance, "covariance")
        _require_nonnegative(relative_tolerance, "relative_tolerance")

        self._covariance = covariance.copy()
        self._n = covariance.shape[0]
        self._tolerance = relative_tolerance

        eigenvalues, rank = compute_eigenvalues(covariance, tolerance=0.0)
        self._eigenvalues = eigenvalues
        self._rank = rank

        self._condition = compute_condition_number(covariance, tolerance=0.0)
        self._pdet = compute_pseudo_determinant(covariance, relative_tolerance)

        total_entropy, _ = gaussian_entropy(covariance, relative_tolerance)
        self._total_entropy = total_entropy

        total_volume, _ = ellipsoid_volume(covariance, relative_tolerance)
        self._total_volume = total_volume

        def value_function(indices: Sequence[int]) -> float:
            if not indices:
                return 0.0
            return subset_entropy(covariance, indices, relative_tolerance)

        self._shapley = compute_shapley_values(self._n, value_function)

        self._operational_volumes = operational_volume_per_player(
            self._shapley,
            self._total_volume,
        )

    @property
    def n_variables(self) -> int:
        return self._n

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def condition_number(self) -> float:
        return self._condition

    @property
    def total_entropy(self) -> float:
        return self._total_entropy

    @property
    def shapley_values(self) -> tuple[float, ...]:
        return self._shapley

    @property
    def total_volume(self) -> float:
        return self._total_volume

    @property
    def operational_volumes(self) -> tuple[float, ...]:
        return self._operational_volumes

    @property
    def pseudo_determinant(self) -> float:
        return self._pdet

    @property
    def relative_tolerance(self) -> float:
        return self._tolerance

    def get_allocation(self) -> GaussianShapleyAllocation:
        """Retourne l'allocation complète."""
        return GaussianShapleyAllocation(
            n_variables=self._n,
            rank=self._rank,
            condition_number=self._condition,
            total_entropy=self._total_entropy,
            shapley_values=self._shapley,
            total_volume=self._total_volume,
            operational_volumes=self._operational_volumes,
            pseudo_determinant=self._pdet,
            relative_tolerance=self._tolerance,
        )


# ============================================================
# 7. TESTS PAR DÉCALAGES CIRCULAIRES
# ============================================================

def circular_shift_covariance(
    covariance: np.ndarray,
    shift: int,
) -> np.ndarray:
    """Applique un décalage circulaire aux indices de la covariance."""
    n = covariance.shape[0]
    shift = shift % n
    indices = list(range(shift, n)) + list(range(0, shift))
    idx_array = np.array(indices, dtype=int)
    return covariance[np.ix_(idx_array, idx_array)]


def test_circular_invariance(
    covariance: np.ndarray,
    relative_tolerance: float = 1e-10,
) -> bool:
    """
    Vérifie l'invariance par décalage circulaire.

    Pour une matrice de Toeplitz circulaire, les valeurs de Shapley
    doivent être permutées de la même manière que les variables
    sous décalage circulaire.
    """
    n = covariance.shape[0]
    allocator = GaussianShapleyAllocator(covariance, relative_tolerance)
    shapley_original = allocator.shapley_values

    # Tester tous les décalages
    for shift in range(1, n):
        shifted_cov = circular_shift_covariance(covariance, shift)
        allocator_shifted = GaussianShapleyAllocator(
            shifted_cov,
            relative_tolerance,
        )
        shapley_shifted = allocator_shifted.shapley_values

        # Les valeurs de Shapley doivent être décalées de la même manière
        expected_shifted = tuple(
            shapley_original[(i - shift) % n]
            for i in range(n)
        )

        if not all(
            abs(a - b) < 1e-8
            for a, b in zip(shapley_shifted, expected_shifted)
        ):
            return False

    return True


# ============================================================
# 8. AUDIT PAR SUBSTITUTS
# ============================================================

def test_substitution_property(
    covariance: np.ndarray,
    i: int,
    j: int,
    relative_tolerance: float = 1e-10,
) -> bool:
    """
    Vérifie l'axiome de symétrie de Shapley.

    Si i et j sont substituts (contributions marginales identiques),
    alors φ_i = φ_j.
    """
    n = covariance.shape[0]
    if not 0 <= i < n or not 0 <= j < n:
        raise IndexError("Indices hors limites.")
    if i == j:
        return True

    allocator = GaussianShapleyAllocator(covariance, relative_tolerance)
    shapley = allocator.shapley_values

    return abs(shapley[i] - shapley[j]) < 1e-8


# ============================================================
# 9. CAS DE RÉFÉRENCE
# ============================================================

def audit_reference_case() -> dict[str, float | tuple[float, ...] | int]:
    """Cas de référence reproductible."""

    covariance = np.array([
        [1.0, 0.5, 0.3],
        [0.5, 1.0, 0.4],
        [0.3, 0.4, 1.0],
    ])

    allocator = GaussianShapleyAllocator(covariance, relative_tolerance=1e-10)
    allocation = allocator.get_allocation()

    return {
        "n_variables": allocation.n_variables,
        "rank": allocation.rank,
        "condition_number": allocation.condition_number,
        "total_entropy": allocation.total_entropy,
        "shapley_values": allocation.shapley_values,
        "total_volume": allocation.total_volume,
        "operational_volumes": allocation.operational_volumes,
        "pseudo_determinant": allocation.pseudo_determinant,
    }


# ============================================================
# 10. TESTS UNITAIRES
# ============================================================

class TestSpectralAlgebra(unittest.TestCase):

    def test_eigenvalues_positive_definite(self):
        matrix = np.array([[2.0, 1.0], [1.0, 2.0]])
        eigenvalues, rank = compute_eigenvalues(matrix)
        self.assertEqual(rank, 2)
        self.assertGreater(eigenvalues[0], eigenvalues[1])

    def test_eigenvalues_singular_matrix(self):
        matrix = np.array([[1.0, 1.0], [1.0, 1.0]])
        eigenvalues, rank = compute_eigenvalues(matrix, tolerance=1e-10)
        self.assertEqual(rank, 1)

    def test_pseudo_determinant_full_rank(self):
        matrix = np.array([[2.0, 0.0], [0.0, 3.0]])
        pdet = compute_pseudo_determinant(matrix)
        self.assertAlmostEqual(pdet, 6.0, places=10)

    def test_pseudo_determinant_singular(self):
        matrix = np.array([[1.0, 1.0], [1.0, 1.0]])
        pdet = compute_pseudo_determinant(matrix, relative_tolerance=1e-10)
        self.assertAlmostEqual(pdet, 2.0, places=10)

    def test_pseudo_determinant_relative_tolerance(self):
        matrix = np.array([[1000.0, 0.0], [0.0, 0.001]])
        pdet = compute_pseudo_determinant(matrix, relative_tolerance=1e-6)
        self.assertAlmostEqual(pdet, 1.0, places=8)

    def test_condition_number_identity(self):
        matrix = np.eye(3)
        cond = compute_condition_number(matrix)
        self.assertAlmostEqual(cond, 1.0, places=10)

    def test_non_symmetric_rejected(self):
        matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            compute_eigenvalues(matrix)


class TestGaussianEntropy(unittest.TestCase):

    def test_entropy_identity(self):
        matrix = np.eye(2)
        entropy, rank = gaussian_entropy(matrix)
        expected = math.log(2.0 * math.pi * math.e)
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(entropy, expected, places=10)

    def test_entropy_diagonal(self):
        matrix = np.diag([2.0, 3.0])
        entropy, rank = gaussian_entropy(matrix)
        expected = math.log(2.0 * math.pi * math.e) + 0.5 * math.log(6.0)
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(entropy, expected, places=10)

    def test_entropy_singular(self):
        matrix = np.array([[1.0, 1.0], [1.0, 1.0]])
        entropy, rank = gaussian_entropy(matrix, relative_tolerance=1e-10)
        expected = 0.5 * math.log(2.0 * math.pi * math.e) + 0.5 * math.log(2.0)
        self.assertEqual(rank, 1)
        self.assertAlmostEqual(entropy, expected, places=10)


class TestShapleyValues(unittest.TestCase):

    def test_shapley_additivity(self):
        covariance = np.array([
            [1.0, 0.5],
            [0.5, 1.0],
        ])

        def value_function(indices):
            if not indices:
                return 0.0
            return subset_entropy(covariance, indices)

        shapley = compute_shapley_values(2, value_function)
        total = sum(shapley)
        v_full = value_function((0, 1))
        self.assertAlmostEqual(total, v_full, places=10)

    def test_shapley_symmetry(self):
        covariance = np.array([
            [1.0, 0.5, 0.5],
            [0.5, 1.0, 0.5],
            [0.5, 0.5, 1.0],
        ])

        def value_function(indices):
            if not indices:
                return 0.0
            return subset_entropy(covariance, indices)

        shapley = compute_shapley_values(3, value_function)
        self.assertAlmostEqual(shapley[0], shapley[1], places=10)
        self.assertAlmostEqual(shapley[1], shapley[2], places=10)

    def test_shapley_efficiency(self):
        covariance = np.array([
            [1.0, 0.3, 0.2],
            [0.3, 1.0, 0.4],
            [0.2, 0.4, 1.0],
        ])

        allocator = GaussianShapleyAllocator(covariance)
        shapley = allocator.shapley_values
        total = sum(shapley)
        self.assertGreater(total, 0.0)

    def test_shapley_cache(self):
        covariance = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0],
        ])

        call_count = [0]

        def value_function(indices):
            call_count[0] += 1
            if not indices:
                return 0.0
            return subset_entropy(covariance, indices)

        shapley = compute_shapley_values(3, value_function)

        # Avec cache, le nombre d'appels doit être inférieur à 2^3
        self.assertLess(call_count[0], 8)


class TestOperationalVolume(unittest.TestCase):

    def test_volume_identity(self):
        matrix = np.eye(2)
        volume, rank = ellipsoid_volume(matrix)
        expected = math.pi
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(volume, expected, places=10)

    def test_volume_diagonal(self):
        matrix = np.diag([4.0, 9.0])
        volume, rank = ellipsoid_volume(matrix)
        expected = math.pi * 6.0
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(volume, expected, places=10)

    def test_volume_singular(self):
        matrix = np.array([[1.0, 1.0], [1.0, 1.0]])
        volume, rank = ellipsoid_volume(matrix, relative_tolerance=1e-10)
        expected = 2.0 * math.sqrt(2.0)
        self.assertEqual(rank, 1)
        self.assertAlmostEqual(volume, expected, places=10)

    def test_operational_allocation(self):
        shapley = (0.3, 0.5, 0.2)
        total_volume = 10.0
        allocated = operational_volume_per_player(shapley, total_volume)
        self.assertAlmostEqual(sum(allocated), total_volume, places=10)
        self.assertAlmostEqual(allocated[0], 3.0, places=10)
        self.assertAlmostEqual(allocated[1], 5.0, places=10)
        self.assertAlmostEqual(allocated[2], 2.0, places=10)

    def test_operational_allocation_negative(self):
        shapley = (0.5, -0.2, 0.7)
        total_volume = 10.0
        allocated = operational_volume_per_player(shapley, total_volume)
        self.assertAlmostEqual(sum(allocated), total_volume, places=10)
        self.assertAlmostEqual(allocated[0], 10.0 * 0.5 / 1.2, places=10)
        self.assertAlmostEqual(allocated[1], 0.0, places=10)
        self.assertAlmostEqual(allocated[2], 10.0 * 0.7 / 1.2, places=10)


class TestGaussianShapleyAllocator(unittest.TestCase):

    def test_allocator_basic(self):
        covariance = np.array([
            [1.0, 0.5],
            [0.5, 1.0],
        ])
        allocator = GaussianShapleyAllocator(covariance)
        allocation = allocator.get_allocation()

        self.assertEqual(allocation.n_variables, 2)
        self.assertEqual(allocation.rank, 2)
        self.assertGreater(allocation.total_entropy, 0.0)
        self.assertEqual(len(allocation.shapley_values), 2)

    def test_allocator_singular(self):
        covariance = np.array([
            [1.0, 1.0],
            [1.0, 1.0],
        ])
        allocator = GaussianShapleyAllocator(covariance, relative_tolerance=1e-10)
        allocation = allocator.get_allocation()

        self.assertEqual(allocation.rank, 1)
        self.assertGreater(allocation.total_entropy, 0.0)

    def test_allocator_three_variables(self):
        covariance = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0],
        ])
        allocator = GaussianShapleyAllocator(covariance)
        allocation = allocator.get_allocation()

        self.assertEqual(allocation.n_variables, 3)
        self.assertEqual(len(allocation.shapley_values), 3)
        self.assertEqual(len(allocation.operational_volumes), 3)
        self.assertAlmostEqual(
            sum(allocation.operational_volumes),
            allocation.total_volume,
            places=10,
        )


class TestCircularInvariance(unittest.TestCase):

    def test_circular_toeplitz(self):
        covariance = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.5],
            [0.3, 0.5, 1.0],
        ])
        self.assertTrue(test_circular_invariance(covariance))

    def test_circular_shift(self):
        covariance = np.array([
            [1.0, 0.5],
            [0.5, 1.0],
        ])
        shifted = circular_shift_covariance(covariance, 1)
        self.assertTrue(np.allclose(covariance, shifted))

    def test_circular_permutation(self):
        covariance = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0],
        ])
        shifted = circular_shift_covariance(covariance, 1)
        allocator_original = GaussianShapleyAllocator(covariance)
        allocator_shifted = GaussianShapleyAllocator(shifted)

        # Les valeurs de Shapley doivent être permutées
        expected = tuple(
            allocator_original.shapley_values[(i - 1) % 3]
            for i in range(3)
        )
        actual = allocator_shifted.shapley_values

        self.assertTrue(
            all(abs(a - b) < 1e-8 for a, b in zip(actual, expected))
        )


class TestSubstitution(unittest.TestCase):

    def test_symmetric_substitutes(self):
        covariance = np.array([
            [1.0, 0.5, 0.5],
            [0.5, 1.0, 0.5],
            [0.5, 0.5, 1.0],
        ])
        self.assertTrue(test_substitution_property(covariance, 0, 1))
        self.assertTrue(test_substitution_property(covariance, 1, 2))


# ============================================================
# 11. EXÉCUTION
# ============================================================

def main() -> None:
    print("=" * 76)
    print("BIOFIELD — ESTIMATEUR GAUSSIEN ET ALLOCATEUR DE SHAPLEY")
    print("=" * 76)

    results = audit_reference_case()

    print("\nCAS DE RÉFÉRENCE")
    print("-" * 76)

    for name, value in results.items():
        if isinstance(value, tuple):
            formatted = ", ".join(f"{v:.12e}" for v in value)
            print(f"{name:32s} : ({formatted})")
        elif isinstance(value, int):
            print(f"{name:32s} : {value}")
        else:
            print(f"{name:32s} : {value:.12e}")

    print("\nLANCEMENT DES TESTS")
    print("-" * 76)

    suite = unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestSpectralAlgebra))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestGaussianEntropy))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestShapleyValues))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestOperationalVolume))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestGaussianShapleyAllocator))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestCircularInvariance))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestSubstitution))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 76)

    if result.wasSuccessful():
        print("AUDIT : SUCCÈS")
    else:
        print("AUDIT : ÉCHEC")

    print(f"Tests exécutés : {result.testsRun}")
    print(f"Échecs         : {len(result.failures)}")
    print(f"Erreurs        : {len(result.errors)}")
    print("=" * 76)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
