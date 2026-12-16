#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
chrono_llm_engine.py

Moteur de relaxation temporelle couplée.

Architecture :
    - rho : état rétrospectif ;
    - pi  : état présent ;
    - alpha : état anti-rétrospectif ;
    - T_ret : transport par W.T ;
    - T_anti : transport par W ;
    - Omega : état du super-observateur.

La dynamique implémente une relaxation itérative couplée.
Elle ne constitue pas, en l'état, un système FBSDE strict.

Les états rho, pi, alpha et Omega appartiennent au simplexe
des distributions de probabilités.

Dépendance :
    numpy
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ============================================================================
# VALIDATION NUMERIQUE
# ============================================================================

_EPS = 1e-12
_ATOL = 1e-8


def _validate_dimension(dim: int) -> None:
    if not isinstance(dim, (int, np.integer)) or dim < 2:
        raise ValueError("dim doit être un entier supérieur ou égal à 2.")


def _validate_distribution(
    values: np.ndarray,
    name: str = "distribution",
    dim: int | None = None,
) -> np.ndarray:
    """Valide et retourne une copie d'un vecteur du simplexe."""

    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(f"{name} doit être un vecteur unidimensionnel.")

    if dim is not None and array.size != dim:
        raise ValueError(
            f"{name} doit avoir une dimension de {dim}, "
            f"dimension reçue : {array.size}."
        )

    if array.size < 2:
        raise ValueError(f"{name} doit contenir au moins deux composantes.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contient des valeurs non finies.")

    if np.any(array < 0.0):
        raise ValueError(f"{name} contient des probabilités négatives.")

    total = float(np.sum(array))

    if not np.isclose(total, 1.0, atol=_ATOL, rtol=0.0):
        raise ValueError(
            f"{name} doit être normalisée. Somme reçue : {total}."
        )

    return array.copy()


def _validate_finite_scalar(value: float, name: str) -> float:
    result = float(value)

    if not np.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


# ============================================================================
# GEOMETRIE PROBABILISTE
# ============================================================================

def kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
    eps: float = _EPS,
) -> float:
    """
    Divergence de Kullback-Leibler :

        D_KL(p || q) = sum_i p_i log(p_i / q_i)

    Les termes associés à p_i = 0 sont nuls.
    eps protège le logarithme lorsque q_i est nul.
    """

    p = _validate_distribution(p, "p")
    q = _validate_distribution(q, "q", dim=p.size)

    eps = _validate_finite_scalar(eps, "eps")

    if eps <= 0.0:
        raise ValueError("eps doit être strictement positif.")

    mask = p > 0.0

    terms = p[mask] * np.log(
        p[mask] / np.maximum(q[mask], eps)
    )

    return float(np.sum(terms))


def natural_gradient_simplex(
    pi: np.ndarray,
    grad_E: np.ndarray,
    lr: float = 0.1,
) -> np.ndarray:
    """
    Mise à jour explicite du gradient naturel Fisher-Rao.

        d pi_i / dt =
            -pi_i * (grad_E_i - sum_j pi_j grad_E_j)

    Le pas est suivi d'une projection numérique sur le simplexe.

    Cette méthode est une approximation discrète par Euler explicite.
    """

    pi = _validate_distribution(pi, "pi")

    grad_E = np.asarray(grad_E, dtype=float)

    if grad_E.shape != pi.shape:
        raise ValueError("grad_E et pi doivent avoir la même dimension.")

    if not np.all(np.isfinite(grad_E)):
        raise ValueError("grad_E contient des valeurs non finies.")

    lr = _validate_finite_scalar(lr, "lr")

    if lr < 0.0:
        raise ValueError("lr doit être positif ou nul.")

    # Régularisation numérique pour préserver les composantes strictement
    # positives nécessaires aux opérations logarithmiques ultérieures.
    pi_work = np.maximum(pi, _EPS)
    pi_work /= np.sum(pi_work)

    mean_gradient = float(np.dot(pi_work, grad_E))

    centered_gradient = grad_E - mean_gradient

    updated = pi_work - lr * pi_work * centered_gradient

    # Projection numérique sur le simplexe.
    updated = np.maximum(updated, _EPS)
    updated /= np.sum(updated)

    return updated


# ============================================================================
# COUPLAGE TEMPOREL
# ============================================================================

class TemporalCoupling:
    """
    Couplage temporel défini par une matrice W.

    T_anti(pi) = softmax(W @ pi)
    T_ret(alpha) = softmax(W.T @ alpha)

    Les applications complètes softmax ne sont pas des opérateurs
    adjoints. Seules les applications linéaires W et W.T le sont.
    """

    def __init__(
        self,
        dim: int,
        seed: int | None = None,
    ) -> None:

        _validate_dimension(dim)

        self.dim = dim
        self.rng = np.random.default_rng(seed)

        self.W = self.rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(dim),
            size=(dim, dim),
        )

    @staticmethod
    def _softmax(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)

        if values.ndim != 1:
            raise ValueError("Le softmax attend un vecteur.")

        if not np.all(np.isfinite(values)):
            raise ValueError("Le softmax reçoit des valeurs non finies.")

        shifted = values - np.max(values)
        exponentials = np.exp(shifted)

        return exponentials / np.sum(exponentials)

    def T_anti(self, pi: np.ndarray) -> np.ndarray:
        pi = _validate_distribution(pi, "pi", self.dim)

        return self._softmax(self.W @ pi)

    def T_ret(self, alpha: np.ndarray) -> np.ndarray:
        alpha = _validate_distribution(alpha, "alpha", self.dim)

        return self._softmax(self.W.T @ alpha)


# ============================================================================
# ETAT D'UN MODULE TEMPOREL
# ============================================================================

@dataclass
class ModuleState:
    k: int
    dim: int
    rho: np.ndarray
    pi: np.ndarray
    alpha: np.ndarray

    def check_invariants(self) -> bool:
        """Vérifie les invariants probabilistes du module."""

        if not isinstance(self.k, (int, np.integer)) or self.k < 0:
            raise ValueError("L'indice k doit être un entier positif ou nul.")

        _validate_dimension(self.dim)

        _validate_distribution(self.rho, "rho", self.dim)
        _validate_distribution(self.pi, "pi", self.dim)
        _validate_distribution(self.alpha, "alpha", self.dim)

        return True


# ============================================================================
# MODULE TEMPOREL M_k
# ============================================================================

class Module:
    """
    Module temporel M_k.

    Son état est représenté par :

        M_k = (rho_k, pi_k, alpha_k)

    Le présent est actualisé par une relaxation Fisher-Rao.
    Les états rétrospectif et anti-rétrospectif sont transportés
    par les opérateurs temporels.
    """

    def __init__(
        self,
        k: int,
        dim: int,
        seed: int | None = None,
    ) -> None:

        _validate_dimension(dim)

        if not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError("k doit être un entier positif ou nul.")

        self.k = int(k)
        self.dim = dim
        self.rng = np.random.default_rng(seed)

        rho = self.rng.dirichlet(np.ones(dim))
        pi = self.rng.dirichlet(np.ones(dim))
        alpha = self.rng.dirichlet(np.ones(dim))

        self.state = ModuleState(
            k=self.k,
            dim=dim,
            rho=rho,
            pi=pi,
            alpha=alpha,
        )

    def update_present(
        self,
        I_k: np.ndarray,
        coupling: TemporalCoupling,
        lr: float = 0.1,
    ) -> None:
        """
        Actualise le présent pi_k.

        Le poids adaptatif est calculé avant la mise à jour et gelé
        pendant celle-ci :

            lambda_k = 1 + ||I_k - pi_k||_1

        L'énergie locale utilisée pour le gradient est :

            E_k = D_KL(pi_k || I_k)
                + lambda_k / 2 *
                  (||pi_k-rho_k||² + ||pi_k-alpha_k||²)
        """

        del coupling  # Le couplage est utilisé dans les transports temporels.

        I_k = _validate_distribution(I_k, "I_k", self.dim)

        pi = self.state.pi.copy()
        rho = self.state.rho
        alpha = self.state.alpha

        # Poids adaptatif gelé pour cette mise à jour.
        lambda_pert = 1.0 + float(np.linalg.norm(I_k - pi, ord=1))

        grad_kl = np.log(
            np.maximum(pi, _EPS) / np.maximum(I_k, _EPS)
        ) + 1.0

        grad_regularization = lambda_pert * (
            (pi - rho) + (pi - alpha)
        )

        gradient = grad_kl + grad_regularization

        self.state.pi = natural_gradient_simplex(
            pi,
            gradient,
            lr=lr,
        )

    def compute_alpha(
        self,
        coupling: TemporalCoupling,
    ) -> np.ndarray:
        """Calcule l'état anti-rétrospectif."""

        self.state.alpha = coupling.T_anti(self.state.pi)

        return self.state.alpha.copy()

    def compute_rho(
        self,
        alpha_prev: np.ndarray,
        coupling: TemporalCoupling,
    ) -> np.ndarray:
        """Calcule l'état rétrospectif depuis l'état précédent."""

        alpha_prev = _validate_distribution(
            alpha_prev,
            "alpha_prev",
            self.dim,
        )

        self.state.rho = coupling.T_ret(alpha_prev)

        return self.state.rho.copy()

    def local_energy(self, I_k: np.ndarray) -> float:
        """
        Évalue l'énergie locale à l'état courant.

        Le poids adaptatif est recalculé à l'état courant.
        Cette valeur est une énergie instantanée, pas nécessairement
        l'énergie à poids gelé utilisée lors de la dernière mise à jour.
        """

        I_k = _validate_distribution(I_k, "I_k", self.dim)

        pi = self.state.pi
        rho = self.state.rho
        alpha = self.state.alpha

        lambda_pert = 1.0 + float(np.linalg.norm(I_k - pi, ord=1))

        energy = kl_divergence(pi, I_k)

        energy += 0.5 * lambda_pert * (
            float(np.sum((pi - rho) ** 2))
            + float(np.sum((pi - alpha) ** 2))
        )

        return float(energy)


# ============================================================================
# SUPER-OBSERVATEUR OMEGA
# ============================================================================

class SuperObserver:
    """
    Super-observateur Omega.

    Il estime les décalages temporels des modules, construit les poids
    d'attention et réinjecte une information globale dans les présents.

    Les poids sont définis par :

        w_k = softmax(beta * Delta_k)

    La réinjection locale est convexe :

        pi_k' = (1 - eta*w_k) pi_k
                + eta*w_k * injection_k

    L'état Omega est ensuite rapproché du consensus pondéré.
    """

    def __init__(
        self,
        N: int,
        dim: int,
        beta: float = 5.0,
        eta: float = 0.2,
        seed: int | None = None,
    ) -> None:

        _validate_dimension(dim)

        if not isinstance(N, (int, np.integer)) or N < 1:
            raise ValueError("N doit être un entier supérieur ou égal à 1.")

        beta = _validate_finite_scalar(beta, "beta")
        eta = _validate_finite_scalar(eta, "eta")

        if beta < 0.0:
            raise ValueError("beta doit être positif ou nul.")

        if not 0.0 <= eta <= 1.0:
            raise ValueError("eta doit appartenir à [0, 1].")

        self.N = int(N)
        self.dim = dim
        self.beta = beta
        self.eta = eta

        self.rng = np.random.default_rng(seed)

        self.Omega = self.rng.dirichlet(np.ones(dim))

        scale = 1.0 / np.sqrt(dim)

        self.O_matrices = self.rng.normal(
            0.0,
            scale,
            size=(N, dim, dim),
        )

        self.A_matrices = self.rng.normal(
            0.0,
            scale,
            size=(N, dim, dim),
        )

        self.shifts = np.zeros(N, dtype=float)
        self.weights = np.full(N, 1.0 / N, dtype=float)

    @staticmethod
    def _softmax(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)

        if values.ndim != 1:
            raise ValueError("Le softmax attend un vecteur.")

        if not np.all(np.isfinite(values)):
            raise ValueError("Le softmax reçoit des valeurs non finies.")

        shifted = values - np.max(values)
        exponentials = np.exp(shifted)

        return exponentials / np.sum(exponentials)

    def compute_focal_shift(
        self,
        modules: Sequence[Module],
    ) -> np.ndarray:
        """
        Calcule les décalages focaux.

        Deux écarts sont considérés :

            - distance entre le présent local et Omega ;
            - distance entre les états rétrospectif et
              anti-rétrospectif.

        Une rupture plus importante reçoit un poids d'attention
        supérieur lorsque beta est positif.
        """

        if len(modules) != self.N:
            raise ValueError("Le nombre de modules ne correspond pas à N.")

        shifts = np.zeros(self.N, dtype=float)

        for k, module in enumerate(modules):

            if module.dim != self.dim:
                raise ValueError("Dimension de module incompatible.")

            module.state.check_invariants()

            present_gap = np.linalg.norm(
                module.state.pi - self.Omega,
                ord=1,
            )

            temporal_gap = np.linalg.norm(
                module.state.rho - module.state.alpha,
                ord=1,
            )

            shifts[k] = float(present_gap + 0.5 * temporal_gap)

        self.shifts = shifts

        self.weights = self._softmax(
            self.beta * self.shifts
        )

        return self.shifts.copy()

    def apply_correction(
        self,
        modules: Sequence[Module],
        lr: float = 0.1,
    ) -> None:
        """Applique la réinjection convexe et actualise Omega."""

        if len(modules) != self.N:
            raise ValueError("Le nombre de modules ne correspond pas à N.")

        lr = _validate_finite_scalar(lr, "lr")

        if not 0.0 <= lr <= 1.0:
            raise ValueError("lr doit appartenir à [0, 1].")

        weights = _validate_distribution(
            self.weights,
            "weights",
            self.N,
        )

        old_omega = self.Omega.copy()

        # Réinjection locale.
        for k, module in enumerate(modules):

            module.state.check_invariants()

            signal = (
                self.O_matrices[k] @ old_omega
                + self.A_matrices[k] @ module.state.alpha
                + module.state.rho
            )

            injection = self._softmax(signal)

            coefficient = self.eta * weights[k]

            # Interpolation convexe.
            updated_pi = (
                (1.0 - coefficient) * module.state.pi
                + coefficient * injection
            )

            updated_pi = np.maximum(updated_pi, _EPS)
            updated_pi /= np.sum(updated_pi)

            module.state.pi = updated_pi

        # Consensus pondéré des présents après réinjection.
        consensus = np.zeros(self.dim, dtype=float)

        for k, module in enumerate(modules):
            consensus += weights[k] * module.state.pi

        # Actualisation convexe de l'état global.
        self.Omega = (
            (1.0 - lr) * old_omega
            + lr * consensus
        )

        self.Omega = np.maximum(self.Omega, _EPS)
        self.Omega /= np.sum(self.Omega)


# ============================================================================
# MOTEUR CHRONOLLM
# ============================================================================

class ChronoLLMEngine:
    """
    Orchestrateur de relaxation temporelle couplée.

    Chaque itération :
        1. actualise les présents ;
        2. calcule les états anti-rétrospectifs ;
        3. transporte les états rétrospectifs ;
        4. calcule les décalages du super-observateur ;
        5. applique la réinjection ;
        6. mesure la variation globale.

    La convergence est mesurée sur rho, pi, alpha et Omega.
    """

    def __init__(
        self,
        N: int = 10,
        dim: int = 32,
        beta: float = 5.0,
        eta: float = 0.2,
        seed: int | None = None,
    ) -> None:

        if not isinstance(N, (int, np.integer)) or N < 1:
            raise ValueError("N doit être un entier supérieur ou égal à 1.")

        _validate_dimension(dim)

        self.N = int(N)
        self.dim = dim

        # Flux de graines indépendant pour éviter de modifier
        # l'état aléatoire global de NumPy.
        seed_sequence = np.random.SeedSequence(seed)
        child_sequences = seed_sequence.spawn(N + 2)

        child_seeds = [
            int(sequence.generate_state(1)[0])
            for sequence in child_sequences
        ]

        self.coupling = TemporalCoupling(
            dim=dim,
            seed=child_seeds[0],
        )

        self.modules = [
            Module(
                k=k,
                dim=dim,
                seed=child_seeds[k + 1],
            )
            for k in range(N)
        ]

        self.observer = SuperObserver(
            N=N,
            dim=dim,
            beta=beta,
            eta=eta,
            seed=child_seeds[-1],
        )

        self.max_iterations = 100
        self.tolerance = 1e-4

    def _validate_inputs(
        self,
        inputs: Sequence[np.ndarray],
    ) -> list[np.ndarray]:

        if len(inputs) != self.N:
            raise ValueError(
                f"Le moteur attend {self.N} distributions d'entrée."
            )

        return [
            _validate_distribution(
                values,
                name=f"inputs[{k}]",
                dim=self.dim,
            )
            for k, values in enumerate(inputs)
        ]

    def _snapshot(self) -> np.ndarray:
        """Construit un vecteur de comparaison de l'état global."""

        parts = []

        for module in self.modules:
            parts.extend(
                [
                    module.state.rho,
                    module.state.pi,
                    module.state.alpha,
                ]
            )

        parts.append(self.observer.Omega)

        return np.concatenate(parts).copy()

    def solve_coupled_relaxation(
        self,
        inputs: Sequence[np.ndarray],
    ) -> tuple[int, float]:
        """
        Résout la relaxation temporelle couplée.

        Retourne :
            (nombre d'itérations, énergie locale totale)
        """

        validated_inputs = self._validate_inputs(inputs)

        if self.max_iterations < 1:
            raise ValueError("max_iterations doit être supérieur ou égal à 1.")

        if not np.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("tolerance doit être finie et positive ou nulle.")

        energy = 0.0

        for iteration in range(1, self.max_iterations + 1):

            before = self._snapshot()

            # Condition d'entrée : état rétrospectif initial du premier
            # module, utilisé comme état précédent pour la chaîne.
            alpha_previous = self.modules[0].state.alpha.copy()

            for k, module in enumerate(self.modules):

                module.update_present(
                    validated_inputs[k],
                    self.coupling,
                )

                module.compute_alpha(self.coupling)

                module.compute_rho(
                    alpha_previous,
                    self.coupling,
                )

                alpha_previous = module.state.alpha.copy()

            # Décalages temporels et réinjection globale.
            self.observer.compute_focal_shift(self.modules)

            self.observer.apply_correction(self.modules)

            after = self._snapshot()

            variation = float(
                np.max(np.abs(after - before))
            )

            energy = float(
                sum(
                    module.local_energy(validated_inputs[k])
                    for k, module in enumerate(self.modules)
                )
            )

            if not np.isfinite(energy):
                raise FloatingPointError(
                    "L'énergie totale contient une valeur non finie."
                )

            if variation < self.tolerance:
                break

        self.check_all_invariants()

        return iteration, energy

    def forward(
        self,
        inputs: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Exécute la relaxation et retourne l'état global Omega."""

        self.solve_coupled_relaxation(inputs)

        return self.observer.Omega.copy()

    def check_all_invariants(self) -> bool:
        """Vérifie les invariants du moteur complet."""

        for module in self.modules:
            module.state.check_invariants()

        _validate_distribution(
            self.observer.Omega,
            "Omega",
            self.dim,
        )

        _validate_distribution(
            self.observer.weights,
            "observer.weights",
            self.N,
        )

        if self.observer.shifts.shape != (self.N,):
            raise ValueError("Dimension incorrecte des décalages.")

        if not np.all(np.isfinite(self.observer.shifts)):
            raise ValueError("Les décalages contiennent des valeurs non finies.")

        return True


# ============================================================================
# EXECUTION DIRECTE
# ============================================================================

if __name__ == "__main__":

    engine = ChronoLLMEngine(
        N=6,
        dim=12,
        seed=42,
    )

    rng = np.random.default_rng(43)

    inputs = [
        rng.dirichlet(np.ones(engine.dim))
        for _ in range(engine.N)
    ]

    iterations, energy = engine.solve_coupled_relaxation(inputs)

    print("ChronoLLM — relaxation temporelle couplée")
    print(f"Itérations : {iterations}")
    print(f"Énergie totale : {energy:.10f}")
    print(f"Invariants : {engine.check_all_invariants()}")
    print(f"Omega normalisé : {np.sum(engine.observer.Omega):.12f}")
