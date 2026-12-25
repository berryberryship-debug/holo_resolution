
"""
HOLO-RÉSOLUTION — PHASE II
Module 1 : quantum_channels.py

Représentation et opérations sur les canaux quantiques.

Convention :
    E(rho) = sum_k K_k rho K_k†

Un canal CPTP satisfait :
    CP : sa matrice de Choi est positive semi-définie.
    TP : sum_k K_k† K_k = I.

Les dimensions d'entrée et de sortie peuvent être différentes.
Dépendance : NumPy.
"""

from __future__ import annotations

from typing import Iterable, Sequence
import numpy as np


Array = np.ndarray


class QuantumChannelError(ValueError):
    """Erreur de construction ou d'application d'un canal quantique."""


def _as_complex_matrix(value: Array, name: str) -> Array:
    matrix = np.asarray(value, dtype=np.complex128)

    if matrix.ndim != 2:
        raise QuantumChannelError(
            f"{name} doit être une matrice bidimensionnelle."
        )

    if not np.all(np.isfinite(matrix)):
        raise QuantumChannelError(
            f"{name} contient des valeurs non finies."
        )

    return matrix


def validate_density_matrix(
    rho: Array,
    tol: float = 1e-10
) -> Array:
    """
    Vérifie qu'une matrice représente un état quantique.

    Conditions :
        - matrice carrée ;
        - hermiticité ;
        - trace égale à 1 ;
        - positivité semi-définie.
    """

    rho = _as_complex_matrix(rho, "rho")

    if rho.shape[0] != rho.shape[1]:
        raise QuantumChannelError(
            "La matrice de densité doit être carrée."
        )

    if not np.allclose(rho, rho.conj().T, atol=tol, rtol=0):
        raise QuantumChannelError(
            "La matrice de densité n'est pas hermitienne."
        )

    trace = np.trace(rho)

    if not np.isclose(trace.real, 1.0, atol=tol, rtol=0):
        raise QuantumChannelError(
            f"La trace doit être égale à 1 ; valeur reçue : {trace}."
        )

    if abs(trace.imag) > tol:
        raise QuantumChannelError(
            "La trace possède une partie imaginaire non nulle."
        )

    eigenvalues = np.linalg.eigvalsh(
        (rho + rho.conj().T) / 2
    )

    if eigenvalues.min() < -tol:
        raise QuantumChannelError(
            "La matrice de densité n'est pas positive semi-définie."
        )

    return rho


class QuantumChannel:
    """
    Canal quantique défini par une famille d'opérateurs de Kraus.

    Parameters
    ----------
    kraus_operators:
        Liste non vide de matrices K_k de dimensions
        (dim_out, dim_in).

    require_trace_preserving:
        Si True, la construction échoue lorsque la condition TP
        n'est pas satisfaite.
    """

    def __init__(
        self,
        kraus_operators: Iterable[Array],
        require_trace_preserving: bool = False,
        tol: float = 1e-10
    ) -> None:

        operators = [
            _as_complex_matrix(K, f"K[{i}]")
            for i, K in enumerate(kraus_operators)
        ]

        if not operators:
            raise QuantumChannelError(
                "Un canal doit contenir au moins un opérateur de Kraus."
            )

        input_dim = operators[0].shape[1]
        output_dim = operators[0].shape[0]

        for i, K in enumerate(operators):

            if K.shape != (output_dim, input_dim):
                raise QuantumChannelError(
                    f"K[{i}] possède une dimension incompatible."
                )

        self._kraus = tuple(K.copy() for K in operators)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.tol = float(tol)

        if self.tol <= 0:
            raise QuantumChannelError(
                "La tolérance doit être strictement positive."
            )

        if require_trace_preserving and not self.is_tp():
            raise QuantumChannelError(
                "Les opérateurs ne satisfont pas la condition TP."
            )

    @property
    def kraus_operators(self) -> tuple[Array, ...]:
        """Retourne des copies des opérateurs de Kraus."""

        return tuple(K.copy() for K in self._kraus)

    @property
    def dimensions(self) -> tuple[int, int]:
        """Retourne (dimension entrée, dimension sortie)."""

        return self.input_dim, self.output_dim

    def completeness_operator(self) -> Array:
        """
        Calcule :
            S = sum_k K_k† K_k

        Pour un canal TP :
            S = I.
        """

        result = np.zeros(
            (self.input_dim, self.input_dim),
            dtype=np.complex128
        )

        for K in self._kraus:
            result += K.conj().T @ K

        return result

    def tp_error(self) -> float:
        """Norme de Frobenius de la violation éventuelle de TP."""

        identity = np.eye(
            self.input_dim,
            dtype=np.complex128
        )

        return float(
            np.linalg.norm(
                self.completeness_operator() - identity,
                ord="fro"
            )
        )

    def is_tp(self, tol: float | None = None) -> bool:
        """Vérifie la préservation de la trace."""

        threshold = self.tol if tol is None else tol

        identity = np.eye(
            self.input_dim,
            dtype=np.complex128
        )

        return bool(
            np.allclose(
                self.completeness_operator(),
                identity,
                atol=threshold,
                rtol=0
            )
        )

    def choi_matrix(self) -> Array:
        """
        Construit la matrice de Choi :

            J(E) = sum_k |K_k>><<K_k|

        Vectorisation utilisée : ordre colonne (Fortran).
        Dimensions : (dim_out * dim_in, dim_out * dim_in).
        """

        size = self.output_dim * self.input_dim

        choi = np.zeros(
            (size, size),
            dtype=np.complex128
        )

        for K in self._kraus:
            vector = K.reshape(-1, order="F")
            choi += np.outer(vector, vector.conj())

        return (choi + choi.conj().T) / 2

    def cp_min_eigenvalue(self) -> float:
        """Plus petite valeur propre de la matrice de Choi."""

        eigenvalues = np.linalg.eigvalsh(
            self.choi_matrix()
        )

        return float(eigenvalues.min())

    def is_cp(self, tol: float | None = None) -> bool:
        """
        Vérifie la complète positivité par positivité
        semi-définie de la matrice de Choi.
        """

        threshold = self.tol if tol is None else tol

        return self.cp_min_eigenvalue() >= -threshold

    def is_cptp(self, tol: float | None = None) -> bool:
        """Vérifie simultanément CP et TP."""

        return self.is_cp(tol) and self.is_tp(tol)

    def apply(
        self,
        rho: Array,
        validate_input: bool = True
    ) -> Array:
        """
        Applique le canal à un état quantique :

            rho_out = sum_k K_k rho K_k†

        Un canal non TP peut produire un état non normalisé.
        """

        if validate_input:
            rho = validate_density_matrix(rho, self.tol)
        else:
            rho = _as_complex_matrix(rho, "rho")

        if rho.shape != (self.input_dim, self.input_dim):
            raise QuantumChannelError(
                "La dimension de rho ne correspond pas "
                "à la dimension d'entrée du canal."
            )

        output = np.zeros(
            (self.output_dim, self.output_dim),
            dtype=np.complex128
        )

        for K in self._kraus:
            output += K @ rho @ K.conj().T

        return (output + output.conj().T) / 2

    def compose(
        self,
        before: "QuantumChannel"
    ) -> "QuantumChannel":
        """
        Composition :
            self.compose(before) = self ∘ before

        Le canal 'before' est appliqué en premier.
        Les opérateurs résultants sont K_i @ L_j.
        """

        if before.output_dim != self.input_dim:
            raise QuantumChannelError(
                "Dimensions incompatibles pour la composition."
            )

        composed = [
            K @ L
            for K in self._kraus
            for L in before._kraus
        ]

        return QuantumChannel(
            composed,
            require_trace_preserving=False,
            tol=max(self.tol, before.tol)
        )

    def tensor(
        self,
        other: "QuantumChannel"
    ) -> "QuantumChannel":
        """
        Produit tensoriel de deux canaux indépendants.

        Opérateurs :
            K_i ⊗ L_j
        """

        operators = [
            np.kron(K, L)
            for K in self._kraus
            for L in other._kraus
        ]

        return QuantumChannel(
            operators,
            require_trace_preserving=False,
            tol=max(self.tol, other.tol)
        )

    def partial_trace_output_of_choi(self) -> Array:
        """
        Trace partielle sur l'espace de sortie.

        Pour un canal TP :
            Tr_out[J(E)] = I_in.
        """

        choi = self.choi_matrix()

        tensor = choi.reshape(
            self.output_dim,
            self.input_dim,
            self.output_dim,
            self.input_dim
        )

        return np.trace(
            tensor,
            axis1=0,
            axis2=2
        )

    def choi_tp_error(self) -> float:
        """Contrôle TP indépendant à partir de la matrice de Choi."""

        identity = np.eye(
            self.input_dim,
            dtype=np.complex128
        )

        reduced = self.partial_trace_output_of_choi()

        return float(
            np.linalg.norm(
                reduced - identity,
                ord="fro"
            )
        )

    @classmethod
    def identity(cls, dimension: int) -> "QuantumChannel":
        """Construit le canal identité."""

        if dimension < 1:
            raise QuantumChannelError(
                "La dimension doit être positive."
            )

        identity = np.eye(
            dimension,
            dtype=np.complex128
        )

        return cls(
            [identity],
            require_trace_preserving=True
        )

    @classmethod
    def depolarizing_qubit(
        cls,
        probability: float
    ) -> "QuantumChannel":
        """
        Canal dépolarisant d'un qubit :

            E(rho) = (1-p)rho + p I/2

        avec 0 <= p <= 1.

        Représentation de Kraus :
            K0 = sqrt(1-p) I
            K1 = sqrt(p/3) X
            K2 = sqrt(p/3) Y
            K3 = sqrt(p/3) Z
        """

        p = float(probability)

        if not 0.0 <= p <= 1.0:
            raise QuantumChannelError(
                "La probabilité doit appartenir à [0, 1]."
            )

        identity = np.eye(2, dtype=np.complex128)

        pauli_x = np.array(
            [[0, 1], [1, 0]],
            dtype=np.complex128
        )

        pauli_y = np.array(
            [[0, -1j], [1j, 0]],
            dtype=np.complex128
        )

        pauli_z = np.array(
            [[1, 0], [0, -1]],
            dtype=np.complex128
        )

        operators = [
            np.sqrt(1.0 - p) * identity,
            np.sqrt(p / 3.0) * pauli_x,
            np.sqrt(p / 3.0) * pauli_y,
            np.sqrt(p / 3.0) * pauli_z
        ]

        return cls(
            operators,
            require_trace_preserving=True
        )

    @classmethod
    def amplitude_damping(
        cls,
        probability: float
    ) -> "QuantumChannel":
        """
        Canal d'amortissement d'amplitude d'un qubit.

        0 <= p <= 1.
        """

        p = float(probability)

        if not 0.0 <= p <= 1.0:
            raise QuantumChannelError(
                "La probabilité doit appartenir à [0, 1]."
            )

        K0 = np.array(
            [
                [1.0, 0.0],
                [0.0, np.sqrt(1.0 - p)]
            ],
            dtype=np.complex128
        )

        K1 = np.array(
            [
                [0.0, np.sqrt(p)],
                [0.0, 0.0]
            ],
            dtype=np.complex128
        )

        return cls(
            [K0, K1],
            require_trace_preserving=True
        )


__all__ = [
    "QuantumChannel",
    "QuantumChannelError",
    "validate_density_matrix"
]
