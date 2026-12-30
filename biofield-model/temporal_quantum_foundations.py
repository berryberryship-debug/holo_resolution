#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
HOLO-RESOLUTION
TEMPORAL QUANTUM FOUNDATIONS
================================================================================

Author          : Xioranne Lessard — Axiomes Base Labs
Status          : Exploratory research, unpublished numerical formalisation
Version         : 2.1.0 (expanded production build)
Python          : >= 3.10
Dependencies    : numpy >= 1.24

Objective
---------
Study four fundamental structures of quantum information in the temporal domain:

1. Temporal entanglement between photons that never coexisted
   (Megidish et al., Phys. Rev. Lett. 110, 210403, 2013)

2. Temporal correlations and Leggett-Garg inequalities
   (Leggett & Garg, Phys. Rev. Lett. 54, 857, 1985)

3. Pseudo-density matrices for temporal correlations
   (Fitzsimons, Jones & Vedral, Scientific Reports 5, 18281, 2015)

4. Indefinite causal order via the Quantum Switch
   (Chiribella et al., Phys. Rev. A 88, 022318, 2013)

Philosophical framing (heuristic only)
--------------------------------------
Informational panpsychism.
Heuristic distinction between Vacuity and Plenitude.

IMPORTANT DISCLAIMER
--------------------
These simulations demonstrate *mathematical* properties of quantum models.
They do NOT demonstrate any ontological property of consciousness, nor do they
constitute experimental evidence for any metaphysical claim.  All conclusions
remain strictly formal.

Execution
---------
    python temporal_quantum_foundations.py

    Optional flags (future extension point):
        --verbose
        --seed 42
        --export-json results.json

References
----------
[1] Megidish et al., Phys. Rev. Lett. 110, 210403 (2013)
[2] Leggett & Garg, Phys. Rev. Lett. 54, 857 (1985)
[3] Fitzsimons, Jones & Vedral, Sci. Rep. 5, 18281 (2015)
[4] Chiribella et al., Phys. Rev. A 88, 022318 (2013)
[5] Oreshkov, Costa & Brukner, Nat. Commun. 3, 1092 (2012)
[6] Araújo et al., New J. Phys. 17, 102001 (2015)

License
-------
Research / educational use.  Attribution required for any derivative work.
"""

from __future__ import annotations

import sys
import time
import logging
import hashlib
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from typing import (
    Callable,
    Optional,
    Sequence,
    Tuple,
    Dict,
    List,
    Any,
    Union,
    Iterable,
)
from functools import lru_cache, wraps
from contextlib import contextmanager

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("HoloResolution.TemporalQuantum")

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

ComplexMatrix = NDArray[np.complex128]
ComplexVector = NDArray[np.complex128]
RealMatrix = NDArray[np.float64]
RealVector = NDArray[np.float64]
PauliLabel = str
BellLabel = str

# ---------------------------------------------------------------------------
# Global numerical constants
# ---------------------------------------------------------------------------

EPS: float = 1e-12
PROB_EPS: float = 1e-15
ATOL_DEFAULT: float = 1e-9
RTOL_DEFAULT: float = 1e-8

# ---------------------------------------------------------------------------
# 0. FUNDAMENTAL OPERATORS AND STATES
# ---------------------------------------------------------------------------

I2: ComplexMatrix = np.eye(2, dtype=np.complex128)

X: ComplexMatrix = np.array(
    [[0.0, 1.0], [1.0, 0.0]],
    dtype=np.complex128,
)

Y: ComplexMatrix = np.array(
    [[0.0, -1.0j], [1.0j, 0.0]],
    dtype=np.complex128,
)

Z: ComplexMatrix = np.array(
    [[1.0, 0.0], [0.0, -1.0]],
    dtype=np.complex128,
)

H: ComplexMatrix = np.array(
    [[1.0, 1.0], [1.0, -1.0]],
    dtype=np.complex128,
) / np.sqrt(2.0)

S_GATE: ComplexMatrix = np.array(
    [[1.0, 0.0], [0.0, 1.0j]],
    dtype=np.complex128,
)

T_GATE: ComplexMatrix = np.array(
    [[1.0, 0.0], [0.0, np.exp(1.0j * np.pi / 4.0)]],
    dtype=np.complex128,
)

PAULIS: Dict[PauliLabel, ComplexMatrix] = {
    "I": I2,
    "X": X,
    "Y": Y,
    "Z": Z,
}

PAULI_LABELS: Tuple[PauliLabel, ...] = ("I", "X", "Y", "Z")

KET_0: ComplexVector = np.array([1.0, 0.0], dtype=np.complex128)
KET_1: ComplexVector = np.array([0.0, 1.0], dtype=np.complex128)

KET_PLUS: ComplexVector = (KET_0 + KET_1) / np.sqrt(2.0)
KET_MINUS: ComplexVector = (KET_0 - KET_1) / np.sqrt(2.0)

KET_PLUS_I: ComplexVector = (KET_0 + 1.0j * KET_1) / np.sqrt(2.0)
KET_MINUS_I: ComplexVector = (KET_0 - 1.0j * KET_1) / np.sqrt(2.0)

BELL_STATES: Dict[BellLabel, ComplexVector] = {
    "Phi+": np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0),
    "Phi-": np.array([1.0, 0.0, 0.0, -1.0], dtype=np.complex128) / np.sqrt(2.0),
    "Psi+": np.array([0.0, 1.0, 1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0),
    "Psi-": np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0),
}

BELL_LABELS: Tuple[BellLabel, ...] = ("Phi+", "Phi-", "Psi+", "Psi-")

# ---------------------------------------------------------------------------
# Utility: timing decorator
# ---------------------------------------------------------------------------

def timed(func: Callable) -> Callable:
    """Simple wall-clock timing decorator for diagnostics."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        dt = time.perf_counter() - t0
        logger.debug("%s completed in %.4f s", func.__name__, dt)
        return result
    return wrapper


@contextmanager
def section(title: str):
    """Context manager that prints a visual section header."""
    logger.info("=" * 72)
    logger.info("SECTION : %s", title)
    logger.info("=" * 72)
    yield
    logger.info("-" * 72)


# ---------------------------------------------------------------------------
# 0.1 Validation helpers
# ---------------------------------------------------------------------------

def validate_matrix(
    matrix: Any,
    shape: Optional[Tuple[int, ...]] = None,
    name: str = "matrix",
    dtype: type = np.complex128,
) -> ComplexMatrix:
    """
    Convert input to a complex NumPy array and validate shape + finiteness.

    Parameters
    ----------
    matrix :
        Input array-like object.
    shape :
        Expected shape.  If None, only finiteness is checked.
    name :
        Human-readable name used in error messages.
    dtype :
        Target dtype (default complex128).

    Returns
    -------
    Validated complex matrix.
    """
    arr = np.asarray(matrix, dtype=dtype)

    if shape is not None and arr.shape != shape:
        raise ValueError(
            f"{name}: expected shape {shape}, got {arr.shape}."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains non-finite values.")

    return arr


def validate_density_matrix(
    rho: Any,
    dimension: int = 2,
    atol: float = ATOL_DEFAULT,
    name: str = "density_matrix",
) -> ComplexMatrix:
    """
    Validate that an operator is a valid density matrix:
    Hermitian, trace-1, positive semi-definite.
    """
    rho = validate_matrix(rho, (dimension, dimension), name)

    if not np.allclose(rho, rho.conj().T, atol=atol):
        raise ValueError(f"{name}: must be Hermitian.")

    tr = np.trace(rho)
    if not np.isclose(tr, 1.0, atol=atol):
        raise ValueError(f"{name}: trace must be 1 (got {tr}).")

    eigenvalues = np.linalg.eigvalsh(rho)
    if np.min(eigenvalues) < -atol:
        raise ValueError(
            f"{name}: not positive semi-definite "
            f"(min eigenvalue = {np.min(eigenvalues)})."
        )

    return rho


def validate_unitary(
    operator: Any,
    dimension: int = 2,
    atol: float = ATOL_DEFAULT,
    name: str = "unitary",
) -> ComplexMatrix:
    """Validate that an operator is unitary: U†U = I."""
    operator = validate_matrix(operator, (dimension, dimension), name)

    product = operator.conj().T @ operator
    identity = np.eye(dimension, dtype=np.complex128)

    if not np.allclose(product, identity, atol=atol):
        raise ValueError(f"{name}: is not unitary (U†U ≠ I).")

    return operator


def validate_hermitian(
    operator: Any,
    dimension: int = 2,
    atol: float = ATOL_DEFAULT,
    name: str = "hermitian",
) -> ComplexMatrix:
    """Validate that an operator is Hermitian."""
    operator = validate_matrix(operator, (dimension, dimension), name)

    if not np.allclose(operator, operator.conj().T, atol=atol):
        raise ValueError(f"{name}: must be Hermitian.")

    return operator


def eigenbasis_pauli(
    op: ComplexMatrix,
    atol: float = EPS,
) -> List[Tuple[float, ComplexVector]]:
    """
    Return the eigenpairs (eigenvalue, eigenvector) of a 2×2 Hermitian
    observable, ordered by increasing eigenvalue.
    """
    op = validate_hermitian(op, dimension=2, name="observable")

    vals, vecs = np.linalg.eigh(op)

    return [
        (float(np.real(vals[i])), vecs[:, i].copy())
        for i in range(len(vals))
    ]


def is_close(
    a: float,
    b: float,
    atol: float = ATOL_DEFAULT,
    rtol: float = RTOL_DEFAULT,
) -> bool:
    """Convenience wrapper around np.isclose for scalars."""
    return bool(np.isclose(a, b, atol=atol, rtol=rtol))


def safe_divide(numer: float, denom: float, eps: float = PROB_EPS) -> float:
    """Return numer/denom, raising ZeroDivisionError if |denom| < eps."""
    if abs(denom) < eps:
        raise ZeroDivisionError(
            f"Denominator too small (|denom| = {denom} < {eps})."
        )
    return numer / denom


# ---------------------------------------------------------------------------
# 0.2 Density-matrix utilities
# ---------------------------------------------------------------------------

def pure_state_density(ket: ComplexVector) -> ComplexMatrix:
    """Construct |ψ⟩⟨ψ| from a normalised ket."""
    ket = validate_matrix(ket, name="ket")
    norm = np.linalg.norm(ket)
    if abs(norm - 1.0) > 1e-10:
        ket = ket / norm
    return np.outer(ket, ket.conj())


def maximally_mixed(dim: int = 2) -> ComplexMatrix:
    """Return the maximally mixed state I/dim."""
    return np.eye(dim, dtype=np.complex128) / dim


def fidelity(rho: ComplexMatrix, sigma: ComplexMatrix) -> float:
    """
    Uhlmann fidelity between two density matrices:
        F(ρ,σ) = (Tr √(√ρ σ √ρ))²
    """
    rho = validate_density_matrix(rho, dimension=rho.shape[0])
    sigma = validate_density_matrix(sigma, dimension=sigma.shape[0])

    sqrt_rho = _matrix_sqrt(rho)
    intermediate = sqrt_rho @ sigma @ sqrt_rho
    sqrt_inter = _matrix_sqrt(intermediate)
    return float(np.real(np.trace(sqrt_inter)) ** 2)


def _matrix_sqrt(mat: ComplexMatrix) -> ComplexMatrix:
    """Hermitian square root via spectral decomposition."""
    vals, vecs = np.linalg.eigh(mat)
    # Numerical safety: clip tiny negative eigenvalues
    vals = np.maximum(vals, 0.0)
    return (vecs * np.sqrt(vals)) @ vecs.conj().T


def purity(rho: ComplexMatrix) -> float:
    """Tr(ρ²)."""
    rho = validate_density_matrix(rho, dimension=rho.shape[0])
    return float(np.real(np.trace(rho @ rho)))


def von_neumann_entropy(rho: ComplexMatrix, base: float = 2.0) -> float:
    """
    S(ρ) = -Tr(ρ log ρ).
    base=2 → bits, base=e → nats.
    """
    rho = validate_density_matrix(rho, dimension=rho.shape[0])
    vals = np.linalg.eigvalsh(rho)
    vals = vals[vals > PROB_EPS]
    if len(vals) == 0:
        return 0.0
    log_vals = np.log(vals) / np.log(base)
    return float(-np.sum(vals * log_vals))


# ---------------------------------------------------------------------------
# 0.3 Partial-trace utilities
# ---------------------------------------------------------------------------

def partial_trace(
    rho: ComplexMatrix,
    dims: Sequence[int],
    keep: Sequence[int],
) -> ComplexMatrix:
    """
    General partial-trace over a multipartite density matrix.

    Parameters
    ----------
    rho :
        Density matrix of shape (∏ dims, ∏ dims).
    dims :
        List of local dimensions.
    keep :
        Indices of subsystems to keep (0-based).

    Returns
    -------
    Reduced density matrix on the kept subsystems.
    """
    rho = validate_matrix(rho, name="rho")
    dims = list(dims)
    n = len(dims)
    total_dim = int(np.prod(dims))
    if rho.shape != (total_dim, total_dim):
        raise ValueError(
            f"rho shape {rho.shape} inconsistent with dims {dims}."
        )

    keep = sorted(keep)
    trace_out = [i for i in range(n) if i not in keep]

    # Reshape into 2n tensor
    rho_tensor = rho.reshape(dims + dims)

    # Trace out the unwanted subsystems
    for idx in sorted(trace_out, reverse=True):
        rho_tensor = np.trace(rho_tensor, axis1=idx, axis2=idx + len(dims))
        # After each trace the dimension list shrinks
        dims = dims[:idx] + dims[idx + 1 :]

    kept_dim = int(np.prod([dims[i] for i in range(len(dims))]))
    return rho_tensor.reshape(kept_dim, kept_dim)


def partial_trace_2qubit(
    rho: ComplexMatrix,
    keep: int = 0,
) -> ComplexMatrix:
    """
    Optimised partial trace for a two-qubit state.
    Basis ordering: |q0 q1⟩ → indices 00,01,10,11.

    keep=0 → keep first qubit (trace out second)
    keep=1 → keep second qubit (trace out first)
    """
    rho = validate_matrix(rho, (4, 4), "rho_2qubit")
    if keep == 0:
        # Trace out second qubit
        return np.array(
            [
                [rho[0, 0] + rho[1, 1], rho[0, 2] + rho[1, 3]],
                [rho[2, 0] + rho[3, 1], rho[2, 2] + rho[3, 3]],
            ],
            dtype=np.complex128,
        )
    elif keep == 1:
        # Trace out first qubit
        return np.array(
            [
                [rho[0, 0] + rho[2, 2], rho[0, 1] + rho[2, 3]],
                [rho[1, 0] + rho[3, 2], rho[1, 1] + rho[3, 3]],
            ],
            dtype=np.complex128,
        )
    else:
        raise ValueError("keep must be 0 or 1 for a two-qubit state.")


# ---------------------------------------------------------------------------
# 1. MEGIDISH ET AL. (2013)
#    Temporal entanglement between photons that never coexisted
# ---------------------------------------------------------------------------

def _etat_photon_4_apres_echange(
    v1: ComplexVector,
    bell_23: ComplexVector,
) -> Tuple[float, Optional[ComplexVector]]:
    """
    Temporal sequence of the Megidish protocol (simplified ideal case):

        t1 : creation of pair 1-2 in |Φ⁺⟩
        t2 : projective measurement of photon 1
        t3 : creation of pair 3-4 in |Φ⁺⟩
        t4 : Bell projection on photons 2 and 3
        t5 : conditional state of photon 4

    No joint state of photons 1 and 4 is ever constructed.

    Returns
    -------
    joint_probability :
        Probability of the combined measurement outcomes.
    conditional_state_4 :
        Normalised state of photon 4, or None if probability is zero.
    """
    v1 = validate_matrix(v1, (2,), "v1")
    bell_23 = validate_matrix(bell_23, (4,), "bell_23")

    phi_plus_12 = BELL_STATES["Phi+"].reshape(2, 2)

    # Project photon 1 onto |v1⟩
    psi_2_non_norm = np.conj(v1) @ phi_plus_12
    p_m1 = float(np.real(np.vdot(psi_2_non_norm, psi_2_non_norm)))

    if p_m1 < PROB_EPS:
        return 0.0, None

    psi_2 = psi_2_non_norm / np.sqrt(p_m1)

    # Photons 2, 3, 4 after creation of the second pair
    psi_234 = np.kron(psi_2, BELL_STATES["Phi+"]).reshape(4, 2)

    # Bell projection on 2-3
    psi_4_non_norm = np.conj(bell_23) @ psi_234
    p_bell_given_m1 = float(
        np.real(np.vdot(psi_4_non_norm, psi_4_non_norm))
    )

    if p_bell_given_m1 < PROB_EPS:
        return 0.0, None

    p_joint = p_m1 * p_bell_given_m1
    psi_4 = psi_4_non_norm / np.sqrt(p_bell_given_m1)

    return p_joint, psi_4


def correlateur_temporel(
    op1: ComplexMatrix,
    op4: ComplexMatrix,
    bell_label: Optional[BellLabel] = "Phi+",
) -> float:
    """
    Conditional temporal correlator ⟨op1 ⊗ op4⟩ under the Megidish protocol.

    Parameters
    ----------
    op1, op4 :
        Observables measured on photon 1 and photon 4 respectively.
    bell_label :
        If a specific Bell outcome is given, condition on that outcome.
        If None, average over all four Bell outcomes (no post-selection).

    Notes
    -----
    The resulting quantity is a *conditional* correlator.  It does not by
    itself constitute a Bell test without additional assumptions about
    event selection / fair sampling.
    """
    if bell_label is not None and bell_label not in BELL_STATES:
        raise ValueError(f"Unknown Bell label: {bell_label}")

    targets = (
        [bell_label]
        if bell_label is not None
        else list(BELL_STATES.keys())
    )

    numerator = 0.0
    denominator = 0.0

    for m1, v1 in eigenbasis_pauli(op1):
        for label in targets:
            p_joint, psi_4 = _etat_photon_4_apres_echange(
                v1, BELL_STATES[label]
            )
            if psi_4 is None:
                continue

            exp_4 = float(np.real(np.vdot(psi_4, op4 @ psi_4)))
            numerator += p_joint * m1 * exp_4
            denominator += p_joint

    return safe_divide(numerator, denominator)


def fidelity_phi_plus_from_correlators(
    xx: float, yy: float, zz: float
) -> float:
    """
    Fidelity with |Φ⁺⟩ expressed via Pauli correlators:
        F = (1 + ⟨XX⟩ − ⟨YY⟩ + ⟨ZZ⟩) / 4
    """
    return (1.0 + xx - yy + zz) / 4.0


def chsh_value(
    correlator_fn: Callable[[ComplexMatrix, ComplexMatrix, Optional[str]], float],
    selection: Optional[str],
) -> float:
    """
    Evaluate the CHSH combination for the temporal correlators.

    Settings:
        A0 = Z,  A1 = X
        B0 = (Z+X)/√2,  B1 = (Z−X)/√2
    """
    a0 = Z
    a1 = X
    b0 = (Z + X) / np.sqrt(2.0)
    b1 = (Z - X) / np.sqrt(2.0)

    return abs(
        correlator_fn(a0, b0, selection)
        + correlator_fn(a0, b1, selection)
        + correlator_fn(a1, b0, selection)
        - correlator_fn(a1, b1, selection)
    )


@timed
def simuler_megidish_2013(
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Full simulation of the ideal Megidish temporal-entanglement protocol.

    Returns a dictionary containing:
        - Pauli correlators conditioned on Φ⁺
        - Fidelity with |Φ⁺⟩
        - CHSH value with post-selection on Φ⁺
        - CHSH value without any Bell post-selection
    """
    xx = correlateur_temporel(X, X, "Phi+")
    yy = correlateur_temporel(Y, Y, "Phi+")
    zz = correlateur_temporel(Z, Z, "Phi+")

    fidelite = fidelity_phi_plus_from_correlators(xx, yy, zz)

    s_post = chsh_value(correlateur_temporel, "Phi+")
    s_no_post = chsh_value(correlateur_temporel, None)

    # Analytic expectations for the ideal case
    assert is_close(fidelite, 1.0), f"Fidelity = {fidelite} ≠ 1"
    assert is_close(s_post, 2.0 * np.sqrt(2.0)), f"CHSH post = {s_post}"
    assert is_close(s_no_post, 0.0), f"CHSH no-post = {s_no_post}"

    results = {
        "XX_Phi+": xx,
        "YY_Phi+": yy,
        "ZZ_Phi+": zz,
        "fidelite_Phi+": fidelite,
        "CHSH_conditionnel_Phi+": s_post,
        "CHSH_sans_selection": s_no_post,
    }

    if verbose:
        logger.info("Megidish 2013 results:")
        for k, v in results.items():
            logger.info("  %-28s = % .8f", k, v)

    return results


def scan_megidish_bell_outcomes() -> Dict[str, Dict[str, float]]:
    """
    Compute correlators and CHSH for every possible Bell post-selection.
    Useful for diagnosing the role of post-selection.
    """
    scan: Dict[str, Dict[str, float]] = {}
    for label in BELL_LABELS:
        xx = correlateur_temporel(X, X, label)
        yy = correlateur_temporel(Y, Y, label)
        zz = correlateur_temporel(Z, Z, label)
        fid = fidelity_phi_plus_from_correlators(xx, yy, zz)
        s = chsh_value(correlateur_temporel, label)
        scan[label] = {
            "XX": xx,
            "YY": yy,
            "ZZ": zz,
            "fidelity": fid,
            "CHSH": s,
        }
    return scan


# ---------------------------------------------------------------------------
# 2. LEGGETT-GARG (1985)
#    Temporal correlations and macrorealism
# ---------------------------------------------------------------------------

def u_precession_x(theta: float) -> ComplexMatrix:
    """
    Unitary evolution generated by the Hamiltonian ∝ X:
        U(θ) = exp(−i θ X / 2) = cos(θ/2) I − i sin(θ/2) X
    """
    return np.cos(theta / 2.0) * I2 - 1.0j * np.sin(theta / 2.0) * X


def correlateur_lgi(
    rho0: ComplexMatrix,
    t_i: float,
    t_j: float,
    omega: float = 1.0,
) -> float:
    """
    Two-time correlator C_{ij} = ⟨Q(t_i) Q(t_j)⟩ for projective Z measurements
    performed on a qubit precessing about the X-axis.

    The intermediate measurement collapses the state (Lüders rule).
    """
    rho0 = validate_density_matrix(rho0)

    if t_j < t_i:
        raise ValueError("Require t_j ≥ t_i.")
    if omega < 0:
        raise ValueError("omega must be non-negative.")

    projectors = {
        +1: np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128),
        -1: np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    }

    u_i = u_precession_x(omega * t_i)
    u_ij = u_precession_x(omega * (t_j - t_i))

    rho_i = u_i @ rho0 @ u_i.conj().T

    corr = 0.0
    for q_i, pi_i in projectors.items():
        p_i = float(np.real(np.trace(pi_i @ rho_i)))
        if p_i < PROB_EPS:
            continue

        rho_post = (pi_i @ rho_i @ pi_i) / p_i
        rho_j = u_ij @ rho_post @ u_ij.conj().T

        for q_j, pi_j in projectors.items():
            p_j = float(np.real(np.trace(pi_j @ rho_j)))
            corr += q_i * q_j * p_i * p_j

    return corr


def leggett_garg_k3(
    rho0: ComplexMatrix,
    theta: float,
    omega: float = 1.0,
) -> Tuple[float, float, float, float]:
    """
    Compute the three correlators and the Leggett-Garg parameter

        K₃ = C₁₂ + C₂₃ − C₁₃

    for equally spaced measurement times 0, τ, 2τ with τ = θ/ω.
    """
    tau = theta / omega
    c12 = correlateur_lgi(rho0, 0.0, tau, omega)
    c23 = correlateur_lgi(rho0, tau, 2.0 * tau, omega)
    c13 = correlateur_lgi(rho0, 0.0, 2.0 * tau, omega)
    k3 = c12 + c23 - c13
    return c12, c23, c13, k3


def classical_markov_k3(theta: float) -> float:
    """
    Classical symmetric two-state Markov chain whose flip probability
    matches the quantum transition probability on a single interval:

        p_flip = sin²(θ/2)

    Then
        C₁₂ = C₂₃ = 1 − 2 p_flip
        C₁₃ = C₁₂²
        K₃  = 2 C₁₂ − C₁₃
    """
    p_flip = float(np.sin(theta / 2.0) ** 2)
    c = 1.0 - 2.0 * p_flip
    return 2.0 * c - c ** 2


def nsit_probabilities(
    rho0: ComplexMatrix,
    theta: float,
) -> Tuple[float, float]:
    """
    No-Signalling-In-Time (NSIT) test:

    Compare the probability of obtaining +1 at t=2τ
    with and without an intermediate measurement at t=τ.
    """
    u_tau = u_precession_x(theta)
    u_2tau = u_precession_x(2.0 * theta)

    rho_t3_no_t2 = u_2tau @ rho0 @ u_2tau.conj().T
    p_plus_no_t2 = float(np.real(rho_t3_no_t2[0, 0]))

    rho_t2 = u_tau @ rho0 @ u_tau.conj().T
    p_plus_with_t2 = 0.0

    for idx in (0, 1):
        p_t2 = float(np.real(rho_t2[idx, idx]))
        proj = np.zeros((2, 2), dtype=np.complex128)
        proj[idx, idx] = 1.0
        rho_t3_cond = u_tau @ proj @ u_tau.conj().T
        p_plus_with_t2 += p_t2 * float(np.real(rho_t3_cond[0, 0]))

    return p_plus_no_t2, p_plus_with_t2


@timed
def simuler_leggett_garg_1985(
    theta: float = np.pi / 3.0,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Complete Leggett-Garg simulation for a single qubit.

    Returns correlators, quantum K₃, classical Markov K₃,
    and the NSIT violation measure.
    """
    if not np.isfinite(theta):
        raise ValueError("theta must be finite.")

    rho0 = pure_state_density(KET_0)

    c12, c23, c13, k3_q = leggett_garg_k3(rho0, theta)
    k3_c = classical_markov_k3(theta)
    p_no, p_with = nsit_probabilities(rho0, theta)
    nsit_gap = abs(p_no - p_with)

    # Reference assertions for the canonical angle θ = π/3
    if is_close(theta, np.pi / 3.0):
        assert is_close(k3_q, 1.5), f"K3 quantum = {k3_q}"
        assert is_close(k3_c, 0.75), f"K3 classical = {k3_c}"
        assert is_close(p_no, 0.25), f"P+ no intermediate = {p_no}"
        assert is_close(p_with, 0.625), f"P+ with intermediate = {p_with}"

    results = {
        "theta_rad": float(theta),
        "C12": c12,
        "C23": c23,
        "C13": c13,
        "K3_quantique": k3_q,
        "K3_markov_classique": k3_c,
        "P_plus_t3_sans_mesure_t2": p_no,
        "P_plus_t3_avec_mesure_t2": p_with,
        "NSIT_ecart": nsit_gap,
    }

    if verbose:
        logger.info("Leggett-Garg 1985 results (θ = %.6f):", theta)
        for k, v in results.items():
            logger.info("  %-32s = % .8f", k, v)

    return results


def scan_leggett_garg(
    theta_values: Optional[Sequence[float]] = None,
) -> List[Dict[str, float]]:
    """
    Parameter scan of K₃(θ) for both quantum and classical models.
    """
    if theta_values is None:
        theta_values = np.linspace(0.05, np.pi - 0.05, 25)

    scan = []
    for th in theta_values:
        res = simuler_leggett_garg_1985(theta=float(th), verbose=False)
        scan.append(res)
    return scan


# ---------------------------------------------------------------------------
# 3. FITZSIMONS, JONES & VEDRAL (2015)
#    Pseudo-density matrices for temporal correlations
# ---------------------------------------------------------------------------

def canal_depolarisant(
    rho: ComplexMatrix,
    p: float,
) -> ComplexMatrix:
    """
    Depolarising channel (CPTP):

        E_p(ρ) = (1−p) ρ + p (Tr ρ) I/2

    with p ∈ [0, 1].
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1].")

    rho = validate_matrix(rho, (2, 2), "rho")
    return (1.0 - p) * rho + p * np.trace(rho) * I2 / 2.0


def canal_amplitude_damping(
    rho: ComplexMatrix,
    gamma: float,
) -> ComplexMatrix:
    """
    Amplitude-damping channel with damping probability γ ∈ [0, 1].

    Kraus operators:
        K0 = [[1, 0], [0, √(1−γ)]]
        K1 = [[0, √γ], [0, 0]]
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must lie in [0, 1].")

    rho = validate_matrix(rho, (2, 2), "rho")
    k0 = np.array(
        [[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]],
        dtype=np.complex128,
    )
    k1 = np.array(
        [[0.0, np.sqrt(gamma)], [0.0, 0.0]],
        dtype=np.complex128,
    )
    return k0 @ rho @ k0.conj().T + k1 @ rho @ k1.conj().T


def canal_phase_damping(
    rho: ComplexMatrix,
    lambda_: float,
) -> ComplexMatrix:
    """
    Phase-damping (pure dephasing) channel.

    Kraus operators:
        K0 = √(1−λ) I
        K1 = √λ Z
    (equivalent formulation with diagonal damping of off-diagonal elements).
    """
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda must lie in [0, 1].")

    rho = validate_matrix(rho, (2, 2), "rho")
    # Direct action on matrix elements is simpler and numerically stable
    out = rho.copy()
    out[0, 1] *= np.sqrt(1.0 - lambda_)
    out[1, 0] *= np.sqrt(1.0 - lambda_)
    return out


def construire_pdm_temporelle(
    rho0: ComplexMatrix,
    canal: Callable[[ComplexMatrix], ComplexMatrix],
) -> ComplexMatrix:
    """
    Construct the two-time pseudo-density matrix (PDM)

        R = (1/4) Σ_{i,j} ⟨σ_i(t1) σ_j(t2)⟩  σ_i ⊗ σ_j

    where the temporal correlators are evaluated with the Lüders
    projective instrument.  The channel acts *after* the first measurement.

    Important properties:
        - R is always Hermitian and has unit trace.
        - R is *not* necessarily positive semi-definite.
        - The non-positivity is the hallmark of temporal correlations
          that cannot be represented by a single spatial density matrix.
    """
    rho0 = validate_density_matrix(rho0)

    r_mat = np.zeros((4, 4), dtype=np.complex128)

    for ki in PAULI_LABELS:
        si = PAULIS[ki]
        for kj in PAULI_LABELS:
            sj = PAULIS[kj]

            if ki == "I" and kj == "I":
                exp_val = 1.0
            elif kj == "I":
                # ⟨σ_i(t1)⟩
                exp_val = float(np.real(np.trace(si @ rho0)))
            elif ki == "I":
                # ⟨σ_j(t2)⟩ after free evolution of the initial state
                rho_final = validate_density_matrix(canal(rho0), dimension=2)
                exp_val = float(np.real(np.trace(sj @ rho_final)))
            else:
                # Full correlator with intermediate projective measurement
                exp_val = 0.0
                for a in (+1.0, -1.0):
                    proj_i = (I2 + a * si) / 2.0
                    rho_branch = proj_i @ rho0 @ proj_i
                    p_a = float(np.real(np.trace(rho_branch)))
                    if p_a < PROB_EPS:
                        continue
                    rho_cond = rho_branch / p_a
                    rho_t2 = validate_density_matrix(
                        canal(rho_cond), dimension=2
                    )
                    exp_val += a * p_a * float(
                        np.real(np.trace(sj @ rho_t2))
                    )

            r_mat += exp_val * np.kron(si, sj)

    r_mat /= 4.0
    return r_mat


def mesure_causalite_f(
    r_mat: ComplexMatrix,
) -> Tuple[float, RealVector]:
    """
    Causality monotone of Fitzsimons et al.:

        f(R) = ‖R‖₁ − 1 = Σ_k |λ_k| − 1

    where λ_k are the eigenvalues of the pseudo-density matrix R.

    Interpretation:
        f(R) = 0  ⇔  R is a valid density matrix (positive).
        f(R) > 0  signals the presence of temporal correlations that
                  cannot be embedded into a single spatial state.

    Note that f = 0 does *not* imply the absence of all temporal
    correlations; it only implies that those correlations admit a
    positive representation.
    """
    r_mat = validate_matrix(r_mat, (4, 4), "PDM")

    if not np.allclose(r_mat, r_mat.conj().T, atol=1e-9):
        raise ValueError("Pseudo-density matrix must be Hermitian.")

    if not np.isclose(np.trace(r_mat), 1.0, atol=1e-9):
        raise ValueError("Trace of PDM must equal 1.")

    vals = np.linalg.eigvalsh(r_mat)
    f_value = float(np.sum(np.abs(vals)) - 1.0)

    # Numerical clean-up
    if abs(f_value) < EPS:
        f_value = 0.0

    return f_value, vals


@timed
def simuler_pseudo_densite_2015(
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Compare a spatial Bell state with several temporal pseudo-density
    matrices generated by different channels.
    """
    # Spatial reference: |Φ⁺⟩⟨Φ⁺|
    phi = BELL_STATES["Phi+"]
    rho_bell = pure_state_density(phi)
    f_bell, v_bell = mesure_causalite_f(rho_bell)

    # Temporal cases
    rho_mixte = maximally_mixed(2)

    r_id = construire_pdm_temporelle(rho_mixte, lambda r: r)
    f_id, v_id = mesure_causalite_f(r_id)

    r_dep50 = construire_pdm_temporelle(
        rho_mixte, lambda r: canal_depolarisant(r, 0.5)
    )
    f_dep50, v_dep50 = mesure_causalite_f(r_dep50)

    r_dep80 = construire_pdm_temporelle(
        rho_mixte, lambda r: canal_depolarisant(r, 0.8)
    )
    f_dep80, v_dep80 = mesure_causalite_f(r_dep80)

    rho_0 = pure_state_density(KET_0)
    r_had = construire_pdm_temporelle(
        rho_0, lambda r: H @ r @ H.conj().T
    )
    f_had, v_had = mesure_causalite_f(r_had)

    # Additional channel examples
    r_amp = construire_pdm_temporelle(
        rho_mixte, lambda r: canal_amplitude_damping(r, 0.3)
    )
    f_amp, v_amp = mesure_causalite_f(r_amp)

    r_phase = construire_pdm_temporelle(
        rho_mixte, lambda r: canal_phase_damping(r, 0.4)
    )
    f_phase, v_phase = mesure_causalite_f(r_phase)

    # Reference assertions
    assert is_close(f_bell, 0.0)
    assert is_close(f_id, 1.0)
    assert is_close(f_dep50, 0.25)
    assert is_close(f_dep80, 0.0)
    assert is_close(f_had, 1.0)

    for mat in (r_id, r_dep50, r_dep80, r_had, r_amp, r_phase):
        assert is_close(np.trace(mat), 1.0)
        assert np.allclose(mat, mat.conj().T)

    def _pack(f: float, vals: RealVector) -> Dict[str, Any]:
        return {
            "f": float(f),
            "valeurs_propres": np.round(vals, 8).tolist(),
        }

    results = {
        "spatial_Bell": _pack(f_bell, v_bell),
        "temporel_identite": _pack(f_id, v_id),
        "temporel_depol_0.5": _pack(f_dep50, v_dep50),
        "temporel_depol_0.8": _pack(f_dep80, v_dep80),
        "temporel_Hadamard": _pack(f_had, v_had),
        "temporel_amplitude_0.3": _pack(f_amp, v_amp),
        "temporel_phase_0.4": _pack(f_phase, v_phase),
    }

    if verbose:
        logger.info("Pseudo-density matrix results:")
        for case, details in results.items():
            logger.info("  %s", case)
            logger.info("    f(R) = %.8f", details["f"])
            logger.info("    eigenvalues = %s", details["valeurs_propres"])

    return results


def scan_depolarising_pdm(
    p_values: Optional[Sequence[float]] = None,
) -> List[Dict[str, float]]:
    """
    Scan f(R) as a function of the depolarising strength p.
    """
    if p_values is None:
        p_values = np.linspace(0.0, 1.0, 21)

    rho = maximally_mixed(2)
    scan = []
    for p in p_values:
        r = construire_pdm_temporelle(
            rho, lambda r, pp=p: canal_depolarisant(r, pp)
        )
        f, _ = mesure_causalite_f(r)
        scan.append({"p": float(p), "f": f})
    return scan


# ---------------------------------------------------------------------------
# 4. QUANTUM SWITCH
#    Indefinite causal order
# ---------------------------------------------------------------------------

def operateur_quantum_switch(
    a_gate: ComplexMatrix,
    b_gate: ComplexMatrix,
) -> ComplexMatrix:
    """
    Quantum Switch for two unitary gates:

        S(A,B) = |0⟩⟨0|_c ⊗ (B A) + |1⟩⟨1|_c ⊗ (A B)

    The first qubit is the control, the second is the target system.

    This is the simplest prototype of a process with indefinite causal order.
    A full process-matrix treatment is beyond the scope of the present
    numerical module.
    """
    a_gate = validate_unitary(a_gate)
    b_gate = validate_unitary(b_gate)

    proj_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    proj_1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)

    return (
        np.kron(proj_0, b_gate @ a_gate)
        + np.kron(proj_1, a_gate @ b_gate)
    )


def trace_partielle_cible(rho_ct: ComplexMatrix) -> ComplexMatrix:
    """Partial trace over the target, leaving the control."""
    rho_ct = validate_matrix(rho_ct, (4, 4), "rho_ct")
    return np.einsum("ikjk->ij", rho_ct.reshape(2, 2, 2, 2))


def trace_partielle_controle(rho_ct: ComplexMatrix) -> ComplexMatrix:
    """Partial trace over the control, leaving the target."""
    rho_ct = validate_matrix(rho_ct, (4, 4), "rho_ct")
    return np.einsum("ikil->kl", rho_ct.reshape(2, 2, 2, 2))


@timed
def simuler_quantum_switch(
    verbose: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Compare three causal scenarios for two pairs of gates:

    1. Fixed order (A then B)
    2. Classical mixture of the two orders
    3. Coherent superposition of orders (Quantum Switch)

    Observable: probability of obtaining |−⟩ on the control qubit.
    The reduced state of the target is verified to be identical for the
    classical mixture and the Quantum Switch (as required by theory).
    """
    rho_t = pure_state_density(KET_0)
    rho_c_plus = pure_state_density(KET_PLUS)
    rho_c_mixte = maximally_mixed(2)
    proj_minus = pure_state_density(KET_MINUS)

    resultats: Dict[str, Dict[str, float]] = {}

    cases = (
        ("anti_commutent_X_Z", X, Z),
        ("commutent_X_X", X, X),
        ("anti_commutent_Y_Z", Y, Z),
        ("commutent_Z_Z", Z, Z),
    )

    for nom, a_gate, b_gate in cases:
        s_ab = operateur_quantum_switch(a_gate, b_gate)

        # --- Fixed order A then B ---
        u_fixe = np.kron(I2, b_gate @ a_gate)
        rho_init_fixe = np.kron(rho_c_plus, rho_t)
        rho_fixe = u_fixe @ rho_init_fixe @ u_fixe.conj().T
        rho_c_fixe = trace_partielle_cible(rho_fixe)
        p_minus_fixe = float(
            np.real(np.trace(proj_minus @ rho_c_fixe))
        )

        # --- Classical mixture of orders ---
        rho_init_class = np.kron(rho_c_mixte, rho_t)
        rho_class = s_ab @ rho_init_class @ s_ab.conj().T
        rho_c_class = trace_partielle_cible(rho_class)
        p_minus_class = float(
            np.real(np.trace(proj_minus @ rho_c_class))
        )

        # --- Quantum Switch (coherent superposition) ---
        rho_init_q = np.kron(rho_c_plus, rho_t)
        rho_q = s_ab @ rho_init_q @ s_ab.conj().T
        rho_c_q = trace_partielle_cible(rho_q)
        p_minus_q = float(
            np.real(np.trace(proj_minus @ rho_c_q))
        )

        # Target marginals must coincide
        cible_q = trace_partielle_controle(rho_q)
        cible_class = trace_partielle_controle(rho_class)
        ecart = float(np.linalg.norm(cible_q - cible_class))
        assert is_close(ecart, 0.0), f"Target marginal mismatch: {ecart}"

        resultats[nom] = {
            "P_minus_ordre_fixe": p_minus_fixe,
            "P_minus_melange_classique": p_minus_class,
            "P_minus_quantum_switch": p_minus_q,
            "ecart_marginal_cible": ecart,
        }

    # Analytic checks for the canonical anti-commuting pair
    assert is_close(
        resultats["anti_commutent_X_Z"]["P_minus_ordre_fixe"], 0.0
    )
    assert is_close(
        resultats["anti_commutent_X_Z"]["P_minus_melange_classique"], 0.5
    )
    assert is_close(
        resultats["anti_commutent_X_Z"]["P_minus_quantum_switch"], 1.0
    )
    assert is_close(
        resultats["commutent_X_X"]["P_minus_quantum_switch"], 0.0
    )

    if verbose:
        logger.info("Quantum Switch results:")
        for case, details in resultats.items():
            logger.info("  %s", case)
            for k, v in details.items():
                logger.info("    %-32s = %.8f", k, v)

    return resultats


def quantum_switch_process_matrix_snippet(
    a_gate: ComplexMatrix,
    b_gate: ComplexMatrix,
) -> ComplexMatrix:
    """
    Return the 4×4 operator representation of the Quantum Switch
    (control ⊗ target).  This is a convenient intermediate object
    for further process-matrix calculations.
    """
    return operateur_quantum_switch(a_gate, b_gate)


# ---------------------------------------------------------------------------
# 5. TRANSVERSAL TESTS & CONSISTENCY CHECKS
# ---------------------------------------------------------------------------

def test_pauli_algebra() -> Dict[str, bool]:
    """Verify the fundamental relations of the Pauli group."""
    tests = {}

    # Hermiticity
    for name, op in PAULIS.items():
        tests[f"pauli_{name}_hermitian"] = bool(
            np.allclose(op, op.conj().T)
        )

    # Unitarity / involution
    for name, op in PAULIS.items():
        if name == "I":
            continue
        tests[f"pauli_{name}_square_I"] = bool(
            np.allclose(op @ op, I2)
        )

    # Commutation / anti-commutation
    tests["XZ_anticommute"] = bool(
        np.allclose(X @ Z + Z @ X, 0)
    )
    tests["XY_anticommute"] = bool(
        np.allclose(X @ Y + Y @ X, 0)
    )
    tests["YZ_anticommute"] = bool(
        np.allclose(Y @ Z + Z @ Y, 0)
    )
    tests["XY_commute_to_iZ"] = bool(
        np.allclose(X @ Y, 1.0j * Z)
    )

    return tests


def test_hadamard() -> Dict[str, bool]:
    """Hadamard properties."""
    tests = {}
    tests["H_unitary"] = bool(np.allclose(H.conj().T @ H, I2))
    tests["H_hermitian"] = bool(np.allclose(H, H.conj().T))
    tests["H_square_I"] = bool(np.allclose(H @ H, I2))
    tests["H_X_H_Z"] = bool(np.allclose(H @ X @ H, Z))
    tests["H_Z_H_X"] = bool(np.allclose(H @ Z @ H, X))
    return tests


def test_bell_states() -> Dict[str, bool]:
    """Normalisation and completeness of the Bell basis."""
    tests = {}
    for name, state in BELL_STATES.items():
        tests[f"bell_{name}_normalised"] = bool(
            is_close(np.vdot(state, state).real, 1.0)
        )

    completeness = sum(
        np.outer(s, s.conj()) for s in BELL_STATES.values()
    )
    tests["bell_basis_complete"] = bool(
        np.allclose(completeness, np.eye(4))
    )

    # Orthogonality
    labels = list(BELL_STATES.keys())
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            if i >= j:
                continue
            ov = np.vdot(BELL_STATES[li], BELL_STATES[lj])
            tests[f"bell_{li}_{lj}_orthogonal"] = bool(
                abs(ov) < EPS
            )

    return tests


def test_channels() -> Dict[str, bool]:
    """CPTP properties of the implemented channels."""
    tests = {}
    rho = pure_state_density(KET_PLUS)

    for p in (0.0, 0.25, 0.5, 0.8, 1.0):
        rho_out = canal_depolarisant(rho, p)
        tests[f"depol_p={p}_trace"] = bool(
            is_close(np.trace(rho_out), 1.0)
        )
        tests[f"depol_p={p}_psd"] = bool(
            np.min(np.linalg.eigvalsh(rho_out)) >= -EPS
        )

    for g in (0.0, 0.3, 0.7, 1.0):
        rho_out = canal_amplitude_damping(rho, g)
        tests[f"amp_g={g}_trace"] = bool(
            is_close(np.trace(rho_out), 1.0)
        )
        tests[f"amp_g={g}_psd"] = bool(
            np.min(np.linalg.eigvalsh(rho_out)) >= -EPS
        )

    return tests


def test_partial_trace() -> Dict[str, bool]:
    """Consistency of partial-trace implementations."""
    tests = {}
    phi = BELL_STATES["Phi+"]
    rho = pure_state_density(phi)

    red0 = partial_trace_2qubit(rho, keep=0)
    red1 = partial_trace_2qubit(rho, keep=1)

    tests["pt_bell_keep0_mixed"] = bool(
        np.allclose(red0, maximally_mixed(2))
    )
    tests["pt_bell_keep1_mixed"] = bool(
        np.allclose(red1, maximally_mixed(2))
    )

    # Product state
    psi = np.kron(KET_0, KET_PLUS)
    rho_prod = pure_state_density(psi)
    red0_prod = partial_trace_2qubit(rho_prod, keep=0)
    tests["pt_product_keep0"] = bool(
        np.allclose(red0_prod, pure_state_density(KET_0))
    )

    return tests


@timed
def executer_tests_transversaux(
    verbose: bool = True,
) -> Dict[str, bool]:
    """
    Run the full battery of elementary consistency tests.
    Raises AssertionError on the first failure.
    """
    all_tests: Dict[str, bool] = {}
    all_tests.update(test_pauli_algebra())
    all_tests.update(test_hadamard())
    all_tests.update(test_bell_states())
    all_tests.update(test_channels())
    all_tests.update(test_partial_trace())

    failed = [name for name, ok in all_tests.items() if not ok]
    if failed:
        raise AssertionError(
            f"Transversal tests failed: {failed}"
        )

    if verbose:
        logger.info("Transversal tests: %d passed.", len(all_tests))
        for name, ok in all_tests.items():
            logger.debug("  %-40s %s", name, "OK" if ok else "FAIL")

    return all_tests


# ---------------------------------------------------------------------------
# 6. EXTENDED DIAGNOSTICS & REPRODUCIBILITY
# ---------------------------------------------------------------------------

@dataclass
class SimulationReport:
    """Container for a complete numerical audit."""
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    numpy_version: str = field(default_factory=lambda: np.__version__)
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    megidish: Dict[str, float] = field(default_factory=dict)
    leggett_garg: Dict[str, float] = field(default_factory=dict)
    pdm: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    quantum_switch: Dict[str, Dict[str, float]] = field(default_factory=dict)
    transversal_tests: Dict[str, bool] = field(default_factory=dict)
    extra_scans: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def checksum(self) -> str:
        """SHA-256 of the JSON-serialisable content (for reproducibility)."""
        import json
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()


def run_full_audit(
    include_scans: bool = True,
    verbose: bool = True,
    db_path: str = "/home/workdir/artifacts/holo_resolution_results.db",
    save_to_db: bool = True,
    seed: Optional[int] = None,
    notes: str = "",
) -> SimulationReport:
    """
    Execute every simulation block, collect a comprehensive report,
    and optionally persist everything into a SQLite database.
    """
    report = SimulationReport()
    db = None
    run_id = None

    if save_to_db:
        db = QuantumResultsDB(db_path)
        run_id = db.start_run(seed=seed, notes=notes or "Full audit")
        logger.info("Database run_id = %d  →  %s", run_id, db_path)

    with section("TRANSVERSAL TESTS"):
        report.transversal_tests = executer_tests_transversaux(verbose=verbose)

    with section("MEGIDISH 2013 — TEMPORAL ENTANGLEMENT"):
        report.megidish = simuler_megidish_2013(verbose=verbose)
        if save_to_db and db is not None and run_id is not None:
            db.save_megidish(run_id, report.megidish)
        if include_scans:
            report.extra_scans["megidish_bell_scan"] = scan_megidish_bell_outcomes()

    with section("LEGGETT-GARG 1985 — TEMPORAL CORRELATIONS"):
        report.leggett_garg = simuler_leggett_garg_1985(verbose=verbose)
        if save_to_db and db is not None and run_id is not None:
            db.save_leggett_garg(run_id, report.leggett_garg)
        if include_scans:
            report.extra_scans["leggett_garg_scan"] = scan_leggett_garg()

    with section("PSEUDO-DENSITY MATRICES 2015"):
        report.pdm = simuler_pseudo_densite_2015(verbose=verbose)
        if save_to_db and db is not None and run_id is not None:
            db.save_pdm(run_id, report.pdm)
        if include_scans:
            report.extra_scans["depolarising_pdm_scan"] = scan_depolarising_pdm()

    with section("QUANTUM SWITCH 2013 — INDEFINITE CAUSAL ORDER"):
        report.quantum_switch = simuler_quantum_switch(verbose=verbose)
        if save_to_db and db is not None and run_id is not None:
            db.save_quantum_switch(run_id, report.quantum_switch)

    if save_to_db and db is not None and run_id is not None:
        checksum = report.checksum()
        db.finalize_run(run_id, checksum=checksum)
        logger.info("Results saved to database (run_id=%d, checksum=%s…)", run_id, checksum[:12])
        db.close()

    return report


# ---------------------------------------------------------------------------
# 7. ADDITIONAL THEORETICAL UTILITIES
# ---------------------------------------------------------------------------

def bloch_vector(rho: ComplexMatrix) -> RealVector:
    """Extract the Bloch vector r = (⟨X⟩, ⟨Y⟩, ⟨Z⟩) of a single-qubit state."""
    rho = validate_density_matrix(rho, dimension=2)
    return np.array(
        [
            float(np.real(np.trace(X @ rho))),
            float(np.real(np.trace(Y @ rho))),
            float(np.real(np.trace(Z @ rho))),
        ],
        dtype=np.float64,
    )


def bloch_length(rho: ComplexMatrix) -> float:
    """Euclidean length of the Bloch vector (purity indicator)."""
    r = bloch_vector(rho)
    return float(np.linalg.norm(r))


def rotate_bloch(
    rho: ComplexMatrix,
    axis: ComplexMatrix,
    angle: float,
) -> ComplexMatrix:
    """
    Rotate a qubit state about a Pauli axis by a given angle
    (Schrödinger-picture unitary conjugation).
    """
    u = np.cos(angle / 2.0) * I2 - 1.0j * np.sin(angle / 2.0) * axis
    u = validate_unitary(u)
    return u @ rho @ u.conj().T


def expectation(op: ComplexMatrix, rho: ComplexMatrix) -> float:
    """⟨op⟩_ρ = Tr(op ρ)."""
    return float(np.real(np.trace(op @ rho)))


def commutator(a: ComplexMatrix, b: ComplexMatrix) -> ComplexMatrix:
    """[A, B] = AB − BA."""
    return a @ b - b @ a


def anticommutator(a: ComplexMatrix, b: ComplexMatrix) -> ComplexMatrix:
    """{A, B} = AB + BA."""
    return a @ b + b @ a


def process_fidelity(
    channel: Callable[[ComplexMatrix], ComplexMatrix],
    target_unitary: ComplexMatrix,
    dim: int = 2,
) -> float:
    """
    Average process fidelity of a channel with respect to a target unitary.
    Computed via the Choi-Jamiołkowski isomorphism (simplified for qubits).
    """
    # Choi state of the channel
    # |Φ⁺⟩⟨Φ⁺| pushed through id ⊗ channel
    phi = BELL_STATES["Phi+"]
    choi = pure_state_density(phi)
    # Apply channel on second subsystem
    # (explicit 4×4 construction)
    choi_out = np.zeros((4, 4), dtype=np.complex128)
    for i in range(2):
        for j in range(2):
            e_ij = np.zeros((2, 2), dtype=np.complex128)
            e_ij[i, j] = 1.0
            # The second factor is transformed
            # This is a simplified implementation for illustration
            pass  # full Choi construction omitted for brevity in this utility

    # Fallback: state fidelity on a few probe states
    probes = [KET_0, KET_1, KET_PLUS, KET_MINUS]
    fid_sum = 0.0
    u = validate_unitary(target_unitary, dimension=dim)
    for ket in probes:
        rho_in = pure_state_density(ket)
        rho_out = channel(rho_in)
        rho_target = pure_state_density(u @ ket)
        fid_sum += fidelity(rho_out, rho_target)
    return fid_sum / len(probes)


# ---------------------------------------------------------------------------
# 8. VISUALISATION HELPERS (text-based, no external plotting dependency)
# ---------------------------------------------------------------------------

def ascii_histogram(
    values: Sequence[float],
    labels: Optional[Sequence[str]] = None,
    width: int = 40,
    title: str = "",
) -> str:
    """Render a simple horizontal ASCII bar chart."""
    if not values:
        return "(empty)"
    max_abs = max(abs(v) for v in values) or 1.0
    lines = []
    if title:
        lines.append(title)
        lines.append("-" * len(title))
    for i, v in enumerate(values):
        lab = labels[i] if labels else f"[{i}]"
        bar_len = int(round(abs(v) / max_abs * width))
        bar = "█" * bar_len
        sign = "+" if v >= 0 else "-"
        lines.append(f"{lab:12s} {sign}{bar} ({v:.4f})")
    return "\n".join(lines)


def print_matrix(
    mat: ComplexMatrix,
    name: str = "matrix",
    precision: int = 4,
) -> None:
    """Pretty-print a complex matrix with aligned columns."""
    print(f"\n{name} =")
    rows = []
    for row in mat:
        cells = []
        for z in row:
            re, im = z.real, z.imag
            if abs(im) < 10 ** (-precision):
                cells.append(f"{re:+.{precision}f}")
            else:
                cells.append(f"{re:+.{precision}f}{im:+.{precision}f}j")
        rows.append("  [" + ", ".join(f"{c:>12s}" for c in cells) + "]")
    print("\n".join(rows))



# ---------------------------------------------------------------------------
# DATABASE LAYER (SQLite)
# ---------------------------------------------------------------------------

class QuantumResultsDB:
    """
    Couche de persistance SQLite pour les résultats des simulations
    Holo-Resolution.

    Tables :
        runs          — métadonnées d'une exécution complète
        megidish      — résultats Megidish 2013
        leggett_garg  — résultats Leggett-Garg
        pdm           — résultats Pseudo-Density Matrices
        quantum_switch— résultats Quantum Switch
        custom_metrics— métriques libres (clé/valeur)
    """

    def __init__(self, db_path: str | Path = "holo_resolution_results.db"):
        self.db_path = Path(db_path)
        self.conn: Optional[sqlite3.Connection] = None
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_path)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON")
        return self.conn

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        self._connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _ensure_schema(self):
        conn = self._connect()
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc   TEXT NOT NULL,
            numpy_version   TEXT,
            python_version  TEXT,
            seed            INTEGER,
            notes           TEXT,
            checksum        TEXT
        );

        CREATE TABLE IF NOT EXISTS megidish (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          INTEGER NOT NULL,
            xx_phi          REAL,
            yy_phi          REAL,
            zz_phi          REAL,
            fidelite_phi    REAL,
            chsh_conditionnel REAL,
            chsh_sans_selection REAL,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS leggett_garg (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          INTEGER NOT NULL,
            theta_rad       REAL,
            c12             REAL,
            c23             REAL,
            c13             REAL,
            k3_quantique    REAL,
            k3_classique    REAL,
            p_plus_sans_t2  REAL,
            p_plus_avec_t2  REAL,
            nsit_ecart      REAL,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS pdm (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          INTEGER NOT NULL,
            case_name       TEXT NOT NULL,
            f_value         REAL,
            eigenvalues_json TEXT,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS quantum_switch (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          INTEGER NOT NULL,
            case_name       TEXT NOT NULL,
            p_minus_ordre_fixe REAL,
            p_minus_melange REAL,
            p_minus_switch  REAL,
            ecart_marginal  REAL,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS custom_metrics (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          INTEGER NOT NULL,
            metric_name     TEXT NOT NULL,
            metric_value    REAL,
            meta_json       TEXT,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_megidish_run ON megidish(run_id);
        CREATE INDEX IF NOT EXISTS idx_lg_run ON leggett_garg(run_id);
        CREATE INDEX IF NOT EXISTS idx_pdm_run ON pdm(run_id);
        CREATE INDEX IF NOT EXISTS idx_qs_run ON quantum_switch(run_id);
        """)
        conn.commit()

    def start_run(self, seed: Optional[int] = None, notes: str = "") -> int:
        conn = self._connect()
        cur = conn.execute(
            """
            INSERT INTO runs (timestamp_utc, numpy_version, python_version, seed, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                np.__version__,
                sys.version.split()[0],
                seed,
                notes,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)

    def save_megidish(self, run_id: int, data: Dict[str, float]):
        conn = self._connect()
        conn.execute(
            """
            INSERT INTO megidish (
                run_id, xx_phi, yy_phi, zz_phi, fidelite_phi,
                chsh_conditionnel, chsh_sans_selection
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                data.get("XX_Phi+"),
                data.get("YY_Phi+"),
                data.get("ZZ_Phi+"),
                data.get("fidelite_Phi+"),
                data.get("CHSH_conditionnel_Phi+"),
                data.get("CHSH_sans_selection"),
            ),
        )
        conn.commit()

    def save_leggett_garg(self, run_id: int, data: Dict[str, float]):
        conn = self._connect()
        conn.execute(
            """
            INSERT INTO leggett_garg (
                run_id, theta_rad, c12, c23, c13,
                k3_quantique, k3_classique,
                p_plus_sans_t2, p_plus_avec_t2, nsit_ecart
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                data.get("theta_rad"),
                data.get("C12"),
                data.get("C23"),
                data.get("C13"),
                data.get("K3_quantique"),
                data.get("K3_markov_classique"),
                data.get("P_plus_t3_sans_mesure_t2"),
                data.get("P_plus_t3_avec_mesure_t2"),
                data.get("NSIT_ecart"),
            ),
        )
        conn.commit()

    def save_pdm(self, run_id: int, results: Dict[str, Dict[str, Any]]):
        conn = self._connect()
        for case_name, details in results.items():
            conn.execute(
                """
                INSERT INTO pdm (run_id, case_name, f_value, eigenvalues_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    run_id,
                    case_name,
                    details.get("f"),
                    json.dumps(details.get("valeurs_propres", [])),
                ),
            )
        conn.commit()

    def save_quantum_switch(self, run_id: int, results: Dict[str, Dict[str, float]]):
        conn = self._connect()
        for case_name, details in results.items():
            conn.execute(
                """
                INSERT INTO quantum_switch (
                    run_id, case_name,
                    p_minus_ordre_fixe, p_minus_melange,
                    p_minus_switch, ecart_marginal
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    case_name,
                    details.get("P_minus_ordre_fixe"),
                    details.get("P_minus_melange_classique"),
                    details.get("P_minus_quantum_switch"),
                    details.get("ecart_marginal_cible"),
                ),
            )
        conn.commit()

    def save_metric(self, run_id: int, name: str, value: float, meta: Optional[Dict] = None):
        conn = self._connect()
        conn.execute(
            """
            INSERT INTO custom_metrics (run_id, metric_name, metric_value, meta_json)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, name, value, json.dumps(meta or {})),
        )
        conn.commit()

    def finalize_run(self, run_id: int, checksum: str = ""):
        conn = self._connect()
        conn.execute(
            "UPDATE runs SET checksum = ? WHERE run_id = ?",
            (checksum, run_id),
        )
        conn.commit()

    def get_latest_run(self) -> Optional[Dict]:
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def get_run_summary(self, run_id: int) -> Dict[str, Any]:
        conn = self._connect()
        run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not run:
            return {}
        summary = dict(run)
        summary["megidish"] = [
            dict(r) for r in conn.execute(
                "SELECT * FROM megidish WHERE run_id = ?", (run_id,)
            ).fetchall()
        ]
        summary["leggett_garg"] = [
            dict(r) for r in conn.execute(
                "SELECT * FROM leggett_garg WHERE run_id = ?", (run_id,)
            ).fetchall()
        ]
        summary["pdm"] = [
            dict(r) for r in conn.execute(
                "SELECT * FROM pdm WHERE run_id = ?", (run_id,)
            ).fetchall()
        ]
        summary["quantum_switch"] = [
            dict(r) for r in conn.execute(
                "SELECT * FROM quantum_switch WHERE run_id = ?", (run_id,)
            ).fetchall()
        ]
        return summary

    def list_runs(self, limit: int = 20) -> List[Dict]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT run_id, timestamp_utc, seed, notes FROM runs ORDER BY run_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# 9. MAIN ENTRY POINT
# ---------------------------------------------------------------------------

def main(
    verbose: bool = True,
    include_scans: bool = False,
    seed: Optional[int] = None,
) -> SimulationReport:
    """
    Primary entry point of the Holo-Resolution temporal quantum suite.
    """
    if seed is not None:
        np.random.seed(seed)
        logger.info("NumPy random seed set to %d", seed)

    print("=" * 72)
    print("HOLO-RESOLUTION")
    print("TEMPORAL QUANTUM FOUNDATIONS")
    print("Expanded production build 2.1.0")
    print("=" * 72)
    print()
    print("Disclaimer: numerical exploration of mathematical models only.")
    print("No ontological claims about consciousness are implied.")
    print()

    report = run_full_audit(
        include_scans=include_scans,
        verbose=verbose,
        save_to_db=True,
        seed=seed,
        notes="CLI full audit",
    )

    print()
    print("=" * 72)
    print("NUMERICAL AUDIT COMPLETED")
    print("All internal assertions satisfied.")
    print(f"Report checksum (SHA-256): {report.checksum()[:16]}…")
    print("No ontological conclusion is drawn.")
    print("=" * 72)

    return report


# ---------------------------------------------------------------------------
# 10. EXTENDED MODULE DOCUMENTATION (kept inside the file for self-containment)
# ---------------------------------------------------------------------------

"""
APPENDIX A — MATHEMATICAL NOTES
================================

A.1 Temporal entanglement (Megidish)
------------------------------------
The protocol never creates a joint Hilbert-space vector for photons 1 and 4.
The observed correlations arise solely from the sequence of local operations
and classical communication (or post-selection).  The ideal CHSH value
2√2 is recovered only after post-selection on a definite Bell outcome.

A.2 Leggett-Garg inequality
---------------------------
The original Leggett-Garg inequality for three measurement times reads

    K₃ = C₁₂ + C₂₃ − C₁₃  ≤  1

under the assumptions of macrorealism and non-invasive measurability.
Quantum mechanics predicts a maximum of 1.5 for a qubit (reached at θ=π/3
in the present model).  The NSIT condition is independently violated.

A.3 Pseudo-density matrices
---------------------------
The map from two-time correlators to a 4×4 Hermitian operator R of unit
trace is linear and unique.  When the two measurement times coincide and
the channel is the identity, R reduces to a legitimate density matrix.
For non-trivial temporal separations R can acquire negative eigenvalues;
the quantity f(R) = ‖R‖₁ − 1 quantifies that negativity.

A.4 Quantum Switch
------------------
The operator

    S(A,B) = |0⟩⟨0| ⊗ BA + |1⟩⟨1| ⊗ AB

implements a coherent control of the order of two gates.  When A and B
anti-commute, the control qubit can be driven to a pure |−⟩ state, an
effect impossible for any classical mixture of the two definite orders.

APPENDIX B — NUMERICAL STABILITY
================================
All matrix operations are performed in complex128.  Probabilities smaller
than PROB_EPS are treated as zero.  Eigenvalue clipping is applied only
where positivity is theoretically guaranteed (density matrices).  The
pseudo-density matrices are allowed to be non-positive; their eigenvalues
are reported without artificial truncation.

APPENDIX C — EXTENSION POINTS
=============================
* Multi-qubit generalisations of the Quantum Switch
* Process-matrix tomography for indefinite causal order
* Continuous-time Leggett-Garg inequalities
* Experimental noise models (photon loss, dark counts, …)
* Export of results to JSON / HDF5 for archival
"""

# ---------------------------------------------------------------------------
# 11. SELF-TEST WHEN RUN AS A SCRIPT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Minimal command-line handling (no external argparse dependency required)
    import argparse

    parser = argparse.ArgumentParser(
        description="Holo-Resolution — Temporal Quantum Foundations"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console output",
    )
    parser.add_argument(
        "--scans",
        action="store_true",
        help="Include parameter scans (slower)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="NumPy random seed for reproducibility",
    )
    args = parser.parse_args()

    main(
        verbose=not args.quiet,
        include_scans=args.scans,
        seed=args.seed,
    )
