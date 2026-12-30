#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
HOLO-RESOLUTION
TEMPORAL QUANTUM FOUNDATIONS
================================================================================

Author          : Xioranne Lessard — Axiomes Base Labs
Status          : Exploratory research, unpublished numerical formalisation
Version         : 2.3.0 (hardened & analytically cross-checked build)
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
constitute experimental evidence for any metaphysical claim. All conclusions
remain strictly formal.

Execution
---------
    python temporal_quantum_foundations.py
    python temporal_quantum_foundations.py --scans --ascii-charts
    python temporal_quantum_foundations.py --seed 42 --export-json results.json
    python temporal_quantum_foundations.py --no-db --quiet
    python temporal_quantum_foundations.py --list-runs

References
----------
[1] Megidish et al., Phys. Rev. Lett. 110, 210403 (2013)
[2] Leggett & Garg, Phys. Rev. Lett. 54, 857 (1985)
[3] Fitzsimons, Jones & Vedral, Sci. Rep. 5, 18281 (2015)
[4] Chiribella et al., Phys. Rev. A 88, 022318 (2013)
[5] Oreshkov, Costa & Brukner, Nat. Commun. 3, 1092 (2012)
[6] Araújo et al., New J. Phys. 17, 102001 (2015)
[7] Horodecki, Horodecki & Horodecki, Phys. Rev. A 60, 1888 (1999)
[8] Nielsen & Chuang, Quantum Computation and Quantum Information (2010)

License
-------
Research / educational use. Attribution required for any derivative work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Logging configuration (configured explicitly in main(), safe on import)
# ---------------------------------------------------------------------------

logger = logging.getLogger("HoloResolution.TemporalQuantum")
logger.addHandler(logging.NullHandler())


def configure_logging(verbose: bool = True) -> None:
    """Configure console logging without hijacking pre-existing root handlers."""
    root = logging.getLogger()
    level = logging.INFO if verbose else logging.WARNING
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    # Always set our own level, so a second call can change verbosity.
    logger.setLevel(level)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

ComplexMatrix = NDArray[np.complex128]
ComplexVector = NDArray[np.complex128]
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
DEFAULT_DB_PATH: str = "holo_resolution_results.db"

# ---------------------------------------------------------------------------
# 0. FUNDAMENTAL OPERATORS AND STATES
# ---------------------------------------------------------------------------

I2: ComplexMatrix = np.eye(2, dtype=np.complex128)
X: ComplexMatrix = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y: ComplexMatrix = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z: ComplexMatrix = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

H: ComplexMatrix = np.array(
    [[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128
) / np.sqrt(2.0)

S_GATE: ComplexMatrix = np.array(
    [[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128
)

T_GATE: ComplexMatrix = np.array(
    [[1.0, 0.0], [0.0, np.exp(1.0j * np.pi / 4.0)]], dtype=np.complex128
)

PAULIS: Dict[PauliLabel, ComplexMatrix] = {"I": I2, "X": X, "Y": Y, "Z": Z}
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

# Signs (s_XX, s_YY, s_ZZ) in F_Bell = (1 + s_XX<XX> + s_YY<YY> + s_ZZ<ZZ>) / 4
BELL_CORRELATOR_SIGNS: Dict[BellLabel, Tuple[float, float, float]] = {
    "Phi+": (+1.0, -1.0, +1.0),
    "Phi-": (-1.0, +1.0, +1.0),
    "Psi+": (+1.0, +1.0, -1.0),
    "Psi-": (-1.0, -1.0, -1.0),
}

# ---------------------------------------------------------------------------
# Utilities: timing, sections, explicit invariants, atomic JSON write
# ---------------------------------------------------------------------------


def timed(func: Callable[..., Any]) -> Callable[..., Any]:
    """Wall-clock timing decorator for diagnostics."""

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        dt = time.perf_counter() - t0
        logger.debug("%s completed in %.4f s", func.__name__, dt)
        return result

    return wrapper


@contextmanager
def section(title: str):
    """Context manager printing a visual section banner."""
    logger.info("=" * 72)
    logger.info("SECTION : %s", title)
    logger.info("=" * 72)
    yield
    logger.info("-" * 72)


def check_invariant(condition: bool, message: str) -> None:
    """
    Verify a mathematical invariant unconditionally.
    Unlike bare `assert`, this check is never stripped by `python -O`.
    """
    if not condition:
        raise AssertionError(message)


def atomic_write_json(payload: Dict[str, Any], path: str | Path) -> Path:
    """Write a JSON document atomically via temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target.parent,
            delete=False,
            encoding="utf-8",
            suffix=".tmp",
        ) as fh:
            tmp_name = fh.name
            json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, target)
        return target
    except Exception:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# 0.1 Validation helpers
# ---------------------------------------------------------------------------


def validate_matrix(
    matrix: Any,
    shape: Optional[Tuple[int, ...]] = None,
    name: str = "matrix",
    dtype: Any = np.complex128,
) -> ComplexMatrix:
    """Convert input to a NumPy array and validate shape and finiteness."""
    arr = np.asarray(matrix, dtype=dtype)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains non-finite values.")
    return arr


def validate_hermitian(
    operator: Any,
    dimension: Optional[int] = 2,
    atol: float = ATOL_DEFAULT,
    name: str = "hermitian",
) -> ComplexMatrix:
    """Validate that an operator is square and Hermitian."""
    if dimension is not None:
        op = validate_matrix(operator, (dimension, dimension), name)
    else:
        op = validate_matrix(operator, name=name)
        if op.ndim != 2 or op.shape[0] != op.shape[1]:
            raise ValueError(f"{name}: expected square matrix, got {op.shape}.")
    if not np.allclose(op, op.conj().T, atol=atol):
        raise ValueError(f"{name}: must be Hermitian.")
    return op


def validate_density_matrix(
    rho: Any,
    dimension: int = 2,
    atol: float = ATOL_DEFAULT,
    name: str = "density_matrix",
) -> ComplexMatrix:
    """Validate Hermitian, trace-1, positive semi-definite density matrix."""
    rho = validate_hermitian(rho, dimension=dimension, atol=atol, name=name)
    tr = np.trace(rho)
    if not np.isclose(tr, 1.0, atol=atol):
        raise ValueError(f"{name}: trace must be 1 (got {tr}).")
    rho_sym = 0.5 * (rho + rho.conj().T)
    min_eig = float(np.min(np.linalg.eigvalsh(rho_sym)))
    if min_eig < -atol:
        raise ValueError(
            f"{name}: not positive semi-definite (min eigenvalue = {min_eig})."
        )
    return rho


def validate_unitary(
    operator: Any,
    dimension: int = 2,
    atol: float = ATOL_DEFAULT,
    name: str = "unitary",
) -> ComplexMatrix:
    """Validate that an operator is unitary: U†U = I."""
    op = validate_matrix(operator, (dimension, dimension), name)
    identity = np.eye(dimension, dtype=np.complex128)
    if not np.allclose(op.conj().T @ op, identity, atol=atol):
        raise ValueError(f"{name}: is not unitary (U†U ≠ I).")
    return op


def eigenbasis_2x2(
    op: ComplexMatrix,
) -> List[Tuple[float, ComplexVector]]:
    """
    Return eigenpairs (eigenvalue, eigenvector) of a 2×2 Hermitian
    observable, ordered by increasing eigenvalue.
    """
    op = validate_hermitian(op, dimension=2, name="observable")
    vals, vecs = np.linalg.eigh(0.5 * (op + op.conj().T))
    return [(float(np.real(vals[i])), vecs[:, i].copy()) for i in range(len(vals))]


# Backward-compatible alias from v2.1.0
eigenbasis_pauli = eigenbasis_2x2


def is_close(
    a: complex | float | np.number,
    b: complex | float | np.number,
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
    """Construct |ψ⟩⟨ψ| from a ket (normalising if slightly off unit norm)."""
    vec = validate_matrix(ket, name="ket")
    if vec.ndim != 1:
        raise ValueError(f"ket must be 1-D, got shape {vec.shape}.")
    norm = float(np.linalg.norm(vec))
    if norm < PROB_EPS:
        raise ValueError("ket norm is zero.")
    if abs(norm - 1.0) > 1e-10:
        vec = vec / norm
    return np.outer(vec, vec.conj())


def maximally_mixed(dim: int = 2) -> ComplexMatrix:
    """Return the maximally mixed state I/dim."""
    if dim < 1:
        raise ValueError("dim must be >= 1.")
    return np.eye(dim, dtype=np.complex128) / float(dim)


def _matrix_sqrt(mat: ComplexMatrix) -> ComplexMatrix:
    """Hermitian positive semi-definite square root via spectral decomposition."""
    mat_sym = 0.5 * (mat + mat.conj().T)
    vals, vecs = np.linalg.eigh(mat_sym)
    vals = np.maximum(vals, 0.0)
    return (vecs * np.sqrt(vals)) @ vecs.conj().T


def fidelity(rho: ComplexMatrix, sigma: ComplexMatrix) -> float:
    """
    Uhlmann fidelity between two density matrices:
        F(ρ, σ) = (Tr √(√ρ σ √ρ))²
    """
    rho = validate_matrix(rho, name="rho")
    sigma = validate_matrix(sigma, name="sigma")
    if rho.shape != sigma.shape or rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError("rho and sigma must be square matrices of identical shape.")
    dim = rho.shape[0]
    rho = validate_density_matrix(rho, dimension=dim, name="rho")
    sigma = validate_density_matrix(sigma, dimension=dim, name="sigma")

    sqrt_rho = _matrix_sqrt(rho)
    sqrt_inter = _matrix_sqrt(sqrt_rho @ sigma @ sqrt_rho)
    val = float(np.real(np.trace(sqrt_inter)) ** 2)
    return float(np.clip(val, 0.0, 1.0))


def purity(rho: ComplexMatrix) -> float:
    """Tr(ρ²)."""
    rho = validate_matrix(rho, name="rho")
    rho = validate_density_matrix(rho, dimension=rho.shape[0])
    return float(np.real(np.trace(rho @ rho)))


def von_neumann_entropy(rho: ComplexMatrix, base: float = 2.0) -> float:
    """
    S(ρ) = -Tr(ρ log ρ).
    base=2 → bits, base=e → nats.
    """
    if not np.isfinite(base) or base <= 0.0 or is_close(base, 1.0):
        raise ValueError("log base must be positive, finite, and != 1.")
    rho = validate_matrix(rho, name="rho")
    rho = validate_density_matrix(rho, dimension=rho.shape[0])
    vals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    vals = vals[vals > PROB_EPS]
    if vals.size == 0:
        return 0.0
    return float(-np.sum(vals * (np.log(vals) / np.log(base))))


# ---------------------------------------------------------------------------
# 0.3 Partial-trace utilities
# ---------------------------------------------------------------------------


def partial_trace(
    rho: ComplexMatrix,
    dims: Sequence[int],
    keep: Sequence[int],
) -> ComplexMatrix:
    """
    General partial trace over a multipartite operator.

    Parameters
    ----------
    rho :
        Matrix of shape (∏ dims, ∏ dims).
    dims :
        Sequence of local subsystem dimensions.
    keep :
        Unique 0-based indices of subsystems to keep (requested order preserved).
    """
    rho = validate_matrix(rho, name="rho")
    dims_orig = list(dims)
    if not dims_orig or any(d < 1 for d in dims_orig):
        raise ValueError(f"Invalid subsystem dimensions: {dims_orig}.")
    n = len(dims_orig)
    total_dim = int(np.prod(dims_orig))
    if rho.shape != (total_dim, total_dim):
        raise ValueError(f"rho shape {rho.shape} inconsistent with dims {dims_orig}.")

    keep_list = list(keep)
    if len(keep_list) != len(set(keep_list)):
        raise ValueError(f"keep indices must be unique, got {keep_list}.")
    if any(idx < 0 or idx >= n for idx in keep_list):
        raise ValueError(f"keep indices {keep_list} out of range [0, {n - 1}].")

    trace_out = [i for i in range(n) if i not in keep_list]
    remaining = [i for i in range(n) if i not in trace_out]

    rho_tensor = rho.reshape(dims_orig + dims_orig)
    current_n = n
    for idx in sorted(trace_out, reverse=True):
        rho_tensor = np.trace(rho_tensor, axis1=idx, axis2=idx + current_n)
        current_n -= 1

    if keep_list and keep_list != remaining:
        m = len(remaining)
        perm_local = [remaining.index(k) for k in keep_list]
        axes = perm_local + [m + p for p in perm_local]
        rho_tensor = np.transpose(rho_tensor, axes)

    kept_dim = int(np.prod([dims_orig[k] for k in keep_list])) if keep_list else 1
    return rho_tensor.reshape(kept_dim, kept_dim)


def partial_trace_2qubit(rho: ComplexMatrix, keep: int = 0) -> ComplexMatrix:
    """
    Optimised partial trace for a two-qubit matrix.
    Basis ordering: |q0 q1⟩ → indices 00, 01, 10, 11.
    """
    rho = validate_matrix(rho, (4, 4), "rho_2qubit")
    if keep == 0:
        return np.array(
            [
                [rho[0, 0] + rho[1, 1], rho[0, 2] + rho[1, 3]],
                [rho[2, 0] + rho[3, 1], rho[2, 2] + rho[3, 3]],
            ],
            dtype=np.complex128,
        )
    if keep == 1:
        return np.array(
            [
                [rho[0, 0] + rho[2, 2], rho[0, 1] + rho[2, 3]],
                [rho[1, 0] + rho[3, 2], rho[1, 1] + rho[3, 3]],
            ],
            dtype=np.complex128,
        )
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
    Sequential Megidish protocol (ideal case, no joint 1-4 state built):
        t1 : creation of pair 1-2 in |Φ⁺⟩
        t2 : projective measurement of photon 1 onto |v1⟩
        t3 : creation of pair 3-4 in |Φ⁺⟩
        t4 : Bell projection on photons 2 and 3 onto |bell_23⟩
        t5 : conditional normalised state of photon 4
    """
    v1 = validate_matrix(v1, (2,), "v1")
    bell_23 = validate_matrix(bell_23, (4,), "bell_23")

    phi_plus_12 = BELL_STATES["Phi+"].reshape(2, 2)
    psi_2_unnorm = np.conj(v1) @ phi_plus_12
    p_m1 = float(np.real(np.vdot(psi_2_unnorm, psi_2_unnorm)))
    if p_m1 < PROB_EPS:
        return 0.0, None

    psi_2 = psi_2_unnorm / np.sqrt(p_m1)
    psi_234 = np.kron(psi_2, BELL_STATES["Phi+"]).reshape(4, 2)

    psi_4_unnorm = np.conj(bell_23) @ psi_234
    p_bell_given_m1 = float(np.real(np.vdot(psi_4_unnorm, psi_4_unnorm)))
    if p_bell_given_m1 < PROB_EPS:
        return 0.0, None

    return p_m1 * p_bell_given_m1, psi_4_unnorm / np.sqrt(p_bell_given_m1)


def bell_outcome_probability(
    bell_label: BellLabel,
    op1: ComplexMatrix = Z,
) -> float:
    """Marginal probability of observing a specific Bell outcome on photons 2-3."""
    if bell_label not in BELL_STATES:
        raise ValueError(f"Unknown Bell label: {bell_label}")
    total_p = 0.0
    for _, v1 in eigenbasis_2x2(op1):
        p_joint, _ = _etat_photon_4_apres_echange(v1, BELL_STATES[bell_label])
        total_p += p_joint
    return float(total_p)


def correlateur_temporel(
    op1: ComplexMatrix,
    op4: ComplexMatrix,
    bell_label: Optional[BellLabel] = "Phi+",
) -> float:
    """
    Conditional temporal correlator ⟨op1 ⊗ op4⟩ in the Megidish protocol.
    If bell_label is None, averages over all four Bell outcomes (no post-selection).
    """
    op4 = validate_hermitian(op4, dimension=2, name="op4")
    if bell_label is not None and bell_label not in BELL_STATES:
        raise ValueError(f"Unknown Bell label: {bell_label}")

    targets = [bell_label] if bell_label is not None else list(BELL_LABELS)
    numerator = 0.0
    denominator = 0.0

    for m1, v1 in eigenbasis_2x2(op1):
        for label in targets:
            p_joint, psi_4 = _etat_photon_4_apres_echange(v1, BELL_STATES[label])
            if psi_4 is None:
                continue
            exp_4 = float(np.real(np.vdot(psi_4, op4 @ psi_4)))
            numerator += p_joint * m1 * exp_4
            denominator += p_joint

    return safe_divide(numerator, denominator)


def bell_fidelity_from_correlators(
    bell_label: BellLabel,
    xx: float,
    yy: float,
    zz: float,
) -> float:
    """Fidelity with a specified Bell state expressed via Pauli correlators."""
    if bell_label not in BELL_CORRELATOR_SIGNS:
        raise ValueError(f"Unknown Bell label: {bell_label}")
    sx, sy, sz = BELL_CORRELATOR_SIGNS[bell_label]
    return float((1.0 + sx * xx + sy * yy + sz * zz) / 4.0)


def fidelity_phi_plus_from_correlators(xx: float, yy: float, zz: float) -> float:
    """Fidelity with |Φ⁺⟩: F = (1 + ⟨XX⟩ − ⟨YY⟩ + ⟨ZZ⟩) / 4."""
    return bell_fidelity_from_correlators("Phi+", xx, yy, zz)


def chsh_value(
    correlator_fn: Callable[[ComplexMatrix, ComplexMatrix, Optional[str]], float],
    selection: Optional[str],
) -> float:
    """Canonical CHSH expression for settings A0=Z, A1=X, B0=(Z+X)/√2, B1=(Z−X)/√2."""
    a0, a1 = Z, X
    b0 = (Z + X) / np.sqrt(2.0)
    b1 = (Z - X) / np.sqrt(2.0)
    return float(
        abs(
            correlator_fn(a0, b0, selection)
            + correlator_fn(a0, b1, selection)
            + correlator_fn(a1, b0, selection)
            - correlator_fn(a1, b1, selection)
        )
    )


def chsh_max_value(
    correlator_fn: Callable[[ComplexMatrix, ComplexMatrix, Optional[str]], float],
    selection: Optional[str],
) -> float:
    """Maximum |S| over all four CHSH sign permutations for fixed measurement axes."""
    a0, a1 = Z, X
    b0 = (Z + X) / np.sqrt(2.0)
    b1 = (Z - X) / np.sqrt(2.0)
    e00 = correlator_fn(a0, b0, selection)
    e01 = correlator_fn(a0, b1, selection)
    e10 = correlator_fn(a1, b0, selection)
    e11 = correlator_fn(a1, b1, selection)
    return float(
        max(
            abs(e00 + e01 + e10 - e11),
            abs(e00 + e01 - e10 + e11),
            abs(e00 - e01 + e10 + e11),
            abs(-e00 + e01 + e10 + e11),
        )
    )


@timed
def simuler_megidish_2013(verbose: bool = True) -> Dict[str, float]:
    """Full simulation of the ideal Megidish temporal-entanglement protocol."""
    xx = correlateur_temporel(X, X, "Phi+")
    yy = correlateur_temporel(Y, Y, "Phi+")
    zz = correlateur_temporel(Z, Z, "Phi+")

    fidelite = fidelity_phi_plus_from_correlators(xx, yy, zz)
    s_post = chsh_value(correlateur_temporel, "Phi+")
    s_no_post = chsh_value(correlateur_temporel, None)
    p_sum = sum(bell_outcome_probability(label) for label in BELL_LABELS)

    check_invariant(is_close(p_sum, 1.0), f"Bell probabilities sum = {p_sum} ≠ 1")
    check_invariant(is_close(fidelite, 1.0), f"Fidelity = {fidelite} ≠ 1")
    check_invariant(
        is_close(s_post, 2.0 * np.sqrt(2.0)), f"CHSH post = {s_post} ≠ 2√2"
    )
    check_invariant(is_close(s_no_post, 0.0), f"CHSH no-post = {s_no_post} ≠ 0")

    results: Dict[str, float] = {
        "XX_Phi+": float(xx),
        "YY_Phi+": float(yy),
        "ZZ_Phi+": float(zz),
        "fidelite_Phi+": float(fidelite),
        "prob_Phi+": float(bell_outcome_probability("Phi+")),
        "CHSH_conditionnel_Phi+": float(s_post),
        "CHSH_sans_selection": float(s_no_post),
    }

    if verbose:
        logger.info("Megidish 2013 results:")
        for k, v in results.items():
            logger.info("  %-28s = % .8f", k, v)

    return results


def scan_megidish_bell_outcomes() -> Dict[str, Dict[str, float]]:
    """
    Correlators, target-Bell fidelity, |Φ⁺⟩ fidelity, outcome probability,
    fixed-sign CHSH, and max-sign CHSH for each Bell post-selection.
    """
    scan: Dict[str, Dict[str, float]] = {}
    for label in BELL_LABELS:
        xx = correlateur_temporel(X, X, label)
        yy = correlateur_temporel(Y, Y, label)
        zz = correlateur_temporel(Z, Z, label)
        fid_target = bell_fidelity_from_correlators(label, xx, yy, zz)
        fid_phi_plus = bell_fidelity_from_correlators("Phi+", xx, yy, zz)
        prob = bell_outcome_probability(label)
        s_fixed = chsh_value(correlateur_temporel, label)
        s_max = chsh_max_value(correlateur_temporel, label)

        check_invariant(
            is_close(fid_target, 1.0), f"Target fidelity for {label} = {fid_target}"
        )
        check_invariant(
            is_close(s_max, 2.0 * np.sqrt(2.0)), f"CHSH max for {label} = {s_max}"
        )

        scan[label] = {
            "XX": float(xx),
            "YY": float(yy),
            "ZZ": float(zz),
            "probabilite": float(prob),
            "fidelity": float(fid_target),
            "fidelity_Phi+": float(fid_phi_plus),
            "CHSH": float(s_fixed),
            "CHSH_max": float(s_max),
        }
    return scan


# ---------------------------------------------------------------------------
# 2. LEGGETT-GARG (1985)
#    Temporal correlations and macrorealism
# ---------------------------------------------------------------------------


def u_precession_x(theta: float) -> ComplexMatrix:
    """U(θ) = exp(−i θ X / 2) = cos(θ/2) I − i sin(θ/2) X."""
    if not np.isfinite(theta):
        raise ValueError("theta must be finite.")
    return np.cos(theta / 2.0) * I2 - 1.0j * np.sin(theta / 2.0) * X


def correlateur_lgi(
    rho0: ComplexMatrix,
    t_i: float,
    t_j: float,
    omega: float = 1.0,
) -> float:
    """
    Two-time correlator C_{ij} = ⟨Q(t_i) Q(t_j)⟩ for projective Z measurements
    with Lüders state update on a qubit precessing about the X-axis.
    """
    rho0 = validate_density_matrix(rho0)
    if not (np.isfinite(t_i) and np.isfinite(t_j) and np.isfinite(omega)):
        raise ValueError("t_i, t_j, and omega must be finite.")
    if t_j < t_i:
        raise ValueError("Require t_j >= t_i.")
    if omega <= 0.0:
        raise ValueError("omega must be strictly positive.")

    projectors = (
        (+1.0, np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)),
        (-1.0, np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)),
    )

    u_i = u_precession_x(omega * t_i)
    u_ij = u_precession_x(omega * (t_j - t_i))
    rho_i = u_i @ rho0 @ u_i.conj().T

    corr = 0.0
    for q_i, pi_i in projectors:
        p_i = float(np.real(np.trace(pi_i @ rho_i)))
        if p_i < PROB_EPS:
            continue
        rho_post = (pi_i @ rho_i @ pi_i) / p_i
        rho_j = u_ij @ rho_post @ u_ij.conj().T
        for q_j, pi_j in projectors:
            p_j = float(np.real(np.trace(pi_j @ rho_j)))
            corr += q_i * q_j * p_i * p_j

    return float(corr)


def leggett_garg_k3(
    rho0: ComplexMatrix,
    theta: float,
    omega: float = 1.0,
) -> Tuple[float, float, float, float]:
    """Compute (C12, C23, C13, K3) at times (0, τ, 2τ) with τ = θ/ω."""
    if not np.isfinite(omega) or omega <= 0.0:
        raise ValueError("omega must be finite and strictly positive.")
    if not np.isfinite(theta) or theta < 0.0:
        raise ValueError("theta must be finite and non-negative.")
    tau = theta / omega
    c12 = correlateur_lgi(rho0, 0.0, tau, omega)
    c23 = correlateur_lgi(rho0, tau, 2.0 * tau, omega)
    c13 = correlateur_lgi(rho0, 0.0, 2.0 * tau, omega)
    return c12, c23, c13, float(c12 + c23 - c13)


def classical_markov_k3(theta: float) -> float:
    """Classical symmetric two-state Markov chain matched to p_flip = sin²(θ/2)."""
    p_flip = float(np.sin(theta / 2.0) ** 2)
    c = 1.0 - 2.0 * p_flip
    return float(2.0 * c - c**2)


def nsit_probabilities(
    rho0: ComplexMatrix,
    theta: float,
) -> Tuple[float, float]:
    """
    No-Signalling-In-Time (NSIT) test:
    Returns (P(+1 at 2τ without t2 measurement), P(+1 at 2τ with t2 measurement)).
    """
    rho0 = validate_density_matrix(rho0)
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

    return float(p_plus_no_t2), float(p_plus_with_t2)


@timed
def simuler_leggett_garg_1985(
    theta: float = np.pi / 3.0,
    omega: float = 1.0,
    verbose: bool = True,
) -> Dict[str, float]:
    """Complete Leggett-Garg & NSIT simulation for a single precessing qubit."""
    if not np.isfinite(theta) or theta < 0.0:
        raise ValueError("theta must be finite and non-negative.")

    rho0 = pure_state_density(KET_0)
    c12, c23, c13, k3_q = leggett_garg_k3(rho0, theta, omega=omega)
    k3_analytic = float(2.0 * np.cos(theta) - np.cos(2.0 * theta))
    k3_c = classical_markov_k3(theta)
    p_no, p_with = nsit_probabilities(rho0, theta)
    nsit_gap = float(abs(p_no - p_with))

    check_invariant(
        is_close(k3_q, k3_analytic),
        f"K3 numerical ({k3_q}) ≠ analytic ({k3_analytic})",
    )
    if is_close(theta, np.pi / 3.0):
        check_invariant(is_close(k3_q, 1.5), f"K3 quantum = {k3_q} ≠ 1.5")
        check_invariant(is_close(k3_c, 0.75), f"K3 classical = {k3_c} ≠ 0.75")
        check_invariant(is_close(p_no, 0.25), f"P+ no t2 = {p_no} ≠ 0.25")
        check_invariant(is_close(p_with, 0.625), f"P+ with t2 = {p_with} ≠ 0.625")

    results: Dict[str, float] = {
        "theta_rad": float(theta),
        "C12": c12,
        "C23": c23,
        "C13": c13,
        "K3_quantique": k3_q,
        "K3_analytique": k3_analytic,
        "K3_markov_classique": k3_c,
        "P_plus_t3_sans_mesure_t2": p_no,
        "P_plus_t3_avec_mesure_t2": p_with,
        "NSIT_ecart": nsit_gap,
        "viole_LGI": float(k3_q > 1.0 + ATOL_DEFAULT),
        "viole_NSIT": float(nsit_gap > ATOL_DEFAULT),
    }

    if verbose:
        logger.info("Leggett-Garg 1985 results (θ = %.6f rad):", theta)
        for k, v in results.items():
            logger.info("  %-32s = % .8f", k, v)

    return results


def scan_leggett_garg(
    theta_values: Optional[Sequence[float]] = None,
) -> List[Dict[str, float]]:
    """Parameter scan of K₃(θ) and NSIT gap over precession angles."""
    values = (
        np.linspace(0.05, np.pi - 0.05, 25)
        if theta_values is None
        else theta_values
    )
    return [simuler_leggett_garg_1985(theta=float(th), verbose=False) for th in values]


# ---------------------------------------------------------------------------
# 3. FITZSIMONS, JONES & VEDRAL (2015)
#    Pseudo-density matrices for temporal correlations
# ---------------------------------------------------------------------------


def canal_depolarisant(rho: ComplexMatrix, p: float) -> ComplexMatrix:
    """
    Depolarising channel (CPTP, linear on all 2×2 operators):
        E_p(ρ) = (1 − p) ρ + p Tr(ρ) I/2,   p ∈ [0, 1].
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1].")
    mat = validate_matrix(rho, (2, 2), "rho")
    return (1.0 - p) * mat + p * np.trace(mat) * I2 / 2.0


def canal_amplitude_damping(rho: ComplexMatrix, gamma: float) -> ComplexMatrix:
    """
    Amplitude-damping channel (CPTP), γ ∈ [0, 1].
    Kraus operators:
        K0 = [[1, 0], [0, √(1 − γ)]]
        K1 = [[0, √γ], [0, 0]]
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must lie in [0, 1].")
    mat = validate_matrix(rho, (2, 2), "rho")
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    return k0 @ mat @ k0.conj().T + k1 @ mat @ k1.conj().T


def canal_phase_damping(rho: ComplexMatrix, lambda_: float) -> ComplexMatrix:
    """
    Phase-damping (pure dephasing) channel (CPTP), λ ∈ [0, 1].
    Kraus operators (Nielsen & Chuang, eq. 8.128):
        K0 = [[1, 0], [0, √(1 − λ)]]
        K1 = [[0, 0], [0, √λ]]
    Multiplies off-diagonal elements by √(1 − λ) while preserving populations.
    (Note: differs from the phase-flip channel K0=√(1−λ)I, K1=√λ Z, whose
    off-diagonal factor is 1 − 2λ.)
    """
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda_ must lie in [0, 1].")
    mat = validate_matrix(rho, (2, 2), "rho")
    out = mat.copy()
    factor = np.sqrt(1.0 - lambda_)
    out[0, 1] *= factor
    out[1, 0] *= factor
    return out


def choi_matrix(
    channel: Callable[[ComplexMatrix], ComplexMatrix],
    dim: int = 2,
) -> ComplexMatrix:
    """
    Normalised Choi matrix of a linear superoperator:
        J(E) = (1/d) Σ_{i,j} |i⟩⟨j| ⊗ E(|i⟩⟨j|).
    """
    choi = np.zeros((dim * dim, dim * dim), dtype=np.complex128)
    for i in range(dim):
        for j in range(dim):
            e_ij = np.zeros((dim, dim), dtype=np.complex128)
            e_ij[i, j] = 1.0
            choi += np.kron(e_ij, channel(e_ij))
    return choi / float(dim)


def jamiolkowski_operator(
    channel: Callable[[ComplexMatrix], ComplexMatrix],
    dim: int = 2,
) -> ComplexMatrix:
    """
    Jamiołkowski operator M_E = Σ_{i,j} |i⟩⟨j| ⊗ E(|j⟩⟨i|) = d · J(E)^{T_1}.
    For the identity channel, M_id = SWAP.
    """
    op = np.zeros((dim * dim, dim * dim), dtype=np.complex128)
    for i in range(dim):
        for j in range(dim):
            e_ij = np.zeros((dim, dim), dtype=np.complex128)
            e_ij[i, j] = 1.0
            e_ji = np.zeros((dim, dim), dtype=np.complex128)
            e_ji[j, i] = 1.0
            op += np.kron(e_ij, channel(e_ji))
    return op


def is_cptp_channel(
    channel: Callable[[ComplexMatrix], ComplexMatrix],
    dim: int = 2,
    atol: float = ATOL_DEFAULT,
) -> bool:
    """Check CPTP via Choi's theorem: J(E) ⪰ 0 and Tr_2[J(E)] = I/d."""
    j_mat = choi_matrix(channel, dim=dim)
    if not np.allclose(j_mat, j_mat.conj().T, atol=atol):
        return False
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (j_mat + j_mat.conj().T))))
    if min_eig < -atol:
        return False
    reduced = partial_trace(j_mat, dims=[dim, dim], keep=[0])
    return bool(np.allclose(reduced, maximally_mixed(dim), atol=atol))


def construire_pdm_jamiolkowski(
    rho0: ComplexMatrix,
    canal: Callable[[ComplexMatrix], ComplexMatrix],
) -> ComplexMatrix:
    """
    Closed-form two-time pseudo-density matrix:
        R = (1/2) { ρ₀ ⊗ I , M_E }
    Identical to the Pauli/Lüders expansion for all linear CPTP qubit channels.
    """
    rho0 = validate_density_matrix(rho0, dimension=2)
    m_op = jamiolkowski_operator(canal, dim=2)
    left = np.kron(rho0, I2)
    return 0.5 * (left @ m_op + m_op @ left)


def construire_pdm_temporelle(
    rho0: ComplexMatrix,
    canal: Callable[[ComplexMatrix], ComplexMatrix],
) -> ComplexMatrix:
    """
    Construct the two-time pseudo-density matrix (PDM):
        R = (1/4) Σ_{i,j} ⟨σ_i(t1) σ_j(t2)⟩ σ_i ⊗ σ_j
    using projective Lüders measurements at t1 followed by `canal`.
    """
    rho0 = validate_density_matrix(rho0, dimension=2)
    rho_free = validate_density_matrix(canal(rho0), dimension=2)
    r_mat = np.zeros((4, 4), dtype=np.complex128)

    for ki in PAULI_LABELS:
        si = PAULIS[ki]
        for kj in PAULI_LABELS:
            sj = PAULIS[kj]
            if ki == "I" and kj == "I":
                exp_val = 1.0
            elif kj == "I":
                exp_val = float(np.real(np.trace(si @ rho0)))
            elif ki == "I":
                exp_val = float(np.real(np.trace(sj @ rho_free)))
            else:
                exp_val = 0.0
                for a in (+1.0, -1.0):
                    proj_i = (I2 + a * si) / 2.0
                    rho_branch = proj_i @ rho0 @ proj_i
                    p_a = float(np.real(np.trace(rho_branch)))
                    if p_a < PROB_EPS:
                        continue
                    rho_t2 = validate_density_matrix(
                        canal(rho_branch / p_a), dimension=2
                    )
                    exp_val += a * p_a * float(np.real(np.trace(sj @ rho_t2)))
            r_mat += exp_val * np.kron(si, sj)

    return r_mat / 4.0


def mesure_causalite_f(
    r_mat: ComplexMatrix,
) -> Tuple[float, RealVector]:
    """
    Fitzsimons-Jones-Vedral causality monotone:
        f(R) = ‖R‖₁ − 1 = Σ_k |λ_k| − 1.
    f(R) = 0 ⇔ R is positive semi-definite (spatial representation exists).
    f(R) > 0 signals incompatible-with-spatial temporal correlations.
    """
    r_mat = validate_hermitian(r_mat, dimension=4, atol=ATOL_DEFAULT, name="PDM")
    if not np.isclose(np.trace(r_mat), 1.0, atol=ATOL_DEFAULT):
        raise ValueError("Trace of PDM must equal 1.")
    vals = np.linalg.eigvalsh(0.5 * (r_mat + r_mat.conj().T))
    f_val = float(np.sum(np.abs(vals)) - 1.0)
    if abs(f_val) < EPS:
        f_val = 0.0
    return f_val, vals


@timed
def simuler_pseudo_densite_2015(
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Compare a spatial Bell state with temporal PDMs across qubit channels."""
    rho_bell = pure_state_density(BELL_STATES["Phi+"])
    f_bell, v_bell = mesure_causalite_f(rho_bell)

    rho_mixte = maximally_mixed(2)
    rho_0 = pure_state_density(KET_0)

    temporal_cases: Sequence[
        Tuple[str, ComplexMatrix, Callable[[ComplexMatrix], ComplexMatrix]]
    ] = (
        ("temporel_identite", rho_mixte, lambda r: r),
        ("temporel_depol_0.5", rho_mixte, lambda r: canal_depolarisant(r, 0.5)),
        ("temporel_depol_0.8", rho_mixte, lambda r: canal_depolarisant(r, 0.8)),
        ("temporel_Hadamard", rho_0, lambda r: H @ r @ H.conj().T),
        ("temporel_amplitude_0.3", rho_mixte, lambda r: canal_amplitude_damping(r, 0.3)),
        ("temporel_phase_0.4", rho_mixte, lambda r: canal_phase_damping(r, 0.4)),
    )

    def _pack(f_val: float, vals: RealVector) -> Dict[str, Any]:
        return {
            "f": float(f_val),
            "valeurs_propres": [float(x) for x in np.round(vals, 8)],
        }

    results: Dict[str, Dict[str, Any]] = {"spatial_Bell": _pack(f_bell, v_bell)}
    for name, rho_init, ch in temporal_cases:
        r_pauli = construire_pdm_temporelle(rho_init, ch)
        r_jam = construire_pdm_jamiolkowski(rho_init, ch)
        check_invariant(
            np.allclose(r_pauli, r_jam, atol=ATOL_DEFAULT),
            f"PDM mismatch Pauli vs Jamiołkowski for {name}",
        )
        check_invariant(is_close(np.trace(r_pauli), 1.0), f"Trace(PDM) ≠ 1 for {name}")
        check_invariant(
            np.allclose(r_pauli, r_pauli.conj().T, atol=ATOL_DEFAULT),
            f"PDM non-Hermitian for {name}",
        )
        f_val, vals = mesure_causalite_f(r_pauli)
        results[name] = _pack(f_val, vals)

    check_invariant(is_close(results["spatial_Bell"]["f"], 0.0), "spatial_Bell f ≠ 0")
    check_invariant(
        is_close(results["temporel_identite"]["f"], 1.0), "identite f ≠ 1"
    )
    check_invariant(
        is_close(results["temporel_depol_0.5"]["f"], 0.25), "depol_0.5 f ≠ 0.25"
    )
    check_invariant(
        is_close(results["temporel_depol_0.8"]["f"], 0.0), "depol_0.8 f ≠ 0"
    )
    check_invariant(
        is_close(results["temporel_Hadamard"]["f"], 1.0), "Hadamard f ≠ 1"
    )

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
    Scan f(R) vs depolarising strength p and cross-check the analytic curve:
        f(p) = max(0, 1 − 3p/2),   vanishing at p* = 2/3.
    """
    values = np.linspace(0.0, 1.0, 21) if p_values is None else p_values
    rho = maximally_mixed(2)
    scan: List[Dict[str, float]] = []
    for p in values:
        pf = float(p)
        r_mat = construire_pdm_temporelle(
            rho, lambda r, pp=pf: canal_depolarisant(r, pp)
        )
        f_num, _ = mesure_causalite_f(r_mat)
        f_exact = float(max(0.0, 1.0 - 1.5 * pf))
        check_invariant(
            is_close(f_num, f_exact),
            f"Depolarising PDM mismatch at p={pf}: num={f_num}, exact={f_exact}",
        )
        scan.append({"p": pf, "f": float(f_num), "f_analytique": f_exact})
    return scan


# ---------------------------------------------------------------------------
# 4. QUANTUM SWITCH (2013)
#    Indefinite causal order
# ---------------------------------------------------------------------------


def operateur_quantum_switch(
    a_gate: ComplexMatrix,
    b_gate: ComplexMatrix,
) -> ComplexMatrix:
    """
    Unitary Quantum Switch operator (control ⊗ target):
        S(A, B) = |0⟩⟨0|_c ⊗ (B A) + |1⟩⟨1|_c ⊗ (A B).
    """
    a_gate = validate_unitary(a_gate, dimension=2, name="a_gate")
    b_gate = validate_unitary(b_gate, dimension=2, name="b_gate")
    proj_0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    proj_1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    return np.kron(proj_0, b_gate @ a_gate) + np.kron(proj_1, a_gate @ b_gate)


def trace_partielle_cible(rho_ct: ComplexMatrix) -> ComplexMatrix:
    """Partial trace over the target qubit, returning the control state."""
    return partial_trace_2qubit(rho_ct, keep=0)


def trace_partielle_controle(rho_ct: ComplexMatrix) -> ComplexMatrix:
    """Partial trace over the control qubit, returning the target state."""
    return partial_trace_2qubit(rho_ct, keep=1)


def commutator(a: ComplexMatrix, b: ComplexMatrix) -> ComplexMatrix:
    """[A, B] = A B − B A."""
    return a @ b - b @ a


def anticommutator(a: ComplexMatrix, b: ComplexMatrix) -> ComplexMatrix:
    """{A, B} = A B + B A."""
    return a @ b + b @ a


@timed
def simuler_quantum_switch(
    verbose: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Compare fixed order, classical mixture, and Quantum Switch via P(|−⟩_c),
    and verify the exact commutator identity P(|−⟩_c) = ¼ ‖[A, B]|ψ_t⟩‖²
    plus equality of target marginals between mixture and Quantum Switch.
    """
    psi_t = KET_0
    rho_t = pure_state_density(psi_t)
    rho_c_plus = pure_state_density(KET_PLUS)
    rho_c_mixte = maximally_mixed(2)
    proj_minus = pure_state_density(KET_MINUS)

    cases: Tuple[Tuple[str, ComplexMatrix, ComplexMatrix], ...] = (
        ("anti_commutent_X_Z", X, Z),
        ("commutent_X_X", X, X),
        ("anti_commutent_Y_Z", Y, Z),
        ("commutent_Z_Z", Z, Z),
        ("partiel_H_T", H, T_GATE),
    )

    resultats: Dict[str, Dict[str, float]] = {}
    for nom, a_gate, b_gate in cases:
        s_ab = operateur_quantum_switch(a_gate, b_gate)

        # Fixed order A then B
        u_fixe = np.kron(I2, b_gate @ a_gate)
        rho_fixe = u_fixe @ np.kron(rho_c_plus, rho_t) @ u_fixe.conj().T
        p_minus_fixe = float(np.real(np.trace(proj_minus @ trace_partielle_cible(rho_fixe))))

        # Classical mixture of orders
        rho_class = s_ab @ np.kron(rho_c_mixte, rho_t) @ s_ab.conj().T
        p_minus_class = float(
            np.real(np.trace(proj_minus @ trace_partielle_cible(rho_class)))
        )

        # Quantum Switch (coherent superposition of orders)
        rho_q = s_ab @ np.kron(rho_c_plus, rho_t) @ s_ab.conj().T
        p_minus_q = float(np.real(np.trace(proj_minus @ trace_partielle_cible(rho_q))))

        # Exact analytic prediction: P(|−⟩_c) = ¼ ‖[A, B]|ψ_t⟩‖²
        comm_vec = commutator(a_gate, b_gate) @ psi_t
        p_minus_theory = float(0.25 * np.real(np.vdot(comm_vec, comm_vec)))
        check_invariant(
            is_close(p_minus_q, p_minus_theory),
            f"{nom}: P(-) switch={p_minus_q} ≠ theory={p_minus_theory}",
        )

        # Target marginals must coincide identically
        cible_q = trace_partielle_controle(rho_q)
        cible_class = trace_partielle_controle(rho_class)
        ecart = float(np.linalg.norm(cible_q - cible_class))
        check_invariant(is_close(ecart, 0.0), f"Target marginal mismatch: {ecart}")

        resultats[nom] = {
            "P_minus_ordre_fixe": p_minus_fixe,
            "P_minus_melange_classique": p_minus_class,
            "P_minus_quantum_switch": p_minus_q,
            "P_minus_theorique_commutateur": p_minus_theory,
            "ecart_marginal_cible": ecart,
        }

    check_invariant(
        is_close(resultats["anti_commutent_X_Z"]["P_minus_ordre_fixe"], 0.0),
        "X,Z fixed order P(-) ≠ 0",
    )
    check_invariant(
        is_close(resultats["anti_commutent_X_Z"]["P_minus_melange_classique"], 0.5),
        "X,Z classical mixture P(-) ≠ 0.5",
    )
    check_invariant(
        is_close(resultats["anti_commutent_X_Z"]["P_minus_quantum_switch"], 1.0),
        "X,Z quantum switch P(-) ≠ 1",
    )
    check_invariant(
        is_close(resultats["commutent_X_X"]["P_minus_quantum_switch"], 0.0),
        "X,X quantum switch P(-) ≠ 0",
    )

    if verbose:
        logger.info("Quantum Switch results:")
        for case, details in resultats.items():
            logger.info("  %s", case)
            for k, v in details.items():
                logger.info("    %-34s = %.8f", k, v)

    return resultats


def quantum_switch_process_matrix_snippet(
    a_gate: ComplexMatrix,
    b_gate: ComplexMatrix,
) -> ComplexMatrix:
    """Return the 4×4 unitary representation of the Quantum Switch."""
    return operateur_quantum_switch(a_gate, b_gate)


# ---------------------------------------------------------------------------
# 5. ADDITIONAL THEORETICAL UTILITIES (exact Choi-based process fidelity)
# ---------------------------------------------------------------------------


def bloch_vector(rho: ComplexMatrix) -> RealVector:
    """Bloch vector r = (⟨X⟩, ⟨Y⟩, ⟨Z⟩) of a single-qubit density matrix."""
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
    """Euclidean length of the Bloch vector."""
    return float(np.linalg.norm(bloch_vector(rho)))


def rotate_bloch(
    rho: ComplexMatrix,
    axis: ComplexMatrix,
    angle: float,
) -> ComplexMatrix:
    """Rotate a qubit density matrix about a Pauli axis by `angle`."""
    rho = validate_density_matrix(rho, dimension=2)
    u = validate_unitary(
        np.cos(angle / 2.0) * I2 - 1.0j * np.sin(angle / 2.0) * axis,
        dimension=2,
        name="rotation_u",
    )
    return u @ rho @ u.conj().T


def expectation(op: ComplexMatrix, rho: ComplexMatrix) -> float:
    """⟨op⟩_ρ = Tr(op ρ)."""
    return float(np.real(np.trace(op @ rho)))


def entanglement_fidelity(
    channel: Callable[[ComplexMatrix], ComplexMatrix],
    target_unitary: ComplexMatrix,
    dim: int = 2,
) -> float:
    """
    Exact entanglement fidelity via the Choi-Jamiołkowski isomorphism:
        F_e(E, U) = ⟨Φ_U | J(E) | Φ_U⟩,   |Φ_U⟩ = (I ⊗ U) |Φ_d⟩.
    """
    u = validate_unitary(target_unitary, dimension=dim, name="target_unitary")
    phi_d = np.zeros(dim * dim, dtype=np.complex128)
    for k in range(dim):
        phi_d[k * dim + k] = 1.0 / np.sqrt(dim)
    phi_u = np.kron(np.eye(dim, dtype=np.complex128), u) @ phi_d
    j_mat = choi_matrix(channel, dim=dim)
    val = float(np.real(np.vdot(phi_u, j_mat @ phi_u)))
    return float(np.clip(val, 0.0, 1.0))


def process_fidelity(
    channel: Callable[[ComplexMatrix], ComplexMatrix],
    target_unitary: ComplexMatrix,
    dim: int = 2,
) -> float:
    """
    Exact average gate fidelity (Horodecki et al., Phys. Rev. A 60, 1888, 1999):
        F̄(E, U) = (d · F_e(E, U) + 1) / (d + 1).
    """
    fe = entanglement_fidelity(channel, target_unitary, dim=dim)
    return float((dim * fe + 1.0) / (dim + 1.0))


# ---------------------------------------------------------------------------
# 6. TRANSVERSAL TESTS & CONSISTENCY CHECKS
# ---------------------------------------------------------------------------


def test_pauli_algebra() -> Dict[str, bool]:
    """Verify Hermiticity, involution, and commutation relations of Pauli matrices."""
    tests: Dict[str, bool] = {}
    for name, op in PAULIS.items():
        tests[f"pauli_{name}_hermitian"] = bool(np.allclose(op, op.conj().T))
        if name != "I":
            tests[f"pauli_{name}_square_I"] = bool(np.allclose(op @ op, I2))
    tests["XZ_anticommute"] = bool(np.allclose(anticommutator(X, Z), 0.0))
    tests["XY_anticommute"] = bool(np.allclose(anticommutator(X, Y), 0.0))
    tests["YZ_anticommute"] = bool(np.allclose(anticommutator(Y, Z), 0.0))
    tests["XY_to_iZ"] = bool(np.allclose(X @ Y, 1.0j * Z))
    return tests


def test_hadamard() -> Dict[str, bool]:
    """Verify Hadamard gate algebraic identities."""
    return {
        "H_unitary": bool(np.allclose(H.conj().T @ H, I2)),
        "H_hermitian": bool(np.allclose(H, H.conj().T)),
        "H_square_I": bool(np.allclose(H @ H, I2)),
        "H_X_H_Z": bool(np.allclose(H @ X @ H, Z)),
        "H_Z_H_X": bool(np.allclose(H @ Z @ H, X)),
    }


def test_bell_states() -> Dict[str, bool]:
    """Verify normalisation, orthogonality, and completeness of the Bell basis."""
    tests: Dict[str, bool] = {}
    for name, state in BELL_STATES.items():
        tests[f"bell_{name}_normalised"] = is_close(np.vdot(state, state).real, 1.0)
    completeness = sum(np.outer(s, s.conj()) for s in BELL_STATES.values())
    tests["bell_basis_complete"] = bool(np.allclose(completeness, np.eye(4)))
    for i, li in enumerate(BELL_LABELS):
        for j, lj in enumerate(BELL_LABELS):
            if i < j:
                tests[f"bell_{li}_{lj}_orthogonal"] = bool(
                    abs(np.vdot(BELL_STATES[li], BELL_STATES[lj])) < EPS
                )
    return tests


def test_channels() -> Dict[str, bool]:
    """Verify CPTP (Choi theorem) and exact process fidelities for all channels."""
    tests: Dict[str, bool] = {}
    for p in (0.0, 0.25, 0.5, 0.8, 1.0):
        tests[f"depol_p={p}_cptp"] = is_cptp_channel(
            lambda r, pp=p: canal_depolarisant(r, pp)
        )
    for g in (0.0, 0.3, 0.7, 1.0):
        tests[f"amp_g={g}_cptp"] = is_cptp_channel(
            lambda r, gg=g: canal_amplitude_damping(r, gg)
        )
    for lam in (0.0, 0.4, 0.8, 1.0):
        tests[f"phase_lam={lam}_cptp"] = is_cptp_channel(
            lambda r, ll=lam: canal_phase_damping(r, ll)
        )

    # Exact average gate fidelity checks
    tests["pf_depol_0.5_exact"] = is_close(
        process_fidelity(lambda r: canal_depolarisant(r, 0.5), I2), 0.75
    )
    tests["pf_phase_1.0_exact"] = is_close(
        process_fidelity(lambda r: canal_phase_damping(r, 1.0), I2), 2.0 / 3.0
    )
    tests["pf_amp_1.0_exact"] = is_close(
        process_fidelity(lambda r: canal_amplitude_damping(r, 1.0), I2), 0.5
    )
    tests["pf_hadamard_exact"] = is_close(
        process_fidelity(lambda r: H @ r @ H.conj().T, H), 1.0
    )
    return tests


def test_partial_trace() -> Dict[str, bool]:
    """Verify consistency between partial_trace, partial_trace_2qubit, and order swap."""
    rho_bell = pure_state_density(BELL_STATES["Phi+"])
    rho_prod = pure_state_density(np.kron(KET_0, KET_PLUS))
    rho_3q = pure_state_density(np.kron(np.kron(KET_0, KET_PLUS), KET_1))

    tests: Dict[str, bool] = {
        "pt_bell_keep0_mixed": bool(
            np.allclose(partial_trace_2qubit(rho_bell, keep=0), maximally_mixed(2))
        ),
        "pt_bell_keep1_mixed": bool(
            np.allclose(partial_trace_2qubit(rho_bell, keep=1), maximally_mixed(2))
        ),
        "pt_general_vs_2q_k0": bool(
            np.allclose(
                partial_trace(rho_bell, [2, 2], [0]),
                partial_trace_2qubit(rho_bell, keep=0),
            )
        ),
        "pt_product_keep0": bool(
            np.allclose(
                partial_trace_2qubit(rho_prod, keep=0), pure_state_density(KET_0)
            )
        ),
        "pt_3q_keep_reordered": bool(
            np.allclose(
                partial_trace(rho_3q, [2, 2, 2], [2, 0]),
                pure_state_density(np.kron(KET_1, KET_0)),
            )
        ),
        "pt_keep_empty_is_trace": bool(
            np.allclose(partial_trace(rho_bell, [2, 2], []), np.array([[1.0 + 0.0j]]))
        ),
    }
    return tests


@timed
def executer_tests_transversaux(verbose: bool = True) -> Dict[str, bool]:
    """Run all foundational consistency tests (raises AssertionError on failure)."""
    all_tests: Dict[str, bool] = {}
    all_tests.update(test_pauli_algebra())
    all_tests.update(test_hadamard())
    all_tests.update(test_bell_states())
    all_tests.update(test_channels())
    all_tests.update(test_partial_trace())

    failed = [name for name, ok in all_tests.items() if not ok]
    if failed:
        raise AssertionError(f"Transversal tests failed: {failed}")

    if verbose:
        logger.info("Transversal tests: %d passed.", len(all_tests))
    return all_tests


# ---------------------------------------------------------------------------
# 7. VISUALISATION HELPERS (pure text, no extra dependency)
# ---------------------------------------------------------------------------


def ascii_histogram(
    values: Sequence[float],
    labels: Optional[Sequence[str]] = None,
    width: int = 36,
    title: str = "",
) -> str:
    """Render a horizontal ASCII bar chart."""
    if not values:
        return "(empty)"
    if labels is not None and len(labels) != len(values):
        raise ValueError("labels and values must have identical lengths.")
    max_abs = max(abs(v) for v in values) or 1.0
    lines: List[str] = []
    if title:
        lines.append(title)
        lines.append("-" * len(title))
    for i, v in enumerate(values):
        lab = labels[i] if labels is not None else f"[{i}]"
        bar_len = int(round(abs(v) / max_abs * width))
        sign = "+" if v >= 0.0 else "-"
        lines.append(f"{lab:16s} {sign}{'█' * bar_len} ({v:+.4f})")
    return "\n".join(lines)


def print_matrix(
    mat: ComplexMatrix,
    name: str = "matrix",
    precision: int = 4,
) -> None:
    """Pretty-print a complex matrix with dynamically aligned columns."""
    tol = 10.0 ** (-precision)
    formatted_rows: List[List[str]] = []
    col_width = 1
    for row in mat:
        cells: List[str] = []
        for z in row:
            re = 0.0 if abs(z.real) < tol else float(z.real)
            im = 0.0 if abs(z.imag) < tol else float(z.imag)
            cell = (
                f"{re:+.{precision}f}"
                if abs(im) < tol
                else f"{re:+.{precision}f}{im:+.{precision}f}j"
            )
            col_width = max(col_width, len(cell))
            cells.append(cell)
        formatted_rows.append(cells)

    print(f"\n{name} =")
    for cells in formatted_rows:
        print("  [" + ", ".join(f"{c:>{col_width}s}" for c in cells) + "]")


# ---------------------------------------------------------------------------
# 8. DATABASE LAYER (SQLite, portable, transactional, backward-compatible)
# ---------------------------------------------------------------------------


class QuantumResultsDB:
    """
    SQLite persistence layer for Holo-Resolution simulation audits.
    Creates parent directories automatically and safely migrates legacy schemas.
    """

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn: Optional[sqlite3.Connection] = None
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_path, timeout=15.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA busy_timeout = 15000")
        return self.conn

    @contextmanager
    def _transaction(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self) -> "QuantumResultsDB":
        self._connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_schema(self) -> None:
        with self._transaction() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc   TEXT NOT NULL,
                    numpy_version   TEXT,
                    python_version  TEXT,
                    seed            INTEGER,
                    notes           TEXT,
                    checksum        TEXT,
                    status          TEXT DEFAULT 'completed'
                );

                CREATE TABLE IF NOT EXISTS megidish (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id              INTEGER NOT NULL,
                    xx_phi              REAL,
                    yy_phi              REAL,
                    zz_phi              REAL,
                    fidelite_phi        REAL,
                    chsh_conditionnel   REAL,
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
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id           INTEGER NOT NULL,
                    case_name        TEXT NOT NULL,
                    f_value          REAL,
                    eigenvalues_json TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS quantum_switch (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id              INTEGER NOT NULL,
                    case_name           TEXT NOT NULL,
                    p_minus_ordre_fixe  REAL,
                    p_minus_melange     REAL,
                    p_minus_switch      REAL,
                    ecart_marginal      REAL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS scans (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id          INTEGER NOT NULL,
                    scan_name       TEXT NOT NULL,
                    payload_json    TEXT NOT NULL,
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
                CREATE INDEX IF NOT EXISTS idx_scans_run ON scans(run_id);
                """
            )
            # Safe migration for databases created with v2.1.0
            cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(runs)").fetchall()
            }
            if "status" not in cols:
                conn.execute(
                    "ALTER TABLE runs ADD COLUMN status TEXT DEFAULT 'completed'"
                )
            # v2.3.0: columns for values that were computed but never stored
            for table, column in (
                ("megidish", "prob_phi"),
                ("leggett_garg", "k3_analytique"),
                ("quantum_switch", "p_minus_theorique"),
            ):
                existing = {
                    row["name"]
                    for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
                }
                if column not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} REAL")

    def start_run(self, seed: Optional[int] = None, notes: str = "") -> int:
        with self._transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (timestamp_utc, numpy_version, python_version, seed, notes, status)
                VALUES (?, ?, ?, ?, ?, 'running')
                """,
                (_utc_now_iso(), np.__version__, sys.version.split()[0], seed, notes),
            )
            return int(cur.lastrowid)

    def save_megidish(self, run_id: int, data: Dict[str, float]) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO megidish (
                    run_id, xx_phi, yy_phi, zz_phi, fidelite_phi,
                    chsh_conditionnel, chsh_sans_selection, prob_phi
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    data.get("XX_Phi+"),
                    data.get("YY_Phi+"),
                    data.get("ZZ_Phi+"),
                    data.get("fidelite_Phi+"),
                    data.get("CHSH_conditionnel_Phi+"),
                    data.get("CHSH_sans_selection"),
                    data.get("prob_Phi+"),
                ),
            )

    def save_leggett_garg(self, run_id: int, data: Dict[str, float]) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO leggett_garg (
                    run_id, theta_rad, c12, c23, c13,
                    k3_quantique, k3_classique,
                    p_plus_sans_t2, p_plus_avec_t2, nsit_ecart, k3_analytique
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    data.get("K3_analytique"),
                ),
            )

    def save_pdm(self, run_id: int, results: Dict[str, Dict[str, Any]]) -> None:
        with self._transaction() as conn:
            conn.executemany(
                """
                INSERT INTO pdm (run_id, case_name, f_value, eigenvalues_json)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        case_name,
                        details.get("f"),
                        json.dumps(details.get("valeurs_propres", [])),
                    )
                    for case_name, details in results.items()
                ],
            )

    def save_quantum_switch(
        self, run_id: int, results: Dict[str, Dict[str, float]]
    ) -> None:
        with self._transaction() as conn:
            conn.executemany(
                """
                INSERT INTO quantum_switch (
                    run_id, case_name,
                    p_minus_ordre_fixe, p_minus_melange,
                    p_minus_switch, ecart_marginal, p_minus_theorique
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        case_name,
                        details.get("P_minus_ordre_fixe"),
                        details.get("P_minus_melange_classique"),
                        details.get("P_minus_quantum_switch"),
                        details.get("ecart_marginal_cible"),
                        details.get("P_minus_theorique_commutateur"),
                    )
                    for case_name, details in results.items()
                ],
            )

    def save_scans(self, run_id: int, scans: Dict[str, Any]) -> None:
        if not scans:
            return
        with self._transaction() as conn:
            conn.executemany(
                "INSERT INTO scans (run_id, scan_name, payload_json) VALUES (?, ?, ?)",
                [
                    (run_id, scan_name, json.dumps(payload, sort_keys=True))
                    for scan_name, payload in scans.items()
                ],
            )

    def save_metric(
        self,
        run_id: int,
        name: str,
        value: float,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO custom_metrics (run_id, metric_name, metric_value, meta_json)
                VALUES (?, ?, ?, ?)
                """,
                (run_id, name, value, json.dumps(meta or {})),
            )

    def finalize_run(self, run_id: int, checksum: str = "") -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE runs SET checksum = ?, status = 'completed' WHERE run_id = ?",
                (checksum, run_id),
            )

    def fail_run(self, run_id: int, error_message: str) -> None:
        """Mark a run as failed, appending the error to the existing notes."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE runs SET status = 'failed', "
                "notes = COALESCE(notes, '') || ' | ' || ? WHERE run_id = ?",
                (error_message[:500], run_id),
            )

    def get_latest_run(self) -> Optional[Dict[str, Any]]:
        row = self._connect().execute(
            "SELECT * FROM runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def get_run_summary(self, run_id: int) -> Dict[str, Any]:
        conn = self._connect()
        run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not run:
            return {}
        summary = dict(run)
        for table in (
            "megidish",
            "leggett_garg",
            "pdm",
            "quantum_switch",
            "scans",
            "custom_metrics",
        ):
            summary[table] = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM {table} WHERE run_id = ?", (run_id,)
                ).fetchall()
            ]
        return summary

    def list_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self._connect().execute(
            """
            SELECT run_id, timestamp_utc, status, seed, checksum, notes
            FROM runs
            ORDER BY run_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# 9. REPORT, FULL AUDIT & REPRODUCIBILITY
# ---------------------------------------------------------------------------


@dataclass
class SimulationReport:
    """Structured container for a complete numerical audit."""

    timestamp_utc: str = field(default_factory=_utc_now_iso)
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

    def results_checksum(self) -> str:
        """
        Reproducible SHA-256 of strictly deterministic numerical results
        (excludes timestamp and runtime versions).
        """
        scientific_payload = {
            "megidish": self.megidish,
            "leggett_garg": self.leggett_garg,
            "pdm": self.pdm,
            "quantum_switch": self.quantum_switch,
            "transversal_tests": self.transversal_tests,
            "extra_scans": self.extra_scans,
        }
        canonical = json.dumps(
            scientific_payload, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def checksum(self) -> str:
        """Backward-compatible alias returning the reproducible results checksum."""
        return self.results_checksum()


def run_full_audit(
    include_scans: bool = True,
    verbose: bool = True,
    db_path: str | Path = DEFAULT_DB_PATH,
    save_to_db: bool = True,
    seed: Optional[int] = None,
    theta_lg: float = np.pi / 3.0,
    export_json: Optional[str | Path] = None,
    notes: str = "",
) -> SimulationReport:
    """
    Execute every simulation block, verify all mathematical invariants,
    optionally persist to SQLite (atomically) and export JSON.
    """
    report = SimulationReport()
    db: Optional[QuantumResultsDB] = None
    run_id: Optional[int] = None

    try:
        if save_to_db:
            db = QuantumResultsDB(db_path)
            run_id = db.start_run(seed=seed, notes=notes or "Full audit")
            logger.info("Database run_id = %d -> %s", run_id, db.db_path)

        with section("TRANSVERSAL TESTS"):
            report.transversal_tests = executer_tests_transversaux(verbose=verbose)

        with section("MEGIDISH 2013 — TEMPORAL ENTANGLEMENT"):
            report.megidish = simuler_megidish_2013(verbose=verbose)
            if db is not None and run_id is not None:
                db.save_megidish(run_id, report.megidish)
            if include_scans:
                report.extra_scans["megidish_bell_scan"] = scan_megidish_bell_outcomes()

        with section("LEGGETT-GARG 1985 — TEMPORAL CORRELATIONS"):
            report.leggett_garg = simuler_leggett_garg_1985(
                theta=theta_lg, verbose=verbose
            )
            if db is not None and run_id is not None:
                db.save_leggett_garg(run_id, report.leggett_garg)
            if include_scans:
                report.extra_scans["leggett_garg_scan"] = scan_leggett_garg()

        with section("PSEUDO-DENSITY MATRICES 2015"):
            report.pdm = simuler_pseudo_densite_2015(verbose=verbose)
            if db is not None and run_id is not None:
                db.save_pdm(run_id, report.pdm)
            if include_scans:
                report.extra_scans["depolarising_pdm_scan"] = scan_depolarising_pdm()

        with section("QUANTUM SWITCH 2013 — INDEFINITE CAUSAL ORDER"):
            report.quantum_switch = simuler_quantum_switch(verbose=verbose)
            if db is not None and run_id is not None:
                db.save_quantum_switch(run_id, report.quantum_switch)

        if db is not None and run_id is not None:
            if report.extra_scans:
                db.save_scans(run_id, report.extra_scans)
            digest = report.results_checksum()
            db.finalize_run(run_id, checksum=digest)
            logger.info(
                "Saved run_id=%d (results SHA-256=%s...)", run_id, digest[:12]
            )

        if export_json is not None:
            payload = report.to_dict()
            payload["results_checksum"] = report.results_checksum()
            out_path = atomic_write_json(payload, export_json)
            logger.info("Exported JSON report -> %s", out_path)

        return report

    except BaseException as exc:  # includes Ctrl+C
        if db is not None and run_id is not None:
            db.fail_run(run_id, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if db is not None:
            db.close()


# ---------------------------------------------------------------------------
# 10. MAIN ENTRY POINT & CLI
# ---------------------------------------------------------------------------


def _render_ascii_summary(report: SimulationReport) -> None:
    """Display concise ASCII charts for PDM negativity and Quantum Switch."""
    pdm_labels = list(report.pdm.keys())
    pdm_vals = [float(v["f"]) for v in report.pdm.values()]
    print()
    print(ascii_histogram(pdm_vals, pdm_labels, title="PDM Causality Monotone f(R)"))

    qs_labels = list(report.quantum_switch.keys())
    qs_vals = [float(v["P_minus_quantum_switch"]) for v in report.quantum_switch.values()]
    print()
    print(
        ascii_histogram(
            qs_vals, qs_labels, title="Quantum Switch P(|-⟩_control)"
        )
    )


def main(
    verbose: bool = True,
    include_scans: bool = False,
    ascii_charts: bool = False,
    seed: Optional[int] = None,
    theta_lg: float = np.pi / 3.0,
    db_path: str | Path = DEFAULT_DB_PATH,
    save_to_db: bool = True,
    export_json: Optional[str | Path] = None,
) -> SimulationReport:
    """Primary entry point for Holo-Resolution Temporal Quantum Foundations."""
    configure_logging(verbose=verbose)
    if seed is not None:
        _ = np.random.default_rng(seed)
        logger.info(
            "Seed %d recorded (core analytical modules are deterministic).", seed
        )

    print("=" * 72)
    print("HOLO-RESOLUTION — TEMPORAL QUANTUM FOUNDATIONS (v2.3.0)")
    print("=" * 72)
    print("Disclaimer: numerical exploration of mathematical models only.")
    print("No ontological claims about consciousness are implied.\n")

    report = run_full_audit(
        include_scans=include_scans,
        verbose=verbose,
        db_path=db_path,
        save_to_db=save_to_db,
        seed=seed,
        theta_lg=theta_lg,
        export_json=export_json,
        notes="CLI full audit",
    )

    if ascii_charts:
        _render_ascii_summary(report)

    print()
    print("=" * 72)
    print("NUMERICAL AUDIT COMPLETED")
    print(f"Transversal tests passed  : {len(report.transversal_tests)}")
    print(f"Results SHA-256 checksum  : {report.results_checksum()[:16]}...")
    print("No ontological conclusion is drawn.")
    print("=" * 72)
    return report


def _angle(text: str) -> float:
    """CLI argument type: a finite, non-negative angle in radians."""
    value = float(text)
    if not np.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError("theta must be finite and non-negative")
    return value


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Holo-Resolution — Temporal Quantum Foundations (v2.3.0)"
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "--verbose", action="store_true", help="Enable INFO logging (default)"
    )
    verbosity.add_argument(
        "--quiet", action="store_true", help="Reduce console output to warnings/errors"
    )
    parser.add_argument(
        "--scans", action="store_true", help="Run and save parameter scans"
    )
    parser.add_argument(
        "--ascii-charts", action="store_true", help="Print ASCII summary bar charts"
    )
    parser.add_argument(
        "--theta",
        type=_angle,
        default=np.pi / 3.0,
        help="Leggett-Garg precession angle in radians (default: pi/3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed recorded in audit metadata (for future stochastic extensions)",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=DEFAULT_DB_PATH,
        help=f"SQLite output database path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--no-db", action="store_true", help="Skip saving results to SQLite"
    )
    parser.add_argument(
        "--export-json",
        type=str,
        default=None,
        help="Export complete report atomically to a JSON file",
    )
    parser.add_argument(
        "--list-runs",
        action="store_true",
        help="List recent runs stored in SQLite and exit",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli_parser().parse_args()
    if args.list_runs:
        # Listing must not create an empty database as a side effect.
        if not Path(args.db_path).exists():
            print(f"No runs found in {args.db_path}.")
            sys.exit(0)
        with QuantumResultsDB(args.db_path) as db:
            rows = db.list_runs(limit=20)
        if not rows:
            print(f"No runs found in {args.db_path}.")
        else:
            for r in rows:
                ck = (r["checksum"] or "")[:12]
                print(
                    f"#{r['run_id']:<4d} | {r['timestamp_utc']} | "
                    f"{(r['status'] or 'unknown'):<9s} | sha={ck:<12s} | {r['notes']}"
                )
        sys.exit(0)

    main(
        verbose=not args.quiet,
        include_scans=args.scans,
        ascii_charts=args.ascii_charts,
        seed=args.seed,
        theta_lg=args.theta,
        db_path=args.db_path,
        save_to_db=not args.no_db,
        export_json=args.export_json,
    )
