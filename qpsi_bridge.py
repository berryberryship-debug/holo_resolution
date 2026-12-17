"""QPsi bridge: six Hermitian generators and their induced Fubini–Study geometry.

This module is independent of holo_resolution_v7.py. Supply the V7.4 matrices
R, G, H explicitly; the master script and its outputs are never modified.
Dependencies: NumPy only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np

Array = np.ndarray


def _square_matrix(value: Array, name: str) -> Array:
    a = np.asarray(value, dtype=np.complex128)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def hermitian_exponential(generator: Array, coordinate: float) -> Array:
    """Return exp(-i * coordinate * generator) for Hermitian generator."""
    a = _square_matrix(generator, "generator")
    if not np.allclose(a, a.conj().T, atol=1e-10, rtol=1e-10):
        raise ValueError("generator is not Hermitian")
    eigenvalues, eigenvectors = np.linalg.eigh(a)
    phases = np.exp(-1j * float(coordinate) * eigenvalues)
    return (eigenvectors * phases) @ eigenvectors.conj().T


def center_and_normalize(a: Array, *, zero_tol: float = 1e-12) -> Array:
    """Remove scalar part and Frobenius-normalize a Hermitian matrix."""
    a = _square_matrix(a, "matrix")
    if not np.allclose(a, a.conj().T, atol=1e-10, rtol=1e-10):
        raise ValueError("source matrix must be Hermitian")
    n = a.shape[0]
    centered = a - (np.trace(a) / n) * np.eye(n, dtype=np.complex128)
    norm = float(np.linalg.norm(centered, ord="fro"))
    if norm <= zero_tol:
        raise ValueError("generator vanishes after removal of its scalar part")
    return centered / norm


def six_generators(R: Array, G: Array, H: Array, *, normalize: bool = True) -> tuple[Array, ...]:
    """Build (R,G,H,i[R,G],i[R,H],i[G,H]) as Hermitian operators."""
    matrices = [_square_matrix(x, name) for x, name in ((R, "R"), (G, "G"), (H, "H"))]
    if len({x.shape for x in matrices}) != 1:
        raise ValueError("R, G and H must have identical shapes")
    for name, a in zip(("R", "G", "H"), matrices):
        if not np.allclose(a, a.conj().T, atol=1e-10, rtol=1e-10):
            raise ValueError(f"{name} must be Hermitian")
    r, g, h = matrices
    raw = (r, g, h, 1j * (r @ g - g @ r), 1j * (r @ h - h @ r), 1j * (g @ h - h @ g))
    if normalize:
        return tuple(center_and_normalize(x) for x in raw)
    return tuple(x - np.trace(x) / x.shape[0] * np.eye(x.shape[0]) for x in raw)


def reference_state(dimension: int, seed: int = 20261215) -> Array:
    """Deterministic generic normalized complex reference state."""
    if dimension < 2:
        raise ValueError("dimension must be at least 2")
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    return psi / np.linalg.norm(psi)


def _validate_family(generators: Iterable[Array], psi0: Array) -> tuple[tuple[Array, ...], Array]:
    ops = tuple(_square_matrix(x, f"generator[{i}]") for i, x in enumerate(generators))
    if not ops:
        raise ValueError("at least one generator is required")
    n = ops[0].shape[0]
    if any(x.shape != (n, n) for x in ops):
        raise ValueError("all generators must have the same shape")
    for i, x in enumerate(ops):
        if not np.allclose(x, x.conj().T, atol=1e-10, rtol=1e-10):
            raise ValueError(f"generator[{i}] is not Hermitian")
    psi = np.asarray(psi0, dtype=np.complex128)
    if psi.shape != (n,) or not np.all(np.isfinite(psi)):
        raise ValueError("psi0 must be a finite vector matching generator dimension")
    norm = np.linalg.norm(psi)
    if norm <= 1e-14:
        raise ValueError("psi0 cannot be the zero vector")
    return ops, psi / norm


def unitary(q: Array, generators: Iterable[Array]) -> Array:
    """Ordered product U=exp(-iq1 A1)...exp(-iqm Am)."""
    q = np.asarray(q, dtype=float)
    ops = tuple(generators)
    if q.ndim != 1 or q.size != len(ops) or not np.all(np.isfinite(q)):
        raise ValueError("q must be a finite vector with one coordinate per generator")
    if not ops:
        raise ValueError("at least one generator is required")
    n = np.asarray(ops[0]).shape[0]
    result = np.eye(n, dtype=np.complex128)
    for coordinate, generator in zip(q, ops):
        result = result @ hermitian_exponential(generator, coordinate)
    return result


def state(q: Array, generators: Iterable[Array], psi0: Array) -> Array:
    ops, psi = _validate_family(generators, psi0)
    return unitary(q, ops) @ psi


def right_generators(q: Array, generators: Iterable[Array]) -> tuple[Array, ...]:
    """Exact B_a(q)=i U† dU/dq_a for the stated ordered product."""
    q = np.asarray(q, dtype=float)
    ops = tuple(generators)
    if q.ndim != 1 or q.size != len(ops):
        raise ValueError("q dimension must equal number of generators")
    tails: list[Array] = [np.eye(np.asarray(ops[0]).shape[0], dtype=np.complex128) for _ in ops]
    tail = np.eye(np.asarray(ops[0]).shape[0], dtype=np.complex128)
    for a in range(len(ops) - 1, -1, -1):
        tails[a] = tail.copy()
        tail = hermitian_exponential(ops[a], q[a]) @ tail
    result = []
    for a, op in enumerate(ops):
        t = tails[a]
        result.append(t.conj().T @ op @ t)
    return tuple(result)


def fubini_study_metric(q: Array, generators: Iterable[Array], psi0: Array) -> Array:
    """Real symmetric pullback FS metric, equal to symmetrized covariance."""
    ops, psi = _validate_family(generators, psi0)
    psi_q = unitary(q, ops) @ psi
    Bs = right_generators(q, ops)
    means = np.array([np.vdot(psi_q, b @ psi_q) for b in Bs], dtype=np.complex128)
    m = len(Bs)
    metric = np.empty((m, m), dtype=float)
    for a in range(m):
        da = Bs[a] - means[a] * np.eye(Bs[a].shape[0])
        for b in range(a, m):
            db = Bs[b] - means[b] * np.eye(Bs[b].shape[0])
            value = 0.5 * np.vdot(psi_q, (da @ db + db @ da) @ psi_q)
            metric[a, b] = metric[b, a] = float(np.real(value))
    return 0.5 * (metric + metric.T)


def load_v74_npz(path: str) -> tuple[Array, Array, Array]:
    """Load explicitly exported R,G,H arrays; does not execute or edit V7.4."""
    with np.load(path, allow_pickle=False) as data:
        missing = {"R", "G", "H"}.difference(data.files)
        if missing:
            raise ValueError(f"NPZ is missing required arrays: {sorted(missing)}")
        return tuple(np.asarray(data[k]) for k in ("R", "G", "H"))  # type: ignore[return-value]
