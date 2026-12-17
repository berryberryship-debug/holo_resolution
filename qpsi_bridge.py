"""QPsi bridge: six Hermitian generators and induced Fubini–Study geometry.

Independent of holo_resolution_v7.py. R, G and H are supplied explicitly;
this module never imports, executes, edits, or overwrites the V7.4 master.
Dependency: NumPy.
"""
from __future__ import annotations

from typing import Iterable, Literal
import numpy as np

Array = np.ndarray
Normalization = Literal["raw", "global", "individual"]
_HERMITIAN_ATOL = 1e-10
_DEFAULT_ZERO_TOL = 1e-12


def _square_matrix(value: Array, name: str) -> Array:
    a = np.asarray(value, dtype=np.complex128)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def _assert_hermitian(a: Array, name: str, *, atol: float = _HERMITIAN_ATOL) -> None:
    residual = float(np.linalg.norm(a - a.conj().T, ord="fro"))
    scale = max(float(np.linalg.norm(a, ord="fro")), 1.0)
    if residual > atol * scale:
        raise ValueError(f"{name} is not Hermitian (relative Frobenius residual={residual / scale:.3e})")


def _finite_coordinates(q: Array, expected: int) -> Array:
    qv = np.asarray(q, dtype=float)
    if qv.ndim != 1 or qv.size != expected or not np.all(np.isfinite(qv)):
        raise ValueError("q must be a finite one-dimensional vector with one coordinate per generator")
    return qv


def hermitian_exponential(generator: Array, coordinate: float) -> Array:
    """Spectral evaluation of exp(-i coordinate A), with unitary input checks."""
    a = _square_matrix(generator, "generator")
    _assert_hermitian(a, "generator")
    x = float(coordinate)
    if not np.isfinite(x):
        raise ValueError("coordinate must be finite")
    eigenvalues, eigenvectors = np.linalg.eigh(a)
    result = (eigenvectors * np.exp(-1j * x * eigenvalues)) @ eigenvectors.conj().T
    # Do not symmetrize: the exponential is unitary, not generally Hermitian.
    residual = float(np.linalg.norm(result.conj().T @ result - np.eye(a.shape[0]), ord="fro"))
    if residual > 1e-9 * max(1, a.shape[0]):
        raise ArithmeticError(f"unitary exponential residual too large: {residual:.3e}")
    return result


def traceless_part(a: Array) -> Array:
    """Remove the scalar component of a Hermitian matrix without rescaling."""
    x = _square_matrix(a, "matrix")
    _assert_hermitian(x, "matrix")
    n = x.shape[0]
    return x - (np.trace(x) / n) * np.eye(n, dtype=np.complex128)


def center_and_normalize(a: Array, *, zero_tol: float = _DEFAULT_ZERO_TOL) -> Array:
    """Remove trace and normalize by Frobenius norm; reject a zero generator."""
    if not np.isfinite(zero_tol) or zero_tol < 0:
        raise ValueError("zero_tol must be finite and non-negative")
    centered = traceless_part(a)
    norm = float(np.linalg.norm(centered, ord="fro"))
    if norm <= zero_tol:
        raise ValueError("generator vanishes after removal of its scalar part")
    return centered / norm


def six_generators(
    R: Array,
    G: Array,
    H: Array,
    *,
    normalize: Normalization | bool = "individual",
    zero_tol: float = _DEFAULT_ZERO_TOL,
) -> tuple[Array, ...]:
    """Build (R,G,H,i[R,G],i[R,H],i[G,H]) as traceless Hermitian matrices.

    Modes: ``raw`` preserves relative amplitudes; ``global`` applies one common
    Frobenius scale; ``individual`` normalizes each nonzero generator separately.
    Zero generators remain exactly zero in every mode and are diagnosed by
    ``generator_diagnostics``. Boolean values are retained for compatibility:
    True means individual, False means raw.
    """
    matrices = [_square_matrix(x, name) for x, name in ((R, "R"), (G, "G"), (H, "H"))]
    if len({x.shape for x in matrices}) != 1:
        raise ValueError("R, G and H must have identical shapes")
    for name, a in zip(("R", "G", "H"), matrices):
        _assert_hermitian(a, name)
    if isinstance(normalize, (bool, np.bool_)):
        mode: str = "individual" if normalize else "raw"
    else:
        mode = str(normalize).lower()
    if mode not in {"raw", "global", "individual"}:
        raise ValueError("normalize must be 'raw', 'global', or 'individual'")
    if not np.isfinite(zero_tol) or zero_tol < 0:
        raise ValueError("zero_tol must be finite and non-negative")

    r, g, h = matrices
    raw = (r, g, h, 1j * (r @ g - g @ r), 1j * (r @ h - h @ r), 1j * (g @ h - h @ g))
    centered = tuple(traceless_part(x) for x in raw)
    norms = np.array([np.linalg.norm(x, ord="fro") for x in centered], dtype=float)
    if mode == "raw":
        return centered
    if mode == "global":
        common = float(np.linalg.norm(norms))
        if common <= zero_tol:
            raise ValueError("all six generators vanish after trace removal")
        return tuple(x / common for x in centered)
    result = []
    for x, norm in zip(centered, norms):
        result.append(np.zeros_like(x) if norm <= zero_tol else x / norm)
    return tuple(result)


def generator_diagnostics(generators: Iterable[Array], *, zero_tol: float = _DEFAULT_ZERO_TOL) -> dict:
    """Report norms, zero modes, Hermiticity, trace and numerical span rank."""
    ops = tuple(_square_matrix(x, f"generator[{i}]") for i, x in enumerate(generators))
    if not ops:
        raise ValueError("at least one generator is required")
    n = ops[0].shape[0]
    if any(x.shape != (n, n) for x in ops):
        raise ValueError("all generators must have the same shape")
    norms, herm_res, trace_abs = [], [], []
    for i, x in enumerate(ops):
        norms.append(float(np.linalg.norm(x, ord="fro")))
        herm_res.append(float(np.linalg.norm(x - x.conj().T, ord="fro")))
        trace_abs.append(float(abs(np.trace(x))))
    scale = max(max(norms), 1.0)
    flattened = np.stack([x.reshape(-1) for x in ops], axis=1)
    singular = np.linalg.svd(flattened, compute_uv=False)
    span_rank = int(np.count_nonzero(singular > zero_tol * max(float(singular[0]), 1.0))) if singular.size else 0
    return {
        "generator_count": len(ops),
        "frobenius_norms": norms,
        "zero_generator_indices": [i for i, value in enumerate(norms) if value <= zero_tol * scale],
        "hermiticity_residuals_fro": herm_res,
        "trace_absolute_values": trace_abs,
        "linear_span_rank": span_rank,
        "ambient_hermitian_dimension": n * n,
        "zero_tolerance": float(zero_tol),
    }


def lie_closure_audit(generators: Iterable[Array], *, tolerance: float = 1e-10) -> dict:
    """Test whether pairwise commutators lie in the real span of i[A_a,A_b].

    The report is a numerical closure diagnostic, not a proof of Lie-algebra
    closure. The Hermitian bracket convention is {A,B}=i[A,B].
    """
    ops = tuple(_square_matrix(x, f"generator[{i}]") for i, x in enumerate(generators))
    if not ops or any(x.shape != ops[0].shape for x in ops):
        raise ValueError("generators must be a nonempty family of equal-size matrices")
    for i, x in enumerate(ops):
        _assert_hermitian(x, f"generator[{i}]")
    basis = np.stack([x.reshape(-1) for x in ops], axis=1)
    residuals = []
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            bracket = 1j * (ops[i] @ ops[j] - ops[j] @ ops[i])
            coeff, *_ = np.linalg.lstsq(basis, bracket.reshape(-1), rcond=None)
            residual = float(np.linalg.norm(basis @ coeff - bracket.reshape(-1)))
            scale = max(float(np.linalg.norm(bracket)), 1.0)
            residuals.append({"pair": [i, j], "relative_residual": residual / scale,
                              "in_span_within_tolerance": residual <= tolerance * scale})
    return {"tested_pairs": len(residuals), "closed_within_tolerance": all(x["in_span_within_tolerance"] for x in residuals),
            "tolerance": float(tolerance), "pair_residuals": residuals}


def reference_state(dimension: int, seed: int = 20261215) -> Array:
    """Deterministic generic normalized complex reference state."""
    if not isinstance(dimension, (int, np.integer)) or dimension < 2:
        raise ValueError("dimension must be an integer >= 2")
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
        _assert_hermitian(x, f"generator[{i}]")
    psi = np.asarray(psi0, dtype=np.complex128)
    if psi.shape != (n,) or not np.all(np.isfinite(psi)):
        raise ValueError("psi0 must be a finite vector matching generator dimension")
    norm = float(np.linalg.norm(psi))
    if norm <= 1e-14:
        raise ValueError("psi0 cannot be the zero vector")
    return ops, psi / norm


def unitary(q: Array, generators: Iterable[Array]) -> Array:
    """Ordered product U(q)=exp(-iq_1 A_1)...exp(-iq_m A_m)."""
    ops = tuple(generators)
    if not ops:
        raise ValueError("at least one generator is required")
    qv = _finite_coordinates(q, len(ops))
    n = _square_matrix(ops[0], "generator[0]").shape[0]
    result = np.eye(n, dtype=np.complex128)
    for index, (coordinate, generator) in enumerate(zip(qv, ops)):
        a = _square_matrix(generator, f"generator[{index}]")
        if a.shape != (n, n):
            raise ValueError("all generators must have the same shape")
        result = result @ hermitian_exponential(a, coordinate)
    return result


def state(q: Array, generators: Iterable[Array], psi0: Array, *, norm_tol: float = 1e-9) -> Array:
    """Evolve a normalized ray; raise rather than conceal material norm drift."""
    ops, psi = _validate_family(generators, psi0)
    result = unitary(q, ops) @ psi
    drift = abs(float(np.linalg.norm(result)) - 1.0)
    if drift > norm_tol:
        raise ArithmeticError(f"state norm drift exceeds tolerance: {drift:.3e}")
    return result


def right_generators(q: Array, generators: Iterable[Array]) -> tuple[Array, ...]:
    """Exact B_a(q)=i U(q)^† dU(q)/dq_a for the ordered product.

    B_a=T_a^† A_a T_a, where T_a=E_{a+1}...E_{m-1}; the own factor E_a
    commutes with A_a and cancels. Each B_a acts on the initial state psi_0.
    """
    ops = tuple(generators)
    if not ops:
        raise ValueError("at least one generator is required")
    qv = _finite_coordinates(q, len(ops))
    n = _square_matrix(ops[0], "generator[0]").shape[0]
    checked = []
    for i, op in enumerate(ops):
        a = _square_matrix(op, f"generator[{i}]")
        if a.shape != (n, n):
            raise ValueError("all generators must have the same shape")
        _assert_hermitian(a, f"generator[{i}]")
        checked.append(a)
    tails: list[Array] = [np.eye(n, dtype=np.complex128) for _ in checked]
    tail = np.eye(n, dtype=np.complex128)
    for a in range(len(checked) - 1, -1, -1):
        tails[a] = tail.copy()
        tail = hermitian_exponential(checked[a], qv[a]) @ tail
    return tuple(t.conj().T @ op @ t for op, t in zip(checked, tails))


def left_generators(q: Array, generators: Iterable[Array]) -> tuple[Array, ...]:
    """Return C_a=U B_a U^†, acting on the evolved state U psi_0."""
    ops = tuple(generators)
    u = unitary(q, ops)
    return tuple(u @ b @ u.conj().T for b in right_generators(q, ops))


def state_derivatives(q: Array, generators: Iterable[Array], psi0: Array) -> tuple[Array, ...]:
    """Exact partial derivatives d(U psi0)/dq_a=-i U B_a psi0."""
    ops, psi = _validate_family(generators, psi0)
    u = unitary(q, ops)
    return tuple(-1j * (u @ b @ psi) for b in right_generators(q, ops))


def fubini_study_metric(q: Array, generators: Iterable[Array], psi0: Array) -> Array:
    """Pullback FS metric using a consistent right-trivialized tangent frame.

    phi_a=-i U (B_a-<psi0|B_a|psi0>) psi0 and
    g_ab=Re <phi_a|phi_b>. This is frame-equivalent to the left-generator
    expression acting on psi(q).
    """
    ops, psi = _validate_family(generators, psi0)
    u = unitary(q, ops)
    bs = right_generators(q, ops)
    tangents = np.empty((len(bs), psi.size), dtype=np.complex128)
    for a, b_a in enumerate(bs):
        bpsi = b_a @ psi
        mean = np.vdot(psi, bpsi)
        centered = bpsi - mean * psi
        tangents[a] = -1j * (u @ centered)
    gram = tangents @ tangents.conj().T
    metric = np.real(gram)
    return 0.5 * (metric + metric.T)


def fubini_study_metric_left(q: Array, generators: Iterable[Array], psi0: Array) -> Array:
    """Equivalent pullback metric formed with left generators on psi(q)."""
    ops, psi = _validate_family(generators, psi0)
    psi_q = unitary(q, ops) @ psi
    cs = left_generators(q, ops)
    tangents = []
    for c in cs:
        cpsi = c @ psi_q
        mean = np.vdot(psi_q, cpsi)
        tangents.append(-1j * (cpsi - mean * psi_q))
    tangent_array = np.asarray(tangents)
    return np.real(tangent_array @ tangent_array.conj().T).astype(float)


def load_v74_npz(path: str) -> tuple[Array, Array, Array]:
    """Load explicitly exported R,G,H arrays; does not execute or edit V7.4."""
    with np.load(path, allow_pickle=False) as data:
        missing = {"R", "G", "H"}.difference(data.files)
        if missing:
            raise ValueError(f"NPZ is missing required arrays: {sorted(missing)}")
        return tuple(np.asarray(data[k]) for k in ("R", "G", "H"))  # type: ignore[return-value]
