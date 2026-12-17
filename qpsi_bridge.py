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


def _finite_nonnegative_tolerance(value: float, name: str) -> float:
    """Return a finite non-negative scalar tolerance."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite non-negative real number")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be a finite non-negative real number"
        ) from exc

    if not np.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")

    return result


def _square_matrix(value: Array, name: str) -> Array:
    a = np.asarray(value, dtype=np.complex128)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def _assert_hermitian(
    a: Array,
    name: str,
    *,
    atol: float = _HERMITIAN_ATOL,
) -> None:
    residual = float(np.linalg.norm(a - a.conj().T, ord="fro"))
    scale = max(float(np.linalg.norm(a, ord="fro")), 1.0)

    if residual > atol * scale:
        raise ValueError(
            f"{name} is not Hermitian "
            f"(relative Frobenius residual={residual / scale:.3e})"
        )


def _finite_coordinates(q: Array, expected: int) -> Array:
    qv = np.asarray(q, dtype=float)

    if qv.ndim != 1 or qv.size != expected or not np.all(np.isfinite(qv)):
        raise ValueError(
            "q must be a finite one-dimensional vector "
            "with one coordinate per generator"
        )

    return qv


def _hermitian_real_vector(a: Array) -> Array:
    """Isometric real-coordinate representation of a Hermitian matrix.

    The diagonal is represented directly. Each upper-triangular
    off-diagonal entry contributes sqrt(2)*Re and sqrt(2)*Im.

    Therefore the Euclidean norm of the vector equals the Frobenius
    norm of the original Hermitian matrix.
    """
    n = a.shape[0]
    values = [np.diag(a).real]

    if n > 1:
        i, j = np.triu_indices(n, k=1)
        scale = np.sqrt(2.0)

        values.append(scale * a[i, j].real)
        values.append(scale * a[i, j].imag)

    return np.concatenate(values).astype(float, copy=False)


def hermitian_exponential(generator: Array, coordinate: float) -> Array:
    """Spectral evaluation of exp(-i coordinate A), with unitary input checks."""
    a = _square_matrix(generator, "generator")
    _assert_hermitian(a, "generator")

    x = float(coordinate)
    if not np.isfinite(x):
        raise ValueError("coordinate must be finite")

    eigenvalues, eigenvectors = np.linalg.eigh(a)
    result = (
        eigenvectors * np.exp(-1j * x * eigenvalues)
    ) @ eigenvectors.conj().T

    residual = float(
        np.linalg.norm(
            result.conj().T @ result - np.eye(a.shape[0]),
            ord="fro",
        )
    )

    if residual > 1e-9 * max(1, a.shape[0]):
        raise ArithmeticError(
            f"unitary exponential residual too large: {residual:.3e}"
        )

    return result


def traceless_part(a: Array) -> Array:
    """Remove the scalar component of a Hermitian matrix without rescaling."""
    x = _square_matrix(a, "matrix")
    _assert_hermitian(x, "matrix")

    n = x.shape[0]
    return x - (np.trace(x) / n) * np.eye(
        n,
        dtype=np.complex128,
    )


def center_and_normalize(
    a: Array,
    *,
    zero_tol: float = _DEFAULT_ZERO_TOL,
) -> Array:
    """Remove trace and normalize by Frobenius norm; reject a zero generator."""
    zero_tol = _finite_nonnegative_tolerance(zero_tol, "zero_tol")

    centered = traceless_part(a)
    norm = float(np.linalg.norm(centered, ord="fro"))

    if norm <= zero_tol:
        raise ValueError(
            "generator vanishes after removal of its scalar part"
        )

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

    Modes:
    - raw: preserves relative amplitudes;
    - global: applies one common Frobenius scale;
    - individual: normalizes each nonzero generator separately.

    Zero generators remain exactly zero in every mode and are diagnosed
    by generator_diagnostics.

    Boolean compatibility:
    True means individual; False means raw.
    """
    matrices = [
        _square_matrix(x, name)
        for x, name in ((R, "R"), (G, "G"), (H, "H"))
    ]

    if len({x.shape for x in matrices}) != 1:
        raise ValueError("R, G and H must have identical shapes")

    for name, a in zip(("R", "G", "H"), matrices):
        _assert_hermitian(a, name)

    if isinstance(normalize, (bool, np.bool_)):
        mode: str = "individual" if normalize else "raw"
    else:
        mode = str(normalize).lower()

    if mode not in {"raw", "global", "individual"}:
        raise ValueError(
            "normalize must be 'raw', 'global', or 'individual'"
        )

    zero_tol = _finite_nonnegative_tolerance(zero_tol, "zero_tol")

    r, g, h = matrices

    raw = (
        r,
        g,
        h,
        1j * (r @ g - g @ r),
        1j * (r @ h - h @ r),
        1j * (g @ h - h @ g),
    )

    centered = tuple(traceless_part(x) for x in raw)
    norms = np.array(
        [np.linalg.norm(x, ord="fro") for x in centered],
        dtype=float,
    )

    if mode == "raw":
        return centered

    if mode == "global":
        common = float(np.linalg.norm(norms))

        if common <= zero_tol:
            raise ValueError(
                "all six generators vanish after trace removal"
            )

        return tuple(x / common for x in centered)

    result = []

    for x, norm in zip(centered, norms):
        result.append(
            np.zeros_like(x) if norm <= zero_tol else x / norm
        )

    return tuple(result)


def generator_diagnostics(
    generators: Iterable[Array],
    *,
    zero_tol: float = _DEFAULT_ZERO_TOL,
) -> dict:
    """Report norms, zero modes, Hermiticity, trace and numerical span rank."""
    zero_tol = _finite_nonnegative_tolerance(zero_tol, "zero_tol")

    ops = tuple(
        _square_matrix(x, f"generator[{i}]")
        for i, x in enumerate(generators)
    )

    if not ops:
        raise ValueError("at least one generator is required")

    n = ops[0].shape[0]

    if any(x.shape != (n, n) for x in ops):
        raise ValueError(
            "all generators must have the same shape"
        )

    norms = []
    herm_res = []
    trace_abs = []

    for x in ops:
        norms.append(float(np.linalg.norm(x, ord="fro")))
        herm_res.append(
            float(np.linalg.norm(x - x.conj().T, ord="fro"))
        )
        trace_abs.append(float(abs(np.trace(x))))

    scale = max(max(norms), 1.0)

    flattened = np.stack(
        [x.reshape(-1) for x in ops],
        axis=1,
    )

    singular = np.linalg.svd(
        flattened,
        compute_uv=False,
    )

    span_rank = (
        int(
            np.count_nonzero(
                singular > zero_tol * max(float(singular[0]), 1.0)
            )
        )
        if singular.size
        else 0
    )

    return {
        "generator_count": len(ops),
        "frobenius_norms": norms,
        "zero_generator_indices": [
            i
            for i, value in enumerate(norms)
            if value <= zero_tol * scale
        ],
        "hermiticity_residuals_fro": herm_res,
        "trace_absolute_values": trace_abs,
        "linear_span_rank": span_rank,
        "ambient_hermitian_dimension": n * n,
        "zero_tolerance": float(zero_tol),
    }


def lie_closure_audit(
    generators: Iterable[Array],
    *,
    tolerance: float = 1e-10,
) -> dict:
    """Test closure under the Hermitian bracket {A,B}=i[A,B].

    Membership is evaluated in the real linear span of the supplied
    Hermitian generators. Residuals use the Frobenius norm.

    This is a numerical closure diagnostic, not a proof of Lie-algebra
    closure for all possible linear combinations.
    """
    tolerance = _finite_nonnegative_tolerance(
        tolerance,
        "tolerance",
    )

    ops = tuple(
        _square_matrix(x, f"generator[{i}]")
        for i, x in enumerate(generators)
    )

    if not ops or any(x.shape != ops[0].shape for x in ops):
        raise ValueError(
            "generators must be a nonempty family of equal-size matrices"
        )

    for i, x in enumerate(ops):
        _assert_hermitian(x, f"generator[{i}]")

    basis = np.stack(
        [_hermitian_real_vector(x) for x in ops],
        axis=1,
    )

    residuals = []

    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            bracket = 1j * (
                ops[i] @ ops[j] - ops[j] @ ops[i]
            )

            bracket_vector = _hermitian_real_vector(bracket)

            coeff, *_ = np.linalg.lstsq(
                basis,
                bracket_vector,
                rcond=None,
            )

            residual = float(
                np.linalg.norm(
                    basis @ coeff - bracket_vector
                )
            )

            scale = max(
                float(np.linalg.norm(bracket, ord="fro")),
                1.0,
            )

            relative_residual = residual / scale

            residuals.append({
                "pair": [i, j],
                "relative_residual": relative_residual,
                "in_span_within_tolerance": (
                    residual <= tolerance * scale
                ),
            })

    return {
        "tested_pairs": len(residuals),
        "closed_within_tolerance": all(
            x["in_span_within_tolerance"]
            for x in residuals
        ),
        "tolerance": float(tolerance),
        "pair_residuals": residuals,
    }


def reference_state(
    dimension: int,
    seed: int = 20261215,
) -> Array:
    """Deterministic generic normalized complex reference state."""
    if (
        not isinstance(dimension, (int, np.integer))
        or isinstance(dimension, (bool, np.bool_))
        or dimension < 2
    ):
        raise ValueError("dimension must be an integer >= 2")

    rng = np.random.default_rng(seed)

    psi = (
        rng.normal(size=dimension)
        + 1j * rng.normal(size=dimension)
    )

    return psi / np.linalg.norm(psi)


def _validate_family(
    generators: Iterable[Array],
    psi0: Array,
) -> tuple[tuple[Array, ...], Array]:
    ops = tuple(
        _square_matrix(x, f"generator[{i}]")
        for i, x in enumerate(generators)
    )

    if not ops:
        raise ValueError("at least one generator is required")

    n = ops[0].shape[0]

    if any(x.shape != (n, n) for x in ops):
        raise ValueError(
            "all generators must have the same shape"
        )

    for i, x in enumerate(ops):
        _assert_hermitian(x, f"generator[{i}]")

    psi = np.asarray(psi0, dtype=np.complex128)

    if psi.shape != (n,) or not np.all(np.isfinite(psi)):
        raise ValueError(
            "psi0 must be a finite vector matching generator dimension"
        )

    norm = float(np.linalg.norm(psi))

    if norm <= 1e-14:
        raise ValueError("psi0 cannot be the zero vector")

    return ops, psi / norm


def unitary(
    q: Array,
    generators: Iterable[Array],
) -> Array:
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
            raise ValueError(
                "all generators must have the same shape"
            )

        result = result @ hermitian_exponential(a, coordinate)

    return result


def state(
    q: Array,
    generators: Iterable[Array],
    psi0: Array,
    *,
    norm_tol: float = 1e-9,
) -> Array:
    """Evolve a normalized ray; raise rather than conceal material norm drift."""
    ops, psi = _validate_family(generators, psi0)

    result = unitary(q, ops) @ psi
    drift = abs(float(np.linalg.norm(result)) - 1.0)

    if drift > norm_tol:
        raise ArithmeticError(
            f"state norm drift exceeds tolerance: {drift:.3e}"
        )

    return result


def right_generators(
    q: Array,
    generators: Iterable[Array],
) -> tuple[Array, ...]:
    """Exact B_a(q)=i U(q)^† dU(q)/dq_a for the ordered product.

    B_a=T_a^† A_a T_a, where T_a=E_{a+1}...E_{m-1};
    the own factor E_a commutes with A_a and cancels.
    Each B_a acts on the initial state psi_0.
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
            raise ValueError(
                "all generators must have the same shape"
            )

        _assert_hermitian(a, f"generator[{i}]")
        checked.append(a)

    tails: list[Array] = [
        np.eye(n, dtype=np.complex128)
        for _ in checked
    ]

    tail = np.eye(n, dtype=np.complex128)

    for a in range(len(checked) - 1, -1, -1):
        tails[a] = tail.copy()
        tail = (
            hermitian_exponential(checked[a], qv[a]) @ tail
        )

    return tuple(
        t.conj().T @ op @ t
        for op, t in zip(checked, tails)
    )


def left_generators(
    q: Array,
    generators: Iterable[Array],
) -> tuple[Array, ...]:
    """Left-frame generators C_a=U B_a U^†."""
    ops = tuple(generators)
    u = unitary(q, ops)

    return tuple(
        u @ b @ u.conj().T
        for b in right_generators(q, ops)
    )


def state_derivatives(
    q: Array,
    generators: Iterable[Array],
    psi0: Array,
) -> Array:
    """Exact coordinate derivatives of U(q) psi0."""
    ops, psi = _validate_family(generators, psi0)
    u = unitary(q, ops)
    bs = right_generators(q, ops)

    return np.stack(
        [-1j * u @ b @ psi for b in bs],
        axis=0,
    )


def fubini_study_metric(
    q: Array,
    generators: Iterable[Array],
    psi0: Array,
) -> Array:
    """Induced Fubini–Study metric from horizontal state derivatives."""
    ops, psi = _validate_family(generators, psi0)

    u = unitary(q, ops)
    bs = right_generators(q, ops)

    horizontal = []

    for b in bs:
        expectation = np.vdot(psi, b @ psi)
        centered = b - expectation * np.eye(
            b.shape[0],
            dtype=np.complex128,
        )
        horizontal.append(-1j * u @ centered @ psi)

    tangents = np.stack(horizontal, axis=1)
    gram = tangents.conj().T @ tangents

    metric = np.real(gram)
    return 0.5 * (metric + metric.T)


def fubini_study_metric_left(
    q: Array,
    generators: Iterable[Array],
    psi0: Array,
) -> Array:
    """Equivalent Fubini–Study metric using the left frame."""
    ops, psi = _validate_family(generators, psi0)
    u = unitary(q, ops)
    cs = left_generators(q, ops)
    phi = u @ psi

    horizontal = []

    for c in cs:
        expectation = np.vdot(phi, c @ phi)
        centered = c - expectation * np.eye(
            c.shape[0],
            dtype=np.complex128,
        )
        horizontal.append(-1j * centered @ phi)

    tangents = np.stack(horizontal, axis=1)
    gram = tangents.conj().T @ tangents

    metric = np.real(gram)
    return 0.5 * (metric + metric.T)
