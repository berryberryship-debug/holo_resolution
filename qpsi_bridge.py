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


# ---------------------------------------------------------------------------
# Validation primitives
# ---------------------------------------------------------------------------

def _square_matrix(value: Array, name: str) -> Array:
    try:
        a = np.asarray(value, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a numeric matrix") from exc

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


def _validate_nonnegative_finite_tolerance(
    value: float,
    name: str,
) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number") from exc

    if not np.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")

    return result


def _finite_coordinates(q: Array, expected: int) -> Array:
    try:
        raw = np.asarray(q)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("q must be a numeric one-dimensional vector") from exc

    if np.iscomplexobj(raw):
        raise ValueError("q must contain real coordinates, not complex values")

    try:
        qv = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("q must contain real numeric coordinates") from exc

    if qv.ndim != 1 or qv.size != expected:
        raise ValueError(
            "q must be a one-dimensional vector "
            "with one coordinate per generator"
        )

    if not np.all(np.isfinite(qv)):
        raise ValueError("q contains non-finite coordinates")

    return qv


# ---------------------------------------------------------------------------
# Hermitian matrix operations
# ---------------------------------------------------------------------------

def hermitian_exponential(generator: Array, coordinate: float) -> Array:
    """Spectral evaluation of exp(-i coordinate A)."""

    a = _square_matrix(generator, "generator")
    _assert_hermitian(a, "generator")

    try:
        raw_coordinate = np.asarray(coordinate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("coordinate must be a finite real scalar") from exc

    if np.iscomplexobj(raw_coordinate):
        raise ValueError("coordinate must be real")

    try:
        x = float(raw_coordinate)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("coordinate must be a finite real scalar") from exc

    if not np.isfinite(x):
        raise ValueError("coordinate must be finite")

    eigenvalues, eigenvectors = np.linalg.eigh(a)

    phases = np.exp(-1j * x * eigenvalues)
    result = (eigenvectors * phases) @ eigenvectors.conj().T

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
    """Remove the scalar component of a Hermitian matrix."""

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
    """Remove trace and normalize by Frobenius norm."""

    zero_tol = _validate_nonnegative_finite_tolerance(
        zero_tol,
        "zero_tol",
    )

    centered = traceless_part(a)
    norm = float(np.linalg.norm(centered, ord="fro"))

    if norm <= zero_tol:
        raise ValueError(
            "generator vanishes after removal of its scalar part"
        )

    return centered / norm


# ---------------------------------------------------------------------------
# Six-generator construction
# ---------------------------------------------------------------------------

def six_generators(
    R: Array,
    G: Array,
    H: Array,
    *,
    normalize: Normalization | bool = "individual",
    zero_tol: float = _DEFAULT_ZERO_TOL,
) -> tuple[Array, ...]:
    """Build (R,G,H,i[R,G],i[R,H],i[G,H]).

    Modes:
        raw:
            Preserve relative amplitudes.

        global:
            Apply one common Frobenius scale.

        individual:
            Normalize each nonzero generator separately.

    Zero generators remain zero in every mode.

    Boolean compatibility:
        True  -> individual
        False -> raw
    """

    zero_tol = _validate_nonnegative_finite_tolerance(
        zero_tol,
        "zero_tol",
    )

    matrices = [
        _square_matrix(value, name)
        for value, name in (
            (R, "R"),
            (G, "G"),
            (H, "H"),
        )
    ]

    if len({matrix.shape for matrix in matrices}) != 1:
        raise ValueError("R, G and H must have identical shapes")

    for name, matrix in zip(("R", "G", "H"), matrices):
        _assert_hermitian(matrix, name)

    if isinstance(normalize, (bool, np.bool_)):
        mode = "individual" if normalize else "raw"
    else:
        mode = str(normalize).lower()

    if mode not in {"raw", "global", "individual"}:
        raise ValueError(
            "normalize must be 'raw', 'global', or 'individual'"
        )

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

    norms = np.asarray(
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

    for matrix, norm in zip(centered, norms):
        if norm <= zero_tol:
            result.append(np.zeros_like(matrix))
        else:
            result.append(matrix / norm)

    return tuple(result)


# ---------------------------------------------------------------------------
# Generator diagnostics
# ---------------------------------------------------------------------------

def generator_diagnostics(
    generators: Iterable[Array],
    *,
    zero_tol: float = _DEFAULT_ZERO_TOL,
) -> dict:
    """Report norms, zero modes, Hermiticity, trace and numerical span rank."""

    zero_tol = _validate_nonnegative_finite_tolerance(
        zero_tol,
        "zero_tol",
    )

    ops = tuple(
        _square_matrix(value, f"generator[{i}]")
        for i, value in enumerate(generators)
    )

    if not ops:
        raise ValueError("at least one generator is required")

    n = ops[0].shape[0]

    if any(matrix.shape != (n, n) for matrix in ops):
        raise ValueError("all generators must have the same shape")

    norms = []
    herm_res = []
    trace_abs = []

    for matrix in ops:
        norms.append(
            float(np.linalg.norm(matrix, ord="fro"))
        )
        herm_res.append(
            float(
                np.linalg.norm(
                    matrix - matrix.conj().T,
                    ord="fro",
                )
            )
        )
        trace_abs.append(
            float(abs(np.trace(matrix)))
        )

    scale = max(max(norms), 1.0)

    ops_array = np.stack(ops, axis=0)
    flattened = ops_array.reshape(len(ops), -1).T

    singular = np.linalg.svd(
        flattened,
        compute_uv=False,
    )

    rank_threshold = zero_tol * max(
        float(singular[0]) if singular.size else 0.0,
        1.0,
    )

    span_rank = int(
        np.count_nonzero(singular > rank_threshold)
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
        "zero_tolerance": zero_tol,
    }


# ---------------------------------------------------------------------------
# Lie-bracket closure audit
# ---------------------------------------------------------------------------

def lie_closure_audit(
    generators: Iterable[Array],
    *,
    tolerance: float = 1e-10,
) -> dict:
    """Test pairwise closure in the real span of supplied generators.

    Hermitian bracket convention:
        {A,B} = i[A,B]

    The coefficients in the linear representation are explicitly real.

    This tests whether every pairwise bracket belongs to the real linear
    span of the supplied family. It does not construct the complete
    Lie algebra generated by that family.
    """

    tolerance = _validate_nonnegative_finite_tolerance(
        tolerance,
        "tolerance",
    )

    ops = tuple(
        _square_matrix(value, f"generator[{i}]")
        for i, value in enumerate(generators)
    )

    if not ops:
        raise ValueError("generators must be a nonempty family")

    if any(matrix.shape != ops[0].shape for matrix in ops):
        raise ValueError(
            "generators must be a nonempty family of equal-size matrices"
        )

    for i, matrix in enumerate(ops):
        _assert_hermitian(matrix, f"generator[{i}]")

    complex_basis = np.stack(
        [matrix.reshape(-1) for matrix in ops],
        axis=1,
    )

    # Real representation of the complex matrix vector space.
    # This enforces real coefficients in the linear combination.
    real_basis = np.concatenate(
        (
            complex_basis.real,
            complex_basis.imag,
        ),
        axis=0,
    )

    residuals = []

    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            bracket = 1j * (
                ops[i] @ ops[j] - ops[j] @ ops[i]
            )

            target_complex = bracket.reshape(-1)

            target_real = np.concatenate(
                (
                    target_complex.real,
                    target_complex.imag,
                )
            )

            coefficients, *_ = np.linalg.lstsq(
                real_basis,
                target_real,
                rcond=None,
            )

            approximation = real_basis @ coefficients

            residual = float(
                np.linalg.norm(
                    approximation - target_real
                )
            )

            scale = max(
                float(np.linalg.norm(bracket, ord="fro")),
                1.0,
            )

            relative_residual = residual / scale

            residuals.append(
                {
                    "pair": [i, j],
                    "relative_residual": relative_residual,
                    "in_span_within_tolerance": (
                        relative_residual <= tolerance
                    ),
                }
            )

    return {
        "tested_pairs": len(residuals),
        "closed_within_tolerance": all(
            item["in_span_within_tolerance"]
            for item in residuals
        ),
        "tolerance": tolerance,
        "coefficient_field": "real",
        "pair_residuals": residuals,
    }


# ---------------------------------------------------------------------------
# Reference state and family validation
# ---------------------------------------------------------------------------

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
        _square_matrix(value, f"generator[{i}]")
        for i, value in enumerate(generators)
    )

    if not ops:
        raise ValueError("at least one generator is required")

    n = ops[0].shape[0]

    if any(matrix.shape != (n, n) for matrix in ops):
        raise ValueError("all generators must have the same shape")

    for i, matrix in enumerate(ops):
        _assert_hermitian(matrix, f"generator[{i}]")

    try:
        psi = np.asarray(psi0, dtype=np.complex128)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("psi0 must be a numeric vector") from exc

    if psi.shape != (n,) or not np.all(np.isfinite(psi)):
        raise ValueError(
            "psi0 must be a finite vector matching generator dimension"
        )

    norm = float(np.linalg.norm(psi))

    if norm <= 1e-14:
        raise ValueError("psi0 cannot be the zero vector")

    return ops, psi / norm


# ---------------------------------------------------------------------------
# Ordered unitary evolution
# ---------------------------------------------------------------------------

def unitary(
    q: Array,
    generators: Iterable[Array],
) -> Array:
    """Ordered product U(q)=exp(-iq_1 A_1)...exp(-iq_m A_m)."""

    ops = tuple(generators)

    if not ops:
        raise ValueError("at least one generator is required")

    qv = _finite_coordinates(q, len(ops))

    n = _square_matrix(
        ops[0],
        "generator[0]",
    ).shape[0]

    result = np.eye(
        n,
        dtype=np.complex128,
    )

    for index, (coordinate, generator) in enumerate(
        zip(qv, ops)
    ):
        matrix = _square_matrix(
            generator,
            f"generator[{index}]",
        )

        if matrix.shape != (n, n):
            raise ValueError(
                "all generators must have the same shape"
            )

        result = result @ hermitian_exponential(
            matrix,
            coordinate,
        )

    return result


def state(
    q: Array,
    generators: Iterable[Array],
    psi0: Array,
    *,
    norm_tol: float = 1e-9,
) -> Array:
    """Evolve a normalized ray and check numerical norm preservation."""

    norm_tol = _validate_nonnegative_finite_tolerance(
        norm_tol,
        "norm_tol",
    )

    ops, psi = _validate_family(
        generators,
        psi0,
    )

    result = unitary(q, ops) @ psi

    drift = abs(
        float(np.linalg.norm(result)) - 1.0
    )

    if drift > norm_tol:
        raise ArithmeticError(
            f"state norm drift exceeds tolerance: {drift:.3e}"
        )

    return result


# ---------------------------------------------------------------------------
# Right- and left-trivialized generators
# ---------------------------------------------------------------------------

def right_generators(
    q: Array,
    generators: Iterable[Array],
) -> tuple[Array, ...]:
    """Exact B_a(q)=i U(q)^† dU(q)/dq_a.

    For U=E_1 E_2 ... E_m:

        B_a = T_a^† A_a T_a

    where:

        T_a = E_{a+1} ... E_m

    Each B_a acts on the initial state psi_0.
    """

    ops = tuple(generators)

    if not ops:
        raise ValueError("at least one generator is required")

    qv = _finite_coordinates(q, len(ops))

    n = _square_matrix(
        ops[0],
        "generator[0]",
    ).shape[0]

    checked = []

    for i, op in enumerate(ops):
        matrix = _square_matrix(
            op,
            f"generator[{i}]",
        )

        if matrix.shape != (n, n):
            raise ValueError(
                "all generators must have the same shape"
            )

        _assert_hermitian(
            matrix,
            f"generator[{i}]",
        )

        checked.append(matrix)

    tails = [
        np.eye(n, dtype=np.complex128)
        for _ in checked
    ]

    tail = np.eye(
        n,
        dtype=np.complex128,
    )

    for index in range(len(checked) - 1, -1, -1):
        tails[index] = tail.copy()

        factor = hermitian_exponential(
            checked[index],
            qv[index],
        )

        tail = factor @ tail

    return tuple(
        tail_matrix.conj().T @ op @ tail_matrix
        for op, tail_matrix in zip(checked, tails)
    )


def left_generators(
    q: Array,
    generators: Iterable[Array],
) -> tuple[Array, ...]:
    """Return C_a=U B_a U^† acting on the evolved state."""

    ops = tuple(generators)

    u = unitary(q, ops)
    bs = right_generators(q, ops)

    return tuple(
        u @ b @ u.conj().T
        for b in bs
    )


# ---------------------------------------------------------------------------
# Exact state derivatives
# ---------------------------------------------------------------------------

def state_derivatives(
    q: Array,
    generators: Iterable[Array],
    psi0: Array,
) -> tuple[Array, ...]:
    """Exact partial derivatives d(U psi0)/dq_a=-i U B_a psi0."""

    ops, psi = _validate_family(
        generators,
        psi0,
    )

    u = unitary(q, ops)
    bs = right_generators(q, ops)

    return tuple(
        -1j * (u @ b @ psi)
        for b in bs
    )


# ---------------------------------------------------------------------------
# Fubini–Study metric
# ---------------------------------------------------------------------------

def fubini_study_metric(
    q: Array,
    generators: Iterable[Array],
    psi0: Array,
) -> Array:
    """Pullback FS metric using right-trivialized tangent generators.

    phi_a = -i U (B_a - <psi0|B_a|psi0>) psi0

    g_ab = Re <phi_a|phi_b>

    Convention: no additional factor 4.
    """

    ops, psi = _validate_family(
        generators,
        psi0,
    )

    u = unitary(q, ops)
    bs = right_generators(q, ops)

    bpsi = np.stack(
        [b @ psi for b in bs],
        axis=0,
    )

    mean = bpsi @ psi.conj()

    centered = (
        bpsi
        - mean[:, None] * psi[None, :]
    )

    tangents = -1j * (u @ centered.T).T

    gram = tangents @ tangents.conj().T

    metric = np.real(gram)

    return 0.5 * (metric + metric.T)


def fubini_study_metric_left(
    q: Array,
    generators: Iterable[Array],
    psi0: Array,
) -> Array:
    """Equivalent pullback metric using left generators on psi(q)."""

    ops, psi = _validate_family(
        generators,
        psi0,
    )

    u = unitary(q, ops)
    psi_q = u @ psi

    cs = left_generators(q, ops)

    cpsi = np.stack(
        [c @ psi_q for c in cs],
        axis=0,
    )

    mean = cpsi @ psi_q.conj()

    centered = (
        cpsi
        - mean[:, None] * psi_q[None, :]
    )

    tangents = -1j * centered

    gram = tangents @ tangents.conj().T

    metric = np.real(gram)

    return 0.5 * (metric + metric.T)


# ---------------------------------------------------------------------------
# V7.4 data import
# ---------------------------------------------------------------------------

def load_v74_npz(
    path: str,
) -> tuple[Array, Array, Array]:
    """Load explicitly exported R,G,H arrays.

    This function does not execute or edit the V7.4 master.
    """

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        missing = {"R", "G", "H"}.difference(data.files)

        if missing:
            raise ValueError(
                f"NPZ is missing required arrays: {sorted(missing)}"
            )

        return tuple(
            np.asarray(data[key])
            for key in ("R", "G", "H")
        )  # type: ignore[return-value]
