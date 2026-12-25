
"""Numerical and dimensional audits for the independent QPsi bridge.

This module audits:
- Unitary evolution and state normalization.
- Fubini–Study metric symmetry, rank and positive semidefiniteness.
- Monte Carlo integration of geometric volume over finite coordinate boxes.
- Explicit energy-density calibration.
- Signed electrical power and time integration.

No physical energy interpretation is inferred without an explicit calibration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import json
import os
import stat
import tempfile

import numpy as np

from qpsi_bridge import fubini_study_metric, state, unitary


Array = np.ndarray


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _finite_nonnegative(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be a finite non-negative number"
        ) from exc

    if not np.isfinite(result) or result < 0:
        raise ValueError(
            f"{name} must be finite and non-negative"
        )

    return result


def _relative_tolerance(value: float, name: str) -> float:
    result = _finite_nonnegative(value, name)

    if result > 1.0:
        raise ValueError(f"{name} must not exceed 1")

    return result


def _real_array(value: Any, name: str) -> Array:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc

    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real values")

    try:
        result = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numeric values") from exc

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite values")

    return result


def _positive_integer(value: int, name: str, minimum: int = 1) -> int:
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer >= {minimum}"
        )

    return int(value)


def _volume_density_from_eigenvalues(
    eigenvalues: Array,
    *,
    psd_atol: float,
) -> float | None:
    """Compute sqrt(det(g) after an explicit PSD check.

    Small negative eigenvalues within the declared PSD tolerance are
    treated as numerical zero. Materially negative eigenvalues invalidate
    the volume density.
    """

    eigenvalues = np.asarray(eigenvalues, dtype=float)

    if eigenvalues.ndim != 1 or not np.all(np.isfinite(eigenvalues)):
        raise ArithmeticError(
            "metric eigenvalues must be a finite one-dimensional array"
        )

    spectral_scale = max(
        float(np.max(np.abs(eigenvalues))) if eigenvalues.size else 0.0,
        1.0,
    )

    minimum = (
        float(np.min(eigenvalues))
        if eigenvalues.size
        else 0.0
    )

    if minimum < -psd_atol * spectral_scale:
        return None

    # A tolerated negative eigenvalue represents numerical zero.
    clipped = np.maximum(eigenvalues, 0.0)

    if np.any(clipped == 0.0):
        return 0.0

    log_density = 0.5 * float(np.sum(np.log(clipped)))

    if not np.isfinite(log_density):
        raise ArithmeticError(
            "non-finite logarithmic volume density"
        )

    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            density = float(np.exp(log_density))
    except (OverflowError, FloatingPointError) as exc:
        raise ArithmeticError(
            "geometric volume density overflow"
        ) from exc

    if not np.isfinite(density):
        raise ArithmeticError(
            "geometric volume density is non-finite"
        )

    return density


# ---------------------------------------------------------------------------
# Explicit energy calibration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnergyCalibration:
    """Explicit energy-density calibration.

    No watts-to-volume or geometric-to-physical conversion is assumed.
    """

    joules_per_geometric_volume: float
    calibration_id: str
    source_description: str

    def __post_init__(self) -> None:
        density = _finite_nonnegative(
            self.joules_per_geometric_volume,
            "joules_per_geometric_volume",
        )

        if not isinstance(self.calibration_id, str):
            raise ValueError("calibration_id must be a string")

        if not isinstance(self.source_description, str):
            raise ValueError("source_description must be a string")

        if not self.calibration_id.strip():
            raise ValueError("calibration_id is required")

        if not self.source_description.strip():
            raise ValueError("source_description is required")

        object.__setattr__(
            self,
            "joules_per_geometric_volume",
            density,
        )


# ---------------------------------------------------------------------------
# Pointwise geometric audit
# ---------------------------------------------------------------------------

def audit_point(
    q: Array,
    generators: tuple[Array, ...],
    psi0: Array,
    *,
    rank_rtol: float = 1e-10,
    psd_atol: float = 1e-10,
) -> dict:
    """Audit the induced metric at one coordinate point."""

    rank_rtol = _relative_tolerance(
        rank_rtol,
        "rank_rtol",
    )

    psd_atol = _finite_nonnegative(
        psd_atol,
        "psd_atol",
    )

    ops = tuple(generators)

    if not ops:
        raise ValueError("at least one generator is required")

    u = unitary(q, ops)

    psi = state(q, ops, psi0)

    metric = np.asarray(
        fubini_study_metric(q, ops, psi0),
        dtype=float,
    )

    if metric.ndim != 2 or metric.shape[0] != metric.shape[1]:
        raise ArithmeticError(
            "Fubini–Study metric must be square"
        )

    if not np.all(np.isfinite(metric)):
        raise ArithmeticError(
            "Fubini–Study metric contains non-finite values"
        )

    metric_symmetry_residual = float(
        np.linalg.norm(
            metric - metric.T,
            ord="fro",
        )
    )

    eigenvalues = np.linalg.eigvalsh(metric)

    if not np.all(np.isfinite(eigenvalues)):
        raise ArithmeticError(
            "metric eigendecomposition produced non-finite values"
        )

    absolute_spectral_scale = float(
        np.max(np.abs(eigenvalues))
    ) if eigenvalues.size else 0.0

    psd_scale = max(
        absolute_spectral_scale,
        1.0,
    )

    if absolute_spectral_scale == 0.0:
        rank = 0
    else:
        rank_threshold = rank_rtol * absolute_spectral_scale

        rank = int(
            np.count_nonzero(
                eigenvalues > rank_threshold
            )
        )

    minimum_eigenvalue = (
        float(np.min(eigenvalues))
        if eigenvalues.size
        else 0.0
    )

    psd_valid = bool(
        minimum_eigenvalue >= -psd_atol * psd_scale
    )

    volume_density = _volume_density_from_eigenvalues(
        eigenvalues,
        psd_atol=psd_atol,
    )

    return {
        "unitarity_residual_fro": float(
            np.linalg.norm(
                u.conj().T @ u - np.eye(u.shape[0]),
                ord="fro",
            )
        ),
        "state_norm": float(np.linalg.norm(psi)),
        "metric_symmetry_residual_fro": metric_symmetry_residual,
        "metric_eigenvalues": eigenvalues.tolist(),
        "metric_min_eigenvalue": minimum_eigenvalue,
        "metric_rank": rank,
        "metric_dimension": int(metric.shape[0]),
        "metric_psd_within_tolerance": psd_valid,
        "metric_positive_definite": bool(
            psd_valid and rank == metric.shape[0]
        ),
        "volume_density_sqrt_det": volume_density,
        "rank_relative_tolerance": rank_rtol,
        "psd_absolute_tolerance": psd_atol,
    }


# ---------------------------------------------------------------------------
# Geometric volume integration
# ---------------------------------------------------------------------------

def integrate_geometric_volume(
    generators: tuple[Array, ...],
    psi0: Array,
    lower: Array,
    upper: Array,
    *,
    samples: int = 20000,
    seed: int = 20261216,
    rank_rtol: float = 1e-10,
    psd_atol: float = 1e-10,
) -> dict:
    """Uniform Monte Carlo integral over a finite coordinate box.

    The returned standard error estimates sampling uncertainty only.
    It does not include model uncertainty or systematic numerical error.
    """

    rank_rtol = _relative_tolerance(
        rank_rtol,
        "rank_rtol",
    )

    psd_atol = _finite_nonnegative(
        psd_atol,
        "psd_atol",
    )

    samples = _positive_integer(
        samples,
        "samples",
        minimum=2,
    )

    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.bool_))
    ):
        raise ValueError("seed must be an integer")

    seed = int(seed)

    if seed < 0:
        raise ValueError("seed must be non-negative")

    ops = tuple(generators)

    if not ops:
        raise ValueError("at least one generator is required")

    d = len(ops)

    lower = _real_array(lower, "lower")
    upper = _real_array(upper, "upper")

    if lower.shape != (d,) or upper.shape != (d,):
        raise ValueError(
            "lower and upper must have one coordinate per generator"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        widths = upper - lower

    if not np.all(np.isfinite(widths)):
        raise ValueError(
            "coordinate box widths must be finite"
        )

    if np.any(widths <= 0):
        raise ValueError(
            "upper must be strictly greater than lower in every coordinate"
        )

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        box_volume = float(np.prod(widths, dtype=np.float64))

    if not np.isfinite(box_volume) or box_volume <= 0:
        raise ArithmeticError(
            "coordinate box volume is non-finite or non-positive"
        )

    rng = np.random.default_rng(seed)

    points = rng.uniform(
        lower,
        upper,
        size=(samples, d),
    )

    densities = np.empty(samples, dtype=float)
    ranks = np.empty(samples, dtype=int)
    min_eigs = np.empty(samples, dtype=float)

    for index, q in enumerate(points):
        result = audit_point(
            q,
            ops,
            psi0,
            rank_rtol=rank_rtol,
            psd_atol=psd_atol,
        )

        ranks[index] = result["metric_rank"]

        min_eigs[index] = result["metric_min_eigenvalue"]

        density = result["volume_density_sqrt_det"]

        if density is None:
            raise ArithmeticError(
                "metric failed PSD audit at integration sample "
                f"{index}; minimum eigenvalue="
                f"{min_eigs[index]:.6e}"
            )

        densities[index] = density

    if (
        not np.all(np.isfinite(densities))
        or not np.all(np.isfinite(min_eigs))
    ):
        raise ArithmeticError(
            "non-finite values encountered during volume integration"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        mean_density = float(np.mean(densities))

        standard_error_density = float(
            np.std(
                densities,
                ddof=1,
            ) / np.sqrt(samples)
        )

        volume_estimate = mean_density * box_volume

        standard_error = (
            standard_error_density * box_volume
        )

    if (
        not np.isfinite(mean_density)
        or not np.isfinite(standard_error_density)
        or not np.isfinite(volume_estimate)
        or not np.isfinite(standard_error)
    ):
        raise ArithmeticError(
            "volume estimate or sampling error overflowed"
        )

    return {
        "method": "uniform_monte_carlo",
        "samples": samples,
        "seed": seed,
        "domain_lower": lower.tolist(),
        "domain_upper": upper.tolist(),
        "coordinate_dimension": d,
        "box_coordinate_volume": box_volume,
        "mean_volume_density": mean_density,
        "geometric_volume_estimate": volume_estimate,
        "monte_carlo_standard_error": standard_error,
        "metric_rank_min": int(np.min(ranks)),
        "metric_rank_max": int(np.max(ranks)),
        "metric_min_eigenvalue_sampled": float(
            np.min(min_eigs)
        ),
        "rank_full_at_every_sample": bool(
            np.all(ranks == d)
        ),
        "rank_relative_tolerance": rank_rtol,
        "psd_absolute_tolerance": psd_atol,
        "interpretation": (
            "Geometric volume in the declared coordinate convention; "
            "not energy or consciousness measure."
        ),
    }


# ---------------------------------------------------------------------------
# Energy calibration
# ---------------------------------------------------------------------------

def integrate_energy_density(
    volume_result: dict,
    calibration: EnergyCalibration,
) -> dict:
    """Apply an independently supplied J/geometric-volume calibration."""

    if not isinstance(volume_result, dict):
        raise ValueError("volume_result must be a dictionary")

    if not isinstance(calibration, EnergyCalibration):
        raise ValueError(
            "calibration must be an EnergyCalibration instance"
        )

    if "geometric_volume_estimate" not in volume_result:
        raise ValueError(
            "volume_result is missing geometric_volume_estimate"
        )

    volume = _finite_nonnegative(
        volume_result["geometric_volume_estimate"],
        "geometric_volume_estimate",
    )

    with np.errstate(over="ignore", invalid="ignore"):
        energy = (
            volume
            * calibration.joules_per_geometric_volume
        )

    if not np.isfinite(energy):
        raise ArithmeticError(
            "calibrated energy overflowed"
        )

    return {
        "energy_joules": float(energy),
        "calibration": asdict(calibration),
        "status": (
            "calibrated_model_output_not_independent_physical_validation"
        ),
    }


# ---------------------------------------------------------------------------
# Electrical power
# ---------------------------------------------------------------------------

def electrical_power(
    voltage_volts: Array,
    current_amperes: Array,
) -> Array:
    """Instantaneous signed electrical power P=V*I.

    This is not metabolic power by default.
    """

    voltage = _real_array(
        voltage_volts,
        "voltage_volts",
    )

    current = _real_array(
        current_amperes,
        "current_amperes",
    )

    if voltage.shape != current.shape:
        raise ValueError(
            "voltage and current must have identical shapes"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        power = voltage * current

    if not np.all(np.isfinite(power)):
        raise ArithmeticError(
            "electrical power calculation produced non-finite values"
        )

    return power


# ---------------------------------------------------------------------------
# Electrical energy integration
# ---------------------------------------------------------------------------

def integrate_power(
    power_watts: Array,
    time_seconds: Array,
) -> float:
    """Integrate sampled signed power over time.

    Uses trapezoidal integration. Time must be strictly increasing.
    """

    power = _real_array(
        power_watts,
        "power_watts",
    )

    time = _real_array(
        time_seconds,
        "time_seconds",
    )

    if power.ndim != 1 or time.ndim != 1:
        raise ValueError(
            "power and time must be one-dimensional arrays"
        )

    if power.shape != time.shape or power.size < 2:
        raise ValueError(
            "power and time must be matching arrays of length >= 2"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        time_steps = np.diff(time)

    if not np.all(np.isfinite(time_steps)):
        raise ValueError(
            "time differences must be finite"
        )

    if np.any(time_steps <= 0):
        raise ValueError(
            "time must be strictly increasing"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        if hasattr(np, "trapezoid"):
            result = np.trapezoid(power, time)
        else:
            result = np.trapz(power, time)

    result = float(result)

    if not np.isfinite(result):
        raise ArithmeticError(
            "power integration produced a non-finite result"
        )

    return result


# ---------------------------------------------------------------------------
# JSON report serialization
# ---------------------------------------------------------------------------

def write_json_report(
    path: str,
    payload: dict,
) -> None:
    """Atomically write a strict JSON report.

    Serialization is completed before the destination is touched.
    The serialized report is written to a temporary file in the same
    directory and then installed with os.replace(), which is atomic
    on the same filesystem.

    Existing destination permissions are preserved. If serialization
    or temporary-file writing fails, the existing destination remains
    unchanged.
    """

    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a nonempty string")

    if not isinstance(payload, dict):
        raise ValueError("payload must be a dictionary")

    # Stage 1: serialize completely in memory. This rejects unsupported
    # objects, NaN and Infinity before the destination can be modified.
    try:
        serialized = json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(
            f"JSON report could not be serialized: {exc}"
        ) from exc

    target_path = os.path.abspath(path)
    target_directory = os.path.dirname(target_path)
    target_name = os.path.basename(target_path)

    if not target_name:
        raise ValueError("path must identify a file")

    # Preserve the permission bits of an existing regular destination.
    # A missing destination retains the secure permissions of mkstemp.
    existing_mode = None

    try:
        existing_stat = os.stat(target_path)
    except FileNotFoundError:
        pass
    except OSError:
        raise
    else:
        if stat.S_ISREG(existing_stat.st_mode):
            existing_mode = stat.S_IMODE(existing_stat.st_mode)

    temporary_path = None
    file_descriptor = None

    try:
        # Stage 2: create the temporary file in the destination directory.
        # This ensures os.replace() does not cross filesystem boundaries.
        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{target_name}.",
            suffix=".tmp",
            dir=target_directory,
            text=True,
        )

        with os.fdopen(
            file_descriptor,
            "w",
            encoding="utf-8",
            newline="\n",
        ) as handle:
            file_descriptor = None
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())

        if existing_mode is not None:
            os.chmod(temporary_path, existing_mode)

        # Stage 3: atomically replace the destination.
        os.replace(temporary_path, target_path)
        temporary_path = None

    except OSError:
        raise

    finally:
        if file_descriptor is not None:
            try:
                os.close(file_descriptor)
            except OSError:
                pass

        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            except OSError:
                pass
