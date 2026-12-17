"""Numerical and dimensional audits for the independent QPsi bridge."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable
import json
import numpy as np

from qpsi_bridge import fubini_study_metric, state, unitary


@dataclass(frozen=True)
class EnergyCalibration:
    """Explicit energy-density calibration; no watts-to-volume conversion is assumed."""
    joules_per_geometric_volume: float
    calibration_id: str
    source_description: str

    def __post_init__(self) -> None:
        if not np.isfinite(self.joules_per_geometric_volume) or self.joules_per_geometric_volume < 0:
            raise ValueError("energy density must be finite and non-negative")
        if not self.calibration_id.strip() or not self.source_description.strip():
            raise ValueError("calibration_id and source_description are required")


def audit_point(q: np.ndarray, generators: tuple[np.ndarray, ...], psi0: np.ndarray,
                *, rank_rtol: float = 1e-10, psd_atol: float = 1e-10) -> dict:
    u = unitary(q, generators)
    psi = state(q, generators, psi0)
    metric = fubini_study_metric(q, generators, psi0)
    eigenvalues = np.linalg.eigvalsh(metric)
    scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    rank = int(np.count_nonzero(eigenvalues > rank_rtol * scale))
    return {
        "unitarity_residual_fro": float(np.linalg.norm(u.conj().T @ u - np.eye(u.shape[0]), ord="fro")),
        "state_norm": float(np.linalg.norm(psi)),
        "metric_symmetry_residual_fro": float(np.linalg.norm(metric - metric.T, ord="fro")),
        "metric_eigenvalues": eigenvalues.tolist(),
        "metric_min_eigenvalue": float(np.min(eigenvalues)),
        "metric_rank": rank,
        "metric_dimension": int(metric.shape[0]),
        "metric_psd_within_tolerance": bool(np.min(eigenvalues) >= -psd_atol * scale),
        "metric_positive_definite": bool(rank == metric.shape[0]),
        "volume_density_sqrt_det": float(np.sqrt(max(float(np.linalg.det(metric)), 0.0)))
            if np.min(eigenvalues) >= -psd_atol * scale else None,
    }


def integrate_geometric_volume(generators: tuple[np.ndarray, ...], psi0: np.ndarray,
                               lower: np.ndarray, upper: np.ndarray, *,
                               samples: int = 20000, seed: int = 20261216,
                               rank_rtol: float = 1e-10) -> dict:
    """Uniform Monte Carlo integral over a finite box; reports sampling SE."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    d = len(generators)
    if lower.shape != (d,) or upper.shape != (d,) or np.any(upper <= lower):
        raise ValueError("lower/upper must define a nonempty finite box per coordinate")
    if samples < 2:
        raise ValueError("samples must be >= 2")
    rng = np.random.default_rng(seed)
    points = rng.uniform(lower, upper, size=(samples, d))
    densities = np.empty(samples, dtype=float)
    ranks = np.empty(samples, dtype=int)
    min_eigs = np.empty(samples, dtype=float)
    for i, q in enumerate(points):
        result = audit_point(q, generators, psi0, rank_rtol=rank_rtol)
        ranks[i] = result["metric_rank"]
        min_eigs[i] = result["metric_min_eigenvalue"]
        density = result["volume_density_sqrt_det"]
        densities[i] = np.nan if density is None else density
    if not np.all(np.isfinite(densities)):
        raise ArithmeticError("metric failed PSD audit at one or more integration samples")
    box_volume = float(np.prod(upper - lower))
    mean_density = float(np.mean(densities))
    standard_error = float(np.std(densities, ddof=1) / np.sqrt(samples) * box_volume)
    return {
        "method": "uniform_monte_carlo",
        "samples": int(samples),
        "seed": int(seed),
        "domain_lower": lower.tolist(),
        "domain_upper": upper.tolist(),
        "coordinate_dimension": d,
        "box_coordinate_volume": box_volume,
        "geometric_volume_estimate": mean_density * box_volume,
        "monte_carlo_standard_error": standard_error,
        "metric_rank_min": int(np.min(ranks)),
        "metric_rank_max": int(np.max(ranks)),
        "metric_min_eigenvalue_sampled": float(np.min(min_eigs)),
        "rank_full_at_every_sample": bool(np.all(ranks == d)),
        "interpretation": "Geometric volume in the declared coordinate convention; not energy or consciousness measure.",
    }


def integrate_energy_density(volume_result: dict, calibration: EnergyCalibration) -> dict:
    """Apply an independently supplied J/geometric-volume calibration."""
    volume = float(volume_result["geometric_volume_estimate"])
    energy = volume * calibration.joules_per_geometric_volume
    return {
        "energy_joules": energy,
        "calibration": asdict(calibration),
        "status": "calibrated_model_output_not_independent_physical_validation",
    }


def electrical_power(voltage_volts: np.ndarray, current_amperes: np.ndarray) -> np.ndarray:
    """Instantaneous signed electrical power P=V*I; not metabolic power by default."""
    v = np.asarray(voltage_volts, dtype=float)
    i = np.asarray(current_amperes, dtype=float)
    if v.shape != i.shape or not np.all(np.isfinite(v)) or not np.all(np.isfinite(i)):
        raise ValueError("voltage and current must be finite arrays with identical shapes")
    return v * i


def integrate_power(power_watts: np.ndarray, time_seconds: np.ndarray) -> float:
    """Integrate sampled power over time using trapezoidal integration."""
    p = np.asarray(power_watts, dtype=float)
    t = np.asarray(time_seconds, dtype=float)
    if p.ndim != 1 or t.shape != p.shape or p.size < 2:
        raise ValueError("power and time must be matching one-dimensional arrays of length >=2")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("samples must be finite and time strictly increasing")
    return float(np.trapezoid(p, t))


def write_json_report(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
