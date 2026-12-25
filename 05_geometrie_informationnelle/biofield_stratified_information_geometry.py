#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
biofield_stratified_information_geometry.py
===========================================

BIOFIELD MODEL
Stratified Information Geometry — first mathematical scaffold

Purpose
-------
Represent distinct configuration domains (strata) with their own dimensions
and statistical Fisher metrics. Compute local information-geometric volume
densities, weighted volumes within each stratum, and Fisher-Rao distances
between categorical distributions.

Important limits
----------------
- This module is a mathematical prototype, not a validated measure of
  consciousness, presence, memory, or unconscious processing.
- A stratum's volume is meaningful only relative to its parameterization,
  probability model, and integration weights.
- Volumes from strata of different dimensions are reported separately.
  They are NOT added into a global volume.
- A Fisher metric is constructed from a specified family of probability
  distributions. It does not identify "enfouissement" by itself.
- The synthetic demonstration is illustrative and is not biological data.

Dependencies
------------
Python 3.10+
NumPy

Core convention
---------------
For categorical probabilities p_k(theta), with parameter coordinates
theta = (theta^1, ..., theta^d), the Fisher information metric is

    G_ij(theta) = sum_k [1 / p_k(theta)]
                         (dp_k/dtheta^i)(dp_k/dtheta^j).

The local Riemannian volume density is sqrt(det(G)), provided G is positive
definite. The volume over one stratum is approximated by quadrature:

    V_stratum ~= sum_a w_a * sqrt(det(G(theta_a))).

Here w_a is a coordinate-space quadrature weight, not a probability weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


class GeometryError(ValueError):
    """Raised when a geometric object is malformed or not identifiable."""


def _as_float_array(
    value: Any,
    *,
    name: str,
    ndim: int | None = None,
) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if ndim is not None and array.ndim != ndim:
        raise GeometryError(
            f"{name} must have {ndim} dimensions; received {array.ndim}."
        )
    if not np.all(np.isfinite(array)):
        raise GeometryError(f"{name} contains non-finite values.")
    return array


def categorical_fisher_metric(
    probabilities: Sequence[float] | np.ndarray,
    probability_jacobian: Sequence[Sequence[float]] | np.ndarray,
    *,
    probability_floor: float = 1e-14,
) -> np.ndarray:
    """
    Calculate the Fisher metric for one categorical distribution.

    Parameters
    ----------
    probabilities:
        Vector p of length K, with strictly positive entries summing to 1.
    probability_jacobian:
        Matrix J with shape (K, d), where J[k, i] = dp_k/dtheta^i.
    probability_floor:
        Numerical lower bound used to reject probabilities too close to zero.
        Values are not silently clipped.

    Returns
    -------
    G:
        Symmetric d-by-d Fisher information matrix.
    """
    p = _as_float_array(probabilities, name="probabilities", ndim=1)
    jac = _as_float_array(
        probability_jacobian,
        name="probability_jacobian",
        ndim=2,
    )

    if jac.shape[0] != p.size:
        raise GeometryError(
            "The Jacobian row count must equal the number of categories."
        )
    if jac.shape[1] < 1:
        raise GeometryError("At least one parameter dimension is required.")
    if np.any(p <= probability_floor):
        raise GeometryError(
            "All category probabilities must exceed probability_floor. "
            "Use a model with positive probabilities or revise its domain."
        )
    if not np.isclose(float(np.sum(p)), 1.0, rtol=1e-9, atol=1e-11):
        raise GeometryError("Categorical probabilities must sum to 1.")

    metric = jac.T @ (jac / p[:, None])
    return 0.5 * (metric + metric.T)


def fisher_rao_distance(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    *,
    probability_floor: float = 1e-14,
) -> float:
    """
    Fisher-Rao geodesic distance between two categorical distributions.

    For the standard categorical Fisher metric:
        d_FR(p, q) = 2 arccos(sum_k sqrt(p_k q_k)).

    The result is dimensionless. It is not a physical distance.
    """
    p_array = _as_float_array(p, name="p", ndim=1)
    q_array = _as_float_array(q, name="q", ndim=1)

    if p_array.shape != q_array.shape:
        raise GeometryError("p and q must have the same shape.")
    if np.any(p_array <= probability_floor) or np.any(
        q_array <= probability_floor
    ):
        raise GeometryError(
            "All probabilities must exceed probability_floor."
        )
    if not np.isclose(np.sum(p_array), 1.0, atol=1e-11):
        raise GeometryError("p must sum to 1.")
    if not np.isclose(np.sum(q_array), 1.0, atol=1e-11):
        raise GeometryError("q must sum to 1.")

    affinity = float(np.sum(np.sqrt(p_array * q_array)))
    affinity = float(np.clip(affinity, -1.0, 1.0))
    return float(2.0 * np.arccos(affinity))


@dataclass(frozen=True)
class StratumVolumeResult:
    """Volume and rank diagnostics for one stratum."""

    name: str
    dimension: int
    sample_count: int
    integrated_volume: float
    minimum_metric_eigenvalue: float
    maximum_metric_eigenvalue: float
    full_rank_sample_count: int
    rank_deficient_sample_count: int
    coordinate_measure: float
    volume_unit_description: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dimension": self.dimension,
            "sample_count": self.sample_count,
            "integrated_volume": self.integrated_volume,
            "minimum_metric_eigenvalue": self.minimum_metric_eigenvalue,
            "maximum_metric_eigenvalue": self.maximum_metric_eigenvalue,
            "full_rank_sample_count": self.full_rank_sample_count,
            "rank_deficient_sample_count": self.rank_deficient_sample_count,
            "coordinate_measure": self.coordinate_measure,
            "volume_unit_description": self.volume_unit_description,
        }


@dataclass
class StatisticalStratum:
    """
    A sampled statistical manifold stratum.

    Each row is one parameter-space sample. Each sample has:
      - coordinates: shape (N, d)
      - probabilities: shape (N, K)
      - jacobians: shape (N, K, d)
      - quadrature_weights: shape (N,)

    The quadrature weights approximate coordinate measure on this stratum.
    They must not be confused with probabilities over cognitive states.
    """

    name: str
    coordinates: np.ndarray
    probabilities: np.ndarray
    jacobians: np.ndarray
    quadrature_weights: np.ndarray
    coordinate_unit_description: str = "model-coordinate units"

    def __post_init__(self) -> None:
        self.coordinates = _as_float_array(
            self.coordinates, name="coordinates", ndim=2
        )
        self.probabilities = _as_float_array(
            self.probabilities, name="probabilities", ndim=2
        )
        self.jacobians = _as_float_array(
            self.jacobians, name="jacobians", ndim=3
        )
        self.quadrature_weights = _as_float_array(
            self.quadrature_weights, name="quadrature_weights", ndim=1
        )

        n, dimension = self.coordinates.shape
        if n == 0 or dimension == 0:
            raise GeometryError("A stratum must contain samples and dimensions.")
        if self.probabilities.shape[0] != n:
            raise GeometryError("Probability sample count does not match.")
        if self.jacobians.shape[0] != n:
            raise GeometryError("Jacobian sample count does not match.")
        if self.jacobians.shape[1] != self.probabilities.shape[1]:
            raise GeometryError("Jacobian category count does not match.")
        if self.jacobians.shape[2] != dimension:
            raise GeometryError("Jacobian parameter dimension does not match.")
        if self.quadrature_weights.shape[0] != n:
            raise GeometryError("Quadrature weight count does not match.")
        if np.any(self.quadrature_weights <= 0.0):
            raise GeometryError("Quadrature weights must be strictly positive.")
        if np.any(self.probabilities <= 0.0):
            raise GeometryError("All categorical probabilities must be positive.")
        if not np.allclose(
            np.sum(self.probabilities, axis=1), 1.0, rtol=1e-9, atol=1e-11
        ):
            raise GeometryError("Every probability row must sum to 1.")

    @property
    def dimension(self) -> int:
        return int(self.coordinates.shape[1])

    @property
    def sample_count(self) -> int:
        return int(self.coordinates.shape[0])

    def metric_at(self, index: int) -> np.ndarray:
        """Return the Fisher metric at one sampled parameter point."""
        return categorical_fisher_metric(
            self.probabilities[index],
            self.jacobians[index],
        )

    def metric_field(self) -> np.ndarray:
        """Return all sampled Fisher metrics, shape (N, d, d)."""
        return np.stack(
            [self.metric_at(index) for index in range(self.sample_count)],
            axis=0,
        )

    def volume_result(
        self,
        *,
        relative_rank_tolerance: float = 1e-10,
    ) -> StratumVolumeResult:
        """
        Integrate the Fisher volume density over this stratum.

        Rank-deficient points contribute zero d-dimensional Riemannian
        density in this calculation and are counted explicitly. No ridge
        regularization is silently applied.
        """
        if relative_rank_tolerance <= 0.0:
            raise GeometryError("relative_rank_tolerance must be positive.")

        metrics = self.metric_field()
        densities: List[float] = []
        all_eigenvalues: List[float] = []
        full_rank_count = 0
        deficient_count = 0

        for metric in metrics:
            eigenvalues = np.linalg.eigvalsh(metric)
            scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
            threshold = relative_rank_tolerance * scale
            all_eigenvalues.extend(float(x) for x in eigenvalues)

            if float(np.min(eigenvalues)) <= threshold:
                deficient_count += 1
                densities.append(0.0)
                continue

            full_rank_count += 1
            determinant = float(np.linalg.det(metric))
            if determinant <= 0.0:
                deficient_count += 1
                full_rank_count -= 1
                densities.append(0.0)
            else:
                densities.append(float(np.sqrt(determinant)))

        volume = float(
            np.dot(self.quadrature_weights, np.asarray(densities, dtype=float))
        )

        return StratumVolumeResult(
            name=self.name,
            dimension=self.dimension,
            sample_count=self.sample_count,
            integrated_volume=volume,
            minimum_metric_eigenvalue=float(min(all_eigenvalues)),
            maximum_metric_eigenvalue=float(max(all_eigenvalues)),
            full_rank_sample_count=full_rank_count,
            rank_deficient_sample_count=deficient_count,
            coordinate_measure=float(np.sum(self.quadrature_weights)),
            volume_unit_description=(
                f"Fisher-Rao volume over {self.dimension}-dimensional "
                f"coordinates ({self.coordinate_unit_description}); "
                "dimensionless probability geometry times coordinate measure"
            ),
        )

    def path_length(self, ordered_indices: Sequence[int]) -> float:
        """
        Approximate Fisher-metric length along an ordered sampled path.

        Uses the average of endpoint metrics on each segment:
            ds^2 ~= delta_theta.T @ ((G_i + G_j)/2) @ delta_theta.

        The points must belong to this same stratum.
        """
        indices = [int(i) for i in ordered_indices]
        if len(indices) < 2:
            return 0.0
        if any(i < 0 or i >= self.sample_count for i in indices):
            raise GeometryError("Path index is outside the sample range.")

        metrics = self.metric_field()
        total = 0.0

        for left, right in zip(indices[:-1], indices[1:]):
            delta = self.coordinates[right] - self.coordinates[left]
            midpoint_metric = 0.5 * (metrics[left] + metrics[right])
            squared_length = float(delta @ midpoint_metric @ delta)
            total += float(np.sqrt(max(squared_length, 0.0)))

        return total


def softmax_linear_model(
    coordinates: np.ndarray,
    logits_matrix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate probabilities and exact Jacobians for a linear-softmax model.

    logits(theta) = A @ theta
    p = softmax(logits)

    Returns:
        probabilities: (N, K)
        jacobians: (N, K, d)

    This helper is intended for synthetic demonstrations and controlled
    statistical models. It does not prescribe a cognitive interpretation.
    """
    theta = _as_float_array(coordinates, name="coordinates", ndim=2)
    matrix = _as_float_array(logits_matrix, name="logits_matrix", ndim=2)

    if matrix.shape[1] != theta.shape[1]:
        raise GeometryError("logits_matrix columns must match coordinate dimension.")

    logits = theta @ matrix.T
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(logits)
    probabilities = exponentials / np.sum(
        exponentials, axis=1, keepdims=True
    )

    n, categories = probabilities.shape
    dimension = theta.shape[1]
    jacobians = np.empty((n, categories, dimension), dtype=float)

    for sample_index in range(n):
        p = probabilities[sample_index]
        mean_feature = p @ matrix
        jacobians[sample_index] = p[:, None] * (
            matrix - mean_feature[None, :]
        )

    return probabilities, jacobians


def make_synthetic_stratum_1d(
    *,
    name: str,
    lower: float,
    upper: float,
    intervals: int,
    logits_matrix: np.ndarray,
) -> StatisticalStratum:
    """Create a one-dimensional synthetic stratum using midpoint quadrature."""
    if intervals < 1 or upper <= lower:
        raise GeometryError("Invalid one-dimensional integration interval.")

    step = (upper - lower) / intervals
    centers = lower + (np.arange(intervals, dtype=float) + 0.5) * step
    coordinates = centers[:, None]
    probabilities, jacobians = softmax_linear_model(
        coordinates, logits_matrix
    )

    return StatisticalStratum(
        name=name,
        coordinates=coordinates,
        probabilities=probabilities,
        jacobians=jacobians,
        quadrature_weights=np.full(intervals, step, dtype=float),
        coordinate_unit_description="synthetic 1D coordinate",
    )


def make_synthetic_stratum_2d(
    *,
    name: str,
    lower: Tuple[float, float],
    upper: Tuple[float, float],
    intervals: Tuple[int, int],
    logits_matrix: np.ndarray,
) -> StatisticalStratum:
    """Create a two-dimensional synthetic stratum using midpoint quadrature."""
    nx, ny = int(intervals[0]), int(intervals[1])
    if nx < 1 or ny < 1:
        raise GeometryError("Both grid interval counts must be positive.")
    if upper[0] <= lower[0] or upper[1] <= lower[1]:
        raise GeometryError("Invalid two-dimensional integration bounds.")

    dx = (upper[0] - lower[0]) / nx
    dy = (upper[1] - lower[1]) / ny

    x = lower[0] + (np.arange(nx, dtype=float) + 0.5) * dx
    y = lower[1] + (np.arange(ny, dtype=float) + 0.5) * dy
    xx, yy = np.meshgrid(x, y, indexing="ij")
    coordinates = np.column_stack((xx.ravel(), yy.ravel()))

    probabilities, jacobians = softmax_linear_model(
        coordinates, logits_matrix
    )

    return StatisticalStratum(
        name=name,
        coordinates=coordinates,
        probabilities=probabilities,
        jacobians=jacobians,
        quadrature_weights=np.full(nx * ny, dx * dy, dtype=float),
        coordinate_unit_description="synthetic 2D coordinate area",
    )


def compare_strata_without_adding_volumes(
    strata: Iterable[StatisticalStratum],
) -> Dict[str, Any]:
    """
    Produce a dimension-aware report.

    Deliberately does not sum volumes across strata. Such a sum would require
    an explicit, mathematically justified common measure or aggregation map.
    """
    results = [stratum.volume_result().as_dict() for stratum in strata]
    dimensions: Dict[int, List[str]] = {}

    for result in results:
        dimensions.setdefault(int(result["dimension"]), []).append(
            str(result["name"])
        )

    return {
        "strata": results,
        "dimension_groups": {
            str(dimension): names
            for dimension, names in sorted(dimensions.items())
        },
        "global_volume": None,
        "global_volume_status": (
            "NOT COMPUTED: volumes from different strata are kept separate. "
            "A common measure or explicit aggregation map is required."
        ),
    }


def synthetic_demo() -> Dict[str, Any]:
    """
    Run a transparent synthetic example with one 1D and one 2D stratum.

    The two volumes are intentionally not added together.
    """
    one_dimensional = make_synthetic_stratum_1d(
        name="synthetic_constrained_regime",
        lower=-1.0,
        upper=1.0,
        intervals=200,
        logits_matrix=np.array(
            [
                [0.0],
                [1.0],
                [-1.0],
            ],
            dtype=float,
        ),
    )

    two_dimensional = make_synthetic_stratum_2d(
        name="synthetic_expanded_regime",
        lower=(-1.0, -1.0),
        upper=(1.0, 1.0),
        intervals=(60, 60),
        logits_matrix=np.array(
            [
                [0.0, 0.0],
                [1.0, 0.2],
                [0.1, 1.1],
                [-0.8, -0.5],
            ],
            dtype=float,
        ),
    )

    p_start = one_dimensional.probabilities[0]
    p_end = one_dimensional.probabilities[-1]

    report = compare_strata_without_adding_volumes(
        [one_dimensional, two_dimensional]
    )
    report["synthetic_fisher_rao_endpoint_distance"] = fisher_rao_distance(
        p_start, p_end
    )
    report["synthetic_note"] = (
        "Illustrative probability models only; no biological or cognitive "
        "data are used."
    )
    return report


def main() -> None:
    report = synthetic_demo()

    print("=" * 72)
    print("BIOFIELD — STRATIFIED INFORMATION GEOMETRY")
    print("=" * 72)

    for result in report["strata"]:
        print(f"\nStratum: {result['name']}")
        print(f"  Dimension: {result['dimension']}")
        print(f"  Samples: {result['sample_count']}")
        print(f"  Fisher volume: {result['integrated_volume']:.12g}")
        print(
            "  Full-rank samples: "
            f"{result['full_rank_sample_count']}"
        )
        print(
            "  Rank-deficient samples: "
            f"{result['rank_deficient_sample_count']}"
        )
        print(
            "  Coordinate measure: "
            f"{result['coordinate_measure']:.12g}"
        )

    print("\nFisher-Rao distance between 1D endpoint distributions:")
    print(
        "  "
        f"{report['synthetic_fisher_rao_endpoint_distance']:.12g}"
    )
    print("\nGlobal volume:")
    print(f"  {report['global_volume_status']}")
    print(f"\nNote: {report['synthetic_note']}")


if __name__ == "__main__":
    main()
