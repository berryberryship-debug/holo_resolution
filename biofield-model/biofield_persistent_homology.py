#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
biofield_persistent_homology.py
================================

BIOFIELD MODEL — MULTISCALE PERSISTENT HOMOLOGY

Purpose
-------
A standalone, synthetic implementation of Vietoris–Rips persistent homology
for two independently represented strata:

    1. a one-dimensional constrained regime;
    2. a two-dimensional expanded regime.

The implementation computes persistence intervals for:
    H0 : connected components;
    H1 : loops / one-dimensional holes.

The two strata are deliberately kept separate. Their Betti numbers and
persistence intervals are not added together.

Method
------
A Vietoris–Rips filtration is built from Euclidean distances. Vertices,
edges, and triangles are included up to a declared maximum filtration scale.
Boundary-matrix reduction is performed over the field F2.

This is an illustrative computational topology module. It does not infer
biological structures, consciousness, memory, or phenomenological properties.

Dependencies
------------
NumPy only.

Run
---
    python biofield_persistent_homology.py
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np


class PersistentHomologyError(ValueError):
    """Raised when input data or filtration parameters are invalid."""


Simplex = Tuple[int, ...]


@dataclass(frozen=True)
class PersistenceInterval:
    dimension: int
    birth: float
    death: float
    essential: bool

    @property
    def lifetime(self) -> float:
        if self.essential:
            return float("inf")
        return max(0.0, self.death - self.birth)

    def __str__(self) -> str:
        death = "infinity*" if self.essential else f"{self.death:.8f}"
        return (
            f"birth={self.birth:.8f}, "
            f"death={death}, "
            f"lifetime={self.lifetime:.8f}"
        )

    def __repr__(self) -> str:
        return (
            f"PersistenceInterval(dimension={self.dimension}, "
            f"birth={self.birth!r}, death={self.death!r}, "
            f"essential={self.essential!r})"
        )


@dataclass(frozen=True)
class StratumPersistenceResult:
    name: str
    embedding_dimension: int
    point_count: int
    maximum_scale: float
    intervals_h0: Tuple[PersistenceInterval, ...]
    intervals_h1: Tuple[PersistenceInterval, ...]

    @property
    def finite_h0_count(self) -> int:
        return sum(not item.essential for item in self.intervals_h0)

    @property
    def essential_h0_count(self) -> int:
        return sum(item.essential for item in self.intervals_h0)

    @property
    def finite_h1_count(self) -> int:
        return sum(not item.essential for item in self.intervals_h1)

    @property
    def essential_h1_count(self) -> int:
        return sum(item.essential for item in self.intervals_h1)

    def betti_at(self, scale: float) -> Tuple[int, int]:
        """Return (b0, b1) evaluated at a given filtration scale."""
        b0 = sum(
            1 for item in self.intervals_h0
            if item.birth <= scale < item.death
        )
        b1 = sum(
            1 for item in self.intervals_h1
            if item.birth <= scale < item.death
        )
        return b0, b1


def _as_point_cloud(points: np.ndarray, name: str) -> np.ndarray:
    """Validate a finite two-dimensional point-cloud array."""
    array = np.asarray(points, dtype=float)

    if array.ndim != 2:
        raise PersistentHomologyError(
            f"{name}: points must be a 2D array; received ndim={array.ndim}."
        )
    if array.shape[0] < 3:
        raise PersistentHomologyError(
            f"{name}: at least three points are required."
        )
    if array.shape[1] < 1:
        raise PersistentHomologyError(
            f"{name}: at least one coordinate dimension is required."
        )
    if not np.all(np.isfinite(array)):
        raise PersistentHomologyError(
            f"{name}: point coordinates must all be finite."
        )

    return array


def pairwise_euclidean_distances(
    points: np.ndarray,
    name: str = "point cloud",
) -> np.ndarray:
    """Return the symmetric pairwise Euclidean distance matrix."""
    cloud = _as_point_cloud(points, name)
    differences = cloud[:, None, :] - cloud[None, :, :]
    squared = np.einsum("ijk,ijk->ij", differences, differences)
    distances = np.sqrt(np.maximum(squared, 0.0))
    np.fill_diagonal(distances, 0.0)
    return distances


def _build_vietoris_rips_simplices(
    distances: np.ndarray,
    maximum_scale: float,
) -> List[Tuple[Simplex, int, float]]:
    """
    Build the Vietoris–Rips complex through dimension 2.

    A simplex enters at the maximum pairwise distance between its vertices.
    Sorting by filtration value, then dimension, ensures faces precede
    cofaces when filtration values are tied.
    """
    n_points = distances.shape[0]
    simplices: List[Tuple[Simplex, int, float]] = []

    for vertex in range(n_points):
        simplices.append(((vertex,), 0, 0.0))

    edge_set = set()
    for i, j in combinations(range(n_points), 2):
        scale = float(distances[i, j])
        if scale <= maximum_scale:
            simplex = (i, j)
            simplices.append((simplex, 1, scale))
            edge_set.add(simplex)

    for i, j, k in combinations(range(n_points), 3):
        if (i, j) not in edge_set:
            continue
        if (i, k) not in edge_set:
            continue
        if (j, k) not in edge_set:
            continue

        scale = float(max(
            distances[i, j],
            distances[i, k],
            distances[j, k],
        ))
        simplices.append(((i, j, k), 2, scale))

    simplices.sort(key=lambda item: (item[2], item[1], item[0]))
    return simplices


def _boundary_faces(simplex: Simplex) -> List[Simplex]:
    """Return codimension-one faces of a simplex."""
    if len(simplex) <= 1:
        return []
    return [
        simplex[:index] + simplex[index + 1:]
        for index in range(len(simplex))
    ]


def _reduce_boundary_matrix(
    simplices: Sequence[Tuple[Simplex, int, float]],
) -> Tuple[List[PersistenceInterval], List[PersistenceInterval]]:
    """
    Standard persistence reduction over F2 using sparse column sets.

    Each column is represented by the row indices whose coefficients are 1.
    Addition of columns is symmetric difference.

    A simplex creates a persistent homology class if and only if its own
    reduced boundary is empty. A simplex whose reduced boundary is non-empty
    is a killer of an existing class, not a birth, and must never be
    reported as an essential interval even when it is not itself paired.
    """
    simplex_to_index = {
        simplex: index
        for index, (simplex, _, _) in enumerate(simplices)
    }

    reduced_columns: Dict[int, set] = {}
    pivot_to_column: Dict[int, int] = {}
    paired_birth_indices = set()
    intervals: List[PersistenceInterval] = []

    for column_index, (simplex, dimension, death_scale) in enumerate(simplices):
        if dimension == 0:
            boundary = set()
        else:
            boundary = {
                simplex_to_index[face]
                for face in _boundary_faces(simplex)
            }

        while boundary:
            pivot = max(boundary)
            previous_column = pivot_to_column.get(pivot)
            if previous_column is None:
                break
            boundary.symmetric_difference_update(
                reduced_columns[previous_column]
            )

        reduced_columns[column_index] = boundary

        if boundary:
            pivot = max(boundary)
            pivot_to_column[pivot] = column_index
            paired_birth_indices.add(pivot)

            _, birth_dimension, birth_scale = simplices[pivot]
            if birth_dimension in (0, 1):
                intervals.append(
                    PersistenceInterval(
                        dimension=birth_dimension,
                        birth=float(birth_scale),
                        death=float(death_scale),
                        essential=False,
                    )
                )

    for index, (_, dimension, birth_scale) in enumerate(simplices):
        if dimension not in (0, 1):
            continue
        if reduced_columns[index]:
            # Non-empty reduced boundary: this simplex is a killer of a
            # lower-dimensional class, not a birth of a new one.
            continue
        if index in paired_birth_indices:
            continue
        intervals.append(
            PersistenceInterval(
                dimension=dimension,
                birth=float(birth_scale),
                death=float("inf"),
                essential=True,
            )
        )

    intervals_h0 = sorted(
        (item for item in intervals if item.dimension == 0),
        key=lambda item: (item.birth, item.death),
    )
    intervals_h1 = sorted(
        (item for item in intervals if item.dimension == 1),
        key=lambda item: (item.birth, item.death),
    )

    return intervals_h0, intervals_h1


def persistent_homology_vietoris_rips(
    points: np.ndarray,
    maximum_scale: float,
    name: str,
) -> StratumPersistenceResult:
    """
    Compute H0 and H1 persistence intervals for one point cloud.

    maximum_scale is expressed in the same coordinate units as points.
    The filtration is truncated at this scale; intervals still alive at
    the cutoff are reported as essential relative to the truncated complex.
    """
    cloud = _as_point_cloud(points, name)

    if not np.isfinite(maximum_scale) or maximum_scale <= 0.0:
        raise PersistentHomologyError(
            f"{name}: maximum_scale must be a finite positive number; "
            f"received {maximum_scale!r}."
        )

    distances = pairwise_euclidean_distances(cloud, name=name)
    simplices = _build_vietoris_rips_simplices(
        distances,
        float(maximum_scale),
    )

    intervals_h0, intervals_h1 = _reduce_boundary_matrix(simplices)

    return StratumPersistenceResult(
        name=name,
        embedding_dimension=int(cloud.shape[1]),
        point_count=int(cloud.shape[0]),
        maximum_scale=float(maximum_scale),
        intervals_h0=tuple(intervals_h0),
        intervals_h1=tuple(intervals_h1),
    )


def synthetic_constrained_regime(
    n_points: int = 48,
    noise: float = 0.018,
    seed: int = 20261224,
) -> np.ndarray:
    """Generate a noisy one-dimensional curve embedded in R2."""
    if n_points < 8:
        raise PersistentHomologyError("n_points must be at least 8.")
    if noise < 0.0 or not np.isfinite(noise):
        raise PersistentHomologyError("noise must be finite and nonnegative.")

    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, n_points)
    y = 0.12 * np.sin(2.0 * np.pi * x)
    points = np.column_stack((x, y))
    points += rng.normal(0.0, noise, size=points.shape)
    return points


def synthetic_expanded_regime(
    n_points: int = 64,
    noise: float = 0.012,
    seed: int = 20261225,
) -> np.ndarray:
    """Generate a noisy two-dimensional annular point cloud."""
    if n_points < 12:
        raise PersistentHomologyError("n_points must be at least 12.")
    if noise < 0.0 or not np.isfinite(noise):
        raise PersistentHomologyError("noise must be finite and nonnegative.")

    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    radii = 1.0 + rng.normal(0.0, noise, size=n_points)
    points = np.column_stack((
        radii * np.cos(angles),
        radii * np.sin(angles),
    ))
    points += rng.normal(0.0, noise * 0.35, size=points.shape)
    return points


def _format_interval(interval: PersistenceInterval) -> str:
    return str(interval)


def print_result(result: StratumPersistenceResult) -> None:
    """Print a compact, auditable summary for one stratum."""
    print(f"\nStratum: {result.name}")
    print(f"  Embedding dimension: {result.embedding_dimension}")
    print(f"  Points: {result.point_count}")
    print(f"  Maximum filtration scale: {result.maximum_scale:.8f}")

    print("  H0 — connected components:")
    print(f"    Intervals: {len(result.intervals_h0)}")
    print(f"    Finite intervals: {result.finite_h0_count}")
    print(f"    Essential at cutoff: {result.essential_h0_count}")
    for interval in result.intervals_h0[:5]:
        print(f"    {_format_interval(interval)}")
    if len(result.intervals_h0) > 5:
        print(f"    ... {len(result.intervals_h0) - 5} additional intervals")

    print("  H1 — loops:")
    print(f"    Intervals: {len(result.intervals_h1)}")
    print(f"    Finite intervals: {result.finite_h1_count}")
    print(f"    Essential at cutoff: {result.essential_h1_count}")
    for interval in result.intervals_h1[:8]:
        print(f"    {_format_interval(interval)}")
    if len(result.intervals_h1) > 8:
        print(f"    ... {len(result.intervals_h1) - 8} additional intervals")


def run_synthetic_demo() -> Tuple[
    StratumPersistenceResult,
    StratumPersistenceResult,
]:
    """Run independent H0/H1 analyses for the two synthetic strata."""
    constrained = synthetic_constrained_regime()
    expanded = synthetic_expanded_regime()

    # Scales are defined independently for each point cloud.
    # They are not a common physical or information-theoretic unit.
    constrained_result = persistent_homology_vietoris_rips(
        constrained,
        maximum_scale=0.32,
        name="synthetic_constrained_regime",
    )
    expanded_result = persistent_homology_vietoris_rips(
        expanded,
        maximum_scale=0.72,
        name="synthetic_expanded_regime",
    )

    return constrained_result, expanded_result


def main() -> None:
    print("=" * 72)
    print("BIOFIELD — MULTISCALE PERSISTENT HOMOLOGY")
    print("=" * 72)
    print("Filtration: Vietoris–Rips")
    print("Coefficient field: F2")
    print("Computed dimensions: H0 and H1")
    print("Strata are analyzed independently; no cross-stratum sum is formed.")

    constrained_result, expanded_result = run_synthetic_demo()

    print_result(constrained_result)
    print_result(expanded_result)

    print("\nInterpretation limits:")
    print("  - H0 tracks connected components and their mergers.")
    print("  - H1 tracks loops across the chosen filtration scales.")
    print("  - 'Essential at cutoff' means alive at the finite cutoff,")
    print("    not proven to persist at every possible scale.")
    print("  - The point clouds are synthetic, not biological or cognitive data.")
    print("  - Filtration scales are separate for the two strata.")
    print("  - Persistence is not a direct measure of consciousness,")
    print("    memory, enfouissement, or phenomenological presence.")


if __name__ == "__main__":
    main()
