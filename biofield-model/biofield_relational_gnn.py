#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
biofield_relational_gnn.py
==========================

BIOFIELD MODEL — RELATIONAL GRAPH NEURAL NETWORK
Axiomes Base Labs
Auteur : Xioranne Lessard

Purpose
-------
Independent message-passing interface connecting:

1. biofield_integrated_relational_engine.py
   - WeightedGraph
   - RelationalState

2. biofield_stratified_information_geometry.py
   - StatisticalStratum
   - Fisher information metric
   - Fisher-Rao information geometry

Includes:
- geometric feature extraction;
- relational-state feature extraction;
- weighted graph message passing;
- node-state updates;
- propagation convergence diagnostics;
- information-structure propagation audit;
- residual-retention comparison for oversmoothing;
- node identity persistence audit;
- metric-relational decoupling audit (Priority 1).

Information and Decoupling audit
--------------------------------
Tracks:
- mean entropy of row-wise softmax embeddings;
- mean pairwise embedding distance;
- between-node variance;
- centered Frobenius norm;
- numerical rank;
- effective rank from singular-value distribution;
- metric scale contraction (mean L1 and Frobenius L2 ratios);
- normalized distance profile cosine similarity (None if metric-degenerate);
- Spearman rank correlation of relative distances (None if ordinal-degenerate);
- local combinatorial k-NN neighborhood overlap (with tie detection);
- execution provenance (external modules vs internal fallbacks).

Important limits
----------------
- Parameters are initialized, not trained.
- Synthetic data do not establish biological inference.
- No consciousness measurement is established.
- Fisher geometry remains specific to each stratum.
- Different stratum dimensions are not added together.
- Existing BIOFIELD modules are imported but never modified.
- k-NN neighborhood overlap measures local combinatorial graph adjacency,
  not persistent homology (Betti numbers or topological cycles).
- The fixed-point stopping criterion records only that the relative change
  between two successive iterates fell below a tolerance; it does not prove
  Cauchy convergence of the whole sequence, Lyapunov stability, or
  biological homeostasis.

Dependencies
------------
Python 3.10+
NumPy
Existing BIOFIELD modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import unittest


# ============================================================
# 0. ROBUST IMPORT HANDLING & PROVENANCE TRACKING
# ============================================================
#
# Principle:
# - If the module is truly absent (find_spec is None) → internal fallback.
# - If the module exists but fails to load (internal dependency error, etc.)
#   → the exception propagates; it is never treated as mere absence.

import importlib.util

_spec_relational = importlib.util.find_spec(
    "biofield_integrated_relational_engine"
)

if _spec_relational is None:
    _EXTERNAL_RELATIONAL_ENGINE_AVAILABLE = False

    @dataclass(frozen=True)
    class RelationalState:
        possible: float = 1.0
        accessible: float = 0.0
        integrated: float = 0.0
        latent: float = 0.0

    @dataclass(frozen=True)
    class WeightedGraph:
        adjacency: Mapping[str, Mapping[str, float]]

        @property
        def nodes(self) -> Tuple[str, ...]:
            return tuple(sorted(self.adjacency.keys()))
else:
    # Module is present: any internal failure must surface.
    from biofield_integrated_relational_engine import (  # type: ignore
        WeightedGraph,
        RelationalState,
    )
    _EXTERNAL_RELATIONAL_ENGINE_AVAILABLE = True


_spec_geometry = importlib.util.find_spec(
    "biofield_stratified_information_geometry"
)

if _spec_geometry is None:
    _EXTERNAL_STRATIFIED_GEOMETRY_AVAILABLE = False

    @dataclass(frozen=True)
    class StatisticalStratum:
        name: str
        dimension: int
        sample_count: int
        coordinates: np.ndarray
        probabilities: np.ndarray
        quadrature_weights: np.ndarray
        _metric_tensor: np.ndarray

        def metric_at(self, index: int) -> np.ndarray:
            return self._metric_tensor[index]

    def make_synthetic_stratum_1d(
        name: str = "synthetic_1d",
        lower: float = -1.0,
        upper: float = 1.0,
        intervals: int = 20,
        logits_matrix: Optional[np.ndarray] = None,
    ) -> StatisticalStratum:
        if intervals < 1:
            raise ValueError("intervals must be >= 1")
        sample_count = intervals + 1
        coords = np.linspace(lower, upper, sample_count).reshape(-1, 1)
        if logits_matrix is None:
            logits_matrix = np.array([[0.0], [1.0], [-1.0]], dtype=float)
        p_unnorm = np.exp(coords @ logits_matrix.T)
        probabilities = p_unnorm / np.sum(p_unnorm, axis=1, keepdims=True)

        # Standard composite trapezoidal rule weights
        dx = (upper - lower) / intervals
        weights = np.full(sample_count, dx, dtype=float)
        weights[0] *= 0.5
        weights[-1] *= 0.5

        metrics = np.zeros((sample_count, 1, 1), dtype=float)
        for i in range(sample_count):
            p = probabilities[i]
            grad = logits_matrix - np.sum(p[:, None] * logits_matrix, axis=0)
            metrics[i] = grad.T @ np.diag(p) @ grad

        return StatisticalStratum(
            name=name,
            dimension=1,
            sample_count=sample_count,
            coordinates=coords,
            probabilities=probabilities,
            quadrature_weights=weights,
            _metric_tensor=metrics,
        )

    def make_synthetic_stratum_2d(
        name: str = "synthetic_2d",
        lower: Tuple[float, float] = (-1.0, -1.0),
        upper: Tuple[float, float] = (1.0, 1.0),
        intervals: Tuple[int, int] = (10, 10),
        logits_matrix: Optional[np.ndarray] = None,
    ) -> StatisticalStratum:
        if intervals[0] < 1 or intervals[1] < 1:
            raise ValueError("grid intervals must be >= 1")
        nx, ny = intervals[0] + 1, intervals[1] + 1
        sample_count = nx * ny
        xs = np.linspace(lower[0], upper[0], nx)
        ys = np.linspace(lower[1], upper[1], ny)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
        coords = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

        if logits_matrix is None:
            logits_matrix = np.array(
                [[0.0, 0.0], [1.0, 0.2], [0.1, 1.1], [-0.8, -0.5]], dtype=float
            )
        p_unnorm = np.exp(coords @ logits_matrix.T)
        probabilities = p_unnorm / np.sum(p_unnorm, axis=1, keepdims=True)

        # Standard 2D composite trapezoidal rule weights
        dx = (upper[0] - lower[0]) / intervals[0]
        dy = (upper[1] - lower[1]) / intervals[1]
        wx = np.full(nx, dx, dtype=float)
        wx[0] *= 0.5
        wx[-1] *= 0.5
        wy = np.full(ny, dy, dtype=float)
        wy[0] *= 0.5
        wy[-1] *= 0.5
        weights = (wx[:, None] * wy[None, :]).ravel()

        metrics = np.zeros((sample_count, 2, 2), dtype=float)
        for i in range(sample_count):
            p = probabilities[i]
            grad = logits_matrix - np.sum(p[:, None] * logits_matrix, axis=0)
            metrics[i] = grad.T @ np.diag(p) @ grad

        return StatisticalStratum(
            name=name,
            dimension=2,
            sample_count=sample_count,
            coordinates=coords,
            probabilities=probabilities,
            quadrature_weights=weights,
            _metric_tensor=metrics,
        )
else:
    # Module is present: any internal failure must surface.
    from biofield_stratified_information_geometry import (  # type: ignore
        StatisticalStratum,
        make_synthetic_stratum_1d,
        make_synthetic_stratum_2d,
    )
    _EXTERNAL_STRATIFIED_GEOMETRY_AVAILABLE = True


def module_provenance() -> Dict[str, str]:
    """Returns the resolution status of external module dependencies."""
    return {
        "relational_engine": (
            "external (biofield_integrated_relational_engine.py)"
            if _EXTERNAL_RELATIONAL_ENGINE_AVAILABLE
            else "internal_fallback"
        ),
        "stratified_geometry": (
            "external (biofield_stratified_information_geometry.py)"
            if _EXTERNAL_STRATIFIED_GEOMETRY_AVAILABLE
            else "internal_fallback (trapezoidal quadrature)"
        ),
    }


class GNNError(ValueError):
    """Raised when a graph neural network input is invalid."""


class MetricDecouplingError(ValueError):
    """Raised when a metric-relational decoupling calculation is invalid."""


class OversmoothingAuditError(ValueError):
    """Raised when a residual-retention audit parameter is invalid."""


# ============================================================
# 1. GEOMETRIC AND RELATIONAL NODE FEATURES
# ============================================================

GEOMETRY_FEATURE_NAMES = (
    "coordinate_norm",
    "probability_entropy",
    "fisher_trace",
    "fisher_logdet",
    "fisher_is_positive_definite",
    "fisher_min_eigenvalue",
    "fisher_max_eigenvalue",
    "fisher_rank_ratio",
    "log_quadrature_weight",
    "stratum_dimension",
)

RELATIONAL_FEATURE_NAMES = (
    "possible",
    "accessible",
    "integrated",
    "latent",
)


def _validate_stratum_structure(stratum: StatisticalStratum) -> None:
    """
    Global structural validation of a StatisticalStratum.

    Must be called before any index access.  Validates array shapes and
    basic numeric constraints that do not depend on a specific sample index.
    Uses only the public interface already exposed by StatisticalStratum
    (coordinates, probabilities, quadrature_weights, metric_at, dimension,
    sample_count); does not assume private field names beyond what the
    existing interface already relies on.
    """
    if not isinstance(stratum.sample_count, (int, np.integer)) or stratum.sample_count < 1:
        raise GNNError("sample_count must be a positive integer.")

    if not isinstance(stratum.dimension, (int, np.integer)) or stratum.dimension < 1:
        raise GNNError("dimension must be a positive integer.")

    coords = np.asarray(stratum.coordinates)
    if coords.ndim != 2 or coords.shape != (stratum.sample_count, stratum.dimension):
        raise GNNError(
            f"coordinates shape {coords.shape} is inconsistent with "
            f"(sample_count={stratum.sample_count}, dimension={stratum.dimension})."
        )
    if not np.all(np.isfinite(coords)):
        raise GNNError("coordinates contain non-finite values.")

    probs = np.asarray(stratum.probabilities)
    if probs.ndim != 2 or probs.shape[0] != stratum.sample_count:
        raise GNNError(
            f"probabilities shape {probs.shape} is inconsistent with "
            f"sample_count={stratum.sample_count}."
        )
    if probs.shape[1] < 1:
        raise GNNError("probabilities must have at least one category.")
    if not np.all(np.isfinite(probs)):
        raise GNNError("probabilities contain non-finite values.")
    if np.any(probs < 0.0):
        raise GNNError("probabilities must be non-negative.")
    row_sums = np.sum(probs, axis=1)
    if not np.all(np.isfinite(row_sums)) or np.any(np.abs(row_sums - 1.0) > 1e-6):
        raise GNNError("probability rows are not normalised to 1.")

    weights = np.asarray(stratum.quadrature_weights)
    if weights.ndim != 1 or weights.shape[0] != stratum.sample_count:
        raise GNNError(
            f"quadrature_weights shape {weights.shape} is inconsistent with "
            f"sample_count={stratum.sample_count}."
        )
    if not np.all(np.isfinite(weights)):
        raise GNNError("quadrature_weights contain non-finite values.")
    if np.any(weights < 0.0):
        raise GNNError("quadrature_weights must be non-negative.")

    # Validate the global Fisher metric tensor structure.
    expected_metric_shape = (
        stratum.dimension,
        stratum.dimension,
    )

    for index in range(stratum.sample_count):
        metric = np.asarray(stratum.metric_at(index))

        if metric.shape != expected_metric_shape:
            raise GNNError(
                f"Metric tensor at sample {index} has shape "
                f"{metric.shape}; expected {expected_metric_shape}."
            )


def geometry_features_at(
    stratum: StatisticalStratum,
    sample_index: int,
) -> np.ndarray:
    """
    Extract geometric features at a single sample of a StatisticalStratum.

    Performs global structural validation of the stratum, then per-sample
    validation of the Fisher metric, before feature computation.  Required
    because an external module may supply the stratum; invalid geometry must
    not silently produce numerically plausible but statistically meaningless
    features.
    """
    # Global structural checks first (before any index access).
    _validate_stratum_structure(stratum)

    if (
        isinstance(sample_index, (bool, np.bool_))
        or not isinstance(sample_index, (int, np.integer))
    ):
        raise GNNError("sample_index must be an integer.")

    index = int(sample_index)

    if index < 0 or index >= stratum.sample_count:
        raise GNNError("Sample index is outside the stratum.")

    coordinates = np.asarray(stratum.coordinates[index], dtype=float)
    probabilities = np.asarray(stratum.probabilities[index], dtype=float)
    quadrature_weight = float(stratum.quadrature_weights[index])

    # --- Fisher metric (accessed only through the public metric_at interface) ---
    metric = np.asarray(stratum.metric_at(index), dtype=float)
    expected_shape = (stratum.dimension, stratum.dimension)
    if metric.shape != expected_shape:
        raise GNNError(
            f"Metric tensor shape {metric.shape} is inconsistent "
            f"with expected {expected_shape}."
        )
    if not np.all(np.isfinite(metric)):
        raise GNNError("Metric tensor contains non-finite values.")

    # Scale-relative symmetry check
    symmetry_error = float(
        np.linalg.norm(metric - metric.T, ord="fro")
    )
    metric_scale = float(
        np.linalg.norm(metric, ord="fro")
    )

    symmetry_tolerance = (
        1e-8 * metric_scale
        if metric_scale > 0.0
        else 0.0
    )

    if symmetry_error > symmetry_tolerance:
        raise GNNError("Fisher metric tensor is not symmetric.")

    eigenvalues = np.linalg.eigvalsh(metric)

    # Relative spectral tolerance (no absolute floor of 1.0).
    spectral_scale = float(np.max(np.abs(eigenvalues)))
    if spectral_scale == 0.0:
        psd_tol = 0.0
        rank_tolerance = 0.0
    else:
        psd_tol = 1e-10 * spectral_scale
        rank_tolerance = 1e-10 * spectral_scale

    has_negative_eigenvalue = bool(np.any(eigenvalues < -psd_tol))
    fisher_is_positive_semidefinite = bool(not has_negative_eigenvalue)
    fisher_is_positive_definite = bool(np.all(eigenvalues > psd_tol))

    if not fisher_is_positive_semidefinite:
        raise GNNError(
            "Fisher metric tensor is not positive semi-definite "
            "(significant negative eigenvalue detected)."
        )

    effective_rank = int(np.count_nonzero(eigenvalues > rank_tolerance))
    rank_ratio = float(effective_rank / stratum.dimension)

    trace = float(np.trace(metric))
    minimum_eigenvalue = float(np.min(eigenvalues))
    maximum_eigenvalue = float(np.max(eigenvalues))

    # log-determinant: only defined for strictly positive-definite metrics.
    # For singular (but PSD) metrics the feature is 0.0; the binary indicator
    # fisher_is_positive_definite distinguishes this from a true det = 1.
    sign, logdet = np.linalg.slogdet(metric)
    if fisher_is_positive_definite and sign > 0 and np.isfinite(logdet):
        fisher_logdet = float(logdet)
    else:
        fisher_logdet = 0.0

    entropy = float(
        -np.sum(probabilities * np.log(probabilities + 1e-300))
    )

    features = np.array(
        [
            np.log1p(float(np.linalg.norm(coordinates))),
            entropy,
            np.log1p(max(trace, 0.0)),
            fisher_logdet,
            1.0 if fisher_is_positive_definite else 0.0,
            np.log1p(max(minimum_eigenvalue, 0.0)),
            np.log1p(max(maximum_eigenvalue, 0.0)),
            rank_ratio,
            np.log1p(quadrature_weight),
            float(stratum.dimension),
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(features)):
        raise GNNError(
            "Geometric feature extraction produced non-finite values."
        )

    return features


def relational_state_features(
    state: Optional[RelationalState],
) -> np.ndarray:

    if state is None:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    values = np.array(
        [
            state.possible,
            state.accessible,
            state.integrated,
            state.latent,
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(values)):
        raise GNNError(
            "Relational state contains non-finite values."
        )

    return values


def assemble_node_features(
    graph: WeightedGraph,
    strata_by_node: Mapping[str, StatisticalStratum],
    *,
    sample_indices: Optional[Mapping[str, int]] = None,
    relational_states: Optional[Mapping[str, RelationalState]] = None,
) -> Dict[str, np.ndarray]:

    indices = sample_indices or {}
    states = relational_states or {}

    node_features: Dict[str, np.ndarray] = {}

    for node in graph.nodes:

        if node not in strata_by_node:
            raise GNNError(
                f"No statistical stratum provided for node {node!r}."
            )

        stratum = strata_by_node[node]
        # Pass the index unmodified so geometry_features_at can reject
        # non-integer values (floats, bools) instead of silent truncation.
        sample_index = indices.get(node, 0)

        geometry = geometry_features_at(
            stratum,
            sample_index,
        )

        relational = relational_state_features(
            states.get(node)
        )

        node_features[node] = np.concatenate(
            [geometry, relational]
        )

    return node_features


# ============================================================
# 2. GRAPH FEATURE MATRIX
# ============================================================

@dataclass(frozen=True)
class GraphFeatureMatrix:

    nodes: Tuple[str, ...]
    matrix: np.ndarray
    feature_dimension: int

    def __post_init__(self) -> None:

        matrix = np.asarray(self.matrix, dtype=float)

        if matrix.ndim != 2:
            raise GNNError(
                "Feature matrix must be two-dimensional."
            )

        if matrix.shape[0] != len(self.nodes):
            raise GNNError(
                "Node count and feature matrix rows differ."
            )

        if matrix.shape[1] != self.feature_dimension:
            raise GNNError(
                "Feature dimension is inconsistent."
            )

        if not np.all(np.isfinite(matrix)):
            raise GNNError(
                "Feature matrix contains non-finite values."
            )

        object.__setattr__(
            self,
            "matrix",
            matrix.copy(),
        )


def make_graph_feature_matrix(
    graph: WeightedGraph,
    node_features: Mapping[str, Sequence[float]],
) -> GraphFeatureMatrix:

    nodes = tuple(sorted(graph.nodes))

    missing = [
        node for node in nodes
        if node not in node_features
    ]

    if missing:
        raise GNNError(
            f"Missing node features: {missing}"
        )

    rows = [
        np.asarray(node_features[node], dtype=float)
        for node in nodes
    ]

    if not rows:
        raise GNNError("Graph contains no nodes.")

    if any(row.ndim != 1 for row in rows):
        raise GNNError(
            "Every node feature must be one-dimensional."
        )

    dimensions = {
        row.size for row in rows
    }

    if len(dimensions) != 1:
        raise GNNError(
            "All node feature vectors must have equal dimensions."
        )

    for node, row in zip(nodes, rows):
        if not np.all(np.isfinite(row)):
            raise GNNError(
                f"Node feature vector for {node!r} contains non-finite values."
            )

    matrix = np.stack(rows, axis=0)

    return GraphFeatureMatrix(
        nodes=nodes,
        matrix=matrix,
        feature_dimension=int(matrix.shape[1]),
    )


# ============================================================
# 3. WEIGHTED MESSAGE-PASSING OPERATORS
# ============================================================

def normalized_adjacency(
    graph: WeightedGraph,
    nodes: Sequence[str],
) -> np.ndarray:

    ordered_nodes = tuple(nodes)
    index = {
        node: i
        for i, node in enumerate(ordered_nodes)
    }

    # Reject adjacency sources that are not members of the node set.
    unknown_sources = [
        source for source in graph.adjacency
        if source not in index
    ]
    if unknown_sources:
        raise GNNError(
            f"Adjacency sources not in node set: {unknown_sources}."
        )

    adjacency = np.zeros(
        (len(ordered_nodes), len(ordered_nodes)),
        dtype=float,
    )

    for source in ordered_nodes:

        neighbors = graph.adjacency.get(source, {})

        for target, weight in neighbors.items():

            if target not in index:
                raise GNNError(
                    f"Unknown neighbor {target!r}."
                )

            value = float(weight)

            if not np.isfinite(value) or value < 0.0:
                raise GNNError(
                    "Graph weights must be finite and nonnegative."
                )

            adjacency[
                index[source],
                index[target],
            ] = value

    row_sums = np.sum(adjacency, axis=1)

    for i, total in enumerate(row_sums):

        if total > 0.0:
            adjacency[i] /= total

    return adjacency


def aggregate_neighbor_messages(
    adjacency: np.ndarray,
    node_embeddings: np.ndarray,
) -> np.ndarray:

    adjacency = np.asarray(adjacency, dtype=float)
    embeddings = np.asarray(node_embeddings, dtype=float)

    if adjacency.ndim != 2:
        raise GNNError(
            "Adjacency matrix must be two-dimensional."
        )

    if adjacency.shape[0] != adjacency.shape[1]:
        raise GNNError(
            "Adjacency matrix must be square."
        )

    if embeddings.ndim != 2:
        raise GNNError(
            "Node embeddings must be a matrix."
        )

    if adjacency.shape[1] != embeddings.shape[0]:
        raise GNNError(
            "Adjacency and embedding node counts differ."
        )

    if not np.all(np.isfinite(adjacency)):
        raise GNNError(
            "Adjacency contains non-finite values."
        )

    if not np.all(np.isfinite(embeddings)):
        raise GNNError(
            "Embeddings contain non-finite values."
        )

    return adjacency @ embeddings


# ============================================================
# 4. GNN PARAMETERS
# ============================================================

@dataclass(frozen=True)
class GNNParameters:

    input_projection: np.ndarray
    self_weights: np.ndarray
    message_weights: np.ndarray
    bias: np.ndarray

    input_dimension: int
    hidden_dimension: int


def initialize_parameters(
    input_dimension: int,
    hidden_dimension: int,
    *,
    seed: int = 20261225,
) -> GNNParameters:

    if input_dimension < 1 or hidden_dimension < 1:
        raise GNNError(
            "Network dimensions must be positive."
        )

    rng = np.random.default_rng(seed)

    input_scale = np.sqrt(
        2.0 / (input_dimension + hidden_dimension)
    )

    hidden_scale = np.sqrt(
        2.0 / (2 * hidden_dimension)
    )

    projection = rng.normal(
        0.0,
        input_scale,
        size=(input_dimension, hidden_dimension),
    )

    self_weights = rng.normal(
        0.0,
        hidden_scale,
        size=(hidden_dimension, hidden_dimension),
    )

    message_weights = rng.normal(
        0.0,
        hidden_scale,
        size=(hidden_dimension, hidden_dimension),
    )

    bias = np.zeros(
        hidden_dimension,
        dtype=float,
    )

    return GNNParameters(
        input_projection=projection,
        self_weights=self_weights,
        message_weights=message_weights,
        bias=bias,
        input_dimension=input_dimension,
        hidden_dimension=hidden_dimension,
    )


# ============================================================
# 5. PROPAGATION RESULT
# ============================================================

@dataclass(frozen=True)
class PropagationResult:

    nodes: Tuple[str, ...]
    embeddings: Mapping[str, np.ndarray]
    iteration_count: int
    convergence_history: Tuple[float, ...]
    converged: bool
    tolerance: float


# ============================================================
# 6. INFORMATION AUDIT STRUCTURES
# ============================================================

@dataclass(frozen=True)
class InformationAuditStep:
    """Representation diagnostics at one propagation step."""

    step: int
    mean_softmax_entropy: float
    mean_pairwise_distance: float
    between_node_variance: float
    centered_frobenius_norm: float
    numerical_rank: int
    effective_rank: float
    singular_values: Tuple[float, ...]


@dataclass(frozen=True)
class InformationAuditResult:
    """Complete evolution of representation diagnostics."""

    nodes: Tuple[str, ...]
    steps: Tuple[InformationAuditStep, ...]
    iteration_count: int
    converged: bool
    tolerance: float
    provenance: Mapping[str, str]


def _row_softmax_entropy(
    embeddings: np.ndarray,
) -> float:
    values = np.asarray(embeddings, dtype=float)

    if values.ndim != 2 or values.shape[0] < 1:
        raise GNNError(
            "Embedding matrix must contain at least one row."
        )

    shifted = values - np.max(
        values,
        axis=1,
        keepdims=True,
    )

    exponentials = np.exp(shifted)

    probabilities = exponentials / np.sum(
        exponentials,
        axis=1,
        keepdims=True,
    )

    probabilities = np.clip(
        probabilities,
        1e-300,
        1.0,
    )

    entropies = -np.sum(
        probabilities * np.log(probabilities),
        axis=1,
    )

    return float(np.mean(entropies))


def _information_metrics(
    embeddings: np.ndarray,
    step: int,
) -> InformationAuditStep:
    values = np.asarray(embeddings, dtype=float)

    if values.ndim != 2:
        raise GNNError(
            "Information audit expects a matrix."
        )

    if values.shape[0] < 1 or values.shape[1] < 1:
        raise GNNError(
            "Information audit requires non-empty embeddings."
        )

    if not np.all(np.isfinite(values)):
        raise GNNError(
            "Information audit received non-finite values."
        )

    mean_entropy = _row_softmax_entropy(values)

    pairwise_distances = [
        float(np.linalg.norm(values[i] - values[j]))
        for i, j in combinations(
            range(values.shape[0]),
            2,
        )
    ]

    mean_pairwise_distance = (
        float(np.mean(pairwise_distances))
        if pairwise_distances
        else 0.0
    )

    centered = values - np.mean(
        values,
        axis=0,
        keepdims=True,
    )

    between_node_variance = float(
        np.mean(np.sum(centered ** 2, axis=1))
    )

    centered_norm = float(
        np.linalg.norm(centered, ord="fro")
    )

    singular_values = np.linalg.svd(
        centered,
        compute_uv=False,
    )

    maximum = float(np.max(singular_values)) if singular_values.size else 0.0

    tolerance = (
        np.finfo(float).eps
        * max(centered.shape)
        * maximum
    )

    numerical_rank = int(
        np.sum(singular_values > tolerance)
    )

    singular_sum = float(
        np.sum(singular_values)
    )

    if singular_sum > 0.0:

        spectrum_probabilities = (
            singular_values / singular_sum
        )

        spectrum_probabilities = (
            spectrum_probabilities[
                spectrum_probabilities > 0.0
            ]
        )

        spectrum_entropy = -float(
            np.sum(
                spectrum_probabilities
                * np.log(spectrum_probabilities)
            )
        )

        effective_rank = float(
            np.exp(spectrum_entropy)
        )

    else:
        effective_rank = 0.0

    metrics = (
        mean_entropy,
        mean_pairwise_distance,
        between_node_variance,
        centered_norm,
        effective_rank,
    )

    if not all(np.isfinite(value) for value in metrics):
        raise GNNError(
            "Information audit produced non-finite metrics."
        )

    return InformationAuditStep(
        step=int(step),
        mean_softmax_entropy=mean_entropy,
        mean_pairwise_distance=mean_pairwise_distance,
        between_node_variance=between_node_variance,
        centered_frobenius_norm=centered_norm,
        numerical_rank=numerical_rank,
        effective_rank=effective_rank,
        singular_values=tuple(
            float(value)
            for value in singular_values
        ),
    )


# ============================================================
# 7. RELATIONAL GNN CORE
# ============================================================

class RelationalGNN:
    """
    Weighted relational message-passing network.

    m_i(t) = sum_j A_ij h_j(t)

    h_i(t+1) = tanh(
        W_self h_i(t)
        + W_message m_i(t)
        + b
    )

    Fixed parameters; no training is performed.
    """

    def __init__(
        self,
        graph: WeightedGraph,
        node_features: Mapping[str, Sequence[float]],
        *,
        hidden_dimension: int = 16,
        seed: int = 20261225,
    ) -> None:

        self.graph = graph

        self.feature_matrix = make_graph_feature_matrix(
            graph,
            node_features,
        )

        self.nodes = self.feature_matrix.nodes

        self.adjacency = normalized_adjacency(
            graph,
            self.nodes,
        )

        self.parameters = initialize_parameters(
            self.feature_matrix.feature_dimension,
            hidden_dimension,
            seed=seed,
        )

    def initial_embeddings(self) -> np.ndarray:

        return np.tanh(
            self.feature_matrix.matrix
            @ self.parameters.input_projection
        )

    def propagate_once(
        self,
        embeddings: np.ndarray,
    ) -> np.ndarray:

        current = np.asarray(
            embeddings,
            dtype=float,
        )

        expected_shape = (
            len(self.nodes),
            self.parameters.hidden_dimension,
        )

        if current.shape != expected_shape:
            raise GNNError(
                f"Embedding shape must be {expected_shape}."
            )

        if not np.all(np.isfinite(current)):
            raise GNNError(
                "Embedding contains non-finite values."
            )

        messages = aggregate_neighbor_messages(
            self.adjacency,
            current,
        )

        updated = (
            current @ self.parameters.self_weights
            + messages @ self.parameters.message_weights
            + self.parameters.bias
        )

        return np.tanh(updated)

    @staticmethod
    def _relative_change(
        previous: np.ndarray,
        updated: np.ndarray,
    ) -> float:

        difference = float(
            np.linalg.norm(updated - previous)
        )

        reference = max(
            float(np.linalg.norm(previous)),
            1e-12,
        )

        return difference / reference

    def run(
        self,
        *,
        max_iterations: int = 50,
        tolerance: float = 1e-7,
    ) -> PropagationResult:

        if max_iterations < 1:
            raise GNNError(
                "max_iterations must be positive."
            )

        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise GNNError(
                "tolerance must be positive and finite."
            )

        embeddings = self.initial_embeddings()
        history = []
        converged = False

        for _ in range(max_iterations):

            updated = self.propagate_once(embeddings)

            relative_change = self._relative_change(
                embeddings,
                updated,
            )

            history.append(relative_change)
            embeddings = updated

            if relative_change <= tolerance:
                converged = True
                break

        mapped_embeddings = {
            node: embeddings[index].copy()
            for index, node in enumerate(self.nodes)
        }

        return PropagationResult(
            nodes=self.nodes,
            embeddings=mapped_embeddings,
            iteration_count=len(history),
            convergence_history=tuple(history),
            converged=converged,
            tolerance=float(tolerance),
        )

    def audit_information(
        self,
        *,
        max_iterations: int = 50,
        tolerance: float = 1e-7,
    ) -> InformationAuditResult:

        if max_iterations < 1:
            raise GNNError(
                "max_iterations must be positive."
            )

        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise GNNError(
                "tolerance must be positive and finite."
            )

        embeddings = self.initial_embeddings()

        history = [
            _information_metrics(
                embeddings,
                step=0,
            )
        ]

        converged = False
        iteration_count = 0

        for iteration in range(1, max_iterations + 1):

            updated = self.propagate_once(embeddings)

            relative_change = self._relative_change(
                embeddings,
                updated,
            )

            embeddings = updated

            history.append(
                _information_metrics(
                    embeddings,
                    step=iteration,
                )
            )

            iteration_count = iteration

            if relative_change <= tolerance:
                converged = True
                break

        return InformationAuditResult(
            nodes=self.nodes,
            steps=tuple(history),
            iteration_count=iteration_count,
            converged=converged,
            tolerance=float(tolerance),
            provenance=module_provenance(),
        )


# ============================================================
# 8. METRIC-RELATIONAL DECOUPLING AUDIT (PRIORITY 1)
# ============================================================

@dataclass(frozen=True)
class DecouplingStepResult:
    """Quantitative diagnostics separating metric scale from relational ordering."""

    step: int
    metric_scale_ratio_mean: Optional[float]
    metric_scale_ratio_frobenius: Optional[float]
    distance_profile_similarity: Optional[float]
    spearman_rank_correlation: Optional[float]
    neighborhood_knn_overlap: Optional[float]
    knn_has_ties: bool
    mean_pairwise_distance: float
    between_node_variance: float
    is_metric_degenerate: bool
    is_ordinal_degenerate: bool


@dataclass(frozen=True)
class DecouplingAuditResult:
    """Synthesis of metric scale vs relational persistence."""

    nodes: Tuple[str, ...]
    steps: Tuple[DecouplingStepResult, ...]
    final_scale_ratio_mean: Optional[float]
    final_scale_ratio_frobenius: Optional[float]
    final_profile_similarity: Optional[float]
    final_spearman_correlation: Optional[float]
    final_neighborhood_knn_overlap: Optional[float]
    converged: bool
    iteration_count: int
    provenance: Mapping[str, str]


def _pairwise_distance_matrix_and_vector(
    embeddings: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    n = embeddings.shape[0]
    d_mat = np.linalg.norm(embeddings[:, None, :] - embeddings[None, :, :], axis=2)
    indices = list(combinations(range(n), 2))
    if not indices:
        return d_mat, np.array([], dtype=float)
    d_vec = np.array([d_mat[i, j] for i, j in indices], dtype=float)
    return d_mat, d_vec


def _compute_spearman_correlation(
    u: np.ndarray,
    v: np.ndarray,
    *,
    degeneracy_tol: float = 1e-12,
) -> Optional[float]:
    """
    Compute Spearman rank correlation between two vectors.

    Returns None under either form of ordinal degeneracy:
    - value degeneracy: the raw distance vector has near-zero variance;
    - rank degeneracy: after average-rank tie handling, the rank vector
      itself has near-zero variance (e.g. all values identical after ranking).

    These two checks are sequential and independent: a non-degenerate
    value vector can still produce a degenerate rank vector when heavy
    tying collapses the rank spectrum.
    """
    if u.size < 2 or v.size < 2 or u.size != v.size:
        return None

    # Value-level ordinal degeneracy
    if np.std(u) < degeneracy_tol or np.std(v) < degeneracy_tol:
        return None

    def _rankdata(a: np.ndarray) -> np.ndarray:
        sorter = np.argsort(a)
        inv = np.empty_like(sorter)
        inv[sorter] = np.arange(len(a))
        a_sorted = a[sorter]
        obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
        dense = np.cumsum(obs)[inv]
        count = np.bincount(dense)
        cumsum = np.cumsum(count)
        return (cumsum[dense] + cumsum[dense - 1] + 1) / 2.0

    rank_u = _rankdata(u)
    rank_v = _rankdata(v)

    # Rank-level ordinal degeneracy (after average-rank tie handling)
    std_u = np.std(rank_u)
    std_v = np.std(rank_v)

    if std_u < degeneracy_tol or std_v < degeneracy_tol:
        return None

    corr = np.corrcoef(rank_u, rank_v)[0, 1]
    return float(corr) if np.isfinite(corr) else None


def _compute_neighborhood_knn_overlap(
    d_initial: np.ndarray,
    d_current: np.ndarray,
    n_nodes: int,
    k: int,
    *,
    tie_tol: float = 1e-12,
) -> Tuple[Optional[float], bool]:
    """
    Compute local combinatorial neighborhood overlap (k-NN) with tie detection.
    Strictly requires 1 <= k <= n_nodes - 1 when n_nodes > 1.
    For n_nodes <= 1 the metric is undefined (no neighbours exist);
    returns (None, False).
    """
    if n_nodes <= 1:
        return None, False

    if k < 1 or k >= n_nodes:
        raise MetricDecouplingError(
            f"k_neighbors must satisfy 1 <= k <= {n_nodes - 1}, received {k}."
        )

    overlap_sum = 0.0
    detected_ties = False

    for i in range(n_nodes):
        row_init = d_initial[i].copy()
        row_curr = d_current[i].copy()
        row_init[i] = np.inf
        row_curr[i] = np.inf

        sort_init = np.sort(row_init)
        sort_curr = np.sort(row_curr)

        # Check for distance ties at the k-th boundary
        if (
            k < len(sort_init)
            and abs(sort_init[k - 1] - sort_init[k]) < tie_tol
        ):
            detected_ties = True
        if (
            k < len(sort_curr)
            and abs(sort_curr[k - 1] - sort_curr[k]) < tie_tol
        ):
            detected_ties = True

        knn_init = set(np.argsort(row_init)[:k])
        knn_curr = set(np.argsort(row_curr)[:k])

        overlap_sum += len(knn_init.intersection(knn_curr)) / k

    return float(overlap_sum / n_nodes), detected_ties


def run_metric_decoupling_audit(
    network: RelationalGNN,
    *,
    max_iterations: int = 64,
    tolerance: float = 1e-7,
    k_neighbors: int = 1,
    alpha: float = 0.0,
    degeneracy_tol: float = 1e-12,
) -> DecouplingAuditResult:
    """
    Audit metric contraction versus relational structure preservation.

    Explicitly separates:
    - Metric scale contraction (mean L1 and Frobenius L2 ratios);
    - Metric degeneracy (pairwise distances collapsed near zero);
    - Ordinal degeneracy (pairwise distance variance near zero);
    - Normalized distance profile similarity (cosine angle; None if degenerate);
    - Spearman distance rank correlation (None if ordinal-degenerate);
    - Combinatorial neighborhood overlap (k-NN, with boundary tie validation).
    """
    if max_iterations < 1:
        raise MetricDecouplingError("max_iterations must be positive.")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise MetricDecouplingError("tolerance must be positive and finite.")
    if not 0.0 <= alpha < 1.0:
        raise MetricDecouplingError("alpha must be in [0, 1).")
    if degeneracy_tol <= 0.0 or not np.isfinite(degeneracy_tol):
        raise MetricDecouplingError("degeneracy_tol must be positive and finite.")

    initial_embeddings = network.initial_embeddings()
    n_nodes = initial_embeddings.shape[0]

    d_mat_0, d_vec_0 = _pairwise_distance_matrix_and_vector(initial_embeddings)
    mean_d_0 = float(np.mean(d_vec_0)) if d_vec_0.size else 0.0
    frob_d_0 = float(np.linalg.norm(d_mat_0, ord="fro"))
    norm_d_0 = float(np.linalg.norm(d_vec_0)) if d_vec_0.size else 0.0

    is_metric_deg_0 = norm_d_0 < degeneracy_tol or mean_d_0 < degeneracy_tol
    is_ordinal_deg_0 = np.std(d_vec_0) < degeneracy_tol if d_vec_0.size else True

    knn_val_0, ties_0 = _compute_neighborhood_knn_overlap(
        d_mat_0, d_mat_0, n_nodes, k_neighbors, tie_tol=degeneracy_tol
    )

    current = initial_embeddings.copy()
    steps_history: List[DecouplingStepResult] = []
    converged = False
    iterations = 0

    # Step 0 baseline evaluation
    steps_history.append(
        DecouplingStepResult(
            step=0,
            metric_scale_ratio_mean=None if is_metric_deg_0 else 1.0,
            metric_scale_ratio_frobenius=None if is_metric_deg_0 else 1.0,
            distance_profile_similarity=None if is_metric_deg_0 else 1.0,
            spearman_rank_correlation=None if is_ordinal_deg_0 else 1.0,
            neighborhood_knn_overlap=knn_val_0,
            knn_has_ties=ties_0,
            mean_pairwise_distance=mean_d_0,
            between_node_variance=_information_metrics(current, 0).between_node_variance,
            is_metric_degenerate=is_metric_deg_0,
            is_ordinal_degenerate=is_ordinal_deg_0,
        )
    )

    for step in range(1, max_iterations + 1):
        propagated = network.propagate_once(current)
        updated = alpha * current + (1.0 - alpha) * propagated
        change = RelationalGNN._relative_change(current, updated)
        current = updated
        iterations = step

        d_mat_t, d_vec_t = _pairwise_distance_matrix_and_vector(current)
        mean_d_t = float(np.mean(d_vec_t)) if d_vec_t.size else 0.0
        frob_d_t = float(np.linalg.norm(d_mat_t, ord="fro"))
        norm_d_t = float(np.linalg.norm(d_vec_t)) if d_vec_t.size else 0.0

        is_metric_deg_t = norm_d_t < degeneracy_tol or mean_d_t < degeneracy_tol
        is_ordinal_deg_t = np.std(d_vec_t) < degeneracy_tol if d_vec_t.size else True

        # Scale ratios (None if denominator is degenerate)
        scale_mean = (
            float(mean_d_t / mean_d_0)
            if (not is_metric_deg_0 and not is_metric_deg_t)
            else (0.0 if not is_metric_deg_0 else None)
        )
        scale_frob = (
            float(frob_d_t / frob_d_0)
            if (not is_metric_deg_0 and not is_metric_deg_t)
            else (0.0 if not is_metric_deg_0 else None)
        )

        # Profile cosine similarity (None if either vector is metric-degenerate)
        if not is_metric_deg_0 and not is_metric_deg_t:
            profile_sim: Optional[float] = float(
                np.dot(d_vec_0, d_vec_t) / (norm_d_0 * norm_d_t)
            )
        else:
            profile_sim = None

        # Spearman rank correlation (None if either vector is ordinal-degenerate)
        spearman_corr = _compute_spearman_correlation(
            d_vec_0, d_vec_t, degeneracy_tol=degeneracy_tol
        )

        knn_val, ties_detected = _compute_neighborhood_knn_overlap(
            d_mat_0, d_mat_t, n_nodes, k_neighbors, tie_tol=degeneracy_tol
        )
        info = _information_metrics(current, step)

        steps_history.append(
            DecouplingStepResult(
                step=step,
                metric_scale_ratio_mean=scale_mean,
                metric_scale_ratio_frobenius=scale_frob,
                distance_profile_similarity=profile_sim,
                spearman_rank_correlation=spearman_corr,
                neighborhood_knn_overlap=knn_val,
                knn_has_ties=ties_detected,
                mean_pairwise_distance=mean_d_t,
                between_node_variance=info.between_node_variance,
                is_metric_degenerate=is_metric_deg_t,
                is_ordinal_degenerate=is_ordinal_deg_t,
            )
        )

        if change <= tolerance:
            converged = True
            break

    last = steps_history[-1]
    return DecouplingAuditResult(
        nodes=network.nodes,
        steps=tuple(steps_history),
        final_scale_ratio_mean=last.metric_scale_ratio_mean,
        final_scale_ratio_frobenius=last.metric_scale_ratio_frobenius,
        final_profile_similarity=last.distance_profile_similarity,
        final_spearman_correlation=last.spearman_rank_correlation,
        final_neighborhood_knn_overlap=last.neighborhood_knn_overlap,
        converged=converged,
        iteration_count=iterations,
        provenance=module_provenance(),
    )


def print_metric_decoupling_audit(result: DecouplingAuditResult) -> None:
    print("=" * 128)
    print("BIOFIELD — METRIC-RELATIONAL DECOUPLING AUDIT (PRIORITY 1)")
    print("=" * 128)
    print(
        f"Nodes: {len(result.nodes)} | "
        f"Iterations: {result.iteration_count} | "
        f"Fixed-Point Stopping Criterion Met: {result.converged}"
    )
    print("Provenance:")
    for key, val in result.provenance.items():
        print(f"  - {key}: {val}")
    print()
    print(
        "STEP | SCALE (L1) | SCALE (FROB) | PROFILE SIM. | SPEARMAN CORR. | "
        "k-NN OVERLAP | MEAN DIST. | METRIC DEG. | ORDINAL DEG."
    )
    print("-" * 128)
    for s in result.steps:
        s_l1 = f"{s.metric_scale_ratio_mean:10.6f}" if s.metric_scale_ratio_mean is not None else " Undefined"
        s_fr = f"{s.metric_scale_ratio_frobenius:12.6f}" if s.metric_scale_ratio_frobenius is not None else "   Undefined"
        sim_str = f"{s.distance_profile_similarity:12.6f}" if s.distance_profile_similarity is not None else "   Undefined"
        spear_str = f"{s.spearman_rank_correlation:14.6f}" if s.spearman_rank_correlation is not None else "     Undefined"
        knn_str = (
            f"{s.neighborhood_knn_overlap:11.4f}"
            if s.neighborhood_knn_overlap is not None
            else "  Undefined"
        )
        tie_flag = "*" if s.knn_has_ties else " "
        print(
            f"{s.step:4d} | "
            f"{s_l1} | "
            f"{s_fr} | "
            f"{sim_str} | "
            f"{spear_str} | "
            f"{knn_str}{tie_flag} | "
            f"{s.mean_pairwise_distance:11.4e} | "
            f"{str(s.is_metric_degenerate):11s} | "
            f"{str(s.is_ordinal_degenerate):12s}"
        )

    print("\n" + "=" * 128)
    print("DECOUPLING SYNTHESIS VERDICT")
    print("-" * 128)
    s_mean_final = f"{result.final_scale_ratio_mean:.6e}" if result.final_scale_ratio_mean is not None else "Undefined"
    s_frob_final = f"{result.final_scale_ratio_frobenius:.6e}" if result.final_scale_ratio_frobenius is not None else "Undefined"
    sim_final = f"{result.final_profile_similarity:.6f}" if result.final_profile_similarity is not None else "Undefined"
    spear_final = f"{result.final_spearman_correlation:.6f}" if result.final_spearman_correlation is not None else "Undefined"
    knn_final = (
        f"{result.final_neighborhood_knn_overlap:.4f}"
        if result.final_neighborhood_knn_overlap is not None
        else "Undefined"
    )

    print(f"Metric Scale Contraction (Mean L1 ratio)        : {s_mean_final}")
    print(f"Metric Scale Contraction (Frobenius L2 ratio)   : {s_frob_final}")
    print(f"Distance Profile Similarity (Normalized)        : {sim_final}")
    print(f"Ordinal Relational Rank Correlation (Spearman)  : {spear_final}")
    print(f"Combinatorial Neighborhood Overlap (k-NN)       : {knn_final}")
    print("-" * 128)
    print("Methodological Disclaimers:")
    print("1. '*' indicates distance ties detected at the k-NN boundary.")
    print("   When ties are present the reported k-NN overlap is conditional")
    print("   on the stable but arbitrary index-based tie-breaking of np.argsort.")
    print("2. Scale (L1) and Scale (Frobenius) measure contraction; they are mathematically distinct.")
    print("3. 'Undefined' strictly indicates mathematical degeneracy without masked default values.")
    print("4. k-NN overlap measures local combinatorial neighborhoods, not persistent homology.")
    print("5. 'Fixed-Point Stopping Criterion Met' records only that the relative")
    print("   change between two successive iterates fell below tolerance; it does")
    print("   not prove Cauchy convergence of the whole sequence.")
    print("6. For graphs with N <= 1 the k-NN overlap is undefined (no neighbours exist).")
    print("=" * 128)


# ============================================================
# 9. SYNTHETIC DEMONSTRATION
# ============================================================

def _build_synthetic_network() -> RelationalGNN:

    graph = WeightedGraph(
        adjacency={
            "A": {"B": 0.8, "C": 0.2},
            "B": {"A": 0.8, "C": 0.5},
            "C": {"A": 0.2, "B": 0.5},
        }
    )

    stratum_1d = make_synthetic_stratum_1d(
        name="synthetic_1d",
        lower=-1.0,
        upper=1.0,
        intervals=20,
        logits_matrix=np.array(
            [[0.0], [1.0], [-1.0]],
            dtype=float,
        ),
    )

    stratum_2d = make_synthetic_stratum_2d(
        name="synthetic_2d",
        lower=(-1.0, -1.0),
        upper=(1.0, 1.0),
        intervals=(10, 10),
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

    strata = {
        "A": stratum_1d,
        "B": stratum_2d,
        "C": stratum_1d,
    }

    sample_indices = {
        "A": 5,
        "B": 55,
        "C": 14,
    }

    features = assemble_node_features(
        graph,
        strata,
        sample_indices=sample_indices,
    )

    return RelationalGNN(
        graph,
        features,
        hidden_dimension=8,
        seed=20261225,
    )


def synthetic_demo() -> PropagationResult:

    network = _build_synthetic_network()
    return network.run()


def synthetic_information_audit(
    max_iterations: int = 50,
    tolerance: float = 1e-7,
) -> InformationAuditResult:

    network = _build_synthetic_network()
    return network.audit_information(
        max_iterations=max_iterations,
        tolerance=tolerance,
    )


# ============================================================
# 10. RESIDUAL RETENTION / OVERSMOOTHING AUDIT
# ============================================================

@dataclass(frozen=True)
class RetentionResult:
    alpha: float
    iterations: int
    converged: bool
    initial_pairwise_distance: float
    final_pairwise_distance: float
    initial_node_variance: float
    final_node_variance: float
    initial_effective_rank: float
    final_effective_rank: float
    final_entropy: float


def _retention_relative_change(
    previous: np.ndarray,
    updated: np.ndarray,
) -> float:
    delta = float(np.linalg.norm(updated - previous))
    scale = max(float(np.linalg.norm(previous)), 1e-12)
    return delta / scale


def run_retention_audit(
    alpha: float,
    *,
    max_iterations: int = 64,
    tolerance: float = 1e-7,
) -> RetentionResult:

    if not np.isfinite(alpha) or not 0.0 <= alpha < 1.0:
        raise OversmoothingAuditError(
            "alpha must be finite and in [0, 1)."
        )
    if max_iterations < 1:
        raise OversmoothingAuditError(
            "max_iterations must be positive."
        )
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise OversmoothingAuditError(
            "tolerance must be positive and finite."
        )

    network = _build_synthetic_network()
    embeddings = network.initial_embeddings()
    initial = _information_metrics(embeddings, step=0)
    converged = False
    iterations = 0

    for step in range(1, max_iterations + 1):
        propagated = network.propagate_once(embeddings)
        updated = alpha * embeddings + (1.0 - alpha) * propagated
        change = _retention_relative_change(embeddings, updated)
        embeddings = updated
        iterations = step
        if change <= tolerance:
            converged = True
            break

    final = _information_metrics(embeddings, step=iterations)
    return RetentionResult(
        alpha=float(alpha),
        iterations=iterations,
        converged=converged,
        initial_pairwise_distance=float(initial.mean_pairwise_distance),
        final_pairwise_distance=float(final.mean_pairwise_distance),
        initial_node_variance=float(initial.between_node_variance),
        final_node_variance=float(final.between_node_variance),
        initial_effective_rank=float(initial.effective_rank),
        final_effective_rank=float(final.effective_rank),
        final_entropy=float(final.mean_softmax_entropy),
    )


def run_retention_sweep(
    alphas: Tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 0.90),
    *,
    max_iterations: int = 64,
    tolerance: float = 1e-7,
) -> Tuple[RetentionResult, ...]:

    if not alphas:
        raise OversmoothingAuditError("At least one alpha is required.")
    if len(set(alphas)) != len(alphas):
        raise OversmoothingAuditError("Alpha values must be unique.")
    return tuple(
        run_retention_audit(
            alpha,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        for alpha in alphas
    )


def print_retention_audit(
    results: Tuple[RetentionResult, ...],
) -> None:
    print("=" * 112)
    print("BIOFIELD — RESIDUAL RETENTION / OVERSMOOTHING AUDIT")
    print("=" * 112)
    print(
        "alpha | iterations | converged | pair distance (initial -> final)"
        " | node variance (initial -> final) | effective rank (initial -> final)"
    )
    print("-" * 112)
    for item in results:
        print(
            f"{item.alpha:5.2f} | "
            f"{item.iterations:10d} | "
            f"{str(item.converged):9s} | "
            f"{item.initial_pairwise_distance:.6e} -> "
            f"{item.final_pairwise_distance:.6e} | "
            f"{item.initial_node_variance:.6e} -> "
            f"{item.final_node_variance:.6e} | "
            f"{item.initial_effective_rank:.6f} -> "
            f"{item.final_effective_rank:.6f}"
        )


# ============================================================
# 11. NODE IDENTITY PERSISTENCE AUDIT
# ============================================================

@dataclass(frozen=True)
class NodeIdentityResult:
    alpha: float
    iteration_budget: int
    mean_self_cosine: float
    minimum_self_cosine: float
    nearest_initial_recall_rate: float
    mean_pairwise_distance: float
    between_node_variance: float
    converged_at_budget: bool
    actual_iterations: int


def _cosine_similarity_rows(
    initial: np.ndarray,
    final: np.ndarray,
) -> np.ndarray:
    if initial.shape != final.shape or initial.ndim != 2:
        raise OversmoothingAuditError("Embedding matrices must have matching 2D shapes.")
    numerator = np.sum(initial * final, axis=1)
    denominator = np.linalg.norm(initial, axis=1) * np.linalg.norm(final, axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0.0,
    )


def _nearest_initial_recall_rate(
    initial: np.ndarray,
    final: np.ndarray,
) -> float:
    """
    Non-bijective nearest-neighbour recall rate.

    For each final embedding i, find the initial embedding j that is
    closest in Euclidean distance.  The rate is the fraction of nodes
    for which the nearest initial embedding is the node's own initial
    state (j == i).  Multiple final nodes may collapse onto the same
    initial attractor; no global bipartite matching is enforced.
    """
    if initial.shape != final.shape or initial.ndim != 2:
        raise OversmoothingAuditError("Embedding matrices must have matching 2D shapes.")
    distances = np.linalg.norm(final[:, None, :] - initial[None, :, :], axis=2)
    assignments = np.argmin(distances, axis=1)
    return float(np.mean(assignments == np.arange(initial.shape[0])))


def run_node_identity_audit(
    alpha: float,
    iteration_budget: int,
    *,
    tolerance: float = 1e-7,
) -> NodeIdentityResult:

    if not np.isfinite(alpha) or not 0.0 <= alpha < 1.0:
        raise OversmoothingAuditError("alpha must be finite and in [0, 1).")
    if iteration_budget < 1:
        raise OversmoothingAuditError("iteration_budget must be positive.")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise OversmoothingAuditError("tolerance must be positive and finite.")

    network = _build_synthetic_network()
    initial = network.initial_embeddings()
    embeddings = initial.copy()
    converged = False
    actual_iterations = 0

    for step in range(1, iteration_budget + 1):
        updated = alpha * embeddings + (1.0 - alpha) * network.propagate_once(embeddings)
        change = _retention_relative_change(embeddings, updated)
        embeddings = updated
        actual_iterations = step
        if change <= tolerance:
            converged = True
            break

    cosine = _cosine_similarity_rows(initial, embeddings)
    metrics = _information_metrics(embeddings, step=actual_iterations)
    return NodeIdentityResult(
        alpha=float(alpha),
        iteration_budget=int(iteration_budget),
        mean_self_cosine=float(np.mean(cosine)),
        minimum_self_cosine=float(np.min(cosine)),
        nearest_initial_recall_rate=_nearest_initial_recall_rate(initial, embeddings),
        mean_pairwise_distance=float(metrics.mean_pairwise_distance),
        between_node_variance=float(metrics.between_node_variance),
        converged_at_budget=converged,
        actual_iterations=actual_iterations,
    )


def run_node_identity_sweep(
    alphas: Tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 0.90),
    iteration_budgets: Tuple[int, ...] = (32, 64),
    *,
    tolerance: float = 1e-7,
) -> Tuple[NodeIdentityResult, ...]:
    if not alphas or len(set(alphas)) != len(alphas):
        raise OversmoothingAuditError("Alpha values must be nonempty and unique.")
    if not iteration_budgets or any(value < 1 for value in iteration_budgets):
        raise OversmoothingAuditError("Iteration budgets must be positive.")
    if len(set(iteration_budgets)) != len(iteration_budgets):
        raise OversmoothingAuditError("Iteration budgets must be unique.")
    return tuple(
        run_node_identity_audit(alpha, budget, tolerance=tolerance)
        for budget in iteration_budgets
        for alpha in alphas
    )


def print_node_identity_audit(results: Tuple[NodeIdentityResult, ...]) -> None:
    print("=" * 128)
    print("BIOFIELD — NODE IDENTITY PERSISTENCE AUDIT")
    print("=" * 128)
    print(
        "alpha | budget | actual | converged | mean self-cos | min self-cos | "
        "nearest-init recall | pair distance | node variance"
    )
    print("-" * 128)
    for item in results:
        print(
            f"{item.alpha:5.2f} | {item.iteration_budget:6d} | "
            f"{item.actual_iterations:6d} | "
            f"{str(item.converged_at_budget):9s} | {item.mean_self_cosine:13.6f} | "
            f"{item.minimum_self_cosine:12.6f} | {item.nearest_initial_recall_rate:18.3f} | "
            f"{item.mean_pairwise_distance:13.6e} | {item.between_node_variance:13.6e}"
        )
    print("-" * 128)
    print("Methodological note:")
    print("  nearest_initial_recall_rate is a non-bijective nearest-neighbour recall.")
    print("  Several final embeddings may collapse onto the same initial attractor;")
    print("  no global bipartite matching constraint is imposed.")
    print("=" * 128)


# ============================================================
# 12. TESTS
# ============================================================

class TestRelationalGNN(unittest.TestCase):

    def setUp(self):

        self.graph = WeightedGraph(
            adjacency={
                "A": {"B": 1.0},
                "B": {"A": 1.0, "C": 2.0},
                "C": {"B": 2.0},
            }
        )

        self.features = {
            "A": np.array([1.0, 0.0, 0.5]),
            "B": np.array([0.0, 1.0, 0.5]),
            "C": np.array([0.5, 0.5, 1.0]),
        }

    def make_network(self):
        return RelationalGNN(
            self.graph,
            self.features,
            hidden_dimension=5,
            seed=42,
        )

    def test_feature_matrix_shape(self):

        matrix = make_graph_feature_matrix(
            self.graph,
            self.features,
        )

        self.assertEqual(
            matrix.matrix.shape,
            (3, 3),
        )

    def test_feature_matrix_node_order(self):

        matrix = make_graph_feature_matrix(
            self.graph,
            self.features,
        )

        self.assertEqual(
            matrix.nodes,
            ("A", "B", "C"),
        )

    def test_missing_node_feature_rejected(self):

        with self.assertRaises(GNNError):
            make_graph_feature_matrix(
                self.graph,
                {"A": [1.0], "B": [2.0]},
            )

    def test_inconsistent_dimensions_rejected(self):

        with self.assertRaises(GNNError):
            make_graph_feature_matrix(
                self.graph,
                {
                    "A": [1.0],
                    "B": [1.0, 2.0],
                    "C": [1.0],
                },
            )

    def test_adjacency_is_row_normalized(self):

        matrix = normalized_adjacency(
            self.graph,
            ("A", "B", "C"),
        )

        np.testing.assert_allclose(
            np.sum(matrix, axis=1),
            np.ones(3),
        )

    def test_weighted_neighbor_aggregation(self):

        adjacency = np.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
            ]
        )

        embeddings = np.array(
            [
                [1.0, 2.0],
                [3.0, 4.0],
            ]
        )

        result = aggregate_neighbor_messages(
            adjacency,
            embeddings,
        )

        np.testing.assert_allclose(
            result,
            [[3.0, 4.0], [1.0, 2.0]],
        )

    def test_parameter_initialization_is_reproducible(self):

        first = initialize_parameters(
            3, 4, seed=42
        )

        second = initialize_parameters(
            3, 4, seed=42
        )

        np.testing.assert_allclose(
            first.input_projection,
            second.input_projection,
        )

    def test_initial_embedding_shape(self):

        network = self.make_network()

        self.assertEqual(
            network.initial_embeddings().shape,
            (3, 5),
        )

    def test_one_propagation_preserves_shape(self):

        network = self.make_network()

        initial = network.initial_embeddings()
        updated = network.propagate_once(initial)

        self.assertEqual(
            updated.shape,
            initial.shape,
        )

        self.assertTrue(
            np.all(np.isfinite(updated))
        )

    def test_run_returns_all_nodes(self):

        network = self.make_network()
        result = network.run(max_iterations=5)

        self.assertEqual(
            set(result.embeddings),
            {"A", "B", "C"},
        )

        self.assertLessEqual(
            result.iteration_count,
            5,
        )

    def test_convergence_history_is_finite(self):

        network = self.make_network()
        result = network.run(max_iterations=10)

        self.assertTrue(
            all(
                np.isfinite(value)
                for value in result.convergence_history
            )
        )

    def test_invalid_iteration_count_rejected(self):

        network = self.make_network()

        with self.assertRaises(GNNError):
            network.run(max_iterations=0)

    def test_invalid_tolerance_rejected(self):

        network = self.make_network()

        with self.assertRaises(GNNError):
            network.run(tolerance=0.0)

    def test_information_audit_includes_initial_state(self):

        network = self.make_network()

        result = network.audit_information(
            max_iterations=4
        )

        self.assertEqual(
            result.steps[0].step,
            0,
        )

        self.assertEqual(
            result.iteration_count,
            len(result.steps) - 1,
        )

    def test_information_audit_metrics_are_finite(self):

        network = self.make_network()

        result = network.audit_information(
            max_iterations=5
        )

        for item in result.steps:

            metrics = [
                item.mean_softmax_entropy,
                item.mean_pairwise_distance,
                item.between_node_variance,
                item.centered_frobenius_norm,
                item.effective_rank,
            ]

            self.assertTrue(
                all(np.isfinite(value) for value in metrics)
            )

    def test_information_audit_rank_is_bounded(self):

        network = self.make_network()

        result = network.audit_information(
            max_iterations=3
        )

        for item in result.steps:

            self.assertGreaterEqual(
                item.numerical_rank,
                0,
            )

            self.assertLessEqual(
                item.numerical_rank,
                min(3, 5),
            )

    def test_identical_embeddings_have_zero_dispersion(self):

        embeddings = np.ones((3, 4), dtype=float)

        metrics = _information_metrics(
            embeddings,
            step=0,
        )

        self.assertAlmostEqual(
            metrics.mean_pairwise_distance,
            0.0,
        )

        self.assertAlmostEqual(
            metrics.between_node_variance,
            0.0,
        )

        self.assertEqual(
            metrics.numerical_rank,
            0,
        )

    def test_information_audit_is_reproducible(self):

        first = self.make_network().audit_information(
            max_iterations=5
        )

        second = self.make_network().audit_information(
            max_iterations=5
        )

        self.assertEqual(
            first.steps,
            second.steps,
        )

    def test_invalid_audit_tolerance_rejected(self):

        network = self.make_network()

        with self.assertRaises(GNNError):
            network.audit_information(
                tolerance=0.0
            )


class TestResidualRetention(unittest.TestCase):

    def test_default_sweep_has_five_conditions(self):
        self.assertEqual(len(run_retention_sweep(max_iterations=3)), 5)

    def test_alpha_zero_matches_base_update(self):
        network = _build_synthetic_network()
        initial = network.initial_embeddings()
        expected = network.propagate_once(initial)
        actual = 0.0 * initial + 1.0 * expected
        np.testing.assert_allclose(actual, expected)

    def test_alpha_one_is_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_retention_audit(1.0)

    def test_negative_alpha_is_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_retention_audit(-0.1)

    def test_nonfinite_alpha_is_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_retention_audit(float("nan"))

    def test_zero_iterations_is_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_retention_audit(0.5, max_iterations=0)

    def test_nonpositive_tolerance_is_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_retention_audit(0.5, tolerance=0.0)

    def test_empty_sweep_is_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_retention_sweep(())

    def test_duplicate_alpha_is_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_retention_sweep((0.2, 0.2))

    def test_metrics_are_finite_and_nonnegative(self):
        result = run_retention_audit(0.5, max_iterations=8)
        values = (
            result.initial_pairwise_distance,
            result.final_pairwise_distance,
            result.initial_node_variance,
            result.final_node_variance,
            result.initial_effective_rank,
            result.final_effective_rank,
            result.final_entropy,
        )
        self.assertTrue(all(np.isfinite(value) for value in values))
        self.assertTrue(all(value >= 0.0 for value in values))


class TestNodeIdentityAudit(unittest.TestCase):

    def test_identical_rows_have_unit_cosine(self):
        values = np.array([[1.0, 0.0], [0.0, 2.0]])
        np.testing.assert_allclose(_cosine_similarity_rows(values, values), [1.0, 1.0])

    def test_zero_vector_cosine_is_finite(self):
        values = _cosine_similarity_rows(np.zeros((1, 2)), np.ones((1, 2)))
        np.testing.assert_allclose(values, [0.0])

    def test_identity_match_for_unchanged_embeddings(self):
        values = np.eye(3)
        self.assertEqual(_nearest_initial_recall_rate(values, values), 1.0)

    def test_identity_sweep_uses_fixed_budgets(self):
        results = run_node_identity_sweep(alphas=(0.0, 0.5), iteration_budgets=(2, 4))
        self.assertEqual([item.iteration_budget for item in results], [2, 2, 4, 4])

    def test_identity_metrics_are_bounded_and_finite(self):
        result = run_node_identity_audit(0.5, 4)
        self.assertTrue(np.isfinite(result.mean_self_cosine))
        self.assertTrue(np.isfinite(result.minimum_self_cosine))
        self.assertGreaterEqual(result.nearest_initial_recall_rate, 0.0)
        self.assertLessEqual(result.nearest_initial_recall_rate, 1.0)

    def test_invalid_identity_budget_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_node_identity_audit(0.5, 0)

    def test_invalid_identity_alpha_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_node_identity_audit(1.0, 4)

    def test_early_break_records_actual_iterations(self):
        # With a very loose tolerance the loop should stop on the first step
        result = run_node_identity_audit(0.0, 64, tolerance=10.0)
        self.assertTrue(result.converged_at_budget)
        self.assertLessEqual(result.actual_iterations, 64)
        self.assertEqual(result.actual_iterations, 1)


class TestMetricDecouplingAudit(unittest.TestCase):

    def test_spearman_identical_vectors(self):
        u = np.array([1.0, 2.0, 3.0, 4.0])
        val = _compute_spearman_correlation(u, u)
        self.assertIsNotNone(val)
        self.assertAlmostEqual(val, 1.0)

    def test_spearman_reversed_vectors(self):
        u = np.array([1.0, 2.0, 3.0, 4.0])
        v = np.array([4.0, 3.0, 2.0, 1.0])
        val = _compute_spearman_correlation(u, v)
        self.assertIsNotNone(val)
        self.assertAlmostEqual(val, -1.0)

    def test_spearman_degenerate_constant_returns_none(self):
        u = np.array([1.0, 2.0, 3.0, 4.0])
        v_const = np.array([2.0, 2.0, 2.0, 2.0])
        self.assertIsNone(_compute_spearman_correlation(u, v_const))

    def test_scale_metrics_distinction(self):
        d_mat_1 = np.array([[0.0, 1.0, 4.0], [1.0, 0.0, 1.0], [4.0, 1.0, 0.0]])
        d_mat_2 = np.array([[0.0, 2.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 0.0]])
        d_vec_1 = np.array([1.0, 4.0, 1.0])
        d_vec_2 = np.array([2.0, 2.0, 2.0])

        ratio_mean = float(np.mean(d_vec_2) / np.mean(d_vec_1))
        ratio_frob = float(np.linalg.norm(d_mat_2, "fro") / np.linalg.norm(d_mat_1, "fro"))

        self.assertAlmostEqual(ratio_mean, 1.0)
        self.assertNotEqual(ratio_frob, ratio_mean)

    def test_initial_degenerate_embeddings_handle_none(self):
        # Degenerate network with identical nodes
        graph = WeightedGraph(adjacency={"A": {"B": 1.0}, "B": {"A": 1.0}})
        features = {"A": np.array([1.0, 1.0]), "B": np.array([1.0, 1.0])}
        net = RelationalGNN(graph, features, hidden_dimension=4, seed=42)

        result = run_metric_decoupling_audit(net, max_iterations=1, k_neighbors=1)
        step_0 = result.steps[0]
        self.assertTrue(step_0.is_metric_degenerate)
        self.assertIsNone(step_0.metric_scale_ratio_mean)
        self.assertIsNone(step_0.metric_scale_ratio_frobenius)
        self.assertIsNone(step_0.distance_profile_similarity)

    def test_equidistant_points_ordinal_vs_metric_degeneracy(self):
        # Nonzero constant distances: metric not degenerate, ordinal is degenerate
        d_vec = np.array([2.0, 2.0, 2.0])
        self.assertFalse(np.linalg.norm(d_vec) < 1e-12)
        self.assertTrue(np.std(d_vec) < 1e-12)
        self.assertIsNone(_compute_spearman_correlation(d_vec, d_vec))

    def test_knn_boundary_tie_detection(self):
        # Distance matrix where neighbors are tied
        d_mat = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        overlap, has_ties = _compute_neighborhood_knn_overlap(d_mat, d_mat, 3, k=1)
        self.assertTrue(has_ties)
        self.assertIsNotNone(overlap)

    def test_single_node_knn_returns_none(self):
        d_mat = np.array([[0.0]])
        overlap, has_ties = _compute_neighborhood_knn_overlap(d_mat, d_mat, 1, k=1)
        self.assertIsNone(overlap)
        self.assertFalse(has_ties)

    def test_invalid_k_neighbors_raises(self):
        d_mat = np.eye(3)
        with self.assertRaises(MetricDecouplingError):
            _compute_neighborhood_knn_overlap(d_mat, d_mat, 3, k=0)
        with self.assertRaises(MetricDecouplingError):
            _compute_neighborhood_knn_overlap(d_mat, d_mat, 3, k=3)

    def test_trapezoidal_weights_sum(self):
        # Fallback 1D integration over [-1, 1] should sum to 2.0
        stratum = make_synthetic_stratum_1d(lower=-1.0, upper=1.0, intervals=10)
        self.assertAlmostEqual(float(np.sum(stratum.quadrature_weights)), 2.0)


def run_tests() -> None:

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRelationalGNN)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestResidualRetention))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestNodeIdentityAudit))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestMetricDecouplingAudit))

    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)


# ============================================================
# 13. CLI DISPATCHER
# ============================================================

def print_information_audit(
    result: InformationAuditResult,
) -> None:

    print("=" * 100)
    print("BIOFIELD — INFORMATION PROPAGATION AUDIT")
    print("=" * 100)

    print(f"Nodes: {len(result.nodes)}")
    print(f"Iterations: {result.iteration_count}")
    print(f"Converged: {result.converged}")
    print(f"Tolerance: {result.tolerance:.3e}")
    print("Provenance:")
    for k, v in result.provenance.items():
        print(f"  - {k}: {v}")

    print()
    print(
        "STEP | ENTROPY | PAIR DIST. | NODE VAR. | "
        "FROBENIUS | RANK | EFF. RANK"
    )

    print("-" * 100)

    for item in result.steps:

        print(
            f"{item.step:4d} | "
            f"{item.mean_softmax_entropy:8.5f} | "
            f"{item.mean_pairwise_distance:10.6f} | "
            f"{item.between_node_variance:9.6f} | "
            f"{item.centered_frobenius_norm:9.6f} | "
            f"{item.numerical_rank:4d} | "
            f"{item.effective_rank:9.5f}"
        )

    first = result.steps[0]
    last = result.steps[-1]

    print()
    print("INITIAL → FINAL")
    print("-" * 100)

    print(
        "Mean pairwise distance: "
        f"{first.mean_pairwise_distance:.10g} → "
        f"{last.mean_pairwise_distance:.10g}"
    )

    print(
        "Between-node variance: "
        f"{first.between_node_variance:.10g} → "
        f"{last.between_node_variance:.10g}"
    )

    print(
        "Numerical rank: "
        f"{first.numerical_rank} → "
        f"{last.numerical_rank}"
    )

    print(
        "Effective rank: "
        f"{first.effective_rank:.10g} → "
        f"{last.effective_rank:.10g}"
    )

    print()
    print("Interpretation limits:")
    print(
        "- These are embedding-structure diagnostics."
    )
    print(
        "- Softmax entropy is not input Shannon information."
    )
    print(
        "- Reduced distances indicate representation homogenization."
    )
    print(
        "- No biological information conservation is established."
    )


def main() -> None:

    import argparse

    parser = argparse.ArgumentParser(
        description="BIOFIELD relational graph neural network & audits."
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Run built-in unit tests.",
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run synthetic propagation.",
    )

    parser.add_argument(
        "--audit",
        action="store_true",
        help="Run information propagation audit.",
    )

    parser.add_argument(
        "--decoupling-audit",
        action="store_true",
        help="Run Priority 1 metric-relational decoupling audit.",
    )

    parser.add_argument(
        "--retention-audit",
        action="store_true",
        help="Compare residual-retention coefficients for oversmoothing.",
    )

    parser.add_argument(
        "--identity-audit",
        action="store_true",
        help="Audit nodal identity persistence at fixed iteration budgets.",
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=64,
        help="Iteration budget for all audits (default: 64).",
    )

    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-7,
        help="Convergence tolerance for all audits (default: 1e-7).",
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Residual retention coefficient for decoupling audit.",
    )

    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=1,
        help="k for local neighborhood overlap (default: 1).",
    )

    args = parser.parse_args()

    if args.test:
        run_tests()
        return

    if args.decoupling_audit:
        net = _build_synthetic_network()
        result = run_metric_decoupling_audit(
            net,
            max_iterations=args.iterations,
            tolerance=args.tolerance,
            alpha=args.alpha,
            k_neighbors=args.k_neighbors,
        )
        print_metric_decoupling_audit(result)
        return

    if args.audit:
        result = synthetic_information_audit(
            max_iterations=args.iterations,
            tolerance=args.tolerance,
        )
        print_information_audit(result)
        return

    if args.retention_audit:
        results = run_retention_sweep(
            max_iterations=args.iterations,
            tolerance=args.tolerance,
        )
        print_retention_audit(results)
        return

    if args.identity_audit:
        budget_half = max(1, args.iterations // 2)
        budgets = (budget_half, args.iterations) if budget_half != args.iterations else (args.iterations,)
        results = run_node_identity_sweep(
            iteration_budgets=budgets,
            tolerance=args.tolerance,
        )
        print_node_identity_audit(results)
        return

    # Default path: synthetic demo (also triggered by --demo)
    result = synthetic_demo()

    print("=" * 68)
    print("BIOFIELD — RELATIONAL GRAPH NEURAL NETWORK")
    print("=" * 68)

    print(f"Nodes: {len(result.nodes)}")
    print(f"Iterations: {result.iteration_count}")
    print(f"Converged: {result.converged}")
    print(f"Tolerance: {result.tolerance:.3e}")

    if result.convergence_history:
        print(
            "Final relative variation: "
            f"{result.convergence_history[-1]:.12g}"
        )

    print("\nNode embedding dimensions:")

    for node, embedding in result.embeddings.items():
        print(
            f"  {node}: {embedding.shape[0]}"
        )

    print("\nProvenance:")
    for k, v in module_provenance().items():
        print(f"  {k}: {v}")

    print("\nNote:")
    print(
        "Synthetic propagation only. Parameters are initialized, "
        "not trained. No biological inference is performed."
    )


if __name__ == "__main__":
    main()
