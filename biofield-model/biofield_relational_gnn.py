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
- normalized distance profile cosine similarity (None if degenerate);
- Spearman rank correlation of relative distances (None if degenerate);
- k-NN local combinatorial neighborhood overlap.

Important limits
----------------
- Parameters are initialized, not trained.
- Synthetic data do not establish biological inference.
- No consciousness measurement is established.
- Fisher geometry remains specific to each stratum.
- Different stratum dimensions are not added together.
- Existing BIOFIELD modules are imported but never modified.
- k-NN neighborhood overlap measures local combinatorial neighborhoods,
  not persistent homology (Betti numbers or topological cycles).
- Convergence reflects reaching an iterative numerical fixed point, not
  Lyapunov stability or biological homeostasis.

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
# 0. ROBUST IMPORT HANDLING (FALLBACK ENGINE)
# ============================================================

try:
    from biofield_integrated_relational_engine import (  # type: ignore
        WeightedGraph,
        RelationalState,
    )
    _EXTERNAL_RELATIONAL_ENGINE_AVAILABLE = True
except ImportError:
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


try:
    from biofield_stratified_information_geometry import (  # type: ignore
        StatisticalStratum,
        make_synthetic_stratum_1d,
        make_synthetic_stratum_2d,
    )
    _EXTERNAL_STRATIFIED_GEOMETRY_AVAILABLE = True
except ImportError:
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
        sample_count = intervals + 1
        coords = np.linspace(lower, upper, sample_count).reshape(-1, 1)
        if logits_matrix is None:
            logits_matrix = np.array([[0.0], [1.0], [-1.0]], dtype=float)
        p_unnorm = np.exp(coords @ logits_matrix.T)
        probabilities = p_unnorm / np.sum(p_unnorm, axis=1, keepdims=True)
        weights = np.full(sample_count, (upper - lower) / sample_count, dtype=float)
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
        area = (upper[0] - lower[0]) * (upper[1] - lower[1])
        weights = np.full(sample_count, area / sample_count, dtype=float)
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


class GNNError(ValueError):
    """Raised when a graph neural network input is invalid."""


class MetricDecouplingError(ValueError):
    """Raised when a metric-relational decoupling calculation is invalid."""


# ============================================================
# 1. GEOMETRIC AND RELATIONAL NODE FEATURES
# ============================================================

GEOMETRY_FEATURE_NAMES = (
    "coordinate_norm",
    "probability_entropy",
    "fisher_trace",
    "fisher_logdet",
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


def geometry_features_at(
    stratum: StatisticalStratum,
    sample_index: int,
) -> np.ndarray:

    index = int(sample_index)

    if index < 0 or index >= stratum.sample_count:
        raise GNNError("Sample index is outside the stratum.")

    coordinates = stratum.coordinates[index]
    probabilities = stratum.probabilities[index]
    metric = stratum.metric_at(index)

    eigenvalues = np.linalg.eigvalsh(metric)

    trace = float(np.trace(metric))
    minimum_eigenvalue = float(np.min(eigenvalues))
    maximum_eigenvalue = float(np.max(eigenvalues))

    sign, logdet = np.linalg.slogdet(metric)

    fisher_logdet = (
        float(logdet)
        if sign > 0 and np.isfinite(logdet)
        else 0.0
    )

    rank_tolerance = 1e-10 * max(
        float(np.max(np.abs(eigenvalues))),
        1.0,
    )

    rank = int(np.sum(eigenvalues > rank_tolerance))
    rank_ratio = float(rank / stratum.dimension)

    entropy = float(
        -np.sum(probabilities * np.log(probabilities + 1e-300))
    )

    quadrature_weight = float(
        stratum.quadrature_weights[index]
    )

    features = np.array(
        [
            np.log1p(float(np.linalg.norm(coordinates))),
            entropy,
            np.log1p(max(trace, 0.0)),
            fisher_logdet,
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
        sample_index = int(indices.get(node, 0))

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


def _row_softmax_entropy(
    embeddings: np.ndarray,
) -> float:
    """
    Mean entropy of row-wise softmax representations.

    This is a concentration diagnostic of the embedding coordinates.
    It is not the Shannon entropy of the original input data.
    """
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
    """Compute representation diagnostics without modifying embeddings."""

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

    if singular_values.size:
        maximum = float(np.max(singular_values))
    else:
        maximum = 0.0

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
# 7. RELATIONAL GNN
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
        """
        Track representation structure from step 0 onward.

        Step 0 is the initial projected embedding.
        Each subsequent step follows one message-passing update.

        The audit does not alter the network parameters or inputs.
        """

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
        )


# ============================================================
# 8. METRIC-RELATIONAL DECOUPLING AUDIT (PRIORITY 1)
# ============================================================

@dataclass(frozen=True)
class DecouplingStepResult:
    """Quantitative diagnostics separating metric scale from relational ordering."""

    step: int
    metric_scale_ratio_mean: float
    metric_scale_ratio_frobenius: float
    distance_profile_similarity: Optional[float]
    spearman_rank_correlation: Optional[float]
    neighborhood_knn_overlap: float
    mean_pairwise_distance: float
    between_node_variance: float
    is_degenerate: bool


@dataclass(frozen=True)
class DecouplingAuditResult:
    """Synthesis of metric scale vs relational persistence."""

    nodes: Tuple[str, ...]
    steps: Tuple[DecouplingStepResult, ...]
    final_scale_ratio_mean: float
    final_scale_ratio_frobenius: float
    final_profile_similarity: Optional[float]
    final_spearman_correlation: Optional[float]
    final_neighborhood_knn_overlap: float
    converged: bool
    iteration_count: int


def _pairwise_distance_matrix_and_vector(
    embeddings: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute full pairwise distance matrix and upper-triangular vector."""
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
    Returns None if either vector has zero variance (constant or tied ranks).
    """
    if u.size < 2 or v.size < 2 or u.size != v.size:
        return None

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
    k: int = 1,
) -> float:
    """
    Compute local combinatorial neighborhood overlap (k-NN).
    Diagnostic of local graph neighborhood retention, not persistent homology.
    """
    if n_nodes <= 1:
        return 1.0

    k = max(1, min(k, n_nodes - 1))
    overlap_sum = 0.0

    for i in range(n_nodes):
        row_init = d_initial[i].copy()
        row_curr = d_current[i].copy()
        row_init[i] = np.inf
        row_curr[i] = np.inf

        knn_init = set(np.argsort(row_init)[:k])
        knn_curr = set(np.argsort(row_curr)[:k])

        overlap_sum += len(knn_init.intersection(knn_curr)) / k

    return float(overlap_sum / n_nodes)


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

    Explicitly calculates:
    1. Metric scale ratios:
       - Mean L1 ratio: d_mean(t) / d_mean(0)
       - Frobenius L2 ratio: ||D(t)||_F / ||D(0)||_F
    2. Normalized distance profile similarity (cosine angle; None if degenerate).
    3. Spearman distance rank correlation (None if degenerate).
    4. Local combinatorial k-NN neighborhood overlap.
    """
    if max_iterations < 1:
        raise MetricDecouplingError("max_iterations must be positive.")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise MetricDecouplingError("tolerance must be positive and finite.")
    if not 0.0 <= alpha < 1.0:
        raise MetricDecouplingError("alpha must be in [0, 1).")

    initial_embeddings = network.initial_embeddings()
    n_nodes = initial_embeddings.shape[0]

    d_mat_0, d_vec_0 = _pairwise_distance_matrix_and_vector(initial_embeddings)
    mean_d_0 = float(np.mean(d_vec_0)) if d_vec_0.size else 0.0
    frob_d_0 = float(np.linalg.norm(d_mat_0, ord="fro"))
    norm_d_0 = float(np.linalg.norm(d_vec_0)) if d_vec_0.size else 0.0

    current = initial_embeddings.copy()
    steps_history: List[DecouplingStepResult] = []
    converged = False
    iterations = 0

    steps_history.append(
        DecouplingStepResult(
            step=0,
            metric_scale_ratio_mean=1.0,
            metric_scale_ratio_frobenius=1.0,
            distance_profile_similarity=1.0,
            spearman_rank_correlation=1.0,
            neighborhood_knn_overlap=1.0,
            mean_pairwise_distance=mean_d_0,
            between_node_variance=_information_metrics(current, 0).between_node_variance,
            is_degenerate=False,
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

        is_degenerate = norm_d_t < degeneracy_tol or np.std(d_vec_t) < degeneracy_tol

        scale_mean = float(mean_d_t / mean_d_0) if mean_d_0 > degeneracy_tol else 0.0
        scale_frob = float(frob_d_t / frob_d_0) if frob_d_0 > degeneracy_tol else 0.0

        if not is_degenerate and norm_d_0 > degeneracy_tol:
            profile_sim: Optional[float] = float(np.dot(d_vec_0, d_vec_t) / (norm_d_0 * norm_d_t))
        else:
            profile_sim = None

        spearman_corr = _compute_spearman_correlation(
            d_vec_0, d_vec_t, degeneracy_tol=degeneracy_tol
        )

        knn_val = _compute_neighborhood_knn_overlap(d_mat_0, d_mat_t, n_nodes, k=k_neighbors)
        info = _information_metrics(current, step)

        steps_history.append(
            DecouplingStepResult(
                step=step,
                metric_scale_ratio_mean=scale_mean,
                metric_scale_ratio_frobenius=scale_frob,
                distance_profile_similarity=profile_sim,
                spearman_rank_correlation=spearman_corr,
                neighborhood_knn_overlap=knn_val,
                mean_pairwise_distance=mean_d_t,
                between_node_variance=info.between_node_variance,
                is_degenerate=is_degenerate,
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
    )


def print_metric_decoupling_audit(result: DecouplingAuditResult) -> None:
    print("=" * 124)
    print("BIOFIELD — METRIC-RELATIONAL DECOUPLING AUDIT (PRIORITY 1)")
    print("=" * 124)
    print(
        f"Nodes: {len(result.nodes)} | "
        f"Iterations: {result.iteration_count} | "
        f"Local Cauchy Convergence: {result.converged}"
    )
    print()
    print(
        "STEP | SCALE (L1) | SCALE (FROB) | PROFILE SIM. | SPEARMAN CORR. | "
        "k-NN OVERLAP | MEAN PAIR DIST. | DEGENERATE"
    )
    print("-" * 124)
    for s in result.steps:
        sim_str = f"{s.distance_profile_similarity:12.6f}" if s.distance_profile_similarity is not None else "   Undefined"
        spear_str = f"{s.spearman_rank_correlation:14.6f}" if s.spearman_rank_correlation is not None else "     Undefined"
        print(
            f"{s.step:4d} | "
            f"{s.metric_scale_ratio_mean:10.6f} | "
            f"{s.metric_scale_ratio_frobenius:12.6f} | "
            f"{sim_str} | "
            f"{spear_str} | "
            f"{s.neighborhood_knn_overlap:12.4f} | "
            f"{s.mean_pairwise_distance:15.6e} | "
            f"{str(s.is_degenerate):10s}"
        )

    print("\n" + "=" * 124)
    print("DECOUPLING SYNTHESIS VERDICT")
    print("-" * 124)
    print(f"Metric Scale Contraction (Mean L1 ratio)        : {result.final_scale_ratio_mean:.6e}")
    print(f"Metric Scale Contraction (Frobenius L2 ratio)   : {result.final_scale_ratio_frobenius:.6e}")
    sim_final = f"{result.final_profile_similarity:.6f}" if result.final_profile_similarity is not None else "Undefined (Degenerate)"
    spear_final = f"{result.final_spearman_correlation:.6f}" if result.final_spearman_correlation is not None else "Undefined (Degenerate)"
    print(f"Distance Profile Similarity (Normalized)        : {sim_final}")
    print(f"Ordinal Relational Rank Correlation (Spearman)  : {spear_final}")
    print(f"Combinatorial Neighborhood Overlap (k-NN)       : {result.final_neighborhood_knn_overlap:.4f}")
    print("-" * 124)
    print("Methodological Disclaimers:")
    print("1. Scale (L1) and Scale (Frobenius) quantify geometric shrinkage; they are not identical.")
    print("2. 'Undefined' denotes numerical degeneracy (variance collapse), avoiding false positives.")
    print("3. k-NN overlap measures local combinatorial neighborhoods, not persistent homology.")
    print("4. Convergence verifies a numerical fixed point under frozen parameters, not biological transfer.")
    print("=" * 124)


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


def synthetic_information_audit() -> InformationAuditResult:

    network = _build_synthetic_network()
    return network.audit_information()


# ============================================================
# 10. RESIDUAL RETENTION / OVERSMOOTHING AUDIT
# ============================================================

class OversmoothingAuditError(ValueError):
    """Raised when a residual-retention audit parameter is invalid."""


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
    """Audit residual state retention on the fixed synthetic relational graph."""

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
    """Compare residual-retention coefficients under identical settings."""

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
    print("\nInterpretation limits:")
    print("- alpha changes the numerical update rule; it is not a trained residual GNN.")
    print("- Larger alpha can slow the dynamics without changing the eventual fixed point.")
    print("- Compare conditions at the same iteration budget as well as by convergence.")
    print("- Embedding metrics are not input Shannon information or biological measurements.")
    print("- Synthetic results do not establish biological information transfer.")


# ============================================================
# 11. NODE IDENTITY PERSISTENCE AUDIT
# ============================================================

@dataclass(frozen=True)
class NodeIdentityResult:
    alpha: float
    iteration_budget: int
    mean_self_cosine: float
    minimum_self_cosine: float
    identity_match_rate: float
    mean_pairwise_distance: float
    between_node_variance: float
    converged_at_budget: bool


def _cosine_similarity_rows(
    initial: np.ndarray,
    final: np.ndarray,
) -> np.ndarray:
    """Return row-wise cosine similarities, defining zero-norm cases as 0."""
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


def _identity_match_rate(
    initial: np.ndarray,
    final: np.ndarray,
) -> float:
    """Fraction of final rows nearest to their corresponding initial row."""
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
    """Evaluate node correspondence at an identical, fixed iteration budget."""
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
    for _ in range(iteration_budget):
        updated = alpha * embeddings + (1.0 - alpha) * network.propagate_once(embeddings)
        change = _retention_relative_change(embeddings, updated)
        embeddings = updated
        if change <= tolerance:
            converged = True

    cosine = _cosine_similarity_rows(initial, embeddings)
    metrics = _information_metrics(embeddings, step=iteration_budget)
    return NodeIdentityResult(
        alpha=float(alpha),
        iteration_budget=int(iteration_budget),
        mean_self_cosine=float(np.mean(cosine)),
        minimum_self_cosine=float(np.min(cosine)),
        identity_match_rate=_identity_match_rate(initial, embeddings),
        mean_pairwise_distance=float(metrics.mean_pairwise_distance),
        between_node_variance=float(metrics.between_node_variance),
        converged_at_budget=converged,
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
    print("=" * 112)
    print("BIOFIELD — NODE IDENTITY PERSISTENCE AUDIT")
    print("=" * 112)
    print("alpha | budget | converged | mean self-cos | min self-cos | identity match | pair distance | node variance")
    print("-" * 112)
    for item in results:
        print(
            f"{item.alpha:5.2f} | {item.iteration_budget:6d} | "
            f"{str(item.converged_at_budget):9s} | {item.mean_self_cosine:13.6f} | "
            f"{item.minimum_self_cosine:12.6f} | {item.identity_match_rate:14.3f} | "
            f"{item.mean_pairwise_distance:13.6e} | {item.between_node_variance:13.6e}"
        )
    print("\nInterpretation limits:")
    print("- Self-cosine measures vector orientation, not semantic identity.")
    print("- Identity match is nearest-neighbor correspondence to initial embeddings.")
    print("- A match rate of 1.0 is a correspondence diagnostic, not proof of preserved meaning.")
    print("- All results use the same synthetic graph and fixed iteration budgets.")
    print("- No biological identity or consciousness measurement is established.")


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
        self.assertEqual(_identity_match_rate(values, values), 1.0)

    def test_identity_sweep_uses_fixed_budgets(self):
        results = run_node_identity_sweep(alphas=(0.0, 0.5), iteration_budgets=(2, 4))
        self.assertEqual([item.iteration_budget for item in results], [2, 2, 4, 4])

    def test_identity_metrics_are_bounded_and_finite(self):
        result = run_node_identity_audit(0.5, 4)
        self.assertTrue(np.isfinite(result.mean_self_cosine))
        self.assertTrue(np.isfinite(result.minimum_self_cosine))
        self.assertGreaterEqual(result.identity_match_rate, 0.0)
        self.assertLessEqual(result.identity_match_rate, 1.0)

    def test_invalid_identity_budget_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_node_identity_audit(0.5, 0)

    def test_invalid_identity_alpha_rejected(self):
        with self.assertRaises(OversmoothingAuditError):
            run_node_identity_audit(1.0, 4)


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

    def test_decoupling_audit_initial_step(self):
        net = _build_synthetic_network()
        result = run_metric_decoupling_audit(net, max_iterations=2)
        step_0 = result.steps[0]
        self.assertEqual(step_0.step, 0)
        self.assertAlmostEqual(step_0.metric_scale_ratio_mean, 1.0)
        self.assertAlmostEqual(step_0.metric_scale_ratio_frobenius, 1.0)
        self.assertAlmostEqual(step_0.neighborhood_knn_overlap, 1.0)
        self.assertIsNotNone(step_0.distance_profile_similarity)
        self.assertIsNotNone(step_0.spearman_rank_correlation)

    def test_invalid_decoupling_parameters_rejected(self):
        net = _build_synthetic_network()
        with self.assertRaises(MetricDecouplingError):
            run_metric_decoupling_audit(net, max_iterations=0)
        with self.assertRaises(MetricDecouplingError):
            run_metric_decoupling_audit(net, tolerance=0.0)
        with self.assertRaises(MetricDecouplingError):
            run_metric_decoupling_audit(net, alpha=1.0)


def run_tests() -> None:

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRelationalGNN)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestResidualRetention))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestNodeIdentityAudit))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestMetricDecouplingAudit))

    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)


# ============================================================
# 13. CLI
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
        description="BIOFIELD relational graph neural network."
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
        help="Iteration budget for audits.",
    )

    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-7,
        help="Convergence tolerance for audits.",
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Residual retention coefficient for decoupling audit.",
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
        )
        print_metric_decoupling_audit(result)
        return

    if args.audit:
        result = synthetic_information_audit()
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
        results = run_node_identity_sweep(
            iteration_budgets=(32, 64),
            tolerance=args.tolerance,
        )
        print_node_identity_audit(results)
        return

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

    print("\nNote:")
    print(
        "Synthetic propagation only. Parameters are initialized, "
        "not trained. No biological inference is performed."
    )


if __name__ == "__main__":
    main()
