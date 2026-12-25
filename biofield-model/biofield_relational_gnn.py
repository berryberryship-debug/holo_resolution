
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
Build an independent message-passing interface connecting:

1. biofield_integrated_relational_engine.py
   - WeightedGraph
   - RelationalState

2. biofield_stratified_information_geometry.py
   - StatisticalStratum
   - Fisher information metric
   - Fisher-Rao information geometry

The module implements:
- geometric feature extraction from statistical strata;
- node feature assembly;
- weighted neighborhood aggregation;
- graph message passing;
- node-state updates;
- propagation convergence diagnostics.

Important limits
----------------
- This is a deterministic GNN propagation prototype.
- The parameters are initialized but are not trained.
- No biological data are inferred from synthetic data.
- The network does not establish a consciousness measurement.
- Fisher geometry remains specific to each stratum.
- Different stratum dimensions are represented through a
  common feature summary, not by adding their geometric volumes.
- Existing BIOFIELD modules are imported but never modified.

Dependencies
------------
Python 3.10+
NumPy
Existing BIOFIELD modules:
- biofield_integrated_relational_engine.py
- biofield_stratified_information_geometry.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from biofield_integrated_relational_engine import (
    WeightedGraph,
    RelationalState,
)

from biofield_stratified_information_geometry import (
    StatisticalStratum,
)


class GNNError(ValueError):
    """Raised when a graph neural network input is invalid."""


# ============================================================
# 1. GEOMETRIC NODE FEATURES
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
    """
    Extract a fixed-size feature vector from one sample of a stratum.

    The vector preserves selected local geometric information while
    allowing strata with different dimensions to enter the same GNN.

    This is a feature projection, not a global geometric identification.
    """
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

    if sign > 0 and np.isfinite(logdet):
        fisher_logdet = float(logdet)
    else:
        fisher_logdet = 0.0

    rank_tolerance = 1e-10 * max(
        float(np.max(np.abs(eigenvalues))),
        1.0,
    )

    rank = int(np.sum(eigenvalues > rank_tolerance))
    rank_ratio = float(rank / stratum.dimension)

    entropy = float(
        -np.sum(probabilities * np.log(probabilities))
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
        raise GNNError("Geometric feature extraction produced non-finite values.")

    return features


def relational_state_features(
    state: Optional[RelationalState],
) -> np.ndarray:
    """Extract the four existing relational-state components."""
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
        raise GNNError("Relational state contains non-finite values.")

    return values


def assemble_node_features(
    graph: WeightedGraph,
    strata_by_node: Mapping[str, StatisticalStratum],
    *,
    sample_indices: Optional[Mapping[str, int]] = None,
    relational_states: Optional[Mapping[str, RelationalState]] = None,
) -> Dict[str, np.ndarray]:
    """
    Assemble one feature vector per graph node.

    Every graph node must be associated with a StatisticalStratum.
    Different nodes may refer to different strata and sample indices.

    The resulting feature vector contains:
        9 geometric features
        4 relational-state features
    """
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
    """Ordered node features associated with a WeightedGraph."""

    nodes: Tuple[str, ...]
    matrix: np.ndarray
    feature_dimension: int

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=float)

        if matrix.ndim != 2:
            raise GNNError("Feature matrix must be two-dimensional.")

        if matrix.shape[0] != len(self.nodes):
            raise GNNError("Node count and feature matrix rows differ.")

        if matrix.shape[1] != self.feature_dimension:
            raise GNNError("Feature dimension is inconsistent.")

        if not np.all(np.isfinite(matrix)):
            raise GNNError("Feature matrix contains non-finite values.")

        object.__setattr__(self, "matrix", matrix.copy())


def make_graph_feature_matrix(
    graph: WeightedGraph,
    node_features: Mapping[str, Sequence[float]],
) -> GraphFeatureMatrix:
    """Convert node feature vectors into a stable ordered matrix."""
    nodes = tuple(sorted(graph.nodes))

    missing = [node for node in nodes if node not in node_features]

    if missing:
        raise GNNError(f"Missing node features: {missing}")

    rows = [
        np.asarray(node_features[node], dtype=float)
        for node in nodes
    ]

    if not rows:
        raise GNNError("Graph contains no nodes.")

    dimensions = {row.size for row in rows}

    if len(dimensions) != 1:
        raise GNNError("All node feature vectors must have equal dimensions.")

    if any(row.ndim != 1 for row in rows):
        raise GNNError("Every node feature must be a one-dimensional vector.")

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
    """
    Build a row-normalized weighted adjacency matrix.

    An isolated node receives an all-zero neighborhood row.
    No artificial self-loop is introduced.
    """
    ordered_nodes = tuple(nodes)
    index = {node: i for i, node in enumerate(ordered_nodes)}

    adjacency = np.zeros(
        (len(ordered_nodes), len(ordered_nodes)),
        dtype=float,
    )

    for source in ordered_nodes:
        neighbors = graph.adjacency[source]

        for target, weight in neighbors.items():
            if target not in index:
                raise GNNError(
                    f"Unknown neighbor {target!r} in graph adjacency."
                )

            value = float(weight)

            if not np.isfinite(value) or value < 0.0:
                raise GNNError("Graph weights must be finite and nonnegative.")

            adjacency[index[source], index[target]] = value

    row_sums = np.sum(adjacency, axis=1)

    for i, total in enumerate(row_sums):
        if total > 0.0:
            adjacency[i] /= total

    return adjacency


def aggregate_neighbor_messages(
    adjacency: np.ndarray,
    node_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute weighted mean messages received by each node."""
    adjacency = np.asarray(adjacency, dtype=float)
    embeddings = np.asarray(node_embeddings, dtype=float)

    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise GNNError("Adjacency matrix must be square.")

    if embeddings.ndim != 2:
        raise GNNError("Node embeddings must be a matrix.")

    if adjacency.shape[1] != embeddings.shape[0]:
        raise GNNError("Adjacency and embedding node counts differ.")

    return adjacency @ embeddings


# ============================================================
# 4. GNN PARAMETERS
# ============================================================

@dataclass(frozen=True)
class GNNParameters:
    """Fixed propagation parameters initialized with a reproducible seed."""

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
    """
    Initialize deterministic propagation weights.

    No training or optimization is performed by this function.
    """
    if input_dimension < 1 or hidden_dimension < 1:
        raise GNNError("Network dimensions must be positive.")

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

    bias = np.zeros(hidden_dimension, dtype=float)

    return GNNParameters(
        input_projection=projection,
        self_weights=self_weights,
        message_weights=message_weights,
        bias=bias,
        input_dimension=input_dimension,
        hidden_dimension=hidden_dimension,
    )


# ============================================================
# 5. PROPAGATION AND NODE UPDATE
# ============================================================

@dataclass(frozen=True)
class PropagationResult:
    """Output of one complete graph propagation run."""

    nodes: Tuple[str, ...]
    embeddings: Mapping[str, np.ndarray]
    iteration_count: int
    convergence_history: Tuple[float, ...]
    converged: bool
    tolerance: float


class RelationalGNN:
    """
    Weighted relational message-passing network.

    Update rule:

        m_i(t) = sum_j A_ij h_j(t)

        h_i(t+1) = tanh(
            W_self h_i(t)
            + W_message m_i(t)
            + b
        )

    A is the row-normalized weighted adjacency matrix.

    This is a fixed-parameter propagation network, not a trained model.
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
        """Project input features into the hidden representation space."""
        return np.tanh(
            self.feature_matrix.matrix
            @ self.parameters.input_projection
        )

    def propagate_once(
        self,
        embeddings: np.ndarray,
    ) -> np.ndarray:
        """Perform one weighted message-passing iteration."""
        current = np.asarray(embeddings, dtype=float)

        expected_shape = (
            len(self.nodes),
            self.parameters.hidden_dimension,
        )

        if current.shape != expected_shape:
            raise GNNError(
                f"Embedding shape must be {expected_shape}."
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

    def run(
        self,
        *,
        max_iterations: int = 50,
        tolerance: float = 1e-7,
    ) -> PropagationResult:
        """
        Run message passing until convergence or iteration limit.

        Convergence is measured by the normalized Frobenius variation
        between consecutive embedding matrices.
        """
        if max_iterations < 1:
            raise GNNError("max_iterations must be positive.")

        if tolerance <= 0.0:
            raise GNNError("tolerance must be positive.")

        embeddings = self.initial_embeddings()
        history = []
        converged = False

        for _ in range(max_iterations):
            updated = self.propagate_once(embeddings)

            difference = float(
                np.linalg.norm(updated - embeddings)
            )

            reference = max(
                float(np.linalg.norm(embeddings)),
                1e-12,
            )

            relative_change = difference / reference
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


# ============================================================
# 6. SYNTHETIC DEMONSTRATION
# ============================================================

def synthetic_demo() -> PropagationResult:
    """
    Demonstrate the GNN with a small synthetic relational graph.

    The graph and statistical strata are illustrative only.
    """
    graph = WeightedGraph(
        adjacency={
            "A": {"B": 0.8, "C": 0.2},
            "B": {"A": 0.8, "C": 0.5},
            "C": {"A": 0.2, "B": 0.5},
        }
    )

    from biofield_stratified_information_geometry import (
        make_synthetic_stratum_1d,
        make_synthetic_stratum_2d,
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

    network = RelationalGNN(
        graph,
        features,
        hidden_dimension=8,
        seed=20261225,
    )

    return network.run()


# ============================================================
# 7. TESTS
# ============================================================

def run_tests() -> None:
    import unittest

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

        def test_feature_matrix_shape(self):
            matrix = make_graph_feature_matrix(
                self.graph,
                self.features,
            )
            self.assertEqual(matrix.matrix.shape, (3, 3))

        def test_feature_matrix_node_order(self):
            matrix = make_graph_feature_matrix(
                self.graph,
                self.features,
            )
            self.assertEqual(matrix.nodes, ("A", "B", "C"))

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
            first = initialize_parameters(3, 4, seed=42)
            second = initialize_parameters(3, 4, seed=42)

            np.testing.assert_allclose(
                first.input_projection,
                second.input_projection,
            )

        def test_initial_embedding_shape(self):
            network = RelationalGNN(
                self.graph,
                self.features,
                hidden_dimension=5,
            )
            self.assertEqual(
                network.initial_embeddings().shape,
                (3, 5),
            )

        def test_one_propagation_preserves_shape(self):
            network = RelationalGNN(
                self.graph,
                self.features,
                hidden_dimension=5,
            )
            initial = network.initial_embeddings()
            updated = network.propagate_once(initial)

            self.assertEqual(updated.shape, initial.shape)
            self.assertTrue(np.all(np.isfinite(updated)))

        def test_run_returns_all_nodes(self):
            network = RelationalGNN(
                self.graph,
                self.features,
                hidden_dimension=5,
            )
            result = network.run(max_iterations=5)

            self.assertEqual(
                set(result.embeddings),
                {"A", "B", "C"},
            )
            self.assertLessEqual(result.iteration_count, 5)

        def test_convergence_history_is_finite(self):
            network = RelationalGNN(
                self.graph,
                self.features,
                hidden_dimension=5,
            )
            result = network.run(max_iterations=10)

            self.assertTrue(
                all(
                    np.isfinite(value)
                    for value in result.convergence_history
                )
            )

        def test_invalid_iteration_count_rejected(self):
            network = RelationalGNN(
                self.graph,
                self.features,
            )
            with self.assertRaises(GNNError):
                network.run(max_iterations=0)

        def test_invalid_tolerance_rejected(self):
            network = RelationalGNN(
                self.graph,
                self.features,
            )
            with self.assertRaises(GNNError):
                network.run(tolerance=0.0)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestRelationalGNN
    )

    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)


# ============================================================
# 8. CLI
# ============================================================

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
        help="Run the synthetic propagation demonstration.",
    )

    args = parser.parse_args()

    if args.test:
        run_tests()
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
        print(f"  {node}: {embedding.shape[0]}")

    print("\nNote:")
    print(
        "Synthetic propagation only. Parameters are initialized, "
        "not trained. No biological inference is performed."
    )


if __name__ == "__main__":
    main()
