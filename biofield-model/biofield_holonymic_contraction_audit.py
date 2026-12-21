#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — Holonymic Contraction and Energy Audit (Unified Engine)
Author: Xioranne Lessard
Laboratory: Axiomes Base Labs

Purpose
-------
Synthetic mathematical/algorithmic audit of eight related questions:

1. contraction of an informational structure;
2. expansion of telemetry granularity with distance;
3. preservation of a graph-level holonymic organization;
4. decrease of available energy during propagation;
5. distinction between inner and outer radial limits;
6. possible overlap of radial domains;
7. asymmetry between formation and reactivation energy;
8. reduction of reactivation cost with repetition, approaching a plateau.

This is an exploratory computational model. It does NOT establish:
- physical memory propagation outside the brain;
- a biological conversion law between distance and energy;
- an externally stored memory code;
- experimental preservation of a semantic or lived holonymic signature.

The graph signature implemented here preserves canonical node labels and
directed edge relations. It does not encode or prove semantic meaning.

Unified Architecture:
- Full preservation of exact analytical limit tests and interpolated thresholds.
- EnergyProfile supports both auto-consistent scaling (V0 = h0 ** dimensions)
  and backward-compatible explicit initial_cell_volume specification.
- Multigraph edge topology and canonical SHA-256 payload preserved.

Run:
    python biofield_holonymic_contraction_audit.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_EPS = 1e-12


def require_finite(value: float, name: str) -> float:
    """Return value as float after rejecting NaN and infinities."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def require_positive(value: float, name: str) -> float:
    """Validate a strictly positive finite scalar."""
    value = require_finite(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} must be > 0")
    return value


def require_nonnegative(value: float, name: str) -> float:
    """Validate a nonnegative finite scalar."""
    value = require_finite(value, name)
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0")
    return value


def require_probability(value: float, name: str) -> float:
    """Validate a scalar in [0, 1]."""
    value = require_finite(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


# ---------------------------------------------------------------------------
# Telemetry granularity
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PiecewiseLogGradient:
    """
    Piecewise-constant logarithmic granularity gradient.

    Each pair is (distance_start_m, gradient_per_m). The first start must
    be zero and starts must be strictly increasing. Gradients may change
    sign, allowing contraction, expansion, or mixed profiles.

    Note: the profile is discontinuous at segment boundaries by design;
    k(r) is a piecewise-constant function, not necessarily continuous.
    """
    segments: Tuple[Tuple[float, float], ...]

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("segments must not be empty")
        previous = -math.inf
        for start, gradient in self.segments:
            require_nonnegative(start, "segment start")
            require_finite(gradient, "segment gradient")
            if start <= previous:
                raise ValueError("segment starts must be strictly increasing")
            previous = start
        if abs(self.segments[0][0]) > _EPS:
            raise ValueError("the first segment must start at distance 0")

    def integral(self, distance_m: float) -> float:
        """Integrate the piecewise gradient from 0 to distance_m."""
        distance_m = require_nonnegative(distance_m, "distance_m")
        total = 0.0
        for index, (start, gradient) in enumerate(self.segments):
            if distance_m <= start:
                break
            end = (
                self.segments[index + 1][0]
                if index + 1 < len(self.segments)
                else distance_m
            )
            width = max(0.0, min(distance_m, end) - start)
            total += gradient * width
            if distance_m <= end:
                break
        return total


def telemetry_resolution(
    distance_m: float,
    h0_m: float,
    profile: PiecewiseLogGradient,
) -> float:
    """Return h(r) = h0 * exp(integral_0^r k(u) du)."""
    distance_m = require_nonnegative(distance_m, "distance_m")
    h0_m = require_positive(h0_m, "h0_m")
    exponent = profile.integral(distance_m)
    result = h0_m * math.exp(exponent)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("telemetry resolution overflowed or became invalid")
    return result


def telemetry_cell_volume(
    distance_m: float,
    h0_m: float,
    profile: PiecewiseLogGradient,
    dimensions: int = 3,
) -> float:
    """
    Synthetic isotropic cell-volume proxy: h(r)**dimensions.

    This is a geometric quantity, not a physical biological volume.
    """
    if not isinstance(dimensions, int) or dimensions < 1:
        raise ValueError("dimensions must be a positive integer")
    h = telemetry_resolution(distance_m, h0_m, profile)
    return h ** dimensions


# ---------------------------------------------------------------------------
# Contracted informational structure
# ---------------------------------------------------------------------------

def contracted_scales(
    initial_scales: Sequence[float],
    distance_m: float,
    contraction_rate_per_m: float,
) -> Tuple[float, ...]:
    """
    Contract each positive scale according to
        s_i(d) = s_i(0) * exp(-lambda * d).
    """
    distance_m = require_nonnegative(distance_m, "distance_m")
    contraction_rate_per_m = require_nonnegative(
        contraction_rate_per_m, "contraction_rate_per_m"
    )
    if not initial_scales:
        raise ValueError("initial_scales must not be empty")
    factor = math.exp(-contraction_rate_per_m * distance_m)
    values = tuple(
        require_positive(scale, "initial scale") * factor
        for scale in initial_scales
    )
    return values


def structure_extent(scales: Sequence[float]) -> float:
    """Euclidean extent of a vector of positive structural scales."""
    if not scales:
        raise ValueError("scales must not be empty")
    values = [require_positive(x, "scale") for x in scales]
    return math.sqrt(sum(x * x for x in values))


# ---------------------------------------------------------------------------
# Holonymic graph and graph-level signature
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HolonymicGraph:
    """
    A directed labelled graph used as a synthetic relational structure.

    Duplicate directed edges are preserved intentionally (multigraph).
    Coordinates, distances, weights and semantic meaning are not represented.
    """
    nodes: Tuple[str, ...]
    edges: Tuple[Tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError("graph must contain at least one node")
        if any(not isinstance(node, str) or not node for node in self.nodes):
            raise ValueError("node labels must be non-empty strings")
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("node labels must be unique")
        node_set = set(self.nodes)
        for edge in self.edges:
            if (
                not isinstance(edge, tuple)
                or len(edge) != 2
                or edge[0] not in node_set
                or edge[1] not in node_set
            ):
                raise ValueError("each edge must connect two declared nodes")

    def canonical_payload(self) -> Dict[str, object]:
        """Canonical graph representation; coordinates are not represented."""
        return {
            "nodes": sorted(self.nodes),
            "edges": sorted([list(edge) for edge in self.edges]),
        }

    def signature(self) -> str:
        """SHA-256 signature of labels and directed relations only."""
        payload = json.dumps(
            self.canonical_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def contract_graph(
    graph: HolonymicGraph,
    distance_m: float,
    contraction_rate_per_m: float,
) -> Tuple[HolonymicGraph, float]:
    """
    Return the same relational graph and its scalar contraction factor.

    Graph topology and labels are preserved; the contraction factor is a
    separate geometric descriptor. Negative distances are rejected.
    """
    if not isinstance(graph, HolonymicGraph):
        raise TypeError("graph must be a HolonymicGraph")
    distance_m = require_nonnegative(distance_m, "distance_m")
    contraction_rate_per_m = require_nonnegative(
        contraction_rate_per_m, "contraction_rate_per_m"
    )
    factor = math.exp(-contraction_rate_per_m * distance_m)
    return graph, factor


def encode_holonymic_code(graph: HolonymicGraph) -> str:
    """Encode the canonical graph payload as URL-safe base64 JSON."""
    raw = json.dumps(
        graph.canonical_payload(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_holonymic_code(code: str) -> HolonymicGraph:
    """Decode and validate a URL-safe base64 graph payload."""
    if not isinstance(code, str) or not code:
        raise ValueError("code must be a non-empty string")
    try:
        raw = base64.b64decode(code.encode("ascii"), altchars=b"-_", validate=True)
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeEncodeError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("invalid holonymic code") from exc
    if not isinstance(payload, dict) or set(payload) != {"nodes", "edges"}:
        raise ValueError("invalid holonymic payload schema")
    nodes = payload["nodes"]
    edges = payload["edges"]
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("nodes and edges must be lists")
    if any(not isinstance(node, str) for node in nodes):
        raise ValueError("node labels must be strings")
    normalized_edges: List[Tuple[str, str]] = []
    for edge in edges:
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or any(not isinstance(item, str) for item in edge)
        ):
            raise ValueError("each edge must be a two-string list")
        normalized_edges.append((edge[0], edge[1]))
    return HolonymicGraph(tuple(nodes), tuple(normalized_edges))


# ---------------------------------------------------------------------------
# Energy profile and limiting distance
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnergyProfile:
    """
    Parameters for a synthetic, monotone non-increasing energy profile.

    Supports both:
    1. Automatic consistent reference volume: V0 = h0 ** dimensions (if initial_cell_volume is None).
    2. Backward-compatible explicit volume: initial_cell_volume = V0 > 0.
    """
    initial_energy: float
    baseline_loss_per_m: float
    kappa0: float
    initial_cell_volume: Optional[float] = None
    beta: float = 1.0

    def __post_init__(self) -> None:
        require_nonnegative(self.initial_energy, "initial_energy")
        require_nonnegative(self.baseline_loss_per_m, "baseline_loss_per_m")
        require_nonnegative(self.kappa0, "kappa0")
        if self.initial_cell_volume is not None:
            require_positive(self.initial_cell_volume, "initial_cell_volume")
        require_nonnegative(self.beta, "beta")


def compute_energy_profile(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    h0_m: float,
    granularity: PiecewiseLogGradient,
    dimensions: int = 3,
) -> Tuple[Tuple[float, float, float], ...]:
    """
    Compute (distance, cell_volume, available_energy).

    Energy loss is cumulative:
      E(d) = E0 - integral_0^d [baseline_loss + kappa0 *
             (cell_volume(u)/V0)^beta] du
    where V0 is profile.initial_cell_volume if specified, else h0 ** dimensions.

    The integral is evaluated by the trapezoidal rule over the supplied
    ordered distance samples. The result is clipped at zero.
    """
    if not isinstance(dimensions, int) or dimensions < 1:
        raise ValueError("dimensions must be a positive integer")
    if not distances_m:
        raise ValueError("distances_m must not be empty")
    distances = [require_nonnegative(d, "distance") for d in distances_m]
    if any(b <= a for a, b in zip(distances, distances[1:])):
        raise ValueError("distances_m must be strictly increasing")
    if abs(distances[0]) > _EPS:
        raise ValueError("distances_m must start at 0")

    h0_m = require_positive(h0_m, "h0_m")
    effective_v0 = (
        profile.initial_cell_volume
        if profile.initial_cell_volume is not None
        else (h0_m ** dimensions)
    )

    def rate(distance: float) -> Tuple[float, float]:
        cell = telemetry_cell_volume(distance, h0_m, granularity, dimensions)
        ratio = cell / effective_v0
        cost = profile.kappa0 * (ratio ** profile.beta)
        return cell, profile.baseline_loss_per_m + cost

    energy = profile.initial_energy
    first_cell, previous_rate = rate(distances[0])
    rows: List[Tuple[float, float, float]] = [(distances[0], first_cell, energy)]
    previous_distance = distances[0]

    for distance in distances[1:]:
        cell, current_rate = rate(distance)
        delta = distance - previous_distance
        energy = max(0.0, energy - 0.5 * (previous_rate + current_rate) * delta)
        rows.append((distance, cell, energy))
        previous_distance = distance
        previous_rate = current_rate
    return tuple(rows)


def find_energy_limit(
    profile_rows: Sequence[Tuple[float, float, float]],
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """
    Return the first sampled distance where energy is at/below threshold.
    Returns None if the threshold is not reached in the sampled domain.
    """
    minimum_energy = require_nonnegative(minimum_energy, "minimum_energy")
    if not profile_rows:
        raise ValueError("profile_rows must not be empty")
    previous_distance = -math.inf
    previous_energy = math.inf
    for distance, _cell, energy in profile_rows:
        distance = require_nonnegative(distance, "distance")
        energy = require_nonnegative(energy, "energy")
        if distance <= previous_distance:
            raise ValueError("profile distances must be strictly increasing")
        if energy > previous_energy + _EPS:
            raise ValueError("energy profile must be monotone non-increasing")
        if energy <= minimum_energy:
            return distance
        previous_distance = distance
        previous_energy = energy
    return None


def find_energy_limit_interpolated(
    profile_rows: Sequence[Tuple[float, float, float]],
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """
    Estimate the distance at which energy crosses the threshold by linear
    interpolation between consecutive samples.

    Returns None if the threshold is not reached in the sampled domain.
    """
    minimum_energy = require_nonnegative(minimum_energy, "minimum_energy")
    if not profile_rows:
        raise ValueError("profile_rows must not be empty")

    previous_distance: Optional[float] = None
    previous_energy: Optional[float] = None

    for distance, _cell, energy in profile_rows:
        distance = require_nonnegative(distance, "distance")
        energy = require_nonnegative(energy, "energy")

        if previous_distance is not None and previous_energy is not None:
            if distance <= previous_distance:
                raise ValueError("profile distances must be strictly increasing")
            if energy > previous_energy + _EPS:
                raise ValueError("energy profile must be monotone non-increasing")

            if energy <= minimum_energy:
                if abs(energy - previous_energy) <= _EPS:
                    return distance
                fraction = (previous_energy - minimum_energy) / (
                    previous_energy - energy
                )
                return previous_distance + fraction * (distance - previous_distance)

        elif energy <= minimum_energy:
            return distance

        previous_distance = distance
        previous_energy = energy

    return None


# ---------------------------------------------------------------------------
# Inner / outer radial domains and overlap
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RadialDomain:
    """One-dimensional radial interval [start_m, end_m]."""
    start_m: float
    end_m: float

    def __post_init__(self) -> None:
        start = require_nonnegative(self.start_m, "start_m")
        end = require_nonnegative(self.end_m, "end_m")
        if end < start:
            raise ValueError("end_m must be >= start_m")

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m


def radial_overlap_length(first: RadialDomain, second: RadialDomain) -> float:
    """Length of overlap between two radial intervals."""
    if not isinstance(first, RadialDomain) or not isinstance(second, RadialDomain):
        raise TypeError("both arguments must be RadialDomain instances")
    return max(0.0, min(first.end_m, second.end_m) - max(first.start_m, second.start_m))


def radial_overlap_fraction(first: RadialDomain, second: RadialDomain) -> float:
    """Overlap length divided by the union length (1D interval Jaccard ratio)."""
    overlap = radial_overlap_length(first, second)
    union = first.length_m + second.length_m - overlap
    if union <= _EPS:
        return 1.0
    return overlap / union


# ---------------------------------------------------------------------------
# Availability, formation and reactivation energy
# ---------------------------------------------------------------------------

def latent_availability(
    depth: float,
    depth_scale: float,
    baseline: float = 1.0,
) -> float:
    """Synthetic availability decay A(d) = baseline * exp(-d/depth_scale)."""
    depth = require_nonnegative(depth, "depth")
    depth_scale = require_positive(depth_scale, "depth_scale")
    baseline = require_probability(baseline, "baseline")
    return baseline * math.exp(-depth / depth_scale)


def formation_energy(
    depth: float,
    base_energy: float,
    formation_cost_per_depth: float,
) -> float:
    """Formation cost E_form = E_base + c_form * depth."""
    depth = require_nonnegative(depth, "depth")
    base_energy = require_nonnegative(base_energy, "base_energy")
    formation_cost_per_depth = require_nonnegative(
        formation_cost_per_depth, "formation_cost_per_depth"
    )
    return base_energy + formation_cost_per_depth * depth


def reactivation_energy(
    depth: float,
    minimum_energy: float,
    reconstruction_energy: float,
    repetition_count: int,
    learning_rate: float,
) -> float:
    """
    Synthetic reactivation cost:
      E_react(n) = E_min + E_reconstruction / (1 + learning_rate*n).

    Depth is validated and retained as a state descriptor, but does not
    currently enter this particular equation. A depth-dependent law would
    require an additional explicit parameter and empirical justification.
    """
    require_nonnegative(depth, "depth")
    minimum_energy = require_nonnegative(minimum_energy, "minimum_energy")
    reconstruction_energy = require_nonnegative(
        reconstruction_energy, "reconstruction_energy"
    )
    if not isinstance(repetition_count, int) or repetition_count < 0:
        raise ValueError("repetition_count must be a nonnegative integer")
    learning_rate = require_nonnegative(learning_rate, "learning_rate")
    return minimum_energy + reconstruction_energy / (
        1.0 + learning_rate * repetition_count
    )


# ---------------------------------------------------------------------------
# Synthetic demonstration
# ---------------------------------------------------------------------------

def synthetic_holonymic_graph() -> HolonymicGraph:
    """Return a small deterministic graph for reproducible demonstrations."""
    return HolonymicGraph(
        nodes=("whole", "sensory_trace", "configuration", "availability"),
        edges=(
            ("whole", "sensory_trace"),
            ("whole", "configuration"),
            ("configuration", "availability"),
            ("availability", "sensory_trace"),
        ),
    )


def execute_full_biofield_audit() -> Dict[str, object]:
    """Run a deterministic synthetic example and return its key outputs."""
    graph = synthetic_holonymic_graph()
    signature_before = graph.signature()
    contracted, contraction_factor = contract_graph(
        graph, distance_m=0.75, contraction_rate_per_m=0.8
    )
    signature_after = contracted.signature()

    granularity = PiecewiseLogGradient(
        segments=((0.0, 0.35), (0.5, 0.15))
    )
    distances = tuple(i / 100.0 for i in range(101))
    energy = EnergyProfile(
        initial_energy=20.0,
        baseline_loss_per_m=0.15,
        kappa0=0.08,
        initial_cell_volume=1.0,
        beta=0.5,
    )
    energy_rows = compute_energy_profile(
        distances, energy, h0_m=1.0, granularity=granularity, dimensions=3
    )
    energy_limit = find_energy_limit(energy_rows, minimum_energy=0.0)
    energy_limit_interp = find_energy_limit_interpolated(energy_rows, minimum_energy=0.0)

    inner = RadialDomain(0.0, 0.8)
    outer = RadialDomain(0.55, 1.4)

    return {
        "graph_signature_preserved": signature_before == signature_after,
        "contraction_factor": contraction_factor,
        "final_telemetry_resolution": telemetry_resolution(
            1.0, 1.0, granularity
        ),
        "final_available_energy": energy_rows[-1][2],
        "energy_limit_m": energy_limit,
        "energy_limit_interpolated_m": energy_limit_interp,
        "radial_overlap_length_m": radial_overlap_length(inner, outer),
        "radial_overlap_fraction": radial_overlap_fraction(inner, outer),
        "formation_energy": formation_energy(0.7, 1.0, 0.4),
        "reactivation_energy_n0": reactivation_energy(0.7, 0.2, 1.4, 0, 0.3),
        "reactivation_energy_n20": reactivation_energy(0.7, 0.2, 1.4, 20, 0.3),
    }


# ---------------------------------------------------------------------------
# Full Test Suite: HCT-01 to HCT-13 + Analytical Limit & Invariant Tests
# ---------------------------------------------------------------------------

class TestHolonymicContractionAudit(unittest.TestCase):

    def setUp(self) -> None:
        self.graph = synthetic_holonymic_graph()
        self.profile = PiecewiseLogGradient(((0.0, 0.2),))
        self.energy_profile = EnergyProfile(
            initial_energy=10.0,
            baseline_loss_per_m=0.1,
            kappa0=0.05,
            initial_cell_volume=1.0,
            beta=1.0,
        )

    # HCT-01 — structural contraction is positive and non-increasing.
    def test_hct_01_structural_contraction(self) -> None:
        initial = (1.0, 2.0, 3.0)
        contracted = contracted_scales(initial, 2.0, 0.5)
        self.assertTrue(all(x > 0 for x in contracted))
        self.assertLess(structure_extent(contracted), structure_extent(initial))

    # HCT-02 — contraction is identity at zero distance.
    def test_hct_02_zero_distance_identity(self) -> None:
        initial = (0.4, 1.2, 2.1)
        self.assertEqual(contracted_scales(initial, 0.0, 0.8), initial)

    # HCT-03 — positive telemetry gradient expands cell granularity.
    def test_hct_03_telemetry_granularity_expansion(self) -> None:
        h_near = telemetry_resolution(0.0, 0.01, self.profile)
        h_far = telemetry_resolution(1.0, 0.01, self.profile)
        self.assertGreater(h_far, h_near)
        self.assertGreater(
            telemetry_cell_volume(1.0, 0.01, self.profile),
            telemetry_cell_volume(0.0, 0.01, self.profile),
        )

    # HCT-04 — a negative gradient contracts granularity.
    def test_hct_04_negative_gradient_contracts_granularity(self) -> None:
        profile = PiecewiseLogGradient(((0.0, -0.3),))
        self.assertLess(
            telemetry_resolution(1.0, 1.0, profile),
            telemetry_resolution(0.0, 1.0, profile),
        )

    # HCT-05 — graph-level holonymic signature is preserved by contraction.
    def test_hct_05_holonymic_signature_preservation(self) -> None:
        before = self.graph.signature()
        contracted, factor = contract_graph(self.graph, 1.0, 0.7)
        self.assertGreater(factor, 0.0)
        self.assertLess(factor, 1.0)
        self.assertEqual(before, contracted.signature())

    # HCT-06 — encoded graph code round-trips without relational loss.
    def test_hct_06_holonymic_code_round_trip(self) -> None:
        decoded = decode_holonymic_code(encode_holonymic_code(self.graph))
        self.assertEqual(self.graph.signature(), decoded.signature())

    # HCT-07 — telemetry-cell cost can increase with distance.
    def test_hct_07_increasing_marginal_telemetry_cost(self) -> None:
        rows = compute_energy_profile(
            (0.0, 0.5, 1.0), self.energy_profile, 1.0, self.profile
        )
        self.assertGreater(rows[-1][1], rows[0][1])
        self.assertLess(rows[-1][2], rows[0][2])

    # HCT-08 — energy remains nonnegative and monotone non-increasing.
    def test_hct_08_energy_nonnegative_and_monotone(self) -> None:
        distances = tuple(i / 20 for i in range(21))
        rows = compute_energy_profile(
            distances, self.energy_profile, 1.0, self.profile
        )
        energies = [row[2] for row in rows]
        self.assertTrue(all(value >= 0.0 for value in energies))
        self.assertTrue(all(b <= a + _EPS for a, b in zip(energies, energies[1:])))

    # HCT-09 — inner and outer radial domains remain distinct objects.
    def test_hct_09_inner_outer_limits_distinct(self) -> None:
        inner = RadialDomain(0.0, 0.6)
        outer = RadialDomain(0.9, 1.5)
        self.assertNotEqual(inner, outer)
        self.assertEqual(radial_overlap_length(inner, outer), 0.0)

    # HCT-10 — radial overlap is bounded and symmetric.
    def test_hct_10_radial_overlap(self) -> None:
        first = RadialDomain(0.0, 1.0)
        second = RadialDomain(0.5, 1.5)
        self.assertAlmostEqual(radial_overlap_length(first, second), 0.5)
        self.assertAlmostEqual(radial_overlap_length(second, first), 0.5)
        fraction = radial_overlap_fraction(first, second)
        self.assertTrue(0.0 <= fraction <= 1.0)

    # HCT-11 — moderate depth can coexist with nonzero latent availability.
    def test_hct_11_moderate_depth_latent_availability(self) -> None:
        availability = latent_availability(0.5, 2.0, 0.9)
        self.assertGreater(availability, 0.0)
        self.assertLess(availability, 0.9)

    # HCT-12 — formation and reactivation costs are not forced to be equal.
    def test_hct_12_formation_reactivation_asymmetry(self) -> None:
        formed = formation_energy(0.8, 1.0, 0.5)
        reactivated = reactivation_energy(0.8, 0.2, 0.8, 3, 0.4)
        self.assertNotAlmostEqual(formed, reactivated)

    # HCT-13 — repetition lowers reactivation cost toward a plateau.
    def test_hct_13_reactivation_repetition_plateau(self) -> None:
        values = [
            reactivation_energy(0.6, 0.25, 1.5, n, 0.25)
            for n in (0, 1, 5, 20, 100)
        ]
        self.assertTrue(all(b < a for a, b in zip(values, values[1:])))
        self.assertGreaterEqual(values[-1], 0.25)
        self.assertLess(values[-1] - 0.25, values[0] - 0.25)

    # --- Analytical Limits, Interpolation and Scale Invariance Tests ---

    def test_constant_gradient_has_exact_solution(self) -> None:
        profile = PiecewiseLogGradient(((0.0, 0.4),))
        h0 = 2.0
        distance = 1.5
        expected = h0 * math.exp(0.4 * distance)
        actual = telemetry_resolution(distance, h0, profile)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_zero_gradient_preserves_resolution(self) -> None:
        profile = PiecewiseLogGradient(((0.0, 0.0),))
        h0 = 0.25
        for distance in (0.0, 0.5, 1.0, 10.0):
            self.assertAlmostEqual(
                telemetry_resolution(distance, h0, profile),
                h0,
                places=12,
            )

    def test_cell_volume_matches_resolution_power(self) -> None:
        profile = PiecewiseLogGradient(((0.0, 0.2),))
        distance = 0.75
        h0 = 1.4
        dimensions = 3
        h = telemetry_resolution(distance, h0, profile)
        volume = telemetry_cell_volume(distance, h0, profile, dimensions)
        self.assertAlmostEqual(volume, h ** dimensions, places=12)

    def test_reactivation_limit_is_minimum_energy(self) -> None:
        minimum = 0.35
        value = reactivation_energy(
            depth=1.0,
            minimum_energy=minimum,
            reconstruction_energy=2.0,
            repetition_count=10_000_000,
            learning_rate=0.2,
        )
        self.assertGreaterEqual(value, minimum)
        self.assertAlmostEqual(value, minimum, places=5)

    def test_radial_overlap_for_identical_domains(self) -> None:
        domain = RadialDomain(0.2, 1.1)
        self.assertAlmostEqual(
            radial_overlap_length(domain, domain),
            domain.length_m,
        )
        self.assertAlmostEqual(
            radial_overlap_fraction(domain, domain),
            1.0,
        )

    def test_radial_overlap_for_adjacent_domains(self) -> None:
        first = RadialDomain(0.0, 1.0)
        second = RadialDomain(1.0, 2.0)
        self.assertEqual(radial_overlap_length(first, second), 0.0)

    def test_energy_clips_at_zero(self) -> None:
        profile = EnergyProfile(
            initial_energy=0.01,
            baseline_loss_per_m=10.0,
            kappa0=0.0,
            beta=1.0,
        )
        rows = compute_energy_profile(
            distances_m=(0.0, 1.0),
            profile=profile,
            h0_m=1.0,
            granularity=PiecewiseLogGradient(((0.0, 0.0),)),
        )
        self.assertEqual(rows[-1][2], 0.0)

    def test_zero_contraction_rate_is_identity(self) -> None:
        initial = (1.5, 2.5, 3.5)
        contracted = contracted_scales(initial, 5.0, 0.0)
        self.assertEqual(contracted, initial)

    def test_reference_volume_is_consistent(self) -> None:
        """V(0) / V0 must equal 1 when initial_cell_volume is omitted."""
        profile = EnergyProfile(
            initial_energy=5.0,
            baseline_loss_per_m=0.1,
            kappa0=0.2,
            beta=1.0,
        )
        rows = compute_energy_profile(
            distances_m=(0.0, 0.5),
            profile=profile,
            h0_m=2.0,
            granularity=PiecewiseLogGradient(((0.0, 0.0),)),
            dimensions=3,
        )
        self.assertAlmostEqual(rows[0][1], 8.0, places=12)

    def test_interpolated_energy_limit_accuracy(self) -> None:
        """Interpolation must locate the zero crossing between discrete steps."""
        profile = EnergyProfile(
            initial_energy=1.0,
            baseline_loss_per_m=1.0,
            kappa0=0.0,
            beta=1.0,
        )
        # Loss rate is exactly 1.0 per meter, crossing at d = 1.0
        rows = compute_energy_profile(
            distances_m=(0.0, 0.7, 1.4),
            profile=profile,
            h0_m=1.0,
            granularity=PiecewiseLogGradient(((0.0, 0.0),)),
        )
        interpolated = find_energy_limit_interpolated(rows, minimum_energy=0.0)
        self.assertIsNotNone(interpolated)
        assert interpolated is not None
        self.assertAlmostEqual(interpolated, 1.0, places=10)


def main() -> None:
    print("BIOFIELD MODEL — Holonymic Contraction and Energy Audit (Unified Engine)")
    print("=" * 72)
    results = execute_full_biofield_audit()
    for key, value in results.items():
        print(f"{key}: {value}")
    print("\nRunning HCT & Extended Verification Unit Tests...")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestHolonymicContractionAudit
    )
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
