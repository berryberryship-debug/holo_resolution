#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — Holonymic Contraction, Energy Audit & Associative Reactivation
Author: Xioranne Lessard
Laboratory: Axiomes Base Labs
Version: Unified Engine v2.3 (Audited Corrections & Hardened Coverage)

Architecture (4 layers)
-----------------------
Layer 1 — Holonymic structure:
    Contraction, geometry, canonical graph signature, and topological conservation.
Layer 2 — Energy and depth:
    Formation energy, latent availability, and reactivation cost.
Layer 3 — Associative reactivation:
    Sensory/contextual cues, directed weighted associations, voluntary retrieval,
    and synchronous dynamic activation with sustained forcing.
Layer 4 — Manifestation:
    Thresholded logical manifestation indicator M_i, strictly distinct from
    latent availability A_i and continuous activation a_i.

Purpose
-------
Synthetic mathematical and algorithmic framework auditing:
1. Contraction of an informational structure;
2. Expansion of telemetry granularity with distance;
3. Preservation of a canonical graph-level holonymic organization;
4. Decrease of available energy during propagation (exact piecewise integration);
5. Separation and distinction between inner and outer radial limits;
6. Quantitative overlap of radial domains (Jaccard and absolute metrics);
7. Asymmetry between formation energy and reactivation energy;
8. Reduction of reactivation cost with repetition toward a plateau;
9. Associative reactivation layer:
   - Distinction between latent availability A_i, dynamic activation a_i,
     and thresholded logical manifestation M_i;
   - Directed weighted synchronous propagation across associative traces;
   - Multi-cue and voluntary retrieval summation (sustained forcing per step);
   - Sub-threshold latent preservation without conscious emergence.

Illustrative Synthetic Scenario
-------------------------------
Contextual convergence such as ("père", "cheminée", "25 décembre") -> "père Noël"
may serve strictly as a synthetic association example illustrating how a latent
trace can remain available without manifestation, then cross a threshold through
converging cues. It does NOT demonstrate extracerebral memory storage.

Epistemological Boundary
------------------------
This module formally validates mathematical and computational consistency in a
synthetic graph network. It does NOT establish or claim experimental proof of:
- Extracerebral physical storage of biological memories;
- Non-local physical propagation of subjective semantic content;
- In-vivo energetic laws converting physical distance into memory decay.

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
from types import MappingProxyType
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Validation & Numerical Stability
# ---------------------------------------------------------------------------

_EPS: float = 1e-12
_FLOAT_TOL: float = 1e-14
_TAYLOR_TOL: float = 1e-7
_SAFE_MAX_EXP: float = 709.0  # IEEE 754 double precision limit for math.exp


def require_not_bool(value: object, name: str) -> None:
    """Reject bool instances masquerading as numeric types."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must not be a boolean")


def require_finite(value: float, name: str) -> float:
    """Validate and cast a value to float, rejecting booleans, strings, bytes, NaN and inf."""
    require_not_bool(value, name)
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val}")
    return val


def require_positive(value: float, name: str) -> float:
    """Validate a strictly positive finite scalar (> 0)."""
    val = require_finite(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive (> 0), got {val}")
    return val


def require_nonnegative(value: float, name: str) -> float:
    """Validate a non-negative finite scalar (>= 0)."""
    val = require_finite(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative (>= 0), got {val}")
    return val


def require_probability(value: float, name: str) -> float:
    """Validate a scalar in the closed interval [0, 1]."""
    val = require_finite(value, name)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {val}")
    return val


def require_int_nonnegative(value: int, name: str) -> int:
    """Validate a non-negative integer, explicitly rejecting booleans."""
    require_not_bool(value, name)
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative (>= 0), got {value}")
    return value


def require_int_positive(value: int, name: str) -> int:
    """Validate a strictly positive integer, explicitly rejecting booleans."""
    require_not_bool(value, name)
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive (> 0), got {value}")
    return value


def require_sequence_not_bytes(value: object, name: str) -> None:
    """Reject str, bytes, bytearray, and non-sequence containers."""
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a non-string sequence, got {type(value).__name__}")


def _checked_neg_product(rate: float, distance: float, name: str) -> float:
    """Compute -(rate * distance), rejecting float overflow cleanly."""
    product = rate * distance
    if not math.isfinite(product):
        raise OverflowError(f"{name} overflowed for rate={rate}, distance={distance}")
    return 0.0 if product == 0.0 else -product


def safe_exp(exponent: float, name: str = "exponent") -> float:
    """Evaluate exp(x) with prior bound checks preventing unhandled overflow."""
    val = require_finite(exponent, name)
    if val > _SAFE_MAX_EXP:
        raise OverflowError(f"{name} exceeds safe numerical bound ({val} > {_SAFE_MAX_EXP})")
    if val < -_SAFE_MAX_EXP:
        return 0.0
    return math.exp(val)


def safe_expm1(exponent: float, name: str = "exponent") -> float:
    """Evaluate exp(x) - 1 with overflow protection and small-x precision."""
    val = require_finite(exponent, name)
    if val > _SAFE_MAX_EXP:
        raise OverflowError(f"{name} exceeds safe numerical bound ({val} > {_SAFE_MAX_EXP})")
    if val < -_SAFE_MAX_EXP:
        return -1.0
    return math.expm1(val)


# ---------------------------------------------------------------------------
# Telemetry Granularity & Analytical Profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PiecewiseLogGradient:
    """
    Piecewise-constant logarithmic granularity gradient k(r).
    Each segment is a tuple (distance_start_m, gradient_per_m).
    """
    segments: Tuple[Tuple[float, float], ...]

    def __post_init__(self) -> None:
        require_sequence_not_bytes(self.segments, "segments")
        if not self.segments:
            raise ValueError("segments must not be empty")
        normalized: List[Tuple[float, float]] = []
        prev_start = -math.inf
        for segment in self.segments:
            require_sequence_not_bytes(segment, "segment")
            if len(segment) != 2:
                raise ValueError("each segment must be a pair (distance_start_m, gradient_per_m)")
            start, gradient = segment
            s_norm = require_nonnegative(start, "segment start")
            g_norm = require_finite(gradient, "segment gradient")
            if s_norm <= prev_start:
                raise ValueError("segment starts must be strictly increasing")
            prev_start = s_norm
            normalized.append((s_norm, g_norm))
        if abs(normalized[0][0]) > _EPS:
            raise ValueError("the first segment must start at distance 0.0")
        object.__setattr__(self, "segments", tuple(normalized))

    def integral(self, distance_m: float) -> float:
        """Evaluate integral of k(u) from u=0 to u=distance_m."""
        dist = require_nonnegative(distance_m, "distance_m")
        total = 0.0
        n_segs = len(self.segments)
        for i, (start, grad) in enumerate(self.segments):
            if dist <= start:
                break
            end = self.segments[i + 1][0] if i + 1 < n_segs else dist
            width = max(0.0, min(dist, end) - start)
            contribution = grad * width
            if not math.isfinite(contribution):
                raise OverflowError("granularity segment integral overflowed")
            total += contribution
            if not math.isfinite(total):
                raise OverflowError("granularity integral overflowed")
            if dist <= end:
                break
        return total

    def gradient_at(self, distance_m: float) -> float:
        """Return right-continuous gradient k(r) at a given distance."""
        dist = require_nonnegative(distance_m, "distance_m")
        active_grad = self.segments[0][1]
        for start, grad in self.segments:
            if dist >= start:
                active_grad = grad
            else:
                break
        return active_grad


def telemetry_resolution(
    distance_m: float,
    h0_m: float,
    profile: PiecewiseLogGradient,
) -> float:
    """Return h(r) = h0 * exp(integral_0^r k(u) du)."""
    if not isinstance(profile, PiecewiseLogGradient):
        raise TypeError("profile must be an instance of PiecewiseLogGradient")
    dist = require_nonnegative(distance_m, "distance_m")
    h0 = require_positive(h0_m, "h0_m")
    exponent = profile.integral(dist)
    res = h0 * safe_exp(exponent, "telemetry exponent")
    if not math.isfinite(res) or res <= 0.0:
        raise OverflowError("telemetry resolution must be strictly positive and finite")
    return res


def telemetry_cell_volume(
    distance_m: float,
    h0_m: float,
    profile: PiecewiseLogGradient,
    dimensions: int = 3,
) -> float:
    """Synthetic isotropic cell volume: V(r) = [h(r)]^dimensions."""
    dims = require_int_positive(dimensions, "dimensions")
    h = telemetry_resolution(distance_m, h0_m, profile)
    try:
        volume = h ** dims
    except OverflowError as exc:
        raise OverflowError(
            f"telemetry cell volume overflowed for h={h}, dimensions={dims}"
        ) from exc
    if not math.isfinite(volume) or volume <= 0.0:
        raise OverflowError("telemetry cell volume must be strictly positive and finite")
    return volume


# ---------------------------------------------------------------------------
# Contracted Informational Structure
# ---------------------------------------------------------------------------

def contracted_scales(
    initial_scales: Sequence[float],
    distance_m: float,
    contraction_rate_per_m: float,
) -> Tuple[float, ...]:
    """Contract structural scales: s_i(d) = s_i(0) * exp(-lambda * d)."""
    require_sequence_not_bytes(initial_scales, "initial_scales")
    dist = require_nonnegative(distance_m, "distance_m")
    rate = require_nonnegative(contraction_rate_per_m, "contraction_rate_per_m")
    if not initial_scales:
        raise ValueError("initial_scales must not be empty")
    exponent = _checked_neg_product(rate, dist, "contraction factor exponent")
    factor = safe_exp(exponent, "contraction factor exponent")
    if not math.isfinite(factor) or factor <= 0.0:
        raise OverflowError("contraction factor underflowed to zero")

    contracted: List[float] = []
    for scale in initial_scales:
        s_val = require_positive(scale, "initial scale")
        scaled = s_val * factor
        if not math.isfinite(scaled) or scaled <= 0.0:
            raise OverflowError("contracted scale underflowed to zero or became non-finite")
        contracted.append(scaled)
    return tuple(contracted)


def structure_extent(scales: Sequence[float]) -> float:
    """Euclidean norm of positive structural scales (overflow-safe via math.hypot)."""
    require_sequence_not_bytes(scales, "scales")
    if not scales:
        raise ValueError("scales must not be empty")
    vals = [require_positive(x, "scale") for x in scales]
    extent = math.hypot(*vals)
    if not math.isfinite(extent) or extent <= 0.0:
        raise OverflowError("structure extent must be strictly positive and finite")
    return extent


# ---------------------------------------------------------------------------
# Holonymic Graph, Signatures, and Contracted State
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HolonymicGraph:
    """
    Canonical directed labeled multigraph.
    Edges preserve multiplicity and directionality.
    """
    nodes: Tuple[str, ...]
    edges: Tuple[Tuple[str, str], ...]

    def __post_init__(self) -> None:
        require_sequence_not_bytes(self.nodes, "nodes")
        require_sequence_not_bytes(self.edges, "edges")
        if not self.nodes:
            raise ValueError("graph must contain at least one node")
        clean_nodes: List[str] = []
        for node in self.nodes:
            if not isinstance(node, str) or not node.strip():
                raise ValueError("node labels must be non-empty strings")
            clean_nodes.append(node.strip())
        if len(set(clean_nodes)) != len(clean_nodes):
            raise ValueError("node labels must be unique")

        node_set = set(clean_nodes)
        clean_edges: List[Tuple[str, str]] = []
        for edge in self.edges:
            if not isinstance(edge, tuple) or len(edge) != 2:
                raise ValueError("each edge must be a 2-tuple of declared node labels")
            src, tgt = edge
            if not isinstance(src, str) or not isinstance(tgt, str):
                raise ValueError("edge endpoints must be strings")
            src_clean = src.strip()
            tgt_clean = tgt.strip()
            if src_clean not in node_set or tgt_clean not in node_set:
                raise ValueError("each edge must connect two declared nodes")
            clean_edges.append((src_clean, tgt_clean))

        object.__setattr__(self, "nodes", tuple(clean_nodes))
        object.__setattr__(self, "edges", tuple(clean_edges))

    def canonical_payload(self) -> Dict[str, object]:
        """Canonical dictionary representation for deterministic serialization."""
        return {
            "nodes": sorted(self.nodes),
            "edges": sorted([list(edge) for edge in self.edges]),
        }

    def signature(self) -> str:
        """Deterministic SHA-256 signature of canonical labeled topology."""
        payload = json.dumps(
            self.canonical_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class ContractedHolonymicState(NamedTuple):
    """Contracted state maintaining tuple backward compatibility: (graph, factor)."""
    graph: HolonymicGraph
    contraction_factor: float


def contract_graph(
    graph: HolonymicGraph,
    distance_m: float,
    contraction_rate_per_m: float,
) -> ContractedHolonymicState:
    """Contract an informational graph by distance, preserving topology."""
    if not isinstance(graph, HolonymicGraph):
        raise TypeError("graph must be an instance of HolonymicGraph")
    dist = require_nonnegative(distance_m, "distance_m")
    rate = require_nonnegative(contraction_rate_per_m, "contraction_rate_per_m")
    exponent = _checked_neg_product(rate, dist, "graph contraction factor")
    factor = safe_exp(exponent, "graph contraction factor")
    if not math.isfinite(factor) or factor <= 0.0:
        raise OverflowError("graph contraction factor underflowed to zero")
    return ContractedHolonymicState(graph, factor)


def encode_holonymic_code(graph: HolonymicGraph) -> str:
    """Encode canonical graph payload as URL-safe base64 string."""
    if not isinstance(graph, HolonymicGraph):
        raise TypeError("graph must be an instance of HolonymicGraph")
    raw = json.dumps(
        graph.canonical_payload(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_holonymic_code(code: str) -> HolonymicGraph:
    """Decode and validate a canonical URL-safe base64 graph payload."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code must be a non-empty string")
    code_clean = code.strip()
    try:
        raw = base64.b64decode(code_clean.encode("ascii"), altchars=b"-_", validate=True)
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeEncodeError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("invalid holonymic code encoding or corruption") from exc

    if not isinstance(payload, dict) or set(payload.keys()) != {"nodes", "edges"}:
        raise ValueError("invalid holonymic payload schema")
    nodes = payload["nodes"]
    edges = payload["edges"]
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("nodes and edges must be JSON lists")
    if any(not isinstance(n, str) for n in nodes):
        raise ValueError("all node labels must be strings")

    normalized_edges: List[Tuple[str, str]] = []
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or not all(isinstance(x, str) for x in edge):
            raise ValueError("each edge must be a list of two strings")
        normalized_edges.append((edge[0], edge[1]))

    return HolonymicGraph(tuple(nodes), tuple(normalized_edges))


# ---------------------------------------------------------------------------
# Energy Profile, Analytical Integration & Limit Detection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnergyProfile:
    """
    Parameters for propagation energy profile:
      dE/dr = - (baseline_loss_per_m + kappa0 * (V(r) / V0)^beta)
    """
    initial_energy: float
    baseline_loss_per_m: float
    kappa0: float
    # If supplied, this is validated against h0_m ** dimensions at use time.
    # It remains optional for backward compatibility.
    initial_cell_volume: Optional[float] = None
    beta: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_energy", require_nonnegative(self.initial_energy, "initial_energy"))
        object.__setattr__(self, "baseline_loss_per_m", require_nonnegative(self.baseline_loss_per_m, "baseline_loss_per_m"))
        object.__setattr__(self, "kappa0", require_nonnegative(self.kappa0, "kappa0"))
        if self.initial_cell_volume is not None:
            object.__setattr__(self, "initial_cell_volume", require_positive(self.initial_cell_volume, "initial_cell_volume"))
        object.__setattr__(self, "beta", require_nonnegative(self.beta, "beta"))


def _effective_initial_cell_volume(
    profile: EnergyProfile,
    h0_m: float,
    dimensions: int,
) -> float:
    """Return the geometric V0 and reject an inconsistent supplied value."""
    try:
        geometric_v0 = h0_m ** dimensions
    except OverflowError as exc:
        raise OverflowError("effective initial cell volume overflowed") from exc

    if not math.isfinite(geometric_v0) or geometric_v0 <= 0.0:
        raise OverflowError(
            "effective initial cell volume must be positive and finite"
        )

    supplied_v0 = profile.initial_cell_volume
    if supplied_v0 is not None and not math.isclose(
        supplied_v0,
        geometric_v0,
        rel_tol=1e-12,
        abs_tol=0.0,
    ):
        raise ValueError(
            "initial_cell_volume must equal h0_m ** dimensions; "
            "use the geometry-derived reference volume"
        )

    return geometric_v0


def _checked_cell_ratio_power(
    cell_volume: float,
    effective_v0: float,
    beta: float,
) -> float:
    """Evaluate (V(r) / V0)^beta safely with finiteness checks."""
    ratio = cell_volume / effective_v0
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise OverflowError("cell volume ratio must be strictly positive and finite")
    try:
        powered = ratio ** beta
    except OverflowError as exc:
        raise OverflowError("cell volume ratio power overflowed") from exc
    if not math.isfinite(powered) or powered < 0.0:
        raise OverflowError("cell volume ratio power must be finite and non-negative")
    return powered


def _integrate_loss_subinterval(
    r_start: float,
    r_end: float,
    profile: EnergyProfile,
    h0_m: float,
    granularity: PiecewiseLogGradient,
    dimensions: int,
) -> float:
    """Analytically integrate propagation energy loss over [r_start, r_end]."""
    if r_end <= r_start:
        return 0.0

    effective_v0 = _effective_initial_cell_volume(
        profile, h0_m, dimensions
    )

    break_points = [r_start]
    for seg_start, _ in granularity.segments:
        if r_start < seg_start < r_end:
            break_points.append(seg_start)
    break_points.append(r_end)

    total_loss = 0.0
    for u0, u1 in zip(break_points, break_points[1:]):
        du = u1 - u0
        baseline_cost = profile.baseline_loss_per_m * du
        if not math.isfinite(baseline_cost):
            raise OverflowError("baseline propagation energy loss overflowed")

        if profile.kappa0 == 0.0:
            total_loss += baseline_cost
            if not math.isfinite(total_loss):
                raise OverflowError("total propagation energy loss overflowed")
            continue

        v_u0 = telemetry_cell_volume(u0, h0_m, granularity, dimensions)
        ratio_0 = _checked_cell_ratio_power(v_u0, effective_v0, profile.beta)
        k = granularity.gradient_at(u0)
        gamma = dimensions * profile.beta * k
        if not math.isfinite(gamma):
            raise OverflowError("energy integration exponent rate overflowed")

        x = gamma * du
        if not math.isfinite(x):
            raise OverflowError("energy integration exponent overflowed")

        if gamma == 0.0:
            kappa_cost = profile.kappa0 * ratio_0 * du
        elif abs(x) < _TAYLOR_TOL:
            kappa_cost = profile.kappa0 * ratio_0 * du * (1.0 + 0.5 * x)
        else:
            exp_term = safe_expm1(x, "gamma integration")
            kappa_cost = (profile.kappa0 * ratio_0 / gamma) * exp_term

        if not math.isfinite(kappa_cost) or kappa_cost < -_EPS:
            raise OverflowError("granularity propagation energy loss became invalid")
        total_loss += baseline_cost + max(0.0, kappa_cost)
        if not math.isfinite(total_loss):
            raise OverflowError("total propagation energy loss overflowed")

    return total_loss


def compute_energy_profile(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    h0_m: float,
    granularity: PiecewiseLogGradient,
    dimensions: int = 3,
    exact_analytical: bool = True,
) -> Tuple[Tuple[float, float, float], ...]:
    """Compute sampled (distance, cell_volume, non-negative energy) rows.

    Energy is clamped only in the returned samples. For a grid-invariant
    continuous threshold crossing, use ``find_energy_limit_exact`` with the
    same model parameters.
    """
    if not isinstance(profile, EnergyProfile):
        raise TypeError("profile must be an instance of EnergyProfile")
    if not isinstance(granularity, PiecewiseLogGradient):
        raise TypeError("granularity must be an instance of PiecewiseLogGradient")
    if not isinstance(exact_analytical, bool):
        raise TypeError("exact_analytical must be a bool")
    require_sequence_not_bytes(distances_m, "distances_m")

    dims = require_int_positive(dimensions, "dimensions")
    if not distances_m:
        raise ValueError("distances_m must not be empty")
    distances = [require_nonnegative(d, "distance") for d in distances_m]
    if any(b <= a for a, b in zip(distances, distances[1:])):
        raise ValueError("distances_m must be strictly increasing")
    if abs(distances[0]) > _EPS:
        raise ValueError("distances_m must start at 0.0")

    h0 = require_positive(h0_m, "h0_m")
    energy = profile.initial_energy
    first_cell = telemetry_cell_volume(distances[0], h0, granularity, dims)
    rows: List[Tuple[float, float, float]] = [(distances[0], first_cell, energy)]

    effective_v0 = _effective_initial_cell_volume(profile, h0, dims)

    prev_dist = distances[0]
    prev_rate: Optional[float] = None
    if not exact_analytical:
        ratio_pow = _checked_cell_ratio_power(first_cell, effective_v0, profile.beta)
        prev_rate = profile.baseline_loss_per_m + profile.kappa0 * ratio_pow
        if not math.isfinite(prev_rate):
            raise OverflowError("initial energy loss rate overflowed")

    for dist in distances[1:]:
        cell = telemetry_cell_volume(dist, h0, granularity, dims)
        if exact_analytical:
            loss = _integrate_loss_subinterval(prev_dist, dist, profile, h0, granularity, dims)
            energy = max(0.0, energy - loss)
        else:
            ratio_pow = _checked_cell_ratio_power(cell, effective_v0, profile.beta)
            curr_rate = profile.baseline_loss_per_m + profile.kappa0 * ratio_pow
            if not math.isfinite(curr_rate):
                raise OverflowError("energy loss rate overflowed")
            delta = dist - prev_dist
            assert prev_rate is not None
            trap_loss = 0.5 * (prev_rate + curr_rate) * delta
            if not math.isfinite(trap_loss):
                raise OverflowError("trapezoidal energy loss overflowed")
            energy = max(0.0, energy - trap_loss)
            prev_rate = curr_rate

        rows.append((dist, cell, energy))
        prev_dist = dist

    return tuple(rows)


def find_energy_limit_exact(
    distances_m: Sequence[float],
    profile: EnergyProfile,
    h0_m: float,
    granularity: PiecewiseLogGradient,
    dimensions: int = 3,
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """Find the continuous energy threshold crossing within sampled intervals.

    Loss is integrated analytically over each interval. Once an interval
    contains the crossing, bisection locates the unique root before the energy
    is clamped for display. The result is therefore independent of the output
    sampling grid, up to floating-point tolerance.
    """
    if not isinstance(profile, EnergyProfile):
        raise TypeError("profile must be an instance of EnergyProfile")
    if not isinstance(granularity, PiecewiseLogGradient):
        raise TypeError("granularity must be an instance of PiecewiseLogGradient")
    require_sequence_not_bytes(distances_m, "distances_m")

    dims = require_int_positive(dimensions, "dimensions")
    min_e = require_nonnegative(minimum_energy, "minimum_energy")
    if not distances_m:
        raise ValueError("distances_m must not be empty")
    distances = [require_nonnegative(d, "distance") for d in distances_m]
    if any(b <= a for a, b in zip(distances, distances[1:])):
        raise ValueError("distances_m must be strictly increasing")
    if abs(distances[0]) > _EPS:
        raise ValueError("distances_m must start at 0.0")

    h0 = require_positive(h0_m, "h0_m")
    _effective_initial_cell_volume(profile, h0, dims)

    energy = profile.initial_energy
    previous_distance = distances[0]
    if energy <= min_e:
        return previous_distance

    for distance in distances[1:]:
        interval_loss = _integrate_loss_subinterval(
            previous_distance,
            distance,
            profile,
            h0,
            granularity,
            dims,
        )
        end_energy = energy - interval_loss

        if end_energy <= min_e:
            required_loss = energy - min_e
            if required_loss <= _EPS:
                return previous_distance

            lower = previous_distance
            upper = distance
            for _ in range(80):
                midpoint = lower + 0.5 * (upper - lower)
                if midpoint == lower or midpoint == upper:
                    break
                partial_loss = _integrate_loss_subinterval(
                    previous_distance,
                    midpoint,
                    profile,
                    h0,
                    granularity,
                    dims,
                )
                if partial_loss >= required_loss:
                    upper = midpoint
                else:
                    lower = midpoint

            return lower + 0.5 * (upper - lower)

        energy = end_energy
        previous_distance = distance

    return None


def _validate_profile_row(row: object) -> Tuple[float, float, float]:
    """Validate a single (distance, cell_volume, energy) row."""
    if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, (tuple, list)) or len(row) != 3:
        raise ValueError("each profile row must be a 3-element tuple/list (distance, cell_volume, energy)")
    distance, cell, energy = row
    dist = require_nonnegative(distance, "distance")
    cell_val = require_nonnegative(cell, "cell_volume")
    e_val = require_nonnegative(energy, "energy")
    return dist, cell_val, e_val


def find_energy_limit(
    profile_rows: Sequence[Tuple[float, float, float]],
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """Return the first sampled distance where energy <= minimum_energy."""
    require_sequence_not_bytes(profile_rows, "profile_rows")
    min_e = require_nonnegative(minimum_energy, "minimum_energy")
    if not profile_rows:
        raise ValueError("profile_rows must not be empty")
    prev_d = -math.inf
    prev_e = math.inf
    for row in profile_rows:
        dist, _cell, e_val = _validate_profile_row(row)
        if dist <= prev_d:
            raise ValueError("profile distances must be strictly increasing")
        if e_val > prev_e + _EPS:
            raise ValueError("energy profile must be monotone non-increasing")
        if e_val <= min_e:
            return dist
        prev_d = dist
        prev_e = e_val
    return None


def find_energy_limit_interpolated(
    profile_rows: Sequence[Tuple[float, float, float]],
    minimum_energy: float = 0.0,
) -> Optional[float]:
    """
    Estimate the threshold-crossing distance using linear interpolation
    between adjacent sampled points.

    This is a piecewise-linear estimate, not an exact analytical root
    of the continuous energy equation. Note also that if upstream energy
    values are clamped to 0.0 at a sampled point, linear interpolation
    uses the clamped sample rather than the unconstrained continuation.
    """
    require_sequence_not_bytes(profile_rows, "profile_rows")
    min_e = require_nonnegative(minimum_energy, "minimum_energy")
    if not profile_rows:
        raise ValueError("profile_rows must not be empty")

    prev_d: Optional[float] = None
    prev_e: Optional[float] = None

    for row in profile_rows:
        dist, _cell, e_val = _validate_profile_row(row)

        if prev_d is not None and prev_e is not None:
            if dist <= prev_d:
                raise ValueError("profile distances must be strictly increasing")
            if e_val > prev_e + _EPS:
                raise ValueError("energy profile must be monotone non-increasing")

            if e_val <= min_e:
                energy_drop = prev_e - e_val
                if energy_drop <= _EPS:
                    return dist
                fraction = (prev_e - min_e) / energy_drop
                estimate = prev_d + fraction * (dist - prev_d)
                if not math.isfinite(estimate):
                    raise OverflowError("interpolated energy limit became non-finite")
                return estimate

        elif e_val <= min_e:
            return dist

        prev_d = dist
        prev_e = e_val

    return None


# ---------------------------------------------------------------------------
# Radial Domains & Overlap Metrology
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RadialDomain:
    """1D radial interval [start_m, end_m]."""
    start_m: float
    end_m: float

    def __post_init__(self) -> None:
        start = require_nonnegative(self.start_m, "start_m")
        end = require_nonnegative(self.end_m, "end_m")
        if end < start:
            raise ValueError("end_m must be >= start_m")
        object.__setattr__(self, "start_m", start)
        object.__setattr__(self, "end_m", end)

    @property
    def length_m(self) -> float:
        return self.end_m - self.start_m


def radial_overlap_length(first: RadialDomain, second: RadialDomain) -> float:
    """Lebesgue measure of intersection between two radial intervals."""
    if not isinstance(first, RadialDomain) or not isinstance(second, RadialDomain):
        raise TypeError("arguments must be RadialDomain instances")
    return max(0.0, min(first.end_m, second.end_m) - max(first.start_m, second.start_m))


def radial_overlap_fraction(first: RadialDomain, second: RadialDomain) -> float:
    """
    Jaccard index of 1D interval domains: Intersection / Union.
    For two zero-length domains, returns 1.0 if they coincide and 0.0 otherwise.
    """
    overlap = radial_overlap_length(first, second)
    union = first.length_m + second.length_m - overlap
    if union <= _EPS:
        return 1.0 if abs(first.start_m - second.start_m) <= _EPS else 0.0
    return overlap / union


# ---------------------------------------------------------------------------
# Formation, Latent Availability & Reactivation Energy
# ---------------------------------------------------------------------------

def latent_availability(
    depth: float,
    depth_scale: float,
    baseline: float = 1.0,
) -> float:
    """A(d) = baseline * exp(-depth / depth_scale)."""
    d = require_nonnegative(depth, "depth")
    s = require_positive(depth_scale, "depth_scale")
    b = require_probability(baseline, "baseline")
    exponent = -d / s
    if not math.isfinite(exponent):
        raise OverflowError("availability decay exponent overflowed")
    value = b * safe_exp(exponent, "availability decay")
    return min(1.0, max(0.0, value))


def formation_energy(
    depth: float,
    base_energy: float,
    formation_cost_per_depth: float,
) -> float:
    """E_form = E_base + c_form * depth."""
    d = require_nonnegative(depth, "depth")
    e_base = require_nonnegative(base_energy, "base_energy")
    c_form = require_nonnegative(formation_cost_per_depth, "formation_cost_per_depth")
    result = e_base + c_form * d
    if not math.isfinite(result):
        raise OverflowError("formation energy overflowed")
    return result


def reactivation_energy(
    depth: float,
    minimum_energy: float,
    reconstruction_energy: float,
    repetition_count: int,
    learning_rate: float,
) -> float:
    """
    E_react(n) = E_min + E_reconstruction / (1 + learning_rate * n).

    Depth is validated but is not currently a direct term in this
    reactivation-cost equation.
    """
    require_nonnegative(depth, "depth")
    e_min = require_nonnegative(minimum_energy, "minimum_energy")
    e_rec = require_nonnegative(reconstruction_energy, "reconstruction_energy")
    n = require_int_nonnegative(repetition_count, "repetition_count")
    lr = require_nonnegative(learning_rate, "learning_rate")
    denom = 1.0 + lr * n
    if not math.isfinite(denom):
        return e_min
    result = e_min + e_rec / denom
    if not math.isfinite(result):
        raise OverflowError("reactivation energy overflowed")
    return result


# ---------------------------------------------------------------------------
# Associative Reactivation Layer (Formal Extension)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TraceNode:
    """
    Informational trace in the associative network.
    - label: unique string identifier;
    - depth: burial/embedding depth d_i >= 0;
    - depth_scale: characteristic scale lambda_i > 0;
    - baseline_availability: baseline availability A_0 in [0, 1].
    """
    label: str
    depth: float
    depth_scale: float
    baseline_availability: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("trace label must be a non-empty string")
        object.__setattr__(self, "label", self.label.strip())
        object.__setattr__(self, "depth", require_nonnegative(self.depth, "depth"))
        object.__setattr__(self, "depth_scale", require_positive(self.depth_scale, "depth_scale"))
        object.__setattr__(self, "baseline_availability", require_probability(self.baseline_availability, "baseline_availability"))

    @property
    def availability(self) -> float:
        """Latent structural availability A_i = A_0 * exp(-d / lambda)."""
        return latent_availability(self.depth, self.depth_scale, self.baseline_availability)


@dataclass(frozen=True)
class ActivationState:
    """
    État opérationnel des traces.

    A_i : disponibilité latente de la trace.
    a_i : niveau dynamique d'activation.
    M_i : manifestation modélisée après franchissement du seuil.

    Une trace peut être disponible sans être activée.
    Elle peut être activée sans atteindre le seuil de manifestation.
    """
    activations: Mapping[str, float]
    manifestations: Mapping[str, bool]
    threshold: float

    def __post_init__(self) -> None:
        if not isinstance(self.activations, Mapping):
            raise TypeError("activations must be a mapping")
        if not isinstance(self.manifestations, Mapping):
            raise TypeError("manifestations must be a mapping")

        theta = require_probability(self.threshold, "threshold")
        if theta <= 0.0:
            raise ValueError("threshold must be strictly positive (> 0)")

        clean_act: Dict[str, float] = {}
        for k, v in self.activations.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("activation trace labels must be non-empty strings")
            clean_act[k] = require_probability(v, f"activation[{k}]")

        clean_man: Dict[str, bool] = {}
        for k, v in self.manifestations.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("manifestation trace labels must be non-empty strings")
            if not isinstance(v, bool):
                raise TypeError(f"manifestation[{k}] must be a bool, got {type(v).__name__}")
            clean_man[k] = v

        if set(clean_act.keys()) != set(clean_man.keys()):
            raise ValueError("activations and manifestations must contain identical trace labels")

        for k, act_val in clean_act.items():
            expected_m = act_val >= theta
            if clean_man[k] != expected_m:
                raise ValueError(
                    f"inconsistent manifestation flag for '{k}': "
                    f"activation={act_val}, threshold={theta}, manifested={clean_man[k]}"
                )

        object.__setattr__(self, "activations", MappingProxyType(clean_act))
        object.__setattr__(self, "manifestations", MappingProxyType(clean_man))
        object.__setattr__(self, "threshold", theta)

    def is_manifested(self, label: str) -> bool:
        """Query thresholded logical manifestation M_i for a specific trace."""
        if not isinstance(label, str) or label not in self.manifestations:
            raise KeyError(f"trace '{label}' not present in activation state")
        return self.manifestations[label]

    def activation_of(self, label: str) -> float:
        """Query continuous dynamic activation level a_i for a specific trace."""
        if not isinstance(label, str) or label not in self.activations:
            raise KeyError(f"trace '{label}' not present in activation state")
        return self.activations[label]


@dataclass(frozen=True)
class AssociativeNetwork:
    """
    Network linking traces through directed, weighted associations w_ji.

    Synchronous propagation dynamics with sustained forcing:
      u_i(t)   = gamma_c * c_i + gamma_v * v_i + sum_{j -> i} w_ji * a_j(t)
      a_i(t+1) = min(1, A_i * alpha * u_i(t))
      M_i(t+1) = 1 if a_i(t+1) >= theta else 0

    Where:
      - c_i   : sensory or contextual cue stimulation (reinjected at each step);
      - v_i   : voluntary retrieval stimulation (reinjected at each step);
      - w_ji  : weight of the directed association j -> i;
      - A_i   : latent availability of trace i (distinct from a_i and M_i);
      - alpha : functional coupling factor;
      - theta : manifestation threshold.

    Important modeling properties:
      1. Directionality: declaring (j -> i) does NOT automatically imply (i -> j).
         To model propagation in both directions, declare both directed edges.
      2. Sustained forcing: c_i and v_i carry no time index t; they are injected
         at every propagation iteration t -> t + 1 (modeling sustained cueing or
         sustained voluntary effort, not a single pulse emitted only at t = 0).
         On cyclic graphs without explicit damping, sustained forcing can drive
         activations up to saturation (1.0).
      3. Multi-edges: repeated directed entries (j -> i, w) accumulate additively.
    """
    traces: Tuple[TraceNode, ...]
    weights: Tuple[Tuple[str, str, float], ...]  # (source, target, weight)
    manifestation_threshold: float = 0.5
    coupling_factor: float = 1.0

    def __post_init__(self) -> None:
        require_sequence_not_bytes(self.traces, "traces")
        require_sequence_not_bytes(self.weights, "weights")
        if not self.traces:
            raise ValueError("traces must not be empty")
        for t in self.traces:
            if not isinstance(t, TraceNode):
                raise TypeError("each element of traces must be a TraceNode instance")

        labels = [t.label for t in self.traces]
        if len(set(labels)) != len(labels):
            raise ValueError("trace labels must be unique")
        label_set = set(labels)

        normalized_weights: List[Tuple[str, str, float]] = []
        for entry in self.weights:
            if not isinstance(entry, tuple) or len(entry) != 3:
                raise ValueError("each weight entry must be a 3-tuple (source, target, weight)")
            src, tgt, w = entry
            if not isinstance(src, str) or not isinstance(tgt, str):
                raise ValueError("weight source and target labels must be strings")
            src_clean = src.strip()
            tgt_clean = tgt.strip()
            if src_clean not in label_set or tgt_clean not in label_set:
                raise ValueError(f"weight references undeclared trace: ({src_clean}, {tgt_clean})")
            w_norm = require_probability(w, f"weight ({src_clean} -> {tgt_clean})")
            normalized_weights.append((src_clean, tgt_clean, w_norm))

        theta = require_probability(self.manifestation_threshold, "manifestation_threshold")
        if theta <= 0.0:
            raise ValueError("manifestation_threshold must be strictly positive (> 0)")

        alpha = require_positive(self.coupling_factor, "coupling_factor")

        object.__setattr__(self, "traces", tuple(self.traces))
        object.__setattr__(self, "weights", tuple(normalized_weights))
        object.__setattr__(self, "manifestation_threshold", theta)
        object.__setattr__(self, "coupling_factor", alpha)

    def evaluate_reactivation(
        self,
        cues: Optional[Mapping[str, float]] = None,
        voluntary_retrieval: Optional[Mapping[str, float]] = None,
        gamma_cue: float = 1.0,
        gamma_vol: float = 1.0,
        propagation_steps: int = 1,
    ) -> ActivationState:
        """
        Synchronously propagate sustained associative cues and voluntary retrieval
        signals across directed weighted edges (source -> target).

        At t = 0:
          a_i(0) = min(1, A_i * alpha * (gamma_c * c_i + gamma_v * v_i))
        At each synchronous step t -> t + 1:
          u_i(t)   = gamma_c * c_i + gamma_v * v_i + sum_{j -> i} w_ji * a_j(t)
          a_i(t+1) = min(1, A_i * alpha * u_i(t))

        Note: external inputs (c_i, v_i) are reinjected at every step (sustained
        forcing). Returned mappings are immutable MappingProxyType views.
        """
        steps = require_int_nonnegative(propagation_steps, "propagation_steps")
        g_cue = require_nonnegative(gamma_cue, "gamma_cue")
        g_vol = require_nonnegative(gamma_vol, "gamma_vol")

        cue_map = {t.label: 0.0 for t in self.traces}
        if cues is not None:
            if not isinstance(cues, Mapping):
                raise TypeError("cues must be a mapping or None")
            for k, v in cues.items():
                if not isinstance(k, str) or k not in cue_map:
                    raise KeyError(f"unknown cue target: {k}")
                cue_map[k] = require_probability(v, f"cue[{k}]")

        vol_map = {t.label: 0.0 for t in self.traces}
        if voluntary_retrieval is not None:
            if not isinstance(voluntary_retrieval, Mapping):
                raise TypeError("voluntary_retrieval must be a mapping or None")
            for k, v in voluntary_retrieval.items():
                if not isinstance(k, str) or k not in vol_map:
                    raise KeyError(f"unknown voluntary retrieval target: {k}")
                vol_map[k] = require_probability(v, f"voluntary[{k}]")

        # Precompute availability and constant sustained external drive per trace
        availability_map: Dict[str, float] = {t.label: t.availability for t in self.traces}
        ext_drive_map: Dict[str, float] = {}
        for t in self.traces:
            lbl = t.label
            cue_term = g_cue * cue_map[lbl]
            vol_term = g_vol * vol_map[lbl]
            ext_val = cue_term + vol_term
            if not math.isfinite(ext_val):
                raise OverflowError(f"external drive overflowed for trace '{lbl}'")
            ext_drive_map[lbl] = ext_val

        # Initial activation (t = 0): direct external drive modulated by latent availability
        current_a: Dict[str, float] = {}
        for t in self.traces:
            lbl = t.label
            raw = self.coupling_factor * availability_map[lbl] * ext_drive_map[lbl]
            if not math.isfinite(raw):
                raise OverflowError(f"initial activation overflowed for trace '{lbl}'")
            current_a[lbl] = min(1.0, max(0.0, raw))

        if steps > 0:
            # Build incoming adjacency map once for O(steps * (|V| + |E|)) propagation
            incoming: Dict[str, List[Tuple[str, float]]] = {t.label: [] for t in self.traces}
            for src, tgt, w in self.weights:
                incoming[tgt].append((src, w))

            # Synchronous iterative associative spreading: all a_i(t+1) read from a_j(t)
            for _ in range(steps):
                next_a: Dict[str, float] = {}
                for target in self.traces:
                    t_lbl = target.label
                    assoc_drive = 0.0
                    for src, w in incoming[t_lbl]:
                        assoc_drive += w * current_a[src]
                        if not math.isfinite(assoc_drive):
                            raise OverflowError(f"associative drive overflowed for trace '{t_lbl}'")
                    total_drive = ext_drive_map[t_lbl] + assoc_drive
                    if not math.isfinite(total_drive):
                        raise OverflowError(f"total drive overflowed for trace '{t_lbl}'")
                    raw = self.coupling_factor * availability_map[t_lbl] * total_drive
                    if not math.isfinite(raw):
                        raise OverflowError(f"activation overflowed for trace '{t_lbl}'")
                    next_a[t_lbl] = min(1.0, max(0.0, raw))
                current_a = next_a

        # Logical manifestation indicator M_i derived strictly from a_i >= theta
        manifestations: Dict[str, bool] = {
            lbl: (act >= self.manifestation_threshold)
            for lbl, act in current_a.items()
        }

        return ActivationState(
            activations=MappingProxyType(dict(current_a)),
            manifestations=MappingProxyType(dict(manifestations)),
            threshold=self.manifestation_threshold,
        )


# ---------------------------------------------------------------------------
# Synthetic Demonstration Pipeline
# ---------------------------------------------------------------------------

def synthetic_holonymic_graph() -> HolonymicGraph:
    """Return small deterministic graph for testing and benchmark runs."""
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
    """Execute complete reproducible audit run across all formal layers."""
    graph = synthetic_holonymic_graph()
    signature_before = graph.signature()
    contracted = contract_graph(graph, distance_m=0.75, contraction_rate_per_m=0.8)
    signature_after = contracted.graph.signature()

    granularity = PiecewiseLogGradient(segments=((0.0, 0.35), (0.5, 0.15)))
    distances = tuple(i / 100.0 for i in range(101))
    energy_cfg = EnergyProfile(
        initial_energy=20.0,
        baseline_loss_per_m=0.15,
        kappa0=0.08,
        initial_cell_volume=1.0,
        beta=0.5,
    )
    energy_rows = compute_energy_profile(
        distances, energy_cfg, h0_m=1.0, granularity=granularity, dimensions=3, exact_analytical=True
    )
    energy_limit = find_energy_limit_exact(
        distances,
        energy_cfg,
        h0_m=1.0,
        granularity=granularity,
        dimensions=3,
        minimum_energy=0.0,
    )
    energy_limit_sampled = find_energy_limit(energy_rows, minimum_energy=0.0)
    energy_limit_interp = find_energy_limit_interpolated(energy_rows, minimum_energy=0.0)

    inner = RadialDomain(0.0, 0.8)
    outer = RadialDomain(0.55, 1.4)

    # Associative reactivation demo
    t_cue = TraceNode(label="sensory_cue", depth=0.1, depth_scale=2.0)
    t_hidden = TraceNode(label="associated_memory", depth=0.4, depth_scale=1.5)
    net = AssociativeNetwork(
        traces=(t_cue, t_hidden),
        weights=(("sensory_cue", "associated_memory", 0.85),),
        manifestation_threshold=0.45,
        coupling_factor=1.0,
    )
    state = net.evaluate_reactivation(
        cues={"sensory_cue": 0.9},
        propagation_steps=1,
    )

    return {
        "propagation_mode": "synchronous_sustained_forcing",
        "graph_signature_preserved": signature_before == signature_after,
        "contraction_factor": contracted.contraction_factor,
        "final_telemetry_resolution": telemetry_resolution(1.0, 1.0, granularity),
        "final_available_energy": energy_rows[-1][2],
        "energy_limit_m": energy_limit,
        "energy_limit_sampled_m": energy_limit_sampled,
        "energy_limit_interpolated_m": energy_limit_interp,
        "radial_overlap_length_m": radial_overlap_length(inner, outer),
        "radial_overlap_fraction": radial_overlap_fraction(inner, outer),
        "formation_energy": formation_energy(0.7, 1.0, 0.4),
        "reactivation_energy_n0": reactivation_energy(0.7, 0.2, 1.4, 0, 0.3),
        "reactivation_energy_n20": reactivation_energy(0.7, 0.2, 1.4, 20, 0.3),
        "assoc_cue_activation": state.activation_of("sensory_cue"),
        "assoc_hidden_activation": state.activation_of("associated_memory"),
        "assoc_hidden_manifested": state.is_manifested("associated_memory"),
    }


# ---------------------------------------------------------------------------
# Verification Suite: HCT-01 to HCT-20 & HAR-01 to HAR-10 (preserved intact)
# ---------------------------------------------------------------------------

class TestHolonymicContractionAudit(unittest.TestCase):
    """Regression suite preserving the Unified Engine v2.2 invariants."""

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

    def test_hct_01_structural_contraction(self) -> None:
        initial = (1.0, 2.0, 3.0)
        contracted = contracted_scales(initial, 2.0, 0.5)
        self.assertTrue(all(x > 0 for x in contracted))
        self.assertLess(structure_extent(contracted), structure_extent(initial))

    def test_hct_02_zero_distance_identity(self) -> None:
        initial = (0.4, 1.2, 2.1)
        self.assertEqual(contracted_scales(initial, 0.0, 0.8), initial)

    def test_hct_03_telemetry_granularity_expansion(self) -> None:
        h_near = telemetry_resolution(0.0, 0.01, self.profile)
        h_far = telemetry_resolution(1.0, 0.01, self.profile)
        self.assertGreater(h_far, h_near)
        self.assertGreater(
            telemetry_cell_volume(1.0, 0.01, self.profile),
            telemetry_cell_volume(0.0, 0.01, self.profile),
        )

    def test_hct_04_negative_gradient_contracts_granularity(self) -> None:
        profile = PiecewiseLogGradient(((0.0, -0.3),))
        self.assertLess(
            telemetry_resolution(1.0, 1.0, profile),
            telemetry_resolution(0.0, 1.0, profile),
        )

    def test_hct_05_holonymic_signature_preservation(self) -> None:
        before = self.graph.signature()
        contracted = contract_graph(self.graph, 1.0, 0.7)
        self.assertGreater(contracted.contraction_factor, 0.0)
        self.assertLess(contracted.contraction_factor, 1.0)
        self.assertEqual(before, contracted.graph.signature())

    def test_hct_06_holonymic_code_round_trip(self) -> None:
        decoded = decode_holonymic_code(encode_holonymic_code(self.graph))
        self.assertEqual(self.graph.signature(), decoded.signature())

    def test_hct_07_increasing_marginal_telemetry_cost(self) -> None:
        rows = compute_energy_profile((0.0, 0.5, 1.0), self.energy_profile, 1.0, self.profile)
        self.assertGreater(rows[-1][1], rows[0][1])
        self.assertLess(rows[-1][2], rows[0][2])

    def test_hct_08_energy_nonnegative_and_monotone(self) -> None:
        distances = tuple(i / 20 for i in range(21))
        rows = compute_energy_profile(distances, self.energy_profile, 1.0, self.profile)
        energies = [row[2] for row in rows]
        self.assertTrue(all(val >= 0.0 for val in energies))
        self.assertTrue(all(b <= a + _EPS for a, b in zip(energies, energies[1:])))

    def test_hct_09_inner_outer_limits_distinct(self) -> None:
        inner = RadialDomain(0.0, 0.6)
        outer = RadialDomain(0.9, 1.5)
        self.assertNotEqual(inner, outer)
        self.assertEqual(radial_overlap_length(inner, outer), 0.0)

    def test_hct_10_radial_overlap(self) -> None:
        first = RadialDomain(0.0, 1.0)
        second = RadialDomain(0.5, 1.5)
        self.assertAlmostEqual(radial_overlap_length(first, second), 0.5)
        self.assertAlmostEqual(radial_overlap_length(second, first), 0.5)
        fraction = radial_overlap_fraction(first, second)
        self.assertTrue(0.0 <= fraction <= 1.0)
        # Disjoint degenerate points must return Jaccard index 0.0 (not 1.0)
        self.assertEqual(radial_overlap_fraction(RadialDomain(0.2, 0.2), RadialDomain(0.8, 0.8)), 0.0)
        self.assertEqual(radial_overlap_fraction(RadialDomain(0.2, 0.2), RadialDomain(0.2, 0.2)), 1.0)

    def test_hct_11_moderate_depth_latent_availability(self) -> None:
        availability = latent_availability(0.5, 2.0, 0.9)
        self.assertGreater(availability, 0.0)
        self.assertLess(availability, 0.9)

    def test_hct_12_formation_reactivation_asymmetry(self) -> None:
        formed = formation_energy(0.8, 1.0, 0.5)
        reactivated = reactivation_energy(0.8, 0.2, 0.8, 3, 0.4)
        self.assertNotAlmostEqual(formed, reactivated)

    def test_hct_13_reactivation_repetition_plateau(self) -> None:
        values = [reactivation_energy(0.6, 0.25, 1.5, n, 0.25) for n in (0, 1, 5, 20, 100)]
        self.assertTrue(all(b < a for a, b in zip(values, values[1:])))
        self.assertGreaterEqual(values[-1], 0.25)
        self.assertLess(values[-1] - 0.25, values[0] - 0.25)

    def test_hct_14_constant_gradient_exact_solution(self) -> None:
        profile = PiecewiseLogGradient(((0.0, 0.4),))
        h0 = 2.0
        distance = 1.5
        expected = h0 * math.exp(0.4 * distance)
        actual = telemetry_resolution(distance, h0, profile)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_hct_15_analytical_loss_matches_closed_form(self) -> None:
        k = 0.2
        d = 1.0
        dims = 3
        profile_grad = PiecewiseLogGradient(((0.0, k),))
        ep = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.2, kappa0=0.5, beta=1.0)
        rows = compute_energy_profile((0.0, d), ep, h0_m=1.0, granularity=profile_grad, dimensions=dims, exact_analytical=True)
        expected_loss = 0.2 * d + (0.5 / (dims * k)) * (math.exp(dims * k * d) - 1.0)
        self.assertAlmostEqual(rows[0][2] - rows[1][2], expected_loss, places=11)

    def test_hct_16_interpolated_energy_limit_accuracy(self) -> None:
        zero_grad = PiecewiseLogGradient(((0.0, 0.0),))
        # Unclamped linear segment: E(0)=1.5, E(0.7)=0.8, E(1.4)=0.1 -> crosses 0.5 at r=1.0
        unclamped_profile = EnergyProfile(initial_energy=1.5, baseline_loss_per_m=1.0, kappa0=0.0, beta=1.0)
        unclamped_rows = compute_energy_profile(
            distances_m=(0.0, 0.7, 1.4),
            profile=unclamped_profile,
            h0_m=1.0,
            granularity=zero_grad,
            exact_analytical=True,
        )
        interpolated = find_energy_limit_interpolated(unclamped_rows, minimum_energy=0.5)
        self.assertIsNotNone(interpolated)
        assert interpolated is not None
        self.assertAlmostEqual(interpolated, 1.0, places=11)

        exact_unclamped = find_energy_limit_exact(
            (0.0, 0.7, 1.4),
            unclamped_profile,
            h0_m=1.0,
            granularity=zero_grad,
            minimum_energy=0.5,
        )
        self.assertIsNotNone(exact_unclamped)
        assert exact_unclamped is not None
        self.assertAlmostEqual(exact_unclamped, 1.0, places=11)

        # Sampled rows are clamped, so their discrete and linearly interpolated
        # limits are 1.4. The exact continuous limit remains r=1.0.
        clamped_profile = EnergyProfile(initial_energy=1.0, baseline_loss_per_m=1.0, kappa0=0.0, beta=1.0)
        clamped_rows = compute_energy_profile(
            distances_m=(0.0, 0.7, 1.4),
            profile=clamped_profile,
            h0_m=1.0,
            granularity=zero_grad,
            exact_analytical=True,
        )
        clamped_limit = find_energy_limit_interpolated(clamped_rows, minimum_energy=0.0)
        self.assertIsNotNone(clamped_limit)
        assert clamped_limit is not None
        self.assertAlmostEqual(clamped_limit, 1.4, places=11)

        exact_clamped = find_energy_limit_exact(
            (0.0, 0.7, 1.4),
            clamped_profile,
            h0_m=1.0,
            granularity=zero_grad,
        )
        self.assertIsNotNone(exact_clamped)
        assert exact_clamped is not None
        self.assertAlmostEqual(exact_clamped, 1.0, places=11)

        # Changing the output grid must not alter the continuous crossing.
        coarse_exact = find_energy_limit_exact(
            (0.0, 2.0),
            clamped_profile,
            h0_m=1.0,
            granularity=zero_grad,
        )
        self.assertAlmostEqual(coarse_exact, 1.0, places=11)

    def test_hct_17_multigraph_edge_preservation(self) -> None:
        g = HolonymicGraph(nodes=("A", "B"), edges=(("A", "B"), ("A", "B")))
        code = encode_holonymic_code(g)
        decoded = decode_holonymic_code(code)
        self.assertEqual(len(decoded.edges), 2)
        self.assertEqual(g.signature(), decoded.signature())

    def test_hct_18_namedtuple_backward_compatibility(self) -> None:
        contracted = contract_graph(self.graph, 1.0, 0.5)
        g, f = contracted
        self.assertIsInstance(g, HolonymicGraph)
        self.assertIsInstance(f, float)

    def test_hct_19_gradient_changes_only_at_segment_boundary(self) -> None:
        profile = PiecewiseLogGradient(((0.0, 1.0), (1.0, 9.0)))
        self.assertEqual(profile.gradient_at(1.0 - 5e-15), 1.0)
        self.assertEqual(profile.gradient_at(1.0), 9.0)

    def test_hct_20_initial_volume_must_match_geometry(self) -> None:
        inconsistent_profile = EnergyProfile(
            initial_energy=1.0,
            baseline_loss_per_m=0.1,
            kappa0=0.1,
            initial_cell_volume=2.0,
        )
        with self.assertRaises(ValueError):
            compute_energy_profile(
                (0.0, 1.0),
                inconsistent_profile,
                h0_m=1.0,
                granularity=PiecewiseLogGradient(((0.0, 0.0),)),
            )


class TestHolonymicAssociativeReactivation(unittest.TestCase):
    """Test suite dedicated to associative activation and manifestation (HAR-01 to HAR-10)."""

    def setUp(self) -> None:
        self.t1 = TraceNode(label="trace_A", depth=0.2, depth_scale=1.0)
        self.t2 = TraceNode(label="trace_B", depth=0.4, depth_scale=1.0)
        self.t3 = TraceNode(label="trace_C", depth=0.6, depth_scale=1.0)
        self.network = AssociativeNetwork(
            traces=(self.t1, self.t2, self.t3),
            weights=(
                ("trace_A", "trace_B", 0.8),
                ("trace_C", "trace_B", 0.7),
            ),
            manifestation_threshold=0.5,
            coupling_factor=1.0,
        )

    def test_har_01_boolean_rejection_in_dimensions_and_counters(self) -> None:
        """Reject boolean masquerading as int in counters, dimensions, and steps."""
        with self.assertRaises(TypeError):
            telemetry_cell_volume(1.0, 1.0, PiecewiseLogGradient(((0.0, 0.0),)), dimensions=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            reactivation_energy(0.5, 0.1, 1.0, repetition_count=True, learning_rate=0.2)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.network.evaluate_reactivation(cues={"trace_A": 0.5}, propagation_steps=True)  # type: ignore[arg-type]

    def test_har_02_safe_exponential_bound(self) -> None:
        """Verify safe_exp bounds and underflow guards across contraction and resolution."""
        with self.assertRaises(OverflowError):
            safe_exp(800.0, "large_exp")
        self.assertEqual(safe_exp(-800.0), 0.0)
        with self.assertRaises(OverflowError):
            contracted_scales((1.0, 2.0), 800.0, 1.0)
        with self.assertRaises(OverflowError):
            contract_graph(synthetic_holonymic_graph(), 800.0, 1.0)
        with self.assertRaises(OverflowError):
            telemetry_resolution(800.0, 1.0, PiecewiseLogGradient(((0.0, -1.0),)))

    def test_har_03_cue_direct_activation(self) -> None:
        """A single cue activates its direct target proportionally to availability."""
        state = self.network.evaluate_reactivation(cues={"trace_A": 1.0}, propagation_steps=0)
        expected_a = self.t1.availability * 1.0
        self.assertAlmostEqual(state.activation_of("trace_A"), expected_a, places=12)
        self.assertEqual(state.activation_of("trace_B"), 0.0)

    def test_har_04_weighted_propagation_to_associated_trace(self) -> None:
        """Activation spreads from cue target to associated target via weighted link."""
        state = self.network.evaluate_reactivation(cues={"trace_A": 1.0}, propagation_steps=1)
        a_source = state.activation_of("trace_A")
        expected_target = self.t2.availability * (0.8 * a_source)
        self.assertAlmostEqual(state.activation_of("trace_B"), expected_target, places=12)

    def test_har_05_cumulative_association_summation(self) -> None:
        """Two active cues converging on a shared trace summate their activation."""
        state_single = self.network.evaluate_reactivation(cues={"trace_A": 1.0}, propagation_steps=1)
        state_double = self.network.evaluate_reactivation(cues={"trace_A": 1.0, "trace_C": 1.0}, propagation_steps=1)
        self.assertGreater(state_double.activation_of("trace_B"), state_single.activation_of("trace_B"))

    def test_har_06_distinction_activation_vs_manifestation(self) -> None:
        """Trace can be activated without crossing manifestation threshold."""
        state = self.network.evaluate_reactivation(cues={"trace_A": 0.2}, propagation_steps=1)
        act_b = state.activation_of("trace_B")
        self.assertGreater(act_b, 0.0)
        self.assertLess(act_b, 0.5)
        self.assertFalse(state.is_manifested("trace_B"))

    def test_har_07_latent_availability_preserved_without_manifestation(self) -> None:
        """A trace can have high latent availability while having zero activation."""
        state = self.network.evaluate_reactivation(cues=None, voluntary_retrieval=None)
        self.assertGreater(self.t1.availability, 0.8)
        self.assertEqual(state.activation_of("trace_A"), 0.0)
        self.assertFalse(state.is_manifested("trace_A"))

    def test_har_08_voluntary_retrieval_is_separate_input_channel(self) -> None:
        state = self.network.evaluate_reactivation(
            voluntary_retrieval={"trace_B": 0.9},
            propagation_steps=0,
        )
        self.assertGreater(state.activation_of("trace_B"), 0.0)
        self.assertEqual(state.activation_of("trace_A"), 0.0)

    def test_har_09_subthreshold_insensitivity(self) -> None:
        """Traces receiving zero external drive and zero in-flow stay strictly unactivated."""
        state = self.network.evaluate_reactivation(cues={"trace_A": 0.8}, propagation_steps=1)
        self.assertEqual(state.activation_of("trace_C"), 0.0)
        self.assertFalse(state.is_manifested("trace_C"))

    def test_har_10_deterministic_reproducibility(self) -> None:
        """Repeated runs match identically and returned state mappings are immutable."""
        run_1 = self.network.evaluate_reactivation(cues={"trace_A": 0.7, "trace_C": 0.5}, propagation_steps=2)
        run_2 = self.network.evaluate_reactivation(cues={"trace_A": 0.7, "trace_C": 0.5}, propagation_steps=2)
        self.assertEqual(run_1.activations, run_2.activations)
        self.assertEqual(run_1.manifestations, run_2.manifestations)
        with self.assertRaises(TypeError):
            run_1.activations["trace_A"] = 0.0  # type: ignore[index]
        with self.assertRaises(TypeError):
            run_1.manifestations["trace_A"] = True  # type: ignore[index]


# ---------------------------------------------------------------------------
# Complementary Robustness & Coverage Suite: HRC-01 to HRC-16
# ---------------------------------------------------------------------------

class TestHolonymicRobustnessAndCoverage(unittest.TestCase):
    """Complementary suite covering edge cases, validation paths, and dynamics."""

    @staticmethod
    def _encode_json_payload(obj: object) -> str:
        raw = json.dumps(obj).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii")

    def test_hrc_01_find_energy_limit_discrete_and_none(self) -> None:
        rows = (
            (0.0, 1.0, 2.0),
            (0.5, 1.2, 1.0),
            (1.0, 1.5, 0.4),
            (1.5, 1.8, 0.0),
        )
        self.assertEqual(find_energy_limit(rows, minimum_energy=0.5), 1.0)
        self.assertEqual(find_energy_limit(rows, minimum_energy=0.0), 1.5)
        self.assertEqual(find_energy_limit(rows, minimum_energy=2.0), 0.0)

        never_reached = ((0.0, 1.0, 2.0), (1.0, 1.5, 1.5))
        self.assertIsNone(find_energy_limit(never_reached, minimum_energy=0.5))
        self.assertIsNone(find_energy_limit_interpolated(never_reached, minimum_energy=0.5))

    def test_hrc_02_find_energy_limit_validation_errors(self) -> None:
        with self.assertRaises(TypeError):
            find_energy_limit("invalid", 0.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_energy_limit((), 0.0)
        with self.assertRaises(ValueError):
            find_energy_limit(((0.0, 1.0),), 0.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_energy_limit(("012",), 0.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            find_energy_limit(((0.0, 1.0, 2.0), (0.0, 1.0, 1.0)), 0.0)
        with self.assertRaises(ValueError):
            find_energy_limit(((0.0, 1.0, 1.0), (1.0, 1.0, 1.5)), 0.0)

        with self.assertRaises(ValueError):
            find_energy_limit_interpolated(((0.0, 1.0, 2.0), (0.0, 1.0, 1.0)), 0.5)
        with self.assertRaises(ValueError):
            find_energy_limit_interpolated(((0.0, 1.0, 1.0), (1.0, 1.0, 1.5)), 0.5)
        self.assertEqual(
            find_energy_limit_interpolated(((0.0, 1.0, 0.3), (1.0, 1.0, 0.1)), 0.5),
            0.0,
        )

    def test_hrc_03_trapezoidal_exact_when_constant_and_converges_when_curved(self) -> None:
        zero_grad = PiecewiseLogGradient(((0.0, 0.0),))
        ep_flat = EnergyProfile(initial_energy=5.0, baseline_loss_per_m=0.4, kappa0=0.6, beta=1.0)
        dists_flat = (0.0, 1.0, 2.5)
        rows_exact_flat = compute_energy_profile(dists_flat, ep_flat, 1.0, zero_grad, exact_analytical=True)
        rows_trap_flat = compute_energy_profile(dists_flat, ep_flat, 1.0, zero_grad, exact_analytical=False)
        for (_, _, e_ex), (_, _, e_tr) in zip(rows_exact_flat, rows_trap_flat):
            self.assertAlmostEqual(e_ex, e_tr, places=12)

        curved_grad = PiecewiseLogGradient(((0.0, 0.4),))
        ep_curved = EnergyProfile(initial_energy=20.0, baseline_loss_per_m=0.1, kappa0=0.5, beta=1.0)
        coarse = (0.0, 0.5, 1.0)
        fine = tuple(i / 100.0 for i in range(101))

        exact_end = compute_energy_profile(coarse, ep_curved, 1.0, curved_grad, dimensions=3, exact_analytical=True)[-1][2]
        trap_coarse_end = compute_energy_profile(coarse, ep_curved, 1.0, curved_grad, dimensions=3, exact_analytical=False)[-1][2]
        trap_fine_end = compute_energy_profile(fine, ep_curved, 1.0, curved_grad, dimensions=3, exact_analytical=False)[-1][2]

        # Strict convexity makes trapezoidal rule overestimate loss (slightly lower energy)
        self.assertLess(trap_coarse_end, exact_end)
        err_coarse = abs(trap_coarse_end - exact_end)
        err_fine = abs(trap_fine_end - exact_end)
        self.assertLess(err_fine, 1e-3)
        self.assertLess(err_fine, err_coarse)

    def test_hrc_04_piecewise_energy_integration_matches_closed_form(self) -> None:
        gran = PiecewiseLogGradient(((0.0, 0.2), (1.0, 0.5)))
        ep = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.1, kappa0=0.4, beta=0.5)
        rows_direct = compute_energy_profile((0.0, 2.0), ep, 1.0, gran, dimensions=3, exact_analytical=True)
        rows_split = compute_energy_profile((0.0, 1.0, 2.0), ep, 1.0, gran, dimensions=3, exact_analytical=True)

        g1 = 3 * 0.5 * 0.2
        g2 = 3 * 0.5 * 0.5
        loss_1 = 0.1 * 1.0 + (0.4 / g1) * math.expm1(g1 * 1.0)
        ratio_at_1 = math.exp(g1 * 1.0)
        loss_2 = 0.1 * 1.0 + (0.4 * ratio_at_1 / g2) * math.expm1(g2 * 1.0)
        expected_final = 10.0 - (loss_1 + loss_2)

        self.assertAlmostEqual(rows_direct[-1][2], expected_final, places=12)
        self.assertAlmostEqual(rows_split[-1][2], expected_final, places=12)

    def test_hrc_05_tiny_gradient_taylor_branch_and_zero_kappa_guard(self) -> None:
        k_tiny = 1e-9
        dims = 3
        gamma_tiny = dims * 1.0 * k_tiny  # 3e-9 < _TAYLOR_TOL (1e-7)
        gran_tiny = PiecewiseLogGradient(((0.0, k_tiny),))
        ep_tiny = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.1, kappa0=2.0, beta=1.0)
        rows = compute_energy_profile((0.0, 1.0), ep_tiny, 1.0, gran_tiny, dimensions=dims, exact_analytical=True)
        expected_loss = 0.1 + (2.0 / gamma_tiny) * math.expm1(gamma_tiny)
        self.assertAlmostEqual(rows[0][2] - rows[1][2], expected_loss, places=12)

        # Zero kappa0 must skip granularity exponentiation and avoid spurious OverflowError
        ep_zero_k = EnergyProfile(initial_energy=10.0, baseline_loss_per_m=0.5, kappa0=0.0, beta=1.0)
        steep_grad = PiecewiseLogGradient(((0.0, 300.0),))
        self.assertAlmostEqual(
            _integrate_loss_subinterval(0.0, 1.0, ep_zero_k, 1.0, steep_grad, dimensions=3),
            0.5,
            places=12,
        )
        exact_root = find_energy_limit_exact((0.0, 1.0), ep_zero_k, 1.0, steep_grad, dimensions=3, minimum_energy=9.75)
        self.assertIsNotNone(exact_root)
        assert exact_root is not None
        self.assertAlmostEqual(exact_root, 0.5, places=12)

    def test_hrc_06_find_energy_limit_exact_piecewise_crossing(self) -> None:
        gran_pw = PiecewiseLogGradient(((0.0, 0.0), (1.0, 0.5)))
        ep_lin = EnergyProfile(initial_energy=2.0, baseline_loss_per_m=1.0, kappa0=0.0, beta=1.0)
        root_lin = find_energy_limit_exact((0.0, 2.0), ep_lin, 1.0, gran_pw, dimensions=3, minimum_energy=0.4)
        self.assertIsNotNone(root_lin)
        assert root_lin is not None
        self.assertAlmostEqual(root_lin, 1.6, places=12)

        # Analytical root for exp(0.6 * r) - 1 = 1  =>  r = ln(2) / 0.6
        gran_exp = PiecewiseLogGradient(((0.0, 0.2),))
        ep_exp = EnergyProfile(initial_energy=2.0, baseline_loss_per_m=0.0, kappa0=0.6, beta=1.0)
        root_exp = find_energy_limit_exact((0.0, 2.0), ep_exp, 1.0, gran_exp, dimensions=3, minimum_energy=1.0)
        self.assertIsNotNone(root_exp)
        assert root_exp is not None
        self.assertAlmostEqual(root_exp, math.log(2.0) / 0.6, places=12)

        self.assertEqual(
            find_energy_limit_exact((0.0, 1.0), ep_lin, 1.0, gran_pw, minimum_energy=2.5),
            0.0,
        )
        self.assertIsNone(
            find_energy_limit_exact((0.0, 0.5), ep_lin, 1.0, gran_pw, minimum_energy=0.5),
        )

    def test_hrc_07_associative_cycle_sustained_forcing_and_saturation(self) -> None:
        tx = TraceNode(label="X", depth=0.0, depth_scale=1.0, baseline_availability=1.0)
        ty = TraceNode(label="Y", depth=0.0, depth_scale=1.0, baseline_availability=1.0)
        cycle_net = AssociativeNetwork(
            traces=(tx, ty),
            weights=(("X", "Y", 0.8), ("Y", "X", 0.8)),
            manifestation_threshold=0.5,
            coupling_factor=1.0,
        )
        s0 = cycle_net.evaluate_reactivation(cues={"X": 0.4}, propagation_steps=0)
        self.assertAlmostEqual(s0.activation_of("X"), 0.4, places=12)
        self.assertEqual(s0.activation_of("Y"), 0.0)
        self.assertFalse(s0.is_manifested("X"))

        s1 = cycle_net.evaluate_reactivation(cues={"X": 0.4}, propagation_steps=1)
        self.assertAlmostEqual(s1.activation_of("Y"), 0.32, places=12)

        s2 = cycle_net.evaluate_reactivation(cues={"X": 0.4}, propagation_steps=2)
        self.assertAlmostEqual(s2.activation_of("X"), 0.656, places=12)
        self.assertTrue(s2.is_manifested("X"))
        self.assertFalse(s2.is_manifested("Y"))

        s3 = cycle_net.evaluate_reactivation(cues={"X": 0.4}, propagation_steps=3)
        self.assertAlmostEqual(s3.activation_of("Y"), 0.5248, places=12)
        self.assertTrue(s3.is_manifested("Y"))

        s10 = cycle_net.evaluate_reactivation(cues={"X": 0.4}, propagation_steps=10)
        self.assertEqual(s10.activation_of("X"), 1.0)
        self.assertAlmostEqual(s10.activation_of("Y"), 0.7934451712, places=10)

        s11 = cycle_net.evaluate_reactivation(cues={"X": 0.4}, propagation_steps=11)
        self.assertEqual(s11.activation_of("X"), 1.0)
        self.assertAlmostEqual(s11.activation_of("Y"), 0.8, places=12)

    def test_hrc_08_associative_gammas_coupling_and_multi_edges(self) -> None:
        ta = TraceNode(label="A", depth=0.0, depth_scale=1.0, baseline_availability=1.0)
        tb = TraceNode(label="B", depth=0.0, depth_scale=1.0, baseline_availability=1.0)
        net = AssociativeNetwork(
            traces=(ta, tb),
            weights=(("A", "B", 0.3), ("A", "B", 0.25)),  # additive multi-edge = 0.55
            manifestation_threshold=0.5,
            coupling_factor=1.5,
        )
        state = net.evaluate_reactivation(
            cues={"A": 0.2},
            voluntary_retrieval={"A": 0.1},
            gamma_cue=2.0,
            gamma_vol=0.5,
            propagation_steps=1,
        )
        # ext_A = 0.45 -> a_A(0) = 1.5 * 0.45 = 0.675 -> a_B(1) = 1.5 * 0.55 * 0.675 = 0.556875
        self.assertAlmostEqual(state.activation_of("A"), 0.675, places=12)
        self.assertAlmostEqual(state.activation_of("B"), 0.556875, places=12)
        self.assertTrue(state.is_manifested("A"))
        self.assertTrue(state.is_manifested("B"))

        zero_state = net.evaluate_reactivation(
            cues={"A": 1.0},
            voluntary_retrieval={"B": 1.0},
            gamma_cue=0.0,
            gamma_vol=0.0,
            propagation_steps=2,
        )
        self.assertEqual(zero_state.activation_of("A"), 0.0)
        self.assertEqual(zero_state.activation_of("B"), 0.0)

    def test_hrc_09_associative_directionality_asymmetry(self) -> None:
        ta = TraceNode(label="A", depth=0.0, depth_scale=1.0)
        tb = TraceNode(label="B", depth=0.0, depth_scale=1.0)
        net = AssociativeNetwork(
            traces=(ta, tb),
            weights=(("A", "B", 0.9),),
            manifestation_threshold=0.5,
        )
        reverse_probe = net.evaluate_reactivation(cues={"B": 1.0}, propagation_steps=3)
        self.assertEqual(reverse_probe.activation_of("B"), 1.0)
        self.assertEqual(reverse_probe.activation_of("A"), 0.0)

        forward_probe = net.evaluate_reactivation(cues={"A": 1.0}, propagation_steps=1)
        self.assertEqual(forward_probe.activation_of("A"), 1.0)
        self.assertAlmostEqual(forward_probe.activation_of("B"), 0.9, places=12)

    def test_hrc_10_associative_threshold_boundary_equality(self) -> None:
        node = TraceNode(label="T", depth=0.0, depth_scale=1.0)
        net = AssociativeNetwork(traces=(node,), weights=(), manifestation_threshold=0.5)

        exact_hit = net.evaluate_reactivation(cues={"T": 0.5}, propagation_steps=0)
        self.assertEqual(exact_hit.activation_of("T"), 0.5)
        self.assertTrue(exact_hit.is_manifested("T"))

        just_below = net.evaluate_reactivation(cues={"T": 0.499999}, propagation_steps=0)
        self.assertFalse(just_below.is_manifested("T"))

        with self.assertRaises(ValueError):
            ActivationState(activations={"T": 0.5}, manifestations={"T": False}, threshold=0.5)
        with self.assertRaises(TypeError):
            ActivationState(activations={"T": 0.5}, manifestations={"T": 1}, threshold=0.5)  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            ActivationState(activations={"T": 0.5}, manifestations={"U": True}, threshold=0.5)
        with self.assertRaises(ValueError):
            ActivationState(activations={"T": 0.5}, manifestations={"T": True}, threshold=0.0)
        with self.assertRaises(KeyError):
            exact_hit.activation_of("MISSING")
        with self.assertRaises(KeyError):
            exact_hit.is_manifested("MISSING")

    def test_hrc_11_holonymic_graph_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            HolonymicGraph(nodes=(), edges=())
        with self.assertRaises(ValueError):
            HolonymicGraph(nodes=("   ",), edges=())
        with self.assertRaises(ValueError):
            HolonymicGraph(nodes=("A", "A"), edges=())
        with self.assertRaises(ValueError):
            HolonymicGraph(nodes=("A", " A "), edges=())
        with self.assertRaises(ValueError):
            HolonymicGraph(nodes=("A", "B"), edges=(("A", "Z"),))
        with self.assertRaises(ValueError):
            HolonymicGraph(nodes=("A", "B"), edges=(["A", "B"],))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HolonymicGraph(nodes=(1,), edges=())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            HolonymicGraph(nodes="AB", edges=())  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HolonymicGraph(nodes=("A", "B"), edges=(("A", 2),))  # type: ignore[arg-type]

        g1 = HolonymicGraph(nodes=("B", "A"), edges=(("B", "A"),))
        g2 = HolonymicGraph(nodes=("A", "B"), edges=(("B", "A"),))
        g_rev = HolonymicGraph(nodes=("A", "B"), edges=(("A", "B"),))
        self.assertEqual(g1.signature(), g2.signature())
        self.assertNotEqual(g1.signature(), g_rev.signature())

    def test_hrc_12_decode_holonymic_code_error_cases(self) -> None:
        invalid_codes = (
            "",
            "   ",
            123,
            "not!valid@base64",
            base64.urlsafe_b64encode(b"\xff\xfe").decode("ascii"),
            base64.urlsafe_b64encode(b"{bad json").decode("ascii"),
            self._encode_json_payload({"nodes": ["A"]}),
            self._encode_json_payload({"nodes": ["A"], "edges": [], "extra": 1}),
            self._encode_json_payload({"nodes": "A", "edges": []}),
            self._encode_json_payload({"nodes": [1], "edges": []}),
            self._encode_json_payload({"nodes": ["A"], "edges": [["A"]]}),
            self._encode_json_payload({"nodes": ["A"], "edges": [["A", "B"]]}),
        )
        for bad in invalid_codes:
            with self.assertRaises(ValueError):
                decode_holonymic_code(bad)  # type: ignore[arg-type]

        unicode_graph = HolonymicGraph(
            nodes=("père", "cheminée", "père Noël"),
            edges=(("père", "père Noël"), ("cheminée", "père Noël")),
        )
        decoded = decode_holonymic_code(encode_holonymic_code(unicode_graph))
        self.assertEqual(decoded.signature(), unicode_graph.signature())

    def test_hrc_13_piecewise_log_gradient_and_radial_validation(self) -> None:
        with self.assertRaises(ValueError):
            PiecewiseLogGradient(())
        with self.assertRaises(ValueError):
            PiecewiseLogGradient(((0.5, 1.0),))
        with self.assertRaises(ValueError):
            PiecewiseLogGradient(((0.0, 1.0), (0.0, 2.0)))
        with self.assertRaises(ValueError):
            PiecewiseLogGradient(((0.0, 1.0), (2.0, 1.0), (1.0, 1.0)))
        with self.assertRaises(ValueError):
            PiecewiseLogGradient(((0.0, math.inf),))
        with self.assertRaises(ValueError):
            PiecewiseLogGradient(((0.0, math.nan),))
        with self.assertRaises(ValueError):
            PiecewiseLogGradient(((0.0,),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PiecewiseLogGradient("0,1")  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            RadialDomain(2.0, 1.0)
        with self.assertRaises(ValueError):
            RadialDomain(-0.1, 1.0)
        with self.assertRaises(TypeError):
            radial_overlap_length(RadialDomain(0.0, 1.0), "bad")  # type: ignore[arg-type]

        left = RadialDomain(0.0, 1.0)
        right = RadialDomain(1.0, 2.0)
        self.assertEqual(radial_overlap_length(left, right), 0.0)
        self.assertEqual(radial_overlap_fraction(left, right), 0.0)
        self.assertEqual(radial_overlap_fraction(RadialDomain(0.5, 1.5), RadialDomain(0.5, 1.5)), 1.0)

    def test_hrc_14_numeric_guards_and_associative_error_paths(self) -> None:
        with self.assertRaises(TypeError):
            require_finite("1.5", "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            require_finite(b"1.5", "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            require_finite(True, "x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            require_finite(math.nan, "x")
        with self.assertRaises(ValueError):
            require_probability(-0.01, "p")
        with self.assertRaises(ValueError):
            require_probability(1.01, "p")

        with self.assertRaises(TypeError):
            encode_holonymic_code("not_a_graph")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            contract_graph("not_a_graph", 1.0, 0.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            telemetry_resolution(1.0, 1.0, "bad")  # type: ignore[arg-type]

        t_a = TraceNode("A", 0.0, 1.0)
        with self.assertRaises(ValueError):
            TraceNode("A", 0.0, 0.0)
        with self.assertRaises(ValueError):
            AssociativeNetwork(traces=(), weights=())
        with self.assertRaises(ValueError):
            AssociativeNetwork(traces=(t_a, TraceNode("A", 0.1, 1.0)), weights=())
        with self.assertRaises(ValueError):
            AssociativeNetwork(traces=(t_a,), weights=(("A", "MISSING", 0.5),))
        with self.assertRaises(ValueError):
            AssociativeNetwork(traces=(t_a,), weights=(("A", "A", 1.1),))
        with self.assertRaises(ValueError):
            AssociativeNetwork(traces=(t_a,), weights=(), manifestation_threshold=0.0)
        with self.assertRaises(ValueError):
            AssociativeNetwork(traces=(t_a,), weights=(), coupling_factor=0.0)

        net = AssociativeNetwork(traces=(t_a,), weights=())
        with self.assertRaises(KeyError):
            net.evaluate_reactivation(cues={"UNKNOWN": 0.5})
        with self.assertRaises(KeyError):
            net.evaluate_reactivation(voluntary_retrieval={"UNKNOWN": 0.5})
        with self.assertRaises(ValueError):
            net.evaluate_reactivation(cues={"A": 1.5})
        with self.assertRaises(TypeError):
            net.evaluate_reactivation(cues="bad")  # type: ignore[arg-type]

        net_overflow = AssociativeNetwork(
            traces=(t_a,),
            weights=(),
            manifestation_threshold=0.5,
            coupling_factor=1e308,
        )
        with self.assertRaises(OverflowError):
            net_overflow.evaluate_reactivation(cues={"A": 1.0}, gamma_cue=10.0, propagation_steps=0)

    def test_hrc_15_contextual_convergence_synthetic_scenario(self) -> None:
        t_pere = TraceNode(label="père", depth=0.0, depth_scale=1.0)
        t_cheminee = TraceNode(label="cheminée", depth=0.0, depth_scale=1.0)
        t_date = TraceNode(label="25 décembre", depth=0.0, depth_scale=1.0)
        t_noel = TraceNode(label="père Noël", depth=0.2, depth_scale=2.0)  # A = exp(-0.1)

        net = AssociativeNetwork(
            traces=(t_pere, t_cheminee, t_date, t_noel),
            weights=(
                ("père", "père Noël", 0.3),
                ("cheminée", "père Noël", 0.3),
                ("25 décembre", "père Noël", 0.3),
            ),
            manifestation_threshold=0.5,
            coupling_factor=1.0,
        )
        a_avail = math.exp(-0.1)

        one_cue = net.evaluate_reactivation(cues={"père": 0.9}, propagation_steps=1)
        self.assertAlmostEqual(one_cue.activation_of("père Noël"), a_avail * 0.27, places=12)
        self.assertFalse(one_cue.is_manifested("père Noël"))

        two_cues = net.evaluate_reactivation(cues={"père": 0.9, "cheminée": 0.9}, propagation_steps=1)
        self.assertAlmostEqual(two_cues.activation_of("père Noël"), a_avail * 0.54, places=12)
        self.assertFalse(two_cues.is_manifested("père Noël"))

        three_cues = net.evaluate_reactivation(
            cues={"père": 0.9, "cheminée": 0.9, "25 décembre": 0.9},
            propagation_steps=1,
        )
        self.assertAlmostEqual(three_cues.activation_of("père Noël"), a_avail * 0.81, places=12)
        self.assertTrue(three_cues.is_manifested("père Noël"))

    def test_hrc_16_full_audit_pipeline_smoke_and_contract(self) -> None:
        results = execute_full_biofield_audit()
        expected_keys = {
            "propagation_mode",
            "graph_signature_preserved",
            "contraction_factor",
            "final_telemetry_resolution",
            "final_available_energy",
            "energy_limit_m",
            "energy_limit_sampled_m",
            "energy_limit_interpolated_m",
            "radial_overlap_length_m",
            "radial_overlap_fraction",
            "formation_energy",
            "reactivation_energy_n0",
            "reactivation_energy_n20",
            "assoc_cue_activation",
            "assoc_hidden_activation",
            "assoc_hidden_manifested",
        }
        self.assertEqual(set(results.keys()), expected_keys)
        self.assertEqual(results["propagation_mode"], "synchronous_sustained_forcing")
        self.assertIs(results["graph_signature_preserved"], True)
        self.assertGreater(results["contraction_factor"], 0.0)
        self.assertLess(results["contraction_factor"], 1.0)
        self.assertGreater(results["final_available_energy"], 0.0)
        self.assertLess(results["final_available_energy"], 20.0)
        self.assertIsNone(results["energy_limit_m"])
        self.assertIsNone(results["energy_limit_sampled_m"])
        self.assertIsNone(results["energy_limit_interpolated_m"])
        self.assertAlmostEqual(results["radial_overlap_length_m"], 0.25, places=12)
        self.assertAlmostEqual(results["radial_overlap_fraction"], 0.25 / 1.4, places=12)
        self.assertLess(results["reactivation_energy_n20"], results["reactivation_energy_n0"])
        self.assertIs(results["assoc_hidden_manifested"], True)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    print("BIOFIELD MODEL — Holonymic Contraction, Energy Audit & Associative Reactivation")
    print("=" * 78)
    results = execute_full_biofield_audit()
    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nRunning Verification Suite (HCT-01..20 + HAR-01..10 + HRC-01..16)...")
    suite = unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestHolonymicContractionAudit))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestHolonymicAssociativeReactivation))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestHolonymicRobustnessAndCoverage))

    runner = unittest.TextTestRunner(verbosity=2)
    outcome = runner.run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
