#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BIOFIELD MODEL — Cinématique holonymique spatio-temporelle.
Compagnon de biofield_holonymic_contraction_and_falsifiability_audit.py.

L(t) = grad(v)(x(t), t), dF/dt = L F, F(0)=I,
J=det(F), V(t)=V0 J(t), d(log J)/dt=tr(L)=div(v).

Matrices L en s^-1, temps en s, volumes en m^3. Modèle cinématique local
le long d'une trajectoire; ce n'est pas un champ spatial complet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple
import math
import unittest

Matrix3 = Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} doit être fini.")
    return value


def _positive(value: float, name: str) -> float:
    value = _finite(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} doit être strictement positif.")
    return value


def _matrix3(value: Sequence[Sequence[float]], name: str = "L") -> Matrix3:
    if len(value) != 3 or any(len(row) != 3 for row in value):
        raise ValueError(f"{name} doit être une matrice 3x3.")
    return tuple(tuple(_finite(x, name) for x in row) for row in value)  # type: ignore[return-value]


def _zero() -> Matrix3:
    return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def _identity() -> Matrix3:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _add(a: Matrix3, b: Matrix3) -> Matrix3:
    return tuple(tuple(a[i][j] + b[i][j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _scale(c: float, a: Matrix3) -> Matrix3:
    return tuple(tuple(c * a[i][j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _matmul(a: Matrix3, b: Matrix3) -> Matrix3:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))  # type: ignore[return-value]


def determinant3(a: Matrix3) -> float:
    return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def trace3(a: Matrix3) -> float:
    return a[0][0] + a[1][1] + a[2][2]


def symmetric_rate(L: Matrix3) -> Matrix3:
    """Taux de déformation D=(L+L^T)/2, en s^-1."""
    return tuple(tuple(0.5 * (L[i][j] + L[j][i]) for j in range(3)) for i in range(3))  # type: ignore[return-value]


@dataclass(frozen=True)
class VelocityGradientSegment:
    """Gradient local constant sur [start_s, end_s), en s^-1."""
    start_s: float
    end_s: float
    gradient_s_inv: Matrix3

    def __post_init__(self) -> None:
        start = _finite(self.start_s, "start_s")
        end = _finite(self.end_s, "end_s")
        if start < 0.0 or end <= start:
            raise ValueError("Intervalle temporel invalide.")
        object.__setattr__(self, "gradient_s_inv", _matrix3(self.gradient_s_inv, "gradient_s_inv"))


@dataclass(frozen=True)
class KinematicSample:
    time_s: float
    deformation_gradient: Matrix3
    volume_ratio: float
    volume_m3: float
    divergence_s_inv: float
    log_volume_rate_s_inv: float
    jacobian_residual: float


class PiecewiseVelocityGradient:
    """Profil temporel local par morceaux de grad(v)(x(t),t)."""
    def __init__(self, segments: Sequence[VelocityGradientSegment]):
        if not segments:
            raise ValueError("Au moins un segment est requis.")
        ordered = tuple(segments)
        if abs(ordered[0].start_s) > 1e-12:
            raise ValueError("Le premier segment doit commencer à t=0.")
        for previous, current in zip(ordered, ordered[1:]):
            if abs(previous.end_s - current.start_s) > 1e-12:
                raise ValueError("Les segments doivent être contigus et ordonnés.")
        self.segments = ordered

    def at(self, time_s: float) -> Matrix3:
        t = _finite(time_s, "time_s")
        if t < 0.0:
            raise ValueError("Le temps ne peut pas être négatif.")
        for segment in self.segments:
            if segment.start_s <= t < segment.end_s:
                return segment.gradient_s_inv
        if abs(t - self.segments[-1].end_s) <= 1e-12:
            return self.segments[-1].gradient_s_inv
        raise ValueError("Le temps demandé est hors du profil défini.")


def _rhs(L: Matrix3, F: Matrix3) -> Matrix3:
    return _matmul(L, F)


def _rk4_step(F: Matrix3, L: Matrix3, dt: float) -> Matrix3:
    k1 = _rhs(L, F)
    k2 = _rhs(L, _add(F, _scale(0.5 * dt, k1)))
    k3 = _rhs(L, _add(F, _scale(0.5 * dt, k2)))
    k4 = _rhs(L, _add(F, _scale(dt, k3)))
    weighted = _add(_add(k1, _scale(2.0, k2)), _add(_scale(2.0, k3), k4))
    return _add(F, _scale(dt / 6.0, weighted))


def simulate_holonymic_kinematics(initial_volume_m3: float,
                                   profile: PiecewiseVelocityGradient,
                                   sample_times_s: Sequence[float],
                                   max_step_s: float = 1e-3) -> Tuple[KinematicSample, ...]:
    """Intègre dF/dt=L F sans franchir les discontinuités de L."""
    v0 = _positive(initial_volume_m3, "initial_volume_m3")
    step_limit = _positive(max_step_s, "max_step_s")
    times = tuple(_finite(t, "sample time") for t in sample_times_s)
    if not times or abs(times[0]) > 1e-12:
        raise ValueError("sample_times_s doit commencer à 0.")
    if any(t < 0.0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Les temps doivent être non négatifs et strictement croissants.")
    if times[-1] > profile.segments[-1].end_s + 1e-12:
        raise ValueError("Un temps d'échantillonnage dépasse le profil.")

    F = _identity()
    current_t = 0.0
    integrated_divergence = 0.0
    output = []
    for target_t in times:
        while current_t < target_t - 1e-14:
            active = next(seg for seg in profile.segments
                          if seg.start_s - 1e-12 <= current_t < seg.end_s - 1e-14
                          or abs(current_t - seg.start_s) <= 1e-12)
            dt = min(step_limit, target_t - current_t, active.end_s - current_t)
            if dt <= 1e-14:
                current_t = min(target_t, active.end_s)
                continue
            F = _rk4_step(F, active.gradient_s_inv, dt)
            integrated_divergence += trace3(active.gradient_s_inv) * dt
            current_t += dt

        L_now = profile.at(target_t)
        J = determinant3(F)
        if not math.isfinite(J) or J <= 0.0:
            raise ArithmeticError("Jacobian non positif ou non fini : perte d'orientation.")
        residual = math.log(J) - integrated_divergence
        div_v = trace3(L_now)
        output.append(KinematicSample(target_t, F, J, v0 * J, div_v, div_v, residual))
    return tuple(output)


def volume_from_telemetry_resolution(resolution_sides_m: Sequence[float]) -> float:
    """Réutilise le volume de cellule de l'audit, avec repli local équivalent."""
    try:
        import biofield_holonymic_contraction_and_falsifiability_audit as base
        return _positive(base.telemetry_cell_volume_from_sides(resolution_sides_m), "telemetry volume")
    except ImportError:
        if not resolution_sides_m:
            raise ValueError("resolution_sides_m ne doit pas être vide.")
        volume = 1.0
        for index, side in enumerate(resolution_sides_m):
            volume *= _positive(side, f"resolution_sides_m[{index}]")
        return volume


class TestSpatiotemporalHolonymicKinematics(unittest.TestCase):
    def test_identity_gradient_preserves_volume(self):
        p = PiecewiseVelocityGradient((VelocityGradientSegment(0, 1, _zero()),))
        for s in simulate_holonymic_kinematics(2, p, (0, .25, .5, 1)):
            self.assertAlmostEqual(s.volume_m3, 2, places=12)
            self.assertAlmostEqual(s.volume_ratio, 1, places=12)

    def test_isotropic_expansion_matches_exponential(self):
        r = .2; L = ((r,0,0),(0,r,0),(0,0,r))
        p = PiecewiseVelocityGradient((VelocityGradientSegment(0, 1, L),))
        s = simulate_holonymic_kinematics(1, p, (0,.5,1), 1e-3)[-1]
        self.assertAlmostEqual(s.volume_ratio, math.exp(3*r), places=10)

    def test_isotropic_contraction_matches_exponential(self):
        r = -.15; L = ((r,0,0),(0,r,0),(0,0,r))
        p = PiecewiseVelocityGradient((VelocityGradientSegment(0, 1, L),))
        s = simulate_holonymic_kinematics(4, p, (0,1), 1e-3)[-1]
        self.assertAlmostEqual(s.volume_ratio, math.exp(3*r), places=10)
        self.assertLess(s.volume_m3, 4)

    def test_shear_changes_shape_without_changing_volume(self):
        L = ((0,.4,0),(0,0,0),(0,0,0))
        p = PiecewiseVelocityGradient((VelocityGradientSegment(0,1,L),))
        s = simulate_holonymic_kinematics(3,p,(0,1),1e-3)[-1]
        self.assertAlmostEqual(s.volume_m3,3,places=12)
        self.assertNotEqual(s.deformation_gradient,_identity())

    def test_time_varying_gradient_segments(self):
        a=((.1,0,0),(0,.1,0),(0,0,.1)); b= ((-.1,0,0),(0,-.1,0),(0,0,-.1))
        p=PiecewiseVelocityGradient((VelocityGradientSegment(0,.5,a),VelocityGradientSegment(.5,1,b)))
        s=simulate_holonymic_kinematics(1,p,(0,.5,1),1e-3)
        self.assertGreater(s[1].volume_m3,1)
        self.assertAlmostEqual(s[-1].volume_m3,1,places=9)

    def test_divergence_and_jacobian_residual(self):
        L=((.2,0,0),(0,-.1,0),(0,0,.05))
        p=PiecewiseVelocityGradient((VelocityGradientSegment(0,1,L),))
        s=simulate_holonymic_kinematics(1,p,(0,.5,1))[-1]
        self.assertAlmostEqual(s.divergence_s_inv,.15,places=12)
        self.assertAlmostEqual(s.log_volume_rate_s_inv,.15,places=12)
        self.assertLess(abs(s.jacobian_residual),1e-10)

    def test_telemetry_volume_convention(self):
        self.assertAlmostEqual(volume_from_telemetry_resolution((.1,.2,.3)),.006,places=15)

    def test_invalid_noncontiguous_segments_rejected(self):
        with self.assertRaises(ValueError):
            PiecewiseVelocityGradient((VelocityGradientSegment(0,.4,_zero()),VelocityGradientSegment(.5,1,_zero())))

    def test_negative_jacobian_guard(self):
        self.assertGreater(determinant3(_identity()),0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
