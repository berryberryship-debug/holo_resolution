#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Couplage exploratoire cinématique ↔ volume télémétrique ↔ énergie.

Le volume matériel V(t)=V0 det(F(t)) est injecté dans une loi temporelle
illustrative dE/dt=-(lambda_t+kappa_t*(V/V0)**beta). Cette loi n'est pas
une dérivation thermodynamique ni une nouvelle loi physique.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from biofield_spatiotemporal_holonymic_kinematics import (
    Matrix3, PiecewiseVelocityGradient, VelocityGradientSegment,
    KinematicSample, simulate_holonymic_kinematics,
    volume_from_telemetry_resolution,
)
from biofield_holonymic_contraction_and_falsifiability_audit import (
    PiecewiseLogGradient, EnergyProfile,
    compute_energy_profile_multidim, telemetry_cell_volume_from_sides,
)


def integrate_energy_along_kinematics(
    V0: float, samples: Sequence[KinematicSample], E0: float,
    baseline_loss_per_s: float, kappa0_per_s: float, beta: float = 1.0,
) -> List[Tuple[float, float, float, float]]:
    """Trapèzes temporels; retourne [(t, V, J, E), ...]."""
    if not math.isfinite(V0) or V0 <= 0:
        raise ValueError("V0 doit être fini et strictement positif.")
    if not math.isfinite(E0) or E0 < 0:
        raise ValueError("E0 doit être fini et positif ou nul.")
    if not math.isfinite(baseline_loss_per_s) or baseline_loss_per_s < 0:
        raise ValueError("baseline_loss_per_s doit être positif ou nul.")
    if not math.isfinite(kappa0_per_s) or kappa0_per_s < 0:
        raise ValueError("kappa0_per_s doit être positif ou nul.")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta doit être fini et positif ou nul.")
    if not samples:
        return []
    if any(b.time_s <= a.time_s for a, b in zip(samples, samples[1:])):
        raise ValueError("Les temps des échantillons doivent être strictement croissants.")
    out = [(samples[0].time_s, samples[0].volume_m3, samples[0].volume_ratio, E0)]
    E = E0
    for prev, curr in zip(samples, samples[1:]):
        dt = curr.time_s - prev.time_s
        rate_prev = baseline_loss_per_s + kappa0_per_s * (prev.volume_m3 / V0) ** beta
        rate_curr = baseline_loss_per_s + kappa0_per_s * (curr.volume_m3 / V0) ** beta
        E = max(0.0, E - 0.5 * (rate_prev + rate_curr) * dt)
        out.append((curr.time_s, curr.volume_m3, curr.volume_ratio, E))
    return out


def scenario_telemetry_volume_under_kinematics() -> None:
    print("\n" + "=" * 64 + "\n  A. Volume télémétrique initial → transport cinématique\n" + "=" * 64)
    h0 = (0.002, 0.0015, 0.001)
    V0 = volume_from_telemetry_resolution(h0)
    L: Matrix3 = ((0.20,0.15,0.0),(0.0,0.10,0.0),(0.0,0.0,0.05))
    p = PiecewiseVelocityGradient((VelocityGradientSegment(0,2,L),))
    samples = simulate_holonymic_kinematics(V0,p,(0,.5,1,1.5,2),5e-4)
    print(f"  h0={h0} m ; V0={V0:.6e} m³")
    print(f"  {'t(s)':>7} {'J':>12} {'V(m³)':>14} {'V/V0':>10}")
    for s in samples:
        print(f"  {s.time_s:7.3f} {s.volume_ratio:12.6f} {s.volume_m3:14.6e} {s.volume_m3/V0:10.6f}")
    theoretical = math.exp((.20+.10+.05)*2)
    print(f"  J théorique={theoretical:.8f} ; J simulé={samples[-1].volume_ratio:.8f}")


def scenario_energy_coupled_to_kinematic_volume() -> None:
    print("\n" + "=" * 64 + "\n  B. Couplage énergie ↔ volume transporté\n" + "=" * 64)
    V0 = volume_from_telemetry_resolution((.001,.001,.001)); E0=10.0
    expand=((.15,0,0),(0,.15,0),(0,0,.15))
    contract= ((-.12,0,0),(0,-.12,0),(0,0,-.12))
    p=PiecewiseVelocityGradient((VelocityGradientSegment(0,1,expand),VelocityGradientSegment(1,2.5,contract)))
    times=tuple(i*.25 for i in range(11))
    samples=simulate_holonymic_kinematics(V0,p,times,4e-4)
    series=integrate_energy_along_kinematics(V0,samples,E0,.3,.8,1.0)
    print("  dE/dt = -(0.3 + 0.8*(V/V0)) ; coefficients en s⁻¹")
    print(f"  {'t':>6} {'J':>10} {'V/V0':>10} {'E(J)':>10} {'perte':>10}")
    for t,V,J,E in series:
        print(f"  {t:6.2f} {J:10.5f} {V/V0:10.5f} {E:10.4f} {E0-E:10.4f}")


def scenario_compare_radial_audit_vs_kinematic() -> None:
    print("\n" + "=" * 64 + "\n  C. Juxtaposition audit radial (r) ↔ cinématique (t)\n" + "=" * 64)
    h0=(.001,.001,.001); g=PiecewiseLogGradient(((0.0,.4),))
    ep=EnergyProfile(initial_energy=10.0,baseline_loss_per_m=.2,kappa0=.5,beta=1.0)
    radial=compute_energy_profile_multidim((0,.25,.5,.75,1),ep,h0,(g,g,g),exact_analytical=True)
    print("  Audit radial :")
    print(f"  {'r(m)':>8} {'V_cell(m³)':>14} {'E(J)':>10}")
    for r,V,E in zip(radial.distances_m,radial.cell_volumes_m3,radial.energies_j):
        print(f"  {r:8.3f} {V:14.6e} {E:10.4f}")
    V0=telemetry_cell_volume_from_sides(h0)
    L=((.25,0,0),(0,.25,0),(0,0,.25))
    p=PiecewiseVelocityGradient((VelocityGradientSegment(0,1,L),))
    samples=simulate_holonymic_kinematics(V0,p,(0,.25,.5,.75,1),5e-4)
    print("  Transport temporel :")
    print(f"  {'t(s)':>8} {'V(t)(m³)':>14} {'J':>10}")
    for s in samples:
        print(f"  {s.time_s:8.3f} {s.volume_m3:14.6e} {s.volume_ratio:10.5f}")
    print("  V_cell(r) = résolution spatiale ; V_mat(t) = volume matériel transporté.")


def main() -> None:
    print("\n" + "#"*64 + "\n  COUPLAGE VOLUME TÉLÉMÉTRIQUE ↔ CINÉMATIQUE ↔ ÉNERGIE\n" + "#"*64)
    scenario_telemetry_volume_under_kinematics()
    scenario_energy_coupled_to_kinematic_volume()
    scenario_compare_radial_audit_vs_kinematic()
    print("\nRéserve : couplage numérique exploratoire; dE/dt est une analogie temporelle,")
    print("pas une loi physique dérivée ni une preuve biologique ou ontologique.\n")


if __name__ == "__main__":
    main()
