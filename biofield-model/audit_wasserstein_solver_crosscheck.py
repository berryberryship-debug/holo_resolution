#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS — BIOFIELD MODEL

AUDIT WASSERSTEIN — CONFRONTATION DES SOLVEURS

Compare CLARABEL et SCS sur les états thermiques
des trajectoires a et b aux temps présentant un intérêt.

Aucun module existant n'est modifié.
"""

from __future__ import annotations

import warnings
import numpy as np
import cvxpy as cp

from thermal_lindblad import ThermalModel, initial_state, evolve
from wasserstein_geometry import quantum_w1


DIMS = (2, 2)
TIMES = (0.30, 1.00)
TRAJECTORIES = ("a", "b")

SOLVERS = (
    ("CLARABEL", cp.CLARABEL),
    ("SCS", cp.SCS),
)

FEASIBILITY_TOL = 1e-7
INTERVAL_TOL = 1e-6


def partial_trace_qudit(matrix, index, dims):
    n = len(dims)
    tensor = matrix.reshape(dims + dims)
    return np.trace(
        tensor,
        axis1=index,
        axis2=n + index,
    )


def inspect_primal_plan(result, delta):
    plan_sum = sum(
        result.plan,
        np.zeros_like(delta),
    )

    sum_residual = float(
        np.linalg.norm(plan_sum - delta, ord="fro")
    )

    partial_trace_residuals = []

    for i, part in enumerate(result.plan):
        residual = partial_trace_qudit(
            part,
            i,
            DIMS,
        )
        partial_trace_residuals.append(
            float(np.linalg.norm(residual, ord="fro"))
        )

    hermiticity_residual = max(
        float(np.linalg.norm(
            part - part.conj().T,
            ord="fro",
        ))
        for part in result.plan
    )

    plan_cost = float(sum(result.shares))

    return {
        "sum_residual": sum_residual,
        "partial_trace_residual": max(partial_trace_residuals),
        "hermiticity_residual": hermiticity_residual,
        "plan_cost": plan_cost,
    }


def run_solver(name, solver, rho, rho_inf, delta):
    print()
    print(f"--- SOLVEUR : {name} ---")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        result = quantum_w1(
            rho,
            rho_inf,
            dims=DIMS,
            solver=solver,
        )

    plan_report = inspect_primal_plan(result, delta)

    witness_trace = float(abs(np.trace(result.witness)))
    witness_hermiticity = float(
        np.linalg.norm(
            result.witness - result.witness.conj().T,
            ord="fro",
        )
    )

    print("Statuts primal/dual :", result.statuses)
    print(f"Borne inférieure    : {result.lower:.12e}")
    print(f"Borne supérieure    : {result.upper:.12e}")
    print(f"Valeur centrale     : {result.value:.12e}")
    print(f"Gap primal-dual     : {result.gap:.12e}")
    print(f"Distance trace      : {result.trace_distance:.12e}")

    print("Résidu somme du plan :", plan_report["sum_residual"])
    print(
        "Résidu traces partielles :",
        plan_report["partial_trace_residual"],
    )
    print(
        "Résidu hermiticité plan :",
        plan_report["hermiticity_residual"],
    )
    print("Coût du plan réparé :", plan_report["plan_cost"])

    print("Trace du témoin dual :", witness_trace)
    print("Hermiticité témoin   :", witness_hermiticity)

    for item in caught:
        print("AVERTISSEMENT :", str(item.message))

    plan_ok = (
        plan_report["sum_residual"] <= FEASIBILITY_TOL
        and plan_report["partial_trace_residual"] <= FEASIBILITY_TOL
        and plan_report["hermiticity_residual"] <= FEASIBILITY_TOL
    )

    witness_ok = (
        witness_trace <= FEASIBILITY_TOL
        and witness_hermiticity <= FEASIBILITY_TOL
    )

    interval_ok = (
        np.isfinite(result.lower)
        and np.isfinite(result.upper)
        and result.lower <= result.upper + INTERVAL_TOL
    )

    return {
        "result": result,
        "plan_ok": plan_ok,
        "witness_ok": witness_ok,
        "interval_ok": interval_ok,
        "warnings": tuple(str(item.message) for item in caught),
    }


def compare_case(model, rho_inf, trajectory, time):
    print()
    print("=" * 78)
    print(f"TRAJECTOIRE {trajectory} — t = {time:.2f}")
    print("=" * 78)

    rho0 = initial_state(trajectory)
    rho = evolve(model, rho0, [time])[0]

    delta = rho - rho_inf
    delta = 0.5 * (delta + delta.conj().T)

    total = int(np.prod(DIMS))
    delta -= np.trace(delta).real / total * np.eye(total)

    results = {}

    for solver_name, solver in SOLVERS:
        try:
            results[solver_name] = run_solver(
                solver_name,
                solver,
                rho,
                rho_inf,
                delta,
            )
        except Exception as exc:
            print(f"ÉCHEC {solver_name} : {type(exc).__name__}: {exc}")
            results[solver_name] = None

    print()
    print("--- COMPARAISON DES CERTIFICATS ---")

    first = results.get("CLARABEL")
    second = results.get("SCS")

    if first is None or second is None:
        print("Comparaison incomplète : un solveur a échoué.")
        return False

    r1 = first["result"]
    r2 = second["result"]

    common_lower = max(r1.lower, r2.lower)
    common_upper = min(r1.upper, r2.upper)

    interval_overlap = (
        common_lower <= common_upper + INTERVAL_TOL
    )

    central_difference = abs(r1.value - r2.value)

    print(f"Intersection des bornes : {common_lower:.12e}")
    print(f"Limite supérieure commune : {common_upper:.12e}")
    print(f"Écart entre valeurs centrales : {central_difference:.12e}")

    print(
        "Intervalles compatibles :",
        "OUI" if interval_overlap else "NON",
    )

    checks = (
        first["plan_ok"],
        second["plan_ok"],
        first["witness_ok"],
        second["witness_ok"],
        first["interval_ok"],
        second["interval_ok"],
        interval_overlap,
        central_difference <= INTERVAL_TOL,
    )

    passed = all(checks)

    print(
        "Résultat du cas :",
        "CONFORME" if passed else "À EXAMINER",
    )

    return passed


def main():
    installed = set(cp.installed_solvers())

    print("=" * 78)
    print("AUDIT WASSERSTEIN — CONFRONTATION CLARABEL / SCS")
    print("=" * 78)

    print("Solveurs disponibles :", sorted(installed))

    missing = [
        name
        for name in ("CLARABEL", "SCS")
        if name not in installed
    ]

    if missing:
        raise RuntimeError(
            f"Solveurs requis indisponibles : {missing}"
        )

    model = ThermalModel()
    rho_inf = model.stationary()

    outcomes = []

    for trajectory in TRAJECTORIES:
        for time in TIMES:
            outcomes.append(
                compare_case(
                    model,
                    rho_inf,
                    trajectory,
                    time,
                )
            )

    print()
    print("=" * 78)
    print("SYNTHESE")
    print("=" * 78)

    passed = sum(outcomes)
    print(f"Cas conformes : {passed}/{len(outcomes)}")

    if passed == len(outcomes):
        print("Les deux solveurs donnent des certificats compatibles.")
    else:
        print("Certains cas nécessitent une analyse numérique supplémentaire.")

    print(
        "Cet audit vérifie la compatibilité numérique des résultats ; "
        "il ne constitue pas une preuve analytique."
    )


if __name__ == "__main__":
    main()
