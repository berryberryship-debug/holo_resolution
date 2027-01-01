
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS — BIOFIELD MODEL

AUDIT BETA-OMEGA — WASSERSTEIN QUANTIQUE

Balayage thermique sur les deux trajectoires :

    a : lambda_a = Gamma / 2
    b : lambda_b = Gamma

Mesures :
    W1_Q(rho_t, rho_inf)
    Bornes primale et duale
    Gap primal-dual
    Distance de Bures
    Distance trace

Le temps réduit est adapté au taux spectral dominant :

    s = lambda * t

Les temps étudiés sont :
    s = 0, 1, 3, 5

Solveur principal : CLARABEL.

Ce script ne modifie aucun module existant.
Il ne prétend pas démontrer une contraction continue.
"""

from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np

from thermal_lindblad import (
    ThermalModel,
    initial_state,
    evolve,
)

from wasserstein_geometry import quantum_w1
from bures_geometry import bures_distance


# ============================================================
# CONFIGURATION
# ============================================================

GAMMA = 1.0
OMEGA = (1.0, 1.0)

BETA_OMEGA_VALUES = (
    0.25,
    0.50,
    1.00,
    1.50,
    2.00,
    3.00,
)

TRAJECTORIES = ("a", "b")

SCALED_TIMES = (
    0.0,
    1.0,
    3.0,
    5.0,
)

DIMS = (2, 2)

WASSERSTEIN_SOLVER = cp.CLARABEL

NUMERICAL_TOL = 1e-8


# ============================================================
# PARAMETRES THERMIQUES
# ============================================================

def thermal_gamma_total(x):
    """
    Gamma = gamma * coth(beta*omega/2).
    """

    return GAMMA / np.tanh(x / 2.0)


def spectral_rate(x, trajectory):
    """
    Taux spectral dominant du modèle étudié.
    """

    gamma_total = thermal_gamma_total(x)

    if trajectory == "a":
        return gamma_total / 2.0

    if trajectory == "b":
        return gamma_total

    raise ValueError(
        f"Trajectoire inconnue : {trajectory}"
    )


def build_model(x):
    """
    x = beta * omega.

    Les deux fréquences omega étant identiques :
        beta = x / omega.
    """

    beta = x / OMEGA[0]

    model = ThermalModel(
        gamma=(GAMMA, GAMMA),
        omega=OMEGA,
        beta=beta,
    )

    return model


# ============================================================
# MESURES
# ============================================================

def evaluate_state(rho, rho_inf):
    """
    Calcule les distances Wasserstein, Bures et trace.
    Conserve les deux bornes Wasserstein.
    """

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        result = quantum_w1(
            rho,
            rho_inf,
            dims=DIMS,
            solver=WASSERSTEIN_SOLVER,
        )

    db = float(
        bures_distance(rho, rho_inf)
    )

    minimum_eigenvalue = float(
        np.linalg.eigvalsh(rho)[0]
    )

    interval_valid = (
        np.isfinite(result.lower)
        and np.isfinite(result.upper)
        and result.lower >= -NUMERICAL_TOL
        and result.upper >= result.lower - NUMERICAL_TOL
        and result.lower >= result.trace_distance - NUMERICAL_TOL
        and result.gap >= -NUMERICAL_TOL
    )

    return {
        "wasserstein_lower": float(result.lower),
        "wasserstein_upper": float(result.upper),
        "wasserstein_value": float(result.value),
        "wasserstein_gap": float(result.gap),
        "trace_distance": float(result.trace_distance),
        "bures_distance": db,
        "minimum_eigenvalue": minimum_eigenvalue,
        "solver_statuses": result.statuses,
        "warnings": tuple(
            str(item.message)
            for item in caught
        ),
        "interval_valid": interval_valid,
    }


# ============================================================
# AUDIT D'UNE TRAJECTOIRE
# ============================================================

def audit_trajectory(x, trajectory):

    print()
    print("=" * 100)
    print(
        f"BETA OMEGA = {x:.4f} | "
        f"TRAJECTOIRE = {trajectory}"
    )
    print("=" * 100)

    model = build_model(x)

    rho_inf = model.stationary()

    gamma_total = thermal_gamma_total(x)

    rate = spectral_rate(
        x,
        trajectory,
    )

    rho0 = initial_state(trajectory)

    physical_times = tuple(
        s / rate
        for s in SCALED_TIMES
    )

    states = evolve(
        model,
        rho0,
        physical_times,
    )

    print(f"Gamma total : {gamma_total:.12f}")
    print(f"Taux spectral dominant : {rate:.12f}")
    print(f"Temps réduits : {SCALED_TIMES}")

    print()
    print(
        f"{'s':>6} | "
        f"{'temps':>11} | "
        f"{'Bures':>13} | "
        f"{'W1 lower':>13} | "
        f"{'W1 upper':>13} | "
        f"{'gap':>11} | "
        f"{'trace':>11} | "
        f"{'statut':>22}"
    )

    print("-" * 119)

    records = []

    for s, time, rho in zip(
        SCALED_TIMES,
        physical_times,
        states,
    ):

        record = evaluate_state(
            rho,
            rho_inf,
        )

        record["scaled_time"] = float(s)
        record["physical_time"] = float(time)

        records.append(record)

        status = "/".join(
            record["solver_statuses"]
        )

        print(
            f"{s:6.2f} | "
            f"{time:11.6f} | "
            f"{record['bures_distance']:13.7e} | "
            f"{record['wasserstein_lower']:13.7e} | "
            f"{record['wasserstein_upper']:13.7e} | "
            f"{record['wasserstein_gap']:11.3e} | "
            f"{record['trace_distance']:11.4e} | "
            f"{status:>22}"
        )

        for message in record["warnings"]:
            print("  AVERTISSEMENT :", message)

    # --------------------------------------------------------
    # CONTROLES DE DECROISSANCE ECHANTILLONNEE
    # --------------------------------------------------------

    w1_values = np.array([
        r["wasserstein_value"]
        for r in records
    ])

    bures_values = np.array([
        r["bures_distance"]
        for r in records
    ])

    w1_monotone = bool(
        np.all(
            np.diff(w1_values) <= NUMERICAL_TOL
        )
    )

    bures_monotone = bool(
        np.all(
            np.diff(bures_values) <= NUMERICAL_TOL
        )
    )

    intervals_valid = all(
        r["interval_valid"]
        for r in records
    )

    # Vérification conservatrice :
    # borne supérieure au temps suivant <= borne inférieure
    # au temps précédent, à la tolérance près.
    interval_monotone = all(
        records[i + 1]["wasserstein_upper"]
        <= records[i]["wasserstein_lower"] + NUMERICAL_TOL
        for i in range(len(records) - 1)
    )

    warnings_count = sum(
        len(r["warnings"])
        for r in records
    )

    print()
    print("--- CONTROLES DE TRAJECTOIRE ---")

    print(
        "Wasserstein centrale non croissante :",
        w1_monotone,
    )

    print(
        "Intervalles Wasserstein séparés et décroissants :",
        interval_monotone,
    )

    print(
        "Distance Bures non croissante :",
        bures_monotone,
    )

    print(
        "Bornes Wasserstein cohérentes :",
        intervals_valid,
    )

    print(
        "Nombre d'avertissements solveur :",
        warnings_count,
    )

    initial_w1 = w1_values[0]
    final_w1 = w1_values[-1]

    if initial_w1 > 0.0:
        contraction_ratio = final_w1 / initial_w1
    else:
        contraction_ratio = float("nan")

    print(
        "Rapport W1(s=5) / W1(s=0) :",
        f"{contraction_ratio:.10e}",
    )

    return {
        "beta_omega": x,
        "trajectory": trajectory,
        "rate": rate,
        "records": records,
        "w1_monotone": w1_monotone,
        "interval_monotone": interval_monotone,
        "bures_monotone": bures_monotone,
        "intervals_valid": intervals_valid,
        "warnings_count": warnings_count,
        "contraction_ratio": contraction_ratio,
    }


# ============================================================
# SYNTHESE THERMIQUE
# ============================================================

def print_summary(results):

    print()
    print("=" * 100)
    print("SYNTHESE DU BALAYAGE WASSERSTEIN")
    print("=" * 100)

    print(
        f"{'beta*omega':>10} | "
        f"{'traj.':>6} | "
        f"{'W1 initial':>13} | "
        f"{'W1 final':>13} | "
        f"{'rapport final/initial':>22} | "
        f"{'W1 décroît':>11} | "
        f"{'Bures décroît':>14}"
    )

    print("-" * 107)

    for result in results:

        records = result["records"]

        initial = records[0]["wasserstein_value"]
        final = records[-1]["wasserstein_value"]

        print(
            f"{result['beta_omega']:10.4f} | "
            f"{result['trajectory']:>6} | "
            f"{initial:13.7e} | "
            f"{final:13.7e} | "
            f"{result['contraction_ratio']:22.7e} | "
            f"{str(result['w1_monotone']):>11} | "
            f"{str(result['bures_monotone']):>14}"
        )

    print()
    print("=" * 100)
    print("BILAN GLOBAL")
    print("=" * 100)

    total = len(results)

    w1_count = sum(
        item["w1_monotone"]
        for item in results
    )

    interval_count = sum(
        item["interval_monotone"]
        for item in results
    )

    bures_count = sum(
        item["bures_monotone"]
        for item in results
    )

    valid_count = sum(
        item["intervals_valid"]
        for item in results
    )

    warning_count = sum(
        item["warnings_count"]
        for item in results
    )

    print(
        f"Wasserstein centrale décroissante : "
        f"{w1_count}/{total}"
    )

    print(
        f"Intervalles décroissants certifiés : "
        f"{interval_count}/{total}"
    )

    print(
        f"Distance de Bures décroissante : "
        f"{bures_count}/{total}"
    )

    print(
        f"Bornes primal-dual cohérentes : "
        f"{valid_count}/{total}"
    )

    print(
        f"Avertissements solveur cumulés : "
        f"{warning_count}"
    )

    print()
    print(
        "Une décroissance aux temps échantillonnés "
        "ne démontre pas une contraction pour tout t."
    )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 100)
    print("AUDIT BETA-OMEGA — WASSERSTEIN QUANTIQUE")
    print("BURES | W1Q | THERMAL LINDBLAD")
    print("=" * 100)

    installed = set(
        cp.installed_solvers()
    )

    if WASSERSTEIN_SOLVER not in installed:
        raise RuntimeError(
            "CLARABEL n'est pas disponible."
        )

    print("Solveur principal :", WASSERSTEIN_SOLVER)
    print("Solveurs disponibles :", sorted(installed))
    print("Gamma de référence :", GAMMA)
    print("Omega :", OMEGA)
    print("Valeurs beta*omega :", BETA_OMEGA_VALUES)
    print("Trajectoires :", TRAJECTORIES)

    all_results = []

    for x in BETA_OMEGA_VALUES:

        for trajectory in TRAJECTORIES:

            result = audit_trajectory(
                x,
                trajectory,
            )

            all_results.append(result)

    print_summary(all_results)

    print()
    print("=" * 100)
    print("FIN AUDIT BETA-OMEGA — WASSERSTEIN QUANTIQUE")
    print("=" * 100)


if __name__ == "__main__":
    main()
