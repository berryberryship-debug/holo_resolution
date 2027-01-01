
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS — BIOFIELD MODEL

AUDIT WASSERSTEIN — CERTIFICATS PRIMAL / DUAL
Confrontation CLARABEL / SCS.

Renforcements :
    1. Faisabilité indépendante du plan primal.
    2. Hermiticité et trace du témoin dual.
    3. Recalcul indépendant de la contrainte de Lipschitz.
    4. Recherche des potentiels locaux K_i par deux solveurs.
    5. Vérification de la borne duale.
    6. Compatibilité des intervalles primal-dual.

Aucun module existant n'est modifié.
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


# ============================================================
# CONFIGURATION
# ============================================================

DIMS = (2, 2)

TIMES = (0.30, 1.00)

TRAJECTORIES = ("a", "b")

SOLVERS = (
    ("CLARABEL", cp.CLARABEL),
    ("SCS", cp.SCS),
)

PLAN_TOL = 1e-7
WITNESS_TOL = 1e-7

LIPSCHITZ_TOL = 1e-5
LIPSCHITZ_SOLVER_TOL = 5e-5

INTERVAL_TOL = 1e-6
CENTRAL_DIFF_TOL = 1e-6
LOWER_IDENTITY_TOL = 1e-6


# ============================================================
# ALGEBRE LINEAIRE
# ============================================================

def partial_trace_qudit(matrix, index, dims):
    """Trace partielle du qudit index."""

    n = len(dims)

    tensor = matrix.reshape(dims + dims)

    return np.trace(
        tensor,
        axis1=index,
        axis2=n + index,
    )


def embed_numeric(K, index, dims):
    """
    Calcule indépendamment I_index tensor K.

    La permutation suit la convention de wasserstein_geometry.py.
    """

    total = int(np.prod(dims))

    order = (
        [index]
        + [
            j for j in range(len(dims))
            if j != index
        ]
    )

    idx = (
        np.arange(total)
        .reshape(dims)
        .transpose(order)
        .ravel()
    )

    permutation = np.zeros(
        (total, total),
        dtype=float,
    )

    permutation[idx, np.arange(total)] = 1.0

    embedded = (
        permutation
        @ np.kron(np.eye(dims[index]), K)
        @ permutation.T
    )

    return embedded


def operator_norm_hermitian(matrix):
    """Norme spectrale d'une matrice hermitienne."""

    matrix = 0.5 * (
        matrix + matrix.conj().T
    )

    eigenvalues = np.linalg.eigvalsh(matrix)

    return float(
        np.max(np.abs(eigenvalues))
    )


# ============================================================
# VERIFICATION DU PLAN PRIMAL
# ============================================================

def inspect_primal_plan(result, delta):

    identity = np.zeros_like(delta)

    plan_sum = sum(
        result.plan,
        identity,
    )

    sum_residual = float(
        np.linalg.norm(
            plan_sum - delta,
            ord="fro",
        )
    )

    partial_residuals = []

    for index, part in enumerate(result.plan):

        residual = partial_trace_qudit(
            part,
            index,
            DIMS,
        )

        partial_residuals.append(
            float(
                np.linalg.norm(
                    residual,
                    ord="fro",
                )
            )
        )

    hermiticity_residual = max(
        float(
            np.linalg.norm(
                part - part.conj().T,
                ord="fro",
            )
        )
        for part in result.plan
    )

    plan_cost = float(
        sum(result.shares)
    )

    return {
        "sum_residual": sum_residual,
        "partial_trace_residual": max(
            partial_residuals
        ),
        "hermiticity_residual": hermiticity_residual,
        "plan_cost": plan_cost,
    }


# ============================================================
# VERIFICATION INDEPENDANTE DE LIPSCHITZ
# ============================================================

def solve_fixed_witness_norm(
    witness,
    index,
    dims,
    solver_name,
    solver,
):
    """
    Pour un témoin H fixé, résout :

        min_K t

    sous les contraintes :

        -t I <= H - I_i tensor K <= t I.

    Le contrôle final utilise la norme spectrale calculée
    directement sur le K retourné, pas seulement t.
    """

    total = int(np.prod(dims))
    reduced_dimension = total // dims[index]

    K = cp.Variable(
        (reduced_dimension, reduced_dimension),
        hermitian=True,
    )

    t = cp.Variable(
        nonneg=True,
    )

    order = (
        [index]
        + [
            j for j in range(len(dims))
            if j != index
        ]
    )

    idx = (
        np.arange(total)
        .reshape(dims)
        .transpose(order)
        .ravel()
    )

    permutation = np.zeros(
        (total, total),
        dtype=float,
    )

    permutation[idx, np.arange(total)] = 1.0

    embedded = (
        permutation
        @ cp.kron(
            np.eye(dims[index]),
            K,
        )
        @ permutation.T
    )

    A = cp.Constant(witness) - embedded

    identity = np.eye(total)

    constraints = [
        t * identity - A >> 0,
        t * identity + A >> 0,
    ]

    problem = cp.Problem(
        cp.Minimize(t),
        constraints,
    )

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        if solver_name == "SCS":

            problem.solve(
                solver=solver,
                eps=1e-8,
                max_iters=200000,
            )

        elif solver_name == "CLARABEL":

            problem.solve(
                solver=solver,
                tol_gap_abs=1e-9,
                tol_gap_rel=1e-9,
                tol_feas=1e-9,
                max_iter=1000,
            )

        else:

            problem.solve(solver=solver)

    if problem.status not in (
        cp.OPTIMAL,
        cp.OPTIMAL_INACCURATE,
    ):
        raise ArithmeticError(
            f"Lipschitz {solver_name}, qudit {index} : "
            f"{problem.status}"
        )

    if K.value is None or t.value is None:
        raise ArithmeticError(
            "Le solveur n'a pas retourné K ou t."
        )

    K_value = 0.5 * (
        K.value + K.value.conj().T
    )

    embedded_value = embed_numeric(
        K_value,
        index,
        dims,
    )

    residual_matrix = witness - embedded_value

    actual_norm = operator_norm_hermitian(
        residual_matrix
    )

    optimum_estimate = float(t.value)

    norm_slack = actual_norm - optimum_estimate

    # Vérification a posteriori des contraintes SDP.
    plus_slack = np.linalg.eigvalsh(
        optimum_estimate * identity
        - residual_matrix
    )

    minus_slack = np.linalg.eigvalsh(
        optimum_estimate * identity
        + residual_matrix
    )

    minimum_lmi_slack = float(
        min(
            np.min(plus_slack),
            np.min(minus_slack),
        )
    )

    return {
        "status": problem.status,
        "optimum_estimate": optimum_estimate,
        "actual_norm": actual_norm,
        "norm_slack": float(norm_slack),
        "lmi_violation": max(
            0.0,
            -minimum_lmi_slack,
        ),
        "warnings": tuple(
            str(item.message)
            for item in caught
        ),
    }


def verify_lipschitz(
    witness,
    solver_name,
    solver,
):
    """
    Vérifie les deux potentiels locaux K_i.

    Pour chaque qudit, calcule une borne supérieure explicite
    sur min_K ||H - I_i tensor K||_inf.

    Ainsi :

        2 max_i ||H - I_i tensor K_i||_inf <= 1

    constitue un certificat de faisabilité du témoin.
    """

    site_results = []

    print(
        f"\n  Vérification Lipschitz indépendante : {solver_name}"
    )

    for index in range(len(DIMS)):

        result = solve_fixed_witness_norm(
            witness,
            index,
            DIMS,
            solver_name,
            solver,
        )

        site_results.append(result)

        print(
            f"    Qu dit {index} | "
            f"t*={result['optimum_estimate']:.12e} | "
            f"norme réelle={result['actual_norm']:.12e} | "
            f"écart={result['norm_slack']:.3e} | "
            f"violation LMI={result['lmi_violation']:.3e} | "
            f"statut={result['status']}"
        )

        for message in result["warnings"]:
            print("      AVERTISSEMENT :", message)

    lipschitz_optimum = 2.0 * max(
        item["optimum_estimate"]
        for item in site_results
    )

    # Borne supérieure explicite construite avec les K retournés.
    lipschitz_upper = 2.0 * max(
        item["actual_norm"]
        for item in site_results
    )

    maximum_lmi_violation = max(
        item["lmi_violation"]
        for item in site_results
    )

    return {
        "lipschitz_optimum": lipschitz_optimum,
        "lipschitz_upper": lipschitz_upper,
        "maximum_lmi_violation": maximum_lmi_violation,
        "feasible": (
            lipschitz_upper <= 1.0 + LIPSCHITZ_TOL
            and maximum_lmi_violation <= LIPSCHITZ_TOL
        ),
        "site_results": site_results,
    }


def verify_lipschitz_both_solvers(witness):

    reports = {}

    for solver_name, solver in SOLVERS:

        reports[solver_name] = verify_lipschitz(
            witness,
            solver_name,
            solver,
        )

    clarabel = reports["CLARABEL"]
    scs = reports["SCS"]

    optimum_difference = abs(
        clarabel["lipschitz_optimum"]
        - scs["lipschitz_optimum"]
    )

    print("\n  --- SYNTHESE LIPSCHITZ ---")

    for name, report in reports.items():

        print(
            f"  {name} | "
            f"semi-norme estimée="
            f"{report['lipschitz_optimum']:.12e} | "
            f"borne explicite="
            f"{report['lipschitz_upper']:.12e} | "
            f"faisable="
            f"{report['feasible']}"
        )

    print(
        "  Différence des semi-normes estimées :",
        f"{optimum_difference:.6e}",
    )

    solver_agreement = (
        optimum_difference <= LIPSCHITZ_SOLVER_TOL
    )

    return {
        "reports": reports,
        "solver_difference": optimum_difference,
        "solver_agreement": solver_agreement,
        "feasible": all(
            report["feasible"]
            for report in reports.values()
        ),
    }


# ============================================================
# AUDIT D'UN SOLVEUR WASSERSTEIN
# ============================================================

def run_wasserstein_solver(
    name,
    solver,
    rho,
    rho_inf,
    delta,
):

    print()
    print(f"--- WASSERSTEIN : {name} ---")

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        result = quantum_w1(
            rho,
            rho_inf,
            dims=DIMS,
            solver=solver,
        )

    plan_report = inspect_primal_plan(
        result,
        delta,
    )

    witness = 0.5 * (
        result.witness + result.witness.conj().T
    )

    witness_trace = float(
        abs(np.trace(witness))
    )

    witness_hermiticity = float(
        np.linalg.norm(
            result.witness - result.witness.conj().T,
            ord="fro",
        )
    )

    dual_objective = float(
        np.real(
            np.trace(witness @ delta)
        )
    )

    expected_lower = max(
        result.trace_distance,
        dual_objective,
    )

    lower_identity_error = abs(
        result.lower - expected_lower
    )

    print("Statuts primal/dual :", result.statuses)

    print(f"Borne inférieure    : {result.lower:.12e}")
    print(f"Borne supérieure    : {result.upper:.12e}")
    print(f"Valeur centrale     : {result.value:.12e}")
    print(f"Gap primal-dual     : {result.gap:.12e}")
    print(f"Distance trace      : {result.trace_distance:.12e}")

    print(f"Objectif dual       : {dual_objective:.12e}")
    print(f"Erreur identité lower : {lower_identity_error:.6e}")

    print(
        "Résidu somme plan   :",
        f"{plan_report['sum_residual']:.6e}",
    )

    print(
        "Résidu traces partielles :",
        f"{plan_report['partial_trace_residual']:.6e}",
    )

    print(
        "Résidu hermiticité plan :",
        f"{plan_report['hermiticity_residual']:.6e}",
    )

    print(
        "Coût du plan primal réparé :",
        f"{plan_report['plan_cost']:.12e}",
    )

    print(f"Trace témoin dual    : {witness_trace:.6e}")
    print(
        "Hermiticité témoin :",
        f"{witness_hermiticity:.6e}",
    )

    for item in caught:
        print("AVERTISSEMENT :", str(item.message))

    # --------------------------------------------------------
    # Faisabilité du plan
    # --------------------------------------------------------

    plan_ok = (
        plan_report["sum_residual"] <= PLAN_TOL
        and plan_report["partial_trace_residual"] <= PLAN_TOL
        and plan_report["hermiticity_residual"] <= PLAN_TOL
        and result.upper <= plan_report["plan_cost"] + PLAN_TOL
    )

    # --------------------------------------------------------
    # Faisabilité élémentaire du témoin
    # --------------------------------------------------------

    witness_basic_ok = (
        witness_trace <= WITNESS_TOL
        and witness_hermiticity <= WITNESS_TOL
    )

    # --------------------------------------------------------
    # Intervalle primal-dual
    # --------------------------------------------------------

    interval_ok = (
        np.isfinite(result.lower)
        and np.isfinite(result.upper)
        and result.lower <= result.upper + INTERVAL_TOL
        and result.lower >= result.trace_distance - INTERVAL_TOL
    )

    # --------------------------------------------------------
    # Vérification Lipschitz indépendante
    # --------------------------------------------------------

    lipschitz_report = verify_lipschitz_both_solvers(
        witness
    )

    dual_ok = (
        lipschitz_report["feasible"]
        and lipschitz_report["solver_agreement"]
        and dual_objective <= result.upper + INTERVAL_TOL
        and lower_identity_error <= LOWER_IDENTITY_TOL
    )

    print("\n--- VALIDATION DU CERTIFICAT ---")
    print("Plan primal valide :", plan_ok)
    print("Témoin hermitien et centré :", witness_basic_ok)
    print("Intervalle cohérent :", interval_ok)
    print("Certificat dual Lipschitz :", dual_ok)

    return {
        "result": result,
        "plan_ok": plan_ok,
        "witness_basic_ok": witness_basic_ok,
        "interval_ok": interval_ok,
        "dual_ok": dual_ok,
        "lipschitz": lipschitz_report,
        "warnings": tuple(
            str(item.message)
            for item in caught
        ),
    }


# ============================================================
# COMPARAISON D'UN CAS
# ============================================================

def compare_case(model, rho_inf, trajectory, time):

    print()
    print("=" * 84)
    print(f"TRAJECTOIRE {trajectory} — t = {time:.2f}")
    print("=" * 84)

    rho0 = initial_state(trajectory)

    rho = evolve(
        model,
        rho0,
        [time],
    )[0]

    delta = rho - rho_inf
    delta = 0.5 * (
        delta + delta.conj().T
    )

    total = int(np.prod(DIMS))

    delta -= (
        np.trace(delta).real
        / total
        * np.eye(total)
    )

    results = {}

    for solver_name, solver in SOLVERS:

        try:

            results[solver_name] = run_wasserstein_solver(
                solver_name,
                solver,
                rho,
                rho_inf,
                delta,
            )

        except Exception as exc:

            print(
                f"\nÉCHEC {solver_name} : "
                f"{type(exc).__name__}: {exc}"
            )

            results[solver_name] = None

    print()
    print("--- COMPARAISON DES SOLVEURS ---")

    first = results.get("CLARABEL")
    second = results.get("SCS")

    if first is None or second is None:

        print(
            "Comparaison incomplète : "
            "au moins un solveur a échoué."
        )

        return False

    r1 = first["result"]
    r2 = second["result"]

    common_lower = max(
        r1.lower,
        r2.lower,
    )

    common_upper = min(
        r1.upper,
        r2.upper,
    )

    interval_overlap = (
        common_lower <= common_upper + INTERVAL_TOL
    )

    central_difference = abs(
        r1.value - r2.value
    )

    print(
        f"Intersection inférieure : "
        f"{common_lower:.12e}"
    )

    print(
        f"Intersection supérieure : "
        f"{common_upper:.12e}"
    )

    print(
        f"Écart entre valeurs centrales : "
        f"{central_difference:.12e}"
    )

    print(
        "Intervalles compatibles :",
        "OUI" if interval_overlap else "NON",
    )

    checks = (
        first["plan_ok"],
        second["plan_ok"],
        first["witness_basic_ok"],
        second["witness_basic_ok"],
        first["interval_ok"],
        second["interval_ok"],
        first["dual_ok"],
        second["dual_ok"],
        interval_overlap,
        central_difference <= CENTRAL_DIFF_TOL,
    )

    passed = all(checks)

    print()
    print(
        "RÉSULTAT DU CAS :",
        "CONFORME" if passed else "À EXAMINER",
    )

    return passed


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    installed = set(
        cp.installed_solvers()
    )

    print("=" * 84)
    print(
        "AUDIT WASSERSTEIN — "
        "CERTIFICATS PRIMAL / DUAL"
    )
    print("=" * 84)

    print(
        "Solveurs disponibles :",
        sorted(installed),
    )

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

    equilibrium_residual = float(
        np.linalg.norm(
            model.apply(rho_inf),
            ord="fro",
        )
    )

    print(
        "Résidu stationnaire :",
        f"{equilibrium_residual:.6e}",
    )

    if equilibrium_residual > 1e-10:
        raise ArithmeticError(
            "L'état stationnaire n'est pas suffisamment précis."
        )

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
    print("=" * 84)
    print("SYNTHESE GENERALE")
    print("=" * 84)

    passed = sum(outcomes)

    print(
        f"Cas conformes : {passed}/{len(outcomes)}"
    )

    if passed == len(outcomes):

        print(
            "Les certificats primaux et duaux "
            "ont passé les contrôles indépendants."
        )

    else:

        print(
            "Des certificats nécessitent "
            "une vérification supplémentaire."
        )

    print()
    print("LIMITES")

    print(
        "1. Les contrôles sont numériques et à tolérance finie."
    )

    print(
        "2. La borne Lipschitz utilise des potentiels locaux "
        "K_i construits indépendamment."
    )

    print(
        "3. La compatibilité des solveurs ne constitue pas "
        "une preuve analytique générale."
    )

    print("=" * 84)


if __name__ == "__main__":
    main()
