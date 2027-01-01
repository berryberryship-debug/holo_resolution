
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
THERMAL GEOMETRY COMPARISON

Comparaison de quatre grandeurs le long de deux trajectoires
thermiques de Lindblad à deux qubits :

    D_B(t)     : distance de Bures à l'équilibre
    W1_Q(t)    : distance de Wasserstein quantique d'ordre 1
    v_B²(t)    : norme métrique de la vitesse selon Bures
    sigma(t)   : production d'entropie de Spohn

Référence commune :
    rho_inf = état stationnaire du modèle thermique.

Modules existants utilisés sans modification :
    bures_geometry.py
    coherence_measures.py
    thermal_lindblad.py
    wasserstein_geometry.py

Précautions :
    - La métrique de Bures n'est pas évaluée à t=0 :
      l'état initial est pur et se trouve à la frontière
      de l'espace des matrices de densité.
    - Les bornes primal-dual de Wasserstein sont conservées.
    - Les statuts et avertissements du solveur sont affichés.
    - Aucune équivalence entre les métriques n'est présumée.
    - M reste volontairement non défini.

Dépendances :
    numpy
    scipy
    cvxpy
    clarabel
"""

from __future__ import annotations

import sys
import warnings

from pathlib import Path

import cvxpy as cp
import numpy as np

# ============================================================
# RESOLUTION DES IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bures_geometry import (
    bures_distance,
    bures_metric_component,
)

from thermal_lindblad import (
    ThermalModel,
    initial_state,
    evolve,
    entropy_production,
)

from wasserstein_geometry import quantum_w1


# ============================================================
# CONFIGURATION
# ============================================================

TIMES = (
    0.0,
    0.05,
    0.30,
    1.0,
    3.0,
    6.0,
)

TRAJECTORIES = ("a", "b")

WASSERSTEIN_SOLVER = cp.CLARABEL

NUMERICAL_ATOL = 1e-8


# ============================================================
# UTILITAIRES
# ============================================================

def format_number(value, precision=10):
    """Format numérique sans masquer les infinis et NaN."""

    if value is None:
        return "non évalue"

    value = float(value)

    if np.isnan(value):
        return "NaN"

    if np.isposinf(value):
        return "+Inf"

    if np.isneginf(value):
        return "-Inf"

    return f"{value:.{precision}g}"


def print_separator():
    print("-" * 104)


# ============================================================
# MESURES GEOMETRIQUES
# ============================================================

def compute_bures_distance(rho, rho_inf):
    return bures_distance(rho, rho_inf)


def compute_bures_speed_squared(model, rho, time):
    """
    Calcule g_B(rho_dot, rho_dot).

    rho_dot = L(rho).

    La métrique n'est pas évaluée à t=0, car l'état initial
    pur est sur la frontière de l'espace des états.
    """

    if time == 0.0:
        return None

    rho_dot = model.apply(rho)

    value = bures_metric_component(
        rho,
        rho_dot,
        rho_dot,
    )

    if not np.isfinite(value):
        raise ArithmeticError(
            "Vitesse métrique de Bures non finie "
            f"à t={time}."
        )

    return float(value)


def compute_wasserstein(rho, rho_inf):
    """
    Retourne le résultat complet avec les deux bornes.

    La valeur centrale n'est pas utilisée seule comme
    certificat de convergence numérique.
    """

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        result = quantum_w1(
            rho,
            rho_inf,
            dims=(2, 2),
            solver=WASSERSTEIN_SOLVER,
        )

    warning_messages = tuple(
        str(item.message) for item in caught
    )

    return result, warning_messages


# ============================================================
# ANALYSE D'UNE TRAJECTOIRE
# ============================================================

def analyse_trajectory(model, name, rho_inf):
    print()
    print("=" * 104)
    print(f"TRAJECTOIRE THERMIQUE : {name}")
    print("=" * 104)

    rho0 = initial_state(name)

    states = evolve(
        model,
        rho0,
        TIMES,
    )

    records = []

    for time, rho in zip(TIMES, states):

        # Distance de Bures à l'équilibre
        d_bures = compute_bures_distance(
            rho,
            rho_inf,
        )

        # Vitesse géométrique locale
        speed_squared = compute_bures_speed_squared(
            model,
            rho,
            time,
        )

        # Dissipation thermodynamique
        sigma = entropy_production(
            model,
            rho,
        )

        # Transport quantique
        wasserstein, warning_messages = compute_wasserstein(
            rho,
            rho_inf,
        )

        record = {
            "trajectory": name,
            "time": float(time),
            "bures_distance": float(d_bures),
            "wasserstein_lower": float(wasserstein.lower),
            "wasserstein_upper": float(wasserstein.upper),
            "wasserstein_value": float(wasserstein.value),
            "wasserstein_gap": float(wasserstein.gap),
            "bures_speed_squared": speed_squared,
            "entropy_production": float(sigma),
            "minimum_eigenvalue": float(
                np.linalg.eigvalsh(rho)[0]
            ),
            "solver_statuses": wasserstein.statuses,
            "warnings": warning_messages,
        }

        records.append(record)

        print()
        print(f"TEMPS : {time:.5f}")
        print_separator()

        print(
            "Distance de Bures       :",
            format_number(d_bures),
        )

        print(
            "Wasserstein inférieure  :",
            format_number(wasserstein.lower),
        )

        print(
            "Wasserstein supérieure :",
            format_number(wasserstein.upper),
        )

        print(
            "Wasserstein centrale   :",
            format_number(wasserstein.value),
        )

        print(
            "Gap primal-dual        :",
            format_number(wasserstein.gap),
        )

        print(
            "Vitesse Bures au carré :",
            format_number(speed_squared),
        )

        print(
            "Production Spohn       :",
            format_number(sigma),
        )

        print(
            "Valeur propre minimale :",
            format_number(record["minimum_eigenvalue"]),
        )

        print(
            "Statuts du solveur     :",
            wasserstein.statuses,
        )

        if warning_messages:
            print("AVERTISSEMENTS SOLVEUR :")
            for message in warning_messages:
                print("  -", message)

        else:
            print("Avertissements solveur : aucun")

    return records


# ============================================================
# CONTROLES GLOBAUX
# ============================================================

def global_audit(model, rho_inf, all_records):

    print()
    print("=" * 104)
    print("AUDIT GLOBAL")
    print("=" * 104)

    equilibrium_residual = float(
        np.linalg.norm(
            model.apply(rho_inf),
            ord="fro",
        )
    )

    print(
        "Résidu stationnaire ||L(rho_inf)|| :",
        format_number(equilibrium_residual),
    )

    if equilibrium_residual > 1e-10:
        print("ATTENTION : équilibre numérique à examiner.")
    else:
        print("Équilibre stationnaire confirmé.")

    for name, records in all_records.items():

        distances = np.array([
            item["bures_distance"]
            for item in records
        ])

        gaps = np.array([
            item["wasserstein_gap"]
            for item in records
        ])

        sigmas = np.array([
            item["entropy_production"]
            for item in records
        ])

        print()
        print("Trajectoire :", name)

        monotone_bures = bool(
            np.all(np.diff(distances) <= NUMERICAL_ATOL)
        )

        valid_gaps = bool(
            np.all(gaps >= -NUMERICAL_ATOL)
        )

        valid_sigma = bool(
            np.all(
                np.isnan(sigmas)
                | np.isposinf(sigmas)
                | (sigmas >= -NUMERICAL_ATOL)
            )
        )

        print(
            "Bures non croissante :",
            monotone_bures,
        )

        print(
            "Bornes Wasserstein cohérentes :",
            valid_gaps,
        )

        print(
            "Production Spohn non négative :",
            valid_sigma,
        )

        if not monotone_bures:
            print(
                "ATTENTION : vérifier la tolérance et "
                "les distances de Bures."
            )

        if not valid_gaps:
            print(
                "ATTENTION : borne Wasserstein négative."
            )

        if not valid_sigma:
            print(
                "ATTENTION : production d'entropie négative."
            )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 104)
    print("THERMAL GEOMETRY COMPARISON")
    print("BURES | QUANTUM WASSERSTEIN | SPOHN")
    print("=" * 104)

    print("Solveur Wasserstein :", WASSERSTEIN_SOLVER)
    print("Temps :", TIMES)

    model = ThermalModel()

    rho_inf = model.stationary()

    # Validation de l'état stationnaire
    eigenvalues = np.linalg.eigvalsh(rho_inf)

    if not np.isclose(
        np.trace(rho_inf),
        1.0,
        atol=1e-10,
    ):
        raise ArithmeticError(
            "Trace incorrecte de l'état stationnaire."
        )

    if eigenvalues[0] <= 0.0:
        raise ArithmeticError(
            "L'état stationnaire doit être de rang plein."
        )

    all_records = {}

    for name in TRAJECTORIES:

        records = analyse_trajectory(
            model,
            name,
            rho_inf,
        )

        all_records[name] = records

    global_audit(
        model,
        rho_inf,
        all_records,
    )

    print()
    print("=" * 104)
    print("FIN THERMAL GEOMETRY COMPARISON")
    print("=" * 104)


if __name__ == "__main__":
    main()
