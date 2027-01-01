#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS — BIOFIELD MODEL

AUDIT ASYMPTOTIQUE BETA-OMEGA
Convergence dynamique de la trajectoire b.

Compare :
    tau_observe = Spohn(rho) / g_B(rho_dot, rho_dot)

avec les valeurs spectrales de référence obtenues dans
audit_beta_omega.py.

Les temps sont exprimés en temps réduit :
    s = lambda_b * t

Ce script est un audit numérique. Il ne constitue pas
une démonstration analytique de convergence.
"""

from __future__ import annotations

import math
import numpy as np

import thermal_lindblad as tl
import bures_geometry as bg


# ============================================================
# PARAMETRES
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

REDUCED_TIMES = (
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
)

# Valeurs spectrales de référence de audit_beta_omega.py.
# Elles ne sont pas recalculées à partir de tau_observe.
TAU_B_SPECTRAL = {
    0.25: 0.5041302830462108,
    0.50: 1.0234573258224797,
    1.00: 2.047688424574743,
    1.50: 2.8717673138605364,
    2.00: 3.4107725718297024,
    3.00: 3.8858331007414977,
}

EVOLUTION_POINTS = 401
METRIC_EPSILON = 1.0e-28


# ============================================================
# OUTILS NUMERIQUES
# ============================================================

def real_scalar(value, name):
    """Convertit une valeur scalaire en réel et contrôle sa partie imaginaire."""

    z = complex(np.asarray(value).item())

    if abs(z.imag) > 1.0e-9:
        raise ValueError(
            f"{name} possède une partie imaginaire non négligeable : {z}"
        )

    result = float(z.real)

    if not math.isfinite(result):
        raise ValueError(f"{name} n'est pas fini : {result}")

    return result


def extract_last_density(result):
    """
    Extrait la dernière matrice de densité d'un résultat d'évolution.

    Accepte une matrice 4x4, un tableau (n,4,4), ou une structure
    contenant les états dans une liste, un tuple ou un dictionnaire.
    """

    if isinstance(result, dict):
        for key in ("states", "rho", "trajectory", "densities"):
            if key in result:
                return extract_last_density(result[key])

    try:
        array = np.asarray(result)

        if array.dtype != object:
            if array.shape == (4, 4):
                return np.asarray(array, dtype=complex)

            if array.ndim >= 3 and array.shape[-2:] == (4, 4):
                return np.asarray(array[-1], dtype=complex)

    except (TypeError, ValueError):
        pass

    if isinstance(result, (tuple, list)):
        for item in reversed(result):
            try:
                return extract_last_density(item)
            except (TypeError, ValueError):
                continue

    raise ValueError(
        "Impossible d'extraire la matrice de densité finale "
        "du résultat de evolve()."
    )


def initial_state_b(model):
    """Construit l'état initial b à partir de l'API disponible."""

    if hasattr(model, "initial_state"):
        return np.asarray(
            model.initial_state("b"),
            dtype=complex,
        )

    if hasattr(tl, "initial_state"):
        try:
            return np.asarray(
                tl.initial_state(model, "b"),
                dtype=complex,
            )
        except TypeError:
            return np.asarray(
                tl.initial_state("b"),
                dtype=complex,
            )

    raise AttributeError(
        "Aucune fonction initial_state compatible n'a été trouvée."
    )


# ============================================================
# CALCUL D'UNE MESURE DYNAMIQUE
# ============================================================

def observe_tau(model, rho0, physical_time):
    """
    Calcule tau_observe = sigma / g_B(rho_dot, rho_dot).

    L'évolution va de t=0 au temps physique demandé.
    """

    times = np.linspace(
        0.0,
        physical_time,
        EVOLUTION_POINTS,
    )

    evolved = tl.evolve(
        model,
        rho0,
        times,
    )

    rho = extract_last_density(evolved)

    rho_dot = np.asarray(
        model.apply(rho),
        dtype=complex,
    )

    sigma = real_scalar(
        tl.entropy_production(model, rho),
        "Production de Spohn",
    )

    metric = real_scalar(
        bg.bures_metric_component(
            rho,
            rho_dot,
            rho_dot,
        ),
        "Composante métrique de Bures",
    )

    if metric <= METRIC_EPSILON:
        raise ArithmeticError(
            f"Métrique de Bures trop petite : {metric:.6e}"
        )

    if sigma < -1.0e-10:
        raise ArithmeticError(
            f"Production de Spohn négative : {sigma:.6e}"
        )

    tau_observed = sigma / metric

    if not math.isfinite(tau_observed):
        raise ArithmeticError(
            f"Rapport dynamique non fini : {tau_observed}"
        )

    return tau_observed, sigma, metric


# ============================================================
# AUDIT D'UNE TEMPERATURE
# ============================================================

def audit_temperature(x):
    print()
    print("=" * 78)
    print(f"BETA OMEGA = {x:.4f}")
    print("=" * 78)

    model = tl.ThermalModel(
        gamma=GAMMA,
        omega=OMEGA,
        beta=x,
    )

    # Gamma = gamma * coth(beta*omega/2).
    gamma_total = GAMMA / math.tanh(x / 2.0)

    # Pour la trajectoire b, le mode dominant identifié
    # dans le balayage spectral possède lambda_b = Gamma.
    lambda_b = gamma_total

    tau_spectral = TAU_B_SPECTRAL[x]

    rho0 = initial_state_b(model)

    print(f"Gamma local       : {gamma_total:.12f}")
    print(f"Taux spectral b   : {lambda_b:.12f}")
    print(f"Tau spectral b    : {tau_spectral:.12f}")
    print()
    print(
        f"{'s réduit':>10} | "
        f"{'temps physique':>15} | "
        f"{'tau observé':>16} | "
        f"{'écart absolu':>14} | "
        f"{'écart relatif':>14}"
    )
    print("-" * 83)

    results = []

    for s in REDUCED_TIMES:
        physical_time = s / lambda_b

        tau_observed, sigma, metric = observe_tau(
            model,
            rho0,
            physical_time,
        )

        error = tau_observed - tau_spectral
        absolute_error = abs(error)
        relative_error = absolute_error / abs(tau_spectral)

        results.append(
            {
                "s": s,
                "tau_observed": tau_observed,
                "error": error,
                "absolute_error": absolute_error,
                "relative_error": relative_error,
                "sigma": sigma,
                "metric": metric,
            }
        )

        print(
            f"{s:10.2f} | "
            f"{physical_time:15.8f} | "
            f"{tau_observed:16.10f} | "
            f"{absolute_error:14.6e} | "
            f"{relative_error:14.6e}"
        )

    error_initial = results[0]["absolute_error"]
    error_final = results[-1]["absolute_error"]

    print()
    print("--- CONTROLE DE CONVERGENCE ---")
    print(f"Écart à s=5  : {error_initial:.10e}")
    print(f"Écart à s=10 : {error_final:.10e}")

    if error_final < error_initial:
        print("Tendance : amélioration entre s=5 et s=10.")
    elif error_final > error_initial:
        print("Tendance : écart accru entre s=5 et s=10.")
    else:
        print("Tendance : écart inchangé.")

    print(
        "Réduction de l'écart : "
        f"{error_initial - error_final:.10e}"
    )

    return results


# ============================================================
# EXECUTION GENERALE
# ============================================================

def main():
    print("=" * 78)
    print("AUDIT ASYMPTOTIQUE BETA-OMEGA")
    print("TRAJECTOIRE b — BURES / BKM / SPOHN")
    print("=" * 78)

    print(f"Gamma : {GAMMA}")
    print(f"Omega : {OMEGA}")
    print(f"Temps réduits : {REDUCED_TIMES}")

    all_results = {}

    for x in BETA_OMEGA_VALUES:
        all_results[x] = audit_temperature(x)

    print()
    print("=" * 78)
    print("SYNTHESE DE LA CONVERGENCE")
    print("=" * 78)

    print(
        f"{'beta*omega':>12} | "
        f"{'tau spectral':>14} | "
        f"{'tau à s=10':>14} | "
        f"{'écart final':>14} | "
        f"{'réduction':>12}"
    )

    print("-" * 82)

    for x in BETA_OMEGA_VALUES:
        results = all_results[x]

        tau_spectral = TAU_B_SPECTRAL[x]
        tau_final = results[-1]["tau_observed"]

        error_initial = results[0]["absolute_error"]
        error_final = results[-1]["absolute_error"]

        if error_initial > 0.0:
            reduction = 1.0 - error_final / error_initial
        else:
            reduction = 0.0

        print(
            f"{x:12.4f} | "
            f"{tau_spectral:14.8f} | "
            f"{tau_final:14.8f} | "
            f"{error_final:14.6e} | "
            f"{reduction:11.3%}"
        )

    improved_cases = sum(
        all_results[x][0]["absolute_error"]
        > all_results[x][-1]["absolute_error"]
        for x in BETA_OMEGA_VALUES
    )

    print()
    print("=" * 78)
    print("BILAN")
    print("=" * 78)
    print(
        f"Cas présentant une réduction de l'écart : "
        f"{improved_cases}/{len(BETA_OMEGA_VALUES)}"
    )

    if improved_cases == len(BETA_OMEGA_VALUES):
        print(
            "Une tendance à la convergence est observée "
            "pour les six températures."
        )
    else:
        print(
            "La convergence n'est pas uniformément observée. "
            "Examiner les trajectoires individuellement."
        )

    print()
    print(
        "ATTENTION : une diminution de l'écart entre s=5 et s=10 "
        "est un indice numérique, pas une preuve de convergence "
        "asymptotique."
    )


if __name__ == "__main__":
    main()
