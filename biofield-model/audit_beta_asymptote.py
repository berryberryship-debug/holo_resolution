
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS — BIOFIELD MODEL

AUDIT ASYMPTOTIQUE BETA-OMEGA
Trajectoire b — Bures / BKM / Spohn

Compare le rapport dynamique :

    tau_observe = sigma_Spohn / g_B(rho_dot, rho_dot)

aux références spectrales issues de audit_beta_omega.py.

Le temps réduit est :

    s = lambda_b * t

Les références spectrales sont reprises du balayage précédent.
Elles ne sont pas recalculées dans cet audit.
"""

from __future__ import annotations

import math
import numpy as np

import thermal_lindblad as tl
import bures_geometry as bg


# ============================================================
# PARAMETRES
# ============================================================

# ThermalModel attend deux taux locaux, un par qubit.
GAMMA = (1.0, 1.0)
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

# Références spectrales du précédent audit_beta_omega.py.
TAU_B_SPECTRAL = {
    0.25: 0.5041302830462108,
    0.50: 1.0234573258224797,
    1.00: 2.047688424574743,
    1.50: 2.8717673138605364,
    2.00: 3.4107725718297024,
    3.00: 3.8858331007414977,
}

# Seuil diagnostique, et non preuve de convergence.
RELATIVE_ERROR_TARGET = 1.0e-6

METRIC_EPSILON = 1.0e-28
NUMERICAL_TOLERANCE = 1.0e-10


# ============================================================
# VALIDATION DES PARAMETRES
# ============================================================

def validate_parameters():
    if len(GAMMA) != 2 or len(OMEGA) != 2:
        raise ValueError(
            "GAMMA et OMEGA doivent contenir deux valeurs."
        )

    values = (*GAMMA, *OMEGA)

    if not all(
        np.isfinite(v) and v > 0.0
        for v in values
    ):
        raise ValueError(
            "Les taux gamma et fréquences omega doivent "
            "être finis et strictement positifs."
        )

    if not np.isclose(GAMMA[0], GAMMA[1]):
        raise ValueError(
            "Cet audit suppose deux taux gamma identiques."
        )

    if not np.isclose(OMEGA[0], OMEGA[1]):
        raise ValueError(
            "Cet audit suppose deux fréquences omega identiques."
        )


def real_scalar(value, name):
    z = complex(np.asarray(value).item())

    if abs(z.imag) > NUMERICAL_TOLERANCE:
        raise ValueError(
            f"{name} possède une partie imaginaire : {z}"
        )

    result = float(z.real)

    if not math.isfinite(result):
        raise ArithmeticError(
            f"{name} n'est pas fini : {result}"
        )

    return result


# ============================================================
# CONSTRUCTION DU MODELE
# ============================================================

def build_model(x):
    """
    x = beta * omega.

    Les deux fréquences étant identiques, beta = x / omega.
    """

    beta = x / OMEGA[0]

    model = tl.ThermalModel(
        gamma=GAMMA,
        omega=OMEGA,
        beta=beta,
    )

    return model


def spectral_rate_b(x):
    """
    Taux spectral de référence pour la trajectoire b :

        lambda_b = gamma * coth(x/2)
    """

    gamma_reference = GAMMA[0]

    return gamma_reference / math.tanh(x / 2.0)


# ============================================================
# MESURE DYNAMIQUE
# ============================================================

def observe_tau(model, rho0, physical_time):
    """
    Calcule :

        tau_observe = sigma_Spohn / g_B(rho_dot, rho_dot)

    L'état est calculé directement au temps physique demandé.
    """

    evolved = tl.evolve(
        model,
        rho0,
        [physical_time],
    )

    if evolved.shape != (1, 4, 4):
        raise ValueError(
            f"Forme inattendue du résultat evolve : {evolved.shape}"
        )

    rho = evolved[0]

    rho_dot = model.apply(rho)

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
        "Métrique de Bures",
    )

    if sigma < -NUMERICAL_TOLERANCE:
        raise ArithmeticError(
            f"Production de Spohn négative : {sigma:.12e}"
        )

    if metric <= METRIC_EPSILON:
        raise ArithmeticError(
            f"Métrique de Bures trop petite : {metric:.12e}"
        )

    tau_observed = sigma / metric

    if not math.isfinite(tau_observed):
        raise ArithmeticError(
            "Le rapport Spohn/Bures n'est pas fini."
        )

    return tau_observed, sigma, metric


# ============================================================
# AUDIT POUR UNE TEMPERATURE
# ============================================================

def audit_temperature(x):
    print()
    print("=" * 78)
    print(f"BETA OMEGA = {x:.4f}")
    print("=" * 78)

    model = build_model(x)

    lambda_b = spectral_rate_b(x)
    tau_spectral = TAU_B_SPECTRAL[x]

    # Définition exacte du mode initial b dans thermal_lindblad.py.
    rho0 = tl.initial_state("b")

    print(f"Gamma local       : {lambda_b:.12f}")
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

        record = {
            "s": s,
            "time": physical_time,
            "tau_observed": tau_observed,
            "error": error,
            "absolute_error": absolute_error,
            "relative_error": relative_error,
            "sigma": sigma,
            "metric": metric,
        }

        results.append(record)

        print(
            f"{s:10.2f} | "
            f"{physical_time:15.8f} | "
            f"{tau_observed:16.10f} | "
            f"{absolute_error:14.6e} | "
            f"{relative_error:14.6e}"
        )

    # --------------------------------------------------------
    # ANALYSE DE CONVERGENCE
    # --------------------------------------------------------

    errors = [
        item["absolute_error"]
        for item in results
    ]

    relative_errors = [
        item["relative_error"]
        for item in results
    ]

    monotonic = all(
        errors[i + 1] <= errors[i]
        for i in range(len(errors) - 1)
    )

    initial_error = errors[0]
    final_error = errors[-1]
    final_relative_error = relative_errors[-1]

    print()
    print("--- CONTROLE DE CONVERGENCE ---")
    print(f"Écart absolu à s=5  : {initial_error:.10e}")
    print(f"Écart absolu à s=10 : {final_error:.10e}")
    print(f"Écart relatif à s=10: {final_relative_error:.10e}")

    print(
        "Décroissance monotone des écarts : "
        f"{'OUI' if monotonic else 'NON'}"
    )

    print(
        "Seuil relatif 1e-6 atteint : "
        f"{'OUI' if final_relative_error <= RELATIVE_ERROR_TARGET else 'NON'}"
    )

    return results


# ============================================================
# EXECUTION GENERALE
# ============================================================

def main():
    validate_parameters()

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
    print("SYNTHESE ASYMPTOTIQUE")
    print("=" * 78)

    print(
        f"{'beta*omega':>12} | "
        f"{'tau spectral':>14} | "
        f"{'tau à s=10':>14} | "
        f"{'écart relatif':>14} | "
        f"{'monotone':>10}"
    )

    print("-" * 82)

    for x in BETA_OMEGA_VALUES:
        results = all_results[x]

        tau_spectral = TAU_B_SPECTRAL[x]
        tau_final = results[-1]["tau_observed"]
        relative_error = results[-1]["relative_error"]

        errors = [
            item["absolute_error"]
            for item in results
        ]

        monotonic = all(
            errors[i + 1] <= errors[i]
            for i in range(len(errors) - 1)
        )

        print(
            f"{x:12.4f} | "
            f"{tau_spectral:14.8f} | "
            f"{tau_final:14.8f} | "
            f"{relative_error:14.6e} | "
            f"{'OUI' if monotonic else 'NON':>10}"
        )

    print()
    print("=" * 78)
    print("LIMITES DE L'AUDIT")
    print("=" * 78)
    print(
        "1. Cet audit porte uniquement sur la trajectoire b."
    )
    print(
        "2. Les tau spectraux sont des références reprises "
        "du balayage précédent."
    )
    print(
        "3. Une diminution de l'écart ne démontre pas à elle "
        "seule une convergence asymptotique."
    )
    print(
        "4. La composition en écarts logarithmiques doit être "
        "vérifiée séparément dans le moteur BKM."
    )


if __name__ == "__main__":
    main()
