
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
BIOFIELD MODEL

AUDIT BETA OMEGA — BURES / BKM / SPOHN

Balayage du paramètre thermique beta*omega.

Objectifs :
    1. Vérifier la loi tau_a = 4 beta omega / gamma.
    2. Mesurer tau_b et sa composition métrique.
    3. Vérifier la loi de mélange des contributions Bures/BKM.
    4. Comparer les prédictions spectrales aux trajectoires réelles.
    5. Vérifier la positivité et la stabilité numérique.

Fichiers utilisés :
    thermal_lindblad.py
    bures_geometry.py
    bures_bkm_engine.py

Aucun fichier source existant n'est modifié.
"""

from __future__ import annotations

import numpy as np

from thermal_lindblad import (
    ThermalModel,
    initial_state,
    evolve,
    entropy_production,
)

from bures_geometry import bures_metric_component

from bures_bkm_engine import BuresBKMSpectralEngine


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

SCALED_TIMES = (
    0.5,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
)

TOL = 1e-7


# ============================================================
# OUTILS MATHEMATIQUES
# ============================================================

def coth(x: float) -> float:

    return 1.0 / np.tanh(x)


def metric_ratio_from_gap(gap: float) -> float:
    """
    Rapport du noyau Kubo-Mori au noyau Bures :

        R(s) = 2 s coth(s/2)

    Limite :
        R(0) = 4.
    """

    if abs(gap) < 1e-10:
        return 4.0

    return float(
        2.0 * gap / np.tanh(gap / 2.0)
    )


def finite_number(value) -> bool:

    return bool(np.isfinite(float(np.real(value))))


# ============================================================
# ANALYSE DES CONTRIBUTIONS METRIQUES
# ============================================================

def analyze_metric_buckets(mode, x, name):

    metrics = mode["metrics"]

    print("\n--- CONTRIBUTIONS METRIQUES ---")

    weighted_ratio = 0.0
    fraction_sum = 0.0

    for bucket in metrics["log_gap_buckets"]:

        gap = bucket["log_gap"]
        fraction = bucket["bures_fraction"]
        measured_ratio = bucket["ratio"]

        theoretical_ratio = metric_ratio_from_gap(gap)

        weighted_ratio += fraction * theoretical_ratio
        fraction_sum += fraction

        print(
            f"gap={gap:.10g} | "
            f"fraction Bures={fraction:.10f} | "
            f"R mesuré={measured_ratio:.12g} | "
            f"R théorique={theoretical_ratio:.12g}"
        )

        if abs(measured_ratio-theoretical_ratio) > TOL:
            raise ArithmeticError(
                f"Incohérence du noyau métrique pour {name}."
            )

    print("Somme des fractions Bures :", fraction_sum)
    print("Rapport métrique global :", metrics["ratio"])
    print("Rapport reconstruit :", weighted_ratio)

    if abs(weighted_ratio-metrics["ratio"]) > TOL:
        raise ArithmeticError(
            "La moyenne pondérée des contributions est incohérente."
        )

    return weighted_ratio


# ============================================================
# VALIDATION DIRECTE SUR LA DYNAMIQUE
# ============================================================

def validate_dynamics(model, rho0, mode, predicted_tau):

    rate = mode["rate"]

    print("\n--- CONFRONTATION AVEC SPOHN ---")

    print("Temps réduit | Temps observé | Écart spectral")

    for scaled_time in SCALED_TIMES:

        time = scaled_time / rate

        rho = evolve(
            model,
            rho0,
            [time],
        )[0]

        drho = model.apply(rho)

        v2 = bures_metric_component(
            rho,
            drho,
            drho,
        )

        sigma = entropy_production(
            model,
            rho,
        )

        if (
            not finite_number(v2)
            or not finite_number(sigma)
            or np.real(v2) <= 1e-24
        ):

            print(
                f"{scaled_time:.2f} | "
                "rapport non exploitable numériquement"
            )

            continue

        observed_tau = float(
            np.real(sigma) / np.real(v2)
        )

        error = observed_tau - predicted_tau

        print(
            f"{scaled_time:.2f} | "
            f"{observed_tau:.12g} | "
            f"{error:+.5e}"
        )


# ============================================================
# MODELE A UN PARAMETRE THERMIQUE
# ============================================================

def run_temperature(x):

    print("\n" + "=" * 82)
    print(f"BETA OMEGA = {x:.4f}")
    print("=" * 82)

    # Deux qubits identiques.
    model = ThermalModel(
        gamma=(GAMMA, GAMMA),
        omega=OMEGA,
        beta=x,
    )

    rho_inf = np.asarray(
        model.stationary(),
        dtype=complex,
    )

    # --------------------------------------------------------
    # Vérification analytique de l'équilibre
    # --------------------------------------------------------

    excited = 1.0 / (np.exp(x) + 1.0)
    ground = 1.0 - excited

    local_equilibrium = np.diag([
        ground,
        excited,
    ])

    expected_equilibrium = np.kron(
        local_equilibrium,
        local_equilibrium,
    )

    equilibrium_error = np.linalg.norm(
        rho_inf - expected_equilibrium,
        ord="fro",
    )

    if equilibrium_error > TOL:
        raise ArithmeticError(
            "Equilibre thermique incompatible avec beta*omega."
        )

    down, up = model.rates(0)

    Gamma = down + up
    kappa = Gamma / 2.0

    Gamma_expected = (
        GAMMA * coth(x / 2.0)
    )

    if abs(Gamma-Gamma_expected) > TOL:
        raise ArithmeticError(
            "Le taux thermique total est incohérent."
        )

    print("\n--- EQUILIBRE THERMIQUE ---")
    print("Population fondamentale :", ground)
    print("Population excitée :", excited)
    print("Gamma :", Gamma)
    print("Kappa :", kappa)
    print("Résidu équilibre :", equilibrium_error)

    # --------------------------------------------------------
    # Initialisation du moteur
    # --------------------------------------------------------

    engine = BuresBKMSpectralEngine(
        apply=model.apply,
        rho_inf=rho_inf,
    )

    results = {}

    for name in ("a", "b"):

        rho0 = initial_state(name)

        report = engine.analyze_initial_state(rho0)

        mode = report["dominant_mode"]

        if mode is None:
            raise ArithmeticError(
                f"Aucun mode dominant certifié pour {name}."
            )

        results[name] = {
            "report": report,
            "mode": mode,
        }

        print("\n--- TRAJECTOIRE", name, "---")

        print("Statut :", report["dominant_status"])
        print("Taux spectral :", mode["rate"])
        print("Rapport BKM/Bures :", mode["ratio"])
        print("Tau spectral :", mode["tau"])

        # ----------------------------------------------------
        # Décomposition métrique
        # ----------------------------------------------------

        reconstructed_ratio = analyze_metric_buckets(
            mode,
            x,
            name,
        )

        # ----------------------------------------------------
        # Prédictions théoriques
        # ----------------------------------------------------

        if name == "a":

            rate_expected = kappa

            ratio_expected = (
                2.0 * x * coth(x / 2.0)
            )

            tau_expected = (
                4.0 * x / GAMMA
            )

        else:

            rate_expected = Gamma

            ratio_expected = reconstructed_ratio

            tau_expected = (
                ratio_expected / Gamma
            )

        rate_error = abs(
            mode["rate"]-rate_expected
        )

        ratio_error = abs(
            mode["ratio"]-ratio_expected
        )

        tau_error = abs(
            mode["tau"]-tau_expected
        )

        print("\n--- CONTROLE ANALYTIQUE ---")

        print("Taux prédit :", rate_expected)
        print("Erreur taux :", rate_error)

        print("Rapport prédit :", ratio_expected)
        print("Erreur rapport :", ratio_error)

        print("Tau prédit :", tau_expected)
        print("Erreur tau :", tau_error)

        if max(rate_error, ratio_error, tau_error) > TOL:
            raise ArithmeticError(
                f"Echec analytique pour {name}, beta*omega={x}."
            )

        # ----------------------------------------------------
        # Validation temporelle
        # ----------------------------------------------------

        validate_dynamics(
            model,
            rho0,
            mode,
            mode["tau"],
        )

    # --------------------------------------------------------
    # Comparaison entre les trajectoires
    # --------------------------------------------------------

    tau_a = results["a"]["mode"]["tau"]
    tau_b = results["b"]["mode"]["tau"]

    print("\n--- COMPARAISON DES TRAJECTOIRES ---")
    print("Tau a :", tau_a)
    print("Tau b :", tau_b)
    print("Différence :", tau_a-tau_b)

    return {
        "beta_omega": x,
        "Gamma": Gamma,
        "kappa": kappa,
        "tau_a": tau_a,
        "tau_b": tau_b,
        "R_a": results["a"]["mode"]["ratio"],
        "R_b": results["b"]["mode"]["ratio"],
    }


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 82)
    print("AUDIT PARAMETRIQUE BETA OMEGA")
    print("BURES - BKM - SPOHN")
    print("=" * 82)

    print("Gamma local :", GAMMA)
    print("Omega :", OMEGA)
    print("Valeurs beta*omega :", BETA_OMEGA_VALUES)

    all_results = []

    for x in BETA_OMEGA_VALUES:

        result = run_temperature(x)

        all_results.append(result)

    # --------------------------------------------------------
    # TABLEAU FINAL
    # --------------------------------------------------------

    print("\n" + "=" * 82)
    print("SYNTHESE DU BALAYAGE THERMIQUE")
    print("=" * 82)

    print(
        "beta*omega | Gamma | R_a | tau_a | R_b | tau_b"
    )

    for r in all_results:

        print(
            f"{r['beta_omega']:10.4f} | "
            f"{r['Gamma']:.10f} | "
            f"{r['R_a']:.10f} | "
            f"{r['tau_a']:.10f} | "
            f"{r['R_b']:.10f} | "
            f"{r['tau_b']:.10f}"
        )

    # --------------------------------------------------------
    # CONTROLE DE LA LOI DE a
    # --------------------------------------------------------

    print("\n--- LOI LINEAIRE DE TAU_A ---")

    for r in all_results:

        predicted = (
            4.0 * r["beta_omega"] / GAMMA
        )

        error = abs(r["tau_a"]-predicted)

        print(
            f"x={r['beta_omega']:.4f} | "
            f"mesuré={r['tau_a']:.12g} | "
            f"prédit={predicted:.12g} | "
            f"erreur={error:.3e}"
        )

        if error > TOL:
            raise ArithmeticError(
                "La loi tau_a = 4 beta omega / gamma échoue."
            )

    print("\n" + "=" * 82)
    print("TOUS LES CONTROLES PARAMETRIQUES PASSENT")
    print("=" * 82)


if __name__ == "__main__":
    main()
