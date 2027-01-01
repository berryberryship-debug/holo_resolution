
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS — BIOFIELD MODEL

AUDIT SPECTRAL WASSERSTEIN
Décomposition modale + contrôle exponentiel + comparaison CLARABEL/SCS.

Fichier : biofield-model/audit_wasserstein_spectral.py

Les modules existants restent inchangés.
"""

from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np

from thermal_lindblad import ThermalModel, initial_state, evolve
from wasserstein_geometry import quantum_w1


# ============================================================
# CONFIGURATION
# ============================================================

GAMMA = 1.0
OMEGA = (1.0, 1.0)

BETA_OMEGA_VALUES = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
TRAJECTORIES = ("a", "b")

SCALED_TIMES = (6.0, 8.0, 10.0)

DIMS = (2, 2)
TOL = 1e-8


# ============================================================
# MODELE ET SPECTRE
# ============================================================

def thermal_gamma_total(x):
    return GAMMA / np.tanh(x / 2.0)


def build_model(x):
    return ThermalModel(
        gamma=(GAMMA, GAMMA),
        omega=OMEGA,
        beta=x / OMEGA[0],
    )


def spectral_data(model):
    """
    Spectre théorique du générateur à deux qubits identiques.

    Valeurs propres distinctes :
        0, -kappa, -2 kappa, -3 kappa, -4 kappa

    Multiplicités :
        1, 4, 6, 4, 1
    """

    gamma_total = thermal_gamma_total(model.beta * OMEGA[0])
    kappa = gamma_total / 2.0

    rates = np.array(
        [0.0, -kappa, -2*kappa, -3*kappa, -4*kappa]
    )

    multiplicities = (1, 4, 6, 4, 1)

    return rates, multiplicities, gamma_total, kappa


def spectral_projectors(generator, eigenvalues):
    """
    Projecteurs spectraux polynomiaux.

    P_j = produit_{k != j} (G-lambda_k I)/(lambda_j-lambda_k)

    Cette construction évite de supposer les vecteurs propres
    orthogonaux. Elle suppose le générateur diagonalisable.
    """

    n = generator.shape[0]
    identity = np.eye(n, dtype=complex)

    projectors = []

    for lam in eigenvalues:
        projector = identity.copy()

        for other in eigenvalues:
            if abs(lam - other) > 1e-12:
                projector = (
                    projector @ (generator - other * identity)
                    / (lam - other)
                )

        projectors.append(projector)

    return projectors


def audit_spectrum(model, trajectory):
    print()
    print("=" * 88)
    print(f"DECOMPOSITION SPECTRALE — TRAJECTOIRE {trajectory}")
    print("=" * 88)

    generator = model.matrix()

    eigenvalues, multiplicities, gamma_total, kappa = spectral_data(model)

    numerical_eigenvalues = np.linalg.eigvals(generator)

    print("Gamma :", f"{gamma_total:.12f}")
    print("Kappa :", f"{kappa:.12f}")
    print("Valeurs propres théoriques :", eigenvalues)
    print("Multiplicités théoriques :", multiplicities)

    numerical_groups = []

    for lam in eigenvalues:
        count = int(
            np.sum(np.abs(numerical_eigenvalues - lam) < 1e-7)
        )
        numerical_groups.append(count)

    print("Multiplicités numériques :", tuple(numerical_groups))

    if tuple(numerical_groups) != multiplicities:
        print("AVERTISSEMENT : multiplicites numeriques differentes.")

    projectors = spectral_projectors(generator, eigenvalues)

    rho0 = initial_state(trajectory)
    rho_inf = model.stationary()

    delta0 = (rho0 - rho_inf).ravel()

    components = [
        projector @ delta0
        for projector in projectors
    ]

    reconstructed = sum(components)

    reconstruction_error = float(
        np.linalg.norm(reconstructed - delta0)
    )

    print("Erreur de reconstruction spectrale :", reconstruction_error)

    print()
    print(
        f"{'Mode':>8} | {'Valeur propre':>16} | "
        f"{'Norme composante':>20} | {'Contribution %':>16}"
    )
    print("-" * 72)

    total_norm = np.linalg.norm(delta0)

    for i, (lam, component) in enumerate(
        zip(eigenvalues, components)
    ):

        norm = float(np.linalg.norm(component))

        percentage = (
            100.0 * norm / total_norm
            if total_norm > 0 else 0.0
        )

        print(
            f"{i:8d} | {lam:16.9e} | "
            f"{norm:20.10e} | {percentage:16.8f}"
        )

    print()
    print("Contrôles des projecteurs :")

    sum_projectors = sum(projectors)

    print(
        "Somme des projecteurs = I :",
        np.linalg.norm(sum_projectors - np.eye(16)) < 1e-7,
    )

    for i, projector in enumerate(projectors):
        idempotence = np.linalg.norm(
            projector @ projector - projector
        )

        print(
            f"P{i} idempotence : {idempotence:.3e}"
        )

    return {
        "generator": generator,
        "eigenvalues": eigenvalues,
        "projectors": projectors,
        "components": components,
        "rho0": rho0,
        "rho_inf": rho_inf,
        "gamma_total": gamma_total,
        "kappa": kappa,
        "reconstruction_error": reconstruction_error,
    }


# ============================================================
# IDENTITE MATRICIELLE EXPONENTIELLE
# ============================================================

def audit_matrix_identity(model, trajectory, spectral):
    """
    Teste :
       delta(t) = exp(-Gamma*t) delta(0)

    pour b, et :
       delta(t) = exp(-kappa*t) delta(0)

    pour a.

    Compare aussi avec l'évolution complète.
    """

    print()
    print("=" * 88)
    print(f"IDENTITE MATRICIELLE — TRAJECTOIRE {trajectory}")
    print("=" * 88)

    rho0 = spectral["rho0"]
    rho_inf = spectral["rho_inf"]

    rate = (
        spectral["kappa"]
        if trajectory == "a"
        else spectral["gamma_total"]
    )

    times = (0.1, 0.5, 1.0, 2.0)

    actual_states = evolve(model, rho0, times)

    delta0 = rho0 - rho_inf

    print(
        f"{'temps':>10} | {'erreur identité':>20} | "
        f"{'erreur évolution':>20}"
    )
    print("-" * 60)

    for t, actual in zip(times, actual_states):

        predicted = rho_inf + np.exp(-rate * t) * delta0

        identity_error = float(
            np.linalg.norm(actual - predicted)
        )

        evolved_delta = actual - rho_inf

        evolution_error = float(
            np.linalg.norm(evolved_delta)
        )

        print(
            f"{t:10.4f} | {identity_error:20.10e} | "
            f"{evolution_error:20.10e}"
        )

    print(
        "\nIdentité matricielle exacte à la tolérance :",
        all(
            np.linalg.norm(
                evolve(model, rho0, [t])[0]
                - (
                    rho_inf
                    + np.exp(-rate * t) * delta0
                )
            ) < 1e-7
            for t in times
        ),
    )


# ============================================================
# WASSERSTEIN AUX TEMPS REDUITS
# ============================================================

def solve_w1(rho, rho_inf, solver):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        result = quantum_w1(
            rho,
            rho_inf,
            dims=DIMS,
            solver=solver,
        )

    return result, tuple(str(w.message) for w in caught)


def audit_wasserstein_tail(x, trajectory):
    print()
    print("=" * 88)
    print(
        f"WASSERSTEIN TARDIF — beta*omega={x:.4f} "
        f"| trajectoire={trajectory}"
    )
    print("=" * 88)

    model = build_model(x)

    gamma_total = thermal_gamma_total(x)

    rate = gamma_total / 2.0 if trajectory == "a" else gamma_total

    rho0 = initial_state(trajectory)
    rho_inf = model.stationary()

    times = tuple(s / rate for s in SCALED_TIMES)
    states = evolve(model, rho0, times)

    records = []

    print(
        f"{'s':>6} | {'W1 lower':>14} | {'W1 upper':>14} | "
        f"{'gap':>12} | {'ratio W1/W1(0)':>18} | {'exp(-s)':>14}"
    )
    print("-" * 94)

    for s, rho in zip(SCALED_TIMES, states):

        result, caught = solve_w1(
            rho,
            rho_inf,
            cp.CLARABEL,
        )

        records.append(result)

        print(
            f"{s:6.2f} | "
            f"{result.lower:14.7e} | "
            f"{result.upper:14.7e} | "
            f"{result.gap:12.3e} | "
            f"{'--':>18} | "
            f"{np.exp(-s):14.7e}"
        )

        for message in caught:
            print("AVERTISSEMENT :", message)

    initial_value = records[0].value

    print()
    print("Rapports normalisés :")

    for s, result in zip(SCALED_TIMES, records):
        ratio = result.value / initial_value
        target = np.exp(-s)

        print(
            f"s={s:4.1f} | "
            f"W1(s)/W1(0)={ratio:.12e} | "
            f"exp(-s)={target:.12e} | "
            f"écart={ratio-target:+.4e}"
        )

    return records


# ============================================================
# COMPARAISON CLARABEL / SCS AU POINT INCERTAIN
# ============================================================

def audit_solver_crosscheck():
    """
    Point précédemment signalé :
      beta*omega = 0.25
      trajectoire a
      temps réduit s = 1
    """

    print()
    print("=" * 88)
    print("CONTROLE INDEPENDANT CLARABEL / SCS")
    print("=" * 88)

    x = 0.25
    trajectory = "a"
    s = 1.0

    model = build_model(x)

    gamma_total = thermal_gamma_total(x)
    rate = gamma_total / 2.0
    t = s / rate

    rho0 = initial_state(trajectory)
    rho_inf = model.stationary()
    rho = evolve(model, rho0, [t])[0]

    results = {}

    for solver in (cp.CLARABEL, cp.SCS):

        result, caught = solve_w1(
            rho,
            rho_inf,
            solver,
        )

        results[solver] = result

        print()
        print("Solveur :", solver)
        print("Statuts :", result.statuses)
        print("Borne inférieure :", f"{result.lower:.12e}")
        print("Borne supérieure :", f"{result.upper:.12e}")
        print("Valeur centrale :", f"{result.value:.12e}")
        print("Gap :", f"{result.gap:.12e}")

        for message in caught:
            print("AVERTISSEMENT :", message)

    a = results[cp.CLARABEL]
    b = results[cp.SCS]

    overlap = (
        max(a.lower, b.lower)
        <= min(a.upper, b.upper) + 1e-6
    )

    central_difference = abs(a.value - b.value)

    print()
    print("Intervalles compatibles :", overlap)
    print(
        "Différence des valeurs centrales :",
        f"{central_difference:.12e}",
    )

    print(
        "Concordance à 1e-5 :",
        central_difference < 1e-5,
    )


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 88)
    print("AUDIT SPECTRAL WASSERSTEIN — BIOFIELD MODEL")
    print("=" * 88)

    installed = set(cp.installed_solvers())

    for solver in (cp.CLARABEL, cp.SCS):
        if solver not in installed:
            raise RuntimeError(
                f"Le solveur {solver} est indisponible."
            )

    print("Solveurs :", sorted(installed))
    print("Valeurs beta*omega :", BETA_OMEGA_VALUES)

    # 1. Décomposition spectrale et identité matricielle.
    for x in BETA_OMEGA_VALUES:

        model = build_model(x)

        for trajectory in TRAJECTORIES:

            spectral = audit_spectrum(
                model,
                trajectory,
            )

            audit_matrix_identity(
                model,
                trajectory,
                spectral,
            )

    # 2. Wasserstein tardif.
    for x in BETA_OMEGA_VALUES:
        for trajectory in TRAJECTORIES:
            audit_wasserstein_tail(
                x,
                trajectory,
            )

    # 3. Comparaison indépendante des solveurs.
    audit_solver_crosscheck()

    print()
    print("=" * 88)
    print("FIN AUDIT SPECTRAL WASSERSTEIN")
    print("=" * 88)


if __name__ == "__main__":
    main()
