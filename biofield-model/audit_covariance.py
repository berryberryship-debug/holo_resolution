
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
BURES-BKM — UNITARY COVARIANCE AUDIT

Tests :
    1. Invariance spectrale.
    2. Invariance des projections modales.
    3. Invariance des métriques Bures et BKM.
    4. Invariance des contributions intra/inter-blocs.
    5. Invariance des écarts logarithmiques.
    6. Sensibilité au témoin négatif non transformé.

Source of truth :
    thermal_lindblad.py
    bures_bkm_engine.py
"""

from __future__ import annotations

import numpy as np

from thermal_lindblad import (
    ThermalModel,
    initial_state,
)

from bures_bkm_engine import BuresBKMSpectralEngine


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 7
N_TRIALS = 5

COVARIANCE_TOL = 1e-8
NEGATIVE_CONTROL_TOL = 1e-7

NAMES = ("a", "b")


# ============================================================
# COMPARAISON NUMERIQUE
# ============================================================

def relative_error(x, y):

    if x is None or y is None:
        return 0.0 if x is y else float("inf")

    x = np.asarray(x)
    y = np.asarray(y)

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return 0.0 if np.array_equal(x, y, equal_nan=True) else float("inf")

    return float(
        np.max(np.abs(x-y))
        / max(1.0, float(np.max(np.abs(x))))
    )


def significant_buckets(metrics):

    return [
        item
        for item in metrics["log_gap_buckets"]
        if item["bures"] > 1e-20 * metrics["bures_total"]
    ]


def compare_reports(reference, rotated):

    if reference["dominant_status"] != rotated["dominant_status"]:
        return float("inf")

    if reference["converges_to_reference"] != rotated["converges_to_reference"]:
        return float("inf")

    if len(reference["modes"]) != len(rotated["modes"]):
        return float("inf")

    remaining = list(rotated["modes"])
    errors = []

    for a in reference["modes"]:

        if not remaining:
            return float("inf")

        index = min(
            range(len(remaining)),
            key=lambda j: abs(
                remaining[j]["eigenvalue"] - a["eigenvalue"]
            )
        )

        b = remaining.pop(index)

        if a["kind"] != b["kind"]:
            return float("inf")

        for key in (
            "eigenvalue",
            "projection_norm",
            "rate",
            "tau",
        ):

            errors.append(
                relative_error(a.get(key), b.get(key))
            )

        ma = a.get("metrics")
        mb = b.get("metrics")

        if (ma is None) != (mb is None):
            return float("inf")

        if ma is None:
            continue

        for block in ("same_block", "inter_block"):

            for key in ("bures", "bkm"):

                errors.append(
                    relative_error(
                        ma["parts"][block][key],
                        mb["parts"][block][key],
                    )
                )

        pa = sorted(
            significant_buckets(ma),
            key=lambda x: x["log_gap"]
        )

        pb = sorted(
            significant_buckets(mb),
            key=lambda x: x["log_gap"]
        )

        if len(pa) != len(pb):
            return float("inf")

        for x, y in zip(pa, pb):

            for key in ("log_gap", "bures", "bkm"):

                errors.append(
                    relative_error(x[key], y[key])
                )

    return max(errors, default=0.0)


# ============================================================
# GENERATEUR UNITAIRE ALEATOIRE
# ============================================================

def random_unitary(rng, dimension):

    Z = (
        rng.normal(size=(dimension, dimension))
        + 1j*rng.normal(size=(dimension, dimension))
    )

    Q, R = np.linalg.qr(Z)

    diagonal = np.diag(R)

    phases = np.ones_like(diagonal)

    nonzero = np.abs(diagonal) > 1e-14

    phases[nonzero] = (
        diagonal[nonzero]
        / np.abs(diagonal[nonzero])
    )

    return Q @ np.diag(phases)


# ============================================================
# AUDIT DU SPECTRE
# ============================================================

def spectral_error(reference, rotated):

    remaining = list(rotated.eigenvalues)

    maximum = 0.0

    for value in reference.eigenvalues:

        index = min(
            range(len(remaining)),
            key=lambda j: abs(value-remaining[j])
        )

        match = remaining.pop(index)

        maximum = max(
            maximum,
            abs(value-match)
        )

    return float(maximum)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("="*78)
    print("AUDIT DE COVARIANCE UNITAIRE — BURES/BKM")
    print("="*78)

    model = ThermalModel()

    rho_inf = np.asarray(
        model.stationary(),
        dtype=complex,
    )

    dimension = len(rho_inf)

    reference = BuresBKMSpectralEngine(
        model.apply,
        rho_inf,
    )

    rng = np.random.default_rng(SEED)

    covariance_results = []
    negative_results = []

    for trial in range(N_TRIALS):

        print("\n"+"-"*78)
        print("ESSAI :", trial+1)

        U = random_unitary(rng, dimension)
        Udag = U.conj().T

        # Transformation covariante :
        #
        # L'(X) = U L(U† X U) U†

        def rotated_generator(X):
            return (
                U
                @ model.apply(Udag @ X @ U)
                @ Udag
            )

        rho_rotated = U @ rho_inf @ Udag

        rotated_engine = BuresBKMSpectralEngine(
            rotated_generator,
            rho_rotated,
        )

        error_spectrum = spectral_error(
            reference,
            rotated_engine,
        )

        covariance_results.append(error_spectrum)

        print("Erreur spectrale :", error_spectrum)

        for name in NAMES:

            rho0 = np.asarray(
                initial_state(name),
                dtype=complex,
            )

            rho0_rotated = U @ rho0 @ Udag

            # Contrôle covariant
            A = reference.analyze_initial_state(rho0)

            B = rotated_engine.analyze_initial_state(
                rho0_rotated
            )

            error = compare_reports(A, B)

            covariance_results.append(error)

            print(
                name,
                "| covariance :",
                error,
                "| statut :",
                B["dominant_status"],
            )

            # Témoin négatif :
            # générateur transformé,
            # état initial NON transformé.

            C = rotated_engine.analyze_initial_state(rho0)

            negative_error = compare_reports(A, C)

            negative_results.append(negative_error)

            distinguishable = (
                np.isfinite(negative_error)
                and negative_error > NEGATIVE_CONTROL_TOL
            ) or np.isinf(negative_error)

            print(
                name,
                "| temoin negatif :",
                negative_error,
                "| sensible :",
                distinguishable,
            )

    # ========================================================
    # BILAN
    # ========================================================

    covariance_max = max(covariance_results)

    negative_finite = [
        x for x in negative_results
        if np.isfinite(x)
    ]

    negative_max = (
        max(negative_finite)
        if negative_finite
        else float("inf")
    )

    distinguishable_count = sum(
        (
            np.isinf(x)
            or x > NEGATIVE_CONTROL_TOL
        )
        for x in negative_results
    )

    print("\n"+"="*78)
    print("BILAN FINAL")
    print("="*78)

    print("Nombre d'essais :", N_TRIALS)
    print("Erreur maximale covariance :", covariance_max)

    print(
        "Covariance numérique :",
        covariance_max <= COVARIANCE_TOL,
    )

    print(
        "Témoins négatifs distinguables :",
        distinguishable_count,
        "/",
        len(negative_results),
    )

    print(
        "Erreur négative maximale finie :",
        negative_max,
    )

    print("\nINTERPRETATION :")

    if covariance_max <= COVARIANCE_TOL:

        print(
            "INVARIANCE UNITAIRE CONFIRMEE "
            "dans les tolérances numériques."
        )

    else:

        print(
            "ECHEC : examiner les écarts de covariance."
        )

    if distinguishable_count > 0:

        print(
            "Le témoin négatif détecte une sensibilité "
            "à la transformation non appliquée à l'état."
        )

    else:

        print(
            "Le témoin négatif n'est pas discriminant "
            "dans ces essais."
        )

    print("\n"+"="*78)
    print("FIN AUDIT COVARIANCE")
    print("="*78)


if __name__ == "__main__":
    main()
