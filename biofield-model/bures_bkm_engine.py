
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
BIOFIELD MODEL

BURES-BKM ENGINE — VERSION 1.2

Géométrie monotone de Bures et Kubo-Mori.
Analyse spectrale des générateurs de Lindblad.
Prédiction directionnelle des temps géométriques effectifs.

Convention :
    g_B = QFI / 4

Pour un mode propre réel :
    L(X) = -lambda X

    tau(X) = g_BKM(X,X) / (lambda * g_B(X,X))

Fonctions :
    - Reconstruction de la super-opératrice.
    - Contrôle de linéarité et préservation de trace.
    - Contrôle de conservation de l'hermiticité.
    - Diagonalisation spectrale.
    - Détection des dégénérescences.
    - Détection des modes complexes dominants.
    - Détection des composantes persistantes.
    - Projections des états initiaux.
    - Métriques Bures et Kubo-Mori.
    - Décomposition invariante intra/inter-blocs.
    - Prédiction des temps effectifs.
    - Validation directe avec la production de Spohn.

Limites :
    - Équilibre de rang plein requis.
    - Générateur diagonalizable requis.
    - Les modes complexes ne reçoivent pas de tau
      scalaire dans cette version.
    - Les contrôles algébriques ne prouvent pas
      à eux seuls la forme GKLS.
    - Les prédictions sont locales à l'équilibre.

Dépendances :
    numpy

Modules de démonstration :
    thermal_lindblad.py
    bures_geometry.py
"""

from __future__ import annotations

import numpy as np

from typing import Any, Callable


# ============================================================
# CONFIGURATION
# ============================================================

ENGINE_VERSION = "1.2"

DEFAULT_TOL = 1e-9
DEFAULT_EIGEN_TOL = 1e-8
DEFAULT_MAX_CONDITION = 1e10


# ============================================================
# EXCEPTIONS
# ============================================================

class SpectralEngineError(RuntimeError):
    pass


class PhysicalStateError(SpectralEngineError):
    pass


class GeneratorError(SpectralEngineError):
    pass


class SpectralConditionError(SpectralEngineError):
    pass


# ============================================================
# OUTILS MATRICIELS
# ============================================================

def hermitize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=complex)
    return 0.5 * (matrix + matrix.conj().T)


def frobenius_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord="fro"))


def relative_residual(
    residual: np.ndarray,
    reference: np.ndarray,
) -> float:

    numerator = frobenius_norm(residual)
    denominator = max(frobenius_norm(reference), 1e-30)

    return numerator / denominator


def validate_density_matrix(
    rho: np.ndarray,
    tolerance: float = DEFAULT_TOL,
    full_rank: bool = False,
) -> dict[str, float]:

    rho = np.asarray(rho, dtype=complex)

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise PhysicalStateError("La matrice doit être carrée.")

    herm_error = frobenius_norm(rho - rho.conj().T)

    if herm_error > tolerance:
        raise PhysicalStateError(
            f"Non-hermiticité : {herm_error}"
        )

    trace_error = float(abs(np.trace(rho) - 1.0))

    if trace_error > tolerance:
        raise PhysicalStateError(
            f"Trace incorrecte : {trace_error}"
        )

    eigenvalues = np.linalg.eigvalsh(hermitize(rho))
    minimum = float(eigenvalues[0])

    if minimum < -tolerance:
        raise PhysicalStateError(
            f"Etat non positif : lambda_min={minimum}"
        )

    if full_rank and minimum <= 0:
        raise PhysicalStateError(
            "Un état stationnaire de rang plein est requis."
        )

    return {
        "hermiticity_error": herm_error,
        "trace_error": trace_error,
        "minimum_eigenvalue": minimum,
        "maximum_eigenvalue": float(eigenvalues[-1]),
    }


# ============================================================
# METRIQUES BURES ET KUBO-MORI
# ============================================================

class MonotoneMetricPair:
    """
    Métriques définies dans la base propre de rho.

    Convention :
        g_B = QFI / 4

    Noyau Bures :
        K_B(i,j) = 1 / [2(p_i+p_j)]

    Noyau Kubo-Mori :
        K_BKM(i,j) =
        [log(p_i)-log(p_j)] / (p_i-p_j)

    Sur la diagonale :
        K_BKM(i,i) = 1/p_i
    """

    def __init__(
        self,
        rho: np.ndarray,
        tolerance: float = DEFAULT_TOL,
    ):

        rho = hermitize(np.asarray(rho, dtype=complex))

        validate_density_matrix(
            rho,
            tolerance=tolerance,
            full_rank=True,
        )

        self.dimension = rho.shape[0]

        self.populations, self.unitaries = np.linalg.eigh(rho)

        if np.min(self.populations) <= 0:
            raise PhysicalStateError(
                "La métrique BKM exige un état fidèle."
            )

        P, Q = np.broadcast_arrays(
            self.populations[:, None],
            self.populations[None, :],
        )

        difference = P - Q

        close = (
            np.abs(difference)
            <= 1e-10 * np.maximum(P, Q)
        )

        self.bures_kernel = 1.0 / (2.0 * (P + Q))

        self.bkm_kernel = np.empty_like(P)

        self.bkm_kernel[close] = (
            2.0 / (P + Q)
        )[close]

        self.bkm_kernel[~close] = (
            np.log(P[~close]) - np.log(Q[~close])
        )[~close] / difference[~close]

        self.log_gap = np.abs(
            np.log(P) - np.log(Q)
        )

        self.block_labels = self._build_block_labels(
            self.populations
        )

    @staticmethod
    def _build_block_labels(
        populations: np.ndarray,
    ) -> np.ndarray:

        groups = []
        labels = np.zeros(len(populations), dtype=int)

        for i, value in enumerate(populations):

            found = None

            for label, reference in enumerate(groups):

                if abs(value - reference) <= 1e-9:
                    found = label
                    break

            if found is None:
                found = len(groups)
                groups.append(value)

            labels[i] = found

        return labels

    def transform(self, X: np.ndarray) -> np.ndarray:

        return (
            self.unitaries.conj().T
            @ X
            @ self.unitaries
        )

    def _metric(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        kernel: np.ndarray,
    ) -> float:

        Xb = self.transform(X)
        Yb = self.transform(Y)

        return float(
            np.real(np.sum(Xb.conj() * Yb * kernel))
        )

    def bures(self, X, Y) -> float:
        return self._metric(X, Y, self.bures_kernel)

    def bkm(self, X, Y) -> float:
        return self._metric(X, Y, self.bkm_kernel)

    def contributions(
        self,
        X: np.ndarray,
    ) -> dict[str, Any]:
        """
        Décomposition invariante sous changement de base
        à l'intérieur des sous-espaces dégénérés.

        On distingue :
            same_block
            inter_block

        La séparation diagonale/cohérence interne n'est
        volontairement pas utilisée comme invariant.
        """

        Xb = self.transform(X)

        amplitude = np.abs(Xb) ** 2

        B = amplitude * self.bures_kernel
        M = amplitude * self.bkm_kernel

        labels = self.block_labels

        same_block = (
            labels[:, None] == labels[None, :]
        )

        inter_block = ~same_block

        total_B = float(np.sum(B))
        total_M = float(np.sum(M))

        same_B = float(np.sum(B[same_block]))
        same_M = float(np.sum(M[same_block]))

        inter_B = float(np.sum(B[inter_block]))
        inter_M = float(np.sum(M[inter_block]))

        parts = {
            "same_block": {
                "bures": same_B,
                "bkm": same_M,
                "bures_fraction": (
                    same_B / total_B
                    if total_B > 1e-30
                    else float("nan")
                ),
                "ratio": (
                    same_M / same_B
                    if same_B > 1e-30
                    else float("nan")
                ),
            },
            "inter_block": {
                "bures": inter_B,
                "bkm": inter_M,
                "bures_fraction": (
                    inter_B / total_B
                    if total_B > 1e-30
                    else float("nan")
                ),
                "ratio": (
                    inter_M / inter_B
                    if inter_B > 1e-30
                    else float("nan")
                ),
            },
        }

        # Décomposition par écart logarithmique.
        buckets = []
        used = np.zeros(self.log_gap.shape, dtype=bool)

        for i in range(self.dimension):
            for j in range(self.dimension):

                if used[i, j]:
                    continue

                gap = self.log_gap[i, j]

                mask = np.isclose(
                    self.log_gap,
                    gap,
                    rtol=1e-8,
                    atol=1e-9,
                )

                used |= mask

                b_value = float(np.sum(B[mask]))
                m_value = float(np.sum(M[mask]))

                if b_value <= 1e-30:
                    continue

                buckets.append({
                    "log_gap": float(gap),
                    "bures": b_value,
                    "bkm": m_value,
                    "bures_fraction": b_value / total_B,
                    "ratio": m_value / b_value,
                })

        ratio = (
            total_M / total_B
            if total_B > 1e-30
            else float("nan")
        )

        return {
            "bures_total": total_B,
            "bkm_total": total_M,
            "ratio": ratio,
            "tau_factor": ratio,
            "parts": parts,
            "log_gap_buckets": buckets,
        }


# ============================================================
# MOTEUR SPECTRAL
# ============================================================

class BuresBKMSpectralEngine:

    def __init__(
        self,
        apply: Callable[[np.ndarray], np.ndarray],
        rho_inf: np.ndarray,
        tolerance: float = DEFAULT_TOL,
        eigen_tolerance: float = DEFAULT_EIGEN_TOL,
        coefficient_tolerance: float = DEFAULT_TOL,
        max_condition: float = DEFAULT_MAX_CONDITION,
    ):

        if not callable(apply):
            raise GeneratorError("apply doit être une fonction.")

        self.apply = apply
        self.rho_inf = np.asarray(rho_inf, dtype=complex)

        self.tolerance = tolerance
        self.eigen_tolerance = eigen_tolerance
        self.coefficient_tolerance = coefficient_tolerance
        self.max_condition = max_condition

        validate_density_matrix(
            self.rho_inf,
            tolerance=tolerance,
            full_rank=True,
        )

        self.dimension = self.rho_inf.shape[0]
        self.operator_dimension = self.dimension ** 2

        self.metric = MonotoneMetricPair(
            self.rho_inf,
            tolerance=tolerance,
        )

        self.L = self._build_superoperator()

        self.checks = self._validate_generator()

        self._diagonalize()

    # --------------------------------------------------------
    # Construction de la super-opératrice
    # --------------------------------------------------------

    def _build_superoperator(self):

        d = self.dimension
        N = d * d

        matrix = np.zeros((N, N), dtype=complex)

        for k in range(N):

            basis = np.zeros((d, d), dtype=complex)
            basis.flat[k] = 1.0

            result = np.asarray(
                self.apply(basis),
                dtype=complex,
            )

            if result.shape != (d, d):
                raise GeneratorError(
                    "Forme de sortie incorrecte."
                )

            if not np.all(np.isfinite(result)):
                raise GeneratorError(
                    "Sortie non finie du générateur."
                )

            matrix[:, k] = result.reshape(-1)

        return matrix

    # --------------------------------------------------------
    # Contrôles algébriques
    # --------------------------------------------------------

    def _validate_generator(self):

        d = self.dimension
        rng = np.random.default_rng(20261231)

        stationary = frobenius_norm(
            self.apply(self.rho_inf)
        )

        trace_row = np.eye(
            d,
            dtype=complex,
        ).reshape(-1)

        trace_residual = float(
            np.linalg.norm(trace_row @ self.L)
        )

        A = (
            rng.normal(size=(d, d))
            + 1j * rng.normal(size=(d, d))
        )

        B = (
            rng.normal(size=(d, d))
            + 1j * rng.normal(size=(d, d))
        )

        alpha = 0.37 + 0.61j
        beta = -0.29 + 0.13j

        left = self.apply(alpha * A + beta * B)

        right = (
            alpha * self.apply(A)
            + beta * self.apply(B)
        )

        linearity = relative_residual(
            left - right,
            left,
        )

        # Vérification de la conservation d'hermiticité
        hermiticity = 0.0

        for i in range(d):

            H = np.zeros((d, d), dtype=complex)
            H[i, i] = 1.0

            image = self.apply(H)

            error = relative_residual(
                image - image.conj().T,
                image,
            )

            hermiticity = max(hermiticity, error)

            for j in range(i + 1, d):

                for coefficient in (1.0, -1.0j):

                    H = np.zeros((d, d), dtype=complex)

                    H[i, j] = coefficient
                    H[j, i] = np.conjugate(coefficient)

                    image = self.apply(H)

                    error = relative_residual(
                        image - image.conj().T,
                        image,
                    )

                    hermiticity = max(hermiticity, error)

        matrix_image = (
            self.L @ A.reshape(-1)
        ).reshape(d, d)

        representation = relative_residual(
            matrix_image - self.apply(A),
            matrix_image,
        )

        checks = {
            "stationary_residual": stationary,
            "trace_preservation_residual": trace_residual,
            "linearity_residual": linearity,
            "hermiticity_preservation_residual": hermiticity,
            "representation_residual": representation,
        }

        for name, value in checks.items():

            if value > self.tolerance:
                raise GeneratorError(
                    f"Contrôle échoué : {name} = {value}"
                )

        return checks

    # --------------------------------------------------------
    # Diagonalisation
    # --------------------------------------------------------

    def _diagonalize(self):

        eigenvalues, eigenvectors = np.linalg.eig(self.L)

        condition = float(
            np.linalg.cond(eigenvectors)
        )

        if not np.isfinite(condition):
            raise SpectralConditionError(
                "Matrice propre singulière."
            )

        if condition > self.max_condition:
            raise SpectralConditionError(
                f"Condition excessive : {condition}"
            )

        residual = (
            self.L @ eigenvectors
            - eigenvectors * eigenvalues[None, :]
        )

        spectral_residual = float(
            np.linalg.norm(residual)
            / max(np.linalg.norm(self.L), 1e-30)
        )

        if spectral_residual > 1e-7:
            raise SpectralConditionError(
                f"Résidu spectral excessif : {spectral_residual}"
            )

        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors
        self.eigenvector_condition = condition
        self.spectral_residual = spectral_residual

        self.eigenvalue_groups = self._group_eigenvalues(
            eigenvalues
        )

        if np.max(eigenvalues.real) > self.eigen_tolerance:
            raise GeneratorError(
                "Le générateur présente un mode instable."
            )

    def _group_eigenvalues(self, eigenvalues):

        remaining = set(range(len(eigenvalues)))
        groups = []

        while remaining:

            i = min(remaining)
            reference = eigenvalues[i]

            group = [
                j for j in remaining
                if abs(eigenvalues[j] - reference)
                <= self.eigen_tolerance
                * max(1.0, abs(reference))
            ]

            for j in group:
                remaining.remove(j)

            groups.append(np.asarray(group, dtype=int))

        groups.sort(
            key=lambda x: np.mean(
                eigenvalues[x]
            ).real,
            reverse=True,
        )

        return groups

    # --------------------------------------------------------
    # Analyse d'un état initial
    # --------------------------------------------------------

    def analyze_initial_state(
        self,
        rho_initial: np.ndarray,
    ) -> dict[str, Any]:

        rho_initial = np.asarray(
            rho_initial,
            dtype=complex,
        )

        validate_density_matrix(
            rho_initial,
            tolerance=self.tolerance,
            full_rank=False,
        )

        if rho_initial.shape != self.rho_inf.shape:
            raise PhysicalStateError(
                "Dimension initiale incompatible."
            )

        delta = hermitize(rho_initial) - self.rho_inf

        if abs(np.trace(delta)) > self.tolerance:
            raise PhysicalStateError(
                "La perturbation doit être sans trace."
            )

        distance = frobenius_norm(delta)

        coefficients = np.linalg.solve(
            self.eigenvectors,
            delta.reshape(-1),
        )

        threshold = (
            self.coefficient_tolerance
            * max(1.0, distance)
        )

        records = []

        for indices in self.eigenvalue_groups:

            eigenvalue = np.mean(
                self.eigenvalues[indices]
            )

            projection_vector = (
                self.eigenvectors[:, indices]
                @ coefficients[indices]
            )

            projection = projection_vector.reshape(
                self.dimension,
                self.dimension,
            )

            projection_norm = frobenius_norm(projection)

            if projection_norm <= threshold:
                continue

            record = {
                "eigenvalue": complex(eigenvalue),
                "multiplicity": len(indices),
                "projection_norm": projection_norm,
                "kind": None,
                "rate": float(-eigenvalue.real),
                "tau": None,
                "metrics": None,
                "note": None,
            }

            # Modes complexes
            if abs(eigenvalue.imag) > self.eigen_tolerance:

                record["kind"] = "complex"

                record["note"] = (
                    "Mode complexe : aucun temps scalaire "
                    "certifié dans cette version."
                )

                records.append(record)
                continue

            # Mode réel
            X = projection

            hermiticity = relative_residual(
                X - X.conj().T,
                X,
            )

            if hermiticity > 1e-7:

                record["kind"] = "non_hermitian_numerical"
                record["note"] = (
                    "Projection insuffisamment hermitienne."
                )

                records.append(record)
                continue

            X = hermitize(X)

            rate = float(-eigenvalue.real)

            mode_residual = frobenius_norm(
                self.apply(X) - eigenvalue.real * X
            )

            trace_residual = float(abs(np.trace(X)))

            record.update({
                "kind": "real",
                "rate": rate,
                "mode_residual": mode_residual,
                "trace_residual": trace_residual,
                "hermiticity_residual": hermiticity,
            })

            if rate <= self.eigen_tolerance:

                record["note"] = "Mode stationnaire actif."
                records.append(record)
                continue

            if mode_residual > 1e-7:

                record["note"] = "Résidu propre excessif."
                records.append(record)
                continue

            if trace_residual > 1e-7 * max(1.0, projection_norm):

                record["note"] = (
                    "Mode non conforme à la trace nulle."
                )

                records.append(record)
                continue

            metrics = self.metric.contributions(X)

            b_value = metrics["bures_total"]
            m_value = metrics["bkm_total"]

            if b_value <= 1e-30:

                record["note"] = "Norme Bures nulle."
                records.append(record)
                continue

            ratio = m_value / b_value

            record["metrics"] = metrics
            record["ratio"] = ratio
            record["tau"] = ratio / rate
            record["lower_bound"] = 4.0 / rate

            record["petz_bound_satisfied"] = (
                ratio >= 4.0 - 1e-7
            )

            record["note"] = (
                "Prédiction locale pour un mode propre réel."
            )

            records.append(record)

        # Composantes persistantes
        persistent_modes = [
            r for r in records
            if r["eigenvalue"].real
            >= -self.eigen_tolerance
        ]

        converges_to_reference = (
            len(persistent_modes) == 0
        )

        # Tous les modes actifs qui décroissent
        decaying_modes = [
            r for r in records
            if r["eigenvalue"].real
            < -self.eigen_tolerance
        ]

        slowest_modes = []
        dominant = None

        if decaying_modes:

            leading_real = max(
                r["eigenvalue"].real
                for r in decaying_modes
            )

            leading_tolerance = (
                self.eigen_tolerance
                * max(1.0, abs(leading_real))
            )

            slowest_modes = [
                r for r in decaying_modes
                if abs(
                    r["eigenvalue"].real - leading_real
                ) <= leading_tolerance
            ]

        if not decaying_modes:

            dominant_status = "no_active_decay_mode"

        elif not converges_to_reference:

            dominant_status = "persistent_component_present"

        # IMPORTANT : paire complexe examinée AVANT
        # la multiplicité du groupe dominant.
        elif any(
            r["kind"] == "complex"
            for r in slowest_modes
        ):

            dominant_status = "complex_dominant_mode"

        elif len(slowest_modes) > 1:

            dominant_status = "multiple_slowest_spectral_modes"

        elif slowest_modes[0]["kind"] != "real":

            dominant_status = "dominant_mode_not_certified"

        elif slowest_modes[0].get("tau") is None:

            dominant_status = "dominant_mode_not_certified"

        else:

            dominant = slowest_modes[0]

            dominant_status = "unique_real_dominant_mode"

        return {
            "dimension": self.dimension,
            "initial_distance": distance,
            "coefficient_threshold": threshold,
            "modes": records,
            "slowest_decaying_modes": slowest_modes,
            "dominant_mode": dominant,
            "dominant_status": dominant_status,
            "persistent_modes": persistent_modes,
            "converges_to_reference": converges_to_reference,
            "eigenvector_condition": self.eigenvector_condition,
            "spectral_residual": self.spectral_residual,
        }

    # --------------------------------------------------------
    # Affichage du moteur
    # --------------------------------------------------------

    def print_engine_audit(self):

        print("=" * 76)
        print("BURES-BKM ENGINE")
        print("Version :", ENGINE_VERSION)
        print("=" * 76)

        print("Dimension :", self.dimension)

        print("\n--- VALIDATION DU GENERATEUR ---")

        for name, value in self.checks.items():
            print(f"{name} : {value:.12e}")

        print("\n--- VALIDATION SPECTRALE ---")

        print(
            "Condition des vecteurs propres :",
            self.eigenvector_condition,
        )

        print(
            "Résidu spectral :",
            self.spectral_residual,
        )

        print("\nValeurs propres regroupées :")

        for group in self.eigenvalue_groups:

            value = np.mean(self.eigenvalues[group])

            print(
                f"{value.real:.12g}"
                f"{value.imag:+.12g}j "
                f"| multiplicité={len(group)}"
            )

        print("\n--- EQUILIBRE ---")

        print(
            "Populations :",
            self.metric.populations,
        )

        print(
            "Blocs spectraux :",
            self.metric.block_labels,
        )

    def print_state_report(
        self,
        name: str,
        report: dict[str, Any],
    ):

        print("\n" + "=" * 76)
        print("ETAT INITIAL :", name)
        print("=" * 76)

        print(
            "Distance initiale :",
            report["initial_distance"],
        )

        print(
            "Convergence vers l'équilibre :",
            report["converges_to_reference"],
        )

        print(
            "Statut dominant :",
            report["dominant_status"],
        )

        print("\n--- MODES ACTIFS ---")

        for record in report["modes"]:

            print("\nValeur propre :", record["eigenvalue"])
            print("Multiplicité :", record["multiplicity"])
            print("Projection :", record["projection_norm"])
            print("Type :", record["kind"])

            if record["kind"] == "complex":
                print("Note :", record["note"])
                continue

            print("Taux :", record["rate"])

            if record.get("tau") is None:
                print("Note :", record.get("note"))
                continue

            print(
                "Résidu du mode :",
                record["mode_residual"],
            )

            print("Rapport BKM/Bures :", record["ratio"])
            print("Temps effectif tau :", record["tau"])
            print("Borne 4/lambda :", record["lower_bound"])

            print(
                "Borne de Petz satisfaite :",
                record["petz_bound_satisfied"],
            )

            metrics = record["metrics"]

            print("\nContributions invariantes :")

            for category, values in metrics["parts"].items():

                print(
                    f"  {category}: "
                    f"Bures={values['bures']:.12g}, "
                    f"fraction={values['bures_fraction']:.8f}, "
                    f"rapport={values['ratio']:.12g}"
                )

            print("\nEcarts logarithmiques :")

            for bucket in metrics["log_gap_buckets"]:

                print(
                    f"  gap={bucket['log_gap']:.10g}, "
                    f"fraction Bures="
                    f"{bucket['bures_fraction']:.8f}, "
                    f"rapport="
                    f"{bucket['ratio']:.12g}"
                )

        if report["persistent_modes"]:

            print("\nComposantes persistantes :")

            for record in report["persistent_modes"]:

                print(
                    "  ",
                    record["eigenvalue"],
                    "| projection :",
                    record["projection_norm"],
                )

        print("\n--- MODE ASYMPTOTIQUE ---")

        dominant = report["dominant_mode"]

        if dominant is None:
            print("Aucun tau scalaire certifié.")

        else:

            print(
                "Valeur propre :",
                dominant["eigenvalue"],
            )

            print("Taux :", dominant["rate"])
            print("Temps effectif :", dominant["tau"])


# ============================================================
# VALIDATION DIRECTE SPOHN / BURES
# ============================================================

def validate_against_spohn(
    model,
    engine,
    name: str,
    rho_initial: np.ndarray,
):

    from thermal_lindblad import (
        evolve,
        entropy_production,
    )

    from bures_geometry import bures_metric_component

    report = engine.analyze_initial_state(rho_initial)

    mode = report["dominant_mode"]

    print("\n" + "=" * 76)
    print("VALIDATION DIRECTE SPOHN / BURES :", name)
    print("=" * 76)

    print("Statut dominant :", report["dominant_status"])

    if mode is None:

        print(
            "Pas de temps spectral scalaire certifié."
        )

        return

    tau = mode["tau"]

    print("Taux spectral :", mode["rate"])
    print("Tau spectral :", tau)

    times = np.linspace(0.05, 8.05, 9)

    states = evolve(
        model,
        rho_initial,
        times,
    )

    print("\nTemps | tau observé | écart spectral")

    for t, rho_t in zip(times, states):

        drho = model.apply(rho_t)

        v2 = float(np.real(
            bures_metric_component(
                rho_t,
                drho,
                drho,
            )
        ))

        sigma = float(np.real(
            entropy_production(model, rho_t)
        ))

        # Evite les divisions numériquement instables
        # lorsque la trajectoire est extrêmement proche
        # de l'équilibre.
        if not np.isfinite(v2) or v2 <= 1e-24:

            print(
                f"{t:.2f} | rapport indéterminé "
                f"(v_B²={v2:.3e})"
            )

            continue

        observed = sigma / v2
        error = observed - tau

        print(
            f"{t:.2f} | "
            f"{observed:.12f} | "
            f"{error:+.4e}"
        )


# ============================================================
# DEMONSTRATION ET TESTS DU MODELE THERMIQUE
# ============================================================

def main():

    from thermal_lindblad import (
        ThermalModel,
        initial_state,
    )

    model = ThermalModel()

    engine = BuresBKMSpectralEngine(
        apply=model.apply,
        rho_inf=model.stationary(),
    )

    engine.print_engine_audit()

    reports = {}

    for name in ("a", "b"):

        rho0 = np.asarray(
            initial_state(name),
            dtype=complex,
        )

        report = engine.analyze_initial_state(rho0)

        reports[name] = report

        engine.print_state_report(
            name,
            report,
        )

    # --------------------------------------------------------
    # Régression spécifique au modèle thermique actuel.
    # Ces références détectent les changements inattendus.
    # Elles ne constituent pas une preuve mathématique.
    # --------------------------------------------------------

    expected = {
        "a": {
            "rate": 1.0819767068693265,
            "tau": 4.0,
        },
        "b": {
            "rate": 2.1639534137386516,
            "tau": 2.047688424574744,
        },
    }

    print("\n" + "=" * 76)
    print("CONTROLES DE REGRESSION")
    print("=" * 76)

    for name in ("a", "b"):

        dominant = reports[name]["dominant_mode"]

        if dominant is None:

            raise SpectralEngineError(
                f"Mode dominant non certifié pour {name}."
            )

        rate_error = abs(
            dominant["rate"] - expected[name]["rate"]
        )

        tau_error = abs(
            dominant["tau"] - expected[name]["tau"]
        )

        print("\nTrajectoire :", name)
        print("Erreur taux :", rate_error)
        print("Erreur tau :", tau_error)

        if rate_error > 1e-7 or tau_error > 1e-7:

            raise SpectralEngineError(
                f"Echec de régression pour {name}."
            )

        print("Contrôle : OK")

    # --------------------------------------------------------
    # Comparaison avec les trajectoires réelles.
    # --------------------------------------------------------

    for name in ("a", "b"):

        rho0 = np.asarray(
            initial_state(name),
            dtype=complex,
        )

        validate_against_spohn(
            model,
            engine,
            name,
            rho0,
        )

    print("\n" + "=" * 76)
    print("FIN BURES-BKM ENGINE VERSION 1.2")
    print("=" * 76)


if __name__ == "__main__":
    main()
