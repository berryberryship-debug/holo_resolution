
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
BIOFIELD MODEL

BURES–BKM SPECTRAL ENGINE
Version 1.0

Objet
-----
Analyse spectrale et géométrique d'un générateur linéaire
de type Lindblad autour d'un état stationnaire de rang plein.

Grandeurs :
    g_B       : métrique de Bures, convention QFI / 4
    g_BKM     : métrique de Kubo–Mori
    lambda    : taux de décroissance spectral
    tau       : temps géométrique effectif

Relation étudiée pour un mode propre réel :
    L(X) = -lambda X

    tau(X) = g_BKM(X,X) / (lambda * g_B(X,X))

Fonctions :
    1. Reconstruction de la super-opératrice.
    2. Contrôles de linéarité, trace et hermiticité.
    3. Diagonalisation spectrale.
    4. Détection des sous-espaces propres dégénérés.
    5. Projection des états initiaux sur les modes.
    6. Calcul indépendant des métriques Bures et BKM.
    7. Décomposition intra-blocs et inter-blocs.
    8. Prédiction des temps géométriques effectifs.
    9. Signalement des modes complexes et des limitations.

Précautions :
    - Etat stationnaire strictement positif requis.
    - Générateur diagonalizable requis pour la décomposition
      spectrale utilisée ici.
    - Les modes complexes sont détectés mais ne reçoivent
      pas de prédiction scalaire tau dans cette version.
    - La linéarité, la préservation de trace et l'hermiticité
      sont contrôlées.
    - Ces contrôles ne constituent pas une preuve complète
      de positivité complète ou de forme GKLS.
    - Les prédictions sont locales au voisinage de l'équilibre.
    - Aucune identification avec une mesure de conscience.

Dépendances :
    numpy

Démonstration :
    thermal_lindblad.py
"""

from __future__ import annotations

from typing import Callable, Any

import numpy as np


# ============================================================
# CONFIGURATION NUMERIQUE
# ============================================================

DEFAULT_TOL = 1e-9
DEFAULT_EIGEN_TOL = 1e-8
DEFAULT_MAX_CONDITION = 1e10

ENGINE_VERSION = "1.0"


# ============================================================
# EXCEPTIONS
# ============================================================

class SpectralEngineError(RuntimeError):
    """Erreur générale du moteur spectral."""


class PhysicalStateError(SpectralEngineError):
    """Etat physique invalide."""


class GeneratorError(SpectralEngineError):
    """Générateur incompatible avec les contrôles."""


class SpectralConditionError(SpectralEngineError):
    """Décomposition spectrale numériquement instable."""


# ============================================================
# OUTILS MATRICIELS
# ============================================================

def hermitize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=complex)
    return 0.5 * (matrix + matrix.conj().T)


def relative_residual(
    residual: np.ndarray,
    reference: np.ndarray,
) -> float:

    numerator = np.linalg.norm(residual, ord="fro")
    denominator = max(
        np.linalg.norm(reference, ord="fro"),
        1e-30,
    )

    return float(numerator / denominator)


def validate_density_matrix(
    rho: np.ndarray,
    tolerance: float = DEFAULT_TOL,
    full_rank: bool = False,
) -> dict[str, float]:

    rho = np.asarray(rho, dtype=complex)

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise PhysicalStateError(
            "La matrice de densité doit être carrée."
        )

    hermiticity = float(
        np.linalg.norm(rho - rho.conj().T, ord="fro")
    )

    if hermiticity > tolerance:
        raise PhysicalStateError(
            f"Non-hermiticité : {hermiticity}"
        )

    trace_error = float(abs(np.trace(rho) - 1.0))

    if trace_error > tolerance:
        raise PhysicalStateError(
            f"Trace incorrecte : {np.trace(rho)}"
        )

    rho_h = hermitize(rho)
    eigenvalues = np.linalg.eigvalsh(rho_h)

    minimum = float(eigenvalues[0])

    if minimum < -tolerance:
        raise PhysicalStateError(
            f"Etat non positif : lambda_min={minimum}"
        )

    if full_rank and minimum <= 0.0:
        raise PhysicalStateError(
            "Un état stationnaire de rang plein est requis."
        )

    return {
        "hermiticity_error": hermiticity,
        "trace_error": trace_error,
        "minimum_eigenvalue": minimum,
        "maximum_eigenvalue": float(eigenvalues[-1]),
    }


# ============================================================
# METRIQUES BURES ET KUBO-MORI
# ============================================================

class MonotoneMetricPair:
    """
    Paire de métriques définie à partir d'un état fidèle.

    Convention :
        g_B = QFI / 4

    Dans la base propre de rho :

        K_B(i,j) = 1 / [2(p_i+p_j)]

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

        # Noyau Bures : QFI / 4
        self.bures_kernel = 1.0 / (2.0 * (P + Q))

        # Noyau Kubo-Mori
        self.bkm_kernel = np.empty_like(P)

        self.bkm_kernel[close] = (
            2.0 / (P + Q)
        )[close]

        self.bkm_kernel[~close] = (
            (
                np.log(P[~close])
                - np.log(Q[~close])
            )
            / difference[~close]
        )

        # Groupes spectraux de l'équilibre.
        self.block_labels = self._build_block_labels(
            self.populations
        )

        self.log_gap = np.abs(
            np.log(P) - np.log(Q)
        )

    @staticmethod
    def _build_block_labels(
        populations: np.ndarray,
    ) -> np.ndarray:

        labels = np.zeros(len(populations), dtype=int)

        groups = []
        next_label = 0

        for i, value in enumerate(populations):

            match = None

            for j, reference in enumerate(groups):
                if abs(value - reference) <= 1e-9:
                    match = j
                    break

            if match is None:
                groups.append(value)
                match = next_label
                next_label += 1

            labels[i] = match

        return labels

    def transform(
        self,
        X: np.ndarray,
    ) -> np.ndarray:

        X = np.asarray(X, dtype=complex)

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

        value = np.sum(
            Xb.conj() * Yb * kernel
        )

        return float(np.real(value))

    def bures(
        self,
        X: np.ndarray,
        Y: np.ndarray,
    ) -> float:

        return self._metric(
            X,
            Y,
            self.bures_kernel,
        )

    def bkm(
        self,
        X: np.ndarray,
        Y: np.ndarray,
    ) -> float:

        return self._metric(
            X,
            Y,
            self.bkm_kernel,
        )

    def contributions(
        self,
        X: np.ndarray,
    ) -> dict[str, Any]:

        Xb = self.transform(X)

        amplitude = np.abs(Xb) ** 2

        B = amplitude * self.bures_kernel
        M = amplitude * self.bkm_kernel

        labels = self.block_labels

        same_block = (
            labels[:, None] == labels[None, :]
        )

        diagonal = np.eye(
            self.dimension,
            dtype=bool,
        )

        intra_block_offdiag = (
            same_block & ~diagonal
        )

        inter_block = ~same_block

        def collect(mask, matrix):
            return float(np.sum(matrix[mask]))

        total_B = float(np.sum(B))
        total_M = float(np.sum(M))

        categories = {
            "diagonal": diagonal,
            "intra_block_coherence": intra_block_offdiag,
            "inter_block": inter_block,
        }

        parts = {}

        for name, mask in categories.items():

            b_value = collect(mask, B)
            m_value = collect(mask, M)

            parts[name] = {
                "bures": b_value,
                "bkm": m_value,
                "bures_fraction": (
                    b_value / total_B
                    if total_B > 1e-30
                    else float("nan")
                ),
                "ratio": (
                    m_value / b_value
                    if b_value > 1e-30
                    else float("nan")
                ),
            }

        # Contributions regroupées par écart logarithmique.
        buckets = []

        used = np.zeros(
            self.log_gap.shape,
            dtype=bool,
        )

        for i in range(self.dimension):
            for j in range(self.dimension):

                if used[i, j]:
                    continue

                value = self.log_gap[i, j]

                mask = np.isclose(
                    self.log_gap,
                    value,
                    rtol=1e-8,
                    atol=1e-9,
                )

                used |= mask

                b_value = collect(mask, B)
                m_value = collect(mask, M)

                if b_value <= 1e-30:
                    continue

                buckets.append({
                    "log_gap": float(value),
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
    """
    Moteur spectral autour d'un état stationnaire fidèle.

    apply :
        Fonction linéaire prenant une matrice complexe
        et retournant L(rho).

    rho_inf :
        Etat stationnaire de rang plein.

    Le moteur ne certifie pas à lui seul que apply est
    un générateur GKLS. Il vérifie les propriétés
    algébriques nécessaires à ses calculs.
    """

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
            raise GeneratorError(
                "apply doit être une fonction."
            )

        self.apply = apply

        self.rho_inf = np.asarray(
            rho_inf,
            dtype=complex,
        )

        self.tolerance = tolerance
        self.eigen_tolerance = eigen_tolerance
        self.coefficient_tolerance = coefficient_tolerance
        self.max_condition = max_condition

        info = validate_density_matrix(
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
    # Reconstruction de la super-opératrice
    # --------------------------------------------------------

    def _build_superoperator(self) -> np.ndarray:

        d = self.dimension
        N = d * d

        matrix = np.zeros(
            (N, N),
            dtype=complex,
        )

        for k in range(N):

            basis = np.zeros(
                (d, d),
                dtype=complex,
            )

            basis.flat[k] = 1.0

            result = np.asarray(
                self.apply(basis),
                dtype=complex,
            )

            if result.shape != (d, d):
                raise GeneratorError(
                    "La fonction apply retourne une forme incorrecte."
                )

            if not np.all(np.isfinite(result)):
                raise GeneratorError(
                    "La fonction apply retourne des valeurs non finies."
                )

            matrix[:, k] = result.reshape(-1)

        return matrix

    # --------------------------------------------------------
    # Contrôles algébriques
    # --------------------------------------------------------

    def _validate_generator(self) -> dict[str, float]:

        d = self.dimension
        rng = np.random.default_rng(20261231)

        # Stationnarité
        stationary_residual = float(
            np.linalg.norm(
                self.apply(self.rho_inf),
                ord="fro",
            )
        )

        # Préservation de trace
        trace_row = np.eye(
            d,
            dtype=complex,
        ).reshape(-1)

        trace_residual = float(
            np.linalg.norm(trace_row @ self.L)
        )

        # Linéarité complexe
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

        linearity_residual = relative_residual(
            left - right,
            left,
        )

        # Hermiticity preservation
        H = hermitize(A)

        image = self.apply(H)

        hermiticity_residual = relative_residual(
            image - image.conj().T,
            image,
        )

        # Vérification de la représentation matricielle.
        matrix_image = (
            self.L @ A.reshape(-1)
        ).reshape(d, d)

        representation_residual = relative_residual(
            matrix_image - self.apply(A),
            matrix_image,
        )

        checks = {
            "stationary_residual": stationary_residual,
            "trace_preservation_residual": trace_residual,
            "linearity_residual": linearity_residual,
            "hermiticity_preservation_residual": hermiticity_residual,
            "representation_residual": representation_residual,
        }

        if stationary_residual > self.tolerance:
            raise GeneratorError(
                f"Etat non stationnaire : {stationary_residual}"
            )

        if trace_residual > self.tolerance:
            raise GeneratorError(
                f"Trace non préservée : {trace_residual}"
            )

        if linearity_residual > self.tolerance:
            raise GeneratorError(
                f"Linéarité insuffisante : {linearity_residual}"
            )

        if hermiticity_residual > self.tolerance:
            raise GeneratorError(
                "Le générateur ne préserve pas l'hermiticité."
            )

        if representation_residual > self.tolerance:
            raise GeneratorError(
                "La représentation matricielle est incohérente."
            )

        return checks

    # --------------------------------------------------------
    # Diagonalisation spectrale
    # --------------------------------------------------------

    def _diagonalize(self):

        eigenvalues, eigenvectors = np.linalg.eig(
            self.L
        )

        condition = float(
            np.linalg.cond(eigenvectors)
        )

        if not np.isfinite(condition):
            raise SpectralConditionError(
                "Matrice propre singulière."
            )

        if condition > self.max_condition:
            raise SpectralConditionError(
                f"Condition spectrale excessive : {condition}"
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

        self.inverse_eigenvectors = np.linalg.inv(
            eigenvectors
        )

        self.eigenvalue_groups = (
            self._group_eigenvalues(eigenvalues)
        )

        self.maximum_real_part = float(
            np.max(eigenvalues.real)
        )

        if self.maximum_real_part > self.eigen_tolerance:
            raise GeneratorError(
                "Le générateur présente un mode instable."
            )

    def _group_eigenvalues(
        self,
        eigenvalues: np.ndarray,
    ) -> list[np.ndarray]:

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

            groups.append(
                np.asarray(group, dtype=int)
            )

        groups.sort(
            key=lambda group: np.mean(
                eigenvalues[group]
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

        delta = (
            hermitize(rho_initial)
            - self.rho_inf
        )

        delta_norm = np.linalg.norm(
            delta,
            ord="fro",
        )

        if abs(np.trace(delta)) > self.tolerance:
            raise PhysicalStateError(
                "La perturbation initiale doit être sans trace."
            )

        coefficients = np.linalg.solve(
            self.eigenvectors,
            delta.reshape(-1),
        )

        threshold = (
            self.coefficient_tolerance
            * max(1.0, delta_norm)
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

            projection_norm = float(
                np.linalg.norm(projection, ord="fro")
            )

            active = projection_norm > threshold

            if not active:
                continue

            record = {
                "eigenvalue": complex(eigenvalue),
                "multiplicity": len(indices),
                "projection_norm": projection_norm,
                "active": True,
                "kind": None,
                "rate": None,
                "mode_residual": None,
                "hermiticity_residual": None,
                "trace_residual": None,
                "metrics": None,
            }

            # Mode complexe :
            # la somme avec son conjugué est nécessaire
            # pour reconstruire la direction physique réelle.
            if abs(eigenvalue.imag) > self.eigen_tolerance:

                record["kind"] = "complex"
                record["note"] = (
                    "Mode complexe détecté. "
                    "Prédiction scalaire tau non activée."
                )

                records.append(record)
                continue

            X = projection

            herm_error = relative_residual(
                X - X.conj().T,
                X,
            )

            if herm_error > 1e-7:

                record["kind"] = "non_hermitian_numerical"
                record["hermiticity_residual"] = herm_error
                record["note"] = (
                    "La projection réelle ne satisfait "
                    "pas suffisamment l'hermiticité."
                )

                records.append(record)
                continue

            X = hermitize(X)

            mode_residual = float(
                np.linalg.norm(
                    self.apply(X)
                    - eigenvalue.real * X,
                    ord="fro",
                )
            )

            trace_residual = float(
                abs(np.trace(X))
            )

            rate = float(-eigenvalue.real)

            record["kind"] = "real"
            record["rate"] = rate
            record["mode_residual"] = mode_residual
            record["hermiticity_residual"] = herm_error
            record["trace_residual"] = trace_residual

            if rate <= self.eigen_tolerance:
                record["note"] = "Mode stationnaire."
                records.append(record)
                continue

            if mode_residual > 1e-7:
                record["note"] = "Résidu du mode excessif."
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
            tau = ratio / rate

            lower_bound = 4.0 / rate

            record["metrics"] = metrics
            record["ratio"] = ratio
            record["tau"] = tau
            record["lower_bound"] = lower_bound

            record["pierz_bound_satisfied"] = (
                ratio >= 4.0 - 1e-7
            )

            record["note"] = (
                "Prédiction locale pour un mode propre réel."
            )

            records.append(record)

        active_real = [
            record for record in records
            if record["kind"] == "real"
            and record["rate"] is not None
            and record["rate"] > self.eigen_tolerance
            and record.get("tau") is not None
        ]

        dominant = None

        if active_real:
            dominant = max(
                active_real,
                key=lambda record: record["eigenvalue"].real,
            )

        return {
            "dimension": self.dimension,
            "initial_distance": float(delta_norm),
            "coefficient_threshold": float(threshold),
            "modes": records,
            "dominant_mode": dominant,
            "eigenvector_condition": self.eigenvector_condition,
            "spectral_residual": self.spectral_residual,
        }

    # --------------------------------------------------------
    # Rapport du moteur
    # --------------------------------------------------------

    def print_engine_audit(self):

        print("=" * 76)
        print("BURES-BKM SPECTRAL ENGINE")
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
            "Groupes spectraux :",
            self.metric.block_labels,
        )

        print("\n" + "=" * 76)

    def print_state_report(
        self,
        name: str,
        report: dict[str, Any],
    ):

        print("\n" + "=" * 76)
        print("ETAT INITIAL :", name)
        print("=" * 76)

        print(
            "Distance initiale à l'équilibre :",
            report["initial_distance"],
        )

        print("\n--- MODES ACTIFS ---")

        for record in report["modes"]:

            eigenvalue = record["eigenvalue"]

            print("\nValeur propre :", eigenvalue)
            print("Multiplicité :", record["multiplicity"])
            print("Projection :", record["projection_norm"])
            print("Type :", record["kind"])

            if record["kind"] == "complex":
                print("Note :", record["note"])
                continue

            print("Taux :", record["rate"])
            print(
                "Résidu du mode :",
                record["mode_residual"],
            )

            if record.get("tau") is None:
                print("Note :", record.get("note"))
                continue

            print(
                "Rapport BKM/Bures :",
                record["ratio"],
            )

            print(
                "Temps effectif tau :",
                record["tau"],
            )

            print(
                "Borne 4/lambda :",
                record["lower_bound"],
            )

            print(
                "Borne de Petz satisfaite :",
                record["pierz_bound_satisfied"],
            )

            metrics = record["metrics"]

            print("\nContributions métriques :")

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

        dominant = report["dominant_mode"]

        print("\n--- MODE DOMINANT ---")

        if dominant is None:
            print(
                "Aucun mode propre réel actif exploitable."
            )

        else:
            print(
                "Valeur propre :",
                dominant["eigenvalue"],
            )

            print(
                "Temps effectif :",
                dominant["tau"],
            )

            print(
                "Taux :",
                dominant["rate"],
            )

        print("\n" + "=" * 76)


# ============================================================
# DEMONSTRATION SUR LE MODELE THERMIQUE
# ============================================================

def main():

    print("Initialisation du moteur spectral...")

    try:
        from thermal_lindblad import (
            ThermalModel,
            initial_state,
        )
    except ImportError as exc:
        raise SystemExit(
            "Impossible d'importer thermal_lindblad.py : "
            f"{exc}"
        )

    model = ThermalModel()

    engine = BuresBKMSpectralEngine(
        apply=model.apply,
        rho_inf=model.stationary(),
    )

    engine.print_engine_audit()

    reports = {}

    for name in ("a", "b"):

        report = engine.analyze_initial_state(
            initial_state(name)
        )

        reports[name] = report

        engine.print_state_report(
            name,
            report,
        )

    # --------------------------------------------------------
    # Comparaison des résultats attendus pour ce modèle.
    # Ces valeurs ne sont pas imposées aux calculs :
    # elles servent uniquement de contrôle de régression.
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
                f"Mode dominant absent pour {name}."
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
                f"Echec du contrôle de régression pour {name}."
            )

        print("Contrôle : OK")

    print("\n" + "=" * 76)
    print("FIN BURES-BKM SPECTRAL ENGINE")
    print("=" * 76)


if __name__ == "__main__":
    main()
