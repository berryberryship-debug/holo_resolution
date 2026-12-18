

cat > biofield_temporal_stability_audit.py <<'PY'
from __future__ import annotations

from dataclasses import dataclass
import unittest

import numpy as np

from biofield_coupling_audit import (
    LayerMetric,
    _build_layers,
    _default_coupling_matrix,
    _uncoupled_log_determinant,
)


# ============================================================
# BIOFIELD MODEL — AUDIT DE STABILITÉ TEMPORELLE
# ============================================================
#
# Objectif :
# Étudier la persistance de relations entre strates et leur
# adaptation au cours de configurations temporelles synthétiques.
#
# Deux composantes :
#   C(t) = C_persistant + lambda(t) * C_adaptatif(t)
#
# Les couplages restent exploratoires.
# Les volumes sont normalisés et adimensionnels.
# Aucune donnée physiologique temporelle n'est utilisée ici.
# ============================================================


@dataclass(frozen=True)
class Evaluation:
    positive_definite: bool
    minimum_eigenvalue: float
    log_determinant: float | None
    normalized_volume: float | None
    volume_ratio: float | None


@dataclass(frozen=True)
class SensitivityRecord:
    topology: str
    orientation: str
    evaluation: Evaluation
    maximum_positive_strength: float


@dataclass(frozen=True)
class TemporalRecord:
    scenario: str
    step: int
    adaptive_scale: float
    evaluation: Evaluation


@dataclass(frozen=True)
class StabilityAudit:
    sensitivity: tuple[SensitivityRecord, ...]
    temporal: tuple[TemporalRecord, ...]


# ------------------------------------------------------------
# 1. TOPOLOGIES
# ------------------------------------------------------------

def build_topology(
    number_of_layers: int,
    topology: str,
    weight: float = 0.06,
) -> np.ndarray:
    if number_of_layers < 2:
        raise ValueError("Il faut au moins deux strates.")

    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError("Le poids doit être positif.")

    matrix = np.zeros(
        (number_of_layers, number_of_layers),
        dtype=np.float64,
    )

    edges: list[tuple[int, int]] = []

    if topology == "chain":
        edges = [
            (i, i + 1)
            for i in range(number_of_layers - 1)
        ]

    elif topology == "star":
        edges = [
            (0, j)
            for j in range(1, number_of_layers)
        ]

    elif topology == "cycle":
        edges = [
            (i, i + 1)
            for i in range(number_of_layers - 1)
        ]
        edges.append((0, number_of_layers - 1))

    elif topology == "complete":
        edges = [
            (i, j)
            for i in range(number_of_layers)
            for j in range(i + 1, number_of_layers)
        ]

    else:
        raise ValueError(f"Topologie inconnue : {topology}")

    for i, j in edges:
        matrix[i, j] = weight
        matrix[j, i] = weight

    return matrix


# ------------------------------------------------------------
# 2. ORIENTATIONS DES BLOCS CROISÉS
# ------------------------------------------------------------

def build_orientation(
    dimension_i: int,
    dimension_j: int,
    orientation: str,
    seed: int,
) -> np.ndarray:
    if dimension_i < 1 or dimension_j < 1:
        raise ValueError("Dimensions invalides.")

    if orientation == "aligned":
        q = np.ones(
            (dimension_i, dimension_j),
            dtype=np.float64,
        )

    elif orientation == "alternating":
        rows = np.arange(dimension_i)[:, None]
        columns = np.arange(dimension_j)[None, :]
        q = (-1.0) ** (rows + columns)

    elif orientation == "random":
        rng = np.random.default_rng(seed)
        q = rng.normal(
            size=(dimension_i, dimension_j)
        )

    else:
        raise ValueError(
            f"Orientation inconnue : {orientation}"
        )

    spectral_norm = float(np.linalg.norm(q, ord=2))

    if spectral_norm <= 0.0:
        raise ValueError("Orientation dégénérée.")

    return q / spectral_norm


# ------------------------------------------------------------
# 3. ASSEMBLAGE DE LA MÉTRIQUE GLOBALE
# ------------------------------------------------------------

def assemble_metric(
    layers: tuple[LayerMetric, ...],
    coupling_matrix: np.ndarray,
    strength: float,
    orientation: str = "aligned",
    seed: int = 42,
) -> np.ndarray:

    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError("Force de couplage invalide.")

    n = len(layers)

    if coupling_matrix.shape != (n, n):
        raise ValueError("Dimensions de couplage invalides.")

    if not np.all(np.isfinite(coupling_matrix)):
        raise ValueError("Valeurs de couplage non finies.")

    if not np.allclose(
        coupling_matrix,
        coupling_matrix.T,
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise ValueError("Couplage non symétrique.")

    if not np.allclose(
        np.diag(coupling_matrix),
        0.0,
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise ValueError("La diagonale doit être nulle.")

    dimensions = [layer.dimension for layer in layers]
    offsets = np.cumsum([0] + dimensions)

    total_dimension = int(offsets[-1])

    metric = np.zeros(
        (total_dimension, total_dimension),
        dtype=np.float64,
    )

    for i, layer in enumerate(layers):
        start = offsets[i]
        end = offsets[i + 1]

        metric[start:end, start:end] = (
            layer.normalized_metric
        )

    for i in range(n):
        for j in range(i + 1, n):

            kappa = float(coupling_matrix[i, j])

            if kappa == 0.0 or strength == 0.0:
                continue

            q = build_orientation(
                layers[i].dimension,
                layers[j].dimension,
                orientation,
                seed + 1009 * i + 9176 * j,
            )

            cross_block = (
                strength
                * kappa
                * layers[i].cholesky
                @ q
                @ layers[j].cholesky.T
            )

            start_i, end_i = offsets[i], offsets[i + 1]
            start_j, end_j = offsets[j], offsets[j + 1]

            metric[start_i:end_i, start_j:end_j] = (
                cross_block
            )

            metric[start_j:end_j, start_i:end_i] = (
                cross_block.T
            )

    return 0.5 * (metric + metric.T)


# ------------------------------------------------------------
# 4. ÉVALUATION GÉOMÉTRIQUE
# ------------------------------------------------------------

def evaluate_metric(
    metric: np.ndarray,
    uncoupled_logdet: float,
) -> Evaluation:

    eigenvalues = np.linalg.eigvalsh(metric)
    minimum = float(np.min(eigenvalues))

    try:
        np.linalg.cholesky(metric)
    except np.linalg.LinAlgError:
        return Evaluation(
            False,
            minimum,
            None,
            None,
            None,
        )

    sign, logdet = np.linalg.slogdet(metric)

    if sign <= 0.0 or not np.isfinite(logdet):
        return Evaluation(
            False,
            minimum,
            None,
            None,
            None,
        )

    logdet = float(logdet)

    volume = float(np.exp(0.5 * logdet))

    ratio = float(
        np.exp(
            0.5 * (logdet - uncoupled_logdet)
        )
    )

    return Evaluation(
        True,
        minimum,
        logdet,
        volume,
        ratio,
    )


def evaluate_configuration(
    layers: tuple[LayerMetric, ...],
    coupling_matrix: np.ndarray,
    strength: float,
    uncoupled_logdet: float,
    orientation: str,
    seed: int = 42,
) -> Evaluation:

    metric = assemble_metric(
        layers,
        coupling_matrix,
        strength,
        orientation,
        seed,
    )

    return evaluate_metric(
        metric,
        uncoupled_logdet,
    )


# ------------------------------------------------------------
# 5. SEUIL DE DÉFINIE-POSITIVITÉ
# ------------------------------------------------------------

def find_maximum_positive_strength(
    layers: tuple[LayerMetric, ...],
    coupling_matrix: np.ndarray,
    uncoupled_logdet: float,
    orientation: str,
    seed: int = 42,
) -> float:

    low = 0.0
    high = 1.0

    for _ in range(50):
        result = evaluate_configuration(
            layers,
            coupling_matrix,
            high,
            uncoupled_logdet,
            orientation,
            seed,
        )

        if not result.positive_definite:
            break

        low = high
        high *= 2.0

    else:
        return float(low)

    for _ in range(60):
        middle = 0.5 * (low + high)

        result = evaluate_configuration(
            layers,
            coupling_matrix,
            middle,
            uncoupled_logdet,
            orientation,
            seed,
        )

        if result.positive_definite:
            low = middle
        else:
            high = middle

    return float(low)


# ------------------------------------------------------------
# 6. AUDIT DE SENSIBILITÉ
# ------------------------------------------------------------

def run_sensitivity(
    layers: tuple[LayerMetric, ...],
    uncoupled_logdet: float,
) -> tuple[SensitivityRecord, ...]:

    topologies = (
        "chain",
        "star",
        "cycle",
        "complete",
    )

    orientations = (
        "aligned",
        "alternating",
        "random",
    )

    records = []

    for topology in topologies:
        matrix = build_topology(
            len(layers),
            topology,
            weight=0.06,
        )

        for orientation in orientations:

            evaluation = evaluate_configuration(
                layers,
                matrix,
                1.0,
                uncoupled_logdet,
                orientation,
            )

            threshold = find_maximum_positive_strength(
                layers,
                matrix,
                uncoupled_logdet,
                orientation,
            )

            records.append(
                SensitivityRecord(
                    topology,
                    orientation,
                    evaluation,
                    threshold,
                )
            )

    return tuple(records)


# ------------------------------------------------------------
# 7. DYNAMIQUE PERSISTANCE / ADAPTATION
# ------------------------------------------------------------

def run_temporal_scenarios(
    layers: tuple[LayerMetric, ...],
    uncoupled_logdet: float,
) -> tuple[TemporalRecord, ...]:

    persistent = _default_coupling_matrix(
        len(layers)
    )

    adaptive = build_topology(
        len(layers),
        "star",
        weight=0.04,
    )

    scenarios = {
        "reference_stable": (
            0.0, 0.0, 0.0, 0.0, 0.0
        ),
        "adaptation_gradual": (
            0.0, 0.25, 0.50, 0.75, 1.0
        ),
        "perturbation_brusque": (
            0.0, 0.0, 1.0, 1.0, 1.0
        ),
        "retour_configuration_connue": (
            0.0, 0.50, 1.0, 0.50, 0.0
        ),
    }

    records = []

    for scenario, scales in scenarios.items():

        for step, scale in enumerate(scales):

            combined = (
                persistent
                + scale * adaptive
            )

            evaluation = evaluate_configuration(
                layers,
                combined,
                1.0,
                uncoupled_logdet,
                orientation="aligned",
            )

            records.append(
                TemporalRecord(
                    scenario,
                    step,
                    float(scale),
                    evaluation,
                )
            )

    return tuple(records)


# ------------------------------------------------------------
# 8. AUDIT COMPLET
# ------------------------------------------------------------

def run_stability_audit() -> StabilityAudit:

    layers = _build_layers()

    uncoupled_logdet = _uncoupled_log_determinant(
        layers
    )

    sensitivity = run_sensitivity(
        layers,
        uncoupled_logdet,
    )

    temporal = run_temporal_scenarios(
        layers,
        uncoupled_logdet,
    )

    return StabilityAudit(
        sensitivity,
        temporal,
    )


# ------------------------------------------------------------
# 9. RAPPORT
# ------------------------------------------------------------

def print_stability_report() -> StabilityAudit:

    audit = run_stability_audit()

    print("=" * 72)
    print("BIOFIELD MODEL — AUDIT DE STABILITÉ TEMPORELLE")
    print("=" * 72)

    print("\n1. SENSIBILITÉ AUX TOPOLOGIES ET ORIENTATIONS")
    print(
        f"{'Topologie':<12} {'Orientation':<14} "
        f"{'SPD':<6} {'Lambda min':<14} "
        f"{'Ratio volume':<14} {'Seuil SPD':<12}"
    )

    for record in audit.sensitivity:

        result = record.evaluation

        ratio = (
            f"{result.volume_ratio:.8f}"
            if result.volume_ratio is not None
            else "indisponible"
        )

        print(
            f"{record.topology:<12} "
            f"{record.orientation:<14} "
            f"{str(result.positive_definite):<6} "
            f"{result.minimum_eigenvalue:<14.6e} "
            f"{ratio:<14} "
            f"{record.maximum_positive_strength:<12.6f}"
        )

    print("\n2. DYNAMIQUE PERSISTANCE / ADAPTATION")
    print(
        f"{'Scénario':<32} {'Pas':<5} "
        f"{'Adaptation':<12} {'SPD':<6} "
        f"{'Lambda min':<14} {'Ratio volume':<14}"
    )

    for record in audit.temporal:

        result = record.evaluation

        ratio = (
            f"{result.volume_ratio:.8f}"
            if result.volume_ratio is not None
            else "indisponible"
        )

        print(
            f"{record.scenario:<32} "
            f"{record.step:<5} "
            f"{record.adaptive_scale:<12.2f} "
            f"{str(result.positive_definite):<6} "
            f"{result.minimum_eigenvalue:<14.6e} "
            f"{ratio:<14}"
        )

    print("\n3. PORTÉE DE L'AUDIT")
    print("- Les cinq strates sont celles du modèle existant.")
    print("- Les couplages sont des paramètres synthétiques.")
    print("- Les orientations sont normalisées en norme spectrale.")
    print("- Les volumes sont adimensionnels et normalisés.")
    print("- Les scénarios temporels ne sont pas des données cérébrales.")
    print("- La persistance représente une hypothèse structurelle.")
    print("- Aucun mécanisme neuronal n'est identifié directement.")

    print("\nAudit terminé.")

    return audit


# ------------------------------------------------------------
# 10. TESTS UNITAIRES
# ------------------------------------------------------------

class TestTemporalStabilityAudit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.layers = _build_layers()
        cls.logdet = _uncoupled_log_determinant(
            cls.layers
        )

    def test_topology_is_symmetric(self):
        for name in (
            "chain",
            "star",
            "cycle",
            "complete",
        ):
            matrix = build_topology(
                len(self.layers),
                name,
            )
            self.assertTrue(
                np.allclose(matrix, matrix.T)
            )
            self.assertTrue(
                np.allclose(np.diag(matrix), 0.0)
            )

    def test_orientation_spectral_norm(self):
        q = build_orientation(
            3,
            2,
            "random",
            42,
        )
        self.assertAlmostEqual(
            float(np.linalg.norm(q, ord=2)),
            1.0,
            places=12,
        )

    def test_orientation_is_deterministic(self):
        q1 = build_orientation(3, 2, "random", 42)
        q2 = build_orientation(3, 2, "random", 42)
        self.assertTrue(np.array_equal(q1, q2))

    def test_uncoupled_ratio_is_one(self):
        matrix = np.zeros(
            (len(self.layers), len(self.layers))
        )
        result = evaluate_configuration(
            self.layers,
            matrix,
            1.0,
            self.logdet,
            "aligned",
        )
        self.assertTrue(result.positive_definite)
        self.assertAlmostEqual(
            result.volume_ratio,
            1.0,
            places=12,
        )

    def test_global_metric_is_symmetric(self):
        matrix = build_topology(
            len(self.layers),
            "chain",
        )
        metric = assemble_metric(
            self.layers,
            matrix,
            1.0,
        )
        self.assertTrue(
            np.allclose(metric, metric.T)
        )

    def test_zero_strength_is_positive_definite(self):
        matrix = build_topology(
            len(self.layers),
            "complete",
        )
        result = evaluate_configuration(
            self.layers,
            matrix,
            0.0,
            self.logdet,
            "random",
        )
        self.assertTrue(result.positive_definite)

    def test_stable_scenario_has_constant_volume(self):
        audit = run_temporal_scenarios(
            self.layers,
            self.logdet,
        )
        stable = [
            record.evaluation.volume_ratio
            for record in audit
            if record.scenario == "reference_stable"
        ]
        self.assertEqual(len(stable), 5)
        self.assertTrue(
            all(value is not None for value in stable)
        )
        self.assertTrue(
            np.allclose(stable, stable[0])
        )

    def test_return_scenario_has_matching_endpoints(self):
        audit = run_temporal_scenarios(
            self.layers,
            self.logdet,
        )
        values = [
            record.evaluation.volume_ratio
            for record in audit
            if record.scenario == "retour_configuration_connue"
        ]
        self.assertEqual(len(values), 5)
        self.assertAlmostEqual(
            values[0],
            values[-1],
            places=12,
        )

    def test_full_audit_dimensions(self):
        audit = run_stability_audit()
        self.assertEqual(len(audit.sensitivity), 12)
        self.assertEqual(len(audit.temporal), 20)


if __name__ == "__main__":
    print_stability_report()
    print("\nTESTS UNITAIRES")
    unittest.main(argv=["biofield_temporal_stability_audit"], exit=False)
PY
