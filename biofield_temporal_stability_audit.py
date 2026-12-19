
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
#
#   C(t) = C_persistant + lambda(t) * C_adaptatif(t)
#
# Les couplages restent exploratoires.
# Les volumes sont normalisés et adimensionnels.
# Aucune donnée physiologique temporelle n'est utilisée ici.
#
# Auteur : Xioranne Lessard
# Statut : audit mathématique exploratoire
# ============================================================


MATRIX_ATOL = 1.0e-12
MAX_FLOAT = np.finfo(np.float64).max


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


# ============================================================
# OUTILS NUMÉRIQUES
# ============================================================

def _safe_exp(value: float) -> float | None:
    """
    Calcule exp(value) sans produire de valeur infinie.

    None indique que le résultat est hors de la plage
    représentable en float64.
    """

    if not np.isfinite(value):
        return None

    if value > np.log(MAX_FLOAT):
        return None

    result = float(np.exp(value))

    if not np.isfinite(result):
        return None

    return result


def _validate_strength(strength: float) -> float:
    value = float(strength)

    if not np.isfinite(value) or value < 0.0:
        raise ValueError(
            "La force de couplage doit être finie et positive ou nulle."
        )

    return value


def _validate_layer_dimensions(
    layers: tuple[LayerMetric, ...],
) -> tuple[int, ...]:

    if len(layers) == 0:
        raise ValueError(
            "Au moins une strate est nécessaire."
        )

    dimensions = []

    for layer in layers:

        dimension = layer.dimension

        if not isinstance(dimension, (int, np.integer)):
            raise ValueError(
                f"Dimension invalide pour la strate {layer.name}."
            )

        if dimension <= 0:
            raise ValueError(
                f"Dimension non positive pour la strate {layer.name}."
            )

        expected_shape = (
            dimension,
            dimension,
        )

        metric = np.asarray(
            layer.normalized_metric,
            dtype=np.float64,
        )

        cholesky = np.asarray(
            layer.cholesky,
            dtype=np.float64,
        )

        if metric.shape != expected_shape:
            raise ValueError(
                f"Forme de métrique invalide pour {layer.name}."
            )

        if cholesky.shape != expected_shape:
            raise ValueError(
                f"Forme de Cholesky invalide pour {layer.name}."
            )

        if not np.all(np.isfinite(metric)):
            raise ValueError(
                f"Métrique non finie pour {layer.name}."
            )

        if not np.all(np.isfinite(cholesky)):
            raise ValueError(
                f"Cholesky non finie pour {layer.name}."
            )

        if not np.allclose(
            metric,
            metric.T,
            atol=MATRIX_ATOL,
            rtol=0.0,
        ):
            raise ValueError(
                f"Métrique non symétrique pour {layer.name}."
            )

        if not np.allclose(
            cholesky @ cholesky.T,
            metric,
            atol=1.0e-10,
            rtol=1.0e-10,
        ):
            raise ValueError(
                f"Factorisation de Cholesky incohérente pour {layer.name}."
            )

        dimensions.append(int(dimension))

    return tuple(dimensions)


# ============================================================
# 1. TOPOLOGIES
# ============================================================

def build_topology(
    number_of_layers: int,
    topology: str,
    weight: float = 0.06,
) -> np.ndarray:
    """
    Construit une matrice symétrique de couplages.

    Topologies :
    - chain
    - star
    - cycle
    - complete

    Les coefficients sont non négatifs.
    """

    if not isinstance(number_of_layers, (int, np.integer)):
        raise TypeError(
            "Le nombre de strates doit être un entier."
        )

    if number_of_layers < 2:
        raise ValueError(
            "Il faut au moins deux strates."
        )

    weight = float(weight)

    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError(
            "Le poids doit être fini et positif ou nul."
        )

    if topology not in (
        "chain",
        "star",
        "cycle",
        "complete",
    ):
        raise ValueError(
            f"Topologie inconnue : {topology}"
        )

    if topology == "cycle" and number_of_layers < 3:
        raise ValueError(
            "Un cycle simple nécessite au moins trois strates."
        )

    matrix = np.zeros(
        (number_of_layers, number_of_layers),
        dtype=np.float64,
    )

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
        edges.append(
            (0, number_of_layers - 1)
        )

    else:
        edges = [
            (i, j)
            for i in range(number_of_layers)
            for j in range(i + 1, number_of_layers)
        ]

    for i, j in edges:
        matrix[i, j] = weight
        matrix[j, i] = weight

    return matrix


# ============================================================
# 2. VALIDATION DES MATRICES DE COUPLAGE
# ============================================================

def _validate_coupling_matrix(
    coupling_matrix: np.ndarray,
    number_of_layers: int,
) -> np.ndarray:

    matrix = np.asarray(
        coupling_matrix,
        dtype=np.float64,
    )

    expected_shape = (
        number_of_layers,
        number_of_layers,
    )

    if matrix.shape != expected_shape:
        raise ValueError(
            f"Dimensions de couplage invalides : "
            f"{matrix.shape}, attendu {expected_shape}."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Valeurs de couplage non finies."
        )

    if not np.allclose(
        matrix,
        matrix.T,
        atol=MATRIX_ATOL,
        rtol=0.0,
    ):
        raise ValueError(
            "La matrice de couplage doit être symétrique."
        )

    if not np.allclose(
        np.diag(matrix),
        0.0,
        atol=MATRIX_ATOL,
        rtol=0.0,
    ):
        raise ValueError(
            "La diagonale de couplage doit être nulle."
        )

    if np.any(matrix < 0.0):
        raise ValueError(
            "Les coefficients de couplage doivent être positifs ou nuls."
        )

    return matrix


# ============================================================
# 3. ORIENTATIONS DES BLOCS CROISÉS
# ============================================================

def build_orientation(
    dimension_i: int,
    dimension_j: int,
    orientation: str,
    seed: int,
) -> np.ndarray:
    """
    Construit une matrice d'orientation de norme spectrale 1.

    L'orientation peut contenir des valeurs négatives.
    Ces signes décrivent la structure du bloc croisé,
    et non un coefficient de couplage négatif.
    """

    if not isinstance(dimension_i, (int, np.integer)):
        raise TypeError("dimension_i doit être un entier.")

    if not isinstance(dimension_j, (int, np.integer)):
        raise TypeError("dimension_j doit être un entier.")

    if dimension_i < 1 or dimension_j < 1:
        raise ValueError(
            "Dimensions invalides."
        )

    if not isinstance(seed, (int, np.integer)):
        raise TypeError(
            "La graine aléatoire doit être un entier."
        )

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

        rng = np.random.default_rng(int(seed))

        q = rng.normal(
            size=(dimension_i, dimension_j)
        )

    else:
        raise ValueError(
            f"Orientation inconnue : {orientation}"
        )

    spectral_norm = float(
        np.linalg.norm(q, ord=2)
    )

    if not np.isfinite(spectral_norm) or spectral_norm <= 0.0:
        raise ValueError(
            "Orientation dégénérée ou non finie."
        )

    normalized = q / spectral_norm

    if not np.all(np.isfinite(normalized)):
        raise ValueError(
            "Orientation normalisée non finie."
        )

    return normalized


# ============================================================
# 4. ASSEMBLAGE DE LA MÉTRIQUE GLOBALE
# ============================================================

def assemble_metric(
    layers: tuple[LayerMetric, ...],
    coupling_matrix: np.ndarray,
    strength: float,
    orientation: str = "aligned",
    seed: int = 42,
) -> np.ndarray:
    """
    Assemble la métrique globale par blocs.

    Blocs diagonaux :
        G_ii = G_i

    Blocs croisés :
        G_ij = s * kappa_ij * L_i Q_ij L_j.T

    avec :
        s >= 0
        kappa_ij >= 0
        ||Q_ij||_2 = 1

    Le bloc opposé est défini par transposition.
    """

    strength = _validate_strength(strength)

    dimensions = _validate_layer_dimensions(layers)

    number_of_layers = len(layers)

    coupling = _validate_coupling_matrix(
        coupling_matrix,
        number_of_layers,
    )

    offsets = np.cumsum(
        [0] + list(dimensions)
    )

    total_dimension = int(offsets[-1])

    metric = np.zeros(
        (total_dimension, total_dimension),
        dtype=np.float64,
    )

    # Blocs diagonaux.
    for i, layer in enumerate(layers):

        start = offsets[i]
        end = offsets[i + 1]

        metric[start:end, start:end] = (
            layer.normalized_metric
        )

    # Blocs croisés.
    for i in range(number_of_layers):

        for j in range(i + 1, number_of_layers):

            kappa = float(coupling[i, j])

            if kappa == 0.0 or strength == 0.0:
                continue

            q = build_orientation(
                dimensions[i],
                dimensions[j],
                orientation,
                int(seed) + 1009 * i + 9176 * j,
            )

            cross_block = (
                strength
                * kappa
                * layers[i].cholesky
                @ q
                @ layers[j].cholesky.T
            )

            if not np.all(np.isfinite(cross_block)):
                raise ValueError(
                    "Bloc croisé non fini."
                )

            start_i = offsets[i]
            end_i = offsets[i + 1]

            start_j = offsets[j]
            end_j = offsets[j + 1]

            metric[start_i:end_i, start_j:end_j] = (
                cross_block
            )

            metric[start_j:end_j, start_i:end_i] = (
                cross_block.T
            )

    if not np.all(np.isfinite(metric)):
        raise ValueError(
            "La métrique globale contient des valeurs non finies."
        )

    return 0.5 * (
        metric + metric.T
    )


# ============================================================
# 5. ÉVALUATION GÉOMÉTRIQUE
# ============================================================

def evaluate_metric(
    metric: np.ndarray,
    uncoupled_logdet: float,
) -> Evaluation:
    """
    Évalue la définie-positivité et les grandeurs dérivées.

    Le volume est calculé par :

        V = exp(0.5 * log(det(G)))

    Le ratio est calculé relativement au bloc diagonal.
    """

    matrix = np.asarray(
        metric,
        dtype=np.float64,
    )

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            "La métrique globale doit être carrée."
        )

    if matrix.shape[0] == 0:
        raise ValueError(
            "La métrique globale ne peut pas être vide."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "La métrique globale contient des valeurs non finies."
        )

    if not np.allclose(
        matrix,
        matrix.T,
        atol=MATRIX_ATOL,
        rtol=0.0,
    ):
        raise ValueError(
            "La métrique globale doit être symétrique."
        )

    if not np.isfinite(uncoupled_logdet):
        raise ValueError(
            "Le log-déterminant de référence doit être fini."
        )

    matrix = 0.5 * (
        matrix + matrix.T
    )

    try:
        eigenvalues = np.linalg.eigvalsh(matrix)

    except np.linalg.LinAlgError:
        return Evaluation(
            False,
            float("nan"),
            None,
            None,
            None,
        )

    if not np.all(np.isfinite(eigenvalues)):
        return Evaluation(
            False,
            float("nan"),
            None,
            None,
            None,
        )

    minimum = float(
        np.min(eigenvalues)
    )

    try:
        np.linalg.cholesky(matrix)

    except np.linalg.LinAlgError:
        return Evaluation(
            False,
            minimum,
            None,
            None,
            None,
        )

    sign, logdet = np.linalg.slogdet(matrix)

    if sign <= 0.0 or not np.isfinite(logdet):
        return Evaluation(
            False,
            minimum,
            None,
            None,
            None,
        )

    logdet = float(logdet)

    volume = _safe_exp(
        0.5 * logdet
    )

    ratio = _safe_exp(
        0.5 * (
            logdet - uncoupled_logdet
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


# ============================================================
# 6. SEUIL DE DÉFINIE-POSITIVITÉ
# ============================================================

def find_maximum_positive_strength(
    layers: tuple[LayerMetric, ...],
    coupling_matrix: np.ndarray,
    uncoupled_logdet: float,
    orientation: str,
    seed: int = 42,
) -> float:
    """
    Recherche numérique du seuil de définie-positivité.

    La trajectoire est affine :

        G(s) = G(0) + s C

    Comme G(0) est définie positive et que le cône SPD
    est convexe, l'intersection avec cette trajectoire
    forme un intervalle contenant s = 0.

    Si aucune perte de définie-positivité n'est détectée
    dans la plage explorée, la dernière valeur testée
    est retournée comme borne inférieure exploratoire.
    """

    low = 0.0
    high = 1.0

    bracket_found = False

    # Recherche d'une borne supérieure non SPD.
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
            bracket_found = True
            break

        low = high

        if high > MAX_FLOAT / 2.0:
            break

        high *= 2.0

    if not bracket_found:
        return float(low)

    # Raffinement du seuil.
    for _ in range(60):

        middle = low + 0.5 * (high - low)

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


# ============================================================
# 7. AUDIT DE SENSIBILITÉ
# ============================================================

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
                    topology=topology,
                    orientation=orientation,
                    evaluation=evaluation,
                    maximum_positive_strength=threshold,
                )
            )

    return tuple(records)


# ============================================================
# 8. DYNAMIQUE PERSISTANCE / ADAPTATION
# ============================================================

def run_temporal_scenarios(
    layers: tuple[LayerMetric, ...],
    uncoupled_logdet: float,
) -> tuple[TemporalRecord, ...]:
    """
    Simule quatre trajectoires synthétiques.

    La composante persistante reste constante.

    La composante adaptative est modulée par lambda(t).
    """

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

            scale = float(scale)

            if not np.isfinite(scale) or scale < 0.0:
                raise ValueError(
                    f"Échelle adaptative invalide : {scenario}."
                )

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
                    scenario=scenario,
                    step=step,
                    adaptive_scale=scale,
                    evaluation=evaluation,
                )
            )

    return tuple(records)


# ============================================================
# 9. AUDIT COMPLET
# ============================================================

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
        sensitivity=sensitivity,
        temporal=temporal,
    )


# ============================================================
# 10. RAPPORT
# ============================================================

def print_stability_report() -> StabilityAudit:

    audit = run_stability_audit()

    print("=" * 76)
    print(
        "BIOFIELD MODEL — AUDIT DE STABILITÉ TEMPORELLE"
    )
    print("=" * 76)

    print(
        "\n1. SENSIBILITÉ AUX TOPOLOGIES ET ORIENTATIONS"
    )

    print(
        f"{'Topologie':<12} "
        f"{'Orientation':<14} "
        f"{'SPD':<6} "
        f"{'Lambda min':<14} "
        f"{'Ratio volume':<14} "
        f"{'Seuil SPD':<12}"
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

    print(
        "\n2. DYNAMIQUE PERSISTANCE / ADAPTATION"
    )

    print(
        f"{'Scénario':<32} "
        f"{'Pas':<5} "
        f"{'Adaptation':<12} "
        f"{'SPD':<6} "
        f"{'Lambda min':<14} "
        f"{'Ratio volume':<14}"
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

    print(
        "\n3. PORTÉE DE L'AUDIT"
    )

    print(
        "- Les cinq strates proviennent du modèle existant."
    )
    print(
        "- Les couplages sont des paramètres synthétiques."
    )
    print(
        "- Les orientations sont normalisées en norme spectrale."
    )
    print(
        "- Les volumes sont adimensionnels et normalisés."
    )
    print(
        "- Les scénarios temporels ne sont pas des données cérébrales."
    )
    print(
        "- La persistance représente une hypothèse structurelle."
    )
    print(
        "- Aucun mécanisme neuronal n'est identifié directement."
    )
    print(
        "- Les seuils SPD sont des estimations numériques."
    )

    print("\nAudit terminé.")
    print("=" * 76)

    return audit


# ============================================================
# 11. TESTS UNITAIRES
# ============================================================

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
                np.allclose(
                    matrix,
                    matrix.T,
                )
            )

            self.assertTrue(
                np.allclose(
                    np.diag(matrix),
                    0.0,
                )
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

        q1 = build_orientation(
            3,
            2,
            "random",
            42,
        )

        q2 = build_orientation(
            3,
            2,
            "random",
            42,
        )

        self.assertTrue(
            np.array_equal(q1, q2)
        )

    def test_uncoupled_ratio_is_one(self):

        matrix = np.zeros(
            (
                len(self.layers),
                len(self.layers),
            )
        )

        result = evaluate_configuration(
            self.layers,
            matrix,
            1.0,
            self.logdet,
            "aligned",
        )

        self.assertTrue(
            result.positive_definite
        )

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
            np.allclose(
                metric,
                metric.T,
            )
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

        self.assertTrue(
            result.positive_definite
        )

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

        self.assertEqual(
            len(stable),
            5,
        )

        self.assertTrue(
            all(value is not None for value in stable)
        )

        self.assertTrue(
            np.allclose(
                stable,
                stable[0],
            )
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

        self.assertEqual(
            len(values),
            5,
        )

        self.assertAlmostEqual(
            values[0],
            values[-1],
            places=12,
        )

    def test_full_audit_dimensions(self):

        audit = run_stability_audit()

        self.assertEqual(
            len(audit.sensitivity),
            12,
        )

        self.assertEqual(
            len(audit.temporal),
            20,
        )

    def test_negative_coupling_is_rejected(self):

        matrix = build_topology(
            len(self.layers),
            "chain",
        )

        matrix[0, 1] = -0.1
        matrix[1, 0] = -0.1

        with self.assertRaises(ValueError):

            assemble_metric(
                self.layers,
                matrix,
                1.0,
            )

    def test_invalid_topology_is_rejected(self):

        with self.assertRaises(ValueError):

            build_topology(
                len(self.layers),
                "unknown",
            )

    def test_invalid_orientation_is_rejected(self):

        with self.assertRaises(ValueError):

            build_orientation(
                3,
                2,
                "unknown",
                42,
            )

    def test_negative_strength_is_rejected(self):

        matrix = build_topology(
            len(self.layers),
            "chain",
        )

        with self.assertRaises(ValueError):

            assemble_metric(
                self.layers,
                matrix,
                -0.5,
            )


if __name__ == "__main__":

    print_stability_report()

    print("\nTESTS UNITAIRES")

    unittest.main(
        argv=["biofield_temporal_stability_audit"],
        exit=False,
        verbosity=2,
    )
