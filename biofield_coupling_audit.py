cat > biofield_coupling_audit.py <<'PY'
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import unittest

import numpy as np

from biofield_multilayer import build_five_layer_demo


# ============================================================
# BIOFIELD MODEL — AUDIT DES COUPLAGES GÉOMÉTRIQUES
# ============================================================
#
# Cinq strates :
# 1. Physiologique
# 2. Magnétique
# 3. Configurationnelle
# 4. Probabiliste
# 5. Enfouissement
#
# Objectifs :
# - Construire une métrique représentative par strate.
# - Normaliser les métriques locales.
# - Construire une métrique globale par blocs.
# - Introduire des couplages inter-strates.
# - Vérifier la définie-positivité.
# - Mesurer les variations du déterminant et du volume.
# - Estimer la limite numérique de définie-positivité.
#
# Limites :
# Les couplages sont synthétiques.
# Les métriques sont normalisées et adimensionnelles.
# Le volume global n'est pas un volume physiologique.
# ============================================================


@dataclass(frozen=True)
class LayerMetric:
    name: str
    dimension: int
    normalized_metric: np.ndarray
    cholesky: np.ndarray
    probability_weighted_trace: float


@dataclass(frozen=True)
class CouplingResult:
    strength: float
    positive_definite: bool
    minimum_eigenvalue: float
    log_determinant: float | None
    normalized_volume: float | None
    volume_ratio: float | None


@dataclass(frozen=True)
class CouplingAudit:
    layers: tuple[LayerMetric, ...]
    coupling_matrix: np.ndarray
    uncoupled_log_determinant: float
    uncoupled_volume: float
    results: tuple[CouplingResult, ...]
    maximum_positive_strength: float


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.array(array, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


# ============================================================
# 1. EXTRACTION DES MÉTRIQUES LOCALES
# ============================================================

def _weighted_layer_metric(
    manifold,
    state,
) -> LayerMetric:
    """
    Construit une métrique représentative pondérée
    par la distribution observée de la strate.

    Normalisation :
        G_normalized = G / (trace(G) / dimension)

    La trace de la métrique normalisée est égale
    à la dimension de la strate.
    """

    # StateDistribution conserve les probabilités dans self.p.
    probabilities = np.asarray(
        state.p,
        dtype=np.float64,
    )

    metrics = np.asarray(
        manifold.metrics,
        dtype=np.float64,
    )

    if metrics.ndim != 3:
        raise ValueError(
            "Les métriques locales doivent être tridimensionnelles."
        )

    number_of_cells, dimension, dimension_2 = metrics.shape

    if dimension != dimension_2:
        raise ValueError("Les métriques doivent être carrées.")

    if probabilities.shape != (number_of_cells,):
        raise ValueError(
            "La distribution et les métriques "
            "n'ont pas le même nombre de cellules."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilités non finies.")

    if np.any(probabilities < 0.0):
        raise ValueError("Probabilités négatives.")

    if not np.isclose(
        np.sum(probabilities),
        1.0,
        atol=1.0e-10,
        rtol=0.0,
    ):
        raise ValueError("La distribution doit être normalisée.")

    representative = np.einsum(
        "n,nij->ij",
        probabilities,
        metrics,
    )

    representative = 0.5 * (
        representative + representative.T
    )

    trace = float(np.trace(representative))

    if not np.isfinite(trace) or trace <= 0.0:
        raise ValueError("Trace métrique invalide.")

    normalized = representative / (trace / dimension)

    try:
        cholesky = np.linalg.cholesky(normalized)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            f"La métrique représentative de "
            f"{manifold.manifold_id} n'est pas SPD."
        ) from error

    return LayerMetric(
        name=manifold.manifold_id,
        dimension=dimension,
        normalized_metric=_readonly(normalized),
        cholesky=_readonly(cholesky),
        probability_weighted_trace=trace,
    )


def _build_layers() -> tuple[LayerMetric, ...]:
    demo = build_five_layer_demo()

    if len(demo.manifolds) != len(demo.states_observed):
        raise ValueError(
            "Le nombre de strates et de distributions diffère."
        )

    return tuple(
        _weighted_layer_metric(manifold, state)
        for manifold, state in zip(
            demo.manifolds,
            demo.states_observed,
        )
    )


# ============================================================
# 2. MATRICE DES COUPLAGES
# ============================================================

def _default_coupling_matrix(
    number_of_layers: int,
) -> np.ndarray:
    """
    Matrice symétrique de couplages exploratoires.

    Couplages entre strates voisines : 0.12
    Couplages entre strates séparées de deux rangs : 0.04

    Ces coefficients ne sont pas des mesures empiriques.
    """

    matrix = np.zeros(
        (number_of_layers, number_of_layers),
        dtype=np.float64,
    )

    for index in range(number_of_layers - 1):
        matrix[index, index + 1] = 0.12
        matrix[index + 1, index] = 0.12

    for index in range(number_of_layers - 2):
        matrix[index, index + 2] = 0.04
        matrix[index + 2, index] = 0.04

    return matrix


# ============================================================
# 3. ASSEMBLAGE DE LA MÉTRIQUE GLOBALE
# ============================================================

def _assemble_global_metric(
    layers: Sequence[LayerMetric],
    coupling_matrix: np.ndarray,
    strength: float,
) -> np.ndarray:
    """
    Assemble la métrique globale :

        G_global = L R L.T

    avec des blocs diagonaux locaux normalisés
    et des blocs croisés contrôlés.

    Chaque bloc croisé :

        C_ij = strength * kappa_ij * L_i Q_ij L_j.T

    Q_ij est une matrice rectangulaire de norme spectrale 1.
    """

    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError(
            "La force de couplage doit être positive."
        )

    number_of_layers = len(layers)

    if coupling_matrix.shape != (
        number_of_layers,
        number_of_layers,
    ):
        raise ValueError(
            "Matrice de couplage de forme invalide."
        )

    if not np.all(np.isfinite(coupling_matrix)):
        raise ValueError(
            "Coefficients de couplage non finis."
        )

    if not np.allclose(
        coupling_matrix,
        coupling_matrix.T,
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise ValueError(
            "La matrice de couplage doit être symétrique."
        )

    if not np.allclose(
        np.diag(coupling_matrix),
        0.0,
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise ValueError(
            "La diagonale des couplages doit être nulle."
        )

    dimensions = [
        layer.dimension for layer in layers
    ]

    offsets = np.cumsum([0] + dimensions)
    total_dimension = int(offsets[-1])

    global_metric = np.zeros(
        (total_dimension, total_dimension),
        dtype=np.float64,
    )

    # Blocs diagonaux.
    for i, layer in enumerate(layers):
        start_i = offsets[i]
        end_i = offsets[i + 1]

        global_metric[
            start_i:end_i,
            start_i:end_i,
        ] = layer.normalized_metric

    # Blocs croisés.
    for i in range(number_of_layers):
        start_i = offsets[i]
        end_i = offsets[i + 1]

        for j in range(i + 1, number_of_layers):
            kappa = float(coupling_matrix[i, j])

            if kappa == 0.0 or strength == 0.0:
                continue

            start_j = offsets[j]
            end_j = offsets[j + 1]

            dimension_i = layers[i].dimension
            dimension_j = layers[j].dimension

            q = np.ones(
                (dimension_i, dimension_j),
                dtype=np.float64,
            ) / np.sqrt(
                dimension_i * dimension_j
            )

            cross_block = (
                strength
                * kappa
                * layers[i].cholesky
                @ q
                @ layers[j].cholesky.T
            )

            global_metric[
                start_i:end_i,
                start_j:end_j,
            ] = cross_block

            global_metric[
                start_j:end_j,
                start_i:end_i,
            ] = cross_block.T

    return global_metric


# ============================================================
# 4. ÉVALUATION DU VOLUME GLOBAL
# ============================================================

def _evaluate_strength(
    layers: Sequence[LayerMetric],
    coupling_matrix: np.ndarray,
    strength: float,
    uncoupled_log_determinant: float,
) -> CouplingResult:

    metric = _assemble_global_metric(
        layers,
        coupling_matrix,
        strength,
    )

    metric = 0.5 * (metric + metric.T)

    eigenvalues = np.linalg.eigvalsh(metric)

    minimum_eigenvalue = float(
        np.min(eigenvalues)
    )

    try:
        np.linalg.cholesky(metric)
        positive_definite = True
    except np.linalg.LinAlgError:
        positive_definite = False

    if not positive_definite:
        return CouplingResult(
            strength=float(strength),
            positive_definite=False,
            minimum_eigenvalue=minimum_eigenvalue,
            log_determinant=None,
            normalized_volume=None,
            volume_ratio=None,
        )

    sign, log_determinant = np.linalg.slogdet(metric)

    if sign <= 0.0 or not np.isfinite(log_determinant):
        return CouplingResult(
            strength=float(strength),
            positive_definite=False,
            minimum_eigenvalue=minimum_eigenvalue,
            log_determinant=None,
            normalized_volume=None,
            volume_ratio=None,
        )

    log_determinant = float(log_determinant)

    volume = float(
        np.exp(0.5 * log_determinant)
    )

    ratio = float(
        np.exp(
            0.5 * (
                log_determinant
                - uncoupled_log_determinant
            )
        )
    )

    return CouplingResult(
        strength=float(strength),
        positive_definite=True,
        minimum_eigenvalue=minimum_eigenvalue,
        log_determinant=log_determinant,
        normalized_volume=volume,
        volume_ratio=ratio,
    )


def _uncoupled_log_determinant(
    layers: Sequence[LayerMetric],
) -> float:
    """
    Log-déterminant du bloc diagonal :

        log(det(G)) = somme_i log(det(G_i))
    """

    total = 0.0

    for layer in layers:
        sign, logdet = np.linalg.slogdet(
            layer.normalized_metric
        )

        if sign <= 0.0 or not np.isfinite(logdet):
            raise ValueError(
                f"Déterminant local invalide : {layer.name}."
            )

        total += float(logdet)

    return total


# ============================================================
# 5. SEUIL DE DÉFINIE-POSITIVITÉ
# ============================================================

def _find_maximum_positive_strength(
    layers: Sequence[LayerMetric],
    coupling_matrix: np.ndarray,
    uncoupled_logdet: float,
) -> float:
    """
    Recherche par dichotomie la limite numérique
    de définie-positivité.

    Le résultat est une approximation numérique,
    et non une borne analytique universelle.
    """

    low = 0.0
    high = 1.0

    for _ in range(60):
        result = _evaluate_strength(
            layers,
            coupling_matrix,
            high,
            uncoupled_logdet,
        )

        if not result.positive_definite:
            break

        low = high
        high *= 2.0

    else:
        return float(low)

    for _ in range(70):
        middle = 0.5 * (low + high)

        result = _evaluate_strength(
            layers,
            coupling_matrix,
            middle,
            uncoupled_logdet,
        )

        if result.positive_definite:
            low = middle
        else:
            high = middle

    return float(low)


# ============================================================
# 6. AUDIT COMPLET
# ============================================================

def run_coupling_audit() -> CouplingAudit:

    layers = _build_layers()

    coupling_matrix = _default_coupling_matrix(
        len(layers)
    )

    uncoupled_logdet = _uncoupled_log_determinant(
        layers
    )

    uncoupled_volume = float(
        np.exp(0.5 * uncoupled_logdet)
    )

    strengths = (
        0.0,
        0.25,
        0.50,
        0.75,
        1.0,
    )

    results = tuple(
        _evaluate_strength(
            layers,
            coupling_matrix,
            strength,
            uncoupled_logdet,
        )
        for strength in strengths
    )

    maximum_strength = _find_maximum_positive_strength(
        layers,
        coupling_matrix,
        uncoupled_logdet,
    )

    return CouplingAudit(
        layers=layers,
        coupling_matrix=_readonly(coupling_matrix),
        uncoupled_log_determinant=uncoupled_logdet,
        uncoupled_volume=uncoupled_volume,
        results=results,
        maximum_positive_strength=maximum_strength,
    )


# ============================================================
# 7. RAPPORT
# ============================================================

def print_coupling_report() -> CouplingAudit:

    audit = run_coupling_audit()

    print("=" * 68)
    print(
        "BIOFIELD MODEL — AUDIT DES COUPLAGES GÉOMÉTRIQUES"
    )
    print("=" * 68)

    print("\n1. STRATES ET MÉTRIQUES NORMALISÉES")

    for layer in audit.layers:
        print(
            f"- {layer.name:18s} "
            f"dimension={layer.dimension} "
            f"trace_initiale="
            f"{layer.probability_weighted_trace:.8f}"
        )

    total_dimension = sum(
        layer.dimension
        for layer in audit.layers
    )

    print(
        f"\nDimension totale : {total_dimension}"
    )

    print(
        "\n2. MATRICE DES COUPLAGES EXPLORATOIRES"
    )
    print(audit.coupling_matrix)

    print(
        "\n3. RÉFÉRENCE SANS COUPLAGE"
    )

    print(
        "Log-déterminant : "
        f"{audit.uncoupled_log_determinant:.12f}"
    )

    print(
        "Volume normalisé : "
        f"{audit.uncoupled_volume:.12f}"
    )

    print(
        "\n4. ÉVOLUTION AVEC LE COUPLAGE"
    )

    print(
        f"{'Force':>10s} "
        f"{'SPD':>8s} "
        f"{'lambda_min':>16s} "
        f"{'Volume':>16s} "
        f"{'Ratio':>14s}"
    )

    for result in audit.results:

        volume_text = (
            f"{result.normalized_volume:.10f}"
            if result.normalized_volume is not None
            else "non défini"
        )

        ratio_text = (
            f"{result.volume_ratio:.10f}"
            if result.volume_ratio is not None
            else "non défini"
        )

        print(
            f"{result.strength:10.4f} "
            f"{str(result.positive_definite):>8s} "
            f"{result.minimum_eigenvalue:16.8e} "
            f"{volume_text:>16s} "
            f"{ratio_text:>14s}"
        )

    print(
        "\n5. LIMITE NUMÉRIQUE DE DÉFINIE-POSITIVITÉ"
    )

    print(
        "Force maximale approximative : "
        f"{audit.maximum_positive_strength:.10f}"
    )

    print(
        "\n6. PORTÉE DU RÉSULTAT"
    )

    print(
        "- La métrique globale est une construction exploratoire."
    )
    print(
        "- Les blocs croisés sont des paramètres synthétiques."
    )
    print(
        "- Les volumes sont adimensionnels et normalisés."
    )
    print(
        "- Aucune unité physiologique globale n'est établie."
    )
    print(
        "- Aucune interaction physique n'est déduite de cet audit."
    )

    print("\nAudit terminé.")
    print("=" * 68)

    return audit


# ============================================================
# 8. TESTS UNITAIRES
# ============================================================

class TestGeometricCouplingAudit(unittest.TestCase):

    def test_five_layers_are_loaded(self):
        layers = _build_layers()

        self.assertEqual(len(layers), 5)

        self.assertEqual(
            [layer.dimension for layer in layers],
            [3, 3, 2, 1, 1],
        )

    def test_normalized_metrics_are_spd(self):
        for layer in _build_layers():

            np.testing.assert_allclose(
                np.trace(layer.normalized_metric),
                float(layer.dimension),
                atol=1.0e-10,
            )

            np.linalg.cholesky(
                layer.normalized_metric
            )

    def test_uncoupled_metric_is_spd(self):
        layers = _build_layers()

        coupling = _default_coupling_matrix(
            len(layers)
        )

        metric = _assemble_global_metric(
            layers,
            coupling,
            0.0,
        )

        np.linalg.cholesky(metric)

    def test_uncoupled_volume_ratio_is_one(self):
        audit = run_coupling_audit()

        baseline = audit.results[0]

        self.assertTrue(
            baseline.positive_definite
        )

        self.assertAlmostEqual(
            baseline.volume_ratio,
            1.0,
            places=10,
        )

    def test_default_coupling_is_spd(self):
        audit = run_coupling_audit()

        result = audit.results[-1]

        self.assertTrue(
            result.positive_definite
        )

        self.assertGreater(
            result.minimum_eigenvalue,
            0.0,
        )

    def test_global_metric_is_symmetric(self):
        layers = _build_layers()

        coupling = _default_coupling_matrix(
            len(layers)
        )

        metric = _assemble_global_metric(
            layers,
            coupling,
            1.0,
        )

        np.testing.assert_allclose(
            metric,
            metric.T,
            atol=1.0e-12,
            rtol=0.0,
        )

    def test_coupling_threshold_is_positive(self):
        audit = run_coupling_audit()

        self.assertGreater(
            audit.maximum_positive_strength,
            0.0,
        )

    def test_invalid_negative_strength_is_rejected(self):
        layers = _build_layers()

        coupling = _default_coupling_matrix(
            len(layers)
        )

        with self.assertRaises(ValueError):
            _assemble_global_metric(
                layers,
                coupling,
                -0.1,
            )


if __name__ == "__main__":
    print_coupling_report()

    print("\nTESTS UNITAIRES")

    unittest.main(
        argv=["biofield_coupling_audit"],
        exit=False,
    )
PY
