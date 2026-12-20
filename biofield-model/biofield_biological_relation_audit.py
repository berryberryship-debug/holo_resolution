
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
AUDIT DE RELATION BIOLOGIQUE — VERSION 2

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Objectif
--------
Évaluer une association statistique entre des signaux physiologiques
multivariés et un signal biologique de référence.

Chaîne opérationnelle :
signaux physiologiques
    -> fenêtres temporelles
    -> corrélations avec la référence
    -> contributions informationnelles exploratoires
    -> volume perceptif effectif
    -> association statistique
    -> test nul par décalage circulaire

Formules :
    phi_k = r_k²
    p_k = phi_k / sum(phi_j)
    V_P = 1 / sum(p_k² / DeltaV_k)

Les contributions phi_k sont des indices de couplage.
Elles ne sont pas des valeurs de Shapley.

La relation étudiée est une association statistique.
Elle ne démontre ni causalité, ni mécanisme biologique,
ni mesure directe de la conscience.

Données de démonstration : synthétiques.
Dépendances : bibliothèque standard Python uniquement.
"""

from __future__ import annotations

import math
import random
import unittest

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# PARAMÈTRES
# ---------------------------------------------------------------------------

EPSILON = 1e-12
DEFAULT_WINDOW_SIZE = 100
DEFAULT_CELL_VOLUME = 1.0
DEFAULT_PERMUTATIONS = 1999
DEFAULT_BOOTSTRAPS = 2000
DEFAULT_SEED = 20261220


# ---------------------------------------------------------------------------
# EXCEPTIONS
# ---------------------------------------------------------------------------

class BiologicalRelationError(ValueError):
    """Erreur générale de l'audit biologique."""


class InvalidSignalError(BiologicalRelationError):
    """Signal invalide ou dimensions incohérentes."""


class InsufficientWindowsError(BiologicalRelationError):
    """Nombre insuffisant de fenêtres estimables."""


class NonEstimableVolumeError(BiologicalRelationError):
    """Volume perceptif non estimable."""


class ZeroVarianceError(BiologicalRelationError):
    """Une corrélation est impossible car une série a une variance nulle."""

    def __init__(self, variable: str):
        self.variable = variable
        super().__init__(
            f"Corrélation non estimable : variance nulle pour {variable}."
        )


# ---------------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------------

def validate_vector(
    values: Sequence[float],
    name: str,
    minimum_length: int = 2,
) -> List[float]:

    if len(values) < minimum_length:
        raise InvalidSignalError(
            f"{name}: longueur minimale = {minimum_length}."
        )

    result = []

    for index, value in enumerate(values):

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise InvalidSignalError(
                f"{name}[{index}] n'est pas numérique."
            )

        if not math.isfinite(number):
            raise InvalidSignalError(
                f"{name}[{index}] n'est pas fini."
            )

        result.append(number)

    return result


def validate_signals(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
) -> Tuple[List[List[float]], List[float]]:

    if not signals:
        raise InvalidSignalError(
            "Au moins un signal physiologique est requis."
        )

    reference_values = validate_vector(
        reference,
        "reference",
    )

    validated = []

    for index, signal in enumerate(signals):

        values = validate_vector(
            signal,
            f"signal_{index}",
        )

        if len(values) != len(reference_values):
            raise InvalidSignalError(
                "Les signaux doivent avoir la même longueur."
            )

        validated.append(values)

    return validated, reference_values


# ---------------------------------------------------------------------------
# STATISTIQUES ÉLÉMENTAIRES
# ---------------------------------------------------------------------------

def mean(values: Sequence[float]) -> float:

    if not values:
        raise BiologicalRelationError(
            "Impossible de calculer une moyenne vide."
        )

    return math.fsum(values) / len(values)


def variance(values: Sequence[float]) -> float:

    center = mean(values)

    return math.fsum(
        (value - center) ** 2
        for value in values
    ) / len(values)


def rms(values: Sequence[float]) -> float:

    if not values:
        raise BiologicalRelationError(
            "Impossible de calculer une RMS vide."
        )

    return math.sqrt(
        math.fsum(value * value for value in values)
        / len(values)
    )


def pearson_correlation(
    x: Sequence[float],
    y: Sequence[float],
    x_name: str = "x",
    y_name: str = "y",
) -> float:

    if len(x) != len(y):
        raise BiologicalRelationError(
            "Les vecteurs doivent avoir la même longueur."
        )

    if len(x) < 3:
        raise BiologicalRelationError(
            "Au moins trois observations sont nécessaires."
        )

    mx = mean(x)
    my = mean(y)

    dx = [value - mx for value in x]
    dy = [value - my for value in y]

    sx = math.fsum(value * value for value in dx)
    sy = math.fsum(value * value for value in dy)

    if sx <= EPSILON:
        raise ZeroVarianceError(x_name)

    if sy <= EPSILON:
        raise ZeroVarianceError(y_name)

    numerator = math.fsum(
        a * b for a, b in zip(dx, dy)
    )

    return numerator / math.sqrt(sx * sy)


# ---------------------------------------------------------------------------
# COUPLAGE PHYSIOLOGIQUE
# ---------------------------------------------------------------------------

def squared_correlation(
    signal: Sequence[float],
    reference: Sequence[float],
    signal_name: str = "signal",
) -> float:

    correlation = pearson_correlation(
        signal,
        reference,
        x_name=signal_name,
        y_name="reference",
    )

    result = correlation * correlation

    return min(1.0, max(0.0, result))


def compute_coupling_contributions(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
) -> List[float]:

    contributions = []

    for index, signal in enumerate(signals):

        contributions.append(
            squared_correlation(
                signal,
                reference,
                signal_name=f"signal_{index}",
            )
        )

    return contributions


# ---------------------------------------------------------------------------
# VOLUME PERCEPTIF OPÉRATIONNEL
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VolumeResult:

    volume: float
    probabilities: Tuple[float, ...]
    densities: Tuple[float, ...]
    contributions: Tuple[float, ...]


def compute_effective_volume(
    contributions: Sequence[float],
    cell_volumes: Sequence[float],
) -> VolumeResult:

    if len(contributions) != len(cell_volumes):
        raise NonEstimableVolumeError(
            "Contributions et volumes incompatibles."
        )

    if not contributions:
        raise NonEstimableVolumeError(
            "Aucune contribution disponible."
        )

    phi = []
    delta = []

    for value in contributions:

        value = float(value)

        if not math.isfinite(value) or value < 0:
            raise NonEstimableVolumeError(
                "Contribution négative ou non finie."
            )

        phi.append(value)

    for value in cell_volumes:

        value = float(value)

        if not math.isfinite(value) or value <= 0:
            raise NonEstimableVolumeError(
                "Chaque volume élémentaire doit être positif."
            )

        delta.append(value)

    total = math.fsum(phi)

    if total <= EPSILON:
        raise NonEstimableVolumeError(
            "Information de couplage nulle."
        )

    probabilities = [
        value / total for value in phi
    ]

    denominator = math.fsum(
        probability * probability / volume
        for probability, volume in zip(
            probabilities,
            delta,
        )
    )

    if denominator <= EPSILON:
        raise NonEstimableVolumeError(
            "Dénominateur du volume nul."
        )

    volume = 1.0 / denominator

    densities = [
        probability / cell_volume
        for probability, cell_volume in zip(
            probabilities,
            delta,
        )
    ]

    return VolumeResult(
        volume=volume,
        probabilities=tuple(probabilities),
        densities=tuple(densities),
        contributions=tuple(phi),
    )


# ---------------------------------------------------------------------------
# OBSERVATION TEMPORELLE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WindowObservation:

    index: int
    start: int
    end: int
    reference_rms: float
    total_coupling: float
    effective_volume: Optional[float]
    estimable: bool
    non_estimable_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# ANALYSE PAR FENÊTRES
# ---------------------------------------------------------------------------

def analyze_windows(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
    window_size: int = DEFAULT_WINDOW_SIZE,
    cell_volumes: Optional[Sequence[float]] = None,
) -> List[WindowObservation]:

    validated_signals, validated_reference = (
        validate_signals(signals, reference)
    )

    if window_size < 3:
        raise InvalidSignalError(
            "window_size doit être supérieur ou égal à 3."
        )

    channel_count = len(validated_signals)

    if cell_volumes is None:
        cell_volumes = [
            DEFAULT_CELL_VOLUME
            for _ in range(channel_count)
        ]

    if len(cell_volumes) != channel_count:
        raise InvalidSignalError(
            "Un volume élémentaire est requis par canal."
        )

    observations = []

    total_samples = len(validated_reference)

    window_index = 0

    for start in range(
        0,
        total_samples - window_size + 1,
        window_size,
    ):

        end = start + window_size

        reference_window = validated_reference[
            start:end
        ]

        signal_windows = [
            signal[start:end]
            for signal in validated_signals
        ]

        reference_amplitude = rms(reference_window)

        non_estimable_reason = None

        try:

            contributions = compute_coupling_contributions(
                signal_windows,
                reference_window,
            )

            total_coupling = math.fsum(contributions)

            volume_result = compute_effective_volume(
                contributions,
                cell_volumes,
            )

            volume = volume_result.volume
            estimable = True

        except ZeroVarianceError as exc:

            total_coupling = 0.0
            volume = None
            estimable = False
            non_estimable_reason = str(exc)

        except NonEstimableVolumeError as exc:

            total_coupling = 0.0
            volume = None
            estimable = False
            non_estimable_reason = str(exc)

        observations.append(
            WindowObservation(
                index=window_index,
                start=start,
                end=end,
                reference_rms=reference_amplitude,
                total_coupling=total_coupling,
                effective_volume=volume,
                estimable=estimable,
                non_estimable_reason=non_estimable_reason,
            )
        )

        window_index += 1

    return observations


# ---------------------------------------------------------------------------
# EXTRACTION DES OBSERVATIONS ESTIMABLES
# ---------------------------------------------------------------------------

def extract_estimable_pairs(
    observations: Sequence[WindowObservation],
) -> Tuple[List[float], List[float]]:

    volumes = []
    amplitudes = []

    for observation in observations:

        if observation.estimable:

            if observation.effective_volume is None:
                continue

            volumes.append(
                observation.effective_volume
            )

            amplitudes.append(
                observation.reference_rms
            )

    if len(volumes) < 3:
        raise InsufficientWindowsError(
            "Moins de trois fenêtres estimables."
        )

    return volumes, amplitudes


# ---------------------------------------------------------------------------
# DÉCALAGE CIRCULAIRE
# ---------------------------------------------------------------------------

def circular_shift(
    values: Sequence[float],
    shift: int,
) -> List[float]:

    if not values:
        raise BiologicalRelationError(
            "Vecteur vide."
        )

    shift %= len(values)

    if shift == 0:
        return list(values)

    return (
        list(values[-shift:])
        + list(values[:-shift])
    )


def circular_shift_permutation_test(
    x: Sequence[float],
    y: Sequence[float],
    permutations: int = DEFAULT_PERMUTATIONS,
    min_shift: int = 1,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:

    if len(x) != len(y) or len(x) < 4:
        raise BiologicalRelationError(
            "Vecteurs incompatibles ou trop courts."
        )

    if permutations < 1:
        raise BiologicalRelationError(
            "Au moins une permutation est requise."
        )

    if min_shift < 1 or min_shift >= len(y):
        raise BiologicalRelationError(
            "Décalage minimal invalide."
        )

    observed = pearson_correlation(x, y)

    rng = random.Random(seed)

    valid_shifts = list(
        range(min_shift, len(y) - min_shift + 1)
    )

    if not valid_shifts:
        raise BiologicalRelationError(
            "Aucun décalage admissible."
        )

    null_correlations = []

    for _ in range(permutations):

        shift = rng.choice(valid_shifts)

        shifted = circular_shift(y, shift)

        try:

            value = pearson_correlation(
                x,
                shifted,
            )

            null_correlations.append(value)

        except ZeroVarianceError:
            continue

    if not null_correlations:
        raise BiologicalRelationError(
            "Distribution nulle non estimable."
        )

    extreme_count = sum(
        abs(value) >= abs(observed)
        for value in null_correlations
    )

    p_value = (
        extreme_count + 1
    ) / (
        len(null_correlations) + 1
    )

    return {
        "observed_correlation": observed,
        "p_value": p_value,
        "null_mean": mean(null_correlations),
        "null_count": float(len(null_correlations)),
    }


# ---------------------------------------------------------------------------
# BOOTSTRAP PERCENTILE
# ---------------------------------------------------------------------------

def bootstrap_correlation_interval(
    x: Sequence[float],
    y: Sequence[float],
    bootstraps: int = DEFAULT_BOOTSTRAPS,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, float]:

    if len(x) != len(y) or len(x) < 3:
        raise BiologicalRelationError(
            "Données insuffisantes."
        )

    if bootstraps < 1:
        raise BiologicalRelationError(
            "Nombre de bootstrap invalide."
        )

    if not 0.0 < confidence < 1.0:
        raise BiologicalRelationError(
            "Niveau de confiance invalide."
        )

    rng = random.Random(seed)

    n = len(x)

    correlations = []

    for _ in range(bootstraps):

        indices = [
            rng.randrange(n)
            for _ in range(n)
        ]

        sample_x = [x[i] for i in indices]
        sample_y = [y[i] for i in indices]

        try:

            correlations.append(
                pearson_correlation(
                    sample_x,
                    sample_y,
                )
            )

        except ZeroVarianceError:
            continue

    if len(correlations) < max(10, bootstraps // 2):
        raise BiologicalRelationError(
            "Trop de réplications bootstrap non estimables."
        )

    correlations.sort()

    alpha = 1.0 - confidence

    lower_index = int(
        (alpha / 2.0) * (len(correlations) - 1)
    )

    upper_index = int(
        (1.0 - alpha / 2.0)
        * (len(correlations) - 1)
    )

    return (
        correlations[lower_index],
        correlations[upper_index],
    )


# ---------------------------------------------------------------------------
# AUDIT COMPLET
# ---------------------------------------------------------------------------

def run_biological_relation_audit(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
    window_size: int = DEFAULT_WINDOW_SIZE,
    cell_volumes: Optional[Sequence[float]] = None,
    permutations: int = DEFAULT_PERMUTATIONS,
    bootstraps: int = DEFAULT_BOOTSTRAPS,
    min_shift: int = 1,
    seed: int = DEFAULT_SEED,
) -> Dict[str, object]:

    observations = analyze_windows(
        signals=signals,
        reference=reference,
        window_size=window_size,
        cell_volumes=cell_volumes,
    )

    estimable_count = sum(
        observation.estimable
        for observation in observations
    )

    unestimable_count = (
        len(observations) - estimable_count
    )

    volumes, amplitudes = extract_estimable_pairs(
        observations
    )

    correlation = pearson_correlation(
        volumes,
        amplitudes,
    )

    permutation = circular_shift_permutation_test(
        volumes,
        amplitudes,
        permutations=permutations,
        min_shift=min_shift,
        seed=seed,
    )

    interval = bootstrap_correlation_interval(
        volumes,
        amplitudes,
        bootstraps=bootstraps,
        seed=seed + 1,
    )

    reasons = {}

    for observation in observations:

        if observation.non_estimable_reason is not None:

            reason = observation.non_estimable_reason

            reasons[reason] = reasons.get(reason, 0) + 1

    return {
        "window_count": len(observations),
        "estimable_count": estimable_count,
        "unestimable_count": unestimable_count,
        "non_estimable_reasons": reasons,
        "correlation": correlation,
        "permutation_p_value": permutation["p_value"],
        "null_mean": permutation["null_mean"],
        "null_count": int(permutation["null_count"]),
        "confidence_interval_95": interval,
        "observations": observations,
        "interpretation": (
            "association_statistique_a_examiner"
        ),
        "empirical_validation": False,
    }


# ---------------------------------------------------------------------------
# DÉMONSTRATION SYNTHÉTIQUE
# ---------------------------------------------------------------------------

def generate_synthetic_data(
    sample_count: int = 12000,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[List[float]], List[float]]:

    rng = random.Random(seed)

    reference = []
    signals = [[], [], []]

    for index in range(sample_count):

        slow_component = math.sin(
            2.0 * math.pi * index / 400.0
        )

        reference_value = (
            slow_component
            + 0.4 * math.sin(
                2.0 * math.pi * index / 35.0
            )
            + rng.gauss(0.0, 0.25)
        )

        reference.append(reference_value)

        signals[0].append(
            0.8 * reference_value
            + rng.gauss(0.0, 0.5)
        )

        signals[1].append(
            0.5 * reference_value
            + rng.gauss(0.0, 0.8)
        )

        signals[2].append(
            rng.gauss(0.0, 1.0)
        )

    return signals, reference


def run_demo() -> Dict[str, object]:

    signals, reference = generate_synthetic_data()

    result = run_biological_relation_audit(
        signals=signals,
        reference=reference,
        window_size=100,
        permutations=999,
        bootstraps=1000,
        min_shift=2,
    )

    print("=" * 72)
    print("BIOFIELD MODEL")
    print("AUDIT DE RELATION BIOLOGIQUE — VERSION 2")
    print("=" * 72)

    print("Données : SYNTHÉTIQUES")
    print(f"Fenêtres : {result['window_count']}")
    print(f"Fenêtres estimables : {result['estimable_count']}")
    print(f"Fenêtres non estimables : {result['unestimable_count']}")

    print(
        f"Corrélation : {result['correlation']:.6f}"
    )

    print(
        "IC bootstrap 95 % : "
        f"{result['confidence_interval_95']}"
    )

    print(
        "p permutation : "
        f"{result['permutation_p_value']:.6f}"
    )

    print(f"Réplications nulles : {result['null_count']}")

    if result["non_estimable_reasons"]:

        print("Causes de non-estimabilité :")

        for reason, count in result[
            "non_estimable_reasons"
        ].items():

            print(f"  {reason} : {count}")

    print()
    print(
        f"INTERPRÉTATION : {result['interpretation']}"
    )

    print("VALIDATION EMPIRIQUE : NON")
    print()
    print("Démonstration fondée sur des données synthétiques.")
    print("Aucune relation biologique réelle n'est démontrée.")
    print("=" * 72)

    return result


# ---------------------------------------------------------------------------
# TESTS INTÉGRÉS
# ---------------------------------------------------------------------------

class TestBiologicalRelationAudit(unittest.TestCase):

    def test_01_mean(self):

        self.assertAlmostEqual(
            mean([1.0, 2.0, 3.0]),
            2.0,
        )

    def test_02_rms(self):

        self.assertAlmostEqual(
            rms([3.0, 4.0]),
            math.sqrt(12.5),
        )

    def test_03_perfect_correlation(self):

        self.assertAlmostEqual(
            pearson_correlation(
                [1.0, 2.0, 3.0],
                [2.0, 4.0, 6.0],
            ),
            1.0,
        )

    def test_04_negative_correlation_squared(self):

        value = squared_correlation(
            [1.0, 2.0, 3.0],
            [-2.0, -4.0, -6.0],
        )

        self.assertAlmostEqual(value, 1.0)

    def test_05_volume_uniform(self):

        result = compute_effective_volume(
            [1.0, 1.0],
            [1.0, 1.0],
        )

        self.assertAlmostEqual(result.volume, 2.0)

    def test_06_volume_nonuniform(self):

        result = compute_effective_volume(
            [1.0, 1.0],
            [2.0, 2.0],
        )

        self.assertAlmostEqual(result.volume, 4.0)

    def test_07_zero_contributions_rejected(self):

        with self.assertRaises(NonEstimableVolumeError):

            compute_effective_volume(
                [0.0, 0.0],
                [1.0, 1.0],
            )

    def test_08_invalid_signal_length_rejected(self):

        with self.assertRaises(InvalidSignalError):

            validate_signals(
                [[1.0, 2.0, 3.0]],
                [1.0, 2.0],
            )

    def test_09_circular_shift(self):

        self.assertEqual(
            circular_shift([1, 2, 3, 4], 1),
            [4, 1, 2, 3],
        )

    def test_10_window_count(self):

        signals = [
            [float(i) for i in range(12)]
        ]

        reference = [
            float(i) for i in range(12)
        ]

        result = analyze_windows(
            signals,
            reference,
            window_size=4,
        )

        self.assertEqual(len(result), 3)

    def test_11_unestimable_windows_counted(self):

        signals = [
            [0.0] * 12
        ]

        reference = [
            float(i % 3) for i in range(12)
        ]

        result = analyze_windows(
            signals,
            reference,
            window_size=4,
        )

        self.assertTrue(
            all(not item.estimable for item in result)
        )

        self.assertTrue(
            all(item.effective_volume is None for item in result)
        )

        self.assertTrue(
            all(
                item.non_estimable_reason is not None
                for item in result
            )
        )

        self.assertTrue(
            all(
                "signal_0" in item.non_estimable_reason
                for item in result
            )
        )

    def test_12_permutation_result(self):

        x = [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
        ]

        y = list(x)

        result = circular_shift_permutation_test(
            x,
            y,
            permutations=100,
            min_shift=1,
            seed=42,
        )

        self.assertGreaterEqual(
            result["p_value"],
            0.0,
        )

        self.assertLessEqual(
            result["p_value"],
            1.0,
        )

    def test_13_bootstrap_interval(self):

        x = [float(i) for i in range(1, 21)]
        y = [2.0 * value for value in x]

        lower, upper = bootstrap_correlation_interval(
            x,
            y,
            bootstraps=100,
            seed=42,
        )

        self.assertLessEqual(lower, upper)

    def test_14_demo_data_dimensions(self):

        signals, reference = generate_synthetic_data(
            sample_count=100,
            seed=42,
        )

        self.assertEqual(len(signals), 3)
        self.assertEqual(len(reference), 100)

    def test_15_window_volume_bounds(self):

        result = compute_effective_volume(
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        )

        self.assertGreaterEqual(result.volume, 1.0)
        self.assertLessEqual(result.volume, 3.0)

    def test_16_other_errors_are_not_swallowed(self):

        with self.assertRaises(InvalidSignalError):

            analyze_windows(
                [[1.0, 2.0, 3.0, 4.0]],
                [1.0, 2.0, 3.0, float("nan")],
                window_size=4,
            )


# ---------------------------------------------------------------------------
# EXÉCUTION
# ---------------------------------------------------------------------------

def run_tests() -> None:

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestBiologicalRelationAudit
    )

    runner = unittest.TextTestRunner(
        verbosity=2
    )

    result = runner.run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":

    run_tests()
    run_demo()
