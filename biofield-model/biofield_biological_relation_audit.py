
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL
AUDIT DE RELATION BIOLOGIQUE — VERSION 3

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

CONSTRUIT EXPLORATOIRE
----------------------
Diversité effective du couplage cardiorespiratoire et électrodermal.

Référence :
    Intervalles NN (ms), dérivés des temps d'ondes R validés.

Modalités prédictives :
    - respiration ;
    - EDA tonique ;
    - EDA phasique.

DISTINCTION DES INDICES
-----------------------
phi_k = r_k ** 2
p_k = phi_k / sum(phi_j)

Diversité effective :
    D_eff = 1 / sum(p_k ** 2)

Force totale du couplage :
    Phi = sum(phi_k)

D_eff mesure la répartition relative des contributions.
Phi mesure leur amplitude totale.

Un D_eff élevé ne signifie donc pas nécessairement
que le couplage physiologique est fort.

LIMITES
-------
- Le module ne détecte pas les ondes R dans l'ECG brut.
- Il reçoit des temps d'ondes R déjà détectés et contrôlés.
- Il ne diagnostique pas les arythmies.
- Il ne sépare pas automatiquement l'EDA tonique et phasique :
  ces deux séries doivent être fournies séparément.
- L'interpolation ne recrée pas la physiologie manquante.
- Les données synthétiques ne valident aucune hypothèse biologique.
- Une validation biologique ne constitue pas une validation clinique.

Dépendances : bibliothèque standard Python uniquement.
"""

from __future__ import annotations

import math
import random
import unittest

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# ===========================================================================
# PARAMÈTRES
# ===========================================================================

VERSION = "3.0"

EPSILON = 1e-12

DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_GRID_HZ = 4.0
DEFAULT_MAX_GAP_SECONDS = 2.0

DEFAULT_PERMUTATIONS = 999
DEFAULT_BOOTSTRAPS = 1000
DEFAULT_SEED = 20261220

VALID_BEAT_LABELS = {
    "normal",
    "artifact",
    "missed",
    "extra",
    "ectopic",
    "arrhythmia",
    "uncertain",
}


# ===========================================================================
# EXCEPTIONS
# ===========================================================================

class BiologicalRelationError(ValueError):
    """Erreur générale."""


class InvalidSignalError(BiologicalRelationError):
    """Signal invalide."""


class ZeroVarianceError(BiologicalRelationError):
    """Corrélation impossible en raison d'une variance nulle."""

    def __init__(self, variable: str):
        self.variable = variable
        super().__init__(
            f"Variance nulle pour {variable}."
        )


class NonEstimableError(BiologicalRelationError):
    """Mesure non estimable."""


class InsufficientDataError(BiologicalRelationError):
    """Données insuffisantes."""


# ===========================================================================
# VALIDATION NUMÉRIQUE
# ===========================================================================

def validate_vector(
    values: Sequence[float],
    name: str,
    minimum_length: int = 2,
) -> List[float]:

    if len(values) < minimum_length:
        raise InvalidSignalError(
            f"{name}: au moins {minimum_length} valeurs requises."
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


def validate_times(
    times: Sequence[float],
    name: str,
) -> List[float]:

    values = validate_vector(times, name)

    for index in range(1, len(values)):
        if values[index] <= values[index - 1]:
            raise InvalidSignalError(
                f"{name} doit être strictement croissant."
            )

    return values


# ===========================================================================
# STATISTIQUES
# ===========================================================================

def mean(values: Sequence[float]) -> float:

    if not values:
        raise InsufficientDataError("Moyenne vide.")

    return math.fsum(values) / len(values)


def variance(values: Sequence[float]) -> float:

    center = mean(values)

    return math.fsum(
        (value - center) ** 2
        for value in values
    ) / len(values)


def rms(values: Sequence[float]) -> float:

    if not values:
        raise InsufficientDataError("RMS vide.")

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
        raise InvalidSignalError(
            "Vecteurs de longueurs différentes."
        )

    if len(x) < 3:
        raise InsufficientDataError(
            "Trois observations au minimum sont requises."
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


# ===========================================================================
# CONSTRUCTION DES INTERVALLES NN
# ===========================================================================

@dataclass(frozen=True)
class NNSeries:

    times: Tuple[float, ...]
    values_ms: Tuple[float, ...]
    labels: Tuple[str, ...]
    valid_fraction: float
    excluded_fraction: float
    longest_valid_gap: float


def build_nn_series(
    r_peak_times_seconds: Sequence[float],
    interval_labels: Sequence[str],
) -> NNSeries:
    """
    Construit les intervalles NN à partir de temps d'ondes R.

    Les étiquettes portent sur les intervalles successifs.

    Seuls les intervalles étiquetés 'normal' sont conservés.
    Les battements ectopiques, arythmies, erreurs et incertitudes
    ne sont pas automatiquement corrigés.

    Cette fonction ne détecte pas les ondes R.
    """

    r_times = validate_times(
        r_peak_times_seconds,
        "r_peak_times_seconds",
    )

    if len(interval_labels) != len(r_times) - 1:
        raise InvalidSignalError(
            "Une étiquette est requise par intervalle RR."
        )

    rr_times = []
    rr_values = []
    rr_labels = []

    for index in range(1, len(r_times)):

        label = str(interval_labels[index - 1]).lower()

        if label not in VALID_BEAT_LABELS:
            raise InvalidSignalError(
                f"Étiquette inconnue : {label}."
            )

        rr = (
            r_times[index] - r_times[index - 1]
        ) * 1000.0

        midpoint = (
            r_times[index] + r_times[index - 1]
        ) / 2.0

        if rr <= 0:
            raise InvalidSignalError(
                "Intervalle RR non positif."
            )

        rr_times.append(midpoint)
        rr_values.append(rr)
        rr_labels.append(label)

    total = len(rr_values)

    valid_times = []
    valid_values = []

    for time_value, rr, label in zip(
        rr_times,
        rr_values,
        rr_labels,
    ):

        if label == "normal":
            valid_times.append(time_value)
            valid_values.append(rr)

    if len(valid_values) < 2:
        raise InsufficientDataError(
            "Moins de deux intervalles NN normaux."
        )

    gaps = [
        valid_times[index] - valid_times[index - 1]
        for index in range(1, len(valid_times))
    ]

    return NNSeries(
        times=tuple(valid_times),
        values_ms=tuple(valid_values),
        labels=tuple(rr_labels),
        valid_fraction=len(valid_values) / total,
        excluded_fraction=1.0 - len(valid_values) / total,
        longest_valid_gap=max(gaps) if gaps else 0.0,
    )


# ===========================================================================
# INTERPOLATION TEMPORELLE
# ===========================================================================

def interpolate_linear(
    source_times: Sequence[float],
    source_values: Sequence[float],
    target_times: Sequence[float],
    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS,
) -> List[float]:

    times = validate_times(source_times, "source_times")
    values = validate_vector(source_values, "source_values")

    targets = validate_vector(target_times, "target_times")

    if len(times) != len(values):
        raise InvalidSignalError(
            "Temps et valeurs incompatibles."
        )

    if max_gap_seconds <= 0:
        raise InvalidSignalError(
            "max_gap_seconds doit être positif."
        )

    if len(times) < 2:
        raise InsufficientDataError(
            "Deux points sources sont nécessaires."
        )

    result = []
    j = 0

    for target in targets:

        if target < times[0] or target > times[-1]:
            raise NonEstimableError(
                "Temps cible hors intervalle source."
            )

        while (
            j + 1 < len(times)
            and times[j + 1] < target
        ):
            j += 1

        if j + 1 >= len(times):
            raise NonEstimableError(
                "Interpolation hors domaine."
            )

        t0 = times[j]
        t1 = times[j + 1]

        if t1 - t0 > max_gap_seconds:
            raise NonEstimableError(
                "Lacune trop longue pour interpolation."
            )

        weight = (target - t0) / (t1 - t0)

        result.append(
            values[j] + weight * (
                values[j + 1] - values[j]
            )
        )

    return result


def make_regular_grid(
    start: float,
    end: float,
    sampling_hz: float = DEFAULT_GRID_HZ,
) -> List[float]:

    if end <= start:
        raise InvalidSignalError(
            "Intervalle temporel invalide."
        )

    if sampling_hz <= 0:
        raise InvalidSignalError(
            "Fréquence d'échantillonnage invalide."
        )

    step = 1.0 / sampling_hz

    count = int(
        math.floor((end - start) / step)
    ) + 1

    return [
        start + index * step
        for index in range(count)
    ]


# ===========================================================================
# SYNCHRONISATION DES MODALITÉS
# ===========================================================================

@dataclass(frozen=True)
class SynchronizedPhysiology:

    times: Tuple[float, ...]
    nn_ms: Tuple[float, ...]
    respiration: Tuple[float, ...]
    eda_tonic: Tuple[float, ...]
    eda_phasic: Tuple[float, ...]
    sampling_hz: float
    max_gap_seconds: float


def synchronize_physiology(
    nn: NNSeries,
    respiration_times: Sequence[float],
    respiration_values: Sequence[float],
    eda_times: Sequence[float],
    eda_tonic_values: Sequence[float],
    eda_phasic_values: Sequence[float],
    sampling_hz: float = DEFAULT_GRID_HZ,
    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS,
) -> SynchronizedPhysiology:
    """
    Synchronise les séries sur une grille temporelle commune.

    Les séries respiration et EDA doivent être prétraitées,
    calibrées et exprimées dans leurs unités documentées.

    La séparation tonique/phasique EDA est une entrée requise,
    pas une opération effectuée par ce module.
    """

    rt = validate_times(
        respiration_times,
        "respiration_times",
    )

    et = validate_times(
        eda_times,
        "eda_times",
    )

    rv = validate_vector(
        respiration_values,
        "respiration_values",
    )

    tonic = validate_vector(
        eda_tonic_values,
        "eda_tonic_values",
    )

    phasic = validate_vector(
        eda_phasic_values,
        "eda_phasic_values",
    )

    if len(rt) != len(rv):
        raise InvalidSignalError(
            "Temps et respiration incompatibles."
        )

    if len(et) != len(tonic) or len(et) != len(phasic):
        raise InvalidSignalError(
            "Temps et séries EDA incompatibles."
        )

    start = max(
        nn.times[0],
        rt[0],
        et[0],
    )

    end = min(
        nn.times[-1],
        rt[-1],
        et[-1],
    )

    grid = make_regular_grid(
        start,
        end,
        sampling_hz,
    )

    nn_values = interpolate_linear(
        nn.times,
        nn.values_ms,
        grid,
        max_gap_seconds,
    )

    respiration = interpolate_linear(
        rt,
        rv,
        grid,
        max_gap_seconds,
    )

    eda_tonic = interpolate_linear(
        et,
        tonic,
        grid,
        max_gap_seconds,
    )

    eda_phasic = interpolate_linear(
        et,
        phasic,
        grid,
        max_gap_seconds,
    )

    return SynchronizedPhysiology(
        times=tuple(grid),
        nn_ms=tuple(nn_values),
        respiration=tuple(respiration),
        eda_tonic=tuple(eda_tonic),
        eda_phasic=tuple(eda_phasic),
        sampling_hz=sampling_hz,
        max_gap_seconds=max_gap_seconds,
    )


# ===========================================================================
# INDICE DE COUPLAGE
# ===========================================================================

@dataclass(frozen=True)
class CouplingResult:

    effective_diversity: Optional[float]
    total_coupling: float
    contributions: Tuple[float, ...]
    probabilities: Tuple[float, ...]
    correlations: Tuple[float, ...]
    estimable: bool
    reason: Optional[str] = None


def compute_coupling(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
    signal_names: Sequence[str],
) -> CouplingResult:

    if len(signals) != len(signal_names):
        raise InvalidSignalError(
            "Noms et signaux incompatibles."
        )

    correlations = []
    contributions = []

    for signal, name in zip(signals, signal_names):

        correlation = pearson_correlation(
            signal,
            reference,
            x_name=name,
            y_name="NN_reference",
        )

        correlations.append(correlation)
        contributions.append(correlation ** 2)

    total = math.fsum(contributions)

    if total <= EPSILON:
        return CouplingResult(
            effective_diversity=None,
            total_coupling=0.0,
            contributions=tuple(contributions),
            probabilities=tuple(),
            correlations=tuple(correlations),
            estimable=False,
            reason="Force totale de couplage nulle.",
        )

    probabilities = [
        value / total
        for value in contributions
    ]

    denominator = math.fsum(
        value * value
        for value in probabilities
    )

    diversity = (
        1.0 / denominator
        if denominator > EPSILON
        else None
    )

    return CouplingResult(
        effective_diversity=diversity,
        total_coupling=total,
        contributions=tuple(contributions),
        probabilities=tuple(probabilities),
        correlations=tuple(correlations),
        estimable=diversity is not None,
    )


# ===========================================================================
# ANALYSE PAR FENÊTRES
# ===========================================================================

@dataclass(frozen=True)
class WindowResult:

    index: int
    start: float
    end: float
    nn_rms_ms: float
    effective_diversity: Optional[float]
    total_coupling: float
    estimable: bool
    reason: Optional[str] = None


def analyze_synchronized_windows(
    data: SynchronizedPhysiology,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
) -> List[WindowResult]:

    if window_seconds <= 0:
        raise InvalidSignalError(
            "window_seconds doit être positif."
        )

    samples_per_window = int(
        round(window_seconds * data.sampling_hz)
    )

    if samples_per_window < 3:
        raise InvalidSignalError(
            "Fenêtre trop courte."
        )

    results = []

    total_samples = len(data.times)
    index = 0

    for start_index in range(
        0,
        total_samples - samples_per_window + 1,
        samples_per_window,
    ):

        end_index = start_index + samples_per_window

        nn = data.nn_ms[start_index:end_index]

        respiration = data.respiration[
            start_index:end_index
        ]

        tonic = data.eda_tonic[
            start_index:end_index
        ]

        phasic = data.eda_phasic[
            start_index:end_index
        ]

        try:

            coupling = compute_coupling(
                [
                    respiration,
                    tonic,
                    phasic,
                ],
                nn,
                [
                    "respiration",
                    "eda_tonic",
                    "eda_phasic",
                ],
            )

            results.append(
                WindowResult(
                    index=index,
                    start=data.times[start_index],
                    end=data.times[end_index - 1],
                    nn_rms_ms=rms(nn),
                    effective_diversity=coupling.effective_diversity,
                    total_coupling=coupling.total_coupling,
                    estimable=coupling.estimable,
                    reason=coupling.reason,
                )
            )

        except ZeroVarianceError as exc:

            results.append(
                WindowResult(
                    index=index,
                    start=data.times[start_index],
                    end=data.times[end_index - 1],
                    nn_rms_ms=rms(nn),
                    effective_diversity=None,
                    total_coupling=0.0,
                    estimable=False,
                    reason=str(exc),
                )
            )

        index += 1

    if not results:
        raise InsufficientDataError(
            "Aucune fenêtre complète."
        )

    return results


# ===========================================================================
# INFÉRENCE : DÉCALAGE CIRCULAIRE
# ===========================================================================

def circular_shift(
    values: Sequence[float],
    shift: int,
) -> List[float]:

    if not values:
        raise InsufficientDataError("Vecteur vide.")

    shift %= len(values)

    if shift == 0:
        return list(values)

    return (
        list(values[-shift:])
        + list(values[:-shift])
    )


def circular_shift_test(
    x: Sequence[float],
    y: Sequence[float],
    permutations: int = DEFAULT_PERMUTATIONS,
    min_shift: int = 1,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:

    if len(x) != len(y) or len(x) < 4:
        raise InsufficientDataError(
            "Vecteurs incompatibles ou trop courts."
        )

    if permutations < 1:
        raise InvalidSignalError(
            "Nombre de permutations invalide."
        )

    if min_shift < 1 or min_shift >= len(y):
        raise InvalidSignalError(
            "min_shift invalide."
        )

    observed = pearson_correlation(x, y)

    rng = random.Random(seed)

    shifts = list(
        range(min_shift, len(y) - min_shift + 1)
    )

    if not shifts:
        raise InsufficientDataError(
            "Aucun décalage admissible."
        )

    null_values = []

    for _ in range(permutations):

        shifted = circular_shift(
            y,
            rng.choice(shifts),
        )

        try:
            null_values.append(
                pearson_correlation(x, shifted)
            )
        except ZeroVarianceError:
            continue

    if not null_values:
        raise NonEstimableError(
            "Distribution nulle non estimable."
        )

    extreme = sum(
        abs(value) >= abs(observed)
        for value in null_values
    )

    p_value = (
        extreme + 1
    ) / (
        len(null_values) + 1
    )

    return {
        "observed": observed,
        "p_value": p_value,
        "null_count": float(len(null_values)),
        "null_mean": mean(null_values),
    }


# ===========================================================================
# BOOTSTRAP PAR BLOCS
# ===========================================================================

def block_bootstrap_correlation_interval(
    x: Sequence[float],
    y: Sequence[float],
    bootstraps: int = DEFAULT_BOOTSTRAPS,
    block_size: int = 3,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, float]:
    """
    Bootstrap circulaire par blocs de fenêtres.

    Cette méthode préserve une partie de la dépendance locale.
    Elle ne remplace pas un bootstrap hiérarchique par participant
    lorsque plusieurs participants sont disponibles.
    """

    if len(x) != len(y) or len(x) < 6:
        raise InsufficientDataError(
            "Données insuffisantes pour le bootstrap par blocs."
        )

    if block_size < 1 or block_size > len(x):
        raise InvalidSignalError(
            "Taille de bloc invalide."
        )

    if bootstraps < 1:
        raise InvalidSignalError(
            "Nombre de réplications invalide."
        )

    if not 0.0 < confidence < 1.0:
        raise InvalidSignalError(
            "Confiance invalide."
        )

    rng = random.Random(seed)
    n = len(x)

    correlations = []

    for _ in range(bootstraps):

        sample_x = []
        sample_y = []

        while len(sample_x) < n:

            start = rng.randrange(n)

            for offset in range(block_size):

                index = (start + offset) % n

                sample_x.append(x[index])
                sample_y.append(y[index])

                if len(sample_x) >= n:
                    break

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
        raise NonEstimableError(
            "Bootstrap insuffisamment estimable."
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


# ===========================================================================
# STATUT DE VALIDATION BIOLOGIQUE
# ===========================================================================

def validate_biological_claim(
    *,
    data_type: str,
    analytical_validity: bool,
    construct_validity: bool,
    external_replication: bool,
    mechanistic_support: bool,
) -> Dict[str, object]:
    """
    Porte de validation conservatrice.

    Les booléens doivent être documentés par des preuves externes.
    Le programme ne les déduit pas des seules corrélations.

    Le statut final n'est pas une validation clinique.
    """

    if data_type != "human_or_animal_measured":

        return {
            "validated": False,
            "stage": "simulation_or_exploratory",
            "biological_interpretation_allowed": False,
            "reason": "Les données ne sont pas biologiquement mesurées.",
        }

    if not analytical_validity:

        return {
            "validated": False,
            "stage": "analytical_validity",
            "biological_interpretation_allowed": False,
            "reason": "Validité analytique non établie.",
        }

    if not construct_validity:

        return {
            "validated": False,
            "stage": "construct_validity",
            "biological_interpretation_allowed": False,
            "reason": "Validité du construit non établie.",
        }

    if not mechanistic_support:

        return {
            "validated": False,
            "stage": "biological_validity",
            "biological_interpretation_allowed": False,
            "reason": "Soutien mécanistique insuffisant.",
        }

    if not external_replication:

        return {
            "validated": False,
            "stage": "external_replication",
            "biological_interpretation_allowed": False,
            "reason": "Réplication externe absente.",
        }

    return {
        "validated": True,
        "stage": "biological_and_external_validation",
        "biological_interpretation_allowed": True,
        "reason": (
            "Critères déclarés satisfaits. "
            "Validation clinique non établie par ce statut."
        ),
    }


# ===========================================================================
# AUDIT DE QUALITÉ ET MÉTADONNÉES
# ===========================================================================

@dataclass(frozen=True)
class AcquisitionMetadata:

    participant_id: str
    session_id: str
    data_type: str
    ecg_sampling_hz: float
    respiration_sampling_hz: float
    eda_sampling_hz: float
    nn_unit: str
    respiration_unit: str
    eda_unit: str
    posture: str
    movement_recorded: bool
    respiration_recorded: bool
    temperature_recorded: bool
    medication_context_recorded: bool


def validate_metadata(
    metadata: AcquisitionMetadata,
) -> None:

    required = (
        metadata.participant_id,
        metadata.session_id,
        metadata.data_type,
        metadata.nn_unit,
        metadata.respiration_unit,
        metadata.eda_unit,
        metadata.posture,
    )

    if any(not str(value).strip() for value in required):
        raise InvalidSignalError(
            "Métadonnées obligatoires manquantes."
        )

    frequencies = (
        metadata.ecg_sampling_hz,
        metadata.respiration_sampling_hz,
        metadata.eda_sampling_hz,
    )

    if any(value <= 0 for value in frequencies):
        raise InvalidSignalError(
            "Fréquence d'acquisition invalide."
        )


# ===========================================================================
# RAPPORT SYNTHÉTIQUE
# ===========================================================================

def summarize_windows(
    windows: Sequence[WindowResult],
) -> Dict[str, object]:

    valid = [
        item for item in windows
        if item.estimable
        and item.effective_diversity is not None
    ]

    invalid = [
        item for item in windows
        if not item.estimable
    ]

    if not valid:
        raise InsufficientDataError(
            "Aucune fenêtre estimable."
        )

    diversity = [
        item.effective_diversity
        for item in valid
    ]

    coupling = [
        item.total_coupling
        for item in valid
    ]

    nn_amplitude = [
        item.nn_rms_ms
        for item in valid
    ]

    return {
        "window_count": len(windows),
        "estimable_count": len(valid),
        "unestimable_count": len(invalid),
        "mean_effective_diversity": mean(diversity),
        "mean_total_coupling": mean(coupling),
        "mean_nn_rms_ms": mean(nn_amplitude),
        "diversity_range": (
            min(diversity),
            max(diversity),
        ),
        "reasons": [
            item.reason
            for item in invalid
            if item.reason is not None
        ],
    }


# ===========================================================================
# DÉMONSTRATION SYNTHÉTIQUE
# ===========================================================================

def generate_synthetic_data(
    sample_count: int = 12000,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[List[float]], List[float]]:

    rng = random.Random(seed)

    reference = []
    signals = [[], [], []]

    for index in range(sample_count):

        slow = math.sin(
            2.0 * math.pi * index / 400.0
        )

        value = (
            slow
            + 0.4 * math.sin(
                2.0 * math.pi * index / 35.0
            )
            + rng.gauss(0.0, 0.25)
        )

        reference.append(value)

        signals[0].append(
            0.8 * value + rng.gauss(0.0, 0.5)
        )

        signals[1].append(
            0.5 * value + rng.gauss(0.0, 0.8)
        )

        signals[2].append(
            rng.gauss(0.0, 1.0)
        )

    return signals, reference


def run_synthetic_demo() -> Dict[str, object]:

    signals, reference = generate_synthetic_data()

    diversity = []
    coupling = []

    for start in range(0, len(reference) - 100 + 1, 100):

        end = start + 100

        result = compute_coupling(
            [signal[start:end] for signal in signals],
            reference[start:end],
            ["synthetic_0", "synthetic_1", "synthetic_2"],
        )

        if result.estimable:
            diversity.append(result.effective_diversity)
            coupling.append(result.total_coupling)

    print("=" * 72)
    print("BIOFIELD MODEL")
    print("AUDIT DE RELATION BIOLOGIQUE — VERSION 3")
    print("=" * 72)

    print("data_type : synthetic")
    print("validation_stage : simulation_only")
    print("biological_interpretation_allowed : False")
    print(f"Fenêtres estimables : {len(diversity)}")

    if diversity:
        print(
            "Diversité effective moyenne : "
            f"{mean(diversity):.6f}"
        )

        print(
            "Force totale du couplage moyenne : "
            f"{mean(coupling):.6f}"
        )

    gate = validate_biological_claim(
        data_type="synthetic",
        analytical_validity=False,
        construct_validity=False,
        external_replication=False,
        mechanistic_support=False,
    )

    print(f"Statut : {gate['stage']}")
    print(f"Validation biologique : {gate['validated']}")
    print()
    print("Données synthétiques uniquement.")
    print("Aucune relation biologique réelle n'est démontrée.")
    print("=" * 72)

    return {
        "data_type": "synthetic",
        "empirical_validation": False,
        "validation_stage": gate["stage"],
        "biological_interpretation_allowed": False,
        "mean_effective_diversity": (
            mean(diversity) if diversity else None
        ),
        "mean_total_coupling": (
            mean(coupling) if coupling else None
        ),
    }


# ===========================================================================
# TESTS
# ===========================================================================

class TestBiologicalRelationV3(unittest.TestCase):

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

    def test_04_zero_variance(self):
        with self.assertRaises(ZeroVarianceError):
            pearson_correlation(
                [1.0, 1.0, 1.0],
                [1.0, 2.0, 3.0],
            )

    def test_05_diversity_equal_contributions(self):
        result = compute_coupling(
            [
                [1.0, 2.0, 3.0, 4.0],
                [4.0, 3.0, 2.0, 1.0],
            ],
            [1.0, 2.0, 3.0, 4.0],
            ["a", "b"],
        )

        self.assertAlmostEqual(
            result.effective_diversity,
            2.0,
        )

    def test_06_diversity_and_coupling_are_distinct(self):
        strong = compute_coupling(
            [
                [1.0, 2.0, 3.0, 4.0],
                [4.0, 3.0, 2.0, 1.0],
            ],
            [1.0, 2.0, 3.0, 4.0],
            ["a", "b"],
        )

        self.assertAlmostEqual(
            strong.effective_diversity,
            2.0,
        )

        self.assertGreater(
            strong.total_coupling,
            0.0,
        )

    def test_07_nn_construction(self):
        nn = build_nn_series(
            [0.0, 0.8, 1.6, 2.4],
            ["normal", "normal", "normal"],
        )

        self.assertEqual(len(nn.values_ms), 3)
        self.assertAlmostEqual(nn.values_ms[0], 800.0)

    def test_08_nn_excludes_non_normal(self):
        nn = build_nn_series(
            [0.0, 0.8, 1.6, 2.4, 3.2],
            ["normal", "ectopic", "normal", "artifact"],
        )

        self.assertEqual(len(nn.values_ms), 2)
        self.assertGreater(nn.excluded_fraction, 0.0)

    def test_09_nn_label_validation(self):
        with self.assertRaises(InvalidSignalError):
            build_nn_series(
                [0.0, 0.8, 1.6],
                ["unknown", "normal"],
            )

    def test_10_interpolation(self):
        result = interpolate_linear(
            [0.0, 1.0, 2.0],
            [0.0, 10.0, 20.0],
            [0.5, 1.5],
        )

        self.assertEqual(result, [5.0, 15.0])

    def test_11_long_gap_rejected(self):
        with self.assertRaises(NonEstimableError):
            interpolate_linear(
                [0.0, 5.0],
                [0.0, 10.0],
                [2.0],
                max_gap_seconds=2.0,
            )

    def test_12_regular_grid(self):
        grid = make_regular_grid(
            0.0,
            1.0,
            4.0,
        )

        self.assertEqual(len(grid), 5)

    def test_13_metadata_validation(self):
        metadata = AcquisitionMetadata(
            participant_id="P01",
            session_id="S01",
            data_type="human_or_animal_measured",
            ecg_sampling_hz=1000.0,
            respiration_sampling_hz=50.0,
            eda_sampling_hz=32.0,
            nn_unit="ms",
            respiration_unit="documented_unit",
            eda_unit="uS",
            posture="seated",
            movement_recorded=True,
            respiration_recorded=True,
            temperature_recorded=True,
            medication_context_recorded=True,
        )

        validate_metadata(metadata)

    def test_14_synthetic_gate_closed(self):
        result = validate_biological_claim(
            data_type="synthetic",
            analytical_validity=True,
            construct_validity=True,
            external_replication=True,
            mechanistic_support=True,
        )

        self.assertFalse(result["validated"])
        self.assertFalse(
            result["biological_interpretation_allowed"]
        )

    def test_15_analytical_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=False,
            construct_validity=True,
            external_replication=True,
            mechanistic_support=True,
        )

        self.assertEqual(
            result["stage"],
            "analytical_validity",
        )

    def test_16_construct_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=True,
            construct_validity=False,
            external_replication=True,
            mechanistic_support=True,
        )

        self.assertEqual(
            result["stage"],
            "construct_validity",
        )

    def test_17_mechanistic_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=True,
            construct_validity=True,
            external_replication=True,
            mechanistic_support=False,
        )

        self.assertEqual(
            result["stage"],
            "biological_validity",
        )

    def test_18_external_replication_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=True,
            construct_validity=True,
            external_replication=False,
            mechanistic_support=True,
        )

        self.assertEqual(
            result["stage"],
            "external_replication",
        )

    def test_19_full_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=True,
            construct_validity=True,
            external_replication=True,
            mechanistic_support=True,
        )

        self.assertTrue(result["validated"])

    def test_20_circular_shift(self):
        self.assertEqual(
            circular_shift([1, 2, 3, 4], 1),
            [4, 1, 2, 3],
        )

    def test_21_circular_test(self):
        values = [float(i) for i in range(1, 21)]

        result = circular_shift_test(
            values,
            values,
            permutations=100,
            min_shift=2,
            seed=42,
        )

        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)

    def test_22_block_bootstrap(self):
        x = [float(i) for i in range(1, 31)]
        y = [2.0 * value for value in x]

        lower, upper = block_bootstrap_correlation_interval(
            x,
            y,
            bootstraps=100,
            block_size=3,
            seed=42,
        )

        self.assertLessEqual(lower, upper)

    def test_23_synthetic_dimensions(self):
        signals, reference = generate_synthetic_data(
            sample_count=100,
            seed=42,
        )

        self.assertEqual(len(signals), 3)
        self.assertEqual(len(reference), 100)

    def test_24_invalid_metadata_frequency(self):
        metadata = AcquisitionMetadata(
            participant_id="P01",
            session_id="S01",
            data_type="human_or_animal_measured",
            ecg_sampling_hz=0.0,
            respiration_sampling_hz=50.0,
            eda_sampling_hz=32.0,
            nn_unit="ms",
            respiration_unit="unit",
            eda_unit="uS",
            posture="seated",
            movement_recorded=True,
            respiration_recorded=True,
            temperature_recorded=True,
            medication_context_recorded=True,
        )

        with self.assertRaises(InvalidSignalError):
            validate_metadata(metadata)


# ===========================================================================
# EXÉCUTION
# ===========================================================================

def run_tests() -> None:

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestBiologicalRelationV3
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":

    run_tests()
    run_synthetic_demo()
