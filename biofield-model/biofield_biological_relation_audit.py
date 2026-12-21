#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL
AUDIT DE RELATION BIOLOGIQUE — VERSION 4.0

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

CONSTRUIT EXPLORATOIRE ÉTENDU
-----------------------------
Diversité effective du couplage cardiorespiratoire et électrodermal,
augmentée d'un audit autonomique multiparamétrique :

    * HRV temporelle       (SDNN, RMSSD, pNN50, TINN, HR, CV)
    * HRV fréquentielle    (Welch : VLF, LF, HF, LF/HF, LFnu, HFnu)
    * HRV non-linéaire     (Poincaré, SampEn, DFA alpha1/alpha2, Hurst)
    * Respiration          (fréquence, amplitude, régularité)
    * EDA                  (SCL, SCR : amplitude, montée, récupération)
    * Baroréflexe          (méthode par séquences)
    * RSA                  (amplitude, couplage phase)
    * Cohérence croisée    NN-respiration (spectre croisé)
    * Correction FDR       (Benjamini-Hochberg)
    * SQI                  (indices de qualité par modalité)

DISTINCTION DES INDICES
-----------------------
phi_k = r_k ** 2
p_k = phi_k / sum(phi_j)

Diversité effective :
    D_eff = 1 / sum(p_k ** 2)

Force totale du couplage :
    Phi = sum(phi_k)

ANALYSE TEMPORELLE
------------------
L'analyse retardée recherche le meilleur décalage de chaque
modalité par rapport à la référence NN. Elle calcule :
    - les contributions au meilleur décalage ;
    - Phi retardé ;
    - les décalages optimaux ;
    - une valeur p par substituts circulaires ;
    - D_eff retardée si le seuil statistique est satisfait.

LIMITES
-------
- Le module ne détecte pas les ondes R dans l'ECG brut.
- Il reçoit des temps d'ondes R déjà détectés et contrôlés.
- Il ne diagnostique pas les arythmies.
- La décomposition EDA est approximative (filtre passe-bas) et
  ne remplace pas cvxEDA ou un algorithme dédié.
- L'interpolation ne recrée pas la physiologie manquante.
- Les données synthétiques ne valident aucune hypothèse biologique.
- Les substituts circulaires ne garantissent pas une calibration
  statistique correcte en présence d'autocorrélation ou de
  non-stationnarité.
- La BRS par séquences est une approximation.
- Les indices HRV requièrent des segments stables ≥ 2 min pour
  les bandes LF/HF ; ici on utilise des fenêtres de 30 s à titre
  exploratoire uniquement.
- Une validation biologique ne constitue pas une validation clinique.

Dépendances : bibliothèque standard Python + numpy.
"""

from __future__ import annotations

import cmath
import math
import random
import unittest

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None
    _HAS_NUMPY = False


# ===========================================================================
# PARAMÈTRES
# ===========================================================================

VERSION = "4.0"

EPSILON = 1e-12

DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_GRID_HZ = 4.0
DEFAULT_MAX_GAP_SECONDS = 2.0

DEFAULT_PERMUTATIONS = 999
DEFAULT_BOOTSTRAPS = 1000
DEFAULT_SEED = 20261220

DEFAULT_MAX_LAG = 20
DEFAULT_LAG_ALPHA = 0.05
DEFAULT_LAG_NULL_MAX = 199

# Bandes fréquentielles HRV (Hz)
HRV_VLF_BAND = (0.0033, 0.04)
HRV_LF_BAND = (0.04, 0.15)
HRV_HF_BAND = (0.15, 0.40)

# Bandes respiratoires physiologiques (Hz)
RESPIRATION_MIN_HZ = 0.05
RESPIRATION_MAX_HZ = 0.8

# Filtre EDA (Hz)
EDA_LOWPASS_HZ = 0.05
EDA_HIGHPASS_HZ = 0.05

# Paramètres DFA
DFA_SHORT_RANGE = (4, 16)
DFA_LONG_RANGE = (16, 64)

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
        super().__init__(f"Variance nulle pour {variable}.")


class NonEstimableError(BiologicalRelationError):
    """Mesure non estimable."""


class InsufficientDataError(BiologicalRelationError):
    """Données insuffisantes."""


class DependencyError(BiologicalRelationError):
    """Dépendance manquante."""


# ===========================================================================
# VALIDATION NUMÉRIQUE
# ===========================================================================

def validate_vector(
    values: Sequence[float],
    name: str,
    minimum_length: int = 2,
) -> List[float]:

    try:
        if len(values) < minimum_length:
            raise InvalidSignalError(
                f"{name}: au moins {minimum_length} valeurs requises."
            )
    except TypeError as exc:
        raise InvalidSignalError(
            f"{name}: séquence invalide."
        ) from exc

    result = []

    for index, value in enumerate(values):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidSignalError(
                f"{name}[{index}] n'est pas numérique."
            ) from exc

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


def validate_positive_number(
    value: float,
    name: str,
) -> float:

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError(
            f"{name} doit être numérique."
        ) from exc

    if not math.isfinite(number) or number <= 0:
        raise InvalidSignalError(
            f"{name} doit être fini et positif."
        )

    return number


def _require_numpy() -> None:
    if not _HAS_NUMPY:
        raise DependencyError(
            "Cette fonction requiert numpy."
        )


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


def std(values: Sequence[float]) -> float:
    return math.sqrt(variance(values))


def rms(values: Sequence[float]) -> float:

    if not values:
        raise InsufficientDataError("RMS vide.")

    return math.sqrt(
        math.fsum(value * value for value in values)
        / len(values)
    )


def median(values: Sequence[float]) -> float:

    if not values:
        raise InsufficientDataError("Médiane vide.")

    ordered = sorted(values)
    n = len(ordered)

    if n % 2 == 1:
        return ordered[n // 2]

    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def percentile(values: Sequence[float], q: float) -> float:
    """
    Quantile par interpolation linéaire.

    q : 0 <= q <= 1
    """
    if not values:
        raise InsufficientDataError("Quantile vide.")

    if not 0.0 <= q <= 1.0:
        raise InvalidSignalError("q doit être dans [0, 1].")

    ordered = sorted(values)
    n = len(ordered)

    if n == 1:
        return ordered[0]

    position = q * (n - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (ordered[upper] - ordered[lower])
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

    correlation = numerator / math.sqrt(sx * sy)

    return max(-1.0, min(1.0, correlation))


def benjamini_hochberg(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, object]:
    """
    Correction FDR de Benjamini-Hochberg.

    Retourne :
        - p_adjusted : liste des p ajustés (même ordre)
        - rejected   : booléens (rejet au seuil alpha)
        - alpha      : seuil
    """
    p = list(p_values)

    if not p:
        raise InsufficientDataError("Liste de p vide.")

    for value in p:
        if not 0.0 <= value <= 1.0:
            raise InvalidSignalError(
                "Chaque p doit être dans [0, 1]."
            )

    if not 0.0 < alpha < 1.0:
        raise InvalidSignalError(
            "alpha doit être strictement compris entre 0 et 1."
        )

    n = len(p)
    indexed = sorted(
        enumerate(p),
        key=lambda item: item[1],
    )

    adjusted = [0.0] * n
    running_min = 1.0

    for rank in range(n - 1, -1, -1):
        original_index, original_p = indexed[rank]
        value = original_p * n / (rank + 1)
        running_min = min(running_min, value)
        adjusted[original_index] = min(1.0, running_min)

    rejected = [value <= alpha for value in adjusted]

    return {
        "p_adjusted": adjusted,
        "rejected": rejected,
        "alpha": alpha,
        "method": "benjamini_hochberg",
    }


# ===========================================================================
# TRAITEMENT DU SIGNAL
# ===========================================================================

def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    result = 1
    while result < n:
        result <<= 1
    return result


def fft_naive(values: Sequence[float]) -> List[complex]:
    """
    Transformée de Fourier discrète naïve (O(n^2)).

    Utilisée uniquement pour de très petites séquences ou des
    tests. Pour les signaux réels, utiliser fft_cooley_tukey.
    """
    n = len(values)
    result = []

    for k in range(n):
        accumulator = 0j
        for j in range(n):
            angle = -2.0 * math.pi * k * j / n
            accumulator += values[j] * cmath.exp(1j * angle)
        result.append(accumulator)

    return result


def fft_cooley_tukey(values: Sequence[float]) -> List[complex]:
    """
    FFT récursive Cooley-Tukey (radix-2).

    La longueur est complétée à la puissance de deux suivante
    par zéro-padding.
    """
    n_original = len(values)

    if n_original == 0:
        raise InsufficientDataError("FFT sur signal vide.")

    n = _next_power_of_two(n_original)
    padded = list(values) + [0.0] * (n - n_original)

    return _fft_recursive(padded)


def _fft_recursive(values: List[float]) -> List[complex]:
    n = len(values)

    if n == 1:
        return [complex(values[0], 0.0)]

    even = _fft_recursive(values[0::2])
    odd = _fft_recursive(values[1::2])

    half = n // 2
    factor = cmath.exp(-2j * math.pi / n)

    result = [0j] * n

    for k in range(half):
        twiddle = (factor ** k) * odd[k]
        result[k] = even[k] + twiddle
        result[k + half] = even[k] - twiddle

    return result


def welch_psd(
    values: Sequence[float],
    sampling_hz: float,
    nperseg: int = 256,
    noverlap: Optional[int] = None,
) -> Tuple[List[float], List[float]]:
    """
    Densité spectrale de puissance par la méthode de Welch.

    Retourne (frequencies, psd) où psd est en unités^2 / Hz.

    Si numpy est disponible, utilise numpy.fft pour la vitesse ;
    sinon retombe sur fft_cooley_tukey.
    """
    x = validate_vector(values, "values", 4)
    sampling_hz = validate_positive_number(
        sampling_hz, "sampling_hz"
    )

    if nperseg < 4:
        raise InvalidSignalError(
            "nperseg doit être >= 4."
        )

    if nperseg > len(x):
        nperseg = len(x)

    if noverlap is None:
        noverlap = nperseg // 2

    if noverlap >= nperseg:
        raise InvalidSignalError(
            "noverlap doit être < nperseg."
        )

    step = nperseg - noverlap
    window = _hann_window(nperseg)
    window_power = math.fsum(
        w * w for w in window
    )

    if window_power <= EPSILON:
        raise InvalidSignalError("Fenêtre dégénérée.")

    n_segments = 0
    accumulator = None

    start = 0
    while start + nperseg <= len(x):

        segment = x[start:start + nperseg]
        segment_mean = mean(segment)

        windowed = [
            (segment[i] - segment_mean) * window[i]
            for i in range(nperseg)
        ]

        if _HAS_NUMPY:
            spectrum = np.fft.rfft(np.asarray(windowed))
            power = (spectrum.real ** 2 + spectrum.imag ** 2)
        else:
            spectrum = fft_cooley_tukey(windowed)
            half = nperseg // 2 + 1
            power = [
                (abs(spectrum[i]) ** 2)
                for i in range(half)
            ]

        if accumulator is None:
            accumulator = [float(p) for p in power]
        else:
            for i, value in enumerate(power):
                accumulator[i] += float(value)

        n_segments += 1
        start += step

    if n_segments == 0 or accumulator is None:
        raise InsufficientDataError(
            "Aucun segment complet pour Welch."
        )

    n_freq = len(accumulator)
    scale = 1.0 / (sampling_hz * window_power)

    psd = [
        (accumulator[i] / n_segments) * scale
        for i in range(n_freq)
    ]

    # Doubler les composantes hors DC et Nyquist
    if n_freq > 2:
        for i in range(1, n_freq - 1):
            psd[i] *= 2.0

    freqs = [
        i * sampling_hz / nperseg
        for i in range(n_freq)
    ]

    return freqs, psd


def _hann_window(n: int) -> List[float]:
    if n <= 1:
        return [1.0] * n

    return [
        0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n - 1)))
        for i in range(n)
    ]


def band_power(
    frequencies: Sequence[float],
    psd: Sequence[float],
    low_hz: float,
    high_hz: float,
) -> float:
    """
    Intègre la PSD sur une bande fréquentielle par la méthode
    des trapèzes.
    """
    if len(frequencies) != len(psd):
        raise InvalidSignalError("Fréquences et PSD incompatibles.")

    if low_hz >= high_hz:
        raise InvalidSignalError("Bande invalide.")

    total = 0.0

    for i in range(len(frequencies) - 1):
        f0 = frequencies[i]
        f1 = frequencies[i + 1]

        if f1 <= low_hz or f0 >= high_hz:
            continue

        a = max(f0, low_hz)
        b = min(f1, high_hz)

        if b <= a:
            continue

        # Interpolation linéaire aux bornes
        if f1 > f0:
            slope = (psd[i + 1] - psd[i]) / (f1 - f0)
            p_a = psd[i] + slope * (a - f0)
            p_b = psd[i] + slope * (b - f0)
        else:
            p_a = psd[i]
            p_b = psd[i]

        total += 0.5 * (p_a + p_b) * (b - a)

    return total


def detrend_smoothness_priors(
    values: Sequence[float],
    lambda_: float = 500.0,
) -> List[float]:
    """
    Détrending par "smoothness priors" (Tarvainen 2002).

    Résout (I + lambda^2 D2^T D2) z = y, où D2 est la matrice
    des secondes différences.

    Implémentation par gradient conjugué sur le système
    normal, sans dépendance externe.
    """
    _require_numpy()

    y = np.asarray(values, dtype=float)
    n = len(y)

    if n < 5:
        return list(values)

    # Matrice D2 (n-2, n)
    # z_i - 2 z_{i+1} + z_{i+2}
    # On résout (I + lambda^2 D2^T D2) z = y
    # par gradient conjugué.

    def matvec(z: np.ndarray) -> np.ndarray:
        # D2 z
        d2 = z[:-2] - 2.0 * z[1:-1] + z[2:]
        # D2^T (D2 z) : dimensions n
        result = np.zeros(n, dtype=float)
        result[:-2] += d2
        result[1:-1] -= 2.0 * d2
        result[2:] += d2
        return z + (lambda_ ** 2) * result

    z = y.copy()
    r = y - matvec(z)
    p = r.copy()
    rs_old = float(np.dot(r, r))

    for _ in range(min(n, 200)):
        if rs_old < 1e-12:
            break

        Ap = matvec(p)
        denom = float(np.dot(p, Ap))

        if abs(denom) < 1e-20:
            break

        alpha = rs_old / denom
        z = z + alpha * p
        r = r - alpha * Ap
        rs_new = float(np.dot(r, r))

        if math.sqrt(rs_new) < 1e-9:
            break

        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new

    return z.tolist()


def lowpass_moving_average(
    values: Sequence[float],
    window_samples: int,
) -> List[float]:
    """
    Filtre passe-bas par moyenne glissante centrée.
    """
    x = validate_vector(values, "values", 1)
    n = len(x)

    if window_samples < 1:
        raise InvalidSignalError("Fenêtre invalide.")

    if window_samples > n:
        window_samples = n

    half = window_samples // 2

    # Padding par réflexion
    padded = (
        list(reversed(x[:half]))
        + list(x)
        + list(reversed(x[-(window_samples - half - 1):]))
    )

    result = []

    for i in range(n):
        start = i
        end = i + window_samples
        result.append(mean(padded[start:end]))

    return result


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
    corrected_ectopic_count: int = 0
    artifact_fraction: float = 0.0


def detect_ectopic_malik(
    rr_ms: Sequence[float],
    threshold_fraction: float = 0.20,
) -> List[bool]:
    """
    Détection d'ectopies selon le critère de Malik :
    un intervalle est ectopique s'il diffère de plus de
    threshold_fraction d'une moyenne mobile de référence.

    Retourne un booléen par intervalle (True = ectopique).
    """
    n = len(rr_ms)

    if n < 5:
        return [False] * n

    window = min(5, n)
    results = []

    for i in range(n):
        start = max(0, i - window // 2)
        end = min(n, i + window // 2 + 1)
        local = list(rr_ms[start:end])
        local_median = median(local)

        if local_median <= EPSILON:
            results.append(False)
            continue

        deviation = abs(rr_ms[i] - local_median) / local_median
        results.append(deviation > threshold_fraction)

    return results


def build_nn_series(
    r_peak_times_seconds: Sequence[float],
    interval_labels: Sequence[str],
    auto_correct_ectopic: bool = False,
) -> NNSeries:
    """
    Construit les intervalles NN à partir de temps d'ondes R.

    Les étiquettes portent sur les intervalles successifs.
    Seuls les intervalles étiquetés 'normal' sont conservés.

    Si auto_correct_ectopic est activé, les intervalles
    étiquetés 'ectopic' ou détectés par Malik sont interpolés
    à partir des voisins (par moyenne).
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
    corrected_count = 0

    for time_value, rr, label in zip(
        rr_times,
        rr_values,
        rr_labels,
    ):
        if label == "normal":
            valid_times.append(time_value)
            valid_values.append(rr)
        elif auto_correct_ectopic and label in (
            "ectopic", "extra", "arrhythmia"
        ):
            valid_times.append(time_value)
            valid_values.append(rr)
            corrected_count += 1

    if len(valid_values) < 2:
        raise InsufficientDataError(
            "Moins de deux intervalles NN normaux."
        )

    # Détection d'ectopies résiduelles et correction par interpolation
    if auto_correct_ectopic and len(valid_values) >= 5:
        flagged = detect_ectopic_malik(valid_values)
        corrected = list(valid_values)
        for i, is_ectopic in enumerate(flagged):
            if is_ectopic and 0 < i < len(valid_values) - 1:
                corrected[i] = (
                    valid_values[i - 1] + valid_values[i + 1]
                ) / 2.0
        valid_values = corrected

    gaps = [
        valid_times[index] - valid_times[index - 1]
        for index in range(1, len(valid_times))
    ]

    artifact_fraction = (
        sum(1 for l in rr_labels if l == "artifact") / total
        if total > 0 else 0.0
    )

    return NNSeries(
        times=tuple(valid_times),
        values_ms=tuple(valid_values),
        labels=tuple(rr_labels),
        valid_fraction=len(valid_values) / total,
        excluded_fraction=1.0 - len(valid_values) / total,
        longest_valid_gap=max(gaps) if gaps else 0.0,
        corrected_ectopic_count=corrected_count,
        artifact_fraction=artifact_fraction,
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

    max_gap_seconds = validate_positive_number(
        max_gap_seconds,
        "max_gap_seconds",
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

    sampling_hz = validate_positive_number(
        sampling_hz,
        "sampling_hz",
    )

    if not math.isfinite(start) or not math.isfinite(end):
        raise InvalidSignalError(
            "Bornes temporelles non finies."
        )

    if end <= start:
        raise InvalidSignalError(
            "Intervalle temporel invalide."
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
# HRV — ANALYSE TEMPORELLE
# ===========================================================================

@dataclass(frozen=True)
class HRVTimeDomain:

    mean_nn_ms: float
    sdnn_ms: float
    rmssd_ms: float
    pnn50: float
    pnn20: float
    hr_bpm: float
    cv_fraction: float
    median_nn_ms: float
    min_nn_ms: float
    max_nn_ms: float
    tinin_ms: Optional[float]


def hrv_time_domain(
    nn_values_ms: Sequence[float],
) -> HRVTimeDomain:
    """
    Indices HRV temporels classiques.

    Référence : Task Force ESC/NASPE 1996.
    """
    nn = validate_vector(nn_values_ms, "nn_values_ms", 2)

    nn_mean = mean(nn)
    sdnn = std(nn)

    diffs = [
        nn[i + 1] - nn[i]
        for i in range(len(nn) - 1)
    ]

    sq_diffs = math.fsum(d * d for d in diffs)

    rmssd = math.sqrt(sq_diffs / len(diffs)) if diffs else 0.0

    abs_diffs = [abs(d) for d in diffs]

    pnn50 = (
        sum(1 for d in abs_diffs if d > 50.0) / len(diffs)
        if diffs else 0.0
    )

    pnn20 = (
        sum(1 for d in abs_diffs if d > 20.0) / len(diffs)
        if diffs else 0.0
    )

    hr = 60000.0 / nn_mean if nn_mean > EPSILON else 0.0

    cv = sdnn / nn_mean if nn_mean > EPSILON else 0.0

    tinin = _compute_tinin(nn)

    return HRVTimeDomain(
        mean_nn_ms=nn_mean,
        sdnn_ms=sdnn,
        rmssd_ms=rmssd,
        pnn50=pnn50,
        pnn20=pnn20,
        hr_bpm=hr,
        cv_fraction=cv,
        median_nn_ms=median(nn),
        min_nn_ms=min(nn),
        max_nn_ms=max(nn),
        tinin_ms=tinin,
    )


def _compute_tinin(nn_ms: Sequence[float]) -> Optional[float]:
    """
    TINN : largeur de la base de la distribution NN,
    approximée par un histogramme triangulaire.

    Estimation : (max - min) ajustée sur la densité.
    """
    if len(nn_ms) < 20:
        return None

    bin_count = max(5, int(math.sqrt(len(nn_ms))))

    lo = min(nn_ms)
    hi = max(nn_ms)

    if hi - lo < EPSILON:
        return 0.0

    width = (hi - lo) / bin_count
    bins = [0] * bin_count

    for value in nn_ms:
        index = int((value - lo) / width)
        index = min(bin_count - 1, max(0, index))
        bins[index] += 1

    # Approx : largeur des bins dont le compte > 10 % du max
    peak = max(bins)

    if peak == 0:
        return None

    threshold = 0.10 * peak

    included = [
        i for i, count in enumerate(bins)
        if count >= threshold
    ]

    if not included:
        return None

    return (included[-1] - included[0] + 1) * width


# ===========================================================================
# HRV — ANALYSE FRÉQUENTIELLE
# ===========================================================================

@dataclass(frozen=True)
class HRVFrequencyDomain:

    vlf_power: float
    lf_power: float
    hf_power: float
    total_power: float
    lf_hf_ratio: Optional[float]
    lf_nu: float
    hf_nu: float
    lf_peak_hz: Optional[float]
    hf_peak_hz: Optional[float]


def hrv_frequency_domain(
    nn_values_ms: Sequence[float],
    sampling_hz: float = DEFAULT_GRID_HZ,
) -> HRVFrequencyDomain:
    """
    Analyse spectrale HRV par Welch.

    Le signal NN (en ms) est traité comme une série
    échantillonnée à sampling_hz. Les bandes classiques
    VLF/LF/HF sont intégrées.
    """
    nn = validate_vector(nn_values_ms, "nn_values_ms", 16)
    sampling_hz = validate_positive_number(
        sampling_hz, "sampling_hz"
    )

    # Détrending léger : soustraire la moyenne
    nn_centered = [v - mean(nn) for v in nn]

    # nperseg adapté à la longueur
    nperseg = min(256, max(16, len(nn_centered) // 2))
    nperseg = _next_power_of_two(nperseg)

    if nperseg > len(nn_centered):
        nperseg = len(nn_centered)

    freqs, psd = welch_psd(
        nn_centered,
        sampling_hz=sampling_hz,
        nperseg=nperseg,
    )

    vlf = band_power(
        freqs, psd,
        HRV_VLF_BAND[0], HRV_VLF_BAND[1],
    )

    lf = band_power(
        freqs, psd,
        HRV_LF_BAND[0], HRV_LF_BAND[1],
    )

    hf = band_power(
        freqs, psd,
        HRV_HF_BAND[0], HRV_HF_BAND[1],
    )

    total = vlf + lf + hf

    lf_hf_ratio = None

    if hf > EPSILON:
        lf_hf_ratio = lf / hf

    # Puissances normalisées (LFnu, HFnu) : excluent VLF
    lf_hf_sum = lf + hf

    if lf_hf_sum > EPSILON:
        lf_nu = lf / lf_hf_sum * 100.0
        hf_nu = hf / lf_hf_sum * 100.0
    else:
        lf_nu = 0.0
        hf_nu = 0.0

    lf_peak = _peak_frequency(
        freqs, psd,
        HRV_LF_BAND[0], HRV_LF_BAND[1],
    )

    hf_peak = _peak_frequency(
        freqs, psd,
        HRV_HF_BAND[0], HRV_HF_BAND[1],
    )

    return HRVFrequencyDomain(
        vlf_power=vlf,
        lf_power=lf,
        hf_power=hf,
        total_power=total,
        lf_hf_ratio=lf_hf_ratio,
        lf_nu=lf_nu,
        hf_nu=hf_nu,
        lf_peak_hz=lf_peak,
        hf_peak_hz=hf_peak,
    )


def _peak_frequency(
    freqs: Sequence[float],
    psd: Sequence[float],
    low_hz: float,
    high_hz: float,
) -> Optional[float]:
    best_freq = None
    best_power = -1.0

    for f, p in zip(freqs, psd):
        if low_hz <= f <= high_hz and p > best_power:
            best_power = p
            best_freq = f

    return best_freq


# ===========================================================================
# HRV — ANALYSE NON-LINÉAIRE
# ===========================================================================

@dataclass(frozen=True)
class HRVNonlinear:

    sd1_ms: float
    sd2_ms: float
    sd2_sd1_ratio: Optional[float]
    sampen_2: Optional[float]
    dfa_alpha1: Optional[float]
    dfa_alpha2: Optional[float]
    hurst_exponent: Optional[float]


def hrv_nonlinear(
    nn_values_ms: Sequence[float],
) -> HRVNonlinear:
    """
    Indices HRV non-linéaires : Poincaré, SampEn, DFA, Hurst.

    Certaines mesures (DFA, SampEn) requièrent ~200+ points
    pour une estimation raisonnable ; sinon None.
    """
    nn = validate_vector(nn_values_ms, "nn_values_ms", 4)

    diffs = [
        nn[i + 1] - nn[i]
        for i in range(len(nn) - 1)
    ]

    sd1 = (
        math.sqrt(0.5 * variance(diffs))
        if len(diffs) >= 2 else 0.0
    )

    # SD2 : dérivée de SDNN et SD1
    sdnn = std(nn)

    sd2_sq = 2.0 * sdnn * sdnn - 0.5 * variance(diffs)
    sd2 = math.sqrt(max(0.0, sd2_sq))

    ratio = None
    if sd1 > EPSILON:
        ratio = sd2 / sd1

    sampen = None
    if len(nn) >= 100:
        sampen = _sample_entropy(nn, m=2, r_fraction=0.2)

    dfa1 = None
    dfa2 = None
    if len(nn) >= 200:
        dfa_result = _dfa(nn)
        dfa1 = dfa_result[0]
        dfa2 = dfa_result[1]

    hurst = None
    if len(nn) >= 100:
        hurst = _hurst_rs(nn)

    return HRVNonlinear(
        sd1_ms=sd1,
        sd2_ms=sd2,
        sd2_sd1_ratio=ratio,
        sampen_2=sampen,
        dfa_alpha1=dfa1,
        dfa_alpha2=dfa2,
        hurst_exponent=hurst,
    )


def _sample_entropy(
    values: Sequence[float],
    m: int = 2,
    r_fraction: float = 0.2,
) -> Optional[float]:
    """
    Entropie échantillonnée (Richman & Moorman 2000).

    m : longueur d'embedding
    r_fraction : tolérance relative à l'écart-type
    """
    n = len(values)

    if n < m + 2:
        return None

    sd = std(values)

    if sd <= EPSILON:
        return None

    r = r_fraction * sd

    def count_matches(length: int) -> int:
        count = 0
        for i in range(n - length + 1):
            for j in range(i + 1, n - length + 1):
                match = True
                for k in range(length):
                    if abs(values[i + k] - values[j + k]) > r:
                        match = False
                        break
                if match:
                    count += 1
        return count

    # Version O(n^2) acceptable pour n <= 300
    # Pour de plus grands n, on pourrait vectoriser avec numpy.
    A = count_matches(m + 1)
    B = count_matches(m)

    if B == 0:
        return None

    return -math.log(A / B) if A > 0 else math.log(2 * (m + 1) / n)


def _dfa(
    values: Sequence[float],
) -> Tuple[Optional[float], Optional[float]]:
    """
    Detrended Fluctuation Analysis.

    Retourne (alpha1, alpha2) sur les gammes courtes/longues.
    """
    n = len(values)

    if n < 64:
        return (None, None)

    # Intégration
    center = mean(values)
    integrated = [0.0] * n
    running = 0.0

    for i, value in enumerate(values):
        running += value - center
        integrated[i] = running

    scales_short = list(
        range(DFA_SHORT_RANGE[0], DFA_SHORT_RANGE[1] + 1)
    )
    scales_long = list(
        range(DFA_LONG_RANGE[0], DFA_LONG_RANGE[1] + 1)
    )

    alpha1 = _dfa_fit(integrated, scales_short)
    alpha2 = _dfa_fit(integrated, scales_long)

    return (alpha1, alpha2)


def _dfa_fit(
    integrated: Sequence[float],
    scales: Sequence[int],
) -> Optional[float]:
    n = len(integrated)
    valid_scales = [s for s in scales if s <= n // 2]

    if len(valid_scales) < 3:
        return None

    log_scales = []
    log_fluctuations = []

    for scale in valid_scales:
        fluctuation = _dfa_fluctuation(integrated, scale)

        if fluctuation is None or fluctuation <= EPSILON:
            continue

        log_scales.append(math.log(scale))
        log_fluctuations.append(math.log(fluctuation))

    if len(log_scales) < 2:
        return None

    # Régression linéaire
    n_pts = len(log_scales)
    mean_x = mean(log_scales)
    mean_y = mean(log_fluctuations)

    num = math.fsum(
        (x - mean_x) * (y - mean_y)
        for x, y in zip(log_scales, log_fluctuations)
    )

    den = math.fsum(
        (x - mean_x) ** 2 for x in log_scales
    )

    if den <= EPSILON:
        return None

    return num / den


def _dfa_fluctuation(
    integrated: Sequence[float],
    scale: int,
) -> Optional[float]:
    n = len(integrated)
    segments = n // scale

    if segments < 2:
        return None

    variances = []

    for s in range(segments):
        segment = integrated[s * scale:(s + 1) * scale]
        x = list(range(scale))

        mean_x = mean(x)
        mean_y = mean(segment)

        num = math.fsum(
            (x[i] - mean_x) * (segment[i] - mean_y)
            for i in range(scale)
        )
        den = math.fsum(
            (x[i] - mean_x) ** 2 for i in range(scale)
        )

        slope = num / den if den > EPSILON else 0.0
        intercept = mean_y - slope * mean_x

        residuals = [
            segment[i] - (intercept + slope * x[i])
            for i in range(scale)
        ]

        variances.append(
            math.fsum(r * r for r in residuals) / scale
        )

    if not variances:
        return None

    return math.sqrt(mean(variances))


def _hurst_rs(
    values: Sequence[float],
) -> Optional[float]:
    """
    Estimation de l'exposant de Hurst par analyse R/S.
    """
    n = len(values)

    if n < 32:
        return None

    scales = [8, 16, 32, 64]
    valid_scales = [s for s in scales if s <= n // 2]

    if len(valid_scales) < 2:
        return None

    log_n = []
    log_rs = []

    for scale in valid_scales:
        segments = n // scale
        rs_values = []

        for s in range(segments):
            segment = values[s * scale:(s + 1) * scale]
            segment_mean = mean(segment)
            deviations = [v - segment_mean for v in segment]
            cumulative = []
            running = 0.0

            for dev in deviations:
                running += dev
                cumulative.append(running)

            R = max(cumulative) - min(cumulative)
            S = std(segment)

            if S > EPSILON:
                rs_values.append(R / S)

        if not rs_values:
            continue

        log_n.append(math.log(scale))
        log_rs.append(math.log(mean(rs_values)))

    if len(log_n) < 2:
        return None

    mean_x = mean(log_n)
    mean_y = mean(log_rs)

    num = math.fsum(
        (x - mean_x) * (y - mean_y)
        for x, y in zip(log_n, log_rs)
    )

    den = math.fsum(
        (x - mean_x) ** 2 for x in log_n
    )

    if den <= EPSILON:
        return None

    return num / den


# ===========================================================================
# ANALYSE RESPIRATOIRE
# ===========================================================================

@dataclass(frozen=True)
class RespirationMetrics:

    rate_hz: Optional[float]
    rate_breaths_per_min: Optional[float]
    amplitude: float
    mean_value: float
    regularity: Optional[float]


def respiration_metrics(
    values: Sequence[float],
    sampling_hz: float,
) -> RespirationMetrics:
    """
    Métriques respiratoires.

    La fréquence est estimée par le pic spectral dans la bande
    physiologique [0.05, 0.8] Hz.
    """
    resp = validate_vector(values, "respiration", 8)
    sampling_hz = validate_positive_number(
        sampling_hz, "sampling_hz"
    )

    resp_centered = [v - mean(resp) for v in resp]

    amplitude = max(resp) - min(resp)

    nperseg = min(256, max(16, len(resp_centered) // 2))
    nperseg = _next_power_of_two(nperseg)

    if nperseg > len(resp_centered):
        nperseg = len(resp_centered)

    if nperseg < 8:
        return RespirationMetrics(
            rate_hz=None,
            rate_breaths_per_min=None,
            amplitude=amplitude,
            mean_value=mean(resp),
            regularity=None,
        )

    freqs, psd = welch_psd(
        resp_centered,
        sampling_hz=sampling_hz,
        nperseg=nperseg,
    )

    rate_hz = _peak_frequency(
        freqs, psd,
        RESPIRATION_MIN_HZ, RESPIRATION_MAX_HZ,
    )

    rate_bpm = rate_hz * 60.0 if rate_hz is not None else None

    # Régularité : rapport puissance dans la bande du pic
    # sur puissance totale
    regularity = None
    if rate_hz is not None:
        peak_power = band_power(
            freqs, psd,
            max(RESPIRATION_MIN_HZ, rate_hz * 0.7),
            rate_hz * 1.3,
        )
        total = band_power(
            freqs, psd,
            RESPIRATION_MIN_HZ, RESPIRATION_MAX_HZ,
        )
        if total > EPSILON:
            regularity = peak_power / total

    return RespirationMetrics(
        rate_hz=rate_hz,
        rate_breaths_per_min=rate_bpm,
        amplitude=amplitude,
        mean_value=mean(resp),
        regularity=regularity,
    )


# ===========================================================================
# ANALYSE EDA — SCL, SCR, DÉCOMPOSITION
# ===========================================================================

@dataclass(frozen=True)
class SCRResponse:

    onset_seconds: float
    peak_seconds: float
    amplitude: float
    rise_time: float
    half_recovery_time: Optional[float]


@dataclass(frozen=True)
class EDAMetrics:

    scl_mean: float
    scl_std: float
    scr_count: int
    scr_rate_per_min: float
    mean_scr_amplitude: Optional[float]
    mean_scr_rise_time: Optional[float]
    mean_scr_half_recovery: Optional[float]
    phasic_energy: float
    tonic_energy: float
    phasic_tonic_ratio: Optional[float]
    responses: Tuple[SCRResponse, ...] = field(default_factory=tuple)


def decompose_eda(
    eda_values: Sequence[float],
    sampling_hz: float,
) -> Tuple[List[float], List[float]]:
    """
    Décomposition tonique / phasique approximative par
    filtres passe-bas et passe-haut complémentaires.

    Ne remplace pas cvxEDA ou un algorithme dédié.
    """
    eda = validate_vector(eda_values, "eda", 4)
    sampling_hz = validate_positive_number(
        sampling_hz, "sampling_hz"
    )

    window = max(
        3,
        int(round(sampling_hz / EDA_LOWPASS_HZ)),
    )

    if window > len(eda):
        window = len(eda)

    tonic = lowpass_moving_average(eda, window)

    phasic = [
        eda[i] - tonic[i] for i in range(len(eda))
    ]

    return tonic, phasic


def detect_scr_events(
    phasic_values: Sequence[float],
    sampling_hz: float,
    amplitude_threshold: float = 0.01,
    min_rise_samples: int = 2,
) -> List[SCRResponse]:
    """
    Détection de réponses SCR sur le signal phasique.

    Critères :
        - pic local > amplitude_threshold
        - montée d'au moins min_rise_samples
        - récupération vers le nadir précédent
    """
    phasic = validate_vector(phasic_values, "phasic", 8)
    sampling_hz = validate_positive_number(
        sampling_hz, "sampling_hz"
    )

    n = len(phasic)
    responses = []

    i = 1

    while i < n - 1:
        # Pic local
        if (
            phasic[i] > phasic[i - 1]
            and phasic[i] >= phasic[i + 1]
            and phasic[i] > amplitude_threshold
        ):
            # Chercher le début de la montée
            onset = i
            while onset > 0 and phasic[onset - 1] < phasic[onset]:
                onset -= 1

            rise = i - onset

            if rise < min_rise_samples:
                i += 1
                continue

            # Amplitude pic - nadir
            pre_onset = phasic[onset]
            amplitude = phasic[i] - pre_onset

            if amplitude <= amplitude_threshold:
                i += 1
                continue

            # Demi-récupération : chercher le temps pour
            # redescendre à la moitié de l'amplitude
            half_level = pre_onset + amplitude / 2.0

            half_recovery = None
            j = i + 1
            while j < n:
                if phasic[j] <= half_level:
                    half_recovery = (
                        (j - i) / sampling_hz
                    )
                    break
                j += 1

            responses.append(
                SCRResponse(
                    onset_seconds=onset / sampling_hz,
                    peak_seconds=i / sampling_hz,
                    amplitude=amplitude,
                    rise_time=rise / sampling_hz,
                    half_recovery_time=half_recovery,
                )
            )

            # Sauter à la fin de la réponse
            i = j if j < n else n - 1
            continue

        i += 1

    return responses


def eda_metrics(
    eda_values: Sequence[float],
    sampling_hz: float,
    amplitude_threshold: float = 0.01,
) -> EDAMetrics:
    """
    Métriques EDA complètes.

    La décomposition tonique/phasique est faite localement
    (filtre passe-bas). Pour une décomposition de référence,
    utiliser cvxEDA ou l'approche de Boucsein.
    """
    eda = validate_vector(eda_values, "eda", 8)

    tonic, phasic = decompose_eda(eda, sampling_hz)

    responses = detect_scr_events(
        phasic,
        sampling_hz,
        amplitude_threshold=amplitude_threshold,
    )

    duration_min = len(eda) / sampling_hz / 60.0
    rate = len(responses) / duration_min if duration_min > 0 else 0.0

    amplitudes = [r.amplitude for r in responses]
    rise_times = [r.rise_time for r in responses]
    half_recoveries = [
        r.half_recovery_time for r in responses
        if r.half_recovery_time is not None
    ]

    phasic_energy = math.fsum(p * p for p in phasic)
    tonic_energy = math.fsum(t * t for t in tonic)

    ratio = None
    if tonic_energy > EPSILON:
        ratio = phasic_energy / tonic_energy

    return EDAMetrics(
        scl_mean=mean(tonic),
        scl_std=std(tonic),
        scr_count=len(responses),
        scr_rate_per_min=rate,
        mean_scr_amplitude=(
            mean(amplitudes) if amplitudes else None
        ),
        mean_scr_rise_time=(
            mean(rise_times) if rise_times else None
        ),
        mean_scr_half_recovery=(
            mean(half_recoveries) if half_recoveries else None
        ),
        phasic_energy=phasic_energy,
        tonic_energy=tonic_energy,
        phasic_tonic_ratio=ratio,
        responses=tuple(responses),
    )


# ===========================================================================
# BARORÉFLEXE — MÉTHODE PAR SÉQUENCES
# ===========================================================================

@dataclass(frozen=True)
class BaroreflexResult:

    slope_ms_per_mmhg: Optional[float]
    sequence_count: int
    up_count: int
    down_count: int
    mean_sbp: Optional[float]
    mean_ibi_ms: Optional[float]


def baroreflex_sequences(
    sbp_values: Sequence[float],
    ibi_values_ms: Sequence[float],
    min_length: int = 3,
    correlation_threshold: float = 0.8,
) -> BaroreflexResult:
    """
    BRS par la méthode des séquences (Parati 1988).

    Une séquence est :
        - au moins min_length battements consécutifs ;
        - SBP et IBI variant dans le même sens (up ou down) ;
        - corrélation intra-séquence >= correlation_threshold.

    Le BRS est la pente moyenne (ms/mmHg).
    """
    if len(sbp_values) != len(ibi_values_ms):
        raise InvalidSignalError(
            "SBP et IBI de longueurs différentes."
        )

    n = len(sbp_values)

    if n < min_length + 2:
        raise InsufficientDataError(
            "Trop peu de battements pour BRS."
        )

    sbp = validate_vector(sbp_values, "sbp", min_length + 2)
    ibi = validate_vector(ibi_values_ms, "ibi", min_length + 2)

    slopes = []
    up_count = 0
    down_count = 0

    i = 0

    while i < n - min_length + 1:
        # Chercher un segment monotone
        sbp_segment = sbp[i:i + min_length]
        ibi_segment = ibi[i:i + min_length]

        sbp_diffs = [
            sbp_segment[k + 1] - sbp_segment[k]
            for k in range(min_length - 1)
        ]
        ibi_diffs = [
            ibi_segment[k + 1] - ibi_segment[k]
            for k in range(min_length - 1)
        ]

        all_up = all(
            d > 0 for d in sbp_diffs
        ) and all(d > 0 for d in ibi_diffs)

        all_down = all(
            d < 0 for d in sbp_diffs
        ) and all(d < 0 for d in ibi_diffs)

        if not (all_up or all_down):
            i += 1
            continue

        # Corrélation intra-séquence
        try:
            r = pearson_correlation(
                sbp_segment, ibi_segment,
                "sbp", "ibi",
            )
        except ZeroVarianceError:
            i += 1
            continue

        if abs(r) < correlation_threshold:
            i += 1
            continue

        # Pente de régression linéaire
        mean_sbp = mean(sbp_segment)
        mean_ibi = mean(ibi_segment)

        num = math.fsum(
            (sbp_segment[k] - mean_sbp)
            * (ibi_segment[k] - mean_ibi)
            for k in range(min_length)
        )
        den = math.fsum(
            (sbp_segment[k] - mean_sbp) ** 2
            for k in range(min_length)
        )

        if den <= EPSILON:
            i += 1
            continue

        slope = num / den
        slopes.append(slope)

        if all_up:
            up_count += 1
        else:
            down_count += 1

        i += min_length

    if not slopes:
        return BaroreflexResult(
            slope_ms_per_mmhg=None,
            sequence_count=0,
            up_count=up_count,
            down_count=down_count,
            mean_sbp=mean(sbp),
            mean_ibi_ms=mean(ibi),
        )

    return BaroreflexResult(
        slope_ms_per_mmhg=mean(slopes),
        sequence_count=len(slopes),
        up_count=up_count,
        down_count=down_count,
        mean_sbp=mean(sbp),
        mean_ibi_ms=mean(ibi),
    )


# ===========================================================================
# RSA ET COUPLAGE CARDIORESPIRATOIRE
# ===========================================================================

@dataclass(frozen=True)
class RSAMetrics:

    amplitude_ms: Optional[float]
    hf_power_ln: Optional[float]
    respiratory_band_power: Optional[float]
    coherence_peak: Optional[float]
    coherence_peak_hz: Optional[float]


def respiratory_sinus_arrhythmia(
    nn_values_ms: Sequence[float],
    respiration_values: Sequence[float],
    sampling_hz: float,
) -> RSAMetrics:
    """
    Métriques RSA :
        - amplitude : pic-à-pic de la composante HF du NN ;
        - puissance HF (log) ;
        - cohérence croisée NN-respiration.
    """
    nn = validate_vector(nn_values_ms, "nn", 16)
    resp = validate_vector(respiration_values, "resp", 16)

    if len(nn) != len(resp):
        raise InvalidSignalError(
            "NN et respiration de longueurs différentes."
        )

    sampling_hz = validate_positive_number(
        sampling_hz, "sampling_hz"
    )

    nn_centered = [v - mean(nn) for v in nn]
    resp_centered = [v - mean(resp) for v in resp]

    nperseg = min(256, max(16, len(nn) // 2))
    nperseg = _next_power_of_two(nperseg)

    if nperseg > len(nn):
        nperseg = len(nn)

    if nperseg < 16:
        return RSAMetrics(
            amplitude_ms=None,
            hf_power_ln=None,
            respiratory_band_power=None,
            coherence_peak=None,
            coherence_peak_hz=None,
        )

    freqs, psd_nn = welch_psd(
        nn_centered,
        sampling_hz=sampling_hz,
        nperseg=nperseg,
    )

    _, psd_resp = welch_psd(
        resp_centered,
        sampling_hz=sampling_hz,
        nperseg=nperseg,
    )

    hf_power = band_power(
        freqs, psd_nn,
        HRV_HF_BAND[0], HRV_HF_BAND[1],
    )

    resp_band_power = band_power(
        freqs, psd_resp,
        RESPIRATION_MIN_HZ, RESPIRATION_MAX_HZ,
    )

    hf_ln = math.log(hf_power) if hf_power > EPSILON else None

    # Amplitude RSA = sqrt(2 * HF_power) en ms (approx)
    amplitude = (
        math.sqrt(2.0 * hf_power)
        if hf_power > EPSILON else None
    )

    # Cohérence croisée
    coherence, peak_hz = _magnitude_squared_coherence(
        nn_centered,
        resp_centered,
        sampling_hz,
        nperseg,
    )

    peak_coherence = None
    if coherence is not None and peak_hz is not None:
        # Chercher la cohérence dans la bande HF
        in_band = [
            c for f, c in zip(coherence, peak_hz)
            if HRV_HF_BAND[0] <= f <= HRV_HF_BAND[1]
        ]
        if in_band:
            peak_coherence = max(in_band)

    return RSAMetrics(
        amplitude_ms=amplitude,
        hf_power_ln=hf_ln,
        respiratory_band_power=resp_band_power,
        coherence_peak=peak_coherence,
        coherence_peak_hz=peak_hz,
    )


def _magnitude_squared_coherence(
    x: Sequence[float],
    y: Sequence[float],
    sampling_hz: float,
    nperseg: int,
) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    """
    Cohérence croisée normalisée |Sxy|^2 / (Sxx * Syy)
    par la méthode de Welch.
    """
    n = len(x)

    if len(y) != n or n < nperseg:
        return (None, None)

    step = nperseg // 2
    window = _hann_window(nperseg)
    window_power = math.fsum(w * w for w in window)

    if window_power <= EPSILON:
        return (None, None)

    sxx = None
    syy = None
    sxy_re = None
    sxy_im = None
    n_segments = 0

    start = 0

    while start + nperseg <= n:
        x_seg = x[start:start + nperseg]
        y_seg = y[start:start + nperseg]

        mx = mean(x_seg)
        my = mean(y_seg)

        xw = [(x_seg[i] - mx) * window[i] for i in range(nperseg)]
        yw = [(y_seg[i] - my) * window[i] for i in range(nperseg)]

        if _HAS_NUMPY:
            X = np.fft.rfft(np.asarray(xw))
            Y = np.fft.rfft(np.asarray(yw))
            sxx_seg = X.real ** 2 + X.imag ** 2
            syy_seg = Y.real ** 2 + Y.imag ** 2
            sxy_seg_re = X.real * Y.real + X.imag * Y.imag
            sxy_seg_im = X.imag * Y.real - X.real * Y.imag
        else:
            X = fft_cooley_tukey(xw)
            Y = fft_cooley_tukey(yw)
            half = nperseg // 2 + 1
            sxx_seg = [abs(X[i]) ** 2 for i in range(half)]
            syy_seg = [abs(Y[i]) ** 2 for i in range(half)]
            sxy_seg_re = [
                X[i].real * Y[i].real + X[i].imag * Y[i].imag
                for i in range(half)
            ]
            sxy_seg_im = [
                X[i].imag * Y[i].real - X[i].real * Y[i].imag
                for i in range(half)
            ]

        if sxx is None:
            sxx = [float(v) for v in sxx_seg]
            syy = [float(v) for v in syy_seg]
            sxy_re = [float(v) for v in sxy_seg_re]
            sxy_im = [float(v) for v in sxy_seg_im]
        else:
            for i in range(len(sxx)):
                sxx[i] += float(sxx_seg[i])
                syy[i] += float(syy_seg[i])
                sxy_re[i] += float(sxy_seg_re[i])
                sxy_im[i] += float(sxy_seg_im[i])

        n_segments += 1
        start += step

    if n_segments == 0 or sxx is None:
        return (None, None)

    coherence = []

    for i in range(len(sxx)):
        denom = sxx[i] * syy[i]
        if denom <= EPSILON:
            coherence.append(0.0)
        else:
            mag_sq = sxy_re[i] ** 2 + sxy_im[i] ** 2
            coherence.append(min(1.0, mag_sq / denom))

    freqs = [
        i * sampling_hz / nperseg
        for i in range(len(coherence))
    ]

    return (coherence, freqs)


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
    sbp_mmhg: Optional[Tuple[float, ...]] = None
    sampling_hz: float = DEFAULT_GRID_HZ
    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS


def synchronize_physiology(
    nn: NNSeries,
    respiration_times: Sequence[float],
    respiration_values: Sequence[float],
    eda_times: Sequence[float],
    eda_tonic_values: Sequence[float],
    eda_phasic_values: Sequence[float],
    sampling_hz: float = DEFAULT_GRID_HZ,
    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS,
    sbp_times: Optional[Sequence[float]] = None,
    sbp_values: Optional[Sequence[float]] = None,
) -> SynchronizedPhysiology:
    """
    Synchronise les séries sur une grille temporelle commune.

    SBP est optionnelle (pour la BRS).
    """
    rt = validate_times(
        respiration_times, "respiration_times"
    )
    et = validate_times(eda_times, "eda_times")

    rv = validate_vector(
        respiration_values, "respiration_values"
    )
    tonic = validate_vector(
        eda_tonic_values, "eda_tonic_values"
    )
    phasic = validate_vector(
        eda_phasic_values, "eda_phasic_values"
    )

    if len(rt) != len(rv):
        raise InvalidSignalError(
            "Temps et respiration incompatibles."
        )

    if len(et) != len(tonic) or len(et) != len(phasic):
        raise InvalidSignalError(
            "Temps et séries EDA incompatibles."
        )

    sampling_hz = validate_positive_number(
        sampling_hz, "sampling_hz"
    )
    max_gap_seconds = validate_positive_number(
        max_gap_seconds, "max_gap_seconds"
    )

    start = max(nn.times[0], rt[0], et[0])
    end = min(nn.times[-1], rt[-1], et[-1])

    sbp_grid = None

    if sbp_times is not None and sbp_values is not None:
        st = validate_times(sbp_times, "sbp_times")
        sv = validate_vector(sbp_values, "sbp_values")

        if len(st) != len(sv):
            raise InvalidSignalError(
                "Temps et SBP incompatibles."
            )

        start = max(start, st[0])
        end = min(end, st[-1])

    grid = make_regular_grid(start, end, sampling_hz)

    if len(grid) < 3:
        raise InsufficientDataError(
            "Grille commune trop courte."
        )

    nn_values = interpolate_linear(
        nn.times, nn.values_ms, grid, max_gap_seconds
    )

    respiration = interpolate_linear(
        rt, rv, grid, max_gap_seconds
    )

    eda_tonic = interpolate_linear(
        et, tonic, grid, max_gap_seconds
    )

    eda_phasic = interpolate_linear(
        et, phasic, grid, max_gap_seconds
    )

    if sbp_times is not None and sbp_values is not None:
        sbp_grid = interpolate_linear(
            st, sv, grid, max_gap_seconds
        )

    return SynchronizedPhysiology(
        times=tuple(grid),
        nn_ms=tuple(nn_values),
        respiration=tuple(respiration),
        eda_tonic=tuple(eda_tonic),
        eda_phasic=tuple(eda_phasic),
        sbp_mmhg=tuple(sbp_grid) if sbp_grid else None,
        sampling_hz=sampling_hz,
        max_gap_seconds=max_gap_seconds,
    )


# ===========================================================================
# INDICE DE COUPLAGE INSTANTANÉ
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

    if not signals:
        raise InvalidSignalError(
            "Au moins un signal est requis."
        )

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
        value / total for value in contributions
    ]

    denominator = math.fsum(
        value * value for value in probabilities
    )

    diversity = (
        1.0 / denominator
        if denominator > EPSILON else None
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
# INDICES DE QUALITÉ (SQI)
# ===========================================================================

@dataclass(frozen=True)
class SignalQualityIndex:

    modality: str
    completeness: float
    variance_ratio: float
    clipping_fraction: float
    overall_sqi: float


def signal_quality_index(
    values: Sequence[float],
    name: str,
    expected_fraction: float = 1.0,
) -> SignalQualityIndex:
    """
    Indice de qualité de signal simple.

    Composantes :
        - complétude (1 - fraction NaN / manquants)
        - variance normalisée (heuristique : trop faible = plat)
        - fraction d'écrêtage (valeurs égales aux bornes)
    """
    if not values:
        raise InsufficientDataError("Signal vide.")

    n = len(values)

    numeric = []
    missing = 0

    for value in values:
        try:
            v = float(value)
            if math.isfinite(v):
                numeric.append(v)
            else:
                missing += 1
        except (TypeError, ValueError):
            missing += 1

    completeness = len(numeric) / n

    if len(numeric) < 2:
        return SignalQualityIndex(
            modality=name,
            completeness=completeness,
            variance_ratio=0.0,
            clipping_fraction=1.0,
            overall_sqi=0.0,
        )

    # Variance en fraction de la variance attendue (approx)
    v = variance(numeric)
    mean_val = mean(numeric)
    expected_var = (mean_val ** 2) if mean_val > EPSILON else 1.0

    variance_ratio = min(1.0, v / (expected_var * 4.0))

    # Écrêtage : valeurs égales au min ou au max (sur plus de
    # 5 % de l'échantillon -> suspect)
    min_v = min(numeric)
    max_v = max(numeric)

    at_bounds = sum(
        1 for v in numeric
        if abs(v - min_v) < 1e-9 or abs(v - max_v) < 1e-9
    )

    clipping = at_bounds / len(numeric)

    overall = (
        completeness * 0.5
        + variance_ratio * 0.3
        + (1.0 - clipping) * 0.2
    )

    return SignalQualityIndex(
        modality=name,
        completeness=completeness,
        variance_ratio=variance_ratio,
        clipping_fraction=clipping,
        overall_sqi=overall,
    )


# ===========================================================================
# ANALYSE PAR FENÊTRES — ÉTENDUE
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
    hrv_time: Optional[HRVTimeDomain] = None
    hrv_freq: Optional[HRVFrequencyDomain] = None
    hrv_nonlinear: Optional[HRVNonlinear] = None
    respiration: Optional[RespirationMetrics] = None
    eda: Optional[EDAMetrics] = None
    rsa: Optional[RSAMetrics] = None


def analyze_synchronized_windows(
    data: SynchronizedPhysiology,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    compute_full_audit: bool = True,
) -> List[WindowResult]:
    """
    Analyse par fenêtres glissantes non-recouvrantes.

    Si compute_full_audit est True, calcule HRV, respiration,
    EDA et RSA par fenêtre.
    """
    window_seconds = validate_positive_number(
        window_seconds, "window_seconds"
    )

    samples_per_window = int(
        round(window_seconds * data.sampling_hz)
    )

    if samples_per_window < 3:
        raise InvalidSignalError("Fenêtre trop courte.")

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
        respiration = data.respiration[start_index:end_index]
        tonic = data.eda_tonic[start_index:end_index]
        phasic = data.eda_phasic[start_index:end_index]

        try:
            coupling = compute_coupling(
                [respiration, tonic, phasic],
                nn,
                ["respiration", "eda_tonic", "eda_phasic"],
            )

            hrv_time = None
            hrv_freq = None
            hrv_nl = None
            resp_metrics = None
            eda_metrics_result = None
            rsa = None

            if compute_full_audit:
                try:
                    hrv_time = hrv_time_domain(nn)
                except (InsufficientDataError, ZeroVarianceError):
                    pass

                try:
                    hrv_freq = hrv_frequency_domain(
                        nn, data.sampling_hz
                    )
                except (InsufficientDataError, ZeroVarianceError):
                    pass

                try:
                    hrv_nl = hrv_nonlinear(nn)
                except (InsufficientDataError, ZeroVarianceError):
                    pass

                try:
                    resp_metrics = respiration_metrics(
                        respiration, data.sampling_hz
                    )
                except (InsufficientDataError, ZeroVarianceError):
                    pass

                try:
                    eda_metrics_result = eda_metrics(
                        tonic, data.sampling_hz
                    )
                except (InsufficientDataError, ZeroVarianceError):
                    pass

                try:
                    rsa = respiratory_sinus_arrhythmia(
                        nn, respiration, data.sampling_hz
                    )
                except (InsufficientDataError, ZeroVarianceError):
                    pass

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
                    hrv_time=hrv_time,
                    hrv_freq=hrv_freq,
                    hrv_nonlinear=hrv_nl,
                    respiration=resp_metrics,
                    eda=eda_metrics_result,
                    rsa=rsa,
                )
            )

        except (ZeroVarianceError, NonEstimableError) as exc:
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

    x_values = validate_vector(x, "x", 4)
    y_values = validate_vector(y, "y", 4)

    if len(x_values) != len(y_values):
        raise InsufficientDataError(
            "Vecteurs incompatibles ou trop courts."
        )

    if not isinstance(permutations, int) or permutations < 1:
        raise InvalidSignalError(
            "Nombre de permutations invalide."
        )

    if (
        not isinstance(min_shift, int)
        or min_shift < 1
        or min_shift >= len(y_values)
    ):
        raise InvalidSignalError("min_shift invalide.")

    observed = pearson_correlation(x_values, y_values)

    rng = random.Random(seed)

    shifts = list(
        range(min_shift, len(y_values) - min_shift + 1)
    )

    if not shifts:
        raise InsufficientDataError(
            "Aucun décalage admissible."
        )

    null_values = []

    for _ in range(permutations):
        shifted = circular_shift(
            y_values, rng.choice(shifts)
        )
        try:
            null_values.append(
                pearson_correlation(x_values, shifted)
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
# ANALYSE DU COUPLAGE RETARDÉ
# ===========================================================================

def analyze_lagged_coupling(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
    max_lag: int = DEFAULT_MAX_LAG,
    alpha: float = DEFAULT_LAG_ALPHA,
) -> Dict[str, object]:
    """
    Recherche le meilleur décalage de chaque signal par rapport
    à une référence, puis compare Phi observé à des substituts
    circulaires de la référence.

    Convention de décalage :
        lag > 0 : le signal est lu plus loin dans le temps.
        lag < 0 : le signal est lu plus tôt.

    Calcul :
        phi_k = max_lag r_k(lag)^2
        Phi = sum(phi_k)
        p_k = phi_k / Phi
        D_eff = 1 / sum(p_k^2)

    D_eff est retourné uniquement lorsque p_value <= alpha.
    """
    if (
        not isinstance(max_lag, int)
        or isinstance(max_lag, bool)
        or max_lag < 0
    ):
        raise InvalidSignalError(
            "max_lag doit être un entier positif ou nul."
        )

    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError("alpha doit être numérique.") from exc

    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise InvalidSignalError(
            "alpha doit être strictement compris entre 0 et 1."
        )

    ref = validate_vector(
        reference, "reference", minimum_length=3
    )

    n = len(ref)
    L = max_lag

    if not signals:
        raise InvalidSignalError(
            "Au moins un signal est requis."
        )

    validated_signals = [
        validate_vector(signal, f"signal_{index}", minimum_length=3)
        for index, signal in enumerate(signals)
    ]

    if any(len(s) != n for s in validated_signals):
        raise InvalidSignalError("Longueurs incompatibles.")

    if n < max(1200, 29 * (2 * L + 1)):
        raise InvalidSignalError(
            "Série trop courte pour ce test."
        )

    shifts = list(range(2 * L + 1, n - 2 * L))

    if not shifts:
        raise InsufficientDataError(
            "Aucun substitut circulaire admissible."
        )

    stride = max(
        1,
        (len(shifts) + DEFAULT_LAG_NULL_MAX - 1)
        // DEFAULT_LAG_NULL_MAX,
    )

    shifts = shifts[::stride]

    def best(
        signal: Sequence[float],
        ref_values: Sequence[float],
    ) -> Tuple[float, int]:
        core = ref_values[L:n - L]
        found = None

        for lag in sorted(
            range(-L, L + 1),
            key=lambda value: (abs(value), value),
        ):
            segment = signal[L + lag:n - L + lag]
            try:
                correlation = pearson_correlation(segment, core)
            except ZeroVarianceError:
                continue

            contribution = correlation * correlation

            if (
                found is None
                or contribution > found[0] + 1e-9
            ):
                found = (contribution, lag)

        if found is None:
            raise NonEstimableError(
                "Aucun décalage estimable."
            )

        return found

    observed = [
        best(signal, ref) for signal in validated_signals
    ]

    phi = math.fsum(c for c, _ in observed)

    null = []

    for shift in shifts:
        shifted_reference = circular_shift(ref, shift)
        try:
            null_value = math.fsum(
                best(signal, shifted_reference)[0]
                for signal in validated_signals
            )
        except NonEstimableError:
            continue
        null.append(null_value)

    if not null:
        raise NonEstimableError(
            "Aucun substitut circulaire estimable."
        )

    extreme = sum(
        value >= phi - 1e-12 for value in null
    )

    p_value = (1 + extreme) / (1 + len(null))

    contributions = [c for c, _ in observed]
    lags = [lag for _, lag in observed]

    probabilities = []
    d_eff = None

    if phi > EPSILON:
        probabilities = [
            contribution / phi for contribution in contributions
        ]

        if p_value <= alpha:
            denominator = math.fsum(
                probability * probability
                for probability in probabilities
            )
            if denominator > EPSILON:
                d_eff = 1.0 / denominator

    return {
        "phi": phi,
        "p_value": p_value,
        "d_eff": d_eff,
        "lags": lags,
        "contributions": contributions,
        "probabilities": probabilities,
        "null_count": len(null),
        "null_mean": mean(null),
        "null_max": max(null),
        "alpha": alpha,
        "max_lag": L,
        "estimable": True,
        "significant": p_value <= alpha,
        "inference_status": (
            "exploratory_threshold_met"
            if p_value <= alpha
            else "threshold_not_met"
        ),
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

    x_values = validate_vector(x, "x", 6)
    y_values = validate_vector(y, "y", 6)

    if len(x_values) != len(y_values):
        raise InvalidSignalError("Vecteurs incompatibles.")

    if (
        not isinstance(block_size, int)
        or block_size < 1
        or block_size > len(x_values)
    ):
        raise InvalidSignalError("Taille de bloc invalide.")

    if not isinstance(bootstraps, int) or bootstraps < 1:
        raise InvalidSignalError(
            "Nombre de réplications invalide."
        )

    if not 0.0 < confidence < 1.0:
        raise InvalidSignalError("Confiance invalide.")

    rng = random.Random(seed)
    n = len(x_values)

    correlations = []

    for _ in range(bootstraps):
        sample_x = []
        sample_y = []

        while len(sample_x) < n:
            start = rng.randrange(n)

            for offset in range(block_size):
                index = (start + offset) % n
                sample_x.append(x_values[index])
                sample_y.append(y_values[index])

                if len(sample_x) >= n:
                    break

        try:
            correlations.append(
                pearson_correlation(sample_x, sample_y)
            )
        except ZeroVarianceError:
            continue

    if len(correlations) < max(10, bootstraps // 2):
        raise NonEstimableError(
            "Bootstrap insuffisamment estimable."
        )

    correlations.sort()

    tail = (1.0 - confidence) / 2.0
    lower_index = int(tail * (len(correlations) - 1))
    upper_index = int((1.0 - tail) * (len(correlations) - 1))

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
    sbp_sampling_hz: Optional[float] = None
    age_years: Optional[float] = None
    sex: Optional[str] = None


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

    for value in frequencies:
        validate_positive_number(value, "sampling_frequency")

    if metadata.sbp_sampling_hz is not None:
        validate_positive_number(
            metadata.sbp_sampling_hz, "sbp_sampling_hz"
        )

    if metadata.age_years is not None:
        if metadata.age_years < 0 or metadata.age_years > 130:
            raise InvalidSignalError(
                "Âge hors domaine physiologique."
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
        item.effective_diversity for item in valid
    ]
    coupling = [item.total_coupling for item in valid]
    nn_amplitude = [item.nn_rms_ms for item in valid]

    # HRV agrégée
    sdnn_values = [
        item.hrv_time.sdnn_ms for item in valid
        if item.hrv_time is not None
    ]
    rmssd_values = [
        item.hrv_time.rmssd_ms for item in valid
        if item.hrv_time is not None
    ]
    lf_hf_values = [
        item.hrv_freq.lf_hf_ratio for item in valid
        if item.hrv_freq is not None
        and item.hrv_freq.lf_hf_ratio is not None
    ]

    return {
        "window_count": len(windows),
        "estimable_count": len(valid),
        "unestimable_count": len(invalid),
        "mean_effective_diversity": mean(diversity),
        "mean_total_coupling": mean(coupling),
        "mean_nn_rms_ms": mean(nn_amplitude),
        "diversity_range": (min(diversity), max(diversity)),
        "mean_sdnn_ms": (
            mean(sdnn_values) if sdnn_values else None
        ),
        "mean_rmssd_ms": (
            mean(rmssd_values) if rmssd_values else None
        ),
        "mean_lf_hf_ratio": (
            mean(lf_hf_values) if lf_hf_values else None
        ),
        "reasons": [
            item.reason
            for item in invalid
            if item.reason is not None
        ],
    }


# ===========================================================================
# DÉMONSTRATION SYNTHÉTIQUE RÉALISTE
# ===========================================================================

def generate_realistic_physiology(
    duration_seconds: float = 300.0,
    sampling_hz: float = DEFAULT_GRID_HZ,
    seed: int = DEFAULT_SEED,
) -> Dict[str, object]:
    """
    Génère une physiologie synthétique PLUS réaliste que la
    version 3.1 :

        - HR (NN) avec variabilité RSA, LF et bruit ;
        - respiration couplée (RSA) ;
        - EDA avec tonique lent + événements SCR ;
        - SBP pour la BRS.

    Aucune hypothèse biologique n'est validée par ces données.
    """
    rng = random.Random(seed)

    n = int(duration_seconds * sampling_hz)
    t = [i / sampling_hz for i in range(n)]

    # Respiration : ~0.25 Hz avec variation lente de fréquence
    resp_freq_base = 0.25
    resp_freq_slow = 0.02
    respiration = []
    resp_phase = 0.0

    for i in range(n):
        fr = resp_freq_base + 0.05 * math.sin(
            2.0 * math.pi * resp_freq_slow * t[i]
        )
        resp_phase += 2.0 * math.pi * fr / sampling_hz
        value = (
            math.sin(resp_phase)
            + 0.15 * math.sin(2.0 * resp_phase)
            + rng.gauss(0.0, 0.1)
        )
        respiration.append(value)

    # NN : composante lente (LF) + RSA + bruit
    nn = []
    lf_phase = 0.0
    for i in range(n):
        lf_phase += 2.0 * math.pi * 0.1 / sampling_hz

        rs = (
            40.0 * math.sin(resp_phase)
        )
        lf = 30.0 * math.sin(lf_phase)
        noise = rng.gauss(0.0, 15.0)

        value = 850.0 + rs + lf + noise
        nn.append(value)

    # EDA : tonique lent + événements SCR
    eda_tonic = []
    for i in range(n):
        value = (
            5.0
            + 0.5 * math.sin(2.0 * math.pi * 0.005 * t[i])
            + rng.gauss(0.0, 0.02)
        )
        eda_tonic.append(value)

    eda_phasic = [0.0] * n
    scr_event_times = [
        15.0, 45.0, 80.0, 130.0, 175.0, 220.0, 260.0
    ]

    for event_t in scr_event_times:
        start_idx = int(event_t * sampling_hz)
        if start_idx >= n:
            continue
        amplitude = rng.uniform(0.2, 0.6)
        rise_duration = rng.uniform(1.0, 3.0)
        rise_samples = int(rise_duration * sampling_hz)

        for offset in range(rise_samples):
            if start_idx + offset >= n:
                break
            phase = offset / rise_samples
            eda_phasic[start_idx + offset] += (
                amplitude * math.sin(math.pi * phase)
            )

    # SBP : couplée à NN (approx BRS)
    sbp = []
    for i in range(n):
        value = (
            120.0
            + 0.3 * (nn[i] - 850.0)
            + rng.gauss(0.0, 2.0)
        )
        sbp.append(value)

    return {
        "times": t,
        "nn_ms": nn,
        "respiration": respiration,
        "eda_tonic": eda_tonic,
        "eda_phasic": eda_phasic,
        "sbp_mmhg": sbp,
        "sampling_hz": sampling_hz,
        "seed": seed,
        "duration_seconds": duration_seconds,
        "data_type": "synthetic_realistic",
    }


def run_synthetic_demo() -> Dict[str, object]:
    """
    Démonstration sur physiologie synthétique réaliste.
    """
    physiology = generate_realistic_physiology(
        duration_seconds=300.0,
        sampling_hz=DEFAULT_GRID_HZ,
        seed=DEFAULT_SEED,
    )

    nn = physiology["nn_ms"]
    resp = physiology["respiration"]
    tonic = physiology["eda_tonic"]
    phasic = physiology["eda_phasic"]
    sbp = physiology["sbp_mmhg"]
    fs = physiology["sampling_hz"]

    print("=" * 72)
    print("BIOFIELD MODEL")
    print("AUDIT DE RELATION BIOLOGIQUE — VERSION", VERSION)
    print("=" * 72)
    print("data_type : synthetic_realistic")
    print("validation_stage : simulation_only")
    print("biological_interpretation_allowed : False")
    print()

    # HRV
    try:
        hrv_t = hrv_time_domain(nn)
        print(f"HRV temporel :")
        print(f"  SDNN     = {hrv_t.sdnn_ms:.3f} ms")
        print(f"  RMSSD    = {hrv_t.rmssd_ms:.3f} ms")
        print(f"  pNN50    = {hrv_t.pnn50:.3f}")
        print(f"  HR       = {hrv_t.hr_bpm:.2f} bpm")
    except Exception as exc:
        print(f"HRV temporel indisponible : {exc}")

    try:
        hrv_f = hrv_frequency_domain(nn, fs)
        print(f"HRV fréquentiel :")
        print(f"  VLF      = {hrv_f.vlf_power:.3f}")
        print(f"  LF       = {hrv_f.lf_power:.3f}")
        print(f"  HF       = {hrv_f.hf_power:.3f}")
        print(f"  LF/HF    = {hrv_f.lf_hf_ratio}")
    except Exception as exc:
        print(f"HRV fréquentiel indisponible : {exc}")

    try:
        hrv_nl = hrv_nonlinear(nn)
        print(f"HRV non-linéaire :")
        print(f"  SD1      = {hrv_nl.sd1_ms:.3f} ms")
        print(f"  SD2      = {hrv_nl.sd2_ms:.3f} ms")
        print(f"  DFA α1   = {hrv_nl.dfa_alpha1}")
    except Exception as exc:
        print(f"HRV non-linéaire indisponible : {exc}")

    try:
        rm = respiration_metrics(resp, fs)
        print(f"Respiration :")
        print(f"  Fréquence = {rm.rate_breaths_per_min}")
        print(f"  Amplitude = {rm.amplitude:.3f}")
    except Exception as exc:
        print(f"Respiration indisponible : {exc}")

    try:
        em = eda_metrics(tonic, fs)
        print(f"EDA :")
        print(f"  SCL moyen = {em.scl_mean:.3f}")
        print(f"  SCR count = {em.scr_count}")
    except Exception as exc:
        print(f"EDA indisponible : {exc}")

    try:
        rsa = respiratory_sinus_arrhythmia(nn, resp, fs)
        print(f"RSA :")
        print(f"  Amplitude = {rsa.amplitude_ms}")
        print(f"  HF log    = {rsa.hf_power_ln}")
    except Exception as exc:
        print(f"RSA indisponible : {exc}")

    try:
        brs = baroreflex_sequences(sbp, nn)
        print(f"BRS :")
        print(f"  Pente     = {brs.slope_ms_per_mmhg}")
        print(f"  Séquences = {brs.sequence_count}")
    except Exception as exc:
        print(f"BRS indisponible : {exc}")

    # SQI
    print("SQI :")
    for name, values in [
        ("nn", nn),
        ("respiration", resp),
        ("eda_tonic", tonic),
        ("eda_phasic", phasic),
        ("sbp", sbp),
    ]:
        sqi = signal_quality_index(values, name)
        print(f"  {name:12s} : {sqi.overall_sqi:.3f}")

    # Gate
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
        "data_type": "synthetic_realistic",
        "empirical_validation": False,
        "validation_stage": gate["stage"],
        "biological_interpretation_allowed": False,
    }


# ===========================================================================
# TESTS
# ===========================================================================

class TestBiologicalRelationV4(unittest.TestCase):

    def test_01_mean(self):
        self.assertAlmostEqual(mean([1.0, 2.0, 3.0]), 2.0)

    def test_02_rms(self):
        self.assertAlmostEqual(rms([3.0, 4.0]), math.sqrt(12.5))

    def test_03_perfect_correlation(self):
        self.assertAlmostEqual(
            pearson_correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]),
            1.0,
        )

    def test_04_zero_variance(self):
        with self.assertRaises(ZeroVarianceError):
            pearson_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])

    def test_05_diversity_equal_contributions(self):
        result = compute_coupling(
            [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]],
            [1.0, 2.0, 3.0, 4.0],
            ["a", "b"],
        )
        self.assertAlmostEqual(result.effective_diversity, 2.0)

    def test_06_diversity_and_coupling_are_distinct(self):
        strong = compute_coupling(
            [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]],
            [1.0, 2.0, 3.0, 4.0],
            ["a", "b"],
        )
        self.assertAlmostEqual(strong.effective_diversity, 2.0)
        self.assertGreater(strong.total_coupling, 0.0)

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
        grid = make_regular_grid(0.0, 1.0, 4.0)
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
        self.assertFalse(result["biological_interpretation_allowed"])

    def test_15_analytical_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=False,
            construct_validity=True,
            external_replication=True,
            mechanistic_support=True,
        )
        self.assertEqual(result["stage"], "analytical_validity")

    def test_16_construct_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=True,
            construct_validity=False,
            external_replication=True,
            mechanistic_support=True,
        )
        self.assertEqual(result["stage"], "construct_validity")

    def test_17_mechanistic_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=True,
            construct_validity=True,
            external_replication=True,
            mechanistic_support=False,
        )
        self.assertEqual(result["stage"], "biological_validity")

    def test_18_external_replication_gate(self):
        result = validate_biological_claim(
            data_type="human_or_animal_measured",
            analytical_validity=True,
            construct_validity=True,
            external_replication=False,
            mechanistic_support=True,
        )
        self.assertEqual(result["stage"], "external_replication")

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
            values, values,
            permutations=100,
            min_shift=2,
            seed=42,
        )
        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)

    def test_22_block_bootstrap(self):
        x = [float(i) for i in range(1, 31)]
        y = [2.0 * v for v in x]
        lower, upper = block_bootstrap_correlation_interval(
            x, y,
            bootstraps=100,
            block_size=3,
            seed=42,
        )
        self.assertLessEqual(lower, upper)

    def test_23_synthetic_dimensions(self):
        physiology = generate_realistic_physiology(
            duration_seconds=30.0,
            sampling_hz=4.0,
            seed=42,
        )
        self.assertEqual(len(physiology["nn_ms"]), 120)
        self.assertEqual(len(physiology["respiration"]), 120)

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

    # ------------------------------------------------------------------
    # TESTS DU COUPLAGE RETARDÉ
    # ------------------------------------------------------------------

    def test_25_lagged_coupling_output(self):
        rng = random.Random(42)
        n = 1200
        reference = [
            math.sin(2.0 * math.pi * i / 80.0)
            + 0.3 * math.sin(2.0 * math.pi * i / 17.0)
            + rng.gauss(0.0, 0.1)
            for i in range(n)
        ]
        signals = [
            reference[3:] + reference[:3],
            reference[7:] + reference[:7],
            [rng.gauss(0.0, 1.0) for _ in range(n)],
        ]
        result = analyze_lagged_coupling(
            signals, reference, max_lag=10, alpha=0.05,
        )
        self.assertIn("phi", result)
        self.assertIn("p_value", result)
        self.assertEqual(len(result["lags"]), 3)
        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)

    def test_26_lagged_coupling_invalid_alpha(self):
        signal = [float(i) for i in range(1200)]
        with self.assertRaises(InvalidSignalError):
            analyze_lagged_coupling([signal], signal, alpha=1.5)

    def test_27_lagged_coupling_incompatible_lengths(self):
        with self.assertRaises(InvalidSignalError):
            analyze_lagged_coupling(
                [[float(i) for i in range(1200)]],
                [float(i) for i in range(1199)],
            )

    def test_28_lagged_coupling_short_series(self):
        signal = [float(i) for i in range(100)]
        with self.assertRaises(InvalidSignalError):
            analyze_lagged_coupling([signal], signal, max_lag=5)

    def test_29_lagged_coupling_invalid_lag(self):
        signal = [float(i) for i in range(1200)]
        with self.assertRaises(InvalidSignalError):
            analyze_lagged_coupling([signal], signal, max_lag=-1)

    def test_30_lagged_coupling_zero_variance(self):
        reference = [
            math.sin(2.0 * math.pi * i / 40.0)
            for i in range(1200)
        ]
        constant = [1.0] * 1200
        with self.assertRaises(NonEstimableError):
            analyze_lagged_coupling(
                [constant], reference, max_lag=5,
            )

    def test_31_lagged_coupling_diversity_bounds(self):
        rng = random.Random(123)
        n = 1200
        reference = [
            math.sin(2.0 * math.pi * i / 70.0)
            + rng.gauss(0.0, 0.1)
            for i in range(n)
        ]
        signals = [
            [
                reference[(i + 2) % n] + rng.gauss(0.0, 0.15)
                for i in range(n)
            ],
            [
                reference[(i + 5) % n] + rng.gauss(0.0, 0.15)
                for i in range(n)
            ],
        ]
        result = analyze_lagged_coupling(
            signals, reference, max_lag=8, alpha=0.05,
        )
        if result["d_eff"] is not None:
            self.assertGreaterEqual(result["d_eff"], 1.0)
            self.assertLessEqual(result["d_eff"], 2.0 + EPSILON)

    def test_32_lagged_coupling_zero_lag_allowed(self):
        rng = random.Random(321)
        reference = [
            math.sin(2.0 * math.pi * i / 60.0)
            + rng.gauss(0.0, 0.1)
            for i in range(1200)
        ]
        signal = [
            value + rng.gauss(0.0, 0.05)
            for value in reference
        ]
        result = analyze_lagged_coupling(
            [signal], reference, max_lag=0, alpha=0.05,
        )
        self.assertEqual(result["max_lag"], 0)
        self.assertEqual(result["lags"], [0])

    # ------------------------------------------------------------------
    # NOUVEAUX TESTS — HRV, RESPIRATION, EDA, BRS, RSA
    # ------------------------------------------------------------------

    def test_33_hrv_time_domain(self):
        nn = [850.0 + 20.0 * math.sin(2.0 * math.pi * i / 10.0)
              for i in range(60)]
        result = hrv_time_domain(nn)
        self.assertGreater(result.sdnn_ms, 0.0)
        self.assertGreater(result.rmssd_ms, 0.0)
        self.assertGreater(result.hr_bpm, 50.0)
        self.assertLess(result.hr_bpm, 100.0)

    def test_34_hrv_time_constant_rejected(self):
        with self.assertRaises(ZeroVarianceError):
            # Variance non nulle requise pour pearson seulement ;
            # hrv_time_domain doit accepter constant (SD=0)
            # mais retourner sdnn=0
            result = hrv_time_domain([800.0] * 20)
            self.assertAlmostEqual(result.sdnn_ms, 0.0)

    def test_35_hrv_frequency_domain(self):
        # Signal sinusoïdal à 0.1 Hz -> pic dans LF
        nn = [
            850.0 + 30.0 * math.sin(2.0 * math.pi * 0.1 * i / 4.0)
            for i in range(400)
        ]
        result = hrv_frequency_domain(nn, sampling_hz=4.0)
        self.assertGreater(result.lf_power, 0.0)
        self.assertIsNotNone(result.lf_peak_hz)

    def test_36_hrv_nonlinear_poincare(self):
        nn = [850.0 + 20.0 * math.sin(2.0 * math.pi * i / 8.0)
              for i in range(50)]
        result = hrv_nonlinear(nn)
        self.assertGreater(result.sd1_ms, 0.0)
        self.assertGreater(result.sd2_ms, 0.0)

    def test_37_hrv_nonlinear_insufficient(self):
        # Trop court pour DFA/SampEn -> None
        result = hrv_nonlinear([800.0, 810.0, 820.0, 830.0])
        self.assertIsNone(result.sampen_2)
        self.assertIsNone(result.dfa_alpha1)

    def test_38_respiration_metrics(self):
        # Sinusoïdal à 0.25 Hz
        fs = 4.0
        values = [
            math.sin(2.0 * math.pi * 0.25 * i / fs)
            for i in range(200)
        ]
        result = respiration_metrics(values, sampling_hz=fs)
        self.assertIsNotNone(result.rate_hz)
        self.assertAlmostEqual(result.rate_hz, 0.25, delta=0.05)
        self.assertGreater(result.amplitude, 0.5)

    def test_39_eda_decomposition(self):
        # Signal = constant + dérive lente + pic
        n = 100
        eda = [5.0] * n
        eda[40] = 5.3
        eda[41] = 5.4
        eda[42] = 5.2
        tonic, phasic = decompose_eda(eda, sampling_hz=4.0)
        self.assertEqual(len(tonic), n)
        self.assertEqual(len(phasic), n)
        self.assertAlmostEqual(mean(tonic), mean(eda), delta=0.5)

    def test_40_eda_scr_detection(self):
        # Signal phasique avec un pic clair
        n = 100
        phasic = [0.0] * n
        for i in range(20, 30):
            phasic[i] = 0.3 * math.sin(math.pi * (i - 20) / 10.0)
        responses = detect_scr_events(phasic, sampling_hz=4.0)
        self.assertGreaterEqual(len(responses), 1)

    def test_41_eda_metrics_synthetic(self):
        # Signal avec événements SCR
        fs = 4.0
        n = 200
        phasic = [0.0] * n
        for start in [20, 80, 150]:
            for i in range(start, start + 8):
                if i < n:
                    phasic[i] += 0.4 * math.sin(
                        math.pi * (i - start) / 8.0
                    )
        eda = [5.0 + p for p in phasic]
        result = eda_metrics(eda, sampling_hz=fs)
        self.assertGreaterEqual(result.scr_count, 1)

    def test_42_baroreflex_sequences_up(self):
        # Séquences montantes parfaites
        sbp = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0, 114.0]
        ibi = [800.0, 810.0, 820.0, 830.0, 840.0, 850.0, 860.0, 870.0]
        result = baroreflex_sequences(sbp, ibi, min_length=3)
        self.assertIsNotNone(result.slope_ms_per_mmhg)
        self.assertGreater(result.sequence_count, 0)
        # Pente attendue ~10 ms/mmHg
        self.assertAlmostEqual(
            result.slope_ms_per_mmhg, 10.0, delta=1.0,
        )

    def test_43_baroreflex_insufficient_data(self):
        with self.assertRaises(InsufficientDataError):
            baroreflex_sequences([100.0, 101.0], [800.0, 810.0])

    def test_44_rsa_synthetic(self):
        # NN synchrone avec respiration
        fs = 4.0
        n = 400
        resp = [
            math.sin(2.0 * math.pi * 0.25 * i / fs)
            for i in range(n)
        ]
        nn = [
            850.0 + 30.0 * resp[i] + 10.0 * math.sin(2.0 * math.pi * 0.1 * i / fs)
            for i in range(n)
        ]
        result = respiratory_sinus_arrhythmia(nn, resp, fs)
        self.assertIsNotNone(result.amplitude_ms)
        self.assertGreater(result.amplitude_ms, 0.0)

    def test_45_fdr_correction(self):
        p_values = [0.001, 0.01, 0.02, 0.03, 0.5, 0.9]
        result = benjamini_hochberg(p_values, alpha=0.05)
        self.assertEqual(len(result["p_adjusted"]), len(p_values))
        self.assertTrue(result["rejected"][0])

    def test_46_fdr_empty_rejected(self):
        with self.assertRaises(InsufficientDataError):
            benjamini_hochberg([])

    def test_47_fdr_invalid_p(self):
        with self.assertRaises(InvalidSignalError):
            benjamini_hochberg([1.5, 0.5])

    def test_48_sqi_good_signal(self):
        values = [
            math.sin(2.0 * math.pi * i / 50.0) + 0.1 * i
            for i in range(100)
        ]
        sqi = signal_quality_index(values, "test")
        self.assertGreater(sqi.overall_sqi, 0.5)

    def test_49_sqi_constant_signal(self):
        values = [1.0] * 100
        sqi = signal_quality_index(values, "test")
        # Variance nulle -> variance_ratio faible
        self.assertLess(sqi.variance_ratio, 0.1)

    def test_50_fft_sine(self):
        # FFT d'un sinus à k=1 (période n)
        n = 8
        values = [
            math.sin(2.0 * math.pi * i / n)
            for i in range(n)
        ]
        spectrum = fft_cooley_tukey(values)
        # Pic attendu à k=1
        magnitudes = [abs(c) for c in spectrum]
        peak_index = max(
            range(len(magnitudes)),
            key=lambda i: magnitudes[i],
        )
        self.assertEqual(peak_index, 1)

    def test_51_welch_psd_peak(self):
        fs = 4.0
        values = [
            math.sin(2.0 * math.pi * 0.5 * i / fs)
            for i in range(200)
        ]
        freqs, psd = welch_psd(values, sampling_hz=fs, nperseg=64)
        peak_freq = _peak_frequency(freqs, psd, 0.3, 0.7)
        self.assertIsNotNone(peak_freq)
        self.assertAlmostEqual(peak_freq, 0.5, delta=0.1)

    def test_52_band_power(self):
        freqs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        psd = [0.0, 1.0, 2.0, 2.0, 1.0, 0.0]
        power = band_power(freqs, psd, 0.1, 0.3)
        # Trapèzes : (1+2)/2 * 0.1 + (2+2)/2 * 0.1 = 0.15 + 0.2 = 0.35
        self.assertAlmostEqual(power, 0.35, delta=0.01)

    def test_53_ectopic_malik(self):
        rr = [800.0] * 20
        rr[10] = 1500.0  # gros écart
        flagged = detect_ectopic_malik(rr, threshold_fraction=0.2)
        self.assertTrue(flagged[10])

    def test_54_synchronize_physiology(self):
        nn = build_nn_series(
            [float(i) for i in range(20)],
            ["normal"] * 19,
        )
        # respiration à 4 Hz
        rt = [i * 0.25 for i in range(80)]
        rv = [math.sin(2.0 * math.pi * 0.25 * t) for t in rt]
        et = rt
        tonic = [5.0] * len(et)
        phasic = [0.1] * len(et)

        sync = synchronize_physiology(
            nn, rt, rv, et, tonic, phasic,
            sampling_hz=4.0,
        )
        self.assertGreater(len(sync.times), 0)
        self.assertEqual(len(sync.nn_ms), len(sync.times))
        self.assertEqual(len(sync.respiration), len(sync.times))

    def test_55_summarize_windows(self):
        # Créer quelques WindowResult fictifs
        window = WindowResult(
            index=0,
            start=0.0,
            end=30.0,
            nn_rms_ms=850.0,
            effective_diversity=2.0,
            total_coupling=0.5,
            estimable=True,
            reason=None,
            hrv_time=HRVTimeDomain(
                mean_nn_ms=850.0,
                sdnn_ms=50.0,
                rmssd_ms=40.0,
                pnn50=0.2,
                pnn20=0.3,
                hr_bpm=70.0,
                cv_fraction=0.06,
                median_nn_ms=850.0,
                min_nn_ms=750.0,
                max_nn_ms=950.0,
                tinin_ms=None,
            ),
        )
        summary = summarize_windows([window])
        self.assertEqual(summary["window_count"], 1)
        self.assertEqual(summary["estimable_count"], 1)
        self.assertAlmostEqual(
            summary["mean_effective_diversity"], 2.0,
        )

    def test_56_validate_positive_number(self):
        with self.assertRaises(InvalidSignalError):
            validate_positive_number(-1.0, "x")
        with self.assertRaises(InvalidSignalError):
            validate_positive_number(0.0, "x")

    def test_57_percentile(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(percentile(values, 0.5), 3.0)
        self.assertAlmostEqual(percentile(values, 0.0), 1.0)
        self.assertAlmostEqual(percentile(values, 1.0), 5.0)

    def test_58_median_even(self):
        self.assertAlmostEqual(
            median([1.0, 2.0, 3.0, 4.0]), 2.5,
        )

    def test_59_median_odd(self):
        self.assertAlmostEqual(
            median([1.0, 2.0, 3.0]), 2.0,
        )

    def test_60_detrend_smoothness(self):
        if not _HAS_NUMPY:
            self.skipTest("numpy requis")
        # Signal = sinus + tendance linéaire
        values = [
            math.sin(2.0 * math.pi * i / 20.0) + 0.05 * i
            for i in range(200)
        ]
        detrended = detrend_smoothness_priors(values, lambda_=500.0)
        # La tendance doit être fortement réduite
        self.assertLess(
            abs(mean(detrended[-10:]) - mean(detrended[:10])),
            10.0,
        )

    def test_61_lowpass_moving_average(self):
        values = [1.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0]
        filtered = lowpass_moving_average(values, window_samples=3)
        # Le pic doit être atténué
        self.assertLess(filtered[3], 10.0)
        self.assertGreater(filtered[3], 1.0)

    def test_62_generate_realistic_physiology(self):
        physiology = generate_realistic_physiology(
            duration_seconds=60.0,
            sampling_hz=4.0,
            seed=99,
        )
        n = int(60.0 * 4.0)
        self.assertEqual(len(physiology["nn_ms"]), n)
        self.assertEqual(len(physiology["eda_tonic"]), n)
        self.assertEqual(len(physiology["sbp_mmhg"]), n)


# ===========================================================================
# EXÉCUTION
# ===========================================================================

def run_tests() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestBiologicalRelationV4
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    run_tests()
    run_synthetic_demo()
