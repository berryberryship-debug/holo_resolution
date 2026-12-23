#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL
AUDIT DE RELATION BIOLOGIQUE — VERSION 4.4

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

CORRECTIFS v4.1 (adressant la critique v3.1)
--------------------------------------------
1. pearson_correlation() numériquement stable, strictement invariant
   à un changement d'échelle.
2. build_nn_series() : étiquettes alignées sur les intervalles RETENUS
   + champs all_* pour traçabilité.
3. Validations strictes : _require_bool() et _require_int().
4. interpolate_linear() : temps cibles croissants.
5. summarize_windows() : détecte les fenêtres incohérentes.
6. analyze_common_lag_coupling() : décalage UNIQUE commun.
7. compare_lag_analyses() : ratio phi_common / phi_per_modality.
8. analyze_lagged_coupling() : corrélations signées préservées.
9. Démonstration intégrant l'analyse retardée complète.
10. Tests supplémentaires : invariance d'échelle, récupération de
    décalage connu, common_lag_detection, cohérence/dispersion.

CORRECTIFS v4.2 (restauration)
------------------------------
11. Restauration intégrale des 30 tests physiologiques (33–62) :
    HRV temporel/fréquentiel/non-linéaire, respiration, EDA, BRS,
    RSA, FDR, SQI, FFT, Welch, band_power, ectopic Malik,
    synchronisation, summarize_windows, percentile, median,
    detrending, lowpass, génération synthétique.
12. Correction de test_34 (hrv_time_domain n'élève pas
    ZeroVarianceError sur signal constant — assertion erronée
    en v4.0).
13. Correction de test_42 (pente BRS = 5 ms/mmHg, pas 10 —
    erreur d'arithmétique en v4.0).

CORRECTIFS v4.3 (audit statique v4.2)
-------------------------------------
14. Suppression du double collage en fin de fichier.
15. generate_realistic_physiology() : sauvegarde de l'historique
    resp_phases[] pour injecter une vraie RSA dans nn_ms.
16. respiratory_sinus_arrhythmia() : dépaquetage corrigé
    (coherence, freqs) et coherence_peak_hz retourné comme scalaire
    Optional[float] correspondant au pic dans HRV_HF_BAND.
17. detrend_smoothness_priors() : résolution exacte O(n) par
    factorisation pentadiagonale LDL^T et retour du résidu
    stationnaire (y - z) au lieu de la tendance lisse z.
18. eda_metrics() reçoit désormais tonic + phasic dans
    run_synthetic_demo() et analyze_synchronized_windows().
19. welch_psd() et _magnitude_squared_coherence() : axe fréquentiel
    calculé sur n_fft (puissance de 2 après zéro-padding sans NumPy),
    validation stricte de nperseg/noverlap >= 0 et mise à l'échelle
    one-sided correcte pour nperseg impair.
20. _sample_entropy() : comptage homogène (n - m) selon Richman et
    Moorman (2000) ; retourne None si A == 0 (plus de log négatif).
21. build_nn_series() : _require_bool() sur auto_correct_ectopic et
    corrected_ectopic_count aligné sur les remplacements réels.
22. analyze_common_lag_coupling() : symétrie avec per-modality
    (lève NonEstimableError si tous les signaux sont constants et
    favorise le décalage le plus proche de 0 en cas d'égalité).
23. compare_lag_analyses() : verdict dépendant de la significativité
    statistique ("not_significant" lorsque ni per-modality ni
    common-lag n'atteignent alpha).
24. Robustesse : make_regular_grid() sans perte du point final par
    arrondi flottant ; lowpass_moving_average() sans x[-0:] ;
    hrv_time_domain() rejette NN <= 0 ; synchronize_physiology()
    rejette SBP partiel ; baroreflex_sequences() exige min_length >= 3
    (blocs non chevauchants documentés) ; validate_metadata() rejette
    None et NaN/Inf ; signal_quality_index() gère les moyennes
    négatives et met à l'échelle via un CV heuristique de 5 %.
25. test_06 renforcé + 17 tests de régression v4.3 ajoutés.

CORRECTIFS v4.4
---------------
26. detrend_smoothness_priors() : les séries courtes sont maintenant
    résolues conformément à (I + lambda² D2ᵀD2), y compris n=3 et n=4 ;
    lambda=0 renvoie toujours le résidu nul.
27. Test de régression pour les séries courtes ajouté.
28. Exécution directe fiabilisée : le dossier matplotlib n'occulte plus
    le module standard collections lorsque ce fichier est lancé comme script.

DISTINCTION DES INDICES
-----------------------
phi_k = r_k ** 2
p_k   = phi_k / sum(phi_j)
D_eff = 1 / sum(p_k ** 2)
Phi   = sum(phi_k)

SÉMANTIQUE DE LA DIVERSITÉ RETARDÉE
-----------------------------------
Deux mesures distinctes :
    per_modality_lag_diversity (analyze_lagged_coupling)
    common_lag_diversity       (analyze_common_lag_coupling)
Ratio de cohérence : phi_common / phi_per_modality

LIMITES
-------
- Pas de détection R-wave dans l'ECG brut.
- Décomposition EDA approximative (filtre passe-bas).
- Interpolation != physiologie manquante.
- Données synthétiques -> aucune validation biologique.
- Substituts circulaires non calibrés sous autocorrélation.
- Plancher de p-value lié à DEFAULT_LAG_NULL_MAX = 199 (1/200 = 0,005),
  contraignant après correction Benjamini-Hochberg sur de nombreux tests.
- BRS par séquences = approximation (blocs non chevauchants ici).
- EDA tonique/phasique ne sont pas deux systèmes indépendants.
- HRV fréquentiel en fenêtre 30 s = exploratoire (résolution ~0,0625 Hz).
- HRV temporel/non-linéaire en fenêtres synchronisées : appliqué à une
  série NN rééchantillonnée à 4 Hz (exploratoire seulement ; utiliser
  les intervalles battement-par-battement bruts pour l'analyse standard).
- Validation biologique != validation clinique.

Dépendances : stdlib Python + numpy (optionnel).
"""

from __future__ import annotations

# Exécuté directement depuis ``matplotlib/``, ce fichier placerait ce
# répertoire avant la bibliothèque standard et ferait importer
# ``matplotlib/collections.py`` à la place de ``collections``. Cette
# normalisation ne s'applique pas lors d'un import comme module.
if __name__ == "__main__":
    import os
    import sys

    _SCRIPT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [
        entry
        for entry in sys.path
        if os.path.abspath(entry or os.curdir) != _SCRIPT_DIRECTORY
    ]

import cmath
import math
import random
import unittest

from dataclasses import dataclass, field, replace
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

VERSION = "4.4"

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

HRV_VLF_BAND = (0.0033, 0.04)
HRV_LF_BAND = (0.04, 0.15)
HRV_HF_BAND = (0.15, 0.40)

RESPIRATION_MIN_HZ = 0.05
RESPIRATION_MAX_HZ = 0.80

EDA_LOWPASS_HZ = 0.05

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
# VALIDATION NUMÉRIQUE ET TYPES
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
        raise InvalidSignalError(f"{name}: séquence invalide.") from exc

    result = []

    for index, value in enumerate(values):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidSignalError(
                f"{name}[{index}] n'est pas numérique."
            ) from exc

        if not math.isfinite(number):
            raise InvalidSignalError(f"{name}[{index}] n'est pas fini.")

        result.append(number)

    return result


def validate_times(times: Sequence[float], name: str) -> List[float]:
    values = validate_vector(times, name)

    for index in range(1, len(values)):
        if values[index] <= values[index - 1]:
            raise InvalidSignalError(
                f"{name} doit être strictement croissant."
            )

    return values


def validate_positive_number(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError(f"{name} doit être numérique.") from exc

    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise InvalidSignalError(f"{name} doit être fini et positif.")

    return number


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise InvalidSignalError(
            f"{name} doit être un booléen strict (True/False), "
            f"reçu {type(value).__name__}."
        )
    return value


def _require_int(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidSignalError(
            f"{name} doit être un entier strict, "
            f"reçu {type(value).__name__}."
        )
    if value < minimum:
        raise InvalidSignalError(f"{name} doit être >= {minimum}.")
    return value


def _require_numpy() -> None:
    if not _HAS_NUMPY:
        raise DependencyError("Cette fonction requiert numpy.")


# ===========================================================================
# STATISTIQUES
# ===========================================================================

def mean(values: Sequence[float]) -> float:
    if not values:
        raise InsufficientDataError("Moyenne vide.")

    total = math.fsum(values)
    if not math.isfinite(total):
        raise InvalidSignalError("Somme non finie (débordement).")

    return total / len(values)


def variance(values: Sequence[float]) -> float:
    center = mean(values)
    centered = [value - center for value in values]

    if not all(math.isfinite(v) for v in centered):
        raise InvalidSignalError("Centrage non fini.")

    return math.fsum(v * v for v in centered) / len(values)


def std(values: Sequence[float]) -> float:
    return math.sqrt(variance(values))


def rms(values: Sequence[float]) -> float:
    if not values:
        raise InsufficientDataError("RMS vide.")

    return math.sqrt(
        math.fsum(value * value for value in values) / len(values)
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
    if not values:
        raise InsufficientDataError("Quantile vide.")

    if isinstance(q, bool):
        raise InvalidSignalError("q doit être numérique dans [0, 1].")

    try:
        q_val = float(q)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError("q doit être numérique.") from exc

    if not math.isfinite(q_val) or not 0.0 <= q_val <= 1.0:
        raise InvalidSignalError("q doit être dans [0, 1].")

    ordered = sorted(values)
    n = len(ordered)

    if n == 1:
        return ordered[0]

    position = q_val * (n - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))

    if lower == upper:
        return ordered[lower]

    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _centered_unit_norm(
    values: Sequence[float],
    name: str,
) -> List[float]:
    """
    Vecteur centré, normalisé à norme 1, numériquement stable.

    Invariance d'échelle : multiplier x par c > 0 donne le même
    résultat (aux arrondis près), y compris c = 1e-25 ou 1e25.
    """
    n = len(values)
    if n < 2:
        raise InsufficientDataError("Deux observations au minimum.")

    try:
        m = math.fsum(values) / n
    except (OverflowError, ValueError) as exc:
        raise InvalidSignalError(
            f"{name}: moyenne non calculable."
        ) from exc

    if not math.isfinite(m):
        raise InvalidSignalError(f"{name}: moyenne non finie.")

    centered = [v - m for v in values]

    max_abs = max(abs(v) for v in centered)
    if max_abs == 0.0:
        raise ZeroVarianceError(name)

    rescaled = [v / max_abs for v in centered]
    norm_sq = math.fsum(v * v for v in rescaled)

    if norm_sq == 0.0:
        raise ZeroVarianceError(name)

    norm = math.sqrt(norm_sq)
    return [v / norm for v in rescaled]


def pearson_correlation(
    x: Sequence[float],
    y: Sequence[float],
    x_name: str = "x",
    y_name: str = "y",
) -> float:
    """Corrélation de Pearson numériquement stable."""
    x_values = validate_vector(x, x_name, minimum_length=3)
    y_values = validate_vector(y, y_name, minimum_length=3)

    if len(x_values) != len(y_values):
        raise InvalidSignalError("Vecteurs de longueurs différentes.")

    nx = _centered_unit_norm(x_values, x_name)
    ny = _centered_unit_norm(y_values, y_name)

    r = math.fsum(a * b for a, b in zip(nx, ny))
    return max(-1.0, min(1.0, r))


def benjamini_hochberg(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Correction FDR (Benjamini-Hochberg)."""
    p = list(p_values)

    if not p:
        raise InsufficientDataError("Liste de p vide.")

    for value in p:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise InvalidSignalError("Chaque p doit être dans [0, 1].")

    if isinstance(alpha, bool):
        raise InvalidSignalError("alpha doit être numérique.")

    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError("alpha doit être numérique.") from exc

    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise InvalidSignalError(
            "alpha doit être strictement compris entre 0 et 1."
        )

    n = len(p)
    indexed = sorted(enumerate(p), key=lambda item: item[1])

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
    """DFT naïve O(n^2). Tests uniquement."""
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
    """FFT récursive radix-2 avec zéro-padding."""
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


def _hann_window(n: int) -> List[float]:
    if n <= 1:
        return [1.0] * n

    return [
        0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n - 1)))
        for i in range(n)
    ]


def welch_psd(
    values: Sequence[float],
    sampling_hz: float,
    nperseg: int = 256,
    noverlap: Optional[int] = None,
) -> Tuple[List[float], List[float]]:
    """Densité spectrale de puissance par Welch."""
    x = validate_vector(values, "values", 4)
    sampling_hz = validate_positive_number(sampling_hz, "sampling_hz")
    nperseg = _require_int(nperseg, "nperseg", minimum=4)

    if nperseg > len(x):
        nperseg = len(x)

    if noverlap is None:
        noverlap = nperseg // 2
    else:
        noverlap = _require_int(noverlap, "noverlap", minimum=0)

    if noverlap >= nperseg:
        raise InvalidSignalError("noverlap doit être < nperseg.")

    step = nperseg - noverlap
    window = _hann_window(nperseg)
    window_power = math.fsum(w * w for w in window)

    if window_power <= EPSILON:
        raise InvalidSignalError("Fenêtre dégénérée.")

    n_fft = nperseg if _HAS_NUMPY else _next_power_of_two(nperseg)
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
            power = spectrum.real ** 2 + spectrum.imag ** 2
        else:
            spectrum = fft_cooley_tukey(windowed)
            half = n_fft // 2 + 1
            power = [abs(spectrum[i]) ** 2 for i in range(half)]

        if accumulator is None:
            accumulator = [float(p) for p in power]
        else:
            for i, value in enumerate(power):
                accumulator[i] += float(value)

        n_segments += 1
        start += step

    if n_segments == 0 or accumulator is None:
        raise InsufficientDataError("Aucun segment complet pour Welch.")

    n_freq = len(accumulator)
    scale = 1.0 / (sampling_hz * window_power)

    psd = [
        (accumulator[i] / n_segments) * scale
        for i in range(n_freq)
    ]

    if n_freq > 2:
        upper = n_freq - 1 if (n_fft % 2 == 0) else n_freq
        for i in range(1, upper):
            psd[i] *= 2.0

    freqs = [i * sampling_hz / n_fft for i in range(n_freq)]
    return freqs, psd


def band_power(
    frequencies: Sequence[float],
    psd: Sequence[float],
    low_hz: float,
    high_hz: float,
) -> float:
    """Intègre la PSD sur une bande (trapèzes)."""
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

        if f1 > f0:
            slope = (psd[i + 1] - psd[i]) / (f1 - f0)
            p_a = psd[i] + slope * (a - f0)
            p_b = psd[i] + slope * (b - f0)
        else:
            p_a = psd[i]
            p_b = psd[i]

        total += 0.5 * (p_a + p_b) * (b - a)

    return total


def lowpass_moving_average(
    values: Sequence[float],
    window_samples: int,
) -> List[float]:
    """Filtre passe-bas par moyenne glissante centrée."""
    x = validate_vector(values, "values", 1)
    n = len(x)
    window_samples = _require_int(window_samples, "window_samples", minimum=1)

    if window_samples > n:
        window_samples = n

    half = window_samples // 2
    right_len = window_samples - half - 1

    left_pad = list(reversed(x[:half])) if half > 0 else []
    right_pad = list(reversed(x[-right_len:])) if right_len > 0 else []
    padded = left_pad + list(x) + right_pad

    result = []

    for i in range(n):
        start = i
        end = i + window_samples
        result.append(mean(padded[start:end]))

    return result


def detrend_smoothness_priors(
    values: Sequence[float],
    lambda_: float = 500.0,
) -> List[float]:
    """
    Détrending par smoothness priors (Tarvainen et al., 2002).

    Résout exactement (I + lambda^2 D2^T D2) z = y en O(n) via
    factorisation LDL^T pentadiagonale et retourne le résidu
    stationnaire (y - z), pas la tendance lisse z.
    """
    _require_numpy()

    y_list = validate_vector(values, "values", 1)

    if isinstance(lambda_, bool):
        raise InvalidSignalError("lambda_ doit être numérique.")

    try:
        lam = float(lambda_)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError("lambda_ doit être numérique.") from exc

    if not math.isfinite(lam) or lam < 0.0:
        raise InvalidSignalError("lambda_ doit être fini et >= 0.")

    y = np.asarray(y_list, dtype=float)
    n = len(y)

    if lam == 0.0:
        return [0.0] * n

    # Pour n < 3, l'opérateur de seconde différence est vide :
    # z = y et le résidu y - z est nul.
    if n < 3:
        return [0.0] * n

    lam2 = lam * lam

    a = np.full(n, 1.0 + 6.0 * lam2, dtype=float)
    a[0] = 1.0 + lam2
    a[n - 1] = 1.0 + lam2

    if n == 3:
        # D2 = [1, -2, 1], donc diag(D2.T @ D2) = [1, 4, 1].
        a[1] = 1.0 + 4.0 * lam2
    else:
        a[1] = 1.0 + 5.0 * lam2
        a[n - 2] = 1.0 + 5.0 * lam2

    b = np.full(n - 1, -4.0 * lam2, dtype=float)
    b[0] = -2.0 * lam2
    b[n - 2] = -2.0 * lam2

    c = np.full(n - 2, lam2, dtype=float)

    d = np.zeros(n, dtype=float)
    l1 = np.zeros(n, dtype=float)
    l2 = np.zeros(n, dtype=float)

    for i in range(n):
        l2_i = 0.0
        if i >= 2:
            l2_i = c[i - 2] / d[i - 2]
            l2[i] = l2_i

        l1_i = 0.0
        if i >= 1:
            prev_term = l2_i * d[i - 2] * l1[i - 1] if i >= 2 else 0.0
            l1_i = (b[i - 1] - prev_term) / d[i - 1]
            l1[i] = l1_i

        diag = a[i]
        if i >= 1:
            diag -= l1_i * l1_i * d[i - 1]
        if i >= 2:
            diag -= l2_i * l2_i * d[i - 2]

        if not math.isfinite(diag) or diag <= EPSILON:
            raise NonEstimableError(
                "Système smoothness priors mal conditionné."
            )

        d[i] = diag

    w = np.zeros(n, dtype=float)
    for i in range(n):
        val = y[i]
        if i >= 1:
            val -= l1[i] * w[i - 1]
        if i >= 2:
            val -= l2[i] * w[i - 2]
        w[i] = val

    u = w / d

    z = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        val = u[i]
        if i + 1 < n:
            val -= l1[i + 1] * z[i + 1]
        if i + 2 < n:
            val -= l2[i + 2] * z[i + 2]
        z[i] = val

    return (y - z).tolist()


# ===========================================================================
# CONSTRUCTION DES INTERVALLES NN
# ===========================================================================

@dataclass(frozen=True)
class NNSeries:
    """Série NN avec traçabilité complète."""
    times: Tuple[float, ...]
    values_ms: Tuple[float, ...]
    labels: Tuple[str, ...]

    all_times: Tuple[float, ...]
    all_values_ms: Tuple[float, ...]
    all_labels: Tuple[str, ...]

    valid_fraction: float
    excluded_fraction: float
    longest_valid_gap: float
    corrected_ectopic_count: int = 0
    artifact_fraction: float = 0.0


def detect_ectopic_malik(
    rr_ms: Sequence[float],
    threshold_fraction: float = 0.20,
) -> List[bool]:
    """Détection d'ectopies (critère de Malik)."""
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
    """Construit les intervalles NN (labels alignés sur retenus)."""
    auto_correct_ectopic = _require_bool(
        auto_correct_ectopic, "auto_correct_ectopic"
    )
    r_times = validate_times(
        r_peak_times_seconds, "r_peak_times_seconds"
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
            raise InvalidSignalError(f"Étiquette inconnue : {label}.")

        rr = (r_times[index] - r_times[index - 1]) * 1000.0
        midpoint = (r_times[index] + r_times[index - 1]) / 2.0

        if rr <= 0:
            raise InvalidSignalError("Intervalle RR non positif.")

        rr_times.append(midpoint)
        rr_values.append(rr)
        rr_labels.append(label)

    total = len(rr_values)
    if total < 2:
        raise InsufficientDataError("Moins de deux intervalles RR.")

    retained_times = []
    retained_values = []
    retained_labels = []

    for time_value, rr, label in zip(rr_times, rr_values, rr_labels):
        if label == "normal":
            retained_times.append(time_value)
            retained_values.append(rr)
            retained_labels.append(label)
        elif auto_correct_ectopic and label in (
            "ectopic", "extra", "arrhythmia"
        ):
            retained_times.append(time_value)
            retained_values.append(rr)
            retained_labels.append(label)

    if len(retained_values) < 2:
        raise InsufficientDataError(
            "Moins de deux intervalles NN retenus."
        )

    corrected_count = 0
    if auto_correct_ectopic and len(retained_values) >= 5:
        flagged = detect_ectopic_malik(retained_values)
        corrected = list(retained_values)
        for i, is_ectopic in enumerate(flagged):
            if is_ectopic and 0 < i < len(retained_values) - 1:
                replacement = (
                    retained_values[i - 1] + retained_values[i + 1]
                ) / 2.0
                if replacement != retained_values[i]:
                    corrected[i] = replacement
                    corrected_count += 1
        retained_values = corrected

    gaps = [
        retained_times[i] - retained_times[i - 1]
        for i in range(1, len(retained_times))
    ]

    artifact_fraction = (
        sum(1 for l in rr_labels if l == "artifact") / total
        if total > 0 else 0.0
    )

    return NNSeries(
        times=tuple(retained_times),
        values_ms=tuple(retained_values),
        labels=tuple(retained_labels),
        all_times=tuple(rr_times),
        all_values_ms=tuple(rr_values),
        all_labels=tuple(rr_labels),
        valid_fraction=len(retained_values) / total,
        excluded_fraction=1.0 - len(retained_values) / total,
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
    targets = validate_vector(target_times, "target_times", minimum_length=1)

    if len(times) != len(values):
        raise InvalidSignalError("Temps et valeurs incompatibles.")

    max_gap_seconds = validate_positive_number(
        max_gap_seconds, "max_gap_seconds"
    )

    if len(times) < 2:
        raise InsufficientDataError(
            "Deux points sources sont nécessaires."
        )

    for i in range(1, len(targets)):
        if targets[i] < targets[i - 1]:
            raise InvalidSignalError(
                "target_times doit être croissant (non-décroissant)."
            )

    result = []
    j = 0

    for target in targets:
        if target < times[0] or target > times[-1]:
            raise NonEstimableError(
                "Temps cible hors intervalle source."
            )

        while j + 1 < len(times) and times[j + 1] < target:
            j += 1

        if j + 1 >= len(times):
            raise NonEstimableError("Interpolation hors domaine.")

        t0 = times[j]
        t1 = times[j + 1]

        if t1 - t0 > max_gap_seconds:
            raise NonEstimableError(
                "Lacune trop longue pour interpolation."
            )

        weight = (target - t0) / (t1 - t0)
        result.append(
            values[j] + weight * (values[j + 1] - values[j])
        )

    return result


def make_regular_grid(
    start: float,
    end: float,
    sampling_hz: float = DEFAULT_GRID_HZ,
) -> List[float]:
    sampling_hz = validate_positive_number(sampling_hz, "sampling_hz")

    if not math.isfinite(start) or not math.isfinite(end):
        raise InvalidSignalError("Bornes temporelles non finies.")

    if end <= start:
        raise InvalidSignalError("Intervalle temporel invalide.")

    step = 1.0 / sampling_hz
    tol = 1e-9 * max(1.0, abs(end - start))
    count = int(math.floor((end - start) * sampling_hz + 1e-9)) + 1
    grid = [start + index * step for index in range(count)]

    while grid and grid[-1] > end + tol:
        grid.pop()

    return grid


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


def hrv_time_domain(nn_values_ms: Sequence[float]) -> HRVTimeDomain:
    """Indices HRV temporels (Task Force ESC/NASPE 1996)."""
    nn = validate_vector(nn_values_ms, "nn_values_ms", 2)

    if any(value <= 0.0 for value in nn):
        raise InvalidSignalError(
            "Les intervalles NN doivent être strictement positifs."
        )

    nn_mean = mean(nn)
    sdnn = std(nn)

    diffs = [nn[i + 1] - nn[i] for i in range(len(nn) - 1)]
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
        tinin_ms=_compute_tinin(nn),
    )


def _compute_tinin(nn_ms: Sequence[float]) -> Optional[float]:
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

    peak = max(bins)
    if peak == 0:
        return None

    threshold = 0.10 * peak
    included = [i for i, count in enumerate(bins) if count >= threshold]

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
    nn = validate_vector(nn_values_ms, "nn_values_ms", 16)
    sampling_hz = validate_positive_number(sampling_hz, "sampling_hz")

    nn_centered = [v - mean(nn) for v in nn]

    nperseg = min(256, max(16, len(nn_centered) // 2))
    nperseg = _next_power_of_two(nperseg)

    if nperseg > len(nn_centered):
        nperseg = len(nn_centered)

    freqs, psd = welch_psd(
        nn_centered, sampling_hz=sampling_hz, nperseg=nperseg
    )

    vlf = band_power(freqs, psd, HRV_VLF_BAND[0], HRV_VLF_BAND[1])
    lf = band_power(freqs, psd, HRV_LF_BAND[0], HRV_LF_BAND[1])
    hf = band_power(freqs, psd, HRV_HF_BAND[0], HRV_HF_BAND[1])
    total = vlf + lf + hf

    lf_hf_ratio = lf / hf if hf > EPSILON else None

    lf_hf_sum = lf + hf
    if lf_hf_sum > EPSILON:
        lf_nu = lf / lf_hf_sum * 100.0
        hf_nu = hf / lf_hf_sum * 100.0
    else:
        lf_nu = 0.0
        hf_nu = 0.0

    return HRVFrequencyDomain(
        vlf_power=vlf,
        lf_power=lf,
        hf_power=hf,
        total_power=total,
        lf_hf_ratio=lf_hf_ratio,
        lf_nu=lf_nu,
        hf_nu=hf_nu,
        lf_peak_hz=_peak_frequency(
            freqs, psd, HRV_LF_BAND[0], HRV_LF_BAND[1]
        ),
        hf_peak_hz=_peak_frequency(
            freqs, psd, HRV_HF_BAND[0], HRV_HF_BAND[1]
        ),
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


def hrv_nonlinear(nn_values_ms: Sequence[float]) -> HRVNonlinear:
    nn = validate_vector(nn_values_ms, "nn_values_ms", 4)

    diffs = [nn[i + 1] - nn[i] for i in range(len(nn) - 1)]

    sd1 = (
        math.sqrt(0.5 * variance(diffs))
        if len(diffs) >= 2 else 0.0
    )

    sdnn = std(nn)
    sd2_sq = 2.0 * sdnn * sdnn - 0.5 * variance(diffs) if diffs else 0.0
    sd2 = math.sqrt(max(0.0, sd2_sq))

    ratio = sd2 / sd1 if sd1 > EPSILON else None

    sampen = None
    if len(nn) >= 100:
        sampen = _sample_entropy(nn, m=2, r_fraction=0.2)

    dfa1 = None
    dfa2 = None
    if len(nn) >= 200:
        dfa1, dfa2 = _dfa(nn)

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
    """Entropie d'échantillon (Richman & Moorman, 2000)."""
    n = len(values)
    if n < m + 2:
        return None

    sd = std(values)
    if sd <= EPSILON:
        return None

    r = r_fraction * sd
    n_templates = n - m

    def count_matches(length: int) -> int:
        count = 0
        for i in range(n_templates):
            for j in range(i + 1, n_templates):
                match = True
                for k in range(length):
                    if abs(values[i + k] - values[j + k]) > r:
                        match = False
                        break
                if match:
                    count += 1
        return count

    B = count_matches(m)
    if B == 0:
        return None

    A = count_matches(m + 1)
    if A == 0:
        return None

    return -math.log(A / B)


def _dfa(
    values: Sequence[float],
) -> Tuple[Optional[float], Optional[float]]:
    n = len(values)
    if n < 64:
        return (None, None)

    center = mean(values)
    integrated = [0.0] * n
    running = 0.0

    for i, value in enumerate(values):
        running += value - center
        integrated[i] = running

    scales_short = list(range(DFA_SHORT_RANGE[0], DFA_SHORT_RANGE[1] + 1))
    scales_long = list(range(DFA_LONG_RANGE[0], DFA_LONG_RANGE[1] + 1))

    return (
        _dfa_fit(integrated, scales_short),
        _dfa_fit(integrated, scales_long),
    )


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

    mean_x = mean(log_scales)
    mean_y = mean(log_fluctuations)

    num = math.fsum(
        (x - mean_x) * (y - mean_y)
        for x, y in zip(log_scales, log_fluctuations)
    )
    den = math.fsum((x - mean_x) ** 2 for x in log_scales)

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
        den = math.fsum((x[i] - mean_x) ** 2 for i in range(scale))

        slope = num / den if den > EPSILON else 0.0
        intercept = mean_y - slope * mean_x

        residuals = [
            segment[i] - (intercept + slope * x[i])
            for i in range(scale)
        ]

        variances.append(math.fsum(r * r for r in residuals) / scale)

    if not variances:
        return None

    return math.sqrt(mean(variances))


def _hurst_rs(values: Sequence[float]) -> Optional[float]:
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
    den = math.fsum((x - mean_x) ** 2 for x in log_n)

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
    resp = validate_vector(values, "respiration", 8)
    sampling_hz = validate_positive_number(sampling_hz, "sampling_hz")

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
        resp_centered, sampling_hz=sampling_hz, nperseg=nperseg
    )

    rate_hz = _peak_frequency(
        freqs, psd, RESPIRATION_MIN_HZ, RESPIRATION_MAX_HZ
    )

    rate_bpm = rate_hz * 60.0 if rate_hz is not None else None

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
# ANALYSE EDA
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
    """Décomposition tonique/phasique approximative."""
    eda = validate_vector(eda_values, "eda", 4)
    sampling_hz = validate_positive_number(sampling_hz, "sampling_hz")

    window = max(3, int(round(sampling_hz / EDA_LOWPASS_HZ)))
    if window > len(eda):
        window = len(eda)

    tonic = lowpass_moving_average(eda, window)
    phasic = [eda[i] - tonic[i] for i in range(len(eda))]

    return tonic, phasic


def detect_scr_events(
    phasic_values: Sequence[float],
    sampling_hz: float,
    amplitude_threshold: float = 0.01,
    min_rise_samples: int = 2,
) -> List[SCRResponse]:
    phasic = validate_vector(phasic_values, "phasic", 8)
    sampling_hz = validate_positive_number(sampling_hz, "sampling_hz")

    n = len(phasic)
    responses = []
    i = 1

    while i < n - 1:
        if (
            phasic[i] > phasic[i - 1]
            and phasic[i] >= phasic[i + 1]
            and phasic[i] > amplitude_threshold
        ):
            onset = i
            while onset > 0 and phasic[onset - 1] < phasic[onset]:
                onset -= 1

            rise = i - onset
            if rise < min_rise_samples:
                i += 1
                continue

            pre_onset = phasic[onset]
            amplitude = phasic[i] - pre_onset

            if amplitude <= amplitude_threshold:
                i += 1
                continue

            half_level = pre_onset + amplitude / 2.0
            half_recovery = None
            j = i + 1

            while j < n:
                if phasic[j] <= half_level:
                    half_recovery = (j - i) / sampling_hz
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

            i = j if j < n else n - 1
            continue

        i += 1

    return responses


def eda_metrics(
    eda_values: Sequence[float],
    sampling_hz: float,
    amplitude_threshold: float = 0.01,
) -> EDAMetrics:
    eda = validate_vector(eda_values, "eda", 8)

    tonic, phasic = decompose_eda(eda, sampling_hz)
    responses = detect_scr_events(
        phasic, sampling_hz, amplitude_threshold=amplitude_threshold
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
        mean_scr_amplitude=mean(amplitudes) if amplitudes else None,
        mean_scr_rise_time=mean(rise_times) if rise_times else None,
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
    Sensibilité baroréflexe par séquences non chevauchantes.

    Après chaque séquence valide, l'indice avance de min_length
    (blocs disjoints ; les derniers battements résiduels d'une rampe
    continue peuvent donc rester non exploités).
    """
    min_length = _require_int(min_length, "min_length", minimum=3)

    if isinstance(correlation_threshold, bool):
        raise InvalidSignalError(
            "correlation_threshold doit être numérique."
        )

    try:
        corr_thr = float(correlation_threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError(
            "correlation_threshold doit être numérique."
        ) from exc

    if not math.isfinite(corr_thr) or not 0.0 <= corr_thr <= 1.0:
        raise InvalidSignalError(
            "correlation_threshold doit être dans [0, 1]."
        )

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

        all_up = all(d > 0 for d in sbp_diffs) and all(
            d > 0 for d in ibi_diffs
        )
        all_down = all(d < 0 for d in sbp_diffs) and all(
            d < 0 for d in ibi_diffs
        )

        if not (all_up or all_down):
            i += 1
            continue

        try:
            r = pearson_correlation(
                sbp_segment, ibi_segment, "sbp", "ibi"
            )
        except ZeroVarianceError:
            i += 1
            continue

        if abs(r) < corr_thr:
            i += 1
            continue

        mean_sbp = mean(sbp_segment)
        mean_ibi = mean(ibi_segment)

        num = math.fsum(
            (sbp_segment[k] - mean_sbp) * (ibi_segment[k] - mean_ibi)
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
    nn = validate_vector(nn_values_ms, "nn", 16)
    resp = validate_vector(respiration_values, "resp", 16)

    if len(nn) != len(resp):
        raise InvalidSignalError(
            "NN et respiration de longueurs différentes."
        )

    sampling_hz = validate_positive_number(sampling_hz, "sampling_hz")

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

    freqs_nn, psd_nn = welch_psd(
        nn_centered, sampling_hz=sampling_hz, nperseg=nperseg
    )
    freqs_resp, psd_resp = welch_psd(
        resp_centered, sampling_hz=sampling_hz, nperseg=nperseg
    )

    hf_power = band_power(
        freqs_nn, psd_nn, HRV_HF_BAND[0], HRV_HF_BAND[1]
    )
    resp_band_power = band_power(
        freqs_resp, psd_resp, RESPIRATION_MIN_HZ, RESPIRATION_MAX_HZ
    )

    hf_ln = math.log(hf_power) if hf_power > EPSILON else None
    amplitude = (
        math.sqrt(2.0 * hf_power) if hf_power > EPSILON else None
    )

    coherence, freqs = _magnitude_squared_coherence(
        nn_centered, resp_centered, sampling_hz, nperseg
    )

    peak_coherence = None
    peak_coherence_hz = None
    if coherence is not None and freqs is not None:
        in_band = [
            (c, f) for f, c in zip(freqs, coherence)
            if HRV_HF_BAND[0] <= f <= HRV_HF_BAND[1]
        ]
        if in_band:
            peak_coherence, peak_coherence_hz = max(
                in_band, key=lambda pair: pair[0]
            )

    return RSAMetrics(
        amplitude_ms=amplitude,
        hf_power_ln=hf_ln,
        respiratory_band_power=resp_band_power,
        coherence_peak=peak_coherence,
        coherence_peak_hz=peak_coherence_hz,
    )


def _magnitude_squared_coherence(
    x: Sequence[float],
    y: Sequence[float],
    sampling_hz: float,
    nperseg: int,
) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    n = len(x)
    if len(y) != n or n < nperseg:
        return (None, None)

    step = max(1, nperseg // 2)
    window = _hann_window(nperseg)
    window_power = math.fsum(w * w for w in window)

    if window_power <= EPSILON:
        return (None, None)

    n_fft = nperseg if _HAS_NUMPY else _next_power_of_two(nperseg)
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
            half = n_fft // 2 + 1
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

    freqs = [i * sampling_hz / n_fft for i in range(len(coherence))]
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
    rt = validate_times(respiration_times, "respiration_times")
    et = validate_times(eda_times, "eda_times")

    rv = validate_vector(respiration_values, "respiration_values")
    tonic = validate_vector(eda_tonic_values, "eda_tonic_values")
    phasic = validate_vector(eda_phasic_values, "eda_phasic_values")

    if len(rt) != len(rv):
        raise InvalidSignalError("Temps et respiration incompatibles.")

    if len(et) != len(tonic) or len(et) != len(phasic):
        raise InvalidSignalError("Temps et séries EDA incompatibles.")

    if (sbp_times is None) != (sbp_values is None):
        raise InvalidSignalError(
            "sbp_times et sbp_values doivent être fournis ensemble."
        )

    sampling_hz = validate_positive_number(sampling_hz, "sampling_hz")
    max_gap_seconds = validate_positive_number(
        max_gap_seconds, "max_gap_seconds"
    )

    start = max(nn.times[0], rt[0], et[0])
    end = min(nn.times[-1], rt[-1], et[-1])

    sbp_grid = None
    st: List[float] = []
    sv: List[float] = []
    if sbp_times is not None and sbp_values is not None:
        st = validate_times(sbp_times, "sbp_times")
        sv = validate_vector(sbp_values, "sbp_values")

        if len(st) != len(sv):
            raise InvalidSignalError("Temps et SBP incompatibles.")

        start = max(start, st[0])
        end = min(end, st[-1])

    grid = make_regular_grid(start, end, sampling_hz)
    if len(grid) < 3:
        raise InsufficientDataError("Grille commune trop courte.")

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
    """Couplage instantané. Corrélations signées préservées."""
    if not signals:
        raise InvalidSignalError("Au moins un signal est requis.")

    if len(signals) != len(signal_names):
        raise InvalidSignalError("Noms et signaux incompatibles.")

    correlations = []
    contributions = []

    for signal, name in zip(signals, signal_names):
        correlation = pearson_correlation(
            signal, reference, x_name=name, y_name="NN_reference"
        )
        correlations.append(correlation)
        contributions.append(correlation ** 2)

    total = math.fsum(contributions)

    if total == 0.0:
        return CouplingResult(
            effective_diversity=None,
            total_coupling=0.0,
            contributions=tuple(contributions),
            probabilities=tuple(),
            correlations=tuple(correlations),
            estimable=False,
            reason="Toutes les corrélations sont nulles.",
        )

    probabilities = [value / total for value in contributions]
    denominator = math.fsum(value * value for value in probabilities)
    diversity = 1.0 / denominator if denominator > 0.0 else None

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
) -> SignalQualityIndex:
    """
    Indice de qualité heuristique.

    variance_ratio compare la variance observée à un seuil de
    référence basé sur un coefficient de variation de 5 % autour de
    |moyenne| (ou variance 1.0 si la moyenne est quasi nulle).
    """
    if not values:
        raise InsufficientDataError("Signal vide.")

    n = len(values)
    numeric = []

    for value in values:
        if isinstance(value, bool):
            continue
        try:
            v = float(value)
            if math.isfinite(v):
                numeric.append(v)
        except (TypeError, ValueError, OverflowError):
            continue

    completeness = len(numeric) / n

    if len(numeric) < 2:
        return SignalQualityIndex(
            modality=name,
            completeness=completeness,
            variance_ratio=0.0,
            clipping_fraction=1.0,
            overall_sqi=0.0,
        )

    v = variance(numeric)
    mean_abs = abs(mean(numeric))
    expected_var = (0.05 * mean_abs) ** 2 if mean_abs > EPSILON else 1.0
    variance_ratio = min(1.0, v / expected_var)

    min_v = min(numeric)
    max_v = max(numeric)
    at_bounds = sum(
        1 for x in numeric
        if abs(x - min_v) < 1e-9 or abs(x - max_v) < 1e-9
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
    Découpe et audite les séries synchronisées par fenêtres fixes.

    Note : data.nn_ms est rééchantillonné sur une grille régulière.
    Les métriques temporelles/non-linéaires (RMSSD, pNN50, SD1/SD2,
    DFA, SampEn) y sont donc purement exploratoires.
    """
    window_seconds = validate_positive_number(
        window_seconds, "window_seconds"
    )
    compute_full_audit = _require_bool(
        compute_full_audit, "compute_full_audit"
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
        eda_full = [t + p for t, p in zip(tonic, phasic)]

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
                except (
                    InsufficientDataError,
                    ZeroVarianceError,
                    InvalidSignalError,
                ):
                    pass

                try:
                    hrv_freq = hrv_frequency_domain(nn, data.sampling_hz)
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
                        eda_full, data.sampling_hz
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
        raise InsufficientDataError("Aucune fenêtre complète.")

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

    return list(values[-shift:]) + list(values[:-shift])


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

    _require_int(permutations, "permutations", minimum=1)
    _require_int(min_shift, "min_shift", minimum=1)

    if min_shift >= len(y_values):
        raise InvalidSignalError("min_shift invalide.")

    observed = pearson_correlation(x_values, y_values)

    rng = random.Random(seed)
    shifts = list(range(min_shift, len(y_values) - min_shift + 1))

    if not shifts:
        raise InsufficientDataError("Aucun décalage admissible.")

    null_values = []

    for _ in range(permutations):
        shifted = circular_shift(y_values, rng.choice(shifts))
        try:
            null_values.append(pearson_correlation(x_values, shifted))
        except ZeroVarianceError:
            continue

    if not null_values:
        raise NonEstimableError("Distribution nulle non estimable.")

    extreme = sum(
        abs(value) >= abs(observed) for value in null_values
    )
    p_value = (extreme + 1) / (len(null_values) + 1)

    return {
        "observed": observed,
        "p_value": p_value,
        "null_count": float(len(null_values)),
        "null_mean": mean(null_values),
    }


# ===========================================================================
# ANALYSE DU COUPLAGE RETARDÉ — PER-MODALITY
# ===========================================================================

def analyze_lagged_coupling(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
    max_lag: int = DEFAULT_MAX_LAG,
    alpha: float = DEFAULT_LAG_ALPHA,
) -> Dict[str, object]:
    """Recherche le meilleur décalage PROPRE à chaque modalité."""
    _require_int(max_lag, "max_lag", minimum=0)

    if isinstance(alpha, bool):
        raise InvalidSignalError("alpha doit être numérique.")

    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError("alpha doit être numérique.") from exc

    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise InvalidSignalError(
            "alpha doit être strictement compris entre 0 et 1."
        )

    ref = validate_vector(reference, "reference", minimum_length=3)
    n = len(ref)
    L = max_lag

    if not signals:
        raise InvalidSignalError("Au moins un signal est requis.")

    validated_signals = [
        validate_vector(signal, f"signal_{i}", minimum_length=3)
        for i, signal in enumerate(signals)
    ]

    if any(len(s) != n for s in validated_signals):
        raise InvalidSignalError("Longueurs incompatibles.")

    if n < max(1200, 29 * (2 * L + 1)):
        raise InvalidSignalError("Série trop courte pour ce test.")

    shifts = list(range(2 * L + 1, n - 2 * L))
    if not shifts:
        raise InsufficientDataError("Aucun substitut circulaire.")

    stride = max(
        1,
        (len(shifts) + DEFAULT_LAG_NULL_MAX - 1) // DEFAULT_LAG_NULL_MAX,
    )
    shifts = shifts[::stride]

    def best(signal, ref_values):
        core = ref_values[L:n - L]
        found = None

        for lag in sorted(range(-L, L + 1), key=lambda v: (abs(v), v)):
            segment = signal[L + lag:n - L + lag]
            try:
                r = pearson_correlation(segment, core)
            except ZeroVarianceError:
                continue

            contribution = r * r
            if found is None or contribution > found[0]:
                found = (contribution, lag, r)

        if found is None:
            raise NonEstimableError("Aucun décalage estimable.")
        return found

    observed = [best(signal, ref) for signal in validated_signals]
    phi = math.fsum(c for c, _, _ in observed)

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
        raise NonEstimableError("Aucun substitut circulaire estimable.")

    extreme = sum(value >= phi - 1e-12 for value in null)
    p_value = (1 + extreme) / (1 + len(null))

    contributions = [c for c, _, _ in observed]
    lags = [lag for _, lag, _ in observed]
    correlations_signed = [r for _, _, r in observed]

    probabilities = []
    d_eff = None

    if phi > 0.0:
        probabilities = [c / phi for c in contributions]

        if p_value <= alpha:
            denominator = math.fsum(p * p for p in probabilities)
            if denominator > 0.0:
                d_eff = 1.0 / denominator

    return {
        "phi": phi,
        "p_value": p_value,
        "d_eff": d_eff,
        "lags": lags,
        "correlations": correlations_signed,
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
        "diversity_interpretation": "per_modality_lag_diversity",
        "diversity_meaning": (
            "Répartition des contributions maximales individuelles, "
            "chaque modalité à son propre décalage optimal. "
            "Ne représente PAS une configuration simultanée."
        ),
    }


# ===========================================================================
# ANALYSE DU COUPLAGE RETARDÉ — DÉCALAGE COMMUN
# ===========================================================================

def analyze_common_lag_coupling(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
    max_lag: int = DEFAULT_MAX_LAG,
    alpha: float = DEFAULT_LAG_ALPHA,
) -> Dict[str, object]:
    """Recherche un décalage UNIQUE, commun à toutes les modalités."""
    _require_int(max_lag, "max_lag", minimum=0)

    if isinstance(alpha, bool):
        raise InvalidSignalError("alpha doit être numérique.")

    try:
        alpha = float(alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError("alpha doit être numérique.") from exc

    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise InvalidSignalError(
            "alpha doit être strictement compris entre 0 et 1."
        )

    ref = validate_vector(reference, "reference", minimum_length=3)
    n = len(ref)
    L = max_lag

    if not signals:
        raise InvalidSignalError("Au moins un signal est requis.")

    validated_signals = [
        validate_vector(signal, f"signal_{i}", minimum_length=3)
        for i, signal in enumerate(signals)
    ]

    if any(len(s) != n for s in validated_signals):
        raise InvalidSignalError("Longueurs incompatibles.")

    if n < max(1200, 29 * (2 * L + 1)):
        raise InvalidSignalError("Série trop courte pour ce test.")

    ordered_lags = sorted(range(-L, L + 1), key=lambda v: (abs(v), v))

    def phi_at_lag(lag, sigs, ref_values):
        core = ref_values[L:n - L]
        total = 0.0
        correlations = []
        estimable_count = 0
        for signal in sigs:
            segment = signal[L + lag:n - L + lag]
            try:
                r = pearson_correlation(segment, core)
            except ZeroVarianceError:
                correlations.append(0.0)
                continue
            estimable_count += 1
            correlations.append(r)
            total += r * r
        return total, correlations, estimable_count

    best_lag = 0
    best_phi = -1.0
    best_correlations: List[float] = []

    for lag in ordered_lags:
        phi, corrs, estimable_count = phi_at_lag(lag, validated_signals, ref)
        if estimable_count == 0:
            continue
        if phi > best_phi:
            best_phi = phi
            best_lag = lag
            best_correlations = corrs

    if best_phi < 0.0:
        raise NonEstimableError("Aucun décalage commun estimable.")

    shifts = list(range(2 * L + 1, n - 2 * L))
    if not shifts:
        raise InsufficientDataError("Aucun substitut circulaire.")

    stride = max(
        1,
        (len(shifts) + DEFAULT_LAG_NULL_MAX - 1) // DEFAULT_LAG_NULL_MAX,
    )
    shifts = shifts[::stride]

    null = []
    for shift in shifts:
        shifted_ref = circular_shift(ref, shift)
        candidates = []
        for lag in ordered_lags:
            phi_val, _, estimable_count = phi_at_lag(
                lag, validated_signals, shifted_ref
            )
            if estimable_count > 0:
                candidates.append(phi_val)
        if not candidates:
            continue
        null.append(max(candidates))

    if not null:
        raise NonEstimableError("Aucun substitut circulaire estimable.")

    extreme = sum(value >= best_phi - 1e-12 for value in null)
    p_value = (1 + extreme) / (1 + len(null))

    contributions = [r * r for r in best_correlations]
    probabilities = []
    d_eff = None

    if best_phi > 0.0:
        probabilities = [c / best_phi for c in contributions]

        if p_value <= alpha:
            denominator = math.fsum(p * p for p in probabilities)
            if denominator > 0.0:
                d_eff = 1.0 / denominator

    return {
        "common_lag": best_lag,
        "phi": best_phi,
        "p_value": p_value,
        "d_eff": d_eff,
        "correlations": best_correlations,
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
        "diversity_interpretation": "common_lag_diversity",
        "diversity_meaning": (
            "Répartition des contributions à un décalage UNIQUE "
            "commun. Représente une configuration temporelle "
            "collective."
        ),
    }


# ===========================================================================
# COMPARAISON DES DEUX APPROCHES
# ===========================================================================

def compare_lag_analyses(
    signals: Sequence[Sequence[float]],
    reference: Sequence[float],
    max_lag: int = DEFAULT_MAX_LAG,
    alpha: float = DEFAULT_LAG_ALPHA,
) -> Dict[str, object]:
    """Compare diversité per-modality et décalage commun."""
    per_mod = analyze_lagged_coupling(
        signals, reference, max_lag=max_lag, alpha=alpha
    )
    common = analyze_common_lag_coupling(
        signals, reference, max_lag=max_lag, alpha=alpha
    )

    ratio = None
    if per_mod["phi"] > 0.0:
        ratio = common["phi"] / per_mod["phi"]

    both_significant = bool(per_mod["significant"] and common["significant"])

    if ratio is None:
        interpretation = "not_estimable"
    elif not per_mod["significant"] and not common["significant"]:
        interpretation = "not_significant"
    elif ratio > 0.85:
        interpretation = "modalities_temporally_aligned"
    elif ratio > 0.5:
        interpretation = "partial_alignment"
    else:
        interpretation = "modalities_temporally_dispersed"

    return {
        "per_modality": per_mod,
        "common_lag": common,
        "coherence_ratio": ratio,
        "both_significant": both_significant,
        "interpretation": interpretation,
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

    _require_int(bootstraps, "bootstraps", minimum=1)
    _require_int(block_size, "block_size", minimum=1)

    if block_size > len(x_values):
        raise InvalidSignalError("Taille de bloc invalide.")

    if isinstance(confidence, bool):
        raise InvalidSignalError("confidence doit être numérique.")

    try:
        confidence = float(confidence)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSignalError("confidence doit être numérique.") from exc

    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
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
            correlations.append(pearson_correlation(sample_x, sample_y))
        except ZeroVarianceError:
            continue

    if len(correlations) < max(10, bootstraps // 2):
        raise NonEstimableError("Bootstrap insuffisamment estimable.")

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
    """Porte de validation conservatrice."""
    analytical_validity = _require_bool(
        analytical_validity, "analytical_validity"
    )
    construct_validity = _require_bool(
        construct_validity, "construct_validity"
    )
    external_replication = _require_bool(
        external_replication, "external_replication"
    )
    mechanistic_support = _require_bool(
        mechanistic_support, "mechanistic_support"
    )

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
# MÉTADONNÉES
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


def validate_metadata(metadata: AcquisitionMetadata) -> None:
    required = (
        metadata.participant_id,
        metadata.session_id,
        metadata.data_type,
        metadata.nn_unit,
        metadata.respiration_unit,
        metadata.eda_unit,
        metadata.posture,
    )

    if any(value is None or not str(value).strip() for value in required):
        raise InvalidSignalError("Métadonnées obligatoires manquantes.")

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
        if isinstance(metadata.age_years, bool):
            raise InvalidSignalError("Âge invalide (booléen).")
        try:
            age = float(metadata.age_years)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InvalidSignalError("Âge non numérique.") from exc
        if not math.isfinite(age) or age < 0.0 or age > 130.0:
            raise InvalidSignalError("Âge hors domaine physiologique.")

    _require_bool(metadata.movement_recorded, "movement_recorded")
    _require_bool(metadata.respiration_recorded, "respiration_recorded")
    _require_bool(metadata.temperature_recorded, "temperature_recorded")
    _require_bool(
        metadata.medication_context_recorded,
        "medication_context_recorded",
    )


# ===========================================================================
# RAPPORT SYNTHÉTIQUE
# ===========================================================================

def summarize_windows(
    windows: Sequence[WindowResult],
) -> Dict[str, object]:
    """Synthèse des fenêtres + détection d'incohérences."""
    if not windows:
        raise InsufficientDataError("Aucune fenêtre.")

    valid = []
    invalid = []
    inconsistent = []

    for item in windows:
        if item.estimable and item.effective_diversity is not None:
            valid.append(item)
        elif not item.estimable and item.effective_diversity is None:
            invalid.append(item)
        else:
            inconsistent.append(item.index)

    if inconsistent:
        raise InvalidSignalError(
            f"Fenêtres incohérentes (estimable vs diversité) : "
            f"indices {inconsistent}."
        )

    if not valid:
        raise InsufficientDataError("Aucune fenêtre estimable.")

    diversity = [item.effective_diversity for item in valid]
    coupling = [item.total_coupling for item in valid]
    nn_amplitude = [item.nn_rms_ms for item in valid]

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
        "mean_sdnn_ms": mean(sdnn_values) if sdnn_values else None,
        "mean_rmssd_ms": mean(rmssd_values) if rmssd_values else None,
        "mean_lf_hf_ratio": (
            mean(lf_hf_values) if lf_hf_values else None
        ),
        "reasons": [
            item.reason for item in invalid if item.reason is not None
        ],
    }


# ===========================================================================
# GÉNÉRATION SYNTHÉTIQUE
# ===========================================================================

def generate_realistic_physiology(
    duration_seconds: float = 300.0,
    sampling_hz: float = DEFAULT_GRID_HZ,
    seed: int = DEFAULT_SEED,
) -> Dict[str, object]:
    """Physiologie synthétique réaliste (aucune validation bio)."""
    rng = random.Random(seed)

    n = int(duration_seconds * sampling_hz)
    t = [i / sampling_hz for i in range(n)]

    resp_freq_base = 0.25
    resp_freq_slow = 0.02
    respiration = []
    resp_phases = []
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
        resp_phases.append(resp_phase)

    nn = []
    lf_phase = 0.0

    for i in range(n):
        lf_phase += 2.0 * math.pi * 0.1 / sampling_hz
        rs = 40.0 * math.sin(resp_phases[i])
        lf = 30.0 * math.sin(lf_phase)
        noise = rng.gauss(0.0, 15.0)
        nn.append(850.0 + rs + lf + noise)

    eda_tonic = [
        5.0
        + 0.5 * math.sin(2.0 * math.pi * 0.005 * t[i])
        + rng.gauss(0.0, 0.02)
        for i in range(n)
    ]

    eda_phasic = [0.0] * n
    scr_event_times = [15.0, 45.0, 80.0, 130.0, 175.0, 220.0, 260.0]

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
            eda_phasic[start_idx + offset] += amplitude * math.sin(
                math.pi * phase
            )

    sbp = [
        120.0 + 0.3 * (nn[i] - 850.0) + rng.gauss(0.0, 2.0)
        for i in range(n)
    ]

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


# ===========================================================================
# DÉMONSTRATION
# ===========================================================================

def run_synthetic_demo() -> Dict[str, object]:
    """Démonstration intégrant HRV, EDA, BRS, RSA, SQI, retardé."""
    physiology = generate_realistic_physiology(
        duration_seconds=300.0,
        sampling_hz=DEFAULT_GRID_HZ,
        seed=DEFAULT_SEED,
    )

    nn = physiology["nn_ms"]
    resp = physiology["respiration"]
    tonic = physiology["eda_tonic"]
    phasic = physiology["eda_phasic"]
    eda_full = [t + p for t, p in zip(tonic, phasic)]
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

    try:
        hrv_t = hrv_time_domain(nn)
        print("HRV temporel (série rééchantillonnée, exploratoire) :")
        print(f"  SDNN     = {hrv_t.sdnn_ms:.3f} ms")
        print(f"  RMSSD    = {hrv_t.rmssd_ms:.3f} ms")
        print(f"  pNN50    = {hrv_t.pnn50:.3f}")
        print(f"  HR       = {hrv_t.hr_bpm:.2f} bpm")
    except Exception as exc:
        print(f"HRV temporel indisponible : {exc}")

    try:
        hrv_f = hrv_frequency_domain(nn, fs)
        print("HRV fréquentiel :")
        print(f"  VLF      = {hrv_f.vlf_power:.3f}")
        print(f"  LF       = {hrv_f.lf_power:.3f}")
        print(f"  HF       = {hrv_f.hf_power:.3f}")
        print(f"  LF/HF    = {hrv_f.lf_hf_ratio}")
    except Exception as exc:
        print(f"HRV fréquentiel indisponible : {exc}")

    try:
        hrv_nl = hrv_nonlinear(nn)
        print("HRV non-linéaire (série rééchantillonnée, exploratoire) :")
        print(f"  SD1      = {hrv_nl.sd1_ms:.3f} ms")
        print(f"  SD2      = {hrv_nl.sd2_ms:.3f} ms")
        print(f"  DFA a1   = {hrv_nl.dfa_alpha1}")
    except Exception as exc:
        print(f"HRV non-linéaire indisponible : {exc}")

    try:
        rm = respiration_metrics(resp, fs)
        print("Respiration :")
        print(f"  Fréquence = {rm.rate_breaths_per_min}")
        print(f"  Amplitude = {rm.amplitude:.3f}")
    except Exception as exc:
        print(f"Respiration indisponible : {exc}")

    try:
        em = eda_metrics(eda_full, fs)
        print("EDA (tonic + phasic) :")
        print(f"  SCL moyen = {em.scl_mean:.3f}")
        print(f"  SCR count = {em.scr_count}")
    except Exception as exc:
        print(f"EDA indisponible : {exc}")

    try:
        rsa = respiratory_sinus_arrhythmia(nn, resp, fs)
        print("RSA :")
        print(f"  Amplitude        = {rsa.amplitude_ms}")
        print(f"  HF log           = {rsa.hf_power_ln}")
        print(f"  Cohérence pic HF = {rsa.coherence_peak}")
        print(f"  Fréquence pic HF = {rsa.coherence_peak_hz}")
    except Exception as exc:
        print(f"RSA indisponible : {exc}")

    try:
        brs = baroreflex_sequences(sbp, nn)
        print("BRS (série rééchantillonnée, exploratoire) :")
        print(f"  Pente     = {brs.slope_ms_per_mmhg}")
        print(f"  Séquences = {brs.sequence_count}")
    except Exception as exc:
        print(f"BRS indisponible : {exc}")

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

    print()
    print("Analyse retardée — diversité PAR modalité")
    print("-" * 72)

    try:
        result = analyze_lagged_coupling(
            [resp, tonic, phasic],
            nn,
            max_lag=10,
            alpha=0.05,
        )
        print(f"  Phi retardé       = {result['phi']:.4f}")
        print(f"  p-value           = {result['p_value']:.4f}")
        print(f"  Décalages         = {result['lags']}")
        print(
            f"  Corrélations      = "
            f"{[f'{r:+.3f}' for r in result['correlations']]}"
        )
        print(f"  D_eff (si signif.)= {result['d_eff']}")
        print(
            f"  Interprétation    = "
            f"{result['diversity_interpretation']}"
        )
        print(f"  Signification     = {result['diversity_meaning']}")
    except Exception as exc:
        print(f"  Indisponible : {exc}")

    print()
    print("Analyse retardée — diversité à décalage COMMUN")
    print("-" * 72)

    try:
        result_common = analyze_common_lag_coupling(
            [resp, tonic, phasic],
            nn,
            max_lag=10,
            alpha=0.05,
        )
        print(f"  Décalage commun   = {result_common['common_lag']}")
        print(f"  Phi commun        = {result_common['phi']:.4f}")
        print(f"  p-value           = {result_common['p_value']:.4f}")
        print(f"  D_eff (si signif.)= {result_common['d_eff']}")
    except Exception as exc:
        print(f"  Indisponible : {exc}")

    print()
    print("Cohérence temporelle des modalités")
    print("-" * 72)

    try:
        comparison = compare_lag_analyses(
            [resp, tonic, phasic],
            nn,
            max_lag=10,
            alpha=0.05,
        )
        print(
            f"  Ratio (common / per_mod) = "
            f"{comparison['coherence_ratio']}"
        )
        print(f"  Les deux significatifs   = {comparison['both_significant']}")
        print(f"  Verdict                  = {comparison['interpretation']}")
    except Exception as exc:
        print(f"  Indisponible : {exc}")

    print()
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
# TESTS — BASE (01-32, v4.0 conservés)
# ===========================================================================

class TestBiologicalRelationV4(unittest.TestCase):
    """Tests de base (v4.0/v4.1 conservés)."""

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

    def test_06_diversity_and_coupling_distinct(self):
        strong = compute_coupling(
            [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]],
            [1.0, 2.0, 3.0, 4.0],
            ["a", "b"],
        )
        weak = compute_coupling(
            [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]],
            [1.0, 3.0, 2.0, 4.0],
            ["a", "b"],
        )
        self.assertAlmostEqual(strong.effective_diversity, 2.0)
        self.assertAlmostEqual(weak.effective_diversity, 2.0)
        self.assertGreater(strong.total_coupling, weak.total_coupling)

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
                [0.0, 5.0], [0.0, 10.0], [2.0],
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
            respiration_unit="unit",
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
            x, y, bootstraps=100, block_size=3, seed=42,
        )
        self.assertLessEqual(lower, upper)

    def test_23_synthetic_dimensions(self):
        physiology = generate_realistic_physiology(
            duration_seconds=30.0, sampling_hz=4.0, seed=42,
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
        self.assertEqual(len(result["correlations"]), 3)
        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)
        self.assertEqual(
            result["diversity_interpretation"],
            "per_modality_lag_diversity",
        )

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
            analyze_lagged_coupling([constant], reference, max_lag=5)

    def test_31_lagged_coupling_diversity_bounds(self):
        rng = random.Random(123)
        n = 1200
        reference = [
            math.sin(2.0 * math.pi * i / 70.0)
            + rng.gauss(0.0, 0.1)
            for i in range(n)
        ]
        signals = [
            [reference[(i + 2) % n] + rng.gauss(0.0, 0.15)
             for i in range(n)],
            [reference[(i + 5) % n] + rng.gauss(0.0, 0.15)
             for i in range(n)],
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
        signal = [value + rng.gauss(0.0, 0.05) for value in reference]
        result = analyze_lagged_coupling(
            [signal], reference, max_lag=0, alpha=0.05,
        )
        self.assertEqual(result["max_lag"], 0)
        self.assertEqual(result["lags"], [0])


# ===========================================================================
# TESTS — PHYSIOLOGIQUES (33-62, RESTAURÉS v4.2 + corrections)
# ===========================================================================

class TestBiologicalPhysiology(unittest.TestCase):
    """Tests physiologiques restaurés depuis v4.0 (avec corrections)."""

    def test_33_hrv_time_domain(self):
        nn = [850.0 + 20.0 * math.sin(2.0 * math.pi * i / 10.0)
              for i in range(60)]
        result = hrv_time_domain(nn)
        self.assertGreater(result.sdnn_ms, 0.0)
        self.assertGreater(result.rmssd_ms, 0.0)
        self.assertGreater(result.hr_bpm, 50.0)
        self.assertLess(result.hr_bpm, 100.0)

    def test_34_hrv_time_constant_sdnn_zero(self):
        """
        CORRIGÉ v4.2 : hrv_time_domain n'élève PAS ZeroVarianceError
        sur signal constant. Il retourne SDNN=0 et RMSSD=0.
        """
        result = hrv_time_domain([800.0] * 20)
        self.assertAlmostEqual(result.sdnn_ms, 0.0)
        self.assertAlmostEqual(result.rmssd_ms, 0.0)

    def test_35_hrv_frequency_domain(self):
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
        result = hrv_nonlinear([800.0, 810.0, 820.0, 830.0])
        self.assertIsNone(result.sampen_2)
        self.assertIsNone(result.dfa_alpha1)

    def test_38_respiration_metrics(self):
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
        n = 100
        phasic = [0.0] * n
        for i in range(20, 30):
            phasic[i] = 0.3 * math.sin(math.pi * (i - 20) / 10.0)
        responses = detect_scr_events(phasic, sampling_hz=4.0)
        self.assertGreaterEqual(len(responses), 1)

    def test_41_eda_metrics_synthetic(self):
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
        """
        CORRIGÉ v4.2 : la pente réelle est 5 ms/mmHg, pas 10.
        """
        sbp = [100.0, 102.0, 104.0, 106.0, 108.0,
               110.0, 112.0, 114.0]
        ibi = [800.0, 810.0, 820.0, 830.0, 840.0,
               850.0, 860.0, 870.0]
        result = baroreflex_sequences(sbp, ibi, min_length=3)
        self.assertIsNotNone(result.slope_ms_per_mmhg)
        self.assertGreater(result.sequence_count, 0)
        self.assertAlmostEqual(
            result.slope_ms_per_mmhg, 5.0, delta=0.5,
        )

    def test_43_baroreflex_insufficient_data(self):
        with self.assertRaises(InsufficientDataError):
            baroreflex_sequences([100.0, 101.0], [800.0, 810.0])

    def test_44_rsa_synthetic(self):
        fs = 4.0
        n = 400
        resp = [
            math.sin(2.0 * math.pi * 0.25 * i / fs)
            for i in range(n)
        ]
        nn = [
            850.0
            + 30.0 * resp[i]
            + 10.0 * math.sin(2.0 * math.pi * 0.1 * i / fs)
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
        self.assertLess(sqi.variance_ratio, 0.1)

    def test_50_fft_sine(self):
        n = 8
        values = [
            math.sin(2.0 * math.pi * i / n)
            for i in range(n)
        ]
        spectrum = fft_cooley_tukey(values)
        magnitudes = [abs(c) for c in spectrum]
        peak_index = max(
            range(len(magnitudes)),
            key=lambda i: magnitudes[i],
        )
        self.assertIn(peak_index, (1, n - 1))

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
        self.assertAlmostEqual(power, 0.35, delta=0.01)

    def test_53_ectopic_malik(self):
        rr = [800.0] * 20
        rr[10] = 1500.0
        flagged = detect_ectopic_malik(rr, threshold_fraction=0.2)
        self.assertTrue(flagged[10])

    def test_54_synchronize_physiology(self):
        nn = build_nn_series(
            [float(i) for i in range(20)],
            ["normal"] * 19,
        )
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
        self.assertAlmostEqual(median([1.0, 2.0, 3.0, 4.0]), 2.5)

    def test_59_median_odd(self):
        self.assertAlmostEqual(median([1.0, 2.0, 3.0]), 2.0)

    def test_60_detrend_smoothness(self):
        if not _HAS_NUMPY:
            self.skipTest("numpy requis")
        values = [
            math.sin(2.0 * math.pi * i / 20.0) + 0.05 * i
            for i in range(200)
        ]
        detrended = detrend_smoothness_priors(values, lambda_=500.0)
        self.assertLess(
            abs(mean(detrended[-10:]) - mean(detrended[:10])),
            10.0,
        )

    def test_61_lowpass_moving_average(self):
        values = [1.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0]
        filtered = lowpass_moving_average(values, window_samples=3)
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
# TESTS — v4.1/v4.2 (invariance d'échelle, common lag, etc.)
# ===========================================================================

class TestBiologicalRelationV41(unittest.TestCase):
    """Tests ajoutés en v4.1 pour adresser la critique."""

    def test_scale_invariance_pearson(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 5.0, 4.0, 5.0]

        r1 = pearson_correlation(x, y)

        for scale in [1e-20, 1e-10, 1e10, 1e20]:
            xs = [v * scale for v in x]
            r2 = pearson_correlation(xs, y)
            self.assertAlmostEqual(
                r1, r2, places=6,
                msg=f"Échec à l'échelle {scale}",
            )

    def test_scale_invariance_coupling(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        y = [2.0, 4.0, 5.0, 4.0, 5.0, 7.0, 8.0, 9.0]
        ref = [1.0, 3.0, 3.5, 4.5, 6.0, 6.5, 7.5, 8.5]

        r1 = compute_coupling([x, y], ref, ["a", "b"])
        xs = [v * 1e-25 for v in x]
        ys = [v * 1e25 for v in y]
        r2 = compute_coupling([xs, ys], ref, ["a", "b"])

        self.assertAlmostEqual(
            r1.effective_diversity, r2.effective_diversity, places=6,
        )
        self.assertAlmostEqual(
            r1.total_coupling, r2.total_coupling, places=6,
        )

    def test_labels_aligned_with_values(self):
        nn = build_nn_series(
            [0.0, 0.8, 1.6, 2.4, 3.2, 4.0],
            ["normal", "ectopic", "normal", "normal", "artifact"],
        )
        self.assertEqual(len(nn.times), len(nn.values_ms))
        self.assertEqual(len(nn.times), len(nn.labels))
        for label in nn.labels:
            self.assertIn(
                label, ("normal", "ectopic", "extra", "arrhythmia")
            )
        self.assertEqual(len(nn.all_labels), 5)
        self.assertEqual(len(nn.all_values_ms), 5)

    def test_interpolation_targets_ordered(self):
        with self.assertRaises(InvalidSignalError):
            interpolate_linear(
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [1.5, 0.5, 2.5],
            )

    def test_boolean_validation_strict(self):
        with self.assertRaises(InvalidSignalError):
            validate_biological_claim(
                data_type="human_or_animal_measured",
                analytical_validity="yes",
                construct_validity=True,
                external_replication=True,
                mechanistic_support=True,
            )

        with self.assertRaises(InvalidSignalError):
            circular_shift_test(
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [1.0, 2.0, 3.0, 4.0, 5.0],
                permutations=True,
                min_shift=1,
            )

    def test_known_lag_recovery(self):
        rng = random.Random(42)
        n = 1500
        reference = [rng.gauss(0.0, 1.0) for _ in range(n)]

        for true_lag in [-5, -2, 0, 3, 7]:
            signal = [
                reference[(i - true_lag) % n] + rng.gauss(0.0, 0.05)
                for i in range(n)
            ]
            result = analyze_lagged_coupling(
                [signal], reference, max_lag=10, alpha=0.05,
            )
            detected = result["lags"][0]
            self.assertEqual(
                detected, true_lag,
                msg=f"Lag {true_lag} non récupéré (détecté {detected})",
            )

    def test_common_lag_detection(self):
        rng = random.Random(42)
        n = 1500
        reference = [rng.gauss(0.0, 1.0) for _ in range(n)]

        shift = 3
        signals = [
            [reference[(i - shift) % n] + rng.gauss(0.0, 0.1)
             for i in range(n)]
            for _ in range(3)
        ]
        result = analyze_common_lag_coupling(
            signals, reference, max_lag=10, alpha=0.05,
        )
        self.assertEqual(result["common_lag"], shift)
        self.assertEqual(
            result["diversity_interpretation"],
            "common_lag_diversity",
        )

    def test_common_vs_per_modality_coherent(self):
        rng = random.Random(42)
        n = 1500
        reference = [rng.gauss(0.0, 1.0) for _ in range(n)]

        shift = 3
        signals = [
            [reference[(i - shift) % n] + rng.gauss(0.0, 0.1)
             for i in range(n)]
            for _ in range(3)
        ]
        comparison = compare_lag_analyses(
            signals, reference, max_lag=10, alpha=0.05,
        )
        self.assertGreater(comparison["coherence_ratio"], 0.9)

    def test_common_vs_per_modality_dispersed(self):
        rng = random.Random(42)
        n = 1500
        reference = [rng.gauss(0.0, 1.0) for _ in range(n)]

        signals = [
            [reference[(i - 2) % n] + rng.gauss(0.0, 0.1)
             for i in range(n)],
            [reference[(i - 8) % n] + rng.gauss(0.0, 0.1)
             for i in range(n)],
            [reference[(i + 5) % n] + rng.gauss(0.0, 0.1)
             for i in range(n)],
        ]
        comparison = compare_lag_analyses(
            signals, reference, max_lag=10, alpha=0.05,
        )
        self.assertLess(comparison["coherence_ratio"], 0.8)

    def test_independent_signals_high_pvalue(self):
        rng = random.Random(42)
        n = 1500
        reference = [rng.gauss(0.0, 1.0) for _ in range(n)]
        signal = [rng.gauss(0.0, 1.0) for _ in range(n)]
        result = analyze_lagged_coupling(
            [signal], reference, max_lag=10, alpha=0.05,
        )
        self.assertGreater(result["p_value"], 0.01)

    def test_summarize_inconsistent_windows(self):
        valid_window = WindowResult(
            index=0, start=0.0, end=30.0,
            nn_rms_ms=850.0,
            effective_diversity=2.0,
            total_coupling=0.5,
            estimable=True, reason=None,
        )
        inconsistent = replace(
            valid_window,
            index=1,
            effective_diversity=None,
            estimable=True,
        )
        with self.assertRaises(InvalidSignalError):
            summarize_windows([valid_window, inconsistent])

    def test_signed_correlations_preserved(self):
        rng = random.Random(42)
        n = 1500
        reference = [rng.gauss(0.0, 1.0) for _ in range(n)]
        signal = [-v + rng.gauss(0.0, 0.05) for v in reference]
        result = analyze_lagged_coupling(
            [signal], reference, max_lag=5, alpha=0.05,
        )
        self.assertLess(result["correlations"][0], -0.5)

    def test_require_int_rejects_bool(self):
        with self.assertRaises(InvalidSignalError):
            _require_int(True, "test")

    def test_require_bool_rejects_int(self):
        with self.assertRaises(InvalidSignalError):
            _require_bool(1, "test")
        with self.assertRaises(InvalidSignalError):
            _require_bool("true", "test")


# ===========================================================================
# TESTS — v4.3 (régression des correctifs de l'audit statique)
# ===========================================================================

class TestBiologicalRelationV43(unittest.TestCase):
    """Tests de régression pour les correctifs v4.3."""

    def test_resp_phase_coupled_in_synthetic(self):
        physiology = generate_realistic_physiology(
            duration_seconds=300.0,
            sampling_hz=4.0,
            seed=DEFAULT_SEED,
        )
        r = pearson_correlation(
            physiology["nn_ms"], physiology["respiration"]
        )
        self.assertGreater(abs(r), 0.4)

    def test_rsa_coherence_unpacking_and_types(self):
        fs = 4.0
        n = 400
        resp = [
            math.sin(2.0 * math.pi * 0.25 * i / fs)
            for i in range(n)
        ]
        nn = [
            850.0
            + 30.0 * resp[i]
            + 10.0 * math.sin(2.0 * math.pi * 0.1 * i / fs)
            for i in range(n)
        ]
        result = respiratory_sinus_arrhythmia(nn, resp, fs)
        self.assertIsInstance(result.coherence_peak, float)
        self.assertIsInstance(result.coherence_peak_hz, float)
        self.assertGreater(result.coherence_peak, 0.7)
        self.assertLessEqual(result.coherence_peak, 1.0)
        self.assertAlmostEqual(result.coherence_peak_hz, 0.25, delta=0.05)

    def test_detrend_smoothness_priors_removes_linear_drift(self):
        if not _HAS_NUMPY:
            self.skipTest("numpy requis")
        pure = [math.sin(2.0 * math.pi * i / 20.0) for i in range(200)]
        values = [pure[i] + 0.05 * i for i in range(200)]
        detrended = detrend_smoothness_priors(values, lambda_=500.0)
        x_centered = [
            i - (len(detrended) - 1) / 2.0
            for i in range(len(detrended))
        ]
        detrended_mean = mean(detrended)
        y_centered = [value - detrended_mean for value in detrended]
        denominator = math.fsum(value * value for value in x_centered)
        residual_slope = (
            math.fsum(x * y for x, y in zip(x_centered, y_centered))
            / denominator
        )
        self.assertLess(abs(residual_slope), 0.002)
        self.assertGreater(pearson_correlation(detrended, pure), 0.99)

    def test_eda_metrics_full_signal_detects_injected_scr(self):
        physiology = generate_realistic_physiology(
            duration_seconds=300.0,
            sampling_hz=4.0,
            seed=DEFAULT_SEED,
        )
        tonic = physiology["eda_tonic"]
        phasic = physiology["eda_phasic"]
        eda_full = [t + p for t, p in zip(tonic, phasic)]
        fs = physiology["sampling_hz"]

        scr_threshold = 0.07
        full_res = eda_metrics(eda_full, fs, amplitude_threshold=scr_threshold)
        tonic_res = eda_metrics(tonic, fs, amplitude_threshold=scr_threshold)

        self.assertGreaterEqual(full_res.scr_count, 5)
        self.assertEqual(tonic_res.scr_count, 0)

    def test_welch_psd_non_power_of_two_pure_python(self):
        global _HAS_NUMPY
        fs = 4.0
        values = [
            math.sin(2.0 * math.pi * 0.5 * i / fs)
            for i in range(250)
        ]
        saved = _HAS_NUMPY
        _HAS_NUMPY = False
        try:
            freqs, psd = welch_psd(values, sampling_hz=fs, nperseg=100)
        finally:
            _HAS_NUMPY = saved

        peak_freq = _peak_frequency(freqs, psd, 0.3, 0.7)
        self.assertIsNotNone(peak_freq)
        self.assertAlmostEqual(peak_freq, 0.5, delta=0.05)

    def test_welch_psd_negative_noverlap_rejected(self):
        values = [math.sin(i * 0.1) for i in range(64)]
        with self.assertRaises(InvalidSignalError):
            welch_psd(values, sampling_hz=4.0, nperseg=16, noverlap=-1)

    def test_sample_entropy_non_negative_or_none(self):
        # B > 0 et A == 0 -> doit retourner None (pas un log négatif)
        seq = [
            0.0, 0.0, 10.0,
            0.0, 0.0, 20.0,
            0.0, 0.0, 30.0,
            0.0, 0.0, 40.0,
        ]
        self.assertIsNone(_sample_entropy(seq, m=2, r_fraction=0.1))

    def test_make_regular_grid_includes_endpoint_float_rounding(self):
        grid = make_regular_grid(0.0, 0.3, 10.0)
        self.assertEqual(len(grid), 4)
        self.assertAlmostEqual(grid[-1], 0.3, places=12)

    def test_lowpass_moving_average_small_windows(self):
        values = [1.0, 2.0, 4.0, 8.0]
        self.assertEqual(
            lowpass_moving_average(values, window_samples=1),
            values,
        )
        w2 = lowpass_moving_average(values, window_samples=2)
        self.assertEqual(w2, [1.0, 1.5, 3.0, 6.0])

    def test_build_nn_series_strict_bool_and_corrected_count(self):
        with self.assertRaises(InvalidSignalError):
            build_nn_series(
                [0.0, 0.8, 1.6],
                ["normal", "normal"],
                auto_correct_ectopic=1,
            )

        # 6 intervalles : index 3 = 1400 ms (écart > 20 % de la médiane 800)
        r_times = [0.0, 0.8, 1.6, 2.4, 3.8, 4.6, 5.4]
        labels = [
            "normal", "normal", "normal", "ectopic", "normal", "normal"
        ]
        nn = build_nn_series(r_times, labels, auto_correct_ectopic=True)
        self.assertEqual(nn.corrected_ectopic_count, 1)
        self.assertAlmostEqual(nn.values_ms[3], 800.0)

        # Série < 5 : aucune correction Malik appliquée -> compteur = 0
        nn_short = build_nn_series(
            [0.0, 0.8, 1.6, 3.0, 3.8],
            ["normal", "normal", "ectopic", "normal"],
            auto_correct_ectopic=True,
        )
        self.assertEqual(nn_short.corrected_ectopic_count, 0)

    def test_hrv_time_domain_rejects_negative_nn(self):
        with self.assertRaises(InvalidSignalError):
            hrv_time_domain([800.0, -50.0, 810.0])

    def test_synchronize_physiology_partial_sbp_rejected(self):
        nn = build_nn_series(
            [float(i) for i in range(10)],
            ["normal"] * 9,
        )
        rt = [i * 0.25 for i in range(40)]
        rv = [math.sin(t) for t in rt]
        with self.assertRaises(InvalidSignalError):
            synchronize_physiology(
                nn, rt, rv, rt, [5.0] * 40, [0.1] * 40,
                sampling_hz=4.0,
                sbp_times=rt,
            )

    def test_metadata_rejects_nan_age_and_none_required(self):
        bad_age = AcquisitionMetadata(
            participant_id="P01",
            session_id="S01",
            data_type="human_or_animal_measured",
            ecg_sampling_hz=1000.0,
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
            age_years=float("nan"),
        )
        with self.assertRaises(InvalidSignalError):
            validate_metadata(bad_age)

        bad_none = replace(bad_age, age_years=None, participant_id=None)
        with self.assertRaises(InvalidSignalError):
            validate_metadata(bad_none)

    def test_common_lag_constant_signal_raises_non_estimable(self):
        reference = [
            math.sin(2.0 * math.pi * i / 40.0)
            for i in range(1200)
        ]
        constant = [1.0] * 1200
        with self.assertRaises(NonEstimableError):
            analyze_common_lag_coupling([constant], reference, max_lag=5)

    def test_compare_lag_analyses_not_significant_on_noise(self):
        rng = random.Random(42)
        n = 1500
        reference = [rng.gauss(0.0, 1.0) for _ in range(n)]
        signals = [
            [rng.gauss(0.0, 1.0) for _ in range(n)]
            for _ in range(3)
        ]
        comparison = compare_lag_analyses(
            signals, reference, max_lag=5, alpha=1e-4,
        )
        self.assertFalse(comparison["both_significant"])
        self.assertEqual(comparison["interpretation"], "not_significant")

    def test_signal_quality_index_negative_mean(self):
        values = [
            -100.0 + 5.0 * math.sin(2.0 * math.pi * i / 20.0)
            for i in range(100)
        ]
        sqi = signal_quality_index(values, "neg")
        self.assertAlmostEqual(sqi.variance_ratio, 0.5, delta=0.05)
        self.assertGreater(sqi.overall_sqi, 0.7)

    def test_baroreflex_rejects_min_length_below_three(self):
        with self.assertRaises(InvalidSignalError):
            baroreflex_sequences(
                [100.0, 102.0, 104.0, 106.0, 108.0],
                [800.0, 810.0, 820.0, 830.0, 840.0],
                min_length=2,
            )


class TestBiologicalRelationV44(unittest.TestCase):
    def test_detrend_smoothness_priors_short_series_exact(self):
        lam = 10.0

        for values in ([0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]):
            y = np.asarray(values, dtype=float)
            d2 = np.diff(np.eye(len(y)), n=2, axis=0)
            expected = y - np.linalg.solve(
                np.eye(len(y)) + lam ** 2 * d2.T @ d2,
                y,
            )
            actual = detrend_smoothness_priors(values, lambda_=lam)
            self.assertTrue(np.allclose(actual, expected, atol=1e-10))

        self.assertEqual(
            detrend_smoothness_priors([3.0, 4.0], lambda_=0.0),
            [0.0, 0.0],
        )


# ===========================================================================
# EXÉCUTION
# ===========================================================================

def run_tests() -> None:
    suite = unittest.TestSuite()
    loader = unittest.defaultTestLoader
    suite.addTests(
        loader.loadTestsFromTestCase(TestBiologicalRelationV4)
    )
    suite.addTests(
        loader.loadTestsFromTestCase(TestBiologicalPhysiology)
    )
    suite.addTests(
        loader.loadTestsFromTestCase(TestBiologicalRelationV41)
    )
    suite.addTests(
        loader.loadTestsFromTestCase(TestBiologicalRelationV43)
    )
    suite.addTests(
        loader.loadTestsFromTestCase(TestBiologicalRelationV44)
    )

    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    run_tests()
    run_synthetic_demo()
