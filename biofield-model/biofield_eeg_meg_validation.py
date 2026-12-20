
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL
PROTOCOLE INITIAL DE VALIDATION EEG / MEG DU VOLUME OPÉRATIONNEL

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Fichier : biofield_eeg_meg_validation.py

STATUT
------
Prototype mathématique et méthodologique autonome.
Aucune intégration ou modification des modules existants.

OBJECTIF
--------
Étudier si une organisation informationnelle calculée à partir de
signaux EEG/MEG présente :

1. Une association reproductible avec des étiquettes expérimentales.
2. Une structure temporelle distincte de substituts statistiques.

DÉFINITION OPÉRATIONNELLE
-------------------------
Les données sont organisées sous la forme :

    data[epoch, channel, sample]

Les étiquettes expérimentales sont organisées sous la forme :

    labels[epoch]

Pour chaque canal k et chaque fenêtre temporelle :

    phi_k = I(X_k ; Y)

où I est une estimation discrète de l'information mutuelle entre
une caractéristique du signal et l'étiquette expérimentale.

La caractéristique initiale est le logarithme de la puissance
moyenne du signal dans la fenêtre :

    X_k = log(mean(signal_k ** 2) + epsilon)

Les contributions sont normalisées :

    p_k = phi_k / sum(phi_j)

Le volume opérationnel est :

    V_P = 1 / sum(p_k ** 2 / DeltaV_k)

DeltaV_k représente un volume conventionnel associé à chaque
canal ou unité spatiale.

IMPORTANT :
- DeltaV_k = 1 mm³ par défaut est une convention.
- Les canaux EEG/MEG ne sont pas automatiquement des cellules
  spatiales indépendantes.
- L'information mutuelle n'est pas une densité spatiale physique.
- Les contributions phi_k ne sont pas des probabilités physiques.
- V_P est un estimateur opérationnel exploratoire.

DEUX PROTOCOLES DISTINCTS
-------------------------
A. ALIGNEMENT ÉVÉNEMENTIEL
   Décalage circulaire des étiquettes entre les epochs.
   Le signal reste inchangé.
   Cette opération teste l'association entre les observations
   et les étiquettes, sous réserve que l'ordre des epochs soit
   expérimentalement pertinent.

B. STRUCTURE TEMPORELLE
   Randomisation de phase indépendante des signaux.
   Le spectre de puissance est préservé.
   La structure de phase temporelle est modifiée.
   Cette méthode ne préserve pas nécessairement la distribution
   d'amplitude ni l'autocorrélation exacte.

LIMITES
-------
- Les données doivent être prétraitées en amont.
- Les epochs doivent être comparables.
- Les fenêtres doivent être définies avant l'analyse.
- Les canaux doivent être cohérents entre les epochs.
- Les données synthétiques ne constituent pas une validation
  empirique.
- Les tests statistiques ne remplacent pas un plan expérimental.
- Les comparaisons entre sujets et sessions nécessitent une
  procédure dédiée.

DÉPENDANCE
----------
NumPy

Licence : usage scientifique exploratoire.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import unittest

import numpy as np


# ---------------------------------------------------------------------------
# EXCEPTIONS
# ---------------------------------------------------------------------------

class BiofieldValidationError(ValueError):
    """Erreur de validation des données ou paramètres."""


class InsufficientDataError(BiofieldValidationError):
    """Données insuffisantes pour effectuer le protocole."""


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ValidationConfig:
    """
    Paramètres du protocole.

    windows :
        Liste de fenêtres exprimées en indices d'échantillons.
        Une fenêtre est définie par (start, stop).
        Si aucune fenêtre n'est fournie, l'epoch entière est utilisée.

    information_bins :
        Nombre maximal de classes utilisées pour discrétiser
        les caractéristiques continues.

    n_surrogates :
        Nombre de substituts statistiques.

    alpha :
        Seuil de significativité nominal.

    delta_volumes_mm3 :
        Volumes conventionnels par canal, en mm³.
        Si None, chaque canal reçoit 1 mm³.
    """

    windows: tuple[tuple[int, int], ...] = ()
    information_bins: int = 5
    n_surrogates: int = 199
    alpha: float = 0.05
    epsilon: float = 1e-12
    delta_volumes_mm3: tuple[float, ...] | None = None
    random_seed: int = 20261220

    def validate(self) -> None:
        if self.information_bins < 2:
            raise BiofieldValidationError(
                "information_bins doit être supérieur ou égal à 2."
            )

        if self.n_surrogates < 20:
            raise BiofieldValidationError(
                "Au moins 20 substituts sont requis."
            )

        if not 0.0 < self.alpha < 1.0:
            raise BiofieldValidationError(
                "alpha doit appartenir à ]0, 1[."
            )

        if self.epsilon <= 0.0:
            raise BiofieldValidationError(
                "epsilon doit être strictement positif."
            )

        if self.delta_volumes_mm3 is not None:
            if len(self.delta_volumes_mm3) == 0:
                raise BiofieldValidationError(
                    "delta_volumes_mm3 ne peut pas être vide."
                )

            if any(
                not np.isfinite(v) or v <= 0.0
                for v in self.delta_volumes_mm3
            ):
                raise BiofieldValidationError(
                    "Chaque volume conventionnel doit être positif."
                )

        for window in self.windows:
            if len(window) != 2:
                raise BiofieldValidationError(
                    "Chaque fenêtre doit contenir deux indices."
                )

            start, stop = window

            if start < 0 or stop <= start:
                raise BiofieldValidationError(
                    "Fenêtre temporelle invalide."
                )


# ---------------------------------------------------------------------------
# STRUCTURES DE RÉSULTATS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WindowEstimate:
    """Résultat informationnel d'une fenêtre."""

    start: int
    stop: int
    mutual_information_bits: tuple[float, ...]
    normalized_weights: tuple[float, ...]
    operational_volume_mm3: float
    total_mutual_information_bits: float


@dataclass(frozen=True)
class AlignmentTestResult:
    """Résultat du test de désalignement événementiel."""

    observed_statistic: float
    null_mean: float
    null_std: float
    p_value: float
    n_surrogates: int
    significant: bool
    null_statistics: tuple[float, ...]


@dataclass(frozen=True)
class TemporalStructureTestResult:
    """Résultat du test de randomisation de phase."""

    observed_statistic: float
    null_mean: float
    null_std: float
    p_value: float
    n_surrogates: int
    significant: bool
    null_statistics: tuple[float, ...]


@dataclass(frozen=True)
class ValidationReport:
    """Rapport global du protocole."""

    windows: tuple[WindowEstimate, ...]
    alignment_test: AlignmentTestResult | None
    temporal_test: TemporalStructureTestResult | None
    interpretation: str


# ---------------------------------------------------------------------------
# VALIDATION DES DONNÉES
# ---------------------------------------------------------------------------

def validate_data(
    data: np.ndarray,
    labels: Sequence,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Valide les données EEG/MEG.

    Format obligatoire :
        data.shape = (n_epochs, n_channels, n_samples)
        labels.shape = (n_epochs,)
    """

    x = np.asarray(data, dtype=float)
    y = np.asarray(labels)

    if x.ndim != 3:
        raise BiofieldValidationError(
            "data doit avoir trois dimensions : "
            "(epochs, channels, samples)."
        )

    if y.ndim != 1:
        raise BiofieldValidationError(
            "labels doit être un vecteur unidimensionnel."
        )

    n_epochs, n_channels, n_samples = x.shape

    if n_epochs < 4:
        raise InsufficientDataError(
            "Au moins quatre epochs sont requises."
        )

    if n_channels < 1 or n_samples < 2:
        raise InsufficientDataError(
            "Nombre de canaux ou d'échantillons insuffisant."
        )

    if len(y) != n_epochs:
        raise BiofieldValidationError(
            "Le nombre d'étiquettes doit correspondre "
            "au nombre d'epochs."
        )

    if not np.all(np.isfinite(x)):
        raise BiofieldValidationError(
            "Les données contiennent des valeurs non finies."
        )

    if np.any(np.asarray([v is None for v in y])):
        raise BiofieldValidationError(
            "Les étiquettes ne peuvent pas contenir None."
        )

    if len(np.unique(y)) < 2:
        raise InsufficientDataError(
            "Au moins deux catégories expérimentales sont requises."
        )

    return x, y


# ---------------------------------------------------------------------------
# DISCRÉTISATION ET INFORMATION MUTUELLE
# ---------------------------------------------------------------------------

def discretize_feature(
    values: np.ndarray,
    max_bins: int,
) -> np.ndarray:
    """
    Discrétisation par quantiles.

    Les classes vides sont tolérées.
    Les valeurs constantes donnent une seule classe.
    """

    x = np.asarray(values, dtype=float)

    if x.ndim != 1:
        raise BiofieldValidationError(
            "La caractéristique doit être un vecteur."
        )

    if not np.all(np.isfinite(x)):
        raise BiofieldValidationError(
            "La caractéristique contient des valeurs non finies."
        )

    if np.allclose(x, x[0]):
        return np.zeros(len(x), dtype=int)

    quantiles = np.linspace(0.0, 1.0, max_bins + 1)

    edges = np.unique(
        np.quantile(x, quantiles)
    )

    if len(edges) <= 2:
        return np.zeros(len(x), dtype=int)

    return np.digitize(
        x,
        edges[1:-1],
        right=False,
    )


def mutual_information_bits(
    x: Sequence,
    y: Sequence,
) -> float:
    """
    Calcule l'information mutuelle empirique en bits.

    I(X;Y) = sum p(x,y) log2[p(x,y)/(p(x)p(y))]

    Les entrées doivent être discrètes.
    """

    a = np.asarray(x)
    b = np.asarray(y)

    if a.ndim != 1 or b.ndim != 1:
        raise BiofieldValidationError(
            "Les entrées de l'information mutuelle "
            "doivent être unidimensionnelles."
        )

    if len(a) != len(b):
        raise BiofieldValidationError(
            "Les vecteurs doivent avoir la même longueur."
        )

    if len(a) == 0:
        raise InsufficientDataError(
            "Vecteurs vides."
        )

    _, a_inverse = np.unique(a, return_inverse=True)
    _, b_inverse = np.unique(b, return_inverse=True)

    n_a = int(a_inverse.max()) + 1
    n_b = int(b_inverse.max()) + 1

    joint = np.zeros((n_a, n_b), dtype=float)

    np.add.at(
        joint,
        (a_inverse, b_inverse),
        1.0,
    )

    joint /= len(a)

    marginal_a = joint.sum(axis=1)
    marginal_b = joint.sum(axis=0)

    mi = 0.0

    for i in range(n_a):
        for j in range(n_b):
            probability = joint[i, j]

            if probability > 0.0:
                denominator = (
                    marginal_a[i] * marginal_b[j]
                )

                mi += probability * np.log2(
                    probability / denominator
                )

    return float(max(0.0, mi))


# ---------------------------------------------------------------------------
# CARACTÉRISTIQUES DES SIGNAUX
# ---------------------------------------------------------------------------

def extract_window_features(
    data: np.ndarray,
    start: int,
    stop: int,
    epsilon: float,
) -> np.ndarray:
    """
    Calcule une caractéristique par epoch et par canal.

    X[e,k] = log(mean(data[e,k,start:stop]²) + epsilon)

    Cette caractéristique est une mesure de puissance logarithmique.
    Elle n'est pas présentée comme une mesure directe de conscience.
    """

    segment = data[:, :, start:stop]

    if segment.shape[-1] < 2:
        raise InsufficientDataError(
            "La fenêtre doit contenir au moins deux échantillons."
        )

    power = np.mean(
        np.square(segment),
        axis=2,
    )

    return np.log(power + epsilon)


# ---------------------------------------------------------------------------
# ESTIMATEUR DU VOLUME OPÉRATIONNEL
# ---------------------------------------------------------------------------

def estimate_window(
    data: np.ndarray,
    labels: np.ndarray,
    start: int,
    stop: int,
    config: ValidationConfig,
) -> WindowEstimate:
    """
    Estime les contributions informationnelles des canaux
    et le volume opérationnel correspondant.
    """

    n_channels = data.shape[1]

    features = extract_window_features(
        data,
        start,
        stop,
        config.epsilon,
    )

    if config.delta_volumes_mm3 is None:
        delta_volumes = np.ones(
            n_channels,
            dtype=float,
        )
    else:
        delta_volumes = np.asarray(
            config.delta_volumes_mm3,
            dtype=float,
        )

        if len(delta_volumes) != n_channels:
            raise BiofieldValidationError(
                "Le nombre de volumes conventionnels "
                "doit correspondre au nombre de canaux."
            )

    contributions = []

    for channel in range(n_channels):
        discrete_feature = discretize_feature(
            features[:, channel],
            config.information_bins,
        )

        mi = mutual_information_bits(
            discrete_feature,
            labels,
        )

        contributions.append(mi)

    phi = np.asarray(contributions, dtype=float)
    total = float(np.sum(phi))

    if total <= config.epsilon:
        weights = np.zeros(n_channels, dtype=float)
        volume = 0.0
    else:
        weights = phi / total

        denominator = np.sum(
            np.square(weights) / delta_volumes
        )

        volume = (
            0.0
            if denominator <= 0.0
            else float(1.0 / denominator)
        )

    return WindowEstimate(
        start=int(start),
        stop=int(stop),
        mutual_information_bits=tuple(
            float(v) for v in phi
        ),
        normalized_weights=tuple(
            float(v) for v in weights
        ),
        operational_volume_mm3=float(volume),
        total_mutual_information_bits=total,
    )


def resolve_windows(
    n_samples: int,
    config: ValidationConfig,
) -> tuple[tuple[int, int], ...]:
    """Valide et retourne les fenêtres d'analyse."""

    if not config.windows:
        return ((0, n_samples),)

    for start, stop in config.windows:
        if stop > n_samples:
            raise BiofieldValidationError(
                "Une fenêtre dépasse la longueur des epochs."
            )

        if stop - start < 2:
            raise BiofieldValidationError(
                "Chaque fenêtre doit contenir au moins "
                "deux échantillons."
            )

    return config.windows


def estimate_volume_series(
    data: np.ndarray,
    labels: Sequence,
    config: ValidationConfig | None = None,
) -> tuple[WindowEstimate, ...]:
    """
    Calcule le volume opérationnel pour toutes les fenêtres.
    """

    if config is None:
        config = ValidationConfig()

    config.validate()

    x, y = validate_data(data, labels)

    windows = resolve_windows(
        x.shape[2],
        config,
    )

    return tuple(
        estimate_window(
            x,
            y,
            start,
            stop,
            config,
        )
        for start, stop in windows
    )


# ---------------------------------------------------------------------------
# STATISTIQUE PRINCIPALE
# ---------------------------------------------------------------------------

def _aggregate_information(
    estimates: Sequence[WindowEstimate],
) -> float:
    """
    Statistique agrégée utilisée pour les tests.

    Somme des informations mutuelles de tous les canaux
    et de toutes les fenêtres.

    Cette statistique teste l'association informationnelle.
    Elle ne constitue pas une mesure universelle de volume.
    """

    return float(
        sum(
            item.total_mutual_information_bits
            for item in estimates
        )
    )


# ---------------------------------------------------------------------------
# A. TEST D'ALIGNEMENT ÉVÉNEMENTIEL
# ---------------------------------------------------------------------------

def circular_shift_alignment_test(
    data: np.ndarray,
    labels: Sequence,
    config: ValidationConfig | None = None,
) -> AlignmentTestResult:
    """
    Teste l'association entre les données et les étiquettes.

    Le signal reste inchangé.
    Les étiquettes sont décalées circulairement entre epochs.

    Hypothèse :
        l'ordre des epochs possède une signification expérimentale.

    Limite :
        le décalage circulaire ne corrige pas automatiquement
        les tendances lentes, les effets de session ou les
        dépendances entre epochs.
    """

    if config is None:
        config = ValidationConfig()

    config.validate()

    x, y = validate_data(data, labels)

    n_epochs = len(y)

    if n_epochs < 4:
        raise InsufficientDataError(
            "Nombre d'epochs insuffisant."
        )

    windows = resolve_windows(
        x.shape[2],
        config,
    )

    observed_estimates = tuple(
        estimate_window(
            x,
            y,
            start,
            stop,
            config,
        )
        for start, stop in windows
    )

    observed = _aggregate_information(
        observed_estimates
    )

    rng = np.random.default_rng(
        config.random_seed
    )

    null_statistics = []

    for _ in range(config.n_surrogates):
        shift = int(
            rng.integers(1, n_epochs)
        )

        shifted_labels = np.roll(
            y,
            shift,
        )

        surrogate_estimates = tuple(
            estimate_window(
                x,
                shifted_labels,
                start,
                stop,
                config,
            )
            for start, stop in windows
        )

        null_statistics.append(
            _aggregate_information(
                surrogate_estimates
            )
        )

    null = np.asarray(
        null_statistics,
        dtype=float,
    )

    p_value = float(
        (
            1 + np.count_nonzero(null >= observed)
        )
        /
        (len(null) + 1)
    )

    return AlignmentTestResult(
        observed_statistic=observed,
        null_mean=float(np.mean(null)),
        null_std=float(np.std(null, ddof=1)),
        p_value=p_value,
        n_surrogates=len(null),
        significant=bool(p_value < config.alpha),
        null_statistics=tuple(
            float(v) for v in null
        ),
    )


# ---------------------------------------------------------------------------
# B. SUBSTITUTS TEMPORELS PAR RANDOMISATION DE PHASE
# ---------------------------------------------------------------------------

def phase_randomize_signal(
    signal: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Randomise les phases du spectre d'un signal réel.

    La magnitude de la transformée de Fourier est conservée.

    Les composantes DC et Nyquist, lorsqu'elles existent,
    conservent leur phase réelle.

    Cette opération préserve le spectre de puissance du signal,
    mais pas nécessairement sa distribution d'amplitude.
    """

    x = np.asarray(signal, dtype=float)

    if x.ndim != 1:
        raise BiofieldValidationError(
            "Le signal doit être unidimensionnel."
        )

    if len(x) < 4:
        raise InsufficientDataError(
            "Au moins quatre échantillons sont requis."
        )

    spectrum = np.fft.rfft(x)
    magnitude = np.abs(spectrum)

    randomized_phase = rng.uniform(
        0.0,
        2.0 * np.pi,
        size=len(spectrum),
    )

    randomized_phase[0] = np.angle(
        spectrum[0]
    )

    if len(x) % 2 == 0:
        randomized_phase[-1] = np.angle(
            spectrum[-1]
        )

    randomized_spectrum = (
        magnitude
        * np.exp(1j * randomized_phase)
    )

    randomized = np.fft.irfft(
        randomized_spectrum,
        n=len(x),
    )

    return np.asarray(
        randomized,
        dtype=float,
    )


def phase_randomize_dataset(
    data: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Randomise indépendamment les phases de chaque epoch et canal.
    """

    x = np.asarray(data, dtype=float)

    if x.ndim != 3:
        raise BiofieldValidationError(
            "Le jeu de données doit avoir trois dimensions."
        )

    surrogate = np.empty_like(x)

    for epoch in range(x.shape[0]):
        for channel in range(x.shape[1]):
            surrogate[epoch, channel] = (
                phase_randomize_signal(
                    x[epoch, channel],
                    rng,
                )
            )

    return surrogate


def temporal_structure_test(
    data: np.ndarray,
    labels: Sequence,
    config: ValidationConfig | None = None,
) -> TemporalStructureTestResult:
    """
    Compare l'information observée à des substituts
    obtenus par randomisation de phase.

    Les étiquettes sont conservées.
    Les signaux sont transformés indépendamment.

    L'hypothèse testée est que la statistique observée
    dépasse la distribution obtenue après randomisation
    de phase.

    Une absence de différence ne démontre pas l'absence
    de toute structure temporelle.
    """

    if config is None:
        config = ValidationConfig()

    config.validate()

    x, y = validate_data(data, labels)

    windows = resolve_windows(
        x.shape[2],
        config,
    )

    observed_estimates = tuple(
        estimate_window(
            x,
            y,
            start,
            stop,
            config,
        )
        for start, stop in windows
    )

    observed = _aggregate_information(
        observed_estimates
    )

    rng = np.random.default_rng(
        config.random_seed + 1
    )

    null_statistics = []

    for _ in range(config.n_surrogates):
        surrogate_data = phase_randomize_dataset(
            x,
            rng,
        )

        surrogate_estimates = tuple(
            estimate_window(
                surrogate_data,
                y,
                start,
                stop,
                config,
            )
            for start, stop in windows
        )

        null_statistics.append(
            _aggregate_information(
                surrogate_estimates
            )
        )

    null = np.asarray(
        null_statistics,
        dtype=float,
    )

    p_value = float(
        (
            1 + np.count_nonzero(null >= observed)
        )
        /
        (len(null) + 1)
    )

    return TemporalStructureTestResult(
        observed_statistic=observed,
        null_mean=float(np.mean(null)),
        null_std=float(np.std(null, ddof=1)),
        p_value=p_value,
        n_surrogates=len(null),
        significant=bool(p_value < config.alpha),
        null_statistics=tuple(
            float(v) for v in null
        ),
    )


# ---------------------------------------------------------------------------
# RAPPORT GLOBAL
# ---------------------------------------------------------------------------

def run_validation(
    data: np.ndarray,
    labels: Sequence,
    config: ValidationConfig | None = None,
    run_alignment: bool = True,
    run_temporal: bool = True,
) -> ValidationReport:
    """
    Exécute les estimations et les tests demandés.

    Les deux tests peuvent être désactivés indépendamment.
    """

    if config is None:
        config = ValidationConfig()

    config.validate()

    estimates = estimate_volume_series(
        data,
        labels,
        config,
    )

    alignment = None
    temporal = None

    if run_alignment:
        alignment = circular_shift_alignment_test(
            data,
            labels,
            config,
        )

    if run_temporal:
        temporal = temporal_structure_test(
            data,
            labels,
            config,
        )

    interpretation = (
        "Résultats exploratoires. "
        "Une significativité statistique éventuelle "
        "indique une différence relativement aux substituts "
        "définis ici. Elle ne démontre ni une mesure physique "
        "du percepton, ni une mesure de conscience, ni une "
        "validité biologique générale."
    )

    return ValidationReport(
        windows=estimates,
        alignment_test=alignment,
        temporal_test=temporal,
        interpretation=interpretation,
    )


# ---------------------------------------------------------------------------
# DONNÉES SYNTHÉTIQUES DE DÉMONSTRATION
# ---------------------------------------------------------------------------

def generate_synthetic_dataset(
    n_epochs: int = 80,
    n_channels: int = 8,
    n_samples: int = 256,
    random_seed: int = 20261220,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Génère un jeu synthétique avec une association contrôlée.

    Une partie des canaux reçoit une modulation de puissance
    dépendante de l'étiquette.

    Ce jeu sert uniquement à vérifier le fonctionnement
    du protocole.
    """

    if n_epochs < 4:
        raise BiofieldValidationError(
            "n_epochs doit être supérieur ou égal à 4."
        )

    if n_channels < 1 or n_samples < 4:
        raise BiofieldValidationError(
            "Dimensions synthétiques invalides."
        )

    rng = np.random.default_rng(
        random_seed
    )

    labels = np.tile(
        np.array([0, 1]),
        n_epochs // 2 + 1,
    )[:n_epochs]

    rng.shuffle(labels)

    data = rng.normal(
        0.0,
        1.0,
        size=(
            n_epochs,
            n_channels,
            n_samples,
        ),
    )

    modulation_channels = max(
        1,
        n_channels // 2,
    )

    for epoch in range(n_epochs):
        if labels[epoch] == 1:
            data[
                epoch,
                :modulation_channels,
                :
            ] *= 2.0

    return data, labels


# ---------------------------------------------------------------------------
# TESTS UNITAIRES
# ---------------------------------------------------------------------------

class TestBiofieldEEGMEGValidation(unittest.TestCase):

    def setUp(self):
        self.data, self.labels = (
            generate_synthetic_dataset(
                n_epochs=80,
                n_channels=8,
                n_samples=128,
                random_seed=1234,
            )
        )

        self.config = ValidationConfig(
            windows=((0, 64), (64, 128)),
            information_bins=4,
            n_surrogates=39,
            alpha=0.05,
            random_seed=1234,
        )

    def test_data_validation(self):
        x, y = validate_data(
            self.data,
            self.labels,
        )

        self.assertEqual(x.shape[0], len(y))
        self.assertEqual(x.ndim, 3)

    def test_invalid_data_dimensions(self):
        with self.assertRaises(
            BiofieldValidationError
        ):
            validate_data(
                np.zeros((10, 20)),
                np.zeros(10),
            )

    def test_label_length_validation(self):
        with self.assertRaises(
            BiofieldValidationError
        ):
            validate_data(
                self.data,
                self.labels[:-1],
            )

    def test_constant_feature_discretization(self):
        result = discretize_feature(
            np.ones(20),
            4,
        )

        self.assertTrue(
            np.all(result == 0)
        )

    def test_mutual_information_independent(self):
        x = np.array([0, 0, 1, 1] * 20)
        y = np.array([0, 1, 0, 1] * 20)

        mi = mutual_information_bits(
            x,
            y,
        )

        self.assertAlmostEqual(
            mi,
            0.0,
            places=10,
        )

    def test_mutual_information_perfect(self):
        x = np.array([0, 0, 1, 1] * 20)
        y = x.copy()

        mi = mutual_information_bits(
            x,
            y,
        )

        self.assertAlmostEqual(
            mi,
            1.0,
            places=10,
        )

    def test_window_estimation(self):
        estimates = estimate_volume_series(
            self.data,
            self.labels,
            self.config,
        )

        self.assertEqual(
            len(estimates),
            2,
        )

        for estimate in estimates:
            self.assertGreaterEqual(
                estimate.operational_volume_mm3,
                0.0,
            )

    def test_normalized_weights(self):
        estimates = estimate_volume_series(
            self.data,
            self.labels,
            self.config,
        )

        for estimate in estimates:
            weights = np.asarray(
                estimate.normalized_weights
            )

            if np.sum(weights) > 0.0:
                self.assertAlmostEqual(
                    float(np.sum(weights)),
                    1.0,
                    places=10,
                )

    def test_volume_equal_cell_limit(self):
        phi = np.array([1.0, 1.0, 1.0, 1.0])
        weights = phi / np.sum(phi)
        volumes = np.ones(4)

        result = 1.0 / np.sum(
            weights ** 2 / volumes
        )

        self.assertAlmostEqual(
            result,
            4.0,
            places=10,
        )

    def test_volume_respects_cell_volumes(self):
        phi = np.array([1.0, 1.0])
        weights = phi / np.sum(phi)
        volumes = np.array([1.0, 2.0])

        result = 1.0 / np.sum(
            weights ** 2 / volumes
        )

        self.assertAlmostEqual(
            result,
            4.0 / 3.0,
            places=10,
        )

    def test_phase_randomization_preserves_spectrum(self):
        rng = np.random.default_rng(42)

        signal = rng.normal(
            size=256,
        )

        surrogate = phase_randomize_signal(
            signal,
            rng,
        )

        original_power = np.abs(
            np.fft.rfft(signal)
        ) ** 2

        surrogate_power = np.abs(
            np.fft.rfft(surrogate)
        ) ** 2

        np.testing.assert_allclose(
            original_power,
            surrogate_power,
            rtol=1e-10,
            atol=1e-10,
        )

    def test_phase_randomization_preserves_mean(self):
        rng = np.random.default_rng(43)

        signal = rng.normal(
            loc=2.0,
            size=128,
        )

        surrogate = phase_randomize_signal(
            signal,
            rng,
        )

        self.assertAlmostEqual(
            float(np.mean(signal)),
            float(np.mean(surrogate)),
            places=10,
        )

    def test_circular_shift_alignment(self):
        result = circular_shift_alignment_test(
            self.data,
            self.labels,
            self.config,
        )

        self.assertGreaterEqual(
            result.p_value,
            0.0,
        )

        self.assertLessEqual(
            result.p_value,
            1.0,
        )

        self.assertEqual(
            result.n_surrogates,
            self.config.n_surrogates,
        )

    def test_temporal_structure_test(self):
        result = temporal_structure_test(
            self.data,
            self.labels,
            self.config,
        )

        self.assertGreaterEqual(
            result.p_value,
            0.0,
        )

        self.assertLessEqual(
            result.p_value,
            1.0,
        )

    def test_global_report(self):
        report = run_validation(
            self.data,
            self.labels,
            self.config,
        )

        self.assertEqual(
            len(report.windows),
            2,
        )

        self.assertIsNotNone(
            report.alignment_test
        )

        self.assertIsNotNone(
            report.temporal_test
        )

    def test_config_rejects_invalid_alpha(self):
        config = ValidationConfig(
            alpha=1.5,
        )

        with self.assertRaises(
            BiofieldValidationError
        ):
            config.validate()

    def test_config_rejects_invalid_volume(self):
        config = ValidationConfig(
            delta_volumes_mm3=(1.0, -1.0),
        )

        with self.assertRaises(
            BiofieldValidationError
        ):
            config.validate()

    def test_invalid_window(self):
        config = ValidationConfig(
            windows=((0, 1000),),
        )

        with self.assertRaises(
            BiofieldValidationError
        ):
            estimate_volume_series(
                self.data,
                self.labels,
                config,
            )


# ---------------------------------------------------------------------------
# EXÉCUTION AUTONOME
# ---------------------------------------------------------------------------

def demonstration() -> None:
    """Exécute une démonstration synthétique."""

    print("=" * 72)
    print("BIOFIELD MODEL — PROTOCOLE EEG / MEG")
    print("=" * 72)

    data, labels = generate_synthetic_dataset()

    config = ValidationConfig(
        windows=(
            (0, 128),
            (128, 256),
        ),
        information_bins=5,
        n_surrogates=199,
        alpha=0.05,
        random_seed=20261220,
    )

    report = run_validation(
        data,
        labels,
        config,
    )

    print("\nESTIMATIONS DU VOLUME OPÉRATIONNEL")

    for index, estimate in enumerate(
        report.windows,
        start=1,
    ):
        print(f"\nFenêtre {index}")
        print(
            f"  Indices : {estimate.start} - {estimate.stop}"
        )
        print(
            "  Information totale : "
            f"{estimate.total_mutual_information_bits:.8f} bits"
        )
        print(
            "  Volume opérationnel : "
            f"{estimate.operational_volume_mm3:.8f} mm³"
        )
        print(
            "  Poids normalisés : "
            f"{estimate.normalized_weights}"
        )

    if report.alignment_test is not None:
        result = report.alignment_test

        print("\nTEST D'ALIGNEMENT ÉVÉNEMENTIEL")
        print(
            f"  Observé : {result.observed_statistic:.8f}"
        )
        print(
            f"  Moyenne nulle : {result.null_mean:.8f}"
        )
        print(
            f"  p empirique : {result.p_value:.6f}"
        )
        print(
            f"  Significatif : {result.significant}"
        )

    if report.temporal_test is not None:
        result = report.temporal_test

        print("\nTEST DE STRUCTURE TEMPORELLE")
        print(
            f"  Observé : {result.observed_statistic:.8f}"
        )
        print(
            f"  Moyenne nulle : {result.null_mean:.8f}"
        )
        print(
            f"  p empirique : {result.p_value:.6f}"
        )
        print(
            f"  Significatif : {result.significant}"
        )

    print("\nINTERPRÉTATION")
    print(report.interpretation)

    print("\n" + "=" * 72)
    print("FIN DE LA DÉMONSTRATION SYNTHÉTIQUE")
    print("=" * 72)


if __name__ == "__main__":
    unittest.main(
        argv=["biofield_eeg_meg_validation.py"],
        exit=False,
        verbosity=2,
    )

    print("\n")
    demonstration()
