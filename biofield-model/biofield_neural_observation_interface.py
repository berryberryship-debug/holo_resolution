
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — NEURAL OBSERVATION INTERFACE
==============================================

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

MODULE N° 1
-----------
Interface expérimentale et métrologie.

Dépendance :
    biofield_integrated_relational_engine.py

ARCHITECTURE
------------
1. Ingestion et provenance des données brutes.
2. Observations neuronales harmonisées.
3. Séries temporelles et contrôle des unités.
4. Prétraitement non destructif.
5. Synchronisation temporelle explicite.
6. Estimation d'états latents par filtre de Kalman.
7. Contrôle de séparation entraînement/test.
8. Information mutuelle avec binning documenté.
9. Adaptation vers HistoryEvent et MemoryTrace.
10. Audit et tests intégrés.

LIMITES
-------
Les observations biophysiques ne mesurent pas directement la présence
phénoménologique ni la conscience.

Les états latents sont des estimations conditionnelles au modèle.

Le filtre de Kalman suppose une dynamique linéaire et des bruits
gaussiens avec matrices de covariance fournies.

L'information mutuelle mesure une dépendance statistique, pas une causalité.

Les données synthétiques des tests ne sont pas des données expérimentales.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
import unittest

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Mapping, Optional, Sequence, Tuple

from biofield_integrated_relational_engine import (
    HistoryEvent,
    MemoryTrace,
    mutual_information,
)


# ============================================================
# 1. EXCEPTIONS ET OUTILS NUMÉRIQUES
# ============================================================

class InterfaceError(ValueError):
    pass


class SynchronizationError(InterfaceError):
    pass


class EstimationError(InterfaceError):
    pass


def finite(value, name="value"):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise InterfaceError(f"{name} doit être numérique.") from exc

    if not math.isfinite(value):
        raise InterfaceError(f"{name} doit être fini.")

    return value


def positive(value, name="value"):
    value = finite(value, name)

    if value <= 0:
        raise InterfaceError(f"{name} doit être strictement positif.")

    return value


def nonnegative(value, name="value"):
    value = finite(value, name)

    if value < 0:
        raise InterfaceError(f"{name} doit être positif ou nul.")

    return value


def checked_vector(values, name="vector", expected=None):
    result = tuple(finite(v, name) for v in values)

    if not result:
        raise InterfaceError(f"{name} ne peut pas être vide.")

    if expected is not None and len(result) != expected:
        raise InterfaceError(f"Dimension incorrecte pour {name}.")

    return result


def checked_matrix(values, name="matrix", rows=None, cols=None):
    result = tuple(
        tuple(finite(v, name) for v in row)
        for row in values
    )

    if not result:
        raise InterfaceError(f"{name} ne peut pas être vide.")

    width = len(result[0])

    if width == 0 or any(len(row) != width for row in result):
        raise InterfaceError(f"{name} doit être rectangulaire.")

    if rows is not None and len(result) != rows:
        raise InterfaceError(f"Nombre de lignes incorrect pour {name}.")

    if cols is not None and width != cols:
        raise InterfaceError(f"Nombre de colonnes incorrect pour {name}.")

    return result


def transpose(a):
    return tuple(
        tuple(a[i][j] for i in range(len(a)))
        for j in range(len(a[0]))
    )


def matmul(a, b):
    if len(a[0]) != len(b):
        raise InterfaceError("Dimensions incompatibles.")

    return tuple(
        tuple(
            sum(a[i][k] * b[k][j] for k in range(len(b)))
            for j in range(len(b[0]))
        )
        for i in range(len(a))
    )


def matvec(a, x):
    if len(a[0]) != len(x):
        raise InterfaceError("Dimensions incompatibles.")

    return tuple(
        sum(a[i][j] * x[j] for j in range(len(x)))
        for i in range(len(a))
    )


def vadd(a, b):
    if len(a) != len(b):
        raise InterfaceError("Dimensions vectorielles incompatibles.")

    return tuple(x + y for x, y in zip(a, b))


def vsub(a, b):
    if len(a) != len(b):
        raise InterfaceError("Dimensions vectorielles incompatibles.")

    return tuple(x - y for x, y in zip(a, b))


def madd(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise InterfaceError("Dimensions matricielles incompatibles.")

    return tuple(
        tuple(x + y for x, y in zip(ra, rb))
        for ra, rb in zip(a, b)
    )


def msub(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise InterfaceError("Dimensions matricielles incompatibles.")

    return tuple(
        tuple(x - y for x, y in zip(ra, rb))
        for ra, rb in zip(a, b)
    )


def eye(n):
    return tuple(
        tuple(1.0 if i == j else 0.0 for j in range(n))
        for i in range(n)
    )


def inverse(a):
    n = len(a)

    if n == 0 or any(len(row) != n for row in a):
        raise InterfaceError("La matrice doit être carrée.")

    work = [
        list(a[i]) + [
            1.0 if i == j else 0.0 for j in range(n)
        ]
        for i in range(n)
    ]

    for col in range(n):
        pivot = max(
            range(col, n),
            key=lambda row: abs(work[row][col]),
        )

        if abs(work[pivot][col]) < 1e-14:
            raise InterfaceError("Matrice singulière.")

        work[col], work[pivot] = work[pivot], work[col]

        divisor = work[col][col]
        work[col] = [x / divisor for x in work[col]]

        for row in range(n):
            if row == col:
                continue

            factor = work[row][col]
            work[row] = [
                work[row][j] - factor * work[col][j]
                for j in range(2 * n)
            ]

    return tuple(
        tuple(work[i][j] for j in range(n, 2 * n))
        for i in range(n)
    )


def validate_spd(a, name="covariance", tolerance=1e-12):
    n = len(a)

    if n == 0 or any(len(row) != n for row in a):
        raise InterfaceError(f"{name} doit être carrée.")

    for i in range(n):
        for j in range(n):
            if abs(a[i][j] - a[j][i]) > 1e-10:
                raise InterfaceError(f"{name} doit être symétrique.")

    lower = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1):
            value = a[i][j]

            for k in range(j):
                value -= lower[i][k] * lower[j][k]

            if i == j:
                if value <= tolerance:
                    raise InterfaceError(
                        f"{name} doit être définie positive."
                    )

                lower[i][j] = math.sqrt(value)
            else:
                lower[i][j] = value / lower[j][j]

    return True


# ============================================================
# 2. REGISTRE DES UNITÉS
# ============================================================

UNIT_VARIABLES = {
    "vm_soma": {"mV"},
    "vm_dendrite": {"mV"},
    "synaptic_current": {"pA"},
    "conductance": {"nS"},
    "spike": {"bool"},
    "firing_rate": {"Hz"},
    "fluorescence": {"dF/F"},
    "lfp": {"uV"},
    "eeg": {"uV"},
    "meg": {"T"},
}

MODALITIES = {
    "intracellular",
    "extracellular",
    "electrophysiology",
    "imaging",
    "eeg",
    "meg",
    "simulation",
    "other",
}


def validate_unit(variable, unit):
    if variable not in UNIT_VARIABLES:
        raise InterfaceError(f"Variable inconnue : {variable}")

    if unit not in UNIT_VARIABLES[variable]:
        raise InterfaceError(
            f"Unité {unit!r} incompatible avec {variable!r}."
        )


# ============================================================
# 3. DONNÉES BRUTES ET PROVENANCE
# ============================================================

@dataclass(frozen=True)
class RawRecord:
    record_id: str
    provenance: str
    acquisition_utc: str
    sampling_rate_hz: float
    channels: Tuple[str, ...]
    device: str
    software: str
    sha256: str
    payload: Optional[bytes] = field(default=None, repr=False)

    def __post_init__(self):
        if not self.record_id or not self.provenance:
            raise InterfaceError("Identifiant et provenance obligatoires.")

        positive(self.sampling_rate_hz, "sampling_rate_hz")

        if not self.channels:
            raise InterfaceError("Au moins un canal est requis.")

        if len(set(self.channels)) != len(self.channels):
            raise InterfaceError("Canaux dupliqués.")

        if len(self.sha256) != 64:
            raise InterfaceError("SHA256 invalide.")

        try:
            int(self.sha256, 16)
        except ValueError as exc:
            raise InterfaceError("SHA256 invalide.") from exc

        try:
            parsed = datetime.fromisoformat(
                self.acquisition_utc.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise InterfaceError("Date d'acquisition invalide.") from exc

        if parsed.tzinfo is None:
            raise InterfaceError("Fuseau UTC obligatoire.")

        if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
            raise InterfaceError("La date doit être en UTC.")

    def verify_bytes(self):
        if self.payload is None:
            raise InterfaceError("Payload absent : checksum non vérifiable.")

        return (
            hashlib.sha256(self.payload).hexdigest().lower()
            == self.sha256.lower()
        )


# ============================================================
# 4. OBSERVATIONS NEURONALES
# ============================================================

@dataclass(frozen=True)
class NeuralObservation:
    observation_id: str
    time: float
    value: float
    variable: str
    unit: str
    modality: str
    subject_id: str
    session_id: str
    channel_id: str
    cell_id: Optional[str] = None
    compartment: Optional[str] = None
    coordinates_m: Optional[Tuple[float, float, float]] = None
    uncertainty: Optional[float] = None
    quality: float = 1.0
    raw_record_id: Optional[str] = None

    def __post_init__(self):
        if not self.observation_id:
            raise InterfaceError("observation_id obligatoire.")

        finite(self.time, "time")
        finite(self.value, "value")
        validate_unit(self.variable, self.unit)

        if self.modality not in MODALITIES:
            raise InterfaceError("Modalité inconnue.")

        if not self.subject_id or not self.session_id or not self.channel_id:
            raise InterfaceError("Métadonnées d'identification incomplètes.")

        if self.uncertainty is not None:
            nonnegative(self.uncertainty, "uncertainty")

        quality = finite(self.quality, "quality")

        if not 0.0 <= quality <= 1.0:
            raise InterfaceError("quality doit appartenir à [0,1].")

        if self.coordinates_m is not None:
            if len(self.coordinates_m) != 3:
                raise InterfaceError("Coordonnées spatiales 3D requises.")

            for coordinate in self.coordinates_m:
                finite(coordinate, "coordinate")

        if self.variable == "spike" and self.value not in (0.0, 1.0):
            raise InterfaceError("Un spike doit être représenté par 0 ou 1.")

    @property
    def is_spike(self):
        return self.variable == "spike"


# ============================================================
# 5. SÉRIES ET PRÉTRAITEMENT
# ============================================================

@dataclass(frozen=True)
class ObservationSeries:
    series_id: str
    observations: Tuple[NeuralObservation, ...]
    reference_clock: str
    nominal_rate_hz: float
    temporal_uncertainty_s: float
    preprocessing: Tuple[str, ...] = ()

    def __post_init__(self):
        if not self.series_id or not self.observations:
            raise InterfaceError("Série vide ou sans identifiant.")

        positive(self.nominal_rate_hz, "nominal_rate_hz")
        nonnegative(self.temporal_uncertainty_s, "temporal_uncertainty_s")

        first = self.observations[0]
        seen = set()
        previous = None

        for obs in self.observations:
            if obs.observation_id in seen:
                raise InterfaceError("Observation dupliquée dans la série.")

            seen.add(obs.observation_id)

            if (
                obs.subject_id != first.subject_id
                or obs.session_id != first.session_id
                or obs.channel_id != first.channel_id
                or obs.variable != first.variable
                or obs.unit != first.unit
            ):
                raise InterfaceError("Série hétérogène.")

            if previous is not None and obs.time <= previous:
                raise InterfaceError(
                    "Temps non monotones. Aucun tri automatique."
                )

            previous = obs.time

    @property
    def variable(self):
        return self.observations[0].variable

    @property
    def unit(self):
        return self.observations[0].unit

    @property
    def duration(self):
        return self.observations[-1].time - self.observations[0].time

    def gaps(self):
        expected = 1.0 / self.nominal_rate_hz
        result = []

        for index in range(1, len(self.observations)):
            dt = (
                self.observations[index].time
                - self.observations[index - 1].time
            )

            if dt > 1.5 * expected:
                result.append((index, dt))

        return tuple(result)


@dataclass(frozen=True)
class PreprocessedSeries:
    source_series_id: str
    observations: Tuple[NeuralObservation, ...]
    values: Tuple[float, ...]
    operation: str
    parameters: Tuple[Tuple[str, float], ...]


def zscore_preprocess(series):
    if series.variable == "spike":
        raise InterfaceError("Z-score interdit pour les spikes booléens.")

    values = tuple(obs.value for obs in series.observations)

    if len(values) < 2:
        raise InterfaceError("Deux observations sont nécessaires.")

    mean = statistics.fmean(values)
    std = statistics.stdev(values)

    if std <= 1e-15:
        raise InterfaceError("Variance nulle.")

    normalized = tuple((v - mean) / std for v in values)

    return PreprocessedSeries(
        source_series_id=series.series_id,
        observations=series.observations,
        values=normalized,
        operation="zscore",
        parameters=(("mean", mean), ("sample_std", std)),
    )


# ============================================================
# 6. SYNCHRONISATION
# ============================================================

@dataclass(frozen=True)
class SynchronizedFrame:
    time: float
    values: Tuple[Tuple[str, float], ...]
    observation_ids: Tuple[str, ...]

    def __post_init__(self):
        finite(self.time, "frame.time")

        names = tuple(name for name, _ in self.values)

        if not names or len(set(names)) != len(names):
            raise SynchronizationError("Variables invalides ou dupliquées.")

        if len(self.observation_ids) != len(self.values):
            raise SynchronizationError("IDs et valeurs incompatibles.")

        for _, value in self.values:
            finite(value, "frame.value")

    def as_mapping(self):
        return dict(self.values)


@dataclass(frozen=True)
class SynchronizationResult:
    frames: Tuple[SynchronizedFrame, ...]
    variable_order: Tuple[str, ...]
    tolerance_s: float
    anchor_series_id: str
    unmatched_by_series: Tuple[Tuple[str, int], ...]


def synchronize_series(
    series,
    variable_order,
    anchor_series_id,
    tolerance_s=0.0,
):
    series = tuple(series)
    order = tuple(variable_order)
    tolerance_s = nonnegative(tolerance_s, "tolerance_s")

    if len(series) < 2:
        raise SynchronizationError("Deux séries au minimum.")

    if len({s.series_id for s in series}) != len(series):
        raise SynchronizationError("series_id dupliqué.")

    if len({s.variable for s in series}) != len(series):
        raise SynchronizationError("Variables de séries dupliquées.")

    if set(order) != {s.variable for s in series}:
        raise SynchronizationError("Ordre des variables incompatible.")

    lookup = {s.series_id: s for s in series}

    if anchor_series_id not in lookup:
        raise SynchronizationError("Série d'ancrage absente.")

    anchor = lookup[anchor_series_id]
    used = {
        s.series_id: set()
        for s in series
        if s.series_id != anchor_series_id
    }

    unmatched = {s.series_id: 0 for s in series}
    frames = []

    for anchor_obs in anchor.observations:
        selected = {anchor.variable: anchor_obs}
        selected_indices = {}
        valid = True

        for item in series:
            if item.series_id == anchor_series_id:
                continue

            candidates = []

            for index, obs in enumerate(item.observations):
                if index in used[item.series_id]:
                    continue

                delta = abs(obs.time - anchor_obs.time)

                if delta <= tolerance_s:
                    candidates.append((delta, index, obs))

            if not candidates:
                unmatched[item.series_id] += 1
                valid = False
                break

            candidates.sort(key=lambda entry: (entry[0], entry[1]))

            if (
                len(candidates) > 1
                and abs(candidates[0][0] - candidates[1][0]) <= 1e-12
            ):
                raise SynchronizationError(
                    f"Correspondance ambiguë dans {item.series_id}."
                )

            _, index, chosen = candidates[0]
            selected[item.variable] = chosen
            selected_indices[item.series_id] = index

        if not valid:
            continue

        for series_id, index in selected_indices.items():
            used[series_id].add(index)

        frames.append(
            SynchronizedFrame(
                time=statistics.fmean(
                    selected[name].time for name in order
                ),
                values=tuple(
                    (name, selected[name].value) for name in order
                ),
                observation_ids=tuple(
                    selected[name].observation_id for name in order
                ),
            )
        )

    if not frames:
        raise SynchronizationError("Aucune frame synchronisée.")

    for a, b in zip(frames, frames[1:]):
        if b.time <= a.time:
            raise SynchronizationError("Temps des frames non monotones.")

    for item in series:
        if item.series_id == anchor_series_id:
            unmatched[item.series_id] = (
                len(item.observations) - len(frames)
            )
        else:
            unmatched[item.series_id] = (
                len(item.observations) - len(used[item.series_id])
            )

    return SynchronizationResult(
        frames=tuple(frames),
        variable_order=order,
        tolerance_s=tolerance_s,
        anchor_series_id=anchor_series_id,
        unmatched_by_series=tuple(sorted(unmatched.items())),
    )


# ============================================================
# 7. EXPORT VERS HISTORYEVENT
# ============================================================

@dataclass(frozen=True)
class EngineEventExport:
    events: Tuple[HistoryEvent, ...]
    variable_order: Tuple[str, ...]
    scales: Tuple[Tuple[str, float], ...]


def frames_to_history_events(sync, scales, label_prefix="neural-frame"):
    order = sync.variable_order

    if set(scales) != set(order):
        raise InterfaceError("Une échelle explicite par variable est requise.")

    normalized_scales = {
        name: positive(scales[name], f"scale[{name}]")
        for name in order
    }

    events = []

    for index, frame in enumerate(sync.frames):
        values = frame.as_mapping()

        normalized = tuple(
            values[name] / normalized_scales[name]
            for name in order
        )

        events.append(
            HistoryEvent(
                time=frame.time,
                input_vector=normalized,
                label=f"{label_prefix}-{index:06d}",
            )
        )

    return EngineEventExport(
        events=tuple(events),
        variable_order=order,
        scales=tuple((name, normalized_scales[name]) for name in order),
    )


# ============================================================
# 8. MODÈLE D'ÉTAT LINÉAIRE GAUSSIEN
# ============================================================

@dataclass(frozen=True)
class LinearGaussianStateModel:
    F: Tuple[Tuple[float, ...], ...]
    H: Tuple[Tuple[float, ...], ...]
    Q: Tuple[Tuple[float, ...], ...]
    R: Tuple[Tuple[float, ...], ...]
    initial_mean: Tuple[float, ...]
    initial_covariance: Tuple[Tuple[float, ...], ...]
    B: Optional[Tuple[Tuple[float, ...], ...]] = None
    model_version: str = "1.0"

    def __post_init__(self):
        f = checked_matrix(self.F, "F")
        n = len(f)

        if len(f[0]) != n:
            raise InterfaceError("F doit être carrée.")

        h = checked_matrix(self.H, "H", cols=n)
        m = len(h)

        checked_matrix(self.Q, "Q", rows=n, cols=n)
        checked_matrix(self.R, "R", rows=m, cols=m)
        checked_vector(self.initial_mean, "initial_mean", n)
        checked_matrix(
            self.initial_covariance,
            "P0",
            rows=n,
            cols=n,
        )

        validate_spd(self.Q, "Q")
        validate_spd(self.R, "R")
        validate_spd(self.initial_covariance, "P0")

        if self.B is not None:
            checked_matrix(self.B, "B", rows=n)

    @property
    def state_dimension(self):
        return len(self.F)

    @property
    def observation_dimension(self):
        return len(self.H)

    @property
    def control_dimension(self):
        return 0 if self.B is None else len(self.B[0])


@dataclass(frozen=True)
class LatentEstimate:
    estimate_id: str
    time: float
    state: Tuple[float, ...]
    posterior_std: Tuple[float, ...]
    method: str
    training_ids: Tuple[str, ...]
    model_version: str
    observation_ids: Tuple[str, ...]
    split: str

    def __post_init__(self):
        finite(self.time, "estimate.time")

        if len(self.state) != len(self.posterior_std):
            raise EstimationError("Dimensions latentes incompatibles.")

        for value in self.state:
            finite(value, "latent.state")

        for value in self.posterior_std:
            nonnegative(value, "posterior_std")

        if self.split not in {"train", "test", "inference"}:
            raise EstimationError("split invalide.")


@dataclass(frozen=True)
class KalmanResult:
    estimates: Tuple[LatentEstimate, ...]
    innovations: Tuple[Tuple[float, ...], ...]
    innovation_covariances: Tuple[Tuple[Tuple[float, ...], ...], ...]
    method: str
    model_version: str


def kalman_filter(
    model,
    frames,
    variable_order,
    training_ids=(),
    split="inference",
    controls=None,
):
    frames = tuple(frames)
    order = tuple(variable_order)

    if not frames:
        raise EstimationError("Aucune frame.")

    if len(order) != model.observation_dimension:
        raise EstimationError("Dimension d'observation incompatible.")

    if split not in {"train", "test", "inference"}:
        raise EstimationError("split invalide.")

    if controls is not None and len(controls) != len(frames) - 1:
        raise EstimationError("Nombre de contrôles incorrect.")

    x = tuple(model.initial_mean)
    p = tuple(tuple(row) for row in model.initial_covariance)

    F, H, Q, R = model.F, model.H, model.Q, model.R
    FT, HT = transpose(F), transpose(H)

    estimates = []
    innovations = []
    innovation_covariances = []

    for index, frame in enumerate(frames):
        if index > 0:
            x = matvec(F, x)
            p = madd(matmul(matmul(F, p), FT), Q)

            if model.B is not None:
                if controls is None:
                    raise EstimationError("Contrôles u[t] requis.")

                u = checked_vector(
                    controls[index - 1],
                    "control",
                    model.control_dimension,
                )

                x = vadd(x, matvec(model.B, u))

        observed = frame.as_mapping()
        y = tuple(observed[name] for name in order)

        innovation = vsub(y, matvec(H, x))

        S = madd(
            matmul(matmul(H, p), HT),
            R,
        )

        K = matmul(
            matmul(p, HT),
            inverse(S),
        )

        x = vadd(x, matvec(K, innovation))

        # Forme de Joseph.
        ikh = msub(eye(model.state_dimension), matmul(K, H))

        p = madd(
            matmul(matmul(ikh, p), transpose(ikh)),
            matmul(matmul(K, R), transpose(K)),
        )

        std = tuple(
            math.sqrt(max(p[i][i], 0.0))
            for i in range(model.state_dimension)
        )

        estimates.append(
            LatentEstimate(
                estimate_id=f"latent-{index:06d}",
                time=frame.time,
                state=tuple(x),
                posterior_std=std,
                method="linear-gaussian-kalman",
                training_ids=tuple(training_ids),
                model_version=model.model_version,
                observation_ids=tuple(frame.observation_ids),
                split=split,
            )
        )

        innovations.append(tuple(innovation))
        innovation_covariances.append(S)

    return KalmanResult(
        estimates=tuple(estimates),
        innovations=tuple(innovations),
        innovation_covariances=tuple(innovation_covariances),
        method="linear-gaussian-kalman",
        model_version=model.model_version,
    )


# ============================================================
# 9. SÉPARATION DES DONNÉES
# ============================================================

@dataclass(frozen=True)
class DatasetSplit:
    training_ids: Tuple[str, ...]
    test_ids: Tuple[str, ...]

    def __post_init__(self):
        if not self.training_ids or not self.test_ids:
            raise InterfaceError("Train et test doivent être non vides.")

        if len(set(self.training_ids)) != len(self.training_ids):
            raise InterfaceError("IDs train dupliqués.")

        if len(set(self.test_ids)) != len(self.test_ids):
            raise InterfaceError("IDs test dupliqués.")

        if set(self.training_ids) & set(self.test_ids):
            raise InterfaceError("Fuite entre train et test.")


def validate_no_leakage(estimates, split):
    train = set(split.training_ids)
    test = set(split.test_ids)

    for estimate in estimates:
        if estimate.split != "test":
            continue

        if set(estimate.observation_ids) & train:
            raise EstimationError("Fuite train/test détectée.")

        if not set(estimate.training_ids).issubset(train):
            raise EstimationError("Provenance train incorrecte.")

        if not set(estimate.observation_ids).issubset(test):
            raise EstimationError("Observation étrangère au test.")

    return True


@dataclass(frozen=True)
class InnovationAudit:
    sample_count: int
    mean_squared_innovation: float
    mean_absolute_innovation: float
    out_of_sample: bool


def audit_innovations(result, out_of_sample=False):
    values = [
        value
        for row in result.innovations
        for value in row
    ]

    if not values:
        raise EstimationError("Innovations absentes.")

    return InnovationAudit(
        sample_count=len(values),
        mean_squared_innovation=statistics.fmean(
            value * value for value in values
        ),
        mean_absolute_innovation=statistics.fmean(
            abs(value) for value in values
        ),
        out_of_sample=bool(out_of_sample),
    )


# ============================================================
# 10. ADAPTATION EXPLICITE VERS MEMORYTRACE
# ============================================================

@dataclass(frozen=True)
class MemoryTraceMetadata:
    trace_id: str
    estimate_id: str
    method: str
    model_version: str
    training_ids: Tuple[str, ...]
    posterior_std: Tuple[float, ...]
    semantic_status: str = "latent-model-output"


@dataclass(frozen=True)
class MemoryTraceExport:
    traces: Tuple[MemoryTrace, ...]
    metadata: Tuple[MemoryTraceMetadata, ...]


def latent_estimates_to_memory_trace(
    estimates,
    *,
    trace_ids,
    persistence,
    availability,
    integrated,
    gain,
):
    estimates = tuple(estimates)
    count = len(estimates)

    arrays = (
        trace_ids,
        persistence,
        availability,
        integrated,
        gain,
    )

    if any(len(values) != count for values in arrays):
        raise InterfaceError("Paramètres explicites incomplets.")

    traces = []
    metadata = []

    for i, estimate in enumerate(estimates):
        trace_id = trace_ids[i]

        if not trace_id:
            raise InterfaceError("trace_id vide.")

        trace = MemoryTrace(
            trace_id=trace_id,
            vector=tuple(estimate.state),
            persistence=nonnegative(persistence[i], "persistence"),
            availability=nonnegative(availability[i], "availability"),
            integrated=nonnegative(integrated[i], "integrated"),
            gain=nonnegative(gain[i], "gain"),
        )

        traces.append(trace)

        metadata.append(
            MemoryTraceMetadata(
                trace_id=trace_id,
                estimate_id=estimate.estimate_id,
                method=estimate.method,
                model_version=estimate.model_version,
                training_ids=estimate.training_ids,
                posterior_std=estimate.posterior_std,
            )
        )

    return MemoryTraceExport(
        traces=tuple(traces),
        metadata=tuple(metadata),
    )


# ============================================================
# 11. INFORMATION MUTUELLE DOCUMENTÉE
# ============================================================

@dataclass(frozen=True)
class JointDistribution:
    variable_x: str
    variable_y: str
    x_edges: Tuple[float, ...]
    y_edges: Tuple[float, ...]
    joint_counts: Tuple[Tuple[int, ...], ...]
    n_samples: int
    binning_method: str

    def __post_init__(self):
        if not self.variable_x or not self.variable_y:
            raise InterfaceError("Variables obligatoires.")

        if self.variable_x == self.variable_y:
            raise InterfaceError("Variables distinctes requises.")

        if isinstance(self.n_samples, bool) or not isinstance(
            self.n_samples, int
        ):
            raise InterfaceError("n_samples doit être entier.")

        if self.n_samples <= 0:
            raise InterfaceError("n_samples doit être positif.")

        for edges in (self.x_edges, self.y_edges):
            if len(edges) < 2:
                raise InterfaceError("Bin edges insuffisants.")

            for value in edges:
                finite(value, "edge")

            if any(
                edges[i + 1] <= edges[i]
                for i in range(len(edges) - 1)
            ):
                raise InterfaceError("Bin edges non croissants.")

        if len(self.joint_counts) != len(self.x_edges) - 1:
            raise InterfaceError("Classes X incorrectes.")

        if any(
            len(row) != len(self.y_edges) - 1
            for row in self.joint_counts
        ):
            raise InterfaceError("Classes Y incorrectes.")

        total = 0

        for row in self.joint_counts:
            for count in row:
                if isinstance(count, bool) or not isinstance(count, int):
                    raise InterfaceError("Comptes entiers requis.")

                if count < 0:
                    raise InterfaceError("Compte négatif.")

                total += count

        if total != self.n_samples:
            raise InterfaceError("Somme des comptes incorrecte.")


def bin_index(value, edges):
    value = finite(value)

    if value < edges[0] or value > edges[-1]:
        raise InterfaceError("Valeur hors des bin edges.")

    if value == edges[-1]:
        return len(edges) - 2

    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return i

    raise InterfaceError("Valeur non classifiable.")


def build_joint_distribution(
    x_values,
    y_values,
    *,
    variable_x,
    variable_y,
    x_edges,
    y_edges,
    binning_method="user-defined-fixed-edges",
):
    if len(x_values) != len(y_values) or not x_values:
        raise InterfaceError("Séries X/Y de tailles incompatibles.")

    x_edges = tuple(finite(v) for v in x_edges)
    y_edges = tuple(finite(v) for v in y_edges)

    counts = [
        [0] * (len(y_edges) - 1)
        for _ in range(len(x_edges) - 1)
    ]

    for x, y in zip(x_values, y_values):
        counts[bin_index(x, x_edges)][bin_index(y, y_edges)] += 1

    return JointDistribution(
        variable_x=variable_x,
        variable_y=variable_y,
        x_edges=x_edges,
        y_edges=y_edges,
        joint_counts=tuple(tuple(row) for row in counts),
        n_samples=len(x_values),
        binning_method=binning_method,
    )


@dataclass(frozen=True)
class MutualInformationResult:
    variable_x: str
    variable_y: str
    bits: float
    n_samples: int
    x_edges: Tuple[float, ...]
    y_edges: Tuple[float, ...]
    binning_method: str
    interpretation: str = "statistical-dependence-not-causality"


def mutual_information_bits(distribution):
    joint = {}

    for i, row in enumerate(distribution.joint_counts):
        for j, count in enumerate(row):
            if count:
                joint[(f"x{i}", f"y{j}")] = (
                    count / distribution.n_samples
                )

    nats = mutual_information(joint)

    return MutualInformationResult(
        variable_x=distribution.variable_x,
        variable_y=distribution.variable_y,
        bits=nats / math.log(2.0),
        n_samples=distribution.n_samples,
        x_edges=distribution.x_edges,
        y_edges=distribution.y_edges,
        binning_method=distribution.binning_method,
    )


# ============================================================
# 12. AUDIT GLOBAL
# ============================================================

@dataclass(frozen=True)
class InterfaceAudit:
    observation_count: int
    series_count: int
    raw_record_count: int
    checksum_verified_ids: Tuple[str, ...]
    checksum_unverified_ids: Tuple[str, ...]
    duplicate_observation_ids: Tuple[str, ...]
    monotonic_series: bool
    units_valid: bool
    quality_mean: float
    gap_count: int
    synchronized_frame_count: int
    latent_estimate_count: int
    test_estimates_present: bool


def audit_interface(
    records=(),
    series=(),
    synchronization=None,
    estimates=(),
):
    records = tuple(records)
    series = tuple(series)
    estimates = tuple(estimates)

    observations = [
        obs
        for item in series
        for obs in item.observations
    ]

    seen = set()
    duplicates = []

    for obs in observations:
        if obs.observation_id in seen:
            duplicates.append(obs.observation_id)
        seen.add(obs.observation_id)

    verified = []
    unverified = []

    for record in records:
        if record.payload is None:
            unverified.append(record.record_id)
        elif record.verify_bytes():
            verified.append(record.record_id)
        else:
            raise InterfaceError(
                f"Checksum invalide : {record.record_id}"
            )

    for obs in observations:
        validate_unit(obs.variable, obs.unit)

    quality_mean = (
        statistics.fmean(obs.quality for obs in observations)
        if observations else 0.0
    )

    return InterfaceAudit(
        observation_count=len(observations),
        series_count=len(series),
        raw_record_count=len(records),
        checksum_verified_ids=tuple(verified),
        checksum_unverified_ids=tuple(unverified),
        duplicate_observation_ids=tuple(duplicates),
        monotonic_series=True,
        units_valid=True,
        quality_mean=quality_mean,
        gap_count=sum(len(item.gaps()) for item in series),
        synchronized_frame_count=(
            len(synchronization.frames)
            if synchronization else 0
        ),
        latent_estimate_count=len(estimates),
        test_estimates_present=any(
            e.split == "test" for e in estimates
        ),
    )


# ============================================================
# 13. DÉMONSTRATION SYNTHÉTIQUE
# ============================================================

def synthetic_demo():
    eeg = []
    lfp = []

    for i in range(12):
        t = i * 0.01

        eeg.append(
            NeuralObservation(
                observation_id=f"eeg-{i}",
                time=t,
                value=math.sin(t * 8.0),
                variable="eeg",
                unit="uV",
                modality="eeg",
                subject_id="synthetic",
                session_id="session-1",
                channel_id="EEG-01",
                quality=0.98,
            )
        )

        lfp.append(
            NeuralObservation(
                observation_id=f"lfp-{i}",
                time=t,
                value=math.cos(t * 6.0),
                variable="lfp",
                unit="uV",
                modality="extracellular",
                subject_id="synthetic",
                session_id="session-1",
                channel_id="LFP-01",
                quality=0.97,
            )
        )

    s1 = ObservationSeries(
        "series-eeg",
        tuple(eeg),
        "synthetic-clock",
        100.0,
        0.0001,
    )

    s2 = ObservationSeries(
        "series-lfp",
        tuple(lfp),
        "synthetic-clock",
        100.0,
        0.0001,
    )

    sync = synchronize_series(
        (s1, s2),
        ("eeg", "lfp"),
        "series-eeg",
        0.0,
    )

    return s1, s2, sync


# ============================================================
# 14. TESTS INTÉGRÉS
# ============================================================

class TestNeuralObservationInterface(unittest.TestCase):

    def test_valid_observation(self):
        obs = NeuralObservation(
            "o1", 0.0, -65.0, "vm_soma", "mV",
            "intracellular", "s1", "x1", "c1",
        )
        self.assertEqual(obs.unit, "mV")

    def test_invalid_unit(self):
        with self.assertRaises(InterfaceError):
            NeuralObservation(
                "o2", 0.0, 1.0, "eeg", "T",
                "eeg", "s1", "x1", "c1",
            )

    def test_spike_binary(self):
        with self.assertRaises(InterfaceError):
            NeuralObservation(
                "o3", 0.0, 0.5, "spike", "bool",
                "electrophysiology", "s1", "x1", "c1",
            )

    def test_quality_range(self):
        with self.assertRaises(InterfaceError):
            NeuralObservation(
                "o4", 0.0, 1.0, "eeg", "uV",
                "eeg", "s1", "x1", "c1", quality=1.5,
            )

    def test_nonmonotonic_series_rejected(self):
        a = NeuralObservation(
            "a", 1.0, 1.0, "eeg", "uV",
            "eeg", "s", "x", "c",
        )
        b = NeuralObservation(
            "b", 0.5, 2.0, "eeg", "uV",
            "eeg", "s", "x", "c",
        )

        with self.assertRaises(InterfaceError):
            ObservationSeries(
                "series", (a, b), "clock", 100.0, 0.001,
            )

    def test_zscore_preserves_observations(self):
        series, _, _ = synthetic_demo()
        result = zscore_preprocess(series)

        self.assertEqual(result.observations, series.observations)
        self.assertEqual(len(result.values), 12)

    def test_zscore_rejects_spikes(self):
        obs = tuple(
            NeuralObservation(
                f"s{i}", float(i), float(i % 2), "spike", "bool",
                "electrophysiology", "s", "x", "c",
            )
            for i in range(3)
        )

        series = ObservationSeries(
            "spikes", obs, "clock", 1.0, 0.0,
        )

        with self.assertRaises(InterfaceError):
            zscore_preprocess(series)

    def test_exact_synchronization(self):
        _, _, sync = synthetic_demo()

        self.assertEqual(len(sync.frames), 12)
        self.assertEqual(len(sync.frames[0].values), 2)

    def test_synchronization_ambiguity(self):
        anchor = ObservationSeries(
            "anchor",
            (
                NeuralObservation(
                    "a0", 0.0, 1.0, "eeg", "uV",
                    "eeg", "s", "x", "a",
                ),
            ),
            "clock", 100.0, 0.001,
        )

        other = ObservationSeries(
            "other",
            (
                NeuralObservation(
                    "b0", -0.01, 1.0, "lfp", "uV",
                    "extracellular", "s", "x", "b",
                ),
                NeuralObservation(
                    "b1", 0.01, 2.0, "lfp", "uV",
                    "extracellular", "s", "x", "b",
                ),
            ),
            "clock", 100.0, 0.001,
        )

        with self.assertRaises(SynchronizationError):
            synchronize_series(
                (anchor, other),
                ("eeg", "lfp"),
                "anchor",
                0.02,
            )

    def test_history_event_export(self):
        _, _, sync = synthetic_demo()

        result = frames_to_history_events(
            sync,
            {"eeg": 10.0, "lfp": 10.0},
        )

        self.assertEqual(len(result.events), 12)
        self.assertEqual(len(result.events[0].input_vector), 2)

    def test_history_event_requires_scales(self):
        _, _, sync = synthetic_demo()

        with self.assertRaises(InterfaceError):
            frames_to_history_events(sync, {"eeg": 1.0})

    def test_joint_distribution(self):
        dist = build_joint_distribution(
            (0.1, 0.2, 0.8, 0.9),
            (0.1, 0.2, 0.8, 0.9),
            variable_x="x",
            variable_y="y",
            x_edges=(0.0, 0.5, 1.0),
            y_edges=(0.0, 0.5, 1.0),
        )

        self.assertEqual(dist.n_samples, 4)

    def test_mutual_information_nonnegative(self):
        dist = build_joint_distribution(
            (0.1, 0.2, 0.8, 0.9),
            (0.1, 0.2, 0.8, 0.9),
            variable_x="x",
            variable_y="y",
            x_edges=(0.0, 0.5, 1.0),
            y_edges=(0.0, 0.5, 1.0),
        )

        result = mutual_information_bits(dist)

        self.assertGreaterEqual(result.bits, 0.0)

    def test_joint_distribution_rejects_wrong_count(self):
        with self.assertRaises(InterfaceError):
            JointDistribution(
                "x", "y",
                (0.0, 1.0),
                (0.0, 1.0),
                ((2,),),
                3,
                "fixed",
            )

    def test_dataset_split_rejects_leakage(self):
        with self.assertRaises(InterfaceError):
            DatasetSplit(
                ("a", "b"),
                ("b", "c"),
            )

    def test_kalman_model_dimensions(self):
        model = LinearGaussianStateModel(
            F=((1.0,),),
            H=((1.0,),),
            Q=((0.1,),),
            R=((0.2,),),
            initial_mean=(0.0,),
            initial_covariance=((1.0,),),
        )

        self.assertEqual(model.state_dimension, 1)

    def test_kalman_estimation(self):
        frames = (
            SynchronizedFrame(0.0, (("x", 1.0),), ("o1",)),
            SynchronizedFrame(1.0, (("x", 1.2),), ("o2",)),
        )

        model = LinearGaussianStateModel(
            F=((1.0,),),
            H=((1.0,),),
            Q=((0.1,),),
            R=((0.2,),),
            initial_mean=(0.0,),
            initial_covariance=((1.0,),),
        )

        result = kalman_filter(
            model,
            frames,
            ("x",),
        )

        self.assertEqual(len(result.estimates), 2)
        self.assertEqual(
            result.estimates[0].method,
            "linear-gaussian-kalman",
        )

    def test_memory_trace_explicit_parameters(self):
        estimate = LatentEstimate(
            "z1", 0.0, (0.2, 0.4), (0.1, 0.1),
            "test", ("train-1",), "1.0", ("o1",), "inference",
        )

        result = latent_estimates_to_memory_trace(
            (estimate,),
            trace_ids=("trace-1",),
            persistence=(0.8,),
            availability=(0.6,),
            integrated=(0.5,),
            gain=(1.2,),
        )

        self.assertEqual(len(result.traces), 1)
        self.assertEqual(
            result.metadata[0].semantic_status,
            "latent-model-output",
        )

    def test_checksum_verification(self):
        payload = b"biofield-test"
        digest = hashlib.sha256(payload).hexdigest()

        record = RawRecord(
            "r1",
            "synthetic-test",
            "2026-12-23T12:00:00+00:00",
            1000.0,
            ("C1",),
            "synthetic-device",
            "synthetic-software",
            digest,
            payload,
        )

        self.assertTrue(record.verify_bytes())

    def test_audit(self):
        s1, s2, sync = synthetic_demo()

        audit = audit_interface(
            series=(s1, s2),
            synchronization=sync,
        )

        self.assertEqual(audit.observation_count, 24)
        self.assertEqual(audit.synchronized_frame_count, 12)
        self.assertTrue(audit.units_valid)


# ============================================================
# 15. RAPPORT ET INTERFACE CLI
# ============================================================

def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestNeuralObservationInterface
    )

    result = unittest.TextTestRunner(verbosity=2).run(suite)

    return result.wasSuccessful()


def print_report():
    s1, s2, sync = synthetic_demo()

    exported = frames_to_history_events(
        sync,
        {"eeg": 10.0, "lfp": 10.0},
    )

    audit = audit_interface(
        series=(s1, s2),
        synchronization=sync,
    )

    print()
    print("=" * 68)
    print("BIOFIELD MODEL — NEURAL OBSERVATION INTERFACE")
    print("=" * 68)
    print("Module : N° 1")
    print("Dépendance : biofield_integrated_relational_engine.py")
    print("-" * 68)
    print(f"Observation count       : {audit.observation_count}")
    print(f"Series count            : {audit.series_count}")
    print(f"Synchronization frames  : {audit.synchronized_frame_count}")
    print(f"HistoryEvent exported   : {len(exported.events)}")
    print(f"Unmatched observations  : {sum(v for _, v in sync.unmatched_by_series)}")
    print(f"Mean quality            : {audit.quality_mean:.6f}")
    print(f"Detected gaps           : {audit.gap_count}")
    print(f"Units valid             : {audit.units_valid}")
    print("-" * 68)
    print("DEMONSTRATION : DONNÉES SYNTHÉTIQUES")
    print("Aucune donnée expérimentale réelle n'est revendiquée.")
    print("Aucune mesure directe de conscience n'est produite.")
    print("=" * 68)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="BIOFIELD Neural Observation Interface"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Exécuter les tests intégrés.",
    )

    parser.add_argument(
        "--report",
        action="store_true",
        help="Afficher le rapport synthétique.",
    )

    args = parser.parse_args()

    if not args.test and not args.report:
        args.test = True
        args.report = True

    success = True

    if args.test:
        success = run_tests()

    if args.report:
        print_report()

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
