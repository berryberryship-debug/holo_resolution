#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — PONT SPATIO-TEMPOREL, ÉLECTRO-BIOMAGNÉTIQUE ET MÉMORIEL

Auteur : Xioranne Lessard — Axiomes Base Labs
Statut : prototype mathématique exploratoire, non validé cliniquement.

Objet
-----
Articuler quatre niveaux sans les confondre :
1. mesures électrophysiologiques (EEG, MEG) et hémodynamiques (IRMf) ;
2. champs électriques/magnétiques et leur dynamique (temporelle et, si fournie, spatiale) ;
3. trajectoires d'états neuronaux estimées et organisation mémorielle ;
4. hypothèses quantiques formulées séparément et soumises à des tests propres.

Précautions essentielles
------------------------
- Une frontière définie par un seuil magnétique est une frontière opérationnelle
  de mesure, pas une frontière biologique démontrée de la mémoire.
- Les courants neuronaux sont principalement ioniques. Les champs mesurés sont
  liés à l'activité électrochimique collective ; ils ne sont pas assimilables à
  un courant électronique ordinaire dans un conducteur.
- Les champs extracellulaires peuvent participer à la dynamique neuronale
  (notamment via des effets de couplage ephaptique), mais ce script ne mesure
  ni ne prouve ce mécanisme.
- Une contribution prédictive incrémentale d'un champ E/B au-delà de y(t-1)
  ne prouve pas à elle seule une causalité ephaptique (une source latente
  commune peut piloter les deux observables).
- La mécanique quantique est le cadre microscopique de la matière. Sa présence
  générale ne démontre pas un mécanisme quantique fonctionnel de la mémoire.
  Aucun effet quantique n'est calculé ou inféré ici.
- Les coordonnées des points neuronaux doivent provenir d'une reconstruction
  de sources / d'un espace anatomique documenté. Les coordonnées des capteurs
  EEG/MEG ne sont pas des coordonnées de neurones.
- L'IRMf est une mesure indirecte liée au couplage neurovasculaire (avec délai
  hémodynamique) ; ses distributions restent strictement séparées d'EEG/MEG.
- Aucune fusion probabiliste intermodale n'est calculée : EEG, MEG et IRMf
  ne constituent pas trois probabilités indépendantes d'occupation spatiale.
- Les valeurs signées de `activity` et les temps négatifs (ligne de base
  pré-stimulus) sont admis. La normalisation spatiale L1 utilise
  `abs(activity)` et ne conserve donc pas la polarité du signal.
- Les données synthétiques servent uniquement aux tests logiciels.

Dépendances locales conservées
------------------------------
    biofield_magnetic_boundary.py
    biofield_memory_trajectories.py

CSV neuronal optionnel
----------------------
Colonnes requises :
    time_s, modality, feature_id, x_m, y_m, z_m, activity
Colonne optionnelle :
    duration_s (durée d'intégration explicite, obligatoire pour le mode time_weighted)
modalities autorisées : EEG, MEG, fMRI
Les coordonnées doivent représenter des sources / régions / voxels dans un
même référentiel spatial documenté, et non les positions de capteurs brutes.

CSV de champ vectoriel optionnel
--------------------------------
Colonnes requises :
    x, y, z            (mode statique : magnitudes uniquement)
    time_s, x, y, z    (mode temporel : dynamique, dérivées et couplage)
Colonnes spatiales optionnelles (les trois ensemble, avec time_s) :
    position_x_m, position_y_m, position_z_m
Unités fournies explicitement via --field-modality : E (V/m) ou B (T).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import tempfile
import unittest
from collections.abc import Sequence as AbcSequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Sequence

from biofield_magnetic_boundary import (
    MagneticMeasurement, MagneticBoundaryPoint, ExtendedBoundaryPoint,
    estimate_boundaries, extend_boundary, load_measurements_csv, synthetic_ray,
)
from biofield_memory_trajectories import (
    MemoryEvent, VolumeAudit, example_events, reconstruct_volume,
    _candidate_voxels,  # Fonction privée conservée tant que l'API publique n'est pas confirmée.
)

Point3 = tuple[float, float, float]
Voxel3 = tuple[int, int, int]
VALID_MODALITIES = {"EEG", "MEG", "FMRI"}
VALID_COUPLING_TARGETS = {"effective_participation_m3", "l1_activity"}
VALID_WEIGHTING_MODES = {"sum_abs", "time_weighted"}


# ---------------------------------------------------------------------------
# 1. Structures de données
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PointClassification:
    event_id: str
    point_index: int
    radial_distance_m: float
    matched_ray_id: str | None
    angular_difference_deg: float | None
    classification: str


@dataclass(frozen=True)
class SpatialVolumeAudit:
    voxel_size_m: float
    voxel_count: int
    geometric_support_m3: float
    expected_occupied_m3: float
    effective_participation_m3: float


@dataclass(frozen=True)
class NeuralStatePoint:
    """Point d'activité dans un espace source reconstruit, pas capteur brut."""
    time_s: float
    modality: str
    feature_id: str
    position_m: Point3
    activity: float
    duration_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.modality, str):
            raise ValueError("modality doit être une chaîne (EEG, MEG ou fMRI).")
        modality = self.modality.strip().upper()
        if modality not in VALID_MODALITIES:
            raise ValueError("modality doit être EEG, MEG ou fMRI.")
        object.__setattr__(self, "modality", modality)
        object.__setattr__(self, "time_s", _finite_float(self.time_s, "time_s"))

        if not isinstance(self.feature_id, str):
            raise ValueError("feature_id doit être une chaîne non vide.")
        feature_id = self.feature_id.strip()
        if not feature_id:
            raise ValueError("feature_id ne peut pas être vide.")
        object.__setattr__(self, "feature_id", feature_id)

        object.__setattr__(self, "position_m", _validate_point3(self.position_m, "position_m"))
        object.__setattr__(self, "activity", _finite_float(self.activity, "activity"))
        if self.duration_s is not None:
            object.__setattr__(self, "duration_s", _positive_finite(self.duration_s, "duration_s"))


@dataclass(frozen=True)
class ModalityWindowAudit:
    """État volumétrique d'une modalité unique sur une fenêtre temporelle."""
    window_index: int
    t_start_s: float
    t_end_s: float
    point_count: int
    l1_activity: float
    observed_voxel_count: int
    observed_support_m3: float
    active_voxel_count: int
    active_support_m3: float
    effective_participation_m3: float
    entropy_nats: float
    centroid_m: Point3 | None
    normalized_distribution: tuple[tuple[Voxel3, float], ...]


@dataclass(frozen=True)
class ReactivationEvent:
    """Réapparition d'un motif spatial après une interruption ou un écart."""
    modality: str
    reference_window_index: int
    target_window_index: int
    lag_windows: int
    lag_s: float | None
    cosine_similarity: float


@dataclass(frozen=True)
class ModalityTrajectoryAudit:
    """Distribution et trajectoire temporelle strictement propres à une modalité."""
    modality: str
    point_count: int
    active_duration_s: float
    active_duration_gap_threshold_s: float | None
    weighting_mode: str
    l1_activity_total: float
    observed_voxel_count: int
    observed_support_m3: float
    active_voxel_count: int
    active_support_m3: float
    effective_participation_m3: float
    entropy_nats: float
    windows: tuple[ModalityWindowAudit, ...]
    trajectory_step_distances_m: tuple[tuple[int, int, float], ...]
    total_path_length_m: float
    mean_speed_m_per_s: float | None
    reactivations: tuple[ReactivationEvent, ...]


@dataclass(frozen=True)
class IntermodalOverlapAudit:
    """Co-localisation descriptive entre deux modalités (aucune fusion probabiliste)."""
    modality_a: str
    modality_b: str
    support_jaccard: float
    distribution_cosine: float
    shared_active_voxels: int
    note: str


@dataclass(frozen=True)
class NeuralTrajectoryAudit:
    point_count: int
    modality_counts: tuple[tuple[str, int], ...]
    time_start_s: float
    time_end_s: float
    active_duration_s: float
    active_duration_gap_threshold_s: float | None
    weighting_mode: str
    window_size_s: float | None
    window_origin_s: float
    reactivation_similarity_threshold: float
    min_reactivation_lag_windows: int
    per_modality: tuple[ModalityTrajectoryAudit, ...]
    intermodal_overlaps: tuple[IntermodalOverlapAudit, ...]
    note: str


@dataclass(frozen=True)
class FieldSample:
    """Échantillon horodaté d'un champ vectoriel calibré E (V/m) ou B (T)."""
    time_s: float
    vector: Point3
    position_m: Point3 | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", _finite_float(self.time_s, "time_s"))
        object.__setattr__(self, "vector", _validate_point3(self.vector, "vector"))
        if self.position_m is not None:
            object.__setattr__(self, "position_m", _validate_point3(self.position_m, "position_m"))


@dataclass(frozen=True)
class FieldWindowAudit:
    window_index: int
    t_start_s: float
    t_end_s: float
    sample_count: int
    mean_magnitude: float
    rms_magnitude: float
    peak_magnitude: float


@dataclass(frozen=True)
class FieldDynamicsAudit:
    sample_count: int
    modality: str
    mean_magnitude: float
    rms_magnitude: float
    peak_magnitude: float
    time_start_s: float | None
    time_end_s: float | None
    duration_s: float | None
    mean_abs_dmag_dt: float | None
    peak_abs_dmag_dt: float | None
    mean_vector_rate: float | None
    peak_vector_rate: float | None
    directional_resultant_length: float | None
    duplicate_timestamp_count: int
    has_spatial_positions: bool
    unique_position_count: int
    note: str


@dataclass(frozen=True)
class LaggedCorrelation:
    """lag_windows > 0 signifie que le champ précède la série neuronale."""
    lag_windows: int
    lag_s: float | None
    n_pairs: int
    pearson_r: float | None


@dataclass(frozen=True)
class FieldNeuralCouplingAudit:
    """Test descriptif et prédictif hors échantillon : M0 (neuronal) vs M1 (neuronal + champ à lag=1)."""
    neural_modality: str
    field_modality: str
    target_metric: str
    window_size_s: float
    shared_window_count: int
    zero_lag_pearson_r: float | None
    lagged_correlations: tuple[LaggedCorrelation, ...]
    best_lag: LaggedCorrelation | None
    tested_lag_windows: int
    transition_count: int
    train_count: int
    test_count: int
    mse_neural_only: float | None
    mse_neural_plus_field: float | None
    delta_mse: float | None
    delta_r2_oos: float | None
    circular_shift_p_value: float | None
    valid_null_shifts: int
    status: str
    note: str


@dataclass(frozen=True)
class QuantumHypothesis:
    """Fiche d'hypothèse : aucune variable quantique n'est inférée des capteurs."""
    name: str
    observable: str
    predicted_effect: str
    falsification_condition: str
    status: str = "hypothèse non testée"


@dataclass(frozen=True)
class BridgeAudit:
    threshold_t: float
    extension_m: float
    angular_tolerance_deg: float
    boundary_points: tuple[MagneticBoundaryPoint, ...]
    extended_points: tuple[ExtendedBoundaryPoint, ...]
    classifications: tuple[PointClassification, ...]
    volume: SpatialVolumeAudit
    closed_envelope_volume_m3: float | None
    neural: NeuralTrajectoryAudit | None = None
    field: FieldDynamicsAudit | None = None
    couplings: tuple[FieldNeuralCouplingAudit, ...] = ()


# ---------------------------------------------------------------------------
# 2. Validation, géométrie, algèbre élémentaire et conversions
# ---------------------------------------------------------------------------
def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} ne peut pas être un booléen.")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} doit être un nombre réel fini.") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} doit être fini.")
    return number


def _positive_finite(value: object, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} doit être fini et strictement positif.")
    return number


def _non_negative_finite(value: object, name: str) -> float:
    number = _finite_float(value, name)
    if number < 0.0:
        raise ValueError(f"{name} doit être fini et positif ou nul.")
    return number


def _validate_point3(vector: Sequence[float], name: str) -> Point3:
    if not isinstance(vector, AbcSequence) or isinstance(
        vector, (str, bytes, bytearray, memoryview)
    ):
        raise ValueError(
            f"{name} doit être une séquence d'exactement trois valeurs finies."
        )
    try:
        if len(vector) != 3:
            raise ValueError(f"{name} doit contenir exactement trois valeurs finies.")
        raw_values = (vector[0], vector[1], vector[2])
    except ValueError:
        raise
    except (TypeError, IndexError) as error:
        raise ValueError(
            f"{name} doit être une séquence d'exactement trois valeurs finies."
        ) from error
    return (
        _finite_float(raw_values[0], f"{name}[0]"),
        _finite_float(raw_values[1], f"{name}[1]"),
        _finite_float(raw_values[2], f"{name}[2]"),
    )


def _angle_between(a: Point3, b: Point3) -> float:
    va = _validate_point3(a, "vecteur a")
    vb = _validate_point3(b, "vecteur b")
    na = math.hypot(*va)
    nb = math.hypot(*vb)
    if na == 0.0 or nb == 0.0:
        raise ValueError("Une direction nulle ne définit pas d'angle.")
    cosine = sum((va[i] / na) * (vb[i] / nb) for i in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _scale_events_to_meters(
    events: Sequence[MemoryEvent], coordinate_scale_m: float,
) -> tuple[MemoryEvent, ...]:
    scale = _positive_finite(coordinate_scale_m, "coordinate_scale_m")
    return tuple(replace(
        event,
        trajectory=tuple(
            tuple(c * scale for c in _validate_point3(point, "point de trajectoire"))
            for point in event.trajectory
        ),
        tube_radius=_non_negative_finite(event.tube_radius, "tube_radius") * scale,
    ) for event in events)


def _read_csv_rows(
    path: str | Path, required: set[str], label: str,
) -> tuple[list[str], list[dict[str, str]]]:
    rows: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV {label} sans en-tête.")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Colonnes {label} manquantes : " + ", ".join(sorted(missing))
            )
        for line, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Erreur CSV {label} ligne {line}: colonnes excédentaires.")
            missing_values = [col for col in sorted(required) if row.get(col) is None]
            if missing_values:
                raise ValueError(
                    f"Erreur CSV {label} ligne {line}: valeurs manquantes pour "
                    + ", ".join(missing_values)
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"Le CSV {label} ne contient aucune donnée.")
    return list(reader.fieldnames), rows


def _window_index(time_s: float, origin_s: float, window_size_s: float) -> int:
    ratio = (time_s - origin_s) / window_size_s
    return math.floor(ratio + 1e-12)


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, sx = _mean_std(xs)
    my, sy = _mean_std(ys)
    if sx == 0.0 or sy == 0.0:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / len(xs)
    return max(-1.0, min(1.0, cov / (sx * sy)))


def _solve_linear(
    matrix: list[list[float]], rhs: list[float], tol: float = 1e-10,
) -> list[float] | None:
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < tol:
            return None
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]
    sol = [0.0] * n
    for row in range(n - 1, -1, -1):
        remainder = aug[row][n] - sum(aug[row][k] * sol[k] for k in range(row + 1, n))
        sol[row] = remainder / aug[row][row]
    return sol if all(math.isfinite(v) for v in sol) else None


def _fit_ols_predict(
    x_train: list[list[float]], y_train: list[float], x_test: list[list[float]],
) -> list[float] | None:
    p = len(x_train[0])
    xtx = [[sum(row[i] * row[j] for row in x_train) for j in range(p)] for i in range(p)]
    xty = [sum(row[i] * y for row, y in zip(x_train, y_train)) for i in range(p)]
    beta = _solve_linear(xtx, xty)
    if beta is None:
        return None
    return [sum(b * x for b, x in zip(beta, row)) for row in x_test]


# ---------------------------------------------------------------------------
# 3. Données magnétiques synthétiques et classification radiale
# ---------------------------------------------------------------------------
def synthetic_measurements() -> list[MagneticMeasurement]:
    directions = (
        (1., 0., 0.), (-1., 0., 0.), (0., 1., 0.),
        (0., -1., 0.), (0., 0., 1.), (0., 0., -1.),
    )
    return [m for i, direction in enumerate(directions)
            for m in synthetic_ray(f"R{i + 1}", direction=direction)]


def classify_trajectory_points(
    events: Sequence[MemoryEvent],
    boundaries: Sequence[MagneticBoundaryPoint],
    extensions: Sequence[ExtendedBoundaryPoint],
    angular_tolerance_deg: float = 5.0,
) -> tuple[PointClassification, ...]:
    tolerance = _finite_float(angular_tolerance_deg, "angular_tolerance_deg")
    if not 0.0 <= tolerance <= 180.0:
        raise ValueError("angular_tolerance_deg doit être dans [0, 180].")
    if not boundaries:
        raise ValueError("Aucune frontière magnétique fournie.")

    boundary_by_id = {b.ray_id: b for b in boundaries}
    if len(boundary_by_id) != len(boundaries):
        raise ValueError("Identifiants de rayons dupliqués dans les frontières.")

    ext_by_id = {p.ray_id: p for p in extensions}
    if len(ext_by_id) != len(extensions):
        raise ValueError("Identifiants de rayons dupliqués dans les extensions.")

    usable: list[tuple[MagneticBoundaryPoint, float, Point3, float]] = []
    for b in boundaries:
        if b.ray_id not in ext_by_id:
            raise ValueError(f"La frontière {b.ray_id} ne possède pas d'extension correspondante.")
        b_radius = _non_negative_finite(b.radius_m, f"boundary[{b.ray_id}].radius_m")
        ext_radius = _non_negative_finite(
            ext_by_id[b.ray_id].radius_m, f"extension[{b.ray_id}].radius_m"
        )
        if ext_radius < b_radius:
            raise ValueError(
                f"L'extension {b.ray_id} ({ext_radius} m) est inférieure à la frontière ({b_radius} m)."
            )
        b_vec = _validate_point3((b.x_m, b.y_m, b.z_m), f"boundary[{b.ray_id}].direction")
        if b_radius > 0.0:
            if math.hypot(*b_vec) == 0.0:
                raise ValueError(f"Direction nulle pour la frontière active {b.ray_id}.")
            usable.append((b, b_radius, b_vec, ext_radius))

    results: list[PointClassification] = []
    for event in events:
        for index, raw_point in enumerate(event.trajectory):
            point = _validate_point3(raw_point, f"event[{event.event_id}].trajectory[{index}]")
            radius = math.hypot(*point)
            if radius == 0.0:
                results.append(PointClassification(event.event_id, index, 0.0, None, None, "origin"))
                continue
            if not usable:
                results.append(
                    PointClassification(event.event_id, index, radius, None, None, "unmatched_direction")
                )
                continue
            angle, (nearest, b_radius, _, ext_radius) = min(
                ((_angle_between(point, b_vec), entry) for entry in usable),
                key=lambda pair: pair[0],
            )
            if angle > tolerance:
                status, ray_id = "unmatched_direction", None
            elif radius <= b_radius:
                status, ray_id = "within_magnetic_boundary", nearest.ray_id
            elif radius <= ext_radius:
                status, ray_id = "within_geometric_extension", nearest.ray_id
            else:
                status, ray_id = "outside_geometric_extension", nearest.ray_id
            results.append(PointClassification(event.event_id, index, radius, ray_id, angle, status))
    return tuple(results)


# ---------------------------------------------------------------------------
# 4. Volumes mémoriels : trois métriques non interchangeables
# ---------------------------------------------------------------------------
def audit_spatial_volumes(
    events: Sequence[MemoryEvent], voxel_size_m: float,
    include_latent: bool = False,
) -> SpatialVolumeAudit:
    size = _positive_finite(voxel_size_m, "voxel_size_m")
    selected = tuple(e for e in events if include_latent or not e.buried)
    geometric_voxels: set[Voxel3] = set()
    for event in selected:
        geometric_voxels.update(_candidate_voxels(event, size))
    probability_audit: VolumeAudit = reconstruct_volume(
        selected, voxel_size=size, include_latent=True,
    )
    cell_volume = size ** 3
    return SpatialVolumeAudit(
        voxel_size_m=size,
        voxel_count=len(geometric_voxels),
        geometric_support_m3=len(geometric_voxels) * cell_volume,
        expected_occupied_m3=probability_audit.expected_occupied_volume,
        effective_participation_m3=probability_audit.effective_participation_volume,
    )


# ---------------------------------------------------------------------------
# 5. EEG / MEG / IRMf : trajectoires fenêtrées séparées par modalité
# ---------------------------------------------------------------------------
def load_neural_states_csv(path: str | Path) -> tuple[NeuralStatePoint, ...]:
    required = {"time_s", "modality", "feature_id", "x_m", "y_m", "z_m", "activity"}
    fieldnames, rows = _read_csv_rows(path, required, "neuronal")
    has_duration = "duration_s" in fieldnames
    points: list[NeuralStatePoint] = []
    for line, row in enumerate(rows, start=2):
        try:
            dur = None
            if has_duration and row.get("duration_s", "").strip() != "":
                dur = float(row["duration_s"])
            points.append(NeuralStatePoint(
                time_s=float(row["time_s"]),
                modality=row["modality"],
                feature_id=row["feature_id"],
                position_m=(float(row["x_m"]), float(row["y_m"]), float(row["z_m"])),
                activity=float(row["activity"]),
                duration_s=dur,
            ))
        except (TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"Erreur CSV neuronal ligne {line}: {error}") from error
    return tuple(sorted(points, key=lambda p: (p.time_s, p.modality, p.feature_id)))


def _compute_sample_weights(
    mod_points: Sequence[NeuralStatePoint], weighting_mode: str,
) -> list[float]:
    if weighting_mode not in VALID_WEIGHTING_MODES:
        raise ValueError(f"weighting_mode doit être dans {sorted(VALID_WEIGHTING_MODES)}.")
    if weighting_mode == "sum_abs":
        return [abs(p.activity) for p in mod_points]

    # Mode "time_weighted" : w_i = |a_i| * duration_s,i.
    # La durée doit être explicitement fournie sur chaque NeuralStatePoint :
    # aucune estimation par écart d'horodatage ni valeur par défaut.
    missing_duration = [
        f"index={idx} (feature_id={p.feature_id!r}, time_s={p.time_s})"
        for idx, p in enumerate(mod_points)
        if p.duration_s is None
    ]
    if missing_duration:
        details = ", ".join(missing_duration[:10])
        if len(missing_duration) > 10:
            details += f", ... (+{len(missing_duration) - 10} autre(s))"
        raise ValueError(
            "Le mode 'time_weighted' exige une durée explicite (duration_s) finie et "
            "strictement positive pour chaque NeuralStatePoint ; durée manquante pour : "
            + details
        )

    weights: list[float] = []
    for idx, p in enumerate(mod_points):
        dt = _positive_finite(
            p.duration_s, f"duration_s[index={idx}, feature_id={p.feature_id}]"
        )
        weights.append(abs(p.activity) * dt)
    return weights


def _distribution_metrics(
    voxel_weights: dict[Voxel3, float], voxel_size_m: float,
) -> tuple[float, float, Point3 | None, tuple[tuple[Voxel3, float], ...]]:
    total = sum(voxel_weights.values())
    if total <= 0.0:
        return 0.0, 0.0, None, ()
    probs = {v: m / total for v, m in voxel_weights.items() if m > 0.0}
    concentration = sum(p * p for p in probs.values())
    cell_volume = voxel_size_m ** 3
    effective = cell_volume / concentration if concentration > 0.0 else 0.0
    entropy = -sum(p * math.log(p) for p in probs.values() if p > 0.0)
    cx = sum(p * (v[0] + 0.5) * voxel_size_m for v, p in probs.items())
    cy = sum(p * (v[1] + 0.5) * voxel_size_m for v, p in probs.items())
    cz = sum(p * (v[2] + 0.5) * voxel_size_m for v, p in probs.items())
    return effective, entropy, (cx, cy, cz), tuple(sorted(probs.items()))


def _cosine_dict(a: dict[Voxel3, float], b: dict[Voxel3, float]) -> float:
    if not a or not b:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b.get(k, 0.0) for k, val in a.items())
    return max(0.0, min(1.0, dot / (na * nb)))


def _compute_active_duration(
    points: Sequence[NeuralStatePoint], gap_threshold: float | None,
) -> float:
    active_times = sorted({p.time_s for p in points if p.activity != 0.0})
    if len(active_times) < 2:
        return 0.0
    if gap_threshold is None:
        return active_times[-1] - active_times[0]
    return sum(
        t1 - t0
        for t0, t1 in zip(active_times, active_times[1:])
        if (t1 - t0) <= gap_threshold
    )


def _detect_reactivations(
    modality: str,
    active_windows: Sequence[ModalityWindowAudit],
    window_size_s: float | None,
    similarity_threshold: float,
    min_lag_windows: int,
) -> tuple[ReactivationEvent, ...]:
    if window_size_s is None or len(active_windows) < 2:
        return ()
    dist_by_idx = {w.window_index: dict(w.normalized_distribution) for w in active_windows}
    reactivations: list[ReactivationEvent] = []
    for cur_pos, cur_win in enumerate(active_windows):
        cur_idx = cur_win.window_index
        cur_dist = dist_by_idx[cur_idx]
        prev_dist = dist_by_idx.get(cur_idx - 1)
        best: ReactivationEvent | None = None
        for ref_win in active_windows[:cur_pos]:
            ref_idx = ref_win.window_index
            lag = cur_idx - ref_idx
            if lag < min_lag_windows:
                continue
            ref_dist = dist_by_idx[ref_idx]
            sim = _cosine_dict(ref_dist, cur_dist)
            if sim < similarity_threshold:
                continue
            if prev_dist is not None and _cosine_dict(ref_dist, prev_dist) >= similarity_threshold:
                continue
            candidate = ReactivationEvent(
                modality=modality,
                reference_window_index=ref_idx,
                target_window_index=cur_idx,
                lag_windows=lag,
                lag_s=lag * window_size_s,
                cosine_similarity=sim,
            )
            if (
                best is None
                or candidate.cosine_similarity > best.cosine_similarity
                or (
                    candidate.cosine_similarity == best.cosine_similarity
                    and candidate.lag_windows < best.lag_windows
                )
            ):
                best = candidate
        if best is not None:
            reactivations.append(best)
    return tuple(reactivations)


def audit_neural_trajectories(
    points: Sequence[NeuralStatePoint],
    voxel_size_m: float,
    max_gap_s: float | None = None,
    window_size_s: float | None = None,
    window_origin_s: float | None = None,
    reactivation_similarity_threshold: float = 0.8,
    min_reactivation_lag_windows: int = 2,
    weighting_mode: str = "sum_abs",
) -> NeuralTrajectoryAudit:
    if weighting_mode not in VALID_WEIGHTING_MODES:
        raise ValueError(f"weighting_mode doit être dans {sorted(VALID_WEIGHTING_MODES)}.")
    size = _positive_finite(voxel_size_m, "voxel_size_m")
    gap_threshold = None if max_gap_s is None else _positive_finite(max_gap_s, "max_gap_s")
    win_size = None if window_size_s is None else _positive_finite(window_size_s, "window_size_s")
    sim_threshold = _finite_float(reactivation_similarity_threshold, "reactivation_similarity_threshold")
    if not 0.0 < sim_threshold <= 1.0:
        raise ValueError("reactivation_similarity_threshold doit être dans (0, 1].")
    if isinstance(min_reactivation_lag_windows, bool) or not isinstance(min_reactivation_lag_windows, int):
        raise ValueError("min_reactivation_lag_windows doit être un entier.")
    if min_reactivation_lag_windows < 2:
        raise ValueError("min_reactivation_lag_windows doit être >= 2 pour distinguer réactivation et adjacence.")
    if not points:
        raise ValueError("Aucun point neuronal fourni.")

    all_times = [p.time_s for p in points]
    time_start = min(all_times)
    time_end = max(all_times)
    origin = time_start if window_origin_s is None else _finite_float(window_origin_s, "window_origin_s")
    cell_volume = size ** 3

    by_modality: dict[str, list[NeuralStatePoint]] = {}
    for p in points:
        by_modality.setdefault(p.modality, []).append(p)

    modality_audits: list[ModalityTrajectoryAudit] = []
    global_dist_by_modality: dict[str, dict[Voxel3, float]] = {}

    for modality in sorted(by_modality):
        mod_points = by_modality[modality]
        weights = _compute_sample_weights(mod_points, weighting_mode)
        voxel_weights_global: dict[Voxel3, float] = {}
        observed_global: set[Voxel3] = set()
        active_global: set[Voxel3] = set()
        window_entries: dict[int, list[tuple[NeuralStatePoint, float]]] = {}

        for p, w in zip(mod_points, weights):
            voxel: Voxel3 = (
                math.floor(p.position_m[0] / size),
                math.floor(p.position_m[1] / size),
                math.floor(p.position_m[2] / size),
            )
            observed_global.add(voxel)
            if w > 0.0:
                active_global.add(voxel)
            voxel_weights_global[voxel] = voxel_weights_global.get(voxel, 0.0) + w
            w_idx = 0 if win_size is None else _window_index(p.time_s, origin, win_size)
            window_entries.setdefault(w_idx, []).append((p, w))

        l1_total = sum(voxel_weights_global.values())
        eff_global, ent_global, _, dist_global = _distribution_metrics(voxel_weights_global, size)
        global_dist_by_modality[modality] = dict(dist_global)

        windows: list[ModalityWindowAudit] = []
        for w_idx in sorted(window_entries):
            we = window_entries[w_idx]
            w_voxel_weights: dict[Voxel3, float] = {}
            w_observed: set[Voxel3] = set()
            w_active: set[Voxel3] = set()
            for p, w in we:
                v: Voxel3 = (
                    math.floor(p.position_m[0] / size),
                    math.floor(p.position_m[1] / size),
                    math.floor(p.position_m[2] / size),
                )
                w_observed.add(v)
                if w > 0.0:
                    w_active.add(v)
                w_voxel_weights[v] = w_voxel_weights.get(v, 0.0) + w
            w_l1 = sum(w_voxel_weights.values())
            w_eff, w_ent, w_centroid, w_dist = _distribution_metrics(w_voxel_weights, size)
            if win_size is None:
                t0, t1 = time_start, time_end
            else:
                t0 = origin + w_idx * win_size
                t1 = t0 + win_size
            windows.append(ModalityWindowAudit(
                window_index=w_idx,
                t_start_s=t0,
                t_end_s=t1,
                point_count=len(we),
                l1_activity=w_l1,
                observed_voxel_count=len(w_observed),
                observed_support_m3=len(w_observed) * cell_volume,
                active_voxel_count=len(w_active),
                active_support_m3=len(w_active) * cell_volume,
                effective_participation_m3=w_eff,
                entropy_nats=w_ent,
                centroid_m=w_centroid,
                normalized_distribution=w_dist,
            ))

        active_windows = [w for w in windows if w.centroid_m is not None]
        steps: list[tuple[int, int, float]] = []
        total_dt = 0.0
        if win_size is not None:
            for w0, w1 in zip(active_windows, active_windows[1:]):
                assert w0.centroid_m is not None and w1.centroid_m is not None
                dist = math.hypot(
                    w1.centroid_m[0] - w0.centroid_m[0],
                    w1.centroid_m[1] - w0.centroid_m[1],
                    w1.centroid_m[2] - w0.centroid_m[2],
                )
                steps.append((w0.window_index, w1.window_index, dist))
                total_dt += (w1.window_index - w0.window_index) * win_size
        total_path = sum(d for _, _, d in steps)
        mean_speed = (total_path / total_dt) if total_dt > 0.0 else None

        reactivations = _detect_reactivations(
            modality, active_windows, win_size, sim_threshold, min_reactivation_lag_windows,
        )

        modality_audits.append(ModalityTrajectoryAudit(
            modality=modality,
            point_count=len(mod_points),
            active_duration_s=_compute_active_duration(mod_points, gap_threshold),
            active_duration_gap_threshold_s=gap_threshold,
            weighting_mode=weighting_mode,
            l1_activity_total=l1_total,
            observed_voxel_count=len(observed_global),
            observed_support_m3=len(observed_global) * cell_volume,
            active_voxel_count=len(active_global),
            active_support_m3=len(active_global) * cell_volume,
            effective_participation_m3=eff_global,
            entropy_nats=ent_global,
            windows=tuple(windows),
            trajectory_step_distances_m=tuple(steps),
            total_path_length_m=total_path,
            mean_speed_m_per_s=mean_speed,
            reactivations=reactivations,
        ))

    mod_names = sorted(global_dist_by_modality)
    overlaps: list[IntermodalOverlapAudit] = []
    for i, ma in enumerate(mod_names):
        da = global_dist_by_modality[ma]
        sa = set(da)
        for mb in mod_names[i + 1:]:
            db = global_dist_by_modality[mb]
            sb = set(db)
            union = sa | sb
            inter = sa & sb
            jaccard = len(inter) / len(union) if union else 0.0
            overlaps.append(IntermodalOverlapAudit(
                modality_a=ma,
                modality_b=mb,
                support_jaccard=jaccard,
                distribution_cosine=_cosine_dict(da, db),
                shared_active_voxels=len(inter),
                note="Co-localisation descriptive ; aucune hypothèse d'indépendance ni fusion probabiliste.",
            ))

    note = (
        f"Distributions strictement séparées par modalité (pondération={weighting_mode}) ; "
        "aucune fusion probabiliste ni addition d'unités physiques (polarité ignorée dans la normalisation L1 sur |activity|)."
    )
    if win_size is None:
        note += " Mode global sans fenêtrage : V(t), vitesses et réactivations non résolus."

    return NeuralTrajectoryAudit(
        point_count=len(points),
        modality_counts=tuple((m, len(by_modality[m])) for m in sorted(by_modality)),
        time_start_s=time_start,
        time_end_s=time_end,
        active_duration_s=_compute_active_duration(points, gap_threshold),
        active_duration_gap_threshold_s=gap_threshold,
        weighting_mode=weighting_mode,
        window_size_s=win_size,
        window_origin_s=origin,
        reactivation_similarity_threshold=sim_threshold,
        min_reactivation_lag_windows=min_reactivation_lag_windows,
        per_modality=tuple(modality_audits),
        intermodal_overlaps=tuple(overlaps),
        note=note,
    )


# ---------------------------------------------------------------------------
# 6. Champs E/B : dynamique temporelle, positions optionnelles et couplage
# ---------------------------------------------------------------------------
def load_field_vectors_csv(path: str | Path) -> tuple[Point3, ...] | tuple[FieldSample, ...]:
    required_base = {"x", "y", "z"}
    fieldnames, rows = _read_csv_rows(path, required_base, "de champ")
    fieldnames_set = set(fieldnames)
    has_time = "time_s" in fieldnames_set
    pos_cols = {"position_x_m", "position_y_m", "position_z_m"}
    present_pos_cols = pos_cols & fieldnames_set
    if 0 < len(present_pos_cols) < len(pos_cols):
        missing_pos = sorted(pos_cols - present_pos_cols)
        raise ValueError(
            "Colonnes spatiales partielles dans le CSV de champ : colonnes manquantes : "
            + ", ".join(missing_pos)
        )
    has_pos = len(present_pos_cols) == len(pos_cols)

    if has_pos and not has_time:
        raise ValueError(
            "Les colonnes spatiales (position_x_m, position_y_m, position_z_m) "
            "requièrent la colonne time_s pour charger des échantillons FieldSample."
        )

    if has_time:
        samples: list[FieldSample] = []
        for line, row in enumerate(rows, start=2):
            if row.get("time_s") is None:
                raise ValueError(f"Erreur CSV de champ ligne {line}: valeur time_s manquante.")
            try:
                pos: Point3 | None = None
                if has_pos:
                    missing_pos_vals = [
                        col for col in sorted(pos_cols)
                        if row.get(col) is None or row[col].strip() == ""
                    ]
                    if missing_pos_vals:
                        raise ValueError(
                            "valeurs spatiales manquantes pour " + ", ".join(missing_pos_vals)
                        )
                    pos = (
                        float(row["position_x_m"]),
                        float(row["position_y_m"]),
                        float(row["position_z_m"]),
                    )
                samples.append(FieldSample(
                    time_s=float(row["time_s"]),
                    vector=(float(row["x"]), float(row["y"]), float(row["z"])),
                    position_m=pos,
                ))
            except (TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"Erreur CSV de champ ligne {line}: {error}") from error
        return tuple(sorted(samples, key=lambda s: s.time_s))

    vectors: list[Point3] = []
    for line, row in enumerate(rows, start=2):
        try:
            vectors.append(_validate_point3(
                (float(row["x"]), float(row["y"]), float(row["z"])),
                f"vecteur ligne {line}",
            ))
        except (TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"Erreur CSV de champ ligne {line}: {error}") from error
    return tuple(vectors)


def _normalize_field_modality(modality: str) -> str:
    if not isinstance(modality, str):
        raise ValueError("modality doit être E (V/m) ou B (T).")
    normalized = modality.strip().upper()
    if normalized not in {"E", "B"}:
        raise ValueError("modality doit être E (V/m) ou B (T).")
    return normalized


def audit_field_samples(
    samples: Sequence[Point3] | Sequence[FieldSample], modality: str,
) -> FieldDynamicsAudit:
    """Résumé statique ou dynamique de vecteurs E ou B calibrés."""
    normalized_modality = _normalize_field_modality(modality)
    if not samples:
        raise ValueError("Aucun vecteur de champ fourni.")

    is_timed = isinstance(samples[0], FieldSample)
    if is_timed:
        if not all(isinstance(s, FieldSample) for s in samples):
            raise ValueError("Ne pas mélanger FieldSample et vecteurs statiques.")
        ordered = sorted(samples, key=lambda s: s.time_s)  # type: ignore[arg-type]
        vectors = [s.vector for s in ordered]
        times = [s.time_s for s in ordered]
        positions = [s.position_m for s in ordered if s.position_m is not None]
        has_pos = len(positions) == len(ordered) and len(positions) > 0
        unique_pos_count = len(set(positions))
    else:
        if any(isinstance(s, FieldSample) for s in samples):
            raise ValueError("Ne pas mélanger FieldSample et vecteurs statiques.")
        vectors = [_validate_point3(v, "vecteur de champ") for v in samples]  # type: ignore[arg-type]
        times = None
        has_pos = False
        unique_pos_count = 0

    magnitudes = [math.hypot(*v) for v in vectors]
    n = len(magnitudes)
    mean_mag = sum(magnitudes) / n
    rms_mag = math.sqrt(sum(m * m for m in magnitudes) / n)
    peak_mag = max(magnitudes)

    unit_vecs = [
        (v[0] / m, v[1] / m, v[2] / m)
        for v, m in zip(vectors, magnitudes)
        if m > 0.0
    ]
    if unit_vecs:
        sx = sum(u[0] for u in unit_vecs)
        sy = sum(u[1] for u in unit_vecs)
        sz = sum(u[2] for u in unit_vecs)
        resultant = math.hypot(sx, sy, sz) / len(unit_vecs)
    else:
        resultant = None

    if times is None:
        return FieldDynamicsAudit(
            sample_count=n,
            modality=normalized_modality,
            mean_magnitude=mean_mag,
            rms_magnitude=rms_mag,
            peak_magnitude=peak_mag,
            time_start_s=None,
            time_end_s=None,
            duration_s=None,
            mean_abs_dmag_dt=None,
            peak_abs_dmag_dt=None,
            mean_vector_rate=None,
            peak_vector_rate=None,
            directional_resultant_length=resultant,
            duplicate_timestamp_count=0,
            has_spatial_positions=False,
            unique_position_count=0,
            note="Mesure/résumé statique sans time_s ni position_m ; dérivées et couplage impossibles.",
        )

    mag_rates: list[float] = []
    vec_rates: list[float] = []
    duplicate_dt = 0
    for i in range(1, n):
        dt = times[i] - times[i - 1]
        if dt <= 0.0:
            duplicate_dt += 1
            continue
        mag_rates.append(abs(magnitudes[i] - magnitudes[i - 1]) / dt)
        dv = (
            vectors[i][0] - vectors[i - 1][0],
            vectors[i][1] - vectors[i - 1][1],
            vectors[i][2] - vectors[i - 1][2],
        )
        vec_rates.append(math.hypot(*dv) / dt)

    spatial_note = (
        f"Positions spatiales calibrées fournies ({unique_pos_count} point(s) unique(s))."
        if has_pos
        else "Aucune position spatiale (position_x_m, position_y_m, position_z_m) fournie."
    )
    return FieldDynamicsAudit(
        sample_count=n,
        modality=normalized_modality,
        mean_magnitude=mean_mag,
        rms_magnitude=rms_mag,
        peak_magnitude=peak_mag,
        time_start_s=times[0],
        time_end_s=times[-1],
        duration_s=times[-1] - times[0],
        mean_abs_dmag_dt=(sum(mag_rates) / len(mag_rates)) if mag_rates else None,
        peak_abs_dmag_dt=max(mag_rates) if mag_rates else None,
        mean_vector_rate=(sum(vec_rates) / len(vec_rates)) if vec_rates else None,
        peak_vector_rate=max(vec_rates) if vec_rates else None,
        directional_resultant_length=resultant,
        duplicate_timestamp_count=duplicate_dt,
        has_spatial_positions=has_pos,
        unique_position_count=unique_pos_count,
        note=(
            "Dynamique descriptive du champ ; aucune frontière biologique ni causalité ephaptique démontrée. "
            + spatial_note
        ),
    )


def aggregate_field_windows(
    samples: Sequence[FieldSample],
    window_origin_s: float,
    window_size_s: float,
) -> dict[int, FieldWindowAudit]:
    if not samples:
        raise ValueError("Aucun échantillon FieldSample fourni.")
    origin = _finite_float(window_origin_s, "window_origin_s")
    win_size = _positive_finite(window_size_s, "window_size_s")
    grouped: dict[int, list[float]] = {}
    for s in samples:
        if not isinstance(s, FieldSample):
            raise ValueError("aggregate_field_windows requiert des objets FieldSample horodatés.")
        idx = _window_index(s.time_s, origin, win_size)
        grouped.setdefault(idx, []).append(math.hypot(*s.vector))
    windows: dict[int, FieldWindowAudit] = {}
    for idx in sorted(grouped):
        mags = grouped[idx]
        t0 = origin + idx * win_size
        windows[idx] = FieldWindowAudit(
            window_index=idx,
            t_start_s=t0,
            t_end_s=t0 + win_size,
            sample_count=len(mags),
            mean_magnitude=sum(mags) / len(mags),
            rms_magnitude=math.sqrt(sum(m * m for m in mags) / len(mags)),
            peak_magnitude=max(mags),
        )
    return windows


def _evaluate_coupling_for_modality(
    mod_audit: ModalityTrajectoryAudit,
    field_windows: dict[int, FieldWindowAudit],
    field_modality: str,
    window_size_s: float,
    target_metric: str,
    max_lag_windows: int,
    min_transitions: int,
    train_fraction: float,
) -> FieldNeuralCouplingAudit:
    neural_map = {
        w.window_index: getattr(w, target_metric)
        for w in mod_audit.windows
    }
    shared_indices = sorted(set(neural_map) & set(field_windows))
    lagged: list[LaggedCorrelation] = []
    for lag in range(-max_lag_windows, max_lag_windows + 1):
        f_vals: list[float] = []
        n_vals: list[float] = []
        for w_idx in sorted(neural_map):
            f_idx = w_idx - lag
            if f_idx in field_windows:
                f_vals.append(field_windows[f_idx].rms_magnitude)
                n_vals.append(neural_map[w_idx])
        lagged.append(LaggedCorrelation(
            lag_windows=lag,
            lag_s=lag * window_size_s,
            n_pairs=len(n_vals),
            pearson_r=_pearson(f_vals, n_vals),
        ))

    zero_lag_r = next((c.pearson_r for c in lagged if c.lag_windows == 0), None)
    valid_lags = [c for c in lagged if c.pearson_r is not None]
    best_lag = max(valid_lags, key=lambda c: abs(c.pearson_r or 0.0)) if valid_lags else None

    # M1 teste strictement un retard fixe de 1 fenêtre : y(w) ~ y(w-1) + F_rms(w-1).
    tested_lag = 1
    records = [
        (w_idx, neural_map[w_idx - 1], field_windows[w_idx - 1].rms_magnitude, neural_map[w_idx])
        for w_idx in sorted(neural_map)
        if (w_idx - 1) in neural_map and (w_idx - 1) in field_windows
    ]
    n_rec = len(records)
    note = (
        "M1 teste un retard fixe lag=1 fenêtre (F_rms(t-1)), distinct du meilleur décalage descriptif. "
        "p_circ est un score empirique par décalage circulaire, pas une preuve de causalité."
    )

    if n_rec < min_transitions:
        return FieldNeuralCouplingAudit(
            neural_modality=mod_audit.modality,
            field_modality=field_modality,
            target_metric=target_metric,
            window_size_s=window_size_s,
            shared_window_count=len(shared_indices),
            zero_lag_pearson_r=zero_lag_r,
            lagged_correlations=tuple(lagged),
            best_lag=best_lag,
            tested_lag_windows=tested_lag,
            transition_count=n_rec,
            train_count=0,
            test_count=0,
            mse_neural_only=None,
            mse_neural_plus_field=None,
            delta_mse=None,
            delta_r2_oos=None,
            circular_shift_p_value=None,
            valid_null_shifts=0,
            status=f"insuffisant pour validation hors échantillon ({n_rec} < {min_transitions} transitions)",
            note=note,
        )

    split = max(4, min(n_rec - 3, int(n_rec * train_fraction)))
    train = records[:split]
    test = records[split:]
    yp_mean, yp_std = _mean_std([r[1] for r in train])
    fp_mean, fp_std = _mean_std([r[2] for r in train])
    yc_mean, yc_std = _mean_std([r[3] for r in train])

    if yc_std == 0.0:
        reason = "cible neuronale constante sur l'entraînement"
    elif yp_std == 0.0:
        reason = "prédicteur neuronal y(t-1) constant sur l'entraînement"
    elif fp_std == 0.0:
        reason = "champ constant sur l'entraînement"
    else:
        reason = ""

    if reason:
        return FieldNeuralCouplingAudit(
            neural_modality=mod_audit.modality,
            field_modality=field_modality,
            target_metric=target_metric,
            window_size_s=window_size_s,
            shared_window_count=len(shared_indices),
            zero_lag_pearson_r=zero_lag_r,
            lagged_correlations=tuple(lagged),
            best_lag=best_lag,
            tested_lag_windows=tested_lag,
            transition_count=n_rec,
            train_count=split,
            test_count=n_rec - split,
            mse_neural_only=None,
            mse_neural_plus_field=None,
            delta_mse=None,
            delta_r2_oos=None,
            circular_shift_p_value=None,
            valid_null_shifts=0,
            status=reason,
            note=note,
        )

    y_tr_z = [(r[3] - yc_mean) / yc_std for r in train]
    x0_tr = [[1.0, (r[1] - yp_mean) / yp_std] for r in train]
    x0_te = [[1.0, (r[1] - yp_mean) / yp_std] for r in test]
    p0_z = _fit_ols_predict(x0_tr, y_tr_z, x0_te)
    if p0_z is None:
        return FieldNeuralCouplingAudit(
            neural_modality=mod_audit.modality,
            field_modality=field_modality,
            target_metric=target_metric,
            window_size_s=window_size_s,
            shared_window_count=len(shared_indices),
            zero_lag_pearson_r=zero_lag_r,
            lagged_correlations=tuple(lagged),
            best_lag=best_lag,
            tested_lag_windows=tested_lag,
            transition_count=n_rec,
            train_count=split,
            test_count=n_rec - split,
            mse_neural_only=None,
            mse_neural_plus_field=None,
            delta_mse=None,
            delta_r2_oos=None,
            circular_shift_p_value=None,
            valid_null_shifts=0,
            status="M0 singulier (colinéarité)",
            note=note,
        )
    pred0 = [yc_mean + yc_std * z for z in p0_z]
    mse0 = sum((p - r[3]) ** 2 for p, r in zip(pred0, test)) / len(test)

    def _m1_mse_for_field_series(f_series: Sequence[float]) -> float | None:
        f_tr = f_series[:split]
        f_te = f_series[split:]
        fm, fs = _mean_std(f_tr)
        if fs == 0.0:
            return None
        x1_tr = [[1.0, (r[1] - yp_mean) / yp_std, (fv - fm) / fs] for r, fv in zip(train, f_tr)]
        x1_te = [[1.0, (r[1] - yp_mean) / yp_std, (fv - fm) / fs] for r, fv in zip(test, f_te)]
        p1_z = _fit_ols_predict(x1_tr, y_tr_z, x1_te)
        if p1_z is None:
            return None
        pred1 = [yc_mean + yc_std * z for z in p1_z]
        return sum((p - r[3]) ** 2 for p, r in zip(pred1, test)) / len(test)

    f_aligned = [r[2] for r in records]
    mse1 = _m1_mse_for_field_series(f_aligned)
    if mse1 is None:
        return FieldNeuralCouplingAudit(
            neural_modality=mod_audit.modality,
            field_modality=field_modality,
            target_metric=target_metric,
            window_size_s=window_size_s,
            shared_window_count=len(shared_indices),
            zero_lag_pearson_r=zero_lag_r,
            lagged_correlations=tuple(lagged),
            best_lag=best_lag,
            tested_lag_windows=tested_lag,
            transition_count=n_rec,
            train_count=split,
            test_count=n_rec - split,
            mse_neural_only=mse0,
            mse_neural_plus_field=None,
            delta_mse=None,
            delta_r2_oos=None,
            circular_shift_p_value=None,
            valid_null_shifts=0,
            status="M1 singulier (colinéarité entre champ et série neuronale)",
            note=note,
        )

    delta_mse = mse0 - mse1
    delta_r2_oos = (delta_mse / mse0) if mse0 > 0.0 else None

    null_deltas: list[float] = []
    for shift in range(1, n_rec):
        shifted = f_aligned[shift:] + f_aligned[:shift]
        mse1_s = _m1_mse_for_field_series(shifted)
        if mse1_s is not None:
            null_deltas.append(mse0 - mse1_s)

    p_emp = (
        (1 + sum(1 for d in null_deltas if d >= delta_mse)) / (1 + len(null_deltas))
        if null_deltas
        else None
    )

    return FieldNeuralCouplingAudit(
        neural_modality=mod_audit.modality,
        field_modality=field_modality,
        target_metric=target_metric,
        window_size_s=window_size_s,
        shared_window_count=len(shared_indices),
        zero_lag_pearson_r=zero_lag_r,
        lagged_correlations=tuple(lagged),
        best_lag=best_lag,
        tested_lag_windows=tested_lag,
        transition_count=n_rec,
        train_count=split,
        test_count=n_rec - split,
        mse_neural_only=mse0,
        mse_neural_plus_field=mse1,
        delta_mse=delta_mse,
        delta_r2_oos=delta_r2_oos,
        circular_shift_p_value=p_emp,
        valid_null_shifts=len(null_deltas),
        status="ok",
        note=note,
    )


def audit_field_neural_coupling(
    field_samples: Sequence[FieldSample],
    field_modality: str,
    neural_audit: NeuralTrajectoryAudit,
    target_metric: str = "effective_participation_m3",
    max_lag_windows: int = 2,
    min_transitions: int = 8,
    train_fraction: float = 0.7,
) -> tuple[FieldNeuralCouplingAudit, ...]:
    norm_field = _normalize_field_modality(field_modality)
    if target_metric not in VALID_COUPLING_TARGETS:
        raise ValueError(f"target_metric doit être dans {sorted(VALID_COUPLING_TARGETS)}.")
    if isinstance(max_lag_windows, bool) or not isinstance(max_lag_windows, int) or max_lag_windows < 0:
        raise ValueError("max_lag_windows doit être un entier positif ou nul.")
    if isinstance(min_transitions, bool) or not isinstance(min_transitions, int) or min_transitions < 7:
        raise ValueError("min_transitions doit être un entier >= 7.")
    frac = _finite_float(train_fraction, "train_fraction")
    if not 0.3 <= frac <= 0.9:
        raise ValueError("train_fraction doit être dans [0.3, 0.9].")
    if neural_audit.window_size_s is None:
        raise ValueError("audit_field_neural_coupling requiert un audit neuronal fenêtré (window_size_s défini).")

    field_windows = aggregate_field_windows(
        field_samples, neural_audit.window_origin_s, neural_audit.window_size_s,
    )
    return tuple(
        _evaluate_coupling_for_modality(
            mod_audit,
            field_windows,
            norm_field,
            neural_audit.window_size_s,
            target_metric,
            max_lag_windows,
            min_transitions,
            frac,
        )
        for mod_audit in neural_audit.per_modality
    )


# Hypothèse inscrite comme programme testable, non comme résultat.
QUANTUM_RESEARCH_HYPOTHESIS = QuantumHypothesis(
    name="Mécanisme quantique fonctionnel dans la dynamique mémorielle",
    observable="Observable quantique défini indépendamment et mesurable avec contrôle des artefacts",
    predicted_effect="Effet reproductible, spécifique et supérieur aux modèles classiques de référence",
    falsification_condition="Absence d'effet robuste, effet expliqué par un modèle classique, ou perte sous contrôles expérimentaux",
)


# ---------------------------------------------------------------------------
# 7. Pont magnétique / mémoriel historique conservé
# ---------------------------------------------------------------------------
def run_bridge(
    measurements: Iterable[MagneticMeasurement], events: Sequence[MemoryEvent],
    threshold_t: float, extension_m: float, coordinate_scale_m: float,
    voxel_size_m: float, angular_tolerance_deg: float = 5.0,
    include_latent: bool = False,
    neural: NeuralTrajectoryAudit | None = None,
    field: FieldDynamicsAudit | None = None,
    couplings: Sequence[FieldNeuralCouplingAudit] = (),
) -> BridgeAudit:
    threshold = _positive_finite(threshold_t, "threshold_t")
    extension = _positive_finite(extension_m, "extension_m")
    converted = _scale_events_to_meters(events, coordinate_scale_m)
    measured = list(measurements)
    if not measured:
        raise ValueError("Aucune mesure magnétique fournie.")
    boundaries = estimate_boundaries(measured, threshold)
    if not boundaries:
        raise ValueError("Aucune frontière magnétique estimée.")
    extended = extend_boundary(boundaries, depth_m=extension)
    selected = tuple(e for e in converted if include_latent or not e.buried)
    classifications = classify_trajectory_points(
        selected, boundaries, extended, angular_tolerance_deg,
    )
    volumes = audit_spatial_volumes(converted, voxel_size_m, include_latent)
    return BridgeAudit(
        threshold_t=threshold, extension_m=extension,
        angular_tolerance_deg=angular_tolerance_deg,
        boundary_points=tuple(boundaries), extended_points=tuple(extended),
        classifications=classifications, volume=volumes,
        closed_envelope_volume_m3=None,
        neural=neural,
        field=field,
        couplings=tuple(couplings),
    )


# ---------------------------------------------------------------------------
# 8. Rapport et critères de falsifiabilité
# ---------------------------------------------------------------------------
def _fmt_opt(value: float | None, spec: str = ".3e", suffix: str = "") -> str:
    return "n/d" if value is None else f"{value:{spec}}{suffix}"


def print_report(
    audit: BridgeAudit,
    neural: NeuralTrajectoryAudit | None = None,
    field: FieldDynamicsAudit | None = None,
    couplings: Sequence[FieldNeuralCouplingAudit] | None = None,
) -> None:
    active_neural = audit.neural if neural is None else neural
    active_field = audit.field if field is None else field
    active_couplings = audit.couplings if couplings is None else tuple(couplings)

    print("=" * 78)
    print("BIOFIELD MODEL — AUDIT SPATIO-TEMPOREL ET ÉLECTRO-BIOMAGNÉTIQUE")
    print("=" * 78)
    print("\nA. FRONTIÈRES MAGNÉTIQUES OPÉRATIONNELLES ET CHAMP E/B")
    ext = {p.ray_id: p for p in audit.extended_points}
    for b in audit.boundary_points:
        print(
            f"{b.ray_id}: seuil={b.threshold_t:.3e} T | rayon={b.radius_m:.6f} m "
            f"| extension géométrique={ext[b.ray_id].radius_m:.6f} m"
        )
    print("Interprétation : seuil de mesure, non frontière biologique démontrée de la mémoire.")
    if active_field is None:
        print("Résumé vectoriel de champ (E/B) : non fourni.")
    else:
        unit = "V/m" if active_field.modality == "E" else "T"
        print(
            f"Résumé vectoriel de champ ({active_field.modality}) : "
            f"{active_field.sample_count} échantillons | "
            f"moyenne={active_field.mean_magnitude:.3e} {unit} | "
            f"RMS={active_field.rms_magnitude:.3e} {unit} | "
            f"pic={active_field.peak_magnitude:.3e} {unit}"
        )
        print(f"Cohérence directionnelle (longueur résultante) : {_fmt_opt(active_field.directional_resultant_length, '.4f')}")
        if active_field.time_start_s is None:
            print("Dynamique temporelle du champ : indisponible (vecteurs sans horodatage time_s).")
        else:
            print(
                f"Fenêtre champ : {active_field.time_start_s:.6f}–{active_field.time_end_s:.6f} s "
                f"(durée={_fmt_opt(active_field.duration_s, '.6f', ' s')}, "
                f"doublons dt<=0 ignorés={active_field.duplicate_timestamp_count})"
            )
            print(
                f"Variation scalaire |d||F||/dt| : moy={_fmt_opt(active_field.mean_abs_dmag_dt, '.3e', f' {unit}/s')} | "
                f"pic={_fmt_opt(active_field.peak_abs_dmag_dt, '.3e', f' {unit}/s')}"
            )
            print(
                f"Variation vectorielle ||dF/dt|| : moy={_fmt_opt(active_field.mean_vector_rate, '.3e', f' {unit}/s')} | "
                f"pic={_fmt_opt(active_field.peak_vector_rate, '.3e', f' {unit}/s')}"
            )
        print(f"Note champ : {active_field.note}")

    if not active_couplings:
        print("Couplage champ / neuronal : non calculé (nécessite --field-csv horodaté, --neural-csv et --window-s).")
    else:
        for c in active_couplings:
            best_txt = (
                "n/d"
                if c.best_lag is None
                else f"lag={c.best_lag.lag_windows} ({_fmt_opt(c.best_lag.lag_s, '.4f', ' s')}), "
                     f"r={_fmt_opt(c.best_lag.pearson_r, '.4f')} (n={c.best_lag.n_pairs})"
            )
            print(
                f"Couplage {c.field_modality} -> {c.neural_modality} [{c.target_metric}] : "
                f"fenêtres communes={c.shared_window_count} | r(lag=0)={_fmt_opt(c.zero_lag_pearson_r, '.4f')} | "
                f"meilleur décalage descriptif={best_txt}"
            )
            print(
                f"  Test M0 vs M1 à lag={c.tested_lag_windows} ({c.status}) : transitions={c.transition_count} "
                f"(train={c.train_count}, test={c.test_count}) | "
                f"MSE_M0={_fmt_opt(c.mse_neural_only)} | MSE_M1={_fmt_opt(c.mse_neural_plus_field)} | "
                f"dMSE={_fmt_opt(c.delta_mse)} | dR2_OOS={_fmt_opt(c.delta_r2_oos, '.4f')} | "
                f"p_circ={_fmt_opt(c.circular_shift_p_value, '.4f')} ({c.valid_null_shifts} décalages)"
            )
            print(f"  Note couplage : {c.note}")

    print("\nB. TRAJECTOIRES MÉMORIELLES")
    counts: dict[str, int] = {}
    for item in audit.classifications:
        counts[item.classification] = counts.get(item.classification, 0) + 1
    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")

    v = audit.volume
    print("\nC. TROIS VOLUMES DISTINCTS")
    print(f"Support géométrique : {v.geometric_support_m3:.9e} m³ ({v.voxel_count} voxels)")
    print(f"Occupation attendue : {v.expected_occupied_m3:.9e} m³")
    print(f"Participation effective : {v.effective_participation_m3:.9e} m³")

    print("\nD. DONNÉES NEURONALES (SÉPARÉES PAR MODALITÉ)")
    if active_neural is None:
        print("Non fournies. Aucune trajectoire EEG/MEG/IRMf réelle n'est simulée ici.")
    else:
        print(f"Points source-estimés : {active_neural.point_count}")
        print(f"Modalités : {dict(active_neural.modality_counts)}")
        print(f"Pondération : {active_neural.weighting_mode}")
        print(f"Fenêtre complète : {active_neural.time_start_s:.6f}–{active_neural.time_end_s:.6f} s")
        if active_neural.active_duration_gap_threshold_s is None:
            duration_label = "étendue non nulle, sans coupure de silence"
        else:
            duration_label = f"cumulée, coupure={active_neural.active_duration_gap_threshold_s:.6f} s"
        print(f"Durée active globale ({duration_label}) : {active_neural.active_duration_s:.6f} s")
        print(
            f"Résolution temporelle : "
            f"{'agrégation globale (aucun window_s)' if active_neural.window_size_s is None else f'{active_neural.window_size_s:.6f} s (origine={active_neural.window_origin_s:.6f} s)'}"
        )
        for mod in active_neural.per_modality:
            print(f"  [{mod.modality}] points={mod.point_count} | L1(|activity| poids)={mod.l1_activity_total:.6f} | durée active={mod.active_duration_s:.6f} s")
            print(
                f"    Global : V_observé={mod.observed_support_m3:.6e} m³ ({mod.observed_voxel_count} vox) | "
                f"V_actif={mod.active_support_m3:.6e} m³ ({mod.active_voxel_count} vox) | "
                f"V_eff={mod.effective_participation_m3:.6e} m³ | H={mod.entropy_nats:.4f} nats"
            )
            print(
                f"    Trajectoire : fenêtres={len(mod.windows)} | pas={len(mod.trajectory_step_distances_m)} | "
                f"longueur={mod.total_path_length_m:.6f} m | "
                f"vitesse moy={_fmt_opt(mod.mean_speed_m_per_s, '.6f', ' m/s')} | "
                f"réactivations={len(mod.reactivations)}"
            )
            for ev in mod.reactivations:
                print(
                    f"      réactivation w{ev.reference_window_index} -> w{ev.target_window_index} "
                    f"(lag={ev.lag_windows}, {_fmt_opt(ev.lag_s, '.4f', ' s')}, cos={ev.cosine_similarity:.4f})"
                )
        for ov in active_neural.intermodal_overlaps:
            print(
                f"  Co-localisation descriptive {ov.modality_a}/{ov.modality_b} : "
                f"voxels communs={ov.shared_active_voxels} | Jaccard={ov.support_jaccard:.4f} | "
                f"cosinus={ov.distribution_cosine:.4f}"
            )
        print(f"Note : {active_neural.note}")

    print("\nE. DIMENSION QUANTIQUE")
    print(f"Hypothèse : {QUANTUM_RESEARCH_HYPOTHESIS.name}")
    print(f"Statut : {QUANTUM_RESEARCH_HYPOTHESIS.status}.")
    print(f"Observable : {QUANTUM_RESEARCH_HYPOTHESIS.observable}")
    print(f"Effet prédit : {QUANTUM_RESEARCH_HYPOTHESIS.predicted_effect}")
    print(f"Condition de réfutation : {QUANTUM_RESEARCH_HYPOTHESIS.falsification_condition}")
    print("Aucun effet quantique n'est déduit des mesures EEG, MEG ou IRMf.")

    print("\nF. CRITÈRES EXPÉRIMENTAUX DE RÉFUTATION")
    for criterion in (
        "Comparer un modèle instantané/markovien à un modèle avec mémoire, à complexité contrôlée.",
        "Tester la reproductibilité des trajectoires et des volumes sur sessions et sujets indépendants.",
        "Vérifier la stabilité aux seuils, au maillage, aux méthodes de reconstruction et aux artefacts.",
        "Comparer EEG/MEG/IRMf sans additionner directement leurs unités physiques ni supposer leur indépendance.",
        "Tester si les variables de champ ajoutent une prédiction hors échantillon au-delà des variables neuronales.",
        "Rejeter l'hypothèse si l'effet disparaît sous contrôles, ne se réplique pas ou est expliqué par un modèle nul.",
    ):
        print(f"- {criterion}")

    print("\nLIMITES STRUCTURELLES")
    print("- Aucune enveloppe 3D fermée n'est calculée à partir de rayons incomplets.")
    print("- Une extension radiale est géométrique et ne prouve aucun volume extracérébral d'information.")
    print("- Les coordonnées neuronales doivent être source-estimées et spatialement co-enregistrées.")
    print("- Les sections B et C de main() restent sur example_events() (données synthétiques).")
    print("- Une même fenêtre temporelle n'aligne pas physiologiquement le délai hémodynamique BOLD sur EEG/MEG.")
    print("- Le couplage ephaptique est une possibilité biophysique, non un résultat de ce script.")
    print("- Les hypothèses quantiques exigent des observables et contrôles spécifiques.")
    print("- Les données synthétiques ne constituent pas des mesures humaines.")


# ---------------------------------------------------------------------------
# 9. Tests intégrés
# ---------------------------------------------------------------------------
class TestSpatialBridge(unittest.TestCase):
    def setUp(self):
        self.measurements = synthetic_measurements()
        self.events = example_events()

    def test_01_six_directions(self):
        self.assertEqual(len(estimate_boundaries(self.measurements, 1.5e-12)), 6)

    def test_02_boundary_radius(self):
        boundaries = {b.ray_id: b for b in estimate_boundaries(self.measurements, 1.5e-12)}
        self.assertAlmostEqual(boundaries["R1"].radius_m, .25)

    def test_03_extension_radius(self):
        b = estimate_boundaries(self.measurements, 1.5e-12)
        extensions = {p.ray_id: p for p in extend_boundary(b, 1.)}
        self.assertAlmostEqual(extensions["R1"].radius_m, 1.25)

    def test_04_origin(self):
        b = estimate_boundaries(self.measurements, 1.5e-12)
        e = extend_boundary(b, 1.)
        self.assertEqual(classify_trajectory_points(self.events, b, e)[0].classification, "origin")

    def test_05_unmatched_direction(self):
        event = MemoryEvent("diag", ((0, 0, 0), (1, 1, 1)), .5, .1)
        b = estimate_boundaries(self.measurements, 1.5e-12)
        self.assertEqual(
            classify_trajectory_points((event,), b, extend_boundary(b, 1.))[1].classification,
            "unmatched_direction",
        )

    def test_06_coordinate_conversion(self):
        converted = _scale_events_to_meters(self.events, .01)
        self.assertAlmostEqual(converted[0].endpoint[0], .02)
        self.assertAlmostEqual(converted[0].tube_radius, .002)

    def test_07_zero_probability_support(self):
        event = MemoryEvent("zero", ((0, 0, 0), (1, 0, 0)), 0., .2)
        result = audit_spatial_volumes((event,), .1)
        self.assertGreater(result.geometric_support_m3, 0.)
        self.assertEqual(result.expected_occupied_m3, 0.)

    def test_08_latent_excluded(self):
        event = MemoryEvent("latent", ((0, 0, 0), (1, 0, 0)), .8, .2, buried=True)
        self.assertEqual(audit_spatial_volumes((event,), .1).geometric_support_m3, 0.)

    def test_09_latent_included(self):
        event = MemoryEvent("latent", ((0, 0, 0), (1, 0, 0)), .8, .2, buried=True)
        self.assertGreater(audit_spatial_volumes((event,), .1, True).geometric_support_m3, 0.)

    def test_10_no_closed_envelope(self):
        result = run_bridge(self.measurements, self.events, 1.5e-12, 1., .01, .0025)
        self.assertIsNone(result.closed_envelope_volume_m3)

    def test_11_invalid_scale(self):
        with self.assertRaises(ValueError):
            _scale_events_to_meters(self.events, 0.)

    def test_12_invalid_angle(self):
        b = estimate_boundaries(self.measurements, 1.5e-12)
        with self.assertRaises(ValueError):
            classify_trajectory_points(self.events, b, extend_boundary(b, 1.), 181.)

    def test_13_neural_state_validation(self):
        with self.assertRaises(ValueError):
            NeuralStatePoint(0., "CAPTEUR", "x", (0, 0, 0), 1.)

    def test_14_neural_audit_separated_modalities(self):
        points = (
            NeuralStatePoint(0., "EEG", "s1", (0, 0, 0), 1.),
            NeuralStatePoint(.1, "MEG", "s2", (.01, 0, 0), 2.),
            NeuralStatePoint(.2, "FMRI", "r1", (0, .01, 0), 3.),
        )
        audit = audit_neural_trajectories(points, .01)
        self.assertEqual(audit.point_count, 3)
        self.assertEqual(dict(audit.modality_counts), {"EEG": 1, "FMRI": 1, "MEG": 1})
        self.assertAlmostEqual(audit.active_duration_s, 0.2)
        self.assertEqual(len(audit.per_modality), 3)
        for mod in audit.per_modality:
            self.assertAlmostEqual(mod.effective_participation_m3, 0.01 ** 3)
        self.assertEqual(len(audit.intermodal_overlaps), 3)
        self.assertTrue(all(ov.support_jaccard == 0.0 for ov in audit.intermodal_overlaps))

    def test_15_field_vector_summary(self):
        audit = audit_field_samples(((3., 4., 0.),), "B")
        self.assertAlmostEqual(audit.mean_magnitude, 5.)
        self.assertAlmostEqual(audit.rms_magnitude, 5.)
        self.assertIsNone(audit.time_start_s)

    def test_16_field_modality_rejected(self):
        with self.assertRaises(ValueError):
            audit_field_samples(((1., 0., 0.),), "Q")

    def test_17_duplicate_extension_id_rejected(self):
        b = estimate_boundaries(self.measurements, 1.5e-12)
        e = extend_boundary(b, 1.)
        with self.assertRaises(ValueError):
            classify_trajectory_points(self.events, b, tuple(e) + (e[0],))

    def test_18_neural_empty_rejected(self):
        with self.assertRaises(ValueError):
            audit_neural_trajectories((), .01)

    def test_19_neural_sampling_rate_invariance(self):
        base = (
            NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
            NeuralStatePoint(0.02, "EEG", "s2", (0.01, 0.0, 0.0), 3.0),
            NeuralStatePoint(0.1, "EEG", "s1", (0.0, 0.0, 0.0), 2.0),
        )
        duplicated = base * 5
        subdivided = (
            tuple(NeuralStatePoint(i * 0.002, "EEG", "s1", (0.0, 0.0, 0.0), 0.1) for i in range(10))
            + tuple(NeuralStatePoint(0.02 + i * 0.002, "EEG", "s2", (0.01, 0.0, 0.0), 0.3) for i in range(10))
            + tuple(NeuralStatePoint(0.1 + i * 0.002, "EEG", "s1", (0.0, 0.0, 0.0), 0.2) for i in range(10))
        )
        a_base = audit_neural_trajectories(base, 0.01, window_size_s=0.1)
        a_dup = audit_neural_trajectories(duplicated, 0.01, window_size_s=0.1)
        a_sub = audit_neural_trajectories(subdivided, 0.01, window_size_s=0.1)
        m_base, m_dup, m_sub = a_base.per_modality[0], a_dup.per_modality[0], a_sub.per_modality[0]
        self.assertAlmostEqual(m_base.effective_participation_m3, m_dup.effective_participation_m3)
        self.assertAlmostEqual(m_base.effective_participation_m3, m_sub.effective_participation_m3)
        self.assertAlmostEqual(m_base.entropy_nats, m_sub.entropy_nats)
        self.assertAlmostEqual(m_base.total_path_length_m, m_sub.total_path_length_m)
        for wb, ws in zip(m_base.windows, m_sub.windows):
            self.assertAlmostEqual(wb.effective_participation_m3, ws.effective_participation_m3)
            self.assertAlmostEqual(wb.l1_activity, ws.l1_activity)
            self.assertEqual(wb.normalized_distribution, ws.normalized_distribution)

    def test_20_neural_single_modality_full_weight(self):
        size = 0.01
        one = (NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),)
        ten = tuple(NeuralStatePoint(i * 0.01, "EEG", "s1", (0.0, 0.0, 0.0), 0.1) for i in range(10))
        m_one = audit_neural_trajectories(one, size).per_modality[0]
        m_ten = audit_neural_trajectories(ten, size).per_modality[0]
        self.assertAlmostEqual(m_one.effective_participation_m3, size ** 3)
        self.assertAlmostEqual(m_ten.effective_participation_m3, size ** 3)
        self.assertAlmostEqual(m_ten.entropy_nats, 0.0)

    def test_21_neural_signed_activity_and_negative_time(self):
        points = (
            NeuralStatePoint(-0.2, "EEG", " s1 ", (0.0, 0.0, 0.0), -1.5),
            NeuralStatePoint(0.0, " eeg ", "s1", (0.01, 0.0, 0.0), 1.5),
        )
        self.assertEqual(points[0].feature_id, "s1")
        self.assertEqual(points[1].modality, "EEG")
        audit = audit_neural_trajectories(points, 0.01)
        mod = audit.per_modality[0]
        self.assertAlmostEqual(audit.time_start_s, -0.2)
        self.assertAlmostEqual(audit.time_end_s, 0.0)
        self.assertAlmostEqual(audit.active_duration_s, 0.2)
        self.assertAlmostEqual(mod.l1_activity_total, 3.0)
        self.assertAlmostEqual(mod.effective_participation_m3, 2.0 * (0.01 ** 3))

    def test_22_neural_active_duration_max_gap(self):
        points = (
            NeuralStatePoint(-0.2, "EEG", "s1", (0.0, 0.0, 0.0), 0.0),
            NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
            NeuralStatePoint(0.1, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
            NeuralStatePoint(5.0, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
            NeuralStatePoint(5.1, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
            NeuralStatePoint(5.5, "EEG", "s1", (0.0, 0.0, 0.0), 0.0),
        )
        span = audit_neural_trajectories(points, 0.01)
        gapped = audit_neural_trajectories(points, 0.01, max_gap_s=0.5)
        self.assertAlmostEqual(span.active_duration_s, 5.1)
        self.assertAlmostEqual(gapped.active_duration_s, 0.2)
        self.assertAlmostEqual(gapped.active_duration_gap_threshold_s, 0.5)

    def test_23_load_neural_states_csv_valid_and_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = Path(tmp) / "valid.csv"
            valid.write_text(
                "time_s,modality,feature_id,x_m,y_m,z_m,activity\n"
                "0.1, fMRI , r1 ,0,0,0,2.0\n"
                "-0.2,EEG, s1 ,0,0,0,-1.5\n",
                encoding="utf-8-sig",
                newline="",
            )
            loaded = load_neural_states_csv(valid)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].time_s, -0.2)
            self.assertEqual(loaded[0].activity, -1.5)
            self.assertEqual(loaded[1].modality, "FMRI")

            truncated = Path(tmp) / "truncated.csv"
            truncated.write_text(
                "time_s,modality,feature_id,x_m,y_m,z_m,activity\n"
                "0.0,EEG,s1\n",
                encoding="utf-8-sig",
                newline="",
            )
            with self.assertRaises(ValueError):
                load_neural_states_csv(truncated)

            overflow = Path(tmp) / "overflow.csv"
            overflow.write_text(
                "time_s,modality,feature_id,x_m,y_m,z_m,activity\n"
                "0.0,EEG,s1,0,0,0,1.0,extra\n",
                encoding="utf-8-sig",
                newline="",
            )
            with self.assertRaises(ValueError):
                load_neural_states_csv(overflow)

    def test_24_duplicate_boundary_id_and_short_extension_rejected(self):
        b1 = SimpleNamespace(ray_id="R1", threshold_t=1.5e-12, radius_m=0.25, x_m=0.25, y_m=0.0, z_m=0.0)
        b_zero = SimpleNamespace(ray_id="R0", threshold_t=1.5e-12, radius_m=0.25, x_m=0.0, y_m=0.0, z_m=0.0)
        e1 = SimpleNamespace(ray_id="R1", radius_m=1.25)
        e_short = SimpleNamespace(ray_id="R1", radius_m=0.20)
        e0 = SimpleNamespace(ray_id="R0", radius_m=0.50)
        with self.assertRaises(ValueError):
            classify_trajectory_points(self.events, (b1, b1), (e1,))
        with self.assertRaises(ValueError):
            classify_trajectory_points(self.events, (b1,), (e_short,))
        with self.assertRaises(ValueError):
            classify_trajectory_points(self.events, (b_zero,), (e0,))

    def test_25_field_vector_validation_and_case(self):
        audit = audit_field_samples(((3., 4., 0.),), " e ")
        self.assertEqual(audit.modality, "E")
        self.assertAlmostEqual(audit.mean_magnitude, 5.)
        for bad_vectors in (((1., 2.),), ((1., 2., 3., 4.),), ((float("nan"), 0., 0.),), ("123",)):
            with self.assertRaises(ValueError):
                audit_field_samples(bad_vectors, "B")

    def test_26_load_field_vectors_csv_and_bridge_wiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            field_path = Path(tmp) / "field.csv"
            field_path.write_text("x,y,z\n3,4,0\n0,0,0\n", encoding="utf-8-sig", newline="")
            field = audit_field_samples(load_field_vectors_csv(field_path), "b")
        neural = audit_neural_trajectories(
            (
                NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), -1.0),
                NeuralStatePoint(0.2, "EEG", "s1", (0.01, 0.0, 0.0), 1.0),
            ),
            0.01,
        )
        audit = run_bridge(
            self.measurements, self.events, 1.5e-12, 1.0, 0.01, 0.0025,
            neural=neural, field=field,
        )
        self.assertIs(audit.neural, neural)
        self.assertIs(audit.field, field)
        self.assertAlmostEqual(audit.field.mean_magnitude, 2.5)
        self.assertAlmostEqual(audit.field.peak_magnitude, 5.0)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            print_report(audit)
        report = buffer.getvalue()
        self.assertIn("Durée active", report)
        self.assertIn("2.500e+00 T", report)
        self.assertIn("aucune fusion probabiliste", report)
        self.assertIn("Condition de réfutation", report)

    def test_27_neural_windowed_trajectory_and_reactivation(self):
        points = (
            NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
            NeuralStatePoint(0.1, "EEG", "s2", (0.01, 0.0, 0.0), 1.0),
            NeuralStatePoint(0.2, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
            NeuralStatePoint(0.3, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
        )
        audit = audit_neural_trajectories(
            points, 0.01, window_size_s=0.1,
            reactivation_similarity_threshold=0.8,
            min_reactivation_lag_windows=2,
        )
        mod = audit.per_modality[0]
        self.assertEqual(len(mod.windows), 4)
        self.assertAlmostEqual(mod.total_path_length_m, 0.02)
        self.assertAlmostEqual(mod.mean_speed_m_per_s, 0.02 / 0.3)
        self.assertEqual(len(mod.reactivations), 1)
        self.assertEqual(mod.reactivations[0].reference_window_index, 0)
        self.assertEqual(mod.reactivations[0].target_window_index, 2)
        self.assertAlmostEqual(mod.reactivations[0].cosine_similarity, 1.0)

    def test_28_field_temporal_dynamics_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            timed_path = Path(tmp) / "timed_field.csv"
            timed_path.write_text(
                "time_s,x,y,z\n"
                "0.0,1,0,0\n"
                "0.5,0,1,0\n"
                "0.5,0,1,0\n"
                "1.0,-1,0,0\n"
                "1.5,0,-1,0\n",
                encoding="utf-8-sig",
                newline="",
            )
            samples = load_field_vectors_csv(timed_path)
        self.assertIsInstance(samples[0], FieldSample)
        audit = audit_field_samples(samples, "E")
        self.assertEqual(audit.duplicate_timestamp_count, 1)
        self.assertAlmostEqual(audit.mean_magnitude, 1.0)
        self.assertAlmostEqual(audit.rms_magnitude, 1.0)
        self.assertAlmostEqual(audit.mean_abs_dmag_dt, 0.0)
        self.assertAlmostEqual(audit.mean_vector_rate, math.sqrt(2.0) / 0.5)
        self.assertAlmostEqual(audit.directional_resultant_length, 0.2)

    def test_29_field_neural_coupling_and_null_test(self):
        f_seq = (
            0.1, 0.9, 0.2, 0.8, 0.3, 0.1, 1.0, 0.4, 0.2, 0.9,
            0.1, 0.7, 0.8, 0.2, 0.6, 0.1, 0.95, 0.3, 0.75, 0.15,
            0.85, 0.25, 0.9, 0.1, 0.65,
        )
        y = [0.5]
        for w in range(1, len(f_seq)):
            y.append(0.2 * y[-1] + 2.5 * f_seq[w - 1] + 0.1)
        field_samples = tuple(
            FieldSample(w * 0.1, (val * 1e-12, 0.0, 0.0)) for w, val in enumerate(f_seq)
        )
        neural_points = tuple(
            NeuralStatePoint(w * 0.1, "EEG", "s1", (0.0, 0.0, 0.0), amp)
            for w, amp in enumerate(y)
        )
        neural = audit_neural_trajectories(neural_points, 0.01, window_size_s=0.1, window_origin_s=0.0)
        couplings = audit_field_neural_coupling(
            field_samples, "B", neural, target_metric="l1_activity", max_lag_windows=2,
        )
        c = couplings[0]
        self.assertEqual(c.status, "ok")
        self.assertEqual(c.shared_window_count, 25)
        self.assertGreater(c.delta_mse, 0.0)
        self.assertGreater(c.delta_r2_oos, 0.99)
        self.assertLess(c.circular_shift_p_value, 0.05)

        const_field = tuple(FieldSample(w * 0.1, (1e-12, 0.0, 0.0)) for w in range(len(f_seq)))
        c_const = audit_field_neural_coupling(
            const_field, "B", neural, target_metric="l1_activity",
        )[0]
        self.assertNotEqual(c_const.status, "ok")

    def test_30_intermodal_overlap_and_no_union(self):
        points = (
            NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), 1.0),
            NeuralStatePoint(0.0, "EEG", "s2", (0.01, 0.0, 0.0), 1.0),
            NeuralStatePoint(0.0, "MEG", "m1", (0.0, 0.0, 0.0), 5.0),
        )
        audit = audit_neural_trajectories(points, 0.01)
        self.assertFalse(hasattr(audit, "expected_participation_m3"))
        self.assertEqual(len(audit.intermodal_overlaps), 1)
        ov = audit.intermodal_overlaps[0]
        self.assertEqual(ov.shared_active_voxels, 1)
        self.assertAlmostEqual(ov.support_jaccard, 0.5)
        self.assertAlmostEqual(ov.distribution_cosine, 1.0 / math.sqrt(2.0))

    def test_31_observed_vs_active_and_time_weighting(self):
        points = (
            NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), 0.0, duration_s=0.1),
            NeuralStatePoint(0.0, "EEG", "s2", (0.01, 0.0, 0.0), 1.0, duration_s=0.1),
            NeuralStatePoint(0.1, "EEG", "s2", (0.01, 0.0, 0.0), 1.0, duration_s=0.1),
            NeuralStatePoint(0.0, "EEG", "s3", (0.02, 0.0, 0.0), 1.0, duration_s=0.2),
        )
        audit_tw = audit_neural_trajectories(points, 0.01, weighting_mode="time_weighted")
        mod = audit_tw.per_modality[0]
        self.assertEqual(mod.observed_voxel_count, 3)
        self.assertEqual(mod.active_voxel_count, 2)
        self.assertAlmostEqual(mod.l1_activity_total, 0.4)
        self.assertAlmostEqual(mod.effective_participation_m3, 2.0 * (0.01 ** 3))

        with tempfile.TemporaryDirectory() as tmp:
            spatial_field = Path(tmp) / "spatial_field.csv"
            spatial_field.write_text(
                "time_s,position_x_m,position_y_m,position_z_m,x,y,z\n"
                "0.0,0.01,0.02,0.03,1,0,0\n"
                "0.1,0.04,0.02,0.03,0,1,0\n",
                encoding="utf-8-sig",
                newline="",
            )
            samples = load_field_vectors_csv(spatial_field)
        f_audit = audit_field_samples(samples, "E")
        self.assertTrue(f_audit.has_spatial_positions)
        self.assertEqual(f_audit.unique_position_count, 2)

    def test_32_time_weighted_requires_explicit_duration(self):
        missing_duration = (
            NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), 2.0, duration_s=0.25),
            NeuralStatePoint(0.25, "EEG", "s2", (0.01, 0.0, 0.0), 1.0),
        )
        with self.assertRaises(ValueError) as ctx:
            audit_neural_trajectories(missing_duration, 0.01, weighting_mode="time_weighted")
        msg = str(ctx.exception).lower()
        self.assertIn("explicite", msg)
        self.assertIn("duration_s", msg)
        self.assertIn("s2", str(ctx.exception))

        explicit = (NeuralStatePoint(0.0, "EEG", "s1", (0.0, 0.0, 0.0), -2.0, duration_s=0.25),)
        self.assertAlmostEqual(_compute_sample_weights(explicit, "time_weighted")[0], 0.5)
        audit_tw = audit_neural_trajectories(explicit, 0.01, weighting_mode="time_weighted")
        self.assertAlmostEqual(audit_tw.per_modality[0].l1_activity_total, 0.5)

        audit_sa = audit_neural_trajectories(missing_duration, 0.01, weighting_mode="sum_abs")
        self.assertAlmostEqual(audit_sa.per_modality[0].l1_activity_total, 3.0)
        self.assertEqual(_compute_sample_weights(missing_duration, "sum_abs"), [2.0, 1.0])


# ---------------------------------------------------------------------------
# 10. Interface en ligne de commande
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Audit BIOFIELD spatio-temporel et électro-biomagnétique.")
    parser.add_argument("--csv", help="CSV des mesures magnétiques (format du module biofield_magnetic_boundary).")
    parser.add_argument("--neural-csv", help="CSV de trajectoires source-estimées EEG/MEG/IRMf.")
    parser.add_argument("--field-csv", help="CSV de vecteurs de champ calibrés (x,y,z ou time_s,x,y,z [+ position_x_m,y_m,z_m]).")
    parser.add_argument("--field-modality", choices=("E", "B", "e", "b"), help="Modalité du CSV de champ : E (V/m) ou B (T).")
    parser.add_argument("--weighting-mode", choices=tuple(sorted(VALID_WEIGHTING_MODES)), default="sum_abs", help="sum_abs (caractéristiques agrégées) ou time_weighted (w_i = |a_i|*dt_i).")
    parser.add_argument("--window-s", type=float, default=None, help="Largeur de fenêtre temporelle (s) pour V(t), réactivations et couplage.")
    parser.add_argument("--window-origin-s", type=float, default=None, help="Origine temporelle (s) partagée entre modalités et champ.")
    parser.add_argument("--max-gap-s", type=float, default=None, help="Seuil maximal (s) entre deux instants non nuls pour cumuler active_duration_s.")
    parser.add_argument("--reactivation-threshold", type=float, default=0.8)
    parser.add_argument("--min-reactivation-lag-windows", type=int, default=2)
    parser.add_argument("--max-lag-windows", type=int, default=2)
    parser.add_argument("--coupling-target", choices=tuple(sorted(VALID_COUPLING_TARGETS)), default="effective_participation_m3")
    parser.add_argument("--min-transitions", type=int, default=8)
    parser.add_argument("--threshold-t", type=float, default=1.5e-12)
    parser.add_argument("--extension-m", type=float, default=1.0)
    parser.add_argument("--coordinate-scale-m", type=float, required=True, help="Mètres par unité des coordonnées des événements mémoriels.")
    parser.add_argument("--voxel-size-m", type=float, default=.0025)
    parser.add_argument("--angular-tolerance-deg", type=float, default=5.)
    parser.add_argument("--include-latent", action="store_true")
    args = parser.parse_args()

    if args.field_csv and not args.field_modality:
        parser.error("--field-modality est requis avec --field-csv (E ou B).")
    if args.field_modality and not args.field_csv:
        parser.error("--field-csv est requis avec --field-modality.")

    measurements = load_measurements_csv(args.csv) if args.csv else synthetic_measurements()
    events = example_events()

    neural_points = load_neural_states_csv(args.neural_csv) if args.neural_csv else None
    raw_field = load_field_vectors_csv(args.field_csv) if args.field_csv else None
    timed_field = (
        raw_field if (raw_field is not None and isinstance(raw_field[0], FieldSample)) else None
    )

    origin = args.window_origin_s
    if origin is None and neural_points is not None:
        origin = min(p.time_s for p in neural_points)
        if timed_field is not None:
            origin = min(origin, min(s.time_s for s in timed_field))

    neural = (
        audit_neural_trajectories(
            neural_points,
            args.voxel_size_m,
            max_gap_s=args.max_gap_s,
            window_size_s=args.window_s,
            window_origin_s=origin,
            reactivation_similarity_threshold=args.reactivation_threshold,
            min_reactivation_lag_windows=args.min_reactivation_lag_windows,
            weighting_mode=args.weighting_mode,
        )
        if neural_points is not None
        else None
    )
    field = (
        audit_field_samples(raw_field, args.field_modality)
        if raw_field is not None
        else None
    )
    couplings = (
        audit_field_neural_coupling(
            timed_field,
            args.field_modality,
            neural,
            target_metric=args.coupling_target,
            max_lag_windows=args.max_lag_windows,
            min_transitions=args.min_transitions,
        )
        if (timed_field is not None and neural is not None and args.window_s is not None)
        else ()
    )

    audit = run_bridge(
        measurements, events, args.threshold_t, args.extension_m,
        args.coordinate_scale_m, args.voxel_size_m,
        args.angular_tolerance_deg, args.include_latent,
        neural=neural, field=field, couplings=couplings,
    )
    print_report(audit)


if __name__ == "__main__":
    main()
