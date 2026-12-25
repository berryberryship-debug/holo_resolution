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
2. champs électriques/magnétiques et leur dynamique ;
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
- La mécanique quantique est le cadre microscopique de la matière. Sa présence
  générale ne démontre pas un mécanisme quantique fonctionnel de la mémoire.
  Aucun effet quantique n'est calculé ou inféré ici.
- Les coordonnées des points neuronaux doivent provenir d'une reconstruction
  de sources / d'un espace anatomique documenté. Les coordonnées des capteurs
  EEG/MEG ne sont pas des coordonnées de neurones.
- L'IRMf est une mesure indirecte liée au couplage neurovasculaire ; ses valeurs
  ne sont pas directement interchangeables avec EEG/MEG.
- Les données synthétiques servent uniquement aux tests logiciels.

Dépendances locales conservées
------------------------------
    biofield_magnetic_boundary.py
    biofield_memory_trajectories.py

CSV neuronal optionnel
----------------------
Colonnes requises :
    time_s, modality, feature_id, x_m, y_m, z_m, activity
modalities autorisées : EEG, MEG, fMRI
Les coordonnées doivent représenter des sources / régions / voxels dans un
même référentiel spatial documenté, et non les positions de capteurs brutes.
"""
from __future__ import annotations

import argparse
import csv
import math
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

from biofield_magnetic_boundary import (
    MagneticMeasurement, MagneticBoundaryPoint, ExtendedBoundaryPoint,
    estimate_boundaries, extend_boundary, load_measurements_csv, synthetic_ray,
)
from biofield_memory_trajectories import (
    MemoryEvent, VolumeAudit, example_events, reconstruct_volume,
    _candidate_voxels,
)

Point3 = tuple[float, float, float]
VALID_MODALITIES = {"EEG", "MEG", "FMRI"}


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

    def __post_init__(self) -> None:
        modality = self.modality.upper()
        if modality not in VALID_MODALITIES:
            raise ValueError("modality doit être EEG, MEG ou fMRI.")
        object.__setattr__(self, "modality", modality)
        if not math.isfinite(float(self.time_s)) or self.time_s < 0:
            raise ValueError("time_s doit être fini et positif ou nul.")
        if not self.feature_id.strip():
            raise ValueError("feature_id ne peut pas être vide.")
        if len(self.position_m) != 3 or not all(
            math.isfinite(float(v)) for v in self.position_m
        ):
            raise ValueError("position_m doit contenir trois valeurs finies.")
        object.__setattr__(self, "position_m", tuple(float(v) for v in self.position_m))
        value = float(self.activity)
        if not math.isfinite(value) or value < 0:
            raise ValueError("activity doit être finie et positive ou nulle.")
        object.__setattr__(self, "activity", value)


@dataclass(frozen=True)
class NeuralTrajectoryAudit:
    point_count: int
    modality_counts: tuple[tuple[str, int], ...]
    time_start_s: float | None
    time_end_s: float | None
    active_duration_s: float
    spatial_support_m3: float
    expected_participation_m3: float
    effective_participation_m3: float
    normalization_by_modality: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class FieldDynamicsAudit:
    sample_count: int
    modality: str
    mean_magnitude: float
    peak_magnitude: float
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


# ---------------------------------------------------------------------------
# 2. Validation, géométrie et conversions
# ---------------------------------------------------------------------------
def _positive_finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} doit être fini et strictement positif.")
    return value


def _angle_between(a: Point3, b: Point3) -> float:
    na = math.sqrt(sum(v * v for v in a))
    nb = math.sqrt(sum(v * v for v in b))
    if na == 0 or nb == 0:
        raise ValueError("Une direction nulle ne définit pas d'angle.")
    cosine = sum(a[i] * b[i] for i in range(3)) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _scale_events_to_meters(
    events: Sequence[MemoryEvent], coordinate_scale_m: float,
) -> tuple[MemoryEvent, ...]:
    scale = _positive_finite(coordinate_scale_m, "coordinate_scale_m")
    return tuple(replace(
        event,
        trajectory=tuple(tuple(c * scale for c in point) for point in event.trajectory),
        tube_radius=event.tube_radius * scale,
    ) for event in events)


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
    tolerance = float(angular_tolerance_deg)
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 180:
        raise ValueError("angular_tolerance_deg doit être dans [0, 180].")
    if not boundaries:
        raise ValueError("Aucune frontière magnétique fournie.")
    ext_by_id = {p.ray_id: p for p in extensions}
    if len(ext_by_id) != len(extensions):
        raise ValueError("Identifiants de rayons dupliqués dans les extensions.")
    if any(p.ray_id not in ext_by_id for p in boundaries):
        raise ValueError("Une frontière ne possède pas d'extension correspondante.")
    results: list[PointClassification] = []
    usable = [b for b in boundaries if b.radius_m > 0]
    for event in events:
        for index, point in enumerate(event.trajectory):
            radius = math.sqrt(sum(v * v for v in point))
            if radius == 0:
                results.append(PointClassification(event.event_id, index, 0., None, None, "origin"))
                continue
            if not usable:
                results.append(PointClassification(event.event_id, index, radius, None, None, "unmatched_direction"))
                continue
            angle, nearest = min(
                ((_angle_between(point, (b.x_m, b.y_m, b.z_m)), b) for b in usable),
                key=lambda pair: pair[0],
            )
            if angle > tolerance:
                status, ray_id = "unmatched_direction", None
            elif radius <= nearest.radius_m:
                status, ray_id = "within_magnetic_boundary", nearest.ray_id
            elif radius <= ext_by_id[nearest.ray_id].radius_m:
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
    geometric_voxels: set[tuple[int, int, int]] = set()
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
# 5. EEG / MEG / IRMf : trajectoires d'états neuronaux source-estimées
# ---------------------------------------------------------------------------
def load_neural_states_csv(path: str | Path) -> tuple[NeuralStatePoint, ...]:
    required = {"time_s", "modality", "feature_id", "x_m", "y_m", "z_m", "activity"}
    points: list[NeuralStatePoint] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("CSV neuronal sans en-tête.")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError("Colonnes neuronales manquantes : " + ", ".join(sorted(missing)))
        for line, row in enumerate(reader, start=2):
            try:
                points.append(NeuralStatePoint(
                    time_s=float(row["time_s"]), modality=row["modality"],
                    feature_id=row["feature_id"],
                    position_m=(float(row["x_m"]), float(row["y_m"]), float(row["z_m"])),
                    activity=float(row["activity"]),
                ))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Erreur CSV neuronal ligne {line}: {error}") from error
    if not points:
        raise ValueError("Le CSV neuronal ne contient aucun point.")
    return tuple(sorted(points, key=lambda p: (p.time_s, p.modality, p.feature_id)))


def audit_neural_trajectories(
    points: Sequence[NeuralStatePoint], voxel_size_m: float,
) -> NeuralTrajectoryAudit:
    size = _positive_finite(voxel_size_m, "voxel_size_m")
    if not points:
        raise ValueError("Aucun point neuronal fourni.")
    # Normalisation L1 indépendante par modalité : les unités natives ne sont
    # jamais additionnées directement. Les poids normalisés servent à une
    # description de participation, pas à une fusion biophysique validée.
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for p in points:
        totals[p.modality] = totals.get(p.modality, 0.) + p.activity
        counts[p.modality] = counts.get(p.modality, 0) + 1
    normalized: list[tuple[NeuralStatePoint, float]] = []
    for p in points:
        total = totals[p.modality]
        weight = p.activity / total if total > 0 else 0.
        normalized.append((p, weight))
    contribution: dict[tuple[int, int, int], float] = {}
    non_occupation: dict[tuple[int, int, int], float] = {}
    support: set[tuple[int, int, int]] = set()
    for p, weight in normalized:
        voxel = tuple(math.floor(c / size) for c in p.position_m)
        support.add(voxel)
        # Le poids est une contribution descriptive bornée par 1/3.
        # L'union probabiliste ci-dessous est un proxy de participation,
        # pas une probabilité physiologique calibrée.
        q = weight / len(VALID_MODALITIES)
        contribution[voxel] = contribution.get(voxel, 0.) + q
        non_occupation[voxel] = non_occupation.get(voxel, 1.) * (1. - q)
    occupancy = {voxel: 1. - value for voxel, value in non_occupation.items()}
    total_weight = sum(contribution.values())
    if total_weight > 0:
        probs = [value / total_weight for value in contribution.values()]
        concentration = sum(value * value for value in probs)
        effective = size ** 3 / concentration if concentration > 0 else 0.
        expected = sum(occupancy.values()) * size ** 3
    else:
        effective = expected = 0.
    times = [p.time_s for p in points]
    return NeuralTrajectoryAudit(
        point_count=len(points), modality_counts=tuple(sorted(counts.items())),
        time_start_s=min(times), time_end_s=max(times),
        active_duration_s=max(times) - min(times),
        spatial_support_m3=len(support) * size ** 3,
        expected_participation_m3=expected,
        effective_participation_m3=effective,
        normalization_by_modality=tuple(sorted(totals.items())),
    )


def audit_field_samples(
    vectors: Sequence[tuple[float, float, float]], modality: str,
) -> FieldDynamicsAudit:
    """Résumé de vecteurs E ou B déjà calibrés ; pas une inférence mémorielle."""
    if modality not in {"E", "B"}:
        raise ValueError("modality doit être E (V/m) ou B (T).")
    if not vectors:
        raise ValueError("Aucun vecteur de champ fourni.")
    magnitudes = [math.sqrt(sum(float(c) ** 2 for c in v)) for v in vectors]
    if not all(math.isfinite(v) for v in magnitudes):
        raise ValueError("Les vecteurs de champ doivent être finis.")
    return FieldDynamicsAudit(
        sample_count=len(vectors), modality=modality,
        mean_magnitude=sum(magnitudes) / len(magnitudes),
        peak_magnitude=max(magnitudes),
        note="Mesure/résumé du champ ; aucune frontière biologique ni mémoire n'en découle.",
    )


# Hypothèse inscrite comme programme testable, non comme résultat.
QUANTUM_RESEARCH_HYPOTHESIS = QuantumHypothesis(
    name="Mécanisme quantique fonctionnel dans la dynamique mémorielle",
    observable="Observable quantique défini indépendamment et mesurable avec contrôle des artefacts",
    predicted_effect="Effet reproductible, spécifique et supérieur aux modèles classiques de référence",
    falsification_condition="Absence d'effet robuste, effet expliqué par un modèle classique, ou perte sous contrôles expérimentaux",
)


# ---------------------------------------------------------------------------
# 6. Pont magnétique / mémoriel historique conservé
# ---------------------------------------------------------------------------
def run_bridge(
    measurements: Iterable[MagneticMeasurement], events: Sequence[MemoryEvent],
    threshold_t: float, extension_m: float, coordinate_scale_m: float,
    voxel_size_m: float, angular_tolerance_deg: float = 5.0,
    include_latent: bool = False,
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
    )


# ---------------------------------------------------------------------------
# 7. Rapport et critères de falsifiabilité
# ---------------------------------------------------------------------------
def print_report(audit: BridgeAudit, neural: NeuralTrajectoryAudit | None = None) -> None:
    print("=" * 78)
    print("BIOFIELD MODEL — AUDIT SPATIO-TEMPOREL ET ÉLECTRO-BIOMAGNÉTIQUE")
    print("=" * 78)
    print("\nA. FRONTIÈRES MAGNÉTIQUES OPÉRATIONNELLES")
    ext = {p.ray_id: p for p in audit.extended_points}
    for b in audit.boundary_points:
        print(f"{b.ray_id}: seuil={b.threshold_t:.3e} T | rayon={b.radius_m:.6f} m | extension géométrique={ext[b.ray_id].radius_m:.6f} m")
    print("Interprétation : seuil de mesure, non frontière biologique démontrée de la mémoire.")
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
    print("\nD. DONNÉES NEURONALES")
    if neural is None:
        print("Non fournies. Aucune trajectoire EEG/MEG/IRMf réelle n'est simulée ici.")
    else:
        print(f"Points source-estimés : {neural.point_count}")
        print(f"Modalités : {dict(neural.modality_counts)}")
        print(f"Fenêtre : {neural.time_start_s:.6f}–{neural.time_end_s:.6f} s")
        print(f"Support spatial : {neural.spatial_support_m3:.9e} m³")
        print(f"Participation attendue : {neural.expected_participation_m3:.9e} m³")
        print(f"Participation effective : {neural.effective_participation_m3:.9e} m³")
        print("Attention : normalisation descriptive par modalité, pas fusion des unités natives.")
    print("\nE. DIMENSION QUANTIQUE")
    print(f"Statut : {QUANTUM_RESEARCH_HYPOTHESIS.status}.")
    print("Aucun effet quantique n'est déduit des mesures EEG, MEG ou IRMf.")
    print("\nF. CRITÈRES EXPÉRIMENTAUX DE RÉFUTATION")
    for criterion in (
        "Comparer un modèle instantané/markovien à un modèle avec mémoire, à complexité contrôlée.",
        "Tester la reproductibilité des trajectoires et des volumes sur sessions et sujets indépendants.",
        "Vérifier la stabilité aux seuils, au maillage, aux méthodes de reconstruction et aux artefacts.",
        "Comparer EEG/MEG/IRMf sans additionner directement leurs unités physiques.",
        "Tester si les variables de champ ajoutent une prédiction hors échantillon au-delà des variables neuronales.",
        "Rejeter l'hypothèse si l'effet disparaît sous contrôles, ne se réplique pas ou est expliqué par un modèle nul.",
    ):
        print(f"- {criterion}")
    print("\nLIMITES STRUCTURELLES")
    print("- Aucune enveloppe 3D fermée n'est calculée à partir de rayons incomplets.")
    print("- Une extension radiale est géométrique et ne prouve aucun volume extracérébral d'information.")
    print("- Les coordonnées neuronales doivent être source-estimées et spatialement co-enregistrées.")
    print("- Le couplage ephaptique est une possibilité biophysique, non un résultat de ce script.")
    print("- Les hypothèses quantiques exigent des observables et contrôles spécifiques.")
    print("- Les données synthétiques ne constituent pas des mesures humaines.")


# ---------------------------------------------------------------------------
# 8. Tests intégrés
# ---------------------------------------------------------------------------
class TestSpatialBridge(unittest.TestCase):
    def setUp(self):
        self.measurements = synthetic_measurements()
        self.events = example_events()

    def test_01_six_directions(self):
        self.assertEqual(len(estimate_boundaries(self.measurements, 1.5e-12)), 6)

    def test_02_boundary_radius(self):
        self.assertAlmostEqual(estimate_boundaries(self.measurements, 1.5e-12)[0].radius_m, .25)

    def test_03_extension_radius(self):
        b = estimate_boundaries(self.measurements, 1.5e-12)
        self.assertAlmostEqual(extend_boundary(b, 1.)[0].radius_m, 1.25)

    def test_04_origin(self):
        b = estimate_boundaries(self.measurements, 1.5e-12)
        e = extend_boundary(b, 1.)
        self.assertEqual(classify_trajectory_points(self.events, b, e)[0].classification, "origin")

    def test_05_unmatched_direction(self):
        event = MemoryEvent("diag", ((0, 0, 0), (1, 1, 1)), .5, .1)
        b = estimate_boundaries(self.measurements, 1.5e-12)
        self.assertEqual(classify_trajectory_points((event,), b, extend_boundary(b, 1.))[1].classification, "unmatched_direction")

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

    def test_14_neural_audit(self):
        points = (
            NeuralStatePoint(0., "EEG", "s1", (0, 0, 0), 1.),
            NeuralStatePoint(.1, "MEG", "s2", (.01, 0, 0), 2.),
            NeuralStatePoint(.2, "FMRI", "r1", (0, .01, 0), 3.),
        )
        audit = audit_neural_trajectories(points, .01)
        self.assertEqual(audit.point_count, 3)
        self.assertEqual(dict(audit.modality_counts), {"EEG": 1, "FMRI": 1, "MEG": 1})
        self.assertGreater(audit.spatial_support_m3, 0.)

    def test_15_field_vector_summary(self):
        audit = audit_field_samples(((3., 4., 0.),), "B")
        self.assertAlmostEqual(audit.mean_magnitude, 5.)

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


# ---------------------------------------------------------------------------
# 9. Interface en ligne de commande
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Audit BIOFIELD spatio-temporel et électro-biomagnétique.")
    parser.add_argument("--csv", help="CSV des mesures magnétiques (format du module biofield_magnetic_boundary).")
    parser.add_argument("--neural-csv", help="CSV de trajectoires source-estimées EEG/MEG/IRMf.")
    parser.add_argument("--threshold-t", type=float, default=1.5e-12)
    parser.add_argument("--extension-m", type=float, default=1.0)
    parser.add_argument("--coordinate-scale-m", type=float, required=True, help="Mètres par unité des coordonnées des événements mémoriels.")
    parser.add_argument("--voxel-size-m", type=float, default=.0025)
    parser.add_argument("--angular-tolerance-deg", type=float, default=5.)
    parser.add_argument("--include-latent", action="store_true")
    args = parser.parse_args()

    measurements = load_measurements_csv(args.csv) if args.csv else synthetic_measurements()
    events = example_events()
    audit = run_bridge(measurements, events, args.threshold_t, args.extension_m,
                       args.coordinate_scale_m, args.voxel_size_m,
                       args.angular_tolerance_deg, args.include_latent)
    neural = None
    if args.neural_csv:
        neural = audit_neural_trajectories(load_neural_states_csv(args.neural_csv), args.voxel_size_m)
    print_report(audit, neural)


if __name__ == "__main__":
    main()
