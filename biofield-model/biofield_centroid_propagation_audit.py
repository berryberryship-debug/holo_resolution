#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — AUDIT DE DÉRIVE DE CENTROÏDE ET CONTINUITÉ DE PROPAGATION

Auteur : Xioranne Lessard — Axiomes Base Labs
Statut : module d'audit numérique isolé, non intégré au script maître.

Objet
-----
Distinguer rigoureusement deux grandeurs cinématiques :
1. centroid_drift_speed_m_per_s :
   Vitesse apparente de déplacement géométrique du barycentre de l'activité.
   Un saut entre deux réseaux corticaux disjoints (ex. occipital -> frontal)
   produit une dérive géométrique non nulle sans déplacement physique continu.
2. propagation_speed_m_per_s :
   Vitesse estimée d'un front d'onde ou de conduction continue dans le tissu,
   calculée UNIQUEMENT si la continuité spatio-temporelle entre supports
   actifs successifs est formellement établie (adjacence ou chevauchement).
   Dans le cas contraire, cette valeur reste strictement à None.
"""
from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from typing import Sequence

Point3 = tuple[float, float, float]
Voxel3 = tuple[int, int, int]


# ---------------------------------------------------------------------------
# 1. Structures de données
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpatialWindowSupport:
    """Support voxelisé et centroïde pondéré d'une fenêtre temporelle."""
    window_index: int
    t_start_s: float
    t_end_s: float
    active_voxels: frozenset[Voxel3]
    centroid_m: Point3 | None


@dataclass(frozen=True)
class TransitionStepAudit:
    """Analyse cinématique et topologique d'une transition entre deux fenêtres."""
    from_window_index: int
    to_window_index: int
    dt_s: float
    centroid_distance_m: float
    centroid_drift_speed_m_per_s: float
    is_spatially_continuous: bool
    intersection_voxel_count: int
    min_voxel_chebyshev_distance: int | None
    propagation_speed_m_per_s: float | None
    classification: str
    note: str


@dataclass(frozen=True)
class CentroidPropagationAudit:
    """Rapport consolidé de la cinématique et de la continuité spatiale."""
    window_count: int
    step_count: int
    total_duration_s: float
    total_centroid_drift_length_m: float
    centroid_drift_speed_m_per_s: float | None
    continuous_step_count: int
    disjoint_step_count: int
    continuous_propagation_length_m: float
    continuous_propagation_duration_s: float
    propagation_speed_m_per_s: float | None
    transitions: tuple[TransitionStepAudit, ...]
    verdict: str
    note: str


# ---------------------------------------------------------------------------
# 2. Fonctions d'analyse topologique et cinématique
# ---------------------------------------------------------------------------
def _chebyshev_voxel_distance(v1: Voxel3, v2: Voxel3) -> int:
    """Distance de Tchebychev (norme L_infini) sur la grille entière."""
    return max(abs(v1[0] - v2[0]), abs(v1[1] - v2[1]), abs(v1[2] - v2[2]))


def _min_set_voxel_distance(set_a: frozenset[Voxel3], set_b: frozenset[Voxel3]) -> int:
    """Distance minimale de Tchebychev entre deux ensembles de voxels."""
    if not set_a or not set_b:
        raise ValueError("Les ensembles de voxels ne peuvent pas être vides.")
    if not set_a.isdisjoint(set_b):
        return 0
    # Optimisation : balayer le plus petit ensemble
    source, target = (set_a, set_b) if len(set_a) <= len(set_b) else (set_b, set_a)
    min_dist = math.inf
    for va in source:
        for vb in target:
            d = _chebyshev_voxel_distance(va, vb)
            if d < min_dist:
                min_dist = d
            if min_dist == 1:  # Adjacence 26-connectée minimale possible pour disjoints
                return 1
    return int(min_dist)


def audit_centroid_and_propagation(
    windows: Sequence[SpatialWindowSupport],
    max_voxel_adjacency_distance: int = 1,
) -> CentroidPropagationAudit:
    """
    Évalue les transitions temporelles successives en distinguant formellement
    la dérive de barycentre de la propagation continue.

    Paramètres
    ----------
    windows : Sequence[SpatialWindowSupport]
        Séquence ordonnée de fenêtres spatiales.
    max_voxel_adjacency_distance : int, par défaut 1
        Distance maximale de Tchebychev autorisée pour considérer une
        adjacence spatiale continue (1 = connectivité à 26 voisins).
    """
    if not windows:
        raise ValueError("La séquence de fenêtres ne peut pas être vide.")

    # Ne retenir que les fenêtres actives ayant un centroïde défini
    active_windows = [w for w in windows if w.centroid_m is not None and len(w.active_voxels) > 0]

    if len(active_windows) < 2:
        return CentroidPropagationAudit(
            window_count=len(windows),
            step_count=0,
            total_duration_s=0.0,
            total_centroid_drift_length_m=0.0,
            centroid_drift_speed_m_per_s=None,
            continuous_step_count=0,
            disjoint_step_count=0,
            continuous_propagation_length_m=0.0,
            continuous_propagation_duration_s=0.0,
            propagation_speed_m_per_s=None,
            transitions=(),
            verdict="INSUFFISANT",
            note="Moins de deux fenêtres actives : aucune transition cinématique calculable.",
        )

    transitions: list[TransitionStepAudit] = []
    total_drift_dist = 0.0
    total_drift_time = 0.0
    total_prop_dist = 0.0
    total_prop_time = 0.0
    continuous_count = 0
    disjoint_count = 0

    for w0, w1 in zip(active_windows, active_windows[1:]):
        c0 = w0.centroid_m
        c1 = w1.centroid_m
        assert c0 is not None and c1 is not None

        dt = w1.t_start_s - w0.t_start_s
        if dt <= 0.0:
            raise ValueError(
                f"Pas temporel non strictement positif entre fenêtres {w0.window_index} et {w1.window_index}."
            )

        dist_m = math.hypot(c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2])
        drift_speed = dist_m / dt
        total_drift_dist += dist_m
        total_drift_time += dt

        intersection = len(w0.active_voxels & w1.active_voxels)
        min_vox_dist = _min_set_voxel_distance(w0.active_voxels, w1.active_voxels)
        is_continuous = (min_vox_dist <= max_voxel_adjacency_distance)

        if is_continuous:
            continuous_count += 1
            total_prop_dist += dist_m
            total_prop_time += dt
            prop_speed: float | None = drift_speed
            classification = "continuous_propagation"
            note = (
                f"Continuité spatiale confirmée (distance voxel minimale = {min_vox_dist}, "
                f"voxels partagés = {intersection})."
            )
        else:
            disjoint_count += 1
            prop_speed = None
            classification = "disjoint_drift"
            note = (
                f"Réseaux spatialement disjoints (distance voxel minimale = {min_vox_dist} > {max_voxel_adjacency_distance}). "
                "Vitesse de propagation physique indéterminée (dérive géométrique pure)."
            )

        transitions.append(TransitionStepAudit(
            from_window_index=w0.window_index,
            to_window_index=w1.window_index,
            dt_s=dt,
            centroid_distance_m=dist_m,
            centroid_drift_speed_m_per_s=drift_speed,
            is_spatially_continuous=is_continuous,
            intersection_voxel_count=intersection,
            min_voxel_chebyshev_distance=min_vox_dist,
            propagation_speed_m_per_s=prop_speed,
            classification=classification,
            note=note,
        ))

    mean_drift_speed = (total_drift_dist / total_drift_time) if total_drift_time > 0.0 else None
    mean_prop_speed = (total_prop_dist / total_prop_time) if total_prop_time > 0.0 and continuous_count > 0 and disjoint_count == 0 else None

    if disjoint_count > 0 and continuous_count > 0:
        verdict = "TRAJECTOIRE_HYBRIDE_DISCONTINUE"
        note = (
            "Dérive barycentrique globale mesurée. Propagation continue invalidée sur l'ensemble "
            f"de la trajectoire en raison de {disjoint_count} transition(s) entre réseaux disjoints."
        )
    elif disjoint_count > 0 and continuous_count == 0:
        verdict = "DÉRIVE_DISJOINTE_PURE"
        note = (
            "Aucune transition continue. Les déplacements de centroïde résultent exclusivement de sauts "
            "d'activation entre supports anatomiques disjoints."
        )
    else:
        verdict = "PROPAGATION_CONTINUE_VALIDÉE"
        note = "Continuité spatio-temporelle établie sur l'ensemble des transitions successives."

    return CentroidPropagationAudit(
        window_count=len(windows),
        step_count=len(transitions),
        total_duration_s=total_drift_time,
        total_centroid_drift_length_m=total_drift_dist,
        centroid_drift_speed_m_per_s=mean_drift_speed,
        continuous_step_count=continuous_count,
        disjoint_step_count=disjoint_count,
        continuous_propagation_length_m=total_prop_dist,
        continuous_propagation_duration_s=total_prop_time,
        propagation_speed_m_per_s=mean_prop_speed,
        transitions=tuple(transitions),
        verdict=verdict,
        note=note,
    )


# ---------------------------------------------------------------------------
# 3. Tests unitaires indépendants
# ---------------------------------------------------------------------------
class TestCentroidPropagationAudit(unittest.TestCase):
    def test_01_single_window_insufficient(self):
        w = SpatialWindowSupport(0, 0.0, 0.1, frozenset([(0, 0, 0)]), (0.0, 0.0, 0.0))
        audit = audit_centroid_and_propagation([w])
        self.assertEqual(audit.step_count, 0)
        self.assertIsNone(audit.centroid_drift_speed_m_per_s)
        self.assertIsNone(audit.propagation_speed_m_per_s)
        self.assertEqual(audit.verdict, "INSUFFISANT")

    def test_02_empty_windows_rejected(self):
        with self.assertRaises(ValueError):
            audit_centroid_and_propagation([])

    def test_03_non_positive_dt_rejected(self):
        w1 = SpatialWindowSupport(0, 0.1, 0.2, frozenset([(0, 0, 0)]), (0.0, 0.0, 0.0))
        w2 = SpatialWindowSupport(1, 0.1, 0.2, frozenset([(1, 0, 0)]), (0.01, 0.0, 0.0))
        with self.assertRaises(ValueError):
            audit_centroid_and_propagation([w1, w2])

    def test_04_continuous_propagation_adjacent(self):
        # Deux voxels immédiatement voisins (distance de Tchebychev = 1)
        w1 = SpatialWindowSupport(0, 0.0, 0.1, frozenset([(0, 0, 0)]), (0.0, 0.0, 0.0))
        w2 = SpatialWindowSupport(1, 0.1, 0.2, frozenset([(1, 0, 0)]), (0.01, 0.0, 0.0))
        audit = audit_centroid_and_propagation([w1, w2])
        self.assertEqual(audit.step_count, 1)
        self.assertEqual(audit.continuous_step_count, 1)
        self.assertEqual(audit.disjoint_step_count, 0)
        self.assertAlmostEqual(audit.centroid_drift_speed_m_per_s, 0.1)
        self.assertAlmostEqual(audit.propagation_speed_m_per_s, 0.1)
        self.assertEqual(audit.verdict, "PROPAGATION_CONTINUE_VALIDÉE")

    def test_05_continuous_propagation_overlapping(self):
        # Voxels qui se chevauchent partiellement
        w1 = SpatialWindowSupport(0, 0.0, 0.1, frozenset([(0, 0, 0), (1, 0, 0)]), (0.005, 0.0, 0.0))
        w2 = SpatialWindowSupport(1, 0.1, 0.2, frozenset([(1, 0, 0), (2, 0, 0)]), (0.015, 0.0, 0.0))
        audit = audit_centroid_and_propagation([w1, w2])
        step = audit.transitions[0]
        self.assertTrue(step.is_spatially_continuous)
        self.assertEqual(step.intersection_voxel_count, 1)
        self.assertEqual(step.min_voxel_chebyshev_distance, 0)
        self.assertAlmostEqual(audit.propagation_speed_m_per_s, 0.1)

    def test_06_disjoint_networks_drift_speed_only(self):
        # Basculement entre deux réseaux distants (ex: x=0 et x=10 voxels, dist=10)
        w1 = SpatialWindowSupport(0, 0.0, 0.1, frozenset([(0, 0, 0)]), (0.0, 0.0, 0.0))
        w2 = SpatialWindowSupport(1, 0.1, 0.2, frozenset([(10, 0, 0)]), (0.10, 0.0, 0.0))
        audit = audit_centroid_and_propagation([w1, w2])
        self.assertEqual(audit.step_count, 1)
        self.assertEqual(audit.continuous_step_count, 0)
        self.assertEqual(audit.disjoint_step_count, 1)
        # Dérive barycentrique géométrique bien mesurée (0.10 m / 0.1 s = 1.0 m/s)
        self.assertAlmostEqual(audit.centroid_drift_speed_m_per_s, 1.0)
        # Mais propagation continue STRICTEMENT NULLE / INDÉTERMINÉE
        self.assertIsNone(audit.propagation_speed_m_per_s)
        self.assertIsNone(audit.transitions[0].propagation_speed_m_per_s)
        self.assertEqual(audit.verdict, "DÉRIVE_DISJOINTE_PURE")
        self.assertIn("disjoints", audit.transitions[0].note.lower())

    def test_07_hybrid_trajectory(self):
        # Étape 1 : continue (0 -> 1) ; Étape 2 : saut disjoint (1 -> 15)
        w1 = SpatialWindowSupport(0, 0.0, 0.1, frozenset([(0, 0, 0)]), (0.0, 0.0, 0.0))
        w2 = SpatialWindowSupport(1, 0.1, 0.2, frozenset([(1, 0, 0)]), (0.01, 0.0, 0.0))
        w3 = SpatialWindowSupport(2, 0.2, 0.3, frozenset([(15, 0, 0)]), (0.15, 0.0, 0.0))
        audit = audit_centroid_and_propagation([w1, w2, w3])
        self.assertEqual(audit.step_count, 2)
        self.assertEqual(audit.continuous_step_count, 1)
        self.assertEqual(audit.disjoint_step_count, 1)
        self.assertIsNotNone(audit.centroid_drift_speed_m_per_s)
        # Trajectoire globale non continue -> propagation globale indéterminée
        self.assertIsNone(audit.propagation_speed_m_per_s)
        self.assertEqual(audit.verdict, "TRAJECTOIRE_HYBRIDE_DISCONTINUE")

    def test_08_chebyshev_3d_diagonal_adjacency(self):
        # Voisinage par le coin (1, 1, 1) -> distance Tchebychev = 1 (voisin 26)
        w1 = SpatialWindowSupport(0, 0.0, 0.1, frozenset([(0, 0, 0)]), (0.0, 0.0, 0.0))
        w2 = SpatialWindowSupport(1, 0.1, 0.2, frozenset([(1, 1, 1)]), (0.01, 0.01, 0.01))
        audit = audit_centroid_and_propagation([w1, w2])
        self.assertTrue(audit.transitions[0].is_spatially_continuous)
        self.assertEqual(audit.transitions[0].min_voxel_chebyshev_distance, 1)

    def test_09_chebyshev_gap_strictly_disjoint(self):
        # Écart de 2 voxels (0, 0, 0) et (2, 0, 0) -> non adjacent
        w1 = SpatialWindowSupport(0, 0.0, 0.1, frozenset([(0, 0, 0)]), (0.0, 0.0, 0.0))
        w2 = SpatialWindowSupport(1, 0.1, 0.2, frozenset([(2, 0, 0)]), (0.02, 0.0, 0.0))
        audit = audit_centroid_and_propagation([w1, w2])
        self.assertFalse(audit.transitions[0].is_spatially_continuous)
        self.assertEqual(audit.transitions[0].min_voxel_chebyshev_distance, 2)
        self.assertIsNone(audit.propagation_speed_m_per_s)

    def test_10_inactive_windows_filtered(self):
        # Une fenêtre inactive au milieu n'interrompt pas le calcul si filtrée
        w1 = SpatialWindowSupport(0, 0.0, 0.1, frozenset([(0, 0, 0)]), (0.0, 0.0, 0.0))
        w_empty = SpatialWindowSupport(1, 0.1, 0.2, frozenset(), None)
        w2 = SpatialWindowSupport(2, 0.2, 0.3, frozenset([(1, 0, 0)]), (0.01, 0.0, 0.0))
        audit = audit_centroid_and_propagation([w1, w_empty, w2])
        self.assertEqual(audit.window_count, 3)
        self.assertEqual(audit.step_count, 1)
        self.assertAlmostEqual(audit.transitions[0].dt_s, 0.2)
        self.assertTrue(audit.transitions[0].is_spatially_continuous)


if __name__ == "__main__":
    unittest.main()
