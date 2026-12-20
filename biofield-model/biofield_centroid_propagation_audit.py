
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — AUDIT DE DÉRIVE DE CENTROÏDE
ET CONTINUITÉ SPATIO-TEMPORELLE DE PROPAGATION

Auteur : Xioranne Lessard — Axiomes Base Labs
Statut : module d'audit numérique indépendant.
Intégration au script maître : aucune.

OBJECTIF
--------
Distinguer trois niveaux :

1. Dérive barycentrique :
   Déplacement géométrique du centroïde entre deux fenêtres.

2. Continuité topologique :
   Chevauchement ou proximité des supports voxelisés.

3. Propagation :
   Estimation cinématique conditionnelle, uniquement lorsque
   la continuité temporelle et spatiale est établie.

IMPORTANT
---------
Une continuité topologique ne constitue pas, à elle seule,
une preuve de conduction biologique ou de propagation d'une onde.

Les vitesses calculées sont des estimations géométriques.
"""

from __future__ import annotations

import math
import unittest

from dataclasses import dataclass
from typing import Sequence


Point3 = tuple[float, float, float]
Voxel3 = tuple[int, int, int]


# ============================================================
# 1. STRUCTURES DE DONNÉES
# ============================================================

@dataclass(frozen=True)
class SpatialWindowSupport:
    """Support spatial d'une fenêtre temporelle."""

    window_index: int
    t_start_s: float
    t_end_s: float
    active_voxels: frozenset[Voxel3]
    centroid_m: Point3 | None


@dataclass(frozen=True)
class TransitionStepAudit:
    """Audit d'une transition entre deux fenêtres consécutives."""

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
    """Rapport consolidé."""

    window_count: int
    active_window_count: int
    inactive_window_count: int

    step_count: int
    interrupted_transition_count: int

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


# ============================================================
# 2. VALIDATION DES DONNÉES
# ============================================================

def _finite_number(value: object, name: str) -> float:
    """Convertit et valide une valeur numérique finie."""

    if isinstance(value, bool):
        raise ValueError(f"{name} ne peut pas être un booléen.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} doit être numérique.") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def _validate_voxel(voxel: Voxel3) -> None:
    """Valide une coordonnée voxel entière tridimensionnelle."""

    if not isinstance(voxel, tuple) or len(voxel) != 3:
        raise ValueError("Chaque voxel doit être un tuple 3D.")

    for coordinate in voxel:
        if isinstance(coordinate, bool) or not isinstance(coordinate, int):
            raise ValueError("Les coordonnées voxel doivent être entières.")


def _validate_centroid(centroid: Point3 | None) -> None:
    """Valide un centroïde métrique."""

    if centroid is None:
        return

    if not isinstance(centroid, tuple) or len(centroid) != 3:
        raise ValueError("Le centroïde doit être un tuple 3D.")

    for coordinate in centroid:
        _finite_number(coordinate, "Coordonnée du centroïde")


def _validate_window(window: SpatialWindowSupport) -> None:
    """Valide intégralement une fenêtre."""

    if not isinstance(window, SpatialWindowSupport):
        raise TypeError("Chaque élément doit être SpatialWindowSupport.")

    if (
        isinstance(window.window_index, bool)
        or not isinstance(window.window_index, int)
    ):
        raise ValueError("window_index doit être un entier.")

    start = _finite_number(window.t_start_s, "t_start_s")
    end = _finite_number(window.t_end_s, "t_end_s")

    if end <= start:
        raise ValueError("Une fenêtre doit avoir une durée strictement positive.")

    if not isinstance(window.active_voxels, frozenset):
        raise TypeError("active_voxels doit être un frozenset.")

    for voxel in window.active_voxels:
        _validate_voxel(voxel)

    _validate_centroid(window.centroid_m)

    if window.active_voxels and window.centroid_m is None:
        raise ValueError(
            "Un support actif doit posséder un centroïde défini."
        )

    if not window.active_voxels and window.centroid_m is not None:
        raise ValueError(
            "Une fenêtre inactive ne doit pas posséder de centroïde."
        )


def _validate_sequence(
    windows: Sequence[SpatialWindowSupport],
) -> None:
    """Vérifie la cohérence temporelle de la séquence."""

    if isinstance(windows, (str, bytes)):
        raise TypeError("windows doit être une séquence de fenêtres.")

    if not windows:
        raise ValueError("La séquence de fenêtres ne peut pas être vide.")

    previous_start = -math.inf
    previous_index = -1
    seen_indices = set()

    for window in windows:
        _validate_window(window)

        if window.window_index in seen_indices:
            raise ValueError("Les indices de fenêtres doivent être uniques.")

        seen_indices.add(window.window_index)

        if window.window_index <= previous_index:
            raise ValueError("Les indices doivent être strictement croissants.")

        if window.t_start_s < previous_start:
            raise ValueError(
                "Les fenêtres doivent être ordonnées chronologiquement."
            )

        previous_start = window.t_start_s
        previous_index = window.window_index

    # Les centres temporels doivent être strictement croissants.
    centers = [
        (w.t_start_s + w.t_end_s) / 2.0
        for w in windows
    ]

    if any(b <= a for a, b in zip(centers, centers[1:])):
        raise ValueError(
            "Les centres temporels doivent être strictement croissants."
        )


# ============================================================
# 3. DISTANCES TOPOLOGIQUES
# ============================================================

def _chebyshev_voxel_distance(
    v1: Voxel3,
    v2: Voxel3,
) -> int:
    """Distance de Tchebychev en trois dimensions."""

    return max(
        abs(v1[0] - v2[0]),
        abs(v1[1] - v2[1]),
        abs(v1[2] - v2[2]),
    )


def _min_set_voxel_distance(
    set_a: frozenset[Voxel3],
    set_b: frozenset[Voxel3],
) -> int:
    """Distance minimale entre deux supports voxelisés."""

    if not set_a or not set_b:
        raise ValueError("Les supports ne peuvent pas être vides.")

    if not set_a.isdisjoint(set_b):
        return 0

    source, target = (
        (set_a, set_b)
        if len(set_a) <= len(set_b)
        else (set_b, set_a)
    )

    min_distance = math.inf

    for va in source:
        for vb in target:
            distance = _chebyshev_voxel_distance(va, vb)

            if distance < min_distance:
                min_distance = distance

            if min_distance == 1:
                return 1

    return int(min_distance)


# ============================================================
# 4. AUDIT CINÉMATIQUE
# ============================================================

def audit_centroid_and_propagation(
    windows: Sequence[SpatialWindowSupport],
    max_voxel_adjacency_distance: int = 1,
) -> CentroidPropagationAudit:
    """
    Évalue la dérive du centroïde et la continuité des supports.

    Les transitions ne sont calculées qu'entre deux fenêtres
    consécutives toutes deux actives.

    Une fenêtre inactive interrompt la chaîne.

    Le temps utilisé est le centre de chaque fenêtre.

    max_voxel_adjacency_distance :
        0 : chevauchement obligatoire.
        1 : voisinage 26-connecté.
        2 ou plus : voisinage étendu.
    """

    if (
        isinstance(max_voxel_adjacency_distance, bool)
        or not isinstance(max_voxel_adjacency_distance, int)
        or max_voxel_adjacency_distance < 0
    ):
        raise ValueError(
            "max_voxel_adjacency_distance doit être un entier positif ou nul."
        )

    _validate_sequence(windows)

    active_count = sum(bool(w.active_voxels) for w in windows)
    inactive_count = len(windows) - active_count

    transitions: list[TransitionStepAudit] = []

    total_drift_distance = 0.0
    total_drift_time = 0.0

    total_prop_distance = 0.0
    total_prop_time = 0.0

    continuous_count = 0
    disjoint_count = 0
    interrupted_count = 0

    # Une transition n'existe que si les deux fenêtres
    # successives dans la séquence originale sont actives.

    for w0, w1 in zip(windows, windows[1:]):

        if not w0.active_voxels or not w1.active_voxels:
            interrupted_count += 1
            continue

        c0 = w0.centroid_m
        c1 = w1.centroid_m

        assert c0 is not None and c1 is not None

        t0 = (w0.t_start_s + w0.t_end_s) / 2.0
        t1 = (w1.t_start_s + w1.t_end_s) / 2.0

        dt = t1 - t0

        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError("Intervalle temporel invalide.")

        distance = math.hypot(
            c1[0] - c0[0],
            c1[1] - c0[1],
            c1[2] - c0[2],
        )

        if not math.isfinite(distance):
            raise ValueError("Distance barycentrique non finie.")

        drift_speed = distance / dt

        if not math.isfinite(drift_speed):
            raise ValueError("Vitesse barycentrique non finie.")

        total_drift_distance += distance
        total_drift_time += dt

        intersection = len(w0.active_voxels & w1.active_voxels)

        min_voxel_distance = _min_set_voxel_distance(
            w0.active_voxels,
            w1.active_voxels,
        )

        is_continuous = (
            min_voxel_distance <= max_voxel_adjacency_distance
        )

        if is_continuous:

            continuous_count += 1

            total_prop_distance += distance
            total_prop_time += dt

            # Estimation conditionnelle :
            # ce résultat ne démontre pas une propagation physique.
            propagation_speed = drift_speed

            classification = "continuous_support_transition"

            note = (
                "Continuité topologique établie. "
                "La vitesse est une estimation géométrique conditionnelle, "
                "et non une preuve de propagation biologique. "
                f"Distance voxelique : {min_voxel_distance}. "
                f"Intersection : {intersection}."
            )

        else:

            disjoint_count += 1
            propagation_speed = None

            classification = "disjoint_drift"

            note = (
                "Supports spatialement disjoints. "
                "Dérive barycentrique mesurable, "
                "mais propagation continue indéterminée. "
                f"Distance voxelique : {min_voxel_distance}."
            )

        transitions.append(
            TransitionStepAudit(
                from_window_index=w0.window_index,
                to_window_index=w1.window_index,
                dt_s=dt,
                centroid_distance_m=distance,
                centroid_drift_speed_m_per_s=drift_speed,
                is_spatially_continuous=is_continuous,
                intersection_voxel_count=intersection,
                min_voxel_chebyshev_distance=min_voxel_distance,
                propagation_speed_m_per_s=propagation_speed,
                classification=classification,
                note=note,
            )
        )

    step_count = len(transitions)

    mean_drift_speed = (
        total_drift_distance / total_drift_time
        if total_drift_time > 0.0
        else None
    )

    # Une vitesse globale n'est produite que si toutes les
    # transitions temporelles de la séquence sont continues,
    # sans fenêtre inactive ni transition disjointe.

    complete_chain = (
        step_count == len(windows) - 1
        and interrupted_count == 0
        and disjoint_count == 0
        and continuous_count == step_count
        and step_count > 0
    )

    if complete_chain and total_prop_time > 0.0:

        mean_prop_speed = total_prop_distance / total_prop_time

    else:
        mean_prop_speed = None

    if active_count < 2:

        verdict = "INSUFFISANT"

        note = (
            "Moins de deux fenêtres actives. "
            "Aucune transition cinématique exploitable."
        )

    elif interrupted_count > 0 and (
        continuous_count > 0 or disjoint_count > 0
    ):

        verdict = "TRAJECTOIRE_INTERROMPUE"

        note = (
            "Une ou plusieurs fenêtres inactives interrompent "
            "la chaîne temporelle. Les segments observés restent "
            "analysables séparément."
        )

    elif disjoint_count > 0 and continuous_count > 0:

        verdict = "TRAJECTOIRE_HYBRIDE_DISCONTINUE"

        note = (
            "Combinaison de transitions topologiquement continues "
            "et de sauts entre supports disjoints. "
            "Aucune vitesse globale de propagation n'est attribuée."
        )

    elif disjoint_count > 0:

        verdict = "DÉRIVE_DISJOINTE_PURE"

        note = (
            "Toutes les transitions analysables relient des "
            "supports disjoints. La dérive barycentrique est mesurable, "
            "mais la propagation continue n'est pas établie."
        )

    elif continuous_count > 0:

        verdict = "CONTINUITÉ_TOPOLOGIQUE_VALIDÉE"

        note = (
            "Continuité topologique établie entre les fenêtres "
            "successives. L'estimation cinématique reste conditionnelle "
            "et ne démontre pas une propagation biologique."
        )

    else:

        verdict = "INSUFFISANT"

        note = "Aucune transition exploitable."

    return CentroidPropagationAudit(
        window_count=len(windows),
        active_window_count=active_count,
        inactive_window_count=inactive_count,

        step_count=step_count,
        interrupted_transition_count=interrupted_count,

        total_duration_s=total_drift_time,
        total_centroid_drift_length_m=total_drift_distance,
        centroid_drift_speed_m_per_s=mean_drift_speed,

        continuous_step_count=continuous_count,
        disjoint_step_count=disjoint_count,

        continuous_propagation_length_m=total_prop_distance,
        continuous_propagation_duration_s=total_prop_time,

        propagation_speed_m_per_s=mean_prop_speed,

        transitions=tuple(transitions),

        verdict=verdict,
        note=note,
    )


# ============================================================
# 5. TESTS UNITAIRES INDÉPENDANTS
# ============================================================

class TestCentroidPropagationAudit(unittest.TestCase):

    def make_window(
        self,
        index,
        start,
        end,
        voxels,
        centroid,
    ):
        return SpatialWindowSupport(
            index,
            start,
            end,
            frozenset(voxels),
            centroid,
        )

    def test_01_single_window(self):
        w = self.make_window(
            0, 0.0, 0.1,
            [(0, 0, 0)],
            (0.0, 0.0, 0.0),
        )

        result = audit_centroid_and_propagation([w])

        self.assertEqual(result.verdict, "INSUFFISANT")
        self.assertEqual(result.step_count, 0)
        self.assertIsNone(result.propagation_speed_m_per_s)

    def test_02_empty_sequence(self):
        with self.assertRaises(ValueError):
            audit_centroid_and_propagation([])

    def test_03_non_positive_window_duration(self):
        w = self.make_window(
            0, 0.1, 0.1,
            [(0, 0, 0)],
            (0.0, 0.0, 0.0),
        )

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation([w])

    def test_04_adjacent_voxels(self):
        windows = [
            self.make_window(0, 0.0, 0.1,
                             [(0, 0, 0)], (0.0, 0.0, 0.0)),
            self.make_window(1, 0.1, 0.2,
                             [(1, 0, 0)], (0.01, 0.0, 0.0)),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.continuous_step_count, 1)
        self.assertAlmostEqual(
            result.centroid_drift_speed_m_per_s, 0.1
        )
        self.assertAlmostEqual(
            result.propagation_speed_m_per_s, 0.1
        )

    def test_05_overlapping_supports(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0), (1, 0, 0)],
                (0.005, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0), (2, 0, 0)],
                (0.015, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(
            result.transitions[0].intersection_voxel_count, 1
        )

        self.assertEqual(
            result.transitions[0].min_voxel_chebyshev_distance, 0
        )

    def test_06_disjoint_networks(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(10, 0, 0)], (0.10, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertAlmostEqual(
            result.centroid_drift_speed_m_per_s, 1.0
        )

        self.assertIsNone(result.propagation_speed_m_per_s)
        self.assertEqual(result.disjoint_step_count, 1)
        self.assertEqual(result.verdict, "DÉRIVE_DISJOINTE_PURE")

    def test_07_hybrid_trajectory(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0)], (0.01, 0.0, 0.0),
            ),
            self.make_window(
                2, 0.2, 0.3,
                [(15, 0, 0)], (0.15, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.continuous_step_count, 1)
        self.assertEqual(result.disjoint_step_count, 1)
        self.assertIsNone(result.propagation_speed_m_per_s)

    def test_08_diagonal_26_connectivity(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 1, 1)], (0.01, 0.01, 0.01),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertTrue(
            result.transitions[0].is_spatially_continuous
        )

    def test_09_gap_of_two_voxels(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(2, 0, 0)], (0.02, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertFalse(
            result.transitions[0].is_spatially_continuous
        )

    def test_10_inactive_window_breaks_chain(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [], None,
            ),
            self.make_window(
                2, 0.2, 0.3,
                [(1, 0, 0)], (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.step_count, 0)
        self.assertEqual(result.interrupted_transition_count, 2)
        self.assertIsNone(result.propagation_speed_m_per_s)
        self.assertEqual(result.verdict, "INSUFFISANT")

    def test_11_midpoint_time_calculation(self):
        windows = [
            self.make_window(
                0, 0.0, 0.2,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.2, 0.6,
                [(1, 0, 0)], (0.02, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertAlmostEqual(
            result.transitions[0].dt_s, 0.3
        )

        self.assertAlmostEqual(
            result.centroid_drift_speed_m_per_s,
            0.02 / 0.3,
        )

    def test_12_invalid_voxel_coordinate(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0.5, 0, 0)], (0.0, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_13_non_finite_centroid(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (math.nan, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_14_duplicate_indices(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                0, 0.1, 0.2,
                [(1, 0, 0)], (0.01, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_15_invalid_adjacency_threshold(self):
        w = self.make_window(
            0, 0.0, 0.1,
            [(0, 0, 0)], (0.0, 0.0, 0.0),
        )

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(
                [w], max_voxel_adjacency_distance=-1
            )

    def test_16_temporal_order_rejected(self):
        windows = [
            self.make_window(
                0, 0.2, 0.3,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.0, 0.1,
                [(1, 0, 0)], (0.01, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_17_zero_drift(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.centroid_drift_speed_m_per_s, 0.0)
        self.assertEqual(result.propagation_speed_m_per_s, 0.0)

    def test_18_continuous_chain(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0)], (0.01, 0.0, 0.0),
            ),
            self.make_window(
                2, 0.2, 0.3,
                [(2, 0, 0)], (0.02, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.continuous_step_count, 2)
        self.assertEqual(result.disjoint_step_count, 0)
        self.assertAlmostEqual(result.propagation_speed_m_per_s, 0.1)
        self.assertEqual(
            result.verdict, "CONTINUITÉ_TOPOLOGIQUE_VALIDÉE"
        )

    def test_19_inactive_middle_window_and_active_endpoints(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [], None,
            ),
            self.make_window(
                2, 0.2, 0.3,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
            self.make_window(
                3, 0.3, 0.4,
                [(1, 0, 0)], (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.step_count, 1)
        self.assertEqual(result.interrupted_transition_count, 2)
        self.assertIsNone(result.propagation_speed_m_per_s)
        self.assertEqual(result.verdict, "TRAJECTOIRE_INTERROMPUE")

    def test_20_non_finite_time_rejected(self):
        windows = [
            self.make_window(
                0, 0.0, math.inf,
                [(0, 0, 0)], (0.0, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
