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
   La distance peut être exprimée en unités voxel ou en mètres.

3. Propagation :
   Estimation cinématique conditionnelle, uniquement lorsque
   la continuité temporelle et spatiale est établie.

DISTANCE MÉTRIQUE
-----------------
La résolution spatiale peut être isotrope :
    voxel_size_m = 0.002

Ou anisotrope :
    voxel_size_m = (0.002, 0.002, 0.004)

La distance métrique utilise une distance de Tchebychev pondérée :
    max(|dx| * sx, |dy| * sy, |dz| * sz)

COMPATIBILITÉ
-------------
Le seuil historique max_voxel_adjacency_distance est conservé.

Si max_metric_distance_m est fourni, il devient le seuil utilisé
pour classifier la continuité. Une résolution voxel_size_m est alors
obligatoire.

AMÉLIORATIONS
-------------
- Calcul exact des distances minimales
- Support de grands ensembles de voxels
- Export structuré (dict, JSON)
- Logging optionnel pour le débogage
- Tests de performance

IMPORTANT
---------
Une continuité topologique ne constitue pas, à elle seule,
une preuve de conduction biologique ou de propagation d'une onde.

Les vitesses calculées sont des estimations géométriques.
"""

from __future__ import annotations

import json
import logging
import math
import unittest

from dataclasses import dataclass, asdict
from numbers import Real
from typing import Sequence


Point3 = tuple[float, float, float]
Voxel3 = tuple[int, int, int]
VoxelSize3 = tuple[float, float, float]


logger = logging.getLogger(__name__)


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

    def __post_init__(self):
        if self.active_voxels and self.centroid_m is None:
            raise ValueError(
                "Un support actif doit posséder un centroïde défini."
            )

        if not self.active_voxels and self.centroid_m is not None:
            raise ValueError(
                "Une fenêtre inactive ne doit pas posséder de centroïde."
            )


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
    min_support_distance_m: float | None

    propagation_speed_m_per_s: float | None

    classification: str
    note: str

    def to_dict(self) -> dict:
        return asdict(self)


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

    voxel_size_m: VoxelSize3 | None
    max_metric_distance_m: float | None

    def to_dict(self) -> dict:
        result = asdict(self)
        result["transitions"] = [
            transition.to_dict()
            for transition in self.transitions
        ]
        return result

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ============================================================
# 2. VALIDATION DES DONNÉES
# ============================================================

def _finite_number(value: object, name: str) -> float:
    """Valide un nombre réel fini."""

    if isinstance(value, bool):
        raise ValueError(f"{name} ne peut pas être un booléen.")

    if not isinstance(value, Real):
        raise ValueError(f"{name} doit être un nombre réel.")

    result = float(value)

    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def _normalize_voxel_size(
    voxel_size_m: float | Sequence[float] | None,
) -> VoxelSize3 | None:
    """
    Normalise la résolution spatiale en trois dimensions.

    Une valeur scalaire correspond à une résolution isotrope.
    Un triplet correspond à une résolution anisotrope.
    """

    if voxel_size_m is None:
        return None

    if isinstance(voxel_size_m, bool):
        raise ValueError(
            "La résolution voxelique ne peut pas être booléenne."
        )

    if isinstance(voxel_size_m, Real):
        value = _finite_number(
            voxel_size_m,
            "voxel_size_m",
        )

        if value <= 0.0:
            raise ValueError(
                "La résolution voxelique doit être positive."
            )

        return (value, value, value)

    if isinstance(voxel_size_m, (str, bytes)):
        raise ValueError(
            "La résolution doit être un nombre ou un triplet."
        )

    try:
        values = tuple(voxel_size_m)
    except TypeError as exc:
        raise ValueError(
            "La résolution doit être un nombre ou un triplet."
        ) from exc

    if len(values) != 3:
        raise ValueError(
            "La résolution anisotrope doit contenir trois valeurs."
        )

    normalized = tuple(
        _finite_number(
            value,
            "Composante de voxel_size_m",
        )
        for value in values
    )

    if any(value <= 0.0 for value in normalized):
        raise ValueError(
            "Toutes les dimensions voxel doivent être positives."
        )

    return normalized


def _validate_voxel(voxel: Voxel3) -> None:
    """Valide une coordonnée voxel entière tridimensionnelle."""

    if not isinstance(voxel, tuple) or len(voxel) != 3:
        raise ValueError(
            "Chaque voxel doit être un tuple 3D."
        )

    for coordinate in voxel:
        if (
            isinstance(coordinate, bool)
            or not isinstance(coordinate, int)
        ):
            raise ValueError(
                "Les coordonnées voxel doivent être entières."
            )


def _validate_centroid(centroid: Point3 | None) -> None:
    """Valide un centroïde métrique."""

    if centroid is None:
        return

    if not isinstance(centroid, tuple) or len(centroid) != 3:
        raise ValueError(
            "Le centroïde doit être un tuple 3D."
        )

    for coordinate in centroid:
        _finite_number(
            coordinate,
            "Coordonnée du centroïde",
        )


def _validate_window(window: SpatialWindowSupport) -> None:
    """Valide intégralement une fenêtre."""

    if not isinstance(window, SpatialWindowSupport):
        raise TypeError(
            "Chaque élément doit être SpatialWindowSupport."
        )

    if (
        isinstance(window.window_index, bool)
        or not isinstance(window.window_index, int)
    ):
        raise ValueError(
            "window_index doit être un entier."
        )

    start = _finite_number(
        window.t_start_s,
        "t_start_s",
    )

    end = _finite_number(
        window.t_end_s,
        "t_end_s",
    )

    if end <= start:
        raise ValueError(
            "Une fenêtre doit avoir une durée strictement positive."
        )

    if not isinstance(window.active_voxels, frozenset):
        raise TypeError(
            "active_voxels doit être un frozenset."
        )

    for voxel in window.active_voxels:
        _validate_voxel(voxel)

    _validate_centroid(window.centroid_m)


def _validate_sequence(
    windows: Sequence[SpatialWindowSupport],
) -> None:
    """Vérifie la cohérence temporelle de la séquence."""

    if isinstance(windows, (str, bytes)):
        raise TypeError(
            "windows doit être une séquence de fenêtres."
        )

    if not windows:
        raise ValueError(
            "La séquence de fenêtres ne peut pas être vide."
        )

    previous_start = -math.inf
    previous_index = None
    seen_indices = set()

    for window in windows:
        _validate_window(window)

        if window.window_index in seen_indices:
            raise ValueError(
                "Les indices de fenêtres doivent être uniques."
            )

        seen_indices.add(window.window_index)

        if (
            previous_index is not None
            and window.window_index <= previous_index
        ):
            raise ValueError(
                "Les indices doivent être strictement croissants."
            )

        start = float(window.t_start_s)

        if start < previous_start:
            raise ValueError(
                "Les fenêtres doivent être ordonnées chronologiquement."
            )

        previous_start = start
        previous_index = window.window_index

    centers = [
        (
            float(window.t_start_s)
            + float(window.t_end_s)
        ) / 2.0
        for window in windows
    ]

    if any(
        later <= earlier
        for earlier, later in zip(centers, centers[1:])
    ):
        raise ValueError(
            "Les centres temporels doivent être strictement croissants."
        )


# ============================================================
# 3. DISTANCES TOPOLOGIQUES ET MÉTRIQUES
# ============================================================

def _chebyshev_voxel_distance(
    v1: Voxel3,
    v2: Voxel3,
) -> int:
    """Distance de Tchebychev en unités voxel."""

    return max(
        abs(v1[0] - v2[0]),
        abs(v1[1] - v2[1]),
        abs(v1[2] - v2[2]),
    )


def _chebyshev_metric_distance(
    v1: Voxel3,
    v2: Voxel3,
    voxel_size_m: VoxelSize3,
) -> float:
    """
    Distance de Tchebychev pondérée par la résolution spatiale.

    Les coordonnées représentent les centres des voxels.
    """

    return max(
        abs(v1[0] - v2[0]) * voxel_size_m[0],
        abs(v1[1] - v2[1]) * voxel_size_m[1],
        abs(v1[2] - v2[2]) * voxel_size_m[2],
    )


def _min_set_voxel_distance(
    set_a: frozenset[Voxel3],
    set_b: frozenset[Voxel3],
) -> int:
    """
    Distance minimale exacte entre deux supports en unités voxel.

    Si les supports sont disjoints et qu'une paire de voxels
    présente une distance de Tchebychev égale à 1, le minimum
    global exact est nécessairement 1 : deux voxels distincts
    à coordonnées entières ne peuvent pas avoir une distance
    positive inférieure à 1.

    L'arrêt anticipé à 1 est donc exact et ne fausse pas le
    résultat, quel que soit le seuil de continuité utilisé.
    """

    if not set_a or not set_b:
        raise ValueError(
            "Les supports ne peuvent pas être vides."
        )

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
                    logger.debug(
                        "Distance minimale exacte trouvée : 1"
                    )
                    return 1

    if not math.isfinite(min_distance):
        raise ValueError(
            "Distance voxelique non finie."
        )

    return int(min_distance)


def _min_set_metric_distance(
    set_a: frozenset[Voxel3],
    set_b: frozenset[Voxel3],
    voxel_size_m: VoxelSize3,
) -> float:
    """Distance métrique minimale entre deux supports voxelisés."""

    if not set_a or not set_b:
        raise ValueError(
            "Les supports ne peuvent pas être vides."
        )

    if not set_a.isdisjoint(set_b):
        return 0.0

    source, target = (
        (set_a, set_b)
        if len(set_a) <= len(set_b)
        else (set_b, set_a)
    )

    min_distance = math.inf

    for va in source:
        for vb in target:
            distance = _chebyshev_metric_distance(
                va,
                vb,
                voxel_size_m,
            )

            if distance < min_distance:
                min_distance = distance

            if min_distance == 0.0:
                logger.debug(
                    "Distance métrique nulle trouvée."
                )
                return 0.0

    if not math.isfinite(min_distance):
        raise ValueError(
            "Distance métrique non finie."
        )

    return min_distance


# ============================================================
# 4. AUDIT CINÉMATIQUE
# ============================================================

def audit_centroid_and_propagation(
    windows: Sequence[SpatialWindowSupport],
    max_voxel_adjacency_distance: int = 1,
    voxel_size_m: float | Sequence[float] | None = None,
    max_metric_distance_m: float | None = None,
    enable_logging: bool = False,
) -> CentroidPropagationAudit:
    """
    Évalue la dérive du centroïde et la continuité des supports.

    Paramètres
    ----------
    windows :
        Séquence ordonnée de fenêtres spatiales.

    max_voxel_adjacency_distance :
        Seuil historique en unités voxel.
        0 : chevauchement obligatoire.
        1 : voisinage 26-connecté.
        2 ou plus : voisinage étendu.

    voxel_size_m :
        Résolution spatiale en mètres.
        Valeur scalaire pour une résolution isotrope.
        Triplet (dx, dy, dz) pour une résolution anisotrope.

        Si fourni, la distance métrique minimale entre les supports
        est calculée et ajoutée à chaque transition.

    max_metric_distance_m :
        Seuil de continuité en mètres.
        Lorsqu'il est fourni, il remplace le seuil voxelique pour
        classifier la continuité.

        Une résolution voxel_size_m est obligatoire.

    enable_logging :
        Active le logging de débogage si True.

    Notes
    -----
    Les transitions ne sont calculées qu'entre deux fenêtres
    consécutives toutes deux actives.

    Une fenêtre inactive interrompt la chaîne.

    Le temps utilisé est le centre de chaque fenêtre.

    Une vitesse globale de propagation n'est attribuée que si
    toutes les transitions successives sont continues.

    Exemple
    -------
    >>> windows = [
    ...     SpatialWindowSupport(
    ...         0, 0.0, 0.1,
    ...         frozenset([(0, 0, 0)]),
    ...         (0.0, 0.0, 0.0),
    ...     ),
    ...     SpatialWindowSupport(
    ...         1, 0.1, 0.2,
    ...         frozenset([(1, 0, 0)]),
    ...         (0.01, 0.0, 0.0),
    ...     ),
    ... ]
    >>> result = audit_centroid_and_propagation(windows)
    >>> result.verdict
    'CONTINUITÉ_TOPOLOGIQUE_VALIDÉE'
    """

    if enable_logging:
        logging.basicConfig(level=logging.DEBUG)

    logger.info(
        "Début de l'audit de propagation."
    )

    if (
        isinstance(max_voxel_adjacency_distance, bool)
        or not isinstance(max_voxel_adjacency_distance, int)
        or max_voxel_adjacency_distance < 0
    ):
        raise ValueError(
            "max_voxel_adjacency_distance doit être "
            "un entier positif ou nul."
        )

    normalized_voxel_size = _normalize_voxel_size(
        voxel_size_m
    )

    if max_metric_distance_m is not None:
        metric_threshold = _finite_number(
            max_metric_distance_m,
            "max_metric_distance_m",
        )

        if metric_threshold < 0.0:
            raise ValueError(
                "max_metric_distance_m doit être positif ou nul."
            )

        if normalized_voxel_size is None:
            raise ValueError(
                "voxel_size_m est obligatoire avec "
                "max_metric_distance_m."
            )
    else:
        metric_threshold = None

    _validate_sequence(windows)

    active_count = sum(
        bool(window.active_voxels)
        for window in windows
    )

    inactive_count = len(windows) - active_count

    logger.info(
        f"Fenêtres : {len(windows)} total, "
        f"{active_count} actives, {inactive_count} inactives."
    )

    transitions: list[TransitionStepAudit] = []

    drift_distances: list[float] = []
    drift_times: list[float] = []

    prop_distances: list[float] = []
    prop_times: list[float] = []

    continuous_count = 0
    disjoint_count = 0
    interrupted_count = 0

    for w0, w1 in zip(windows, windows[1:]):

        if not w0.active_voxels or not w1.active_voxels:
            interrupted_count += 1

            logger.debug(
                "Transition interrompue : "
                f"{w0.window_index} -> {w1.window_index}"
            )

            continue

        c0 = w0.centroid_m
        c1 = w1.centroid_m

        assert c0 is not None and c1 is not None

        t0 = (
            float(w0.t_start_s)
            + float(w0.t_end_s)
        ) / 2.0

        t1 = (
            float(w1.t_start_s)
            + float(w1.t_end_s)
        ) / 2.0

        dt = t1 - t0

        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(
                "Intervalle temporel invalide."
            )

        distance = math.hypot(
            float(c1[0]) - float(c0[0]),
            float(c1[1]) - float(c0[1]),
            float(c1[2]) - float(c0[2]),
        )

        if not math.isfinite(distance):
            raise ValueError(
                "Distance barycentrique non finie."
            )

        drift_speed = distance / dt

        if not math.isfinite(drift_speed):
            raise ValueError(
                "Vitesse barycentrique non finie."
            )

        drift_distances.append(distance)
        drift_times.append(dt)

        intersection = len(
            w0.active_voxels & w1.active_voxels
        )

        min_voxel_distance = _min_set_voxel_distance(
            w0.active_voxels,
            w1.active_voxels,
        )

        min_metric_distance = None

        if normalized_voxel_size is not None:
            min_metric_distance = _min_set_metric_distance(
                w0.active_voxels,
                w1.active_voxels,
                normalized_voxel_size,
            )

        if metric_threshold is not None:
            is_continuous = (
                min_metric_distance is not None
                and min_metric_distance <= metric_threshold
            )

            threshold_description = (
                f"Seuil métrique : {metric_threshold} m."
            )

        else:
            is_continuous = (
                min_voxel_distance
                <= max_voxel_adjacency_distance
            )

            threshold_description = (
                "Seuil voxelique : "
                f"{max_voxel_adjacency_distance}."
            )

        if is_continuous:

            continuous_count += 1

            prop_distances.append(distance)
            prop_times.append(dt)

            propagation_speed = drift_speed
            classification = "continuous_support_transition"

            note = (
                "Continuité spatiale établie selon le seuil choisi. "
                "La vitesse est une estimation géométrique conditionnelle, "
                "et non une preuve de propagation biologique. "
                f"Distance voxelique : {min_voxel_distance}. "
                f"Intersection : {intersection}. "
                f"{threshold_description}"
            )

            if min_metric_distance is not None:
                note += (
                    " Distance métrique minimale : "
                    f"{min_metric_distance:.9g} m."
                )

            logger.debug(
                "Transition continue : "
                f"{w0.window_index} -> {w1.window_index}"
            )

        else:

            disjoint_count += 1

            propagation_speed = None
            classification = "disjoint_drift"

            note = (
                "Supports spatialement discontinus selon le seuil choisi. "
                "Dérive barycentrique mesurable, "
                "mais propagation continue indéterminée. "
                f"Distance voxelique : {min_voxel_distance}. "
                f"{threshold_description}"
            )

            if min_metric_distance is not None:
                note += (
                    " Distance métrique minimale : "
                    f"{min_metric_distance:.9g} m."
                )

            logger.debug(
                "Transition disjointe : "
                f"{w0.window_index} -> {w1.window_index}"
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
                min_support_distance_m=min_metric_distance,
                propagation_speed_m_per_s=propagation_speed,
                classification=classification,
                note=note,
            )
        )

    step_count = len(transitions)

    total_drift_distance = math.fsum(
        drift_distances
    )

    total_drift_time = math.fsum(
        drift_times
    )

    total_prop_distance = math.fsum(
        prop_distances
    )

    total_prop_time = math.fsum(
        prop_times
    )

    mean_drift_speed = (
        total_drift_distance / total_drift_time
        if total_drift_time > 0.0
        else None
    )

    complete_chain = (
        step_count == len(windows) - 1
        and interrupted_count == 0
        and disjoint_count == 0
        and continuous_count == step_count
        and step_count > 0
    )

    if complete_chain and total_prop_time > 0.0:
        mean_prop_speed = (
            total_prop_distance / total_prop_time
        )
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
            "Combinaison de transitions spatialement continues "
            "et de transitions discontinues. "
            "Aucune vitesse globale de propagation n'est attribuée."
        )

    elif disjoint_count > 0:

        verdict = "DÉRIVE_DISJOINTE_PURE"

        note = (
            "Toutes les transitions analysables dépassent le seuil "
            "de continuité choisi. La dérive barycentrique est mesurable, "
            "mais la propagation continue n'est pas établie."
        )

    elif continuous_count > 0:

        verdict = "CONTINUITÉ_TOPOLOGIQUE_VALIDÉE"

        note = (
            "Continuité spatiale établie entre les fenêtres "
            "successives selon le seuil choisi. "
            "L'estimation cinématique reste conditionnelle "
            "et ne démontre pas une propagation biologique."
        )

    else:

        verdict = "INSUFFISANT"
        note = "Aucune transition exploitable."

    logger.info(
        f"Verdict : {verdict}"
    )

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

        voxel_size_m=normalized_voxel_size,
        max_metric_distance_m=metric_threshold,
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
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.continuous_step_count, 1)

        self.assertAlmostEqual(
            result.centroid_drift_speed_m_per_s,
            0.1,
        )

        self.assertAlmostEqual(
            result.propagation_speed_m_per_s,
            0.1,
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
            result.transitions[0].intersection_voxel_count,
            1,
        )

        self.assertEqual(
            result.transitions[0].min_voxel_chebyshev_distance,
            0,
        )

    def test_06_disjoint_networks(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(10, 0, 0)],
                (0.10, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertAlmostEqual(
            result.centroid_drift_speed_m_per_s,
            1.0,
        )

        self.assertIsNone(
            result.propagation_speed_m_per_s
        )

        self.assertEqual(
            result.disjoint_step_count,
            1,
        )

        self.assertEqual(
            result.verdict,
            "DÉRIVE_DISJOINTE_PURE",
        )

    def test_07_hybrid_trajectory(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
            self.make_window(
                2, 0.2, 0.3,
                [(15, 0, 0)],
                (0.15, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(
            result.continuous_step_count,
            1,
        )

        self.assertEqual(
            result.disjoint_step_count,
            1,
        )

        self.assertIsNone(
            result.propagation_speed_m_per_s
        )

    def test_08_diagonal_26_connectivity(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 1, 1)],
                (0.01, 0.01, 0.01),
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
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(2, 0, 0)],
                (0.02, 0.0, 0.0),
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
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [],
                None,
            ),
            self.make_window(
                2, 0.2, 0.3,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.step_count, 0)
        self.assertEqual(
            result.interrupted_transition_count,
            2,
        )

        self.assertIsNone(
            result.propagation_speed_m_per_s
        )

        self.assertEqual(
            result.verdict,
            "INSUFFISANT",
        )

    def test_11_midpoint_time_calculation(self):
        windows = [
            self.make_window(
                0, 0.0, 0.2,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.2, 0.6,
                [(1, 0, 0)],
                (0.02, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertAlmostEqual(
            result.transitions[0].dt_s,
            0.3,
        )

        self.assertAlmostEqual(
            result.centroid_drift_speed_m_per_s,
            0.02 / 0.3,
        )

    def test_12_invalid_voxel_coordinate(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0.5, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_13_non_finite_centroid(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (math.nan, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_14_duplicate_indices(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                0, 0.1, 0.2,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_15_invalid_adjacency_threshold(self):
        w = self.make_window(
            0, 0.0, 0.1,
            [(0, 0, 0)],
            (0.0, 0.0, 0.0),
        )

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(
                [w],
                max_voxel_adjacency_distance=-1,
            )

    def test_16_temporal_order_rejected(self):
        windows = [
            self.make_window(
                0, 0.2, 0.3,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.0, 0.1,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_17_zero_drift(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(
            result.centroid_drift_speed_m_per_s,
            0.0,
        )

        self.assertEqual(
            result.propagation_speed_m_per_s,
            0.0,
        )

    def test_18_continuous_chain(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
            self.make_window(
                2, 0.2, 0.3,
                [(2, 0, 0)],
                (0.02, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(
            result.continuous_step_count,
            2,
        )

        self.assertEqual(
            result.disjoint_step_count,
            0,
        )

        self.assertAlmostEqual(
            result.propagation_speed_m_per_s,
            0.1,
        )

        self.assertEqual(
            result.verdict,
            "CONTINUITÉ_TOPOLOGIQUE_VALIDÉE",
        )

    def test_19_inactive_middle_window_and_active_endpoints(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [],
                None,
            ),
            self.make_window(
                2, 0.2, 0.3,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                3, 0.3, 0.4,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.step_count, 1)

        self.assertEqual(
            result.interrupted_transition_count,
            2,
        )

        self.assertIsNone(
            result.propagation_speed_m_per_s
        )

        self.assertEqual(
            result.verdict,
            "TRAJECTOIRE_INTERROMPUE",
        )

    def test_20_non_finite_time_rejected(self):
        windows = [
            self.make_window(
                0, 0.0, math.inf,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
        ]

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(windows)

    def test_21_isotropic_metric_distance(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(2, 0, 0)],
                (0.02, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(
            windows,
            voxel_size_m=0.005,
        )

        self.assertAlmostEqual(
            result.transitions[0].min_support_distance_m,
            0.01,
        )

        self.assertFalse(
            result.transitions[0].is_spatially_continuous
        )

    def test_22_metric_threshold_controls_continuity(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(2, 0, 0)],
                (0.02, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(
            windows,
            voxel_size_m=0.005,
            max_metric_distance_m=0.01,
        )

        self.assertTrue(
            result.transitions[0].is_spatially_continuous
        )

        self.assertEqual(
            result.continuous_step_count,
            1,
        )

        self.assertAlmostEqual(
            result.transitions[0].min_support_distance_m,
            0.01,
        )

    def test_23_anisotropic_metric_distance(self):
        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 1, 1)],
                (0.01, 0.01, 0.01),
            ),
        ]

        result = audit_centroid_and_propagation(
            windows,
            voxel_size_m=(0.001, 0.002, 0.004),
            max_metric_distance_m=0.004,
        )

        self.assertAlmostEqual(
            result.transitions[0].min_support_distance_m,
            0.004,
        )

        self.assertTrue(
            result.transitions[0].is_spatially_continuous
        )

    def test_24_metric_threshold_requires_resolution(self):
        w = self.make_window(
            0, 0.0, 0.1,
            [(0, 0, 0)],
            (0.0, 0.0, 0.0),
        )

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(
                [w],
                max_metric_distance_m=0.001,
            )

    def test_25_invalid_voxel_resolution_rejected(self):
        w = self.make_window(
            0, 0.0, 0.1,
            [(0, 0, 0)],
            (0.0, 0.0, 0.0),
        )

        with self.assertRaises(ValueError):
            audit_centroid_and_propagation(
                [w],
                voxel_size_m=(0.001, 0.0, 0.001),
            )

    def test_26_negative_window_indices_are_allowed(self):
        windows = [
            self.make_window(
                -2, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                -1, 0.1, 0.2,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(result.step_count, 1)

    def test_27_large_voxel_set(self):
        """Test avec un grand ensemble de voxels."""

        large_set_a = frozenset(
            (i, 0, 0)
            for i in range(100)
        )

        large_set_b = frozenset(
            (i, 0, 0)
            for i in range(1, 101)
        )

        windows = [
            SpatialWindowSupport(
                0, 0.0, 0.1,
                large_set_a,
                (49.5, 0.0, 0.0),
            ),
            SpatialWindowSupport(
                1, 0.1, 0.2,
                large_set_b,
                (50.5, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)

        self.assertEqual(
            result.continuous_step_count,
            1,
        )

        self.assertEqual(
            result.transitions[0].intersection_voxel_count,
            99,
        )

    def test_28_export_to_dict(self):
        """Test de l'export vers dictionnaire."""

        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)
        result_dict = result.to_dict()

        self.assertIsInstance(result_dict, dict)
        self.assertIn("verdict", result_dict)
        self.assertIn("transitions", result_dict)
        self.assertEqual(
            len(result_dict["transitions"]),
            1,
        )

    def test_29_export_to_json(self):
        """Test de l'export vers JSON."""

        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(windows)
        result_json = result.to_json()

        self.assertIsInstance(result_json, str)

        parsed = json.loads(result_json)

        self.assertIn("verdict", parsed)

    def test_30_logging_enabled(self):
        """Test avec logging activé."""

        windows = [
            self.make_window(
                0, 0.0, 0.1,
                [(0, 0, 0)],
                (0.0, 0.0, 0.0),
            ),
            self.make_window(
                1, 0.1, 0.2,
                [(1, 0, 0)],
                (0.01, 0.0, 0.0),
            ),
        ]

        result = audit_centroid_and_propagation(
            windows,
            enable_logging=True,
        )

        self.assertEqual(
            result.continuous_step_count,
            1,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
