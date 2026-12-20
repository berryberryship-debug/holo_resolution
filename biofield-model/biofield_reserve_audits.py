#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIOFIELD MODEL — AUDIT INDÉPENDANT DE POLARITÉ DES RÉACTIVATIONS

Auteur : Xioranne Lessard — Axiomes Base Labs

Objet
-----
Vérifier séparément :
1. l'identité des distributions spatiales fondées sur |activity| ;
2. la similarité des distributions signées ;
3. la détection d'une inversion globale de polarité.

Le script maître n'est pas modifié.
Les données sont des entrées d'audit, pas des mesures physiologiques
supplémentaires.

Convention de voxelisation :
    floor(position_m[i] / voxel_size_m)

Pondérations :
    sum_abs       : |activity|
    time_weighted : |activity| * duration_s

La masse signée utilise respectivement activity et
activity * duration_s.

Une fenêtre dont la masse absolue totale est nulle ne définit
pas de distribution spatiale normalisable. Deux fenêtres de
masse nulle ne peuvent donc pas être déclarées spatialement
identiques par cet audit.
"""

from __future__ import annotations

import math
import unittest
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from biofield_spatiotemporal_bridge import NeuralStatePoint


Voxel3 = tuple[int, int, int]


@dataclass(frozen=True)
class PolarityReactivationAudit:
    spatial_cosine_abs: float
    signed_cosine: float | None
    reference_signed_mass: float
    target_signed_mass: float
    polarity_inverted: bool
    spatially_identical: bool
    note: str


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} ne peut pas être un booléen.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} doit être numérique.") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")

    return result


def _safe_fsum(values, name: str) -> float:
    try:
        result = math.fsum(values)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            f"Débordement numérique pendant le calcul de {name}."
        ) from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} doit rester fini.")

    return result


def _aggregate_voxel_masses(
    points: Sequence[NeuralStatePoint],
    voxel_size_m: float,
    weighting_mode: str,
) -> tuple[dict[Voxel3, float], dict[Voxel3, float]]:
    """
    Retourne :
      - les masses absolues par voxel ;
      - les masses signées par voxel.

    Calcul indépendant des fonctions privées du script maître.
    """
    size = _finite(voxel_size_m, "voxel_size_m")

    if size <= 0.0:
        raise ValueError(
            "voxel_size_m doit être strictement positif."
        )

    if weighting_mode not in {"sum_abs", "time_weighted"}:
        raise ValueError(
            "weighting_mode doit être sum_abs ou time_weighted."
        )

    if not points:
        raise ValueError(
            "La séquence de points ne peut pas être vide."
        )

    modalities = set()

    for index, point in enumerate(points):
        modality = getattr(point, "modality", None)

        if not isinstance(modality, str) or not modality.strip():
            raise ValueError(
                f"Modalité absente ou invalide au point {index}."
            )

        modalities.add(modality.strip().upper())

    if len(modalities) != 1:
        raise ValueError(
            "Chaque séquence doit contenir une seule modalité."
        )

    absolute_values = defaultdict(list)
    signed_values = defaultdict(list)

    for index, point in enumerate(points):
        activity = _finite(
            getattr(point, "activity", None),
            f"activity[{index}]",
        )

        position = getattr(point, "position_m", None)

        try:
            if len(position) != 3:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"position_m[{index}] doit contenir trois coordonnées."
            ) from exc

        coords = tuple(
            _finite(
                position[axis],
                f"position_m[{index}][{axis}]",
            )
            for axis in range(3)
        )

        voxel_coordinates = []

        for axis, coordinate in enumerate(coords):
            quotient = coordinate / size

            if not math.isfinite(quotient):
                raise ValueError(
                    f"Coordonnée voxel non finie au point {index}, "
                    f"axe {axis}."
                )

            voxel_coordinates.append(math.floor(quotient))

        voxel = tuple(voxel_coordinates)

        if weighting_mode == "time_weighted":
            duration = getattr(point, "duration_s", None)

            if duration is None:
                raise ValueError(
                    "time_weighted exige une durée explicite "
                    f"(duration_s), point index={index}."
                )

            duration = _finite(
                duration,
                f"duration_s[{index}]",
            )

            if duration <= 0.0:
                raise ValueError(
                    "duration_s doit être strictement positive."
                )

            signed_weight = activity * duration

            if not math.isfinite(signed_weight):
                raise ValueError(
                    f"Débordement de pondération au point {index}."
                )
        else:
            signed_weight = activity

        absolute_weight = abs(signed_weight)

        absolute_values[voxel].append(absolute_weight)
        signed_values[voxel].append(signed_weight)

    absolute = {
        voxel: _safe_fsum(values, "masse absolue")
        for voxel, values in absolute_values.items()
    }

    signed = {
        voxel: _safe_fsum(values, "masse signée")
        for voxel, values in signed_values.items()
    }

    return absolute, signed


def _normalize(
    masses: dict[Voxel3, float],
) -> dict[Voxel3, float]:
    """
    Normalise les masses positives.

    Retourne un dictionnaire vide lorsqu'aucune masse positive
    n'est disponible. Dans ce cas, aucune distribution normalisée
    n'est définie.
    """
    if not masses:
        return {}

    total = _safe_fsum(
        masses.values(),
        "normalisation des masses",
    )

    if total <= 0.0:
        return {}

    normalized = {
        voxel: value / total
        for voxel, value in masses.items()
        if value > 0.0
    }

    if any(not math.isfinite(value) for value in normalized.values()):
        raise ValueError(
            "La distribution normalisée contient une valeur non finie."
        )

    return normalized


def _cosine(
    a: dict[Voxel3, float],
    b: dict[Voxel3, float],
) -> float | None:
    """
    Cosinus robuste par mise à l'échelle préalable.

    La mise à l'échelle évite les débordements liés aux carrés
    de grandes valeurs.
    """
    if not a or not b:
        return None

    max_a = max(abs(value) for value in a.values())
    max_b = max(abs(value) for value in b.values())

    if max_a == 0.0 or max_b == 0.0:
        return None

    keys = sorted(set(a) | set(b))

    scaled_a = {
        key: a.get(key, 0.0) / max_a
        for key in keys
    }

    scaled_b = {
        key: b.get(key, 0.0) / max_b
        for key in keys
    }

    dot = _safe_fsum(
        (
            scaled_a[key] * scaled_b[key]
            for key in keys
        ),
        "produit scalaire",
    )

    norm_a = math.sqrt(
        _safe_fsum(
            (value * value for value in scaled_a.values()),
            "norme A",
        )
    )

    norm_b = math.sqrt(
        _safe_fsum(
            (value * value for value in scaled_b.values()),
            "norme B",
        )
    )

    if norm_a == 0.0 or norm_b == 0.0:
        return None

    result = dot / (norm_a * norm_b)

    if not math.isfinite(result):
        raise ValueError(
            "Le cosinus calculé n'est pas fini."
        )

    return max(-1.0, min(1.0, result))


def _same_distribution(
    a: dict[Voxel3, float],
    b: dict[Voxel3, float],
    atol: float,
) -> bool:
    """
    Compare deux distributions normalisées.

    Deux dictionnaires vides ne constituent pas deux distributions
    identiques : ils indiquent que la normalisation est indéfinie.
    """
    if not a or not b:
        return False

    if set(a) != set(b):
        return False

    return all(
        math.isclose(
            a[key],
            b[key],
            rel_tol=0.0,
            abs_tol=atol,
        )
        for key in a
    )


def audit_reactivation_polarity(
    reference_points: Sequence[NeuralStatePoint],
    target_points: Sequence[NeuralStatePoint],
    voxel_size_m: float,
    weighting_mode: str = "sum_abs",
    atol: float = 1e-12,
) -> PolarityReactivationAudit:
    """
    Compare deux fenêtres d'activité d'une même modalité.

    spatial_cosine_abs :
        Similarité cosinus des masses absolues voxelisées.

    signed_cosine :
        Similarité cosinus des masses signées voxelisées.

    polarity_inverted :
        True uniquement si les distributions absolues normalisées
        sont identiques et si les vecteurs signés sont opposés.

    Cette définition permet une inversion globale de direction
    même si l'amplitude totale diffère entre les fenêtres.

    Si l'une des deux fenêtres possède une masse absolue totale nulle,
    son identité spatiale ne peut pas être établie.
    """
    tolerance = _finite(atol, "atol")

    if tolerance < 0.0:
        raise ValueError(
            "atol doit être positif ou nul."
        )

    ref_abs, ref_signed = _aggregate_voxel_masses(
        reference_points,
        voxel_size_m,
        weighting_mode,
    )

    tgt_abs, tgt_signed = _aggregate_voxel_masses(
        target_points,
        voxel_size_m,
        weighting_mode,
    )

    ref_modalities = {
        str(point.modality).strip().upper()
        for point in reference_points
    }

    tgt_modalities = {
        str(point.modality).strip().upper()
        for point in target_points
    }

    if ref_modalities != tgt_modalities:
        raise ValueError(
            "Les deux fenêtres doivent appartenir à la même modalité."
        )

    ref_distribution = _normalize(ref_abs)
    tgt_distribution = _normalize(tgt_abs)

    spatial_cosine = _cosine(ref_abs, tgt_abs)

    spatial_cosine_abs = (
        0.0
        if spatial_cosine is None
        else max(0.0, spatial_cosine)
    )

    signed_cosine = _cosine(
        ref_signed,
        tgt_signed,
    )

    spatially_identical = _same_distribution(
        ref_distribution,
        tgt_distribution,
        tolerance,
    )

    polarity_inverted = (
        spatially_identical
        and signed_cosine is not None
        and math.isclose(
            signed_cosine,
            -1.0,
            rel_tol=0.0,
            abs_tol=tolerance,
        )
    )

    reference_signed_mass = _safe_fsum(
        ref_signed.values(),
        "masse signée de référence",
    )

    target_signed_mass = _safe_fsum(
        tgt_signed.values(),
        "masse signée cible",
    )

    if not ref_distribution or not tgt_distribution:
        note = (
            "Au moins une fenêtre possède une masse absolue totale nulle. "
            "Aucune distribution spatiale normalisée n'est définie pour "
            "cette fenêtre ; l'identité spatiale et l'inversion globale "
            "de polarité ne peuvent donc pas être établies."
        )

    elif polarity_inverted:
        note = (
            "La géométrie d’occupation en amplitude est identique, "
            "mais les distributions signées sont opposées. "
            "La réactivation spatiale ne doit donc pas être appelée "
            "équivalente au niveau du signal complet."
        )

    elif spatially_identical:
        note = (
            "La géométrie d’occupation en amplitude est identique ; "
            "aucune inversion globale complète de polarité n'est établie."
        )

    else:
        note = (
            "Les distributions spatiales en amplitude diffèrent. "
            "L’équivalence spatiale n’est pas établie."
        )

    return PolarityReactivationAudit(
        spatial_cosine_abs=spatial_cosine_abs,
        signed_cosine=signed_cosine,
        reference_signed_mass=reference_signed_mass,
        target_signed_mass=target_signed_mass,
        polarity_inverted=polarity_inverted,
        spatially_identical=spatially_identical,
        note=note,
    )


# ---------------------------------------------------------------------
# TESTS INDÉPENDANTS
# ---------------------------------------------------------------------

class TestPolarityReactivationAudit(unittest.TestCase):

    def setUp(self):
        from biofield_spatiotemporal_bridge import NeuralStatePoint

        self.Point = NeuralStatePoint

        self.reference = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0), 1.0
            ),
            self.Point(
                0.0, "EEG", "s2",
                (0.011, 0.0, 0.0), 2.0
            ),
        )

        self.inverted = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0), -1.0
            ),
            self.Point(
                0.0, "EEG", "s2",
                (0.011, 0.0, 0.0), -2.0
            ),
        )

    def test_01_complete_polarity_inversion(self):
        audit = audit_reactivation_polarity(
            self.reference,
            self.inverted,
            voxel_size_m=0.01,
        )

        self.assertAlmostEqual(
            audit.spatial_cosine_abs, 1.0
        )
        self.assertAlmostEqual(
            audit.signed_cosine, -1.0
        )
        self.assertTrue(audit.polarity_inverted)
        self.assertTrue(audit.spatially_identical)

    def test_02_signed_masses(self):
        audit = audit_reactivation_polarity(
            self.reference,
            self.inverted,
            voxel_size_m=0.01,
        )

        self.assertAlmostEqual(
            audit.reference_signed_mass, 3.0
        )
        self.assertAlmostEqual(
            audit.target_signed_mass, -3.0
        )

    def test_03_identical_signal(self):
        audit = audit_reactivation_polarity(
            self.reference,
            self.reference,
            voxel_size_m=0.01,
        )

        self.assertAlmostEqual(
            audit.spatial_cosine_abs, 1.0
        )
        self.assertAlmostEqual(
            audit.signed_cosine, 1.0
        )
        self.assertFalse(audit.polarity_inverted)
        self.assertTrue(audit.spatially_identical)

    def test_04_spatial_distribution_difference(self):
        different = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0), 1.0
            ),
            self.Point(
                0.0, "EEG", "s2",
                (0.021, 0.0, 0.0), 2.0
            ),
        )

        audit = audit_reactivation_polarity(
            self.reference,
            different,
            voxel_size_m=0.01,
        )

        self.assertFalse(audit.spatially_identical)
        self.assertFalse(audit.polarity_inverted)

    def test_05_time_weighted_requires_duration(self):
        missing = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0), 1.0
            ),
        )

        with self.assertRaisesRegex(
            ValueError, "duration_s"
        ):
            audit_reactivation_polarity(
                missing,
                missing,
                voxel_size_m=0.01,
                weighting_mode="time_weighted",
            )

    def test_06_time_weighted_polarity_inversion(self):
        ref = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0),
                2.0,
                duration_s=0.5,
            ),
        )

        target = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0),
                -2.0,
                duration_s=0.5,
            ),
        )

        audit = audit_reactivation_polarity(
            ref,
            target,
            voxel_size_m=0.01,
            weighting_mode="time_weighted",
        )

        self.assertAlmostEqual(
            audit.spatial_cosine_abs, 1.0
        )
        self.assertAlmostEqual(
            audit.signed_cosine, -1.0
        )
        self.assertTrue(audit.polarity_inverted)

    def test_07_empty_sequence_rejected(self):
        with self.assertRaises(ValueError):
            audit_reactivation_polarity(
                (),
                self.reference,
                voxel_size_m=0.01,
            )

    def test_08_mixed_modalities_rejected(self):
        mixed = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0), 1.0
            ),
            self.Point(
                0.0, "MEG", "m1",
                (0.011, 0.0, 0.0), 2.0
            ),
        )

        with self.assertRaises(ValueError):
            audit_reactivation_polarity(
                mixed,
                mixed,
                voxel_size_m=0.01,
            )

    def test_09_cross_window_modality_mismatch(self):
        meg = (
            self.Point(
                0.0, "MEG", "m1",
                (0.001, 0.0, 0.0), 1.0
            ),
        )

        with self.assertRaisesRegex(
            ValueError, "même modalité"
        ):
            audit_reactivation_polarity(
                self.reference,
                meg,
                voxel_size_m=0.01,
            )

    def test_10_invalid_voxel_size_rejected(self):
        with self.assertRaises(ValueError):
            audit_reactivation_polarity(
                self.reference,
                self.inverted,
                voxel_size_m=0.0,
            )

    def test_11_negative_atol_rejected(self):
        with self.assertRaises(ValueError):
            audit_reactivation_polarity(
                self.reference,
                self.inverted,
                voxel_size_m=0.01,
                atol=-1.0,
            )

    def test_12_two_zero_activity_windows_not_identical(self):
        zero_reference = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0), 0.0
            ),
            self.Point(
                0.0, "EEG", "s2",
                (0.011, 0.0, 0.0), 0.0
            ),
        )

        zero_target = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0), 0.0
            ),
            self.Point(
                0.0, "EEG", "s2",
                (0.011, 0.0, 0.0), 0.0
            ),
        )

        audit = audit_reactivation_polarity(
            zero_reference,
            zero_target,
            voxel_size_m=0.01,
        )

        self.assertEqual(audit.spatial_cosine_abs, 0.0)
        self.assertIsNone(audit.signed_cosine)
        self.assertFalse(audit.spatially_identical)
        self.assertFalse(audit.polarity_inverted)
        self.assertIn(
            "Aucune distribution spatiale normalisée",
            audit.note,
        )

    def test_13_one_zero_activity_window_not_identical(self):
        zero_reference = (
            self.Point(
                0.0, "EEG", "s1",
                (0.001, 0.0, 0.0), 0.0
            ),
        )

        audit = audit_reactivation_polarity(
            zero_reference,
            self.reference,
            voxel_size_m=0.01,
        )

        self.assertEqual(audit.spatial_cosine_abs, 0.0)
        self.assertIsNone(audit.signed_cosine)
        self.assertFalse(audit.spatially_identical)
        self.assertFalse(audit.polarity_inverted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
