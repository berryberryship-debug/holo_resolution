
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
biofield_enfouissement_geometry.py
==================================

BIOFIELD MODEL
Géométrie de la profondeur d'enfouissement informationnel.

Objectifs
---------
1. Définir une frontière magnétique détectable de référence.
2. Construire une couche spatiale extérieure de profondeur paramétrable.
3. Calculer le volume géométrique de cette couche.
4. La subdiviser en cellules radiales non chevauchantes.
5. Préparer le calcul d'un volume perceptif effectif si des
   contributions informationnelles empiriques deviennent disponibles.

IMPORTANT
---------
La frontière magnétique est représentée ici par une sphère équivalente.
C'est une approximation géométrique, pas une description établie
de la distribution réelle du champ magnétique cérébral.

La profondeur de 1 m est une hypothèse de recherche.
Aucune information perceptive n'est présumée présente dans cette couche.

Dépendances : bibliothèque standard Python uniquement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import unittest
from typing import Sequence


MM3_PER_M3 = 1_000_000_000.0
DEFAULT_ENF_DEPTH_M = 1.0
EPSILON = 1e-12


@dataclass(frozen=True)
class DetectionBoundary:
    """
    Frontière sphérique équivalente du champ détectable.

    radius_m :
        Rayon entre le centre géométrique de référence et la
        frontière extérieure du champ détectable.

    threshold_tesla :
        Seuil instrumental utilisé pour définir cette frontière.
        Facultatif : il doit provenir d'une mesure réelle.
    """

    radius_m: float
    threshold_tesla: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("Le rayon doit être positif et fini.")

        if self.threshold_tesla is not None:
            if (
                not math.isfinite(self.threshold_tesla)
                or self.threshold_tesla <= 0
            ):
                raise ValueError(
                    "Le seuil magnétique doit être positif et fini."
                )


@dataclass(frozen=True)
class EnfouissementLayer:
    """
    Couche extérieure mesurée depuis la frontière détectable.
    """

    inner_radius_m: float
    outer_radius_m: float
    depth_m: float

    @property
    def thickness_m(self) -> float:
        return self.outer_radius_m - self.inner_radius_m

    @property
    def volume_m3(self) -> float:
        return (
            4.0
            * math.pi
            / 3.0
            * (
                self.outer_radius_m ** 3
                - self.inner_radius_m ** 3
            )
        )

    @property
    def volume_mm3(self) -> float:
        return self.volume_m3 * MM3_PER_M3


@dataclass(frozen=True)
class RadialCell:
    """
    Cellule sphérique radiale.

    Les cellules sont des coquilles concentriques.
    Leurs volumes ne se chevauchent pas.
    """

    index: int
    inner_radius_m: float
    outer_radius_m: float

    @property
    def volume_m3(self) -> float:
        return (
            4.0
            * math.pi
            / 3.0
            * (
                self.outer_radius_m ** 3
                - self.inner_radius_m ** 3
            )
        )

    @property
    def volume_mm3(self) -> float:
        return self.volume_m3 * MM3_PER_M3


@dataclass(frozen=True)
class SpatialPerceptonResult:
    total_information: float
    effective_volume_mm3: float
    number_of_perceptons: float
    spatial_efficiency: float
    cell_probabilities: tuple[float, ...]
    cell_densities_mm3: tuple[float, ...]


def build_enfouissement_layer(
    boundary: DetectionBoundary,
    depth_m: float = DEFAULT_ENF_DEPTH_M,
) -> EnfouissementLayer:
    """
    Construit la couche située à depth_m au-delà de la frontière.
    """

    if not math.isfinite(depth_m) or depth_m <= 0:
        raise ValueError("La profondeur doit être positive et finie.")

    return EnfouissementLayer(
        inner_radius_m=boundary.radius_m,
        outer_radius_m=boundary.radius_m + depth_m,
        depth_m=depth_m,
    )


def subdivide_layer(
    layer: EnfouissementLayer,
    number_of_cells: int = 10,
) -> tuple[RadialCell, ...]:
    """
    Divise la couche en coquilles radiales d'épaisseur égale.

    Les cellules couvrent toute la couche sans chevauchement.
    """

    if not isinstance(number_of_cells, int) or number_of_cells < 1:
        raise ValueError("Le nombre de cellules doit être un entier >= 1.")

    cells = []

    for i in range(number_of_cells):
        inner = (
            layer.inner_radius_m
            + layer.thickness_m * i / number_of_cells
        )
        outer = (
            layer.inner_radius_m
            + layer.thickness_m * (i + 1) / number_of_cells
        )

        cells.append(
            RadialCell(
                index=i,
                inner_radius_m=inner,
                outer_radius_m=outer,
            )
        )

    return tuple(cells)


def compute_spatial_percepton(
    information_contributions: Sequence[float],
    cells: Sequence[RadialCell],
    reference_mm3: float = 1.0,
) -> SpatialPerceptonResult:
    """
    Calcule le volume effectif à partir de contributions
    informationnelles associées aux cellules spatiales.

    V_P = 1 / sum(p_k² / volume_k)

    où p_k est la contribution normalisée.

    Les contributions doivent être non négatives.
    Elles doivent être associées aux cellules par une méthode
    expérimentale indépendante.
    """

    if len(information_contributions) != len(cells):
        raise ValueError(
            "Le nombre de contributions doit correspondre "
            "au nombre de cellules."
        )

    if not cells:
        raise ValueError("Au moins une cellule est nécessaire.")

    if not math.isfinite(reference_mm3) or reference_mm3 <= 0:
        raise ValueError("La référence volumique doit être positive.")

    contributions = tuple(float(x) for x in information_contributions)

    if any(not math.isfinite(x) or x < 0 for x in contributions):
        raise ValueError(
            "Les contributions doivent être finies et non négatives."
        )

    total = sum(contributions)

    if total <= 0:
        raise ValueError("L'information totale doit être positive.")

    volumes = tuple(cell.volume_mm3 for cell in cells)

    if any(not math.isfinite(v) or v <= 0 for v in volumes):
        raise ValueError("Les volumes cellulaires doivent être positifs.")

    probabilities = tuple(x / total for x in contributions)

    denominator = sum(
        (p ** 2) / volume
        for p, volume in zip(probabilities, volumes)
    )

    if denominator <= 0:
        raise ArithmeticError("Dénominateur volumique invalide.")

    effective_volume = 1.0 / denominator
    total_volume = sum(volumes)

    densities = tuple(
        p / volume
        for p, volume in zip(probabilities, volumes)
    )

    return SpatialPerceptonResult(
        total_information=total,
        effective_volume_mm3=effective_volume,
        number_of_perceptons=effective_volume / reference_mm3,
        spatial_efficiency=effective_volume / total_volume,
        cell_probabilities=probabilities,
        cell_densities_mm3=densities,
    )


def display_geometry(
    boundary: DetectionBoundary,
    layer: EnfouissementLayer,
    cells: Sequence[RadialCell],
) -> None:
    print("=" * 72)
    print("BIOFIELD MODEL — ENFOUISSEMENT INFORMATIONNEL")
    print("=" * 72)

    print("\n[1] FRONTIÈRE MAGNÉTIQUE DE RÉFÉRENCE")
    print(f"Rayon équivalent : {boundary.radius_m:.6f} m")

    if boundary.threshold_tesla is None:
        print("Seuil instrumental : non renseigné")
    else:
        print(
            "Seuil instrumental : "
            f"{boundary.threshold_tesla:.6e} T"
        )

    print("\n[2] COUCHE D'ENFOUISSEMENT")
    print(f"Profondeur extérieure : {layer.depth_m:.6f} m")
    print(f"Rayon intérieur : {layer.inner_radius_m:.6f} m")
    print(f"Rayon extérieur : {layer.outer_radius_m:.6f} m")
    print(f"Volume géométrique : {layer.volume_m3:.9f} m³")
    print(f"Volume géométrique : {layer.volume_mm3:.3f} mm³")

    print("\n[3] SUBDIVISION SPATIALE")
    print(f"Nombre de cellules : {len(cells)}")

    for cell in cells:
        print(
            f"Cellule {cell.index + 1:02d} | "
            f"{cell.inner_radius_m:.6f} à "
            f"{cell.outer_radius_m:.6f} m | "
            f"{cell.volume_m3:.9f} m³"
        )

    print("\n[4] INTERPRÉTATION")
    print("Géométrie : approximation sphérique équivalente.")
    print("Profondeur : hypothèse paramétrable.")
    print("Information perceptive : non mesurée par cette géométrie.")
    print("=" * 72)


# ---------------------------------------------------------------------
# TESTS
# ---------------------------------------------------------------------

class TestEnfouissementGeometry(unittest.TestCase):

    def setUp(self):
        self.boundary = DetectionBoundary(
            radius_m=0.15,
            threshold_tesla=1e-13,
        )
        self.layer = build_enfouissement_layer(
            self.boundary,
            depth_m=1.0,
        )

    def test_01_boundary_positive(self):
        self.assertGreater(self.boundary.radius_m, 0)

    def test_02_depth_is_one_meter(self):
        self.assertAlmostEqual(self.layer.depth_m, 1.0)

    def test_03_outer_radius(self):
        self.assertAlmostEqual(self.layer.outer_radius_m, 1.15)

    def test_04_layer_volume_positive(self):
        self.assertGreater(self.layer.volume_m3, 0)

    def test_05_unit_conversion(self):
        self.assertAlmostEqual(
            self.layer.volume_mm3,
            self.layer.volume_m3 * MM3_PER_M3,
        )

    def test_06_subdivision_count(self):
        cells = subdivide_layer(self.layer, 10)
        self.assertEqual(len(cells), 10)

    def test_07_subdivision_contiguous(self):
        cells = subdivide_layer(self.layer, 10)

        for first, second in zip(cells, cells[1:]):
            self.assertAlmostEqual(
                first.outer_radius_m,
                second.inner_radius_m,
            )

    def test_08_subdivision_conserves_volume(self):
        cells = subdivide_layer(self.layer, 10)
        total = sum(cell.volume_m3 for cell in cells)

        self.assertAlmostEqual(
            total,
            self.layer.volume_m3,
            places=10,
        )

    def test_09_percepton_calculation(self):
        cells = subdivide_layer(self.layer, 3)

        result = compute_spatial_percepton(
            [3.0, 2.0, 1.0],
            cells,
        )

        self.assertGreater(result.effective_volume_mm3, 0)
        self.assertAlmostEqual(
            sum(result.cell_probabilities),
            1.0,
        )

    def test_10_effective_volume_bound(self):
        cells = subdivide_layer(self.layer, 3)

        result = compute_spatial_percepton(
            [3.0, 2.0, 1.0],
            cells,
        )

        total_volume = sum(cell.volume_mm3 for cell in cells)

        self.assertLessEqual(
            result.effective_volume_mm3,
            total_volume + EPSILON,
        )

    def test_11_invalid_depth(self):
        with self.assertRaises(ValueError):
            build_enfouissement_layer(self.boundary, 0)

    def test_12_invalid_cell_count(self):
        with self.assertRaises(ValueError):
            subdivide_layer(self.layer, 0)

    def test_13_negative_information(self):
        cells = subdivide_layer(self.layer, 3)

        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [1.0, -1.0, 2.0],
                cells,
            )

    def test_14_mismatched_lengths(self):
        cells = subdivide_layer(self.layer, 3)

        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [1.0, 2.0],
                cells,
            )

    def test_15_zero_information(self):
        cells = subdivide_layer(self.layer, 3)

        with self.assertRaises(ValueError):
            compute_spatial_percepton(
                [0.0, 0.0, 0.0],
                cells,
            )


def main() -> None:
    boundary = DetectionBoundary(
        radius_m=0.15,
        threshold_tesla=None,
    )

    layer = build_enfouissement_layer(
        boundary,
        depth_m=DEFAULT_ENF_DEPTH_M,
    )

    cells = subdivide_layer(layer, number_of_cells=10)

    display_geometry(boundary, layer, cells)


if __name__ == "__main__":
    main()
