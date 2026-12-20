
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — biofield_spatial_percepton.py

Raccordement entre contributions informationnelles et géométrie spatiale.

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

FORMULATION
-----------
p_k = phi_k / sum(phi_j)

V_P = 1 / sum(p_k**2 / DeltaV_k)

N_P = V_P / V_reference

Les volumes sont exprimés en mm³.
La référence par défaut est de 1 mm³ par percepton.

PRÉCAUTIONS
-----------
- La correspondance entre joueurs de Shapley et cellules spatiales
  est une hypothèse explicite ou positionnelle.
- Les valeurs de Shapley ne déterminent pas, à elles seules,
  une localisation physique.
- Une information totale nulle ne permet pas d'estimer V_P.
- La tolérance géométrique est absolue et exprimée en millimètres.
- Les tests synthétiques valident le comportement logiciel,
  pas une mesure physiologique.

Dépendances : bibliothèque standard Python uniquement.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from typing import Any, Optional, Sequence
import unittest


GEOMETRY_TOL = 1e-9
DEFAULT_PERCEPTON_MM3 = 1.0
AXIS_COUNT = 3


# ===========================================================================
# EXCEPTIONS
# ===========================================================================

class SpatialPerceptonError(ValueError):
    """Erreur générale du module."""


class GeometryValidationError(SpatialPerceptonError):
    """Erreur de validation géométrique."""


class InformationValidationError(SpatialPerceptonError):
    """Erreur de validation informationnelle."""


class MappingValidationError(SpatialPerceptonError):
    """Erreur de correspondance joueur-cellule."""


# ===========================================================================
# VALIDATION NUMÉRIQUE
# ===========================================================================

def _finite_float(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SpatialPerceptonError(
            f"{label} doit être numérique."
        ) from exc

    if not isfinite(result):
        raise SpatialPerceptonError(
            f"{label} doit être fini."
        )

    return result


def validate_geometry_tolerance(tolerance_mm: float) -> float:
    """Valide une tolérance absolue exprimée en millimètres."""
    tolerance = _finite_float(
        tolerance_mm,
        "geometry_tolerance_mm"
    )

    if tolerance < 0.0:
        raise GeometryValidationError(
            "La tolérance géométrique ne peut pas être négative."
        )

    return tolerance


def _validate_triplet(values: Sequence[float], label: str):
    try:
        if len(values) != AXIS_COUNT:
            raise GeometryValidationError(
                f"{label} doit contenir trois valeurs."
            )

        result = tuple(
            _finite_float(values[i], f"{label}[{i}]")
            for i in range(AXIS_COUNT)
        )

    except TypeError as exc:
        raise GeometryValidationError(
            f"{label} doit être une séquence de trois valeurs."
        ) from exc

    return result


# ===========================================================================
# CELLULE SPATIALE
# ===========================================================================

@dataclass(frozen=True)
class SpatialCell:
    """Cellule parallélépipédique alignée sur les axes x, y et z."""

    name: str
    origin_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise GeometryValidationError(
                "Le nom de cellule doit être une chaîne non vide."
            )

        origin = _validate_triplet(
            self.origin_mm,
            "origin_mm"
        )
        size = _validate_triplet(
            self.size_mm,
            "size_mm"
        )

        if any(value <= 0.0 for value in size):
            raise GeometryValidationError(
                "Les dimensions doivent être strictement positives."
            )

        upper = tuple(
            origin[i] + size[i]
            for i in range(AXIS_COUNT)
        )

        if not all(isfinite(value) for value in upper):
            raise GeometryValidationError(
                "Les coordonnées supérieures doivent être finies."
            )

        volume = size[0] * size[1] * size[2]

        if not isfinite(volume) or volume <= 0.0:
            raise GeometryValidationError(
                "Le volume de la cellule doit être fini et positif."
            )

        object.__setattr__(self, "origin_mm", origin)
        object.__setattr__(self, "size_mm", size)

    @property
    def upper_mm(self):
        return tuple(
            self.origin_mm[i] + self.size_mm[i]
            for i in range(AXIS_COUNT)
        )

    @property
    def volume_mm3(self) -> float:
        return (
            self.size_mm[0]
            * self.size_mm[1]
            * self.size_mm[2]
        )


# ===========================================================================
# GÉOMÉTRIE
# ===========================================================================

def cells_overlap(
    first: SpatialCell,
    second: SpatialCell,
    tolerance_mm: float = GEOMETRY_TOL
) -> bool:
    """
    Détecte un chevauchement volumétrique.

    Le contact de frontière est autorisé.
    Une pénétration inférieure ou égale à la tolérance sur au moins
    un axe n'est pas considérée comme un chevauchement.
    """
    tolerance = validate_geometry_tolerance(tolerance_mm)

    if not isinstance(first, SpatialCell):
        raise GeometryValidationError("Cellule initiale invalide.")

    if not isinstance(second, SpatialCell):
        raise GeometryValidationError("Deuxième cellule invalide.")

    upper_a = first.upper_mm
    upper_b = second.upper_mm

    for axis in range(AXIS_COUNT):
        overlap = (
            min(upper_a[axis], upper_b[axis])
            - max(first.origin_mm[axis], second.origin_mm[axis])
        )

        if overlap <= tolerance:
            return False

    return True


def validate_spatial_cells(
    cells: Sequence[SpatialCell],
    geometry_tolerance_mm: float = GEOMETRY_TOL
) -> tuple[SpatialCell, ...]:
    """Valide les cellules, les noms et l'absence de chevauchement."""
    tolerance = validate_geometry_tolerance(
        geometry_tolerance_mm
    )

    try:
        result = tuple(cells)
    except TypeError as exc:
        raise GeometryValidationError(
            "Les cellules doivent former une séquence."
        ) from exc

    if not result:
        raise GeometryValidationError(
            "Au moins une cellule est nécessaire."
        )

    if any(not isinstance(cell, SpatialCell) for cell in result):
        raise GeometryValidationError(
            "Chaque élément doit être une SpatialCell."
        )

    names = [cell.name for cell in result]

    if len(names) != len(set(names)):
        raise GeometryValidationError(
            "Les noms de cellules doivent être uniques."
        )

    for i in range(len(result)):
        for j in range(i + 1, len(result)):
            if cells_overlap(result[i], result[j], tolerance):
                raise GeometryValidationError(
                    f"Chevauchement entre {result[i].name} "
                    f"et {result[j].name}."
                )

    return result


# ===========================================================================
# CONTRIBUTIONS INFORMATIONNELLES
# ===========================================================================

def _normalize_contributions(phi: Sequence[float]):
    """
    Normalise des contributions finies et non négatives.

    La mise à l'échelle préalable réduit les risques de débordement
    numérique pendant la normalisation.
    """
    try:
        values = tuple(
            _finite_float(value, f"phi[{i}]")
            for i, value in enumerate(phi)
        )
    except TypeError as exc:
        raise InformationValidationError(
            "Les contributions doivent former une séquence."
        ) from exc

    if not values:
        raise InformationValidationError(
            "La séquence de contributions est vide."
        )

    if any(value < 0.0 for value in values):
        raise InformationValidationError(
            "Les contributions doivent être non négatives."
        )

    maximum = max(values)

    if maximum == 0.0:
        raise InformationValidationError(
            "Information totale nulle : volume effectif non estimable."
        )

    scaled = tuple(value / maximum for value in values)
    scaled_total = fsum(scaled)

    if not isfinite(scaled_total) or scaled_total <= 0.0:
        raise InformationValidationError(
            "Somme normalisée invalide."
        )

    probabilities = tuple(
        value / scaled_total
        for value in scaled
    )

    if not all(isfinite(p) and p >= 0.0 for p in probabilities):
        raise InformationValidationError(
            "Probabilités normalisées invalides."
        )

    return values, probabilities


# ===========================================================================
# CORRESPONDANCE SHAPLEY-CELLULE
# ===========================================================================

def _resolve_mapping(
    mapping: Optional[Sequence[str]],
    cells: tuple[SpatialCell, ...],
    contribution_count: int
):
    """
    Résout la correspondance entre chaque contribution et une cellule.

    Si mapping est absent, l'ordre positionnel est utilisé.
    Cette correspondance est une hypothèse de modélisation.

    Si mapping est fourni, il doit être une permutation exacte
    des noms de cellules.
    """
    cell_names = tuple(cell.name for cell in cells)

    if contribution_count != len(cells):
        raise MappingValidationError(
            "Le nombre de contributions doit correspondre "
            "au nombre de cellules."
        )

    if mapping is None:
        return cell_names, False

    try:
        resolved = tuple(mapping)
    except TypeError as exc:
        raise MappingValidationError(
            "La correspondance doit être une séquence de noms."
        ) from exc

    if len(resolved) != contribution_count:
        raise MappingValidationError(
            "La correspondance doit contenir un nom par contribution."
        )

    if any(not isinstance(name, str) or not name.strip()
           for name in resolved):
        raise MappingValidationError(
            "Chaque nom de cellule doit être une chaîne non vide."
        )

    if len(set(resolved)) != len(resolved):
        raise MappingValidationError(
            "La correspondance contient des noms dupliqués."
        )

    if set(resolved) != set(cell_names):
        raise MappingValidationError(
            "La correspondance doit être une permutation exacte "
            "des cellules fournies."
        )

    return resolved, True


# ===========================================================================
# RÉSULTAT
# ===========================================================================

@dataclass(frozen=True)
class SpatialPerceptonResult:
    information_bits: tuple[float, ...]
    probabilities: tuple[float, ...]
    densities_per_mm3: tuple[float, ...]
    cell_volumes_mm3: tuple[float, ...]
    total_spatial_volume_mm3: float
    effective_volume_mm3: float
    percepton_reference_mm3: float
    percepton_count: float
    spatial_efficiency: float

    # Champs ajoutés avec valeurs par défaut pour préserver
    # la compatibilité des constructions positionnelles antérieures.
    shapley_player_to_cell: tuple[str, ...] = ()
    mapping_is_explicit: bool = False

    @property
    def information_density_uniformity(self) -> float:
        """
        Rapport min/max des densités informationnelles.

        Indicateur descriptif interne, et non coefficient universel
        d'uniformité.
        """
        if not self.densities_per_mm3:
            return 0.0

        maximum = max(self.densities_per_mm3)

        if maximum <= 0.0:
            return 0.0

        return min(self.densities_per_mm3) / maximum

    @property
    def effective_volume_ratio(self) -> float:
        """Rapport entre volume effectif et volume spatial total."""
        if self.total_spatial_volume_mm3 <= 0.0:
            return 0.0

        return (
            self.effective_volume_mm3
            / self.total_spatial_volume_mm3
        )


# ===========================================================================
# CALCUL PRINCIPAL
# ===========================================================================

def compute_spatial_percepton(
    phi: Sequence[float],
    cells: Sequence[SpatialCell],
    percepton_reference_mm3: float = DEFAULT_PERCEPTON_MM3,
    shapley_player_to_cell: Optional[Sequence[str]] = None,
    geometry_tolerance_mm: float = GEOMETRY_TOL
) -> SpatialPerceptonResult:
    """
    Calcule le volume effectif spatial associé aux contributions.

    Paramètres
    ----------
    phi:
        Contributions informationnelles non négatives.

    cells:
        Cellules spatiales sans chevauchement volumétrique.

    percepton_reference_mm3:
        Volume de référence d'un percepton.

    shapley_player_to_cell:
        Nom de la cellule associée à chaque contribution, dans l'ordre
        des joueurs de Shapley. Si absent, l'ordre positionnel est
        utilisé et signalé comme hypothèse.

    geometry_tolerance_mm:
        Tolérance géométrique absolue en millimètres.
    """
    reference = _finite_float(
        percepton_reference_mm3,
        "percepton_reference_mm3"
    )

    if reference <= 0.0:
        raise SpatialPerceptonError(
            "La référence du percepton doit être positive."
        )

    tolerance = validate_geometry_tolerance(
        geometry_tolerance_mm
    )

    validated_cells = validate_spatial_cells(
        cells,
        tolerance
    )

    values, original_probabilities = _normalize_contributions(phi)

    mapping, mapping_is_explicit = _resolve_mapping(
        shapley_player_to_cell,
        validated_cells,
        len(values)
    )

    # Les probabilités sont réordonnées selon l'ordre des cellules.
    probability_by_cell = {
        mapping[i]: original_probabilities[i]
        for i in range(len(mapping))
    }

    probabilities = tuple(
        probability_by_cell[cell.name]
        for cell in validated_cells
    )

    cell_volumes = tuple(
        cell.volume_mm3
        for cell in validated_cells
    )

    total_volume = fsum(cell_volumes)

    if not isfinite(total_volume) or total_volume <= 0.0:
        raise GeometryValidationError(
            "Le volume spatial total doit être fini et positif."
        )

    densities = tuple(
        probabilities[i] / cell_volumes[i]
        for i in range(len(validated_cells))
    )

    inverse_terms = tuple(
        (probabilities[i] ** 2) / cell_volumes[i]
        for i in range(len(validated_cells))
    )

    try:
        inverse_effective_volume = fsum(inverse_terms)
    except OverflowError as exc:
        raise ArithmeticError(
            "Débordement pendant le calcul du volume effectif."
        ) from exc

    if (
        not isfinite(inverse_effective_volume)
        or inverse_effective_volume <= 0.0
    ):
        raise ArithmeticError(
            "Dénominateur du volume effectif invalide."
        )

    effective_volume = 1.0 / inverse_effective_volume

    if not isfinite(effective_volume) or effective_volume <= 0.0:
        raise ArithmeticError(
            "Le volume effectif calculé est invalide."
        )

    # Par l'inégalité de Cauchy-Schwarz :
    # 1 / sum(p_k² / DeltaV_k) <= sum(DeltaV_k)
    if effective_volume > total_volume:
        if effective_volume - total_volume <= (
            1e-12 * max(1.0, total_volume)
        ):
            effective_volume = total_volume
        else:
            raise ArithmeticError(
                "Le volume effectif dépasse le volume spatial total."
            )

    percepton_count = effective_volume / reference

    spatial_efficiency = (
        effective_volume / total_volume
    )

    return SpatialPerceptonResult(
        information_bits=values,
        probabilities=probabilities,
        densities_per_mm3=densities,
        cell_volumes_mm3=cell_volumes,
        total_spatial_volume_mm3=total_volume,
        effective_volume_mm3=effective_volume,
        percepton_reference_mm3=reference,
        percepton_count=percepton_count,
        spatial_efficiency=spatial_efficiency,
        shapley_player_to_cell=mapping,
        mapping_is_explicit=mapping_is_explicit,
    )


# ===========================================================================
# ADAPTATEUR ALLOCATEUR
# ===========================================================================

def estimate_from_allocator(
    allocator: Any,
    cells: Sequence[SpatialCell],
    percepton_reference_mm3: float = DEFAULT_PERCEPTON_MM3,
    shapley_player_to_cell: Optional[Sequence[str]] = None,
    geometry_tolerance_mm: float = GEOMETRY_TOL
) -> SpatialPerceptonResult:
    """
    Extrait les contributions d'un allocateur compatible.

    L'allocateur doit exposer une méthode compute_shapley_values().
    """
    method = getattr(
        allocator,
        "compute_shapley_values",
        None
    )

    if not callable(method):
        raise TypeError(
            "L'allocateur doit exposer "
            "compute_shapley_values()."
        )

    contributions = method()

    return compute_spatial_percepton(
        phi=contributions,
        cells=cells,
        percepton_reference_mm3=percepton_reference_mm3,
        shapley_player_to_cell=shapley_player_to_cell,
        geometry_tolerance_mm=geometry_tolerance_mm,
    )


# ===========================================================================
# AFFICHAGE
# ===========================================================================

def print_result(
    result: SpatialPerceptonResult,
    cells: Sequence[SpatialCell]
) -> None:
    """Affiche les résultats et le statut de la correspondance spatiale."""
    print("\nBIOFIELD MODEL — RÉSULTAT SPATIAL")
    print("=" * 48)

    print(f"Volume spatial total : "
          f"{result.total_spatial_volume_mm3:.9f} mm³")

    print(f"Volume effectif : "
          f"{result.effective_volume_mm3:.9f} mm³")

    print(f"Référence percepton : "
          f"{result.percepton_reference_mm3:.9f} mm³")

    print(f"Nombre de perceptons : "
          f"{result.percepton_count:.9f}")

    print(f"Efficacité spatiale : "
          f"{result.spatial_efficiency:.9f}")

    print(f"Uniformité descriptive : "
          f"{result.information_density_uniformity:.9f}")

    print("\nCorrespondance joueur-cellule :")

    if result.shapley_player_to_cell:
        for index, cell_name in enumerate(
            result.shapley_player_to_cell
        ):
            print(f"  Joueur {index} -> cellule {cell_name}")
    else:
        print("  Correspondance non renseignée.")

    if result.mapping_is_explicit:
        print("Statut : correspondance explicitement fournie.")
    else:
        print(
            "Statut : correspondance positionnelle supposée, "
            "non établie expérimentalement."
        )

    print("\nDensités informationnelles :")

    cell_by_name = {cell.name: cell for cell in cells}

    for cell, density in zip(cells, result.densities_per_mm3):
        print(
            f"  {cell.name}: {density:.12g} bits/mm³"
        )

    print("=" * 48)


# ===========================================================================
# DÉMONSTRATION
# ===========================================================================

def run_demo() -> SpatialPerceptonResult:
    """Exécute une démonstration synthétique."""
    cells = (
        SpatialCell(
            name="A",
            origin_mm=(0.0, 0.0, 0.0),
            size_mm=(10.0, 10.0, 10.0),
        ),
        SpatialCell(
            name="B",
            origin_mm=(10.0, 0.0, 0.0),
            size_mm=(10.0, 10.0, 10.0),
        ),
        SpatialCell(
            name="C",
            origin_mm=(20.0, 0.0, 0.0),
            size_mm=(10.0, 10.0, 10.0),
        ),
    )

    contributions = (0.5, 0.3, 0.2)

    result = compute_spatial_percepton(
        contributions,
        cells,
        shapley_player_to_cell=("A", "B", "C"),
    )

    print_result(result, cells)
    return result


# ===========================================================================
# TESTS
# ===========================================================================

class TestSpatialCell(unittest.TestCase):

    def test_cell_volume(self):
        cell = SpatialCell("A", (0, 0, 0), (10, 10, 10))
        self.assertAlmostEqual(cell.volume_mm3, 1000.0)

    def test_upper_coordinates(self):
        cell = SpatialCell("A", (1, 2, 3), (4, 5, 6))
        self.assertEqual(cell.upper_mm, (5.0, 7.0, 9.0))

    def test_invalid_name(self):
        with self.assertRaises(GeometryValidationError):
            SpatialCell("", (0, 0, 0), (1, 1, 1))

    def test_invalid_size(self):
        with self.assertRaises(GeometryValidationError):
            SpatialCell("A", (0, 0, 0), (1, 0, 1))

    def test_invalid_origin_length(self):
        with self.assertRaises(GeometryValidationError):
            SpatialCell("A", (0, 0), (1, 1, 1))

    def test_nonfinite_coordinate(self):
        with self.assertRaises(SpatialPerceptonError):
            SpatialCell("A", (0, 0, float("inf")), (1, 1, 1))


class TestGeometry(unittest.TestCase):

    def test_adjacent_cells_do_not_overlap(self):
        a = SpatialCell("A", (0, 0, 0), (10, 10, 10))
        b = SpatialCell("B", (10, 0, 0), (10, 10, 10))
        self.assertFalse(cells_overlap(a, b))

    def test_overlapping_cells(self):
        a = SpatialCell("A", (0, 0, 0), (10, 10, 10))
        b = SpatialCell("B", (9, 0, 0), (10, 10, 10))
        self.assertTrue(cells_overlap(a, b))

    def test_separated_cells(self):
        a = SpatialCell("A", (0, 0, 0), (10, 10, 10))
        b = SpatialCell("B", (11, 0, 0), (10, 10, 10))
        self.assertFalse(cells_overlap(a, b))

    def test_duplicate_names(self):
        cells = (
            SpatialCell("A", (0, 0, 0), (1, 1, 1)),
            SpatialCell("A", (1, 0, 0), (1, 1, 1)),
        )
        with self.assertRaises(GeometryValidationError):
            validate_spatial_cells(cells)

    def test_overlap_validation(self):
        cells = (
            SpatialCell("A", (0, 0, 0), (2, 2, 2)),
            SpatialCell("B", (1, 0, 0), (2, 2, 2)),
        )
        with self.assertRaises(GeometryValidationError):
            validate_spatial_cells(cells)

    def test_invalid_tolerance(self):
        with self.assertRaises(GeometryValidationError):
            validate_geometry_tolerance(-1.0)

    def test_configurable_tolerance(self):
        a = SpatialCell("A", (0, 0, 0), (10, 10, 10))
        b = SpatialCell(
            "B",
            (10.0 - 5e-10, 0, 0),
            (10, 10, 10)
        )

        self.assertFalse(cells_overlap(a, b, 1e-9))
        self.assertTrue(cells_overlap(a, b, 0.0))

    def test_invalid_tolerance_in_compute(self):
        cells = (
            SpatialCell("A", (0, 0, 0), (1, 1, 1)),
        )
        with self.assertRaises(GeometryValidationError):
            compute_spatial_percepton(
                (1.0,),
                cells,
                geometry_tolerance_mm=-1.0
            )


class TestInformationValidation(unittest.TestCase):

    def setUp(self):
        self.cells = (
            SpatialCell("A", (0, 0, 0), (10, 10, 10)),
            SpatialCell("B", (10, 0, 0), (10, 10, 10)),
        )

    def test_empty_contributions(self):
        with self.assertRaises(InformationValidationError):
            compute_spatial_percepton((), self.cells)

    def test_negative_contribution(self):
        with self.assertRaises(InformationValidationError):
            compute_spatial_percepton((1.0, -1.0), self.cells)

    def test_zero_total_information(self):
        with self.assertRaises(InformationValidationError):
            compute_spatial_percepton((0.0, 0.0), self.cells)

    def test_nonfinite_contribution(self):
        with self.assertRaises(InformationValidationError):
            compute_spatial_percepton(
                (1.0, float("nan")),
                self.cells
            )

    def test_wrong_contribution_count(self):
        with self.assertRaises(MappingValidationError):
            compute_spatial_percepton((1.0,), self.cells)

    def test_invalid_reference(self):
        with self.assertRaises(SpatialPerceptonError):
            compute_spatial_percepton(
                (1.0, 1.0),
                self.cells,
                percepton_reference_mm3=0.0
            )


class TestVolumeInvariants(unittest.TestCase):

    def setUp(self):
        self.cells = (
            SpatialCell("A", (0, 0, 0), (10, 10, 10)),
            SpatialCell("B", (10, 0, 0), (10, 10, 10)),
        )

    def test_equal_contributions_equal_cells(self):
        result = compute_spatial_percepton(
            (1.0, 1.0),
            self.cells
        )
        self.assertAlmostEqual(
            result.effective_volume_mm3,
            2000.0
        )

    def test_single_cell(self):
        cell = (
            SpatialCell("A", (0, 0, 0), (10, 10, 10)),
        )
        result = compute_spatial_percepton((1.0,), cell)
        self.assertAlmostEqual(
            result.effective_volume_mm3,
            1000.0
        )

    def test_concentrated_information(self):
        result = compute_spatial_percepton(
            (1.0, 0.0),
            self.cells
        )
        self.assertAlmostEqual(
            result.effective_volume_mm3,
            1000.0
        )

    def test_volume_not_above_spatial_volume(self):
        result = compute_spatial_percepton(
            (0.7, 0.3),
            self.cells
        )
        self.assertLessEqual(
            result.effective_volume_mm3,
            result.total_spatial_volume_mm3
        )

    def test_effective_volume_ratio_bounds(self):
        result = compute_spatial_percepton(
            (0.7, 0.3),
            self.cells
        )
        self.assertGreaterEqual(result.effective_volume_ratio, 0.0)
        self.assertLessEqual(result.effective_volume_ratio, 1.0)

    def test_reference_changes_count_not_volume(self):
        a = compute_spatial_percepton(
            (1.0, 1.0),
            self.cells,
            percepton_reference_mm3=1.0
        )
        b = compute_spatial_percepton(
            (1.0, 1.0),
            self.cells,
            percepton_reference_mm3=2.0
        )
        self.assertAlmostEqual(
            a.effective_volume_mm3,
            b.effective_volume_mm3
        )
        self.assertAlmostEqual(
            a.percepton_count / 2.0,
            b.percepton_count
        )

    def test_scale_invariance_of_contributions(self):
        a = compute_spatial_percepton(
            (1.0, 3.0),
            self.cells
        )
        b = compute_spatial_percepton(
            (10.0, 30.0),
            self.cells
        )
        self.assertAlmostEqual(
            a.effective_volume_mm3,
            b.effective_volume_mm3
        )

    def test_translation_invariance(self):
        translated = (
            SpatialCell("A", (100, 200, 300), (10, 10, 10)),
            SpatialCell("B", (110, 200, 300), (10, 10, 10)),
        )

        a = compute_spatial_percepton(
            (1.0, 3.0),
            self.cells
        )
        b = compute_spatial_percepton(
            (1.0, 3.0),
            translated
        )

        self.assertAlmostEqual(
            a.effective_volume_mm3,
            b.effective_volume_mm3
        )

    def test_unequal_cell_volumes(self):
        cells = (
            SpatialCell("A", (0, 0, 0), (10, 10, 10)),
            SpatialCell("B", (10, 0, 0), (20, 10, 10)),
        )

        result = compute_spatial_percepton(
            (1.0, 1.0),
            cells
        )

        expected = 1.0 / (
            (0.5 ** 2 / 1000.0)
            + (0.5 ** 2 / 2000.0)
        )

        self.assertAlmostEqual(
            result.effective_volume_mm3,
            expected
        )

    def test_uniform_density_for_proportional_information(self):
        cells = (
            SpatialCell("A", (0, 0, 0), (10, 10, 10)),
            SpatialCell("B", (10, 0, 0), (20, 10, 10)),
        )

        # Les probabilités sont proportionnelles aux volumes.
        result = compute_spatial_percepton(
            (1.0, 2.0),
            cells
        )

        self.assertAlmostEqual(
            result.information_density_uniformity,
            1.0
        )


class TestSpatialMapping(unittest.TestCase):

    def setUp(self):
        self.cells = (
            SpatialCell("A", (0, 0, 0), (10, 10, 10)),
            SpatialCell("B", (10, 0, 0), (10, 10, 10)),
        )

    def test_implicit_mapping_is_flagged(self):
        result = compute_spatial_percepton(
            (1.0, 0.0),
            self.cells
        )

        self.assertFalse(result.mapping_is_explicit)
        self.assertEqual(
            result.shapley_player_to_cell,
            ("A", "B")
        )

    def test_explicit_mapping_reorders_contributions(self):
        result = compute_spatial_percepton(
            (1.0, 0.0),
            self.cells,
            shapley_player_to_cell=("B", "A")
        )

        self.assertTrue(result.mapping_is_explicit)
        self.assertEqual(
            result.shapley_player_to_cell,
            ("B", "A")
        )

        # La contribution du premier joueur est associée à B.
        self.assertAlmostEqual(result.probabilities[0], 0.0)
        self.assertAlmostEqual(result.probabilities[1], 1.0)

        self.assertAlmostEqual(
            result.effective_volume_mm3,
            1000.0
        )

    def test_duplicate_mapping_rejected(self):
        with self.assertRaises(MappingValidationError):
            compute_spatial_percepton(
                (1.0, 1.0),
                self.cells,
                shapley_player_to_cell=("A", "A")
            )

    def test_unknown_mapping_rejected(self):
        with self.assertRaises(MappingValidationError):
            compute_spatial_percepton(
                (1.0, 1.0),
                self.cells,
                shapley_player_to_cell=("A", "C")
            )

    def test_mapping_length_rejected(self):
        with self.assertRaises(MappingValidationError):
            compute_spatial_percepton(
                (1.0, 1.0),
                self.cells,
                shapley_player_to_cell=("A",)
            )


# ===========================================================================
# ALLOCATEUR FICTIF POUR TESTS
# ===========================================================================

class MockAllocator:

    def __init__(self, values):
        self.values = values

    def compute_shapley_values(self):
        return self.values


class TestAllocatorAdapter(unittest.TestCase):

    def setUp(self):
        self.cells = (
            SpatialCell("A", (0, 0, 0), (10, 10, 10)),
            SpatialCell("B", (10, 0, 0), (10, 10, 10)),
        )

    def test_valid_allocator(self):
        allocator = MockAllocator((1.0, 1.0))
        result = estimate_from_allocator(
            allocator,
            self.cells
        )

        self.assertAlmostEqual(
            result.effective_volume_mm3,
            2000.0
        )

    def test_allocator_with_explicit_mapping(self):
        allocator = MockAllocator((1.0, 0.0))

        result = estimate_from_allocator(
            allocator,
            self.cells,
            shapley_player_to_cell=("B", "A")
        )

        self.assertTrue(result.mapping_is_explicit)
        self.assertAlmostEqual(
            result.probabilities[1],
            1.0
        )

    def test_invalid_allocator(self):
        with self.assertRaises(TypeError):
            estimate_from_allocator(
                object(),
                self.cells
            )


# ===========================================================================
# EXÉCUTION DES TESTS
# ===========================================================================

def run_tests() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromModule(
        __import__(__name__)
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    return result.wasSuccessful()


def main() -> int:
    print("BIOFIELD MODEL — Spatial Percepton")
    print("Démonstration synthétique\n")

    run_demo()

    print("\nExécution des tests intégrés :")
    success = run_tests()

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
