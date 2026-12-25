
import math
import unittest


def effective_volume(probabilities, cell_volumes):
    """Calcule le volume perceptif effectif en mm³."""
    if len(probabilities) != len(cell_volumes):
        raise ValueError("Les dimensions doivent correspondre.")

    if not probabilities or any(v <= 0 for v in cell_volumes):
        raise ValueError("Les volumes doivent être strictement positifs.")

    if any(p < 0 for p in probabilities):
        raise ValueError("Les probabilités ne peuvent pas être négatives.")

    if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-10):
        raise ValueError("Les probabilités doivent être normalisées.")

    denominator = sum(
        p ** 2 / volume
        for p, volume in zip(probabilities, cell_volumes)
    )

    if denominator <= 0:
        raise ValueError("Dénominateur invalide.")

    return 1.0 / denominator


def proportional_probabilities(cell_volumes):
    """Répartit l'information proportionnellement aux volumes."""
    total = sum(cell_volumes)

    if total <= 0 or any(v <= 0 for v in cell_volumes):
        raise ValueError("Volumes invalides.")

    return [v / total for v in cell_volumes]


class TestPerceptonSubdivisionInvariance(unittest.TestCase):

    def setUp(self):
        self.reference_volume = 1000.0

    def test_01_single_cell(self):
        result = effective_volume([1.0], [1000.0])
        self.assertAlmostEqual(result, 1000.0)

    def test_02_two_equal_cells(self):
        probabilities = [0.5, 0.5]
        volumes = [500.0, 500.0]

        result = effective_volume(probabilities, volumes)

        self.assertAlmostEqual(result, self.reference_volume)

    def test_03_unequal_subdivision(self):
        volumes = [300.0, 700.0]
        probabilities = proportional_probabilities(volumes)

        result = effective_volume(probabilities, volumes)

        self.assertAlmostEqual(result, self.reference_volume)

    def test_04_four_cells(self):
        volumes = [100.0, 200.0, 300.0, 400.0]
        probabilities = proportional_probabilities(volumes)

        result = effective_volume(probabilities, volumes)

        self.assertAlmostEqual(result, self.reference_volume)

    def test_05_many_cells(self):
        volumes = [50.0] * 20
        probabilities = proportional_probabilities(volumes)

        result = effective_volume(probabilities, volumes)

        self.assertAlmostEqual(result, self.reference_volume)

    def test_06_information_conservation(self):
        volumes = [250.0, 250.0, 500.0]
        probabilities = proportional_probabilities(volumes)

        self.assertAlmostEqual(sum(probabilities), 1.0)

        result = effective_volume(probabilities, volumes)
        self.assertAlmostEqual(result, sum(volumes))

    def test_07_invalid_normalization(self):
        with self.assertRaises(ValueError):
            effective_volume([0.4, 0.4], [500.0, 500.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
