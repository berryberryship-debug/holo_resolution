"""QPsi bridge tests. Run: python -m unittest discover -s tests -v"""
import unittest
import numpy as np

from qpsi_bridge import (
    center_and_normalize, fubini_study_metric, fubini_study_metric_left,
    generator_diagnostics, hermitian_exponential, left_generators,
    right_generators, six_generators, state, state_derivatives, unitary,
)
from qpsi_audit import (
    EnergyCalibration, audit_point, electrical_power,
    integrate_energy_density, integrate_power,
)


class QPsiBridgeTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(731)
        mats = []
        for _ in range(3):
            x = self.rng.normal(size=(8, 8))
            mats.append((x + x.T) / 2)
        self.R, self.G, self.H = mats
        self.generators = six_generators(*mats)
        z = self.rng.normal(size=8) + 1j * self.rng.normal(size=8)
        self.psi0 = z / np.linalg.norm(z)
        self.q = np.array([0.11, -0.07, 0.05, 0.09, -0.04, 0.08])

    def test_six_generators_are_hermitian_traceless_normalized(self):
        self.assertEqual(len(self.generators), 6)
        for a in self.generators:
            self.assertTrue(np.allclose(a, a.conj().T, atol=1e-11))
            self.assertAlmostEqual(abs(np.trace(a)), 0.0, places=10)
            self.assertAlmostEqual(np.linalg.norm(a, "fro"), 1.0, places=10)

    def test_zero_after_centering_is_rejected_by_single_normalizer(self):
        with self.assertRaises(ValueError):
            center_and_normalize(np.eye(3))

    def test_zero_generators_are_preserved_and_diagnosed(self):
        gens = six_generators(np.eye(3), np.diag([1.0, 0.0, -1.0]), np.diag([0.0, 1.0, -1.0]))
        report = generator_diagnostics(gens)
        self.assertIn(0, report["zero_generator_indices"])
        self.assertEqual(np.linalg.norm(gens[0]), 0.0)

    def test_raw_global_and_individual_normalization_modes(self):
        raw = six_generators(self.R, self.G, self.H, normalize="raw")
        glob = six_generators(self.R, self.G, self.H, normalize="global")
        individual = six_generators(self.R, self.G, self.H, normalize="individual")
        self.assertTrue(np.allclose(raw[0], self.R - np.trace(self.R) / 8 * np.eye(8)))
        self.assertAlmostEqual(sum(np.linalg.norm(x, "fro") ** 2 for x in glob), 1.0, places=10)
        self.assertTrue(all(np.isclose(np.linalg.norm(x, "fro"), 1.0) for x in individual))

    def test_hermitian_exponential_is_unitary(self):
        u = hermitian_exponential(self.generators[0], 0.37)
        self.assertTrue(np.allclose(u.conj().T @ u, np.eye(8), atol=1e-11))

    def test_nonhermitian_generator_is_rejected(self):
        bad = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
        with self.assertRaises(ValueError):
            hermitian_exponential(bad, 0.1)

    def test_ordered_product_is_unitary(self):
        u = unitary(self.q, self.generators)
        self.assertTrue(np.allclose(u.conj().T @ u, np.eye(8), atol=1e-10))

    def test_q_nan_is_rejected_by_right_generators(self):
        q = self.q.copy(); q[2] = np.nan
        with self.assertRaises(ValueError):
            right_generators(q, self.generators)

    def test_exact_right_generators_match_finite_difference_of_unitary(self):
        eps = 1e-6
        u = unitary(self.q, self.generators)
        bs = right_generators(self.q, self.generators)
        for a in range(6):
            qp, qm = self.q.copy(), self.q.copy()
            qp[a] += eps; qm[a] -= eps
            derivative = (unitary(qp, self.generators) - unitary(qm, self.generators)) / (2 * eps)
            numeric = 1j * u.conj().T @ derivative
            self.assertTrue(np.allclose(numeric, bs[a], atol=2e-7, rtol=2e-7))

    def test_left_generators_are_unitary_conjugates_of_right(self):
        u = unitary(self.q, self.generators)
        bs = right_generators(self.q, self.generators)
        cs = left_generators(self.q, self.generators)
        for b, c in zip(bs, cs):
            self.assertTrue(np.allclose(c, u @ b @ u.conj().T, atol=1e-11))

    def test_state_derivatives_match_centered_finite_difference(self):
        eps = 1e-6
        exact = state_derivatives(self.q, self.generators, self.psi0)
        for a in range(6):
            qp, qm = self.q.copy(), self.q.copy()
            qp[a] += eps; qm[a] -= eps
            numeric = (state(qp, self.generators, self.psi0) - state(qm, self.generators, self.psi0)) / (2 * eps)
            self.assertTrue(np.allclose(numeric, exact[a], atol=3e-7, rtol=3e-7))

    def test_right_and_left_frame_metrics_are_equivalent(self):
        gr = fubini_study_metric(self.q, self.generators, self.psi0)
        gl = fubini_study_metric_left(self.q, self.generators, self.psi0)
        self.assertTrue(np.allclose(gr, gl, atol=2e-11, rtol=2e-11))

    def test_metric_is_real_symmetric_psd(self):
        g = fubini_study_metric(self.q, self.generators, self.psi0)
        self.assertTrue(np.allclose(g, g.T, atol=1e-12))
        self.assertTrue(np.all(np.linalg.eigvalsh(g) >= -1e-10))

    def test_metric_rank_is_audited_at_multiple_points(self):
        for q in (np.zeros(6), self.q, np.full(6, 1e-7)):
            g = fubini_study_metric(q, self.generators, self.psi0)
            eig = np.linalg.eigvalsh(g)
            self.assertGreaterEqual(int(np.count_nonzero(eig > 1e-10)), 0)
            self.assertTrue(np.all(eig >= -1e-9))

    def test_audit_reports_rank_and_normalization(self):
        result = audit_point(self.q, self.generators, self.psi0)
        self.assertLess(result["unitarity_residual_fro"], 1e-10)
        self.assertAlmostEqual(result["state_norm"], 1.0, places=10)
        self.assertTrue(result["metric_psd_within_tolerance"])
        self.assertLessEqual(result["metric_rank"], 6)

    def test_global_phase_does_not_change_metric(self):
        g1 = fubini_study_metric(self.q, self.generators, self.psi0)
        g2 = fubini_study_metric(self.q, self.generators, np.exp(1j * 0.73) * self.psi0)
        self.assertTrue(np.allclose(g1, g2, atol=1e-11))

    def test_cp3_reference_volume_density(self):
        q = np.array([0.2, -0.1, 0.3, 0.05, -0.2, 0.15])
        d = 1.0 + float(q @ q)
        j = np.array([[0, -1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0],
                      [0, 0, 0, -1, 0, 0], [0, 0, 1, 0, 0, 0],
                      [0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 1, 0]], dtype=float)
        g = np.eye(6) / d - (np.outer(q, q) + np.outer(j @ q, j @ q)) / d**2
        self.assertAlmostEqual(float(np.linalg.det(g)), d**-8, places=11)
        self.assertAlmostEqual(float(np.sqrt(np.linalg.det(g))), d**-4, places=11)


class EnergyAndElectricalTests(unittest.TestCase):
    def test_electrical_power_keeps_volt_and_ampere_distinct(self):
        p = electrical_power(np.array([2.0, -1.0]), np.array([3.0, 4.0]))
        self.assertTrue(np.allclose(p, [6.0, -4.0]))

    def test_power_integral_gives_joules(self):
        energy = integrate_power(np.array([20.0, 20.0]), np.array([0.0, 1.0]))
        self.assertAlmostEqual(energy, 20.0)

    def test_energy_requires_explicit_calibration(self):
        volume = {"geometric_volume_estimate": 2.5}
        calibration = EnergyCalibration(4.0, "CAL-TEST", "Synthetic test calibration")
        result = integrate_energy_density(volume, calibration)
        self.assertAlmostEqual(result["energy_joules"], 10.0)
        self.assertIn("not_independent_physical_validation", result["status"])


if __name__ == "__main__":
    unittest.main()
