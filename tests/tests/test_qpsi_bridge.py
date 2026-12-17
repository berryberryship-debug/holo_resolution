
"""Comprehensive tests for the independent QPsi bridge and numerical audits.

Run from the repository root:
    python -m unittest discover -s tests -v

The suite validates mathematical identities, numerical invariants,
input rejection, reproducibility and serialization.

These tests do not constitute experimental or independent physical
validation of the model.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qpsi_bridge import (
    center_and_normalize,
    fubini_study_metric,
    fubini_study_metric_left,
    generator_diagnostics,
    hermitian_exponential,
    left_generators,
    lie_closure_audit,
    load_v74_npz,
    reference_state,
    right_generators,
    six_generators,
    state,
    state_derivatives,
    traceless_part,
    unitary,
)

from qpsi_audit import (
    EnergyCalibration,
    audit_point,
    electrical_power,
    integrate_energy_density,
    integrate_geometric_volume,
    integrate_power,
    write_json_report,
)


# ============================================================================
# Shared test fixtures
# ============================================================================

class QPsiFixture(unittest.TestCase):
    """Deterministic shared numerical fixture."""

    def setUp(self):
        self.rng = np.random.default_rng(731)

        matrices = []

        for _ in range(3):
            x = self.rng.normal(size=(8, 8))
            matrices.append(0.5 * (x + x.T))

        self.R, self.G, self.H = matrices

        self.generators = six_generators(
            self.R,
            self.G,
            self.H,
        )

        z = (
            self.rng.normal(size=8)
            + 1j * self.rng.normal(size=8)
        )

        self.psi0 = z / np.linalg.norm(z)

        self.q = np.array(
            [0.11, -0.07, 0.05, 0.09, -0.04, 0.08],
            dtype=float,
        )

    def assertFiniteArray(self, value):
        self.assertTrue(np.all(np.isfinite(value)))


# ============================================================================
# Generator construction and normalization
# ============================================================================

class GeneratorConstructionTests(QPsiFixture):

    def test_six_generators_count(self):
        self.assertEqual(len(self.generators), 6)

    def test_six_generators_are_hermitian(self):
        for generator in self.generators:
            self.assertTrue(
                np.allclose(
                    generator,
                    generator.conj().T,
                    atol=1e-11,
                    rtol=1e-11,
                )
            )

    def test_six_generators_are_traceless(self):
        for generator in self.generators:
            self.assertLess(
                abs(np.trace(generator)),
                1e-10,
            )

    def test_individual_normalization(self):
        for generator in self.generators:
            self.assertAlmostEqual(
                float(np.linalg.norm(generator, ord="fro")),
                1.0,
                places=10,
            )

    def test_raw_normalization_preserves_centered_input(self):
        raw = six_generators(
            self.R,
            self.G,
            self.H,
            normalize="raw",
        )

        expected = traceless_part(self.R)

        self.assertTrue(
            np.allclose(raw[0], expected, atol=1e-12)
        )

    def test_global_normalization_has_unit_total_squared_norm(self):
        generators = six_generators(
            self.R,
            self.G,
            self.H,
            normalize="global",
        )

        total = sum(
            np.linalg.norm(g, ord="fro") ** 2
            for g in generators
        )

        self.assertAlmostEqual(
            float(total),
            1.0,
            places=10,
        )

    def test_boolean_normalization_compatibility(self):
        individual = six_generators(
            self.R,
            self.G,
            self.H,
            normalize=True,
        )

        raw = six_generators(
            self.R,
            self.G,
            self.H,
            normalize=False,
        )

        expected_individual = six_generators(
            self.R,
            self.G,
            self.H,
            normalize="individual",
        )

        expected_raw = six_generators(
            self.R,
            self.G,
            self.H,
            normalize="raw",
        )

        for a, b in zip(individual, expected_individual):
            self.assertTrue(np.allclose(a, b))

        for a, b in zip(raw, expected_raw):
            self.assertTrue(np.allclose(a, b))

    def test_zero_generator_is_preserved(self):
        generators = six_generators(
            np.eye(3),
            np.diag([1.0, 0.0, -1.0]),
            np.diag([0.0, 1.0, -1.0]),
        )

        self.assertEqual(
            float(np.linalg.norm(generators[0])),
            0.0,
        )

    def test_zero_generator_is_diagnosed(self):
        generators = six_generators(
            np.eye(3),
            np.diag([1.0, 0.0, -1.0]),
            np.diag([0.0, 1.0, -1.0]),
        )

        report = generator_diagnostics(generators)

        self.assertIn(
            0,
            report["zero_generator_indices"],
        )

        self.assertEqual(
            report["generator_count"],
            6,
        )

    def test_generator_diagnostics_report_span_rank(self):
        generators = (
            np.diag([1.0, -1.0]),
            np.diag([2.0, -2.0]),
        )

        report = generator_diagnostics(generators)

        self.assertEqual(
            report["linear_span_rank"],
            1,
        )

    def test_center_and_normalize(self):
        matrix = np.array(
            [
                [2.0, 1.0],
                [1.0, 4.0],
            ]
        )

        result = center_and_normalize(matrix)

        self.assertAlmostEqual(
            abs(np.trace(result)),
            0.0,
            places=12,
        )

        self.assertAlmostEqual(
            np.linalg.norm(result, ord="fro"),
            1.0,
            places=12,
        )

    def test_traceless_part_removes_scalar_component(self):
        matrix = self.R + 3.5 * np.eye(8)

        result = traceless_part(matrix)

        self.assertTrue(
            np.allclose(
                result,
                traceless_part(self.R),
                atol=1e-11,
            )
        )

    def test_zero_after_centering_is_rejected(self):
        with self.assertRaises(ValueError):
            center_and_normalize(np.eye(3))

    def test_invalid_normalization_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            six_generators(
                self.R,
                self.G,
                self.H,
                normalize="unknown",
            )

    def test_incompatible_matrix_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            six_generators(
                np.eye(2),
                np.eye(3),
                np.eye(2),
            )

    def test_nonhermitian_input_is_rejected(self):
        bad = np.array(
            [
                [0.0, 1.0],
                [0.0, 0.0],
            ]
        )

        with self.assertRaises(ValueError):
            six_generators(
                bad,
                np.eye(2),
                np.eye(2),
            )

    def test_invalid_zero_tolerance_is_rejected(self):
        for tolerance in (-1.0, np.nan, np.inf):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    center_and_normalize(
                        self.R,
                        zero_tol=tolerance,
                    )


# ============================================================================
# Hermitian exponential and unitary evolution
# ============================================================================

class UnitaryEvolutionTests(QPsiFixture):

    def test_hermitian_exponential_is_unitary(self):
        result = hermitian_exponential(
            self.generators[0],
            0.37,
        )

        identity = np.eye(8)

        self.assertTrue(
            np.allclose(
                result.conj().T @ result,
                identity,
                atol=1e-11,
            )
        )

    def test_zero_coordinate_returns_identity(self):
        result = hermitian_exponential(
            self.generators[0],
            0.0,
        )

        self.assertTrue(
            np.allclose(
                result,
                np.eye(8),
                atol=1e-12,
            )
        )

    def test_negative_coordinate_is_adjoint(self):
        positive = hermitian_exponential(
            self.generators[0],
            0.31,
        )

        negative = hermitian_exponential(
            self.generators[0],
            -0.31,
        )

        self.assertTrue(
            np.allclose(
                negative,
                positive.conj().T,
                atol=1e-11,
            )
        )

    def test_nonhermitian_generator_is_rejected(self):
        bad = np.array(
            [
                [0.0, 1.0],
                [0.0, 0.0],
            ],
            dtype=complex,
        )

        with self.assertRaises(ValueError):
            hermitian_exponential(bad, 0.1)

    def test_complex_coordinate_is_rejected(self):
        with self.assertRaises(ValueError):
            hermitian_exponential(
                self.generators[0],
                0.1 + 0j,
            )

    def test_nonfinite_coordinate_is_rejected(self):
        for coordinate in (np.nan, np.inf, -np.inf):
            with self.subTest(coordinate=coordinate):
                with self.assertRaises(ValueError):
                    hermitian_exponential(
                        self.generators[0],
                        coordinate,
                    )

    def test_ordered_product_is_unitary(self):
        result = unitary(
            self.q,
            self.generators,
        )

        self.assertTrue(
            np.allclose(
                result.conj().T @ result,
                np.eye(8),
                atol=1e-10,
            )
        )

    def test_zero_coordinates_return_identity(self):
        result = unitary(
            np.zeros(6),
            self.generators,
        )

        self.assertTrue(
            np.allclose(
                result,
                np.eye(8),
                atol=1e-11,
            )
        )

    def test_q_nan_is_rejected(self):
        q = self.q.copy()
        q[2] = np.nan

        with self.assertRaises(ValueError):
            unitary(q, self.generators)

    def test_q_complex_is_rejected(self):
        q = self.q.astype(complex)
        q[0] += 0j

        with self.assertRaises(ValueError):
            unitary(q, self.generators)

    def test_wrong_coordinate_count_is_rejected(self):
        with self.assertRaises(ValueError):
            unitary(
                np.zeros(5),
                self.generators,
            )

    def test_two_dimensional_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            unitary(
                self.q.reshape(2, 3),
                self.generators,
            )

    def test_state_remains_normalized(self):
        result = state(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertAlmostEqual(
            float(np.linalg.norm(result)),
            1.0,
            places=11,
        )

    def test_zero_initial_state_is_rejected(self):
        with self.assertRaises(ValueError):
            state(
                self.q,
                self.generators,
                np.zeros(8, dtype=complex),
            )

    def test_wrong_initial_state_dimension_is_rejected(self):
        with self.assertRaises(ValueError):
            state(
                self.q,
                self.generators,
                np.ones(7, dtype=complex),
            )

    def test_reference_state_is_reproducible(self):
        first = reference_state(8, seed=1234)
        second = reference_state(8, seed=1234)

        self.assertTrue(np.array_equal(first, second))

    def test_reference_state_is_normalized(self):
        result = reference_state(8)

        self.assertAlmostEqual(
            float(np.linalg.norm(result)),
            1.0,
            places=12,
        )

    def test_invalid_reference_dimension_is_rejected(self):
        for dimension in (0, 1, -2, 2.5, True):
            with self.subTest(dimension=dimension):
                with self.assertRaises(ValueError):
                    reference_state(dimension)


# ============================================================================
# Lie bracket and closure diagnostics
# ============================================================================

class LieClosureTests(unittest.TestCase):

    def test_commuting_diagonal_generators_are_closed(self):
        a = np.diag([1.0, -1.0, 0.0])
        b = np.diag([0.0, 1.0, -1.0])

        report = lie_closure_audit((a, b))

        self.assertTrue(report["closed_within_tolerance"])
        self.assertEqual(report["tested_pairs"], 1)
        self.assertEqual(report["coefficient_field"], "real")

    def test_nonclosed_pair_is_detected(self):
        sigma_x = np.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=complex,
        )

        sigma_z = np.array(
            [
                [1.0, 0.0],
                [0.0, -1.0],
            ],
            dtype=complex,
        )

        report = lie_closure_audit(
            (sigma_x, sigma_z),
            tolerance=1e-10,
        )

        self.assertFalse(report["closed_within_tolerance"])
        self.assertEqual(report["tested_pairs"], 1)
        self.assertGreater(
            report["pair_residuals"][0]["relative_residual"],
            1e-6,
        )

    def test_su2_hermitian_basis_is_closed(self):
        sigma_x = np.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=complex,
        )

        sigma_y = np.array(
            [
                [0.0, -1j],
                [1j, 0.0],
            ],
            dtype=complex,
        )

        sigma_z = np.array(
            [
                [1.0, 0.0],
                [0.0, -1.0],
            ],
            dtype=complex,
        )

        generators = (
            sigma_x / np.sqrt(2.0),
            sigma_y / np.sqrt(2.0),
            sigma_z / np.sqrt(2.0),
        )

        report = lie_closure_audit(generators)

        self.assertTrue(report["closed_within_tolerance"])
        self.assertEqual(report["tested_pairs"], 3)

    def test_invalid_lie_tolerance_is_rejected(self):
        matrix = np.diag([1.0, -1.0])

        for tolerance in (-1.0, np.nan, np.inf):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    lie_closure_audit(
                        (matrix,),
                        tolerance=tolerance,
                    )


# ============================================================================
# Right and left generators
# ============================================================================

class GeneratorFrameTests(QPsiFixture):

    def test_right_generators_are_hermitian(self):
        generators = right_generators(
            self.q,
            self.generators,
        )

        for generator in generators:
            self.assertTrue(
                np.allclose(
                    generator,
                    generator.conj().T,
                    atol=1e-11,
                )
            )

    def test_right_generators_preserve_spectrum(self):
        right = right_generators(
            self.q,
            self.generators,
        )

        for original, transformed in zip(
            self.generators,
            right,
        ):
            self.assertTrue(
                np.allclose(
                    np.linalg.eigvalsh(original),
                    np.linalg.eigvalsh(transformed),
                    atol=1e-10,
                )
            )

    def test_exact_right_generators_match_finite_difference(self):
        eps = 1e-6

        u = unitary(
            self.q,
            self.generators,
        )

        generators = right_generators(
            self.q,
            self.generators,
        )

        for index in range(6):
            qp = self.q.copy()
            qm = self.q.copy()

            qp[index] += eps
            qm[index] -= eps

            derivative = (
                unitary(qp, self.generators)
                - unitary(qm, self.generators)
            ) / (2.0 * eps)

            numeric = 1j * u.conj().T @ derivative

            self.assertTrue(
                np.allclose(
                    numeric,
                    generators[index],
                    atol=2e-7,
                    rtol=2e-7,
                )
            )

    def test_left_generators_are_unitary_conjugates(self):
        u = unitary(
            self.q,
            self.generators,
        )

        right = right_generators(
            self.q,
            self.generators,
        )

        left = left_generators(
            self.q,
            self.generators,
        )

        for b, c in zip(right, left):
            self.assertTrue(
                np.allclose(
                    c,
                    u @ b @ u.conj().T,
                    atol=1e-11,
                )
            )

    def test_left_and_right_generators_have_same_spectrum(self):
        right = right_generators(
            self.q,
            self.generators,
        )

        left = left_generators(
            self.q,
            self.generators,
        )

        for b, c in zip(right, left):
            self.assertTrue(
                np.allclose(
                    np.linalg.eigvalsh(b),
                    np.linalg.eigvalsh(c),
                    atol=1e-10,
                )
            )


# ============================================================================
# State derivatives
# ============================================================================

class StateDerivativeTests(QPsiFixture):

    def test_derivatives_match_centered_finite_difference(self):
        eps = 1e-6

        exact = state_derivatives(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertEqual(len(exact), 6)

        for index in range(6):
            qp = self.q.copy()
            qm = self.q.copy()

            qp[index] += eps
            qm[index] -= eps

            numeric = (
                state(qp, self.generators, self.psi0)
                - state(qm, self.generators, self.psi0)
            ) / (2.0 * eps)

            self.assertTrue(
                np.allclose(
                    numeric,
                    exact[index],
                    atol=3e-7,
                    rtol=3e-7,
                )
            )

    def test_derivatives_are_orthogonal_to_state_in_real_part(self):
        psi = state(
            self.q,
            self.generators,
            self.psi0,
        )

        derivatives = state_derivatives(
            self.q,
            self.generators,
            self.psi0,
        )

        for derivative in derivatives:
            overlap = np.vdot(psi, derivative)

            self.assertLess(
                abs(overlap.real),
                1e-10,
            )

    def test_derivative_count_matches_coordinate_count(self):
        derivatives = state_derivatives(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertEqual(
            len(derivatives),
            len(self.generators),
        )


# ============================================================================
# Fubini–Study metric
# ============================================================================

class FubiniStudyMetricTests(QPsiFixture):

    def test_metric_is_real(self):
        metric = fubini_study_metric(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertTrue(np.isrealobj(metric))

    def test_metric_is_symmetric(self):
        metric = fubini_study_metric(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertTrue(
            np.allclose(
                metric,
                metric.T,
                atol=1e-12,
            )
        )

    def test_metric_is_positive_semidefinite_within_tolerance(self):
        metric = fubini_study_metric(
            self.q,
            self.generators,
            self.psi0,
        )

        eigenvalues = np.linalg.eigvalsh(metric)

        self.assertTrue(
            np.all(eigenvalues >= -1e-10)
        )

    def test_metric_has_correct_shape(self):
        metric = fubini_study_metric(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertEqual(metric.shape, (6, 6))

    def test_left_and_right_metric_are_equivalent(self):
        right = fubini_study_metric(
            self.q,
            self.generators,
            self.psi0,
        )

        left = fubini_study_metric_left(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertTrue(
            np.allclose(
                right,
                left,
                atol=2e-11,
                rtol=2e-11,
            )
        )

    def test_metric_is_invariant_under_global_phase(self):
        phase = np.exp(1j * 0.73)

        first = fubini_study_metric(
            self.q,
            self.generators,
            self.psi0,
        )

        second = fubini_study_metric(
            self.q,
            self.generators,
            phase * self.psi0,
        )

        self.assertTrue(
            np.allclose(
                first,
                second,
                atol=1e-11,
                rtol=1e-11,
            )
        )

    def test_metric_is_invariant_under_initial_state_scaling(self):
        first = fubini_study_metric(
            self.q,
            self.generators,
            self.psi0,
        )

        second = fubini_study_metric(
            self.q,
            self.generators,
            3.7 * self.psi0,
        )

        self.assertTrue(
            np.allclose(
                first,
                second,
                atol=1e-11,
                rtol=1e-11,
            )
        )

    def test_metric_rank_is_bounded_by_real_projective_dimension(self):
        metric = fubini_study_metric(
            self.q,
            self.generators,
            self.psi0,
        )

        eigenvalues = np.linalg.eigvalsh(metric)

        rank = int(
            np.count_nonzero(eigenvalues > 1e-10)
        )

        # CP^(n-1) has real dimension 2(n-1).
        projective_dimension = 2 * (len(self.psi0) - 1)

        self.assertGreaterEqual(rank, 0)
        self.assertLessEqual(rank, 6)
        self.assertLessEqual(rank, projective_dimension)

    def test_metric_rank_audit_is_consistent_with_reported_eigenvalues(self):
        result = audit_point(
            self.q,
            self.generators,
            self.psi0,
        )

        eigenvalues = np.asarray(
            result["metric_eigenvalues"],
            dtype=float,
        )

        scale = float(np.max(np.abs(eigenvalues)))

        if scale == 0.0:
            expected_rank = 0
        else:
            threshold = (
                result["rank_relative_tolerance"] * scale
            )

            expected_rank = int(
                np.count_nonzero(eigenvalues > threshold)
            )

        self.assertEqual(
            result["metric_rank"],
            expected_rank,
        )

    def test_metric_rank_audit_at_multiple_points(self):
        for q in (
            np.zeros(6),
            self.q,
            np.full(6, 1e-7),
        ):
            with self.subTest(q=q):
                result = audit_point(
                    q,
                    self.generators,
                    self.psi0,
                )

                eigenvalues = np.asarray(
                    result["metric_eigenvalues"]
                )

                self.assertGreaterEqual(
                    result["metric_rank"],
                    0,
                )

                self.assertLessEqual(
                    result["metric_rank"],
                    6,
                )

                self.assertTrue(
                    np.all(eigenvalues >= -1e-9)
                )

    def test_cp3_reference_volume_identity(self):
        q = np.array(
            [0.2, -0.1, 0.3, 0.05, -0.2, 0.15]
        )

        d = 1.0 + float(q @ q)

        complex_structure = np.array(
            [
                [0, -1, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0],
                [0, 0, 0, -1, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, -1],
                [0, 0, 0, 0, 1, 0],
            ],
            dtype=float,
        )

        metric = (
            np.eye(6) / d
            - (
                np.outer(q, q)
                + np.outer(
                    complex_structure @ q,
                    complex_structure @ q,
                )
            ) / d**2
        )

        self.assertAlmostEqual(
            float(np.linalg.det(metric)),
            d**-8,
            places=11,
        )

        self.assertAlmostEqual(
            float(np.sqrt(np.linalg.det(metric))),
            d**-4,
            places=11,
        )


# ============================================================================
# Pointwise numerical audit
# ============================================================================

class PointAuditTests(QPsiFixture):

    def test_audit_reports_unitarity(self):
        result = audit_point(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertLess(
            result["unitarity_residual_fro"],
            1e-10,
        )

    def test_audit_reports_normalized_state(self):
        result = audit_point(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertAlmostEqual(
            result["state_norm"],
            1.0,
            places=10,
        )

    def test_audit_reports_metric_symmetry(self):
        result = audit_point(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertLess(
            result["metric_symmetry_residual_fro"],
            1e-10,
        )

    def test_audit_reports_psd_metric(self):
        result = audit_point(
            self.q,
            self.generators,
            self.psi0,
        )

        self.assertTrue(
            result["metric_psd_within_tolerance"]
        )

    def test_audit_volume_density_is_nonnegative_or_zero(self):
        result = audit_point(
            self.q,
            self.generators,
            self.psi0,
        )

        density = result["volume_density_sqrt_det"]

        self.assertIsNotNone(density)
        self.assertGreaterEqual(density, 0.0)
        self.assertTrue(np.isfinite(density))

    def test_audit_rejects_invalid_rank_tolerance(self):
        for tolerance in (-1.0, np.nan, np.inf, 1.1):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    audit_point(
                        self.q,
                        self.generators,
                        self.psi0,
                        rank_rtol=tolerance,
                    )

    def test_audit_rejects_invalid_psd_tolerance(self):
        for tolerance in (-1.0, np.nan, np.inf):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    audit_point(
                        self.q,
                        self.generators,
                        self.psi0,
                        psd_atol=tolerance,
                    )


# ============================================================================
# Geometric volume integration
# ============================================================================

class GeometricVolumeTests(QPsiFixture):

    def test_integration_returns_required_fields(self):
        result = integrate_geometric_volume(
            self.generators,
            self.psi0,
            np.full(6, -0.05),
            np.full(6, 0.05),
            samples=8,
            seed=123,
        )

        required = {
            "method",
            "samples",
            "seed",
            "domain_lower",
            "domain_upper",
            "coordinate_dimension",
            "box_coordinate_volume",
            "mean_volume_density",
            "geometric_volume_estimate",
            "monte_carlo_standard_error",
            "metric_rank_min",
            "metric_rank_max",
            "metric_min_eigenvalue_sampled",
            "rank_full_at_every_sample",
        }

        self.assertTrue(
            required.issubset(result.keys())
        )

    def test_integration_uses_declared_box_volume(self):
        lower = np.full(6, -0.05)
        upper = np.full(6, 0.05)

        result = integrate_geometric_volume(
            self.generators,
            self.psi0,
            lower,
            upper,
            samples=8,
            seed=123,
        )

        expected = float(np.prod(upper - lower))

        self.assertAlmostEqual(
            result["box_coordinate_volume"],
            expected,
            places=14,
        )

    def test_integration_is_reproducible(self):
        lower = np.full(6, -0.03)
        upper = np.full(6, 0.03)

        first = integrate_geometric_volume(
            self.generators,
            self.psi0,
            lower,
            upper,
            samples=8,
            seed=987,
        )

        second = integrate_geometric_volume(
            self.generators,
            self.psi0,
            lower,
            upper,
            samples=8,
            seed=987,
        )

        self.assertEqual(
            first["geometric_volume_estimate"],
            second["geometric_volume_estimate"],
        )

        self.assertEqual(
            first["monte_carlo_standard_error"],
            second["monte_carlo_standard_error"],
        )

    def test_integration_returns_finite_estimate(self):
        result = integrate_geometric_volume(
            self.generators,
            self.psi0,
            np.full(6, -0.02),
            np.full(6, 0.02),
            samples=8,
            seed=45,
        )

        self.assertTrue(
            np.isfinite(result["geometric_volume_estimate"])
        )

        self.assertTrue(
            np.isfinite(result["monte_carlo_standard_error"])
        )

        self.assertGreaterEqual(
            result["geometric_volume_estimate"],
            0.0,
        )

        self.assertGreaterEqual(
            result["monte_carlo_standard_error"],
            0.0,
        )

    def test_integration_reports_sampling_method(self):
        result = integrate_geometric_volume(
            self.generators,
            self.psi0,
            np.full(6, -0.02),
            np.full(6, 0.02),
            samples=8,
            seed=45,
        )

        self.assertEqual(
            result["method"],
            "uniform_monte_carlo",
        )

    def test_too_few_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            integrate_geometric_volume(
                self.generators,
                self.psi0,
                np.full(6, -0.1),
                np.full(6, 0.1),
                samples=1,
            )

    def test_invalid_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            integrate_geometric_volume(
                self.generators,
                self.psi0,
                np.full(6, -0.1),
                np.full(6, 0.1),
                samples=4,
                seed=1.5,
            )

    def test_reversed_domain_is_rejected(self):
        with self.assertRaises(ValueError):
            integrate_geometric_volume(
                self.generators,
                self.psi0,
                np.ones(6),
                np.zeros(6),
                samples=4,
            )

    def test_wrong_domain_dimension_is_rejected(self):
        with self.assertRaises(ValueError):
            integrate_geometric_volume(
                self.generators,
                self.psi0,
                np.zeros(5),
                np.ones(5),
                samples=4,
            )

    def test_complex_domain_is_rejected(self):
        lower = np.zeros(6, dtype=complex)
        lower[0] = 0.0 + 0.0j

        with self.assertRaises(ValueError):
            integrate_geometric_volume(
                self.generators,
                self.psi0,
                lower,
                np.ones(6),
                samples=4,
            )


# ============================================================================
# Energy calibration
# ============================================================================

class EnergyCalibrationTests(unittest.TestCase):

    def test_energy_requires_explicit_calibration(self):
        volume = {
            "geometric_volume_estimate": 2.5,
        }

        calibration = EnergyCalibration(
            4.0,
            "CAL-TEST",
            "Synthetic test calibration",
        )

        result = integrate_energy_density(
            volume,
            calibration,
        )

        self.assertAlmostEqual(
            result["energy_joules"],
            10.0,
        )

        self.assertIn(
            "not_independent_physical_validation",
            result["status"],
        )

    def test_energy_calibration_metadata_is_preserved(self):
        calibration = EnergyCalibration(
            4.0,
            "CAL-TEST",
            "Synthetic test calibration",
        )

        result = integrate_energy_density(
            {"geometric_volume_estimate": 2.0},
            calibration,
        )

        self.assertEqual(
            result["calibration"]["calibration_id"],
            "CAL-TEST",
        )

        self.assertEqual(
            result["calibration"]["source_description"],
            "Synthetic test calibration",
        )

    def test_zero_calibration_is_allowed(self):
        calibration = EnergyCalibration(
            0.0,
            "CAL-ZERO",
            "Zero calibration test",
        )

        result = integrate_energy_density(
            {"geometric_volume_estimate": 12.0},
            calibration,
        )

        self.assertEqual(
            result["energy_joules"],
            0.0,
        )

    def test_negative_calibration_is_rejected(self):
        with self.assertRaises(ValueError):
            EnergyCalibration(
                -1.0,
                "CAL-INVALID",
                "Invalid calibration",
            )

    def test_nonfinite_calibration_is_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    EnergyCalibration(
                        value,
                        "CAL-INVALID",
                        "Invalid calibration",
                    )

    def test_empty_calibration_id_is_rejected(self):
        with self.assertRaises(ValueError):
            EnergyCalibration(
                1.0,
                " ",
                "Calibration source",
            )

    def test_empty_calibration_description_is_rejected(self):
        with self.assertRaises(ValueError):
            EnergyCalibration(
                1.0,
                "CAL-TEST",
                " ",
            )

    def test_missing_volume_field_is_rejected(self):
        calibration = EnergyCalibration(
            1.0,
            "CAL-TEST",
            "Test",
        )

        with self.assertRaises(ValueError):
            integrate_energy_density(
                {},
                calibration,
            )

    def test_negative_geometric_volume_is_rejected(self):
        calibration = EnergyCalibration(
            1.0,
            "CAL-TEST",
            "Test",
        )

        with self.assertRaises(ValueError):
            integrate_energy_density(
                {"geometric_volume_estimate": -1.0},
                calibration,
            )

    def test_wrong_calibration_type_is_rejected(self):
        with self.assertRaises(ValueError):
            integrate_energy_density(
                {"geometric_volume_estimate": 2.0},
                object(),
            )


# ============================================================================
# Electrical power and energy
# ============================================================================

class ElectricalTests(unittest.TestCase):

    def test_electrical_power_keeps_volt_and_ampere_distinct(self):
        power = electrical_power(
            np.array([2.0, -1.0]),
            np.array([3.0, 4.0]),
        )

        self.assertTrue(
            np.allclose(power, [6.0, -4.0])
        )

    def test_electrical_power_preserves_sign(self):
        power = electrical_power(
            np.array([2.0, -2.0]),
            np.array([3.0, 3.0]),
        )

        self.assertEqual(power[0], 6.0)
        self.assertEqual(power[1], -6.0)

    def test_electrical_power_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            electrical_power(
                np.array([1.0, 2.0]),
                np.array([1.0]),
            )

    def test_electrical_power_rejects_complex_input(self):
        with self.assertRaises(ValueError):
            electrical_power(
                np.array([1.0 + 1j]),
                np.array([2.0]),
            )

    def test_electrical_power_rejects_nan(self):
        with self.assertRaises(ValueError):
            electrical_power(
                np.array([np.nan]),
                np.array([2.0]),
            )

    def test_power_integral_gives_joules(self):
        energy = integrate_power(
            np.array([20.0, 20.0]),
            np.array([0.0, 1.0]),
        )

        self.assertAlmostEqual(
            energy,
            20.0,
        )

    def test_power_integral_uses_trapezoidal_rule(self):
        power = np.array([0.0, 10.0, 20.0])
        time = np.array([0.0, 1.0, 2.0])

        energy = integrate_power(
            power,
            time,
        )

        self.assertAlmostEqual(
            energy,
            20.0,
        )

    def test_power_integral_supports_nonuniform_time_steps(self):
        power = np.array([10.0, 10.0, 10.0])
        time = np.array([0.0, 0.5, 2.0])

        energy = integrate_power(
            power,
            time,
        )

        self.assertAlmostEqual(
            energy,
            20.0,
        )

    def test_power_integral_rejects_nonincreasing_time(self):
        with self.assertRaises(ValueError):
            integrate_power(
                np.array([1.0, 2.0, 3.0]),
                np.array([0.0, 1.0, 1.0]),
            )

    def test_power_integral_rejects_descending_time(self):
        with self.assertRaises(ValueError):
            integrate_power(
                np.array([1.0, 2.0]),
                np.array([1.0, 0.0]),
            )

    def test_power_integral_rejects_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            integrate_power(
                np.array([1.0, 2.0]),
                np.array([0.0, 1.0, 2.0]),
            )

    def test_power_integral_rejects_single_sample(self):
        with self.assertRaises(ValueError):
            integrate_power(
                np.array([1.0]),
                np.array([0.0]),
            )

    def test_power_integral_rejects_multidimensional_input(self):
        with self.assertRaises(ValueError):
            integrate_power(
                np.ones((2, 2)),
                np.ones((2, 2)),
            )


# ============================================================================
# JSON report serialization
# ============================================================================

class JsonReportTests(unittest.TestCase):

    def test_json_report_is_written_and_readable(self):
        payload = {
            "project": "HOLO-RESOLUTION",
            "module": "QPSI",
            "samples": 100,
            "valid": True,
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"

            write_json_report(
                str(path),
                payload,
            )

            self.assertTrue(path.exists())

            with path.open(
                "r",
                encoding="utf-8",
            ) as handle:
                recovered = json.load(handle)

        self.assertEqual(
            recovered,
            payload,
        )

    def test_json_report_rejects_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"

            with self.assertRaises(ValueError):
                write_json_report(
                    str(path),
                    {"value": np.nan},
                )

    def test_json_report_rejects_infinity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"

            with self.assertRaises(ValueError):
                write_json_report(
                    str(path),
                    {"value": np.inf},
                )

    def test_json_report_rejects_empty_path(self):
        with self.assertRaises(ValueError):
            write_json_report(
                " ",
                {"valid": True},
            )

    def test_json_report_rejects_non_dictionary_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"

            with self.assertRaises(ValueError):
                write_json_report(
                    str(path),
                    [1, 2, 3],
                )


# ============================================================================
# V7.4 NPZ import
# ============================================================================

class NPZImportTests(unittest.TestCase):

    def test_npz_import_loads_R_G_H(self):
        R = np.diag([1.0, -1.0])
        G = np.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
            ]
        )
        H = np.array(
            [
                [0.0, -1j],
                [1j, 0.0],
            ]
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "export.npz"

            np.savez(
                path,
                R=R,
                G=G,
                H=H,
            )

            loaded_R, loaded_G, loaded_H = load_v74_npz(
                str(path)
            )

        self.assertTrue(np.array_equal(loaded_R, R))
        self.assertTrue(np.array_equal(loaded_G, G))
        self.assertTrue(np.array_equal(loaded_H, H))

    def test_npz_import_rejects_missing_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.npz"

            np.savez(
                path,
                R=np.eye(2),
                G=np.eye(2),
            )

            with self.assertRaises(ValueError):
                load_v74_npz(str(path))

    def test_npz_import_does_not_require_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "export.npz"

            np.savez(
                path,
                R=np.eye(2),
                G=np.eye(2),
                H=np.eye(2),
            )

            result = load_v74_npz(str(path))

        self.assertEqual(len(result), 3)


# ============================================================================
# Test runner
# ============================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
