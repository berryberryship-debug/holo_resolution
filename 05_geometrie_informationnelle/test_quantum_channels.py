
import unittest
import numpy as np

from quantum_channels import (
    QuantumChannel,
    QuantumChannelError,
    validate_density_matrix
)


class TestQuantumChannels(unittest.TestCase):

    def setUp(self):
        self.zero = np.array(
            [[1, 0], [0, 0]],
            dtype=np.complex128
        )

        self.plus = np.array(
            [[0.5, 0.5], [0.5, 0.5]],
            dtype=np.complex128
        )

    def test_identity_is_cptp(self):
        channel = QuantumChannel.identity(2)

        self.assertTrue(channel.is_cp())
        self.assertTrue(channel.is_tp())
        self.assertTrue(channel.is_cptp())

    def test_identity_preserves_state(self):
        channel = QuantumChannel.identity(2)

        output = channel.apply(self.plus)

        np.testing.assert_allclose(
            output,
            self.plus,
            atol=1e-12
        )

    def test_choi_is_positive(self):
        channel = QuantumChannel.depolarizing_qubit(0.25)

        self.assertGreaterEqual(
            channel.cp_min_eigenvalue(),
            -1e-10
        )

    def test_choi_partial_trace(self):
        channel = QuantumChannel.depolarizing_qubit(0.25)

        self.assertLess(
            channel.choi_tp_error(),
            1e-10
        )

    def test_depolarizing_channel_is_cptp(self):
        channel = QuantumChannel.depolarizing_qubit(0.3)

        self.assertTrue(channel.is_cptp())

    def test_depolarizing_channel_maps_to_mixed_state(self):
        channel = QuantumChannel.depolarizing_qubit(1.0)

        output = channel.apply(self.zero)

        expected = np.eye(2) / 2

        np.testing.assert_allclose(
            output,
            expected,
            atol=1e-12
        )

    def test_amplitude_damping_is_cptp(self):
        channel = QuantumChannel.amplitude_damping(0.4)

        self.assertTrue(channel.is_cptp())

    def test_amplitude_damping_ground_state(self):
        channel = QuantumChannel.amplitude_damping(0.4)

        output = channel.apply(self.zero)

        np.testing.assert_allclose(
            output,
            self.zero,
            atol=1e-12
        )

    def test_amplitude_damping_excited_state(self):
        excited = np.array(
            [[0, 0], [0, 1]],
            dtype=np.complex128
        )

        channel = QuantumChannel.amplitude_damping(0.4)

        output = channel.apply(excited)

        expected = np.array(
            [[0.4, 0], [0, 0.6]],
            dtype=np.complex128
        )

        np.testing.assert_allclose(
            output,
            expected,
            atol=1e-12
        )

    def test_composition_of_identity_channels(self):
        identity = QuantumChannel.identity(2)

        composed = identity.compose(identity)

        self.assertTrue(composed.is_cptp())

        np.testing.assert_allclose(
            composed.apply(self.plus),
            self.plus,
            atol=1e-12
        )

    def test_tensor_product_is_cptp(self):
        channel_a = QuantumChannel.identity(2)
        channel_b = QuantumChannel.depolarizing_qubit(0.2)

        combined = channel_a.tensor(channel_b)

        self.assertTrue(combined.is_cptp())
        self.assertEqual(combined.input_dim, 4)
        self.assertEqual(combined.output_dim, 4)

    def test_reject_non_normalized_state(self):
        invalid = np.array(
            [[2, 0], [0, 0]],
            dtype=np.complex128
        )

        with self.assertRaises(QuantumChannelError):
            validate_density_matrix(invalid)

    def test_reject_non_square_kraus_operator(self):
        invalid = np.ones((2, 3), dtype=np.complex128)

        with self.assertRaises(QuantumChannelError):
            QuantumChannel(
                [invalid],
                require_trace_preserving=True
            )

    def test_reject_non_trace_preserving_channel(self):
        K = np.array(
            [[1, 0], [0, 0.5]],
            dtype=np.complex128
        )

        with self.assertRaises(QuantumChannelError):
            QuantumChannel(
                [K],
                require_trace_preserving=True
            )

    def test_reject_incompatible_composition(self):
        channel_2 = QuantumChannel.identity(2)
        channel_3 = QuantumChannel.identity(3)

        with self.assertRaises(QuantumChannelError):
            channel_2.compose(channel_3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
