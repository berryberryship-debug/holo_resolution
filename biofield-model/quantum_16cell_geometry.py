
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
MODULE: QUANTUM_16CELL_GEOMETRY

Structure:
    16-cell geometry
    16 tetrahedral facets
    Dual graph: 4-dimensional hypercube
    Four-qubit Hilbert space
    Pauli adjacency operator
    Quantum Hamiltonian

Scope:
    Exact geometric/combinatorial correspondence.
    No claim of physical quantum realization.
"""

from itertools import product, combinations
import numpy as np


# ============================================================
# 1. GEOMETRY OF THE 16-CELL
# ============================================================

DIM = 4

SIGNS = (-1, 1)

CONFIGURATIONS = tuple(product(SIGNS, repeat=DIM))

VERTICES = tuple(
    tuple(sign if j == i else 0 for j in range(DIM))
    for i in range(DIM)
    for sign in SIGNS
)


def hamming_distance(a, b):
    return sum(x != y for x, y in zip(a, b))


def tetrahedral_facet(signs):
    """Four vertices defining one tetrahedral facet."""
    return tuple(
        tuple(signs[i] if j == i else 0 for j in range(DIM))
        for i in range(DIM)
    )


FACETS = tuple(
    tetrahedral_facet(s)
    for s in CONFIGURATIONS
)


# ============================================================
# 2. DUAL GRAPH
# ============================================================

N = len(CONFIGURATIONS)

ADJACENCY = np.zeros((N, N), dtype=int)

for i, s in enumerate(CONFIGURATIONS):
    for j, t in enumerate(CONFIGURATIONS):
        if hamming_distance(s, t) == 1:
            ADJACENCY[i, j] = 1


# ============================================================
# 3. FOUR-QUBIT PAULI OPERATORS
# ============================================================

I2 = np.eye(2, dtype=complex)

X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

Y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)

Z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)


def kron_all(operators):
    result = operators[0]
    for operator in operators[1:]:
        result = np.kron(result, operator)
    return result


def pauli_operator(pauli, position):
    operators = [
        pauli if i == position else I2
        for i in range(DIM)
    ]
    return kron_all(operators)


PAULI_X = tuple(
    pauli_operator(X, i)
    for i in range(DIM)
)

PAULI_Y = tuple(
    pauli_operator(Y, i)
    for i in range(DIM)
)

PAULI_Z = tuple(
    pauli_operator(Z, i)
    for i in range(DIM)
)


# ============================================================
# 4. QUANTUM ADJACENCY OPERATOR
# ============================================================

QUANTUM_ADJACENCY = sum(PAULI_X)

# Basis ordering follows CONFIGURATIONS.
# The first tensor factor corresponds to the first sign.


# ============================================================
# 5. HAMILTONIAN
# ============================================================

def build_hamiltonian(couplings):
    """
    H = - sum_i J_i X_i

    couplings: iterable of four real values.
    """
    couplings = tuple(float(j) for j in couplings)

    if len(couplings) != DIM:
        raise ValueError("Exactly four couplings are required.")

    if not np.all(np.isfinite(couplings)):
        raise ValueError("Couplings must be finite.")

    return -sum(
        couplings[i] * PAULI_X[i]
        for i in range(DIM)
    )


J = 1.0
HAMILTONIAN = build_hamiltonian((J,) * DIM)


# ============================================================
# 6. ANALYTICAL SPECTRUM
# ============================================================

def analytical_spectrum(couplings):
    values = []

    for signs in product(SIGNS, repeat=DIM):
        energy = -sum(
            couplings[i] * signs[i]
            for i in range(DIM)
        )
        values.append(energy)

    return np.sort(np.array(values, dtype=float))


# ============================================================
# 7. QUANTUM STATES
# ============================================================

def computational_basis_state(index):
    if not 0 <= index < N:
        raise IndexError("Basis index must be between 0 and 15.")

    state = np.zeros(N, dtype=complex)
    state[index] = 1.0
    return state


BASIS_STATES = tuple(
    computational_basis_state(i)
    for i in range(N)
)


def evolve_state(state, hamiltonian, time):
    """Unitary evolution using spectral decomposition."""
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)

    coefficients = eigenvectors.conj().T @ state

    phases = np.exp(-1j * eigenvalues * time)

    return eigenvectors @ (phases * coefficients)


# ============================================================
# 8. VALIDATION TESTS
# ============================================================

def run_tests():

    assert len(VERTICES) == 8
    assert len(FACETS) == 16

    # Every tetrahedral facet contains four vertices.
    assert all(len(facet) == 4 for facet in FACETS)

    # Dual graph.
    assert ADJACENCY.shape == (16, 16)
    assert np.array_equal(ADJACENCY, ADJACENCY.T)
    assert np.all(np.diag(ADJACENCY) == 0)
    assert np.all(np.sum(ADJACENCY, axis=1) == 4)
    assert int(np.trace(ADJACENCY @ ADJACENCY)) == 64
    assert int(np.sum(ADJACENCY) // 2) == 32

    # Pauli adjacency correspondence.
    assert np.allclose(
        QUANTUM_ADJACENCY,
        ADJACENCY
    )

    # Pauli algebra.
    for i in range(DIM):
        assert np.allclose(PAULI_X[i] @ PAULI_X[i],
                           np.eye(N))
        assert np.allclose(PAULI_X[i].conj().T,
                           PAULI_X[i])

    for i in range(DIM):
        for j in range(DIM):
            if i != j:
                commutator = (
                    PAULI_X[i] @ PAULI_X[j]
                    - PAULI_X[j] @ PAULI_X[i]
                )
                assert np.allclose(commutator, 0)

    # Hamiltonian.
    assert np.allclose(
        HAMILTONIAN,
        HAMILTONIAN.conj().T
    )

    numerical = np.linalg.eigvalsh(HAMILTONIAN)
    analytical = analytical_spectrum((J,) * DIM)

    assert np.allclose(numerical, analytical)

    expected = np.array([
        -4.0, -2.0, 0.0, 2.0, 4.0
    ])

    unique, counts = np.unique(
        np.round(numerical, 10),
        return_counts=True
    )

    assert np.allclose(unique, expected)
    assert np.array_equal(counts, [1, 4, 6, 4, 1])

    # Basis-state normalization.
    for state in BASIS_STATES:
        assert np.isclose(np.vdot(state, state).real, 1.0)

    # Unitary evolution preserves normalization.
    initial = BASIS_STATES[0]
    evolved = evolve_state(initial, HAMILTONIAN, 0.75)

    assert np.isclose(
        np.vdot(evolved, evolved).real,
        1.0
    )

    return True


# ============================================================
# 9. REPORT
# ============================================================

def main():

    print("=" * 68)
    print("QUANTUM 16-CELL GEOMETRY")
    print("=" * 68)

    print("\nGEOMETRY")
    print("Dimension:", DIM)
    print("Polytope vertices:", len(VERTICES))
    print("Tetrahedral facets:", len(FACETS))

    print("\nDUAL GRAPH")
    print("Vertices:", N)
    print("Edges:", int(np.sum(ADJACENCY) // 2))
    print("Degree:", int(ADJACENCY[0].sum()))
    print("Adjacency trace A²:", int(np.trace(ADJACENCY @ ADJACENCY)))

    print("\nQUANTUM REPRESENTATION")
    print("Hilbert dimension:", QUANTUM_ADJACENCY.shape[0])
    print("Number of qubits:", DIM)
    print("Pauli adjacency equality:",
          np.allclose(QUANTUM_ADJACENCY, ADJACENCY))

    print("\nHAMILTONIAN")
    print("Couplings:", (J,) * DIM)
    print("Hermitian:",
          np.allclose(HAMILTONIAN, HAMILTONIAN.conj().T))

    print("\nSPECTRUM")
    eigenvalues = np.linalg.eigvalsh(HAMILTONIAN)

    unique, counts = np.unique(
        np.round(eigenvalues, 10),
        return_counts=True
    )

    for energy, multiplicity in zip(unique, counts):
        print(f"E = {energy:6.2f} | multiplicity = {multiplicity}")

    print("\nVALIDATION")
    try:
        run_tests()
        print("All structural and quantum tests: OK")
    except AssertionError:
        print("VALIDATION FAILED")
        raise

    print("\n" + "=" * 68)


if __name__ == "__main__":
    main()
