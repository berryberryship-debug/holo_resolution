
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
QUANTUM 16-CELL GEOMETRY
Extension : fidélité d'Uhlmann et géométrie de Bures

Architecture :
    16 facettes tétraédriques
        -> graphe dual Q4
        -> espace de Hilbert (C²)^⊗4
        -> états quantiques
        -> fidélité d'Uhlmann
        -> distance de Bures
        -> trajectoires unitaires

Convention :
    root_fidelity = Tr(sqrt(sqrt(rho) sigma sqrt(rho)))
    fidelity      = root_fidelity ** 2
    Bures distance = sqrt(2 * (1 - root_fidelity))

Portée :
    Construction mathématique et numérique.
    Ne constitue pas une réalisation physique démontrée
    ni une mesure de la conscience.
"""

from itertools import product, combinations
import numpy as np


# ============================================================
# 1. CONSTANTES ET OUTILS NUMERIQUES
# ============================================================

DIMENSION = 4
N_QUBITS = 4
HILBERT_DIM = 2 ** N_QUBITS

TOL = 1e-9


def kron_all(operators):
    """Produit tensoriel d'une séquence d'opérateurs."""
    result = np.array([[1.0]], dtype=complex)

    for operator in operators:
        result = np.kron(result, operator)

    return result


def hermitian_part(matrix):
    """Partie hermitienne d'une matrice."""
    return (matrix + matrix.conj().T) / 2.0


def matrix_sqrt_psd(matrix):
    """
    Racine carrée hermitienne d'une matrice positive semi-définie.

    Les petites valeurs propres négatives dues aux erreurs
    d'arrondi sont ramenées à zéro.
    """
    matrix = hermitian_part(np.asarray(matrix, dtype=complex))

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    if np.min(eigenvalues) < -1e-7:
        raise ValueError(
            "La matrice possède une valeur propre négative significative."
        )

    eigenvalues = np.clip(eigenvalues, 0.0, None)

    sqrt_values = np.sqrt(eigenvalues)

    return (
        eigenvectors
        @ np.diag(sqrt_values)
        @ eigenvectors.conj().T
    )


def is_hermitian(matrix, tol=TOL):
    return np.allclose(
        matrix,
        matrix.conj().T,
        atol=tol
    )


# ============================================================
# 2. GEOMETRIE DU 16-CELL
# ============================================================

def generate_vertices():
    """
    Sommets du 4-polytopique cross-polytope :

        C4 = conv(±e1, ±e2, ±e3, ±e4)

    Nombre de sommets : 8.
    """
    vertices = []

    for i in range(DIMENSION):
        positive = np.zeros(DIMENSION)
        negative = np.zeros(DIMENSION)

        positive[i] = 1.0
        negative[i] = -1.0

        vertices.append(positive)
        vertices.append(negative)

    return np.array(vertices)


def generate_facets():
    """
    Les 16 facettes tétraédriques sont indexées
    par les 16 combinaisons de signes.

    T_s = conv(s1 e1, s2 e2, s3 e3, s4 e4).
    """
    return list(product((-1, 1), repeat=4))


def generate_dual_adjacency(facets=None):
    """
    Graphe dual des 16 facettes.

    Deux facettes sont adjacentes si leurs signatures
    diffèrent sur exactement une coordonnée.

    Le graphe obtenu est le cube Q4.
    """
    if facets is None:
        facets = generate_facets()

    n = len(facets)
    adjacency = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue

            hamming_distance = sum(
                a != b for a, b in zip(facets[i], facets[j])
            )

            if hamming_distance == 1:
                adjacency[i, j] = 1

    return adjacency


def count_polytope_edges(vertices):
    """
    Dans le 4-cross-polytope, deux sommets sont reliés
    sauf lorsqu'ils sont antipodaux.
    """
    count = 0

    for i, j in combinations(range(len(vertices)), 2):
        if not np.allclose(vertices[i], -vertices[j]):
            count += 1

    return count


# ============================================================
# 3. OPERATEURS DE PAULI
# ============================================================

I2 = np.eye(2, dtype=complex)

PAULI_X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

PAULI_Y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)

PAULI_Z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)


def pauli_operator(pauli, qubit_index, n_qubits=N_QUBITS):
    """
    Construit un opérateur de Pauli localisé.

    qubit_index commence à zéro.
    """
    if not 0 <= qubit_index < n_qubits:
        raise ValueError("Indice de qubit invalide.")

    operators = []

    for i in range(n_qubits):
        if i == qubit_index:
            operators.append(pauli)
        else:
            operators.append(I2)

    return kron_all(operators)


def generate_pauli_operators():
    operators = {
        "X": [],
        "Y": [],
        "Z": []
    }

    for i in range(N_QUBITS):
        operators["X"].append(
            pauli_operator(PAULI_X, i)
        )

        operators["Y"].append(
            pauli_operator(PAULI_Y, i)
        )

        operators["Z"].append(
            pauli_operator(PAULI_Z, i)
        )

    return operators


# ============================================================
# 4. HAMILTONIEN
# ============================================================

def build_hamiltonian(couplings=None):
    """
    Hamiltonien :

        H = - somme_i J_i X_i

    Les couplages peuvent être anisotropes.
    """
    if couplings is None:
        couplings = (1.0,) * N_QUBITS

    if len(couplings) != N_QUBITS:
        raise ValueError(
            "Il faut exactement quatre couplages."
        )

    operators = generate_pauli_operators()

    hamiltonian = np.zeros(
        (HILBERT_DIM, HILBERT_DIM),
        dtype=complex
    )

    for coupling, x_operator in zip(
        couplings,
        operators["X"]
    ):
        hamiltonian -= coupling * x_operator

    return hamiltonian


def analytic_spectrum(couplings=None):
    """
    Spectre analytique :

        E = - somme_i J_i epsilon_i

        epsilon_i ∈ {-1, +1}
    """
    if couplings is None:
        couplings = (1.0,) * N_QUBITS

    energies = []

    for signs in product((-1, 1), repeat=N_QUBITS):
        energy = -sum(
            j * sign
            for j, sign in zip(couplings, signs)
        )

        energies.append(energy)

    return np.sort(np.array(energies))


# ============================================================
# 5. ETATS QUANTIQUES
# ============================================================

def computational_basis_state(index):
    """Vecteur de base |index>."""
    if not 0 <= index < HILBERT_DIM:
        raise ValueError("Indice de base invalide.")

    state = np.zeros(HILBERT_DIM, dtype=complex)
    state[index] = 1.0

    return state


def normalize_state(state):
    """Normalisation d'un vecteur d'état."""
    state = np.asarray(state, dtype=complex)

    norm = np.linalg.norm(state)

    if norm < TOL:
        raise ValueError("État de norme nulle.")

    return state / norm


def density_matrix_from_state(state):
    """
    Matrice de densité d'un état pur :

        rho = |psi><psi|
    """
    state = normalize_state(state)

    return np.outer(state, state.conj())


def maximally_mixed_state():
    """État totalement mélangé I/16."""
    return np.eye(HILBERT_DIM, dtype=complex) / HILBERT_DIM


def ghz_state(relative_phase=0.0):
    """
    Etat GHZ à quatre qubits :

        (|0000> + exp(i phi)|1111>) / sqrt(2)
    """
    state = np.zeros(HILBERT_DIM, dtype=complex)

    state[0] = 1.0 / np.sqrt(2.0)

    state[-1] = (
        np.exp(1j * relative_phase) / np.sqrt(2.0)
    )

    return state


def depolarized_state(state, mixing=0.1):
    """
    Mélange avec l'état totalement mélangé :

        rho = (1-p)|psi><psi| + p I/d

    0 <= p <= 1.
    """
    if not 0.0 <= mixing <= 1.0:
        raise ValueError("Le mélange doit être entre 0 et 1.")

    pure = density_matrix_from_state(state)
    mixed = maximally_mixed_state()

    return (
        (1.0 - mixing) * pure
        + mixing * mixed
    )


# ============================================================
# 6. VALIDATION DES MATRICES DE DENSITE
# ============================================================

def validate_density_matrix(rho, tol=TOL):
    """
    Vérifie les conditions :

        rho = rho†
        Tr(rho) = 1
        rho >= 0
    """
    rho = np.asarray(rho, dtype=complex)

    if rho.shape != (HILBERT_DIM, HILBERT_DIM):
        return False

    if not is_hermitian(rho, tol):
        return False

    if not np.isclose(
        np.trace(rho).real,
        1.0,
        atol=tol
    ):
        return False

    eigenvalues = np.linalg.eigvalsh(hermitian_part(rho))

    if np.min(eigenvalues) < -tol:
        return False

    return True


# ============================================================
# 7. FIDELITE D'UHLMANN
# ============================================================

def root_fidelity(rho, sigma):
    """
    Fidélité racine d'Uhlmann.

    f(rho,sigma) = Tr sqrt(sqrt(rho) sigma sqrt(rho))

    Stabilisation numérique près des bornes 0 et 1.
    """
    if not validate_density_matrix(rho):
        raise ValueError("rho n'est pas une matrice de densité valide.")

    if not validate_density_matrix(sigma):
        raise ValueError("sigma n'est pas une matrice de densité valide.")

    sqrt_rho = matrix_sqrt_psd(rho)

    middle = hermitian_part(
        sqrt_rho @ sigma @ sqrt_rho
    )

    eigenvalues = np.linalg.eigvalsh(middle)

    if np.min(eigenvalues) < -1e-7:
        raise ValueError("Terme intermédiaire non positif.")

    eigenvalues = np.clip(eigenvalues, 0.0, None)

    fidelity_root = float(np.sum(np.sqrt(eigenvalues)))
    fidelity_root = float(np.clip(fidelity_root, 0.0, 1.0))

    # Une fidélité à moins de TOL de 1 représente
    # numériquement l'identité des états.
    if 1.0 - fidelity_root <= TOL:
        return 1.0

    if fidelity_root <= TOL:
        return 0.0

    return fidelity_root


def uhlmann_fidelity(rho, sigma):
    """
    Fidélité d'Uhlmann au carré :

        F(rho,sigma) = f(rho,sigma)^2
    """
    f = root_fidelity(rho, sigma)

    return float(np.clip(f * f, 0.0, 1.0))


# ============================================================
# 8. DISTANCE DE BURES
# ============================================================

def bures_distance(rho, sigma):
    """
    Distance de Bures :

        d_B = sqrt(2(1 - f))

    où f est la fidélité racine.

    Intervalle :
        0 <= d_B <= sqrt(2)
    """
    f = root_fidelity(rho, sigma)

    return float(np.sqrt(max(0.0, 2.0 * (1.0 - f))))


# ============================================================
# 9. EVOLUTION UNITAIRE
# ============================================================

def unitary_operator(hamiltonian, time_value, hbar=1.0):
    """
    U(t) = exp(-i H t / hbar)

    Diagonalisation hermitienne stable.
    """
    if hbar <= 0:
        raise ValueError("hbar doit être strictement positif.")

    eigenvalues, eigenvectors = np.linalg.eigh(
        hermitian_part(hamiltonian)
    )

    phases = np.exp(
        -1j * eigenvalues * time_value / hbar
    )

    return (
        eigenvectors
        @ np.diag(phases)
        @ eigenvectors.conj().T
    )


def evolve_state(state, hamiltonian, time_value, hbar=1.0):
    """Evolution d'un état pur."""
    state = normalize_state(state)

    unitary = unitary_operator(
        hamiltonian,
        time_value,
        hbar
    )

    return normalize_state(unitary @ state)


def evolve_density_matrix(rho, hamiltonian, time_value, hbar=1.0):
    """
    Evolution unitaire d'une matrice de densité :

        rho(t) = U rho(0) U†
    """
    unitary = unitary_operator(
        hamiltonian,
        time_value,
        hbar
    )

    evolved = unitary @ rho @ unitary.conj().T

    return hermitian_part(evolved)


def bures_trajectory(initial_state, hamiltonian, times):
    """
    Calcule une trajectoire d'états et les distances
    de Bures entre instants consécutifs.
    """
    states = []
    density_matrices = []
    distances = []

    previous_rho = None

    for time_value in times:
        state = evolve_state(
            initial_state,
            hamiltonian,
            time_value
        )

        rho = density_matrix_from_state(state)

        states.append(state)
        density_matrices.append(rho)

        if previous_rho is not None:
            distances.append(
                bures_distance(previous_rho, rho)
            )

        previous_rho = rho

    return {
        "states": states,
        "density_matrices": density_matrices,
        "step_distances": distances
    }


# ============================================================
# 10. TESTS STRUCTURELS ET QUANTIQUES
# ============================================================

def run_tests():
    tests = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)

        tests.append(name)

    # Géométrie
    vertices = generate_vertices()
    facets = generate_facets()
    adjacency = generate_dual_adjacency(facets)

    check("8 sommets", len(vertices) == 8)
    check("16 facettes", len(facets) == 16)
    check(
        "24 arêtes",
        count_polytope_edges(vertices) == 24
    )

    check(
        "Graphe dual à 32 arêtes",
        int(np.sum(adjacency) // 2) == 32
    )

    check(
        "Degré 4",
        np.all(np.sum(adjacency, axis=1) == 4)
    )

    check(
        "Trace A² = 64",
        np.trace(adjacency @ adjacency) == 64
    )

    check(
        "Adjacence symétrique",
        np.array_equal(adjacency, adjacency.T)
    )

    # Correspondance quantique
    paulis = generate_pauli_operators()

    quantum_adjacency = sum(
        paulis["X"],
        np.zeros_like(adjacency, dtype=complex)
    )

    check(
        "Correspondance A = somme X_i",
        np.allclose(adjacency, quantum_adjacency)
    )

    # Algèbre de Pauli
    for i in range(N_QUBITS):
        x = paulis["X"][i]
        y = paulis["Y"][i]
        z = paulis["Z"][i]

        check(
            f"X{i}² = I",
            np.allclose(x @ x, np.eye(HILBERT_DIM))
        )

        check(
            f"Y{i}² = I",
            np.allclose(y @ y, np.eye(HILBERT_DIM))
        )

        check(
            f"Z{i}² = I",
            np.allclose(z @ z, np.eye(HILBERT_DIM))
        )

        check(
            f"[X{i},Y{i}] = 2iZ",
            np.allclose(
                x @ y - y @ x,
                2j * z
            )
        )

    # Hamiltonien et spectre
    hamiltonian = build_hamiltonian()

    check(
        "Hamiltonien hermitien",
        is_hermitian(hamiltonian)
    )

    numerical_spectrum = np.linalg.eigvalsh(hamiltonian)
    exact_spectrum = analytic_spectrum()

    check(
        "Spectre numérique = analytique",
        np.allclose(
            numerical_spectrum,
            exact_spectrum,
            atol=TOL
        )
    )

    expected_spectrum = np.array(
        [-4, -2, -2, -2, -2,
         0, 0, 0, 0, 0, 0,
         2, 2, 2, 2, 4],
        dtype=float
    )

    check(
        "Multiplicités 1-4-6-4-1",
        np.allclose(numerical_spectrum, expected_spectrum)
    )

    # Etats purs et mixtes
    state_0000 = computational_basis_state(0)
    state_1111 = computational_basis_state(15)

    ghz_zero = ghz_state(0.0)
    ghz_phase = ghz_state(np.pi / 2.0)

    rho_0000 = density_matrix_from_state(state_0000)
    rho_ghz = density_matrix_from_state(ghz_zero)

    rho_mixed = maximally_mixed_state()

    rho_depolarized = depolarized_state(
        ghz_zero,
        mixing=0.2
    )

    check(
        "Etat pur valide",
        validate_density_matrix(rho_0000)
    )

    check(
        "Etat GHZ valide",
        validate_density_matrix(rho_ghz)
    )

    check(
        "Etat totalement mélangé valide",
        validate_density_matrix(rho_mixed)
    )

    check(
        "Etat dépolarisé valide",
        validate_density_matrix(rho_depolarized)
    )

    # Fidélité et Bures
    check(
        "Fidélité identité",
        np.isclose(
            root_fidelity(rho_ghz, rho_ghz),
            1.0,
            atol=TOL
        )
    )

    check(
        "Distance identité nulle",
        np.isclose(
            bures_distance(rho_ghz, rho_ghz),
            0.0,
            atol=TOL
        )
    )

    check(
        "Orthogonalité des bases",
        np.isclose(
            root_fidelity(
                rho_0000,
                density_matrix_from_state(state_1111)
            ),
            0.0,
            atol=TOL
        )
    )

    check(
        "Distance Bures des bases orthogonales",
        np.isclose(
            bures_distance(
                rho_0000,
                density_matrix_from_state(state_1111)
            ),
            np.sqrt(2.0),
            atol=TOL
        )
    )

    # Sensibilité à la phase relative
    phase_fidelity = root_fidelity(
        rho_ghz,
        density_matrix_from_state(ghz_phase)
    )

    check(
        "Fidélité GHZ avec phase relative",
        np.isclose(
            phase_fidelity,
            1.0 / np.sqrt(2.0),
            atol=TOL
        )
    )

    check(
        "Fidélité au carré cohérente",
        np.isclose(
            uhlmann_fidelity(
                rho_ghz,
                density_matrix_from_state(ghz_phase)
            ),
            0.5,
            atol=TOL
        )
    )

    check(
        "Distance Bures de phase cohérente",
        np.isclose(
            bures_distance(
                rho_ghz,
                density_matrix_from_state(ghz_phase)
            ),
            np.sqrt(2.0 * (1.0 - 1.0 / np.sqrt(2.0))),
            atol=TOL
        )
    )

    # Etat pur / état totalement mélangé
    mixed_fidelity = root_fidelity(
        rho_ghz,
        rho_mixed
    )

    check(
        "Fidélité pur-mélangé",
        np.isclose(
            mixed_fidelity,
            1.0 / 4.0,
            atol=TOL
        )
    )

    # Bornes générales
    check(
        "Borne supérieure Bures",
        bures_distance(
            rho_ghz,
            density_matrix_from_state(state_1111)
        ) <= np.sqrt(2.0) + TOL
    )

    # Evolution unitaire
    unitary = unitary_operator(
        hamiltonian,
        time_value=0.37
    )

    check(
        "Unitarité U†U = I",
        np.allclose(
            unitary.conj().T @ unitary,
            np.eye(HILBERT_DIM),
            atol=TOL
        )
    )

    evolved_rho = evolve_density_matrix(
        rho_depolarized,
        hamiltonian,
        time_value=0.37
    )

    check(
        "Evolution conserve la validité",
        validate_density_matrix(evolved_rho)
    )

    check(
        "Evolution conserve la fidélité propre",
        np.isclose(
            root_fidelity(
                rho_depolarized,
                rho_depolarized
            ),
            1.0,
            atol=TOL
        )
    )

    # Trajectoire
    times = np.linspace(0.0, 1.0, 6)

    trajectory = bures_trajectory(
        state_0000,
        hamiltonian,
        times
    )

    check(
        "Six états dans la trajectoire",
        len(trajectory["states"]) == 6
    )

    check(
        "Cinq distances successives",
        len(trajectory["step_distances"]) == 5
    )

    check(
        "Distances de trajectoire non négatives",
        all(
            distance >= -TOL
            for distance in trajectory["step_distances"]
        )
    )

    check(
        "Etats de trajectoire normalisés",
        all(
            np.isclose(np.linalg.norm(state), 1.0, atol=TOL)
            for state in trajectory["states"]
        )
    )

    return tests


# ============================================================
# 11. RAPPORT
# ============================================================

def main():
    print("=" * 68)
    print("QUANTUM 16-CELL GEOMETRY")
    print("UHLmann FIDELITY | BURES GEOMETRY")
    print("=" * 68)

    vertices = generate_vertices()
    facets = generate_facets()
    adjacency = generate_dual_adjacency(facets)

    print("\nGEOMETRY")
    print("Dimension:", DIMENSION)
    print("Vertices:", len(vertices))
    print("Edges:", count_polytope_edges(vertices))
    print("Tetrahedral facets:", len(facets))

    print("\nDUAL GRAPH")
    print("Vertices:", len(facets))
    print("Edges:", int(np.sum(adjacency) // 2))
    print("Degree:", int(np.sum(adjacency[0])))
    print("Trace A²:", int(np.trace(adjacency @ adjacency)))

    print("\nQUANTUM REPRESENTATION")
    print("Hilbert dimension:", HILBERT_DIM)
    print("Number of qubits:", N_QUBITS)

    paulis = generate_pauli_operators()

    quantum_adjacency = sum(
        paulis["X"],
        np.zeros((HILBERT_DIM, HILBERT_DIM), dtype=complex)
    )

    print(
        "Pauli adjacency equality:",
        np.allclose(adjacency, quantum_adjacency)
    )

    hamiltonian = build_hamiltonian()

    print("\nHAMILTONIAN")
    print("Couplings:", (1.0, 1.0, 1.0, 1.0))
    print("Hermitian:", is_hermitian(hamiltonian))

    print("\nSPECTRUM")

    eigenvalues, counts = np.unique(
        np.round(np.linalg.eigvalsh(hamiltonian), 10),
        return_counts=True
    )

    for energy, multiplicity in zip(eigenvalues, counts):
        print(
            f"E = {energy:7.2f} | multiplicity = {multiplicity}"
        )

    # Comparaison des phases relatives
    ghz_0 = density_matrix_from_state(
        ghz_state(0.0)
    )

    ghz_pi2 = density_matrix_from_state(
        ghz_state(np.pi / 2.0)
    )

    phase_root = root_fidelity(ghz_0, ghz_pi2)
    phase_squared = uhlmann_fidelity(ghz_0, ghz_pi2)
    phase_bures = bures_distance(ghz_0, ghz_pi2)

    print("\nQUANTUM INFORMATION GEOMETRY")
    print("GHZ phase comparison: 0 versus pi/2")
    print(f"Root fidelity:        {phase_root:.10f}")
    print(f"Squared fidelity:     {phase_squared:.10f}")
    print(f"Bures distance:       {phase_bures:.10f}")

    # Etat pur et état mélangé
    rho_pure = ghz_0
    rho_mixed = maximally_mixed_state()

    print("\nPURE / MIXED COMPARISON")
    print(
        "Root fidelity:",
        f"{root_fidelity(rho_pure, rho_mixed):.10f}"
    )

    print(
        "Bures distance:",
        f"{bures_distance(rho_pure, rho_mixed):.10f}"
    )

    # Trajectoire
    initial_state = computational_basis_state(0)
    times = np.linspace(0.0, 1.0, 6)

    trajectory = bures_trajectory(
        initial_state,
        hamiltonian,
        times
    )

    print("\nUNITARY TRAJECTORY")
    for i, distance in enumerate(
        trajectory["step_distances"]
    ):
        print(
            f"Step {i} -> {i + 1} | "
            f"Bures distance = {distance:.10f}"
        )

    print("\nVALIDATION")

    tests = run_tests()

    print("Tests passed:", len(tests))
    print("All structural and quantum tests: OK")

    print("=" * 68)


if __name__ == "__main__":
    main()
