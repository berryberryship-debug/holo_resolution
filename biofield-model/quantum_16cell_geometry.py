
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS — XIORANNE LESSARD

QUANTUM 16-CELL GEOMETRY
Uhlmann fidelity | Bures geometry
Coupled Hamiltonian | Spectral symmetry audit

One-file integrated module.

PART I   : 16-cell geometry and dual graph Q4
PART II  : Pauli operators and initial Hamiltonian
PART III : Quantum states and density matrices
PART IV  : Uhlmann fidelity and Bures distance
PART V   : Unitary evolution and Bures trajectories
PART VI  : Coupled Hamiltonian and exact spectrum
PART VII : Spectral multiplicities and commutant
PART VIII: Pauli symmetries and Hamiltonian decomposition
PART IX  : Doublet, projectors and perturbation map
PART X   : Unitary orbit Y3/Z3
PART XI  : Integrated validation tests

Mathematical and numerical construction.
No demonstrated physical realization or consciousness
measurement is inferred from these calculations.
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
COMMUTANT_TOLERANCES = (1e-11, 1e-8, 1e-5)

GC = np.sqrt(8385.0) / 380.0
DC = np.sqrt(127211.0) / 380.0
DOUBLEt_ENERGY = -1.95

np.set_printoptions(precision=12, suppress=True)


def kron_all(operators):
    """Produit tensoriel d'une séquence d'opérateurs."""
    result = np.array([[1.0]], dtype=complex)
    for operator in operators:
        result = np.kron(result, operator)
    return result


def hermitian_part(matrix):
    """Partie hermitienne d'une matrice."""
    matrix = np.asarray(matrix, dtype=complex)
    return (matrix + matrix.conj().T) / 2.0


def matrix_sqrt_psd(matrix):
    """Racine carrée hermitienne d'une matrice PSD."""
    matrix = hermitian_part(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    if np.min(eigenvalues) < -1e-7:
        raise ValueError(
            "Valeur propre négative significative."
        )

    eigenvalues = np.clip(eigenvalues, 0.0, None)

    return (
        eigenvectors
        @ np.diag(np.sqrt(eigenvalues))
        @ eigenvectors.conj().T
    )


def is_hermitian(matrix, tol=TOL):
    return np.allclose(
        matrix,
        matrix.conj().T,
        atol=tol,
        rtol=0.0
    )


def matrix_norm(matrix):
    return float(np.linalg.norm(matrix))


def commutator(A, B):
    return A @ B - B @ A


# ============================================================
# 2. GEOMETRIE DU 16-CELL
# ============================================================

def generate_vertices():
    """
    Sommets du 4-cross-polytope :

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
    Les 16 facettes tétraédriques :

        T_s = conv(s1 e1, s2 e2, s3 e3, s4 e4).
    """
    return list(product((-1, 1), repeat=4))


def generate_dual_adjacency(facets=None):
    """
    Graphe dual des facettes.

    Deux facettes sont adjacentes si leurs signatures
    diffèrent sur exactement une coordonnée.

    Le graphe dual est Q4.
    """
    if facets is None:
        facets = generate_facets()

    n = len(facets)
    adjacency = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue

            distance = sum(
                a != b for a, b in zip(facets[i], facets[j])
            )

            if distance == 1:
                adjacency[i, j] = 1

    return adjacency


def count_polytope_edges(vertices):
    """Nombre d'arêtes du 4-cross-polytope."""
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

PAULI = {
    "I": I2,
    "X": PAULI_X,
    "Y": PAULI_Y,
    "Z": PAULI_Z
}


def pauli_operator(pauli, qubit_index, n_qubits=N_QUBITS):
    """Opérateur de Pauli localisé."""
    if not 0 <= qubit_index < n_qubits:
        raise ValueError("Indice de qubit invalide.")

    operators = [
        pauli if i == qubit_index else I2
        for i in range(n_qubits)
    ]

    return kron_all(operators)


def generate_pauli_operators():
    operators = {"X": [], "Y": [], "Z": []}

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


def pauli_string(label):
    """Construit une chaîne de Pauli à quatre qubits."""
    if len(label) != 4 or any(c not in "IXYZ" for c in label):
        raise ValueError("Chaîne de Pauli invalide.")

    return kron_all([PAULI[c] for c in label])


PAULIS = generate_pauli_operators()

X1, X2, X3, X4 = PAULIS["X"]
Y1, Y2, Y3, Y4 = PAULIS["Y"]
Z1, Z2, Z3, Z4 = PAULIS["Z"]

IDENTITY = np.eye(HILBERT_DIM, dtype=complex)

Q = X1 @ X2


def two_body(A, i, B, j):
    """Produit de deux opérateurs locaux."""
    return pauli_operator(A, i) @ pauli_operator(B, j)


# ============================================================
# 4. HAMILTONIEN INITIAL — MODELE GEOMETRIQUE
# ============================================================

def build_hamiltonian(couplings=None):
    """
    Hamiltonien initial :

        H0 = - somme_i J_i X_i

    Modèle utilisé pour les tests géométriques,
    les états quantiques et les trajectoires de Bures.
    """
    if couplings is None:
        couplings = (1.0,) * N_QUBITS

    if len(couplings) != N_QUBITS:
        raise ValueError(
            "Il faut exactement quatre couplages."
        )

    hamiltonian = np.zeros(
        (HILBERT_DIM, HILBERT_DIM),
        dtype=complex
    )

    for coupling, x_operator in zip(
        couplings, PAULIS["X"]
    ):
        hamiltonian -= coupling * x_operator

    return hamiltonian


def analytic_spectrum(couplings=None):
    """Spectre analytique de H0."""
    if couplings is None:
        couplings = (1.0,) * N_QUBITS

    energies = []

    for signs in product((-1, 1), repeat=N_QUBITS):
        energy = -sum(
            j * sign for j, sign in zip(couplings, signs)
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
    state_norm = np.linalg.norm(state)

    if state_norm < TOL:
        raise ValueError("État de norme nulle.")

    return state / state_norm


def density_matrix_from_state(state):
    """Matrice de densité rho = |psi><psi|."""
    state = normalize_state(state)
    return np.outer(state, state.conj())


def maximally_mixed_state():
    """État totalement mélangé I/16."""
    return IDENTITY / HILBERT_DIM


def ghz_state(relative_phase=0.0):
    """
    Etat GHZ à quatre qubits :

        (|0000> + exp(i phi)|1111>) / sqrt(2).
    """
    state = np.zeros(HILBERT_DIM, dtype=complex)
    state[0] = 1.0 / np.sqrt(2.0)
    state[-1] = np.exp(1j * relative_phase) / np.sqrt(2.0)
    return state


def depolarized_state(state, mixing=0.1):
    """
    rho = (1-p)|psi><psi| + p I/d.
    """
    if not 0.0 <= mixing <= 1.0:
        raise ValueError("Le mélange doit être entre 0 et 1.")

    pure = density_matrix_from_state(state)
    mixed = maximally_mixed_state()

    return (1.0 - mixing) * pure + mixing * mixed


# ============================================================
# 6. VALIDATION DES MATRICES DE DENSITE
# ============================================================

def validate_density_matrix(rho, tol=TOL):
    """
    Vérifie :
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
        np.trace(rho).real, 1.0, atol=tol, rtol=0.0
    ):
        return False

    eigenvalues = np.linalg.eigvalsh(hermitian_part(rho))

    return bool(np.min(eigenvalues) >= -tol)


# ============================================================
# 7. FIDELITE D'UHLMANN
# ============================================================

def root_fidelity(rho, sigma):
    """
    Fidélité racine :

        f(rho,sigma) =
        Tr sqrt(sqrt(rho) sigma sqrt(rho)).
    """
    if not validate_density_matrix(rho):
        raise ValueError("rho invalide.")

    if not validate_density_matrix(sigma):
        raise ValueError("sigma invalide.")

    sqrt_rho = matrix_sqrt_psd(rho)

    middle = hermitian_part(
        sqrt_rho @ sigma @ sqrt_rho
    )

    eigenvalues = np.linalg.eigvalsh(middle)

    if np.min(eigenvalues) < -1e-7:
        raise ValueError("Terme intermédiaire non positif.")

    eigenvalues = np.clip(eigenvalues, 0.0, None)

    value = np.sum(np.sqrt(eigenvalues))

    return float(np.clip(value, 0.0, 1.0))


def uhlmann_fidelity(rho, sigma):
    """Fidélité d'Uhlmann au carré : F = f²."""
    f = root_fidelity(rho, sigma)
    return float(np.clip(f * f, 0.0, 1.0))


# ============================================================
# 8. DISTANCE DE BURES
# ============================================================

def bures_distance(rho, sigma):
    """
    Distance de Bures :

        d_B = sqrt(2(1-f))

    où f est la fidélité racine.
    """
    f = root_fidelity(rho, sigma)

    if np.allclose(rho, sigma, rtol=0.0, atol=1e-14):
        return 0.0

    return float(np.sqrt(max(0.0, 2.0 * (1.0 - f))))


# ============================================================
# 9. EVOLUTION UNITAIRE
# ============================================================

def unitary_operator(hamiltonian, time_value, hbar=1.0):
    """U(t) = exp(-iHt/hbar), par diagonalisation."""
    if hbar <= 0:
        raise ValueError("hbar doit être strictement positif.")

    eigenvalues, eigenvectors = np.linalg.eigh(
        hermitian_part(hamiltonian)
    )

    phases = np.exp(-1j * eigenvalues * time_value / hbar)

    return (
        eigenvectors
        @ np.diag(phases)
        @ eigenvectors.conj().T
    )


def evolve_state(state, hamiltonian, time_value, hbar=1.0):
    """Evolution d'un état pur."""
    state = normalize_state(state)

    U = unitary_operator(hamiltonian, time_value, hbar)

    return normalize_state(U @ state)


def evolve_density_matrix(
    rho, hamiltonian, time_value, hbar=1.0
):
    """Evolution rho(t) = U rho(0) U†."""
    U = unitary_operator(hamiltonian, time_value, hbar)

    evolved = U @ rho @ U.conj().T

    return hermitian_part(evolved)


def bures_trajectory(initial_state, hamiltonian, times):
    """
    Etats et distances de Bures entre instants consécutifs.
    """
    states = []
    density_matrices = []
    distances = []

    previous_rho = None

    for time_value in times:
        state = evolve_state(
            initial_state, hamiltonian, time_value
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
# 10. HAMILTONIEN COUPLE — MODELE SPECTRAL
# ============================================================

def build_coupled_hamiltonian(gc=GC, dc=DC):
    """
    Hamiltonien couplé :

        H = -X1 - X2 - X3 - X4
            -0.30 X1X2
            -0.20 X2X3
            -0.25 X3X4
            -gc Z1Z2
            -dc Z4
    """
    return (
        -X1 - X2 - X3 - X4
        -0.30 * two_body(PAULI_X, 0, PAULI_X, 1)
        -0.20 * two_body(PAULI_X, 1, PAULI_X, 2)
        -0.25 * two_body(PAULI_X, 2, PAULI_X, 3)
        -gc * two_body(PAULI_Z, 0, PAULI_Z, 1)
        -dc * Z4
    )


def analytic_coupled_spectrum(gc=GC, dc=DC):
    """
    Formule analytique du spectre couplé.

    s,q,a,b appartiennent à {-1,+1}.
    """
    energies = []

    for s, q, a, b in product(
        (1, -1), repeat=4
    ):
        k = 1.2 if s == 1 else 0.8

        energy = (
            -0.3 * q
            + a * np.hypot(1.0 + k * q, gc)
            + b * np.hypot(1.0 + 0.25 * s, dc)
            - s
        )

        energies.append(energy)

    return np.sort(np.array(energies))


def spectral_groups(values, tol=1e-8):
    """Regroupe les valeurs propres à une tolérance donnée."""
    groups = []

    for value in np.sort(np.real(values)):
        if not groups or abs(value - groups[-1][0]) > tol:
            groups.append([float(value), 1])
        else:
            groups[-1][1] += 1

    return groups


def spectral_commutant_dimension(values, tol=1e-8):
    """
    Pour une matrice hermitienne :

        dim C(H) = somme_j m_j².
    """
    groups = spectral_groups(values, tol)
    return sum(multiplicity ** 2 for _, multiplicity in groups)


# ============================================================
# 11. COMMUTANT PAR SVD
# ============================================================

def commutator_superoperator(H):
    """
    Construit la matrice de l'application linéaire :

        A -> [H,A]

    dans la base des 256 chaînes de Pauli.
    """
    columns = []

    for indices in product(range(4), repeat=4):
        label = "".join("IXYZ"[i] for i in indices)
        P = pauli_string(label)

        C = commutator(H, P)
        columns.append(C.reshape(-1))

    return np.column_stack(columns)


def commutant_dimension_svd(H, tolerance=1e-8):
    """
    Dimension du noyau de A -> [H,A].

    La SVD est effectuée sur la matrice complexe
    de dimension 256 x 256.
    """
    M = commutator_superoperator(H)

    singular_values = np.linalg.svd(
        M, compute_uv=False
    )

    rank = int(np.sum(singular_values > tolerance))
    nullity = M.shape[1] - rank

    return nullity, singular_values


# ============================================================
# 12. SYMETRIES DE PAULI ET DECOMPOSITION
# ============================================================

def build_decomposition(gc=GC, dc=DC):
    """
    Décomposition :

        H = K + h - X3

    avec :

        K = -X1 - X2 -0.30 X1X2
            -gc Z1Z2 -0.20 X2X3

        h = -X4 -0.25 X3X4 -dc Z4.
    """
    K = (
        -X1 - X2
        -0.30 * Q
        -gc * two_body(PAULI_Z, 0, PAULI_Z, 1)
        -0.20 * two_body(PAULI_X, 1, PAULI_X, 2)
    )

    h = (
        -X4
        -0.25 * two_body(PAULI_X, 2, PAULI_X, 3)
        -dc * Z4
    )

    return K, h


# ============================================================
# 13. DOUBLEt ET PROJECTEURS
# ============================================================

def construct_doublet(H, energy=DOUBLEt_ENERGY):
    """
    Extrait le sous-espace propre double et diagonalise
    Q = X1X2 dans ce sous-espace.

    Retourne :
        eigenvalues, D

    Les colonnes de D sont ordonnées selon Q = (+1,-1).
    """
    eigenvalues, eigenvectors = np.linalg.eigh(H)

    indices = np.argsort(
        np.abs(eigenvalues - energy)
    )[:2]

    D0 = eigenvectors[:, indices]

    Q_reduced = D0.conj().T @ Q @ D0

    q_values, q_vectors = np.linalg.eigh(Q_reduced)

    order = np.argsort(q_values)[::-1]

    D = D0 @ q_vectors[:, order]

    return eigenvalues, D


def doublet_projector(D):
    """Projecteur orthogonal sur le doublet."""
    return D @ D.conj().T


def perturbation_effective_matrix(D, V):
    """Projection d'un opérateur V dans le doublet."""
    return D.conj().T @ V @ D


def pauli_coefficients_2x2(matrix):
    """
    Décomposition hermitienne :

        M = a I + b sigma_x + c sigma_y + d sigma_z.
    """
    sigma_x = PAULI_X
    sigma_y = PAULI_Y
    sigma_z = PAULI_Z

    M = hermitian_part(matrix)

    a = float(np.real(np.trace(M) / 2.0))
    b = float(np.real(np.trace(M @ sigma_x) / 2.0))
    c = float(np.real(np.trace(M @ sigma_y) / 2.0))
    d = float(np.real(np.trace(M @ sigma_z) / 2.0))

    return a, b, c, d


def first_order_gap_coefficient(D, V):
    """
    Pour H(epsilon)=H-epsilon V :

        Delta E / |epsilon|
        = 2 sqrt(b²+c²+d²).
    """
    effective = perturbation_effective_matrix(D, V)
    a, b, c, d = pauli_coefficients_2x2(effective)

    gap = 2.0 * np.sqrt(b*b + c*c + d*d)

    return {
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "gap_coefficient": float(gap),
        "effective": effective
    }


# ============================================================
# 14. ORBITE UNITAIRE Y3 / Z3
# ============================================================

def rotation_x3(theta):
    """
    U(theta) = exp(-i theta X3 / 2).
    """
    return (
        np.cos(theta / 2.0) * IDENTITY
        - 1j * np.sin(theta / 2.0) * X3
    )


def rotated_y3(theta):
    """
    U(theta) Y3 U(theta)†
      = cos(theta) Y3 + sin(theta) Z3.
    """
    return (
        np.cos(theta) * Y3
        + np.sin(theta) * Z3
    )


# ============================================================
# 15. TESTS DU MODELE GEOMETRIQUE ET DE BURES
# ============================================================

def run_geometry_tests():
    tests = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        tests.append(name)

    vertices = generate_vertices()
    facets = generate_facets()
    adjacency = generate_dual_adjacency(facets)

    check("8 sommets", len(vertices) == 8)
    check("16 facettes", len(facets) == 16)
    check("24 arêtes", count_polytope_edges(vertices) == 24)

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

    quantum_adjacency = sum(
        PAULIS["X"],
        np.zeros_like(adjacency, dtype=complex)
    )

    check(
        "Correspondance A = somme X_i",
        np.allclose(adjacency, quantum_adjacency)
    )

    for i in range(N_QUBITS):
        x = PAULIS["X"][i]
        y = PAULIS["Y"][i]
        z = PAULIS["Z"][i]

        check(
            f"X{i}² = I",
            np.allclose(x @ x, IDENTITY)
        )

        check(
            f"Y{i}² = I",
            np.allclose(y @ y, IDENTITY)
        )

        check(
            f"Z{i}² = I",
            np.allclose(z @ z, IDENTITY)
        )

        check(
            f"[X{i},Y{i}] = 2iZ",
            np.allclose(commutator(x, y), 2j * z)
        )

    H0 = build_hamiltonian()

    check("Hamiltonien initial hermitien", is_hermitian(H0))

    numerical = np.linalg.eigvalsh(H0)
    analytical = analytic_spectrum()

    check(
        "Spectre initial analytique",
        np.allclose(numerical, analytical, atol=TOL)
    )

    expected = np.array([
        -4, -2, -2, -2, -2,
        0, 0, 0, 0, 0, 0,
        2, 2, 2, 2, 4
    ], dtype=float)

    check(
        "Multiplicités initiales 1-4-6-4-1",
        np.allclose(numerical, expected)
    )

    state_0000 = computational_basis_state(0)
    state_1111 = computational_basis_state(15)

    ghz_zero = ghz_state(0.0)
    ghz_phase = ghz_state(np.pi / 2.0)

    rho_0000 = density_matrix_from_state(state_0000)
    rho_ghz = density_matrix_from_state(ghz_zero)
    rho_mixed = maximally_mixed_state()

    rho_depolarized = depolarized_state(
        ghz_zero, mixing=0.2
    )

    check("Etat pur valide", validate_density_matrix(rho_0000))
    check("Etat GHZ valide", validate_density_matrix(rho_ghz))
    check("Etat mélangé valide", validate_density_matrix(rho_mixed))
    check(
        "Etat dépolarisé valide",
        validate_density_matrix(rho_depolarized)
    )

    check(
        "Fidélité identité",
        np.isclose(root_fidelity(rho_ghz, rho_ghz), 1.0)
    )

    check(
        "Distance identité nulle",
        np.isclose(bures_distance(rho_ghz, rho_ghz), 0.0)
    )

    rho_1111 = density_matrix_from_state(state_1111)

    check(
        "Fidélité bases orthogonales",
        np.isclose(root_fidelity(rho_0000, rho_1111), 0.0)
    )

    check(
        "Distance Bures bases orthogonales",
        np.isclose(
            bures_distance(rho_0000, rho_1111),
            np.sqrt(2.0)
        )
    )

    phase_root = root_fidelity(
        rho_ghz,
        density_matrix_from_state(ghz_phase)
    )

    check(
        "Fidélité GHZ avec phase relative",
        np.isclose(phase_root, 1.0 / np.sqrt(2.0))
    )

    check(
        "Fidélité au carré",
        np.isclose(
            uhlmann_fidelity(
                rho_ghz,
                density_matrix_from_state(ghz_phase)
            ),
            0.5
        )
    )

    check(
        "Distance Bures de phase",
        np.isclose(
            bures_distance(
                rho_ghz,
                density_matrix_from_state(ghz_phase)
            ),
            np.sqrt(2.0 * (1.0 - 1.0 / np.sqrt(2.0)))
        )
    )

    check(
        "Fidélité pur-mélangé",
        np.isclose(
            root_fidelity(rho_ghz, rho_mixed),
            1.0 / 4.0
        )
    )

    U = unitary_operator(H0, 0.37)

    check(
        "Unitarité U†U=I",
        np.allclose(U.conj().T @ U, IDENTITY, atol=TOL)
    )

    evolved = evolve_density_matrix(
        rho_depolarized, H0, 0.37
    )

    check(
        "Evolution conserve la validité",
        validate_density_matrix(evolved)
    )

    times = np.linspace(0.0, 1.0, 6)

    trajectory = bures_trajectory(
        state_0000, H0, times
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
        "Distances non négatives",
        all(d >= -TOL for d in trajectory["step_distances"])
    )

    check(
        "Etats normalisés",
        all(
            np.isclose(np.linalg.norm(s), 1.0, atol=TOL)
            for s in trajectory["states"]
        )
    )

    return tests


# ============================================================
# 16. TESTS DU HAMILTONIEN COUPLE ET DU COMMUTANT
# ============================================================

def run_symmetry_tests():
    tests = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        tests.append(name)

    H = build_coupled_hamiltonian()

    # Construction et hermiticité
    check("Hamiltonien couplé 16x16", H.shape == (16, 16))
    check("Hamiltonien couplé hermitien", is_hermitian(H))
    check("Trace du Hamiltonien couplé nulle",
          abs(np.trace(H)) < TOL)

    # Spectre analytique et numérique
    numerical = np.linalg.eigvalsh(H)
    analytical = analytic_coupled_spectrum()

    spectral_error = np.max(
        np.abs(numerical - analytical)
    )

    check(
        "Spectre analytique = matriciel",
        spectral_error < 1e-10
    )

    groups = spectral_groups(numerical)
    multiplicities = [m for _, m in groups]

    check(
        "15 valeurs propres distinctes",
        len(groups) == 15
    )

    check(
        "14 niveaux simples et un doublet",
        multiplicities.count(1) == 14
        and multiplicities.count(2) == 1
    )

    dimension_spectral = sum(m*m for m in multiplicities)

    check(
        "Dimension spectrale du commutant = 18",
        dimension_spectral == 18
    )

    doublet_value = min(
        groups,
        key=lambda item: abs(item[0] - DOUBLEt_ENERGY)
    )[0]

    check(
        "Doublet à -1.95",
        abs(doublet_value - DOUBLEt_ENERGY) < 1e-9
    )

    distinct = np.array([value for value, _ in groups])
    gaps = np.diff(distinct)

    check(
        "Ecart spectral minimal positif",
        len(gaps) > 0 and np.min(gaps) > 0
    )

    # SVD du commutant
    svd_dimensions = []

    for tolerance in COMMUTANT_TOLERANCES:
        dimension, singular_values = commutant_dimension_svd(
            H, tolerance
        )

        svd_dimensions.append(dimension)

        check(
            "Dimension SVD à %.0e = 18" % tolerance,
            dimension == 18
        )

    check(
        "Concordance dimension spectrale / SVD",
        all(d == dimension_spectral for d in svd_dimensions)
    )

    # Contrôle négatif
    H_perturbed = build_coupled_hamiltonian(
        gc=GC + 0.001,
        dc=DC
    )

    values_perturbed = np.linalg.eigvalsh(H_perturbed)

    groups_perturbed = spectral_groups(values_perturbed)

    dimension_perturbed = spectral_commutant_dimension(
        values_perturbed
    )

    check(
        "Contrôle négatif : 16 niveaux distincts",
        len(groups_perturbed) == 16
    )

    check(
        "Contrôle négatif : dimension 16",
        dimension_perturbed == 16
    )

    # Symétries de Pauli
    symmetries = {
        "IIII": pauli_string("IIII"),
        "IIXI": X3,
        "XXII": Q,
        "XXXI": Q @ X3
    }

    for label, operator in symmetries.items():
        check(
            "Symétrie Pauli " + label,
            matrix_norm(commutator(H, operator)) < TOL
        )

    # Décomposition
    K, h = build_decomposition()

    check(
        "H = K + h - X3",
        matrix_norm(H - (K + h - X3)) < TOL
    )

    check(
        "[K,h] = 0",
        matrix_norm(commutator(K, h)) < TOL
    )

    check(
        "[H,K] = 0",
        matrix_norm(commutator(H, K)) < TOL
    )

    check(
        "[H,h] = 0",
        matrix_norm(commutator(H, h)) < TOL
    )

    check(
        "[K,Q] = 0",
        matrix_norm(commutator(K, Q)) < TOL
    )

    check(
        "[h,Q] = 0",
        matrix_norm(commutator(h, Q)) < TOL
    )

    # Doublet et projecteurs
    eigenvalues, D = construct_doublet(H)

    P = doublet_projector(D)

    check(
        "Base orthonormale du doublet",
        matrix_norm(D.conj().T @ D - np.eye(2)) < 1e-10
    )

    Q_reduced = D.conj().T @ Q @ D

    check(
        "Q diagonal dans le doublet (+1,-1)",
        matrix_norm(
            Q_reduced - np.diag([1.0, -1.0])
        ) < 1e-9
    )

    check(
        "Résidu propre du doublet",
        matrix_norm(H @ D - DOUBLEt_ENERGY * D) < 1e-9
    )

    check(
        "Projecteur idempotent",
        matrix_norm(P @ P - P) < 1e-10
    )

    check(
        "Trace du projecteur égale 2",
        abs(np.trace(P) - 2.0) < 1e-10
    )

    check(
        "Projecteur invariant",
        matrix_norm(commutator(H, P)) < 1e-9
    )

    check(
        "Résidu énergétique du projecteur",
        matrix_norm(H @ P - DOUBLEt_ENERGY * P) < 1e-9
    )

    # Perturbations au premier ordre
    perturbations = {
        "X1": X1,
        "X2": X2,
        "X3": X3,
        "X4": X4,
        "Y1": Y1,
        "Y2": Y2,
        "Y3": Y3,
        "Y4": Y4,
        "Z1": Z1,
        "Z2": Z2,
        "Z3": Z3,
        "Z4": Z4,
        "Z1Z4": two_body(PAULI_Z, 0, PAULI_Z, 3),
        "Z1X4": two_body(PAULI_Z, 0, PAULI_X, 3)
    }

    perturbation_results = {}

    for name, V in perturbations.items():
        result = first_order_gap_coefficient(D, V)
        perturbation_results[name] = result

    check(
        "X3 sans séparation au premier ordre",
        perturbation_results["X3"]["gap_coefficient"] < 1e-9
    )

    check(
        "Z1Z4 couple le doublet au premier ordre",
        perturbation_results["Z1Z4"]["gap_coefficient"] > 0.1
    )

    # Protection exacte par X3
    effective_X3 = D.conj().T @ X3 @ D

    check(
        "X3 agit comme identité dans le doublet",
        matrix_norm(effective_X3 - np.eye(2)) < 1e-9
    )

    # Orbite unitaire Y3/Z3
    reference_spectrum = np.linalg.eigvalsh(
        H - 0.1 * Y3
    )

    max_H_error = 0.0
    max_rotation_error = 0.0
    max_spectrum_error = 0.0

    for theta in np.linspace(0.0, 2.0 * np.pi, 361):
        U = rotation_x3(theta)

        transformed_H = U @ H @ U.conj().T
        transformed_Y3 = U @ Y3 @ U.conj().T
        expected_Y3 = rotated_y3(theta)

        max_H_error = max(
            max_H_error,
            matrix_norm(transformed_H - H)
        )

        max_rotation_error = max(
            max_rotation_error,
            matrix_norm(transformed_Y3 - expected_Y3)
        )

        spectrum = np.linalg.eigvalsh(
            H - 0.1 * expected_Y3
        )

        max_spectrum_error = max(
            max_spectrum_error,
            float(np.max(np.abs(spectrum - reference_spectrum)))
        )

    check(
        "Invariance unitaire de H",
        max_H_error < 1e-10
    )

    check(
        "Rotation Y3 vers Z3",
        max_rotation_error < 1e-10
    )

    check(
        "Invariance du spectre perturbé",
        max_spectrum_error < 1e-10
    )

    # Rapport des quantités importantes
    print("\nDETAILS DU MODELE COUPLE")
    print("gc =", GC)
    print("dc =", DC)
    print("Multiplicités =", multiplicities)
    print("Dimension spectrale =", dimension_spectral)
    print("Ecart spectral minimal =", float(np.min(gaps)))
    print("Dimensions SVD =", svd_dimensions)
    print("Dimension après perturbation =", dimension_perturbed)
    print("Erreur spectrale analytique =", float(spectral_error))
    print("Résidu maximal UHU† =", max_H_error)
    print("Résidu maximal rotation Y3/Z3 =", max_rotation_error)
    print("Ecart spectral maximal sur l'orbite =", max_spectrum_error)

    print("\nCOEFFICIENTS DE PERTURBATION")
    for name, result in perturbation_results.items():
        print(
            "%-5s a=% .6f b=% .6f c=% .6f d=% .6f gap=% .6f"
            % (
                name,
                result["a"],
                result["b"],
                result["c"],
                result["d"],
                result["gap_coefficient"]
            )
        )

    return tests


# ============================================================
# 17. RAPPORT PRINCIPAL
# ============================================================

def main():
    print("=" * 72)
    print("QUANTUM 16-CELL GEOMETRY")
    print("UHL­MANN FIDELITY | BURES GEOMETRY")
    print("COUPLED HAMILTONIAN | SYMMETRY AUDIT")
    print("=" * 72)

    print("\nPART I — GEOMETRIE")

    vertices = generate_vertices()
    facets = generate_facets()
    adjacency = generate_dual_adjacency(facets)

    print("Dimension :", DIMENSION)
    print("Sommets :", len(vertices))
    print("Arêtes :", count_polytope_edges(vertices))
    print("Facettes tétraédriques :", len(facets))
    print("Arêtes du graphe dual :", int(np.sum(adjacency) // 2))
    print("Degré du graphe dual :", int(np.sum(adjacency[0])))

    print("\nPART II — MODELE INITIAL")

    H0 = build_hamiltonian()

    print("Dimension de Hilbert :", HILBERT_DIM)
    print("Hamiltonien hermitien :", is_hermitian(H0))
    print("Spectre initial :", np.linalg.eigvalsh(H0))

    print("\nPART III — INFORMATION QUANTIQUE")

    rho_ghz_0 = density_matrix_from_state(ghz_state(0.0))
    rho_ghz_phase = density_matrix_from_state(
        ghz_state(np.pi / 2.0)
    )

    print(
        "Fidélité racine GHZ :",
        root_fidelity(rho_ghz_0, rho_ghz_phase)
    )

    print(
        "Fidélité au carré GHZ :",
        uhlmann_fidelity(rho_ghz_0, rho_ghz_phase)
    )

    print(
        "Distance de Bures GHZ :",
        bures_distance(rho_ghz_0, rho_ghz_phase)
    )

    print("\nPART IV — TRAJECTOIRE DE BURES")

    trajectory = bures_trajectory(
        computational_basis_state(0),
        H0,
        np.linspace(0.0, 1.0, 6)
    )

    for index, distance in enumerate(
        trajectory["step_distances"]
    ):
        print(
            "Etape %d -> %d : %.10f"
            % (index, index + 1, distance)
        )

    print("\nPART V — AUDIT INTEGRE")

    geometry_tests = run_geometry_tests()
    print("Tests géométrie / Bures :", len(geometry_tests))

    symmetry_tests = run_symmetry_tests()
    print("Tests symétrie / spectre :", len(symmetry_tests))

    total = len(geometry_tests) + len(symmetry_tests)

    print("\n" + "=" * 72)
    print("BILAN FINAL")
    print("=" * 72)
    print("Tests géométrie / Bures :", len(geometry_tests))
    print("Tests symétrie / spectre :", len(symmetry_tests))
    print("Total :", total)
    print("ECHECS : 0")
    print("=" * 72)
    print("TOUS LES TESTS SONT PASSES.")


if __name__ == "__main__":
    main()
