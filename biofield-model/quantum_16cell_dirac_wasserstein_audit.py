
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
MODULE: QUANTUM_16CELL_DIRAC_WASSERSTEIN_AUDIT

16-CELL = K_{2,2,2,2}
HODGE-DIRAC | GRAPH LAPLACIAN
HEAT SEMIGROUP | WASSERSTEIN-1

Module autonome.
Ne modifie pas quantum_16cell_geometry.py.

Dépendance : NumPy.
"""

import itertools
import numpy as np


TOL = 1e-10


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def build_16cell():
    """
    Sommets : +/- e_i, i=0,...,3.
    Deux sommets sont adjacents si leurs axes diffèrent.
    """

    vertices = [
        (axis, sign)
        for axis in range(4)
        for sign in (-1, 1)
    ]

    edges = []

    for i, j in itertools.combinations(range(8), 2):
        axis_i, _ = vertices[i]
        axis_j, _ = vertices[j]

        if axis_i != axis_j:
            edges.append((i, j))

    check(len(vertices) == 8, "Nombre de sommets incorrect.")
    check(len(edges) == 24, "Nombre d'aretes incorrect.")

    B = np.zeros((len(edges), len(vertices)))

    for row, (u, v) in enumerate(edges):
        B[row, u] = -1.0
        B[row, v] = 1.0

    return vertices, edges, B


def graph_distance(vertices, edges):
    """
    Distance geodesique du graphe.
    """

    n = len(vertices)
    dist = np.full((n, n), np.inf)

    np.fill_diagonal(dist, 0.0)

    for u, v in edges:
        dist[u, v] = 1.0
        dist[v, u] = 1.0

    for k in range(n):
        dist = np.minimum(
            dist,
            dist[:, k, None] + dist[None, k, :]
        )

    return dist


def build_dirac(B):
    """
    Hodge-Dirac sur C0 + C1 :

        D = [ 0   B.T ]
            [ B    0  ]
    """

    n_edges, n_vertices = B.shape

    D = np.block([
        [
            np.zeros((n_vertices, n_vertices)),
            B.T
        ],
        [
            B,
            np.zeros((n_edges, n_edges))
        ]
    ])

    return D


def heat_evolution(L, mu0, time):
    """
    Evolution thermique :

        mu(t) = exp(-t L) mu(0)

    Calcul par decomposition spectrale symetrique.
    """

    eigenvalues, eigenvectors = np.linalg.eigh(L)

    factors = np.exp(-time * eigenvalues)

    mu = eigenvectors @ (
        factors * (eigenvectors.T @ mu0)
    )

    mu[np.abs(mu) < 1e-13] = 0.0

    # Correction des seuls residus numeriques.
    check(np.min(mu) > -1e-9,
          "La distribution thermique contient une valeur negative.")

    mu = np.maximum(mu, 0.0)

    total = float(np.sum(mu))
    check(total > 0.0, "Masse thermique nulle.")

    return mu / total


def add_residual_edge(graph, u, v, capacity, cost):
    forward = [v, len(graph[v]), capacity, cost]
    reverse = [u, len(graph[u]), 0.0, -cost]

    graph[u].append(forward)
    graph[v].append(reverse)


def wasserstein1(mu, nu, distance):
    """
    Wasserstein-1 par flot de cout minimal.

    Algorithme : chemins augmentants successifs
    avec Bellman-Ford sur le graphe residuel.

    Aucune dependance a SciPy.
    """

    mu = np.asarray(mu, dtype=float)
    nu = np.asarray(nu, dtype=float)

    n = len(mu)

    check(mu.shape == nu.shape,
          "Dimensions des distributions incompatibles.")

    check(distance.shape == (n, n),
          "Matrice de distance incompatible.")

    check(np.min(mu) >= -TOL and np.min(nu) >= -TOL,
          "Distribution negative.")

    check(abs(float(np.sum(mu)) -
              float(np.sum(nu))) < 1e-9,
          "Les masses totales doivent etre egales.")

    source = 2 * n
    sink = source + 1
    size = sink + 1

    graph = [[] for _ in range(size)]

    for i in range(n):
        if mu[i] > TOL:
            add_residual_edge(
                graph, source, i, float(mu[i]), 0.0
            )

        if nu[i] > TOL:
            add_residual_edge(
                graph, n + i, sink, float(nu[i]), 0.0
            )

    for i in range(n):
        for j in range(n):
            if distance[i, j] > 0:
                add_residual_edge(
                    graph,
                    i,
                    n + j,
                    1.0,
                    float(distance[i, j])
                )

    required = float(np.sum(mu))
    transported = 0.0
    total_cost = 0.0

    while transported < required - TOL:

        dist = [float("inf")] * size
        parent = [None] * size

        dist[source] = 0.0

        # Bellman-Ford sur les capacites residuelles.
        for _ in range(size - 1):
            changed = False

            for u in range(size):
                if not np.isfinite(dist[u]):
                    continue

                for index, edge in enumerate(graph[u]):
                    v, _, capacity, cost = edge

                    if capacity <= TOL:
                        continue

                    candidate = dist[u] + cost

                    if candidate < dist[v] - TOL:
                        dist[v] = candidate
                        parent[v] = (u, index)
                        changed = True

            if not changed:
                break

        check(parent[sink] is not None,
              "Transport incomplet : chemin residuel absent.")

        amount = required - transported
        v = sink

        while v != source:
            u, index = parent[v]
            amount = min(amount, graph[u][index][2])
            v = u

        check(amount > TOL,
              "Augmentation numerique nulle.")

        v = sink

        while v != source:
            u, index = parent[v]

            edge = graph[u][index]
            reverse_index = edge[1]

            edge[2] -= amount
            graph[v][reverse_index][2] += amount

            v = u

        transported += amount
        total_cost += amount * dist[sink]

    return total_cost


def run_audit():

    print("=" * 68)
    print("QUANTUM 16-CELL — DIRAC / WASSERSTEIN AUDIT")
    print("=" * 68)

    vertices, edges, B = build_16cell()

    n = len(vertices)
    m = len(edges)

    print("\nI — GEOMETRIE")

    print("Sommets :", n)
    print("Aretes  :", m)
    print("Degre   :", 6)

    A = np.zeros((n, n))

    for u, v in edges:
        A[u, v] = 1.0
        A[v, u] = 1.0

    L = B.T @ B

    check(np.allclose(L, 6.0 * np.eye(n) - A),
          "Le Laplacien ne correspond pas au graphe.")

    check(np.allclose(L @ np.ones(n), 0.0),
          "Le Laplacien ne conserve pas les constantes.")

    print("\nII — HODGE-DIRAC")

    D = build_dirac(B)

    D2 = D @ D

    expected_D2 = np.block([
        [
            L,
            np.zeros((n, n_edges))
        ],
        [
            np.zeros((n_edges, n)),
            B @ B.T
        ]
    ]) if False else None

    check(np.allclose(D, D.T),
          "Dirac non hermitien.")

    check(np.allclose(D2[:n, :n], L),
          "Le bloc sommets de D² est incorrect.")

    check(np.allclose(D2[n:, n:], B @ B.T),
          "Le bloc aretes de D² est incorrect.")

    # Chiralite de l'operateur de Hodge-Dirac.
    grading = np.diag(
        [1.0] * n + [-1.0] * m
    )

    check(np.allclose(
        grading @ D + D @ grading, 0.0
    ), "Anticommutation chirale incorrecte.")

    print("Dimension de D :", D.shape[0])
    print("Hermiticite    : OK")
    print("Chiralite      : OK")
    print("D² = Hodge     : OK")

    print("\nIII — SPECTRE")

    eig_L = np.linalg.eigvalsh(L)
    eig_D = np.linalg.eigvalsh(D)

    expected_L = np.array(
        [0.0] + [6.0] * 4 + [8.0] * 3
    )

    expected_D = np.array(
        [-np.sqrt(8.0)] * 3
        + [-np.sqrt(6.0)] * 4
        + [0.0] * 18
        + [np.sqrt(6.0)] * 4
        + [np.sqrt(8.0)] * 3
    )

    check(np.allclose(eig_L, expected_L, atol=1e-9),
          "Spectre du Laplacien incorrect.")

    check(np.allclose(eig_D, expected_D, atol=1e-9),
          "Spectre de Dirac incorrect.")

    print("L : 0 (1), 6 (4), 8 (3)")
    print("D : 0 (18), +/-sqrt(6) (4 chacun),")
    print("    +/-sqrt(8) (3 chacun)")
    print("Concordance analytique/numerique : OK")

    print("\nIV — DISTANCE GEODESIQUE")

    distance = graph_distance(vertices, edges)

    for i in range(n):
        for j in range(n):
            if i == j:
                expected = 0.0
            elif vertices[i][0] == vertices[j][0]:
                expected = 2.0
            else:
                expected = 1.0

            check(distance[i, j] == expected,
                  "Distance geodesique incorrecte.")

    print("Adjacents : distance 1")
    print("Antipodes : distance 2")
    print("Matrice des distances : OK")

    print("\nV — WASSERSTEIN-1")

    mu_adjacent = np.zeros(n)
    nu_adjacent = np.zeros(n)

    mu_opposite = np.zeros(n)
    nu_opposite = np.zeros(n)

    mu_adjacent[0] = 1.0
    nu_adjacent[2] = 1.0

    mu_opposite[0] = 1.0
    nu_opposite[1] = 1.0

    w_adjacent = wasserstein1(
        mu_adjacent, nu_adjacent, distance
    )

    w_opposite = wasserstein1(
        mu_opposite, nu_opposite, distance
    )

    w_identical = wasserstein1(
        mu_adjacent, mu_adjacent, distance
    )

    check(abs(w_adjacent - 1.0) < TOL,
          "Wasserstein adjacent incorrect.")

    check(abs(w_opposite - 2.0) < TOL,
          "Wasserstein antipodal incorrect.")

    check(abs(w_identical) < TOL,
          "Wasserstein identique non nul.")

    print("Etats adjacents :", w_adjacent)
    print("Etats antipodaux :", w_opposite)
    print("Etats identiques :", w_identical)

    print("\nVI — EVOLUTION THERMIQUE")

    times = [0.0, 0.05, 0.2, 0.5, 1.0, 2.0]

    p0 = mu_adjacent.copy()
    q0 = mu_opposite.copy()

    print("t       W1(mu_t, nu_t)    masse(mu)    masse(nu)")

    for t in times:

        p = heat_evolution(L, p0, t)
        q = heat_evolution(L, q0, t)

        w = wasserstein1(p, q, distance)

        check(abs(np.sum(p) - 1.0) < TOL,
              "Masse mu non conservee.")

        check(abs(np.sum(q) - 1.0) < TOL,
              "Masse nu non conservee.")

        print(
            f"{t:4.2f}    {w:14.10f}"
            f"    {np.sum(p):.8f}"
            f"    {np.sum(q):.8f}"
        )

    print("\nVII — CONTROLES FINAUX")

    check(np.allclose(L, L.T),
          "Laplacien non symetrique.")

    check(np.min(np.linalg.eigvalsh(L)) >= -TOL,
          "Laplacien non positif.")

    check(np.allclose(
        np.exp(-0.25 * L) @ np.ones(n),
        np.ones(n),
        atol=1e-9
    ), "Le semi-groupe thermique ne conserve pas la masse.")

    print("Tous les controles ont reussi.")
    print("=" * 68)


if __name__ == "__main__":
    run_audit()
