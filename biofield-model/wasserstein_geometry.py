"""
wasserstein_geometry.py

Distance de Wasserstein quantique d'ordre 1 pour n qudits (n >= 2).

Référence : De Palma, Marvian, Trevisan, Lloyd (2021),
IEEE Trans. Inf. Theory 67, 6627-6643, doi:10.1109/TIT.2021.3076442

Primal :
    W1 = min 1/2 sum_i ||X_i||_1
         avec sum_i X_i = rho - sigma et Tr_i X_i = 0
Dual :
    W1 = max Tr[H (rho - sigma)]  avec ||H||_L <= 1
    ||H||_L = 2 max_i min_K ||H - I_i (x) K||_inf

Après résolution, les deux solutions sont réparées pour respecter les
contraintes, ce qui donne lower <= W1 <= upper (à l'arrondi flottant près).
Dépendances : numpy, cvxpy (solveur CLARABEL).
coherence_measures.py est utilisé s'il est présent, sinon un
validateur local le remplace.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

try:
    from coherence_measures import validate_density_matrix
except ModuleNotFoundError as exc:
    if exc.name != "coherence_measures":
        raise

    def validate_density_matrix(rho, atol=1e-10):
        m = np.asarray(rho, dtype=np.complex128)
        if m.ndim != 2 or m.shape[0] != m.shape[1] or not np.all(np.isfinite(m)):
            raise ValueError("Matrice carrée et finie requise.")
        if not np.allclose(m, m.conj().T, atol=atol, rtol=0.0):
            raise ValueError("Matrice non hermitienne.")
        m = 0.5 * (m + m.conj().T)
        if abs(np.trace(m) - 1) > atol or np.linalg.eigvalsh(m)[0] < -atol:
            raise ValueError("Trace 1 et positivité requises.")
        return m


@dataclass(frozen=True)
class W1Result:
    lower: float          # borne inférieure (duale réparée)
    upper: float          # borne supérieure (primale réparée)
    trace_distance: float # 1/2 ||rho - sigma||_1
    witness: np.ndarray   # observable H avec ||H||_L <= 1
    plan: tuple           # X_i : part du transport sur chaque qudit
    statuses: tuple       # statuts du solveur (primal, dual)

    @property
    def value(self) -> float:
        return 0.5 * (self.lower + self.upper)

    @property
    def gap(self) -> float:
        return self.upper - self.lower

    @property
    def shares(self) -> tuple:
        """Coût par qudit du plan trouvé (pas forcément unique)."""
        return tuple(_half_norm1(x) for x in self.plan)


def _half_norm1(m) -> float:
    return float(0.5 * np.abs(np.linalg.eigvalsh(m)).sum())


def _local_mean(m, i: int, dims: tuple):
    """E_i(m) : remplace le qudit i par I/d après trace partielle."""
    n, d = len(dims), dims[i]
    t = m.reshape(dims + dims)
    red = np.trace(t, axis1=i, axis2=n + i)
    out = np.multiply.outer(np.eye(d) / d, red)
    out = np.moveaxis(out, (0, 1), (i, n + i))
    return out.reshape(m.shape)


def _repair_plan(parts, delta, dims):
    """Impose Tr_i X_i = 0 et sum_i X_i = delta."""
    X = [x - _local_mean(x, i, dims) for i, x in enumerate(parts)]
    rest = delta - sum(X)
    for i in range(len(dims)):
        mean = _local_mean(rest, i, dims)
        X[i] = X[i] + rest - mean
        rest = mean
    return tuple(0.5 * (x + x.conj().T) for x in X)


def _embed(K, i: int, dims: tuple):
    """Construit I_i (x) K, K agissant sur les autres sous-systèmes."""
    total = int(np.prod(dims))
    order = [i] + [j for j in range(len(dims)) if j != i]
    idx = np.arange(total).reshape(dims).transpose(order).ravel()
    P = np.zeros((total, total))
    P[idx, np.arange(total)] = 1.0
    return P @ cp.kron(np.eye(dims[i]), K) @ P.T


def _solve(problem, solver):
    problem.solve(solver=solver)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise ArithmeticError(f"Échec du solveur : {problem.status}")


def quantum_w1(rho, sigma, dims=(2, 2), atol=1e-10, solver=cp.CLARABEL) -> W1Result:
    """Calcule W1(rho, sigma) sur des sous-systèmes de dimensions dims."""
    dims = tuple(int(d) for d in dims)
    if len(dims) < 2 or min(dims) < 2 or len(set(dims)) != 1:
        raise ValueError("Il faut au moins deux qudits de même dimension.")
    rho = validate_density_matrix(rho, atol=atol)
    sigma = validate_density_matrix(sigma, atol=atol)
    total = int(np.prod(dims))
    if rho.shape != (total, total) or sigma.shape != (total, total):
        raise ValueError("Dimensions incompatibles avec dims.")
    delta = rho - sigma
    delta = 0.5 * (delta + delta.conj().T)
    delta -= np.trace(delta).real / total * np.eye(total)
    n = len(dims)
    td = _half_norm1(delta)
    if td <= atol:
        # États égaux à la tolérance près : bornes théoriques directes
        zero = np.zeros((total, total), complex)
        X = _repair_plan([zero] * n, delta, dims)
        return W1Result(td, sum(_half_norm1(x) for x in X), td, zero, X,
                        ("non résolu", "non résolu"))

    # Primal
    X = [cp.Variable((total, total), hermitian=True) for _ in range(n)]
    cons = [sum(X) == delta]
    cons += [cp.partial_trace(X[i], dims, axis=i) == 0 for i in range(n)]
    primal = cp.Problem(cp.Minimize(0.5 * sum(cp.normNuc(x) for x in X)), cons)
    _solve(primal, solver)

    # Dual
    H = cp.Variable((total, total), hermitian=True)
    half = 0.5 * np.eye(total)
    cons = [cp.real(cp.trace(H)) == 0]
    Ks = []
    for i in range(n):
        m = total // dims[i]
        K = cp.Variable((m, m), hermitian=True)
        Ks.append(K)
        A = H - _embed(K, i, dims)
        cons += [half - A >> 0, half + A >> 0]
    dual = cp.Problem(cp.Maximize(cp.real(cp.trace(H @ delta))), cons)
    _solve(dual, solver)

    # Certificats
    plan = _repair_plan([x.value for x in X], delta, dims)
    upper = sum(_half_norm1(x) for x in plan)
    W = 0.5 * (H.value + H.value.conj().T)
    lip = 0.0
    for i, K in enumerate(Ks):
        A = W - _embed(K.value, i, dims).value
        lip = max(lip, 2 * np.abs(np.linalg.eigvalsh(0.5 * (A + A.conj().T))).max())
    W = W / max(1.0, lip)
    lower = max(td, float(np.real(np.trace(W @ delta))))
    upper = min(upper, n * td)

    return W1Result(float(lower), float(upper), td, W, plan,
                    (primal.status, dual.status))


__all__ = ["W1Result", "quantum_w1"]


if __name__ == "__main__":
    def pure(v):
        v = np.asarray(v, dtype=complex)
        return np.outer(v, v.conj())

    c, s = 0.5, np.sqrt(3) / 2
    r0 = pure([1, 0, 0, 0])
    for name, v, ref in (("rho_a", [c, 0, s, 0], s),
                         ("rho_b", [c, 0, 0, s], 0.75 + s)):
        res = quantum_w1(pure(v), r0)
        print(name, res.lower, res.upper, res.shares)
        assert abs(res.value - ref) < 1e-5 and res.gap < 1e-5

    # Trois qubits : basculer k qubits doit coûter k
    z = np.eye(8)
    for idx, k in ((4, 1), (6, 2), (7, 3)):
        res = quantum_w1(pure(z[idx]), pure(z[0]), dims=(2, 2, 2))
        print("k =", k, res.value, res.gap)
        assert abs(res.value - k) < 1e-5 and res.gap < 1e-5
    # États mixtes aléatoires : bornes, symétrie, invariance locale
    rng = np.random.default_rng(0)

    def gauss(m):
        return rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))

    def state():
        a = gauss(4)
        r = a @ a.conj().T
        return r / np.trace(r).real

    for _ in range(20):
        r, t = state(), state()
        u = np.kron(np.linalg.qr(gauss(2))[0], np.linalg.qr(gauss(2))[0])
        res = quantum_w1(r, t)
        assert -1e-9 <= res.gap < 1e-5
        assert abs(res.value - quantum_w1(t, r).value) < 1e-5
        rot = quantum_w1(u @ r @ u.conj().T, u @ t @ u.conj().T)
        assert abs(res.value - rot.value) < 1e-5
    assert quantum_w1(r, r).upper < 1e-9
    print("Tous les contrôles passent.")
