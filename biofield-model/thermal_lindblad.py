"""
thermal_lindblad.py

Deux qubits, deux bains thermiques locaux indépendants, même température.

Conventions :
    base |00>, |01>, |10>, |11> ; |1> est l'état excité
    émission sigma_- = |0><1|, absorption sigma_+ = |1><0|
    hbar = k_B = 1
    gamma_down = gamma (nbar + 1), gamma_up = gamma nbar,
    nbar = 1 / (exp(beta omega) - 1)

Référentiel tournant : le hamiltonien local, sans interaction, est
retiré. Les distances à rho_inf et sigma(t) n'en dépendent pas.

gamma, omega, beta sont des valeurs illustratives, non mesurées.

Production d'entropie (Spohn, 1978, doi:10.1063/1.523789) :
    sigma(t) = -Tr[L(rho_t) (ln rho_t - ln rho_inf)] >= 0
    +inf : l'état singulier gagne du poids hors de son support
    nan  : valeur propre trop petite pour un logarithme fiable

Dépendances : numpy, scipy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

I2 = np.eye(2)
SM = np.array([[0, 1], [0, 0]], dtype=complex)
SP = SM.conj().T


@dataclass(frozen=True)
class ThermalModel:
    gamma: tuple = (1.0, 1.0)
    omega: tuple = (1.0, 1.0)
    beta: float = 1.0

    def __post_init__(self):
        values = (*self.gamma, *self.omega, self.beta)
        if len(self.gamma) != 2 or len(self.omega) != 2 \
                or not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError("gamma, omega, beta : finis et strictement positifs.")

    def rates(self, j: int) -> tuple:
        """(gamma_down, gamma_up) du qubit j (0 ou 1)."""
        nbar = 1.0 / np.expm1(self.beta * self.omega[j])
        return self.gamma[j] * (nbar + 1), self.gamma[j] * nbar

    def jumps(self):
        for j in range(2):
            for rate, op in zip(self.rates(j), (SM, SP)):
                full = np.kron(op, I2) if j == 0 else np.kron(I2, op)
                yield np.sqrt(rate) * full

    def apply(self, rho):
        """L(rho)."""
        out = np.zeros((4, 4), dtype=complex)
        for L in self.jumps():
            LdL = L.conj().T @ L
            out += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
        return out

    def matrix(self):
        """Matrice génératrice 16 x 16 (vectorisation par lignes)."""
        basis = np.eye(16).reshape(16, 4, 4)
        return np.column_stack([self.apply(E).ravel() for E in basis])

    def stationary(self):
        """rho_inf = omega_1 (x) omega_2."""
        local = []
        for j in range(2):
            down, up = self.rates(j)
            local.append(np.diag([down, up]) / (down + up))
        return np.kron(*local).astype(complex)


def initial_state(name: str, theta: float = np.pi / 3):
    """'a' : cos|00> + sin|10> ; 'b' : cos|00> + sin|11>."""
    index = {"a": 2, "b": 3}[name]
    v = np.zeros(4, dtype=complex)
    v[0], v[index] = np.cos(theta), np.sin(theta)
    return np.outer(v, v.conj())


def check_state(rho, atol: float = 1e-10) -> dict:
    """Contrôle trace, hermiticité, positivité ; lève une erreur sinon."""
    report = {
        "trace_error": float(abs(np.trace(rho) - 1)),
        "hermiticity_error": float(np.abs(rho - rho.conj().T).max()),
        "min_eigenvalue": float(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))[0]),
    }
    if not np.all(np.isfinite(rho)) or report["trace_error"] > atol \
            or report["hermiticity_error"] > atol \
            or report["min_eigenvalue"] < -atol:
        raise ArithmeticError(f"État invalide : {report}")
    return report


def evolve(model: ThermalModel, rho0, times):
    """Retourne les états rho_t = exp(t L) rho0, forme (len(times), 4, 4)."""
    rho0 = np.asarray(rho0, dtype=complex)
    check_state(rho0)
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("Les temps doivent être finis et positifs ou nuls.")
    G = model.matrix()
    states = []
    for t in times:
        rho = (expm(t * G) @ rho0.ravel()).reshape(4, 4)
        check_state(rho)
        states.append(0.5 * (rho + rho.conj().T))
    return np.array(states)


def entropy_production(model: ThermalModel, rho, floor: float = 1e-13) -> float:
    """sigma de Spohn ; aucune régularisation n'est ajoutée."""
    check_state(rho)
    w, V = np.linalg.eigh(rho)
    drho = model.apply(rho)
    rate = np.real(np.diag(V.conj().T @ drho @ V))
    small = w < floor
    if np.any(small):
        null = np.abs(w) < 1e-15
        if np.any(rate[null] > 1e-12):
            return float("inf")
        return float("nan")
    ln_inf = np.diag(np.log(np.real(np.diag(model.stationary()))))
    ln_rho = (V * np.log(w)) @ V.conj().T
    return float(-np.real(np.trace(drho @ (ln_rho - ln_inf))))


def relative_entropy(rho, sigma) -> float:
    """D(rho || sigma), sigma de rang plein."""
    w = np.linalg.eigvalsh(rho)
    ws, Vs = np.linalg.eigh(sigma)
    ln_s = (Vs * np.log(ws)) @ Vs.conj().T
    w = w[w > 0]
    return float(np.sum(w * np.log(w)) - np.real(np.trace(rho @ ln_s)))


if __name__ == "__main__":
    model = ThermalModel()
    rinf = model.stationary()
    assert np.abs(model.apply(rinf)).max() < 1e-12
    assert np.sum(np.abs(np.linalg.eigvals(model.matrix())) < 1e-10) == 1

    for name in "ab":
        r0 = initial_state(name)
        print(name, "sigma(0) =", entropy_production(model, r0))
        for t in (0.05, 0.3, 1.0, 3.0):
            h = 1e-5
            lo, mid, hi = evolve(model, r0, [t - h, t, t + h])
            s = entropy_production(model, mid)
            fd = -(relative_entropy(hi, rinf) - relative_entropy(lo, rinf)) / (2 * h)
            assert s >= -1e-10 and abs(s - fd) < 1e-5
            print(f"  t={t}: sigma={s:.6f}")

            # Solution analytique : population excitée du qubit 1
            down, up = model.rates(0)
            peq = up / (down + up)
            p0 = np.real(r0[2, 2] + r0[3, 3])
            exact = peq + (p0 - peq) * np.exp(-(down + up) * t)
            assert abs(np.real(mid[2, 2] + mid[3, 3]) - exact) < 1e-10

        assert np.abs(evolve(model, r0, [40])[0] - rinf).max() < 1e-8
    print("Tous les contrôles passent.")
