
cat > biofield_memory_dynamics.py <<'PY'
from __future__ import annotations

from dataclasses import dataclass
import unittest

import numpy as np

from biofield_coupling_audit import (
    _build_layers,
    _default_coupling_matrix,
    _uncoupled_log_determinant,
)

from biofield_temporal_stability_audit import (
    Evaluation,
    build_topology,
    evaluate_configuration,
)


# ============================================================
# BIOFIELD MODEL — DYNAMIQUE DE MÉMOIRE DES COUPLAGES
# ============================================================
#
# C(t) = C_persistant + C_courant(t) + w M(t)
#
# M(t+1) = (1-gamma) M(t) + gamma C_courant(t)
#
# gamma : vitesse d'intégration de la mémoire.
# w     : contribution de la mémoire à la géométrie.
#
# Couplages synthétiques, volumes adimensionnels.
# Aucune donnée cérébrale n'est utilisée.
# ============================================================


@dataclass(frozen=True)
class MemoryRecord:
    scenario: str
    step: int
    current_scale: float
    memory_norm: float
    evaluation: Evaluation


@dataclass(frozen=True)
class MemoryAudit:
    records: tuple[MemoryRecord, ...]
    gamma: float
    memory_weight: float


# ------------------------------------------------------------
# 1. VALIDATION ET DYNAMIQUE DE MÉMOIRE
# ------------------------------------------------------------

def validate_memory_parameters(
    gamma: float,
    memory_weight: float,
) -> None:

    if not np.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma doit être compris entre 0 et 1.")

    if not np.isfinite(memory_weight) or memory_weight < 0.0:
        raise ValueError("memory_weight doit être positif ou nul.")


def update_memory(
    memory: np.ndarray,
    current_input: np.ndarray,
    gamma: float,
) -> np.ndarray:

    memory = np.asarray(memory, dtype=np.float64)
    current_input = np.asarray(current_input, dtype=np.float64)

    if memory.ndim != 2 or memory.shape[0] != memory.shape[1]:
        raise ValueError("La mémoire doit être une matrice carrée.")

    if memory.shape != current_input.shape:
        raise ValueError("Les matrices de mémoire doivent avoir la même forme.")

    if not np.all(np.isfinite(memory)):
        raise ValueError("La mémoire contient des valeurs non finies.")

    if not np.all(np.isfinite(current_input)):
        raise ValueError("L'entrée contient des valeurs non finies.")

    if not np.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma doit être compris entre 0 et 1.")

    updated = (1.0 - gamma) * memory + gamma * current_input

    return 0.5 * (updated + updated.T)


# ------------------------------------------------------------
# 2. SCÉNARIOS TEMPORELS
# ------------------------------------------------------------

def default_scenarios() -> dict[str, tuple[float, ...]]:
    return {
        "sans_exposition": (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ),
        "exposition_repetee_puis_retrait": (
            1.0, 1.0, 1.0, 1.0, 0.0, 0.0
        ),
        "exposition_breve_puis_retrait": (
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ),
        "exposition_repetee_reactivation": (
            1.0, 1.0, 1.0, 0.0, 0.0, 1.0
        ),
    }


# ------------------------------------------------------------
# 3. SIMULATION D'UNE TRAJECTOIRE
# ------------------------------------------------------------

def simulate_scenario(
    scenario: str,
    current_scales: tuple[float, ...],
    persistent: np.ndarray,
    adaptive: np.ndarray,
    layers,
    uncoupled_logdet: float,
    gamma: float = 0.35,
    memory_weight: float = 0.50,
) -> tuple[MemoryRecord, ...]:

    validate_memory_parameters(gamma, memory_weight)

    if len(current_scales) == 0:
        raise ValueError("Le scénario doit contenir au moins un pas.")

    if not np.all(np.isfinite(current_scales)):
        raise ValueError("Échelles temporelles non finies.")

    if any(scale < 0.0 for scale in current_scales):
        raise ValueError("Les échelles doivent être positives ou nulles.")

    persistent = np.asarray(persistent, dtype=np.float64)
    adaptive = np.asarray(adaptive, dtype=np.float64)

    expected_shape = (len(layers), len(layers))

    if persistent.shape != expected_shape:
        raise ValueError("Dimensions de la matrice persistante incompatibles.")

    if adaptive.shape != expected_shape:
        raise ValueError("Dimensions de la matrice adaptative incompatibles.")

    if not np.all(np.isfinite(persistent)):
        raise ValueError("La matrice persistante contient des valeurs non finies.")

    if not np.all(np.isfinite(adaptive)):
        raise ValueError("La matrice adaptative contient des valeurs non finies.")

    if not np.allclose(persistent, persistent.T):
        raise ValueError("La matrice persistante doit être symétrique.")

    if not np.allclose(adaptive, adaptive.T):
        raise ValueError("La matrice adaptative doit être symétrique.")

    memory = np.zeros_like(adaptive, dtype=np.float64)
    records = []

    for step, scale in enumerate(current_scales):

        current_input = float(scale) * adaptive

        effective_coupling = (
            persistent
            + current_input
            + memory_weight * memory
        )

        evaluation = evaluate_configuration(
            layers,
            effective_coupling,
            1.0,
            uncoupled_logdet,
            orientation="aligned",
        )

        records.append(
            MemoryRecord(
                scenario=scenario,
                step=step,
                current_scale=float(scale),
                memory_norm=float(np.linalg.norm(memory)),
                evaluation=evaluation,
            )
        )

        # La mémoire est mise à jour après l'évaluation
        # de l'état courant. Elle intervient donc au pas suivant.
        memory = update_memory(
            memory,
            current_input,
            gamma,
        )

    return tuple(records)


# ------------------------------------------------------------
# 4. AUDIT COMPLET
# ------------------------------------------------------------

def run_memory_audit(
    gamma: float = 0.35,
    memory_weight: float = 0.50,
) -> MemoryAudit:

    validate_memory_parameters(gamma, memory_weight)

    layers = _build_layers()

    uncoupled_logdet = _uncoupled_log_determinant(layers)

    # Correction : cette fonction ne prend aucun argument.
    persistent = _default_coupling_matrix()

    adaptive = build_topology(
        len(layers),
        "star",
        weight=0.04,
    )

    all_records = []

    for name, scales in default_scenarios().items():

        records = simulate_scenario(
            name,
            scales,
            persistent,
            adaptive,
            layers,
            uncoupled_logdet,
            gamma,
            memory_weight,
        )

        all_records.extend(records)

    return MemoryAudit(
        records=tuple(all_records),
        gamma=gamma,
        memory_weight=memory_weight,
    )


# ------------------------------------------------------------
# 5. COMPARAISON DES HISTOIRES
# ------------------------------------------------------------

def compare_same_present_different_histories(
    audit: MemoryAudit,
) -> dict[str, float | None]:

    final_values = {}

    scenarios = (
        "sans_exposition",
        "exposition_repetee_puis_retrait",
        "exposition_breve_puis_retrait",
    )

    for scenario in scenarios:

        candidates = [
            record
            for record in audit.records
            if record.scenario == scenario
        ]

        if not candidates:
            final_values[scenario] = None
            continue

        last = candidates[-1]

        if last.current_scale != 0.0:
            final_values[scenario] = None
        else:
            final_values[scenario] = last.evaluation.volume_ratio

    return final_values


# ------------------------------------------------------------
# 6. RAPPORT
# ------------------------------------------------------------

def print_memory_report() -> MemoryAudit:

    audit = run_memory_audit()

    print("=" * 76)
    print("BIOFIELD MODEL — AUDIT DE DYNAMIQUE DE MÉMOIRE")
    print("=" * 76)

    print(f"\nParamètre gamma : {audit.gamma:.4f}")
    print(f"Poids mémoire   : {audit.memory_weight:.4f}")

    print("\n1. TRAJECTOIRES TEMPORELLES")

    print(
        f"{'Scénario':<38} {'Pas':<5} "
        f"{'Entrée':<9} {'Norme mémoire':<15} "
        f"{'SPD':<6} {'Ratio volume':<14}"
    )

    for record in audit.records:

        result = record.evaluation

        ratio = (
            f"{result.volume_ratio:.8f}"
            if result.volume_ratio is not None
            else "indisponible"
        )

        print(
            f"{record.scenario:<38} "
            f"{record.step:<5} "
            f"{record.current_scale:<9.2f} "
            f"{record.memory_norm:<15.6e} "
            f"{str(result.positive_definite):<6} "
            f"{ratio:<14}"
        )

    print("\n2. MÊME CONFIGURATION PRÉSENTE, HISTOIRES DIFFÉRENTES")

    comparisons = compare_same_present_different_histories(audit)

    for name, value in comparisons.items():

        display = (
            f"{value:.10f}"
            if value is not None
            else "non comparable"
        )

        print(f"- {name:<38} {display}")

    valid = [
        value
        for value in comparisons.values()
        if value is not None
    ]

    if len(valid) >= 2:
        spread = max(valid) - min(valid)
        print(f"\nÉcart maximal entre histoires : {spread:.10e}")

    print("\n3. PORTÉE ET LIMITES")

    print("- La mémoire est une variable d'état mathématique.")
    print("- Elle dépend des entrées antérieures.")
    print("- Les couplages sont des paramètres synthétiques.")
    print("- Les volumes sont normalisés et adimensionnels.")
    print("- La dynamique ne constitue pas un modèle neuronal validé.")
    print("- Une dépendance à l'histoire ne prouve pas une mémoire cérébrale.")

    print("\nAudit terminé.")

    return audit


# ------------------------------------------------------------
# 7. TESTS UNITAIRES
# ------------------------------------------------------------

class TestMemoryDynamics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.layers = _build_layers()
        cls.logdet = _uncoupled_log_determinant(cls.layers)

        # Correction : aucun argument pour cette fonction.
        cls.persistent = _default_coupling_matrix()

        cls.adaptive = build_topology(
            len(cls.layers),
            "star",
            weight=0.04,
        )

    def test_zero_input_keeps_zero_memory(self):

        memory = np.zeros((3, 3))

        updated = update_memory(
            memory,
            np.zeros((3, 3)),
            0.35,
        )

        self.assertTrue(np.allclose(updated, 0.0))

    def test_memory_update_is_symmetric(self):

        current = np.array([
            [0.0, 0.2],
            [0.2, 0.0],
        ])

        updated = update_memory(
            np.zeros((2, 2)),
            current,
            0.35,
        )

        self.assertTrue(np.allclose(updated, updated.T))

    def test_gamma_zero_freezes_memory(self):

        memory = np.array([
            [0.0, 0.2],
            [0.2, 0.0],
        ])

        updated = update_memory(
            memory,
            np.zeros((2, 2)),
            0.0,
        )

        self.assertTrue(np.allclose(updated, memory))

    def test_gamma_one_replaces_memory(self):

        memory = np.zeros((2, 2))

        current = np.array([
            [0.0, 0.3],
            [0.3, 0.0],
        ])

        updated = update_memory(
            memory,
            current,
            1.0,
        )

        self.assertTrue(np.allclose(updated, current))

    def test_repeated_exposure_accumulates_memory(self):

        records = simulate_scenario(
            "test",
            (1.0, 1.0, 1.0, 1.0),
            self.persistent,
            self.adaptive,
            self.layers,
            self.logdet,
            gamma=0.35,
        )

        norms = [
            record.memory_norm
            for record in records
        ]

        self.assertTrue(
            all(
                norms[i + 1] > norms[i]
                for i in range(len(norms) - 1)
            )
        )

    def test_memory_persists_after_withdrawal(self):

        records = simulate_scenario(
            "test",
            (1.0, 1.0, 0.0, 0.0),
            self.persistent,
            self.adaptive,
            self.layers,
            self.logdet,
        )

        self.assertGreater(records[-1].memory_norm, 0.0)

    def test_same_present_can_depend_on_history(self):

        audit = run_memory_audit()

        values = compare_same_present_different_histories(audit)

        self.assertIsNotNone(values["sans_exposition"])

        self.assertIsNotNone(
            values["exposition_repetee_puis_retrait"]
        )

        self.assertNotAlmostEqual(
            values["sans_exposition"],
            values["exposition_repetee_puis_retrait"],
            places=10,
        )

    def test_all_simulated_metrics_are_positive_definite(self):

        audit = run_memory_audit()

        self.assertTrue(
            all(
                record.evaluation.positive_definite
                for record in audit.records
            )
        )

    def test_invalid_gamma_is_rejected(self):

        with self.assertRaises(ValueError):
            run_memory_audit(gamma=1.5)

    def test_invalid_memory_weight_is_rejected(self):

        with self.assertRaises(ValueError):
            run_memory_audit(memory_weight=-0.1)


if __name__ == "__main__":

    print_memory_report()

    print("\nTESTS UNITAIRES")

    unittest.main(
        argv=["biofield_memory_dynamics"],
        exit=False,
    )
PY
