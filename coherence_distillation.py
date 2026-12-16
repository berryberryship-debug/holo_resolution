"""
coherence_distillation.py

Ressource théorique de distillation de cohérence.

Résultat de référence :
    Winter & Yang (2016), Operational Resource Theory
    of Coherence, Physical Review Letters 116, 120404.

Sous opérations incohérentes (IO) :
    C_D^IO(rho) = C_r(rho)

Le module fournit :
    - le taux asymptotique de cohérence distillable ;
    - le rendement asymptotique de référence ;
    - un audit avant/après un canal CPTP.

IMPORTANT :
    Ce module ne simule pas encore un protocole IO
    explicite à nombre fini de copies.

    Il calcule les taux asymptotiques théoriques.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coherence_measures import (
    validate_density_matrix,
    relative_entropy_coherence,
)

from quantum_channels import (
    amplitude_leakage_kraus,
    apply_amplitude_leakage,
    trace_preservation_residual,
)


@dataclass(frozen=True)
class DistillationRateAudit:
    """Comparaison des taux asymptotiques avant et après canal."""

    copies: int
    leakage_probability: float

    input_rate_bits_per_copy: float
    output_rate_bits_per_copy: float

    input_asymptotic_yield: float
    output_asymptotic_yield: float

    rate_difference: float
    yield_difference: float

    trace_preservation_residual: float

    def as_dict(self) -> dict[str, float | int]:
        """Retourne les résultats sous forme de dictionnaire."""
        return {
            "copies": self.copies,
            "leakage_probability": self.leakage_probability,
            "input_rate_bits_per_copy": self.input_rate_bits_per_copy,
            "output_rate_bits_per_copy": self.output_rate_bits_per_copy,
            "input_asymptotic_yield": self.input_asymptotic_yield,
            "output_asymptotic_yield": self.output_asymptotic_yield,
            "rate_difference": self.rate_difference,
            "yield_difference": self.yield_difference,
            "trace_preservation_residual": (
                self.trace_preservation_residual
            ),
        }


def _validate_copy_number(copies: int) -> int:
    """Vérifie que le nombre de copies est un entier positif."""
    if isinstance(copies, (bool, np.bool_)):
        raise TypeError("copies doit être un entier positif.")

    if not isinstance(copies, (int, np.integer)):
        raise TypeError("copies doit être un entier positif.")

    copies = int(copies)

    if copies < 1:
        raise ValueError("copies doit être supérieur ou égal à 1.")

    return copies


def asymptotic_distillable_coherence_io(
    rho: np.ndarray,
) -> float:
    """
    Taux asymptotique de cohérence distillable sous IO.

        C_D^IO(rho) = C_r(rho)

    L'unité est le bit de cohérence par copie.
    """
    matrix = validate_density_matrix(rho)

    return relative_entropy_coherence(matrix)


def asymptotic_yield_io(
    rho: np.ndarray,
    copies: int,
) -> float:
    """
    Rendement asymptotique de référence :

        Y_asymptotique = n * C_D^IO(rho)

    Ce résultat est un taux asymptotique multiplié
    par le nombre de copies.

    Il ne constitue pas une garantie de rendement
    pour un protocole fini.
    """
    copies = _validate_copy_number(copies)

    rate = asymptotic_distillable_coherence_io(rho)

    return float(copies * rate)


def audit_asymptotic_channel_yield(
    rho: np.ndarray,
    leakage_probability: float,
    copies: int,
) -> DistillationRateAudit:
    """
    Compare la ressource asymptotiquement distillable
    avant et après le canal de fuite d'amplitude.

    Les deux taux sont calculés dans la base de référence
    correspondante.

    La comparaison porte sur :
        - le taux par copie ;
        - le rendement asymptotique de référence ;
        - la différence de ressource ;
        - la conservation de la trace du canal.
    """
    copies = _validate_copy_number(copies)

    matrix = validate_density_matrix(rho)

    # Valide la probabilité et les opérateurs du canal.
    amplitude_leakage_kraus(leakage_probability)

    # État après transformation.
    output = apply_amplitude_leakage(
        matrix,
        leakage_probability,
    )

    # Taux asymptotiques avant et après transformation.
    input_rate = asymptotic_distillable_coherence_io(matrix)
    output_rate = asymptotic_distillable_coherence_io(output)

    # Rendements asymptotiques de référence.
    input_yield = copies * input_rate
    output_yield = copies * output_rate

    return DistillationRateAudit(
        copies=copies,
        leakage_probability=float(leakage_probability),

        input_rate_bits_per_copy=input_rate,
        output_rate_bits_per_copy=output_rate,

        input_asymptotic_yield=float(input_yield),
        output_asymptotic_yield=float(output_yield),

        rate_difference=float(input_rate - output_rate),
        yield_difference=float(input_yield - output_yield),

        trace_preservation_residual=(
            trace_preservation_residual(leakage_probability)
        ),
    )


__all__ = [
    "DistillationRateAudit",
    "asymptotic_distillable_coherence_io",
    "asymptotic_yield_io",
    "audit_asymptotic_channel_yield",
]
