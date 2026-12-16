"""
channel_interface.py

Audit de l'interface quantique C² -> C³.

Articule :
    - canal CPTP de fuite d'amplitude ;
    - mesures de cohérence ;
    - fidélité d'Uhlmann ;
    - distance de Bures ;
    - audit de covariance DIO.

La comparaison géométrique est effectuée dans C³ :
l'état initial est plongé isométriquement dans C³
avant d'être comparé à l'état transformé.

Les différences calculées sont des observables numériques.
Elles ne constituent pas une mesure de conscience.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quantum_channels import (
    amplitude_leakage_kraus,
    trace_preservation_residual,
    apply_amplitude_leakage,
    dio_covariance_residual,
)

from coherence_measures import (
    coherence_profile,
)

from bures_geometry import (
    uhlmann_fidelity,
    bures_distance,
)


@dataclass(frozen=True)
class ChannelInterfaceAudit:
    """Résultats d'un audit d'interface quantique."""

    leakage_probability: float

    input_entropy: float
    output_entropy: float

    input_relative_coherence: float
    output_relative_coherence: float
    relative_coherence_loss: float

    input_l1_coherence: float
    output_l1_coherence: float
    l1_coherence_loss: float

    embedded_state_fidelity: float
    embedded_state_bures_distance: float

    trace_preservation_residual: float
    dio_covariance_residual: float

    def as_dict(self) -> dict[str, float]:
        """Retourne les résultats sous forme de dictionnaire."""
        return {
            "leakage_probability": self.leakage_probability,
            "input_entropy": self.input_entropy,
            "output_entropy": self.output_entropy,
            "input_relative_coherence": self.input_relative_coherence,
            "output_relative_coherence": self.output_relative_coherence,
            "relative_coherence_loss": self.relative_coherence_loss,
            "input_l1_coherence": self.input_l1_coherence,
            "output_l1_coherence": self.output_l1_coherence,
            "l1_coherence_loss": self.l1_coherence_loss,
            "embedded_state_fidelity": self.embedded_state_fidelity,
            "embedded_state_bures_distance": (
                self.embedded_state_bures_distance
            ),
            "trace_preservation_residual": (
                self.trace_preservation_residual
            ),
            "dio_covariance_residual": self.dio_covariance_residual,
        }


def isometric_embedding_c2_to_c3(
    rho: np.ndarray,
) -> np.ndarray:
    """
    Plonge un état de C² dans C³ sans le modifier.

    E(rho) = V rho V†

    avec :
        V = [[1, 0],
             [0, 1],
             [0, 0]]

    La troisième composante reste vide.
    """
    matrix = np.asarray(rho, dtype=np.complex128)

    if matrix.shape != (2, 2):
        raise ValueError("rho doit être une matrice 2x2.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("rho contient des valeurs non finies.")

    embedding = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    return embedding @ matrix @ embedding.conj().T


def audit_amplitude_leakage(
    rho: np.ndarray,
    p: float,
) -> ChannelInterfaceAudit:
    """
    Réalise un audit complet de l'interface C² -> C³.

    Paramètres :
        rho : état quantique initial 2x2.
        p   : probabilité de fuite, comprise entre 0 et 1.

    La géométrie compare :
        - l'état initial plongé dans C³ ;
        - l'état après application du canal.

    La cohérence est évaluée dans les bases de calcul
    correspondantes.
    """
    # Validation des paramètres et des opérateurs.
    amplitude_leakage_kraus(p)

    # État transformé.
    output = apply_amplitude_leakage(rho, p)

    # Référence dans le même espace de sortie.
    reference = isometric_embedding_c2_to_c3(rho)

    # Profils informationnels.
    input_profile = coherence_profile(rho)
    output_profile = coherence_profile(output)

    input_cr = input_profile["relative_entropy_coherence"]
    output_cr = output_profile["relative_entropy_coherence"]

    input_l1 = input_profile["l1_coherence"]
    output_l1 = output_profile["l1_coherence"]

    # Comparaison géométrique dans C³.
    fidelity = uhlmann_fidelity(reference, output)
    distance = bures_distance(reference, output)

    return ChannelInterfaceAudit(
        leakage_probability=float(p),

        input_entropy=input_profile["von_neumann_entropy"],
        output_entropy=output_profile["von_neumann_entropy"],

        input_relative_coherence=input_cr,
        output_relative_coherence=output_cr,
        relative_coherence_loss=input_cr - output_cr,

        input_l1_coherence=input_l1,
        output_l1_coherence=output_l1,
        l1_coherence_loss=input_l1 - output_l1,

        embedded_state_fidelity=fidelity,
        embedded_state_bures_distance=distance,

        trace_preservation_residual=(
            trace_preservation_residual(p)
        ),

        dio_covariance_residual=(
            dio_covariance_residual(rho, p)
        ),
    )


__all__ = [
    "ChannelInterfaceAudit",
    "isometric_embedding_c2_to_c3",
    "audit_amplitude_leakage",
]
