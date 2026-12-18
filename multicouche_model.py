"""
BIOFIELD MULTILAYER
====================

Architecture computationnelle multicouche autonome.

Auteur : Xioranne Lessard
Statut : prototype mathématique exploratoire

Le module implémente :

1. Une géométrie discrète riemannienne locale ;
2. Des distributions de probabilité normalisées ;
3. Le volume effectif individuel ;
4. Des noyaux de transport stochastiques ;
5. Le volume effectif conjoint ;
6. La fidélité de Bhattacharyya ;
7. Une divergence KL régularisée ;
8. L'information mutuelle ;
9. Une redondance normalisée ;
10. Un indice global adimensionnel Phi ;
11. Une démonstration synthétique complète sur cinq strates ;
12. Une suite unittest indépendante.

Aucune valeur de la démonstration ne représente une mesure physiologique.
Les nombres utilisés sont synthétiques et servent uniquement à vérifier
les propriétés mathématiques du modèle.
"""

from __future__ import annotations

from dataclasses import dataclass
import unittest
from typing import Optional, Sequence

import numpy as np


# ============================================================
# CONSTANTES NUMÉRIQUES
# ============================================================

PROBABILITY_ATOL = 1.0e-12
PROBABILITY_RTOL = 1.0e-12
METRIC_ATOL = 1.0e-12
METRIC_RTOL = 1.0e-12
LOG_EPSILON = 1.0e-15


# ============================================================
# OUTILS DE VALIDATION
# ============================================================

def _validate_probability_vector(
    probabilities: np.ndarray,
    expected_size: Optional[int] = None,
    name: str = "probabilities",
) -> np.ndarray:
    """
    Valide et copie un vecteur de probabilités.

    Conditions :
        - dimension 1 ;
        - valeurs finies ;
        - valeurs non négatives ;
        - somme égale à 1 dans les tolérances déclarées.
    """
    values = np.asarray(probabilities, dtype=np.float64)

    if values.ndim != 1:
        raise ValueError(f"{name} doit être un tableau unidimensionnel.")

    if expected_size is not None and values.size != expected_size:
        raise ValueError(
            f"{name} contient {values.size} valeurs ; "
            f"{expected_size} étaient attendues."
        )

    if values.size == 0:
        raise ValueError(f"{name} ne peut pas être vide.")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contient une valeur non finie.")

    if np.any(values < 0.0):
        raise ValueError(f"{name} contient une valeur négative.")

    total = float(np.sum(values))

    if not np.isfinite(total):
        raise ValueError(f"La somme de {name} n'est pas finie.")

    if not np.isclose(
        total,
        1.0,
        atol=PROBABILITY_ATOL,
        rtol=PROBABILITY_RTOL,
    ):
        raise ValueError(
            f"{name} n'est pas normalisé : somme obtenue = {total:.17g}."
        )

    # La renormalisation corrige uniquement l'erreur numérique résiduelle
    # admise par la tolérance précédente.
    result = values / total
    result.flags.writeable = False
    return result


def _validate_joint_distribution(
    joint_probability: np.ndarray,
    expected_shape: tuple[int, int],
    name: str = "joint_probability",
) -> np.ndarray:
    """
    Valide une loi conjointe discrète de forme (N_source, N_target).
    """
    values = np.asarray(joint_probability, dtype=np.float64)

    if values.ndim != 2:
        raise ValueError(f"{name} doit être un tableau bidimensionnel.")

    if values.shape != expected_shape:
        raise ValueError(
            f"{name} a la forme {values.shape}; "
            f"la forme attendue est {expected_shape}."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contient une valeur non finie.")

    if np.any(values < 0.0):
        raise ValueError(f"{name} contient une valeur négative.")

    total = float(np.sum(values))

    if not np.isfinite(total):
        raise ValueError(f"La somme de {name} n'est pas finie.")

    if not np.isclose(
        total,
        1.0,
        atol=PROBABILITY_ATOL,
        rtol=PROBABILITY_RTOL,
    ):
        raise ValueError(
            f"{name} n'est pas normalisée : somme obtenue = {total:.17g}."
        )

    return values / total


# ============================================================
# 1. GÉOMÉTRIE DISCRÈTE RIEMANNIENNE
# ============================================================

class DiscreteManifold:
    """
    Géométrie riemannienne discrète composée de cellules.

    Pour la cellule j :

        Delta V_j
        =        sqrt(det(g_j))
        prod_a Delta x_j^a

    La métrique locale doit être :

        g_j = g_j^T
        g_j > 0

    La positivité définie est testée par décomposition de Cholesky.
    """

    def __init__(
        self,
        manifold_id: str,
        unit: str,
        coordinates: np.ndarray,
        cell_spacings: np.ndarray,
        metrics: np.ndarray,
    ) -> None:
        self.manifold_id = str(manifold_id)
        self.unit = str(unit)

        if not self.manifold_id:
            raise ValueError("manifold_id ne peut pas être vide.")

        if not self.unit:
            raise ValueError("unit ne peut pas être vide.")

        self.coordinates = np.asarray(coordinates, dtype=np.float64)
        self.cell_spacings = np.asarray(
            cell_spacings,
            dtype=np.float64,
        )
        self.metrics = np.asarray(metrics, dtype=np.float64)

        self._validate_and_compute_volumes()

    def _validate_and_compute_volumes(self) -> None:
        if self.coordinates.ndim != 2:
            raise ValueError(
                "coordinates doit avoir la forme (N, d)."
            )

        number_of_cells, dimension = self.coordinates.shape

        if number_of_cells == 0:
            raise ValueError(
                "La variété doit contenir au moins une cellule."
            )

        if not np.all(np.isfinite(self.coordinates)):
            raise ValueError(
                "Les coordonnées doivent être finies."
            )

        expected_spacing_shape = (number_of_cells, dimension)

        if self.cell_spacings.shape != expected_spacing_shape:
            raise ValueError(
                "cell_spacings doit avoir la forme "
                f"{expected_spacing_shape}."
            )

        if not np.all(np.isfinite(self.cell_spacings)):
            raise ValueError(
                "Les pavages cell_spacings doivent être finis."
            )

        if np.any(self.cell_spacings <= 0.0):
            raise ValueError(
                "Tous les pavages doivent être strictement positifs."
            )

        expected_metric_shape = (
            number_of_cells,
            dimension,
            dimension,
        )

        if self.metrics.shape != expected_metric_shape:
            raise ValueError(
                "metrics doit avoir la forme "
                f"{expected_metric_shape}."
            )

        if not np.all(np.isfinite(self.metrics)):
            raise ValueError(
                "Les métriques doivent contenir uniquement des valeurs finies."
            )

        delta_v = np.empty(number_of_cells, dtype=np.float64)

        for cell_index in range(number_of_cells):
            metric = self.metrics[cell_index]

            if not np.allclose(
                metric,
                metric.T,
                atol=METRIC_ATOL,
                rtol=METRIC_RTOL,
            ):
                raise ValueError(
                    f"La métrique de la cellule {cell_index} "
                    "n'est pas symétrique."
                )

            try:
                cholesky_factor = np.linalg.cholesky(metric)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"La métrique de la cellule {cell_index} "
                    "n'est pas définie positive."
                ) from error

            # Si g = L L^T, alors sqrt(det(g)) = prod_a L_aa.
            diagonal = np.diag(cholesky_factor)

            if not np.all(np.isfinite(diagonal)):
                raise ValueError(
                    f"La décomposition de Cholesky de la cellule "
                    f"{cell_index} contient une valeur non finie."
                )

            sqrt_determinant = float(np.prod(diagonal))
            coordinate_volume = float(
                np.prod(self.cell_spacings[cell_index])
            )

            if not np.isfinite(sqrt_determinant):
                raise ValueError(
                    f"sqrt(det(g)) n'est pas fini pour la cellule "
                    f"{cell_index}."
                )

            if not np.isfinite(coordinate_volume):
                raise ValueError(
                    f"Le volume coordonné déborde pour la cellule "
                    f"{cell_index}."
                )

            cell_volume = sqrt_determinant * coordinate_volume

            if not np.isfinite(cell_volume):
                raise ValueError(
                    f"Le volume géométrique déborde pour la cellule "
                    f"{cell_index}."
                )

            if cell_volume <= 0.0:
                raise ValueError(
                    f"Le volume de la cellule {cell_index} "
                    "doit être strictement positif."
                )

            delta_v[cell_index] = cell_volume

        total_volume = float(np.sum(delta_v))

        if not np.isfinite(total_volume):
            raise ValueError(
                "Le volume total de la variété n'est pas fini."
            )

        if total_volume <= 0.0:
            raise ValueError(
                "Le volume total doit être strictement positif."
            )

        self.delta_v = delta_v
        self.delta_v.flags.writeable = False
        self.total_volume = total_volume

    @property
    def num_cells(self) -> int:
        return int(self.delta_v.size)


# ============================================================
# 2. DISTRIBUTION D'ÉTAT
# ============================================================

class StateDistribution:
    """
    Distribution normalisée sur une variété discrète.
    """

    def __init__(
        self,
        manifold: DiscreteManifold,
        probabilities: np.ndarray,
    ) -> None:
        self.manifold = manifold
        self.p = _validate_probability_vector(
            probabilities,
            expected_size=manifold.num_cells,
            name="probabilities",
        )

    def effective_volume(self) -> float:
        """
        Calcule :

            V_eff =
            [ sum_j p_j^2 / Delta V_j ]^(-1)
        """
        denominator = float(
            np.sum((self.p ** 2) / self.manifold.delta_v)
        )

        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError(
                "Le dénominateur du volume effectif est invalide."
            )

        result = 1.0 / denominator

        if not np.isfinite(result) or result <= 0.0:
            raise ValueError(
                "Le volume effectif obtenu est invalide."
            )

        return float(result)

    def effective_fraction(self) -> float:
        """
        Calcule :

            eta = V_eff / V_total.
        """
        fraction = self.effective_volume() / self.manifold.total_volume

        if not np.isfinite(fraction):
            raise ValueError(
                "La fraction effective n'est pas finie."
            )

        if fraction <= 0.0 or fraction > 1.0 + 1.0e-10:
            raise ValueError(
                f"Fraction effective hors domaine attendu : {fraction}."
            )

        return float(np.clip(fraction, 0.0, 1.0))

    def renyi_entropy(
        self,
        reference_volume: Optional[float] = None,
    ) -> float:
        """
        Entropie de Rényi rendue adimensionnelle :

            S_2^* = ln(V_eff / V_0).

        Par défaut, V_0 = V_total.
        """
        v_zero = (
            self.manifold.total_volume
            if reference_volume is None
            else float(reference_volume)
        )

        if not np.isfinite(v_zero) or v_zero <= 0.0:
            raise ValueError(
                "Le volume de référence doit être fini et strictement positif."
            )

        return float(np.log(self.effective_volume() / v_zero))


# ============================================================
# 3. TRANSITION STOCHASTIQUE
# ============================================================

class StochasticTransition:
    """
    Noyau stochastique colonne-normalisé.

    K[m, j]
    =    P(cellule cible m | cellule source j).

    Donc :

        sum_m K[m, j] = 1
    """

    def __init__(
        self,
        source_manifold: DiscreteManifold,
        target_manifold: DiscreteManifold,
        kernel: np.ndarray,
        description: str = "",
    ) -> None:
        self.source_manifold = source_manifold
        self.target_manifold = target_manifold
        self.description = str(description)

        matrix = np.asarray(kernel, dtype=np.float64)
        expected_shape = (
            target_manifold.num_cells,
            source_manifold.num_cells,
        )

        if matrix.shape != expected_shape:
            raise ValueError(
                f"Le noyau a la forme {matrix.shape}; "
                f"la forme attendue est {expected_shape}."
            )

        if not np.all(np.isfinite(matrix)):
            raise ValueError(
                "Le noyau contient une valeur non finie."
            )

        if np.any(matrix < 0.0):
            raise ValueError(
                "Le noyau contient une valeur négative."
            )

        column_sums = np.sum(matrix, axis=0)

        if not np.allclose(
            column_sums,
            1.0,
            atol=PROBABILITY_ATOL,
            rtol=PROBABILITY_RTOL,
        ):
            raise ValueError(
                "Les colonnes du noyau doivent être normalisées à 1."
            )

        self.K = matrix
        self.K.flags.writeable = False

    def pushforward(
        self,
        source_state: StateDistribution,
    ) -> np.ndarray:
        """
        Calcule :

            p_target_transferred = K p_source.
        """
        if source_state.manifold is not self.source_manifold:
            raise ValueError(
                "La distribution n'appartient pas à la variété source."
            )

        transferred = self.K @ source_state.p

        return _validate_probability_vector(
            transferred,
            expected_size=self.target_manifold.num_cells,
            name="p_target_transferred",
        )

    def joint_distribution(
        self,
        source_state: StateDistribution,
    ) -> np.ndarray:
        """
        Calcule :

            p_{jm} = p_j K_{mj}.

        La forme retournée est (N_source, N_target).
        """
        if source_state.manifold is not self.source_manifold:
            raise ValueError(
                "La distribution n'appartient pas à la variété source."
            )

        joint = source_state.p[:, None] * self.K.T

        return _validate_joint_distribution(
            joint,
            expected_shape=(
                self.source_manifold.num_cells,
                self.target_manifold.num_cells,
            ),
            name="joint_distribution",
        )

    @staticmethod
    def bhattacharyya_fidelity(
        p_true: np.ndarray,
        p_predicted: np.ndarray,
    ) -> float:
        """
        Calcule :

            F_B(p, q) = sum_i sqrt(p_i q_i).
        """
        p = _validate_probability_vector(
            p_true,
            name="p_true",
        )
        q = _validate_probability_vector(
            p_predicted,
            expected_size=p.size,
            name="p_predicted",
        )

        fidelity = float(np.sum(np.sqrt(p * q)))

        if not np.isfinite(fidelity):
            raise ValueError(
                "La fidélité de Bhattacharyya n'est pas finie."
            )

        return float(np.clip(fidelity, 0.0, 1.0))

    @staticmethod
    def kullback_leibler(
        p_true: np.ndarray,
        p_predicted: np.ndarray,
        epsilon: float = LOG_EPSILON,
    ) -> float:
        """
        Divergence KL régularisée :

            D_KL(p || q)
            =            sum_i p_i ln((p_i + eps)/(q_i + eps)).

        La régularisation évite une divergence numérique lorsque q_i = 0.
        """
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError(
                "epsilon doit être fini et strictement positif."
            )

        p = _validate_probability_vector(
            p_true,
            name="p_true",
        )
        q = _validate_probability_vector(
            p_predicted,
            expected_size=p.size,
            name="p_predicted",
        )

        mask = p > 0.0

        terms = p[mask] * np.log(
            (p[mask] + epsilon) / (q[mask] + epsilon)
        )

        divergence = float(np.sum(terms))

        if not np.isfinite(divergence):
            raise ValueError(
                "La divergence KL n'est pas finie."
            )

        return divergence


# ============================================================
# 4. MESURES CONJOINTES
# ============================================================

class JointManifoldMeasure:
    """
    Calculs concernant une loi conjointe sur deux strates.
    """

    @staticmethod
    def effective_volume(
        source_manifold: DiscreteManifold,
        target_manifold: DiscreteManifold,
        joint_probability: np.ndarray,
    ) -> float:
        """
        Calcule :

            V_eff(k x l)
            =            [
                sum_{j,m}
                p_{jm}^2
                /
                (Delta V_kj Delta V_lm)
            ]^(-1).
        """
        joint = _validate_joint_distribution(
            joint_probability,
            expected_shape=(
                source_manifold.num_cells,
                target_manifold.num_cells,
            ),
        )

        volume_products = np.outer(
            source_manifold.delta_v,
            target_manifold.delta_v,
        )

        denominator = float(
            np.sum((joint ** 2) / volume_products)
        )

        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError(
                "Le dénominateur du volume conjoint est invalide."
            )

        result = 1.0 / denominator

        if not np.isfinite(result) or result <= 0.0:
            raise ValueError(
                "Le volume effectif conjoint est invalide."
            )

        return float(result)

    @staticmethod
    def mutual_information(
        joint_probability: np.ndarray,
    ) -> tuple[float, float, float]:
        """
        Calcule I(X;Y), H(X) et H(Y), en nats.

        Les logarithmes ne sont évalués que sur les probabilités
        strictement positives.
        """
        joint = _validate_joint_distribution(
            joint_probability,
            expected_shape=tuple(
                np.asarray(joint_probability).shape
            ),
        )

        marginal_x = np.sum(joint, axis=1)
        marginal_y = np.sum(joint, axis=0)

        mask_x = marginal_x > 0.0
        mask_y = marginal_y > 0.0
        mask_joint = joint > 0.0

        entropy_x = float(
            -np.sum(
                marginal_x[mask_x]
                * np.log(marginal_x[mask_x])
            )
        )

        entropy_y = float(
            -np.sum(
                marginal_y[mask_y]
                * np.log(marginal_y[mask_y])
            )
        )

        product_marginals = np.outer(
            marginal_x,
            marginal_y,
        )

        valid = mask_joint & (product_marginals > 0.0)

        mutual_information_value = float(
            np.sum(
                joint[valid]
                * np.log(
                    joint[valid]
                    / product_marginals[valid]
                )
            )
        )

        if mutual_information_value < 0.0:
            if np.isclose(
                mutual_information_value,
                0.0,
                atol=1.0e-12,
                rtol=0.0,
            ):
                mutual_information_value = 0.0
            else:
                raise ValueError(
                    "L'information mutuelle calculée est négative."
                )

        return (
            mutual_information_value,
            entropy_x,
            entropy_y,
        )

    @staticmethod
    def normalized_redundancy(
        mutual_information_value: float,
        target_entropy: float,
    ) -> float:
        """
        Calcule :

            R = I(X;Y) / H(Y).

        Convention :
        si H(Y) = 0, R = 0.

        Cette convention traite séparément les variables cibles
        dégénérées.
        """
        if not np.isfinite(mutual_information_value):
            raise ValueError(
                "L'information mutuelle doit être finie."
            )

        if not np.isfinite(target_entropy):
            raise ValueError(
                "L'entropie cible doit être finie."
            )

        if mutual_information_value < -1.0e-12:
            raise ValueError(
                "L'information mutuelle ne peut pas être négative."
            )

        if target_entropy <= 1.0e-15:
            return 0.0

        redundancy = mutual_information_value / target_entropy

        if redundancy < -1.0e-12 or redundancy > 1.0 + 1.0e-12:
            raise ValueError(
                f"Redondance hors domaine : {redundancy}."
            )

        return float(np.clip(redundancy, 0.0, 1.0))

    @staticmethod
    def composite_index(
        effective_fractions: Sequence[float],
        redundancies: Sequence[float],
    ) -> float:
        """
        Calcule :

            Phi = prod_k eta_k^(1 - R_k).

        Les eta_k sont adimensionnelles et vérifient
        0 < eta_k <= 1.
        """
        if len(effective_fractions) != len(redundancies):
            raise ValueError(
                "Les fractions et les redondances "
                "doivent avoir la même longueur."
            )

        logarithm = 0.0

        for eta, redundancy in zip(
            effective_fractions,
            redundancies,
        ):
            eta = float(eta)
            redundancy = float(redundancy)

            if not np.isfinite(eta) or not (0.0 < eta <= 1.0):
                raise ValueError(
                    f"Fraction effective invalide : {eta}."
                )

            if not np.isfinite(redundancy):
                raise ValueError(
                    "Une redondance n'est pas finie."
                )

            if not (0.0 <= redundancy <= 1.0):
                raise ValueError(
                    f"Redondance invalide : {redundancy}."
                )

            logarithm += (1.0 - redundancy) * np.log(eta)

        result = float(np.exp(logarithm))

        if not np.isfinite(result):
            raise ValueError(
                "L'indice composite n'est pas fini."
            )

        return result


# ============================================================
# 5. CONSTRUCTION SYNTHÉTIQUE DES CINQ STRATES
# ============================================================

@dataclass
class FiveLayerDemo:
    manifolds: list[DiscreteManifold]
    states: list[StateDistribution]
    transitions: list[StochasticTransition]


def build_five_layer_demo() -> FiveLayerDemo:
    """
    Construit réellement les cinq strates :

        1 -> 2 -> 3 -> 4 -> 5

    Les données sont synthétiques.
    Elles ne constituent pas des mesures physiologiques.
    """

    # --------------------------------------------------------
    # Strate 1 : physiologique
    # --------------------------------------------------------

    coordinates_1 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    spacings_1 = np.ones((4, 3))
    metrics_1 = np.array([np.eye(3) for _ in range(4)])

    manifold_1 = DiscreteManifold(
        "physiological",
        "mm3",
        coordinates_1,
        spacings_1,
        metrics_1,
    )

    state_1 = StateDistribution(
        manifold_1,
        np.array([0.40, 0.30, 0.20, 0.10]),
    )

    # --------------------------------------------------------
    # Strate 2 : magnétique
    # --------------------------------------------------------

    coordinates_2 = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 0.0],
        ]
    )

    spacings_2 = np.array(
        [
            [0.5, 0.5, 1.0],
            [0.5, 0.5, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )

    metrics_2 = np.array(
        [
            np.diag([2.0, 2.0, 1.0])
            for _ in range(3)
        ]
    )

    manifold_2 = DiscreteManifold(
        "magnetic",
        "T3_mm3",
        coordinates_2,
        spacings_2,
        metrics_2,
    )

    # --------------------------------------------------------
    # Strate 3 : configurationnelle
    # --------------------------------------------------------

    coordinates_3 = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )

    spacings_3 = np.ones((4, 2))
    metrics_3 = np.array(
        [
            np.eye(2)
            for _ in range(4)
        ]
    )

    manifold_3 = DiscreteManifold(
        "configurational",
        "configuration_unit",
        coordinates_3,
        spacings_3,
        metrics_3,
    )

    # --------------------------------------------------------
    # Strate 4 : probabiliste
    # --------------------------------------------------------

    coordinates_4 = np.array(
        [
            [0.0],
            [0.5],
            [1.0],
        ]
    )

    spacings_4 = np.ones((3, 1))
    metrics_4 = np.array(
        [
            [[1.0]]
            for _ in range(3)
        ]
    )

    manifold_4 = DiscreteManifold(
        "probabilistic",
        "probability_unit",
        coordinates_4,
        spacings_4,
        metrics_4,
    )

    # --------------------------------------------------------
    # Strate 5 : enfouissement
    # --------------------------------------------------------

    coordinates_5 = np.array(
        [
            [0.0],
            [1.0],
        ]
    )

    spacings_5 = np.ones((2, 1))
    metrics_5 = np.array(
        [
            [[1.0]]
            for _ in range(2)
        ]
    )

    manifold_5 = DiscreteManifold(
        "embedding",
        "embedding_unit",
        coordinates_5,
        spacings_5,
        metrics_5,
    )

    # --------------------------------------------------------
    # Noyaux de transition
    # --------------------------------------------------------

    kernel_12 = np.array(
        [
            [0.60, 0.20, 0.10, 0.05],
            [0.30, 0.60, 0.20, 0.15],
            [0.10, 0.20, 0.70, 0.80],
        ]
    )

    kernel_23 = np.array(
        [
            [0.55, 0.20, 0.10],
            [0.25, 0.50, 0.30],
            [0.15, 0.20, 0.40],
            [0.05, 0.10, 0.20],
        ]
    )

    kernel_34 = np.array(
        [
            [0.70, 0.20, 0.10, 0.30],
            [0.20, 0.50, 0.30, 0.30],
            [0.10, 0.30, 0.60, 0.40],
        ]
    )

    kernel_45 = np.array(
        [
            [0.80, 0.40, 0.20],
            [0.20, 0.60, 0.80],
        ]
    )

    transition_12 = StochasticTransition(
        manifold_1,
        manifold_2,
        kernel_12,
        "transition physiologique vers magnétique",
    )

    transition_23 = StochasticTransition(
        manifold_2,
        manifold_3,
        kernel_23,
        "transition magnétique vers configurationnelle",
    )

    transition_34 = StochasticTransition(
        manifold_3,
        manifold_4,
        kernel_34,
        "transition configurationnelle vers probabiliste",
    )

    transition_45 = StochasticTransition(
        manifold_4,
        manifold_5,
        kernel_45,
        "transition probabiliste vers enfouissement",
    )

    transitions = [
        transition_12,
        transition_23,
        transition_34,
        transition_45,
    ]

    # Les distributions sont construites par transport successif.
    state_2 = StateDistribution(
        manifold_2,
        transition_12.pushforward(state_1),
    )

    state_3 = StateDistribution(
        manifold_3,
        transition_23.pushforward(state_2),
    )

    state_4 = StateDistribution(
        manifold_4,
        transition_34.pushforward(state_3),
    )

    state_5 = StateDistribution(
        manifold_5,
        transition_45.pushforward(state_4),
    )

    manifolds = [
        manifold_1,
        manifold_2,
        manifold_3,
        manifold_4,
        manifold_5,
    ]

    states = [
        state_1,
        state_2,
        state_3,
        state_4,
        state_5,
    ]

    return FiveLayerDemo(
        manifolds=manifolds,
        states=states,
        transitions=transitions,
    )


# ============================================================
# 6. TESTS UNITAIRES
# ============================================================

class TestGeometryValidation(unittest.TestCase):
    """
    Vérifie la géométrie locale et les volumes élémentaires.
    """

    def test_metric_must_be_symmetric_positive_definite(self):
        coordinates = np.array([[0.0, 0.0]])
        spacings = np.array([[1.0, 1.0]])

        indefinite = np.array(
            [[[1.0, 0.0], [0.0, -1.0]]]
        )

        with self.assertRaises(ValueError):
            DiscreteManifold(
                "indefinite",
                "u2",
                coordinates,
                spacings,
                indefinite,
            )

        nonsymmetric = np.array(
            [[[1.0, 0.5], [0.0, 1.0]]]
        )

        with self.assertRaises(ValueError):
            DiscreteManifold(
                "nonsymmetric",
                "u2",
                coordinates,
                spacings,
                nonsymmetric,
            )

    def test_cholesky_volume(self):
        coordinates = np.array([[0.0, 0.0]])
        spacings = np.array([[2.0, 3.0]])
        metric = np.array(
            [[[4.0, 0.0], [0.0, 9.0]]]
        )

        manifold = DiscreteManifold(
            "valid",
            "u2",
            coordinates,
            spacings,
            metric,
        )

        # sqrt(det(g)) = sqrt(36) = 6
        # prod Delta x = 2 * 3 = 6
        # Delta V = 36
        self.assertAlmostEqual(
            manifold.delta_v[0],
            36.0,
        )


class TestIndependentRegime(unittest.TestCase):
    """
    Vérifie la factorisation exacte du régime indépendant.
    """

    def test_effective_volume_factorization(self):
        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(2, "B")

        state_a = StateDistribution(
            manifold_a,
            np.array([0.2, 0.5, 0.3]),
        )

        state_b = StateDistribution(
            manifold_b,
            np.array([0.4, 0.6]),
        )

        kernel = np.tile(
            state_b.p[:, None],
            (1, manifold_a.num_cells),
        )

        transition = StochasticTransition(
            manifold_a,
            manifold_b,
            kernel,
        )

        joint = transition.joint_distribution(state_a)

        v_joint = JointManifoldMeasure.effective_volume(
            manifold_a,
            manifold_b,
            joint,
        )

        expected = (
            state_a.effective_volume()
            * state_b.effective_volume()
        )

        self.assertTrue(
            np.isclose(v_joint, expected)
        )

        mutual_information, _, entropy_target = (
            JointManifoldMeasure.mutual_information(joint)
        )

        redundancy = JointManifoldMeasure.normalized_redundancy(
            mutual_information,
            entropy_target,
        )

        self.assertAlmostEqual(redundancy, 0.0)


class TestDeterministicRegime(unittest.TestCase):
    """
    Vérifie le transport déterministe 1-à-1.
    """

    def test_deterministic_effective_volume_and_redundancy(self):
        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(3, "B")

        state_a = StateDistribution(
            manifold_a,
            np.array([0.1, 0.6, 0.3]),
        )

        transition = StochasticTransition(
            manifold_a,
            manifold_b,
            np.eye(3),
        )

        joint = transition.joint_distribution(state_a)

        v_joint = JointManifoldMeasure.effective_volume(
            manifold_a,
            manifold_b,
            joint,
        )

        expected = (
            state_a.effective_volume()
            * manifold_b.delta_v[0]
        )

        self.assertTrue(
            np.isclose(v_joint, expected)
        )

        mutual_information, _, entropy_target = (
            JointManifoldMeasure.mutual_information(joint)
        )

        redundancy = JointManifoldMeasure.normalized_redundancy(
            mutual_information,
            entropy_target,
        )

        self.assertAlmostEqual(redundancy, 1.0)


class TestDiffusiveRegime(unittest.TestCase):
    """
    Vérifie le calcul direct du régime diffusif.

    Aucune borne non démontrée n'est imposée.
    """

    def test_direct_joint_effective_volume(self):
        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(2, "B")

        state_a = StateDistribution(
            manifold_a,
            np.array([0.2, 0.5, 0.3]),
        )

        kernel = np.array(
            [
                [0.7, 0.1, 0.3],
                [0.3, 0.9, 0.7],
            ]
        )

        transition = StochasticTransition(
            manifold_a,
            manifold_b,
            kernel,
        )

        joint = transition.joint_distribution(state_a)

        expected = 1.0 / np.sum(
            (
                state_a.p[:, None] ** 2
                * kernel.T ** 2
            )
            / np.outer(
                manifold_a.delta_v,
                manifold_b.delta_v,
            )
        )

        calculated = JointManifoldMeasure.effective_volume(
            manifold_a,
            manifold_b,
            joint,
        )

        self.assertTrue(
            np.isclose(calculated, expected)
        )

        self.assertTrue(
            np.isfinite(calculated)
        )
        self.assertGreater(calculated, 0.0)


class TestTransportAndInformation(unittest.TestCase):
    """
    Vérifie les marginales, la fidélité et l'information.
    """

    def test_marginals_fidelity_and_kl(self):
        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(2, "B")

        state_a = StateDistribution(
            manifold_a,
            np.array([0.2, 0.5, 0.3]),
        )

        state_b = StateDistribution(
            manifold_b,
            np.array([0.4, 0.6]),
        )

        kernel = np.array(
            [
                [0.7, 0.1, 0.3],
                [0.3, 0.9, 0.7],
            ]
        )

        transition = StochasticTransition(
            manifold_a,
            manifold_b,
            kernel,
        )

        transferred = transition.pushforward(state_a)
        joint = transition.joint_distribution(state_a)

        self.assertTrue(
            np.allclose(
                np.sum(joint, axis=1),
                state_a.p,
            )
        )

        self.assertTrue(
            np.allclose(
                np.sum(joint, axis=0),
                transferred,
            )
        )

        fidelity = StochasticTransition.bhattacharyya_fidelity(
            state_b.p,
            transferred,
        )

        self.assertGreaterEqual(fidelity, 0.0)
        self.assertLessEqual(fidelity, 1.0)

        divergence = StochasticTransition.kullback_leibler(
            state_b.p,
            transferred,
        )

        self.assertTrue(np.isfinite(divergence))

        mutual_information, entropy_source, entropy_target = (
            JointManifoldMeasure.mutual_information(joint)
        )

        self.assertGreaterEqual(mutual_information, 0.0)
        self.assertGreaterEqual(entropy_source, 0.0)
        self.assertGreaterEqual(entropy_target, 0.0)


class TestFiveLayerDemo(unittest.TestCase):
    """
    Vérifie que la démonstration contient effectivement cinq strates
    et quatre transitions successives.
    """

    def test_complete_chain(self):
        demo = build_five_layer_demo()

        self.assertEqual(len(demo.manifolds), 5)
        self.assertEqual(len(demo.states), 5)
        self.assertEqual(len(demo.transitions), 4)

        for state, manifold in zip(
            demo.states,
            demo.manifolds,
        ):
            self.assertIs(state.manifold, manifold)
            self.assertAlmostEqual(
                float(np.sum(state.p)),
                1.0,
            )

        for transition_index, transition in enumerate(
            demo.transitions
        ):
            self.assertIs(
                transition.source_manifold,
                demo.manifolds[transition_index],
            )

            self.assertIs(
                transition.target_manifold,
                demo.manifolds[transition_index + 1],
            )

            transported = transition.pushforward(
                demo.states[transition_index]
            )

            self.assertTrue(
                np.allclose(
                    transported,
                    demo.states[transition_index + 1].p,
                )
            )


# ============================================================
# OUTILS DE TEST
# ============================================================

def _simple_manifold(
    number_of_cells: int,
    manifold_id: str,
) -> DiscreteManifold:
    """
    Construit une variété synthétique 1D de cellules unitaires.
    """
    coordinates = np.arange(
        number_of_cells,
        dtype=np.float64,
    ).reshape(-1, 1)

    spacings = np.ones(
        (number_of_cells, 1),
        dtype=np.float64,
    )

    metrics = np.ones(
        (number_of_cells, 1, 1),
        dtype=np.float64,
    )

    return DiscreteManifold(
        manifold_id,
        "synthetic_unit",
        coordinates,
        spacings,
        metrics,
    )


# ============================================================
# RAPPORT SYNTHÉTIQUE
# ============================================================

def print_five_layer_report() -> None:
    """
    Affiche un rapport de calcul sur les cinq strates.
    """
    demo = build_five_layer_demo()

    print("=" * 72)
    print("BIOFIELD MULTILAYER — DÉMONSTRATION SYNTHÉTIQUE")
    print("=" * 72)
    print("Aucune valeur ci-dessous ne représente une mesure physiologique.")
    print()

    for index, (manifold, state) in enumerate(
        zip(demo.manifolds, demo.states),
        start=1,
    ):
        print(f"Strate {index} : {manifold.manifold_id}")
        print(f"  Nombre de cellules : {manifold.num_cells}")
        print(f"  Unité : {manifold.unit}")
        print(
            f"  Volume total : "
            f"{manifold.total_volume:.12g}"
        )
        print(
            f"  Volume effectif : "
            f"{state.effective_volume():.12g}"
        )
        print(
            f"  Fraction effective : "
            f"{state.effective_fraction():.12g}"
        )
        print()

    for index, transition in enumerate(
        demo.transitions,
        start=1,
    ):
        source_state = demo.states[index - 1]
        target_state = demo.states[index]

        joint = transition.joint_distribution(
            source_state
        )

        joint_volume = JointManifoldMeasure.effective_volume(
            transition.source_manifold,
            transition.target_manifold,
            joint,
        )

        fidelity = StochasticTransition.bhattacharyya_fidelity(
            target_state.p,
            transition.pushforward(source_state),
        )

        mutual_information, _, target_entropy = (
            JointManifoldMeasure.mutual_information(joint)
        )

        redundancy = JointManifoldMeasure.normalized_redundancy(
            mutual_information,
            target_entropy,
        )

        print(
            f"Transition {index} : "
            f"{transition.source_manifold.manifold_id} "
            f"-> "
            f"{transition.target_manifold.manifold_id}"
        )
        print(
            f"  Volume effectif conjoint : "
            f"{joint_volume:.12g}"
        )
        print(
            f"  Fidélité de Bhattacharyya : "
            f"{fidelity:.12g}"
        )
        print(
            f"  Information mutuelle : "
            f"{mutual_information:.12g} nats"
        )
        print(
            f"  Redondance normalisée : "
            f"{redundancy:.12g}"
        )
        print()


# ============================================================
# EXÉCUTION
# ============================================================

if __name__ == "__main__":
    unittest.main(
        argv=["biofield_multilayer.py"],
        exit=False,
        verbosity=2,
    )

    print()
    print_five_layer_report()
