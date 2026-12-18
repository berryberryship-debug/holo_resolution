"""
BIOFIELD MULTILAYER
====================

Architecture computationnelle multicouche autonome.

Auteur : Xioranne Lessard
Statut : prototype mathématique exploratoire

Le module implémente :

1. Une géométrie discrète riemannienne locale (métriques symétriques définies positives) ;
2. Des tableaux immuables protégés par copie défensive stricte ;
3. Des distributions de probabilité normalisées ;
4. Le volume effectif individuel V_eff,k ;
5. Des noyaux de transport stochastiques K_{k -> l} (colonne-normalisés) ;
6. Le volume effectif conjoint V_eff(k (x) l) ;
7. La fidélité de Bhattacharyya F_B(p, q) ;
8. Une divergence KL régularisée D_KL(p || q_eps) sur distribution lissée normalisée ;
9. L'information mutuelle I(X; Y) et les entropies marginales sans log(0) ;
10. La redondance par paire (locale) et sa consistance cumulative pour chaîne de Markov ;
11. L'indice global composite adimensionnel Phi = prod_k eta_k^(1 - R_k) ;
12. Une démonstration sur cinq strates distinguant cohérence interne et validation prédictive ;
13. Une suite unittest complète et indépendante.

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
# OUTILS DE VALIDATION ET COPIE DÉFENSIVE
# ============================================================

def _validate_probability_vector(
    probabilities: np.ndarray,
    expected_size: Optional[int] = None,
    name: str = "probabilities",
) -> np.ndarray:
    """
    Valide, copie défensivement et verrouille un vecteur de probabilités.
    """
    values = np.array(probabilities, copy=True, dtype=np.float64)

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

    result = values / total
    result.flags.writeable = False
    return result


def _validate_joint_distribution(
    joint_probability: np.ndarray,
    expected_shape: tuple[int, int],
    name: str = "joint_probability",
) -> np.ndarray:
    """
    Valide, copie défensivement et verrouille une loi conjointe discrète.
    """
    values = np.array(joint_probability, copy=True, dtype=np.float64)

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

    result = values / total
    result.flags.writeable = False
    return result


# ============================================================
# 1. GÉOMÉTRIE DISCRÈTE RIEMANNIENNE
# ============================================================

class DiscreteManifold:
    """
    Géométrie riemannienne discrète composée de cellules.

    Pour la cellule j :
        Delta V_j = sqrt(det(g_j)) * prod_a Delta x_j^a

    La métrique locale doit être :
        g_j = g_j^T
        g_j > 0 (définie positive stricte, testée par décomposition de Cholesky).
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

        # Copie défensive indépendante pour préserver l'immutabilité
        self.coordinates = np.array(coordinates, copy=True, dtype=np.float64)
        self.cell_spacings = np.array(cell_spacings, copy=True, dtype=np.float64)
        self.metrics = np.array(metrics, copy=True, dtype=np.float64)

        self._validate_and_compute_volumes()

        # Verrouillage après validation
        self.coordinates.flags.writeable = False
        self.cell_spacings.flags.writeable = False
        self.metrics.flags.writeable = False

    def _validate_and_compute_volumes(self) -> None:
        if self.coordinates.ndim != 2:
            raise ValueError("coordinates doit avoir la forme (N, d).")

        number_of_cells, dimension = self.coordinates.shape

        if number_of_cells == 0:
            raise ValueError("La variété doit contenir au moins une cellule.")

        if not np.all(np.isfinite(self.coordinates)):
            raise ValueError("Les coordonnées doivent être finies.")

        expected_spacing_shape = (number_of_cells, dimension)

        if self.cell_spacings.shape != expected_spacing_shape:
            raise ValueError(
                f"cell_spacings doit avoir la forme {expected_spacing_shape}."
            )

        if not np.all(np.isfinite(self.cell_spacings)):
            raise ValueError("Les pavages cell_spacings doivent être finis.")

        if np.any(self.cell_spacings <= 0.0):
            raise ValueError("Tous les pavages doivent être strictement positifs.")

        expected_metric_shape = (number_of_cells, dimension, dimension)

        if self.metrics.shape != expected_metric_shape:
            raise ValueError(
                f"metrics doit avoir la forme {expected_metric_shape}."
            )

        if not np.all(np.isfinite(self.metrics)):
            raise ValueError("Les métriques doivent contenir uniquement des valeurs finies.")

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
                    f"La métrique de la cellule {cell_index} n'est pas symétrique."
                )

            try:
                cholesky_factor = np.linalg.cholesky(metric)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"La métrique de la cellule {cell_index} n'est pas définie positive."
                ) from error

            # Si g = L L^T, alors sqrt(det(g)) = prod_a L_aa.
            diagonal = np.diag(cholesky_factor)

            if not np.all(np.isfinite(diagonal)):
                raise ValueError(
                    f"La décomposition de Cholesky de la cellule {cell_index} contient une valeur non finie."
                )

            sqrt_determinant = float(np.prod(diagonal))
            coordinate_volume = float(np.prod(self.cell_spacings[cell_index]))

            if not np.isfinite(sqrt_determinant):
                raise ValueError(
                    f"sqrt(det(g)) n'est pas fini pour la cellule {cell_index}."
                )

            if not np.isfinite(coordinate_volume):
                raise ValueError(
                    f"Le volume coordonné déborde pour la cellule {cell_index}."
                )

            cell_volume = sqrt_determinant * coordinate_volume

            if not np.isfinite(cell_volume):
                raise ValueError(
                    f"Le volume géométrique déborde pour la cellule {cell_index}."
                )

            if cell_volume <= 0.0:
                raise ValueError(
                    f"Le volume de la cellule {cell_index} doit être strictement positif."
                )

            delta_v[cell_index] = cell_volume

        total_volume = float(np.sum(delta_v))

        if not np.isfinite(total_volume):
            raise ValueError("Le volume total de la variété n'est pas fini.")

        if total_volume <= 0.0:
            raise ValueError("Le volume total doit être strictement positif.")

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
        V_eff = [ sum_j (p_j^2 / Delta V_j) ]^(-1)
        """
        denominator = float(np.sum((self.p ** 2) / self.manifold.delta_v))

        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("Le dénominateur du volume effectif est invalide.")

        result = 1.0 / denominator

        if not np.isfinite(result) or result <= 0.0:
            raise ValueError("Le volume effectif obtenu est invalide.")

        return float(result)

    def effective_fraction(self) -> float:
        """
        eta = V_eff / V_total in ]0, 1]
        """
        fraction = self.effective_volume() / self.manifold.total_volume

        if not np.isfinite(fraction):
            raise ValueError("La fraction effective n'est pas finie.")

        if fraction <= 0.0 or fraction > 1.0 + 1.0e-10:
            raise ValueError(f"Fraction effective hors domaine attendu : {fraction}.")

        return float(np.clip(fraction, 0.0, 1.0))

    def renyi_entropy(
        self,
        reference_volume: Optional[float] = None,
    ) -> float:
        """
        Entropie de Rényi d'ordre 2 adimensionnelle :
        S_2^* = ln(V_eff / V_0). Par défaut, V_0 = V_total.
        """
        v_zero = (
            self.manifold.total_volume
            if reference_volume is None
            else float(reference_volume)
        )

        if not np.isfinite(v_zero) or v_zero <= 0.0:
            raise ValueError("Le volume de référence doit être fini et strictement positif.")

        return float(np.log(self.effective_volume() / v_zero))


# ============================================================
# 3. TRANSITION STOCHASTIQUE
# ============================================================

class StochasticTransition:
    """
    Noyau stochastique colonne-normalisé :
    K in R^{N_cible x N_source}
    K[m, j] = P(cellule cible m | cellule source j)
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

        # Copie défensive indépendante
        matrix = np.array(kernel, copy=True, dtype=np.float64)
        expected_shape = (
            target_manifold.num_cells,
            source_manifold.num_cells,
        )

        if matrix.shape != expected_shape:
            raise ValueError(
                f"Le noyau a la forme {matrix.shape}; la forme attendue est {expected_shape}."
            )

        if not np.all(np.isfinite(matrix)):
            raise ValueError("Le noyau contient une valeur non finie.")

        if np.any(matrix < 0.0):
            raise ValueError("Le noyau contient une valeur négative.")

        column_sums = np.sum(matrix, axis=0)

        if not np.allclose(
            column_sums,
            1.0,
            atol=PROBABILITY_ATOL,
            rtol=PROBABILITY_RTOL,
        ):
            raise ValueError("Les colonnes du noyau doivent être normalisées à 1.")

        matrix.flags.writeable = False
        self.K = matrix

    def pushforward(
        self,
        source_state: StateDistribution,
    ) -> np.ndarray:
        """
        p_target_transferred = K * p_source
        """
        if source_state.manifold is not self.source_manifold:
            raise ValueError("La distribution n'appartient pas à la variété source.")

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
        p_{jm} = p_j * K_{mj}. Forme retournée : (N_source, N_target).
        """
        if source_state.manifold is not self.source_manifold:
            raise ValueError("La distribution n'appartient pas à la variété source.")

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
        F_B(p, q) = sum_i sqrt(p_i * q_i) in [0, 1].
        """
        p = _validate_probability_vector(p_true, name="p_true")
        q = _validate_probability_vector(
            p_predicted,
            expected_size=p.size,
            name="p_predicted",
        )

        fidelity = float(np.sum(np.sqrt(p * q)))

        if not np.isfinite(fidelity):
            raise ValueError("La fidélité de Bhattacharyya n'est pas finie.")

        return float(np.clip(fidelity, 0.0, 1.0))

    @staticmethod
    def kullback_leibler(
        p_true: np.ndarray,
        p_predicted: np.ndarray,
        epsilon: float = LOG_EPSILON,
    ) -> float:
        """
        Divergence KL régularisée rigoureuse :
        q_smooth = (q + epsilon) / sum(q + epsilon) (normalisée sur le simplexe)
        D_KL(p || q_eps) = sum_{i: p_i > 0} p_i * ln(p_i / q_smooth_i).
        """
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon doit être fini et strictement positif.")

        p = _validate_probability_vector(p_true, name="p_true")
        q = _validate_probability_vector(
            p_predicted,
            expected_size=p.size,
            name="p_predicted",
        )

        # Lissage et renormalisation stricte sur le simplexe
        q_smooth = q + epsilon
        q_smooth = q_smooth / np.sum(q_smooth)

        mask = p > 0.0
        terms = p[mask] * np.log(p[mask] / q_smooth[mask])

        divergence = float(np.sum(terms))

        if not np.isfinite(divergence):
            raise ValueError("La divergence KL n'est pas finie.")

        return divergence


# ============================================================
# 4. MESURES CONJOINTES ET REDONDANCE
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
        V_eff(k (x) l) = [ sum_{j,m} (p_{jm}^2 / (Delta V_kj * Delta V_lm)) ]^(-1)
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

        denominator = float(np.sum((joint ** 2) / volume_products))

        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("Le dénominateur du volume conjoint est invalide.")

        result = 1.0 / denominator

        if not np.isfinite(result) or result <= 0.0:
            raise ValueError("Le volume effectif conjoint est invalide.")

        return float(result)

    @staticmethod
    def mutual_information(
        joint_probability: np.ndarray,
    ) -> tuple[float, float, float]:
        """
        Calcule I(X; Y), H(X) et H(Y) en nats pour une loi conjointe discrète.
        Rejette explicitement toute entrée non bidimensionnelle ou vide.
        """
        joint_input = np.asarray(joint_probability, dtype=np.float64)

        if joint_input.ndim != 2:
            raise ValueError("La loi conjointe doit être bidimensionnelle.")

        if min(joint_input.shape) == 0:
            raise ValueError("La loi conjointe ne peut pas être vide.")

        joint = _validate_joint_distribution(
            joint_input,
            expected_shape=joint_input.shape,
        )

        marginal_x = np.sum(joint, axis=1)
        marginal_y = np.sum(joint, axis=0)

        mask_x = marginal_x > 0.0
        mask_y = marginal_y > 0.0
        mask_joint = joint > 0.0

        entropy_x = float(-np.sum(marginal_x[mask_x] * np.log(marginal_x[mask_x])))
        entropy_y = float(-np.sum(marginal_y[mask_y] * np.log(marginal_y[mask_y])))

        product_marginals = np.outer(marginal_x, marginal_y)
        valid = mask_joint & (product_marginals > 0.0)

        mutual_information_value = float(
            np.sum(joint[valid] * np.log(joint[valid] / product_marginals[valid]))
        )

        if mutual_information_value < 0.0:
            if np.isclose(mutual_information_value, 0.0, atol=1.0e-12, rtol=0.0):
                mutual_information_value = 0.0
            else:
                raise ValueError("L'information mutuelle calculée est négative.")

        return (
            mutual_information_value,
            entropy_x,
            entropy_y,
        )

    @staticmethod
    def pairwise_redundancy(
        mutual_information_value: float,
        target_entropy: float,
    ) -> float:
        """
        Redondance locale par paire :
        R_{k -> l} = I(X_k; X_l) / H(X_l).
        Convention : si H(X_l) <= 1e-15, R = 0.
        """
        if not np.isfinite(mutual_information_value):
            raise ValueError("L'information mutuelle doit être finie.")

        if not np.isfinite(target_entropy):
            raise ValueError("L'entropie cible doit être finie.")

        if mutual_information_value < -1.0e-12:
            raise ValueError("L'information mutuelle ne peut pas être négative.")

        if target_entropy <= 1.0e-15:
            return 0.0

        redundancy = mutual_information_value / target_entropy

        if redundancy < -1.0e-12 or redundancy > 1.0 + 1.0e-12:
            raise ValueError(f"Redondance hors domaine : {redundancy}.")

        return float(np.clip(redundancy, 0.0, 1.0))

    @staticmethod
    def cumulative_markov_redundancies(
        pairwise_redundancies: Sequence[float],
    ) -> list[float]:
        """
        Pour une chaîne de Markov X_1 -> X_2 -> ... -> X_K :
        I(X_l; X_1, ..., X_{l-1}) = I(X_l; X_{l-1}) par le Data Processing Inequality.
        Ainsi, la redondance cumulative normalisée sur la chaîne coïncide
        avec la redondance locale de l'étape précédente.

        Retourne [R_1, R_2, ..., R_K] avec R_1 = 0.0 (première strate sans prédécesseur).
        """
        redundancies = [0.0]
        for r in pairwise_redundancies:
            redundancies.append(float(r))
        return redundancies

    @staticmethod
    def composite_index(
        effective_fractions: Sequence[float],
        redundancies: Sequence[float],
    ) -> float:
        """
        Phi = prod_k eta_k^(1 - R_k) avec 0 < eta_k <= 1 et 0 <= R_k <= 1.
        Indicateur composite adimensionnel d'étendue configurationnelle intégrée.
        """
        if len(effective_fractions) != len(redundancies):
            raise ValueError(
                "Les fractions et les redondances doivent avoir la même longueur."
            )

        logarithm = 0.0

        for eta, redundancy in zip(effective_fractions, redundancies):
            eta = float(eta)
            redundancy = float(redundancy)

            if not np.isfinite(eta) or not (0.0 < eta <= 1.0):
                raise ValueError(f"Fraction effective invalide : {eta}.")

            if not np.isfinite(redundancy):
                raise ValueError("Une redondance n'est pas finie.")

            if not (0.0 <= redundancy <= 1.0):
                raise ValueError(f"Redondance invalide : {redundancy}.")

            logarithm += (1.0 - redundancy) * np.log(eta)

        result = float(np.exp(logarithm))

        if not np.isfinite(result):
            raise ValueError("L'indice composite n'est pas fini.")

        return result


# ============================================================
# 5. CONSTRUCTION SYNTHÉTIQUE DES CINQ STRATES
# ============================================================

@dataclass
class FiveLayerDemo:
    manifolds: list[DiscreteManifold]
    states_observed: list[StateDistribution]
    transitions: list[StochasticTransition]


def build_five_layer_demo() -> FiveLayerDemo:
    """
    Construit les cinq strates et leurs transitions successives :
        1 (physiologique) -> 2 (magnétique) -> 3 (configurationnelle)
        -> 4 (probabiliste) -> 5 (enfouissement).

    Chaque strate reçoit également une distribution autonome 'observée' (synthétique)
    afin de permettre une comparaison prédictive non tautologique avec le transport.
    """

    # 1. Physiologique (3D, volume mm3)
    coords_1 = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    spacings_1 = np.ones((4, 3))
    metrics_1 = np.array([np.eye(3) for _ in range(4)])
    m1 = DiscreteManifold("physiological", "mm3", coords_1, spacings_1, metrics_1)
    s1_obs = StateDistribution(m1, np.array([0.40, 0.30, 0.20, 0.10]))

    # 2. Magnétique (3D, espace x champ)
    coords_2 = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 0.0]])
    spacings_2 = np.array([[0.5, 0.5, 1.0], [0.5, 0.5, 1.0], [1.0, 1.0, 1.0]])
    metrics_2 = np.array([np.diag([2.0, 2.0, 1.0]) for _ in range(3)])
    m2 = DiscreteManifold("magnetic", "T3_mm3", coords_2, spacings_2, metrics_2)
    s2_obs = StateDistribution(m2, np.array([0.35, 0.40, 0.25]))

    # 3. Configurationnelle (2D, relations discrètes)
    coords_3 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    spacings_3 = np.ones((4, 2))
    metrics_3 = np.array([np.eye(2) for _ in range(4)])
    m3 = DiscreteManifold("configurational", "config_unit", coords_3, spacings_3, metrics_3)
    s3_obs = StateDistribution(m3, np.array([0.30, 0.30, 0.20, 0.20]))

    # 4. Probabiliste (1D)
    coords_4 = np.array([[0.0], [0.5], [1.0]])
    spacings_4 = np.ones((3, 1))
    metrics_4 = np.array([[[1.0]] for _ in range(3)])
    m4 = DiscreteManifold("probabilistic", "prob_unit", coords_4, spacings_4, metrics_4)
    s4_obs = StateDistribution(m4, np.array([0.50, 0.30, 0.20]))

    # 5. Enfouissement (1D, accessibilité)
    coords_5 = np.array([[0.0], [1.0]])
    spacings_5 = np.ones((2, 1))
    metrics_5 = np.array([[[1.0]] for _ in range(2)])
    m5 = DiscreteManifold("embedding", "embed_unit", coords_5, spacings_5, metrics_5)
    s5_obs = StateDistribution(m5, np.array([0.65, 0.35]))

    # Noyaux stochastiques (colonne-normalisés)
    kernel_12 = np.array([
        [0.60, 0.20, 0.10, 0.05],
        [0.30, 0.60, 0.20, 0.15],
        [0.10, 0.20, 0.70, 0.80],
    ])
    kernel_23 = np.array([
        [0.55, 0.20, 0.10],
        [0.25, 0.50, 0.30],
        [0.15, 0.20, 0.40],
        [0.05, 0.10, 0.20],
    ])
    kernel_34 = np.array([
        [0.70, 0.20, 0.10, 0.30],
        [0.20, 0.50, 0.30, 0.30],
        [0.10, 0.30, 0.60, 0.40],
    ])
    kernel_45 = np.array([
        [0.80, 0.40, 0.20],
        [0.20, 0.60, 0.80],
    ])

    transition_12 = StochasticTransition(
        m1, m2, kernel_12, "physiologique -> magnetique"
    )
    transition_23 = StochasticTransition(
        m2, m3, kernel_23, "magnetique -> configurationnel"
    )
    transition_34 = StochasticTransition(
        m3, m4, kernel_34, "configurationnel -> probabiliste"
    )
    transition_45 = StochasticTransition(
        m4, m5, kernel_45, "probabiliste -> enfouissement"
    )

    transitions = [transition_12, transition_23, transition_34, transition_45]
    manifolds = [m1, m2, m3, m4, m5]
    states_observed = [s1_obs, s2_obs, s3_obs, s4_obs, s5_obs]

    return FiveLayerDemo(
        manifolds=manifolds,
        states_observed=states_observed,
        transitions=transitions,
    )


# ============================================================
# 6. TESTS UNITAIRES
# ============================================================

class TestGeometryValidation(unittest.TestCase):
    """
    Vérifie la géométrie locale, le calcul par Cholesky et l'immutabilité des tableaux.
    """

    def test_metric_must_be_symmetric_positive_definite(self):
        coordinates = np.array([[0.0, 0.0]])
        spacings = np.array([[1.0, 1.0]])

        indefinite = np.array([[[1.0, 0.0], [0.0, -1.0]]])
        with self.assertRaises(ValueError):
            DiscreteManifold("indefinite", "u2", coordinates, spacings, indefinite)

        nonsymmetric = np.array([[[1.0, 0.5], [0.0, 1.0]]])
        with self.assertRaises(ValueError):
            DiscreteManifold("nonsymmetric", "u2", coordinates, spacings, nonsymmetric)

    def test_cholesky_volume(self):
        coordinates = np.array([[0.0, 0.0]])
        spacings = np.array([[2.0, 3.0]])
        metric = np.array([[[4.0, 0.0], [0.0, 9.0]]])
        manifold = DiscreteManifold("valid", "u2", coordinates, spacings, metric)

        self.assertAlmostEqual(manifold.delta_v[0], 36.0)

    def test_immutability_and_defensive_copy(self):
        coords = np.array([[0.0, 0.0]])
        spacings = np.array([[1.0, 1.0]])
        metrics = np.array([[[1.0, 0.0], [0.0, 1.0]]])

        manifold = DiscreteManifold("immutable", "u2", coords, spacings, metrics)

        # L'objet interne doit être verrouillé
        with self.assertRaises(ValueError):
            manifold.coordinates[0, 0] = 10.0
        with self.assertRaises(ValueError):
            manifold.delta_v[0] = 10.0

        # La modification du tableau de l'appelant ne doit pas corrompre le manifold
        coords[0, 0] = 99.0
        self.assertEqual(manifold.coordinates[0, 0], 0.0)


class TestIndependentRegime(unittest.TestCase):
    """
    Vérifie la factorisation exacte V_eff(k (x) l) = V_eff,k * V_eff,l.
    """

    def test_effective_volume_factorization(self):
        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(2, "B")

        state_a = StateDistribution(manifold_a, np.array([0.2, 0.5, 0.3]))
        state_b = StateDistribution(manifold_b, np.array([0.4, 0.6]))

        kernel = np.tile(state_b.p[:, None], (1, manifold_a.num_cells))
        transition = StochasticTransition(manifold_a, manifold_b, kernel)

        joint = transition.joint_distribution(state_a)
        v_joint = JointManifoldMeasure.effective_volume(manifold_a, manifold_b, joint)

        expected = state_a.effective_volume() * state_b.effective_volume()
        self.assertTrue(np.isclose(v_joint, expected, rtol=1.0e-12))

        mutual_info, _, entropy_target = JointManifoldMeasure.mutual_information(joint)
        redundancy = JointManifoldMeasure.pairwise_redundancy(
            mutual_info, entropy_target
        )
        self.assertAlmostEqual(redundancy, 0.0)


class TestDeterministicRegime(unittest.TestCase):
    """
    Vérifie le transport déterministe 1-à-1 : V_eff(k (x) l) = V_eff,k * Delta V_l.
    """

    def test_deterministic_effective_volume_and_redundancy(self):
        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(3, "B")

        state_a = StateDistribution(manifold_a, np.array([0.1, 0.6, 0.3]))
        transition = StochasticTransition(manifold_a, manifold_b, np.eye(3))

        joint = transition.joint_distribution(state_a)
        v_joint = JointManifoldMeasure.effective_volume(manifold_a, manifold_b, joint)

        expected = state_a.effective_volume() * manifold_b.delta_v[0]
        self.assertTrue(np.isclose(v_joint, expected, rtol=1.0e-12))

        mutual_info, _, entropy_target = JointManifoldMeasure.mutual_information(joint)
        redundancy = JointManifoldMeasure.pairwise_redundancy(
            mutual_info, entropy_target
        )
        self.assertAlmostEqual(redundancy, 1.0)


class TestDiffusiveRegime(unittest.TestCase):
    """
    Vérifie le calcul direct du volume effectif conjoint sous noyau diffusif.
    """

    def test_direct_joint_effective_volume(self):
        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(2, "B")

        state_a = StateDistribution(manifold_a, np.array([0.2, 0.5, 0.3]))
        kernel = np.array([
            [0.7, 0.1, 0.3],
            [0.3, 0.9, 0.7],
        ])
        transition = StochasticTransition(manifold_a, manifold_b, kernel)
        joint = transition.joint_distribution(state_a)

        expected = 1.0 / np.sum(
            (state_a.p[:, None] ** 2 * kernel.T ** 2)
            / np.outer(manifold_a.delta_v, manifold_b.delta_v)
        )
        calculated = JointManifoldMeasure.effective_volume(
            manifold_a, manifold_b, joint
        )

        self.assertTrue(np.isclose(calculated, expected, rtol=1.0e-12))
        self.assertTrue(np.isfinite(calculated))
        self.assertGreater(calculated, 0.0)


class TestTransportAndInformation(unittest.TestCase):
    """
    Vérifie les marginales, Bhattacharyya, KL régularisée et immutabilité de K.
    """

    def test_marginals_fidelity_and_kl(self):
        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(2, "B")

        state_a = StateDistribution(manifold_a, np.array([0.2, 0.5, 0.3]))
        state_b = StateDistribution(manifold_b, np.array([0.4, 0.6]))

        kernel = np.array([
            [0.7, 0.1, 0.3],
            [0.3, 0.9, 0.7],
        ])
        transition = StochasticTransition(manifold_a, manifold_b, kernel)

        # Immutabilité de K
        with self.assertRaises(ValueError):
            transition.K[0, 0] = 0.0

        transferred = transition.pushforward(state_a)
        joint = transition.joint_distribution(state_a)

        # Marginalisation exacte
        self.assertTrue(np.allclose(np.sum(joint, axis=1), state_a.p, atol=1.0e-12))
        self.assertTrue(np.allclose(np.sum(joint, axis=0), transferred, atol=1.0e-12))

        # Bhattacharyya in [0, 1]
        fidelity = StochasticTransition.bhattacharyya_fidelity(state_b.p, transferred)
        self.assertGreaterEqual(fidelity, 0.0)
        self.assertLessEqual(fidelity, 1.0)

        # KL régularisée finie
        divergence = StochasticTransition.kullback_leibler(state_b.p, transferred)
        self.assertTrue(np.isfinite(divergence))

        # Information mutuelle et rejet de dimensions incorrectes
        mutual_info, entropy_x, entropy_y = JointManifoldMeasure.mutual_information(joint)
        self.assertGreaterEqual(mutual_info, 0.0)
        self.assertGreaterEqual(entropy_x, 0.0)
        self.assertGreaterEqual(entropy_y, 0.0)

        with self.assertRaises(ValueError):
            JointManifoldMeasure.mutual_information(np.array([0.5, 0.5]))

        with self.assertRaises(ValueError):
            JointManifoldMeasure.mutual_information(np.zeros((0, 2)))


class TestCompositeIndex(unittest.TestCase):
    """
    Vérifie les propriétés mathématiques de l'indice sans dimension Phi.
    """

    def test_composite_index_properties(self):
        fractions = [0.8, 0.5, 0.4]
        # Cas sans redondance (R = 0) : Phi = prod eta_k
        r_zero = [0.0, 0.0, 0.0]
        phi_zero = JointManifoldMeasure.composite_index(fractions, r_zero)
        self.assertTrue(np.isclose(phi_zero, 0.8 * 0.5 * 0.4, rtol=1.0e-12))

        # Cas avec redondance totale sur la 3e strate (R_3 = 1) : exposant nul (1 - 1 = 0)
        r_total = [0.0, 0.0, 1.0]
        phi_red = JointManifoldMeasure.composite_index(fractions, r_total)
        self.assertTrue(np.isclose(phi_red, 0.8 * 0.5 * 1.0, rtol=1.0e-12))

        # Bornes [0, 1]
        self.assertGreater(phi_zero, 0.0)
        self.assertLessEqual(phi_zero, 1.0)

        # Validation des entrées hors bornes
        with self.assertRaises(ValueError):
            JointManifoldMeasure.composite_index([1.2], [0.0])
        with self.assertRaises(ValueError):
            JointManifoldMeasure.composite_index([0.5], [1.5])


class TestFiveLayerDemo(unittest.TestCase):
    """
    Vérifie l'intégrité de la chaîne complète à cinq strates et quatre transitions.
    """

    def test_complete_chain(self):
        demo = build_five_layer_demo()

        self.assertEqual(len(demo.manifolds), 5)
        self.assertEqual(len(demo.states_observed), 5)
        self.assertEqual(len(demo.transitions), 4)

        for state, manifold in zip(demo.states_observed, demo.manifolds):
            self.assertIs(state.manifold, manifold)
            self.assertAlmostEqual(float(np.sum(state.p)), 1.0)

        for transition_index, transition in enumerate(demo.transitions):
            self.assertIs(
                transition.source_manifold,
                demo.manifolds[transition_index],
            )
            self.assertIs(
                transition.target_manifold,
                demo.manifolds[transition_index + 1],
            )


# ============================================================
# OUTILS DE TEST INTERNES
# ============================================================

def _simple_manifold(number_of_cells: int, manifold_id: str) -> DiscreteManifold:
    """
    Construit une variété synthétique 1D unitaire pour les tests.
    """
    coordinates = np.arange(number_of_cells, dtype=np.float64).reshape(-1, 1)
    spacings = np.ones((number_of_cells, 1), dtype=np.float64)
    metrics = np.ones((number_of_cells, 1, 1), dtype=np.float64)
    return DiscreteManifold(manifold_id, "synthetic_unit", coordinates, spacings, metrics)


# ============================================================
# RAPPORT SYNTHÉTIQUE
# ============================================================

def print_five_layer_report() -> None:
    """
    Affiche les résultats d'audit sur les cinq strates synthétiques.
    Distingue explicitement cohérence interne (transport pur) et fidélité prédictive (obs vs transport).
    """
    demo = build_five_layer_demo()

    print("=" * 75)
    print("BIOFIELD MULTILAYER — RAPPORT EXPÉRIMENTATION SYNTHÉTIQUE")
    print("=" * 75)
    print("Statut : Prototype exploratoire (grandeurs synthétiques, non physiologiques).")
    print()

    fractions = []
    pairwise_redundancies = []

    for index, (manifold, state_obs) in enumerate(
        zip(demo.manifolds, demo.states_observed), start=1
    ):
        v_eff = state_obs.effective_volume()
        eta = state_obs.effective_fraction()
        fractions.append(eta)

        print(f"[Strate {index} : {manifold.manifold_id}]")
        print(f"  Unité dimensionnelle : {manifold.unit}")
        print(f"  Nombre de cellules   : {manifold.num_cells}")
        print(f"  Volume total V_tot   : {manifold.total_volume:.6f} {manifold.unit}")
        print(f"  Volume effectif V_eff: {v_eff:.6f} {manifold.unit}")
        print(f"  Fraction eta = V/Vtot: {eta:.6f}")
        print()

    print("-" * 75)
    print("TRANSITIONS INTER-STRATES ET COMPARAISON PRÉDICTIVE")
    print("-" * 75)

    current_state = demo.states_observed[0]

    for index, transition in enumerate(demo.transitions, start=1):
        target_obs = demo.states_observed[index]
        p_transferred = transition.pushforward(current_state)

        # Lois conjointes
        joint = transition.joint_distribution(current_state)
        v_joint = JointManifoldMeasure.effective_volume(
            transition.source_manifold,
            transition.target_manifold,
            joint,
        )

        mutual_info, _, target_entropy = JointManifoldMeasure.mutual_information(joint)
        r_pair = JointManifoldMeasure.pairwise_redundancy(mutual_info, target_entropy)
        pairwise_redundancies.append(r_pair)

        # 1. Contrôle de cohérence interne (transport vs transport)
        fid_internal = StochasticTransition.bhattacharyya_fidelity(p_transferred, p_transferred)
        kl_internal = StochasticTransition.kullback_leibler(p_transferred, p_transferred)

        # 2. Fidélité prédictive (observation autonome vs transport prédit)
        fid_predictive = StochasticTransition.bhattacharyya_fidelity(target_obs.p, p_transferred)
        kl_predictive = StochasticTransition.kullback_leibler(target_obs.p, p_transferred)

        print(f"Transition {index} : {transition.source_manifold.manifold_id} -> {transition.target_manifold.manifold_id}")
        print(f"  Volume effectif conjoint V_eff(k (x) l) : {v_joint:.6f}")
        print(f"  Information mutuelle I(X_k; X_l)        : {mutual_info:.6f} nats")
        print(f"  Redondance locale R_{{k->l}}              : {r_pair:.6f}")
        print(f"  Cohérence interne (transport pur)       : F_B = {fid_internal:.4f}, D_KL = {kl_internal:.4e}")
        print(f"  Fidélité prédictive (obs vs transport)  : F_B = {fid_predictive:.4f}, D_KL = {kl_predictive:.4f}")
        print()

        # Progression du transport pour la chaîne
        current_state = StateDistribution(transition.target_manifold, p_transferred)

    # Calcul de l'indice composite global Phi
    cumulative_r = JointManifoldMeasure.cumulative_markov_redundancies(pairwise_redundancies)
    phi = JointManifoldMeasure.composite_index(fractions, cumulative_r)

    print("=" * 75)
    print("INDICE COMPOSITE DU PERCEPTON (MESURE GLOBALE ADIMENSIONNELLE)")
    print("=" * 75)
    print(f"  Fractions effectives eta_k : {[round(f, 4) for f in fractions]}")
    print(f"  Redondances cumulées R_k   : {[round(r, 4) for r in cumulative_r]}")
    print(f"  Indice composite Phi       : {phi:.6f}")
    print("  Note d'interprétation :")
    print("  Phi in ]0, 1] quantifie l'étendue configurationnelle conjointe normalisée.")
    print("  Cet indicateur dépend de l'ordre séquentiel de la chaîne de transport.")
    print("=" * 75)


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
