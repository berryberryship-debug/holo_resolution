cd /storage/emulated/0/Download/biofield_model

cat > biofield_multilayer.py <<'PY'
"""
BIOFIELD MULTILAYER
===================

Architecture computationnelle multicouche autonome.

Auteur : Xioranne Lessard
Statut : prototype mathématique exploratoire

Fonctionnalités :
1. Géométrie discrète riemannienne locale.
2. Métriques symétriques définies positives.
3. Copies défensives et tableaux NumPy protégés.
4. Distributions de probabilité normalisées.
5. Volume effectif individuel.
6. Noyaux de transition stochastiques colonne-normalisés.
7. Volume effectif conjoint.
8. Fidélité de Bhattacharyya.
9. Divergence KL régularisée.
10. Information mutuelle et entropies marginales.
11. Redondance locale et cumulative pour une chaîne de Markov.
12. Indice composite adimensionnel Phi.
13. Démonstration synthétique sur cinq strates.
14. Tests unitaires autonomes.

IMPORTANT :
Les données de démonstration sont entièrement synthétiques.
Elles ne représentent aucune mesure physiologique.
Phi est un indice exploratoire, pas une unité physique du percepton.
"""

from __future__ import annotations

from dataclasses import dataclass
import unittest
from typing import Optional, Sequence

import numpy as np


# ============================================================
# CONSTANTES
# ============================================================

PROBABILITY_ATOL = 1.0e-12
PROBABILITY_RTOL = 1.0e-12

METRIC_ATOL = 1.0e-12
METRIC_RTOL = 1.0e-12

LOG_EPSILON = 1.0e-15
ENTROPY_EPSILON = 1.0e-15


# ============================================================
# IMMUTABILITÉ ET VALIDATION
# ============================================================

def _readonly_array(
    values: np.ndarray,
    dtype=np.float64,
) -> np.ndarray:
    """
    Produit une copie indépendante adossée à une mémoire immuable.

    Contrairement à flags.writeable=False appliqué à un tableau
    propriétaire de sa mémoire, le tampon bytes ne peut pas être
    rendu modifiable par réactivation du drapeau NumPy.
    """
    array = np.ascontiguousarray(values, dtype=dtype)

    frozen = np.frombuffer(
        array.tobytes(),
        dtype=array.dtype,
    ).reshape(array.shape)

    return frozen


def _validate_probability_vector(
    probabilities: np.ndarray,
    expected_size: Optional[int] = None,
    name: str = "probabilities",
) -> np.ndarray:
    """Valide, normalise à la précision numérique et protège un vecteur."""

    values = np.array(
        probabilities,
        copy=True,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(
            f"{name} doit être un tableau unidimensionnel."
        )

    if values.size == 0:
        raise ValueError(f"{name} ne peut pas être vide.")

    if expected_size is not None and values.size != expected_size:
        raise ValueError(
            f"{name} contient {values.size} valeurs ; "
            f"{expected_size} étaient attendues."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contient une valeur non finie.")

    if np.any(values < 0.0):
        raise ValueError(f"{name} contient une valeur négative.")

    total = float(np.sum(values))

    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"La somme de {name} est invalide.")

    if not np.isclose(
        total,
        1.0,
        atol=PROBABILITY_ATOL,
        rtol=PROBABILITY_RTOL,
    ):
        raise ValueError(
            f"{name} n'est pas normalisé : somme = {total:.17g}."
        )

    values /= total

    return _readonly_array(values)


def _validate_joint_distribution(
    joint_probability: np.ndarray,
    expected_shape: tuple[int, int],
    name: str = "joint_probability",
) -> np.ndarray:
    """Valide et protège une loi conjointe discrète."""

    values = np.array(
        joint_probability,
        copy=True,
        dtype=np.float64,
    )

    if values.ndim != 2:
        raise ValueError(
            f"{name} doit être un tableau bidimensionnel."
        )

    if min(values.shape) == 0:
        raise ValueError(f"{name} ne peut pas être vide.")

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

    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"La somme de {name} est invalide.")

    if not np.isclose(
        total,
        1.0,
        atol=PROBABILITY_ATOL,
        rtol=PROBABILITY_RTOL,
    ):
        raise ValueError(
            f"{name} n'est pas normalisée : somme = {total:.17g}."
        )

    values /= total

    return _readonly_array(values)


# ============================================================
# 1. GÉOMÉTRIE DISCRÈTE RIEMANNIENNE
# ============================================================

class DiscreteManifold:
    """
    Géométrie riemannienne discrète composée de cellules.

    Pour une cellule j :

        Delta V_j = sqrt(det(g_j)) * prod_a Delta x_j^a

    La métrique doit être symétrique et définie positive.

    La cohérence dimensionnelle physique des coordonnées et de
    l'étiquette unit doit être établie par le modèle utilisateur.
    Elle ne peut pas être déduite automatiquement de chaînes de texte.
    """

    def __init__(
        self,
        manifold_id: str,
        unit: str,
        coordinates: np.ndarray,
        cell_spacings: np.ndarray,
        metrics: np.ndarray,
    ) -> None:

        self.manifold_id = str(manifold_id).strip()
        self.unit = str(unit).strip()

        if not self.manifold_id:
            raise ValueError("manifold_id ne peut pas être vide.")

        if not self.unit:
            raise ValueError("unit ne peut pas être vide.")

        coordinates_copy = np.array(
            coordinates,
            copy=True,
            dtype=np.float64,
        )

        spacings_copy = np.array(
            cell_spacings,
            copy=True,
            dtype=np.float64,
        )

        metrics_copy = np.array(
            metrics,
            copy=True,
            dtype=np.float64,
        )

        delta_v = self._compute_cell_volumes(
            coordinates_copy,
            spacings_copy,
            metrics_copy,
        )

        self.coordinates = _readonly_array(coordinates_copy)
        self.cell_spacings = _readonly_array(spacings_copy)
        self.metrics = _readonly_array(metrics_copy)
        self.delta_v = _readonly_array(delta_v)

        total_volume = float(np.sum(self.delta_v))

        if not np.isfinite(total_volume) or total_volume <= 0.0:
            raise ValueError("Le volume total est invalide.")

        self.total_volume = total_volume

    @staticmethod
    def _compute_cell_volumes(
        coordinates: np.ndarray,
        cell_spacings: np.ndarray,
        metrics: np.ndarray,
    ) -> np.ndarray:

        if coordinates.ndim != 2:
            raise ValueError(
                "coordinates doit avoir la forme (N, d)."
            )

        number_of_cells, dimension = coordinates.shape

        if number_of_cells == 0 or dimension == 0:
            raise ValueError(
                "La variété doit avoir au moins une cellule "
                "et une dimension."
            )

        if not np.all(np.isfinite(coordinates)):
            raise ValueError("Les coordonnées doivent être finies.")

        expected_spacing_shape = (
            number_of_cells,
            dimension,
        )

        if cell_spacings.shape != expected_spacing_shape:
            raise ValueError(
                f"cell_spacings doit avoir la forme "
                f"{expected_spacing_shape}."
            )

        if not np.all(np.isfinite(cell_spacings)):
            raise ValueError("Les pavages doivent être finis.")

        if np.any(cell_spacings <= 0.0):
            raise ValueError(
                "Tous les pavages doivent être strictement positifs."
            )

        expected_metric_shape = (
            number_of_cells,
            dimension,
            dimension,
        )

        if metrics.shape != expected_metric_shape:
            raise ValueError(
                f"metrics doit avoir la forme "
                f"{expected_metric_shape}."
            )

        if not np.all(np.isfinite(metrics)):
            raise ValueError("Les métriques doivent être finies.")

        delta_v = np.empty(
            number_of_cells,
            dtype=np.float64,
        )

        for j in range(number_of_cells):

            metric = metrics[j]

            if not np.allclose(
                metric,
                metric.T,
                atol=METRIC_ATOL,
                rtol=METRIC_RTOL,
            ):
                raise ValueError(
                    f"La métrique de la cellule {j} "
                    "n'est pas symétrique."
                )

            # Symétrisation après validation de la tolérance.
            metric_symmetric = 0.5 * (metric + metric.T)

            try:
                cholesky = np.linalg.cholesky(
                    metric_symmetric
                )
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"La métrique de la cellule {j} "
                    "n'est pas définie positive."
                ) from error

            diagonal = np.diag(cholesky)

            sqrt_determinant = float(
                np.prod(diagonal)
            )

            coordinate_volume = float(
                np.prod(cell_spacings[j])
            )

            if (
                not np.isfinite(sqrt_determinant)
                or sqrt_determinant <= 0.0
            ):
                raise ValueError(
                    f"sqrt(det(g)) invalide à la cellule {j}."
                )

            if (
                not np.isfinite(coordinate_volume)
                or coordinate_volume <= 0.0
            ):
                raise ValueError(
                    f"Volume coordonné invalide à la cellule {j}."
                )

            cell_volume = (
                sqrt_determinant * coordinate_volume
            )

            if not np.isfinite(cell_volume) or cell_volume <= 0.0:
                raise ValueError(
                    f"Volume géométrique invalide à la cellule {j}."
                )

            delta_v[j] = cell_volume

        return delta_v

    @property
    def num_cells(self) -> int:
        return int(self.delta_v.size)


# ============================================================
# 2. DISTRIBUTION D'ÉTAT
# ============================================================

class StateDistribution:
    """Distribution de probabilité normalisée sur une variété."""

    def __init__(
        self,
        manifold: DiscreteManifold,
        probabilities: np.ndarray,
    ) -> None:

        if not isinstance(manifold, DiscreteManifold):
            raise TypeError(
                "manifold doit être une instance de DiscreteManifold."
            )

        self.manifold = manifold

        self.p = _validate_probability_vector(
            probabilities,
            expected_size=manifold.num_cells,
            name="probabilities",
        )

    def effective_volume(self) -> float:
        """
        V_eff = 1 / sum_j(p_j² / Delta V_j)
        """

        denominator = float(
            np.sum(
                (self.p ** 2) / self.manifold.delta_v
            )
        )

        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError(
                "Dénominateur du volume effectif invalide."
            )

        result = 1.0 / denominator

        if not np.isfinite(result) or result <= 0.0:
            raise ValueError("Volume effectif invalide.")

        return float(result)

    def effective_fraction(self) -> float:
        """
        eta = V_eff / V_total
        """

        fraction = (
            self.effective_volume()
            / self.manifold.total_volume
        )

        if not np.isfinite(fraction):
            raise ValueError("Fraction effective non finie.")

        if fraction <= 0.0 or fraction > 1.0 + 1.0e-10:
            raise ValueError(
                f"Fraction effective hors domaine : {fraction}."
            )

        return float(np.clip(fraction, 0.0, 1.0))

    def renyi_entropy(
        self,
        reference_volume: Optional[float] = None,
    ) -> float:
        """
        Entropie de Rényi spatiale d'ordre 2 adimensionnelle :

            S_2* = ln(V_eff / V_0)

        V_0 vaut V_total par défaut.
        """

        v_zero = (
            self.manifold.total_volume
            if reference_volume is None
            else float(reference_volume)
        )

        if not np.isfinite(v_zero) or v_zero <= 0.0:
            raise ValueError(
                "Le volume de référence doit être strictement positif."
            )

        return float(
            np.log(self.effective_volume() / v_zero)
        )


# ============================================================
# 3. TRANSITIONS STOCHASTIQUES
# ============================================================

class StochasticTransition:
    """
    Noyau stochastique colonne-normalisé :

        K[m, j] = P(cible m | source j)

        sum_m K[m, j] = 1

    Dimensions :
        K in R^(N_cible x N_source)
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

        matrix = np.array(
            kernel,
            copy=True,
            dtype=np.float64,
        )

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

        self.K = _readonly_array(matrix)

    def _validate_source(
        self,
        source_state: StateDistribution,
    ) -> None:

        if source_state.manifold is not self.source_manifold:
            raise ValueError(
                "La distribution n'appartient pas à la variété source."
            )

    def pushforward(
        self,
        source_state: StateDistribution,
    ) -> np.ndarray:
        """Calcule p_cible = K @ p_source."""

        self._validate_source(source_state)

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
        Loi conjointe :

            p(j,m) = p_source(j) * K(m,j)

        Forme retournée : (N_source, N_target).
        """

        self._validate_source(source_state)

        joint = (
            source_state.p[:, None] * self.K.T
        )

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
        F_B(p,q) = sum_i sqrt(p_i q_i)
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

        fidelity = float(
            np.sum(np.sqrt(p * q))
        )

        if not np.isfinite(fidelity):
            raise ValueError(
                "Fidélité de Bhattacharyya non finie."
            )

        return float(np.clip(fidelity, 0.0, 1.0))

    @staticmethod
    def kullback_leibler(
        p_true: np.ndarray,
        p_predicted: np.ndarray,
        epsilon: float = LOG_EPSILON,
    ) -> float:
        """
        KL régularisée :

            q_eps = (q + epsilon) / sum(q + epsilon)

            D_KL(p || q_eps)
                = sum_{i:p_i>0} p_i ln(p_i/q_eps_i)

        La distribution cible lissée reste normalisée.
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

        q_smooth = q + epsilon
        q_smooth = q_smooth / np.sum(q_smooth)

        mask = p > 0.0

        divergence = float(
            np.sum(
                p[mask]
                * np.log(p[mask] / q_smooth[mask])
            )
        )

        if not np.isfinite(divergence):
            raise ValueError(
                "La divergence KL n'est pas finie."
            )

        if divergence < 0.0:
            if np.isclose(
                divergence,
                0.0,
                atol=1.0e-12,
                rtol=0.0,
            ):
                divergence = 0.0
            else:
                raise ValueError(
                    "La divergence KL calculée est négative."
                )

        return divergence


# ============================================================
# 4. MESURES CONJOINTES ET INFORMATION
# ============================================================

class JointManifoldMeasure:
    """Mesures calculées à partir de lois conjointes discrètes."""

    @staticmethod
    def effective_volume(
        source_manifold: DiscreteManifold,
        target_manifold: DiscreteManifold,
        joint_probability: np.ndarray,
    ) -> float:
        """
        V_eff(k x l) =
            1 / sum_jm[p_jm² / (Delta V_kj * Delta V_lm)]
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
            np.sum(
                (joint ** 2) / volume_products
            )
        )

        if not np.isfinite(denominator) or denominator <= 0.0:
            raise ValueError(
                "Dénominateur du volume conjoint invalide."
            )

        result = 1.0 / denominator

        if not np.isfinite(result) or result <= 0.0:
            raise ValueError(
                "Volume effectif conjoint invalide."
            )

        return float(result)

    @staticmethod
    def mutual_information(
        joint_probability: np.ndarray,
    ) -> tuple[float, float, float]:
        """
        Retourne :

            I(X;Y), H(X), H(Y)

        Les entropies sont exprimées en nats.
        """

        raw = np.asarray(
            joint_probability,
            dtype=np.float64,
        )

        if raw.ndim != 2:
            raise ValueError(
                "La loi conjointe doit être bidimensionnelle."
            )

        if raw.shape[0] == 0 or raw.shape[1] == 0:
            raise ValueError(
                "La loi conjointe ne peut pas être vide."
            )

        joint = _validate_joint_distribution(
            raw,
            expected_shape=(raw.shape[0], raw.shape[1]),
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

        valid = (
            mask_joint
            & (product_marginals > 0.0)
        )

        mutual_information = float(
            np.sum(
                joint[valid]
                * np.log(
                    joint[valid]
                    / product_marginals[valid]
                )
            )
        )

        if mutual_information < 0.0:
            if np.isclose(
                mutual_information,
                0.0,
                atol=1.0e-12,
                rtol=0.0,
            ):
                mutual_information = 0.0
            else:
                raise ValueError(
                    "L'information mutuelle calculée est négative."
                )

        return (
            mutual_information,
            entropy_x,
            entropy_y,
        )

    @staticmethod
    def pairwise_redundancy(
        mutual_information_value: float,
        target_entropy: float,
    ) -> float:
        """
        Redondance locale :

            R_(k -> l) = I(X_k;X_l) / H(X_l)

        Si H(X_l) est nul, la redondance n'est pas calculable :
        la convention numérique retourne zéro.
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

        if target_entropy <= ENTROPY_EPSILON:
            return 0.0

        redundancy = (
            mutual_information_value / target_entropy
        )

        if (
            redundancy < -1.0e-12
            or redundancy > 1.0 + 1.0e-12
        ):
            raise ValueError(
                f"Redondance hors domaine : {redundancy}."
            )

        return float(
            np.clip(redundancy, 0.0, 1.0)
        )

    @staticmethod
    def cumulative_markov_redundancies(
        pairwise_redundancies: Sequence[float],
    ) -> list[float]:
        """
        Pour une chaîne de Markov :

            X1 -> X2 -> ... -> XK

        I(X_l ; X_1,...,X_(l-1)) = I(X_l ; X_(l-1))

        sous l'hypothèse que la loi conjointe correspond réellement
        à cette chaîne de Markov.

        Retourne :
            [0, R_12, R_23, ..., R_(K-1,K)]

        Cette égalité n'est pas automatiquement valable pour des
        données observées arbitraires qui ne suivent pas cette chaîne.
        """

        redundancies = [0.0]

        for value in pairwise_redundancies:
            r = float(value)

            if not np.isfinite(r) or not 0.0 <= r <= 1.0:
                raise ValueError(
                    f"Redondance locale invalide : {r}."
                )

            redundancies.append(r)

        return redundancies

    @staticmethod
    def composite_index(
        effective_fractions: Sequence[float],
        redundancies: Sequence[float],
    ) -> float:
        """
        Indice composite adimensionnel :

            Phi = prod_k eta_k^(1 - R_k)

        Phi est un indicateur exploratoire associé au percepton.
        Il ne constitue pas encore une mesure géométrique globale
        ni une unité physique de l'étendue perceptive.
        """

        if len(effective_fractions) != len(redundancies):
            raise ValueError(
                "Les fractions et les redondances "
                "doivent avoir la même longueur."
            )

        if len(effective_fractions) == 0:
            raise ValueError(
                "Au moins une strate est nécessaire."
            )

        logarithm = 0.0

        for eta, redundancy in zip(
            effective_fractions,
            redundancies,
        ):

            eta = float(eta)
            redundancy = float(redundancy)

            if (
                not np.isfinite(eta)
                or not 0.0 < eta <= 1.0
            ):
                raise ValueError(
                    f"Fraction effective invalide : {eta}."
                )

            if (
                not np.isfinite(redundancy)
                or not 0.0 <= redundancy <= 1.0
            ):
                raise ValueError(
                    f"Redondance invalide : {redundancy}."
                )

            logarithm += (
                (1.0 - redundancy) * np.log(eta)
            )

        result = float(np.exp(logarithm))

        if not np.isfinite(result):
            raise ValueError(
                "L'indice composite n'est pas fini."
            )

        return result


# ============================================================
# 5. DÉMONSTRATION SYNTHÉTIQUE À CINQ STRATES
# ============================================================

@dataclass
class FiveLayerDemo:
    manifolds: list[DiscreteManifold]
    states_observed: list[StateDistribution]
    transitions: list[StochasticTransition]


def build_five_layer_demo() -> FiveLayerDemo:
    """
    Construit cinq strates synthétiques :

        1. physiologique
        2. magnétique
        3. configurationnelle
        4. probabiliste
        5. enfouissement

    Les distributions observées sont définies indépendamment
    des distributions prédites par transport.
    """

    # --------------------------------------------------------
    # Strate 1 : physiologique
    # --------------------------------------------------------

    coords_1 = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    spacings_1 = np.ones((4, 3))
    metrics_1 = np.array([
        np.eye(3) for _ in range(4)
    ])

    m1 = DiscreteManifold(
        "physiological",
        "mm3",
        coords_1,
        spacings_1,
        metrics_1,
    )

    s1 = StateDistribution(
        m1,
        np.array([0.40, 0.30, 0.20, 0.10]),
    )

    # --------------------------------------------------------
    # Strate 2 : magnétique
    # --------------------------------------------------------

    coords_2 = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [2.0, 1.0, 0.0],
    ])

    spacings_2 = np.array([
        [0.5, 0.5, 1.0],
        [0.5, 0.5, 1.0],
        [1.0, 1.0, 1.0],
    ])

    metrics_2 = np.array([
        np.diag([2.0, 2.0, 1.0])
        for _ in range(3)
    ])

    m2 = DiscreteManifold(
        "magnetic",
        "synthetic_mixed_unit",
        coords_2,
        spacings_2,
        metrics_2,
    )

    s2 = StateDistribution(
        m2,
        np.array([0.35, 0.40, 0.25]),
    )

    # --------------------------------------------------------
    # Strate 3 : configurationnelle
    # --------------------------------------------------------

    coords_3 = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])

    spacings_3 = np.ones((4, 2))
    metrics_3 = np.array([
        np.eye(2) for _ in range(4)
    ])

    m3 = DiscreteManifold(
        "configurational",
        "config_unit",
        coords_3,
        spacings_3,
        metrics_3,
    )

    s3 = StateDistribution(
        m3,
        np.array([0.30, 0.30, 0.20, 0.20]),
    )

    # --------------------------------------------------------
    # Strate 4 : probabiliste
    # --------------------------------------------------------

    coords_4 = np.array([
        [0.0],
        [0.5],
        [1.0],
    ])

    spacings_4 = np.ones((3, 1))
    metrics_4 = np.array([
        [[1.0]],
        [[1.0]],
        [[1.0]],
    ])

    m4 = DiscreteManifold(
        "probabilistic",
        "prob_unit",
        coords_4,
        spacings_4,
        metrics_4,
    )

    s4 = StateDistribution(
        m4,
        np.array([0.50, 0.30, 0.20]),
    )

    # --------------------------------------------------------
    # Strate 5 : enfouissement
    # --------------------------------------------------------

    coords_5 = np.array([
        [0.0],
        [1.0],
    ])

    spacings_5 = np.ones((2, 1))
    metrics_5 = np.array([
        [[1.0]],
        [[1.0]],
    ])

    m5 = DiscreteManifold(
        "embedding",
        "embed_unit",
        coords_5,
        spacings_5,
        metrics_5,
    )

    s5 = StateDistribution(
        m5,
        np.array([0.65, 0.35]),
    )

    # --------------------------------------------------------
    # Noyaux de transition
    # Colonnes = cellules sources
    # Lignes = cellules cibles
    # --------------------------------------------------------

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

    transitions = [
        StochasticTransition(
            m1, m2, kernel_12,
            "physiologique -> magnétique",
        ),
        StochasticTransition(
            m2, m3, kernel_23,
            "magnétique -> configurationnel",
        ),
        StochasticTransition(
            m3, m4, kernel_34,
            "configurationnel -> probabiliste",
        ),
        StochasticTransition(
            m4, m5, kernel_45,
            "probabiliste -> enfouissement",
        ),
    ]

    return FiveLayerDemo(
        manifolds=[m1, m2, m3, m4, m5],
        states_observed=[s1, s2, s3, s4, s5],
        transitions=transitions,
    )


# ============================================================
# 6. OUTILS DE TEST
# ============================================================

def _simple_manifold(
    number_of_cells: int,
    manifold_id: str,
) -> DiscreteManifold:

    if number_of_cells <= 0:
        raise ValueError(
            "number_of_cells doit être strictement positif."
        )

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
# 7. TESTS UNITAIRES
# ============================================================

class TestGeometryValidation(unittest.TestCase):

    def test_metric_must_be_spd(self):

        coordinates = np.array([[0.0, 0.0]])
        spacings = np.array([[1.0, 1.0]])

        indefinite = np.array([
            [[1.0, 0.0], [0.0, -1.0]]
        ])

        with self.assertRaises(ValueError):
            DiscreteManifold(
                "indefinite",
                "u2",
                coordinates,
                spacings,
                indefinite,
            )

        nonsymmetric = np.array([
            [[1.0, 0.5], [0.0, 1.0]]
        ])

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

        metric = np.array([
            [[4.0, 0.0], [0.0, 9.0]]
        ])

        manifold = DiscreteManifold(
            "valid",
            "u2",
            coordinates,
            spacings,
            metric,
        )

        # sqrt(det(g)) = 6
        # prod(Delta x) = 6
        # Delta V = 36

        self.assertAlmostEqual(
            manifold.delta_v[0],
            36.0,
        )

    def test_immutable_arrays(self):

        coords = np.array([[0.0, 0.0]])
        spacings = np.array([[1.0, 1.0]])
        metrics = np.array([
            [[1.0, 0.0], [0.0, 1.0]]
        ])

        manifold = DiscreteManifold(
            "immutable",
            "u2",
            coords,
            spacings,
            metrics,
        )

        with self.assertRaises(ValueError):
            manifold.coordinates[0, 0] = 10.0

        with self.assertRaises(ValueError):
            manifold.coordinates.flags.writeable = True

        with self.assertRaises(ValueError):
            manifold.delta_v[0] = 10.0

        # La modification des entrées originales ne doit pas agir
        # sur les données internes.

        coords[0, 0] = 99.0
        metrics[0, 0, 0] = 99.0

        self.assertEqual(
            manifold.coordinates[0, 0],
            0.0,
        )

        self.assertEqual(
            manifold.metrics[0, 0, 0],
            1.0,
        )


class TestProbabilityValidation(unittest.TestCase):

    def test_probability_vector(self):

        with self.assertRaises(ValueError):
            _validate_probability_vector(
                np.array([0.2, 0.2])
            )

        with self.assertRaises(ValueError):
            _validate_probability_vector(
                np.array([0.5, -0.5, 1.0])
            )

        with self.assertRaises(ValueError):
            _validate_probability_vector(
                np.array([0.5, np.nan])
            )


class TestIndependentRegime(unittest.TestCase):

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

        calculated = JointManifoldMeasure.effective_volume(
            manifold_a,
            manifold_b,
            joint,
        )

        expected = (
            state_a.effective_volume()
            * state_b.effective_volume()
        )

        self.assertTrue(
            np.isclose(
                calculated,
                expected,
                rtol=1.0e-12,
            )
        )

        mutual_info, _, entropy_target = (
            JointManifoldMeasure.mutual_information(joint)
        )

        redundancy = JointManifoldMeasure.pairwise_redundancy(
            mutual_info,
            entropy_target,
        )

        self.assertAlmostEqual(redundancy, 0.0)


class TestDeterministicRegime(unittest.TestCase):

    def test_deterministic_volume_and_redundancy(self):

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

        calculated = JointManifoldMeasure.effective_volume(
            manifold_a,
            manifold_b,
            joint,
        )

        expected = (
            state_a.effective_volume()
            * manifold_b.delta_v[0]
        )

        self.assertTrue(
            np.isclose(
                calculated,
                expected,
                rtol=1.0e-12,
            )
        )

        mutual_info, _, entropy_target = (
            JointManifoldMeasure.mutual_information(joint)
        )

        redundancy = JointManifoldMeasure.pairwise_redundancy(
            mutual_info,
            entropy_target,
        )

        self.assertAlmostEqual(redundancy, 1.0)


class TestDiffusiveRegime(unittest.TestCase):

    def test_direct_joint_effective_volume(self):

        manifold_a = _simple_manifold(3, "A")
        manifold_b = _simple_manifold(2, "B")

        state_a = StateDistribution(
            manifold_a,
            np.array([0.2, 0.5, 0.3]),
        )

        kernel = np.array([
            [0.7, 0.1, 0.3],
            [0.3, 0.9, 0.7],
        ])

        transition = StochasticTransition(
            manifold_a,
            manifold_b,
            kernel,
        )

        joint = transition.joint_distribution(state_a)

        expected = 1.0 / np.sum(
            (joint ** 2)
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
            np.isclose(
                calculated,
                expected,
                rtol=1.0e-12,
            )
        )

        self.assertGreater(calculated, 0.0)


class TestTransportAndInformation(unittest.TestCase):

    def test_transport_marginals_and_information(self):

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

        kernel = np.array([
            [0.7, 0.1, 0.3],
            [0.3, 0.9, 0.7],
        ])

        transition = StochasticTransition(
            manifold_a,
            manifold_b,
            kernel,
        )

        with self.assertRaises(ValueError):
            transition.K.flags.writeable = True

        with self.assertRaises(ValueError):
            transition.K[0, 0] = 0.0

        transferred = transition.pushforward(state_a)
        joint = transition.joint_distribution(state_a)

        self.assertTrue(
            np.allclose(
                np.sum(joint, axis=1),
                state_a.p,
                atol=1.0e-12,
            )
        )

        self.assertTrue(
            np.allclose(
                np.sum(joint, axis=0),
                transferred,
                atol=1.0e-12,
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

        self.assertGreaterEqual(divergence, 0.0)
        self.assertTrue(np.isfinite(divergence))

        mutual_info, entropy_x, entropy_y = (
            JointManifoldMeasure.mutual_information(joint)
        )

        self.assertGreaterEqual(mutual_info, 0.0)
        self.assertGreaterEqual(entropy_x, 0.0)
        self.assertGreaterEqual(entropy_y, 0.0)

        with self.assertRaises(ValueError):
            JointManifoldMeasure.mutual_information(
                np.array([0.5, 0.5])
            )

        with self.assertRaises(ValueError):
            JointManifoldMeasure.mutual_information(
                np.zeros((0, 2))
            )


class TestCompositeIndex(unittest.TestCase):

    def test_composite_index_properties(self):

        fractions = [0.8, 0.5, 0.4]

        phi_zero = JointManifoldMeasure.composite_index(
            fractions,
            [0.0, 0.0, 0.0],
        )

        self.assertTrue(
            np.isclose(
                phi_zero,
                0.8 * 0.5 * 0.4,
                rtol=1.0e-12,
            )
        )

        phi_redundant = JointManifoldMeasure.composite_index(
            fractions,
            [0.0, 0.0, 1.0],
        )

        self.assertTrue(
            np.isclose(
                phi_redundant,
                0.8 * 0.5,
                rtol=1.0e-12,
            )
        )

        self.assertGreater(phi_zero, 0.0)
        self.assertLessEqual(phi_zero, 1.0)

        with self.assertRaises(ValueError):
            JointManifoldMeasure.composite_index(
                [1.2],
                [0.0],
            )

        with self.assertRaises(ValueError):
            JointManifoldMeasure.composite_index(
                [0.5],
                [1.5],
            )

    def test_markov_redundancy_sequence(self):

        result = (
            JointManifoldMeasure.cumulative_markov_redundancies(
                [0.2, 0.4, 0.6, 0.8]
            )
        )

        self.assertEqual(
            result,
            [0.0, 0.2, 0.4, 0.6, 0.8],
        )


class TestFiveLayerDemo(unittest.TestCase):

    def test_complete_five_layer_structure(self):

        demo = build_five_layer_demo()

        self.assertEqual(len(demo.manifolds), 5)
        self.assertEqual(len(demo.states_observed), 5)
        self.assertEqual(len(demo.transitions), 4)

        for state, manifold in zip(
            demo.states_observed,
            demo.manifolds,
        ):

            self.assertIs(state.manifold, manifold)

            self.assertAlmostEqual(
                float(np.sum(state.p)),
                1.0,
            )

        for index, transition in enumerate(demo.transitions):

            self.assertIs(
                transition.source_manifold,
                demo.manifolds[index],
            )

            self.assertIs(
                transition.target_manifold,
                demo.manifolds[index + 1],
            )

    def test_independent_observations_differ_from_transport(self):

        demo = build_five_layer_demo()

        source_state = demo.states_observed[0]
        transition = demo.transitions[0]
        target_observed = demo.states_observed[1]

        predicted = transition.pushforward(source_state)

        fidelity = StochasticTransition.bhattacharyya_fidelity(
            target_observed.p,
            predicted,
        )

        # Le test vérifie que la démonstration permet une
        # comparaison indépendante, et non une identité forcée.
        self.assertLess(fidelity, 1.0)


# ============================================================
# 8. RAPPORT SYNTHÉTIQUE
# ============================================================

def print_five_layer_report() -> None:
    """Affiche le rapport de la démonstration synthétique."""

    demo = build_five_layer_demo()

    print("=" * 76)
    print("BIOFIELD MULTILAYER — RAPPORT SYNTHÉTIQUE")
    print("=" * 76)
    print("Statut : prototype mathématique exploratoire.")
    print("Données : synthétiques, non physiologiques.")
    print()

    effective_fractions = []
    pairwise_redundancies = []

    # --------------------------------------------------------
    # Volumes individuels
    # --------------------------------------------------------

    print("1. VOLUMES EFFECTIFS INDIVIDUELS")
    print("-" * 76)

    for index, (manifold, state) in enumerate(
        zip(demo.manifolds, demo.states_observed),
        start=1,
    ):

        v_eff = state.effective_volume()
        eta = state.effective_fraction()

        effective_fractions.append(eta)

        print(f"Strate {index} : {manifold.manifold_id}")
        print(f"  Cellules       : {manifold.num_cells}")
        print(f"  Unité déclarée : {manifold.unit}")
        print(f"  V_total        : {manifold.total_volume:.8g}")
        print(f"  V_effectif     : {v_eff:.8g}")
        print(f"  eta            : {eta:.8g}")
        print()

    # --------------------------------------------------------
    # Transitions et comparaison prédictive
    # --------------------------------------------------------

    print("2. TRANSITIONS ET COMPARAISON PRÉDICTIVE")
    print("-" * 76)

    current_state = demo.states_observed[0]

    for index, transition in enumerate(
        demo.transitions,
        start=1,
    ):

        target_observed = demo.states_observed[index]

        predicted = transition.pushforward(current_state)

        joint = transition.joint_distribution(current_state)

        joint_volume = JointManifoldMeasure.effective_volume(
            transition.source_manifold,
            transition.target_manifold,
            joint,
        )

        mutual_info, _, target_entropy = (
            JointManifoldMeasure.mutual_information(joint)
        )

        redundancy = JointManifoldMeasure.pairwise_redundancy(
            mutual_info,
            target_entropy,
        )

        pairwise_redundancies.append(redundancy)

        # Cohérence interne du transport
        fidelity_internal = (
            StochasticTransition.bhattacharyya_fidelity(
                predicted,
                predicted,
            )
        )

        kl_internal = StochasticTransition.kullback_leibler(
            predicted,
            predicted,
        )

        # Comparaison prédictive avec une distribution indépendante
        fidelity_predictive = (
            StochasticTransition.bhattacharyya_fidelity(
                target_observed.p,
                predicted,
            )
        )

        kl_predictive = StochasticTransition.kullback_leibler(
            target_observed.p,
            predicted,
        )

        print(
            f"Transition {index} : "
            f"{transition.source_manifold.manifold_id}"
            f" -> "
            f"{transition.target_manifold.manifold_id}"
        )

        print(
            f"  Volume effectif conjoint : "
            f"{joint_volume:.8g}"
        )

        print(
            f"  Information mutuelle     : "
            f"{mutual_info:.8g} nats"
        )

        print(
            f"  Redondance locale         : "
            f"{redundancy:.8g}"
        )

        print(
            f"  Cohérence interne         : "
            f"F_B={fidelity_internal:.6f}, "
            f"KL={kl_internal:.4e}"
        )

        print(
            f"  Comparaison prédictive    : "
            f"F_B={fidelity_predictive:.6f}, "
            f"KL={kl_predictive:.6g}"
        )

        print()

        # Chaîne de Markov ouverte :
        # la sortie transportée devient l'entrée suivante.
        current_state = StateDistribution(
            transition.target_manifold,
            predicted,
        )

    # --------------------------------------------------------
    # Indice composite
    # --------------------------------------------------------

    cumulative_redundancies = (
        JointManifoldMeasure.cumulative_markov_redundancies(
            pairwise_redundancies
        )
    )

    phi = JointManifoldMeasure.composite_index(
        effective_fractions,
        cumulative_redundancies,
    )

    print("3. INDICE COMPOSITE EXPLORATOIRE")
    print("-" * 76)

    print(
        "Fractions effectives :",
        [round(value, 6) for value in effective_fractions],
    )

    print(
        "Redondances :",
        [round(value, 6) for value in cumulative_redundancies],
    )

    print(f"Phi : {phi:.10g}")

    print()
    print("Interprétation :")
    print(
        "Phi est un indice adimensionnel construit à partir "
        "des fractions effectives et des redondances."
    )

    print(
        "Il dépend de l'ordre de la chaîne et des noyaux "
        "de transition retenus."
    )

    print(
        "Il ne constitue pas encore une unité physique "
        "ou une mesure géométrique globale du percepton."
    )

    print("=" * 76)


# ============================================================
# 9. EXÉCUTION AUTONOME
# ============================================================

if __name__ == "__main__":

    unittest.main(
        argv=["biofield_multilayer.py"],
        exit=False,
        verbosity=2,
    )

    print()

    print_five_layer_report()
PY
