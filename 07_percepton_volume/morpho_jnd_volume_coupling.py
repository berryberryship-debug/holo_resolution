#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
morpho_jnd_volume_coupling.py

Couplage entre :
    1. Une géométrie perceptive reconstruite depuis une matrice JND.
    2. Une dynamique morpho-expressive M_A(t) à retard continu.
    3. Une métrique dynamique g(t).
    4. Une densité volumique locale sqrt(det(g(t))).

Reconstruction :
    - MDS classique ;
    - contrôle du spectre ;
    - refus des dimensions absentes ;
    - aucune régularisation artificielle du rang.

Dynamique :
    dM/dt = -kappa * M(t) + gamma * M(t - tau) + u(t)

Intégration :
    - RK4 ;
    - interpolation cubique d'Hermite de l'historique retardé ;
    - condition de pas : dt <= tau lorsque tau > 0.

Géométrie :
    g(t) = g0 + alpha * M(t) M(t).T

La métrique reste définie positive lorsque g0 est définie positive
et alpha >= 0.

Important :
    sqrt(det(g)) est une densité volumique locale.
    Un volume total exige un domaine et une intégration spatiale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


# ============================================================================
# VALIDATION
# ============================================================================

_ATOL = 1e-9


def _finite_scalar(value: float, name: str) -> float:
    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} doit être fini.")

    return value


def _validate_vector(
    values: np.ndarray,
    dim: int,
    name: str,
) -> np.ndarray:

    array = np.asarray(values, dtype=float)

    if array.shape != (dim,):
        raise ValueError(
            f"{name} doit avoir la forme ({dim},), "
            f"forme reçue : {array.shape}."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contient des valeurs non finies.")

    return array.copy()


def _validate_metric(
    metric: np.ndarray,
    dim: int | None = None,
) -> np.ndarray:

    metric = np.asarray(metric, dtype=float)

    if metric.ndim != 2 or metric.shape[0] != metric.shape[1]:
        raise ValueError("La métrique doit être une matrice carrée.")

    if dim is not None and metric.shape != (dim, dim):
        raise ValueError("Dimension incorrecte de la métrique.")

    if not np.all(np.isfinite(metric)):
        raise ValueError("La métrique contient des valeurs non finies.")

    if not np.allclose(metric, metric.T, atol=_ATOL, rtol=0.0):
        raise ValueError("La métrique doit être symétrique.")

    metric = 0.5 * (metric + metric.T)

    try:
        np.linalg.cholesky(metric)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "La métrique doit être strictement définie positive."
        ) from exc

    return metric


# ============================================================================
# RECONSTRUCTION JND PAR MDS CLASSIQUE
# ============================================================================

@dataclass
class JNDMetricReconstruction:
    coordinates: np.ndarray
    base_metric: np.ndarray
    eigenvalues: np.ndarray
    effective_rank: int


def reconstruct_jnd_metric(
    jnd_matrix: np.ndarray,
    embedding_dim: int | None = None,
    rank_tolerance: float = 1e-10,
    negative_eigenvalue_tolerance: float = 1e-8,
) -> JNDMetricReconstruction:
    """
    Reconstruit une métrique candidate à partir des dissimilarités JND.

    Entrée :
        jnd_matrix : matrice carrée de dissimilarités.

    Étapes :
        1. Validation des distances.
        2. Double centrage.
        3. Diagonalisation spectrale.
        4. Détermination du rang positif effectif.
        5. Reconstruction des coordonnées MDS.
        6. Construction de la métrique candidate.

    Matrice de Gram :

        B = -1/2 H D² H

    où H = I - 11.T/n.

    Coordonnées :

        X = V_d diag(sqrt(lambda_d))

    Métrique candidate :

        g0 = X.T X / (n - 1)

    Les valeurs propres négatives significatives sont refusées :
    elles indiquent que la matrice ne possède pas une représentation
    euclidienne compatible avec le MDS classique retenu ici.

    Aucune dimension n'est créée pour remplacer une valeur propre
    négative ou nulle.
    """

    D = np.asarray(jnd_matrix, dtype=float)

    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("La matrice JND doit être carrée.")

    n = D.shape[0]

    if n < 2:
        raise ValueError("La matrice JND doit contenir au moins deux objets.")

    if not np.all(np.isfinite(D)):
        raise ValueError("La matrice JND contient des valeurs non finies.")

    if not np.allclose(D, D.T, atol=_ATOL, rtol=0.0):
        raise ValueError("La matrice JND doit être symétrique.")

    D = 0.5 * (D + D.T)

    if not np.allclose(np.diag(D), 0.0, atol=_ATOL, rtol=0.0):
        raise ValueError("La diagonale de la matrice JND doit être nulle.")

    if np.any(D < -_ATOL):
        raise ValueError("Les dissimilarités JND doivent être non négatives.")

    D = np.maximum(D, 0.0)
    np.fill_diagonal(D, 0.0)

    rank_tolerance = _finite_scalar(rank_tolerance, "rank_tolerance")
    negative_eigenvalue_tolerance = _finite_scalar(
        negative_eigenvalue_tolerance,
        "negative_eigenvalue_tolerance",
    )

    if rank_tolerance <= 0.0:
        raise ValueError("rank_tolerance doit être strictement positif.")

    if negative_eigenvalue_tolerance < 0.0:
        raise ValueError(
            "negative_eigenvalue_tolerance doit être positif ou nul."
        )

    # Double centrage.
    identity = np.eye(n)
    ones = np.ones((n, n)) / n
    H = identity - ones

    B = -0.5 * H @ (D ** 2) @ H
    B = 0.5 * (B + B.T)

    eigenvalues, eigenvectors = np.linalg.eigh(B)

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    scale = float(np.max(np.abs(eigenvalues)))

    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            "La matrice JND ne fournit aucune dimension géométrique "
            "positive exploitable."
        )

    spectral_threshold = rank_tolerance * scale
    negative_threshold = negative_eigenvalue_tolerance * scale

    # Refus des composantes négatives significatives.
    if float(np.min(eigenvalues)) < -negative_threshold:
        raise ValueError(
            "La matrice JND est non euclidienne selon le MDS classique : "
            f"valeur propre minimale = {np.min(eigenvalues):.6e}. "
            "Une autre géométrie ou une méthode adaptée aux distances "
            "non euclidiennes serait nécessaire."
        )

    positive_indices = np.flatnonzero(
        eigenvalues > spectral_threshold
    )

    effective_rank = int(positive_indices.size)

    if effective_rank == 0:
        raise ValueError("Le rang positif effectif est nul.")

    if embedding_dim is None:
        embedding_dim = effective_rank

    if (
        isinstance(embedding_dim, bool)
        or not isinstance(embedding_dim, (int, np.integer))
    ):
        raise ValueError("embedding_dim doit être un entier.")

    if embedding_dim < 1:
        raise ValueError("embedding_dim doit être supérieur ou égal à 1.")

    if embedding_dim > effective_rank:
        raise ValueError(
            f"Dimension demandée : {embedding_dim}. "
            f"Rang positif effectif disponible : {effective_rank}. "
            "Aucune dimension artificielle ne sera ajoutée."
        )

    selected_values = eigenvalues[:embedding_dim]
    selected_vectors = eigenvectors[:, :embedding_dim]

    coordinates = (
        selected_vectors * np.sqrt(selected_values)[np.newaxis, :]
    )

    base_metric = (
        coordinates.T @ coordinates
    ) / (n - 1)

    base_metric = 0.5 * (base_metric + base_metric.T)

    base_metric = _validate_metric(
        base_metric,
        dim=embedding_dim,
    )

    return JNDMetricReconstruction(
        coordinates=coordinates,
        base_metric=base_metric,
        eigenvalues=eigenvalues.copy(),
        effective_rank=effective_rank,
    )


# ============================================================================
# DENSITE VOLUMIQUE LOCALE
# ============================================================================

def metric_volume_density(metric: np.ndarray) -> float:
    """
    Calcule la densité volumique locale :

        rho_V = sqrt(det(g))

    Utilise slogdet afin de limiter les problèmes numériques
    liés au calcul direct du déterminant.
    """

    metric = _validate_metric(metric)

    sign, log_determinant = np.linalg.slogdet(metric)

    if sign <= 0.0:
        raise ValueError(
            "Le déterminant de la métrique doit être strictement positif."
        )

    density = float(np.exp(0.5 * log_determinant))

    if not np.isfinite(density):
        raise FloatingPointError(
            "La densité volumique n'est pas représentable numériquement."
        )

    return density


# ============================================================================
# RESULTAT DE SIMULATION
# ============================================================================

@dataclass
class MorphoSimulationResult:
    times: np.ndarray
    morph_states: np.ndarray
    metrics: np.ndarray
    volume_densities: np.ndarray


# ============================================================================
# COUPLAGE MORPHO-JND
# ============================================================================

class MorphoJNDVolumeCoupling:
    """
    Couplage dynamique morpho-expressif / géométrie perceptive.

    Dynamique :

        dM/dt = -kappa * M(t)
                + gamma * M(t - tau)
                + u(t)

    Géométrie :

        g(t) = g0 + alpha * M(t) M(t).T

    Paramètres :
        jnd_matrix :
            Matrice des dissimilarités différentielles.

        embedding_dim :
            Dimension géométrique demandée.
            Si None, utilise le rang positif effectif.

        decay_rate :
            Coefficient de relaxation morpho-expressive.

        delayed_gain :
            Intensité du couplage retardé.

        delay_time :
            Retard temporel tau.

        metric_coupling :
            Intensité du couplage entre M et g.
            Doit être positif ou nul.

    La positivité de g est garantie structurellement par
    la positivité de g0 et du terme alpha * M M.T.
    """

    def __init__(
        self,
        jnd_matrix: np.ndarray,
        embedding_dim: int | None = None,
        decay_rate: float = 1.0,
        delayed_gain: float = 0.25,
        delay_time: float = 0.2,
        metric_coupling: float = 0.5,
        rank_tolerance: float = 1e-10,
        negative_eigenvalue_tolerance: float = 1e-8,
    ) -> None:

        decay_rate = _finite_scalar(decay_rate, "decay_rate")
        delayed_gain = _finite_scalar(delayed_gain, "delayed_gain")
        delay_time = _finite_scalar(delay_time, "delay_time")
        metric_coupling = _finite_scalar(
            metric_coupling,
            "metric_coupling",
        )

        if decay_rate < 0.0:
            raise ValueError("decay_rate doit être positif ou nul.")

        if delay_time < 0.0:
            raise ValueError("delay_time doit être positif ou nul.")

        if metric_coupling < 0.0:
            raise ValueError("metric_coupling doit être positif ou nul.")

        self.decay_rate = decay_rate
        self.delayed_gain = delayed_gain
        self.delay_time = delay_time
        self.metric_coupling = metric_coupling

        self.reconstruction = reconstruct_jnd_metric(
            jnd_matrix=jnd_matrix,
            embedding_dim=embedding_dim,
            rank_tolerance=rank_tolerance,
            negative_eigenvalue_tolerance=(
                negative_eigenvalue_tolerance
            ),
        )

        self.coordinates = self.reconstruction.coordinates.copy()
        self.base_metric = self.reconstruction.base_metric.copy()
        self.eigenvalues = self.reconstruction.eigenvalues.copy()
        self.effective_rank = self.reconstruction.effective_rank

        self.dim = self.base_metric.shape[0]

    # ------------------------------------------------------------------------
    # GEOMETRIE
    # ------------------------------------------------------------------------

    def compute_metric(
        self,
        morph_state: np.ndarray,
    ) -> np.ndarray:
        """
        Construit la métrique dynamique :

            g = g0 + alpha * M M.T

        Le terme ajouté est semi-défini positif.
        """

        M = _validate_vector(
            morph_state,
            self.dim,
            "morph_state",
        )

        metric = (
            self.base_metric
            + self.metric_coupling * np.outer(M, M)
        )

        metric = 0.5 * (metric + metric.T)

        # Contrôle de la positivité sans projection spectrale.
        try:
            np.linalg.cholesky(metric)
        except np.linalg.LinAlgError as exc:
            raise FloatingPointError(
                "La métrique dynamique a perdu sa positivité définie."
            ) from exc

        return metric

    def compute_volume_density(
        self,
        morph_state: np.ndarray,
    ) -> float:

        metric = self.compute_metric(morph_state)

        return metric_volume_density(metric)

    # ------------------------------------------------------------------------
    # FORCAGE
    # ------------------------------------------------------------------------

    def _forcing_value(
        self,
        forcing: Callable[[float], np.ndarray] | np.ndarray | None,
        time: float,
    ) -> np.ndarray:

        if forcing is None:
            return np.zeros(self.dim, dtype=float)

        if callable(forcing):
            value = forcing(float(time))
        else:
            value = forcing

        return _validate_vector(
            value,
            self.dim,
            "forcing",
        )

    # ------------------------------------------------------------------------
    # HISTORIQUE RETARDE
    # ------------------------------------------------------------------------

    def _delayed_value(
        self,
        query_time: float,
        initial_time: float,
        initial_state: np.ndarray,
        history_function: Callable[[float], np.ndarray] | None,
        stored_times: list[float],
        stored_states: list[np.ndarray],
        stored_derivatives: list[np.ndarray],
    ) -> np.ndarray:
        """
        Évalue M(query_time).

        Avant initial_time :
            utilise history_function si elle existe ;
            sinon prolonge l'état initial comme historique constant.

        Après initial_time :
            utilise une interpolation cubique d'Hermite fondée
            sur les états et les dérivées stockés aux extrémités.

        Les dérivées stockées sont les dérivées de la dynamique
        évaluées aux dates acceptées par l'intégrateur.
        """

        if query_time < initial_time:

            if history_function is None:
                return initial_state.copy()

            historical_state = history_function(float(query_time))

            return _validate_vector(
                historical_state,
                self.dim,
                "history(query_time)",
            )

        if not (
            len(stored_times)
            == len(stored_states)
            == len(stored_derivatives)
        ):
            raise RuntimeError(
                "L'historique des états et des dérivées est incohérent."
            )

        times_array = np.asarray(stored_times, dtype=float)
        states_array = np.asarray(stored_states, dtype=float)
        derivatives_array = np.asarray(stored_derivatives, dtype=float)

        if times_array.ndim != 1 or times_array.size < 1:
            raise RuntimeError("Historique temporel invalide.")

        expected_shape = (times_array.size, self.dim)

        if states_array.shape != expected_shape:
            raise RuntimeError("Forme invalide des états historiques.")

        if derivatives_array.shape != expected_shape:
            raise RuntimeError("Forme invalide des dérivées historiques.")

        if not np.all(np.isfinite(times_array)):
            raise RuntimeError("Dates historiques non finies.")

        if not np.all(np.diff(times_array) > 0.0):
            raise RuntimeError("Les dates historiques ne sont pas croissantes.")

        if not np.all(np.isfinite(states_array)):
            raise RuntimeError("États historiques non finis.")

        if not np.all(np.isfinite(derivatives_array)):
            raise RuntimeError("Dérivées historiques non finies.")

        last_time = float(times_array[-1])
        tolerance = 1e-10 * max(1.0, abs(last_time))

        if query_time > last_time + tolerance:
            raise RuntimeError(
                "La demande retardée nécessite une valeur future "
                "non disponible. Réduire le pas temporel."
            )

        query_time = min(float(query_time), last_time)

        if query_time <= times_array[0]:
            return states_array[0].copy()

        if query_time >= times_array[-1]:
            return states_array[-1].copy()

        upper_index = int(
            np.searchsorted(times_array, query_time, side="right")
        )

        lower_index = upper_index - 1

        t0 = float(times_array[lower_index])
        t1 = float(times_array[upper_index])
        interval = t1 - t0

        if interval <= 0.0:
            raise RuntimeError("Historique temporel invalide.")

        y0 = states_array[lower_index]
        y1 = states_array[upper_index]

        d0 = derivatives_array[lower_index]
        d1 = derivatives_array[upper_index]

        s = (query_time - t0) / interval
        s2 = s * s
        s3 = s2 * s

        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2

        return (
            h00 * y0
            + h10 * interval * d0
            + h01 * y1
            + h11 * interval * d1
        )

    # INTEGRATION RK4 AVEC RETARD
    # ------------------------------------------------------------------------

    def simulate(
        self,
        times: np.ndarray,
        initial_state: np.ndarray,
        forcing: Callable[[float], np.ndarray] | np.ndarray | None = None,
        history: Callable[[float], np.ndarray] | None = None,
    ) -> MorphoSimulationResult:
        """
        Intègre la dynamique retardée par RK4.
        L'historique calculé est interpolé par Hermite cubique.

        Lorsque tau > 0, impose :

            dt <= tau

        Cette condition garantit que les évaluations retardées
        des étapes intermédiaires RK4 se situent dans le passé
        déjà calculé ou dans l'historique initial.

        Lorsque tau = 0, le terme retardé devient le terme instantané.
        """

        times = np.asarray(times, dtype=float)

        if times.ndim != 1 or times.size < 2:
            raise ValueError(
                "times doit être un vecteur contenant au moins deux dates."
            )

        if not np.all(np.isfinite(times)):
            raise ValueError("times contient des valeurs non finies.")

        increments = np.diff(times)

        if np.any(increments <= 0.0):
            raise ValueError(
                "Les dates doivent être strictement croissantes."
            )

        initial_state = _validate_vector(
            initial_state,
            self.dim,
            "initial_state",
        )

        if history is not None and not callable(history):
            raise ValueError("history doit être une fonction ou None.")

        if forcing is not None and not callable(forcing):
            forcing = _validate_vector(
                forcing,
                self.dim,
                "forcing",
            )

        # Condition de méthode des pas pour le retard continu.
        if self.delay_time > 0.0:

            tolerance = 1e-12 * max(1.0, self.delay_time)

            if np.any(increments > self.delay_time + tolerance):
                raise ValueError(
                    "Avec un retard positif, chaque pas temporel doit "
                    "satisfaire dt <= delay_time. "
                    "Réduire l'espacement des dates."
                )

        initial_time = float(times[0])

        stored_times = [initial_time]
        stored_states = [initial_state.copy()]

        def derivative(
            time: float,
            state: np.ndarray,
            delayed_state: np.ndarray,
        ) -> np.ndarray:

            input_value = self._forcing_value(
                forcing,
                time,
            )

            return (
                -self.decay_rate * state
                + self.delayed_gain * delayed_state
                + input_value
            )

        if self.delay_time > 0.0 and history is not None:
            initial_delayed = _validate_vector(
                history(initial_time - self.delay_time),
                self.dim,
                "history(initial_time - delay_time)",
            )
        else:
            initial_delayed = initial_state.copy()

        initial_derivative = derivative(
            initial_time,
            initial_state,
            initial_delayed,
        )

        if not np.all(np.isfinite(initial_derivative)):
            raise FloatingPointError(
                "Dérivée initiale non finie."
            )

        stored_derivatives = [initial_derivative.copy()]

        for index in range(times.size - 1):

            t = float(times[index])
            h = float(times[index + 1] - times[index])

            y = stored_states[-1]

            def delayed_at(stage_time: float, stage_state: np.ndarray):
                if self.delay_time == 0.0:
                    return stage_state.copy()

                query_time = stage_time - self.delay_time

                return self._delayed_value(
                    query_time=query_time,
                    initial_time=initial_time,
                    initial_state=initial_state,
                    history_function=history,
                    stored_times=stored_times,
                    stored_states=stored_states,
                    stored_derivatives=stored_derivatives,
                )

            # Étape 1.
            delay_1 = delayed_at(t, y)

            k1 = derivative(
                t,
                y,
                delay_1,
            )

            # Étape 2.
            stage_2 = y + 0.5 * h * k1

            delay_2 = delayed_at(
                t + 0.5 * h,
                stage_2,
            )

            k2 = derivative(
                t + 0.5 * h,
                stage_2,
                delay_2,
            )

            # Étape 3.
            stage_3 = y + 0.5 * h * k2

            delay_3 = delayed_at(
                t + 0.5 * h,
                stage_3,
            )

            k3 = derivative(
                t + 0.5 * h,
                stage_3,
                delay_3,
            )

            # Étape 4.
            stage_4 = y + h * k3

            delay_4 = delayed_at(
                t + h,
                stage_4,
            )

            k4 = derivative(
                t + h,
                stage_4,
                delay_4,
            )

            next_state = y + (h / 6.0) * (
                k1 + 2.0 * k2 + 2.0 * k3 + k4
            )

            if not np.all(np.isfinite(next_state)):
                raise FloatingPointError(
                    f"État morpho-expressif non fini à t={t + h}."
                )

            next_time = float(times[index + 1])

            if self.delay_time == 0.0:
                next_delayed = next_state.copy()
            else:
                # delay_4 correspond exactement à M(next_time - tau).
                next_delayed = delay_4

            next_derivative = derivative(
                next_time,
                next_state,
                next_delayed,
            )

            if not np.all(np.isfinite(next_derivative)):
                raise FloatingPointError(
                    f"Dérivée non finie à t={next_time}."
                )

            stored_times.append(next_time)
            stored_states.append(next_state.copy())
            stored_derivatives.append(next_derivative.copy())

        morph_states = np.asarray(stored_states, dtype=float)

        metrics = np.asarray(
            [
                self.compute_metric(state)
                for state in morph_states
            ],
            dtype=float,
        )

        volume_densities = np.asarray(
            [
                metric_volume_density(metric)
                for metric in metrics
            ],
            dtype=float,
        )

        return MorphoSimulationResult(
            times=times.copy(),
            morph_states=morph_states,
            metrics=metrics,
            volume_densities=volume_densities,
        )


# ============================================================================
# EXECUTION DIRECTE : DEMONSTRATION NUMERIQUE
# ============================================================================

if __name__ == "__main__":

    # Quatre points euclidiens dans un plan.
    points = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ]
    )

    differences = points[:, np.newaxis, :] - points[np.newaxis, :, :]

    jnd = np.linalg.norm(differences, axis=2)

    model = MorphoJNDVolumeCoupling(
        jnd_matrix=jnd,
        embedding_dim=2,
        decay_rate=0.8,
        delayed_gain=0.2,
        delay_time=0.1,
        metric_coupling=0.5,
    )

    times = np.linspace(0.0, 2.0, 201)

    initial_state = np.array([0.5, -0.25])

    result = model.simulate(
        times=times,
        initial_state=initial_state,
    )

    print("Morpho-JND — Couplage géométrique")
    print("----------------------------------")
    print(f"Rang positif effectif : {model.effective_rank}")
    print(f"Dimension retenue : {model.dim}")
    print(f"Nombre de dates : {len(result.times)}")
    print(f"Forme des états : {result.morph_states.shape}")
    print(f"Forme des métriques : {result.metrics.shape}")
    print(
        "Densité initiale : "
        f"{result.volume_densities[0]:.10f}"
    )
    print(
        "Densité finale : "
        f"{result.volume_densities[-1]:.10f}"
    )

    print(
        "Métriques définies positives :",
        all(
            np.all(np.linalg.eigvalsh(metric) > 0.0)
            for metric in result.metrics
        ),
    )
