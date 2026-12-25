#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HOLO-RESOLUTION — SCRIPT MAÎTRE V7.4
Audit de robustesse du modèle nul de Haar pour la paire R-H.

Auteur : Xioranne Lessard
Projet : Axiomes Base Labs

Objectifs :
1. Reproduire les diagnostics opératoriels de base (R, G, H).
2. Vérifier l'identité spectrale du commutateur.
3. Tester rotation relative isospectrale et perturbation additive (borne de Weyl).
4. Estimer le modèle nul de Haar avec 10 000 orientations pour R-H.
5. Répéter le diagnostic R-H sur des réalisations indépendantes afin de
   distinguer une configuration singulière d'un effet récurrent de construction.

Portée : audit mathématique et numérique. Aucune mesure directe de conscience
ou de phénoménologie n'est produite.

Dépendances : numpy, matplotlib.
Exécution : python ./holo_resolution_v7.py
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# PARAMÈTRES REPRODUCTIBLES
# -----------------------------------------------------------------------------

SCRIPT_VERSION = "7.4-haar-robustness"
SEED = 20261215
N = 20
N_ENSEMBLES = 100
N_EPS = 41
EPS_MAX = 1.0
N_HAAR_PRIMARY_RH = 10_000
N_HAAR_OTHER_PAIRS = 1_000
N_HAAR_PER_REPLICATION = 500
NUMERICAL_TOL = 1.0e-9

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "holo_resolution_results"
OUTDIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# CONSTRUCTION DES COUCHES
# -----------------------------------------------------------------------------

def symmetrize(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def generate_layers(rng: np.random.Generator, n: int = N) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construit R (adjacence), G (Gram PSD de rang <= 2), H (MDS indéfini)."""
    # R : graphe non orienté simple, sans boucle.
    upper = np.triu(rng.random((n, n)) < 0.34, k=1).astype(float)
    R = upper + upper.T

    # G : matrice de Gram issue de points euclidiens en 2D.
    points = rng.normal(loc=0.0, scale=1.2, size=(n, 2))
    points = points - points.mean(axis=0, keepdims=True)
    G = points @ points.T
    G = symmetrize(G)

    # H : double centrage d'une dissimilarité symétrique aléatoire.
    raw = rng.uniform(0.05, 1.0, size=(n, n))
    D = symmetrize(raw)
    np.fill_diagonal(D, 0.0)
    J = np.eye(n) - np.ones((n, n)) / n
    H = -0.5 * J @ (D ** 2) @ J
    H = symmetrize(H)
    return R, G, H


# -----------------------------------------------------------------------------
# OUTILS OPÉRATORIELS
# -----------------------------------------------------------------------------

def commutator(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A @ B - B @ A


def compatibility_index(A: np.ndarray, B: np.ndarray) -> float:
    """Indice normalisé : ||[A,B]||_F / (||A||_F ||B||_F)."""
    denom = np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro")
    if denom <= np.finfo(float).tiny:
        return 0.0
    return float(np.linalg.norm(commutator(A, B), "fro") / denom)


def commutator_identity_residual(A: np.ndarray, B: np.ndarray) -> float:
    """Résidu relatif de l'identité spectrale dans la base propre de A."""
    eigvals, U = np.linalg.eigh(symmetrize(A))
    B_eig = U.T @ B @ U
    lhs = float(np.linalg.norm(commutator(A, B), "fro") ** 2)
    differences = eigvals[:, None] - eigvals[None, :]
    rhs = float(np.sum((differences ** 2) * (np.abs(B_eig) ** 2)))
    scale = max(abs(lhs), abs(rhs), np.finfo(float).tiny)
    return abs(lhs - rhs) / scale


def spectrum_summary(A: np.ndarray) -> dict[str, float | int]:
    vals = np.linalg.eigvalsh(symmetrize(A))
    abs_mass = float(np.sum(np.abs(vals)))
    neg_mass = float(np.sum(np.abs(vals[vals < 0.0])))
    threshold = max(float(np.max(np.abs(vals))) * 1.0e-10, 1.0e-12)
    rank = int(np.count_nonzero(np.abs(vals) > threshold))
    return {
        "lambda_min": float(vals[0]),
        "lambda_max": float(vals[-1]),
        "negative_spectral_mass_fraction": neg_mass / abs_mass if abs_mass else 0.0,
        "numerical_rank": rank,
        "trace": float(np.trace(A)),
        "frobenius_norm": float(np.linalg.norm(A, "fro")),
    }


def orthogonal_exponential(K: np.ndarray, epsilon: float) -> np.ndarray:
    """Calcule exp(epsilon K) pour K réel antisymétrique via iK hermitienne."""
    K = 0.5 * (K - K.T)
    H = 1j * K
    eigenvalues, V = np.linalg.eigh(H)
    phases = np.exp(-1j * epsilon * eigenvalues)
    U_complex = (V * phases[None, :]) @ V.conj().T
    U = np.real_if_close(U_complex, tol=1000).real
    return U


def random_haar_orthogonal_batch(rng: np.random.Generator, count: int, n: int) -> np.ndarray:
    """Échantillons Haar sur O(n), par QR de matrices gaussiennes."""
    Z = rng.normal(size=(count, n, n))
    Q, R = np.linalg.qr(Z)
    signs = np.sign(np.diagonal(R, axis1=1, axis2=2))
    signs[signs == 0.0] = 1.0
    Q = Q * signs[:, None, :]
    return Q


def haar_compatibility_samples(
    A: np.ndarray,
    B: np.ndarray,
    rng: np.random.Generator,
    count: int,
    batch_size: int = 500,
) -> np.ndarray:
    """Distribution de C(A,QBQ^T), avec spectres de A et B fixes."""
    n = A.shape[0]
    output = np.empty(count, dtype=float)
    norm_A = np.linalg.norm(A, "fro")
    norm_B = np.linalg.norm(B, "fro")
    denom = norm_A * norm_B
    if denom <= np.finfo(float).tiny:
        return np.zeros(count, dtype=float)

    cursor = 0
    while cursor < count:
        m = min(batch_size, count - cursor)
        Q = random_haar_orthogonal_batch(rng, m, n)
        QB = Q @ B
        B_rot = QB @ np.swapaxes(Q, 1, 2)
        AB = A[None, :, :] @ B_rot
        BA = B_rot @ A[None, :, :]
        C = AB - BA
        output[cursor:cursor + m] = np.linalg.norm(C, axis=(1, 2)) / denom
        cursor += m
    return output


def centered_orthogonal_basis(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Retourne u=1/sqrt(n) et une base orthonormale de u_perp."""
    u = np.ones(n, dtype=float) / np.sqrt(n)
    q_basis, _ = np.linalg.qr(np.column_stack((u, np.eye(n))), mode="reduced")
    return u, q_basis[:, 1:]


def haar_orthogonal_fixing_mean_batch(
    rng: np.random.Generator,
    count: int,
    n: int,
    u: np.ndarray | None = None,
    U_perp: np.ndarray | None = None,
) -> np.ndarray:
    """Échantillonne Haar dans le sous-groupe O(n) qui fixe u=1/sqrt(n)."""
    if u is None or U_perp is None:
        u, U_perp = centered_orthogonal_basis(n)
    Q_small = random_haar_orthogonal_batch(rng, count, n - 1)
    UQ = U_perp[None, :, :] @ Q_small
    Q = np.outer(u, u)[None, :, :] + UQ @ U_perp.T
    return Q


def haar_centered_compatibility_samples(
    A: np.ndarray,
    B: np.ndarray,
    rng: np.random.Generator,
    count: int,
    batch_size: int = 500,
) -> np.ndarray:
    """Nul conditionnel : rotations Haar qui conservent le mode moyen de H."""
    n = A.shape[0]
    u, U_perp = centered_orthogonal_basis(n)
    denom = np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro")
    if denom <= np.finfo(float).tiny:
        return np.zeros(count, dtype=float)
    output = np.empty(count, dtype=float)
    cursor = 0
    while cursor < count:
        m = min(batch_size, count - cursor)
        Q = haar_orthogonal_fixing_mean_batch(rng, m, n, u, U_perp)
        B_rot = (Q @ B) @ np.swapaxes(Q, 1, 2)
        C = A[None, :, :] @ B_rot - B_rot @ A[None, :, :]
        output[cursor:cursor + m] = np.linalg.norm(C, axis=(1, 2)) / denom
        cursor += m
    return output


def empirical_tail_statistics(observed: float, samples: np.ndarray) -> dict[str, float | int]:
    """Queues empiriques avec correction +1 et estimation de l'incertitude MC."""
    n = int(samples.size)
    lower_count = int(np.count_nonzero(samples <= observed))
    upper_count = int(np.count_nonzero(samples >= observed))
    p_lower = (lower_count + 1) / (n + 1)
    p_upper = (upper_count + 1) / (n + 1)
    p_two = min(1.0, 2.0 * min(p_lower, p_upper))
    percentile = 100.0 * p_lower
    mcse_lower = math.sqrt(p_lower * (1.0 - p_lower) / (n + 1))
    return {
        "n": n,
        "observed": float(observed),
        "mean": float(np.mean(samples)),
        "median": float(np.median(samples)),
        "std": float(np.std(samples, ddof=1)) if n > 1 else 0.0,
        "q05": float(np.quantile(samples, 0.05)),
        "q25": float(np.quantile(samples, 0.25)),
        "q75": float(np.quantile(samples, 0.75)),
        "q95": float(np.quantile(samples, 0.95)),
        "percentile": float(percentile),
        "lower_count": lower_count,
        "upper_count": upper_count,
        "p_lower_plus_one": float(p_lower),
        "p_upper_plus_one": float(p_upper),
        "p_two_sided_min_tail": float(p_two),
        "mc_standard_error_lower": float(mcse_lower),
        "resolution_floor_one_sided": float(1.0 / (n + 1)),
    }


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials <= 0:
        return 0.0, 1.0
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denom
    half = z * math.sqrt((p * (1.0 - p) / trials) + (z * z / (4.0 * trials * trials))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


# -----------------------------------------------------------------------------
# EXPÉRIENCES ROTATION ET PERTURBATION ADDITIVE
# -----------------------------------------------------------------------------

def normalize_antisymmetric(K: np.ndarray) -> np.ndarray:
    K = 0.5 * (K - K.T)
    # Contrôle d'échelle : rayon spectral de iK égal à 1.
    eig = np.linalg.eigvalsh(1j * K)
    scale = float(np.max(np.abs(eig)))
    return K / scale if scale > 1.0e-14 else K


def normalize_symmetric(V: np.ndarray) -> np.ndarray:
    V = symmetrize(V)
    scale = float(np.linalg.norm(V, ord=2))
    return V / scale if scale > 1.0e-14 else V


def run_ensemble_experiments() -> dict[str, Any]:
    epsilons = np.linspace(0.0, EPS_MAX, N_EPS)
    rotation_rg = np.zeros((N_ENSEMBLES, N_EPS), dtype=float)
    rotation_gh = np.zeros((N_ENSEMBLES, N_EPS), dtype=float)
    rotation_spec = np.zeros((N_ENSEMBLES, N_EPS), dtype=float)
    rotation_orth = np.zeros((N_ENSEMBLES, N_EPS), dtype=float)
    rotation_rh_drift = np.zeros((N_ENSEMBLES, N_EPS), dtype=float)

    additive_rg = np.zeros((N_ENSEMBLES, N_EPS), dtype=float)
    additive_gh = np.zeros((N_ENSEMBLES, N_EPS), dtype=float)
    additive_spec = np.zeros((N_ENSEMBLES, N_EPS), dtype=float)
    weyl_violations = 0
    weyl_checks = 0
    rng = np.random.default_rng(SEED + 1000)

    for ensemble in range(N_ENSEMBLES):
        R, G, H = generate_layers(rng, N)
        K = normalize_antisymmetric(rng.normal(size=(N, N)))
        V = normalize_symmetric(rng.normal(size=(N, N)))
        base_rg = compatibility_index(R, G)
        base_gh = compatibility_index(G, H)
        base_rh = compatibility_index(R, H)
        base_eig = np.linalg.eigvalsh(G)
        V_norm2 = float(np.linalg.norm(V, ord=2))

        for j, eps in enumerate(epsilons):
            Q = orthogonal_exponential(K, float(eps))
            G_rot = Q @ G @ Q.T
            G_rot = symmetrize(G_rot)
            rotation_rg[ensemble, j] = abs(compatibility_index(R, G_rot) - base_rg)
            rotation_gh[ensemble, j] = abs(compatibility_index(G_rot, H) - base_gh)
            rotation_spec[ensemble, j] = float(np.max(np.abs(np.linalg.eigvalsh(G_rot) - base_eig)))
            rotation_orth[ensemble, j] = float(np.linalg.norm(Q.T @ Q - np.eye(N), ord="fro"))
            rotation_rh_drift[ensemble, j] = abs(compatibility_index(R, H) - base_rh)

            G_add = symmetrize(G + eps * V)
            additive_rg[ensemble, j] = abs(compatibility_index(R, G_add) - base_rg)
            additive_gh[ensemble, j] = abs(compatibility_index(G_add, H) - base_gh)
            eig_add = np.linalg.eigvalsh(G_add)
            spectral_shift = np.abs(eig_add - base_eig)
            additive_spec[ensemble, j] = float(np.max(spectral_shift))
            bound = float(eps) * V_norm2
            weyl_checks += N
            weyl_violations += int(np.count_nonzero(spectral_shift > bound + 1.0e-8))

    def summarize_curve(array: np.ndarray) -> dict[str, list[float]]:
        return {
            "median": np.median(array, axis=0).tolist(),
            "q25": np.quantile(array, 0.25, axis=0).tolist(),
            "q75": np.quantile(array, 0.75, axis=0).tolist(),
        }

    return {
        "epsilons": epsilons.tolist(),
        "rotation": {
            "abs_delta_RG": summarize_curve(rotation_rg),
            "abs_delta_GH": summarize_curve(rotation_gh),
            "max_spectral_drift_G": summarize_curve(rotation_spec),
            "orthogonality_error": summarize_curve(rotation_orth),
            "abs_delta_RH_control": summarize_curve(rotation_rh_drift),
        },
        "additive": {
            "abs_delta_RG": summarize_curve(additive_rg),
            "abs_delta_GH": summarize_curve(additive_gh),
            "spectral_drift_G": summarize_curve(additive_spec),
        },
        "weyl": {
            "violations": int(weyl_violations),
            "checks": int(weyl_checks),
        },
    }


# -----------------------------------------------------------------------------
# AUDIT HAAR DE LA PAIRE R-H
# -----------------------------------------------------------------------------

def structural_alignment_diagnostic(R: np.ndarray, H: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """Teste l'alignement du mode nul de H avec le vecteur de Perron de R."""
    n = R.shape[0]
    u = np.ones(n, dtype=float) / np.sqrt(n)
    eigenvalues_R, eigenvectors_R = np.linalg.eigh(symmetrize(R))
    perron = eigenvectors_R[:, int(np.argmax(eigenvalues_R))]
    overlap_sq = float((perron @ u) ** 2)
    h_null_residual = float(np.linalg.norm(H @ u) / max(np.linalg.norm(H, "fro"), 1.0e-15))

    # Décomposition orthogonale R = R_00 + R_cross + R_centered,
    # dans la séparation span(u) ⊕ u^perp. Comme H u = 0, [R_00,H] = 0.
    U0 = np.outer(u, u)
    P = np.eye(n) - U0
    R00 = U0 @ R @ U0
    R_cross = P @ R @ U0 + U0 @ R @ P
    R_centered = P @ R @ P
    total_sq = float(np.linalg.norm(commutator(R, H), "fro") ** 2)
    cross_sq = float(np.linalg.norm(commutator(R_cross, H), "fro") ** 2)
    centered_sq = float(np.linalg.norm(commutator(R_centered, H), "fro") ** 2)
    reconstruction_sq = float(np.linalg.norm(commutator(R, H) - commutator(R_cross, H) - commutator(R_centered, H), "fro") ** 2)

    # Sous l'hypothèse d'une direction uniforme, le carré du recouvrement
    # avec un vecteur fixe est comparé à des colonnes Haar indépendantes.
    n_alignment_draws = N_HAAR_PRIMARY_RH
    Q = random_haar_orthogonal_batch(rng, n_alignment_draws, n)
    random_vectors = Q[:, :, 0]
    null_overlaps = (random_vectors @ perron) ** 2
    upper_count = int(np.count_nonzero(null_overlaps >= overlap_sq))
    p_upper = (upper_count + 1) / (n_alignment_draws + 1)

    return {
        "mean_direction": u.tolist(),
        "H_null_mode_relative_residual": h_null_residual,
        "R_perron_eigenvalue": float(eigenvalues_R[-1]),
        "R_perron_vs_H_null_squared_overlap": overlap_sq,
        "random_direction_overlap_null": {
            "n": int(n_alignment_draws),
            "q05": float(np.quantile(null_overlaps, 0.05)),
            "median": float(np.median(null_overlaps)),
            "q95": float(np.quantile(null_overlaps, 0.95)),
            "observed_squared_overlap": overlap_sq,
            "p_upper_plus_one": float(p_upper),
            "observed_percentile": float(100.0 * (1.0 - p_upper)),
            "samples": null_overlaps.tolist(),
        },
        "commutator_decomposition": {
            "total_frobenius_squared": total_sq,
            "cross_block_fraction": cross_sq / total_sq if total_sq else 0.0,
            "centered_subspace_fraction": centered_sq / total_sq if total_sq else 0.0,
            "decomposition_relative_residual": math.sqrt(reconstruction_sq) / max(math.sqrt(total_sq), 1.0e-15),
        },
    }


def run_haar_audit(R: np.ndarray, G: np.ndarray, H: np.ndarray) -> dict[str, Any]:
    rng_primary = np.random.default_rng(SEED + 2000)
    pairs = {"R_G": (R, G), "R_H": (R, H), "G_H": (G, H)}
    haar_results: dict[str, Any] = {}
    distributions: dict[str, np.ndarray] = {}

    for name, (A, B) in pairs.items():
        count = N_HAAR_PRIMARY_RH if name == "R_H" else N_HAAR_OTHER_PAIRS
        observed = compatibility_index(A, B)
        samples = haar_compatibility_samples(A, B, rng_primary, count)
        distributions[name] = samples
        haar_results[name] = empirical_tail_statistics(observed, samples)

    alignment = structural_alignment_diagnostic(R, H, np.random.default_rng(SEED + 4000))
    conditional_rng = np.random.default_rng(SEED + 5000)
    conditional_samples = haar_centered_compatibility_samples(
        R, H, conditional_rng, N_HAAR_PRIMARY_RH
    )
    conditional_primary = empirical_tail_statistics(
        compatibility_index(R, H), conditional_samples
    )
    distributions["R_H_conditional"] = conditional_samples

    # Contrôle explicite : chaque rotation conditionnelle doit fixer u.
    u_test, U_test = centered_orthogonal_basis(N)
    Q_test = haar_orthogonal_fixing_mean_batch(conditional_rng, 25, N, u_test, U_test)
    fixed_mode_residual = float(np.max(np.linalg.norm(Q_test @ u_test - u_test[None, :], axis=1)))

    # Réplications indépendantes : chaque paire R-H est comparée à son propre
    # nul conditionnel, qui conserve les spectres de cette paire.
    rng_layers = np.random.default_rng(SEED + 3000)
    rng_rep_full = np.random.default_rng(SEED + 3100)
    rng_rep_conditional = np.random.default_rng(SEED + 3200)
    percentiles = np.empty(N_ENSEMBLES, dtype=float)
    p_two = np.empty(N_ENSEMBLES, dtype=float)
    p_lower = np.empty(N_ENSEMBLES, dtype=float)
    observed_values = np.empty(N_ENSEMBLES, dtype=float)
    null_medians = np.empty(N_ENSEMBLES, dtype=float)
    perron_alignments = np.empty(N_ENSEMBLES, dtype=float)
    conditional_percentiles = np.empty(N_ENSEMBLES, dtype=float)
    conditional_p_two = np.empty(N_ENSEMBLES, dtype=float)
    conditional_p_lower = np.empty(N_ENSEMBLES, dtype=float)

    for i in range(N_ENSEMBLES):
        Ri, _, Hi = generate_layers(rng_layers, N)
        observed = compatibility_index(Ri, Hi)
        samples = haar_compatibility_samples(
            Ri, Hi, rng_rep_full, N_HAAR_PER_REPLICATION, batch_size=250
        )
        stats = empirical_tail_statistics(observed, samples)
        u = np.ones(N, dtype=float) / np.sqrt(N)
        _, vec_R = np.linalg.eigh(symmetrize(Ri))
        perron = vec_R[:, -1]
        observed_values[i] = observed
        null_medians[i] = float(stats["median"])
        percentiles[i] = float(stats["percentile"])
        p_two[i] = float(stats["p_two_sided_min_tail"])
        p_lower[i] = float(stats["p_lower_plus_one"])
        perron_alignments[i] = float((perron @ u) ** 2)

        conditional_samples_i = haar_centered_compatibility_samples(
            Ri, Hi, rng_rep_conditional, N_HAAR_PER_REPLICATION, batch_size=250
        )
        conditional_stats_i = empirical_tail_statistics(observed, conditional_samples_i)
        conditional_percentiles[i] = float(conditional_stats_i["percentile"])
        conditional_p_two[i] = float(conditional_stats_i["p_two_sided_min_tail"])
        conditional_p_lower[i] = float(conditional_stats_i["p_lower_plus_one"])

    extreme_two = int(np.count_nonzero(p_two <= 0.05))
    extreme_lower = int(np.count_nonzero(p_lower <= 0.05))
    ci_two = wilson_interval(extreme_two, N_ENSEMBLES)
    ci_lower = wilson_interval(extreme_lower, N_ENSEMBLES)
    conditional_extreme_two = int(np.count_nonzero(conditional_p_two <= 0.05))
    conditional_extreme_lower = int(np.count_nonzero(conditional_p_lower <= 0.05))
    ci_cond_two = wilson_interval(conditional_extreme_two, N_ENSEMBLES)
    ci_cond_lower = wilson_interval(conditional_extreme_lower, N_ENSEMBLES)

    replication_summary = {
        "n_replications": N_ENSEMBLES,
        "haar_draws_per_replication": N_HAAR_PER_REPLICATION,
        "percentile_median": float(np.median(percentiles)),
        "percentile_q05": float(np.quantile(percentiles, 0.05)),
        "percentile_q95": float(np.quantile(percentiles, 0.95)),
        "fraction_two_sided_le_0_05": extreme_two / N_ENSEMBLES,
        "wilson_95_ci_fraction_two_sided": [float(ci_two[0]), float(ci_two[1])],
        "fraction_lower_tail_le_0_05": extreme_lower / N_ENSEMBLES,
        "wilson_95_ci_fraction_lower_tail": [float(ci_lower[0]), float(ci_lower[1])],
        "perron_alignment_squared_median": float(np.median(perron_alignments)),
        "perron_alignment_squared_q05": float(np.quantile(perron_alignments, 0.05)),
        "perron_alignment_squared_q95": float(np.quantile(perron_alignments, 0.95)),
        "percentiles": percentiles.tolist(),
        "p_two_sided": p_two.tolist(),
        "p_lower": p_lower.tolist(),
        "observed_RH": observed_values.tolist(),
        "haar_median_RH": null_medians.tolist(),
        "perron_alignment_squared": perron_alignments.tolist(),
    }

    conditional_replication_summary = {
        "n_replications": N_ENSEMBLES,
        "haar_draws_per_replication": N_HAAR_PER_REPLICATION,
        "percentile_median": float(np.median(conditional_percentiles)),
        "percentile_q05": float(np.quantile(conditional_percentiles, 0.05)),
        "percentile_q95": float(np.quantile(conditional_percentiles, 0.95)),
        "fraction_two_sided_le_0_05": conditional_extreme_two / N_ENSEMBLES,
        "wilson_95_ci_fraction_two_sided": [float(ci_cond_two[0]), float(ci_cond_two[1])],
        "fraction_lower_tail_le_0_05": conditional_extreme_lower / N_ENSEMBLES,
        "wilson_95_ci_fraction_lower_tail": [float(ci_cond_lower[0]), float(ci_cond_lower[1])],
        "percentiles": conditional_percentiles.tolist(),
        "p_two_sided": conditional_p_two.tolist(),
        "p_lower": conditional_p_lower.tolist(),
    }

    return {
        "primary": haar_results,
        "conditional_primary_RH": conditional_primary,
        "conditional_fixed_mode_max_residual": fixed_mode_residual,
        "replications_RH": replication_summary,
        "replications_RH_conditional": conditional_replication_summary,
        "structural_alignment_RH": alignment,
        "distributions": distributions,
    }


# -----------------------------------------------------------------------------
# GRAPHIQUES ET RAPPORT
# -----------------------------------------------------------------------------

def plot_curve(ax: plt.Axes, x: np.ndarray, summary: dict[str, list[float]], label: str) -> None:
    med = np.asarray(summary["median"], dtype=float)
    q25 = np.asarray(summary["q25"], dtype=float)
    q75 = np.asarray(summary["q75"], dtype=float)
    ax.plot(x, med, label=label)
    ax.fill_between(x, q25, q75, alpha=0.18)


def create_figures(experiments: dict[str, Any], haar: dict[str, Any]) -> None:
    eps = np.asarray(experiments["epsilons"], dtype=float)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_curve(ax, eps, experiments["rotation"]["abs_delta_RG"], "R–G")
    plot_curve(ax, eps, experiments["rotation"]["abs_delta_GH"], "G–H")
    ax.set_title("Rotation relative : variation de compatibilité")
    ax.set_xlabel("ε")
    ax.set_ylabel("Médiane de |Δ compatibilité| (IQR)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTDIR / "rotation_relative.png", dpi=170)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    plot_curve(ax1, eps, experiments["additive"]["abs_delta_RG"], "R–G")
    plot_curve(ax1, eps, experiments["additive"]["abs_delta_GH"], "G–H")
    ax1.set_xlabel("ε")
    ax1.set_ylabel("Médiane de |Δ compatibilité| (IQR)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left")
    ax2 = ax1.twinx()
    spec = np.asarray(experiments["additive"]["spectral_drift_G"]["median"])
    ax2.plot(eps, spec, linestyle="--", label="Dérive spectrale G")
    ax2.set_ylabel("Dérive spectrale maximale médiane")
    ax2.legend(loc="upper right")
    ax1.set_title("Perturbation additive : spectre et compatibilités")
    fig.tight_layout()
    fig.savefig(OUTDIR / "perturbation_additive.png", dpi=170)
    plt.close(fig)

    names = ["R_G", "R_H", "G_H"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, name in zip(axes, names):
        s = haar["distributions"][name]
        observed = float(haar["primary"][name]["observed"])
        ax.hist(s, bins=35, density=True, alpha=0.75)
        ax.axvline(observed, linestyle="--", linewidth=2, label="Observé")
        ax.axvline(float(np.median(s)), linestyle=":", linewidth=2, label="Médiane Haar")
        ax.set_title(name.replace("_", "–"))
        ax.set_xlabel("Indice de compatibilité")
        ax.set_ylabel("Densité")
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Modèle nul de Haar — orientations relatives")
    fig.tight_layout()
    fig.savefig(OUTDIR / "haar_null_distributions.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(names))
    observed = [haar["primary"][name]["observed"] for name in names]
    medians = [haar["primary"][name]["median"] for name in names]
    q05 = [haar["primary"][name]["q05"] for name in names]
    q95 = [haar["primary"][name]["q95"] for name in names]
    ax.errorbar(x, medians, yerr=[np.array(medians) - np.array(q05), np.array(q95) - np.array(medians)],
                fmt="o", capsize=5, label="Haar : médiane et Q05–Q95")
    ax.scatter(x, observed, marker="x", s=70, label="Valeur observée")
    ax.set_xticks(x, [n.replace("_", "–") for n in names])
    ax.set_ylabel("Indice de compatibilité")
    ax.set_title("Identité spectrale et position dans le modèle nul")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTDIR / "spectral_identity_and_errors.png", dpi=170)
    plt.close(fig)

    rep = haar["replications_RH"]
    pcts = np.asarray(rep["percentiles"], dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(pcts, bins=np.linspace(0, 100, 11), edgecolor="black", alpha=0.75)
    ax.axvline(5, linestyle="--", linewidth=1.5, label="Seuil 5 %")
    ax.axvline(50, linestyle=":", linewidth=1.5, label="Médiane théorique")
    ax.axvline(95, linestyle="--", linewidth=1.5, label="Seuil 95 %")
    primary_pct = float(haar["primary"]["R_H"]["percentile"])
    ax.axvline(primary_pct, linewidth=2, label=f"Paire principale : {primary_pct:.1f} %")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Centile de la compatibilité observée dans son nul de Haar (%)")
    ax.set_ylabel("Nombre de réplications")
    ax.set_title("Robustesse R–H sur des réalisations indépendantes")
    ax.grid(True, alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTDIR / "haar_RH_robustness.png", dpi=170)
    plt.close(fig)

    align = haar["structural_alignment_RH"]
    null_align = np.asarray(align["random_direction_overlap_null"]["samples"], dtype=float)
    rep_align = np.asarray(rep["perron_alignment_squared"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].hist(null_align, bins=45, density=True, alpha=0.75)
    axes[0].axvline(align["R_perron_vs_H_null_squared_overlap"], linestyle="--", linewidth=2,
                    label=f"Observé : {align['R_perron_vs_H_null_squared_overlap']:.3f}")
    axes[0].axvline(align["random_direction_overlap_null"]["q95"], linestyle=":", linewidth=1.7,
                    label="Q95 direction aléatoire")
    axes[0].set_xlabel("Carré du recouvrement avec le mode nul de H")
    axes[0].set_ylabel("Densité")
    axes[0].set_title("Alignement du vecteur de Perron de R")
    axes[0].grid(True, alpha=0.2)
    axes[0].legend(fontsize=8)
    axes[1].scatter(rep_align, rep["percentiles"], alpha=0.85)
    axes[1].set_xlabel("Recouvrement carré Perron–mode nul")
    axes[1].set_ylabel("Centile R–H sous Haar (%)")
    axes[1].set_title("Alignement et atypicité : réplications")
    axes[1].grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTDIR / "haar_RH_alignment.png", dpi=170)
    plt.close(fig)

    full_samples = np.asarray(haar["distributions"]["R_H"], dtype=float)
    conditional_samples = np.asarray(haar["distributions"]["R_H_conditional"], dtype=float)
    observed_rh = float(haar["primary"]["R_H"]["observed"])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(full_samples, bins=45, density=True, alpha=0.45, label="Haar complet O(n)")
    ax.hist(conditional_samples, bins=45, density=True, alpha=0.45, label="Haar conditionnel O(n−1), u fixé")
    ax.axvline(observed_rh, color="black", linestyle="--", linewidth=2, label="Observé R–H")
    ax.set_xlabel("Indice de compatibilité R–H")
    ax.set_ylabel("Densité")
    ax.set_title("Effet du maintien du mode nul commun")
    ax.grid(True, alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTDIR / "haar_RH_full_vs_centered.png", dpi=170)
    plt.close(fig)

    full_pct = np.asarray(haar["replications_RH"]["percentiles"], dtype=float)
    cond_pct = np.asarray(haar["replications_RH_conditional"]["percentiles"], dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bins = np.linspace(0, 100, 11)
    ax.hist(full_pct, bins=bins, alpha=0.5, label="Haar complet")
    ax.hist(cond_pct, bins=bins, alpha=0.5, label="Haar conditionnel")
    ax.axvline(50, linestyle=":", linewidth=1.5, label="Centile 50 %")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Centile de l'observé dans le nul (%)")
    ax.set_ylabel("Nombre de réplications")
    ax.set_title("Réplications : nul complet contre nul conditionnel")
    ax.grid(True, alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTDIR / "haar_RH_conditional_replications.png", dpi=170)
    plt.close(fig)


def build_markdown_report(
    layer_stats: dict[str, Any],
    identity: dict[str, float],
    experiments: dict[str, Any],
    haar: dict[str, Any],
    controls: dict[str, bool],
) -> str:
    p = haar["primary"]
    rep = haar["replications_RH"]
    rep_cond = haar["replications_RH_conditional"]
    cond_primary = haar["conditional_primary_RH"]
    eps_last = -1
    rot_rg = experiments["rotation"]["abs_delta_RG"]["median"][eps_last]
    rot_gh = experiments["rotation"]["abs_delta_GH"]["median"][eps_last]
    add_rg = experiments["additive"]["abs_delta_RG"]["median"][eps_last]
    add_gh = experiments["additive"]["abs_delta_GH"]["median"][eps_last]
    add_spec = experiments["additive"]["spectral_drift_G"]["median"][eps_last]

    lines = [
        "# HOLO-RÉSOLUTION — Rapport V7.4",
        "",
        f"Version : `{SCRIPT_VERSION}`  ",
        f"Graine : `{SEED}`  ",
        f"Dimension : `{N}` ; réplications indépendantes : `{N_ENSEMBLES}`  ",
        f"Tirages Haar principaux R–H : `{N_HAAR_PRIMARY_RH}` ; tirages par réplication : `{N_HAAR_PER_REPLICATION}`",
        "",
        "## Diagnostics spectraux",
        "",
        "| Couche | λ min | λ max | Masse négative | Rang numérique |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ["R", "G", "H"]:
        s = layer_stats[name]
        lines.append(f"| {name} | {s['lambda_min']:.6g} | {s['lambda_max']:.6g} | {s['negative_spectral_mass_fraction']:.4f} | {s['numerical_rank']} |")
    lines += [
        "",
        "## Identité du commutateur",
        "",
        "| Paire | Résidu relatif |",
        "|---|---:|",
    ]
    for name, val in identity.items():
        lines.append(f"| {name.replace('_', '–')} | {val:.3e} |")
    lines += [
        "",
        "## Modèle nul de Haar — paire principale",
        "",
        "| Paire | Observé | Médiane | Q05 | Q95 | Centile | p bilatérale empirique* |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["R_G", "R_H", "G_H"]:
        s = p[name]
        lines.append(f"| {name.replace('_', '–')} | {s['observed']:.5f} | {s['median']:.5f} | {s['q05']:.5f} | {s['q95']:.5f} | {s['percentile']:.1f} % | {s['p_two_sided_min_tail']:.5f} |")
    lines += [
        "",
        "*Définition :* `min(1, 2 × min(p_inférieure, p_supérieure))`, avec correction +1. Statistique empirique exploratoire, non présentée comme un test confirmatoire.",
        "",
        "## Réplications indépendantes R–H",
        "",
        f"- Médiane des centiles : **{rep['percentile_median']:.1f} %**.",
        f"- Intervalle Q05–Q95 des centiles : **[{rep['percentile_q05']:.1f} ; {rep['percentile_q95']:.1f}] %**.",
        f"- Proportion avec p bilatérale empirique ≤ 0,05 : **{rep['fraction_two_sided_le_0_05']:.3f}** ; IC Wilson 95 % **[{rep['wilson_95_ci_fraction_two_sided'][0]:.3f} ; {rep['wilson_95_ci_fraction_two_sided'][1]:.3f}]**.",
        f"- Proportion en queue inférieure ≤ 0,05 : **{rep['fraction_lower_tail_le_0_05']:.3f}** ; IC Wilson 95 % **[{rep['wilson_95_ci_fraction_lower_tail'][0]:.3f} ; {rep['wilson_95_ci_fraction_lower_tail'][1]:.3f}]**.",
        f"- Recouvrement carré médian Perron(R)–mode nul(H), sur les réplications : **{rep['perron_alignment_squared_median']:.3f}** (Q05–Q95 : [{rep['perron_alignment_squared_q05']:.3f} ; {rep['perron_alignment_squared_q95']:.3f}]).",
        "",
        "## Nul conditionnel : mode moyen fixé",
        "",
        f"- Observé R–H : `{cond_primary['observed']:.5f}` ; médiane : `{cond_primary['median']:.5f}` ; Q05–Q95 : `[{cond_primary['q05']:.5f} ; {cond_primary['q95']:.5f}]`.",
        f"- Centile : **{cond_primary['percentile']:.2f} %** ; p inférieure : `{cond_primary['p_lower_plus_one']:.5f}` ; p bilatérale empirique : `{cond_primary['p_two_sided_min_tail']:.5f}`.",
        f"- Réplications conditionnelles : médiane des centiles **{rep_cond['percentile_median']:.1f} %**, Q05–Q95 **[{rep_cond['percentile_q05']:.1f} ; {rep_cond['percentile_q95']:.1f}] %**.",
        f"- Réplications conditionnelles avec p bilatérale ≤ 0,05 : **{rep_cond['fraction_two_sided_le_0_05']:.3f}** ; IC Wilson 95 % **[{rep_cond['wilson_95_ci_fraction_two_sided'][0]:.3f} ; {rep_cond['wilson_95_ci_fraction_two_sided'][1]:.3f}]**.",
        f"- Résidu maximal de conservation du mode fixé : `{haar['conditional_fixed_mode_max_residual']:.3e}`.",
        "",
        "Le nul conditionnel ne randomise que l'orientation dans u_perp et conserve le mode u = (1,…,1)/sqrt(n), qui appartient au noyau de H par construction.",
        "",
        "## Diagnostic structurel R–H",
        "",
        f"- Résidu relatif du mode moyen dans H : `{haar['structural_alignment_RH']['H_null_mode_relative_residual']:.3e}`.",
        f"- Recouvrement carré Perron(R)–mode nul(H) : `{haar['structural_alignment_RH']['R_perron_vs_H_null_squared_overlap']:.5f}`.",
        f"- Q95 du recouvrement avec une direction uniforme aléatoire : `{haar['structural_alignment_RH']['random_direction_overlap_null']['q95']:.5f}`.",
        f"- Part du commutateur portée par les blocs croisés : `{haar['structural_alignment_RH']['commutator_decomposition']['cross_block_fraction']:.3f}` ; part dans le sous-espace centré : `{haar['structural_alignment_RH']['commutator_decomposition']['centered_subspace_fraction']:.3f}`.",
        "",
        "Cette mesure d'alignement est un diagnostic de structure, pas une preuve causale. Elle indique une caractéristique géométrique à contrôler avant d'attribuer l'atypicité R–H à une propriété plus générale.",
        "",
        "## Expériences dynamiques",
        "",
        f"- Rotation à ε max : médiane |Δ R–G| = `{rot_rg:.5f}` ; médiane |Δ G–H| = `{rot_gh:.5f}`.",
        f"- Perturbation additive à ε max : médiane |Δ R–G| = `{add_rg:.5f}` ; médiane |Δ G–H| = `{add_gh:.5f}`.",
        f"- Dérive spectrale additive médiane à ε max : `{add_spec:.5f}`.",
        f"- Violations de Weyl : `{experiments['weyl']['violations']}` sur `{experiments['weyl']['checks']}` comparaisons valeur propre.",
        "",
        "## Contrôles numériques",
        "",
    ]
    for name, ok in controls.items():
        lines.append(f"- `{name}` : {'OK' if ok else 'ÉCHEC'}")
    lines += [
        "",
        "## Portée",
        "",
        "Le modèle nul de Haar conserve les spectres des deux matrices et randomise leur orientation relative. Les réplications indépendantes évaluent si le centile observé est récurrent sous les règles de génération retenues. Un résultat atypique ne démontre pas à lui seul une loi générale : il reste conditionnel à la construction de R et H, à la dimension et à l'indice de compatibilité.",
        "",
        "Ces calculs caractérisent des relations entre opérateurs. Ils ne mesurent pas directement une phénoménologie, un processus cérébral ou la conscience.",
    ]
    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# EXÉCUTION
# -----------------------------------------------------------------------------

def main() -> int:
    print("=" * 78)
    print("HOLO-RÉSOLUTION — SCRIPT MAÎTRE V7.4")
    print("Robustesse du modèle nul de Haar pour la paire R-H")
    print("=" * 78)
    print(f"Version interne : {SCRIPT_VERSION}")
    print(f"Dimension : {N} | Ensembles : {N_ENSEMBLES} | Haar R-H principal : {N_HAAR_PRIMARY_RH}")
    print(f"Réplications R-H : {N_ENSEMBLES} × {N_HAAR_PER_REPLICATION} orientations")
    print(f"Sorties : {OUTDIR}")

    rng_base = np.random.default_rng(SEED)
    R, G, H = generate_layers(rng_base, N)

    identity = {
        "R_G": commutator_identity_residual(R, G),
        "R_H": commutator_identity_residual(R, H),
        "G_H": commutator_identity_residual(G, H),
    }
    layer_stats = {"R": spectrum_summary(R), "G": spectrum_summary(G), "H": spectrum_summary(H)}

    print("\n1. IDENTITÉ DU COMMUTATEUR")
    for name, value in identity.items():
        print(f"   {name}: résidu relatif = {value:.3e}")

    print("\n2. DIAGNOSTIC DES COUCHES")
    for name in ["R", "G", "H"]:
        s = layer_stats[name]
        print(
            f"   {name}: λmin={s['lambda_min']:+.5e}, λmax={s['lambda_max']:+.5e}, "
            f"masse négative={s['negative_spectral_mass_fraction']:.4f}, rang numérique={s['numerical_rank']}"
        )

    print("\n3. MODÈLE NUL DE HAAR")
    haar = run_haar_audit(R, G, H)
    for name in ["R_G", "R_H", "G_H"]:
        s = haar["primary"][name]
        print(
            f"   {name}: observé={s['observed']:.5f} | médiane nulle={s['median']:.5f} | "
            f"Q05-Q95=[{s['q05']:.5f}, {s['q95']:.5f}] | centile={s['percentile']:.1f}% | "
            f"p_inf={s['p_lower_plus_one']:.5f} | p_sup={s['p_upper_plus_one']:.5f} | "
            f"p_bilat={s['p_two_sided_min_tail']:.5f}"
        )

    rep = haar["replications_RH"]
    print("\n4. ROBUSTESSE SUR RÉALISATIONS INDÉPENDANTES R-H")
    print(f"   Réplications : {rep['n_replications']} | Haar par réplication : {rep['haar_draws_per_replication']}")
    print(f"   Médiane des centiles : {rep['percentile_median']:.1f}%")
    print(f"   Q05-Q95 des centiles : [{rep['percentile_q05']:.1f}%, {rep['percentile_q95']:.1f}%]")
    print(
        f"   Proportion p_bilat ≤ 0.05 : {rep['fraction_two_sided_le_0_05']:.3f} "
        f"(IC Wilson 95% [{rep['wilson_95_ci_fraction_two_sided'][0]:.3f}, {rep['wilson_95_ci_fraction_two_sided'][1]:.3f}])"
    )
    print(
        f"   Proportion p_inf ≤ 0.05 : {rep['fraction_lower_tail_le_0_05']:.3f} "
        f"(IC Wilson 95% [{rep['wilson_95_ci_fraction_lower_tail'][0]:.3f}, {rep['wilson_95_ci_fraction_lower_tail'][1]:.3f}])"
    )
    cond = haar["conditional_primary_RH"]
    rep_cond = haar["replications_RH_conditional"]
    print("\n5. NUL CONDITIONNEL : MODE MOYEN FIXÉ")
    print(f"   R-H observé = {cond['observed']:.5f} | médiane = {cond['median']:.5f} | Q05-Q95 = [{cond['q05']:.5f}, {cond['q95']:.5f}]")
    print(f"   Centile = {cond['percentile']:.2f}% | p_inf = {cond['p_lower_plus_one']:.5f} | p_bilat = {cond['p_two_sided_min_tail']:.5f}")
    print(f"   Réplications conditionnelles : médiane centile = {rep_cond['percentile_median']:.1f}% | p_bilat ≤ .05 = {rep_cond['fraction_two_sided_le_0_05']:.3f}")
    print(f"   Erreur maximale de conservation de u = {haar['conditional_fixed_mode_max_residual']:.3e}")

    align = haar["structural_alignment_RH"]
    print("\n6. DIAGNOSTIC STRUCTUREL R-H")
    print(f"   Résidu relatif H·u : {align['H_null_mode_relative_residual']:.3e}")
    print(f"   Recouvrement carré Perron(R)–mode nul(H) : {align['R_perron_vs_H_null_squared_overlap']:.5f}")
    print(f"   Q95 direction aléatoire : {align['random_direction_overlap_null']['q95']:.5f}")
    print(f"   Part croisée du commutateur : {align['commutator_decomposition']['cross_block_fraction']:.3f}")
    print(f"   Part centrée du commutateur : {align['commutator_decomposition']['centered_subspace_fraction']:.3f}")

    print("\n7. EXPÉRIENCES ENSEMBLE")
    experiments = run_ensemble_experiments()
    last = -1
    for mode in ["rotation", "additive"]:
        d = experiments[mode]
        print(f"   {mode.capitalize()} : médiane |Δ compat R-G| à εmax = {d['abs_delta_RG']['median'][last]:.5f}")
        print(f"   {mode.capitalize()} : médiane |Δ compat G-H| à εmax = {d['abs_delta_GH']['median'][last]:.5f}")
    print(f"   Rotation : dérive spectrale max médiane G = {experiments['rotation']['max_spectral_drift_G']['median'][last]:.3e}")
    print(f"   Rotation : erreur d'orthogonalité médiane = {experiments['rotation']['orthogonality_error']['median'][last]:.3e}")
    print(f"   Additif : dérive spectrale médiane à εmax = {experiments['additive']['spectral_drift_G']['median'][last]:.5f}")
    print(f"   Borne de Weyl : violations = {experiments['weyl']['violations']} / {experiments['weyl']['checks']}")

    max_identity = max(identity.values())
    max_rot_spec = max(experiments["rotation"]["max_spectral_drift_G"]["q75"])
    max_rot_orth = max(experiments["rotation"]["orthogonality_error"]["q75"])
    max_rh_drift = max(experiments["rotation"]["abs_delta_RH_control"]["q75"])
    controls = {
        "commutator_identity_numerical": max_identity < 1.0e-10,
        "relative_rotation_isospectral": max_rot_spec < 1.0e-9,
        "relative_rotation_orthogonal": max_rot_orth < 1.0e-9,
        "weyl_bound_all_ensembles": experiments["weyl"]["violations"] == 0,
        "untouched_R_H_pair_constant": max_rh_drift < 1.0e-12,
        "H_centering_null_mode": haar["structural_alignment_RH"]["H_null_mode_relative_residual"] < 1.0e-12,
        "RH_commutator_block_decomposition": haar["structural_alignment_RH"]["commutator_decomposition"]["decomposition_relative_residual"] < 1.0e-10,
        "conditional_Haar_fixes_mean_mode": haar["conditional_fixed_mode_max_residual"] < 1.0e-10,
    }

    print("\n8. CONTRÔLES")
    for name, passed in controls.items():
        print(f"   {name:<42}: {'OK' if passed else 'ÉCHEC'}")

    create_figures(experiments, haar)
    report = build_markdown_report(layer_stats, identity, experiments, haar, controls)
    report_path = OUTDIR / "audit_report.md"
    report_path.write_text(report, encoding="utf-8")

    output = {
        "metadata": {
            "script_version": SCRIPT_VERSION,
            "seed": SEED,
            "dimension": N,
            "ensembles": N_ENSEMBLES,
            "haar_primary_RH": N_HAAR_PRIMARY_RH,
            "haar_other_pairs": N_HAAR_OTHER_PAIRS,
            "haar_per_replication": N_HAAR_PER_REPLICATION,
            "compatibility_definition": "||A B - B A||_F / (||A||_F ||B||_F)",
            "haar_definition": "Q generated by Gaussian QR with sign correction; Q in O(n)",
            "two_sided_empirical_definition": "min(1, 2*min(p_lower_plus_one,p_upper_plus_one))",
        },
        "layer_spectra": layer_stats,
        "commutator_identity_relative_residuals": identity,
        "haar_primary": haar["primary"],
        "haar_RH_replications": haar["replications_RH"],
        "haar_RH_conditional_primary": haar["conditional_primary_RH"],
        "haar_RH_conditional_replications": haar["replications_RH_conditional"],
        "haar_RH_conditional_fixed_mode_max_residual": haar["conditional_fixed_mode_max_residual"],
        "haar_RH_structural_alignment": haar["structural_alignment_RH"],
        "experiments": experiments,
        "controls": controls,
    }
    json_path = OUTDIR / "audit_results.json"
    json_path.write_text(json.dumps(json_safe(output), indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n9. FICHIERS PRODUITS")
    for filename in [
        "audit_results.json",
        "audit_report.md",
        "rotation_relative.png",
        "perturbation_additive.png",
        "haar_null_distributions.png",
        "spectral_identity_and_errors.png",
        "haar_RH_robustness.png",
        "haar_RH_alignment.png",
        "haar_RH_full_vs_centered.png",
        "haar_RH_conditional_replications.png",
    ]:
        print(f"   {OUTDIR / filename}")

    print("\n10. INTERPRÉTATION STRICTE")
    print("   - Le nul de Haar conserve les spectres et randomise l'orientation relative.")
    print("   - Les queues inférieure et supérieure sont rapportées séparément.")
    print("   - Les réplications testent la récurrence du centile sous les règles de génération choisies.")
    print("   - Les intervalles de Wilson décrivent l'incertitude sur les proportions de réplications extrêmes.")
    print("   - Les résultats restent conditionnels à la construction des couches et à l'indice choisi.")
    print("   - Aucune mesure directe de phénoménologie ou de conscience n'est produite.")
    print("\nBILAN : " + ("tous les contrôles numériques définis sont satisfaits." if all(controls.values()) else "au moins un contrôle numérique a échoué."))

    return 0 if all(controls.values()) else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nERREUR D'EXÉCUTION :", repr(exc), file=sys.stderr)
        traceback.print_exc()
        raise
