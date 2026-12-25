#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H1 — invariance relationnelle EEG/fMRI avec validation croisée temporelle.

Entrée NPZ attendue :
  eeg_features  : (sujets, fenêtres, variables_EEG)
  fmri_features : (sujets, fenêtres, variables_fMRI)

Les fenêtres EEG/fMRI doivent être appariées et déjà prétraitées. Le script
ne traite pas les signaux bruts et n'extrait pas les embeddings UBM.

Protocole :
  1. Découpage en blocs temporels contigus (test).
  2. Purge des fenêtres d'entraînement situées à <= gap fenêtres du bloc test.
  3. PCA séparée des deux modalités, ajustée uniquement sur l'entraînement.
  4. Normalisation et rotation orthogonale Procrustes ajustées uniquement
     sur les observations d'entraînement appariées.
  5. RSA/Spearman, disparité Procrustes et Bures-Wasserstein calculés sur
     les observations test, jamais sur celles ayant ajusté les transformations.
  6. Test nul RSA par décalages circulaires indépendants dans chaque bloc test.

Le découpage purgé évalue la généralisation à des blocs temporels non vus
au sein d'un sujet. Il ne constitue pas une validation sur de nouveaux sujets
ou de nouvelles sessions, ni une prédiction du futur (pour cela, utiliser un
protocole forward-chaining).

Le test par décalages circulaires suppose une stationnarité approximative au
sein de chaque bloc test. Si les données comportent plusieurs runs ou des
changements d'état, les runs doivent être analysés séparément ou un modèle nul
adapté doit être défini.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr


def validate(eeg: np.ndarray, fmri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eeg = np.asarray(eeg, dtype=np.float64)
    fmri = np.asarray(fmri, dtype=np.float64)
    if eeg.ndim != 3 or fmri.ndim != 3:
        raise ValueError("Formes attendues : (sujets, fenêtres, variables).")
    if eeg.shape[:2] != fmri.shape[:2]:
        raise ValueError("Les sujets et fenêtres EEG/fMRI doivent être appariés.")
    if eeg.shape[0] < 1 or eeg.shape[1] < 12:
        raise ValueError("Il faut au moins un sujet et 12 fenêtres par sujet.")
    if eeg.shape[2] < 1 or fmri.shape[2] < 1:
        raise ValueError("Chaque modalité doit contenir au moins une variable.")
    if not np.isfinite(eeg).all() or not np.isfinite(fmri).all():
        raise ValueError("Valeurs NaN ou infinies détectées.")
    return eeg, fmri


def purged_block_splits(
    n_samples: int, n_splits: int, gap: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Retourne (train, test, purged) avec test contigu et purge symétrique.

    `gap=2` retire par exemple les deux fenêtres immédiatement avant et après
    le bloc test lorsqu'elles existent. La purge ne retire pas les observations
    du bloc test lui-même : celles-ci sont évaluées, jamais entraînées.
    """
    if n_splits < 2:
        raise ValueError("n_splits doit être >= 2.")
    if gap < 0:
        raise ValueError("gap doit être >= 0.")
    if n_samples < 4 * n_splits:
        raise ValueError(
            "Il faut au moins 4 fenêtres par bloc test : augmentez le nombre "
            "de fenêtres ou réduisez n_splits."
        )

    all_indices = np.arange(n_samples)
    test_blocks = np.array_split(all_indices, n_splits)
    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for test in test_blocks:
        start, end = int(test[0]), int(test[-1])
        purge_start = max(0, start - gap)
        purge_end = min(n_samples, end + gap + 1)
        excluded = np.arange(purge_start, purge_end)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[excluded] = False
        train = all_indices[train_mask]
        purged = np.setdiff1d(excluded, test, assume_unique=True)

        if train.size < 3:
            raise ValueError(
                f"Entraînement insuffisant après purge (pli {len(splits)+1}). "
                "Réduisez gap/n_splits ou augmentez le nombre de fenêtres."
            )
        if test.size < 4:
            raise ValueError("Un bloc test contient moins de quatre fenêtres.")
        splits.append((train, test, purged))

    return splits


def fit_pca(x_train: np.ndarray, n_components: int) -> dict[str, np.ndarray]:
    """Ajuste une PCA par SVD sur les seules observations d'entraînement."""
    mean = x_train.mean(axis=0, keepdims=True)
    centered = x_train - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    if singular_values.size < n_components:
        raise ValueError("Nombre de composantes PCA supérieur au rang calculable.")
    components = vt[:n_components].T
    train_scores = centered @ components
    # RMS du score vectoriel par fenêtre : échelle apprise sur le train.
    scale = float(np.linalg.norm(train_scores, ord="fro") / np.sqrt(len(x_train)))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        raise ValueError("PCA dégénérée : variance d'entraînement nulle ou invalide.")
    return {"mean": mean, "components": components, "scale": np.array(scale)}


def apply_pca(x: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    return ((x - model["mean"]) @ model["components"]) / float(model["scale"])


def pairwise_distances(x: np.ndarray) -> np.ndarray:
    squared_norms = np.sum(x * x, axis=1, keepdims=True)
    squared = squared_norms + squared_norms.T - 2.0 * (x @ x.T)
    return np.sqrt(np.maximum(squared, 0.0))


def relational_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """RSA : corrélation de Spearman des distances dans un même bloc test."""
    if x.shape[0] != y.shape[0] or x.shape[0] < 4:
        raise ValueError("RSA requiert au moins quatre observations appariées.")
    dx = pairwise_distances(x)
    dy = pairwise_distances(y)
    upper = np.triu_indices(x.shape[0], k=1)
    vx, vy = dx[upper], dy[upper]
    if np.std(vx) <= 1e-14 or np.std(vy) <= 1e-14:
        raise ValueError("RSA indéfinie : distances constantes dans un bloc test.")
    rho = float(spearmanr(vx, vy).statistic)
    if not np.isfinite(rho):
        raise ValueError("RSA indéfinie : corrélation de Spearman non finie.")
    return rho


def covariance_spd(x: np.ndarray, ridge: float) -> np.ndarray:
    """Covariance test régularisée par un ridge relatif à sa trace."""
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("Au moins deux observations sont requises pour la covariance.")
    centered = x - x.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / (len(x) - 1)
    cov = (cov + cov.T) / 2.0
    scale = float(np.trace(cov) / cov.shape[0])
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        raise ValueError("Covariance dégénérée : trace nulle ou invalide.")
    return cov + (ridge * scale) * np.eye(cov.shape[0])


def symmetric_sqrt(matrix: np.ndarray) -> np.ndarray:
    """Racine carrée PSD via eigh, sans conversion silencieuse du complexe."""
    symmetric = (matrix + matrix.T) / 2.0
    values, vectors = np.linalg.eigh(symmetric)
    tolerance = 1e-10 * max(float(np.max(np.abs(values))), 1.0)
    if float(values.min()) < -tolerance:
        raise ArithmeticError(
            f"Matrice non PSD dans la racine Bures (valeur propre min={values.min():.3e})."
        )
    values = np.maximum(values, 0.0)
    return (vectors * np.sqrt(values)) @ vectors.T


def bures_wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """Distance Bures-Wasserstein entre covariances dans la même base alignée."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Les covariances Bures doivent être carrées et de même taille.")
    sqrt_a = symmetric_sqrt(a)
    middle = sqrt_a @ b @ sqrt_a
    middle = (middle + middle.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(middle)
    tolerance = 1e-10 * max(float(np.max(np.abs(eigenvalues))), 1.0)
    if float(eigenvalues.min()) < -tolerance:
        raise ArithmeticError("Produit intermédiaire Bures numériquement non PSD.")
    trace_middle_sqrt = float(np.sqrt(np.maximum(eigenvalues, 0.0)).sum())
    squared = float(np.trace(a) + np.trace(b) - 2.0 * trace_middle_sqrt)
    scale = max(float(np.trace(a) + np.trace(b)), 1e-12)
    if squared < -1e-10 * scale:
        raise ArithmeticError(f"Distance Bures au carré négative : {squared:.3e}.")
    return float(np.sqrt(max(squared, 0.0)))


def fit_and_evaluate_fold(
    x: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    purged: np.ndarray,
    components: int,
    ridge: float,
) -> dict[str, Any]:
    """Apprend toutes les transformations sur train et évalue sur test."""
    k = min(components, len(train) - 1, len(test) - 2, x.shape[1], y.shape[1])
    if k < 1:
        raise ValueError("Dimension PCA commune impossible dans un pli.")

    model_x = fit_pca(x[train], k)
    model_y = fit_pca(y[train], k)
    x_train = apply_pca(x[train], model_x)
    y_train = apply_pca(y[train], model_y)
    x_test = apply_pca(x[test], model_x)
    y_test = apply_pca(y[test], model_y)

    # La rotation est ajustée exclusivement sur les fenêtres d'entraînement.
    rotation, _ = orthogonal_procrustes(x_train, y_train)
    x_test_aligned = x_test @ rotation

    difference = x_test_aligned - y_test
    squared_error = float(np.sum(difference * difference))
    test_elements = int(difference.size)
    procrustes_mse = squared_error / test_elements
    denominator = float(np.sum(x_test_aligned * x_test_aligned) + np.sum(y_test * y_test))
    normalized_disparity = squared_error / max(denominator, np.finfo(float).eps)

    # Les deux covariances sont maintenant exprimées dans le même repère,
    # grâce à la rotation apprise sur les données d'entraînement.
    cov_x = covariance_spd(x_test_aligned, ridge)
    cov_y = covariance_spd(y_test, ridge)
    bw = bures_wasserstein(cov_x, cov_y)
    rho = relational_spearman(x_test, y_test)

    return {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_purged": int(len(purged)),
        "components_used": int(k),
        "relational_spearman_test": rho,
        "procrustes_test_mse": procrustes_mse,
        "procrustes_test_normalized_disparity": normalized_disparity,
        "bures_wasserstein_test_covariance": bw,
        # Données test transformées avec des paramètres appris sur le train.
        "_x_test": x_test,
        "_y_test": y_test,
    }


def weighted_mean(values: list[float], weights: list[float]) -> float:
    return float(np.average(np.asarray(values, dtype=float), weights=np.asarray(weights, dtype=float)))


def analyze_subject(
    x: np.ndarray,
    y: np.ndarray,
    components: int,
    ridge: float,
    n_splits: int,
    gap: int,
    permutations: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    splits = purged_block_splits(len(x), n_splits, gap)
    fold_rows: list[dict[str, Any]] = []
    for train, test, purged in splits:
        fold_rows.append(
            fit_and_evaluate_fold(x, y, train, test, purged, components, ridge)
        )

    # Agrégation pondérée par le nombre de fenêtres de test (mesures par point)
    # ou par le nombre de paires (RSA).
    point_weights = [float(row["n_test"]) for row in fold_rows]
    pair_weights = [float(row["n_test"] * (row["n_test"] - 1) / 2) for row in fold_rows]

    rho_observed = weighted_mean(
        [float(row["relational_spearman_test"]) for row in fold_rows], pair_weights
    )
    procrustes_mse = weighted_mean(
        [float(row["procrustes_test_mse"]) for row in fold_rows], point_weights
    )
    procrustes_disparity = weighted_mean(
        [float(row["procrustes_test_normalized_disparity"]) for row in fold_rows],
        point_weights,
    )
    bw = weighted_mean(
        [float(row["bures_wasserstein_test_covariance"]) for row in fold_rows],
        point_weights,
    )

    # Null conditionnel : décalage circulaire indépendant de fMRI dans chaque
    # bloc test. Chaque bloc conserve ainsi son ordre interne et son autocorrélation
    # circulaire; l'hypothèse de stationnarité reste nécessaire.
    null = np.empty(permutations, dtype=float)
    for permutation_index in range(permutations):
        fold_null_rhos: list[float] = []
        for row in fold_rows:
            x_test = row["_x_test"]
            y_test = row["_y_test"]
            shift = int(rng.integers(1, len(y_test)))
            y_shifted = np.roll(y_test, shift=shift, axis=0)
            fold_null_rhos.append(relational_spearman(x_test, y_shifted))
        null[permutation_index] = weighted_mean(fold_null_rhos, pair_weights)

    p_value = float((1 + np.sum(null >= rho_observed)) / (permutations + 1))

    # Retire les tableaux internes avant sérialisation JSON.
    clean_folds = []
    for row in fold_rows:
        clean_folds.append({key: value for key, value in row.items() if not key.startswith("_")})

    return {
        "relational_spearman_cv_test": rho_observed,
        "procrustes_test_mse_cv": procrustes_mse,
        "procrustes_test_normalized_disparity_cv": procrustes_disparity,
        "bures_wasserstein_test_covariance_cv": bw,
        "permutation_p_value_one_sided_circular_shift": p_value,
        "permutation_null_mean": float(null.mean()),
        "permutation_null_std": float(null.std(ddof=1)) if permutations > 1 else 0.0,
        "folds": clean_folds,
    }


def run(
    eeg: np.ndarray,
    fmri: np.ndarray,
    components: int = 8,
    ridge: float = 1e-6,
    n_splits: int = 5,
    gap: int | None = None,
    permutations: int = 499,
    seed: int = 2026,
) -> dict[str, Any]:
    eeg, fmri = validate(eeg, fmri)
    if components < 1 or ridge <= 0 or permutations < 1:
        raise ValueError("components/permutations >= 1 et ridge > 0 requis.")
    if gap is None:
        raise ValueError(
            "Le paramètre gap doit être défini explicitement à partir de la "
            "durée/du chevauchement des fenêtres et de l'autocorrélation."
        )
    if gap < 0 or n_splits < 2:
        raise ValueError("gap doit être >= 0 et n_splits >= 2.")

    rng = np.random.default_rng(seed)
    subjects: list[dict[str, Any]] = []
    for subject_index in range(eeg.shape[0]):
        row = analyze_subject(
            eeg[subject_index], fmri[subject_index], components, ridge,
            n_splits, gap, permutations, rng,
        )
        row["subject_index"] = int(subject_index)
        subjects.append(row)

    metric_names = [
        "relational_spearman_cv_test",
        "procrustes_test_mse_cv",
        "procrustes_test_normalized_disparity_cv",
        "bures_wasserstein_test_covariance_cv",
    ]
    summary = {
        name: {
            "mean": float(np.mean([subject[name] for subject in subjects])),
            "std": float(np.std([subject[name] for subject in subjects], ddof=1))
            if len(subjects) > 1 else 0.0,
        }
        for name in metric_names
    }

    return {
        "study": "H1 — invariance relationnelle intermodale EEG/fMRI",
        "n_subjects": int(eeg.shape[0]),
        "n_windows_per_subject": int(eeg.shape[1]),
        "eeg_feature_dimension": int(eeg.shape[2]),
        "fmri_feature_dimension": int(fmri.shape[2]),
        "cv_protocol": {
            "type": "purged_contiguous_block_cv",
            "n_splits": int(n_splits),
            "gap_windows_each_side": int(gap),
            "components_requested": int(components),
            "fit_scope": "PCA, échelles et rotation Procrustes ajustées sur train seulement",
            "evaluation_scope": "RSA, Procrustes et Bures-Wasserstein calculés sur test seulement",
            "generalization": "blocs temporels non vus au sein des sujets; pas de généralisation sujet/session",
        },
        "permutation_protocol": {
            "method": "décalages circulaires indépendants de fMRI dans chaque bloc test",
            "n_randomizations": int(permutations),
            "tail": "unilatérale supérieure (RSA élevée)",
            "assumption": "stationnarité approximative au sein des blocs test",
        },
        "summary": summary,
        "subjects": subjects,
        "interpretation_limit": (
            "Analyse de représentations pré-extraites appariées. Elle ne traite pas "
            "les signaux bruts, n'extrait pas les embeddings UBM et ne démontre ni "
            "causalité, ni invariance universelle, ni propriété de conscience. "
            "Les p-values sont conditionnelles au modèle nul par décalage circulaire; "
            "elles ne remplacent pas une inférence de groupe ni une correction "
            "pour comparaisons multiples."
        ),
    }


def self_test() -> None:
    rng = np.random.default_rng(7)
    n_subjects, n_windows, n_features = 3, 100, 6
    eeg = rng.normal(size=(n_subjects, n_windows, n_features))
    fmri = np.empty_like(eeg)
    for subject in range(n_subjects):
        q, _ = np.linalg.qr(rng.normal(size=(n_features, n_features)))
        fmri[subject] = eeg[subject] @ q + 0.01 * rng.normal(
            size=(n_windows, n_features)
        )

    result = run(
        eeg, fmri, components=6, ridge=1e-6, n_splits=5,
        gap=2, permutations=99, seed=8,
    )
    rho = result["summary"]["relational_spearman_cv_test"]["mean"]
    if rho < 0.90:
        raise AssertionError(f"Auto-test RSA insuffisant : rho={rho:.5f}")
    for subject in result["subjects"]:
        if len(subject["folds"]) != 5:
            raise AssertionError("Nombre de plis incorrect.")
        for fold in subject["folds"]:
            if fold["n_purged"] < 0 or fold["n_test"] < 4:
                raise AssertionError("Audit des plis échoué.")
    print("AUTO-TEST SYNTHÉTIQUE : OK")
    print(f"RSA moyenne test : {rho:.6f}")
    print(
        "Disparité Procrustes test moyenne : "
        f"{result['summary']['procrustes_test_normalized_disparity_cv']['mean']:.6f}"
    )
    print(
        "Bures-Wasserstein test moyen : "
        f"{result['summary']['bures_wasserstein_test_covariance_cv']['mean']:.6f}"
    )
    print("Validation croisée : 5 plis contigus avec gap=2 (données synthétiques).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="H1 — invariance relationnelle EEG/fMRI avec CV temporelle purgée"
    )
    parser.add_argument("--input", type=Path, help="Fichier NPZ contenant eeg_features et fmri_features")
    parser.add_argument("--output", type=Path, default=Path("h1_resultats.json"))
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--gap", type=int, default=None,
        help="Fenêtres purgées de chaque côté du bloc test; à justifier par les données.",
    )
    parser.add_argument("--permutations", type=int, default=499)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.input is None:
        parser.error("Fournir --input fichier.npz ou --self-test.")
    if args.gap is None:
        parser.error(
            "Fournir --gap N. La purge ne doit pas être choisie arbitrairement : "
            "justifiez N par le chevauchement et l'autocorrélation des fenêtres."
        )

    with np.load(args.input, allow_pickle=False) as data:
        required = {"eeg_features", "fmri_features"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Clés NPZ manquantes : {sorted(missing)}")
        result = run(
            data["eeg_features"], data["fmri_features"],
            components=args.components,
            ridge=args.ridge,
            n_splits=args.n_splits,
            gap=args.gap,
            permutations=args.permutations,
            seed=args.seed,
        )

    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("H1 — invariance relationnelle intermodale EEG/fMRI")
    print(
        f"Sujets : {result['n_subjects']} | "
        f"fenêtres/sujet : {result['n_windows_per_subject']}"
    )
    print(
        f"CV : {args.n_splits} plis | gap : {args.gap} fenêtres de chaque côté | "
        f"permutations : {args.permutations}"
    )
    for name, values in result["summary"].items():
        print(f"{name} : {values['mean']:.6f} ± {values['std']:.6f}")
    print("p-values circulaires par sujet :")
    for subject in result["subjects"]:
        print(
            f"  sujet {subject['subject_index']}: "
            f"p={subject['permutation_p_value_one_sided_circular_shift']:.6f}"
        )
    print(f"Résultats détaillés : {args.output.resolve()}")


if __name__ == "__main__":
    main()
