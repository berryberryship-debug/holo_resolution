"""
HOLO-RESOLUTION V6
=================

Noyau de l'invariant triadique candidat du Percepton.

Le Percepton est représenté par trois couches portées par un même
ensemble de n éléments :

    R : matrice relationnelle symétrique n x n
    G : coordonnées géométriques n x q
    H : empreintes phénoménologiques vectorielles n x p

Les matrices de distance G et H sont construites à partir des
coordonnées/empreintes. Chaque couche est normalisée séparément.

Classe de transformations déclarée admissible :
    R -> a_R P^T R P, avec a_R > 0
    X -> a_G X Q + translation, avec a_G > 0 et Q orthogonale
    H -> a_H H U + translation, avec a_H > 0 et U orthogonale
    P : permutation commune des éléments

L'invariant est la classe d'équivalence du triplet de matrices
normalisées (R, D_G, D_H), modulo une permutation commune des éléments.
Le profil de couplage inter-couches (Spearman R-G, R-H, G-H) est
fourni comme descripteur complémentaire.

IMPORTANT :
- Ce modèle définit une classe mathématique de transformations.
- H est ici une représentation vectorielle opératoire d'une trace
  phénoménologique ; ce n'est pas une mesure directe de l'expérience.
- Le code ne démontre pas une universalité phénoménologique générale.
- Le choix des observables R, X et H doit être justifié pour toute
  application empirique.

Dépendances : numpy, matplotlib
Exécution : python .\\holo_resolution_v6.py
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================================
# 1. PARAMÈTRES
# =====================================================================

VERSION = "6.0"
TOL = 1e-10
SCALES = np.linspace(0.05, 1.0, 50)
MAX_EXACT_PERMUTATION_N = 8
OUTPUT_DIR = Path(__file__).resolve().parent / "results_holo_v6"

WEIGHTS = {
    "R": 1.0,
    "G": 1.0,
    "H": 1.0,
    "coupling": 1.0,
}


# =====================================================================
# 2. STRUCTURES DE DONNÉES
# =====================================================================

@dataclass(frozen=True)
class PerceptonTriad:
    """Données triadiques associées aux mêmes n éléments."""
    R: np.ndarray          # relations, n x n, symétrique
    X: np.ndarray          # coordonnées géométriques, n x q
    H: np.ndarray          # empreintes phénoménologiques, n x p
    label: str = "Percepton"


@dataclass(frozen=True)
class TriadicSignature:
    """Représentation normalisée des trois couches et de leurs couplages."""
    R_normalized: np.ndarray
    G_normalized: np.ndarray
    H_normalized: np.ndarray
    coupling_RG: float
    coupling_RH: float
    coupling_GH: float
    n: int

    def coupling_vector(self) -> np.ndarray:
        return np.array(
            [self.coupling_RG, self.coupling_RH, self.coupling_GH],
            dtype=float,
        )


@dataclass(frozen=True)
class DistanceReport:
    total: float
    relational: float
    geometric: float
    phenomenological: float
    coupling: float
    best_permutation: tuple[int, ...]


# =====================================================================
# 3. VALIDATION ET OUTILS GÉOMÉTRIQUES
# =====================================================================

def _as_finite_matrix(value: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} doit être une matrice 2D.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contient des valeurs non finies.")
    return arr


def validate_triad(triad: PerceptonTriad) -> None:
    R = _as_finite_matrix(triad.R, "R")
    X = _as_finite_matrix(triad.X, "X")
    H = _as_finite_matrix(triad.H, "H")

    if R.shape[0] != R.shape[1]:
        raise ValueError("R doit être carrée.")
    n = R.shape[0]
    if n < 3:
        raise ValueError("Le modèle triadique requiert au moins 3 éléments.")
    if X.shape[0] != n or H.shape[0] != n:
        raise ValueError("R, X et H doivent référencer le même nombre d'éléments.")
    if X.shape[1] < 1 or H.shape[1] < 1:
        raise ValueError("X et H doivent avoir au moins une dimension de caractéristique.")
    if not np.allclose(R, R.T, atol=TOL):
        raise ValueError("R doit être symétrique.")
    if not np.allclose(np.diag(R), 0.0, atol=TOL):
        raise ValueError("La diagonale de R doit être nulle.")
    if np.linalg.norm(R, ord="fro") <= TOL:
        raise ValueError("R ne peut pas être la matrice nulle.")
    if np.linalg.norm(X - X.mean(axis=0, keepdims=True)) <= TOL:
        raise ValueError("Les coordonnées géométriques sont dégénérées.")
    if np.linalg.norm(H - H.mean(axis=0, keepdims=True)) <= TOL:
        raise ValueError("Les empreintes H sont dégénérées.")


def pairwise_euclidean(values: np.ndarray) -> np.ndarray:
    """Matrice des distances euclidiennes entre lignes."""
    diff = values[:, None, :] - values[None, :, :]
    distances = np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0))
    np.fill_diagonal(distances, 0.0)
    return distances


def normalize_frobenius(matrix: np.ndarray, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(matrix, ord="fro"))
    if not np.isfinite(norm) or norm <= TOL:
        raise ValueError(f"La couche {name} a une norme nulle ou invalide.")
    return matrix / norm


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Rangs moyens en cas d'égalité, sans dépendance à SciPy."""
    x = np.asarray(values, dtype=float).ravel()
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        # Positions 1-based i+1 ... j ; rang moyen.
        rank = ((i + 1) + j) / 2.0
        ranks[order[i:j]] = rank
        i = j
    return ranks


def spearman_correlation(a: np.ndarray, b: np.ndarray) -> float:
    ra = average_ranks(a)
    rb = average_ranks(b)
    ra = ra - np.mean(ra)
    rb = rb - np.mean(rb)
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    if denom <= TOL:
        return 0.0
    return float(np.dot(ra, rb) / denom)


def upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


# =====================================================================
# 4. CONSTRUCTION DE LA SIGNATURE TRIADIQUE
# =====================================================================

def build_signature(triad: PerceptonTriad) -> TriadicSignature:
    validate_triad(triad)

    R = np.asarray(triad.R, dtype=float)
    D_G = pairwise_euclidean(np.asarray(triad.X, dtype=float))
    D_H = pairwise_euclidean(np.asarray(triad.H, dtype=float))

    Rn = normalize_frobenius(R, "R")
    Gn = normalize_frobenius(D_G, "G")
    Hn = normalize_frobenius(D_H, "H")

    r_edges = upper_triangle_values(Rn)
    g_edges = upper_triangle_values(Gn)
    h_edges = upper_triangle_values(Hn)

    chi_rg = spearman_correlation(r_edges, g_edges)
    chi_rh = spearman_correlation(r_edges, h_edges)
    chi_gh = spearman_correlation(g_edges, h_edges)

    return TriadicSignature(
        R_normalized=Rn,
        G_normalized=Gn,
        H_normalized=Hn,
        coupling_RG=chi_rg,
        coupling_RH=chi_rh,
        coupling_GH=chi_gh,
        n=R.shape[0],
    )


# =====================================================================
# 5. DISTANCE ENTRE CLASSES D'ÉQUIVALENCE
# =====================================================================

def _permute_both_axes(matrix: np.ndarray, perm: tuple[int, ...]) -> np.ndarray:
    return matrix[np.ix_(perm, perm)]


def compare_signatures(
    first: TriadicSignature,
    second: TriadicSignature,
    allow_common_permutation: bool = True,
) -> DistanceReport:
    """Distance entre signatures, modulo une permutation commune des n éléments."""
    if first.n != second.n:
        raise ValueError("Les signatures doivent avoir la même dimension n.")
    n = first.n
    if allow_common_permutation and n > MAX_EXACT_PERMUTATION_N:
        raise ValueError(
            f"Permutation exacte limitée à n <= {MAX_EXACT_PERMUTATION_N}; "
            "fournir un appariement explicite pour les dimensions supérieures."
        )

    perms = permutations(range(n)) if allow_common_permutation else [tuple(range(n))]
    best: DistanceReport | None = None

    for perm_raw in perms:
        perm = tuple(perm_raw)
        R2 = _permute_both_axes(second.R_normalized, perm)
        G2 = _permute_both_axes(second.G_normalized, perm)
        H2 = _permute_both_axes(second.H_normalized, perm)

        dR = float(np.linalg.norm(first.R_normalized - R2, ord="fro"))
        dG = float(np.linalg.norm(first.G_normalized - G2, ord="fro"))
        dH = float(np.linalg.norm(first.H_normalized - H2, ord="fro"))
        dc = float(np.linalg.norm(first.coupling_vector() - second.coupling_vector()))

        total = math.sqrt(
            WEIGHTS["R"] * dR * dR
            + WEIGHTS["G"] * dG * dG
            + WEIGHTS["H"] * dH * dH
            + WEIGHTS["coupling"] * dc * dc
        )

        report = DistanceReport(
            total=total,
            relational=dR,
            geometric=dG,
            phenomenological=dH,
            coupling=dc,
            best_permutation=perm,
        )
        if best is None or report.total < best.total:
            best = report

    assert best is not None
    return best


# =====================================================================
# 6. TRANSFORMATIONS ADMISSIBLES
# =====================================================================

def orthogonal_matrix(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(raw)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q @ np.diag(signs)


def transform_admissibly(
    triad: PerceptonTriad,
    scale_R: float = 1.0,
    scale_G: float = 1.0,
    scale_H: float = 1.0,
    seed_G: int = 17,
    seed_H: int = 29,
    translation_G: np.ndarray | None = None,
    translation_H: np.ndarray | None = None,
    permutation: tuple[int, ...] | None = None,
) -> PerceptonTriad:
    """Applique les transformations admissibles annoncées dans l'en-tête."""
    validate_triad(triad)
    if min(scale_R, scale_G, scale_H) <= 0:
        raise ValueError("Les facteurs d'échelle doivent être strictement positifs.")

    n = triad.R.shape[0]
    Q = orthogonal_matrix(triad.X.shape[1], seed_G)
    U = orthogonal_matrix(triad.H.shape[1], seed_H)

    X_new = scale_G * (triad.X @ Q)
    H_new = scale_H * (triad.H @ U)

    if translation_G is not None:
        tG = np.asarray(translation_G, dtype=float).reshape(1, -1)
        if tG.shape[1] != X_new.shape[1]:
            raise ValueError("Dimension de translation_G incompatible.")
        X_new = X_new + tG

    if translation_H is not None:
        tH = np.asarray(translation_H, dtype=float).reshape(1, -1)
        if tH.shape[1] != H_new.shape[1]:
            raise ValueError("Dimension de translation_H incompatible.")
        H_new = H_new + tH

    R_new = scale_R * np.asarray(triad.R, dtype=float)

    if permutation is not None:
        if sorted(permutation) != list(range(n)):
            raise ValueError("La permutation doit contenir chaque indice une fois.")
        R_new = R_new[np.ix_(permutation, permutation)]
        X_new = X_new[list(permutation), :]
        H_new = H_new[list(permutation), :]

    transformed = PerceptonTriad(
        R=R_new,
        X=X_new,
        H=H_new,
        label=f"{triad.label}_transformed",
    )
    validate_triad(transformed)
    return transformed


def multiscale_transform(triad: PerceptonTriad, lam: float) -> PerceptonTriad:
    """Famille de changements d'échelle admissibles, à facteurs positifs."""
    if not 0.0 < lam <= 1.0:
        raise ValueError("lambda doit appartenir à ]0,1].")
    # Ces facteurs sont des transformations de représentation choisies
    # pour tester l'invariant triadique, pas des lois neurophysiologiques.
    aR = 0.25 + 0.75 * lam
    aG = 0.20 + 1.30 * lam
    aH = 0.35 + 0.65 * lam
    return transform_admissibly(
        triad,
        scale_R=aR,
        scale_G=aG,
        scale_H=aH,
        seed_G=17,
        seed_H=29,
        translation_G=np.full(triad.X.shape[1], 0.3 * (1.0 - lam)),
        translation_H=np.full(triad.H.shape[1], -0.2 * (1.0 - lam)),
    )


# =====================================================================
# 7. EXEMPLE STRUCTUREL EXPLICITE
# =====================================================================

def create_reference_triad() -> PerceptonTriad:
    """Configuration non dégénérée à cinq éléments pour l'audit formel."""
    R = np.array(
        [
            [0.00, 0.91, 0.62, 0.37, 0.18],
            [0.91, 0.00, 0.74, 0.29, 0.43],
            [0.62, 0.74, 0.00, 0.83, 0.24],
            [0.37, 0.29, 0.83, 0.00, 0.56],
            [0.18, 0.43, 0.24, 0.56, 0.00],
        ],
        dtype=float,
    )

    X = np.array(
        [
            [0.00, 0.00],
            [1.20, 0.15],
            [0.25, 1.35],
            [1.55, 1.10],
            [0.72, 0.63],
        ],
        dtype=float,
    )

    # H est une empreinte phénoménologique vectorielle abstraite.
    # Ses dimensions ne représentent pas ici des mesures cérébrales.
    H = np.array(
        [
            [0.10, 0.82, 0.32],
            [0.73, 0.25, 0.91],
            [0.42, 0.96, 0.18],
            [0.88, 0.51, 0.62],
            [0.31, 0.12, 0.76],
        ],
        dtype=float,
    )

    triad = PerceptonTriad(R=R, X=X, H=H, label="Reference_5")
    validate_triad(triad)
    return triad


# =====================================================================
# 8. PERTURBATION NON ADMISSIBLE : TEST DE SENSIBILITÉ
# =====================================================================

def perturb_triad(triad: PerceptonTriad, strength: float) -> PerceptonTriad:
    """Perturbation structurelle localisée, non réductible à une similitude."""
    if strength < 0:
        raise ValueError("strength doit être positif ou nul.")

    R = triad.R.copy()
    X = triad.X.copy()
    H = triad.H.copy()

    # Modification ciblée d'une relation.
    R[0, 2] += 0.45 * strength
    R[2, 0] = R[0, 2]

    # Déplacement isolé d'un élément géométrique.
    X[1, 0] += 0.70 * strength
    X[1, 1] -= 0.25 * strength

    # Modification locale d'une empreinte phénoménologique.
    H[3, 1] += 0.65 * strength
    H[3, 2] -= 0.35 * strength

    result = PerceptonTriad(
        R=R,
        X=X,
        H=H,
        label=f"Perturbed_{strength:.3f}",
    )
    validate_triad(result)
    return result


# =====================================================================
# 9. AUDITS
# =====================================================================

def audit_admissible_invariance(reference: PerceptonTriad) -> dict:
    sig_ref = build_signature(reference)

    transformed = transform_admissibly(
        reference,
        scale_R=2.7,
        scale_G=4.1,
        scale_H=0.63,
        seed_G=101,
        seed_H=303,
        translation_G=np.array([4.2, -1.7]),
        translation_H=np.array([0.8, -2.3, 1.1]),
        permutation=(2, 0, 4, 1, 3),
    )
    sig_transformed = build_signature(transformed)
    report = compare_signatures(sig_ref, sig_transformed, True)

    return {
        "total_distance": report.total,
        "relational_distance": report.relational,
        "geometric_distance": report.geometric,
        "phenomenological_distance": report.phenomenological,
        "coupling_distance": report.coupling,
        "best_permutation": list(report.best_permutation),
    }


def audit_multiscale_persistence(reference: PerceptonTriad) -> list[dict]:
    sig_ref = build_signature(reference)
    records = []
    for lam in SCALES:
        transformed = multiscale_transform(reference, float(lam))
        sig = build_signature(transformed)
        d = compare_signatures(sig_ref, sig, allow_common_permutation=False)
        records.append(
            {
                "lambda": float(lam),
                "total": d.total,
                "R": d.relational,
                "G": d.geometric,
                "H": d.phenomenological,
                "coupling": d.coupling,
                "coupling_RG": sig.coupling_RG,
                "coupling_RH": sig.coupling_RH,
                "coupling_GH": sig.coupling_GH,
            }
        )
    return records


def audit_perturbation_sensitivity(reference: PerceptonTriad) -> list[dict]:
    sig_ref = build_signature(reference)
    strengths = np.linspace(0.0, 1.0, 21)
    records = []
    for strength in strengths:
        perturbed = perturb_triad(reference, float(strength))
        sig = build_signature(perturbed)
        d = compare_signatures(sig_ref, sig, allow_common_permutation=False)
        records.append(
            {
                "strength": float(strength),
                "total": d.total,
                "R": d.relational,
                "G": d.geometric,
                "H": d.phenomenological,
                "coupling": d.coupling,
            }
        )
    return records


def run_tests(
    reference: PerceptonTriad,
    invariance_result: dict,
    persistence: list[dict],
    sensitivity: list[dict],
) -> dict:
    print("\n" + "=" * 78)
    print("AUDIT DES PROPRIÉTÉS DE L'INVARIANT TRIADIQUE")
    print("=" * 78)

    validate_triad(reference)
    print("[OK] Validité des trois couches R, G et H.")

    inv_error = invariance_result["total_distance"]
    assert inv_error < 1e-9, f"Échec invariance admissible : {inv_error}"
    print(f"[OK] Permutation commune + similitudes : erreur = {inv_error:.3e}")

    max_scale_error = max(row["total"] for row in persistence)
    assert max_scale_error < 1e-9, f"Échec multi-échelle : {max_scale_error}"
    print(f"[OK] Persistance triadique multi-échelle : erreur = {max_scale_error:.3e}")

    max_coupling_drift = max(row["coupling"] for row in persistence)
    assert max_coupling_drift < 1e-9, f"Dérive du couplage : {max_coupling_drift}"
    print(f"[OK] Profil de couplage inter-couches : dérive = {max_coupling_drift:.3e}")

    base_sensitivity = sensitivity[0]["total"]
    final_sensitivity = sensitivity[-1]["total"]
    assert base_sensitivity < 1e-12
    assert final_sensitivity > 1e-4, "La perturbation choisie n'est pas discriminée."
    print(f"[OK] Perturbation nulle : distance = {base_sensitivity:.3e}")
    print(f"[OK] Perturbation structurelle : distance = {final_sensitivity:.6f}")

    # Vérifie que chaque couche contribue à la variation pour la perturbation maximale.
    final = sensitivity[-1]
    assert final["R"] > 1e-6
    assert final["G"] > 1e-6
    assert final["H"] > 1e-6
    print("[OK] Sensibilité détectée dans les trois couches R, G et H.")

    print("\nTous les tests V6 sont réussis.")
    return {
        "max_admissible_invariance_error": inv_error,
        "max_multiscale_error": max_scale_error,
        "max_coupling_drift": max_coupling_drift,
        "zero_perturbation_distance": base_sensitivity,
        "unit_perturbation_distance": final_sensitivity,
    }


# =====================================================================
# 10. GRAPHIQUES
# =====================================================================

def plot_multiscale(persistence: list[dict]) -> Path:
    lam = [r["lambda"] for r in persistence]
    plt.figure(figsize=(10, 6))
    plt.plot(lam, [r["total"] for r in persistence], label="Signature triadique totale", linewidth=2)
    plt.plot(lam, [r["R"] for r in persistence], label="Couche relationnelle R")
    plt.plot(lam, [r["G"] for r in persistence], label="Couche géométrique G")
    plt.plot(lam, [r["H"] for r in persistence], label="Couche phénoménologique H")
    plt.xlabel("Résolution lambda")
    plt.ylabel("Distance à la signature de référence")
    plt.title("Holo-résolution V6 — Persistance de la signature triadique")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = OUTPUT_DIR / "v6_multiscale_persistence.png"
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def plot_coupling(persistence: list[dict]) -> Path:
    lam = [r["lambda"] for r in persistence]
    plt.figure(figsize=(10, 6))
    plt.plot(lam, [r["coupling_RG"] for r in persistence], label="R-G")
    plt.plot(lam, [r["coupling_RH"] for r in persistence], label="R-H")
    plt.plot(lam, [r["coupling_GH"] for r in persistence], label="G-H")
    plt.xlabel("Résolution lambda")
    plt.ylabel("Corrélation de rang de Spearman")
    plt.title("Holo-résolution V6 — Couplages inter-couches")
    plt.ylim(-1.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = OUTPUT_DIR / "v6_interlayer_coupling.png"
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def plot_sensitivity(sensitivity: list[dict]) -> Path:
    strength = [r["strength"] for r in sensitivity]
    plt.figure(figsize=(10, 6))
    plt.plot(strength, [r["total"] for r in sensitivity], label="Signature totale", linewidth=2)
    plt.plot(strength, [r["R"] for r in sensitivity], label="R")
    plt.plot(strength, [r["G"] for r in sensitivity], label="G")
    plt.plot(strength, [r["H"] for r in sensitivity], label="H")
    plt.xlabel("Amplitude de perturbation structurelle")
    plt.ylabel("Distance à la signature initiale")
    plt.title("Holo-résolution V6 — Sensibilité aux perturbations")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = OUTPUT_DIR / "v6_structural_sensitivity.png"
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def plot_reference_matrices(reference: PerceptonTriad) -> Path:
    sig = build_signature(reference)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    matrices = [sig.R_normalized, sig.G_normalized, sig.H_normalized]
    titles = ["R — Relationnelle", "G — Géométrique", "H — Phénoménologique"]
    for ax, matrix, title in zip(axes, matrices, titles):
        image = ax.imshow(matrix, aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("Élément")
        ax.set_ylabel("Élément")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Holo-résolution V6 — Signature triadique normalisée")
    fig.tight_layout()
    path = OUTPUT_DIR / "v6_triadic_signature_matrices.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


# =====================================================================
# 11. EXPORT ET RAPPORT
# =====================================================================

def export_report(
    reference: PerceptonTriad,
    invariance_result: dict,
    persistence: list[dict],
    sensitivity: list[dict],
    test_summary: dict,
    graph_paths: list[Path],
) -> Path:
    sig = build_signature(reference)
    payload = {
        "project": "Holo-resolution",
        "version": VERSION,
        "model_status": "candidate_structural_invariant_with_declared_admissible_transformations",
        "n_elements": int(reference.R.shape[0]),
        "relational_matrix_normalized": sig.R_normalized.tolist(),
        "geometric_distance_normalized": sig.G_normalized.tolist(),
        "phenomenological_distance_normalized": sig.H_normalized.tolist(),
        "interlayer_coupling_spearman": {
            "RG": sig.coupling_RG,
            "RH": sig.coupling_RH,
            "GH": sig.coupling_GH,
        },
        "admissible_invariance_audit": invariance_result,
        "multiscale_persistence": persistence,
        "structural_sensitivity": sensitivity,
        "tests": test_summary,
        "graphs": [str(p) for p in graph_paths],
        "epistemic_limits": [
            "The invariant is universal only relative to the declared admissible transformation class.",
            "H is an operational feature embedding, not a direct measurement of phenomenological experience.",
            "The compatibility constraint K is not assigned an arbitrary zero target; the interlayer coupling profile is reported instead.",
            "Empirical validity requires independently justified observables and measured data.",
        ],
    }
    out = OUTPUT_DIR / "v6_audit_results.json"
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return out


def print_summary(
    sig: TriadicSignature,
    invariance_result: dict,
    test_summary: dict,
    graph_paths: list[Path],
    report_path: Path,
) -> None:
    print("\n" + "=" * 78)
    print("SYNTHÈSE THÉORIQUE V6")
    print("=" * 78)
    print("Invariant candidat : classe d'équivalence de (R_norm, D_G_norm, D_H_norm)")
    print("Transformations admissibles :")
    print("  - permutation commune des éléments;")
    print("  - changement positif d'échelle de R;")
    print("  - similitudes euclidiennes de G et H.")
    print("\nProfil de couplage inter-couches (Spearman) :")
    print(f"  chi_RG = {sig.coupling_RG:.8f}")
    print(f"  chi_RH = {sig.coupling_RH:.8f}")
    print(f"  chi_GH = {sig.coupling_GH:.8f}")
    print("\nAudit de transformation admissible :")
    print(f"  Distance totale = {invariance_result['total_distance']:.3e}")
    print("\nRésultats des tests :")
    for key, value in test_summary.items():
        print(f"  {key} = {value:.6e}")
    print("\nLimite fondamentale :")
    print("  L'invariant est défini relativement à la classe de transformations déclarée.")
    print("  L'universalité phénoménologique reste à établir par des observables validées.")
    print("\nGraphiques :")
    for path in graph_paths:
        print(f"  {path}")
    print(f"Rapport JSON : {report_path}")


# =====================================================================
# 12. PROGRAMME PRINCIPAL
# =====================================================================

def main() -> None:
    print("=" * 78)
    print("HOLO-RÉSOLUTION — AUDIT DE L'INVARIANT TRIADIQUE V6")
    print("=" * 78)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reference = create_reference_triad()
    signature = build_signature(reference)

    print("\n1. Construction du Percepton triadique")
    print(f"Nombre d'éléments : {reference.R.shape[0]}")
    print(f"Dimension relationnelle : {reference.R.shape}")
    print(f"Dimension géométrique : {reference.X.shape}")
    print(f"Dimension phénoménologique : {reference.H.shape}")

    print("\n2. Profil de couplage inter-couches")
    print(f"Spearman(R,G) = {signature.coupling_RG:.8f}")
    print(f"Spearman(R,H) = {signature.coupling_RH:.8f}")
    print(f"Spearman(G,H) = {signature.coupling_GH:.8f}")

    print("\n3. Invariance sous transformations admissibles")
    invariance_result = audit_admissible_invariance(reference)
    print(f"Distance totale = {invariance_result['total_distance']:.3e}")
    print(f"Distance R = {invariance_result['relational_distance']:.3e}")
    print(f"Distance G = {invariance_result['geometric_distance']:.3e}")
    print(f"Distance H = {invariance_result['phenomenological_distance']:.3e}")
    print(f"Distance couplages = {invariance_result['coupling_distance']:.3e}")

    print("\n4. Persistance multi-échelle")
    persistence = audit_multiscale_persistence(reference)
    max_multiscale = max(row["total"] for row in persistence)
    print(f"Déviation maximale de la signature = {max_multiscale:.3e}")

    print("\n5. Sensibilité aux perturbations non admissibles")
    sensitivity = audit_perturbation_sensitivity(reference)
    print(f"Distance à perturbation nulle = {sensitivity[0]['total']:.3e}")
    print(f"Distance à perturbation maximale = {sensitivity[-1]['total']:.8f}")

    print("\n6. Tests automatiques")
    test_summary = run_tests(
        reference,
        invariance_result,
        persistence,
        sensitivity,
    )

    print("\n7. Production des graphiques")
    graph_paths = [
        plot_reference_matrices(reference),
        plot_multiscale(persistence),
        plot_coupling(persistence),
        plot_sensitivity(sensitivity),
    ]
    for path in graph_paths:
        print(f"Graphique enregistré : {path}")

    print("\n8. Archivage")
    report_path = export_report(
        reference,
        invariance_result,
        persistence,
        sensitivity,
        test_summary,
        graph_paths,
    )
    print(f"Rapport JSON enregistré : {report_path}")

    print_summary(
        signature,
        invariance_result,
        test_summary,
        graph_paths,
        report_path,
    )

    print("\n" + "=" * 78)
    print("AUDIT HOLO-RÉSOLUTION V6 TERMINÉ")
    print(f"Résultats : {OUTPUT_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    main()
