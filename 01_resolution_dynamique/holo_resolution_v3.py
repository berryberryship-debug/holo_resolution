"""
holo_resolution_v3.py

HOLO-RESOLUTION — AUDIT COMPARATIF V3

Objectifs :
1. Comparer trois architectures de changement d'échelle.
2. Mesurer leur défaut de commutation.
3. Vérifier les prédictions analytiques.
4. Vérifier la validité physique des matrices densité.
5. Vérifier la composition du semi-groupe.
6. Produire deux graphiques reproductibles.

Niveau :
Modèle mathématique abstrait.
Aucune interprétation EEG ni neurophysiologique directe.

Dépendances :
numpy
matplotlib

Correction intégrée :
La norme théorique de B_SUBSPACE est nulle, car le canal est
construit pour préserver le sous-espace plongé.
"""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. PARAMÈTRES
# ============================================================

DIMENSION = 3
ALPHA = 1.5
TOLERANCE = 1e-10

SCALES = np.linspace(0.05, 1.0, 100)

OUTPUT_DIR = Path(__file__).resolve().parent / "results_holo_v3"


# ============================================================
# 2. VALIDATION DES MATRICES DENSITÉ
# ============================================================

def validate_density_matrix(rho, tol=TOLERANCE):
    """Vérifie les propriétés d'une matrice densité."""

    rho = np.asarray(rho, dtype=complex)

    if rho.ndim != 2:
        return False

    if rho.shape[0] != rho.shape[1]:
        return False

    if rho.shape[0] == 0:
        return False

    if not np.all(np.isfinite(rho)):
        return False

    if not np.allclose(rho, rho.conj().T, atol=tol, rtol=0.0):
        return False

    trace_value = np.trace(rho)

    if not np.isclose(trace_value.real, 1.0, atol=tol, rtol=0.0):
        return False

    if abs(trace_value.imag) > tol:
        return False

    eigenvalues = np.linalg.eigvalsh(rho)

    if np.min(eigenvalues) < -tol:
        return False

    return True


def validate_or_raise(rho, label):
    """Interrompt l'audit si la matrice densité est invalide."""

    if not validate_density_matrix(rho):
        raise AssertionError(
            f"Matrice densité invalide : {label}"
        )


# ============================================================
# 3. ÉTAT INITIAL
# ============================================================

def create_initial_state():
    """Construit un état pur de dimension 3."""

    if DIMENSION != 3:
        raise ValueError(
            "L'état initial défini ici nécessite DIMENSION = 3."
        )

    psi = np.array(
        [
            np.sqrt(0.7),
            np.sqrt(0.2),
            np.sqrt(0.1)
        ],
        dtype=complex
    )

    rho = np.outer(psi, psi.conj())

    validate_or_raise(rho, "rho_initial")

    return rho


# ============================================================
# 4. OPÉRATEURS DE BASE
# ============================================================

def depolarizing_channel(rho, lam, alpha=ALPHA):
    """
    Canal dépolarisant isotrope.

    pi_lambda(rho) = gamma * rho + (1-gamma) * I/d
    gamma = lambda**alpha.

    lambda appartient à [0,1].
    """

    rho = np.asarray(rho, dtype=complex)

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError("rho doit être une matrice carrée.")

    if not np.isfinite(lam) or not 0.0 <= lam <= 1.0:
        raise ValueError("lambda doit appartenir à [0,1].")

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha doit être strictement positif.")

    dim = rho.shape[0]
    gamma = lam ** alpha

    identity = np.eye(dim, dtype=complex)

    result = (
        gamma * rho
        + (1.0 - gamma) * identity / dim
    )

    return result


def canonical_isometry(dim):
    """
    Isométrie canonique C^d -> C^(d+1).

    V†V = I_d.
    """

    if not isinstance(dim, int) or dim < 1:
        raise ValueError("dim doit être un entier positif.")

    V = np.zeros((dim + 1, dim), dtype=complex)

    for i in range(dim):
        V[i, i] = 1.0

    if not np.allclose(
        V.conj().T @ V,
        np.eye(dim, dtype=complex),
        atol=TOLERANCE,
        rtol=0.0,
    ):
        raise AssertionError("Le plongement canonique n'est pas isométrique.")

    return V


def ancilla_isometry(dim):
    """
    Plongement dans C^d tensor C^2.

    L'ancilla est initialisée dans |0> = [1,0].
    Elle représente un espace de contexte supplémentaire.

    Elle ne constitue pas encore une mémoire dynamique
    portant une histoire temporelle.
    """

    if not isinstance(dim, int) or dim < 1:
        raise ValueError("dim doit être un entier positif.")

    ancilla_zero = np.array(
        [1.0, 0.0],
        dtype=complex
    )

    V = np.kron(
        np.eye(dim, dtype=complex),
        ancilla_zero.reshape(2, 1)
    )

    if not np.allclose(
        V.conj().T @ V,
        np.eye(dim, dtype=complex),
        atol=TOLERANCE,
        rtol=0.0,
    ):
        raise AssertionError("Le plongement système-contexte n'est pas isométrique.")

    return V


# ============================================================
# 5. MESURE DU DÉFAUT DE COMMUTATION
# ============================================================

@dataclass(frozen=True)
class CommutationResult:
    architecture: str
    lambda_value: float
    dimension_initiale: int
    dimension_finale: int
    commutator_norm: float
    theoretical_norm: float
    normalized_index: float
    numerical_error: float


def compute_commutation(
    rho,
    V,
    lam,
    architecture,
    preserve_subspace=False
):
    """
    Compare deux chemins :

    Chemin A :
        dépolarisation dans l'espace initial, puis plongement.

    Chemin B :
        plongement, puis dépolarisation dans l'espace final.

    preserve_subspace=True :
        le bruit de fond reste limité au sous-espace plongé.

    preserve_subspace=False :
        le bruit de fond couvre tout l'espace final.

    La prédiction théorique dépend de l'architecture :
        - sous-espace préservé : norme théorique nulle ;
        - dépolarisation globale : formule dimensionnelle.
    """

    rho = np.asarray(rho, dtype=complex)
    V = np.asarray(V, dtype=complex)

    validate_or_raise(rho, f"{architecture} / entrée")

    dim = rho.shape[0]

    if V.ndim != 2 or V.shape[1] != dim:
        raise ValueError("Dimensions incompatibles entre rho et V.")

    dim_final = V.shape[0]

    if not np.allclose(
        V.conj().T @ V,
        np.eye(dim, dtype=complex),
        atol=TOLERANCE,
        rtol=0.0,
    ):
        raise ValueError("V n'est pas une isométrie valide.")

    if not np.isfinite(lam) or not 0.0 <= lam <= 1.0:
        raise ValueError("lambda doit appartenir à [0,1].")

    gamma = lam ** ALPHA

    embedded_rho = V @ rho @ V.conj().T

    # Chemin A : dépolariser dans l'espace initial,
    # puis effectuer le plongement.

    rho_coarse = depolarizing_channel(
        rho,
        lam
    )

    path_A = V @ rho_coarse @ V.conj().T

    # Chemin B : effectuer le plongement,
    # puis dépolariser dans l'espace final.

    if preserve_subspace:

        projector = V @ V.conj().T

        path_B = (
            gamma * embedded_rho
            + (1.0 - gamma) * projector / dim
        )

        # CORRECTION V3 : le canal conserve le sous-espace plongé.
        # Les deux chemins sont identiques par construction.
        theoretical_norm = 0.0

    else:

        path_B = depolarizing_channel(
            embedded_rho,
            lam
        )

        # Formule analytique du défaut de commutation global :
        # ||C||_F = (1-gamma)*sqrt((n-d)/(d*n)).

        theoretical_norm = float(
            (1.0 - gamma)
            * np.sqrt(
                (dim_final - dim)
                / (dim * dim_final)
            )
        )

    validate_or_raise(path_A, f"{architecture} / chemin A")
    validate_or_raise(path_B, f"{architecture} / chemin B")

    # Défaut de commutation.

    difference = path_A - path_B

    commutator_norm = float(
        np.linalg.norm(difference, ord="fro")
    )

    # Indice normalisé.

    denominator = (
        np.linalg.norm(path_A, ord="fro")
        + np.linalg.norm(path_B, ord="fro")
    )

    normalized_index = (
        commutator_norm / denominator
        if denominator > 0
        else 0.0
    )

    numerical_error = abs(
        commutator_norm - theoretical_norm
    )

    return CommutationResult(
        architecture=architecture,
        lambda_value=float(lam),
        dimension_initiale=dim,
        dimension_finale=dim_final,
        commutator_norm=commutator_norm,
        theoretical_norm=theoretical_norm,
        normalized_index=float(normalized_index),
        numerical_error=float(numerical_error)
    )


# ============================================================
# 6. CONSTRUCTION DES TROIS ARCHITECTURES
# ============================================================

def architecture_A(rho, lam):
    """A — CONTEXTE ÉLARGI : C^d -> C^(d+1), bruit global."""

    V = canonical_isometry(rho.shape[0])

    return compute_commutation(
        rho=rho,
        V=V,
        lam=lam,
        architecture="A_GLOBAL",
        preserve_subspace=False
    )


def architecture_B(rho, lam):
    """B — SOUS-ESPACE PRÉSERVÉ : le canal reste dans l'image de V."""

    V = canonical_isometry(rho.shape[0])

    return compute_commutation(
        rho=rho,
        V=V,
        lam=lam,
        architecture="B_SUBSPACE",
        preserve_subspace=True
    )


def architecture_C(rho, lam):
    """C — ESPACE SYSTÈME-CONTEXTE : C^d -> C^d tensor C^2."""

    V = ancilla_isometry(rho.shape[0])

    return compute_commutation(
        rho=rho,
        V=V,
        lam=lam,
        architecture="C_CONTEXT",
        preserve_subspace=False
    )


# ============================================================
# 7. TEST DU SEMI-GROUPE
# ============================================================

def audit_semigroup(rho):
    """Compare deux transitions successives à une transition directe."""

    l1 = 0.90
    l2 = 0.50
    l3 = 0.15

    rho_l1 = depolarizing_channel(rho, l1)

    # Transition l1 -> l2.
    gamma_12 = (l2 / l1) ** ALPHA

    rho_l2 = (
        gamma_12 * rho_l1
        + (1.0 - gamma_12)
        * np.eye(rho.shape[0], dtype=complex)
        / rho.shape[0]
    )

    # Transition l2 -> l3.
    gamma_23 = (l3 / l2) ** ALPHA

    rho_step = (
        gamma_23 * rho_l2
        + (1.0 - gamma_23)
        * np.eye(rho.shape[0], dtype=complex)
        / rho.shape[0]
    )

    rho_direct = depolarizing_channel(
        rho,
        l3
    )

    error = float(
        np.max(np.abs(rho_direct - rho_step))
    )

    validate_or_raise(rho_l1, "rho_l1")
    validate_or_raise(rho_l2, "rho_l2")
    validate_or_raise(rho_step, "rho_step")
    validate_or_raise(rho_direct, "rho_direct")

    return error


# ============================================================
# 8. AUDIT DES TROIS ARCHITECTURES
# ============================================================

def run_comparative_audit(rho):
    """Calcule les trois architectures sur toutes les échelles."""

    results = {
        "A_GLOBAL": [],
        "B_SUBSPACE": [],
        "C_CONTEXT": []
    }

    for lam in SCALES:

        lam = float(lam)

        results["A_GLOBAL"].append(
            architecture_A(rho, lam)
        )

        results["B_SUBSPACE"].append(
            architecture_B(rho, lam)
        )

        results["C_CONTEXT"].append(
            architecture_C(rho, lam)
        )

    return results


# ============================================================
# 9. TESTS AUTOMATIQUES
# ============================================================

def run_tests(rho, results, semigroup_error):
    """Vérifie les propriétés mathématiques et numériques."""

    print("\n" + "=" * 76)
    print("TESTS AUTOMATIQUES")
    print("=" * 76)

    # Test 1 : état initial.

    validate_or_raise(rho, "état initial")

    print("[OK] État initial : matrice densité valide.")

    # Test 2 : semi-groupe.

    assert semigroup_error < 1e-12, (
        "Échec de la composition du semi-groupe."
    )

    print(
        f"[OK] Semi-groupe : erreur = "
        f"{semigroup_error:.3e}"
    )

    # Test 3 : validité des sorties des canaux.

    for lam in [0.05, 0.2, 0.5, 0.8, 1.0]:

        rho_test = depolarizing_channel(rho, lam)

        validate_or_raise(
            rho_test,
            f"canal lambda={lam}"
        )

    print("[OK] Positivité, hermiticité et trace préservées.")

    # Test 4 : non-commutation A.

    max_A = max(
        r.commutator_norm
        for r in results["A_GLOBAL"]
    )

    assert max_A > 1e-6, (
        "La non-commutation A n'a pas été détectée."
    )

    print(
        f"[OK] Architecture A : "
        f"non-commutation détectée ({max_A:.6f})."
    )

    # Test 5 : commutation B.

    max_B = max(
        r.commutator_norm
        for r in results["B_SUBSPACE"]
    )

    assert max_B < 1e-10, (
        "L'architecture B devrait commuter."
    )

    print(
        f"[OK] Architecture B : "
        f"commutation vérifiée ({max_B:.3e})."
    )

    # Test 6 : non-commutation C.

    max_C = max(
        r.commutator_norm
        for r in results["C_CONTEXT"]
    )

    assert max_C > 1e-6, (
        "La non-commutation C n'a pas été détectée."
    )

    print(
        f"[OK] Architecture C : "
        f"non-commutation détectée ({max_C:.6f})."
    )

    # Test 7 : formule analytique.
    # B possède sa formule propre : norme théorique exactement nulle.

    max_formula_error = max(
        r.numerical_error
        for architecture in results.values()
        for r in architecture
    )

    assert max_formula_error < 1e-10, (
        "Écart entre les normes mesurées et théoriques."
    )

    print(
        f"[OK] Formule analytique : "
        f"écart maximal = {max_formula_error:.3e}"
    )

    print("\nTous les tests sont réussis.")

    return max_formula_error


# ============================================================
# 10. TABLEAU LISIBLE
# ============================================================

def print_comparison_table(results):
    """Affiche les valeurs aux échelles de référence."""

    print("\n" + "=" * 112)
    print("COMPARAISON DES TROIS ARCHITECTURES")
    print("=" * 112)

    print(
        f"{'Architecture':<16}"
        f"{'lambda':>10}"
        f"{'Norme C':>16}"
        f"{'Indice IT':>16}"
        f"{'Norme théorique':>20}"
        f"{'Erreur':>16}"
    )

    print("-" * 112)

    selected_scales = [0.05, 0.20, 0.50, 0.80, 1.00]

    for name, records in results.items():

        for target in selected_scales:

            record = min(
                records,
                key=lambda r: abs(r.lambda_value - target)
            )

            print(
                f"{name:<16}"
                f"{record.lambda_value:>10.3f}"
                f"{record.commutator_norm:>16.6f}"
                f"{record.normalized_index:>16.6f}"
                f"{record.theoretical_norm:>20.6f}"
                f"{record.numerical_error:>16.3e}"
            )

        print("-" * 112)


# ============================================================
# 11. GRAPHIQUE 1 — DÉFAUT DE COMMUTATION
# ============================================================

def plot_commutator(results):
    """Enregistre la norme du défaut de commutation."""

    plt.figure(figsize=(10, 6))

    for name, records in results.items():

        x = [r.lambda_value for r in records]
        y = [r.commutator_norm for r in records]

        plt.plot(
            x,
            y,
            linewidth=2,
            label=name
        )

    plt.xlabel("Résolution lambda")
    plt.ylabel("Norme de Frobenius du défaut de commutation")

    plt.title(
        "Holo-résolution V3 — Défaut de commutation"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "v3_commutator_norm.png"

    plt.savefig(output, dpi=180)
    plt.close()

    print(f"Graphique enregistré : {output}")

    return output


# ============================================================
# 12. GRAPHIQUE 2 — INDICE NORMALISÉ
# ============================================================

def plot_normalized_index(results):
    """Enregistre l'indice normalisé de non-commutation."""

    plt.figure(figsize=(10, 6))

    for name, records in results.items():

        x = [r.lambda_value for r in records]
        y = [r.normalized_index for r in records]

        plt.plot(
            x,
            y,
            linewidth=2,
            label=name
        )

    plt.xlabel("Résolution lambda")
    plt.ylabel("Indice normalisé de non-commutation")

    plt.title(
        "Holo-résolution V3 — Indice de tension structurelle"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "v3_normalized_index.png"

    plt.savefig(output, dpi=180)
    plt.close()

    print(f"Graphique enregistré : {output}")

    return output


# ============================================================
# 13. EXPORT DES RÉSULTATS NUMÉRIQUES
# ============================================================

def export_results(results, semigroup_error, max_formula_error):
    """Exporte les résultats en JSON avec les paramètres de l'audit."""

    records = []

    for architecture, values in results.items():

        for r in values:

            records.append({
                "architecture": architecture,
                "lambda": r.lambda_value,
                "dimension_initiale": r.dimension_initiale,
                "dimension_finale": r.dimension_finale,
                "commutator_norm": r.commutator_norm,
                "theoretical_norm": r.theoretical_norm,
                "normalized_index": r.normalized_index,
                "numerical_error": r.numerical_error
            })

    report = {
        "project": "Holo-resolution",
        "version": "3.0",
        "model_scope": "abstract_mathematical_model",
        "alpha": ALPHA,
        "initial_dimension": DIMENSION,
        "tolerance": TOLERANCE,
        "semigroup_error": semigroup_error,
        "max_formula_error": max_formula_error,
        "scale_count": len(SCALES),
        "results": records
    }

    output = OUTPUT_DIR / "v3_audit_results.json"

    with open(output, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Rapport numérique enregistré : {output}")

    return output


# ============================================================
# 14. SYNTHÈSE
# ============================================================

def print_interpretation(results):
    """Affiche la portée permise par les résultats."""

    print("\n" + "=" * 76)
    print("SYNTHÈSE STRUCTURELLE")
    print("=" * 76)

    for name, records in results.items():

        maximum = max(
            r.commutator_norm
            for r in records
        )

        minimum = min(
            r.commutator_norm
            for r in records
        )

        print(
            f"{name:<16} "
            f"min={minimum:.6f} "
            f"max={maximum:.6f}"
        )

    print("\nInterprétation autorisée :")

    print(
        "- A : le bruit de fond global crée un défaut "
        "de commutation avec le plongement."
    )

    print(
        "- B : la restriction du canal au sous-espace "
        "plongé restaure la commutation."
    )

    print(
        "- C : l'ajout d'un espace système-contexte suivi "
        "d'une dépolarisation globale crée un autre "
        "défaut de commutation."
    )

    print(
        "\nCes résultats caractérisent les opérateurs choisis. "
        "Ils ne démontrent pas encore une propriété universelle du Percepton."
    )


# ============================================================
# 15. EXÉCUTION PRINCIPALE
# ============================================================

def main():
    """Exécute l'audit complet, les graphiques et l'archivage."""

    print("=" * 76)
    print("HOLO-RÉSOLUTION — AUDIT COMPARATIF V3")
    print("=" * 76)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rho = create_initial_state()

    print("\nDimension initiale :", rho.shape[0])
    print("Alpha :", ALPHA)

    print("\n1. Audit du semi-groupe")

    semigroup_error = audit_semigroup(rho)

    print(
        f"Erreur de composition : "
        f"{semigroup_error:.3e}"
    )

    print("\n2. Comparaison des architectures")

    results = run_comparative_audit(rho)

    print_comparison_table(results)

    print("\n3. Tests automatiques")

    max_formula_error = run_tests(
        rho,
        results,
        semigroup_error
    )

    print("\n4. Production des graphiques")

    plot_commutator(results)
    plot_normalized_index(results)

    print("\n5. Export des résultats")

    export_results(
        results,
        semigroup_error,
        max_formula_error
    )

    print_interpretation(results)

    print("\n" + "=" * 76)
    print("AUDIT V3 TERMINÉ")
    print("Résultats :", OUTPUT_DIR)
    print("=" * 76)


# ============================================================
# 16. POINT D'ENTRÉE
# ============================================================

if __name__ == "__main__":
    main()
