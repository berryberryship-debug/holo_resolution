"""
HOLO-RESOLUTION — AUDIT DE PORTÉE DE L'INVARIANT DU PERCEPTON V5
================================================================

La V5 teste la portée exacte du candidat d'invariant :

    Q = rho - tau
    Q_hat = Q / ||Q||_1
    U_P = classe spectrale de Q_hat modulo conjugaison unitaire
          et plongement isométrique.

Elle distingue :
    1. invariance exacte sous transformations admissibles ;
    2. contraction de la distance de trace sous canaux CPTP ;
    3. destruction du contraste par un canal remplaçant.

IMPORTANT :
Aucun invariant non trivial dépendant de l'état ne peut rester
exactement inchangé sous TOUS les canaux CPTP. Le canal remplaçant
rho -> tau efface toute différence entre rho et tau.

Le programme teste cette limite au lieu de présupposer
l'universalité absolue.
"""

from pathlib import Path
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. PARAMÈTRES
# ============================================================

ALPHA_VALUES = [0.75, 1.0, 1.5, 2.0, 2.5]
SCALE_VALUES = [1.0, 0.8, 0.5, 0.2, 0.05, 0.0]

SCALE_TEST = 0.35
DAMPING_PROBABILITY = 0.35

TOL = 1e-10
OUTPUT_DIR = Path(__file__).resolve().parent / "results_holo_v5"


# ============================================================
# 2. VALIDATION ET MESURES
# ============================================================

def validate_density_matrix(rho, tol=TOL):
    rho = np.asarray(rho, dtype=complex)

    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        return False

    if rho.shape[0] == 0 or not np.all(np.isfinite(rho)):
        return False

    if not np.allclose(rho, rho.conj().T, atol=tol):
        return False

    tr = np.trace(rho)
    if not np.isclose(tr.real, 1.0, atol=tol):
        return False
    if abs(tr.imag) > tol:
        return False

    eigvals = np.linalg.eigvalsh(rho)
    return bool(np.min(eigvals) >= -tol)


def validate_or_raise(rho, label):
    if not validate_density_matrix(rho):
        raise AssertionError(f"Matrice densité invalide : {label}")


def trace_norm_hermitian(matrix):
    """Norme de trace pour une matrice hermitienne."""
    matrix = np.asarray(matrix, dtype=complex)
    hermitian = 0.5 * (matrix + matrix.conj().T)
    return float(np.sum(np.abs(np.linalg.eigvalsh(hermitian))))


def trace_distance(rho, sigma):
    """Distance de trace D(rho,sigma)=1/2 ||rho-sigma||_1."""
    return 0.5 * trace_norm_hermitian(rho - sigma)


def contrast(rho, tau):
    return np.asarray(rho, dtype=complex) - np.asarray(tau, dtype=complex)


def normalized_nonzero_spectrum(rho, tau, tol=TOL):
    """
    Spectre non nul de Q/||Q||_1.
    Renvoie None si Q=0 : l'identité normalisée est alors indéfinie.
    """
    q = contrast(rho, tau)
    norm_q = trace_norm_hermitian(q)

    if norm_q <= tol:
        return None

    normalized_q = q / norm_q
    values = np.linalg.eigvalsh(normalized_q)
    values = values[np.abs(values) > tol]
    values = np.sort(values)[::-1]

    return values.astype(float)


def spectrum_distance(spec_a, spec_b):
    """
    Distance euclidienne entre spectres non nuls.
    Les zéros dus à un plongement isométrique sont ignorés.
    """
    if spec_a is None or spec_b is None:
        return None

    length = max(len(spec_a), len(spec_b))
    a = np.pad(spec_a, (0, length - len(spec_a)))
    b = np.pad(spec_b, (0, length - len(spec_b)))

    return float(np.linalg.norm(a - b))


# ============================================================
# 3. ÉTAT INITIAL ET RÉFÉRENCE
# ============================================================

def create_initial_pair():
    psi = np.array(
        [np.sqrt(0.7), np.sqrt(0.2), np.sqrt(0.1)],
        dtype=complex
    )
    rho = np.outer(psi, psi.conj())
    tau = np.eye(3, dtype=complex) / 3.0

    validate_or_raise(rho, "rho initial")
    validate_or_raise(tau, "tau initial")

    return rho, tau


# ============================================================
# 4. TRANSFORMATIONS ADMISSIBLES
# ============================================================

def scale_channel(rho, tau, lam, alpha):
    """
    Canal radial autour du point fixe tau :

        Phi(rho)=gamma*rho+(1-gamma)*tau
        gamma=lam**alpha

    Pour les états de trace 1, c'est un mélange convexe
    du canal identité et du canal remplaçant par tau.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lambda doit appartenir à [0,1].")
    if alpha <= 0.0:
        raise ValueError("alpha doit être strictement positif.")

    gamma = lam ** alpha
    return gamma * rho + (1.0 - gamma) * tau


def random_unitary(dim, seed=20261215):
    rng = np.random.default_rng(seed)
    matrix = (
        rng.normal(size=(dim, dim))
        + 1j * rng.normal(size=(dim, dim))
    )
    unitary, _ = np.linalg.qr(matrix)
    return unitary


def canonical_isometry(dim_initial, dim_final):
    if dim_final < dim_initial:
        raise ValueError("La dimension finale doit être >= à la dimension initiale.")

    V = np.zeros(
        (dim_final, dim_initial),
        dtype=complex
    )
    V[:dim_initial, :dim_initial] = np.eye(
        dim_initial,
        dtype=complex
    )

    if not np.allclose(
        V.conj().T @ V,
        np.eye(dim_initial),
        atol=TOL
    ):
        raise AssertionError("Isométrie invalide.")

    return V


# ============================================================
# 5. CANAUX CPTP DE CONTRÔLE
# ============================================================

def apply_kraus(rho, kraus_operators, label):
    """
    Applique Phi(rho)=sum_k K_k rho K_k^dagger.
    Vérifie la complétude sum K_k^dagger K_k=I.
    """
    dim = rho.shape[0]
    completeness = np.zeros((dim, dim), dtype=complex)

    result = np.zeros_like(rho, dtype=complex)

    for K in kraus_operators:
        completeness += K.conj().T @ K
        result += K @ rho @ K.conj().T

    if not np.allclose(
        completeness,
        np.eye(dim, dtype=complex),
        atol=TOL
    ):
        raise AssertionError(
            f"Les opérateurs de Kraus de {label} ne sont pas complets."
        )

    validate_or_raise(result, f"sortie de {label}")
    return result


def dephasing_channel(rho):
    """
    Déphasage complet dans la base computationnelle :
        Phi(rho)=sum_i |i><i| rho |i><i|
    """
    dim = rho.shape[0]
    kraus = []

    for i in range(dim):
        projector = np.zeros((dim, dim), dtype=complex)
        projector[i, i] = 1.0
        kraus.append(projector)

    return apply_kraus(
        rho,
        kraus,
        "déphasage"
    )


def amplitude_damping_qutrit(rho, probability):
    """
    Amortissement d'amplitude à trois niveaux.

    Les niveaux |1> et |2> se relaxent vers |0>.
    Les opérateurs de Kraus satisfont sum K†K=I.
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError("La probabilité doit appartenir à [0,1].")

    p = probability

    K0 = np.diag(
        [1.0, np.sqrt(1.0 - p), np.sqrt(1.0 - p)]
    ).astype(complex)

    K1 = np.zeros((3, 3), dtype=complex)
    K1[0, 1] = np.sqrt(p)

    K2 = np.zeros((3, 3), dtype=complex)
    K2[0, 2] = np.sqrt(p)

    return apply_kraus(
        rho,
        [K0, K1, K2],
        "amortissement d'amplitude"
    )


def replacer_channel(rho, tau):
    """
    Canal remplaçant :
        R_tau(rho)=Tr(rho)*tau

    Pour un état normalisé, toute entrée devient tau.
    Ce canal CPTP efface toute distinction entre rho et tau.
    """
    return np.trace(rho) * tau


# ============================================================
# 6. AUDIT DES TRANSFORMATIONS
# ============================================================

def compare_transformation(label, rho, tau, rho_out, tau_out):
    validate_or_raise(rho_out, f"{label}: rho_out")
    validate_or_raise(tau_out, f"{label}: tau_out")

    signature_before = normalized_nonzero_spectrum(rho, tau)
    signature_after = normalized_nonzero_spectrum(rho_out, tau_out)

    delta_signature = spectrum_distance(
        signature_before,
        signature_after
    )

    distance_before = trace_distance(rho, tau)
    distance_after = trace_distance(rho_out, tau_out)

    if signature_after is None:
        signature_status = "INDEFINIE: contraste effacé"
    elif delta_signature is not None and delta_signature < TOL:
        signature_status = "CONSERVÉE"
    else:
        signature_status = "MODIFIÉE"

    return {
        "transformation": label,
        "signature_distance": delta_signature,
        "signature_status": signature_status,
        "trace_distance_before": distance_before,
        "trace_distance_after": distance_after,
        "contractivity_margin": distance_before - distance_after,
        "contrast_trace_norm_before": 2.0 * distance_before,
        "contrast_trace_norm_after": 2.0 * distance_after,
    }


# ============================================================
# 7. EXÉCUTION DES CAS DE TEST
# ============================================================

def run_transformation_audit(rho, tau):
    dim = rho.shape[0]
    initial_signature = normalized_nonzero_spectrum(rho, tau)

    results = []

    # 1. Transformation unitaire.
    U = random_unitary(dim)
    rho_u = U @ rho @ U.conj().T
    tau_u = U @ tau @ U.conj().T

    results.append(
        compare_transformation(
            "UNITAIRE",
            rho,
            tau,
            rho_u,
            tau_u
        )
    )

    # 2. Plongement isométrique.
    V = canonical_isometry(dim, 6)
    rho_v = V @ rho @ V.conj().T
    tau_v = V @ tau @ V.conj().T

    results.append(
        compare_transformation(
            "ISOMETRIE_3_VERS_6",
            rho,
            tau,
            rho_v,
            tau_v
        )
    )

    # 3. Contraction radiale autour de tau.
    rho_s = scale_channel(
        rho,
        tau,
        lam=SCALE_TEST,
        alpha=1.5
    )

    results.append(
        compare_transformation(
            "CONTRACTION_RADIALE",
            rho,
            tau,
            rho_s,
            tau
        )
    )

    # 4. Déphasage : rho et tau subissent le même canal.
    rho_d = dephasing_channel(rho)
    tau_d = dephasing_channel(tau)

    results.append(
        compare_transformation(
            "DEPHASAGE_CPTP",
            rho,
            tau,
            rho_d,
            tau_d
        )
    )

    # 5. Amortissement d'amplitude : rho et tau subissent le même canal.
    rho_a = amplitude_damping_qutrit(
        rho,
        DAMPING_PROBABILITY
    )

    tau_a = amplitude_damping_qutrit(
        tau,
        DAMPING_PROBABILITY
    )

    results.append(
        compare_transformation(
            "AMPLITUDE_DAMPING_CPTP",
            rho,
            tau,
            rho_a,
            tau_a
        )
    )

    # 6. Canal remplaçant : l'invariant normalisé devient indéfini.
    rho_r = replacer_channel(rho, tau)
    tau_r = replacer_channel(tau, tau)

    results.append(
        compare_transformation(
            "REPLACER_CPTP",
            rho,
            tau,
            rho_r,
            tau_r
        )
    )

    return results


# ============================================================
# 8. AUDIT DE PERSISTANCE MULTI-ÉCHELLE
# ============================================================

def run_persistence_audit(rho, tau):
    records = []

    initial_norm = trace_norm_hermitian(
        contrast(rho, tau)
    )

    max_error = 0.0

    for alpha in ALPHA_VALUES:
        for lam in SCALE_VALUES:
            rho_lam = scale_channel(
                rho,
                tau,
                lam,
                alpha
            )

            kappa_measured = trace_norm_hermitian(
                contrast(rho_lam, tau)
            )

            gamma = lam ** alpha
            kappa_theoretical = gamma * initial_norm

            error = abs(
                kappa_measured - kappa_theoretical
            )

            max_error = max(max_error, error)

            signature = normalized_nonzero_spectrum(
                rho_lam,
                tau
            )

            signature_delta = spectrum_distance(
                normalized_nonzero_spectrum(rho, tau),
                signature
            )

            records.append({
                "alpha": alpha,
                "lambda": lam,
                "kappa_measured": kappa_measured,
                "kappa_theoretical": kappa_theoretical,
                "error": error,
                "signature_defined": signature is not None,
                "signature_deviation": signature_delta
            })

    return records, initial_norm, max_error


# ============================================================
# 9. TESTS AUTOMATIQUES
# ============================================================

def run_tests(rho, tau, transformation_results, persistence_records,
              persistence_error):
    print("\n" + "=" * 78)
    print("TESTS AUTOMATIQUES V5")
    print("=" * 78)

    validate_or_raise(rho, "rho initial")
    validate_or_raise(tau, "tau initial")
    print("[OK] Etat initial et reference : matrices densite valides.")

    initial_signature = normalized_nonzero_spectrum(rho, tau)
    expected = np.array([0.5, -0.25, -0.25])

    if initial_signature is None:
        raise AssertionError("Signature initiale indéfinie.")

    if not np.allclose(initial_signature, expected, atol=1e-10):
        raise AssertionError(
            f"Signature initiale inattendue : {initial_signature}"
        )

    print("[OK] Signature qutrit de référence : [0.5, -0.25, -0.25].")

    lookup = {
        item["transformation"]: item
        for item in transformation_results
    }

    # Invariances exactes attendues.
    for label in [
        "UNITAIRE",
        "ISOMETRIE_3_VERS_6",
        "CONTRACTION_RADIALE"
    ]:
        delta = lookup[label]["signature_distance"]

        if delta is None or delta > 1e-9:
            raise AssertionError(
                f"Invariance attendue non respectée : {label}"
            )

        print(
            f"[OK] Signature conservée : {label} "
            f"(écart={delta:.3e})."
        )

    # Les canaux CPTP de déphasage et d'amortissement
    # doivent montrer une contraction de la distance de trace.
    for label in [
        "DEPHASAGE_CPTP",
        "AMPLITUDE_DAMPING_CPTP",
        "REPLACER_CPTP"
    ]:
        item = lookup[label]
        margin = item["contractivity_margin"]

        if margin < -1e-9:
            raise AssertionError(
                f"Non-contractivité numérique détectée : {label}"
            )

        print(
            f"[OK] Contractivité de la distance de trace : {label} "
            f"(marge={margin:.6f})."
        )

    # Déphasage et amortissement modifient la signature normalisée.
    for label in [
        "DEPHASAGE_CPTP",
        "AMPLITUDE_DAMPING_CPTP"
    ]:
        delta = lookup[label]["signature_distance"]

        if delta is None or delta < 1e-6:
            raise AssertionError(
                f"Le changement de signature attendu n'est pas détecté : {label}"
            )

        print(
            f"[OK] Limite de l'invariance spectrale détectée : {label} "
            f"(écart={delta:.6f})."
        )

    # Le canal remplaçant efface le contraste.
    replacer_signature = lookup["REPLACER_CPTP"]["signature_distance"]

    if replacer_signature is not None:
        raise AssertionError(
            "Le canal remplaçant aurait dû rendre la signature indéfinie."
        )

    if lookup["REPLACER_CPTP"]["trace_distance_after"] > 1e-10:
        raise AssertionError(
            "Le canal remplaçant n'a pas effacé le contraste."
        )

    print(
        "[OK] Canal remplaçant : contraste nul, "
        "invariant normalisé indéfini."
    )

    if persistence_error > 1e-9:
        raise AssertionError(
            "Echec de la loi de persistance multi-échelle."
        )

    print(
        f"[OK] Persistance multi-échelle : "
        f"erreur maximale={persistence_error:.3e}."
    )

    print("\nTous les tests V5 sont réussis.")


# ============================================================
# 10. TABLEAU COMPARATIF
# ============================================================

def print_transformation_table(results):
    print("\n" + "=" * 126)
    print("COMPARAISON DES TRANSFORMATIONS")
    print("=" * 126)

    print(
        f"{'Transformation':<27}"
        f"{'Statut signature':<25}"
        f"{'Ecart spectral':>16}"
        f"{'D avant':>13}"
        f"{'D après':>13}"
        f"{'Marge contraction':>20}"
    )
    print("-" * 126)

    for item in results:
        delta = item["signature_distance"]
        delta_text = "indefinie" if delta is None else f"{delta:.6f}"

        print(
            f"{item['transformation']:<27}"
            f"{item['signature_status']:<25}"
            f"{delta_text:>16}"
            f"{item['trace_distance_before']:>13.6f}"
            f"{item['trace_distance_after']:>13.6f}"
            f"{item['contractivity_margin']:>20.6f}"
        )

    print("-" * 126)


# ============================================================
# 11. GRAPHIQUE DES SIGNATURES
# ============================================================

def plot_signature_comparison(rho, tau, results):
    labels = ["Initial"]

    signatures = [
        normalized_nonzero_spectrum(rho, tau)
    ]

    # Reconstruire les transformations utilisées pour l'affichage.
    dim = rho.shape[0]

    U = random_unitary(dim)
    labels.append("Unitaire")
    signatures.append(
        normalized_nonzero_spectrum(
            U @ rho @ U.conj().T,
            U @ tau @ U.conj().T
        )
    )

    V = canonical_isometry(dim, 6)
    labels.append("Isométrie")
    signatures.append(
        normalized_nonzero_spectrum(
            V @ rho @ V.conj().T,
            V @ tau @ V.conj().T
        )
    )

    rho_s = scale_channel(rho, tau, SCALE_TEST, 1.5)
    labels.append("Contraction")
    signatures.append(
        normalized_nonzero_spectrum(rho_s, tau)
    )

    labels.append("Déphasage")
    signatures.append(
        normalized_nonzero_spectrum(
            dephasing_channel(rho),
            dephasing_channel(tau)
        )
    )

    labels.append("Amplitude damping")
    signatures.append(
        normalized_nonzero_spectrum(
            amplitude_damping_qutrit(rho, DAMPING_PROBABILITY),
            amplitude_damping_qutrit(tau, DAMPING_PROBABILITY)
        )
    )

    max_rank = max(
        len(s) for s in signatures if s is not None
    )

    matrix = np.full(
        (len(labels), max_rank),
        np.nan
    )

    for i, signature in enumerate(signatures):
        if signature is not None:
            matrix[i, :len(signature)] = signature

    plt.figure(figsize=(11, 6))

    for j in range(max_rank):
        plt.plot(
            labels,
            matrix[:, j],
            marker="o",
            linewidth=1.8,
            label=f"Valeur propre {j + 1}"
        )

    plt.axhline(0.0, linewidth=0.8)
    plt.ylabel("Valeurs propres du contraste normalisé")
    plt.title("V5 — Conservation et transformation de la signature")
    plt.xticks(rotation=15)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "v5_signature_channels.png"
    plt.savefig(output, dpi=180)
    plt.close()

    print(f"Graphique enregistré : {output}")


# ============================================================
# 12. GRAPHIQUE DE CONTRACTIVITÉ
# ============================================================

def plot_trace_distance(results):
    labels = [
        item["transformation"]
        for item in results
    ]

    before = [
        item["trace_distance_before"]
        for item in results
    ]

    after = [
        item["trace_distance_after"]
        for item in results
    ]

    x = np.arange(len(labels))
    width = 0.36

    plt.figure(figsize=(12, 6))

    plt.bar(
        x - width / 2,
        before,
        width,
        label="Avant transformation"
    )

    plt.bar(
        x + width / 2,
        after,
        width,
        label="Après transformation"
    )

    plt.xticks(
        x,
        labels,
        rotation=20,
        ha="right"
    )

    plt.ylabel("Distance de trace")
    plt.title("V5 — Contractivité de la distinction entre rho et tau")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "v5_trace_distance_contractivity.png"
    plt.savefig(output, dpi=180)
    plt.close()

    print(f"Graphique enregistré : {output}")


# ============================================================
# 13. GRAPHIQUE DE PERSISTANCE MULTI-ÉCHELLE
# ============================================================

def plot_persistence(rho, tau):
    initial_norm = trace_norm_hermitian(
        contrast(rho, tau)
    )

    lambdas = np.linspace(0.0, 1.0, 200)

    plt.figure(figsize=(10, 6))

    for alpha in ALPHA_VALUES:
        values = [
            (lam ** alpha) * initial_norm
            for lam in lambdas
        ]

        plt.plot(
            lambdas,
            values,
            linewidth=2,
            label=f"alpha={alpha}"
        )

    plt.xlabel("Résolution lambda")
    plt.ylabel("Norme de trace du contraste")
    plt.title("V5 — Persistance multi-échelle du Percepton")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "v5_multiscale_persistence.png"
    plt.savefig(output, dpi=180)
    plt.close()

    print(f"Graphique enregistré : {output}")


# ============================================================
# 14. EXPORT JSON
# ============================================================

def export_results(rho, tau, transformation_results,
                   persistence_records, persistence_error):

    initial_signature = normalized_nonzero_spectrum(rho, tau)

    def clean(item):
        return item

    report = {
        "project": "Holo-resolution",
        "version": "5.0",
        "purpose": (
            "Audit de la portée de l'invariant normalisé du contraste "
            "sous transformations unitaires, isométriques et canaux CPTP."
        ),
        "initial_dimension": int(rho.shape[0]),
        "initial_contrast_trace_norm": trace_norm_hermitian(
            contrast(rho, tau)
        ),
        "initial_normalized_nonzero_spectrum": (
            initial_signature.tolist()
            if initial_signature is not None
            else None
        ),
        "persistence_max_error": persistence_error,
        "transformations": [
            clean(item) for item in transformation_results
        ],
        "persistence": persistence_records,
        "interpretation": {
            "exact_invariance": [
                "unitary conjugation",
                "isometric embedding with transported reference",
                "radial contraction toward the same reference"
            ],
            "not_exactly_invariant_under_general_cptp": [
                "dephasing",
                "amplitude damping",
                "replacer channel"
            ],
            "general_cptp_property": (
                "Trace distance between rho and tau is contractive."
            ),
            "universal_scope": (
                "The normalized spectral contrast is invariant only "
                "under the tested admissible transformation class, "
                "not under every CPTP channel."
            )
        }
    }

    output = OUTPUT_DIR / "v5_audit_results.json"

    with open(output, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Rapport JSON enregistré : {output}")


# ============================================================
# 15. SYNTHÈSE THÉORIQUE
# ============================================================

def print_theoretical_summary(rho, tau, results):
    signature = normalized_nonzero_spectrum(rho, tau)
    kappa = trace_norm_hermitian(contrast(rho, tau))

    print("\n" + "=" * 78)
    print("SYNTHÈSE THÉORIQUE V5")
    print("=" * 78)

    print("\nSignature structurelle initiale :")
    for i, value in enumerate(signature, start=1):
        print(f"  Valeur propre {i} : {value:.8f}")

    print(f"\nNorme de trace du contraste initial : {kappa:.8f}")
    print(f"Distance de trace initiale : {0.5 * kappa:.8f}")

    print("\nPortée de l'invariance exacte :")
    for item in results:
        delta = item["signature_distance"]
        text_delta = "indéfinie" if delta is None else f"{delta:.8f}"
        print(
            f"  {item['transformation']:<27}"
            f"{item['signature_status']:<27}"
            f"écart={text_delta}"
        )

    print("\nConclusion mathématique :")
    print(
        "  1. Le spectre normalisé est conservé sous conjugaison unitaire."
    )
    print(
        "  2. Il est conservé sous plongement isométrique si rho et tau "
        "sont transportés ensemble."
    )
    print(
        "  3. Il est conservé sous contraction radiale autour du même tau."
    )
    print(
        "  4. Il n'est pas invariant sous tout canal CPTP."
    )
    print(
        "  5. La distance de trace, contrairement au spectre normalisé, "
        "est contractante sous les canaux CPTP."
    )
    print(
        "  6. Un canal remplaçant peut effacer totalement le contraste ; "
        "aucun invariant d'état non trivial ne peut résister à cette "
        "transformation universelle."
    )

    print("\nFormulation retenue :")
    print(
        "  Invariant structurel relatif à une classe admissible "
        "de transformations, accompagné d'une monotone universelle "
        "de distinguabilité."
    )


# ============================================================
# 16. PROGRAMME PRINCIPAL
# ============================================================

def main():
    print("=" * 78)
    print("HOLO-RESOLUTION — AUDIT DE PORTÉE DE L'INVARIANT V5")
    print("=" * 78)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rho, tau = create_initial_pair()

    print("\nDimension initiale :", rho.shape[0])

    initial_signature = normalized_nonzero_spectrum(rho, tau)

    print(
        "Norme de trace du contraste :",
        f"{trace_norm_hermitian(contrast(rho, tau)):.8f}"
    )

    print(
        "Spectre normalisé :",
        np.array2string(initial_signature, precision=8)
    )

    print("\n1. Audit des transformations")

    transformation_results = run_transformation_audit(
        rho,
        tau
    )

    print_transformation_table(
        transformation_results
    )

    print("\n2. Audit de persistance multi-échelle")

    persistence_records, initial_norm, persistence_error = (
        run_persistence_audit(rho, tau)
    )

    print(
        f"Norme de contraste initiale : {initial_norm:.8f}"
    )

    print(
        f"Erreur maximale de persistance : "
        f"{persistence_error:.3e}"
    )

    print("\n3. Tests automatiques")

    run_tests(
        rho,
        tau,
        transformation_results,
        persistence_records,
        persistence_error
    )

    print("\n4. Production des graphiques")

    plot_signature_comparison(
        rho,
        tau,
        transformation_results
    )

    plot_trace_distance(
        transformation_results
    )

    plot_persistence(
        rho,
        tau
    )

    print("\n5. Archivage")

    export_results(
        rho,
        tau,
        transformation_results,
        persistence_records,
        persistence_error
    )

    print_theoretical_summary(
        rho,
        tau,
        transformation_results
    )

    print("\n" + "=" * 78)
    print("AUDIT HOLO-RÉSOLUTION V5 TERMINÉ")
    print("Résultats :", OUTPUT_DIR)
    print("=" * 78)


if __name__ == "__main__":
    main()
