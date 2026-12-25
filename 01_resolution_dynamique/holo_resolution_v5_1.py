"""
HOLO-RESOLUTION — V5.1 — AUDIT DE PORTÉE DE L'INVARIANT DU PERCEPTON
====================================================================

V5.1 prolonge l'audit V5 sans modifier le fichier ni les résultats V5.

Candidat structurel :

    Q = rho - tau
    Q_hat = Q / ||Q||_1
    U_P = classe spectrale de Q_hat modulo conjugaison unitaire
          et plongement isométrique.

Trois propriétés sont distinguées :
    1. invariance exacte sous une classe de transformations admissibles ;
    2. contraction de la distance de trace sous les canaux CPTP ;
    3. effacement du contraste par un canal remplaçant.

RENFORCEMENTS V5.1 :
    A. Construction explicite des opérateurs de Kraus du canal remplaçant,
       vérification de leur complétude et comparaison avec la formule directe.
    B. Test automatique de la limite lambda=0 : contraste nul et signature
       normalisée indéfinie.
    C. Graphique spectral comprenant explicitement les cas lambda=0 et
       canal remplaçant, annotés comme signatures indéfinies.

IMPORTANT :
Aucun invariant non trivial dépendant de la paire d'états ne peut rester
exactement inchangé sous TOUS les canaux CPTP appliqués aux deux états.
Un canal remplaçant commun envoie toute paire (rho, tau) vers (omega, omega)
et efface donc toute distinction initiale.

Le programme porte sur des matrices densité et des canaux quantiques.
Il ne simule ni activité cérébrale, ni physiologie, ni conscience.

Dépendances : numpy, matplotlib
Exécution : python holo_resolution_v5_1.py

Les résultats sont écrits dans results_holo_v5_1/, à côté de ce fichier.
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
SCALE_TEST_ALPHA = 1.5
DAMPING_PROBABILITY = 0.35

TOL = 1e-10
OUTPUT_DIR = Path(__file__).resolve().parent / "results_holo_v5_1"


# ============================================================
# 2. VALIDATION ET MESURES
# ============================================================

def validate_density_matrix(rho, tol=TOL):
    """Vérifie qu'une matrice est une matrice densité normalisée."""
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
    """Norme de trace d'une matrice hermitienne, à tolérance numérique."""
    matrix = np.asarray(matrix, dtype=complex)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("La norme de trace exige une matrice carrée.")

    hermitian_error = np.linalg.norm(matrix - matrix.conj().T, ord="fro")
    if hermitian_error > 100.0 * TOL:
        raise ValueError(
            "La matrice fournie à trace_norm_hermitian n'est pas hermitienne : "
            f"résidu={hermitian_error:.3e}."
        )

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

    Renvoie None si Q=0 : la normalisation n'est alors pas définie.
    Le seuil est appliqué aux valeurs propres après normalisation.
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
    """Distance euclidienne des spectres non nuls, après ajout de zéros."""
    if spec_a is None or spec_b is None:
        return None

    length = max(len(spec_a), len(spec_b))
    a = np.pad(spec_a, (0, length - len(spec_a)))
    b = np.pad(spec_b, (0, length - len(spec_b)))

    return float(np.linalg.norm(a - b))


def kraus_completeness_residual(kraus_operators, dim):
    """Résidu de Frobenius de sum_k K_k^dagger K_k - I."""
    completeness = np.zeros((dim, dim), dtype=complex)

    for operator in kraus_operators:
        operator = np.asarray(operator, dtype=complex)
        if operator.shape != (dim, dim):
            raise ValueError("Tous les opérateurs de Kraus doivent être carrés de dimension dim.")
        completeness += operator.conj().T @ operator

    return float(
        np.linalg.norm(
            completeness - np.eye(dim, dtype=complex),
            ord="fro"
        )
    )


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

    Pour des états de trace 1, il s'agit du mélange convexe du canal
    identité et du canal remplaçant par tau.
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
# 5. CANAUX CPTP ET OPÉRATEURS DE KRAUS
# ============================================================

def apply_kraus(rho, kraus_operators, label):
    """
    Applique Phi(rho)=sum_k K_k rho K_k^dagger.
    Vérifie sum_k K_k^dagger K_k=I et valide la sortie.
    """
    rho = np.asarray(rho, dtype=complex)
    dim = rho.shape[0]

    if rho.shape != (dim, dim):
        raise ValueError("L'entrée du canal de Kraus doit être carrée.")

    completeness = np.zeros((dim, dim), dtype=complex)
    result = np.zeros_like(rho, dtype=complex)

    for K in kraus_operators:
        K = np.asarray(K, dtype=complex)
        if K.shape != (dim, dim):
            raise ValueError(f"Opérateur de Kraus de dimension incorrecte dans {label}.")
        completeness += K.conj().T @ K
        result += K @ rho @ K.conj().T

    if not np.allclose(
        completeness,
        np.eye(dim, dtype=complex),
        atol=TOL
    ):
        residual = np.linalg.norm(
            completeness - np.eye(dim, dtype=complex),
            ord="fro"
        )
        raise AssertionError(
            f"Les opérateurs de Kraus de {label} ne sont pas complets : "
            f"résidu={residual:.3e}."
        )

    validate_or_raise(result, f"sortie de {label}")
    return result


def dephasing_channel(rho):
    """Déphasage complet dans la base computationnelle."""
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
    if rho.shape != (3, 3):
        raise ValueError("L'amortissement défini ici exige un qutrit 3x3.")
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


def replacer_kraus_operators(tau, tol=TOL):
    """
    Construit explicitement une représentation de Kraus de

        R_tau(X) = Tr(X) tau.

    Si tau = sum_a q_a |u_a><u_a|, alors

        K_(a,j) = sqrt(q_a) |u_a><e_j|

    pour tous les vecteurs propres a et vecteurs de base j.
    On obtient sum_(a,j) K_(a,j)^dagger K_(a,j) = I.
    """
    tau = np.asarray(tau, dtype=complex)
    validate_or_raise(tau, "référence du canal remplaçant")

    dim = tau.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(tau)

    # Les petites valeurs négatives dues à l'arrondi sont ramenées à zéro.
    if np.min(eigenvalues) < -tol:
        raise ValueError("La référence tau doit être positive semidéfinie.")

    eigenvalues = np.clip(eigenvalues, 0.0, None)
    eigenvalue_sum = float(np.sum(eigenvalues))
    if not np.isclose(eigenvalue_sum, 1.0, atol=tol):
        raise AssertionError("Les valeurs propres de tau ne somment pas à 1.")

    basis = np.eye(dim, dtype=complex)
    kraus = []

    for a, q_a in enumerate(eigenvalues):
        if q_a <= tol:
            continue

        u_a = eigenvectors[:, a]
        for j in range(dim):
            e_j = basis[:, j]
            operator = np.sqrt(q_a) * np.outer(u_a, e_j.conj())
            kraus.append(operator)

    if not kraus:
        raise AssertionError("La construction du canal remplaçant n'a produit aucun Kraus.")

    residual = kraus_completeness_residual(kraus, dim)
    if residual > 100.0 * tol:
        raise AssertionError(
            "La représentation de Kraus du canal remplaçant n'est pas complète : "
            f"résidu={residual:.3e}."
        )

    return kraus


def replacer_channel_direct(rho, tau):
    """Formule directe R_tau(rho)=Tr(rho)*tau."""
    return np.trace(rho) * tau


def replacer_channel_kraus(rho, kraus_operators):
    """Application du canal remplaçant via les opérateurs de Kraus explicites."""
    return apply_kraus(
        rho,
        kraus_operators,
        "canal remplaçant (Kraus explicites)"
    )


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


def run_transformation_audit(rho, tau):
    dim = rho.shape[0]
    results = []
    diagnostics = {}

    # 1. Transformation unitaire commune.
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

    # 2. Plongement isométrique commun.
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

    # 3. Contraction radiale autour de la même référence.
    rho_s = scale_channel(
        rho,
        tau,
        lam=SCALE_TEST,
        alpha=SCALE_TEST_ALPHA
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

    # 5. Amortissement d'amplitude : même canal sur rho et tau.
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

    # 6. Canal remplaçant avec représentation de Kraus explicite.
    replacer_kraus = replacer_kraus_operators(tau)
    rho_r = replacer_channel_kraus(rho, replacer_kraus)
    tau_r = replacer_channel_kraus(tau, replacer_kraus)

    rho_r_direct = replacer_channel_direct(rho, tau)
    tau_r_direct = replacer_channel_direct(tau, tau)

    direct_rho_error = float(
        np.linalg.norm(rho_r - rho_r_direct, ord="fro")
    )
    direct_tau_error = float(
        np.linalg.norm(tau_r - tau_r_direct, ord="fro")
    )
    completeness_error = kraus_completeness_residual(
        replacer_kraus,
        dim
    )

    if direct_rho_error > 100.0 * TOL or direct_tau_error > 100.0 * TOL:
        raise AssertionError(
            "La représentation de Kraus ne reproduit pas la formule directe "
            "du canal remplaçant."
        )

    diagnostics["replacer_kraus"] = {
        "kraus_operator_count": len(replacer_kraus),
        "completeness_frobenius_residual": completeness_error,
        "direct_formula_rho_frobenius_error": direct_rho_error,
        "direct_formula_tau_frobenius_error": direct_tau_error,
        "kraus_representation_validated": True,
    }

    results.append(
        compare_transformation(
            "REPLACER_CPTP",
            rho,
            tau,
            rho_r,
            tau_r
        )
    )

    return results, diagnostics


# ============================================================
# 7. AUDIT DE PERSISTANCE MULTI-ÉCHELLE
# ============================================================

def run_persistence_audit(rho, tau):
    records = []

    initial_norm = trace_norm_hermitian(
        contrast(rho, tau)
    )

    initial_signature = normalized_nonzero_spectrum(rho, tau)
    max_error = 0.0
    lambda_zero_records = []

    for alpha in ALPHA_VALUES:
        for lam in SCALE_VALUES:
            rho_lam = scale_channel(
                rho,
                tau,
                lam,
                alpha
            )

            q_lam = contrast(rho_lam, tau)
            kappa_measured = trace_norm_hermitian(q_lam)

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
                initial_signature,
                signature
            )

            record = {
                "alpha": alpha,
                "lambda": lam,
                "gamma": gamma,
                "kappa_measured": kappa_measured,
                "kappa_theoretical": kappa_theoretical,
                "error": error,
                "signature_defined": signature is not None,
                "signature_deviation": signature_delta,
            }
            records.append(record)

            if lam == 0.0:
                lambda_zero_records.append({
                    "alpha": alpha,
                    "contrast_trace_norm": kappa_measured,
                    "signature_defined": signature is not None,
                    "rho_equals_tau": bool(np.allclose(rho_lam, tau, atol=TOL)),
                })

    return records, initial_norm, max_error, lambda_zero_records


# ============================================================
# 8. TESTS AUTOMATIQUES
# ============================================================

def run_tests(rho, tau, transformation_results, replacer_diagnostics,
              persistence_records, persistence_error, lambda_zero_records):
    print("\n" + "=" * 82)
    print("TESTS AUTOMATIQUES V5.1")
    print("=" * 82)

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

    # Invariances exactes attendues pour lambda strictement positif.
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

    # Contractivité de la distance de trace.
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

    # Les deux canaux non unitaires doivent modifier la signature pour ce cas.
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

    # Vérification explicite des opérateurs de Kraus du remplacement.
    kraus_info = replacer_diagnostics["replacer_kraus"]
    if not kraus_info["kraus_representation_validated"]:
        raise AssertionError("La représentation de Kraus du remplaçant n'est pas validée.")
    if kraus_info["completeness_frobenius_residual"] > 100.0 * TOL:
        raise AssertionError("La complétude des Kraus du remplaçant échoue.")
    if kraus_info["direct_formula_rho_frobenius_error"] > 100.0 * TOL:
        raise AssertionError("Le résultat Kraus diffère de la formule directe pour rho.")
    if kraus_info["direct_formula_tau_frobenius_error"] > 100.0 * TOL:
        raise AssertionError("Le résultat Kraus diffère de la formule directe pour tau.")

    print(
        "[OK] Canal remplaçant : "
        f"{kraus_info['kraus_operator_count']} opérateurs de Kraus, "
        f"résidu de complétude={kraus_info['completeness_frobenius_residual']:.3e}."
    )
    print(
        "[OK] Kraus et formule directe concordent : "
        f"erreurs rho={kraus_info['direct_formula_rho_frobenius_error']:.3e}, "
        f"tau={kraus_info['direct_formula_tau_frobenius_error']:.3e}."
    )

    # Effacement du contraste par le canal remplaçant.
    replacer_item = lookup["REPLACER_CPTP"]
    if replacer_item["signature_distance"] is not None:
        raise AssertionError(
            "Le canal remplaçant aurait dû rendre la signature indéfinie."
        )
    if replacer_item["trace_distance_after"] > 1e-10:
        raise AssertionError(
            "Le canal remplaçant n'a pas effacé le contraste."
        )

    print(
        "[OK] Canal remplaçant : contraste nul, "
        "invariant normalisé indéfini."
    )

    # Test spécifique de lambda=0 pour chaque exposant alpha.
    if len(lambda_zero_records) != len(ALPHA_VALUES):
        raise AssertionError("Le nombre de cas lambda=0 est incorrect.")

    for record in lambda_zero_records:
        if record["signature_defined"]:
            raise AssertionError(
                f"La signature devrait être indéfinie pour alpha={record['alpha']} à lambda=0."
            )
        if record["contrast_trace_norm"] > 1e-10:
            raise AssertionError(
                f"Le contraste devrait être nul pour alpha={record['alpha']} à lambda=0."
            )
        if not record["rho_equals_tau"]:
            raise AssertionError(
                f"rho_lambda devrait être égal à tau pour alpha={record['alpha']} à lambda=0."
            )

    print(
        "[OK] Limite lambda=0 : pour les cinq alpha, "
        "rho_lambda=tau, contraste nul et signature indéfinie."
    )

    if persistence_error > 1e-9:
        raise AssertionError(
            "Echec de la loi de persistance multi-échelle."
        )

    print(
        f"[OK] Persistance multi-échelle : "
        f"erreur maximale={persistence_error:.3e}."
    )

    print("\nTous les tests V5.1 sont réussis.")


# ============================================================
# 9. TABLEAU COMPARATIF
# ============================================================

def print_transformation_table(results):
    print("\n" + "=" * 132)
    print("COMPARAISON DES TRANSFORMATIONS")
    print("=" * 132)

    print(
        f"{'Transformation':<29}"
        f"{'Statut signature':<31}"
        f"{'Ecart spectral':>16}"
        f"{'D avant':>13}"
        f"{'D après':>13}"
        f"{'Marge contraction':>20}"
    )
    print("-" * 132)

    for item in results:
        delta = item["signature_distance"]
        delta_text = "indefinie" if delta is None else f"{delta:.6f}"

        print(
            f"{item['transformation']:<29}"
            f"{item['signature_status']:<31}"
            f"{delta_text:>16}"
            f"{item['trace_distance_before']:>13.6f}"
            f"{item['trace_distance_after']:>13.6f}"
            f"{item['contractivity_margin']:>20.6f}"
        )

    print("-" * 132)


# ============================================================
# 10. GRAPHIQUE DES SIGNATURES
# ============================================================

def plot_signature_comparison(rho, tau):
    labels = [
        "Initial",
        "Unitaire",
        "Isométrie",
        "Contraction",
        "Déphasage",
        "Amplitude\ndamping",
        "lambda = 0",
        "Canal\nremplaçant",
    ]

    signatures = [
        normalized_nonzero_spectrum(rho, tau)
    ]

    dim = rho.shape[0]

    U = random_unitary(dim)
    signatures.append(
        normalized_nonzero_spectrum(
            U @ rho @ U.conj().T,
            U @ tau @ U.conj().T
        )
    )

    V = canonical_isometry(dim, 6)
    signatures.append(
        normalized_nonzero_spectrum(
            V @ rho @ V.conj().T,
            V @ tau @ V.conj().T
        )
    )

    rho_s = scale_channel(rho, tau, SCALE_TEST, SCALE_TEST_ALPHA)
    signatures.append(
        normalized_nonzero_spectrum(rho_s, tau)
    )

    signatures.append(
        normalized_nonzero_spectrum(
            dephasing_channel(rho),
            dephasing_channel(tau)
        )
    )

    signatures.append(
        normalized_nonzero_spectrum(
            amplitude_damping_qutrit(rho, DAMPING_PROBABILITY),
            amplitude_damping_qutrit(tau, DAMPING_PROBABILITY)
        )
    )

    rho_zero = scale_channel(rho, tau, 0.0, SCALE_TEST_ALPHA)
    signatures.append(
        normalized_nonzero_spectrum(rho_zero, tau)
    )

    replacer_kraus = replacer_kraus_operators(tau)
    signatures.append(
        normalized_nonzero_spectrum(
            replacer_channel_kraus(rho, replacer_kraus),
            replacer_channel_kraus(tau, replacer_kraus)
        )
    )

    max_rank = max(
        len(signature) for signature in signatures if signature is not None
    )

    matrix = np.full(
        (len(labels), max_rank),
        np.nan
    )

    for i, signature in enumerate(signatures):
        if signature is not None:
            matrix[i, :len(signature)] = signature

    plt.figure(figsize=(13, 6.5))
    x_positions = np.arange(len(labels))

    # Coordonnées numériques explicites : elles préservent les deux
    # catégories singulières même si leurs valeurs spectrales sont NaN.
    for j in range(max_rank):
        plt.plot(
            x_positions,
            matrix[:, j],
            marker="o",
            linewidth=1.8,
            label=f"Valeur propre {j + 1}"
        )

    plt.axhline(0.0, linewidth=0.8)
    plt.ylabel("Valeurs propres du contraste normalisé")
    plt.title("V5.1 — Conservation, modification et indétermination de la signature")
    plt.xticks(x_positions, labels, rotation=12)
    plt.xlim(-0.35, len(labels) - 0.65)
    plt.ylim(-0.42, 0.62)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")

    # Les deux cas singuliers sont explicitement annotés : aucun spectre
    # normalisé n'existe lorsque le contraste est exactement nul.
    plt.annotate(
        "contraste nul\nsignature indéfinie",
        xy=(6, 0.0),
        xytext=(5.65, 0.43),
        ha="center",
        arrowprops={"arrowstyle": "->", "linewidth": 0.9}
    )
    plt.annotate(
        "contraste nul\nsignature indéfinie",
        xy=(7, 0.0),
        xytext=(7.0, -0.34),
        ha="center",
        arrowprops={"arrowstyle": "->", "linewidth": 0.9}
    )

    plt.tight_layout()

    output = OUTPUT_DIR / "v5_1_signature_channels_and_singular_cases.png"
    plt.savefig(output, dpi=180)
    plt.close()

    print(f"Graphique enregistré : {output}")


# ============================================================
# 11. GRAPHIQUE DE CONTRACTIVITÉ
# ============================================================

def plot_trace_distance(results):
    labels = [
        item["transformation"].replace("_", "\n")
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

    plt.figure(figsize=(12.5, 6.5))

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
        rotation=0,
        ha="center"
    )

    plt.ylabel("Distance de trace")
    plt.title("V5.1 — Contractivité de la distinction entre rho et tau")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "v5_1_trace_distance_contractivity.png"
    plt.savefig(output, dpi=180)
    plt.close()

    print(f"Graphique enregistré : {output}")


# ============================================================
# 12. GRAPHIQUE DE PERSISTANCE MULTI-ÉCHELLE
# ============================================================

def plot_persistence(rho, tau):
    initial_norm = trace_norm_hermitian(
        contrast(rho, tau)
    )

    lambdas = np.linspace(0.0, 1.0, 200)

    plt.figure(figsize=(10.5, 6.2))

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
    plt.title("V5.1 — Persistance multi-échelle du contraste")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "v5_1_multiscale_persistence.png"
    plt.savefig(output, dpi=180)
    plt.close()

    print(f"Graphique enregistré : {output}")


# ============================================================
# 13. EXPORT JSON
# ============================================================

def export_results(rho, tau, transformation_results, replacer_diagnostics,
                   persistence_records, persistence_error, lambda_zero_records):
    initial_signature = normalized_nonzero_spectrum(rho, tau)

    report = {
        "project": "Holo-resolution",
        "version": "5.1",
        "purpose": (
            "Audit de portée de l'invariant normalisé du contraste sous "
            "transformations unitaires, isométriques et canaux CPTP, avec "
            "vérification Kraus explicite du canal remplaçant et du cas lambda=0."
        ),
        "initial_dimension": int(rho.shape[0]),
        "initial_contrast_trace_norm": trace_norm_hermitian(
            contrast(rho, tau)
        ),
        "initial_trace_distance": trace_distance(rho, tau),
        "initial_normalized_nonzero_spectrum": (
            initial_signature.tolist()
            if initial_signature is not None
            else None
        ),
        "persistence_max_error": persistence_error,
        "replacer_kraus_diagnostics": replacer_diagnostics["replacer_kraus"],
        "lambda_zero_tests": lambda_zero_records,
        "transformations": transformation_results,
        "persistence": persistence_records,
        "interpretation": {
            "exact_invariance": [
                "conjugaison unitaire commune de rho et tau",
                "plongement isométrique commun avec transport de la référence",
                "contraction radiale vers la même référence pour lambda > 0"
            ],
            "not_exactly_invariant_under_general_cptp": [
                "déphasage",
                "amortissement d'amplitude",
                "canal remplaçant"
            ],
            "general_cptp_property": (
                "La distance de trace entre rho et tau ne croît pas sous un "
                "même canal CPTP appliqué aux deux états."
            ),
            "singular_case": (
                "A lambda=0, le canal radial envoie rho sur tau : le contraste "
                "est nul et le spectre normalisé n'est pas défini."
            ),
            "universal_scope": (
                "La signature spectrale normalisée est relative à la classe "
                "admissible testée. Le canal remplaçant montre qu'aucune "
                "quantité non triviale de la paire d'états ne peut être "
                "invariante sous tous les canaux CPTP communs."
            ),
            "scope_limit": (
                "Résultats mathématiques et numériques sur des matrices densité ; "
                "aucune validation physiologique ou mesure de conscience."
            )
        },
        "generated_graphs": [
            "v5_1_signature_channels_and_singular_cases.png",
            "v5_1_trace_distance_contractivity.png",
            "v5_1_multiscale_persistence.png"
        ]
    }

    output = OUTPUT_DIR / "v5_1_audit_results.json"

    with open(output, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Rapport JSON enregistré : {output}")


# ============================================================
# 14. SYNTHÈSE THÉORIQUE
# ============================================================

def print_theoretical_summary(rho, tau, results, replacer_diagnostics,
                              lambda_zero_records):
    signature = normalized_nonzero_spectrum(rho, tau)
    kappa = trace_norm_hermitian(contrast(rho, tau))

    print("\n" + "=" * 82)
    print("SYNTHÈSE THÉORIQUE V5.1")
    print("=" * 82)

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
            f"  {item['transformation']:<29}"
            f"{item['signature_status']:<31}"
            f"écart={text_delta}"
        )

    kraus_info = replacer_diagnostics["replacer_kraus"]
    print("\nAudit Kraus du canal remplaçant :")
    print(f"  Nombre d'opérateurs : {kraus_info['kraus_operator_count']}")
    print(
        "  Résidu de complétude : "
        f"{kraus_info['completeness_frobenius_residual']:.3e}"
    )
    print(
        "  Erreur Kraus/formule directe (rho) : "
        f"{kraus_info['direct_formula_rho_frobenius_error']:.3e}"
    )
    print(
        "  Erreur Kraus/formule directe (tau) : "
        f"{kraus_info['direct_formula_tau_frobenius_error']:.3e}"
    )

    print("\nLimite lambda=0 :")
    for record in lambda_zero_records:
        print(
            f"  alpha={record['alpha']:<4} "
            f"||Q||_1={record['contrast_trace_norm']:.3e} "
            f"signature définie={record['signature_defined']}"
        )

    print("\nConclusion mathématique :")
    print("  1. Le spectre normalisé est conservé sous conjugaison unitaire commune.")
    print("  2. Il est conservé sous plongement isométrique commun avec transport de tau.")
    print("  3. Il est conservé sous contraction radiale pour lambda > 0.")
    print("  4. A lambda=0, le contraste est nul et la normalisation est indéfinie.")
    print("  5. Il n'est pas invariant sous tout canal CPTP.")
    print("  6. La distance de trace est contractante sous les canaux CPTP.")
    print("  7. Le canal remplaçant possède une représentation de Kraus complète et validée.")

    print("\nFormulation retenue :")
    print(
        "  Signature structurelle relative à une classe admissible de transformations, "
        "accompagnée d'une monotone universelle de distinguabilité."
    )


# ============================================================
# 15. PROGRAMME PRINCIPAL
# ============================================================

def main():
    print("=" * 82)
    print("HOLO-RESOLUTION — AUDIT DE PORTÉE DE L'INVARIANT V5.1")
    print("=" * 82)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rho, tau = create_initial_pair()

    print("\nDimension initiale :", rho.shape[0])
    print(
        "Norme de trace du contraste :",
        f"{trace_norm_hermitian(contrast(rho, tau)):.8f}"
    )
    print(
        "Distance de trace initiale :",
        f"{trace_distance(rho, tau):.8f}"
    )

    initial_signature = normalized_nonzero_spectrum(rho, tau)
    print(
        "Spectre normalisé :",
        np.array2string(initial_signature, precision=8)
    )

    print("\n1. Audit des transformations")
    transformation_results, replacer_diagnostics = run_transformation_audit(
        rho,
        tau
    )
    print_transformation_table(transformation_results)

    print("\n2. Audit de persistance multi-échelle")
    (
        persistence_records,
        initial_norm,
        persistence_error,
        lambda_zero_records
    ) = run_persistence_audit(rho, tau)

    print(f"Norme de contraste initiale : {initial_norm:.8f}")
    print(f"Erreur maximale de persistance : {persistence_error:.3e}")

    print("\n3. Tests automatiques")
    run_tests(
        rho,
        tau,
        transformation_results,
        replacer_diagnostics,
        persistence_records,
        persistence_error,
        lambda_zero_records
    )

    print("\n4. Production des graphiques")
    plot_signature_comparison(rho, tau)
    plot_trace_distance(transformation_results)
    plot_persistence(rho, tau)

    print("\n5. Archivage JSON")
    export_results(
        rho,
        tau,
        transformation_results,
        replacer_diagnostics,
        persistence_records,
        persistence_error,
        lambda_zero_records
    )

    print_theoretical_summary(
        rho,
        tau,
        transformation_results,
        replacer_diagnostics,
        lambda_zero_records
    )

    print("\n" + "=" * 82)
    print("AUDIT HOLO-RÉSOLUTION V5.1 TERMINÉ")
    print("Résultats :", OUTPUT_DIR)
    print("=" * 82)


if __name__ == "__main__":
    main()
