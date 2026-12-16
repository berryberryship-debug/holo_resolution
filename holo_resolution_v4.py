
"""
HOLO-RESOLUTION — V4
===============================================================

FORMALISATION ET AUDIT DE L'INVARIANT STRUCTUREL DU PERCEPTON

Hypothese centrale :

    Q_P = rho_P - tau_P

    U_P = Spec_*(Q_P / ||Q_P||_1)

    kappa_P(lambda) = ||rho_P(lambda) - tau_P||_1

    T_P(lambda) = 1/2 ||V tau_P V* - tau_context||_1
                  * (1 - lambda**alpha)

Objectifs :

1. Tester l'invariance structurelle sous changement d'echelle.
2. Tester l'invariance sous transformation unitaire.
3. Tester l'invariance sous plongement isometrique.
4. Tester plusieurs dimensions contextuelles.
5. Comparer references transportees, maximales et biaisees.
6. Mesurer la tension horizontale-verticale.
7. Verifier analytiquement et numeriquement les resultats.
8. Produire des graphiques comparatifs et un rapport JSON.

IMPORTANT :

L'invariant propose est universel relativement a une classe
precise de transformations admissibles :

    Q -> c U Q U*

ou

    Q -> c V Q V*

avec c > 0, U unitaire et V isometrique.

Il ne constitue pas une preuve d'un invariant universel
pour toutes les expressions phenomenologiques du Percepton.

Aucun resultat EEG ou neurophysiologique n'est simule ici.
"""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ===============================================================
# 1. PARAMETRES
# ===============================================================

DIMENSION = 3

ALPHA = 1.5

TOLERANCE = 1e-9

SCALES = np.linspace(0.0, 1.0, 101)

POSITIVE_SCALES = SCALES[SCALES > 0.0]

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "results_holo_v4"
)


# ===============================================================
# 2. STRUCTURES DE DONNEES
# ===============================================================

@dataclass(frozen=True)
class ContextScenario:
    name: str
    isometry: np.ndarray
    reference: np.ndarray


@dataclass(frozen=True)
class ContextResult:
    architecture: str
    dimension_initiale: int
    dimension_finale: int
    lambda_value: float
    tension_index: float
    tension_theoretical: float
    frobenius_defect: float
    spectral_deviation: float
    numerical_error: float


# ===============================================================
# 3. VALIDATION DES MATRICES
# ===============================================================

def validate_density_matrix(rho, tol=TOLERANCE):
    """
    Valide une matrice densite.

    Conditions :
        - matrice carree ;
        - coefficients finis ;
        - hermiticite ;
        - trace egale a 1 ;
        - positivite semi-definie.
    """

    rho = np.asarray(rho, dtype=complex)

    if rho.ndim != 2:
        return False

    if rho.shape[0] != rho.shape[1]:
        return False

    if rho.shape[0] == 0:
        return False

    if not np.all(np.isfinite(rho)):
        return False

    if not np.allclose(
        rho,
        rho.conj().T,
        atol=tol
    ):
        return False

    tr = np.trace(rho)

    if not np.isclose(
        tr.real,
        1.0,
        atol=tol
    ):
        return False

    if abs(tr.imag) > tol:
        return False

    eigenvalues = np.linalg.eigvalsh(rho)

    if np.min(eigenvalues) < -tol:
        return False

    return True


def validate_or_raise(rho, label):
    if not validate_density_matrix(rho):
        raise AssertionError(
            f"Matrice densite invalide : {label}"
        )


def trace_norm(matrix):
    """
    Norme nucleaire d'une matrice hermitienne.

    ||A||_1 = somme des valeurs absolues
    de ses valeurs propres.
    """

    matrix = np.asarray(matrix, dtype=complex)

    hermitian = (
        matrix + matrix.conj().T
    ) / 2.0

    values = np.linalg.eigvalsh(hermitian)

    return float(
        np.sum(np.abs(values))
    )


def frobenius_norm(matrix):
    return float(
        np.linalg.norm(
            matrix,
            ord="fro"
        )
    )


# ===============================================================
# 4. ETAT INITIAL DU PERCEPTON
# ===============================================================

def create_initial_state():
    """
    Etat pur qutrit.

    psi = [sqrt(0.7), sqrt(0.2), sqrt(0.1)]

    rho = |psi><psi|
    """

    psi = np.array(
        [
            np.sqrt(0.7),
            np.sqrt(0.2),
            np.sqrt(0.1)
        ],
        dtype=complex
    )

    rho = np.outer(
        psi,
        psi.conj()
    )

    validate_or_raise(
        rho,
        "rho_initial"
    )

    return rho


def maximally_mixed_state(dim):
    if dim <= 0:
        raise ValueError(
            "La dimension doit etre positive."
        )

    return (
        np.eye(dim, dtype=complex)
        / dim
    )


def biased_reference_state(dim, strength=0.35):
    """
    Construit un etat diagonal positif non uniforme.

    Le parametre strength controle la distribution
    des poids dans l'espace contextuel.
    """

    if dim <= 0:
        raise ValueError(
            "La dimension doit etre positive."
        )

    if strength < 0:
        raise ValueError(
            "strength doit etre positif ou nul."
        )

    weights = np.exp(
        -strength * np.arange(dim)
    )

    weights = weights / np.sum(weights)

    return np.diag(
        weights.astype(complex)
    )


# ===============================================================
# 5. CANAL D'ECHELLE GENERALISE
# ===============================================================

def scale_channel(operator, reference, gamma):
    """
    Canal :

        D_gamma(X) =
            gamma*X
            + (1-gamma)*Tr(X)*tau

    avec tau = reference.

    Pour un etat de trace 1 :

        rho_gamma =
            gamma*rho + (1-gamma)*tau

    Ce canal preserve la trace et est CPTP
    pour 0 <= gamma <= 1 et une reference valide.
    """

    operator = np.asarray(
        operator,
        dtype=complex
    )

    reference = np.asarray(
        reference,
        dtype=complex
    )

    if operator.ndim != 2:
        raise ValueError(
            "operator doit etre une matrice."
        )

    if operator.shape[0] != operator.shape[1]:
        raise ValueError(
            "operator doit etre carree."
        )

    if operator.shape != reference.shape:
        raise ValueError(
            "operator et reference doivent avoir "
            "la meme dimension."
        )

    if not 0.0 <= gamma <= 1.0:
        raise ValueError(
            "gamma doit appartenir a [0,1]."
        )

    validate_or_raise(
        reference,
        "reference du canal"
    )

    return (
        gamma * operator
        + (1.0 - gamma)
        * np.trace(operator)
        * reference
    )


def scaled_state(rho, reference, lam, alpha=ALPHA):
    """
    Application du canal a l'echelle lambda.

        gamma = lambda**alpha
    """

    if not 0.0 <= lam <= 1.0:
        raise ValueError(
            "lambda doit appartenir a [0,1]."
        )

    if alpha <= 0:
        raise ValueError(
            "alpha doit etre strictement positif."
        )

    gamma = lam ** alpha

    return scale_channel(
        rho,
        reference,
        gamma
    )


# ===============================================================
# 6. OPERATEURS DE PLONGEMENT
# ===============================================================

def canonical_isometry(dim_initial, dim_final):
    """
    Plongement canonique :

        V : C^d -> C^n

    avec n >= d.

    V*V = I_d.
    """

    if dim_final < dim_initial:
        raise ValueError(
            "Une isometrie de plongement exige n >= d."
        )

    V = np.zeros(
        (dim_final, dim_initial),
        dtype=complex
    )

    V[:dim_initial, :dim_initial] = (
        np.eye(dim_initial)
    )

    if not np.allclose(
        V.conj().T @ V,
        np.eye(dim_initial),
        atol=TOLERANCE
    ):
        raise AssertionError(
            "Le plongement canonique n'est pas isometrique."
        )

    return V


def ancilla_isometry(dim):
    """
    Plongement systeme-contexte :

        C^d -> C^d tensor C^2

    Ancilla initialisee dans |0> = [1,0].

    Dimension finale : 2d.
    """

    ancilla = np.array(
        [1.0, 0.0],
        dtype=complex
    )

    V = np.kron(
        np.eye(dim, dtype=complex),
        ancilla.reshape(2, 1)
    )

    if not np.allclose(
        V.conj().T @ V,
        np.eye(dim),
        atol=TOLERANCE
    ):
        raise AssertionError(
            "Le plongement ancilla n'est pas isometrique."
        )

    return V


def verify_isometry(V):
    """
    Verifie V*V = I.
    """

    V = np.asarray(
        V,
        dtype=complex
    )

    if V.ndim != 2:
        return False

    dim_initial = V.shape[1]

    return bool(
        np.allclose(
            V.conj().T @ V,
            np.eye(dim_initial),
            atol=TOLERANCE
        )
    )


# ===============================================================
# 7. INVARIANT STRUCTUREL CANDIDAT
# ===============================================================

def contrast_operator(rho, reference):
    """
    Q_P = rho_P - tau_P
    """

    if rho.shape != reference.shape:
        raise ValueError(
            "rho et reference doivent avoir la meme dimension."
        )

    Q = rho - reference

    return (
        Q + Q.conj().T
    ) / 2.0


def normalized_nonzero_spectrum(
    Q,
    tol=TOLERANCE
):
    """
    Construit :

        Spec_*(Q / ||Q||_1)

    Les valeurs propres nulles sont exclues.

    Si Q = 0, l'invariant normalise est indefini.
    """

    Q = np.asarray(
        Q,
        dtype=complex
    )

    hermitian = (
        Q + Q.conj().T
    ) / 2.0

    eigenvalues = np.linalg.eigvalsh(
        hermitian
    )

    norm = float(
        np.sum(np.abs(eigenvalues))
    )

    if norm <= tol:
        return None

    normalized = eigenvalues / norm

    normalized = normalized[
        np.abs(normalized) > tol
    ]

    normalized = np.sort(
        normalized
    )[::-1]

    return normalized


def invariant_signature(rho, reference):
    """
    Signature structurelle normalisee du Percepton.
    """

    Q = contrast_operator(
        rho,
        reference
    )

    return normalized_nonzero_spectrum(Q)


def signature_distance(signature_A, signature_B):
    """
    Distance euclidienne entre deux signatures.

    Les vecteurs sont completes avec des zeros
    si les dimensions diffèrent.
    """

    if signature_A is None or signature_B is None:
        return float("inf")

    n = max(
        len(signature_A),
        len(signature_B)
    )

    a = np.zeros(n, dtype=float)
    b = np.zeros(n, dtype=float)

    a[:len(signature_A)] = signature_A
    b[:len(signature_B)] = signature_B

    return float(
        np.linalg.norm(a - b)
    )


def normalized_full_spectrum(Q):
    """
    Spectre normalise, zeros conserves.

    Cette representation permet de comparer
    deux matrices dans un meme espace final.
    """

    eigenvalues = np.linalg.eigvalsh(
        (Q + Q.conj().T) / 2.0
    )

    norm = np.sum(
        np.abs(eigenvalues)
    )

    if norm <= TOLERANCE:
        return None

    return np.sort(
        eigenvalues / norm
    )[::-1]


def context_signature_deviation(
    Q_base_embedded,
    Q_context
):
    """
    Compare le spectre normalise du contraste
    transporte avec celui du contraste contextuel.
    """

    sig_base = normalized_full_spectrum(
        Q_base_embedded
    )

    sig_context = normalized_full_spectrum(
        Q_context
    )

    if sig_base is None or sig_context is None:
        return float("inf")

    if len(sig_base) != len(sig_context):
        raise ValueError(
            "Les contrastes doivent etre dans le meme espace."
        )

    return float(
        np.linalg.norm(
            sig_base - sig_context
        )
    )


# ===============================================================
# 8. PERSISTANCE MULTI-ECHELLE
# ===============================================================

def persistence_value(
    rho,
    reference,
    lam,
    alpha=ALPHA
):
    """
    kappa_P(lambda) = ||rho(lambda)-tau||_1
    """

    rho_lam = scaled_state(
        rho,
        reference,
        lam,
        alpha
    )

    Q_lam = contrast_operator(
        rho_lam,
        reference
    )

    return trace_norm(Q_lam)


def theoretical_persistence(
    rho,
    reference,
    lam,
    alpha=ALPHA
):
    """
    Prediction :

        kappa(lambda) =
        lambda**alpha * kappa(1)
    """

    gamma = lam ** alpha

    Q = contrast_operator(
        rho,
        reference
    )

    return float(
        gamma * trace_norm(Q)
    )


# ===============================================================
# 9. GENERATEUR DE TRANSFORMATIONS UNITAIRES
# ===============================================================

def random_unitary(dim, seed=20261215):
    """
    Construit une matrice unitaire par decomposition QR.
    """

    rng = np.random.default_rng(seed)

    Z = (
        rng.normal(size=(dim, dim))
        +
        1j * rng.normal(size=(dim, dim))
    )

    U, _ = np.linalg.qr(Z)

    if not np.allclose(
        U.conj().T @ U,
        np.eye(dim),
        atol=1e-10
    ):
        raise AssertionError(
            "La transformation generee n'est pas unitaire."
        )

    return U


# ===============================================================
# 10. SCENARIOS CONTEXTUELS
# ===============================================================

def build_context_scenarios(
    rho,
    reference
):
    """
    Plusieurs espaces finaux et references :

    B_TRANSPORTED_4 :
        Reference transportee exactement.

    A_GLOBAL_4 :
        Melange maximal de dimension 4.

    C_GLOBAL_6 :
        Melange maximal systeme-contexte.

    D_BIASED_6 :
        Reference contextuelle non uniforme.

    E_TRANSPORTED_7 :
        Reference transportee en dimension 7.

    F_BIASED_7 :
        Reference contextuelle biaisee en dimension 7.
    """

    d = rho.shape[0]

    V4 = canonical_isometry(
        d,
        4
    )

    V6 = ancilla_isometry(d)

    V7 = canonical_isometry(
        d,
        7
    )

    tau4_transport = (
        V4 @ reference @ V4.conj().T
    )

    tau6_transport = (
        V6 @ reference @ V6.conj().T
    )

    tau7_transport = (
        V7 @ reference @ V7.conj().T
    )

    scenarios = [

        ContextScenario(
            name="B_TRANSPORTED_4",
            isometry=V4,
            reference=tau4_transport
        ),

        ContextScenario(
            name="A_GLOBAL_4",
            isometry=V4,
            reference=maximally_mixed_state(4)
        ),

        ContextScenario(
            name="C_GLOBAL_6",
            isometry=V6,
            reference=maximally_mixed_state(6)
        ),

        ContextScenario(
            name="D_BIASED_6",
            isometry=V6,
            reference=biased_reference_state(6)
        ),

        ContextScenario(
            name="E_TRANSPORTED_7",
            isometry=V7,
            reference=tau7_transport
        ),

        ContextScenario(
            name="F_BIASED_7",
            isometry=V7,
            reference=biased_reference_state(7)
        )
    ]

    for scenario in scenarios:

        if not verify_isometry(
            scenario.isometry
        ):
            raise AssertionError(
                f"Isometrie invalide : {scenario.name}"
            )

        validate_or_raise(
            scenario.reference,
            f"reference {scenario.name}"
        )

    return scenarios


# ===============================================================
# 11. DEFAUT DE COMPATIBILITE HORIZONTAL-VERTICAL
# ===============================================================

def analyze_context(
    rho,
    reference,
    scenario,
    lam,
    alpha=ALPHA
):
    """
    Deux chemins :

    CHEMIN A :
        changement d'echelle dans l'espace initial,
        puis plongement.

    CHEMIN B :
        plongement,
        puis changement d'echelle avec reference contextuelle.

    Delta = (1-gamma) * (V tau V* - tau_context)

    T(lambda) = 1/2 ||Delta||_1

    Pour ces canaux de remplacement, cette quantite
    est egalement la demi-norme diamantee de la difference
    entre les deux canaux.
    """

    V = scenario.isometry

    tau_context = scenario.reference

    dim_initial = rho.shape[0]

    dim_final = V.shape[0]

    gamma = lam ** alpha

    rho_embedded = (
        V @ rho @ V.conj().T
    )

    tau_embedded = (
        V @ reference @ V.conj().T
    )

    # Chemin A.
    rho_A = (
        gamma * rho_embedded
        + (1.0 - gamma) * tau_embedded
    )

    # Chemin B.
    rho_B = (
        gamma * rho_embedded
        + (1.0 - gamma) * tau_context
    )

    validate_or_raise(
        rho_A,
        f"{scenario.name} chemin A"
    )

    validate_or_raise(
        rho_B,
        f"{scenario.name} chemin B"
    )

    difference = rho_A - rho_B

    # Indice de tension : distance de trace.
    tension_index = 0.5 * trace_norm(
        difference
    )

    # Prediction analytique.
    reference_distance = 0.5 * trace_norm(
        tau_embedded - tau_context
    )

    tension_theoretical = (
        (1.0 - gamma) * reference_distance
    )

    # Norme de Frobenius, conservee comme indicateur secondaire.
    frobenius_defect = frobenius_norm(
        difference
    )

    # Contraste transporte.
    Q_base_embedded = (
        rho_embedded - tau_embedded
    )

    # Contraste defini dans le nouveau contexte.
    Q_context = (
        rho_embedded - tau_context
    )

    if lam > 0:

        spectral_deviation = context_signature_deviation(
            Q_base_embedded,
            Q_context
        )

    else:

        # A lambda=0, le contraste dynamique s'annule.
        # La signature normalisee n'est plus definie.
        spectral_deviation = float("nan")

    numerical_error = abs(
        tension_index - tension_theoretical
    )

    return ContextResult(
        architecture=scenario.name,
        dimension_initiale=dim_initial,
        dimension_finale=dim_final,
        lambda_value=float(lam),
        tension_index=float(tension_index),
        tension_theoretical=float(tension_theoretical),
        frobenius_defect=float(frobenius_defect),
        spectral_deviation=float(spectral_deviation),
        numerical_error=float(numerical_error)
    )


def run_context_audit(
    rho,
    reference,
    scenarios
):
    results = {
        scenario.name: []
        for scenario in scenarios
    }

    for scenario in scenarios:

        for lam in SCALES:

            record = analyze_context(
                rho=rho,
                reference=reference,
                scenario=scenario,
                lam=float(lam)
            )

            results[scenario.name].append(
                record
            )

    return results


# ===============================================================
# 12. AUDIT DU SEMI-GROUPE
# ===============================================================

def audit_semigroup(
    rho,
    reference
):
    """
    Verifie la composition :

        D_(l2/l1) o D_(l1)
        = D_(l2)

    pour une reference fixe.
    """

    l1 = 0.90
    l2 = 0.50
    l3 = 0.15

    rho_l1 = scaled_state(
        rho,
        reference,
        l1
    )

    factor_12 = (
        l2 / l1
    ) ** ALPHA

    rho_l2 = scale_channel(
        rho_l1,
        reference,
        factor_12
    )

    factor_23 = (
        l3 / l2
    ) ** ALPHA

    rho_step = scale_channel(
        rho_l2,
        reference,
        factor_23
    )

    rho_direct = scaled_state(
        rho,
        reference,
        l3
    )

    validate_or_raise(
        rho_step,
        "rho_step"
    )

    validate_or_raise(
        rho_direct,
        "rho_direct"
    )

    return float(
        np.max(
            np.abs(
                rho_direct - rho_step
            )
        )
    )


# ===============================================================
# 13. AUDIT DES INVARIANTS
# ===============================================================

def audit_scale_invariance(
    rho,
    reference
):
    """
    Teste l'identite structurelle pour toutes les echelles
    strictement positives.
    """

    base_signature = invariant_signature(
        rho,
        reference
    )

    if base_signature is None:
        raise AssertionError(
            "L'etat initial ne possede aucun contraste."
        )

    errors = []

    for lam in POSITIVE_SCALES:

        rho_lam = scaled_state(
            rho,
            reference,
            float(lam)
        )

        signature_lam = invariant_signature(
            rho_lam,
            reference
        )

        error = signature_distance(
            base_signature,
            signature_lam
        )

        errors.append(error)

    return max(errors)


def audit_unitary_invariance(
    rho,
    reference
):
    """
    Teste la transformation :

        rho' = U rho U*
        tau' = U tau U*
    """

    U = random_unitary(
        rho.shape[0]
    )

    rho_u = (
        U @ rho @ U.conj().T
    )

    tau_u = (
        U @ reference @ U.conj().T
    )

    sig_original = invariant_signature(
        rho,
        reference
    )

    sig_transformed = invariant_signature(
        rho_u,
        tau_u
    )

    return signature_distance(
        sig_original,
        sig_transformed
    )


def audit_isometric_invariance(
    rho,
    reference
):
    """
    Teste la conservation du spectre non nul
    sous plongements isometriques de dimensions differentes.
    """

    Q = contrast_operator(
        rho,
        reference
    )

    base_signature = normalized_nonzero_spectrum(
        Q
    )

    results = {}

    for dim_final in [4, 5, 6, 7, 9]:

        V = canonical_isometry(
            rho.shape[0],
            dim_final
        )

        Q_embedded = (
            V @ Q @ V.conj().T
        )

        embedded_signature = normalized_nonzero_spectrum(
            Q_embedded
        )

        results[dim_final] = signature_distance(
            base_signature,
            embedded_signature
        )

    return results


# ===============================================================
# 14. AUDIT DE PERSISTANCE
# ===============================================================

def run_persistence_audit(
    rho,
    reference
):
    """
    Compare la persistence numerique et analytique
    pour plusieurs valeurs de alpha.
    """

    alphas = [
        0.75,
        1.00,
        1.50,
        2.00,
        2.50
    ]

    results = {}

    for alpha in alphas:

        records = []

        for lam in SCALES:

            actual = persistence_value(
                rho,
                reference,
                float(lam),
                alpha
            )

            theoretical = theoretical_persistence(
                rho,
                reference,
                float(lam),
                alpha
            )

            error = abs(
                actual - theoretical
            )

            records.append({
                "lambda": float(lam),
                "actual": actual,
                "theoretical": theoretical,
                "error": error
            })

        results[str(alpha)] = records

    return results


# ===============================================================
# 15. TABLEAU DES CONTEXTES
# ===============================================================

def print_context_table(results):

    selected_scales = [
        0.05,
        0.20,
        0.50,
        0.80,
        1.00
    ]

    print("\n" + "=" * 124)
    print("COMPARAISON DES REFERENCES CONTEXTUELLES")
    print("=" * 124)

    print(
        f"{'Architecture':<22}"
        f"{'Dim.':>6}"
        f"{'lambda':>10}"
        f"{'Tension':>14}"
        f"{'T theorique':>15}"
        f"{'Deviation spectrale':>22}"
        f"{'Erreur':>15}"
    )

    print("-" * 124)

    for name, records in results.items():

        for target in selected_scales:

            record = min(
                records,
                key=lambda r: abs(
                    r.lambda_value - target
                )
            )

            deviation = (
                f"{record.spectral_deviation:.6f}"
                if np.isfinite(record.spectral_deviation)
                else "indefinie"
            )

            print(
                f"{name:<22}"
                f"{record.dimension_finale:>6}"
                f"{record.lambda_value:>10.3f}"
                f"{record.tension_index:>14.6f}"
                f"{record.tension_theoretical:>15.6f}"
                f"{deviation:>22}"
                f"{record.numerical_error:>15.3e}"
            )

        print("-" * 124)


# ===============================================================
# 16. GRAPHIQUE 1 — SPECTRE DE L'INVARIANT
# ===============================================================

def plot_invariant_spectrum(
    rho,
    reference
):
    """
    Montre les valeurs propres normalisees non nulles
    sur toute la plage de resolution positive.
    """

    signature = invariant_signature(
        rho,
        reference
    )

    plt.figure(
        figsize=(10, 6)
    )

    for i, eigenvalue in enumerate(signature):

        values = np.full(
            len(POSITIVE_SCALES),
            eigenvalue
        )

        plt.plot(
            POSITIVE_SCALES,
            values,
            linewidth=2,
            label=f"Valeur propre normalisee {i + 1}"
        )

    plt.xlabel(
        "Resolution lambda"
    )

    plt.ylabel(
        "Valeur propre normalisee"
    )

    plt.title(
        "V4 — Persistance de la signature structurelle du Percepton"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "v4_invariant_spectrum.png"
    )

    plt.savefig(
        output,
        dpi=180
    )

    plt.close()

    print(
        f"Graphique enregistre : {output}"
    )


# ===============================================================
# 17. GRAPHIQUE 2 — PERSISTANCE
# ===============================================================

def plot_persistence(
    persistence_results
):
    plt.figure(
        figsize=(10, 6)
    )

    for alpha, records in persistence_results.items():

        x = [
            r["lambda"]
            for r in records
        ]

        y = [
            r["actual"]
            for r in records
        ]

        plt.plot(
            x,
            y,
            linewidth=2,
            label=f"alpha = {alpha}"
        )

    plt.xlabel(
        "Resolution lambda"
    )

    plt.ylabel(
        "Persistence kappa_P"
    )

    plt.title(
        "V4 — Amplitude de differenciation multi-echelle"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "v4_persistence.png"
    )

    plt.savefig(
        output,
        dpi=180
    )

    plt.close()

    print(
        f"Graphique enregistre : {output}"
    )


# ===============================================================
# 18. GRAPHIQUE 3 — TENSION CONTEXTUELLE
# ===============================================================

def plot_context_tension(results):

    plt.figure(
        figsize=(11, 7)
    )

    for name, records in results.items():

        x = [
            r.lambda_value
            for r in records
        ]

        y = [
            r.tension_index
            for r in records
        ]

        plt.plot(
            x,
            y,
            linewidth=2,
            label=name
        )

    plt.xlabel(
        "Resolution lambda"
    )

    plt.ylabel(
        "Tension horizontale-verticale"
    )

    plt.title(
        "V4 — Incompatibilite des references contextuelles"
    )

    plt.legend(
        fontsize=8
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "v4_context_tension.png"
    )

    plt.savefig(
        output,
        dpi=180
    )

    plt.close()

    print(
        f"Graphique enregistre : {output}"
    )


# ===============================================================
# 19. GRAPHIQUE 4 — DEVIATION SPECTRALE CONTEXTUELLE
# ===============================================================

def plot_context_spectral_deviation(results):

    plt.figure(
        figsize=(11, 7)
    )

    for name, records in results.items():

        x = []
        y = []

        for record in records:

            if record.lambda_value <= 0:
                continue

            if not np.isfinite(
                record.spectral_deviation
            ):
                continue

            x.append(
                record.lambda_value
            )

            y.append(
                record.spectral_deviation
            )

        plt.plot(
            x,
            y,
            linewidth=2,
            label=name
        )

    plt.xlabel(
        "Resolution lambda"
    )

    plt.ylabel(
        "Distance entre signatures spectrales"
    )

    plt.title(
        "V4 — Conservation ou modification de l'identite spectrale"
    )

    plt.legend(
        fontsize=8
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "v4_context_spectral_deviation.png"
    )

    plt.savefig(
        output,
        dpi=180
    )

    plt.close()

    print(
        f"Graphique enregistre : {output}"
    )


# ===============================================================
# 20. TESTS AUTOMATIQUES
# ===============================================================

def run_tests(
    rho,
    reference,
    semigroup_error,
    scale_error,
    unitary_error,
    isometric_errors,
    persistence_results,
    context_results
):
    """
    Tests de la structure mathematique candidate.
    """

    print("\n" + "=" * 78)
    print("AUDIT DES PROPRIETES DE L'INVARIANT")
    print("=" * 78)

    # Test 1 : matrice densite.
    validate_or_raise(
        rho,
        "etat initial"
    )

    validate_or_raise(
        reference,
        "reference initiale"
    )

    print(
        "[OK] Etat initial et reference : matrices densite valides."
    )

    # Test 2 : semi-groupe.
    assert (
        semigroup_error < TOLERANCE
    ), "Echec du semi-groupe."

    print(
        f"[OK] Semi-groupe : erreur = {semigroup_error:.3e}"
    )

    # Test 3 : invariance multi-echelle.
    assert (
        scale_error < TOLERANCE
    ), "L'invariant varie avec la resolution."

    print(
        f"[OK] Invariance multi-echelle : erreur = {scale_error:.3e}"
    )

    # Test 4 : invariance unitaire.
    assert (
        unitary_error < TOLERANCE
    ), "L'invariant n'est pas invariant sous transformation unitaire."

    print(
        f"[OK] Invariance unitaire : erreur = {unitary_error:.3e}"
    )

    # Test 5 : invariance isometrique.
    max_isometric_error = max(
        isometric_errors.values()
    )

    assert (
        max_isometric_error < TOLERANCE
    ), "L'invariant n'est pas preserve par plongement isometrique."

    print(
        f"[OK] Plongements isometriques : erreur maximale = "
        f"{max_isometric_error:.3e}"
    )

    # Test 6 : persistance.
    max_persistence_error = max(
        record["error"]
        for records in persistence_results.values()
        for record in records
    )

    assert (
        max_persistence_error < TOLERANCE
    ), "La loi de persistance n'est pas verifiee."

    print(
        f"[OK] Loi de persistance : erreur maximale = "
        f"{max_persistence_error:.3e}"
    )

    # Test 7 : compatibilite des references.
    max_tension_error = max(
        record.numerical_error
        for records in context_results.values()
        for record in records
    )

    assert (
        max_tension_error < TOLERANCE
    ), "La tension contextuelle ne correspond pas a la formule analytique."

    print(
        f"[OK] Tension contextuelle : erreur maximale = "
        f"{max_tension_error:.3e}"
    )

    # Test 8 : reference transportee.
    transported_names = [
        "B_TRANSPORTED_4",
        "E_TRANSPORTED_7"
    ]

    for name in transported_names:

        max_tension = max(
            r.tension_index
            for r in context_results[name]
        )

        assert (
            max_tension < TOLERANCE
        ), (
            f"La reference transportee devrait etre compatible : {name}"
        )

    print(
        "[OK] References transportees : tension nulle."
    )

    # Test 9 : references modifiees.
    mismatched_names = [
        "A_GLOBAL_4",
        "C_GLOBAL_6",
        "D_BIASED_6",
        "F_BIASED_7"
    ]

    for name in mismatched_names:

        max_tension = max(
            r.tension_index
            for r in context_results[name]
        )

        assert (
            max_tension > 1e-6
        ), (
            f"Une incompatibilite contextuelle etait attendue : {name}"
        )

    print(
        "[OK] References modifiees : incompatibilite detectee."
    )

    # Test 10 : modification de la signature.
    for name in mismatched_names:

        records_positive = [
            r for r in context_results[name]
            if r.lambda_value > 0
        ]

        max_deviation = max(
            r.spectral_deviation
            for r in records_positive
        )

        assert (
            max_deviation > 1e-6
        ), (
            f"Une deviation spectrale etait attendue : {name}"
        )

    print(
        "[OK] Contextes modifies : deviation spectrale detectee."
    )

    # Test 11 : validite du point lambda=0.
    Q0 = contrast_operator(
        scaled_state(
            rho,
            reference,
            0.0
        ),
        reference
    )

    assert (
        trace_norm(Q0) < TOLERANCE
    ), "Le contraste devrait s'annuler a lambda=0."

    assert (
        invariant_signature(
            scaled_state(
                rho,
                reference,
                0.0
            ),
            reference
        ) is None
    ), "La signature normalisee devrait etre indefinie a lambda=0."

    print(
        "[OK] Limite lambda=0 : contraste nul, invariant indefini."
    )

    print("\nTous les tests V4 sont reussis.")


# ===============================================================
# 21. EXPORT JSON
# ===============================================================

def export_results(
    rho,
    reference,
    semigroup_error,
    scale_error,
    unitary_error,
    isometric_errors,
    persistence_results,
    context_results
):
    """
    Archive toutes les donnees numeriques de l'audit.
    """

    context_records = []

    for name, records in context_results.items():

        for r in records:

            context_records.append({
                "architecture": r.architecture,
                "dimension_initiale": r.dimension_initiale,
                "dimension_finale": r.dimension_finale,
                "lambda": r.lambda_value,
                "tension_index": r.tension_index,
                "tension_theoretical": r.tension_theoretical,
                "frobenius_defect": r.frobenius_defect,
                "spectral_deviation": (
                    r.spectral_deviation
                    if np.isfinite(r.spectral_deviation)
                    else None
                ),
                "numerical_error": r.numerical_error
            })

    signature = invariant_signature(
        rho,
        reference
    )

    report = {
        "project": "Holo-resolution",
        "version": "4.0",
        "model_scope": (
            "Invariant structurel candidat sous rescaling positif, "
            "transformations unitaires et plongements isometriques."
        ),
        "dimension_initiale": DIMENSION,
        "alpha": ALPHA,
        "initial_state": {
            "trace": float(np.trace(rho).real),
            "purity": float(np.trace(rho @ rho).real)
        },
        "reference": {
            "trace": float(np.trace(reference).real)
        },
        "invariant_spectrum": [
            float(x) for x in signature
        ],
        "invariant_tests": {
            "semigroup_error": semigroup_error,
            "scale_invariance_error": scale_error,
            "unitary_invariance_error": unitary_error,
            "isometric_invariance_errors": {
                str(k): v
                for k, v in isometric_errors.items()
            }
        },
        "persistence": persistence_results,
        "context_results": context_records
    }

    output = (
        OUTPUT_DIR
        / "v4_audit_results.json"
    )

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"Rapport JSON enregistre : {output}"
    )


# ===============================================================
# 22. SYNTHESE LISIBLE
# ===============================================================

def print_final_interpretation(
    signature,
    persistence_results,
    context_results
):
    print("\n" + "=" * 78)
    print("SYNTHESE THEORIQUE V4")
    print("=" * 78)

    print("\nSignature structurelle initiale :")

    for i, value in enumerate(signature):

        print(
            f"  Valeur propre {i + 1} : {value:.8f}"
        )

    print("\nPersistance a lambda=1 :")

    for alpha, records in persistence_results.items():

        final_record = records[-1]

        print(
            f"  alpha={alpha} : "
            f"kappa={final_record['actual']:.8f}"
        )

    print("\nTension maximale par contexte :")

    for name, records in context_results.items():

        maximum = max(
            r.tension_index
            for r in records
        )

        print(
            f"  {name:<22} : {maximum:.8f}"
        )

    print("\nProprietes etablies par cet audit :")

    print(
        "  1. Le spectre normalise non nul est conserve "
        "sous les transformations testees."
    )

    print(
        "  2. L'amplitude du contraste varie avec lambda."
    )

    print(
        "  3. Une reference transportee preserve la compatibilite."
    )

    print(
        "  4. Une reference contextuelle differente peut modifier "
        "la signature spectrale."
    )

    print(
        "  5. Le defaut de compatibilite est quantifiable "
        "par une distance de trace."
    )

    print("\nLimite fondamentale :")

    print(
        "Ces resultats valident une classe mathematique "
        "de transformations, pas encore l'universalite "
        "phenomenologique du Percepton."
    )


# ===============================================================
# 23. PROGRAMME PRINCIPAL
# ===============================================================

def main():

    print("=" * 78)
    print("HOLO-RESOLUTION — AUDIT DE L'INVARIANT DU PERCEPTON V4")
    print("=" * 78)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------------
    # ETAT ET REFERENCE INITIAUX
    # -----------------------------------------------------------

    rho = create_initial_state()

    reference = maximally_mixed_state(
        DIMENSION
    )

    validate_or_raise(
        rho,
        "rho initial"
    )

    validate_or_raise(
        reference,
        "reference initiale"
    )

    print(
        "\nDimension initiale :",
        DIMENSION
    )

    print(
        "Alpha :",
        ALPHA
    )

    # -----------------------------------------------------------
    # CONTRASTE INITIAL ET INVARIANT
    # -----------------------------------------------------------

    Q = contrast_operator(
        rho,
        reference
    )

    signature = invariant_signature(
        rho,
        reference
    )

    print("\n1. Invariant structurel")

    print(
        "Norme de trace du contraste :",
        f"{trace_norm(Q):.8f}"
    )

    print(
        "Spectre normalise non nul :",
        np.array2string(
            signature,
            precision=8
        )
    )

    # -----------------------------------------------------------
    # SEMI-GROUPE
    # -----------------------------------------------------------

    print("\n2. Audit du semi-groupe")

    semigroup_error = audit_semigroup(
        rho,
        reference
    )

    print(
        f"Erreur de composition : "
        f"{semigroup_error:.3e}"
    )

    # -----------------------------------------------------------
    # INVARIANCE MULTI-ECHELLE
    # -----------------------------------------------------------

    print("\n3. Invariance multi-echelle")

    scale_error = audit_scale_invariance(
        rho,
        reference
    )

    print(
        f"Deviation maximale : "
        f"{scale_error:.3e}"
    )

    # -----------------------------------------------------------
    # INVARIANCE UNITAIRE
    # -----------------------------------------------------------

    print("\n4. Invariance unitaire")

    unitary_error = audit_unitary_invariance(
        rho,
        reference
    )

    print(
        f"Erreur spectrale : "
        f"{unitary_error:.3e}"
    )

    # -----------------------------------------------------------
    # INVARIANCE ISOMETRIQUE
    # -----------------------------------------------------------

    print("\n5. Invariance isometrique")

    isometric_errors = audit_isometric_invariance(
        rho,
        reference
    )

    for dim, error in isometric_errors.items():

        print(
            f"Dimension finale {dim} : "
            f"erreur={error:.3e}"
        )

    # -----------------------------------------------------------
    # PERSISTANCE
    # -----------------------------------------------------------

    print("\n6. Audit de persistance")

    persistence_results = run_persistence_audit(
        rho,
        reference
    )

    max_persistence_error = max(
        record["error"]
        for records in persistence_results.values()
        for record in records
    )

    print(
        f"Erreur maximale de persistence : "
        f"{max_persistence_error:.3e}"
    )

    # -----------------------------------------------------------
    # CONTEXTES
    # -----------------------------------------------------------

    print("\n7. Construction des references contextuelles")

    scenarios = build_context_scenarios(
        rho,
        reference
    )

    for scenario in scenarios:

        print(
            f"{scenario.name:<22} "
            f"dimension={scenario.isometry.shape[0]}"
        )

    print("\n8. Audit horizontal-vertical")

    context_results = run_context_audit(
        rho,
        reference,
        scenarios
    )

    print_context_table(
        context_results
    )

    # -----------------------------------------------------------
    # TESTS AUTOMATIQUES
    # -----------------------------------------------------------

    run_tests(
        rho=rho,
        reference=reference,
        semigroup_error=semigroup_error,
        scale_error=scale_error,
        unitary_error=unitary_error,
        isometric_errors=isometric_errors,
        persistence_results=persistence_results,
        context_results=context_results
    )

    # -----------------------------------------------------------
    # GRAPHIQUES
    # -----------------------------------------------------------

    print("\n9. Production des graphiques")

    plot_invariant_spectrum(
        rho,
        reference
    )

    plot_persistence(
        persistence_results
    )

    plot_context_tension(
        context_results
    )

    plot_context_spectral_deviation(
        context_results
    )

    # -----------------------------------------------------------
    # EXPORT
    # -----------------------------------------------------------

    print("\n10. Archivage")

    export_results(
        rho=rho,
        reference=reference,
        semigroup_error=semigroup_error,
        scale_error=scale_error,
        unitary_error=unitary_error,
        isometric_errors=isometric_errors,
        persistence_results=persistence_results,
        context_results=context_results
    )

    # -----------------------------------------------------------
    # SYNTHESE
    # -----------------------------------------------------------

    print_final_interpretation(
        signature,
        persistence_results,
        context_results
    )

    print("\n" + "=" * 78)
    print("AUDIT HOLO-RESOLUTION V4 TERMINE")
    print("Resultats :", OUTPUT_DIR)
    print("=" * 78)


if __name__ == "__main__":
    main()
