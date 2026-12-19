
#!/usr/bin/env python3
"""
BIOFIELD MODEL — AUDIT DE CORRESPONDANCE FISHER / BIOFIELD

Module autonome.
Ne modifie aucun module existant.
Dépendance : bibliothèque standard Python.

Correspondance candidate :
    q = x
    p = y

Contrôles :
1. Positivité des métriques.
2. Valeurs propres généralisées.
3. Comparaison locale des densités.
4. Convergence des intégrales directes.
5. Régularisation de Fisher par changement de coordonnées.
6. Invariance numérique du volume BIOFIELD.
7. Comparaison des volumes intégrés.

Transformation :
    q = sin²(theta / 2)
    p = sin²(phi / 2)

Dans ces coordonnées :
    dV_F = dtheta dphi
    V_F = pi²

Auteur : Xioranne Lessard
Statut : prototype mathématique exploratoire
"""

import argparse
import math


# ============================================================
# 1. PARAMÈTRES
# ============================================================

RESOLUTIONS = (16, 32, 64, 128, 256)

COORDINATE_TOLERANCE = 2e-5
FISHER_EXACT_TOLERANCE = 1e-11
SPD_TOLERANCE = 1e-12


# ============================================================
# 2. VALIDATION
# ============================================================

def validate_resolution(n):
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError("La résolution doit être un entier >= 2.")


def validate_point(x, y):
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Coordonnées non finies.")

    if not (0.0 < x < 1.0 and 0.0 < y < 1.0):
        raise ValueError(
            "Le point doit être dans l'intérieur du carré unité."
        )


# ============================================================
# 3. GÉOMÉTRIE BIOFIELD
# ============================================================

def biofield_rho(x, y):
    return (
        1.0
        + 0.3 * math.sin(math.pi * x) * math.sin(math.pi * y)
    )


def biofield_metric(x, y):
    g11 = 1.0 + 0.5 * x
    g22 = 1.0 + 0.4 * y
    g12 = (
        0.12
        * math.sin(math.pi * x)
        * math.cos(math.pi * y)
    )

    return g11, g12, g22


def biofield_determinant(x, y):
    a, b, c = biofield_metric(x, y)
    return a * c - b * b


def biofield_metric_eigenvalues(x, y):
    a, b, c = biofield_metric(x, y)

    center = 0.5 * (a + c)
    radius = math.hypot(0.5 * (a - c), b)

    return center - radius, center + radius


def biofield_volume_density(x, y):
    rho = biofield_rho(x, y)
    determinant = biofield_determinant(x, y)

    if not math.isfinite(rho) or rho <= 0.0:
        raise ArithmeticError("Densité BIOFIELD invalide.")

    if not math.isfinite(determinant) or determinant <= 0.0:
        raise ArithmeticError("Métrique BIOFIELD non SPD.")

    return rho * math.sqrt(determinant)


# ============================================================
# 4. GÉOMÉTRIE DE FISHER
# ============================================================

def fisher_metric(q, p):
    validate_point(q, p)

    return (
        1.0 / (q * (1.0 - q)),
        0.0,
        1.0 / (p * (1.0 - p)),
    )


def fisher_volume_density(q, p):
    f11, _, f22 = fisher_metric(q, p)
    return math.sqrt(f11 * f22)


# ============================================================
# 5. CHANGEMENT DE COORDONNÉES RÉGULARISÉ
# ============================================================

def regularized_to_original(theta, phi):
    """
    Transforme les coordonnées angulaires vers q,p.

    q = sin²(theta/2)
    p = sin²(phi/2)
    """

    q = math.sin(theta / 2.0) ** 2
    p = math.sin(phi / 2.0) ** 2

    return q, p


def angular_jacobian(theta, phi):
    """
    Déterminant jacobien de (theta,phi) -> (q,p).
    """

    return (
        0.25
        * math.sin(theta)
        * math.sin(phi)
    )


def regularized_fisher_density(theta, phi):
    """
    Densité Fisher multipliée par le jacobien.

    Théoriquement égale à 1 partout dans l'intérieur.
    """

    q, p = regularized_to_original(theta, phi)

    density = fisher_volume_density(q, p)
    jacobian = angular_jacobian(theta, phi)

    return density * jacobian


def regularized_biofield_density(theta, phi):
    """
    Densité BIOFIELD transformée avec le jacobien.
    """

    q, p = regularized_to_original(theta, phi)

    return (
        biofield_volume_density(q, p)
        * angular_jacobian(theta, phi)
    )


# ============================================================
# 6. VALEURS PROPRES GÉNÉRALISÉES
# ============================================================

def generalized_eigenvalues(x, y):
    """
    Valeurs propres de g_F^(-1/2) g_B g_F^(-1/2).
    """

    b11, b12, b22 = biofield_metric(x, y)
    f11, _, f22 = fisher_metric(x, y)

    a = b11 / f11
    c = b22 / f22
    b = b12 / math.sqrt(f11 * f22)

    trace = a + c
    determinant = a * c - b * b

    discriminant = trace * trace - 4.0 * determinant

    if discriminant < -SPD_TOLERANCE:
        raise ArithmeticError("Discriminant négatif.")

    root = math.sqrt(max(0.0, discriminant))

    low = 0.5 * (trace - root)
    high = 0.5 * (trace + root)

    if low <= 0.0 or not math.isfinite(high):
        raise ArithmeticError(
            "Valeurs propres généralisées invalides."
        )

    return low, high


# ============================================================
# 7. COMPARAISON LOCALE
# ============================================================

def local_density_comparison(x, y):
    bio = biofield_volume_density(x, y)
    fisher = fisher_volume_density(x, y)

    return {
        "biofield_effective": bio,
        "biofield_metric_only": math.sqrt(
            biofield_determinant(x, y)
        ),
        "fisher": fisher,
        "effective_ratio": bio / fisher,
        "metric_ratio": (
            math.sqrt(biofield_determinant(x, y)) / fisher
        ),
    }


# ============================================================
# 8. INTÉGRATION NUMÉRIQUE
# ============================================================

def midpoint_integral(function, x0, x1, y0, y1, n):
    validate_resolution(n)

    dx = (x1 - x0) / n
    dy = (y1 - y0) / n

    total = 0.0

    for i in range(n):
        x = x0 + (i + 0.5) * dx

        for j in range(n):
            y = y0 + (j + 0.5) * dy
            value = function(x, y)

            if not math.isfinite(value):
                raise ArithmeticError(
                    "Valeur intégrée non finie."
                )

            total += value * dx * dy

    if not math.isfinite(total):
        raise ArithmeticError("Intégrale non finie.")

    return total


def integrate_biofield_direct(n):
    return midpoint_integral(
        biofield_volume_density,
        0.0, 1.0,
        0.0, 1.0,
        n,
    )


def integrate_fisher_direct(n):
    return midpoint_integral(
        fisher_volume_density,
        0.0, 1.0,
        0.0, 1.0,
        n,
    )


def integrate_biofield_regularized(n):
    return midpoint_integral(
        regularized_biofield_density,
        0.0, math.pi,
        0.0, math.pi,
        n,
    )


def integrate_fisher_regularized(n):
    return midpoint_integral(
        regularized_fisher_density,
        0.0, math.pi,
        0.0, math.pi,
        n,
    )


# ============================================================
# 9. AUDIT DES MÉTRIQUES
# ============================================================

def audit_metrics(samples):
    validate_resolution(samples)

    min_bio = float("inf")
    max_bio = 0.0

    min_generalized = float("inf")
    max_generalized = 0.0

    for i in range(samples):
        x = (i + 0.5) / samples

        for j in range(samples):
            y = (j + 0.5) / samples

            low, high = biofield_metric_eigenvalues(x, y)

            if low <= 0.0 or not math.isfinite(high):
                raise ArithmeticError(
                    "Métrique BIOFIELD non SPD."
                )

            min_bio = min(min_bio, low)
            max_bio = max(max_bio, high)

            gen_low, gen_high = generalized_eigenvalues(x, y)

            min_generalized = min(min_generalized, gen_low)
            max_generalized = max(max_generalized, gen_high)

    return {
        "bio_min": min_bio,
        "bio_max": max_bio,
        "generalized_min": min_generalized,
        "generalized_max": max_generalized,
    }


# ============================================================
# 10. AUDIT DE CONVERGENCE
# ============================================================

def convergence_audit():
    results = []

    for n in RESOLUTIONS:
        bio_direct = integrate_biofield_direct(n)
        fisher_direct = integrate_fisher_direct(n)

        bio_regularized = integrate_biofield_regularized(n)
        fisher_regularized = integrate_fisher_regularized(n)

        results.append({
            "n": n,
            "bio_direct": bio_direct,
            "fisher_direct": fisher_direct,
            "bio_regularized": bio_regularized,
            "fisher_regularized": fisher_regularized,
            "bio_difference": abs(
                bio_direct - bio_regularized
            ),
            "fisher_error": abs(
                fisher_regularized - math.pi ** 2
            ),
            "ratio_direct": bio_direct / fisher_direct,
            "ratio_regularized": (
                bio_regularized / fisher_regularized
            ),
        })

    return results


# ============================================================
# 11. RAPPORT GLOBAL
# ============================================================

def run_audit(samples=101):
    validate_resolution(samples)

    print("=" * 80)
    print("BIOFIELD MODEL — AUDIT FISHER / BIOFIELD RÉGULARISÉ")
    print("=" * 80)

    print("\n1. CORRESPONDANCE CANDIDATE")
    print("-" * 80)
    print("q = x ; p = y")
    print("Domaine : carré unité ouvert")
    print("Transformation : q=sin²(theta/2), p=sin²(phi/2)")

    print("\n2. POSITIVITÉ ET VALEURS PROPRES")
    print("-" * 80)

    metrics = audit_metrics(samples)

    for key, value in metrics.items():
        print(f"{key:24s}: {value:.12e}")

    assert metrics["bio_min"] > 0.0
    assert metrics["generalized_min"] > 0.0

    print("\n3. COMPARAISON LOCALE AU CENTRE")
    print("-" * 80)

    center = local_density_comparison(0.5, 0.5)

    for key, value in center.items():
        print(f"{key:28s}: {value:.12e}")

    print("\n4. CONVERGENCE DES INTÉGRALES")
    print("-" * 80)

    header = (
        f"{'N':>5s} | {'BIO direct':>13s} | "
        f"{'Fisher direct':>13s} | {'BIO régul.':>13s} | "
        f"{'Fisher régul.':>13s}"
    )

    print(header)
    print("-" * len(header))

    results = convergence_audit()

    for row in results:
        print(
            f"{row['n']:5d} | "
            f"{row['bio_direct']:13.8f} | "
            f"{row['fisher_direct']:13.8f} | "
            f"{row['bio_regularized']:13.8f} | "
            f"{row['fisher_regularized']:13.8f}"
        )

    print("\n5. CONTRÔLE ANALYTIQUE DE FISHER")
    print("-" * 80)

    exact = math.pi ** 2
    final = results[-1]

    print(f"Valeur exacte pi²       : {exact:.12f}")
    print(
        "Fisher régularisé      : "
        f"{final['fisher_regularized']:.12f}"
    )
    print(
        "Erreur absolue          : "
        f"{final['fisher_error']:.12e}"
    )

    assert final["fisher_error"] <= FISHER_EXACT_TOLERANCE

    print("\n6. INVARIANCE NUMÉRIQUE DU VOLUME BIOFIELD")
    print("-" * 80)

    print(
        f"{'N':>5s} | {'Écart direct/régularisé':>25s}"
    )
    print("-" * 36)

    for row in results:
        print(
            f"{row['n']:5d} | "
            f"{row['bio_difference']:25.12e}"
        )

    print(
        "Écart final : "
        f"{final['bio_difference']:.12e}"
    )

    assert final["bio_difference"] < COORDINATE_TOLERANCE

    print("\n7. RAPPORTS DE VOLUMES")
    print("-" * 80)

    for row in results:
        print(
            f"N={row['n']:4d} | "
            f"rapport direct={row['ratio_direct']:.10f} | "
            f"rapport régularisé={row['ratio_regularized']:.10f}"
        )

    print("\n8. PORTÉE")
    print("-" * 80)
    print("La transformation régularise la densité de Fisher.")
    print("Son intégrale transformée est exactement pi².")
    print("Le volume BIOFIELD est comparé dans deux systèmes de coordonnées.")
    print("Les écarts numériques dépendent de la résolution.")
    print("Aucune équivalence physique ou perceptive n'est établie.")

    print("\n" + "=" * 80)
    print("AUDIT TERMINÉ — CONTRÔLES RÉUSSIS")
    print("=" * 80)


# ============================================================
# 12. INTERFACE CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Audit régularisé du pont Fisher-BIOFIELD."
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=101,
        help="Résolution de la grille des valeurs propres.",
    )

    args = parser.parse_args()
    run_audit(args.samples)


if __name__ == "__main__":
    main()
