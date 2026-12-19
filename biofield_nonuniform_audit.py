
cat > biofield_nonuniform_audit.py <<'PY'
#!/usr/bin/env python3
"""
BIOFIELD MODEL — AUDIT GÉOMÉTRIQUE NON UNIFORME

Module autonome.
Aucune modification des scripts maîtres ni des tests originaux.
Dépendance : bibliothèque standard Python.

Auteur : Xioranne Lessard
Statut : prototype mathématique exploratoire
"""

import math


# ============================================================
# 1. PARAMÈTRES ET TOLÉRANCES
# ============================================================

COORDINATE_TOLERANCE = 1e-6
SUBDIVISION_TOLERANCE = 1e-12

RESOLUTIONS = (16, 32, 64, 128, 256)


# ============================================================
# 2. VALIDATION DES ENTRÉES
# ============================================================

def validate_resolution(nx, ny=None):
    if isinstance(nx, bool) or not isinstance(nx, int) or nx <= 0:
        raise ValueError("nx doit être un entier strictement positif.")

    if ny is not None:
        if isinstance(ny, bool) or not isinstance(ny, int) or ny <= 0:
            raise ValueError("ny doit être un entier strictement positif.")


def validate_bounds(x0, x1, y0, y1):
    values = (x0, x1, y0, y1)

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Les bornes doivent être finies.")

    if x1 <= x0 or y1 <= y0:
        raise ValueError("Les bornes doivent définir un domaine positif.")


# ============================================================
# 3. CHAMP INFORMATIONNEL NON UNIFORME
# ============================================================

def rho(x, y):
    """Densité spatiale strictement positive."""
    return 1.0 + 0.3 * math.sin(math.pi * x) * math.sin(math.pi * y)


# ============================================================
# 4. MÉTRIQUE RIEMANNIENNE ANISOTROPE
# ============================================================

def metric(x, y):
    """Métrique symétrique 2x2 à coefficients variables."""

    g11 = 1.0 + 0.5 * x
    g22 = 1.0 + 0.4 * y
    g12 = 0.12 * math.sin(math.pi * x) * math.cos(math.pi * y)

    return g11, g12, g22


def metric_determinant(x, y):
    g11, g12, g22 = metric(x, y)
    return g11 * g22 - g12 * g12


def metric_eigenvalues(x, y):
    """Valeurs propres analytiques d'une matrice symétrique 2x2."""

    a, b, c = metric(x, y)

    center = (a + c) / 2.0
    radius = math.hypot((a - c) / 2.0, b)

    return center - radius, center + radius


def validate_metric(x, y):
    determinant = metric_determinant(x, y)
    eigen_min, eigen_max = metric_eigenvalues(x, y)

    return (
        math.isfinite(determinant)
        and math.isfinite(eigen_min)
        and math.isfinite(eigen_max)
        and determinant > 0.0
        and eigen_min > 0.0
        and eigen_max > 0.0
    )


# ============================================================
# 5. ÉLÉMENT DE VOLUME
# ============================================================

def volume_density(x, y):
    if not validate_metric(x, y):
        raise ValueError("Métrique non définie positive.")

    determinant = metric_determinant(x, y)
    density = rho(x, y)

    if not math.isfinite(density) or density <= 0.0:
        raise ValueError("Densité non finie ou non positive.")

    return density * math.sqrt(determinant)


# ============================================================
# 6. INTÉGRATION NUMÉRIQUE PAR POINTS MILIEUX
# ============================================================

def integrate_rectangle(x0, x1, y0, y1, nx, ny=None):
    """Intégration rectangulaire avec résolutions indépendantes."""

    validate_resolution(nx, ny)
    validate_bounds(x0, x1, y0, y1)

    if ny is None:
        ny = nx

    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny

    total = 0.0

    for i in range(nx):
        x = x0 + (i + 0.5) * dx

        for j in range(ny):
            y = y0 + (j + 0.5) * dy
            total += volume_density(x, y) * dx * dy

    if not math.isfinite(total):
        raise ArithmeticError("Résultat d'intégration non fini.")

    return total


def integrate_domain(n):
    """Intégration du domaine unité."""
    return integrate_rectangle(0.0, 1.0, 0.0, 1.0, n)


# ============================================================
# 7. TRANSFORMATION NON LINÉAIRE DES COORDONNÉES
# ============================================================

def coordinate_map(u, v):
    """Transformation du carré unité vers lui-même."""

    amplitude = 0.1

    x = u
    y = v + amplitude * math.sin(math.pi * u) * math.sin(math.pi * v)

    return x, y


def jacobian_determinant(u, v):
    """Déterminant de la matrice jacobienne."""

    amplitude = 0.1

    return (
        1.0
        + amplitude * math.pi
        * math.sin(math.pi * u)
        * math.cos(math.pi * v)
    )


def transformed_volume_density(u, v):
    x, y = coordinate_map(u, v)
    jac = jacobian_determinant(u, v)

    if not math.isfinite(jac) or jac <= 0.0:
        raise ValueError("Transformation non inversible localement.")

    return volume_density(x, y) * jac


def integrate_transformed_domain(n):
    validate_resolution(n)

    dx = 1.0 / n
    dy = 1.0 / n
    total = 0.0

    for i in range(n):
        u = (i + 0.5) * dx

        for j in range(n):
            v = (j + 0.5) * dy
            total += transformed_volume_density(u, v) * dx * dy

    if not math.isfinite(total):
        raise ArithmeticError("Intégration transformée non finie.")

    return total


# ============================================================
# 8. AUDIT DE POSITIVITÉ ET D'ANISOTROPIE
# ============================================================

def audit_metric(samples=101):
    validate_resolution(samples)

    min_eigenvalue = float("inf")
    max_eigenvalue = 0.0

    for i in range(samples):
        x = i / (samples - 1)

        for j in range(samples):
            y = j / (samples - 1)

            if not validate_metric(x, y):
                return False, min_eigenvalue, max_eigenvalue

            low, high = metric_eigenvalues(x, y)
            min_eigenvalue = min(min_eigenvalue, low)
            max_eigenvalue = max(max_eigenvalue, high)

    return True, min_eigenvalue, max_eigenvalue


# ============================================================
# 9. AUDIT DE SUBDIVISION
# ============================================================

def audit_subdivision(n):
    validate_resolution(n)

    whole = integrate_domain(2 * n)

    left = integrate_rectangle(
        0.0, 0.5, 0.0, 1.0, n, 2 * n
    )

    right = integrate_rectangle(
        0.5, 1.0, 0.0, 1.0, n, 2 * n
    )

    subdivided = left + right

    return whole, subdivided, abs(whole - subdivided)


# ============================================================
# 10. AUDIT GLOBAL
# ============================================================

def run_audit():

    print("=" * 72)
    print("BIOFIELD MODEL — AUDIT GÉOMÉTRIQUE NON UNIFORME")
    print("=" * 72)

    # A. Positivité de la métrique
    print("\n1. POSITIVITÉ ET ANISOTROPIE")
    print("-" * 72)

    valid, minimum, maximum = audit_metric()

    print(f"Métrique définie positive : {valid}")
    print(f"Valeur propre minimale    : {minimum:.12f}")
    print(f"Valeur propre maximale    : {maximum:.12f}")

    assert valid, "Échec de positivité de la métrique."

    # B. Convergence
    print("\n2. CONVERGENCE DU VOLUME NON UNIFORME")
    print("-" * 72)

    volumes = []

    for n in RESOLUTIONS:
        volume = integrate_domain(n)
        volumes.append(volume)

        print(f"N={n:4d} | V_eff={volume:.12f}")

    # C. Écarts successifs
    print("\n3. ÉCARTS ENTRE RÉSOLUTIONS")
    print("-" * 72)

    errors = []

    for i in range(1, len(volumes)):
        error = abs(volumes[i] - volumes[i - 1])
        errors.append(error)

        print(
            f"{RESOLUTIONS[i-1]:4d} -> {RESOLUTIONS[i]:4d}"
            f" | écart={error:.12e}"
        )

    convergence_ratios = [
        errors[i - 1] / errors[i]
        for i in range(1, len(errors))
        if errors[i] > 0.0
    ]

    print(
        "Rapports successifs des écarts : "
        + ", ".join(f"{ratio:.6f}" for ratio in convergence_ratios)
    )

    # D. Subdivision
    print("\n4. INVARIANCE PAR SUBDIVISION")
    print("-" * 72)

    whole, subdivided, difference = audit_subdivision(64)

    print(f"Volume global       : {whole:.12f}")
    print(f"Volume subdivisé    : {subdivided:.12f}")
    print(f"Écart               : {difference:.12e}")

    assert difference <= SUBDIVISION_TOLERANCE, (
        "Tolérance de subdivision dépassée."
    )

    # E. Changement de coordonnées
    print("\n5. INVARIANCE PAR CHANGEMENT DE COORDONNÉES")
    print("-" * 72)

    base = integrate_domain(256)
    transformed = integrate_transformed_domain(256)

    absolute_error = abs(transformed - base)
    relative_error = absolute_error / abs(base)

    print(f"Volume initial      : {base:.12f}")
    print(f"Volume transformé   : {transformed:.12f}")
    print(f"Écart absolu        : {absolute_error:.12e}")
    print(f"Écart relatif       : {relative_error:.12e}")
    print(f"Tolérance relative  : {COORDINATE_TOLERANCE:.12e}")

    assert relative_error <= COORDINATE_TOLERANCE, (
        "Tolérance de changement de coordonnées dépassée."
    )

    # F. Contrôles finaux
    print("\n6. PORTÉE ET VALIDATION")
    print("-" * 72)

    assert math.isfinite(base)
    assert math.isfinite(transformed)
    assert base > 0.0
    assert transformed > 0.0

    print("Métrique SPD : vérifiée sur la grille d'audit.")
    print("Densité positive : garantie sur le domaine unité.")
    print("Subdivision : tolérance respectée.")
    print("Coordonnées : tolérance relative respectée.")
    print("Convergence : étudiée numériquement.")
    print("Dimensions physiques : non validées.")
    print("Validation physiologique : non effectuée.")

    print("\n" + "=" * 72)
    print("AUDIT TERMINÉ — CONTRÔLES RÉUSSIS")
    print("=" * 72)


if __name__ == "__main__":
    run_audit()
PY
