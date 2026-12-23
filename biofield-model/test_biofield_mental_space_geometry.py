
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL
Banc indépendant d'audit géométrique
Compatible avec biofield_mental_space_geometry.py v1.3

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Rôle :
- charger le moteur sans le modifier ;
- vérifier son API publique ;
- contrôler des résultats analytiques ;
- vérifier les invariances par permutation et subdivision ;
- examiner la stabilité des métriques presque singulières ;
- mesurer la sensibilité à la transposition ;
- conserver une référence de non-régression liée au SHA-256 du moteur.

Le banc ne constitue pas une validation physiologique
ni une mesure empirique de la conscience.

Utilisation :
    python test_biofield_mental_space_geometry.py

Créer une nouvelle référence :
    python test_biofield_mental_space_geometry.py --enregistrer

Afficher les diagnostics numériques :
    python test_biofield_mental_space_geometry.py --diagnostic
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import unittest

from pathlib import Path
from typing import Any


# ============================================================
# 1. CONFIGURATION
# ============================================================

DOSSIER = Path(__file__).resolve().parent

MOTEUR = DOSSIER / "biofield_mental_space_geometry.py"

REFERENCE = DOSSIER / "reference_v1_3.json"

VERSION_ATTENDUE = "1.3"

TOL = 1e-12

TOL_TRANSPOSE = 1e-10

EPSILONS = (
    1e-4,
    1e-8,
    1e-10,
    1e-12,
    1e-15,
    1e-18,
)


# ============================================================
# 2. CHARGEMENT DU MOTEUR
# ============================================================

def charger_moteur():
    """
    Charge le moteur depuis le même dossier.

    Le moteur est importé comme module indépendant.
    Aucun fichier source n'est modifié.
    """

    if not MOTEUR.is_file():
        raise FileNotFoundError(
            f"Moteur introuvable : {MOTEUR}"
        )

    spec = importlib.util.spec_from_file_location(
        "biofield_mental_space_geometry",
        MOTEUR,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Impossible de créer le chargeur du moteur."
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    return module


ENGINE = charger_moteur()


# ============================================================
# 3. OUTILS INDÉPENDANTS
# ============================================================

def empreinte(path: Path = MOTEUR) -> str:
    """Calcule le SHA-256 exact du fichier moteur."""

    h = hashlib.sha256()

    with path.open("rb") as fichier:
        for bloc in iter(
            lambda: fichier.read(65536),
            b"",
        ):
            h.update(bloc)

    return h.hexdigest()


def presque_egal(
    a: float,
    b: float,
    rel_tol: float = TOL,
    abs_tol: float = 0.0,
) -> bool:
    """Comparaison numérique contrôlée."""

    return math.isclose(
        float(a),
        float(b),
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )


def cellule(
    probability: float,
    widths: tuple[float, ...],
    metric: tuple[tuple[float, ...], ...],
):
    """Construit une cellule avec l'API publique du moteur."""

    return ENGINE.ConfigurationCell(
        probability=probability,
        widths=widths,
        metric=metric,
    )


def volume(
    probability: float,
    widths: tuple[float, ...],
    metric: tuple[tuple[float, ...], ...],
) -> float:
    """Calcule le volume informationnel effectif."""

    resultat = ENGINE.compute_geometry(
        [cellule(probability, widths, metric)]
    )

    return float(resultat.effective_volume)


# ============================================================
# 4. CAS ANALYTIQUES
# ============================================================

def base():
    """
    Cas analytique élémentaire.

    G = [[4, 0], [0, 1]]
    sqrt(det(G)) = 2

    dx = (0.8, 1.0)

    Delta V = 2 * 0.8 = 1.6

    Avec une probabilité égale à 1 :
    V_P = 1.6
    """

    return [
        cellule(
            probability=1.0,
            widths=(0.8, 1.0),
            metric=(
                (4.0, 0.0),
                (0.0, 1.0),
            ),
        )
    ]


def cas_multi_cellules():
    """
    Deux cellules de volumes 1 et 2.

    p = (0.4, 0.6)

    V_P = 1 / (0.4²/1 + 0.6²/2)
        = 1 / 0.34
    """

    return [
        cellule(
            probability=0.4,
            widths=(1.0,),
            metric=((1.0,),),
        ),
        cellule(
            probability=0.6,
            widths=(1.0,),
            metric=((4.0,),),
        ),
    ]


def cas_subdivision():
    """
    Subdivision homogène de la première cellule.

    Cellule initiale :
        p = 0.4
        Delta V = 1

    Deux sous-cellules :
        p = 0.2 chacune
        Delta V = 0.5 chacune

    La seconde cellule reste inchangée.

    Le volume effectif doit rester identique.
    """

    return [
        cellule(
            probability=0.2,
            widths=(0.5,),
            metric=((1.0,),),
        ),
        cellule(
            probability=0.2,
            widths=(0.5,),
            metric=((1.0,),),
        ),
        cellule(
            probability=0.6,
            widths=(1.0,),
            metric=((4.0,),),
        ),
    ]


def presque_singuliere(epsilon: float):
    """Métrique diagonale SPD presque singulière."""

    return (
        (1.0, 0.0),
        (0.0, epsilon),
    )


def presque_singuliere_rotation(epsilon: float):
    """
    Matrice SPD obtenue par rotation à 45 degrés.

    Valeurs propres :
        lambda_1 = 1
        lambda_2 = epsilon

    Son déterminant théorique vaut epsilon.
    """

    a = (1.0 + epsilon) / 2.0
    b = (1.0 - epsilon) / 2.0

    return (
        (a, b),
        (b, a),
    )


def observer_matrice(metric):
    """Retourne le résultat ou l'exception rencontrée."""

    try:
        resultat = volume(
            probability=1.0,
            widths=(1.0, 1.0),
            metric=metric,
        )

        if not math.isfinite(resultat):
            return {
                "statut": "non_fini",
                "valeur": None,
            }

        return {
            "statut": "accepte",
            "valeur": resultat,
        }

    except Exception as erreur:
        return {
            "statut": "rejete",
            "exception": type(erreur).__name__,
            "message": str(erreur),
        }


# ============================================================
# 5. OBSERVATIONS DE RÉFÉRENCE
# ============================================================

def cas_de_reference() -> dict[str, Any]:
    """Construit les observations numériques indépendantes."""

    resultat_base = ENGINE.compute_geometry(base())

    multi = ENGINE.compute_geometry(
        cas_multi_cellules()
    )

    subdivision = ENGINE.compute_geometry(
        cas_subdivision()
    )

    observations = {
        "base_effective_volume": float(
            resultat_base.effective_volume
        ),
        "multi_effective_volume": float(
            multi.effective_volume
        ),
        "subdivision_effective_volume": float(
            subdivision.effective_volume
        ),
        "near_singular": {},
    }

    for epsilon in EPSILONS:
        observations["near_singular"][str(epsilon)] = {
            "diagonal": observer_matrice(
                presque_singuliere(epsilon)
            ),
            "rotation_45": observer_matrice(
                presque_singuliere_rotation(epsilon)
            ),
        }

    return observations


def enregistrer():
    """
    Crée une référence nouvelle.

    Le mode exclusif 'x' interdit tout écrasement.
    La référence conserve le SHA-256 du moteur audité.
    """

    if REFERENCE.exists():
        raise FileExistsError(
            "La référence existe déjà. "
            "Aucun écrasement n'est autorisé : "
            f"{REFERENCE.name}"
        )

    document = {
        "format": "BIOFIELD_GEOMETRY_REFERENCE",
        "version_reference": "1.3",
        "moteur": MOTEUR.name,
        "version_moteur": getattr(
            ENGINE,
            "VERSION",
            None,
        ),
        "sha256_moteur": empreinte(),
        "observations": cas_de_reference(),
    }

    with REFERENCE.open(
        "x",
        encoding="utf-8",
    ) as fichier:
        json.dump(
            document,
            fichier,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )

    print(
        f"Référence créée : {REFERENCE.name}"
    )

    print(
        f"SHA-256 moteur : {document['sha256_moteur']}"
    )


def charger_reference():
    """Charge et vérifie la structure de référence."""

    if not REFERENCE.is_file():
        return None

    with REFERENCE.open(
        "r",
        encoding="utf-8",
    ) as fichier:
        document = json.load(fichier)

    champs = (
        "format",
        "version_reference",
        "moteur",
        "sha256_moteur",
        "observations",
    )

    for champ in champs:
        if champ not in document:
            raise ValueError(
                f"Champ manquant dans la référence : {champ}"
            )

    if document["format"] != "BIOFIELD_GEOMETRY_REFERENCE":
        raise ValueError(
            "Format de référence non reconnu."
        )

    return document


# ============================================================
# 6. AUDIT DU MOTEUR
# ============================================================

class TestBiofieldMentalSpaceGeometry(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.reference = charger_reference()

    # --------------------------------------------------------
    # VERSION ET API
    # --------------------------------------------------------

    def test_version(self):
        self.assertEqual(
            getattr(ENGINE, "VERSION", None),
            VERSION_ATTENDUE,
        )

    def test_api_publique(self):
        self.assertTrue(
            hasattr(ENGINE, "ConfigurationCell")
        )

        self.assertTrue(
            callable(getattr(ENGINE, "compute_geometry", None))
        )

    def test_resultat_contient_effective_volume(self):
        resultat = ENGINE.compute_geometry(base())

        self.assertTrue(
            hasattr(resultat, "effective_volume")
        )

        self.assertTrue(
            math.isfinite(resultat.effective_volume)
        )

    # --------------------------------------------------------
    # RÉSULTATS ANALYTIQUES
    # --------------------------------------------------------

    def test_volume_analytique_base(self):
        resultat = volume(
            probability=1.0,
            widths=(0.8, 1.0),
            metric=(
                (4.0, 0.0),
                (0.0, 1.0),
            ),
        )

        self.assertTrue(
            presque_egal(resultat, 1.6)
        )

    def test_volume_multi_cellules(self):
        resultat = ENGINE.compute_geometry(
            cas_multi_cellules()
        )

        attendu = 1.0 / 0.34

        self.assertTrue(
            presque_egal(
                resultat.effective_volume,
                attendu,
            )
        )

    def test_volume_effectif_positif(self):
        resultat = ENGINE.compute_geometry(base())

        self.assertGreater(
            resultat.effective_volume,
            0.0,
        )

    def test_volume_effectif_fini(self):
        resultat = ENGINE.compute_geometry(base())

        self.assertTrue(
            math.isfinite(resultat.effective_volume)
        )

    # --------------------------------------------------------
    # INVARIANCE PAR PERMUTATION
    # --------------------------------------------------------

    def test_invariance_permutation(self):
        cellules = cas_multi_cellules()

        avant = ENGINE.compute_geometry(
            cellules
        ).effective_volume

        apres = ENGINE.compute_geometry(
            list(reversed(cellules))
        ).effective_volume

        self.assertTrue(
            presque_egal(avant, apres)
        )

    # --------------------------------------------------------
    # INVARIANCE PAR SUBDIVISION
    # --------------------------------------------------------

    def test_invariance_subdivision_homogene(self):
        initial = ENGINE.compute_geometry(
            cas_multi_cellules()
        ).effective_volume

        subdivise = ENGINE.compute_geometry(
            cas_subdivision()
        ).effective_volume

        self.assertTrue(
            presque_egal(initial, subdivise)
        )

    # --------------------------------------------------------
    # MÉTRIQUES NON SPD
    # --------------------------------------------------------

    def test_rejet_matrice_non_symetrique(self):
        matrice = (
            (2.0, 0.5),
            (0.1, 2.0),
        )

        with self.assertRaises(Exception):
            volume(
                probability=1.0,
                widths=(1.0, 1.0),
                metric=matrice,
            )

    def test_rejet_matrice_non_positive(self):
        matrice = (
            (1.0, 0.0),
            (0.0, -1.0),
        )

        with self.assertRaises(Exception):
            volume(
                probability=1.0,
                widths=(1.0, 1.0),
                metric=matrice,
            )

    def test_rejet_matrice_singuliere(self):
        matrice = (
            (1.0, 1.0),
            (1.0, 1.0),
        )

        with self.assertRaises(Exception):
            volume(
                probability=1.0,
                widths=(1.0, 1.0),
                metric=matrice,
            )

    # --------------------------------------------------------
    # TRANSPOSE ET SYMÉTRISATION
    # --------------------------------------------------------

    def test_transposition_matrice_presque_symetrique(self):
        """
        Les deux matrices sont transposées l'une de l'autre.

        Si le moteur symétrise les écarts admis, les résultats
        doivent être numériquement équivalents.
        """

        matrice = (
            (2.0, 1e-15),
            (0.0, 2.0),
        )

        transposee = (
            (2.0, 0.0),
            (1e-15, 2.0),
        )

        a = observer_matrice(matrice)
        b = observer_matrice(transposee)

        self.assertEqual(
            a["statut"],
            b["statut"],
        )

        if a["statut"] == "accepte":
            self.assertTrue(
                presque_egal(
                    a["valeur"],
                    b["valeur"],
                    rel_tol=TOL_TRANSPOSE,
                )
            )

    # --------------------------------------------------------
    # QUASI-SINGULARITÉ
    # --------------------------------------------------------

    def test_quasi_singularite_diagonale(self):
        """
        Chaque epsilon est examiné indépendamment.

        Lorsqu'une matrice est acceptée, son volume théorique
        est sqrt(epsilon).

        Lorsqu'elle est rejetée, le rejet est conservé comme
        observation numérique, sans interrompre la série.
        """

        for epsilon in EPSILONS:
            with self.subTest(epsilon=epsilon):
                observation = observer_matrice(
                    presque_singuliere(epsilon)
                )

                if observation["statut"] == "accepte":
                    attendu = math.sqrt(epsilon)

                    self.assertTrue(
                        presque_egal(
                            observation["valeur"],
                            attendu,
                            rel_tol=1e-8,
                        )
                    )

                else:
                    self.assertEqual(
                        observation["statut"],
                        "rejete",
                    )

    def test_quasi_singularite_rotation(self):
        """
        Examine les mêmes valeurs propres sous rotation.

        Les résultats acceptés doivent être compatibles avec
        sqrt(epsilon), dans la tolérance numérique retenue.
        """

        for epsilon in EPSILONS:
            with self.subTest(epsilon=epsilon):
                observation = observer_matrice(
                    presque_singuliere_rotation(epsilon)
                )

                if observation["statut"] == "accepte":
                    attendu = math.sqrt(epsilon)

                    self.assertTrue(
                        presque_egal(
                            observation["valeur"],
                            attendu,
                            rel_tol=1e-6,
                        )
                    )

                else:
                    self.assertEqual(
                        observation["statut"],
                        "rejete",
                    )

    def test_rotation_stable_a_epsilon_1e_12(self):
        """
        À epsilon = 1e-12, compare la métrique diagonale
        à sa représentation tournée.

        Ce contrôle vérifie l'invariance de représentation
        dans une zone numériquement moins extrême.
        """

        epsilon = 1e-12

        diagonale = observer_matrice(
            presque_singuliere(epsilon)
        )

        rotation = observer_matrice(
            presque_singuliere_rotation(epsilon)
        )

        self.assertEqual(
            diagonale["statut"],
            "accepte",
        )

        self.assertEqual(
            rotation["statut"],
            "accepte",
        )

        self.assertTrue(
            presque_egal(
                diagonale["valeur"],
                rotation["valeur"],
                rel_tol=1e-6,
            )
        )

    # --------------------------------------------------------
    # NON-RÉGRESSION
    # --------------------------------------------------------

    def test_reference_disponible(self):
        if self.reference is None:
            self.skipTest(
                "Référence v1.3 non créée."
            )

        self.assertEqual(
            self.reference["version_reference"],
            "1.3",
        )

    def test_sha256_moteur_reference(self):
        if self.reference is None:
            self.skipTest(
                "Référence v1.3 non créée."
            )

        self.assertEqual(
            self.reference["sha256_moteur"],
            empreinte(),
            "Le moteur a changé depuis la création de la référence.",
        )

    def test_resultats_reference(self):
        if self.reference is None:
            self.skipTest(
                "Référence v1.3 non créée."
            )

        actuels = cas_de_reference()

        attendus = self.reference["observations"]

        self.assertEqual(
            set(actuels),
            set(attendus),
        )

        for nom in (
            "base_effective_volume",
            "multi_effective_volume",
            "subdivision_effective_volume",
        ):
            self.assertTrue(
                presque_egal(
                    actuels[nom],
                    attendus[nom],
                    rel_tol=TOL,
                ),
                f"Non-régression échouée : {nom}",
            )

        self.assertEqual(
            set(actuels["near_singular"]),
            set(attendus["near_singular"]),
        )

        for epsilon in actuels["near_singular"]:
            for representation in (
                "diagonal",
                "rotation_45",
            ):
                a = actuels["near_singular"][epsilon][representation]
                b = attendus["near_singular"][epsilon][representation]

                self.assertEqual(
                    a["statut"],
                    b["statut"],
                    f"Changement de statut : {epsilon}, {representation}",
                )

                if a["statut"] == "accepte":
                    self.assertTrue(
                        presque_egal(
                            a["valeur"],
                            b["valeur"],
                            rel_tol=1e-8,
                        ),
                        f"Changement numérique : {epsilon}, {representation}",
                    )

                elif a["statut"] == "rejete":
                    self.assertEqual(
                        a["exception"],
                        b["exception"],
                    )


# ============================================================
# 7. DIAGNOSTICS
# ============================================================

def diagnostic():
    """Affiche les résultats et la sensibilité numérique."""

    observations = cas_de_reference()

    print("\nBIOFIELD — DIAGNOSTIC GÉOMÉTRIQUE v1.3")
    print("=" * 58)

    print(
        "SHA-256 moteur :",
        empreinte(),
    )

    print(
        "\nVolume analytique de base :",
        observations["base_effective_volume"],
    )

    print(
        "Volume multi-cellules :",
        observations["multi_effective_volume"],
    )

    print(
        "Volume après subdivision :",
        observations["subdivision_effective_volume"],
    )

    print("\nQuasi-singularité :")

    for epsilon, representations in observations[
        "near_singular"
    ].items():

        print(f"\nepsilon = {epsilon}")

        for nom, resultat in representations.items():
            print(
                f"  {nom:12s} : "
                f"{resultat['statut']:10s} "
                f"{resultat.get('valeur', '')}"
            )

    print("\nFin du diagnostic.")


# ============================================================
# 8. POINT D'ENTRÉE
# ============================================================

if __name__ == "__main__":

    if "--enregistrer" in sys.argv:
        enregistrer()

    elif "--diagnostic" in sys.argv:
        diagnostic()

    else:
        unittest.main()
