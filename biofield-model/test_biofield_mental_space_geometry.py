"""Banc indépendant pour biofield_mental_space_geometry.py v1.1 reconstruite.

Le moteur est lu, jamais modifié.
Fonction testée : compute_geometry.
"""
import hashlib
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

# Reçoit les cellules et retourne un résultat ayant effective_volume.
NOM_FONCTION = "compute_geometry"

DOSSIER = Path(__file__).resolve().parent
MOTEUR = DOSSIER / "biofield_mental_space_geometry.py"
REFERENCE = DOSSIER / "reference_v1_1_reconstruite.json"
TOL = 1e-12


def charger_moteur():
    spec = importlib.util.spec_from_file_location("moteur_v1_1", MOTEUR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # requis par les dataclasses
    spec.loader.exec_module(module)
    return module


def empreinte():
    return hashlib.sha256(MOTEUR.read_bytes()).hexdigest()


def cellule(m, p, widths=(1.0,), metric=((1.0,),)):
    return m.ConfigurationCell(probability=p, widths=widths, metric=metric)


def volume(m, cellules):
    if not NOM_FONCTION:
        raise RuntimeError("Renseigner NOM_FONCTION en tête du fichier.")
    # Hypothèse : la fonction accepte une séquence de cellules.
    return getattr(m, NOM_FONCTION)(cellules).effective_volume


def base(m):
    return [cellule(m, 0.25), cellule(m, 0.75)]


def presque_singuliere(m, eps):
    return [cellule(m, 1.0, (1.0, 1.0), ((1.0, 0.0), (0.0, eps)))]


def cas_de_reference(m):
    cas = {"base": lambda: base(m)}
    for eps in (1e-4, 1e-8, 1e-10, 1e-12, 1e-15, 1e-18):
        cas[f"eps_{eps:g}"] = lambda e=eps: presque_singuliere(m, e)
    return cas


def observer(m, fabrique):
    try:
        return {"accepte": True, "volume": float(volume(m, fabrique()))}
    except (ValueError, ArithmeticError) as erreur:
        return {"accepte": False, "erreur": type(erreur).__name__}


class TestGeometrieIndependante(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = charger_moteur()

    def test_version(self):
        self.assertEqual(self.module.VERSION, "1.1-reconstruite")

    def test_asymetrie_nette_refusee(self):
        g = ((1.0, 0.5 + 1e-6), (0.5, 1.0))
        with self.assertRaises(ValueError):
            volume(self.module, [cellule(self.module, 1.0, (1.0, 1.0), g)])

    def test_presque_symetrique_effet_mesure(self):
        """Compare G et sa transposée : Cholesky lit le triangle inférieur."""
        m = self.module
        for hors_diag in (0.5, 1.0 - 1e-8):
            with self.subTest(hors_diagonale=hors_diag):
                autre = hors_diag * (1 + 5e-13)
                g = ((1.0, autre), (hors_diag, 1.0))
                t = ((1.0, hors_diag), (autre, 1.0))
                a = volume(m, [cellule(m, 1.0, (1.0, 1.0), g)])
                b = volume(m, [cellule(m, 1.0, (1.0, 1.0), t)])
                ecart = abs(a - b) / b
                print(f"\nhors diagonale {hors_diag!r} : "
                      f"écart G / transposée {ecart:.3e}")
                self.assertTrue(math.isfinite(ecart))

    def test_api(self):
        self.assertTrue(callable(getattr(self.module, NOM_FONCTION, None)))
        resultat = getattr(self.module, NOM_FONCTION)(base(self.module))
        self.assertTrue(hasattr(resultat, "effective_volume"))

    def test_valeur_analytique_de_base(self):
        # V = 1 / somme(p^2 / dV) = 1 / (0.0625 + 0.5625) = 1.6
        v = volume(self.module, base(self.module))
        self.assertTrue(math.isclose(v, 1.6, rel_tol=TOL), v)

    def test_volume_fini_et_positif(self):
        v = volume(self.module, base(self.module))
        self.assertTrue(math.isfinite(v))
        self.assertGreater(v, 0.0)

    def test_permutation_des_cellules(self):
        a = volume(self.module, base(self.module))
        b = volume(self.module, base(self.module)[::-1])
        self.assertTrue(math.isclose(a, b, rel_tol=TOL), (a, b))

    def test_subdivision_homogene(self):
        m = self.module
        attendu = volume(m, base(m))
        for f in (0.5, 0.2, 0.01):
            with self.subTest(fraction=f):
                divisees = [
                    cellule(m, 0.25 * f, (f,)),
                    cellule(m, 0.25 * (1 - f), (1 - f,)),
                    cellule(m, 0.75),
                ]
                obtenu = volume(m, divisees)
                self.assertTrue(
                    math.isclose(attendu, obtenu, rel_tol=TOL),
                    (attendu, obtenu),
                )

    def test_metrique_non_definie_positive_refusee(self):
        for eps in (0.0, -1.0):
            with self.subTest(eps=eps):
                with self.assertRaises((ValueError, ArithmeticError)):
                    volume(self.module, presque_singuliere(self.module, eps))

    def test_volume_analytique_pres_de_la_singularite(self):
        """Volume attendu : sqrt(eps), métrique diagonale puis tournée à 45°."""
        m = self.module
        for eps in (1e-4, 1e-8, 1e-10, 1e-12):
            a, b = (1.0 + eps) / 2, (1.0 - eps) / 2
            variantes = {
                "diagonale": (((1.0, 0.0), (0.0, eps)), TOL),
                # L'arrondi des coefficients est amplifié en 1/eps.
                "tournee": (((a, b), (b, a)), max(TOL, 1e-15 / eps)),
            }
            for nom, (metrique, tol) in variantes.items():
                with self.subTest(eps=eps, metrique=nom):
                    cellules = [cellule(m, 1.0, (1.0, 1.0), metrique)]
                    cas = f"eps={eps:g} {nom}"
                    try:
                        v = volume(m, cellules)
                    except (ValueError, ArithmeticError) as erreur:
                        print(f"\n{cas} : REFUS {erreur}")
                        if eps == 1e-4:
                            self.fail(f"Matrice bien définie refusée : {erreur}")
                        self.skipTest(f"Refus du moteur : {erreur}")
                    attendu = math.sqrt(eps)
                    ecart = abs(v - attendu) / attendu
                    print(f"\n{cas} : erreur relative {ecart:.3e} "
                          f"(tolérance {tol:.1e})")
                    self.assertTrue(
                        math.isclose(v, attendu, rel_tol=tol), (v, attendu)
                    )

    def test_non_regression_v1_1(self):
        self.assertTrue(
            REFERENCE.exists(),
            "Référence absente : lancer ce script avec --enregistrer.",
        )
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        self.assertEqual(empreinte(), ref["sha256"], "Le moteur a changé.")
        cas = cas_de_reference(self.module)
        self.assertEqual(set(cas), set(ref["cas"]))
        for nom, fabrique in cas.items():
            with self.subTest(cas=nom):
                avant = ref["cas"][nom]
                apres = observer(self.module, fabrique)
                self.assertEqual(apres["accepte"], avant["accepte"])
                if avant["accepte"]:
                    self.assertTrue(
                        math.isclose(
                            apres["volume"], avant["volume"], rel_tol=TOL
                        ),
                        (avant, apres),
                    )
                else:
                    self.assertEqual(apres["erreur"], avant["erreur"])


def enregistrer():
    m = charger_moteur()
    donnees = {
        "sha256": empreinte(),
        "cas": {n: observer(m, f) for n, f in cas_de_reference(m).items()},
    }
    if not donnees["cas"]["base"]["accepte"]:
        sys.exit("Cas de base refusé : référence non créée.")
    # Mode "x" : une référence existante n'est jamais écrasée.
    with REFERENCE.open("x", encoding="utf-8") as sortie:
        json.dump(donnees, sortie, indent=2)
    print(json.dumps(donnees, indent=2))


if __name__ == "__main__":
    if "--enregistrer" in sys.argv:
        enregistrer()
    else:
        unittest.main()
