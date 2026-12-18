
"""
BIOFIELD MODEL — Architecture multicouche
Auteur : Xioranne Lessard
Axiomes Base Labs

Objet :
Formaliser une architecture de configurations multicouches :
- domaines géométriques irréguliers ;
- densités spatiales de configurations ;
- manifestations complémentaires ;
- transformations entre strates ;
- étendues accessibles ;
- mesure candidate du percepton.

Statut :
Prototype mathématique exploratoire.

Limites :
- Les géométries sont décrites par des cellules discrètes.
- Les métriques ne sont pas encore des tenseurs calculés.
- Les transitions ne prouvent pas une conservation physique.
- Aucun volume global n'est calculé sans unité commune.
- Aucune mesure de conscience n'est revendiquée.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import json
import math


# ============================================================
# 1. STRUCTURES FONDAMENTALES
# ============================================================

@dataclass(frozen=True)
class ManifestationPair:
    """
    Deux manifestations complémentaires d'une configuration.
    Les termes sont descriptifs, non nécessairement physiques.
    """
    first: str
    complementary: str


@dataclass
class Cell:
    """
    Élément discret d'un domaine configurationnel.

    measure :
        Mesure géométrique de la cellule dans l'unité déclarée.

    probability :
        Poids probabiliste spatial/configurationnel entre 0 et 1.

    accessibility :
        Degré d'accessibilité de la configuration entre 0 et 1.
    """
    cell_id: str
    coordinates: tuple
    measure: float
    probability: float
    accessibility: float

    def validate(self):
        if not self.cell_id:
            raise ValueError("Identifiant de cellule vide.")

        if self.measure <= 0:
            raise ValueError("La mesure doit être positive.")

        if not 0 <= self.probability <= 1:
            raise ValueError("La probabilité doit être comprise entre 0 et 1.")

        if not 0 <= self.accessibility <= 1:
            raise ValueError("L'accessibilité doit être comprise entre 0 et 1.")

        if not self.coordinates:
            raise ValueError("Coordonnées manquantes.")

        if not all(math.isfinite(float(x)) for x in self.coordinates):
            raise ValueError("Coordonnées non finies.")


@dataclass
class Layer:
    """
    Une strate du modèle multicouche.

    geometry_name :
        Description de la géométrie propre à la strate.

    metric_name :
        Nom ou description de la métrique utilisée.
        Le calcul d'un tenseur métrique reste à implémenter.
    """
    layer_id: str
    name: str
    geometry_name: str
    metric_name: str
    manifestations: ManifestationPair
    cells: List[Cell] = field(default_factory=list)

    def validate(self):
        if not self.layer_id or not self.name:
            raise ValueError("Identité de strate incomplète.")

        if not self.cells:
            raise ValueError(
                f"La strate {self.name} ne contient aucune cellule."
            )

        identifiers = set()

        for cell in self.cells:
            cell.validate()

            if cell.cell_id in identifiers:
                raise ValueError(
                    f"Identifiant de cellule dupliqué : {cell.cell_id}"
                )

            identifiers.add(cell.cell_id)


@dataclass
class Configuration:
    """
    Organisation relationnelle susceptible de traverser plusieurs strates.
    """
    configuration_id: str
    description: str
    layer_ids: List[str]

    def validate(self, known_layers):
        if not self.configuration_id:
            raise ValueError("Identifiant de configuration manquant.")

        if not self.layer_ids:
            raise ValueError("La configuration doit référencer une strate.")

        for layer_id in self.layer_ids:
            if layer_id not in known_layers:
                raise ValueError(
                    f"Strate inconnue dans la configuration : {layer_id}"
                )


@dataclass
class Transition:
    """
    Relation entre deux strates.

    identity_retention :
        Paramètre descriptif exploratoire.
        Il ne constitue pas une mesure physique de conservation.
    """
    source_layer: str
    target_layer: str
    description: str
    identity_retention: Optional[float] = None

    def validate(self):
        if self.source_layer == self.target_layer:
            raise ValueError(
                "Une transition doit relier deux strates distinctes."
            )

        if self.identity_retention is not None:
            if not 0 <= self.identity_retention <= 1:
                raise ValueError(
                    "La rétention d'identité doit être entre 0 et 1."
                )


# ============================================================
# 2. MODÈLE MULTICOUCHE
# ============================================================

class MultilayerModel:

    def __init__(self, measure_unit="u3"):
        self.measure_unit = measure_unit
        self.layers: Dict[str, Layer] = {}
        self.configurations: Dict[str, Configuration] = {}
        self.transitions: List[Transition] = []

    def add_layer(self, layer: Layer):
        layer.validate()

        if layer.layer_id in self.layers:
            raise ValueError("Cette strate existe déjà.")

        self.layers[layer.layer_id] = layer

    def add_configuration(self, configuration: Configuration):
        configuration.validate(self.layers)

        if configuration.configuration_id in self.configurations:
            raise ValueError("Cette configuration existe déjà.")

        self.configurations[
            configuration.configuration_id
        ] = configuration

    def add_transition(self, transition: Transition):
        transition.validate()

        if transition.source_layer not in self.layers:
            raise ValueError("Strate source inconnue.")

        if transition.target_layer not in self.layers:
            raise ValueError("Strate cible inconnue.")

        self.transitions.append(transition)

    # ========================================================
    # 3. MESURES PAR STRATE
    # ========================================================

    def layer_extent(
        self,
        layer_id,
        accessibility_threshold=0.0
    ):
        """
        Étendue géométrique des cellules accessibles.

        Une cellule est retenue si son accessibilité atteint
        le seuil demandé.

        La probabilité spatiale n'est pas utilisée ici :
        cette mesure représente l'étendue, non la fréquence.
        """
        if layer_id not in self.layers:
            raise KeyError("Strate inconnue.")

        if not 0 <= accessibility_threshold <= 1:
            raise ValueError("Seuil d'accessibilité invalide.")

        layer = self.layers[layer_id]

        return sum(
            cell.measure
            for cell in layer.cells
            if cell.accessibility >= accessibility_threshold
        )

    def weighted_extent(
        self,
        layer_id,
        accessibility_threshold=0.0
    ):
        """
        Étendue configurationnelle pondérée.

        Chaque cellule contribue selon :
            mesure × probabilité spatiale × accessibilité

        Ce résultat est un indicateur exploratoire.
        Il ne constitue pas une unité physique nouvelle.
        """
        if layer_id not in self.layers:
            raise KeyError("Strate inconnue.")

        if not 0 <= accessibility_threshold <= 1:
            raise ValueError("Seuil d'accessibilité invalide.")

        layer = self.layers[layer_id]

        return sum(
            cell.measure * cell.probability * cell.accessibility
            for cell in layer.cells
            if cell.accessibility >= accessibility_threshold
        )

    def spatial_distribution(self, layer_id):
        """
        Retourne les probabilités spatiales de chaque cellule.
        """
        if layer_id not in self.layers:
            raise KeyError("Strate inconnue.")

        return {
            cell.cell_id: cell.probability
            for cell in self.layers[layer_id].cells
        }

    # ========================================================
    # 4. ANALYSE DES MANIFESTATIONS COMPLÉMENTAIRES
    # ========================================================

    def manifestation_report(self):
        report = {}

        for layer_id, layer in self.layers.items():
            report[layer_id] = {
                "layer": layer.name,
                "first_manifestation":
                    layer.manifestations.first,
                "complementary_manifestation":
                    layer.manifestations.complementary
            }

        return report

    # ========================================================
    # 5. TRANSFORMATIONS ENTRE STRATES
    # ========================================================

    def transition_report(self):
        results = []

        for transition in self.transitions:
            results.append({
                "source": transition.source_layer,
                "target": transition.target_layer,
                "description": transition.description,
                "identity_retention":
                    transition.identity_retention
            })

        return results

    # ========================================================
    # 6. MESURE CANDIDATE DU PERCEPTON
    # ========================================================

    def percepton_report(
        self,
        accessibility_threshold=0.0
    ):
        """
        Le percepton est traité comme une mesure candidate
        de l'étendue configurationnelle.

        Les résultats restent séparés par strate.

        Aucun total global n'est produit tant que les
        métriques et unités des strates ne sont pas reliées.
        """
        results = {}

        for layer_id, layer in self.layers.items():

            results[layer_id] = {
                "name": layer.name,
                "geometric_extent":
                    self.layer_extent(
                        layer_id,
                        accessibility_threshold
                    ),
                "weighted_extent":
                    self.weighted_extent(
                        layer_id,
                        accessibility_threshold
                    ),
                "unit": self.measure_unit,
                "metric": layer.metric_name,
                "geometry": layer.geometry_name
            }

        return {
            "candidate": "percepton",
            "definition":
                "Étendue configurationnelle par strate",
            "global_measure": None,
            "global_measure_status":
                "Non calculable sans métrique commune",
            "layers": results
        }

    # ========================================================
    # 7. RAPPORT COMPLET
    # ========================================================

    def audit(self, accessibility_threshold=0.0):

        return {
            "model": "BIOFIELD MODEL",
            "architecture": "multicouche",
            "measure_unit": self.measure_unit,
            "number_of_layers": len(self.layers),
            "number_of_configurations":
                len(self.configurations),
            "number_of_transitions":
                len(self.transitions),
            "manifestations":
                self.manifestation_report(),
            "transitions":
                self.transition_report(),
            "percepton":
                self.percepton_report(
                    accessibility_threshold
                ),
            "limitations": [
                "Géométrie discrétisée",
                "Métriques propres non encore calculées",
                "Pas de métrique globale commune",
                "Pas de validation physiologique",
                "Pas de dualité quantique nouvelle démontrée"
            ]
        }


# ============================================================
# 8. SCÉNARIO EXPLORATOIRE DE DÉMONSTRATION
# ============================================================

def build_demo_model():

    model = MultilayerModel(measure_unit="u3")

    model.add_layer(
        Layer(
            layer_id="physiological",
            name="Physiologique",
            geometry_name="Domaine irrégulier discret",
            metric_name="Métrique physiologique à définir",
            manifestations=ManifestationPair(
                "Activité locale",
                "Coordination globale"
            ),
            cells=[
                Cell("p1", (0.0, 0.0, 0.0), 1.0, 0.90, 1.0),
                Cell("p2", (1.0, 0.0, 0.0), 1.5, 0.70, 0.9),
                Cell("p3", (1.0, 1.0, 0.0), 0.8, 0.40, 0.6)
            ]
        )
    )

    model.add_layer(
        Layer(
            layer_id="magnetic",
            name="Magnétique",
            geometry_name="Domaine extérieur irrégulier",
            metric_name="Métrique spatiale euclidienne provisoire",
            manifestations=ManifestationPair(
                "Champ localisé",
                "Distribution spatiale"
            ),
            cells=[
                Cell("m1", (0.0, 0.0, 1.0), 2.0, 0.80, 1.0),
                Cell("m2", (1.0, 0.0, 2.0), 2.5, 0.50, 0.8),
                Cell("m3", (2.0, 1.0, 2.0), 3.0, 0.20, 0.4)
            ]
        )
    )

    model.add_layer(
        Layer(
            layer_id="configurational",
            name="Configurationnel",
            geometry_name="Domaine relationnel non sphérique",
            metric_name="Métrique relationnelle à définir",
            manifestations=ManifestationPair(
                "Arborescence relationnelle",
                "Occurrence localisée"
            ),
            cells=[
                Cell("c1", (0.0, 1.0, 0.0), 1.2, 0.95, 0.9),
                Cell("c2", (1.0, 2.0, 0.0), 2.0, 0.75, 0.8),
                Cell("c3", (2.0, 3.0, 1.0), 2.8, 0.35, 0.5)
            ]
        )
    )

    model.add_layer(
        Layer(
            layer_id="probabilistic",
            name="Probabiliste",
            geometry_name="Distribution de configurations",
            metric_name="Métrique probabiliste à définir",
            manifestations=ManifestationPair(
                "Possibilité distribuée",
                "Réalisation particulière"
            ),
            cells=[
                Cell("b1", (0.0, 0.0, 2.0), 1.5, 0.85, 0.9),
                Cell("b2", (1.0, 1.0, 2.0), 2.5, 0.65, 0.7),
                Cell("b3", (3.0, 1.0, 3.0), 3.0, 0.25, 0.3)
            ]
        )
    )

    model.add_layer(
        Layer(
            layer_id="embedding",
            name="Enfouissement",
            geometry_name="Domaine d'accessibilité variable",
            metric_name="Métrique inconnue à déterminer",
            manifestations=ManifestationPair(
                "Organisation accessible",
                "Organisation moins accessible"
            ),
            cells=[
                Cell("e1", (0.0, 2.0, 1.0), 2.0, 0.60, 0.8),
                Cell("e2", (2.0, 2.0, 2.0), 3.0, 0.40, 0.5),
                Cell("e3", (4.0, 3.0, 3.0), 4.0, 0.15, 0.2)
            ]
        )
    )

    model.add_configuration(
        Configuration(
            configuration_id="idea_001",
            description="Configuration relationnelle exploratoire",
            layer_ids=[
                "physiological",
                "magnetic",
                "configurational",
                "probabilistic",
                "embedding"
            ]
        )
    )

    model.add_transition(
        Transition(
            "physiological",
            "magnetic",
            "Passage entre activité physiologique et observable magnétique."
        )
    )

    model.add_transition(
        Transition(
            "magnetic",
            "configurational",
            "Relation à étudier entre observable et organisation."
        )
    )

    model.add_transition(
        Transition(
            "configurational",
            "probabilistic",
            "Passage descriptif vers une distribution de possibilités."
        )
    )

    model.add_transition(
        Transition(
            "probabilistic",
            "embedding",
            "Accessibilité variable des configurations."
        )
    )

    return model


# ============================================================
# 9. EXÉCUTION
# ============================================================

def main():

    model = build_demo_model()

    report = model.audit(
        accessibility_threshold=0.0
    )

    print("=" * 65)
    print("BIOFIELD MODEL — AUDIT MULTICOUCHE")
    print("=" * 65)

    print(json.dumps(
        report,
        indent=4,
        ensure_ascii=False
    ))

    print("\nAUDIT TERMINÉ.")
    print("Les mesures sont exploratoires et séparées par strate.")


if __name__ == "__main__":
    main()
