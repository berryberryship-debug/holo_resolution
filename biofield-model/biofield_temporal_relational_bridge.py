
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — TEMPORAL RELATIONAL BRIDGE
===========================================

Auteur : Xioranne Lessard
Laboratoire : Axiomes Base Labs

Fichier :
biofield_temporal_relational_bridge.py

STATUT
------
Prototype mathématique exploratoire.
Les relations, disponibilités, activations et associations sont
des variables de modèle. Elles ne constituent pas des mesures
physiologiques ou neuronales établies.

OBJECTIF
--------
Décrire la dynamique temporelle de relations qui peuvent être :

1. actives dans l'occurrence présente ;
2. latentes mais encore disponibles ;
3. réactivées par une nouvelle occurrence ;
4. devenues pratiquement indisponibles selon le modèle.

DISTINCTIONS FONDAMENTALES
--------------------------
A_i(t) : activation actuelle de la relation i.
D_i(t) : disponibilité latente de la relation i.
Delta_t : durée depuis la dernière mise à jour.

DYNAMIQUE
---------
Décroissance temporelle :

    D_i(t) = D_i(t0) * exp(-ln(2) * Delta_t / H_i)

Renforcement après activation :

    D_i(t+) = D_i(t) + eta * A_i(t) * (1 - D_i(t))

Réactivation associative :

    A_j(t) = max(
        activation_directe_j,
        activation_indirecte_j
    )

L'activation indirecte est produite par les relations voisines,
pondérées par les liens associatifs et leur disponibilité.

La disponibilité de la cible est appliquée une seule fois.

Les associations sont évaluées sur un seul niveau de voisinage.
Aucune propagation récursive illimitée n'est postulée.

CORRECTIONS
-----------
1. Une activation strictement positive est nécessaire pour classer
   une relation comme active, même si le seuil vaut zéro.

2. La première occurrence peut être située à un temps négatif.
   Elle initialise l'horloge.
   Les occurrences suivantes ne peuvent pas faire reculer le temps.

LIMITES
-------
- Les demi-vies sont des paramètres synthétiques.
- Les liens associatifs sont fournis ou construits explicitement.
- Une disponibilité élevée ne prouve pas la conservation intégrale
  d'un souvenir.
- Une réactivation computationnelle ne démontre pas une réactivation
  neuronale.
- Aucune équivalence entre volume spatial et volume temporel
  n'est supposée.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import unittest
from typing import Any, Mapping


# ============================================================
# 1. VALIDATION
# ============================================================

def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")
    return result


def _unit_interval(value: float, name: str) -> float:
    result = _finite(value, name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(
            f"{name} doit être compris entre 0 et 1."
        )
    return result


def _positive(value: float, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(
            f"{name} doit être strictement positif."
        )
    return result


# ============================================================
# 2. STRUCTURES DE DONNÉES
# ============================================================

@dataclass(frozen=True)
class RelationSpec:
    relation_id: str
    half_life: float
    initial_availability: float = 1.0
    reinforcement: float = 0.25
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.relation_id.strip():
            raise ValueError(
                "relation_id ne peut pas être vide."
            )

        _positive(self.half_life, "half_life")

        _unit_interval(
            self.initial_availability,
            "initial_availability",
        )

        _unit_interval(
            self.reinforcement,
            "reinforcement",
        )


@dataclass
class RelationState:
    relation_id: str
    availability: float
    activation: float = 0.0
    last_activation_time: float | None = None

    # None : aucune origine temporelle initialisée.
    last_update_time: float | None = None

    state: str = "latent"


@dataclass(frozen=True)
class Association:
    source_id: str
    target_id: str
    weight: float

    def __post_init__(self) -> None:
        if not self.source_id.strip() or not self.target_id.strip():
            raise ValueError(
                "Les identifiants d'association sont obligatoires."
            )

        if self.source_id == self.target_id:
            raise ValueError(
                "Une relation ne peut pas être associée à elle-même."
            )

        _unit_interval(
            self.weight,
            "association weight",
        )


@dataclass(frozen=True)
class RelationSnapshot:
    relation_id: str
    activation: float
    availability: float
    elapsed_since_activation: float | None
    reactivation_score: float
    state: str


@dataclass(frozen=True)
class TemporalRecord:
    time: float
    occurrence_id: str
    direct_relation_ids: tuple[str, ...]
    snapshots: tuple[RelationSnapshot, ...]
    activated_relation_ids: tuple[str, ...]
    latent_relation_ids: tuple[str, ...]
    unavailable_relation_ids: tuple[str, ...]


@dataclass(frozen=True)
class TemporalAudit:
    records: tuple[TemporalRecord, ...]
    relation_count: int
    association_count: int
    initial_time: float
    final_time: float


# ============================================================
# 3. MOTEUR TEMPOREL RELATIONNEL
# ============================================================

class TemporalRelationalBridge:

    def __init__(
        self,
        activation_threshold: float = 0.10,
        availability_floor: float = 1e-6,
    ) -> None:

        self.activation_threshold = _unit_interval(
            activation_threshold,
            "activation_threshold",
        )

        self.availability_floor = _unit_interval(
            availability_floor,
            "availability_floor",
        )

        self._specs: dict[str, RelationSpec] = {}

        self._states: dict[str, RelationState] = {}

        self._associations: dict[
            tuple[str, str], Association
        ] = {}

        self._records: list[TemporalRecord] = []

        self._current_time: float | None = None
        self._initial_time: float | None = None

    # --------------------------------------------------------
    # 3.1 Enregistrement des relations
    # --------------------------------------------------------

    def add_relation(
        self,
        relation_id: str,
        half_life: float,
        initial_availability: float = 1.0,
        reinforcement: float = 0.25,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:

        spec = RelationSpec(
            relation_id=relation_id,
            half_life=half_life,
            initial_availability=initial_availability,
            reinforcement=reinforcement,
            metadata=dict(metadata or {}),
        )

        if spec.relation_id in self._specs:
            raise ValueError(
                f"Relation déjà enregistrée : {spec.relation_id}"
            )

        self._specs[spec.relation_id] = spec

        self._states[spec.relation_id] = RelationState(
            relation_id=spec.relation_id,
            availability=spec.initial_availability,

            # Avant la première occurrence, l'horloge
            # n'est pas encore initialisée.
            #
            # Une relation ajoutée après le début de la
            # simulation prend l'heure courante.
            last_update_time=self._current_time,

            state=self._classify(
                0.0,
                spec.initial_availability,
            ),
        )

    # --------------------------------------------------------
    # 3.2 Adaptateur des événements spatiaux
    # --------------------------------------------------------

    def register_memory_event(
        self,
        event: Any,
        half_life: float = 100.0,
        reinforcement: float = 0.25,
    ) -> None:
        """
        Enregistre un objet compatible avec MemoryEvent.

        Attributs attendus :
        - event_id
        - appearance_probability
        - buried
        - trajectory (facultatif)

        La trajectoire spatiale est conservée comme métadonnée.
        Elle n'est pas transformée en distance associative.
        """

        required = (
            "event_id",
            "appearance_probability",
            "buried",
        )

        if not all(
            hasattr(event, name)
            for name in required
        ):
            raise TypeError(
                "L'objet doit exposer event_id, "
                "appearance_probability et buried."
            )

        metadata = {
            "source": "MemoryEvent",
            "buried": bool(event.buried),
        }

        if hasattr(event, "trajectory"):
            metadata["trajectory"] = tuple(
                event.trajectory
            )

        if hasattr(event, "origin"):
            metadata["origin"] = event.origin

        if hasattr(event, "endpoint"):
            metadata["endpoint"] = event.endpoint

        self.add_relation(
            relation_id=str(event.event_id),
            half_life=half_life,
            initial_availability=float(
                event.appearance_probability
            ),
            reinforcement=reinforcement,
            metadata=metadata,
        )

        # L'enregistrement d'un événement n'est pas une activation.

    # --------------------------------------------------------
    # 3.3 Associations
    # --------------------------------------------------------

    def add_association(
        self,
        source_id: str,
        target_id: str,
        weight: float,
        bidirectional: bool = True,
    ) -> None:

        if source_id not in self._specs:
            raise KeyError(
                f"Relation inconnue : {source_id}"
            )

        if target_id not in self._specs:
            raise KeyError(
                f"Relation inconnue : {target_id}"
            )

        association = Association(
            source_id,
            target_id,
            weight,
        )

        key = (source_id, target_id)

        if key in self._associations:
            raise ValueError(
                "Association déjà enregistrée."
            )

        self._associations[key] = association

        if bidirectional:
            reverse_key = (target_id, source_id)

            if reverse_key in self._associations:
                del self._associations[key]
                raise ValueError(
                    "Association inverse déjà enregistrée."
                )

            self._associations[reverse_key] = Association(
                target_id,
                source_id,
                weight,
            )

    # --------------------------------------------------------
    # 3.4 Décroissance temporelle
    # --------------------------------------------------------

    def _decay_availability(
        self,
        state: RelationState,
        spec: RelationSpec,
        time: float,
    ) -> None:

        # Première occurrence :
        # elle initialise l'horloge de cette relation.
        #
        # Aucun intervalle de décroissance n'est appliqué
        # avant cette première référence temporelle.
        if state.last_update_time is None:
            state.last_update_time = time
            return

        elapsed = time - state.last_update_time

        if elapsed < 0.0:
            raise ValueError(
                "Le temps ne peut pas reculer."
            )

        if elapsed > 0.0:
            decay = math.exp(
                -math.log(2.0)
                * elapsed
                / spec.half_life
            )

            state.availability *= decay

        state.last_update_time = time

    # --------------------------------------------------------
    # 3.5 Classification des états
    # --------------------------------------------------------

    def _classify(
        self,
        activation: float,
        availability: float,
    ) -> str:

        # Une activation strictement positive est obligatoire.
        # Un seuil nul ne suffit pas à rendre active une relation
        # dont l'activation est nulle.
        if (
            activation > 0.0
            and activation >= self.activation_threshold
        ):
            return "active"

        if availability >= self.availability_floor:
            return "latent"

        return "unavailable"

    # --------------------------------------------------------
    # 3.6 Calcul de disponibilité temporelle
    # --------------------------------------------------------

    def _elapsed_since_activation(
        self,
        state: RelationState,
        time: float,
    ) -> float | None:

        if state.last_activation_time is None:
            return None

        return time - state.last_activation_time

    # --------------------------------------------------------
    # 3.7 Activation associative à un seul niveau
    # --------------------------------------------------------

    def _associative_activation(
        self,
        direct: Mapping[str, float],
    ) -> dict[str, float]:

        indirect = {
            relation_id: 0.0
            for relation_id in self._specs
        }

        for (
            source,
            target,
        ), association in self._associations.items():

            source_activation = direct.get(
                source,
                0.0,
            )

            if source_activation <= 0.0:
                continue

            target_availability = (
                self._states[target].availability
            )

            candidate = (
                source_activation
                * association.weight
                * target_availability
            )

            indirect[target] = max(
                indirect[target],
                candidate,
            )

        return indirect

    # --------------------------------------------------------
    # 3.8 Avancement temporel
    # --------------------------------------------------------

    def advance(
        self,
        time: float,
        occurrence_id: str,
        direct_activations: Mapping[str, float],
    ) -> TemporalRecord:

        current_time = _finite(
            time,
            "time",
        )

        if not occurrence_id.strip():
            raise ValueError(
                "occurrence_id ne peut pas être vide."
            )

        # Le contrôle chronologique commence après
        # la première occurrence.
        #
        # La première occurrence peut donc être négative.
        if self._current_time is not None:
            if current_time < self._current_time:
                raise ValueError(
                    "Le temps ne peut pas reculer."
                )

        # Vérification des entrées directes.
        direct: dict[str, float] = {}

        for relation_id, value in direct_activations.items():

            if relation_id not in self._specs:
                raise KeyError(
                    f"Relation inconnue : {relation_id}"
                )

            direct[relation_id] = _unit_interval(
                value,
                f"activation de {relation_id}",
            )

        # Initialisation de l'origine temporelle.
        if self._current_time is None:
            self._initial_time = current_time

        # Décroissance avant la nouvelle occurrence.
        for relation_id, state in self._states.items():

            self._decay_availability(
                state,
                self._specs[relation_id],
                current_time,
            )

        # Activation associative à un seul niveau.
        indirect = self._associative_activation(
            direct
        )

        # Mise à jour des états.
        snapshots = []

        for relation_id, state in self._states.items():

            direct_value = direct.get(
                relation_id,
                0.0,
            )

            indirect_value = indirect[relation_id]

            activation = max(
                direct_value,
                indirect_value,
            )

            state.activation = activation

            if activation > 0.0:

                state.last_activation_time = current_time

                reinforcement = self._specs[
                    relation_id
                ].reinforcement

                state.availability += (
                    reinforcement
                    * activation
                    * (1.0 - state.availability)
                )

                state.availability = min(
                    1.0,
                    max(0.0, state.availability),
                )

            state.state = self._classify(
                activation,
                state.availability,
            )

            elapsed = self._elapsed_since_activation(
                state,
                current_time,
            )

            # La disponibilité de la cible est déjà intégrée
            # dans indirect_value.
            # Aucune seconde multiplication n'est appliquée.
            reactivation_score = indirect_value

            snapshots.append(
                RelationSnapshot(
                    relation_id=relation_id,
                    activation=activation,
                    availability=state.availability,
                    elapsed_since_activation=elapsed,
                    reactivation_score=reactivation_score,
                    state=state.state,
                )
            )

        activated = tuple(
            item.relation_id
            for item in snapshots
            if item.state == "active"
        )

        latent = tuple(
            item.relation_id
            for item in snapshots
            if item.state == "latent"
        )

        unavailable = tuple(
            item.relation_id
            for item in snapshots
            if item.state == "unavailable"
        )

        record = TemporalRecord(
            time=current_time,
            occurrence_id=occurrence_id,
            direct_relation_ids=tuple(
                relation_id
                for relation_id, value in direct.items()
                if value > 0.0
            ),
            snapshots=tuple(snapshots),
            activated_relation_ids=activated,
            latent_relation_ids=latent,
            unavailable_relation_ids=unavailable,
        )

        self._records.append(record)
        self._current_time = current_time

        return record

    # --------------------------------------------------------
    # 3.9 Accès aux états
    # --------------------------------------------------------

    def get_state(
        self,
        relation_id: str,
    ) -> RelationState:

        if relation_id not in self._states:
            raise KeyError(
                f"Relation inconnue : {relation_id}"
            )

        state = self._states[relation_id]

        return RelationState(
            relation_id=state.relation_id,
            availability=state.availability,
            activation=state.activation,
            last_activation_time=state.last_activation_time,
            last_update_time=state.last_update_time,
            state=state.state,
        )

    @property
    def records(self) -> tuple[TemporalRecord, ...]:
        return tuple(self._records)

    @property
    def relation_ids(self) -> tuple[str, ...]:
        return tuple(self._specs)

    @property
    def association_count(self) -> int:
        return len(self._associations)

    # --------------------------------------------------------
    # 3.10 Audit
    # --------------------------------------------------------

    def audit(self) -> TemporalAudit:

        initial = (
            self._initial_time
            if self._initial_time is not None
            else 0.0
        )

        final = (
            self._current_time
            if self._current_time is not None
            else initial
        )

        return TemporalAudit(
            records=tuple(self._records),
            relation_count=len(self._specs),
            association_count=self.association_count,
            initial_time=initial,
            final_time=final,
        )


# ============================================================
# 4. MESURES TEMPORELLES
# ============================================================

def availability_after_inactivity(
    initial_availability: float,
    elapsed_time: float,
    half_life: float,
) -> float:

    initial = _unit_interval(
        initial_availability,
        "initial_availability",
    )

    elapsed = _finite(
        elapsed_time,
        "elapsed_time",
    )

    if elapsed < 0.0:
        raise ValueError(
            "elapsed_time doit être positif ou nul."
        )

    half = _positive(
        half_life,
        "half_life",
    )

    return initial * math.exp(
        -math.log(2.0)
        * elapsed
        / half
    )


def temporal_availability_ratio(
    availability: float,
    activation: float,
) -> float | None:

    available = _unit_interval(
        availability,
        "availability",
    )

    active = _unit_interval(
        activation,
        "activation",
    )

    if available == 0.0:
        return None

    return active / available


# ============================================================
# 5. SCÉNARIO SYNTHÉTIQUE
# ============================================================

def build_demo_bridge() -> TemporalRelationalBridge:

    bridge = TemporalRelationalBridge(
        activation_threshold=0.10,
        availability_floor=1e-6,
    )

    bridge.add_relation(
        "souvenir_musical",
        half_life=100.0,
        initial_availability=0.90,
        reinforcement=0.30,
    )

    bridge.add_relation(
        "melodie",
        half_life=120.0,
        initial_availability=0.80,
        reinforcement=0.25,
    )

    bridge.add_relation(
        "contexte_autobiographique",
        half_life=200.0,
        initial_availability=0.70,
        reinforcement=0.20,
    )

    bridge.add_relation(
        "occurrence_presente",
        half_life=10.0,
        initial_availability=0.50,
        reinforcement=0.20,
    )

    bridge.add_association(
        "souvenir_musical",
        "melodie",
        0.90,
    )

    bridge.add_association(
        "melodie",
        "contexte_autobiographique",
        0.65,
    )

    bridge.add_association(
        "contexte_autobiographique",
        "occurrence_presente",
        0.40,
    )

    return bridge


def run_demo() -> TemporalAudit:

    bridge = build_demo_bridge()

    bridge.advance(
        0.0,
        "premiere_ecoute",
        {
            "souvenir_musical": 1.0,
        },
    )

    bridge.advance(
        50.0,
        "periode_inactive",
        {},
    )

    bridge.advance(
        100.0,
        "retour_de_la_melodie",
        {
            "souvenir_musical": 0.0,
            "melodie": 1.0,
        },
    )

    bridge.advance(
        101.0,
        "association_contextuelle",
        {
            "melodie": 1.0,
        },
    )

    return bridge.audit()


# ============================================================
# 6. RAPPORT
# ============================================================

def print_report(audit: TemporalAudit) -> None:

    print("=" * 78)
    print("BIOFIELD MODEL — TEMPORAL RELATIONAL BRIDGE")
    print("=" * 78)

    print(f"Relations : {audit.relation_count}")
    print(
        f"Associations orientées : "
        f"{audit.association_count}"
    )
    print(f"Occurrences : {len(audit.records)}")

    print(
        f"Intervalle temporel : "
        f"{audit.initial_time:.4f} → "
        f"{audit.final_time:.4f}"
    )

    for record in audit.records:

        print()
        print(
            f"OCCURRENCE : {record.occurrence_id} "
            f"(t={record.time:.4f})"
        )

        print(
            f"Entrées directes : "
            f"{', '.join(record.direct_relation_ids) or 'aucune'}"
        )

        print(
            f"Actives : "
            f"{', '.join(record.activated_relation_ids) or 'aucune'}"
        )

        print(
            f"Latentes : "
            f"{', '.join(record.latent_relation_ids) or 'aucune'}"
        )

        print(
            f"Indisponibles : "
            f"{', '.join(record.unavailable_relation_ids) or 'aucune'}"
        )

        print(
            f"{'Relation':<30} "
            f"{'Activation':>12} "
            f"{'Disponibilité':>15} "
            f"{'Inactivité':>14} "
            f"{'État':>14}"
        )

        for snapshot in record.snapshots:

            elapsed = (
                f"{snapshot.elapsed_since_activation:.3f}"
                if snapshot.elapsed_since_activation is not None
                else "jamais"
            )

            print(
                f"{snapshot.relation_id:<30} "
                f"{snapshot.activation:>12.6f} "
                f"{snapshot.availability:>15.6f} "
                f"{elapsed:>14} "
                f"{snapshot.state:>14}"
            )

    print()
    print("LIMITES")
    print("- Les demi-vies sont paramétriques.")
    print("- Les associations sont définies explicitement.")
    print("- L'activation indirecte est limitée à un voisinage.")
    print("- Aucun volume physique n'est calculé.")
    print("- Aucune mesure cérébrale n'est inférée.")
    print(
        "- La disponibilité n'est pas une preuve "
        "de conservation mnésique."
    )

    print("\nAudit terminé.")


# ============================================================
# 7. TESTS UNITAIRES
# ============================================================

class TestTemporalAvailability(unittest.TestCase):

    def test_half_life_reduces_availability_by_half(self):

        result = availability_after_inactivity(
            1.0,
            10.0,
            10.0,
        )

        self.assertAlmostEqual(result, 0.5)

    def test_zero_elapsed_preserves_availability(self):

        result = availability_after_inactivity(
            0.75,
            0.0,
            10.0,
        )

        self.assertAlmostEqual(result, 0.75)

    def test_availability_is_bounded(self):

        result = availability_after_inactivity(
            0.8,
            1000.0,
            10.0,
        )

        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_reject_negative_elapsed_time(self):

        with self.assertRaises(ValueError):
            availability_after_inactivity(
                0.8,
                -1.0,
                10.0,
            )

    def test_reject_zero_half_life(self):

        with self.assertRaises(ValueError):
            availability_after_inactivity(
                0.8,
                10.0,
                0.0,
            )

    def test_activation_availability_ratio(self):

        result = temporal_availability_ratio(
            0.8,
            0.4,
        )

        self.assertAlmostEqual(result, 0.5)

    def test_zero_availability_ratio_is_undefined(self):

        self.assertIsNone(
            temporal_availability_ratio(
                0.0,
                0.0,
            )
        )


class TestRelationRegistration(unittest.TestCase):

    def test_add_relation(self):

        bridge = TemporalRelationalBridge()

        bridge.add_relation(
            "A",
            10.0,
            0.8,
        )

        state = bridge.get_state("A")

        self.assertAlmostEqual(
            state.availability,
            0.8,
        )

        self.assertEqual(state.activation, 0.0)
        self.assertEqual(state.state, "latent")
        self.assertIsNone(state.last_update_time)

    def test_reject_duplicate_relation(self):

        bridge = TemporalRelationalBridge()

        bridge.add_relation("A", 10.0)

        with self.assertRaises(ValueError):
            bridge.add_relation("A", 10.0)

    def test_reject_invalid_half_life(self):

        bridge = TemporalRelationalBridge()

        with self.assertRaises(ValueError):
            bridge.add_relation("A", 0.0)

    def test_reject_invalid_initial_availability(self):

        bridge = TemporalRelationalBridge()

        with self.assertRaises(ValueError):
            bridge.add_relation(
                "A",
                10.0,
                1.5,
            )


class TestAssociations(unittest.TestCase):

    def setUp(self):

        self.bridge = TemporalRelationalBridge()

        self.bridge.add_relation(
            "A",
            100.0,
            1.0,
        )

        self.bridge.add_relation(
            "B",
            100.0,
            1.0,
        )

        self.bridge.add_relation(
            "C",
            100.0,
            1.0,
        )

    def test_bidirectional_association(self):

        self.bridge.add_association(
            "A",
            "B",
            0.8,
        )

        self.assertEqual(
            self.bridge.association_count,
            2,
        )

    def test_unidirectional_association(self):

        self.bridge.add_association(
            "A",
            "B",
            0.8,
            bidirectional=False,
        )

        self.assertEqual(
            self.bridge.association_count,
            1,
        )

    def test_association_reactivates_latent_relation(self):

        self.bridge.add_association(
            "A",
            "B",
            0.8,
        )

        record = self.bridge.advance(
            0.0,
            "activation_A",
            {"A": 1.0},
        )

        snapshots = {
            item.relation_id: item
            for item in record.snapshots
        }

        self.assertAlmostEqual(
            snapshots["B"].activation,
            0.8,
        )

        self.assertEqual(
            snapshots["B"].state,
            "active",
        )

        self.assertAlmostEqual(
            snapshots["B"].reactivation_score,
            0.8,
        )

    def test_association_score_uses_target_availability_once(self):

        self.bridge.add_relation(
            "D",
            100.0,
            initial_availability=0.5,
        )

        self.bridge.add_association(
            "A",
            "D",
            0.8,
            bidirectional=False,
        )

        record = self.bridge.advance(
            0.0,
            "activation_A",
            {"A": 1.0},
        )

        snapshots = {
            item.relation_id: item
            for item in record.snapshots
        }

        # 1.0 * 0.8 * 0.5 = 0.4
        self.assertAlmostEqual(
            snapshots["D"].reactivation_score,
            0.4,
        )

        self.assertAlmostEqual(
            snapshots["D"].activation,
            0.4,
        )

    def test_association_requires_known_relations(self):

        with self.assertRaises(KeyError):
            self.bridge.add_association(
                "A",
                "UNKNOWN",
                0.5,
            )

    def test_self_association_is_rejected(self):

        with self.assertRaises(ValueError):
            self.bridge.add_association(
                "A",
                "A",
                0.5,
            )

    def test_association_weight_is_bounded(self):

        with self.assertRaises(ValueError):
            self.bridge.add_association(
                "A",
                "B",
                1.5,
            )


class TestTemporalDynamics(unittest.TestCase):

    def setUp(self):

        self.bridge = TemporalRelationalBridge()

        self.bridge.add_relation(
            "souvenir",
            half_life=100.0,
            initial_availability=1.0,
            reinforcement=0.25,
        )

    def test_direct_activation(self):

        record = self.bridge.advance(
            0.0,
            "event_1",
            {"souvenir": 1.0},
        )

        state = self.bridge.get_state("souvenir")

        self.assertEqual(state.activation, 1.0)
        self.assertEqual(state.state, "active")

        self.assertIn(
            "souvenir",
            record.activated_relation_ids,
        )

    def test_activation_is_not_persistent_by_default(self):

        self.bridge.advance(
            0.0,
            "event_1",
            {"souvenir": 1.0},
        )

        record = self.bridge.advance(
            1.0,
            "event_2",
            {},
        )

        state = self.bridge.get_state("souvenir")

        self.assertEqual(state.activation, 0.0)
        self.assertEqual(state.state, "latent")

        self.assertGreater(
            state.availability,
            0.0,
        )

        self.assertIn(
            "souvenir",
            record.latent_relation_ids,
        )

    def test_availability_decays_during_inactivity(self):

        self.bridge.advance(
            0.0,
            "activation",
            {"souvenir": 1.0},
        )

        before = self.bridge.get_state(
            "souvenir"
        ).availability

        self.bridge.advance(
            100.0,
            "inactivity",
            {},
        )

        after = self.bridge.get_state(
            "souvenir"
        ).availability

        self.assertLess(after, before)

    def test_reactivation_updates_last_activation_time(self):

        self.bridge.advance(
            0.0,
            "first",
            {"souvenir": 1.0},
        )

        self.bridge.advance(
            20.0,
            "inactive",
            {},
        )

        self.bridge.advance(
            50.0,
            "return",
            {"souvenir": 0.8},
        )

        state = self.bridge.get_state("souvenir")

        self.assertEqual(
            state.last_activation_time,
            50.0,
        )

    def test_reactivation_reinforces_availability(self):

        self.bridge.advance(
            0.0,
            "first",
            {"souvenir": 1.0},
        )

        self.bridge.advance(
            20.0,
            "inactive",
            {},
        )

        before = self.bridge.get_state(
            "souvenir"
        ).availability

        self.bridge.advance(
            21.0,
            "return",
            {"souvenir": 1.0},
        )

        after = self.bridge.get_state(
            "souvenir"
        ).availability

        self.assertGreater(after, before)

    def test_time_cannot_move_backwards(self):

        self.bridge.advance(
            10.0,
            "first",
            {},
        )

        with self.assertRaises(ValueError):
            self.bridge.advance(
                9.0,
                "second",
                {},
            )

    def test_unknown_direct_relation_is_rejected(self):

        with self.assertRaises(KeyError):
            self.bridge.advance(
                0.0,
                "unknown",
                {"missing": 1.0},
            )

    def test_direct_activation_must_be_bounded(self):

        with self.assertRaises(ValueError):
            self.bridge.advance(
                0.0,
                "invalid",
                {"souvenir": 1.5},
            )

    def test_empty_occurrence_id_is_rejected(self):

        with self.assertRaises(ValueError):
            self.bridge.advance(
                0.0,
                " ",
                {},
            )

    # --------------------------------------------------------
    # Tests des corrections
    # --------------------------------------------------------

    def test_zero_threshold_does_not_activate_zero_activation(self):

        bridge = TemporalRelationalBridge(
            activation_threshold=0.0,
        )

        bridge.add_relation(
            "A",
            half_life=10.0,
            initial_availability=1.0,
        )

        record = bridge.advance(
            0.0,
            "zero_activation",
            {},
        )

        state = bridge.get_state("A")

        self.assertEqual(
            state.activation,
            0.0,
        )

        self.assertEqual(
            state.state,
            "latent",
        )

        self.assertNotIn(
            "A",
            record.activated_relation_ids,
        )

    def test_first_occurrence_accepts_negative_time(self):

        bridge = TemporalRelationalBridge()

        bridge.add_relation(
            "A",
            half_life=10.0,
            initial_availability=0.8,
        )

        record = bridge.advance(
            -10.0,
            "first_negative_occurrence",
            {"A": 1.0},
        )

        self.assertEqual(
            record.time,
            -10.0,
        )

        self.assertEqual(
            bridge.audit().initial_time,
            -10.0,
        )

        state = bridge.get_state("A")

        self.assertEqual(
            state.last_update_time,
            -10.0,
        )

    def test_time_cannot_move_backwards_after_negative_start(self):

        bridge = TemporalRelationalBridge()

        bridge.add_relation(
            "A",
            half_life=10.0,
        )

        bridge.advance(
            -20.0,
            "first",
            {},
        )

        bridge.advance(
            -10.0,
            "second",
            {},
        )

        with self.assertRaises(ValueError):
            bridge.advance(
                -15.0,
                "backwards",
                {},
            )

    def test_negative_time_preserves_half_life_dynamics(self):

        bridge = TemporalRelationalBridge()

        bridge.add_relation(
            "A",
            half_life=10.0,
            initial_availability=1.0,
            reinforcement=0.0,
        )

        bridge.advance(
            -20.0,
            "first",
            {},
        )

        bridge.advance(
            -10.0,
            "second",
            {},
        )

        state = bridge.get_state("A")

        self.assertAlmostEqual(
            state.availability,
            0.5,
        )


class TestMemoryEventAdapter(unittest.TestCase):

    def test_register_memory_event(self):

        class FakeMemoryEvent:

            event_id = "M01"
            appearance_probability = 0.75
            buried = True

            trajectory = (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
            )

            origin = (0.0, 0.0, 0.0)
            endpoint = (1.0, 0.0, 0.0)

        bridge = TemporalRelationalBridge()

        bridge.register_memory_event(
            FakeMemoryEvent(),
            half_life=100.0,
        )

        state = bridge.get_state("M01")

        self.assertAlmostEqual(
            state.availability,
            0.75,
        )

        self.assertEqual(state.activation, 0.0)
        self.assertEqual(state.state, "latent")

    def test_register_memory_event_rejects_invalid_object(self):

        bridge = TemporalRelationalBridge()

        with self.assertRaises(TypeError):
            bridge.register_memory_event(object())


class TestAudit(unittest.TestCase):

    def test_audit_counts_relations_and_occurrences(self):

        bridge = TemporalRelationalBridge()

        bridge.add_relation("A", 10.0)
        bridge.add_relation("B", 20.0)

        bridge.add_association(
            "A",
            "B",
            0.5,
        )

        bridge.advance(
            0.0,
            "first",
            {"A": 1.0},
        )

        bridge.advance(
            1.0,
            "second",
            {},
        )

        audit = bridge.audit()

        self.assertEqual(
            audit.relation_count,
            2,
        )

        self.assertEqual(
            audit.association_count,
            2,
        )

        self.assertEqual(
            len(audit.records),
            2,
        )

    def test_demo_runs(self):

        audit = run_demo()

        self.assertEqual(
            audit.relation_count,
            4,
        )

        self.assertEqual(
            len(audit.records),
            4,
        )

    def test_demo_has_temporal_history(self):

        audit = run_demo()

        self.assertLess(
            audit.initial_time,
            audit.final_time,
        )


# ============================================================
# 8. EXÉCUTION
# ============================================================

if __name__ == "__main__":

    audit = run_demo()

    print_report(audit)

    print("\nTESTS UNITAIRES")

    unittest.main(
        argv=["biofield_temporal_relational_bridge"],
        exit=False,
    )
