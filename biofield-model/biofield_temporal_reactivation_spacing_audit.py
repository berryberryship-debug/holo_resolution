"""
BIOFIELD MODEL
TEMPORAL REACTIVATION SPACING AUDIT

Compare trois calendriers d'occurrences :
- rapproché
- espacé
- irrégulier

Le moteur biofield_temporal_relational_bridge.py
est importé, jamais modifié.

Audit synthétique : aucune interprétation biologique
ou mesure de conscience n'est revendiquée.
"""

from dataclasses import fields, is_dataclass
from enum import Enum
from collections.abc import Mapping
import json

from biofield_temporal_relational_bridge import (
    TemporalRelationalBridge,
)


# ============================================================
# 1. CONFIGURATION COMMUNE
# ============================================================

RELATIONS = (
    ("souvenir_musical", 100.0),
    ("melodie", 120.0),
    ("contexte_autobiographique", 200.0),
    ("occurrence_presente", 10.0),
)

ASSOCIATIONS = (
    ("souvenir_musical", "melodie", 0.90),
    ("melodie", "contexte_autobiographique", 0.65),
    ("contexte_autobiographique", "occurrence_presente", 0.40),
)

SCENARIOS = {
    "rapproche": (0, 1, 2, 3, 4, 100),
    "espace": (0, 20, 40, 60, 80, 100),
    "irregulier": (0, 2, 3, 40, 42, 100),
}

DIRECT_ACTIVATIONS = {
    "souvenir_musical": 1.0,
}


# ============================================================
# 2. CONVERSION DES OBJETS EN STRUCTURES AFFICHABLES
# ============================================================

def to_plain(value):
    """Convertit récursivement les objets en structures JSON."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, Mapping):
        return {
            str(key): to_plain(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [to_plain(item) for item in value]

    if is_dataclass(value):
        return {
            field.name: to_plain(getattr(value, field.name))
            for field in fields(value)
        }

    if hasattr(value, "__dict__"):
        return {
            str(key): to_plain(item)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }

    slots = getattr(type(value), "__slots__", ())
    if slots:
        return {
            str(name): to_plain(getattr(value, name))
            for name in slots
            if isinstance(name, str) and hasattr(value, name)
        }

    return repr(value)


# ============================================================
# 3. CONSTRUCTION D'UN MOTEUR IDENTIQUE PAR SCENARIO
# ============================================================

def build_engine():
    engine = TemporalRelationalBridge(
        activation_threshold=0.10,
        availability_floor=1e-6,
    )

    for relation_id, half_life in RELATIONS:
        engine.add_relation(
            relation_id=relation_id,
            half_life=half_life,
            initial_availability=1.0,
            reinforcement=0.25,
        )

    for source_id, target_id, weight in ASSOCIATIONS:
        engine.add_association(
            source_id=source_id,
            target_id=target_id,
            weight=weight,
            bidirectional=True,
        )

    return engine


# ============================================================
# 4. EXECUTION D'UN SCENARIO
# ============================================================

def run_scenario(name, occurrence_times):
    engine = build_engine()

    print("\n" + "=" * 76)
    print("SCENARIO :", name.upper())
    print("=" * 76)

    records = []

    for index, occurrence_time in enumerate(occurrence_times, start=1):
        record = engine.advance(
            time=float(occurrence_time),
            occurrence_id=f"{name}_{index}",
            direct_activations=DIRECT_ACTIVATIONS,
        )

        records.append(to_plain(record))

        print(
            f"\nOccurrence {index}/6 — "
            f"t = {occurrence_time}"
        )

        print(
            json.dumps(
                records[-1],
                ensure_ascii=False,
                indent=2,
            )
        )

    audit = engine.audit()
    audit_data = to_plain(audit)

    print("\n--- BILAN DU SCENARIO ---")
    print(
        json.dumps(
            audit_data,
            ensure_ascii=False,
            indent=2,
        )
    )

    return {
        "name": name,
        "times": list(occurrence_times),
        "records": records,
        "audit": audit_data,
    }


# ============================================================
# 5. COMPARAISON DES SCENARIOS
# ============================================================

def main():
    print("=" * 76)
    print("BIOFIELD MODEL — TEMPORAL REACTIVATION SPACING AUDIT")
    print("=" * 76)

    results = {}

    for name, times in SCENARIOS.items():
        if len(times) != 6:
            raise ValueError(
                f"{name}: le scénario doit contenir six occurrences."
            )

        if times[0] != 0 or times[-1] != 100:
            raise ValueError(
                f"{name}: début et fin doivent être 0 et 100."
            )

        if any(
            times[index] >= times[index + 1]
            for index in range(len(times) - 1)
        ):
            raise ValueError(
                f"{name}: les occurrences doivent être strictement croissantes."
            )

        results[name] = run_scenario(name, times)

    print("\n" + "=" * 76)
    print("COMPARAISON FINALE")
    print("=" * 76)

    for name, result in results.items():
        print(f"\n{name.upper()}")
        print("Occurrences :", len(result["times"]))
        print("Calendrier  :", result["times"])
        print("Début       :", result["times"][0])
        print("Fin         :", result["times"][-1])

        final_record = result["records"][-1]

        print("État final du moteur :")
        print(
            json.dumps(
                final_record,
                ensure_ascii=False,
                indent=2,
            )
        )

    print("\n" + "=" * 76)
    print("FIN DE L'AUDIT COMPARATIF")
    print("=" * 76)


if __name__ == "__main__":
    main()
