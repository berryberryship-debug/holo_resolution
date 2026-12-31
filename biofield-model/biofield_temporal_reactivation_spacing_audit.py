
"""
BIOFIELD MODEL
TEMPORAL REACTIVATION SPACING AUDIT — CONTROLLED FINAL GAP

Trois calendriers :
- régulier
- concentré au début
- irrégulier

Contrôles communs :
- 6 occurrences
- début t=0
- fin t=100
- dernier intervalle = 20

Le moteur relationnel original reste inchangé.
"""

from biofield_temporal_relational_bridge import (
    TemporalRelationalBridge,
)


# ============================================================
# 1. CONFIGURATION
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
    "regulier": (0, 20, 40, 60, 80, 100),
    "concentre_debut": (0, 5, 10, 40, 80, 100),
    "irregulier": (0, 5, 35, 60, 80, 100),
}

DIRECT_ACTIVATIONS = {
    "souvenir_musical": 1.0,
}


# ============================================================
# 2. VALIDATION DES CALENDRIERS
# ============================================================

def validate_scenarios():
    for name, times in SCENARIOS.items():

        assert len(times) == 6, (
            f"{name}: six occurrences exigées."
        )

        assert times[0] == 0
        assert times[-1] == 100

        assert all(
            times[i] < times[i + 1]
            for i in range(len(times) - 1)
        ), f"{name}: calendrier non strictement croissant."

        assert times[-1] - times[-2] == 20, (
            f"{name}: dernier intervalle différent de 20."
        )

    print("Contrôles des calendriers : OK")
    print("Nombre d'occurrences : 6 par scénario")
    print("Durée totale : 100")
    print("Dernier intervalle : 20")


# ============================================================
# 3. CONSTRUCTION DU MOTEUR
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
# 4. EXTRACTION DES MESURES
# ============================================================

def snapshot_index(record):

    return {
        snapshot["relation_id"]: snapshot
        for snapshot in record["snapshots"]
    }


def run_scenario(name, times):

    engine = build_engine()

    print("\n" + "=" * 72)
    print("SCENARIO :", name.upper())
    print("Calendrier :", list(times))
    print("=" * 72)

    records = []

    for index, time in enumerate(times, start=1):

        record = engine.advance(
            time=float(time),
            occurrence_id=f"{name}_{index}",
            direct_activations=DIRECT_ACTIVATIONS,
        )

        records.append(record)

        snapshots = snapshot_index(record)

        print(f"\nt = {time}")

        for relation_id, snapshot in snapshots.items():

            print(
                f"  {relation_id:28s} "
                f"activation={snapshot['activation']:.6f} "
                f"availability={snapshot['availability']:.6f} "
                f"state={snapshot['state']}"
            )

    return records


# ============================================================
# 5. COMPARAISON FINALE
# ============================================================

def print_comparison(results):

    relation_ids = [
        relation_id
        for relation_id, _ in RELATIONS
    ]

    print("\n")
    print("=" * 100)
    print("COMPARAISON DES ETATS FINAUX — t = 100")
    print("=" * 100)

    for relation_id in relation_ids:

        print("\nRELATION :", relation_id)

        for scenario_name, records in results.items():

            final_record = records[-1]
            snapshots = snapshot_index(final_record)
            snapshot = snapshots[relation_id]

            print(
                f"  {scenario_name:20s} "
                f"activation={snapshot['activation']:.6f} "
                f"availability={snapshot['availability']:.6f} "
                f"state={snapshot['state']}"
            )

    print("\n" + "=" * 100)
    print("FIN DE LA COMPARAISON")
    print("=" * 100)


# ============================================================
# 6. EXECUTION
# ============================================================

def main():

    print("=" * 72)
    print("BIOFIELD MODEL")
    print("CONTROLLED TEMPORAL REACTIVATION SPACING AUDIT")
    print("=" * 72)

    validate_scenarios()

    results = {}

    for name, times in SCENARIOS.items():
        results[name] = run_scenario(name, times)

    print_comparison(results)

    print("\nAudit terminé.")
    print("Le moteur relationnel original n'a pas été modifié.")


if __name__ == "__main__":
    main()
