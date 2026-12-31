"""
BIOFIELD MODEL
TEMPORAL REACTIVATION TRAJECTORY AUDIT

Comparaison de trois calendriers contrôlés :
- régulier
- concentré au début
- irrégulier

Mesures :
- états finaux
- aire sous la courbe (intégration trapézoïdale)
- moyenne temporelle
- minimum et maximum
- changement net
- variation totale
- plus grande variation entre observations successives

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

        assert len(times) == 6
        assert times[0] == 0
        assert times[-1] == 100

        assert all(
            times[i] < times[i + 1]
            for i in range(len(times) - 1)
        )

        assert times[-1] - times[-2] == 20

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
        snapshot.relation_id: snapshot
        for snapshot in record.snapshots
    }


# ============================================================
# 5. EXECUTION D'UN SCENARIO
# ============================================================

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
                f"activation={snapshot.activation:.6f} "
                f"availability={snapshot.availability:.6f} "
                f"state={snapshot.state}"
            )

    return records


# ============================================================
# 6. CONSTRUCTION DES TRAJECTOIRES
# ============================================================

def extract_trajectories(results):

    trajectories = {}

    for scenario_name, records in results.items():

        trajectories[scenario_name] = {}

        for relation_id, _ in RELATIONS:

            times = []
            activations = []
            availabilities = []
            states = []

            for record in records:

                snapshots = snapshot_index(record)
                snapshot = snapshots[relation_id]

                times.append(float(record.time))
                activations.append(float(snapshot.activation))
                availabilities.append(float(snapshot.availability))
                states.append(snapshot.state)

            trajectories[scenario_name][relation_id] = {
                "times": times,
                "activation": activations,
                "availability": availabilities,
                "states": states,
            }

    return trajectories


# ============================================================
# 7. CALCUL DES METRIQUES TEMPORELLES
# ============================================================

def calculate_metrics(times, values):

    if len(times) != len(values):
        raise ValueError("Les temps et valeurs doivent avoir la même longueur.")

    if len(times) < 2:
        raise ValueError("Au moins deux observations sont nécessaires.")

    duration = times[-1] - times[0]

    if duration <= 0:
        raise ValueError("La durée totale doit être positive.")

    # Intégration trapézoïdale
    area = 0.0

    variations = []

    for i in range(len(times) - 1):

        dt = times[i + 1] - times[i]

        if dt <= 0:
            raise ValueError("Les temps doivent être strictement croissants.")

        segment_area = (
            (values[i] + values[i + 1]) / 2.0
        ) * dt

        area += segment_area

        variations.append(
            values[i + 1] - values[i]
        )

    absolute_variations = [
        abs(value)
        for value in variations
    ]

    return {
        "area": area,
        "temporal_mean": area / duration,
        "minimum": min(values),
        "maximum": max(values),
        "net_change": values[-1] - values[0],
        "total_variation": sum(absolute_variations),
        "mean_absolute_variation": (
            sum(absolute_variations) / len(absolute_variations)
        ),
        "maximum_absolute_step": max(absolute_variations),
        "duration": duration,
    }


# ============================================================
# 8. RAPPORT DES TRAJECTOIRES
# ============================================================

def print_trajectory_report(trajectories):

    print("\n")
    print("=" * 100)
    print("AUDIT DES TRAJECTOIRES TEMPORELLES")
    print("=" * 100)

    for scenario_name, scenario_data in trajectories.items():

        print("\nSCENARIO :", scenario_name.upper())

        for relation_id, trajectory in scenario_data.items():

            times = trajectory["times"]

            availability = calculate_metrics(
                times,
                trajectory["availability"],
            )

            activation = calculate_metrics(
                times,
                trajectory["activation"],
            )

            print("\nRELATION :", relation_id)

            print("  DISPONIBILITE")
            print(
                f"    Aire sous la courbe       : "
                f"{availability['area']:.6f}"
            )
            print(
                f"    Moyenne temporelle       : "
                f"{availability['temporal_mean']:.6f}"
            )
            print(
                f"    Minimum                  : "
                f"{availability['minimum']:.6f}"
            )
            print(
                f"    Maximum                  : "
                f"{availability['maximum']:.6f}"
            )
            print(
                f"    Changement net           : "
                f"{availability['net_change']:.6f}"
            )
            print(
                f"    Variation totale         : "
                f"{availability['total_variation']:.6f}"
            )
            print(
                f"    Variation absolue moyenne: "
                f"{availability['mean_absolute_variation']:.6f}"
            )
            print(
                f"    Plus grande variation    : "
                f"{availability['maximum_absolute_step']:.6f}"
            )

            print("  ACTIVATION")
            print(
                f"    Aire sous la courbe       : "
                f"{activation['area']:.6f}"
            )
            print(
                f"    Moyenne temporelle       : "
                f"{activation['temporal_mean']:.6f}"
            )
            print(
                f"    Minimum                  : "
                f"{activation['minimum']:.6f}"
            )
            print(
                f"    Maximum                  : "
                f"{activation['maximum']:.6f}"
            )
            print(
                f"    Changement net           : "
                f"{activation['net_change']:.6f}"
            )
            print(
                f"    Variation totale         : "
                f"{activation['total_variation']:.6f}"
            )
            print(
                f"    Variation absolue moyenne: "
                f"{activation['mean_absolute_variation']:.6f}"
            )
            print(
                f"    Plus grande variation    : "
                f"{activation['maximum_absolute_step']:.6f}"
            )


# ============================================================
# 9. COMPARAISON GLOBALE DES TRAJECTOIRES
# ============================================================

def print_global_comparison(trajectories):

    print("\n")
    print("=" * 108)
    print("COMPARAISON GLOBALE DES TRAJECTOIRES")
    print("=" * 108)

    for relation_id, _ in RELATIONS:

        print("\nRELATION :", relation_id)

        for scenario_name, scenario_data in trajectories.items():

            trajectory = scenario_data[relation_id]

            availability = calculate_metrics(
                trajectory["times"],
                trajectory["availability"],
            )

            activation = calculate_metrics(
                trajectory["times"],
                trajectory["activation"],
            )

            print(f"\n  SCENARIO : {scenario_name}")

            print(
                f"    Disponibilite moyenne : "
                f"{availability['temporal_mean']:.6f}"
            )

            print(
                f"    Aire disponibilite    : "
                f"{availability['area']:.6f}"
            )

            print(
                f"    Variation disponibilite : "
                f"{availability['total_variation']:.6f}"
            )

            print(
                f"    Activation moyenne    : "
                f"{activation['temporal_mean']:.6f}"
            )

            print(
                f"    Aire activation       : "
                f"{activation['area']:.6f}"
            )

            print(
                f"    Variation activation  : "
                f"{activation['total_variation']:.6f}"
            )


# ============================================================
# 10. COMPARAISON DES ETATS FINAUX
# ============================================================

def print_final_comparison(results):

    print("\n")
    print("=" * 100)
    print("COMPARAISON DES ETATS FINAUX — t = 100")
    print("=" * 100)

    for relation_id, _ in RELATIONS:

        print("\nRELATION :", relation_id)

        for scenario_name, records in results.items():

            final_record = records[-1]
            snapshot = snapshot_index(final_record)[relation_id]

            print(
                f"  {scenario_name:20s} "
                f"activation={snapshot.activation:.6f} "
                f"availability={snapshot.availability:.6f} "
                f"state={snapshot.state}"
            )


# ============================================================
# 11. EXECUTION GENERALE
# ============================================================

def main():

    print("=" * 72)
    print("BIOFIELD MODEL")
    print("TEMPORAL REACTIVATION TRAJECTORY AUDIT")
    print("=" * 72)

    validate_scenarios()

    results = {}

    for name, times in SCENARIOS.items():

        results[name] = run_scenario(name, times)

    trajectories = extract_trajectories(results)

    print_final_comparison(results)

    print_trajectory_report(trajectories)

    print_global_comparison(trajectories)

    print("\n" + "=" * 72)
    print("AUDIT TERMINE")
    print("Le moteur relationnel original n'a pas été modifié.")
    print("=" * 72)


if __name__ == "__main__":
    main()
