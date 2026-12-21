
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BIOFIELD MODEL — V2.1 Publication Figure Generator
Author: Xioranne Lessard
Laboratory: Axiomes Base Labs

Generates a scientific PNG directly from the validated v2.1 engine.

- Does not modify the original engine.
- Executes the complete 28-test verification suite.
- Recomputes the actual contraction and energy profiles.
- Recomputes associative activation at t=0 and t=1.
- Exports one high-resolution PNG.
- No CSV files.

Dependencies:
    matplotlib

Usage:
    python biofield_v21_publication_figure.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import math
import unittest

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


ENGINE_NAME = "biofield_holonymic_contraction_audit.py"

EXPECTED_SHA256 = (
    "e7dc9058f7ebd36138ba9b2b966ae30fbca16355d92162f054cb6d03cc25e302"
)

OUTPUT_NAME = "BIOFIELD_v2.1_publication_figure.png"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_engine(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Validated engine not found: {path}"
        )

    actual_hash = sha256_file(path)

    if actual_hash != EXPECTED_SHA256:
        raise RuntimeError(
            "Engine SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_SHA256}\n"
            f"Actual:   {actual_hash}\n"
            "Publication generation stopped."
        )

    spec = importlib.util.spec_from_file_location(
        "biofield_v21_engine",
        path,
    )

    if spec is None or spec.loader is None:
        raise ImportError("Unable to load BIOFIELD engine.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def run_validation(engine):

    suite = unittest.TestSuite()

    suite.addTests(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            engine.TestHolonymicContractionAudit
        )
    )

    suite.addTests(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            engine.TestHolonymicAssociativeReactivation
        )
    )

    stream = io.StringIO()

    runner = unittest.TextTestRunner(
        stream=stream,
        verbosity=2,
    )

    result = runner.run(suite)

    print(stream.getvalue())

    if not result.wasSuccessful():
        raise RuntimeError(
            "Validation failed. No publication figure generated."
        )

    if result.testsRun != 28:
        raise RuntimeError(
            f"Expected 28 tests, received {result.testsRun}."
        )

    print(f"VALIDATION: {result.testsRun}/28 OK")

    return result


def extract_data(engine):

    results = engine.execute_full_biofield_audit()

    if not results["graph_signature_preserved"]:
        raise RuntimeError("Holonymic signature was not preserved.")

    # Structural contraction
    contraction = results["contraction_factor"]

    # Exact energy profile from the original demonstration
    granularity = engine.PiecewiseLogGradient(
        segments=((0.0, 0.35), (0.5, 0.15))
    )

    distances = tuple(i / 100.0 for i in range(101))

    energy_config = engine.EnergyProfile(
        initial_energy=20.0,
        baseline_loss_per_m=0.15,
        kappa0=0.08,
        initial_cell_volume=1.0,
        beta=0.5,
    )

    energy_rows = engine.compute_energy_profile(
        distances,
        energy_config,
        h0_m=1.0,
        granularity=granularity,
        dimensions=3,
        exact_analytical=True,
    )

    energy_final = energy_rows[-1][2]

    # Formation and repeated reactivation
    repetitions = list(range(21))

    reactivation_costs = [
        engine.reactivation_energy(
            depth=0.7,
            minimum_energy=0.2,
            reconstruction_energy=1.4,
            repetition_count=n,
            learning_rate=0.3,
        )
        for n in repetitions
    ]

    formation = engine.formation_energy(
        depth=0.7,
        base_energy=1.0,
        formation_cost_per_depth=0.4,
    )

    # Associative network
    cue = engine.TraceNode(
        label="sensory_cue",
        depth=0.1,
        depth_scale=2.0,
    )

    hidden = engine.TraceNode(
        label="associated_memory",
        depth=0.4,
        depth_scale=1.5,
    )

    network = engine.AssociativeNetwork(
        traces=(cue, hidden),
        weights=(
            ("sensory_cue", "associated_memory", 0.85),
        ),
        manifestation_threshold=0.45,
        coupling_factor=1.0,
    )

    state_t0 = network.evaluate_reactivation(
        cues={"sensory_cue": 0.9},
        propagation_steps=0,
    )

    state_t1 = network.evaluate_reactivation(
        cues={"sensory_cue": 0.9},
        propagation_steps=1,
    )

    return {
        "audit": results,
        "contraction": contraction,
        "energy_final": energy_final,
        "energy_rows": energy_rows,
        "repetitions": repetitions,
        "reactivation_costs": reactivation_costs,
        "formation": formation,
        "state_t0": state_t0,
        "state_t1": state_t1,
        "network": network,
    }


def create_figure(data, output_path: Path):

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 10,
    })

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 8),
    )

    fig.subplots_adjust(
        left=0.055,
        right=0.975,
        top=0.77,
        bottom=0.20,
        wspace=0.30,
    )

    fig.suptitle(
        "BIOFIELD MODEL — V2.1",
        fontsize=23,
        fontweight="bold",
        y=0.96,
    )

    fig.text(
        0.5,
        0.885,
        "HOLONYMIC CONTRACTION  |  ENERGY AUDIT  |  "
        "ASSOCIATIVE REACTIVATION",
        ha="center",
        fontsize=11,
    )

    # -------------------------------------------------
    # PANEL 1 — Holonymic contraction
    # -------------------------------------------------

    ax = axes[0]

    factor = data["contraction"]

    ax.bar(
        ["Initial scale", "Contracted scale"],
        [1.0, factor],
    )

    ax.set_ylim(0, 1.15)

    ax.set_ylabel("Normalized structural scale")

    ax.set_title(
        "01 — HOLONYMIC CONTRACTION",
        fontweight="bold",
    )

    ax.text(
        0.5,
        0.94,
        f"Contraction factor: {factor:.6f}",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
    )

    ax.text(
        0.5,
        0.84,
        "Graph signature preserved: TRUE",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        fontweight="bold",
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    # -------------------------------------------------
    # PANEL 2 — Reactivation energy
    # -------------------------------------------------

    ax = axes[1]

    repetitions = data["repetitions"]
    costs = data["reactivation_costs"]
    formation = data["formation"]

    ax.plot(
        repetitions,
        costs,
        marker="o",
        markersize=3,
        linewidth=2,
        label="Reactivation cost",
    )

    ax.axhline(
        formation,
        linestyle="--",
        linewidth=1.5,
        label=f"Formation energy = {formation:.2f}",
    )

    ax.scatter(
        [0, 20],
        [costs[0], costs[-1]],
        s=65,
        zorder=5,
    )

    ax.annotate(
        f"{costs[0]:.2f}",
        (0, costs[0]),
        xytext=(7, 8),
        textcoords="offset points",
    )

    ax.annotate(
        f"{costs[-1]:.2f}",
        (20, costs[-1]),
        xytext=(-25, 10),
        textcoords="offset points",
    )

    ax.set_title(
        "02 — REACTIVATION COST",
        fontweight="bold",
    )

    ax.set_xlabel("Number of repetitions")
    ax.set_ylabel("Internal model energy units")

    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # -------------------------------------------------
    # PANEL 3 — Associative propagation
    # -------------------------------------------------

    ax = axes[2]

    state0 = data["state_t0"]
    state1 = data["state_t1"]

    labels = [
        "Sensory cue",
        "Associated trace",
    ]

    values_t0 = [
        state0.activation_of("sensory_cue"),
        state0.activation_of("associated_memory"),
    ]

    values_t1 = [
        state1.activation_of("sensory_cue"),
        state1.activation_of("associated_memory"),
    ]

    positions = [0, 1]
    width = 0.34

    ax.bar(
        [p - width / 2 for p in positions],
        values_t0,
        width,
        label="t = 0",
    )

    ax.bar(
        [p + width / 2 for p in positions],
        values_t1,
        width,
        label="t = 1",
    )

    threshold = data["network"].manifestation_threshold

    ax.axhline(
        threshold,
        linestyle="--",
        linewidth=1.5,
        label=f"Manifestation threshold = {threshold:.2f}",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)

    ax.set_ylim(0, 1.12)

    ax.set_ylabel("Activation level")

    ax.set_title(
        "03 — ASSOCIATIVE PROPAGATION",
        fontweight="bold",
    )

    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # -------------------------------------------------
    # Footer — Audit metadata
    # -------------------------------------------------

    reduction = (
        1.0 - costs[-1] / costs[0]
    ) * 100.0

    fig.text(
        0.5,
        0.115,
        (
            f"HCT: 18/18     |     HAR: 10/10     |     "
            f"TOTAL: 28/28 TESTS PASSED"
        ),
        ha="center",
        fontsize=12,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.075,
        (
            f"Reactivation cost reduction: {reduction:.1f}%"
            f"     |     Final available energy: "
            f"{data['energy_final']:.6f}"
        ),
        ha="center",
        fontsize=10,
    )

    fig.text(
        0.5,
        0.035,
        (
            "Synthetic computational model — "
            "Internal mathematical consistency does not establish "
            "biological validation."
        ),
        ha="center",
        fontsize=8,
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    if not output_path.is_file():
        raise RuntimeError("PNG generation failed.")

    if output_path.stat().st_size == 0:
        raise RuntimeError("Generated PNG is empty.")

    print("\nPUBLICATION FIGURE")
    print(f"File: {output_path}")
    print(f"Size: {output_path.stat().st_size:,} bytes")
    print(f"SHA-256: {sha256_file(output_path)}")


def main():

    parser = argparse.ArgumentParser(
        description="BIOFIELD V2.1 scientific figure generator"
    )

    parser.add_argument(
        "--engine",
        type=Path,
        default=Path(__file__).resolve().parent / ENGINE_NAME,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / OUTPUT_NAME,
    )

    args = parser.parse_args()

    print("=" * 65)
    print("BIOFIELD MODEL — V2.1 PUBLICATION GENERATOR")
    print("=" * 65)

    engine = load_engine(args.engine)

    print("\nEngine integrity verified.")
    print(f"SHA-256: {EXPECTED_SHA256}")

    run_validation(engine)

    data = extract_data(engine)

    create_figure(
        data,
        args.output,
    )

    print("\nPUBLICATION GENERATION COMPLETE.")


if __name__ == "__main__":
    main()
