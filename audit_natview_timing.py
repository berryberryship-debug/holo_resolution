
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NATVIEW — Audit temporel EEG / événements / Sync On

Ce programme :
- lit le fichier EEGLAB sans preload du signal complet ;
- lit le TSV des événements ;
- normalise les descriptions des marqueurs ;
- compare individuellement les événements TSV et les annotations MNE ;
- teste deux conventions d'indexation des échantillons ;
- examine les intervalles des annotations Sync On ;
- compare descriptivement leur périodicité au TR IRMf ;
- archive les résultats en JSON.

Aucun recalage temporel n'est effectué.
Aucune synchronisation EEG/IRMf n'est déclarée.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


BASE = "sub-01_ses-01_task-checker"


def parse_number(value: Any) -> float | None:
    if value is None:
        return None

    try:
        result = float(str(value).strip().replace(",", "."))
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def normalize_label(value: Any) -> str:
    """Normalise les espaces et la casse des marqueurs."""

    text = str(value or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text.upper()


def read_tsv(path: Path):
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    if not columns:
        raise ValueError("Le TSV ne contient aucune colonne.")

    return columns, rows


def find_column(
    columns: list[str],
    candidates: tuple[str, ...],
) -> str | None:

    lookup = {
        column.strip().lower(): column
        for column in columns
    }

    for candidate in candidates:
        result = lookup.get(candidate.lower())

        if result is not None:
            return result

    return None


def residual_statistics(
    residuals: list[float],
    tolerance: float,
) -> dict[str, Any]:

    if not residuals:
        return {
            "count": 0,
            "mean_seconds": None,
            "median_seconds": None,
            "rmse_seconds": None,
            "maximum_absolute_seconds": None,
            "within_one_sample": 0,
        }

    return {
        "count": len(residuals),

        "mean_seconds": statistics.fmean(residuals),

        "median_seconds": statistics.median(residuals),

        "rmse_seconds": math.sqrt(
            statistics.fmean(
                value * value
                for value in residuals
            )
        ),

        "maximum_absolute_seconds": max(
            abs(value) for value in residuals
        ),

        "minimum_seconds": min(residuals),

        "maximum_seconds": max(residuals),

        "within_one_sample": sum(
            abs(value) <= tolerance + 1e-12
            for value in residuals
        ),
    }


def interval_statistics(
    onsets: list[float],
) -> dict[str, Any]:

    ordered = sorted(onsets)

    intervals = [
        ordered[index + 1] - ordered[index]
        for index in range(len(ordered) - 1)
    ]

    if not intervals:
        return {
            "n_onsets": len(ordered),
            "n_intervals": 0,
            "minimum_seconds": None,
            "median_seconds": None,
            "mean_seconds": None,
            "maximum_seconds": None,
            "standard_deviation_seconds": None,
        }

    return {
        "n_onsets": len(ordered),
        "n_intervals": len(intervals),
        "minimum_seconds": min(intervals),
        "median_seconds": statistics.median(intervals),
        "mean_seconds": statistics.fmean(intervals),
        "maximum_seconds": max(intervals),
        "standard_deviation_seconds": (
            statistics.pstdev(intervals)
            if len(intervals) > 1
            else 0.0
        ),
        "first_onset_seconds": ordered[0],
        "last_onset_seconds": ordered[-1],
    }


def inspect(data_dir: Path) -> dict[str, Any]:

    import mne
    import nibabel as nib

    eeg_path = data_dir / f"{BASE}_eeg.set"
    tsv_path = data_dir / f"{BASE}_events.tsv"
    eeg_json_path = data_dir / f"{BASE}_eeg.json"
    bold_path = data_dir / f"{BASE}_bold.nii.gz"
    bold_json_path = data_dir / f"{BASE}_bold.json"

    required = [
        eeg_path,
        tsv_path,
        eeg_json_path,
        bold_path,
        bold_json_path,
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Fichiers manquants :\n"
            + "\n".join(missing)
        )

    with eeg_json_path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:
        eeg_meta = json.load(stream)

    with bold_json_path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:
        bold_meta = json.load(stream)

    # --------------------------------------------------------
    # 1. EEG : lecture sans preload
    # --------------------------------------------------------

    raw = mne.io.read_raw_eeglab(
        str(eeg_path),
        preload=False,
        verbose="ERROR",
    )

    sfreq = float(raw.info["sfreq"])

    if sfreq <= 0:
        raise ValueError("Fréquence EEG invalide.")

    # Classification des trois canaux identifiés.
    # Les noms sont vérifiés explicitement.
    channel_type_map = {}

    for name in raw.ch_names:
        label = name.strip().upper()

        if label in ("EOGL", "EOGU"):
            channel_type_map[name] = "eog"

        elif label == "ECG":
            channel_type_map[name] = "ecg"

    if channel_type_map:
        raw.set_channel_types(
            channel_type_map,
            verbose="ERROR",
        )

    detected_types = Counter(
        raw.get_channel_types()
    )

    expected_types = {
        "eeg": int(eeg_meta.get("EEGChannelCount", 0)),
        "eog": int(eeg_meta.get("EOGChannelCount", 0)),
        "ecg": int(eeg_meta.get("ECGChannelCount", 0)),
    }

    channel_comparison = {
        "detected": dict(detected_types),
        "declared": expected_types,
        "consistent": all(
            detected_types.get(kind, 0) == expected_types[kind]
            for kind in expected_types
        ),
        "classification_rule": (
            "EOGL et EOGU classés EOG ; ECG classé ECG ; "
            "autres canaux classés selon la lecture MNE."
        ),
        "explicit_mapping": channel_type_map,
    }

    # --------------------------------------------------------
    # 2. TSV
    # --------------------------------------------------------

    columns, rows = read_tsv(tsv_path)

    marker_column = find_column(
        columns,
        ("marker_code", "marker", "trigger_code"),
    )

    sample_column = find_column(
        columns,
        ("sample",),
    )

    type_column = find_column(
        columns,
        ("type", "trial_type", "event_type"),
    )

    if marker_column is None or sample_column is None:
        raise ValueError(
            "Le TSV doit contenir une colonne marker_code "
            "et une colonne sample."
        )

    tsv_by_marker = defaultdict(list)
    invalid_tsv_rows = []

    for row_number, row in enumerate(rows, start=2):

        marker = normalize_label(
            row.get(marker_column)
        )

        sample = parse_number(
            row.get(sample_column)
        )

        if not marker or sample is None:
            invalid_tsv_rows.append(row_number)
            continue

        tsv_by_marker[marker].append({
            "sample": sample,
            "type": (
                str(row.get(type_column, "")).strip()
                if type_column
                else None
            ),
            "row": row_number,
        })

    # --------------------------------------------------------
    # 3. Annotations MNE
    # --------------------------------------------------------

    annotations = raw.annotations

    mne_by_marker = defaultdict(list)
    sync_onsets = []
    other_annotations = Counter()

    for description, onset in zip(
        annotations.description,
        annotations.onset,
    ):

        marker = normalize_label(description)
        time_seconds = float(onset)

        if marker == "SYNC ON":
            sync_onsets.append(time_seconds)
            continue

        if marker == "BOUNDARY":
            other_annotations[marker] += 1
            continue

        mne_by_marker[marker].append(time_seconds)

    # --------------------------------------------------------
    # 4. Comparaison individuelle
    # --------------------------------------------------------

    all_markers = sorted(
        set(tsv_by_marker) | set(mne_by_marker)
    )

    marker_results = {}
    all_residuals_zero = []
    all_residuals_one = []
    detailed_pairs = []

    tolerance = 1.0 / sfreq

    for marker in all_markers:

        tsv_items = sorted(
            tsv_by_marker.get(marker, []),
            key=lambda item: item["sample"],
        )

        mne_times = sorted(
            mne_by_marker.get(marker, [])
        )

        n_tsv = len(tsv_items)
        n_mne = len(mne_times)

        result = {
            "tsv_count": n_tsv,
            "mne_count": n_mne,
            "counts_equal": n_tsv == n_mne,
        }

        if n_tsv == n_mne and n_tsv > 0:

            residual_zero = []
            residual_one = []

            for index, (item, mne_time) in enumerate(
                zip(tsv_items, mne_times)
            ):

                sample = item["sample"]

                expected_zero = sample / sfreq
                expected_one = (sample - 1.0) / sfreq

                difference_zero = (
                    mne_time - expected_zero
                )

                difference_one = (
                    mne_time - expected_one
                )

                residual_zero.append(difference_zero)
                residual_one.append(difference_one)

                all_residuals_zero.append(
                    difference_zero
                )

                all_residuals_one.append(
                    difference_one
                )

                detailed_pairs.append({
                    "marker": marker,
                    "index_in_marker": index + 1,
                    "tsv_row": item["row"],
                    "sample": sample,
                    "mne_onset_seconds": mne_time,
                    "expected_sample_over_sfreq": (
                        expected_zero
                    ),
                    "expected_sample_minus_1_over_sfreq": (
                        expected_one
                    ),
                    "residual_sample_over_sfreq": (
                        difference_zero
                    ),
                    "residual_sample_minus_1_over_sfreq": (
                        difference_one
                    ),
                })

            result["sample_over_sfreq"] = (
                residual_statistics(
                    residual_zero,
                    tolerance,
                )
            )

            result["sample_minus_1_over_sfreq"] = (
                residual_statistics(
                    residual_one,
                    tolerance,
                )
            )

        marker_results[marker] = result

    # --------------------------------------------------------
    # 5. Bilan global des 410 événements
    # --------------------------------------------------------

    global_comparison = {
        "paired_events": len(all_residuals_zero),

        "sample_over_sfreq": residual_statistics(
            all_residuals_zero,
            tolerance,
        ),

        "sample_minus_1_over_sfreq": residual_statistics(
            all_residuals_one,
            tolerance,
        ),

        "tolerance_seconds": tolerance,

        "tolerance_samples": 1.0,
    }

    if all_residuals_zero and all_residuals_one:

        rmse_zero = global_comparison[
            "sample_over_sfreq"
        ]["rmse_seconds"]

        rmse_one = global_comparison[
            "sample_minus_1_over_sfreq"
        ]["rmse_seconds"]

        global_comparison["lower_rmse_hypothesis"] = (
            "sample / sfreq"
            if rmse_zero <= rmse_one
            else "(sample - 1) / sfreq"
        )

    else:
        global_comparison[
            "lower_rmse_hypothesis"
        ] = None

    # --------------------------------------------------------
    # 6. Sync On
    # --------------------------------------------------------

    sync_summary = interval_statistics(sync_onsets)

    # --------------------------------------------------------
    # 7. En-tête IRMf
    # --------------------------------------------------------

    image = nib.load(str(bold_path))

    shape = tuple(
        int(value)
        for value in image.shape
    )

    zooms = image.header.get_zooms()

    spatial_units, temporal_units = (
        image.header.get_xyzt_units()
    )

    tr_raw = (
        float(zooms[3])
        if len(zooms) >= 4
        else None
    )

    unit_factors = {
        "sec": 1.0,
        "msec": 1e-3,
        "usec": 1e-6,
    }

    factor = unit_factors.get(
        str(temporal_units).lower()
    )

    tr_header = (
        tr_raw * factor
        if tr_raw is not None and factor is not None
        else None
    )

    tr_json = parse_number(
        bold_meta.get("RepetitionTime")
    )

    n_volumes = (
        shape[3] if len(shape) >= 4 else None
    )

    sync_to_tr = None

    if (
        sync_summary["median_seconds"] is not None
        and tr_json is not None
    ):
        sync_to_tr = (
            sync_summary["median_seconds"] - tr_json
        )

    bold_summary = {
        "shape": shape,
        "n_volumes": n_volumes,
        "tr_header_seconds": tr_header,
        "tr_json_seconds": tr_json,
        "spatial_units": spatial_units,
        "temporal_units": temporal_units,
    }

    # --------------------------------------------------------
    # 8. Rapport
    # --------------------------------------------------------

    marker_count_comparison = {
        marker: {
            "tsv": len(tsv_by_marker.get(marker, [])),
            "mne": len(mne_by_marker.get(marker, [])),
        }
        for marker in all_markers
    }

    report = {
        "study": "NATVIEW nm000254 — task-checker",

        "scope": (
            "Audit temporel descriptif ; aucun recalage "
            "et aucune synchronisation déclarée."
        ),

        "eeg_sampling_frequency_hz": sfreq,

        "eeg_first_sample": int(raw.first_samp),

        "channel_comparison": channel_comparison,

        "tsv": {
            "rows": len(rows),
            "columns": columns,
            "marker_column": marker_column,
            "sample_column": sample_column,
            "type_column": type_column,
            "invalid_rows": invalid_tsv_rows,
        },

        "annotation_count_mne": len(annotations),

        "marker_count_comparison": marker_count_comparison,

        "marker_timing_comparison": marker_results,

        "global_timing_comparison": global_comparison,

        "sync_on": {
            "count": len(sync_onsets),
            "interval_statistics": sync_summary,
            "first_12_onsets_seconds": sorted(sync_onsets)[:12],
            "last_12_onsets_seconds": sorted(sync_onsets)[-12:],
            "median_interval_minus_tr_json_seconds": sync_to_tr,
            "count_minus_bold_volumes": (
                len(sync_onsets) - n_volumes
                if n_volumes is not None
                else None
            ),
        },

        "other_annotations": dict(other_annotations),

        "bold": bold_summary,

        "detailed_event_pairs": detailed_pairs,

        "synchronization_status": (
            "NON ETABLIE. La comparaison teste la "
            "correspondance des marqueurs EEG et la "
            "régularité des Sync On. Elle ne démontre "
            "pas une synchronisation EEG/IRMf."
        ),
    }

    return report


def print_report(report: dict[str, Any]) -> None:

    print()
    print("=" * 72)
    print("NATVIEW — AUDIT TEMPOREL EEG / EVENEMENTS / SYNC ON")
    print("=" * 72)

    print()
    print("1. CLASSIFICATION DES CANAUX")
    print("-" * 72)

    print(
        json.dumps(
            report["channel_comparison"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print("2. MARQUEURS TSV / MNE")
    print("-" * 72)

    print(
        f"Lignes TSV : {report['tsv']['rows']}"
    )

    print(
        f"Annotations MNE : "
        f"{report['annotation_count_mne']}"
    )

    print(
        f"Colonnes TSV : {report['tsv']['columns']}"
    )

    print(
        f"{'MARQUEUR':<12} {'TSV':>8} {'MNE':>8} {'EFFECTIFS':>14}"
    )

    for marker, counts in (
        report["marker_count_comparison"].items()
    ):
        equal = (
            "IDENTIQUES"
            if counts["tsv"] == counts["mne"]
            else "DIFFERENTS"
        )

        print(
            f"{marker:<12} "
            f"{counts['tsv']:>8} "
            f"{counts['mne']:>8} "
            f"{equal:>14}"
        )

    print()
    print("3. COMPARAISON TEMPORELLE INDIVIDUELLE")
    print("-" * 72)

    global_result = report["global_timing_comparison"]

    print(
        f"Événements appariés : "
        f"{global_result['paired_events']}"
    )

    print()
    print("Hypothèse A : sample / fréquence EEG")

    print(
        json.dumps(
            global_result["sample_over_sfreq"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print("Hypothèse B : (sample - 1) / fréquence EEG")

    print(
        json.dumps(
            global_result["sample_minus_1_over_sfreq"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print(
        "Hypothèse présentant le RMSE inférieur : "
        f"{global_result['lower_rmse_hypothesis']}"
    )

    print()
    print("4. INTERVALLES SYNC ON")
    print("-" * 72)

    sync = report["sync_on"]

    print(
        f"Nombre de Sync On : {sync['count']}"
    )

    print(
        json.dumps(
            sync["interval_statistics"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        f"TR JSON : "
        f"{report['bold']['tr_json_seconds']} s"
    )

    print(
        f"Médiane des intervalles Sync On - TR : "
        f"{sync['median_interval_minus_tr_json_seconds']} s"
    )

    print(
        f"Nombre de volumes IRMf : "
        f"{report['bold']['n_volumes']}"
    )

    print(
        f"Différence Sync On - volumes : "
        f"{sync['count_minus_bold_volumes']}"
    )

    print()
    print("12 PREMIERS SYNC ON")

    for index, onset in enumerate(
        sync["first_12_onsets_seconds"],
        start=1,
    ):
        print(f"{index:2}. {onset:.6f} s")

    print()
    print("12 DERNIERS SYNC ON")

    for index, onset in enumerate(
        sync["last_12_onsets_seconds"],
        start=1,
    ):
        print(f"{index:2}. {onset:.6f} s")

    print()
    print("5. STATUT")
    print("-" * 72)
    print(report["synchronization_status"])

    print()
    print("=" * 72)


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Audit temporel des événements EEG NATVIEW."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            "natview_pilot/sub-01_ses-01_task-checker"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "natview_timing_audit.json"
        ),
    )

    args = parser.parse_args()

    try:

        report = inspect(args.data_dir)

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print_report(report)

        print()
        print(
            "Rapport enregistré : "
            f"{args.output.resolve()}"
        )

        return 0

    except ImportError as exc:

        print(
            "DEPENDANCE MANQUANTE",
            file=sys.stderr,
        )

        print(
            "python -m pip install mne nibabel",
            file=sys.stderr,
        )

        print(str(exc), file=sys.stderr)

        return 2

    except Exception as exc:

        print(
            f"AUDIT IMPOSSIBLE : "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
