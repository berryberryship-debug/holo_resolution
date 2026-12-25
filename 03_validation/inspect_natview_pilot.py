# -*- coding: utf-8 -*-
"""Inspection des en-têtes NATVIEW EEG/IRMf — sans traitement des signaux."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"JSON invalide : {path}")
    return value


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def marker_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    codes = [r.get("marker_code", "").strip() for r in rows]
    counts = Counter(c for c in codes if c)
    wanted = ("R128", "S 1", "S 5", "S 99")

    first_samples = {}
    for code in wanted:
        sample = None
        for row in rows:
            if row.get("marker_code", "").strip() == code:
                try:
                    sample = int(float(row.get("sample", "")))
                except (TypeError, ValueError):
                    pass
                break
        first_samples[code] = sample

    return {
        "n_event_rows": len(rows),
        "marker_counts": {c: int(counts[c]) for c in wanted},
        "first_sample_by_marker": first_samples,
    }


def inspect(data_dir: Path) -> dict[str, Any]:
    import mne
    import nibabel as nib

    expected = {
        "eeg_set": data_dir / "sub-01_ses-01_task-checker_eeg.set",
        "eeg_events": data_dir / "sub-01_ses-01_task-checker_events.tsv",
        "eeg_json": data_dir / "sub-01_ses-01_task-checker_eeg.json",
        "bold_nii": data_dir / "sub-01_ses-01_task-checker_bold.nii.gz",
        "bold_json": data_dir / "sub-01_ses-01_task-checker_bold.json",
    }

    missing = [str(p) for p in expected.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Fichiers manquants :\n  " + "\n  ".join(missing)
        )

    print("Lecture de l'en-tête EEG...")
    raw = mne.io.read_raw_eeglab(
        str(expected["eeg_set"]),
        preload=False,
        verbose="ERROR",
    )

    eeg_duration = float(raw.n_times / raw.info["sfreq"])
    eeg_meta = read_json(expected["eeg_json"])

    print("Lecture de l'en-tête NIfTI...")
    image = nib.load(str(expected["bold_nii"]))
    shape = tuple(int(v) for v in image.shape)
    zooms = tuple(float(v) for v in image.header.get_zooms())
    spatial_units, temporal_units = image.header.get_xyzt_units()

    tr_raw = zooms[3] if len(zooms) >= 4 else None
    factors = {"sec": 1.0, "msec": 1e-3, "usec": 1e-6}
    factor = factors.get(temporal_units)
    tr = tr_raw * factor if tr_raw is not None and factor else None

    n_volumes = shape[3] if len(shape) >= 4 else None
    span = (n_volumes - 1) * tr if n_volumes and tr else None
    coverage = n_volumes * tr if n_volumes and tr else None

    bold_meta = read_json(expected["bold_json"])
    events = marker_summary(read_tsv(expected["eeg_events"]))

    eeg_result = {
        "file": expected["eeg_set"].name,
        "file_size_bytes": expected["eeg_set"].stat().st_size,
        "n_channels": int(raw.info["nchan"]),
        "channel_types": dict(Counter(raw.get_channel_types())),
        "sampling_frequency_hz": float(raw.info["sfreq"]),
        "n_samples": int(raw.n_times),
        "duration_seconds": eeg_duration,
        "first_sample_index": int(raw.first_samp),
        "last_sample_index": int(raw.last_samp),
        "sidecar_recording_duration_seconds": eeg_meta.get("RecordingDuration"),
        "sidecar_sampling_frequency_hz": eeg_meta.get("SamplingFrequency"),
        "sidecar_eeg_channels": eeg_meta.get("EEGChannelCount"),
        "sidecar_eog_channels": eeg_meta.get("EOGChannelCount"),
        "sidecar_ecg_channels": eeg_meta.get("ECGChannelCount"),
        "channel_names": list(raw.ch_names),
        "annotations_count": len(raw.annotations),
    }

    bold_result = {
        "file": expected["bold_nii"].name,
        "file_size_bytes": expected["bold_nii"].stat().st_size,
        "shape_voxels": shape,
        "header_zooms": zooms,
        "spatial_units": spatial_units,
        "temporal_units": temporal_units,
        "n_volumes": n_volumes,
        "tr_header_raw": tr_raw,
        "tr_seconds_from_header": tr,
        "tr_seconds_from_sidecar": bold_meta.get("RepetitionTime"),
        "duration_between_first_and_last_volume_seconds": span,
        "nominal_n_volumes_times_tr_seconds": coverage,
        "sidecar_task_name": bold_meta.get("TaskName"),
    }

    if tr and coverage:
        bold_result["eeg_minus_bold_coverage_seconds"] = (
            eeg_duration - coverage
        )

    return {
        "study": "NATVIEW nm000254 — sub-01 / ses-01 / checker",
        "inspection_only": True,
        "eeg": eeg_result,
        "bold": bold_result,
        "eeg_events": events,
        "synchronization_status": (
            "NON ETABLIE : aucune synchronisation ni correction "
            "du délai hémodynamique n'a encore été appliquée."
        ),
        "next_checks": [
            "Vérifier les triggers scanner R128.",
            "Identifier S 1, S 5 et S 99.",
            "Vérifier les volumes IRMf initiaux.",
            "Définir le traitement de la réponse hémodynamique.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspection des en-têtes NATVIEW EEG/IRMf."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("natview_pilot/sub-01_ses-01_task-checker"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("natview_pilot_inspection.json"),
    )
    args = parser.parse_args()

    try:
        report = inspect(args.data_dir)
    except ImportError as exc:
        print("Dépendance manquante :", exc, file=sys.stderr)
        return 2
    except Exception as exc:
        print(
            f"INSPECTION IMPOSSIBLE : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    eeg = report["eeg"]
    bold = report["bold"]
    events = report["eeg_events"]

    print("\nNATVIEW — INSPECTION DES EN-TÊTES")
    print("----------------------------------")
    print(
        f"EEG : {eeg['n_channels']} canaux | "
        f"{eeg['sampling_frequency_hz']:.3f} Hz | "
        f"{eeg['n_samples']} échantillons | "
        f"{eeg['duration_seconds']:.3f} secondes"
    )
    print(
        f"IRMf : forme {bold['shape_voxels']} | "
        f"TR en-tête : {bold['tr_seconds_from_header']} secondes | "
        f"volumes : {bold['n_volumes']}"
    )
    print(f"Événements EEG : {events['n_event_rows']} lignes")
    print("Marqueurs :")

    for code, count in events["marker_counts"].items():
        print(f"  {code} : {count}")

    print("\nSynchronisation : NON ÉTABLIE")
    print(f"Rapport JSON : {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
