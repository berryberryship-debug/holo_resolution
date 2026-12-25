
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NATVIEW — Inspection descriptive EEG / IRMf
============================================

Objectifs
---------
1. Lire les métadonnées EEGLAB et l'en-tête NIfTI.
2. Examiner les colonnes et les valeurs réelles de events.tsv.
3. Examiner les annotations EEG extraites par MNE.
4. Comparer les paramètres des fichiers avec les JSON.
5. Détecter les incohérences descriptives.
6. Conserver un rapport JSON reproductible.

Limites méthodologiques
-----------------------
- Aucun chargement volontaire du signal EEG complet.
- Aucune matérialisation de la matrice 4D IRMf en mémoire.
- Aucune extraction de features.
- Aucun recalage temporel.
- Aucune validation de synchronisation EEG/IRMf.

Dépendances
-----------
python -m pip install mne nibabel

Exécution depuis la racine du projet
------------------------------------
python inspect_natview.py

Dossier de données par défaut
-----------------------------
natview_pilot/sub-01_ses-01_task-checker
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

from collections import Counter
from pathlib import Path
from typing import Any


TARGET_MARKERS = ("R128", "S 1", "S 5", "S 99")

BASE_NAME = "sub-01_ses-01_task-checker"


# ============================================================
# LECTURE DES FICHIERS
# ============================================================

def read_json(path: Path) -> dict[str, Any]:
    """Charge un objet JSON."""

    with path.open("r", encoding="utf-8-sig") as stream:
        value = json.load(stream)

    if not isinstance(value, dict):
        raise ValueError(
            f"Le JSON doit contenir un objet : {path}"
        )

    return value


def read_tsv(
    path: Path,
) -> tuple[list[str], list[dict[str, str]]]:
    """Lit le TSV en conservant les véritables colonnes."""

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:

        reader = csv.DictReader(
            stream,
            delimiter="\t",
        )

        columns = list(reader.fieldnames or [])
        rows = list(reader)

    if not columns:
        raise ValueError(
            f"Aucune colonne détectée dans : {path}"
        )

    return columns, rows


# ============================================================
# OUTILS DE CONVERSION ET DE VALIDATION
# ============================================================

def parse_number(value: Any) -> float | None:
    """Convertit prudemment une valeur numérique."""

    if value is None:
        return None

    raw = str(value).strip()

    if not raw:
        return None

    try:
        number = float(raw.replace(",", "."))

        if not math.isfinite(number):
            return None

        return number

    except (TypeError, ValueError):
        return None


def get_column_name(
    columns: list[str],
    candidates: tuple[str, ...],
) -> str | None:
    """Retrouve une colonne sans tenir compte de la casse."""

    lookup = {
        column.strip().lower(): column
        for column in columns
    }

    for candidate in candidates:
        found = lookup.get(candidate.lower())

        if found is not None:
            return found

    return None


def distribution(
    rows: list[dict[str, str]],
    column: str | None,
) -> dict[str, int] | None:
    """Compte les valeurs non vides."""

    if column is None:
        return None

    values = [
        str(row.get(column, "")).strip()
        for row in rows
    ]

    counts = Counter(
        value
        for value in values
        if value
    )

    return dict(sorted(counts.items()))


def numeric_column_summary(
    rows: list[dict[str, str]],
    column: str | None,
) -> dict[str, Any] | None:
    """Produit des statistiques descriptives élémentaires."""

    if column is None:
        return None

    values = [
        parse_number(row.get(column))
        for row in rows
    ]

    valid = [
        value
        for value in values
        if value is not None
    ]

    if not valid:
        return {
            "column": column,
            "valid_values": 0,
            "invalid_or_empty_values": len(values),
            "minimum": None,
            "maximum": None,
            "zero_values": 0,
        }

    return {
        "column": column,
        "valid_values": len(valid),
        "invalid_or_empty_values": (
            len(values) - len(valid)
        ),
        "minimum": min(valid),
        "maximum": max(valid),
        "zero_values": sum(
            value == 0.0 for value in valid
        ),
    }


def compare_numeric_values(
    file_value: Any,
    sidecar_value: Any,
    label: str,
    tolerance: float = 1e-9,
) -> dict[str, Any]:

    file_number = parse_number(file_value)
    sidecar_number = parse_number(sidecar_value)

    if file_number is None or sidecar_number is None:
        return {
            "parameter": label,
            "file_value": file_number,
            "sidecar_value": sidecar_number,
            "difference": None,
            "comparison_possible": False,
            "consistent": None,
        }

    difference = file_number - sidecar_number

    return {
        "parameter": label,
        "file_value": file_number,
        "sidecar_value": sidecar_number,
        "difference": difference,
        "comparison_possible": True,
        "consistent": abs(difference) <= tolerance,
    }


# ============================================================
# ANALYSE DES EVENEMENTS TSV
# ============================================================

def event_summary(
    columns: list[str],
    rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Examine le schéma réel du TSV."""

    type_column = get_column_name(
        columns,
        ("type", "trial_type", "event_type"),
    )

    value_column = get_column_name(
        columns,
        ("value",),
    )

    marker_column = get_column_name(
        columns,
        ("marker_code", "marker", "trigger_code"),
    )

    description_column = get_column_name(
        columns,
        ("description", "event_description"),
    )

    onset_column = get_column_name(
        columns,
        ("onset",),
    )

    sample_column = get_column_name(
        columns,
        ("sample",),
    )

    duration_column = get_column_name(
        columns,
        ("duration",),
    )

    type_counts = distribution(rows, type_column)
    value_counts = distribution(rows, value_column)
    marker_counts = distribution(rows, marker_column)

    description_counts = distribution(
        rows,
        description_column,
    )

    numeric_summary = {
        "onset": numeric_column_summary(
            rows,
            onset_column,
        ),
        "sample": numeric_column_summary(
            rows,
            sample_column,
        ),
        "duration": numeric_column_summary(
            rows,
            duration_column,
        ),
    }

    warnings = []

    if marker_column is None:
        warnings.append(
            "Aucune colonne marker_code, marker ou "
            "trigger_code n'a été trouvée."
        )

    if onset_column is None:
        warnings.append(
            "Aucune colonne onset n'a été trouvée."
        )

    if sample_column is None:
        warnings.append(
            "Aucune colonne sample n'a été trouvée."
        )

    if value_column is None:
        warnings.append(
            "Aucune colonne value n'a été trouvée."
        )

    if type_counts is None:
        warnings.append(
            "Aucune colonne de type d'événement reconnue."
        )

    return {
        "n_event_rows": len(rows),
        "columns": columns,

        "type_column": type_column,
        "type_counts": type_counts,

        "value_column": value_column,
        "value_counts": value_counts,

        "marker_code_column": marker_column,
        "marker_code_counts": marker_counts,

        "description_column": description_column,
        "description_counts": description_counts,

        "onset_column": onset_column,
        "sample_column": sample_column,
        "duration_column": duration_column,

        "numeric_columns": numeric_summary,

        "marker_code_field_present": (
            marker_column is not None
        ),

        "warnings": warnings,
    }


# ============================================================
# ANALYSE DES ANNOTATIONS EEG
# ============================================================

def annotation_summary(raw: Any) -> dict[str, Any]:
    """Examine les annotations extraites par MNE."""

    annotations = raw.annotations

    descriptions = [
        str(value).strip()
        for value in annotations.description
    ]

    onsets = [
        float(value)
        for value in annotations.onset
    ]

    durations = [
        float(value)
        for value in annotations.duration
    ]

    counts = Counter(
        description
        for description in descriptions
        if description
    )

    first_onsets = {}

    for description, onset in zip(
        descriptions,
        onsets,
    ):
        if description and description not in first_onsets:
            first_onsets[description] = onset

    wanted = {}

    for code in TARGET_MARKERS:
        wanted[code] = {
            "count": int(counts.get(code, 0)),
            "first_onset_seconds": first_onsets.get(code),
        }

    return {
        "annotation_count": len(annotations),

        "description_counts": dict(
            sorted(counts.items())
        ),

        "first_onset_by_description": first_onsets,

        "requested_marker_summary": wanted,

        "onset_minimum_seconds": (
            min(onsets) if onsets else None
        ),

        "onset_maximum_seconds": (
            max(onsets) if onsets else None
        ),

        "duration_minimum_seconds": (
            min(durations) if durations else None
        ),

        "duration_maximum_seconds": (
            max(durations) if durations else None
        ),

        "annotation_orig_time": (
            str(annotations.orig_time)
            if annotations.orig_time is not None
            else None
        ),
    }


# ============================================================
# INSPECTION EEG ET IRMf
# ============================================================

def inspect(data_dir: Path) -> dict[str, Any]:

    import mne
    import nibabel as nib

    expected = {
        "eeg_set": (
            data_dir / f"{BASE_NAME}_eeg.set"
        ),

        "eeg_events": (
            data_dir / f"{BASE_NAME}_events.tsv"
        ),

        "eeg_json": (
            data_dir / f"{BASE_NAME}_eeg.json"
        ),

        "bold_nii": (
            data_dir / f"{BASE_NAME}_bold.nii.gz"
        ),

        "bold_json": (
            data_dir / f"{BASE_NAME}_bold.json"
        ),
    }

    missing = [
        str(path)
        for path in expected.values()
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Fichiers manquants :\n  "
            + "\n  ".join(missing)
        )

    # --------------------------------------------------------
    # EEG
    # --------------------------------------------------------

    raw = mne.io.read_raw_eeglab(
        str(expected["eeg_set"]),
        preload=False,
        verbose="ERROR",
    )

    eeg_meta = read_json(expected["eeg_json"])

    sampling_frequency = float(
        raw.info["sfreq"]
    )

    n_samples = int(raw.n_times)

    eeg_duration = (
        n_samples / sampling_frequency
        if sampling_frequency > 0
        else None
    )

    eeg_sample_span = (
        (n_samples - 1) / sampling_frequency
        if n_samples > 0 and sampling_frequency > 0
        else None
    )

    channel_types = Counter(
        raw.get_channel_types()
    )

    eeg_sidecar_frequency = eeg_meta.get(
        "SamplingFrequency"
    )

    eeg_frequency_comparison = compare_numeric_values(
        sampling_frequency,
        eeg_sidecar_frequency,
        "SamplingFrequency_Hz",
    )

    eeg_channel_comparison = compare_numeric_values(
        channel_types.get("eeg", 0),
        eeg_meta.get("EEGChannelCount"),
        "EEGChannelCount",
        tolerance=0,
    )

    eeg_result = {
        "file": expected["eeg_set"].name,

        "file_size_bytes": (
            expected["eeg_set"].stat().st_size
        ),

        "n_channels_total": int(raw.info["nchan"]),

        "channel_types": dict(channel_types),

        "eeg_channel_count_detected": int(
            channel_types.get("eeg", 0)
        ),

        "sampling_frequency_file_hz": (
            sampling_frequency
        ),

        "n_samples": n_samples,

        "duration_seconds_from_samples": (
            eeg_duration
        ),

        "sample_interval_first_to_last_seconds": (
            eeg_sample_span
        ),

        "first_sample_index": int(raw.first_samp),

        "last_sample_index": int(raw.last_samp),

        "recording_duration_sidecar_seconds": (
            eeg_meta.get("RecordingDuration")
        ),

        "sidecar_sampling_frequency_hz": (
            eeg_sidecar_frequency
        ),

        "sidecar_eeg_channels": (
            eeg_meta.get("EEGChannelCount")
        ),

        "sidecar_eog_channels": (
            eeg_meta.get("EOGChannelCount")
        ),

        "sidecar_ecg_channels": (
            eeg_meta.get("ECGChannelCount")
        ),

        "channel_names": list(raw.ch_names),

        "annotations": annotation_summary(raw),

        "sampling_frequency_comparison": (
            eeg_frequency_comparison
        ),

        "eeg_channel_count_comparison": (
            eeg_channel_comparison
        ),
    }

    # --------------------------------------------------------
    # IRMf : en-tête NIfTI uniquement
    # --------------------------------------------------------

    image = nib.load(
        str(expected["bold_nii"])
    )

    shape = tuple(
        int(value)
        for value in image.shape
    )

    zooms = tuple(
        float(value)
        for value in image.header.get_zooms()
    )

    spatial_units, temporal_units = (
        image.header.get_xyzt_units()
    )

    tr_header_raw = (
        zooms[3]
        if len(zooms) >= 4
        else None
    )

    unit_factors = {
        "sec": 1.0,
        "msec": 1e-3,
        "usec": 1e-6,
    }

    time_unit_factor = unit_factors.get(
        str(temporal_units).lower()
    )

    tr_header_seconds = None

    if (
        tr_header_raw is not None
        and time_unit_factor is not None
    ):
        tr_header_seconds = (
            tr_header_raw * time_unit_factor
        )

    bold_meta = read_json(expected["bold_json"])

    tr_sidecar_seconds = parse_number(
        bold_meta.get("RepetitionTime")
    )

    n_volumes = (
        shape[3]
        if len(shape) >= 4
        else None
    )

    tr_comparison = compare_numeric_values(
        tr_header_seconds,
        tr_sidecar_seconds,
        "TR_seconds",
    )

    if tr_header_seconds is not None:
        tr_for_duration = tr_header_seconds
        tr_source = "NIfTI_header"

    elif tr_sidecar_seconds is not None:
        tr_for_duration = tr_sidecar_seconds
        tr_source = "BIDS_sidecar"

    else:
        tr_for_duration = None
        tr_source = None

    bold_span = None
    bold_coverage = None

    if (
        n_volumes is not None
        and n_volumes > 0
        and tr_for_duration is not None
    ):
        bold_span = (
            (n_volumes - 1) * tr_for_duration
        )

        bold_coverage = (
            n_volumes * tr_for_duration
        )

    bold_result = {
        "file": expected["bold_nii"].name,

        "file_size_bytes": (
            expected["bold_nii"].stat().st_size
        ),

        "shape_voxels": shape,

        "header_zooms": zooms,

        "spatial_units": spatial_units,

        "temporal_units": temporal_units,

        "n_volumes": n_volumes,

        "tr_header_raw": tr_header_raw,

        "tr_seconds_from_header": (
            tr_header_seconds
        ),

        "tr_seconds_from_sidecar": (
            tr_sidecar_seconds
        ),

        "tr_comparison_header_vs_sidecar": (
            tr_comparison
        ),

        "tr_used_for_duration": tr_for_duration,

        "tr_source_for_duration": tr_source,

        "duration_between_first_and_last_volume_seconds": (
            bold_span
        ),

        "nominal_n_volumes_times_tr_seconds": (
            bold_coverage
        ),

        "sidecar_task_name": (
            bold_meta.get("TaskName")
        ),
    }

    # --------------------------------------------------------
    # EVENEMENTS TSV
    # --------------------------------------------------------

    event_columns, event_rows = read_tsv(
        expected["eeg_events"]
    )

    events_result = event_summary(
        event_columns,
        event_rows,
    )

    # --------------------------------------------------------
    # COMPARAISONS DESCRIPTIVES
    # --------------------------------------------------------

    duration_comparisons = {
        "eeg_duration_minus_bold_first_to_last_span": (
            eeg_duration - bold_span
            if eeg_duration is not None
            and bold_span is not None
            else None
        ),

        "eeg_duration_minus_bold_nominal_coverage": (
            eeg_duration - bold_coverage
            if eeg_duration is not None
            and bold_coverage is not None
            else None
        ),
    }

    inconsistencies = []

    if eeg_frequency_comparison["consistent"] is False:
        inconsistencies.append(
            "La fréquence EEG du fichier diffère "
            "de celle déclarée dans le JSON."
        )

    if eeg_channel_comparison["consistent"] is False:
        inconsistencies.append(
            "Le nombre de canaux EEG détecté diffère "
            "du nombre déclaré dans le JSON."
        )

    if tr_comparison["consistent"] is False:
        inconsistencies.append(
            "Le TR de l'en-tête NIfTI diffère "
            "du TR déclaré dans le JSON."
        )

    if tr_header_seconds is None:
        inconsistencies.append(
            "Le TR de l'en-tête NIfTI ne peut pas être "
            "converti en secondes avec les unités déclarées."
        )

    if len(shape) != 4:
        inconsistencies.append(
            "Le fichier IRMf ne présente pas une forme 4D."
        )

    inconsistencies.extend(events_result["warnings"])

    report = {
        "study": (
            "NATVIEW nm000254 — pilote "
            "sub-01 / ses-01 / task-checker"
        ),

        "inspection_only": True,

        "eeg": eeg_result,

        "bold": bold_result,

        "eeg_events": events_result,

        "duration_comparisons": duration_comparisons,

        "descriptive_inconsistencies": inconsistencies,

        "synchronization_status": (
            "NON ETABLIE : les en-têtes, les durées, "
            "les événements TSV et les annotations EEG "
            "ont été inspectés. Aucun recalage entre "
            "les horloges EEG et IRMf n'a été effectué."
        ),

        "next_scientific_checks": [
            (
                "Vérifier la provenance temporelle de onset "
                "dans events.tsv."
            ),
            (
                "Comparer les événements TSV avec les "
                "annotations extraites du fichier EEGLAB."
            ),
            (
                "Identifier les triggers scanner R128 "
                "et leur relation temporelle."
            ),
            (
                "Identifier le début effectif des stimuli "
                "et les marqueurs S 1, S 5 et S 99."
            ),
            (
                "Vérifier les volumes initiaux de stabilisation "
                "de l'IRMf."
            ),
            (
                "Définir un modèle de réponse hémodynamique "
                "avant toute comparaison fenêtrée."
            ),
        ],
    }

    return report


# ============================================================
# AFFICHAGE CONSOLE
# ============================================================

def print_report(report: dict[str, Any]) -> None:

    eeg = report["eeg"]
    bold = report["bold"]
    events = report["eeg_events"]
    annotations = eeg["annotations"]

    print()
    print("=" * 68)
    print("NATVIEW — INSPECTION DES EN-TETES EEG / IRMf")
    print("=" * 68)

    # --------------------------------------------------------
    # EEG
    # --------------------------------------------------------

    print()
    print("1. EEG")
    print("-" * 68)

    print(f"Fichier : {eeg['file']}")

    print(
        f"Canaux totaux : "
        f"{eeg['n_channels_total']}"
    )

    print(
        f"Types de canaux : "
        f"{eeg['channel_types']}"
    )

    print(
        f"Canaux EEG détectés : "
        f"{eeg['eeg_channel_count_detected']}"
    )

    print(
        f"Fréquence fichier : "
        f"{eeg['sampling_frequency_file_hz']:.6f} Hz"
    )

    print(
        f"Fréquence JSON : "
        f"{eeg['sidecar_sampling_frequency_hz']} Hz"
    )

    print(
        f"Échantillons : "
        f"{eeg['n_samples']}"
    )

    print(
        f"Durée calculée : "
        f"{eeg['duration_seconds_from_samples']:.6f} s"
    )

    print(
        f"Intervalle premier-dernier échantillon : "
        f"{eeg['sample_interval_first_to_last_seconds']:.6f} s"
    )

    print(
        f"Premier index : "
        f"{eeg['first_sample_index']}"
    )

    print(
        f"Dernier index : "
        f"{eeg['last_sample_index']}"
    )

    print(
        f"Annotations MNE : "
        f"{annotations['annotation_count']}"
    )

    print()
    print("Comparaison fréquence EEG")
    print(json.dumps(
        eeg["sampling_frequency_comparison"],
        indent=2,
        ensure_ascii=False,
    ))

    print()
    print("Comparaison nombre de canaux EEG")
    print(json.dumps(
        eeg["eeg_channel_count_comparison"],
        indent=2,
        ensure_ascii=False,
    ))

    # --------------------------------------------------------
    # IRMf
    # --------------------------------------------------------

    print()
    print("2. IRMf")
    print("-" * 68)

    print(f"Fichier : {bold['file']}")

    print(
        f"Forme : "
        f"{bold['shape_voxels']}"
    )

    print(
        f"Unités spatiales : "
        f"{bold['spatial_units']}"
    )

    print(
        f"Unités temporelles NIfTI : "
        f"{bold['temporal_units']}"
    )

    print(
        f"TR en-tête : "
        f"{bold['tr_seconds_from_header']} s"
    )

    print(
        f"TR JSON : "
        f"{bold['tr_seconds_from_sidecar']} s"
    )

    print(
        f"Nombre de volumes : "
        f"{bold['n_volumes']}"
    )

    print(
        f"Intervalle premier-dernier volume : "
        f"{bold['duration_between_first_and_last_volume_seconds']} s"
    )

    print(
        f"Couverture nominale N x TR : "
        f"{bold['nominal_n_volumes_times_tr_seconds']} s"
    )

    print()
    print("Comparaison TR")
    print(json.dumps(
        bold["tr_comparison_header_vs_sidecar"],
        indent=2,
        ensure_ascii=False,
    ))

    # --------------------------------------------------------
    # TSV
    # --------------------------------------------------------

    print()
    print("3. EVENEMENTS TSV")
    print("-" * 68)

    print(
        f"Nombre de lignes : "
        f"{events['n_event_rows']}"
    )

    print(
        f"Colonnes réelles : "
        f"{events['columns']}"
    )

    print(
        f"Colonne de type : "
        f"{events['type_column']}"
    )

    print(
        f"Répartition des types : "
        f"{events['type_counts']}"
    )

    print(
        f"Colonne value : "
        f"{events['value_column']}"
    )

    print(
        f"Répartition value : "
        f"{events['value_counts']}"
    )

    print(
        f"Colonne marker_code : "
        f"{events['marker_code_column']}"
    )

    print(
        f"Répartition marker_code : "
        f"{events['marker_code_counts']}"
    )

    for name, summary in events["numeric_columns"].items():
        print(f"{name} : {summary}")

    if events["warnings"]:
        print()
        print("AVERTISSEMENTS TSV")

        for warning in events["warnings"]:
            print(f"  - {warning}")

    # --------------------------------------------------------
    # ANNOTATIONS
    # --------------------------------------------------------

    print()
    print("4. ANNOTATIONS EEG EXTRAITES PAR MNE")
    print("-" * 68)

    print(
        f"Nombre d'annotations : "
        f"{annotations['annotation_count']}"
    )

    print("Descriptions présentes :")

    for description, count in (
        annotations["description_counts"].items()
    ):
        print(
            f"  {description}: {count}"
        )

    print()
    print("Marqueurs recherchés :")

    for code, details in (
        annotations["requested_marker_summary"].items()
    ):
        print(
            f"  {code}: "
            f"nombre={details['count']} | "
            f"premier_onset={details['first_onset_seconds']}"
        )

    print(
        f"Origine temporelle des annotations : "
        f"{annotations['annotation_orig_time']}"
    )

    # --------------------------------------------------------
    # DURÉES ET INCOHÉRENCES
    # --------------------------------------------------------

    print()
    print("5. COMPARAISONS DE DUREE")
    print("-" * 68)

    for name, value in (
        report["duration_comparisons"].items()
    ):
        print(f"{name}: {value}")

    print()
    print("6. INCOHERENCES DESCRIPTIVES")
    print("-" * 68)

    inconsistencies = report[
        "descriptive_inconsistencies"
    ]

    if inconsistencies:
        for item in inconsistencies:
            print(f"  - {item}")
    else:
        print(
            "Aucune incohérence descriptive détectée "
            "dans les comparaisons effectuées."
        )

    print()
    print("7. STATUT DE SYNCHRONISATION")
    print("-" * 68)

    print(report["synchronization_status"])

    print()
    print("=" * 68)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Inspection descriptive des en-têtes EEG/IRMf "
            "NATVIEW sans calcul de features."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            "natview_pilot/sub-01_ses-01_task-checker"
        ),
        help="Dossier contenant les cinq fichiers pilotes.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "natview_pilot_inspection.json"
        ),
        help="Chemin du rapport JSON.",
    )

    args = parser.parse_args()

    try:

        report = inspect(
            args.data_dir
        )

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
            "Rapport JSON enregistré : "
            f"{args.output.resolve()}"
        )

        return 0

    except ImportError as exc:

        print(
            "DEPENDANCE MANQUANTE",
            file=sys.stderr,
        )

        print(
            "Commande : python -m pip install mne nibabel",
            file=sys.stderr,
        )

        print(
            str(exc),
            file=sys.stderr,
        )

        return 2

    except Exception as exc:

        print(
            f"INSPECTION IMPOSSIBLE : "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
