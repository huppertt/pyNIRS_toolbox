"""Metadata-only BIDS reading and writing for SNIRF recordings.

Unlike :func:`pyBrainAnalyzIR.io.bids.write_bids_dataset`, nothing here loads
signal arrays.  Raw SNIRF files are treated as read-only: they are copied into
the BIDS folder once, and every later edit (demographics, events, README,
dataset description, units, descriptions) only rewrites the TSV/JSON sidecars.

Exports are staged in a scratch folder first so callers can see which existing
files would change before anything in the BIDS folder is touched. Changed BIDS
entities move raw recordings and sidecars to the new paths. The optional
``delete`` list queues removal of recordings and their associated sidecars;
shared session files remain while other recordings use them. Only empty
folders are removed, never unrelated files::

    plan = stage_bids_export(root, recordings, staging, readme=..., ...)
    if plan.changed_existing: ...ask the user...
    apply_bids_export(plan)
"""
from __future__ import annotations

import json
import re
import shutil
from uuid import uuid4
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd

from pyBrainAnalyzIR.io import bids

REQUIRED_ENTITIES = ("subject", "session", "task", "run")
#: Demographic columns that describe the file name rather than the participant.
RECORDING_COLUMNS = frozenset({*REQUIRED_ENTITIES, "exclude"})
_LENGTH_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 1e-3}
_CHANNEL_TYPES = {
    "dod": "NIRSCWOPTICALDENSITY",
    "hbo": "NIRSCWHBO",
    "hbr": "NIRSCWHBR",
}


@dataclass
class BidsExportRecording:
    """One recording to export.

    ``events`` holds BIDS event rows; ``None`` reads the stimuli embedded in
    ``source``.
    """

    source: Path
    demographics: dict[str, Any]
    events: list[dict[str, Any]] | None = None


@dataclass
class SnirfConflict:
    """An existing BIDS SNIRF file that differs in size from its replacement."""

    index: int
    source: Path
    target: Path
    source_size: int
    target_size: int


@dataclass
class BidsExportPlan:
    root: Path
    staging: Path
    copies: list[tuple[Path, Path]] = field(default_factory=list)
    moves: list[tuple[Path, Path]] = field(default_factory=list)
    overwrites: list[Path] = field(default_factory=list)
    created: list[Path] = field(default_factory=list)
    changed: list[Path] = field(default_factory=list)
    deletions: list[Path] = field(default_factory=list)
    sidecar_moves: list[tuple[Path, Path]] = field(default_factory=list)

    @property
    def changed_existing(self) -> list[Path]:
        """Existing BIDS files that applying the plan would modify or rename."""
        return [
            *self.changed,
            *self.overwrites,
            *(source for source, _ in self.moves),
            *self.deletions,
        ]

    @property
    def has_work(self) -> bool:
        return bool(self.copies or self.moves or self.created or self.changed or self.deletions)


# ---------------------------------------------------------------------------
# SNIRF header access (h5py, no signal arrays)
# ---------------------------------------------------------------------------
def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, np.ndarray):
        return ", ".join(_text(item) for item in value.flat if _text(item))
    return str(value).strip() if value is not None else ""


def _numbered(group: h5py.Group, prefix: str) -> list[h5py.Group]:
    items = [
        (int(name[len(prefix):]), item) for name, item in group.items()
        if name.startswith(prefix) and name[len(prefix):].isdigit()
        and isinstance(item, h5py.Group)
    ]
    return [item for _, item in sorted(items, key=lambda pair: pair[0])]


def _collection(recording: h5py.Group, prefix: str) -> list[h5py.Group]:
    wrapped = recording.get(prefix)
    if isinstance(wrapped, h5py.Group):
        return [item for item in wrapped.values() if isinstance(item, h5py.Group)]
    return _numbered(recording, prefix)


def _recording_group(snirf: h5py.File) -> h5py.Group:
    container = snirf.get("nirs")
    if not isinstance(container, h5py.Group):
        raise ValueError("The file has no SNIRF /nirs group")
    nested = _numbered(container, "nirs")
    return nested[0] if nested else container


def _scalar(group: h5py.Group, name: str, default: Any = None) -> Any:
    item = group.get(name)
    if not isinstance(item, h5py.Dataset):
        return default
    value = item[()]
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    return value


def _labels(probe: h5py.Group, name: str, prefix: str, count: int) -> list[str]:
    item = probe.get(name)
    if isinstance(item, h5py.Dataset):
        labels = [_text(value) for value in np.asarray(item[()]).reshape(-1)]
        if len(labels) == count and all(labels):
            return labels
    return [f"{prefix}{index}" for index in range(1, count + 1)]


def _measurements(data_group: h5py.Group) -> list[dict[str, Any]]:
    stacked = data_group.get("measurementLists")
    if isinstance(stacked, h5py.Group):
        columns = {
            name: np.asarray(item[()]).reshape(-1)
            for name, item in stacked.items() if isinstance(item, h5py.Dataset)
        }
        count = len(columns.get("sourceIndex", []))
        return [
            {name: values[index] for name, values in columns.items()
             if len(values) == count}
            for index in range(count)
        ]
    return [
        {name: _scalar(item, name) for name in item if isinstance(item[name], h5py.Dataset)}
        for item in _numbered(data_group, "measurementList")
    ]


def snirf_probe(path: str | Path) -> dict[str, Any]:
    """Return probe layout, measurement list and timing read from a SNIRF header."""
    with h5py.File(path, "r") as snirf:
        recording = _recording_group(snirf)
        probe = recording.get("probe")
        if not isinstance(probe, h5py.Group):
            raise ValueError(f"{path} has no SNIRF probe group")
        tags = recording.get("metaDataTags")
        length_unit = _text(_scalar(tags, "LengthUnit", "mm")) if tags else "mm"
        scale = _LENGTH_TO_MM.get(length_unit, 1.0)

        def positions(kind: str) -> np.ndarray:
            for suffix in ("Pos3D", "Pos2D"):
                item = probe.get(f"{kind}{suffix}")
                if isinstance(item, h5py.Dataset):
                    return np.atleast_2d(np.asarray(item[()], dtype=float)) * scale
            return np.zeros((0, 3))

        source_pos = positions("source")
        detector_pos = positions("detector")
        wavelengths = np.asarray(probe["wavelengths"][()], dtype=float).reshape(-1) \
            if "wavelengths" in probe else np.zeros(0)
        data_groups = _collection(recording, "data")
        if not data_groups:
            raise ValueError(f"{path} has no SNIRF data group")
        data_group = data_groups[0]
        measurements = _measurements(data_group)
        time = data_group.get("time")
        samples = data_group["dataTimeSeries"].shape[0] \
            if "dataTimeSeries" in data_group else 0
        start = step = end = None
        if isinstance(time, h5py.Dataset) and time.size >= 2:
            first, second = (float(value) for value in time[:2])
            if time.size == 2 and samples > 2:
                start, step = first, second
                end = start + step * (samples - 1)
            else:
                start, step, end = first, second - first, float(time[-1])
        return {
            "sources": _labels(probe, "sourceLabels", "S", len(source_pos)),
            "detectors": _labels(probe, "detectorLabels", "D", len(detector_pos)),
            "source_positions": source_pos,
            "detector_positions": detector_pos,
            "wavelengths": wavelengths,
            "measurements": measurements,
            "duration": None if start is None else end - start,
            "sampling_frequency": None if not step else 1.0 / step,
        }


def snirf_events(path: str | Path) -> pd.DataFrame:
    """Read the SNIRF stimulus groups as a BIDS events table."""
    rows = []
    with h5py.File(path, "r") as snirf:
        recording = _recording_group(snirf)
        for stim in _collection(recording, "stim"):
            name = _text(stim["name"][()]) if "name" in stim else ""
            if not name or "data" not in stim:
                continue
            raw = np.atleast_2d(np.asarray(stim["data"][()]))
            if raw.size == 0:
                continue
            # float32 onsets would otherwise be written as e.g. 13.271040000000001.
            data = np.vectorize(lambda item: float(str(item)), otypes=[float])(raw)
            labels = (
                [_text(label) for label in np.asarray(stim["dataLabels"][()]).reshape(-1)]
                if "dataLabels" in stim else []
            )
            for values in data:
                row = {
                    "onset": values[0],
                    "duration": values[1] if len(values) > 1 else 0.0,
                    "value": values[2] if len(values) > 2 else 1.0,
                    "trial_type": name,
                }
                for label, extra in zip(labels[3:], values[3:]):
                    if label:
                        row[label] = extra
                rows.append(row)
    frame = pd.DataFrame(rows, columns=["onset", "duration", "value", "trial_type"]
                         if not rows else None)
    return frame.sort_values("onset", kind="stable").reset_index(drop=True) \
        if rows else frame


def _round(value: float) -> float:
    return float(f"{value:.6g}")


def snirf_bids_defaults(path: str | Path) -> dict[str, Any]:
    """Metadata-only counterpart of :func:`bids.add_missing_bids_to_metadata`."""
    probe = snirf_probe(path)
    distances = []
    for measurement in probe["measurements"]:
        try:
            source = probe["source_positions"][int(measurement["sourceIndex"]) - 1]
            detector = probe["detector_positions"][int(measurement["detectorIndex"]) - 1]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        size = min(len(source), len(detector))
        pair = (int(measurement["sourceIndex"]), int(measurement["detectorIndex"]))
        distances.append((pair, float(np.linalg.norm(source[:size] - detector[:size]))))
    computed = {
        "RecordingDuration": (
            _round(probe["duration"]) if probe["duration"] is not None else "n/a"
        ),
        "SamplingFrequency": (
            _round(probe["sampling_frequency"])
            if probe["sampling_frequency"] is not None else "n/a"
        ),
        "NIRSChannelCount": len(probe["measurements"]),
        "NIRSSourceOptodeCount": len(probe["sources"]),
        "NIRSDetectorOptodeCount": len(probe["detectors"]),
        "ShortChannelCount": len({pair for pair, distance in distances if distance < 15}),
    }
    return {
        key: computed.get(key, "n/a") for key in bids.BIDS_NIRS_DEFAULT_FIELDS
    }


# ---------------------------------------------------------------------------
# Reading an existing BIDS folder
# ---------------------------------------------------------------------------
def bids_snirf_files(root: str | Path) -> list[Path]:
    root = Path(root)
    files = set(root.rglob("*_nirs.snirf")) | set(root.rglob("*_fnirs.snirf"))
    return sorted(
        path for path in files
        if "bids_derivatives" not in path.relative_to(root).parts
    )


def bids_folder_has_data(root: str | Path) -> bool:
    root = Path(root)
    if not root.is_dir():
        return False
    return (
        (root / "dataset_description.json").exists()
        or (root / "participants.tsv").exists()
        or bool(bids_snirf_files(root))
    )


def _cell(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() in ("n/a", "nan"):
        return ""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _scans_row(snirf_file: Path, root: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for folder in bids._bids_ancestor_folders(snirf_file.parent, root):
        for scans in sorted(folder.glob("*scans.tsv")):
            table = pd.read_csv(scans, sep="\t", keep_default_na=False)
            if "filename" not in table:
                continue
            for _, row in table.iterrows():
                name = str(row["filename"]).replace("\\", "/")
                if (folder / name).resolve() == snirf_file.resolve():
                    values.update({
                        key: _cell(value) for key, value in row.items()
                        if key != "filename"
                    })
    return values


def read_bids_recording_metadata(snirf_file: str | Path, root: str | Path) -> dict[str, Any]:
    """Return entities, demographics and events stored in a recording's sidecars."""
    snirf_file, root = Path(snirf_file), Path(root)
    entities = bids._bids_entities_from_path(snirf_file, root)
    demographics: dict[str, Any] = {}
    participants_tsv = root / "participants.tsv"
    if participants_tsv.exists() and "sub" in entities:
        table = pd.read_csv(participants_tsv, sep="\t", keep_default_na=False)
        row = bids._bids_participant_row(table, entities["sub"])
        if row is not None:
            demographics.update({
                key: _cell(value) for key, value in row.items()
                if key != "participant_id"
            })
    demographics.update(_scans_row(snirf_file, root))
    for suffix in ("fnirs", "nirs"):
        for sidecar in bids._bids_sidecars_for_suffix(
            snirf_file, root, suffix, ".json", entities
        ):
            with open(sidecar, encoding="utf-8") as f:
                values = json.load(f)
            if isinstance(values, dict):
                demographics.update({
                    key: value for key, value in values.items()
                    if key in bids.BIDS_NIRS_JSON_FIELDS and key != "TaskName"
                })
    demographics.update({
        "subject": entities.get("sub", ""),
        "session": entities.get("ses", ""),
        "task": entities.get("task", ""),
        "run": entities.get("run", ""),
    })
    events = None
    event_files = bids._bids_sidecars_for_suffix(snirf_file, root, "events", ".tsv", entities)
    if event_files:
        table = pd.read_csv(event_files[-1], sep="\t", keep_default_na=False,
                            float_precision="round_trip")
        events = table.to_dict(orient="records")
    return {"entities": entities, "demographics": demographics, "events": events}


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        value = json.load(f)
    return value if isinstance(value, dict) else {}


def read_bids_folder_info(root: str | Path) -> dict[str, Any]:
    """Return README, dataset description, column units and descriptions."""
    root = Path(root)
    stored_readme = bids._read_bids_readme(root / "README.md")
    readme = {**bids.bids_README_template(), **stored_readme}
    readme_include = {
        section: (section in stored_readme) if stored_readme else True
        for section in readme
    }
    description = {
        **bids.bids_dataset_description_template(),
        **_read_json(root / "dataset_description.json"),
    }
    column_units: dict[str, str] = {}
    descriptions: dict[str, str] = {}
    sidecars = [root / "participants.json", *sorted(root.rglob("*_scans.json"))]
    for sidecar in sidecars:
        for column, info in _read_json(sidecar).items():
            if not isinstance(info, dict) or column in ("participant_id", "filename"):
                continue
            if info.get("Units") not in (None, "", "n/a"):
                column_units.setdefault(column, str(info["Units"]))
            text = info.get("Description")
            if text and text != "No description available.":
                descriptions.setdefault(column, str(text))
    for sidecar in sorted(root.rglob("*_events.json")):
        levels = _read_json(sidecar).get("trial_type", {})
        levels = levels.get("Levels", {}) if isinstance(levels, dict) else {}
        for event, text in levels.items():
            descriptions.setdefault(f"event:{event}", str(text))
    return {
        "readme": readme,
        "readme_include": readme_include,
        "dataset_description": description,
        "units": column_units,
        "descriptions": descriptions,
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def is_excluded(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "t")
    return bool(value) if value is not None and not pd.isna(value) else False


def bids_target(root: str | Path, demographics: dict[str, Any]) -> Path:
    """Return the ``*_nirs.snirf`` path for a recording's subject/session/task/run."""
    missing = [
        name for name in REQUIRED_ENTITIES
        if _text(demographics.get(name, "")) == ""
    ]
    if missing:
        raise ValueError(f"Missing BIDS field(s): {', '.join(missing)}")
    _, _, target = bids._bids_nirs_paths(
        root,
        _text(demographics["subject"]),
        _text(demographics["run"]),
        _text(demographics["task"]),
        _text(demographics["session"]),
    )
    return target


def _same_file(left: Path, right: Path) -> bool:
    try:
        return left.exists() and right.exists() and left.samefile(right)
    except OSError:
        return False


def _moving_sources(root: Path, recordings: list[BidsExportRecording]) -> set[Path]:
    sources = set()
    for recording in recordings:
        source = Path(recording.source).resolve()
        if source.is_relative_to(root.resolve()) and \
                source != bids_target(root, recording.demographics).resolve():
            sources.add(source)
    return sources


def find_snirf_conflicts(
    root: str | Path, recordings: list[BidsExportRecording]
) -> list[SnirfConflict]:
    """Existing target SNIRF files whose size differs from the incoming file."""
    root = Path(root)
    vacated = _moving_sources(root, recordings)
    conflicts = []
    for index, recording in enumerate(recordings):
        source = Path(recording.source)
        target = bids_target(root, recording.demographics)
        if not target.exists() or _same_file(source, target) \
                or target.resolve() in vacated:
            continue
        source_size, target_size = source.stat().st_size, target.stat().st_size
        if source_size != target_size:
            conflicts.append(SnirfConflict(index, source, target, source_size, target_size))
    return conflicts


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "magnitude") and hasattr(value, "units"):
        return _json_value(value.magnitude)
    return value


def _write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(values, f, indent=4, default=str)
        f.write("\n")


def _tsv_frame(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(
        [{column: _json_value(row.get(column, "")) for column in columns} for row in rows],
        columns=columns,
    )
    return frame.replace("", np.nan)


def _column_sidecar(
    columns: Iterable[str], descriptions: dict[str, str], units: dict[str, Any],
    first: dict[str, str],
) -> dict[str, dict[str, str]]:
    sidecar = {}
    for column in columns:
        info = {"Description": first.get(column) or descriptions.get(column)
                or "No description available."}
        if units.get(column) not in (None, "", "n/a"):
            info["Units"] = str(units[column])
        sidecar[column] = info
    return sidecar


def _write_probe_sidecars(
    source: Path, folder: Path, prefix: str, sidecar_prefix: str
) -> None:
    probe = snirf_probe(source)
    sources, detectors = probe["sources"], probe["detectors"]
    wavelengths = probe["wavelengths"]
    channels, channel_order = [], {}
    for measurement in probe["measurements"]:
        try:
            source_label = sources[int(measurement["sourceIndex"]) - 1]
            detector_label = detectors[int(measurement["detectorIndex"]) - 1]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        wavelength_index = int(measurement.get("wavelengthIndex", 0) or 0)
        wavelength = (
            float(wavelengths[wavelength_index - 1])
            if 0 < wavelength_index <= len(wavelengths) else "n/a"
        )
        label = _text(measurement.get("dataTypeLabel", "")).lower()
        channel_type = (
            "NIRSCWAMPLITUDE" if int(measurement.get("dataType", 1) or 1) == 1
            else _CHANNEL_TYPES.get(label, "MISC")
        )
        name = f"{source_label}{detector_label}"
        channel_order.setdefault(name, len(channel_order))
        channels.append({
            "name": name,
            "type": channel_type,
            "source": source_label,
            "detector": detector_label,
            "wavelength_nominal": wavelength,
            "units": _text(measurement.get("dataUnit", "")) or "n/a",
            "description": (
                "fNIRS Channel between Optodes Source index "
                f"{int(measurement['sourceIndex'])} to Detector Index "
                f"{int(measurement['detectorIndex'])}"
                + (f" at wavelength {wavelength:g}nm" if wavelength != "n/a" else "")
            ),
        })
    channels.sort(key=lambda row: (
        channel_order[row["name"]],
        row["wavelength_nominal"] if row["wavelength_nominal"] != "n/a" else 0,
    ))
    pd.DataFrame(channels, columns=[
        "name", "type", "source", "detector", "wavelength_nominal", "units", "description",
    ]).to_csv(folder / f"{prefix}_channels.tsv", sep="\t", index=False, na_rep="n/a")
    _write_json(folder / f"{prefix}_channels.json", {
        "Description": (
            "fNIRS channels defined by source-detector pairs and nominal wavelengths."
        )
    })
    optodes = []
    for kind, labels, positions in (
        ("source", sources, probe["source_positions"]),
        ("detector", detectors, probe["detector_positions"]),
    ):
        for index, label in enumerate(labels):
            position = positions[index] if index < len(positions) else []
            optodes.append({
                "name": label,
                "type": kind,
                "x": position[0] if len(position) > 0 else "n/a",
                "y": position[1] if len(position) > 1 else "n/a",
                "z": position[2] if len(position) > 2 else "n/a",
                "description": f"fNIRS {kind.capitalize()} Optode index {index + 1}",
            })
    pd.DataFrame(optodes, columns=["name", "type", "x", "y", "z", "description"]).to_csv(
        folder / f"{sidecar_prefix}_optodes.tsv", sep="\t", index=False, na_rep="n/a"
    )
    _write_json(folder / f"{sidecar_prefix}_optodes.json", {
        "Description": (
            "fNIRS source and detector optode positions in the coordinate "
            "system described by the accompanying coordsystem.json."
        )
    })
    _write_json(folder / f"{sidecar_prefix}_coordsystem.json", {
        "NIRSCoordinateSystem": "Other",
        "NIRSCoordinateUnits": "mm",
        "NIRSCoordinateSystemDescription": (
            "Coordinates are expressed in the recording's native optode "
            "coordinate frame. A standardized reference system is not inferred."
        ),
    })


def _metadata_columns(recordings: list[BidsExportRecording]) -> list[str]:
    return list(dict.fromkeys(
        key for recording in recordings for key in recording.demographics
        if key not in RECORDING_COLUMNS and not key.startswith("_")
        and key not in bids.BIDS_NIRS_JSON_FIELDS
    ))


def _varies_within_subject(
    column: str, recordings: list[BidsExportRecording]
) -> bool:
    values: dict[str, set[str]] = {}
    for recording in recordings:
        subject = _text(recording.demographics["subject"])
        values.setdefault(subject, set()).add(
            _text(_json_value(recording.demographics.get(column, "")))
        )
    return any(len(found) > 1 for found in values.values())


def _keep_unexported_participants(root: Path, staging: Path, remaining: set[Path]) -> None:
    """Keep rows for participants that still have data but were not exported."""
    existing_path, staged_path = root / "participants.tsv", staging / "participants.tsv"
    if not existing_path.exists() or not staged_path.exists():
        return
    existing = pd.read_csv(existing_path, sep="\t", keep_default_na=False, dtype=str)
    staged = pd.read_csv(staged_path, sep="\t", keep_default_na=False, dtype=str)
    if "participant_id" not in existing:
        return
    keep = existing[
        ~existing["participant_id"].isin(staged["participant_id"])
        & existing["participant_id"].map(
            lambda value: any(path.is_relative_to(root / str(value)) for path in remaining)
        )
    ]
    if keep.empty:
        return
    pd.concat([staged, keep], ignore_index=True).fillna("n/a").to_csv(
        staged_path, sep="\t", index=False, na_rep="n/a"
    )


def stage_bids_export(
    root: str | Path,
    recordings: list[BidsExportRecording],
    staging: str | Path,
    *,
    readme: dict,
    readme_include: dict[str, bool] | None = None,
    dataset_description: dict,
    units: dict[str, Any] | None = None,
    descriptions: dict[str, str] | None = None,
    overwrite: Iterable[Path] = (),
    delete: Iterable[Path] = (),
    extra_files: dict[str, str] | None = None,
    obsolete_extra_files: Iterable[str] = (),
) -> BidsExportPlan:
    """Write every sidecar into ``staging`` and work out the SNIRF file operations.

    All recordings are saved, including those marked ``exclude``. The exclusion
    flag is stored per recording in ``scans.tsv`` for use during analysis.
    ``obsolete_extra_files`` queues previously managed stimulus-rule JSON files
    for deletion as part of the same confirmed plan.

    Raises ``ValueError`` for duplicate targets or a size conflict that is not
    listed in ``overwrite`` (see :func:`find_snirf_conflicts`).
    """
    root, staging = Path(root), Path(staging)
    units, descriptions = dict(units or {}), dict(descriptions or {})
    overwrite = {Path(path).resolve() for path in overwrite}
    plan = BidsExportPlan(root=root, staging=staging)
    deleted = {Path(path).resolve() for path in delete}
    existing_snirf = {path.resolve() for path in bids_snirf_files(root)}
    if not deleted.issubset(existing_snirf):
        raise ValueError("Only existing BIDS SNIRF recordings can be deleted")
    if any(not path.is_relative_to(root.resolve()) for path in deleted):
        raise ValueError("Deletion must stay inside the BIDS folder")
    plan.deletions.extend(sorted(deleted))
    for name in obsolete_extra_files:
        relative = Path(name)
        target = root / relative
        if (
            relative.is_absolute() or ".." in relative.parts or relative.suffix != ".json"
            or not target.resolve().is_relative_to((root / "analysis/bids_import/stimulus_rules").resolve())
            or name in (extra_files or {})
        ):
            raise ValueError("Only obsolete stimulus rule JSON files may be removed.")
        if target.is_file():
            aliases = [
                root / staged_name for staged_name in (extra_files or {})
                if Path(staged_name).as_posix().casefold() == relative.as_posix().casefold()
                and _same_file(target, root / staged_name)
            ]
            if aliases:
                # Buffer case-only renames on case-insensitive filesystems.
                if target != aliases[0]:
                    plan.sidecar_moves.append((target, aliases[0]))
            else:
                plan.deletions.append(target)
    targets: dict[Path, BidsExportRecording] = {}
    for recording in recordings:
        target = bids_target(root, recording.demographics)
        if target in targets:
            raise ValueError(f"More than one recording maps to {target.relative_to(root)}")
        targets[target] = recording

    vacated = _moving_sources(root, recordings) | deleted
    remaining = (existing_snirf - vacated) | {path.resolve() for path in targets}
    for target, recording in targets.items():
        source = Path(recording.source)
        if source.resolve() in deleted:
            raise ValueError(f"{source} cannot be both exported and deleted")
        if source.resolve() in vacated:
            if target.exists() and target.resolve() not in vacated:
                raise ValueError(f"Cannot rename onto existing recording {target}")
            plan.moves.append((source, target))
        elif not target.exists() or target.resolve() in vacated:
            plan.copies.append((source, target))
        elif _same_file(source, target):
            continue
        elif source.stat().st_size != target.stat().st_size:
            if target.resolve() not in overwrite:
                raise ValueError(
                    f"{target.relative_to(root)} differs from {source.name}; "
                    "choose to overwrite or rename the existing file"
                )
            plan.copies.append((source, target))
            plan.overwrites.append(target)

    include = readme_include or {}
    bids.write_bids_readme(staging, {
        key: value for key, value in readme.items() if include.get(key, True)
    })
    description = dict(dataset_description)
    stimulus_presentation = description.pop(
        "StimulusPresentation", {"SoftwareName": "unknown"}
    )
    bids.write_bids_dataset_description(staging, description)
    for relative_name, content in (extra_files or {}).items():
        relative = Path(relative_name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Staged file path must stay inside the BIDS folder: {relative_name}")
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    event_descriptions = {
        key.removeprefix("event:"): value for key, value in descriptions.items()
        if key.startswith("event:")
    }

    columns = _metadata_columns(list(targets.values()))
    scan_columns = ["exclude", *[
        column for column in columns
        if _varies_within_subject(column, list(targets.values()))
    ]]
    participant_columns = [column for column in columns if column not in scan_columns]
    participants: dict[str, dict[str, Any]] = {}
    scans: dict[Path, list[dict[str, Any]]] = {}
    for target, recording in targets.items():
        demographics = recording.demographics
        subject = bids._bids_label(_text(demographics["subject"]))
        session = bids._bids_label(_text(demographics["session"]))
        participants.setdefault(subject, {
            "subject": subject,
            **{column: demographics.get(column, "") for column in participant_columns},
        })
        folder = staging / target.parent.relative_to(root)
        folder.mkdir(parents=True, exist_ok=True)
        prefix = target.name.removesuffix("_nirs.snirf")
        sidecar_prefix = f"sub-{subject}_ses-{session}"
        scans.setdefault(folder / f"{sidecar_prefix}_scans.tsv", []).append({
            "filename": target.name,
            **{column: demographics.get(column, "") for column in scan_columns},
            "exclude": is_excluded(demographics.get("exclude")),
        })
        events = (
            snirf_events(recording.source) if recording.events is None
            else pd.DataFrame(recording.events)
        )
        if events.empty and "onset" not in events:
            events = pd.DataFrame(columns=["onset", "duration", "value", "trial_type"])
        bids.write_bids_stim(
            events, folder / f"{prefix}_events.tsv",
            stimulus_presentation=stimulus_presentation,
            event_descriptions=event_descriptions,
        )
        nirs_json = {"TaskName": _text(demographics["task"])}
        nirs_json.update({
            key: _json_value(value) for key, value in demographics.items()
            if key in bids.BIDS_NIRS_JSON_FIELDS and key != "TaskName"
            and _text(value) != ""
        })
        _write_json(folder / f"{prefix}_nirs.json", nirs_json)
        _write_probe_sidecars(Path(recording.source), folder, prefix, sidecar_prefix)

    participant_rows = list(participants.values())
    bids.save_bids_demographics(
        _tsv_frame(participant_rows, ["subject", *participant_columns]),
        staging, bids_descriptions=descriptions,
    )
    _write_json(staging / "participants.json", _column_sidecar(
        ["participant_id", *participant_columns], descriptions, units,
        {"participant_id": "Unique BIDS participant identifier."},
    ))
    _keep_unexported_participants(root, staging, remaining)
    for path, rows in scans.items():
        _tsv_frame(rows, ["filename", *scan_columns]).to_csv(
            path, sep="\t", index=False, na_rep="n/a"
        )
        _write_json(path.with_suffix(".json"), _column_sidecar(
            ["filename", *scan_columns], descriptions, units,
            {
                "filename": "Recording file relative to this session folder.",
                "exclude": (
                    "Exclude this recording from analysis, not from BIDS storage."
                ),
            },
        ))

    for source, target in plan.moves:
        old_prefix = re.sub(r"_f?nirs\.snirf$", "", source.name)
        new_prefix = target.name.removesuffix("_nirs.snirf")
        for sidecar in _recording_sidecars(source):
            destination = target.parent / sidecar.name.replace(old_prefix, new_prefix, 1)
            plan.sidecar_moves.append((sidecar, destination))
    for source in deleted:
        plan.deletions.extend(_recording_sidecars(source))
    affected = {
        folder for source in vacated
        for folder in bids._bids_ancestor_folders(source.parent, root.resolve())
        if folder != root.resolve()
    }
    for folder in affected:
        for scans_file in folder.glob("*_scans.tsv"):
            relative = scans_file.relative_to(root.resolve())
            staged = staging / relative
            old = pd.read_csv(scans_file, sep="\t", keep_default_na=False)
            if "filename" not in old:
                raise ValueError(f"{scans_file} has no filename column")
            keep = old[old["filename"].map(
                lambda name, parent=folder: (parent / str(name)).resolve() not in vacated
            )]
            if staged.exists():
                current = pd.read_csv(staged, sep="\t", keep_default_na=False)
                keep = keep[~keep["filename"].isin(current["filename"])]
                pd.concat([current, keep], ignore_index=True).fillna("n/a").to_csv(
                    staged, sep="\t", index=False
                )
            elif not keep.empty:
                staged.parent.mkdir(parents=True, exist_ok=True)
                keep.to_csv(staged, sep="\t", index=False)
            else:
                plan.deletions.append(scans_file)
                if scans_file.with_suffix(".json").exists():
                    plan.deletions.append(scans_file.with_suffix(".json"))
        if not any(path.is_relative_to(folder) for path in remaining):
            for suffix in ("_optodes.tsv", "_optodes.json", "_coordsystem.json"):
                plan.deletions.extend(folder.glob(f"*{suffix}"))
    plan.deletions = sorted(set(plan.deletions))
    for staged in sorted(path for path in staging.rglob("*") if path.is_file()):
        relative = staged.relative_to(staging)
        existing = root / relative
        if not existing.exists():
            plan.created.append(relative)
        elif existing.read_bytes() != staged.read_bytes():
            plan.changed.append(relative)
    return plan


def _recording_sidecars(snirf_file: Path) -> list[Path]:
    prefix = re.sub(r"_f?nirs\.snirf$", "", snirf_file.name)
    return [
        path for path in snirf_file.parent.glob(f"{prefix}_*")
        if path != snirf_file and path.is_file()
    ]


def apply_bids_export(plan: BidsExportPlan) -> None:
    """Apply a confirmed plan; intermediate paths allow filename swaps safely."""
    relocations = [*plan.moves, *plan.sidecar_moves]
    buffered = []
    try:
        for index, (source, target) in enumerate(relocations):
            # Keep raw-file backups outside disposable staging if applying fails.
            scratch = source.parent / f".bids-move-{uuid4().hex}-{index}"
            source.rename(scratch)
            buffered.append((scratch, target))
    except OSError:
        for (scratch, _), (source, _) in zip(buffered, relocations):
            scratch.rename(source)
        raise
    for path in plan.deletions:
        path.unlink()
    for scratch, target in buffered:
        target.parent.mkdir(parents=True, exist_ok=True)
        scratch.rename(target)
    for source, target in plan.copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for relative in [*plan.created, *plan.changed]:
        target = plan.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan.staging / relative, target)
    affected = {source.parent for source, _ in relocations}
    affected.update(path.parent for path in plan.deletions)
    for folder in sorted(affected, key=lambda path: len(path.parts), reverse=True):
        while folder.resolve() != plan.root.resolve() and folder.is_dir():
            if any(folder.iterdir()):
                break
            folder.rmdir()
            folder = folder.parent
    subject_roots = {
        plan.root / source.relative_to(plan.root).parts[0]
        for source in plan.deletions
        if source.is_relative_to(plan.root)
        and source.relative_to(plan.root).parts
        and source.relative_to(plan.root).parts[0].startswith("sub-")
    }
    for subject_root in subject_roots:
        if not subject_root.is_dir():
            continue
        folders = sorted(
            (path for path in subject_root.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts),
            reverse=True,
        )
        for folder in [*folders, subject_root]:
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
