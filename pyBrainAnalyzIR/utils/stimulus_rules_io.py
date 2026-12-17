"""Versioned stimulus recipes and their per-group JSON rule files."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from pyBrainAnalyzIR.utils import stimulus_rules as sr
from pyBrainAnalyzIR.utils.stimulus_alignment import AlignmentReference, TemplateEvent

MANIFEST = Path("analysis/bids_import/stimulus_rules.json")
_RULE_TYPES = {
    "offset": sr.OffsetEventRule, "bookends": sr.BookendEventRule,
    "rename": sr.RenameEventRule, "remove": sr.RemoveEventsRule,
    "short_gaps": sr.RemoveShortGapsRule, "alignment": sr.AlignmentRule,
    "event_from_mark": sr.EventFromMarkRule,
    "alignment_mark": sr.AlignmentMarkRule,
}


@dataclass
class SavedGroup:
    task: str
    name: str
    group: sr.RuleGroup


def validate_group_name(name: str) -> str:
    name = name.strip()
    if not name or name in {".", ".."} or name.endswith(".") or any(
        char in '<>:"/\\|?*' or ord(char) < 32 for char in name
    ):
        raise ValueError("Enter a nonempty group name without path separators or filename special characters.")
    return name


def _object(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def _list(value: Any) -> list:
    if not isinstance(value, list):
        raise ValueError("Expected a JSON array.")
    return value


def _string(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected a string.")
    return value


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Expected a finite number.")
    return float(value)


def _version(data: dict) -> None:
    if type(data.get("version")) is not int or data["version"] != 1:  # pylint: disable=unidiomatic-typecheck
        raise ValueError("Unsupported stimulus rules JSON version.")


def dumps(data: dict) -> str:
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def rules_to_dict(rules: list[sr.StimulusRule]) -> dict:
    encoded = []
    for rule in rules:
        kind = next((name for name, cls in _RULE_TYPES.items() if isinstance(rule, cls)), None)
        if kind is None:
            raise ValueError(f"Unknown stimulus rule: {type(rule).__name__}")
        fields = asdict(rule)
        for name in ("duration", "minimum", "maximum", "maximum_gap", "bandwidth", "time"):
            if name in fields and fields[name] is not None:
                fields[name] = float(fields[name])
        for name in ("onsets", "durations"):
            if name in fields:
                fields[name] = [float(value) for value in fields[name]]
        if "template" in fields:
            fields["template"] = [
                {**row, "onset": float(row["onset"]), "duration": float(row["duration"])}
                for row in fields["template"]
            ]
        if "references" in fields:
            fields["references"] = [
                {**row, "offset": float(row["offset"]), "scale": float(row["scale"])}
                for row in fields["references"]
            ]
        encoded.append({"type": kind, **fields})
    return json.loads(json.dumps({"version": 1, "rules": encoded}, allow_nan=False))


def rules_from_dict(value: Any) -> list[sr.StimulusRule]:
    data = _object(value)
    _version(data)
    rules = []
    try:
        for item in _list(data["rules"]):
            fields = dict(_object(item))
            kind = _string(fields.pop("type"))
            if kind not in _RULE_TYPES:
                raise ValueError(f"Unknown stimulus rule type: {kind}")
            for name in ("name", "old_name", "new_name", "mark", "selection", "method"):
                if name in fields:
                    fields[name] = _string(fields[name])
            for name in ("duration", "minimum", "maximum", "maximum_gap", "bandwidth", "time"):
                if name in fields and fields[name] is not None:
                    fields[name] = _number(fields[name])
            for name in ("onsets", "durations"):
                if name in fields:
                    fields[name] = tuple(_number(value) for value in _list(fields[name]))
            if "event_types" in fields:
                fields["event_types"] = tuple(_string(value) for value in _list(fields["event_types"]))
            for name in ("point", "start", "end"):
                if name in fields:
                    fields[name] = sr.TimePoint(**{
                        key: _string(value) for key, value in _object(fields[name]).items()
                    })
            if "template" in fields:
                fields["template"] = tuple(
                    TemplateEvent(_string(row["name"]), _number(row["onset"]), _number(row["duration"]))
                    for row in map(_object, _list(fields["template"]))
                )
            if "references" in fields:
                fields["references"] = tuple(
                    AlignmentReference(_string(row["signature"]), _number(row["offset"]),
                                       _number(row["scale"]))
                    for row in map(_object, _list(fields["references"]))
                )
            rule = _RULE_TYPES[kind](**fields)
            rules.append(rule)
        sr.apply_groups([], [sr.RuleGroup(rules=rules)])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid stimulus rule fields: {exc}") from exc
    return rules


def save_rules(path: str | Path, rules: list[sr.StimulusRule]) -> None:
    payload = rules_to_dict(rules)
    rules_from_dict(payload)
    Path(path).write_text(dumps(payload), encoding="utf-8")


def load_rules(path: str | Path) -> list[sr.StimulusRule]:
    return rules_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _relative(value: Any) -> str:
    text = _string(value)
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts or "\\" in text or ":" in text:
        raise ValueError("Stimulus recipe paths must be relative to the BIDS folder.")
    return path.as_posix()


def build_files(
    groups: list[SavedGroup], *, alignment_marks: dict, source_events: dict,
) -> dict[str, str]:
    manifest = {
        "version": 1, "groups": [], "alignment_marks": alignment_marks,
        "source_events": source_events,
    }
    files = {}
    seen = set()
    seen_paths = set()

    def conditions(rows: list[sr.Condition]) -> list[dict]:
        return [
            {**asdict(row), "value": float(row.value),
             "upper": None if row.upper is None else float(row.upper)}
            for row in rows
        ]
    for saved in groups:
        name = validate_group_name(saved.name)
        task = _string(saved.task)
        key = (task, name.casefold())
        if key in seen:
            raise ValueError(f"Duplicate rule group name for task '{task}': {name}")
        seen.add(key)
        relative = f"stimulus_rules/{quote(task, safe='') or '_no_task'}/{name}.json"
        if relative.casefold() in seen_paths:
            raise ValueError(f"Stimulus group filenames collide on a case-insensitive filesystem: {relative}")
        seen_paths.add(relative.casefold())
        files[(MANIFEST.parent / relative).as_posix()] = dumps(rules_to_dict(saved.group.rules))
        manifest["groups"].append({
            "task": task, "name": name, "id": saved.group.identifier,
            "entry": conditions(saved.group.entry),
            "validation": conditions(saved.group.verify),
            "rules_file": relative,
            "kind": saved.group.kind,
            "verify_outcome": saved.group.verify_outcome,
        })
    files[MANIFEST.as_posix()] = dumps(manifest)
    return files


def _conditions(rows: Any) -> list[sr.Condition]:
    result = []
    for row in _list(rows):
        fields = dict(_object(row))
        if "names" in fields:
            fields["names"] = tuple(_string(name) for name in _list(fields["names"]))
        for name in ("kind", "operator", "join", "group_id"):
            if name in fields:
                fields[name] = _string(fields[name])
        for name in ("value", "upper"):
            if name in fields and fields[name] is not None:
                fields[name] = _number(fields[name])
        try:
            result.append(sr.Condition(**fields))
        except TypeError as exc:
            raise ValueError(f"Invalid stimulus condition: {exc}") from exc
    return result


def decode_bundle(data: dict) -> list[SavedGroup]:
    _version(_object(data))
    result = []
    per_task: dict[str, list[sr.RuleGroup]] = {}
    seen_names = set()
    for row in map(_object, _list(data["groups"])):
        task = _string(row["task"])
        name = validate_group_name(_string(row["name"]))
        key = (task, name.casefold())
        if key in seen_names:
            raise ValueError(f"Duplicate stimulus group name: {name}")
        seen_names.add(key)
        identifier = _string(row["id"])
        if not identifier:
            raise ValueError("Saved stimulus groups need a stable identifier.")
        group = sr.RuleGroup(
            _conditions(row["entry"]), rules_from_dict(row["pipeline"]),
            _conditions(row["validation"]), identifier,
            _string(row.get("kind", "rules")),
            _string(row.get("verify_outcome", "pass")),
        )
        result.append(SavedGroup(task, name, group))
        per_task.setdefault(task, []).append(group)
    for groups in per_task.values():
        sr.apply_groups([], groups)
    for task, marks in _object(data.get("alignment_marks", {})).items():
        _string(task)
        for name, positions in _object(marks).items():
            _string(name)
            for path, position in _object(positions).items():
                _relative(path)
                _number(position)
    for path, events in _object(data.get("source_events", {})).items():
        _relative(path)
        for event in _list(events):
            _object(event)
    return result


def read_bundle(root: str | Path) -> dict | None:
    root = Path(root)
    path = root / MANIFEST
    if not path.exists():
        return None
    data = _object(json.loads(path.read_text(encoding="utf-8")))
    for row in map(_object, _list(data["groups"])):
        relative = _relative(row["rules_file"])
        group_file = path.parent / relative
        if not group_file.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError("Group rules file must stay inside analysis/bids_import.")
        row["pipeline"] = json.loads(group_file.read_text(encoding="utf-8"))
    decode_bundle(data)
    return data
