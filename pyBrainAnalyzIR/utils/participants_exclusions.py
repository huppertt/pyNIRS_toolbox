"""Selectors and reasons for recordings excluded from participant analyses."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pyBrainAnalyzIR.io.bids_metadata import is_excluded

EXCLUSIONS_FILE = "participants_exclusions.json"
ENTITY_FIELDS = ("subject", "session", "task", "run")
ENTITY_PREFIXES = {
    "subject": "sub-", "session": "ses-", "task": "task-", "run": "run-",
}


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _entity_value(field: str, value: Any) -> str:
    text = _text(value)
    prefix = ENTITY_PREFIXES[field]
    return text[len(prefix):] if text.startswith(prefix) else text


def validate(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ValueError("participants_exclusions.json must contain a JSON array.")
    exclusions = []
    for index, item in enumerate(value, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Exclusion {index} must be a JSON object.")
        unknown = set(item) - {*ENTITY_FIELDS, "reason"}
        if unknown:
            raise ValueError(f"Exclusion {index} has unsupported field(s): {', '.join(sorted(unknown))}.")
        selector = {}
        for field in ENTITY_FIELDS:
            if field in item:
                text = item[field]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Exclusion {index}: {field} must be a nonempty string.")
                selector[field] = text.strip()
        if not selector:
            raise ValueError(f"Exclusion {index} must specify at least one BIDS entity.")
        reason = item.get("reason", "")
        if not isinstance(reason, str):
            raise ValueError(f"Exclusion {index}: reason must be a string.")
        exclusions.append({**selector, "reason": reason})
    return exclusions


def loads(text: str) -> list[dict[str, str]]:
    try:
        return validate(json.loads(text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid participants_exclusions.json: {exc}") from exc


def load(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    return loads(path.read_text(encoding="utf-8"))


def dumps(exclusions: list[dict[str, str]]) -> str:
    return json.dumps(validate(exclusions), indent=2, ensure_ascii=False) + "\n"


def matches(exclusion: dict[str, str], demographics: dict[str, Any]) -> bool:
    return all(_entity_value(field, demographics.get(field)) == _entity_value(field, value)
               for field, value in exclusion.items() if field in ENTITY_FIELDS)


def selector_for(demographics: dict[str, Any]) -> dict[str, str]:
    selector = {
        field: _entity_value(field, demographics.get(field)) for field in ENTITY_FIELDS
    }
    if any(not value for value in selector.values()):
        raise ValueError("Subject, session, task, and run are required for an exact exclusion.")
    return selector


def exact_for(demographics: dict[str, Any], exclusions: list[dict[str, str]]) -> dict[str, str] | None:
    selector = selector_for(demographics)
    return next((
        exclusion for exclusion in exclusions
        if all(_entity_value(field, exclusion.get(field)) == value
               for field, value in selector.items())
    ), None)


def apply_to_rows(
    rows: list[dict[str, Any]], exclusions: list[dict[str, str]],
    demographics_key: str,
) -> None:
    for row in rows:
        demographics = row.get(demographics_key, {})
        if any(matches(exclusion, demographics) for exclusion in exclusions):
            demographics["exclude"] = True


def include_flagged_recordings(
    recordings: list[Any], exclusions: list[dict[str, str]],
) -> list[dict[str, str]]:
    result = [dict(exclusion) for exclusion in exclusions]
    for recording in recordings:
        demographics = recording.demographics
        if not is_excluded(demographics.get("exclude")):
            continue
        selector = selector_for(demographics)
        if exact_for(demographics, result) is None:
            result.append({**selector, "reason": ""})
    return result
