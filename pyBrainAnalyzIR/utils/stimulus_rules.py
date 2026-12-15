"""Task-specific stimulus rule groups, evaluated without modifying source events."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from pyBrainAnalyzIR.utils import stimulus_alignment as alignment


@dataclass(frozen=True)
class Condition:
    names: tuple[str, ...]
    kind: str = "count"
    operator: str = "any"
    value: float = 0
    upper: float | None = None
    join: str = "AND"


@dataclass(frozen=True)
class AlignmentRule:
    method: str
    event_types: tuple[str, ...]
    bandwidth: float
    template: tuple[alignment.TemplateEvent, ...] = ()


@dataclass
class RuleGroup:
    entry: list[Condition] = field(default_factory=list)
    rules: list[AlignmentRule] = field(default_factory=list)
    verify: list[Condition] = field(default_factory=list)


@dataclass
class Result:
    status: str
    group: int | None = None
    offset: float = 0.0
    scale: float = 1.0
    aligned: bool = False
    message: str = ""


def _condition(events: list[dict[str, Any]], condition: Condition) -> bool:
    if not condition.names or any(not name for name in condition.names):
        raise ValueError("Enter at least one event name.")
    if condition.join not in {"AND", "OR"}:
        raise ValueError(f"Unknown condition connector: {condition.join}")
    if condition.kind == "count":
        if condition.operator not in {"any", "exactly", "less", "more", "at_least", "at_most"}:
            raise ValueError(f"Unknown count comparison: {condition.operator}")
        if not math.isfinite(condition.value) or condition.value < 0 or not float(condition.value).is_integer():
            raise ValueError("Event counts must be nonnegative whole numbers.")
        def count_matches(count: int) -> bool:
            return {
                "any": count > 0,
                "exactly": count == condition.value,
                "less": count < condition.value,
                "more": count > condition.value,
                "at_least": count >= condition.value,
                "at_most": count <= condition.value,
            }[condition.operator]
        return all(count_matches(sum(str(e.get("trial_type", "")) == name for e in events))
                   for name in condition.names)
    if condition.kind != "duration" or condition.operator not in {"exactly", "between"}:
        raise ValueError("Unknown duration comparison.")
    if not math.isfinite(condition.value) or condition.value < 0:
        raise ValueError("Duration must be a finite nonnegative number.")
    if condition.operator == "between" and (
        condition.upper is None or not math.isfinite(condition.upper)
        or condition.upper < condition.value
    ):
        raise ValueError("Enter a duration range with the upper limit at least the lower limit.")
    for name in condition.names:
        matching = [e for e in events if str(e.get("trial_type", "")) == name]
        if not matching:
            return False
        for event in matching:
            try:
                duration = float(event.get("duration", ""))
            except (TypeError, ValueError):
                return False
            if not math.isfinite(duration):
                return False
            if condition.operator == "exactly":
                if not math.isclose(duration, condition.value, rel_tol=0, abs_tol=1e-6):
                    return False
            elif not condition.value <= duration <= condition.upper:
                return False
    return True


def matches(events: list[dict[str, Any]], conditions: list[Condition]) -> bool:
    """Evaluate conditions left to right; all named events must satisfy each test."""
    result = True
    for index, condition in enumerate(conditions):
        current = _condition(events, condition)
        if index == 0:
            result = current
        elif condition.join == "AND":
            result = result and current
        else:
            result = result or current
    return result


def apply_groups(
    recordings: list[tuple[str, list[dict[str, Any]]]], groups: list[RuleGroup],
) -> list[Result]:
    """Try groups in order; a failed attempt never carries its changes forward."""
    for group in groups:
        matches([], group.entry)
        matches([], group.verify)
    results = [Result("unmatched") for _ in recordings]
    for group_index, group in enumerate(groups):
        candidates = [
            i for i, (_, events) in enumerate(recordings)
            if results[i].status != "verified" and matches(events, group.entry)
        ]
        attempts = {i: Result("attempted", group=group_index) for i in candidates}
        for rule in group.rules:
            if not isinstance(rule, AlignmentRule):
                raise ValueError(f"Unknown stimulus rule: {type(rule).__name__}")
            active = [i for i in candidates if not attempts[i].message]
            marks = []
            for i in active:
                item = alignment.marks_from_events(recordings[i][0], recordings[i][1])
                previous = attempts[i]
                item.onsets = (item.onsets - previous.offset) / previous.scale
                marks.append(item)
            aligned = alignment.align_marks(
                marks, rule.method, event_types=rule.event_types,
                bandwidth=rule.bandwidth, template=rule.template,
            )
            for i, item in zip(active, aligned):
                if rule.method != "none" and not item.times.size:
                    attempts[i].message = "No selected alignment marks."
                else:
                    # Rules compose as transforms while event data remains unchanged.
                    previous = attempts[i]
                    previous.offset += item.offset * previous.scale
                    previous.scale *= item.scale
                    previous.aligned = True
        for i in candidates:
            attempt = attempts[i]
            if not attempt.message and matches(recordings[i][1], group.verify):
                attempt.status = "verified"
                results[i] = attempt
            else:
                results[i] = Result("failed", group=group_index,
                                    message=attempt.message or "Verification failed.")
    return results
