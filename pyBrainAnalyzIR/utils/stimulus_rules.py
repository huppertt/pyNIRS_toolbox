"""Task-specific stimulus rule groups, evaluated without modifying source events."""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import math
from typing import Any

from pyBrainAnalyzIR.utils import stimulus_alignment as alignment

SCAN_BOUNDARY_MARKS = ("Start of Scan", "End of Scan")


@dataclass(frozen=True)
class Condition:
    names: tuple[str, ...] = ()
    kind: str = "count"
    operator: str = "any"
    value: float = 0
    upper: float | None = None
    join: str = "AND"
    group_id: str = ""


@dataclass(frozen=True)
class AlignmentRule:
    method: str
    event_types: tuple[str, ...]
    bandwidth: float
    template: tuple[alignment.TemplateEvent, ...] = ()
    references: tuple[alignment.AlignmentReference, ...] = ()
    absolute: bool = False


@dataclass(frozen=True)
class AlignmentMarkRule:
    name: str
    time: float


@dataclass(frozen=True)
class EventFromMarkRule:
    mark: str
    name: str
    duration: float
    selection: str = "nearest"
    minimum: float = 45.0
    maximum: float = 90.0
    event_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class TimePoint:
    kind: str = "event"
    selection: str = "first"
    event_type: str = ""
    mark: str = ""
    edge: str = "onset"


@dataclass(frozen=True)
class OffsetEventRule:
    name: str
    point: TimePoint
    onsets: tuple[float, ...]
    durations: tuple[float, ...]


@dataclass(frozen=True)
class BookendEventRule:
    name: str
    start: TimePoint
    end: TimePoint
    repeats: int = 1
    minimum: float = 0.0
    maximum: float | None = None


@dataclass(frozen=True)
class RenameEventRule:
    old_name: str
    new_name: str


@dataclass(frozen=True)
class RemoveEventsRule:
    name: str


@dataclass(frozen=True)
class RemoveShortGapsRule:
    name: str
    minimum: float
    maximum_gap: float | None = None


EventEditRule = RenameEventRule | RemoveEventsRule | RemoveShortGapsRule
StimulusRule = (
    AlignmentRule | AlignmentMarkRule | EventFromMarkRule
    | OffsetEventRule | BookendEventRule | EventEditRule
)


@dataclass
class RuleGroup:
    entry: list[Condition] = field(default_factory=list)
    rules: list[StimulusRule] = field(default_factory=list)
    verify: list[Condition] = field(default_factory=list)
    identifier: str = ""
    kind: str = "rules"
    verify_outcome: str = "pass"


@dataclass
class Result:
    status: str
    group: int | None = None
    offset: float = 0.0
    scale: float = 1.0
    aligned: bool = False
    message: str = ""
    events: list[dict[str, Any]] | None = None
    group_statuses: dict[str, str] = field(default_factory=dict)
    group_messages: dict[str, str] = field(default_factory=dict)
    alignment_marks: dict[str, float] = field(default_factory=dict)
    validated: bool = False


def _validate_point(point: TimePoint) -> None:
    if point.edge not in {"onset", "end"}:
        raise ValueError("Choose event onset or end.")
    if point.kind not in {"alignment", "event", "relative"}:
        raise ValueError("Unknown time-point source.")
    if point.kind in {"alignment", "relative"} and not point.mark.strip():
        raise ValueError("Choose an alignment mark.")
    if point.kind == "event" and point.selection not in {"first", "last"}:
        raise ValueError("Choose the first or last event.")
    if point.kind == "relative" and point.selection not in {"nearest", "after", "before"}:
        raise ValueError("Choose closest, closest after, or closest before the alignment mark.")


def validate_event_rule(rule: OffsetEventRule | BookendEventRule | EventEditRule) -> None:
    if isinstance(rule, RenameEventRule):
        if not rule.old_name.strip() or not rule.new_name.strip():
            raise ValueError("Choose an existing event name and enter a new name.")
        return
    if not rule.name.strip():
        raise ValueError("Enter an output stimulus name.")
    if isinstance(rule, RemoveEventsRule):
        return
    if isinstance(rule, RemoveShortGapsRule):
        if not math.isfinite(rule.minimum) or rule.minimum < 0:
            raise ValueError("Minimum duration must be finite and nonnegative.")
        if rule.maximum_gap is not None and (
            not math.isfinite(rule.maximum_gap) or rule.maximum_gap < 0
        ):
            raise ValueError("Maximum gap must be finite and nonnegative, or blank for no limit.")
        return
    if isinstance(rule, OffsetEventRule):
        _validate_point(rule.point)
        if not rule.onsets or not all(math.isfinite(value) for value in rule.onsets):
            raise ValueError("Enter one or more finite onsets.")
        if len(rule.durations) not in {1, len(rule.onsets)}:
            raise ValueError("Provide one duration or one duration for each onset.")
        if not all(math.isfinite(value) and value >= 0 for value in rule.durations):
            raise ValueError("Durations must be finite and nonnegative.")
    else:
        _validate_point(rule.start)
        _validate_point(rule.end)
        if isinstance(rule.repeats, bool) or not isinstance(rule.repeats, int) or rule.repeats < 1:
            raise ValueError("Repeats must be a positive whole number.")
        if not math.isfinite(rule.minimum) or rule.minimum < 0:
            raise ValueError("Minimum duration must be finite and nonnegative.")
        if rule.maximum is not None and (
            not math.isfinite(rule.maximum) or rule.maximum < rule.minimum
        ):
            raise ValueError("Maximum duration must be finite and at least the minimum.")


def edit_events(events: list[dict[str, Any]], rule: EventEditRule) -> list[dict[str, Any]]:
    """Edit a working event table, preserving unselected events and extra columns."""
    if isinstance(rule, RenameEventRule):
        for event in events:
            if str(event.get("trial_type", "")) == rule.old_name:
                event["trial_type"] = rule.new_name
        return events
    if isinstance(rule, RemoveEventsRule):
        return [event for event in events if str(event.get("trial_type", "")) != rule.name]
    blocks = []
    for index, event in enumerate(events):
        if str(event.get("trial_type", "")) != rule.name:
            continue
        try:
            onset = float(event["onset"])
            duration = float(event.get("duration", 0))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Event '{rule.name}' contains an invalid onset or duration.") from None
        if not math.isfinite(onset) or not math.isfinite(duration) or duration < 0 \
                or not math.isfinite(onset + duration):
            raise ValueError(f"Event '{rule.name}' needs finite times and a nonnegative duration.")
        blocks.append((onset, duration, index))
    removed = set()
    current = None
    for onset, duration, index in sorted(blocks):
        if current is not None:
            start, length, kept = current
            gap = onset - (start + length)
            if length < rule.minimum and gap >= 0 and (
                rule.maximum_gap is None or gap <= rule.maximum_gap
            ):
                length = onset + duration - start
                events[kept]["duration"] = length
                current = (start, length, kept)
                removed.add(index)
                continue
        current = (onset, duration, index)
    return [event for index, event in enumerate(events) if index not in removed]


def resolve_time_point(
    events: list[dict[str, Any]], point: TimePoint, anchors: dict[str, float],
    *, after: float | None = None, minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    """Select an onset or end, applying chronological and inclusive duration bounds."""
    anchor = 0.0
    if point.kind in {"alignment", "relative"}:
        position = anchors.get(point.mark)
        if position is None or not math.isfinite(position):
            raise ValueError(f"No alignment mark '{point.mark}' for this recording.")
        anchor = position
    if point.kind == "alignment":
        candidates = [anchor]
    else:
        candidates = []
        for event in events:
            if point.event_type and str(event.get("trial_type", "")) != point.event_type:
                continue
            try:
                onset = float(event["onset"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("Source event contains an invalid onset.") from None
            if not math.isfinite(onset):
                raise ValueError("Source event contains a nonfinite onset.")
            if point.edge == "end":
                try:
                    duration = float(event.get("duration", 0))
                except (TypeError, ValueError):
                    raise ValueError("Source event contains an invalid duration.") from None
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError("Source event duration must be finite and nonnegative.")
                onset += duration
                if not math.isfinite(onset):
                    raise ValueError("Source event contains a nonfinite end time.")
            if point.kind == "relative":
                if point.selection == "after" and onset <= anchor:
                    continue
                if point.selection == "before" and onset >= anchor:
                    continue
            candidates.append(onset)
    candidates = [
        value for value in candidates
        if (after is None or value > after)
        and (minimum is None or value >= minimum)
        and (maximum is None or value <= maximum)
    ]
    if not candidates:
        return None
    if point.kind == "relative":
        return min(candidates, key=lambda value: (abs(value - anchor), value))
    return max(candidates) if point.selection == "last" else min(candidates)


def define_events(
    events: list[dict[str, Any]], rule: OffsetEventRule | BookendEventRule,
    anchors: dict[str, float],
) -> list[dict[str, Any]]:
    """Generate events from a snapshot so a rule cannot match its own new events."""
    def event(onset: float, duration: float) -> dict[str, Any]:
        if not math.isfinite(onset) or not math.isfinite(onset + duration):
            raise ValueError("Generated event onset and offset must be finite.")
        return {"trial_type": rule.name, "onset": onset, "duration": duration, "value": 1.0}

    if isinstance(rule, OffsetEventRule):
        origin = resolve_time_point(events, rule.point, anchors)
        if origin is None:
            raise ValueError("No event matches the offset time point.")
        durations = rule.durations * len(rule.onsets) if len(rule.durations) == 1 else rule.durations
        return [event(origin + onset, duration) for onset, duration in zip(rule.onsets, durations)]
    generated = []
    previous_end = None
    while len(generated) < rule.repeats:
        start = resolve_time_point(events, rule.start, anchors, after=previous_end)
        if start is None:
            break
        end = resolve_time_point(
            events, rule.end, anchors, after=start, minimum=start + rule.minimum,
            maximum=None if rule.maximum is None else start + rule.maximum,
        )
        if end is None:
            previous_end = start
            continue
        generated.append(event(start, end - start))
        previous_end = end
    return generated


def event_from_mark(
    events: list[dict[str, Any]], rule: EventFromMarkRule, position: float,
) -> dict[str, Any]:
    """Create a new event on the recording timeline; ties select the earlier onset."""
    candidates = []
    for event in events:
        if rule.event_types and str(event.get("trial_type", "")) not in rule.event_types:
            continue
        try:
            onset = float(event["onset"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(onset):
            candidates.append(onset)
    if rule.selection == "first_in_window":
        candidates = [
            onset for onset in candidates
            if position + rule.minimum <= onset <= position + rule.maximum
        ]
    if not candidates:
        raise ValueError(f"No event matches alignment mark '{rule.mark}'.")
    onset = (
        min(candidates, key=lambda value: (abs(value - position), value))
        if rule.selection == "nearest" else min(candidates)
    )
    return {"trial_type": rule.name, "onset": onset, "duration": rule.duration, "value": 1.0}


def _condition(
    events: list[dict[str, Any]], condition: Condition, group_statuses: dict[str, str],
) -> bool:
    if condition.join not in {"AND", "OR"}:
        raise ValueError(f"Unknown condition connector: {condition.join}")
    if condition.kind == "group_status":
        if not condition.group_id or condition.operator not in {"passed", "failed"}:
            raise ValueError("Choose a previous rule group and passed or failed.")
        return group_statuses.get(condition.group_id) == condition.operator
    if not condition.names or any(not name for name in condition.names):
        raise ValueError("Enter at least one event name.")
    if condition.kind == "count":
        if condition.operator not in {"any", "none", "exactly", "less", "more", "at_least", "at_most"}:
            raise ValueError(f"Unknown count comparison: {condition.operator}")
        if not math.isfinite(condition.value) or condition.value < 0 or not float(condition.value).is_integer():
            raise ValueError("Event counts must be nonnegative whole numbers.")

        def count_matches(count: int) -> bool:
            return {
                "any": count > 0,
                "none": count == 0,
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


def matches(
    events: list[dict[str, Any]], conditions: list[Condition],
    *, group_statuses: dict[str, str] | None = None,
) -> bool:
    """Evaluate conditions left to right; all named events must satisfy each test."""
    result = True
    for index, condition in enumerate(conditions):
        current = _condition(events, condition, group_statuses or {})
        if index == 0:
            result = current
        elif condition.join == "AND":
            result = result and current
        else:
            result = result or current
    return result


def apply_groups(  # pylint: disable=too-many-nested-blocks
    recordings: list[tuple[str, list[dict[str, Any]]]], groups: list[RuleGroup],
    *, alignment_marks: dict[str, dict[str, float]] | None = None,
) -> list[Result]:
    """Run every group on committed events; roll back only the failing group's edits."""
    identifiers = [group.identifier or str(index + 1) for index, group in enumerate(groups)]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Stimulus rule group identifiers must be unique.")
    for group_index, group in enumerate(groups):
        if group.kind not in {"rules", "alignment"}:
            raise ValueError("Unknown stimulus group kind.")
        if group.verify_outcome not in {"pass", "fail", "validated"}:
            raise ValueError("Group outcome must be pass, fail, or validated.")
        for condition in group.entry:
            if condition.kind == "group_status" and condition.group_id not in identifiers[:group_index]:
                raise ValueError("Entry conditions must reference an existing previous rule group.")
        if any(condition.kind == "group_status" for condition in group.verify):
            raise ValueError("Previous-group conditions are supported in entry logic only.")
        matches([], group.entry)
        matches([], group.verify)
        for rule in group.rules:
            if isinstance(rule, AlignmentMarkRule):
                if not rule.name.strip() or rule.name in SCAN_BOUNDARY_MARKS:
                    raise ValueError("Choose a nonempty, non-reserved alignment mark name.")
                if not math.isfinite(rule.time):
                    raise ValueError("Alignment mark time must be finite.")
            if isinstance(rule, AlignmentRule):
                if rule.method not in alignment.ALIGNMENT_METHODS:
                    raise ValueError("Unknown alignment method.")
                if not math.isfinite(rule.bandwidth) or rule.bandwidth <= 0:
                    raise ValueError("Alignment bandwidth must be finite and positive.")
                if not isinstance(rule.absolute, bool):
                    raise ValueError("Alignment absolute flag must be boolean.")
                if rule.method == "template" or (rule.method == "xcorr" and rule.absolute):
                    if not rule.template:
                        raise ValueError("Alignment requires a saved template.")
                for event in rule.template:
                    if not event.name or not all(math.isfinite(value) for value in
                                                 (event.onset, event.duration, event.onset + event.duration)) \
                            or event.duration < 0:
                        raise ValueError("Alignment template needs named, finite event marks.")
                signatures = set()
                for reference in rule.references:
                    if not reference.signature or reference.signature in signatures:
                        raise ValueError("Frozen alignment references need unique signatures.")
                    signatures.add(reference.signature)
                    if not math.isfinite(reference.offset) or not math.isfinite(reference.scale) \
                            or reference.scale <= 0:
                        raise ValueError("Frozen alignment transforms must be finite with positive scale.")
            if isinstance(rule, (OffsetEventRule, BookendEventRule, RenameEventRule,
                                 RemoveEventsRule, RemoveShortGapsRule)):
                validate_event_rule(rule)
            if isinstance(rule, EventFromMarkRule):
                if not rule.mark.strip() or not rule.name.strip():
                    raise ValueError("Choose an alignment mark and enter an output event name.")
                if not math.isfinite(rule.duration) or rule.duration < 0:
                    raise ValueError("Event duration must be finite and nonnegative.")
                if rule.selection not in {"nearest", "first_in_window"}:
                    raise ValueError("Unknown event selection method.")
                if rule.selection == "first_in_window" and (
                    not math.isfinite(rule.minimum) or not math.isfinite(rule.maximum)
                    or rule.minimum > rule.maximum
                ):
                    raise ValueError("Enter a finite time window with minimum <= maximum.")
    results = [
        Result("unmatched", events=copy.deepcopy(events), alignment_marks={
            name: positions[key] for name, positions in (alignment_marks or {}).items()
            if key in positions
        })
        for key, events in recordings
    ]
    for group_index, group in enumerate(groups):
        identifier = identifiers[group_index]
        candidates = []
        working = {}
        attempts = {}
        for i, result in enumerate(results):
            if result.validated:
                continue
            committed = result.events if result.events is not None else recordings[i][1]
            if not matches(committed, group.entry, group_statuses=result.group_statuses):
                result.group_statuses[identifier] = "skipped"
                continue
            candidates.append(i)
            working[i] = copy.deepcopy(committed)
            attempts[i] = Result(
                "attempted", group=group_index, offset=result.offset,
                scale=result.scale, aligned=result.aligned,
                alignment_marks=dict(result.alignment_marks),
            )
        for rule in group.rules:
            if isinstance(rule, AlignmentMarkRule):
                for i in candidates:
                    attempt = attempts[i]
                    if attempt.message:
                        continue
                    if not attempt.aligned:
                        attempt.message = "An alignment rule must run before adding alignment marks."
                        continue
                    position = rule.time * attempt.scale + attempt.offset
                    if not math.isfinite(position):
                        attempt.message = "Alignment mark position must be finite."
                        continue
                    attempt.alignment_marks[rule.name] = position
                continue
            if isinstance(rule, (RenameEventRule, RemoveEventsRule, RemoveShortGapsRule)):
                for i in candidates:
                    if attempts[i].message:
                        continue
                    try:
                        working[i] = edit_events(working[i], rule)
                    except ValueError as exc:
                        attempts[i].message = str(exc)
                continue
            if isinstance(rule, (OffsetEventRule, BookendEventRule)):
                for i in candidates:
                    if attempts[i].message:
                        continue
                    anchors = attempts[i].alignment_marks
                    try:
                        generated = define_events(working[i], rule, anchors)
                    except ValueError as exc:
                        attempts[i].message = str(exc)
                        continue
                    working[i].extend(generated)
                continue
            if isinstance(rule, EventFromMarkRule):
                for i in candidates:
                    if attempts[i].message:
                        continue
                    position = attempts[i].alignment_marks.get(rule.mark)
                    if position is None or not math.isfinite(position):
                        attempts[i].message = f"No alignment mark '{rule.mark}' for this recording."
                        continue
                    try:
                        new_event = event_from_mark(working[i], rule, position)
                    except ValueError as exc:
                        attempts[i].message = str(exc)
                        continue
                    working[i].append(new_event)
                continue
            if not isinstance(rule, AlignmentRule):
                raise ValueError(f"Unknown stimulus rule: {type(rule).__name__}")
            active = [i for i in candidates if not attempts[i].message]
            marks = []
            scan_starts = []
            for i in active:
                item = alignment.marks_from_events(recordings[i][0], working[i])
                previous = attempts[i]
                start = previous.alignment_marks.get("Start of Scan")
                if not rule.absolute:
                    item.onsets = (item.onsets - previous.offset) / previous.scale
                    if start is not None:
                        start = (start - previous.offset) / previous.scale
                marks.append(item)
                scan_starts.append(start)
            if rule.method == "xcorr" and rule.template:
                aligned = []
                references = {reference.signature: reference for reference in rule.references}
                for i, marks_item in zip(active, marks):
                    selected = alignment.marks_from_events(marks_item.label, [
                        {"onset": float(time), "trial_type": str(name)}
                        for time, name in zip(marks_item.onsets, marks_item.names)
                        if str(name) in rule.event_types
                    ])
                    reference = references.get(alignment.mark_signature(selected))
                    try:
                        if reference is not None:
                            item = alignment.AlignedMarks(
                                selected.label, (selected.onsets - reference.offset) / reference.scale,
                                selected.names, reference.offset, reference.scale,
                            )
                        else:
                            item = alignment.align_to_frozen_template(selected, rule.template, rule.bandwidth)
                    except ValueError as exc:
                        attempts[i].message = str(exc)
                        aligned.append(None)
                        continue
                    aligned.append(item)
            else:
                aligned = alignment.align_marks(
                    marks, rule.method, event_types=rule.event_types,
                    bandwidth=rule.bandwidth, template=rule.template,
                    scan_starts=scan_starts if rule.method == "scan_start" else None,
                )
            for i, item in zip(active, aligned):
                if item is None:
                    continue
                if rule.method not in {"none", "scan_start"} and not item.times.size:
                    attempts[i].message = "No selected alignment marks."
                elif rule.method == "scan_start" and "Start of Scan" not in attempts[i].alignment_marks:
                    attempts[i].message = "Start of Scan is unavailable for this recording."
                else:
                    # Rules compose as transforms while event data remains unchanged.
                    previous = attempts[i]
                    if rule.absolute:
                        previous.offset, previous.scale = item.offset, item.scale
                    else:
                        previous.offset += item.offset * previous.scale
                        previous.scale *= item.scale
                    previous.aligned = True
        for i in candidates:
            attempt = attempts[i]
            result = results[i]
            result.group = group_index
            condition_passed = not attempt.message and matches(working[i], group.verify)
            if condition_passed and group.verify_outcome != "fail":
                result.status = "verified"
                result.events = working[i]
                result.offset, result.scale, result.aligned = attempt.offset, attempt.scale, attempt.aligned
                result.alignment_marks = attempt.alignment_marks
                result.message = ""
                result.group_statuses[identifier] = "passed"
                if group.verify_outcome == "validated":
                    result.validated = True
            else:
                if result.status != "verified":
                    result.status = "failed"
                result.message = (
                    attempt.message
                    or ("Group outcome is Fail." if condition_passed else "Verification failed.")
                )
                result.group_statuses[identifier] = "failed"
                result.group_messages[identifier] = result.message
    return results
