"""Align stimulus event marks across recordings and summarise where they cluster.

This is the first building block of the stimulus-editing framework. It works on
event onsets only (no signal data), so marks can be compared across every file
of a task to spot missing, extra or shifted marks before rules repair them.

Alignment methods (``ALIGNMENT_METHODS``):

``none``    raw recording time.
``first``   shift each file so its first mark is at 0 s.
``last``    shift each file so its last mark is at 0 s.
``xcorr``   shift each file to best match the other files, using a
            cross-correlation of the smoothed mark trains of each event type.
            Robust to a few missing or extra marks (e.g. a missed first mark).
``dilate``  map the first mark to 0 and the last mark to 1 (time dilation).
``template`` shift to the onset and offset marks of a template, ignoring names.

Example::

    marks = [marks_from_events(name, events) for name, events in files.items()]
    aligned = align_marks(marks, "xcorr", bandwidth=1.0)
    grid, density = mark_density(aligned, bandwidth=1.0)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

ALIGNMENT_METHODS = {
    "none": "None (recording time)",
    "scan_start": "Start of Scan",
    "first": "First mark",
    "last": "Last mark",
    "xcorr": "All marks (cross-correlation)",
    "dilate": "First and last marks (time dilation)",
    "template": "Align from table",
}


@dataclass
class MarkSet:
    """Event marks of one recording: onset times (s) and event names."""

    label: str
    onsets: np.ndarray
    names: np.ndarray


@dataclass
class AlignedMarks:
    """Aligned marks where ``times = (onsets - offset) / scale``."""

    label: str
    times: np.ndarray
    names: np.ndarray
    offset: float = 0.0
    scale: float = 1.0


@dataclass(frozen=True)
class TemplateEvent:
    name: str
    onset: float
    duration: float


@dataclass(frozen=True)
class AlignmentReference:
    signature: str
    offset: float
    scale: float = 1.0


def mark_signature(marks: MarkSet) -> str:
    """Identify alignment inputs without depending on filenames or dataset location."""
    payload = json.dumps([
        [float(time), str(name)] for time, name in zip(marks.onsets, marks.names)
    ], separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def align_to_frozen_template(
    marks: MarkSet, template: tuple[TemplateEvent, ...], bandwidth: float,
) -> AlignedMarks:
    """Correlate one scan with an immutable, event-type-specific reference."""
    reference = MarkSet(
        "template", np.asarray([event.onset for event in template]),
        np.asarray([event.name for event in template], dtype=object),
    )
    offset = _correlation_offset(marks, reference, 0.1, bandwidth)
    return AlignedMarks(marks.label, marks.onsets - offset, marks.names, offset)


_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_ONSET_LIST = re.compile(rf"{_NUMBER}(?:(?:\s*,\s*|\s+){_NUMBER})*")


def parse_time_values(text: str) -> tuple[float, ...]:
    """Parse a scalar or bracketed/comma/space-separated list of finite seconds."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not _ONSET_LIST.fullmatch(text):
        raise ValueError("Enter one or more numeric time values.")
    values = tuple(float(value) for value in re.split(r"[\s,]+", text))
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Time values must be finite.")
    return values


def parse_template_rows(rows: Iterable[tuple[str, str, str]]) -> list[TemplateEvent]:
    """Expand editable template rows, reporting invalid input with its row number."""
    events = []
    for row_number, values in enumerate(rows, 1):
        name, onsets, duration = (value.strip() for value in values)
        if not (name or onsets or duration):
            continue
        if not name:
            raise ValueError(f"Row {row_number}: enter an event name.")
        try:
            times = parse_time_values(onsets)
        except ValueError as exc:
            raise ValueError(f"Row {row_number}: {exc}") from None
        try:
            length = float(duration)
        except ValueError:
            raise ValueError(f"Row {row_number}: duration must be a single number.") from None
        if not np.isfinite(length) or length < 0:
            raise ValueError(f"Row {row_number}: duration must be finite and nonnegative.")
        for onset in times:
            if not np.isfinite(onset) or not np.isfinite(onset + length):
                raise ValueError(f"Row {row_number}: onset and offset must be finite.")
            events.append(TemplateEvent(name, onset, length))
    return events


def template_mark_times(events: Iterable[TemplateEvent]) -> np.ndarray:
    """Return each event's start and end; zero-duration events have one mark."""
    return np.sort(np.asarray([
        time for event in events
        for time in ((event.onset, event.onset + event.duration)
                     if event.duration else (event.onset,))
    ], dtype=float))


def marks_from_events(label: str, events: Any) -> MarkSet:
    """Build a MarkSet from a BIDS events table (DataFrame or list of rows)."""
    frame = events if isinstance(events, pd.DataFrame) else pd.DataFrame(events or [])
    if frame.empty or "onset" not in frame:
        return MarkSet(label, np.empty(0), np.empty(0, dtype=object))
    onsets = pd.to_numeric(frame["onset"], errors="coerce").to_numpy(dtype=float)
    names = (
        frame["trial_type"].astype(str).to_numpy(dtype=object)
        if "trial_type" in frame else np.full(len(frame), "event", dtype=object)
    )
    keep = np.isfinite(onsets)
    order = np.argsort(onsets[keep], kind="stable")
    return MarkSet(label, onsets[keep][order], names[keep][order])


def _filtered(marks: MarkSet, event_types: Iterable[str] | None) -> MarkSet:
    if event_types is None:
        return marks
    keep = np.isin(marks.names, list(event_types))
    return MarkSet(marks.label, marks.onsets[keep], marks.names[keep])


def _gaussian_kernel(bandwidth: float, resolution: float) -> np.ndarray:
    sigma = max(bandwidth / resolution, 1e-6)
    half = int(np.ceil(4 * sigma))
    x = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def _trains(
    marks: list[MarkSet], offsets: np.ndarray, types: list[str],
    start: float, length: int, resolution: float, kernel: np.ndarray,
) -> np.ndarray:
    """Smoothed mark counts, shape (files, types, samples)."""
    trains = np.zeros((len(marks), len(types), length))
    for i, item in enumerate(marks):
        bins = np.rint((item.onsets - offsets[i] - start) / resolution).astype(int)
        for k, name in enumerate(types):
            hit = bins[(item.names == name) & (bins >= 0) & (bins < length)]
            np.add.at(trains[i, k], hit, 1.0)
            trains[i, k] = np.convolve(trains[i, k], kernel, mode="same")
    return trains


def _xcorr_offsets(
    marks: list[MarkSet], resolution: float, bandwidth: float,
    max_shift: float | None, max_iter: int,
) -> np.ndarray:
    """Iteratively shift each file to best match the sum of all other files."""
    offsets = np.array([m.onsets[0] if m.onsets.size else 0.0 for m in marks])
    present = np.array([m.onsets.size > 0 for m in marks])
    if present.sum() < 2:
        return offsets
    types = sorted({str(name) for m in marks for name in m.names})
    spans = [m.onsets[-1] - m.onsets[0] for m in marks if m.onsets.size]
    span = max(spans) if spans else 0.0
    max_shift = span if max_shift is None else max_shift
    max_lag = int(np.ceil(max_shift / resolution))
    kernel = _gaussian_kernel(bandwidth, resolution)
    for _ in range(max_iter):
        relative = [m.onsets - offsets[i] for i, m in enumerate(marks) if m.onsets.size]
        start = min(r.min() for r in relative) - 4 * bandwidth
        stop = max(r.max() for r in relative) + 4 * bandwidth
        length = int(np.ceil((stop - start) / resolution)) + 1
        trains = _trains(marks, offsets, types, start, length, resolution, kernel)
        total = trains.sum(axis=0)
        size = 1 << int(np.ceil(np.log2(2 * length)))
        lags = np.zeros(len(marks), dtype=int)
        for i in np.flatnonzero(present):
            template = total - trains[i]
            spectrum = np.fft.rfft(trains[i], size) * np.conj(np.fft.rfft(template, size))
            corr = np.fft.irfft(spectrum, size).sum(axis=0)
            # corr[k] peaks where this file is late by k samples (k < 0 wraps).
            candidates = np.arange(-min(max_lag, length - 1), min(max_lag, length - 1) + 1)
            values = corr[candidates % size]
            best = values.max()
            if best <= 0:
                continue
            ties = candidates[np.isclose(values, best, rtol=1e-9, atol=1e-12)]
            lags[i] = ties[np.argmin(np.abs(ties))]
        if not lags.any():
            break
        offsets = offsets + lags * resolution
    # Keep the shared reference near the files' first marks.
    first = np.array([m.onsets[0] if m.onsets.size else 0.0 for m in marks])
    offsets[present] -= np.median(offsets[present] - first[present])
    return offsets


def _correlation_offset(
    recording: MarkSet, reference: MarkSet, resolution: float, bandwidth: float,
) -> float:
    types = sorted(set(map(str, recording.names)) & set(map(str, reference.names)))
    if not types:
        raise ValueError("No selected event types match the frozen alignment template.")
    recording = _filtered(recording, types)
    reference = _filtered(reference, types)
    first, template_first = float(recording.onsets.min()), float(reference.onsets.min())
    span = max(float(recording.onsets.max()) - first,
               float(reference.onsets.max()) - template_first)
    length = int(np.ceil((span + 8 * bandwidth) / resolution)) + 1
    trains = _trains(
        [recording, reference], np.array([first, template_first]), types,
        -4 * bandwidth, length, resolution, _gaussian_kernel(bandwidth, resolution),
    )
    size = 1 << int(np.ceil(np.log2(2 * length)))
    spectrum = np.fft.rfft(trains[0], size) * np.conj(np.fft.rfft(trains[1], size))
    corr = np.fft.irfft(spectrum, size).sum(axis=0)
    candidates = np.arange(-(length - 1), length)
    values = corr[candidates % size]
    ties = candidates[np.isclose(values, values.max(), rtol=1e-9, atol=1e-12)]
    lag = ties[np.argmin(np.abs(ties))]
    return first - template_first + float(lag) * resolution


def _template_offsets(
    marks: list[MarkSet], template: np.ndarray, resolution: float, bandwidth: float,
) -> np.ndarray:
    """Correlate each file's selected marks with template marks, ignoring names."""
    reference = MarkSet("template", template, np.full(template.size, "mark"))
    return np.asarray([
        _correlation_offset(
            MarkSet(item.label, item.onsets, np.full(item.onsets.size, "mark")),
            reference, resolution, bandwidth,
        ) if item.onsets.size else 0.0
        for item in marks
    ])


def align_marks(
    marks: list[MarkSet],
    method: str = "first",
    *,
    event_types: Iterable[str] | None = None,
    resolution: float = 0.1,
    bandwidth: float = 1.0,
    max_shift: float | None = None,
    max_iter: int = 5,
    template: Iterable[TemplateEvent] | None = None,
    scan_starts: list[float | None] | None = None,
) -> list[AlignedMarks]:
    """Align marks; ``event_types`` limits which file marks are used and returned."""
    if method not in ALIGNMENT_METHODS:
        raise ValueError(f"Unknown alignment method {method!r}")
    event_types = list(event_types) if event_types is not None else None
    selected = [_filtered(item, event_types) for item in marks]
    if method == "scan_start":
        if scan_starts is None or len(scan_starts) != len(marks):
            raise ValueError("Start-of-scan alignment requires each recording's scan boundary.")
        for i, start in enumerate(scan_starts):
            if start is None:
                selected[i] = MarkSet(marks[i].label, np.empty(0), np.empty(0, dtype=object))
            elif not np.isfinite(start):
                raise ValueError("Scan start must be finite.")
    if method == "xcorr":
        offsets = _xcorr_offsets(selected, resolution, bandwidth, max_shift, max_iter)
    elif method == "template":
        template_times = template_mark_times(template if template is not None else [])
        if not template_times.size or not np.isfinite(template_times).all():
            raise ValueError("Template alignment requires finite template event marks.")
        if resolution <= 0 or bandwidth <= 0:
            raise ValueError("Resolution and bandwidth must be positive.")
        offsets = _template_offsets(selected, template_times, resolution, bandwidth)
    else:
        offsets = np.zeros(len(selected))
    aligned = []
    for i, item in enumerate(selected):
        offset, scale = float(offsets[i]), 1.0
        if method == "scan_start" and scan_starts is not None and scan_starts[i] is not None:
            offset = float(scan_starts[i])
        if item.onsets.size and method in ("first", "dilate"):
            offset = float(item.onsets[0])
        elif item.onsets.size and method == "last":
            offset = float(item.onsets[-1])
        if method == "dilate" and item.onsets.size > 1:
            scale = float(item.onsets[-1] - item.onsets[0]) or 1.0
        aligned.append(AlignedMarks(
            item.label, (item.onsets - offset) / scale, item.names, offset, scale,
        ))
    return aligned


def mark_density(
    aligned: list[AlignedMarks],
    bandwidth: float = 1.0,
    points: int = 1000,
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Gaussian-kernel mark density per event type, averaged over files.

    The density is in marks per file per time unit, so integrating over a
    cluster gives the fraction of files that have a mark there.
    """
    times = np.concatenate([a.times for a in aligned]) if aligned else np.empty(0)
    if grid is None:
        if times.size:
            lo, hi = times.min() - 3 * bandwidth, times.max() + 3 * bandwidth
        else:
            lo, hi = 0.0, 1.0
        grid = np.linspace(lo, hi, points)
    files = max(len(aligned), 1)
    types = sorted({str(name) for a in aligned for name in a.names})
    density = {}
    norm = 1.0 / (bandwidth * np.sqrt(2 * np.pi) * files)
    for name in types:
        hits = np.concatenate([a.times[a.names == name] for a in aligned])
        z = (grid[:, None] - hits[None, :]) / bandwidth
        density[name] = np.exp(-0.5 * z ** 2).sum(axis=1) * norm
    return grid, density
