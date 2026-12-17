from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cedalion")

from pyBrainAnalyzIR.utils.stimulus_alignment import (  # noqa: E402
    MarkSet,
    TemplateEvent,
    align_marks,
    marks_from_events,
    mark_density,
    parse_template_rows,
    template_mark_times,
)


def _paradigm(shift, drop_first=False, extra=None):
    onsets = np.array([10.0, 30.0, 50.0, 70.0, 90.0, 110.0]) + shift
    names = np.array(["1", "2"] * 3, dtype=object)
    if drop_first:
        onsets, names = onsets[1:], names[1:]
    if extra is not None:
        onsets, names = np.append(onsets, extra + shift), np.append(names, "1")
    return onsets, names


def test_xcorr_recovers_shifts_despite_missing_first_and_extra_marks():
    shifts = [0.0, 7.3, -4.1, 12.0, 3.3]
    marks = [
        MarkSet(f"f{i}", *_paradigm(shift, drop_first=i == 3, extra=200.0 if i == 4 else None))
        for i, shift in enumerate(shifts)
    ]

    first = align_marks(marks, "first")
    xcorr = align_marks(marks, "xcorr", bandwidth=0.5, resolution=0.05)

    # The file missing its first mark is mis-aligned by a whole block on first-mark alignment.
    assert first[3].offset - first[0].offset == pytest.approx(32.0)
    relative = [item.offset - xcorr[0].offset for item in xcorr]
    assert relative == pytest.approx(shifts, abs=0.1)


def test_last_and_dilated_alignment_and_event_type_filter():
    marks = [MarkSet("a", *_paradigm(5.0)), MarkSet("b", np.array([2.0, 4.0, 12.0]),
                                                    np.array(["1", "2", "1"], dtype=object))]

    last = align_marks(marks, "last")
    dilated = align_marks(marks, "dilate")
    only_start = align_marks(marks, "first", event_types=["1"])

    assert last[0].times[-1] == 0.0 and last[1].times[-1] == 0.0
    assert dilated[1].times == pytest.approx([0.0, 0.2, 1.0])
    assert dilated[0].scale == pytest.approx(100.0)
    assert set(only_start[0].names) == {"1"} and only_start[0].times[0] == 0.0


def test_density_integrates_to_marks_per_file_and_events_are_parsed():
    marks = marks_from_events("x", [
        {"onset": 3.0, "duration": 1, "trial_type": "b"},
        {"onset": "n/a", "duration": 1, "trial_type": "b"},
        {"onset": 1.0, "duration": 1, "trial_type": "a"},
    ])
    empty = marks_from_events("y", [])

    grid, density = mark_density(align_marks([marks, empty], "none"), bandwidth=0.5)

    assert marks.onsets.tolist() == [1.0, 3.0] and marks.names.tolist() == ["a", "b"]
    assert np.trapezoid(density["a"], grid) == pytest.approx(0.5, abs=1e-3)
    assert np.trapezoid(density["b"], grid) == pytest.approx(0.5, abs=1e-3)


def test_template_rows_expand_onsets_and_validate_inputs():
    events = parse_template_rows([
        ("tap", "[30 60 90]", "10"),
        ("rest", " 2, 4e1 ", "0"),
        ("", "", ""),
    ])
    assert events == [
        TemplateEvent("tap", 30, 10), TemplateEvent("tap", 60, 10),
        TemplateEvent("tap", 90, 10), TemplateEvent("rest", 2, 0),
        TemplateEvent("rest", 40, 0),
    ]
    assert template_mark_times(events).tolist() == [2, 30, 40, 40, 60, 70, 90, 100]
    for row in [
        ("", "1", "2"), ("tap", "[1, nope]", "2"),
        ("tap", "1", "1 2"), ("tap", "1", "-1"),
        ("tap", "1", "nan"), ("tap", "1e999", "1"),
    ]:
        with pytest.raises(ValueError, match="Row 1"):
            parse_template_rows([row])


def test_template_correlation_aligns_starts_and_ends_ignoring_names():
    template = parse_template_rows([("tap", "[30 60 95]", "10")])
    marks = [
        MarkSet("a", np.array([37, 47, 67, 77, 102, 112.]),
                np.array(["start", "end"] * 3)),
        MarkSet("missing", np.array([47, 67, 77, 102, 112.]),
                np.array(["end", "start", "end", "start", "end"])),
        MarkSet("empty", np.array([]), np.array([])),
    ]
    aligned = align_marks(marks, "template", template=template, bandwidth=0.5)
    assert [item.offset for item in aligned] == pytest.approx([7, 7, 0], abs=0.1)
    assert aligned[0].times.tolist() == pytest.approx([30, 40, 60, 70, 95, 105])
    starts_only = [TemplateEvent(event.name, event.onset, 0) for event in template]
    without_ends = align_marks(marks, "template", template=starts_only, bandwidth=0.5)
    assert without_ends[1].offset == pytest.approx(17, abs=0.1)
    filtered = align_marks(marks, "template", template=template,
                           event_types=["start", "end"], bandwidth=0.5)
    assert filtered[0].offset == pytest.approx(7, abs=0.1)
    with pytest.raises(ValueError, match="requires"):
        align_marks(marks, "template", template=[])
