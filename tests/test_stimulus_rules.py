import copy

import pytest

pytest.importorskip("cedalion")

from pyBrainAnalyzIR.utils import stimulus_rules as sr  # noqa: E402


def event(name, onset, duration=0):
    return {"trial_type": name, "onset": onset, "duration": duration}


def test_alignment_group_mark_rules_replay_for_new_scans_and_rollback():
    group = sr.RuleGroup(kind="alignment", rules=[
        sr.AlignmentRule("first", ("raw",), 1, absolute=True),
        sr.AlignmentMarkRule("center", 5),
        sr.AlignmentMarkRule("end", 15),
    ])
    following = sr.RuleGroup(rules=[
        sr.OffsetEventRule("block", sr.TimePoint("alignment", mark="center"), (0,), (10,)),
    ])
    recordings = [("one", [event("raw", 10)]), ("new", [event("raw", 30)])]
    original = copy.deepcopy(recordings)
    results = sr.apply_groups(recordings, [group, following])
    assert [result.alignment_marks for result in results] == [
        {"center": 15, "end": 25}, {"center": 35, "end": 45},
    ]
    assert [result.events[-1]["onset"] for result in results] == [15, 35]
    assert recordings == original
    group.verify = [sr.Condition(("missing",))]
    results = sr.apply_groups(recordings, [group, following])
    assert all(result.status == "failed" and not result.alignment_marks for result in results)
    assert all(result.events == events for result, (_, events) in zip(results, recordings))


def test_frozen_correlation_keeps_original_offsets_and_aligns_new_scans_independently():
    from pyBrainAnalyzIR.utils import stimulus_alignment as sa
    from pyBrainAnalyzIR.utils import stimulus_rules_io as sio

    def scan(shift, missing=False):
        events = [event(name, onset + shift) for name, onset in
                  [("A", 10), ("B", 25), ("A", 50), ("B", 80)]]
        return events[1:] if missing else events

    recordings = [("one", scan(0)), ("two", scan(7)), ("three", scan(15, True))]
    marks = [sa.marks_from_events(key, events) for key, events in recordings]
    aligned = sa.align_marks(marks, "xcorr", bandwidth=0.5)
    template = tuple(sa.TemplateEvent(str(name), float(time), 0)
                     for item in aligned for time, name in zip(item.times, item.names))
    references = tuple(sa.AlignmentReference(sa.mark_signature(source), target.offset)
                       for source, target in zip(marks, aligned))
    rule = sr.AlignmentRule("xcorr", ("A", "B"), 0.5, template, references, True)
    pipeline = [rule, sr.AlignmentMarkRule("center", 40)]
    saved = sio.rules_to_dict(pipeline)
    groups = [sr.RuleGroup(rules=sio.rules_from_dict(saved), kind="alignment")]
    results = sr.apply_groups(recordings, groups)
    assert [result.offset for result in results] == [item.offset for item in aligned]
    expanded = sr.apply_groups([
        ("new", scan(42, True)), recordings[2], recordings[0], ("other", scan(-20)),
    ], groups)
    assert expanded[1].offset == results[2].offset
    assert expanded[2].offset == results[0].offset
    assert expanded[0].offset - results[0].offset == pytest.approx(42, abs=0.1)
    alone = sr.apply_groups([("new", scan(42, True))], groups)[0]
    assert alone.offset == expanded[0].offset
    assert alone.alignment_marks["center"] == expanded[0].alignment_marks["center"]
    assert sio.rules_to_dict(groups[0].rules) == saved
    unmatched = sr.apply_groups([("missing", [event("other", 1)])], groups)[0]
    assert unmatched.status == "failed" and not unmatched.alignment_marks


def test_scan_start_alignment_is_independent_of_event_marks():
    group = sr.RuleGroup(kind="alignment", rules=[
        sr.AlignmentRule("scan_start", (), 1, absolute=True),
        sr.AlignmentMarkRule("ten seconds", 10),
    ])
    result = sr.apply_groups([("scan", [])], [group],
                             alignment_marks={"Start of Scan": {"scan": 100}})[0]
    assert result.offset == 100
    assert result.alignment_marks["ten seconds"] == 110
    missing = sr.apply_groups([("scan", [])], [group])[0]
    assert missing.status == "failed" and "unavailable" in missing.message


def test_group_outcomes_rollback_continue_or_validate_and_stop():
    recordings = [("scan", [event("raw", 5)])]

    failed = sr.RuleGroup(
        rules=[sr.OffsetEventRule("discard", sr.TimePoint(event_type="raw"), (0,), (1,))],
        verify_outcome="fail",
        identifier="forced-fail",
    )
    after_failure = sr.RuleGroup(
        entry=[sr.Condition(kind="group_status", group_id="forced-fail", operator="failed")],
        rules=[sr.OffsetEventRule("recovery", sr.TimePoint(event_type="raw"), (0,), (2,))],
        identifier="recover",
    )
    passed = sr.RuleGroup(
        rules=[sr.OffsetEventRule("pass", sr.TimePoint(event_type="raw"), (0,), (3,))],
        identifier="pass",
    )
    validated = sr.RuleGroup(
        rules=[sr.OffsetEventRule("final", sr.TimePoint(event_type="raw"), (0,), (4,))],
        verify=[sr.Condition(("final",))],
        verify_outcome="validated",
        identifier="validated",
    )
    after_validation = sr.RuleGroup(
        entry=[sr.Condition(kind="group_status", group_id="validated", operator="passed")],
        rules=[sr.OffsetEventRule("late", sr.TimePoint(event_type="raw"), (0,), (5,))],
        identifier="late",
    )
    must_not_run = sr.RuleGroup(
        rules=[sr.OffsetEventRule("late", sr.TimePoint(event_type="raw"), (0,), (5,))],
        identifier="late",
    )

    result = sr.apply_groups(recordings, [failed, after_failure, passed])[0]
    assert result.group_statuses == {
        "forced-fail": "failed", "recover": "passed", "pass": "passed",
    }
    assert [row["trial_type"] for row in result.events] == ["raw", "recovery", "pass"]
    assert result.status == "verified" and not result.validated
    result = sr.apply_groups(recordings, [passed, validated, must_not_run])[0]
    assert result.group_statuses == {"pass": "passed", "validated": "passed"}
    assert [row["trial_type"] for row in result.events] == ["raw", "pass", "final"]
    assert result.validated

    validated.verify = [sr.Condition(("missing",))]
    result = sr.apply_groups(recordings, [validated, after_validation])[0]
    assert result.group_statuses == {"validated": "failed", "late": "skipped"}
    assert [row["trial_type"] for row in result.events] == ["raw"]
    assert not result.validated


def test_conditions_count_each_name_and_verify_duration():
    events = [event("1", 1), event("1", 2), event("2", 3),
              event("tap", 4, 10), event("tap", 20, 12)]
    assert sr.matches(events, [
        sr.Condition(("1",), operator="at_least", value=2),
        sr.Condition(("2",), operator="exactly", value=1),
        sr.Condition(("missing",), operator="any", join="OR"),
    ])
    assert not sr.matches(events, [sr.Condition(("1", "2"), operator="exactly", value=2)])
    assert sr.matches(events, [sr.Condition(("tap",), kind="duration", operator="between",
                                            value=5, upper=15)])
    assert not sr.matches(events, [sr.Condition(("tap",), kind="duration",
                                                operator="exactly", value=10)])
    assert not sr.matches(events, [sr.Condition(("missing",), kind="duration",
                                                operator="exactly", value=10)])
    with pytest.raises(ValueError, match="whole numbers"):
        sr.matches(events, [sr.Condition(("tap",), operator="exactly", value=1.5)])


def test_all_groups_execute_and_keep_only_verified_alignment():
    recordings = [
        ("one", [event("1", 10), event("2", 20), event("tap", 30, 10)]),
        ("two", [event("1", 40), event("tap", 50, 20)]),
        ("three", [event("1", 60), event("2", 70), event("tap", 80, 10)]),
    ]
    original = copy.deepcopy(recordings)
    first = sr.RuleGroup(
        entry=[sr.Condition(("1",))],
        rules=[sr.AlignmentRule("first", ("1",), 1)],
        verify=[sr.Condition(("2",), operator="exactly", value=1)],
    )
    second = sr.RuleGroup(
        entry=[sr.Condition(("tap",))],
        rules=[sr.AlignmentRule("first", ("tap",), 1)],
        verify=[sr.Condition(("tap",), kind="duration", operator="exactly", value=20)],
    )
    results = sr.apply_groups(recordings, [first, second])
    assert [r.status for r in results] == ["verified"] * 3
    assert [r.group for r in results] == [1, 1, 1]
    assert [r.group_statuses for r in results] == [
        {"1": "passed", "2": "failed"}, {"1": "failed", "2": "passed"},
        {"1": "passed", "2": "failed"},
    ]
    assert [r.offset for r in results] == [10, 50, 60]
    assert recordings == original


def test_unverified_or_missing_marks_do_not_apply_and_no_verify_succeeds():
    recordings = [("one", [event("other", 5)]), ("two", [event("tap", 10)])]
    groups = [
        sr.RuleGroup(rules=[sr.AlignmentRule("first", ("tap",), 1)],
                     verify=[sr.Condition(("missing",))]),
        sr.RuleGroup(entry=[sr.Condition(("other",))]),
    ]
    results = sr.apply_groups(recordings, groups)
    assert results[0].status == "verified" and results[0].group == 1
    assert not results[0].aligned
    assert results[1].status == "failed" and not results[1].aligned
    assert results[1].message == "Verification failed."


def test_alignment_rules_compose_without_changing_original_events():
    recordings = [("file", [event("a", 10), event("b", 20)])]
    group = sr.RuleGroup(rules=[
        sr.AlignmentRule("first", ("a", "b"), 1),
        sr.AlignmentRule("last", ("a", "b"), 1),
    ])
    result = sr.apply_groups(recordings, [group])[0]
    assert result.offset == 20
    assert result.scale == 1
    assert recordings[0][1][0]["onset"] == 10


def test_events_from_anchored_marks_and_verification_rollback():
    recordings = [("scan", [event("1", 10), event("2", 100), event("3", 145),
                            event("4", 190), event("5", 191)])]
    original = copy.deepcopy(recordings)
    rules = [
        sr.AlignmentRule("first", ("1",), 1),
        sr.EventFromMarkRule("first", "activity", 120),
        sr.EventFromMarkRule("second", "recovery", 60, "first_in_window", 45, 90),
    ]
    marks = {"first": {"scan": 11}, "second": {"scan": 100}}
    group = sr.RuleGroup(rules=rules, verify=[sr.Condition(("activity", "recovery"))])
    result = sr.apply_groups(recordings, [group], alignment_marks=marks)[0]
    assert result.status == "verified"
    assert result.events[-2:] == [
        {"trial_type": "activity", "onset": 10, "duration": 120, "value": 1.0},
        {"trial_type": "recovery", "onset": 145, "duration": 60, "value": 1.0},
    ]
    assert recordings == original
    group.verify = [sr.Condition(("missing",))]
    fallback = sr.RuleGroup()
    result = sr.apply_groups(recordings, [group, fallback], alignment_marks=marks)[0]
    assert result.group == 1 and result.events == original[0][1]


def test_mark_rule_missing_reference_no_candidates_and_inclusive_window():
    recordings = [("scan", [event("end", 190), event("earlier", 145)])]
    rule = sr.EventFromMarkRule("anchor", "new", 10, "first_in_window", 45, 90, ("end",))
    result = sr.apply_groups(recordings, [sr.RuleGroup(rules=[rule])],
                             alignment_marks={"anchor": {"scan": 100}})[0]
    assert result.events[-1]["onset"] == 190
    missing = sr.apply_groups(recordings, [sr.RuleGroup(rules=[rule])])[0]
    assert missing.status == "failed" and "No alignment mark" in missing.message
    absent = sr.apply_groups(recordings, [sr.RuleGroup(rules=[rule])],
                             alignment_marks={"anchor": {"scan": 0}})[0]
    assert absent.status == "failed" and "No event matches" in absent.message


@pytest.mark.parametrize(("point", "expected"), [
    (sr.TimePoint("alignment", mark="a"), 50),
    (sr.TimePoint("event", "first"), 10),
    (sr.TimePoint("event", "last"), 80),
    (sr.TimePoint("event", "first", "2"), 40),
    (sr.TimePoint("event", "last", "2"), 60),
    (sr.TimePoint("relative", "nearest", "2", "a"), 40),
    (sr.TimePoint("relative", "after", "2", "a"), 60),
    (sr.TimePoint("relative", "before", "2", "a"), 40),
])
def test_offset_event_time_sources_and_vector_durations(point, expected):
    source = [event("1", 10), event("2", 40), event("2", 60), event("1", 80)]
    rule = sr.OffsetEventRule("new", point, (-120, 0, 120), (30, 40, 30))
    result = sr.apply_groups([("scan", source)], [sr.RuleGroup(rules=[rule])],
                             alignment_marks={"a": {"scan": 50}})[0]
    assert result.status == "verified"
    assert [row["onset"] for row in result.events[-3:]] == [expected - 120, expected, expected + 120]
    assert [row["duration"] for row in result.events[-3:]] == [30, 40, 30]
    assert len(source) == 4


def test_offset_scalar_duration_validation_and_missing_anchor_fallback():
    rule = sr.OffsetEventRule("new", sr.TimePoint("alignment", mark="a"), (0, 5), (10,))
    result = sr.apply_groups([("scan", [])], [sr.RuleGroup(rules=[rule])],
                             alignment_marks={"a": {"scan": 100}})[0]
    assert [(row["onset"], row["duration"]) for row in result.events] == [(100, 10), (105, 10)]
    missing = sr.apply_groups([("scan", [])], [sr.RuleGroup(rules=[rule]), sr.RuleGroup()])[0]
    assert missing.group == 1 and missing.events == []
    with pytest.raises(ValueError, match="one duration"):
        sr.validate_event_rule(sr.OffsetEventRule("new", rule.point, (0, 1, 2), (10, 20)))
    with pytest.raises(ValueError, match="nonnegative"):
        sr.validate_event_rule(sr.OffsetEventRule("new", rule.point, (0,), (-1,)))


def test_bookends_repeat_chronologically_and_ignore_invalid_duration_candidates():
    source = [event("1", 0), event("2", 1), event("2", 10),
              event("1", 12), event("2", 30), event("1", 40), event("2", 50),
              event("1", 60)]  # 12 has no valid end; still find the pair 40-50.
    rule = sr.BookendEventRule(
        "block", sr.TimePoint(event_type="1"), sr.TimePoint(event_type="2"),
        repeats=10, minimum=5, maximum=10,
    )
    result = sr.apply_groups([("scan", source)], [sr.RuleGroup(rules=[rule])])[0]
    assert result.status == "verified"
    assert [(e["onset"], e["duration"]) for e in result.events[len(source):]] == [(0, 10), (40, 10)]
    assert len(source) == 8
    empty = sr.apply_groups(
        [("scan", [event("other", 0)])], [sr.RuleGroup(rules=[rule])]
    )[0]
    assert empty.status == "verified" and len(empty.events) == 1


def test_bookends_alignment_and_relative_points_do_not_match_generated_events():
    source = [event("1", 10), event("1", 20), event("1", 40)]
    rule = sr.BookendEventRule(
        "1", sr.TimePoint("relative", "after", "1", "a"),
        sr.TimePoint("alignment", mark="b"), repeats=3,
    )
    result = sr.apply_groups([("scan", source)], [sr.RuleGroup(rules=[rule])],
                             alignment_marks={"a": {"scan": 15}, "b": {"scan": 30}})[0]
    assert [(e["onset"], e["duration"]) for e in result.events[3:]] == [(20, 10)]
    assert len(source) == 3
    with pytest.raises(ValueError, match="Maximum duration"):
        sr.validate_event_rule(sr.BookendEventRule("block", rule.start, rule.end, minimum=10, maximum=5))


def test_sequential_groups_use_committed_events_and_prior_outcomes_with_local_rollback():
    source = [event("raw", 10)]
    original = copy.deepcopy(source)
    groups = [
        sr.RuleGroup(
            rules=[sr.OffsetEventRule("A", sr.TimePoint(event_type="raw"), (0,), (10,))],
            verify=[sr.Condition(("A",))], identifier="a",
        ),
        sr.RuleGroup(
            entry=[
                sr.Condition(kind="group_status", group_id="a", operator="passed"),
                sr.Condition(("B",), operator="none"),
            ],
            rules=[
                sr.OffsetEventRule("B", sr.TimePoint(event_type="A", edge="end"), (0,), (60,)),
                sr.OffsetEventRule("C", sr.TimePoint(event_type="B", edge="end"), (0,), (30,)),
            ], identifier="bc",
        ),
        sr.RuleGroup(
            entry=[sr.Condition(kind="group_status", group_id="a", operator="failed")],
            rules=[sr.OffsetEventRule("skipped", sr.TimePoint(), (0,), (1,))],
            identifier="skipped",
        ),
        sr.RuleGroup(
            rules=[sr.OffsetEventRule("discard", sr.TimePoint(event_type="C"), (0,), (1,))],
            verify=[sr.Condition(("missing",))], identifier="failure",
        ),
        sr.RuleGroup(
            entry=[
                sr.Condition(kind="group_status", group_id="failure", operator="failed"),
                sr.Condition(("discard",), operator="none"),
            ],
            rules=[sr.OffsetEventRule("D", sr.TimePoint(event_type="C", edge="end"), (0,), (5,))],
            identifier="recovery",
        ),
    ]
    result = sr.apply_groups([("scan", source)], groups)[0]
    assert result.status == "verified"
    assert result.group_statuses == {
        "a": "passed", "bc": "passed", "skipped": "skipped",
        "failure": "failed", "recovery": "passed",
    }
    assert result.group_messages["failure"] == "Verification failed."
    assert [(row["trial_type"], row["onset"], row["duration"]) for row in result.events] == [
        ("raw", 10, 0), ("A", 10, 10), ("B", 20, 60), ("C", 80, 30), ("D", 110, 5),
    ]
    assert source == original
    again = sr.apply_groups([("scan", source)], groups)[0]
    assert again.events == result.events
    # A later failure does not invalidate a scan that has already passed a group.
    result = sr.apply_groups([("scan", source)], groups[:4])[0]
    assert result.status == "verified" and result.group_statuses["failure"] == "failed"
    assert all(row["trial_type"] != "discard" for row in result.events)


def test_prior_group_failed_is_distinct_from_skipped_and_references_must_be_previous():
    groups = [
        sr.RuleGroup(entry=[sr.Condition(("missing",))], identifier="skip"),
        sr.RuleGroup(entry=[sr.Condition(kind="group_status", group_id="skip", operator="failed")],
                     identifier="not_failed"),
    ]
    result = sr.apply_groups([("scan", [])], groups)[0]
    assert result.status == "unmatched"
    assert result.group_statuses == {"skip": "skipped", "not_failed": "skipped"}
    for identifier in ("missing", "not_failed"):
        groups[0].entry = [sr.Condition(kind="group_status", group_id=identifier, operator="passed")]
        with pytest.raises(ValueError, match="existing previous"):
            sr.apply_groups([("scan", [])], groups)


@pytest.mark.parametrize(("point", "expected"), [
    (sr.TimePoint("event", "first", "A", edge="end"), 50),
    (sr.TimePoint("event", "last", "A", edge="end"), 80),
    (sr.TimePoint("relative", "nearest", "A", "anchor", edge="end"), 50),
    (sr.TimePoint("relative", "after", "A", "anchor", edge="end"), 80),
    (sr.TimePoint("relative", "before", "A", "anchor", edge="end"), 50),
])
def test_event_end_points_support_offset_and_bookend_rules(point, expected):
    source = [event("A", 10, 40), event("A", 70, 10)]
    groups = [sr.RuleGroup(rules=[
        sr.OffsetEventRule("B", point, (0,), (60,)),
        sr.BookendEventRule("interval", point, sr.TimePoint("alignment", mark="end")),
    ])]
    result = sr.apply_groups([("scan", source)], groups, alignment_marks={
        "anchor": {"scan": 60}, "end": {"scan": 100},
    })[0]
    assert result.events[-2]["onset"] == expected
    assert (result.events[-1]["onset"], result.events[-1]["duration"]) == (expected, 100 - expected)


def test_invalid_event_end_rolls_back_without_losing_earlier_passed_events():
    source = [event("bad", 10, -1), event("good", 20, 2)]
    groups = [
        sr.RuleGroup(rules=[sr.OffsetEventRule("A", sr.TimePoint(event_type="good"), (0,), (10,))]),
        sr.RuleGroup(rules=[sr.OffsetEventRule("B", sr.TimePoint(event_type="bad", edge="end"), (0,), (10,))]),
    ]
    result = sr.apply_groups([("scan", source)], groups)[0]
    assert result.status == "verified"
    assert result.group_statuses == {"1": "passed", "2": "failed"}
    assert result.events[-1]["trial_type"] == "A" and len(result.events) == 3
    assert "nonnegative" in result.message


def test_rename_merges_event_types_and_remove_preserves_other_columns_and_source():
    source = [
        {**event("old", 0, 2), "custom": "keep"},
        event("new", 10, 3), event("remove", 20, 1),
    ]
    original = copy.deepcopy(source)
    groups = [sr.RuleGroup(rules=[
        sr.RenameEventRule("old", "new"), sr.RemoveEventsRule("remove"),
    ], verify=[sr.Condition(("new",), operator="exactly", value=2)])]
    result = sr.apply_groups([("scan", source)], groups)[0]
    assert result.status == "verified"
    assert [(e["trial_type"], e["onset"]) for e in result.events] == [("new", 0), ("new", 10)]
    assert result.events[0]["custom"] == "keep"
    assert source == original
    groups[0].verify = [sr.Condition(("old",))]
    assert sr.apply_groups([("scan", source)], groups)[0].events == source


@pytest.mark.parametrize(("maximum_gap", "expected"), [
    (1, [(0, 5), (6, 1), (20, 1), (30, 1)]),
    (None, [(0, 5), (6, 15), (30, 1)]),
])
def test_remove_short_gaps_stops_at_minimum_and_respects_gap_limit(maximum_gap, expected):
    source = [
        {**event("tap", 0, 2), "custom": "first"},
        event("other", 2, 20), event("tap", 3, 2),
        event("tap", 6, 1), event("tap", 20, 1), event("tap", 30, 1),
    ]
    original = copy.deepcopy(source)
    result = sr.apply_groups([("scan", source)], [sr.RuleGroup(rules=[
        sr.RemoveShortGapsRule("tap", 5, maximum_gap),
    ])])[0]
    assert [(e["onset"], e["duration"]) for e in result.events if e["trial_type"] == "tap"] == expected
    assert result.events[0]["custom"] == "first"
    assert result.events[1] == original[1]
    assert source == original


def test_remove_short_gaps_strict_minimum_touching_and_overlapping_blocks():
    source = [event("tap", 8, 1), event("tap", 0, 5), event("tap", 6, 2),
              event("tap", 20, 2), event("tap", 21, 2)]
    result = sr.apply_groups([("scan", source)], [sr.RuleGroup(rules=[
        sr.RemoveShortGapsRule("tap", 5, 0),
    ])])[0]
    assert sorted((e["onset"], e["duration"]) for e in result.events) == [(0, 5), (6, 3), (20, 2), (21, 2)]
    for rule in [sr.RemoveShortGapsRule("tap", -1), sr.RemoveShortGapsRule("tap", 1, -1)]:
        with pytest.raises(ValueError, match="nonnegative"):
            sr.validate_event_rule(rule)
