import copy

import pytest

from pyBrainAnalyzIR.utils import stimulus_rules as sr


def event(name, onset, duration=0):
    return {"trial_type": name, "onset": onset, "duration": duration}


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


def test_groups_retry_original_events_and_keep_only_verified_alignment():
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
    assert [r.group for r in results] == [0, 1, 0]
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
