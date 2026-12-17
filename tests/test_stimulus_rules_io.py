import json

import pytest

pytest.importorskip("cedalion")

from pyBrainAnalyzIR.utils import stimulus_rules as sr  # noqa: E402
from pyBrainAnalyzIR.utils import stimulus_rules_io as sio  # noqa: E402
from pyBrainAnalyzIR.utils.stimulus_alignment import TemplateEvent  # noqa: E402


def test_stimulus_rule_types_roundtrip_without_losing_parameters(tmp_path):
    rules = [
        sr.OffsetEventRule("A", sr.TimePoint("alignment", mark="Start of Scan"), (-10, 0), (5, 6)),
        sr.BookendEventRule("B", sr.TimePoint(event_type="A", edge="end"),
                            sr.TimePoint("relative", "after", "raw", "anchor"), 3, 5, 30),
        sr.RenameEventRule("B", "merged"), sr.RemoveEventsRule("old"),
        sr.RemoveShortGapsRule("merged", 15),
        sr.AlignmentRule("template", ("raw",), 1.5, (TemplateEvent("raw", 1, 2),)),
        sr.EventFromMarkRule("anchor", "C", 60, "first_in_window", 45, 90, ("raw",)),
        sr.AlignmentMarkRule("reference", 30),
    ]
    path = tmp_path / "group.json"
    sio.save_rules(path, rules)
    assert sio.load_rules(path) == rules
    assert sio.rules_from_dict(sio.rules_to_dict(rules)) == rules


def test_stimulus_manifest_groups_task_names_conditions_and_paths_roundtrip(tmp_path):
    groups = [
        sio.SavedGroup("tap", "First group", sr.RuleGroup(
            rules=[sr.RenameEventRule("raw", "A")], identifier="group-1",
            verify_outcome="validated",
        )),
        sio.SavedGroup("tap", "Second group", sr.RuleGroup(
            entry=[sr.Condition(kind="group_status", group_id="group-1", operator="passed"),
                   sr.Condition(("B",), operator="none")],
            rules=[sr.OffsetEventRule("B", sr.TimePoint(event_type="A", edge="end"), (0,), (60,))],
            verify=[sr.Condition(("B",))], identifier="group-2",
        )),
        sio.SavedGroup("rest", "First group", sr.RuleGroup(identifier="group-1")),
    ]
    files = sio.build_files(
        groups, alignment_marks={"tap": {"anchor": {"sub-1/one.snirf": 10}}},
        source_events={"sub-1/one.snirf": [{"trial_type": "raw", "onset": 1, "duration": 2}]},
    )
    for relative, content in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    assert (tmp_path / "analysis/bids_import/stimulus_rules/tap/First group.json").is_file()
    assert (tmp_path / "analysis/bids_import/stimulus_rules/rest/First group.json").is_file()
    data = sio.read_bundle(tmp_path)
    assert sio.decode_bundle(data) == groups
    assert data["alignment_marks"]["tap"]["anchor"]["sub-1/one.snirf"] == 10
    assert data["groups"][0]["verify_outcome"] == "validated"
    manifest = json.loads(files[sio.MANIFEST.as_posix()])
    manifest["groups"][0]["rules_file"] = "../../outside.json"
    (tmp_path / sio.MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="relative"):
        sio.read_bundle(tmp_path)


@pytest.mark.parametrize("data", [
    {"version": 2, "rules": []},
    {"version": 1, "rules": [{"type": "unknown"}]},
    {"version": 1, "rules": [{"type": "rename", "old_name": 5, "new_name": "A"}]},
    {"version": 1, "rules": [{"type": "offset", "name": "A", "point": {},
                             "onsets": [1, 2], "durations": [1, 2, 3]}]},
    {"version": 1, "rules": [{"type": "alignment", "method": "xcorr", "event_types": ["A"],
                             "bandwidth": 1, "absolute": True}]},
    {"version": 1, "rules": [{"type": "alignment_mark", "name": "Start of Scan", "time": 0}]},
    {"version": 1, "rules": [{"type": "alignment", "method": "first", "event_types": [],
                             "bandwidth": -1}]},
])
def test_invalid_rule_json_is_rejected(data):
    with pytest.raises(ValueError):
        sio.rules_from_dict(data)
