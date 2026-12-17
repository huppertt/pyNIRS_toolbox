import json
from dataclasses import dataclass

import pytest

pytest.importorskip("cedalion")

from pyBrainAnalyzIR.utils import participants_exclusions as exclusions  # noqa: E402


@dataclass
class Recording:
    demographics: dict


@pytest.mark.parametrize(("selector", "expected"), [
    ({"session": "v2"}, [False, True, True]),
    ({"subject": "pair01"}, [True, True, False]),
    ({"subject": "pair01", "task": "StillFace"}, [True, False, False]),
    ({"subject": "pair01", "session": "v1", "task": "StillFace", "run": "001"},
     [True, False, False]),
])
def test_selectors_match_entity_subsets(selector, expected):
    rows = [
        {"_demo": {"subject": "pair01", "session": "v1", "task": "StillFace", "run": "001",
                   "exclude": False}},
        {"_demo": {"subject": "pair01", "session": "v2", "task": "Rest", "run": "001",
                   "exclude": False}},
        {"_demo": {"subject": "pair02", "session": "v2", "task": "StillFace", "run": "002",
                   "exclude": False}},
    ]

    exclusions.apply_to_rows(rows, [{**selector, "reason": "review"}], "_demo")

    assert [row["_demo"]["exclude"] for row in rows] == expected


def test_export_adds_exact_selectors_and_preserves_existing_reasons():
    broad = {"session": "v2", "reason": "bad session"}
    existing = [broad, {"subject": "pair01", "session": "v1", "task": "StillFace",
                        "run": "001", "reason": "known issue"}]
    recordings = [
        Recording({"subject": "pair01", "session": "v1", "task": "StillFace",
                   "run": "001", "exclude": True}),
        Recording({"subject": "pair02", "session": "v2", "task": "Rest",
                   "run": "002", "exclude": True}),
        Recording({"subject": "pair03", "session": "v1", "task": "Rest",
                   "run": "001", "exclude": False}),
    ]

    result = exclusions.include_flagged_recordings(recordings, existing)

    assert result[:2] == existing
    assert result[2] == {
        "subject": "pair02", "session": "v2", "task": "Rest",
        "run": "002", "reason": "",
    }
    assert json.loads(exclusions.dumps(result)) == result


def test_bids_entity_prefixes_match_canonical_selectors():
    demographics = {
        "subject": "sub-01", "session": "ses-v1", "task": "task-Rest",
        "run": "run-001",
    }

    assert exclusions.selector_for(demographics) == {
        "subject": "01", "session": "v1", "task": "Rest", "run": "001",
    }
    assert exclusions.matches(
        {"subject": "01", "session": "v1"}, demographics
    )


@pytest.mark.parametrize("data", [
    {},
    [{"reason": "missing selector"}],
    [{"subject": ""}],
    [{"session": 2}],
    [{"subject": "01", "reason": None}],
    [{"subject": "01", "unexpected": "value"}],
])
def test_invalid_exclusion_json_is_rejected(data):
    with pytest.raises(ValueError):
        exclusions.validate(data)
