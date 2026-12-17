import json
from types import SimpleNamespace

import pytest

pytest.importorskip("cedalion")

from pyBrainAnalyzIR.dataclasses.dataset import DataSet  # noqa: E402
from pyBrainAnalyzIR.utils.rules_helpers import (  # noqa: E402
    RuleError, RuleSet, apply_rules, describe_ruleset, split_by_pattern, validate_ruleset)


def _rec(path, **meta):
    return SimpleNamespace(meta_data={"NIRxSourceFile": path, **meta})


BABY = "/data/4058 V1/4058 PAIR V1 NIRS Data/2024-11-29/4058-pair-v1-baby_001/4058-pair-v1-baby_001.snirf"
MOM = "/data/4062 V2/4062 PAIR V2 NIRS Data/2024-12-01/4062-pair-v2-mom_003/4062-pair-v2-mom_003.snirf"

RELATIONSHIP = {
    "if": {"check": "FILENAME", "contains": ["baby"]},
    "then": {"set": "DEMOGRAPHICS['relationship']", "to": ["baby"]},
    "else": {"set": "DEMOGRAPHICS['relationship']", "to": ["mother"]},
}
VISIT = {
    "if": {"check": "FOLDER", "contains": "V1"},
    "then": {"set": "DEMOGRAPHICS['visit']", "to": "v1"},
    "else if": [
        {"if": {"check": "FOLDER", "contains": "v2"}, "then": {"set": "DEMOGRAPHICS['visit']", "to": "v2"}},
        {"if": {"check": "FOLDER", "contains": "v3"}, "then": {"set": "DEMOGRAPHICS['visit']", "to": "v3"}},
    ],
    "else": {"set": "DEMOGRAPHICS['visit']", "to": "unknown"},
}


def test_if_else_and_else_if_rules():
    baby, mom, other = _rec(BABY), _rec(MOM), _rec("/data/x/scan.snirf")
    for rec in (baby, mom, other):
        assert not apply_rules(rec, [RELATIONSHIP, VISIT])
    assert (baby.meta_data["relationship"], baby.meta_data["visit"]) == ("baby", "v1")
    assert (mom.meta_data["relationship"], mom.meta_data["visit"]) == ("mother", "v2")
    assert other.meta_data["visit"] == "unknown"


def test_string_templates_mix_demographics_and_variables_without_changing_literal_set():
    rec = _rec(BABY, pair=4002, relationship="mom")
    rules = RuleSet([
        {"set": "DEMOGRAPHICS['subject']", "template": "{pair}_{relationship}"},
        {"set": "VARIABLE['label']",
         "template": "{DEMOGRAPHICS['subject']}_{VARIABLE['scan']}"},
        {"set": "DEMOGRAPHICS['literal']", "to": "{pair}_{relationship}"},
        {"set": "DEMOGRAPHICS['label']", "from": "VARIABLE['label']"},
    ])
    assert not apply_rules(rec, RuleSet.from_json(rules.to_json()), variables={"scan": "003"})
    assert rec.meta_data["subject"] == "4002_mom"
    assert rec.meta_data["label"] == "4002_mom_003"
    assert rec.meta_data["literal"] == "{pair}_{relationship}"


def test_string_template_missing_fields_are_reported_without_overwriting_target():
    rec = _rec(BABY, subject="original")
    with pytest.raises(RuleError, match="does not exist"):
        apply_rules(rec, [{"set": "DEMOGRAPHICS['subject']", "template": "{missing}"}])
    assert rec.meta_data["subject"] == "original"
    assert validate_ruleset([{"set": "DEMOGRAPHICS['subject']", "template": "{broken"}])


def test_split_into_demographics_and_via_variable():
    rec = _rec(BABY)
    pattern = "{PAIR}-pair-{VISIT}-{RELATIONSHIP}_{SCAN}.snirf"
    apply_rules(rec, [{"splitstring": "FILENAME", "pattern": pattern, "into": "DEMOGRAPHICS"}])
    assert {k: rec.meta_data[k] for k in ("PAIR", "VISIT", "RELATIONSHIP", "SCAN")} == {
        "PAIR": "4058", "VISIT": "v1", "RELATIONSHIP": "baby", "SCAN": "001"}

    rec = _rec(MOM)
    apply_rules(rec, [
        {"split": "FILENAME", "pattern": pattern, "into": "VARIABLE"},
        {"set": "DEMOGRAPHICS['visit']", "from": "VARIABLE['VISIT']"},
    ])
    assert rec.meta_data["visit"] == "v2"
    assert "PAIR" not in rec.meta_data

    assert split_by_pattern("notes.txt", pattern) is None
    warnings = apply_rules(_rec("/a/notes.txt"), [{"split": "FILENAME", "pattern": pattern, "into": "VARIABLE"}])
    assert "does not fit" in warnings[0]


def test_numeric_comparison_and_negated_operators():
    rule = {"if": {"check": "DEMOGRAPHICS['age']", "less than": 18},
            "then": {"set": "DEMOGRAPHICS['type']", "to": "child"},
            "else": {"set": "DEMOGRAPHICS['type']", "to": "adult"}}
    child, adult, text_age = _rec(BABY, age=0.5), _rec(MOM, age=31), _rec(MOM, age="12")
    for rec in (child, adult, text_age):
        apply_rules(rec, [rule])
    assert [r.meta_data["type"] for r in (child, adult, text_age)] == ["child", "adult", "child"]

    rec = _rec(MOM, group="Control")
    apply_rules(rec, [
        {"if": {"check": "FILENAME", "not contains": "baby"}, "then": {"set": "VARIABLE['x']", "to": 1}},
        {"if": {"check": "DEMOGRAPHICS['group']", "is member of": ["control", "patient"]},
         "then": {"set": "DEMOGRAPHICS['in_study']", "from": "VARIABLE['x']"}},
        {"if": {"check": "DEMOGRAPHICS['group']", "matches": "control", "case_sensitive": True},
         "then": {"delete": "DEMOGRAPHICS['group']"}},
    ])
    assert rec.meta_data["in_study"] == 1 and rec.meta_data["group"] == "Control"


def test_validation_reports_readable_errors():
    errors = validate_ruleset([
        {"set": "FILENAME['x']", "to": 1},
        {"if": {"check": "DEMOGRAHICS['age']", "contains": "1"}, "then": {"set": "VARIABLE['a']", "to": 1}},
        {"if": {"check": "FILENAME", "containz": "a"}, "then": {"set": "VARIABLE['a']", "to": 1}},
    ])
    assert "read-only" in errors[0]
    assert "Did you mean DEMOGRAPHICS" in errors[1]
    assert "Did you mean 'contains'" in errors[2]
    with pytest.raises(RuleError):
        apply_rules(_rec(BABY), [{"set": "FILENAME['x']", "to": 1}])


def test_json_recipe_round_trip_and_pipeline(tmp_path):
    from pyBrainAnalyzIR.pipelines.modules import demographics_rules

    recipe = tmp_path / "recipe.json"
    RuleSet([RELATIONSHIP, VISIT], name="PAIR study").to_json(recipe)
    assert json.loads(recipe.read_text())["rules"][0]["if"]["check"] == "FILENAME"
    assert "IF FILENAME contains ['baby'] THEN" in describe_ruleset(RuleSet.from_json(recipe))

    dataset = DataSet()
    dataset.dataset = [_rec(BABY), _rec(MOM)]
    job = demographics_rules()
    job.ruleset = str(recipe)
    job.run(dataset)
    assert [r.meta_data["relationship"] for r in dataset.dataset] == ["baby", "mother"]
    with pytest.raises(RuleError):
        job.ruleset = [{"set": "PATH['x']", "to": 1}]


def test_import_excel_action_matches_and_updates_demographics(tmp_path):
    import pandas as pd

    source = tmp_path / "demographics.xlsx"
    pd.DataFrame([
        {"subject": "sub-01", "session": "ses-1", "age": 5, "group": "control"},
        {"subject": "sub-02", "session": "ses-1", "age": 9, "group": "case"},
    ]).to_excel(source, index=False)
    recipe = [{
        "import": {"file": str(source), "match": ["subject", "session"]}
    }]
    rec = _rec("/data/sub-01.snirf", subject="sub-01", session="ses-1", age=4)

    assert not apply_rules(rec, recipe)
    assert rec.meta_data["age"] == 5
    assert rec.meta_data["group"] == "control"

    missing = _rec("/data/sub-03.snirf", subject="sub-03", session="ses-1")
    warnings = apply_rules(missing, recipe)
    assert "No row" in warnings[0]
    assert "import" in describe_ruleset(recipe)


def test_import_excel_action_ignores_blank_cells_and_warns_on_duplicate_matches(tmp_path):
    import pandas as pd

    source = tmp_path / "duplicate.xlsx"
    pd.DataFrame([
        {"subject": "sub-01", "age": None, "group": "control"},
        {"subject": "sub-01", "age": 5, "group": "case"},
    ]).to_excel(source, index=False)
    recipe = [{"import": {"file": str(source), "match": ["subject"]}}]
    rec = _rec("/data/sub-01.snirf", subject="sub-01", age=2)

    warnings = apply_rules(rec, recipe)
    assert "2 rows" in warnings[0]
    assert rec.meta_data["age"] == 2
    assert "group" not in rec.meta_data


def test_import_excel_action_matches_on_virtual_filename_column(tmp_path):
    import pandas as pd

    source = tmp_path / "by_filename.xlsx"
    pd.DataFrame([
        {"filename": "sub-01.snirf", "age": 5},
        {"filename": "sub-02.snirf", "age": 9},
    ]).to_excel(source, index=False)
    rec = _rec("/data/sub-01.snirf", subject="participant-1")

    warnings = apply_rules(rec, [{
        "import": {"file": str(source), "match": ["filename"]}
    }])

    assert not warnings
    assert rec.meta_data["age"] == 5
    assert "filename" not in rec.meta_data
