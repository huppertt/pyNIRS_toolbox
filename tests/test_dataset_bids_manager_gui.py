from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtWidgets")

import h5py  # noqa: E402
import pandas as pd  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QSplitter  # noqa: E402

from pyBrainAnalyzIR.vis.dataset_bids_manager import (  # noqa: E402
    DatasetBidsManager,
    DatasetImportWindow,
    _recording_inventory,
    _scan_file,
)
from pyBrainAnalyzIR.utils.rules_helpers import RuleSet  # noqa: E402

pytestmark = [pytest.mark.requires_qt, pytest.mark.usefixtures("qt_app")]


def test_inventory_reads_only_snirf_metadata_and_array_shapes(tmp_path):
    source = tmp_path / "sub-01_task-test.snirf"
    _write_snirf(source)

    row = _recording_inventory(source)

    assert row["File"] == "sub-01_task-test.snirf"
    assert row["Subject"] == "sub-01"
    assert row["Group"] == "control"
    assert row["Age"] == "25"
    assert row["Gender"] == "F"
    assert row["Duration (s)"] == "1"
    assert row["Channels"] == "2"
    assert row["tap"] == 2
    assert row["rest"] == 1
    assert row["_variables"] == {
        "Scan duration (s)": "1",
        "tap": 2,
        "rest": 1,
    }
    assert row["_demographics"]["subject"] == "sub-01"
    assert row["_demographics"]["session"] == "baseline"
    assert row["_demographics"]["task"] == "tapping"
    assert row["_demographics"]["run"] == "01"
    assert row["_demographics"]["custom"] == "retained"


def _write_snirf(path, nested_recording_group=False, wrapped_collections=False):
    with h5py.File(path, "w") as snirf:
        nirs_container = snirf.create_group("nirs")
        nirs = (
            nirs_container.create_group("nirs1")
            if nested_recording_group
            else nirs_container
        )
        tags = nirs.create_group("metaDataTags")
        tags.create_dataset("SubjectID", data="sub-01")
        tags.create_dataset("Group", data="control")
        tags.create_dataset("SubjectAge", data="25")
        tags.create_dataset("SubjectSex", data="F")
        for key, value in {
            "session": "baseline", "TaskName": "tapping", "run": "01",
            "custom": "retained",
        }.items():
            tags.create_dataset(key, data=value)
        data = (
            nirs.create_group("data").create_group("data1")
            if wrapped_collections
            else nirs.create_group("data1")
        )
        data.create_dataset("dataTimeSeries", shape=(3, 2), dtype="f")
        data.create_dataset("time", data=[0.0, 0.5, 1.0])
        stimuli = nirs.create_group("stim") if wrapped_collections else nirs
        for index, name in enumerate(("tap", "tap", "rest"), 1):
            event = stimuli.create_group(f"stim{index}")
            event.create_dataset("name", data=name)
            event.create_dataset("data", shape=(1, 3), dtype="f")


def test_inventory_also_supports_nested_recording_groups(tmp_path):
    source = tmp_path / "nested.snirf"
    _write_snirf(source, nested_recording_group=True)

    row = _recording_inventory(source)

    assert row["Channels"] == "2"
    assert row["tap"] == 2


def test_inventory_uses_subject_alias_and_filename_fallback(tmp_path):
    source = tmp_path / "source-subject.snirf"
    _write_snirf(source)
    with h5py.File(source, "r+") as snirf:
        del snirf["nirs/metaDataTags/SubjectID"]
        snirf["nirs/metaDataTags"].create_dataset("subj", data="participant-7")

    assert _recording_inventory(source)["Subject"] == "participant-7"

    with h5py.File(source, "r+") as snirf:
        del snirf["nirs/metaDataTags/subj"]

    assert _recording_inventory(source)["Subject"] == "source-subject"


def test_inventory_supports_wrapped_data_and_stim_groups(tmp_path):
    source = tmp_path / "wrapped.snirf"
    _write_snirf(source, wrapped_collections=True)

    row = _recording_inventory(source)

    assert row["Duration (s)"] == "1"
    assert row["Channels"] == "2"
    assert row["tap"] == 2


def test_import_table_extends_stimulus_columns_and_checks_import_by_default():
    window = DatasetImportWindow()

    window.add_rows([{"File": "one.snirf", "tap": 2}])
    window.add_rows([{"File": "two.snirf", "rest": 1}])

    headers = [
        window.table.horizontalHeaderItem(i).text()
        for i in range(window.table.columnCount())
    ]
    assert headers[:3] == ["import", "Error", "File"]
    assert headers[-2:] == ["tap", "rest"]
    assert window.table.item(0, 0).checkState().name == "Checked"
    assert window.table.item(1, headers.index("tap")).text() == ""
    header = window.table.horizontalHeader()
    assert header._group_for_section(3) == "Demographics"
    assert header._group_for_section(7) == "File Info"
    assert header._group_for_section(9) == "Stimulus"
    assert window.table.isColumnHidden(1)


def test_subject_column_sorts_without_recursive_item_comparison():
    window = DatasetImportWindow()
    window.add_rows([
        {"File": "one.snirf", "Subject": "sub-Z"},
        {"File": "two.snirf", "Subject": "sub-A"},
        {"File": "three.snirf", "Subject": "sub-M"},
    ])

    subject_column = 3
    window.table.sortItems(subject_column, Qt.AscendingOrder)

    assert [
        window.table.item(row, subject_column).text()
        for row in range(window.table.rowCount())
    ] == ["sub-A", "sub-M", "sub-Z"]


def test_failed_scan_is_visible_unselected_and_rescannable(tmp_path):
    source = tmp_path / "bad.snirf"
    source.write_text("not a SNIRF file")
    window = DatasetImportWindow()

    failed = _scan_file(source)
    window.add_rows([failed])

    assert failed["import"] is False
    assert window.table.item(0, 1).text() == "Error reading file"
    assert "OSError" in window.table.item(0, 1).toolTip()
    assert window.table.item(0, 1).foreground().color().name() == "#ff0000"
    assert window.table.item(0, 0).checkState().name == "Unchecked"
    assert not window.table.isColumnHidden(1)

    _write_snirf(source)
    window.rescan_file(source)

    assert window.table.item(0, 1).text() == ""
    assert window.table.item(0, 0).checkState().name == "Checked"
    assert window.table.isColumnHidden(1)


def test_import_dialog_accept_and_cancel_close():
    window = DatasetImportWindow()
    window.show()

    window.accept_button.click()
    assert not window.isVisible()

    cancel_window = DatasetImportWindow()
    cancel_window.show()
    cancel_window.button_box.button(QDialogButtonBox.Cancel).click()
    assert not cancel_window.isVisible()


def test_main_window_file_menu_opens_import_window(tmp_path):
    window = DatasetBidsManager(tmp_path)
    window.show()
    dialog = window.open_import_window()

    assert window.import_window is not None
    assert window.import_window.isVisible()
    assert dialog.windowTitle() == "Import data"
    window.close()


def test_accepting_import_adds_selected_files_to_demographics_table(tmp_path):
    window = DatasetBidsManager(tmp_path)
    window.show()
    dialog = window.open_import_window()
    dialog.add_rows([
        {
            "File": "run-1.snirf", "Subject": "sub-1",
            "_path": str(tmp_path / "run-1.snirf"),
        },
        {
            "File": "run-2.snirf", "Subject": "sub-1",
            "_path": str(tmp_path / "run-2.snirf"),
        },
        {
            "File": "run-3.snirf", "Subject": "sub-2",
            "_path": str(tmp_path / "run-3.snirf"),
        },
        {
            "File": "bad.snirf", "Subject": "", "Error": "Error reading file",
            "import": False, "_path": str(tmp_path / "bad.snirf"),
        },
    ])
    dialog.accept_button.click()

    assert not dialog.isVisible()
    assert window.table.rowCount() == 3
    assert [window.table.horizontalHeaderItem(i).text() for i in range(5)] == [
        "filename", "subject", "session", "task", "run",
    ]
    assert sorted(window.table.item(i, 1).text() for i in range(3)) == [
        "sub-1", "sub-1", "sub-2",
    ]
    assert window.table.horizontalHeaderItem(5).text() == "exclude"
    assert [window.table.item(i, 5).text() for i in range(3)] == ["False"] * 3
    assert window.tabs.tabText(0) == "Edit Demographics"
    window.add_imported_rows(dialog.selected_rows())
    assert window.table.rowCount() == 3
    window.close()


def _main_with_files(tmp_path):
    window = DatasetBidsManager(tmp_path)
    window.add_imported_rows([
        {"File": name, "_path": str(tmp_path / name), "Subject": subject}
        for name, subject in [
            ("4058-pair-v1-baby_001.snirf", "baby"),
            ("4058-pair-v1-mom_001.snirf", "mom"),
        ]
    ])
    return window


def test_builder_conditions_update_demographics_and_keep_sorted_rows_aligned(tmp_path):
    window = _main_with_files(tmp_path)
    window.table.sortItems(0, Qt.DescendingOrder)
    builder = window.rule_builder
    condition = builder.conditions[0]
    condition.value.setText("baby")
    second = builder.add_condition()
    second.source.keyword.setCurrentText("DEMOGRAPHICS")
    second.source.field.setCurrentText("subject")
    second.operator.setCurrentText("matches")
    second.value.setText("baby")
    third = builder.add_condition()
    third.join.setCurrentText("OR")
    third.value.setText("not-present")
    builder.target.field.setCurrentText("relationship")
    builder.value.setText("child")
    window.add_rule_button.click()

    assert len(window.ruleset) == 1
    assert "AND" in window.rules_view.item(0).toolTip()
    assert "OR" in window.rules_view.item(0).toolTip()
    assert window.demographics[0]["relationship"] == "child"
    assert "relationship" not in window.demographics[1]
    headers = [window.table.horizontalHeaderItem(i).text() for i in range(window.table.columnCount())]
    column = headers.index("relationship")
    values = {window.table.item(i, 0).text(): window.table.item(i, column).text()
              for i in range(window.table.rowCount())}
    assert values["4058-pair-v1-baby_001.snirf"] == "child"
    assert values["4058-pair-v1-mom_001.snirf"] == ""
    assert "relationship" in builder.conditions[0].source._fields["DEMOGRAPHICS"]
    window.close()


def test_split_variables_copy_pipeline_and_new_imports(tmp_path):
    window = _main_with_files(tmp_path)
    builder = window.rule_builder
    builder.always.setChecked(True)
    builder.action.setCurrentIndex(builder.action.findData("split"))
    builder.pattern.setText("{pair}-pair-{visit}-{relationship}_{scan}.snirf")
    builder.target.keyword.setCurrentText("VARIABLE")
    window.add_rule_button.click()

    assert window.demographics[0]["subject"] == "baby"
    assert "pair" not in window.demographics[0]
    assert builder.source._fields["VARIABLE"] == ["pair", "visit", "relationship", "scan"]
    builder.action.setCurrentIndex(builder.action.findData("copy"))
    builder.source.keyword.setCurrentText("VARIABLE")
    builder.source.field.setCurrentText("visit")
    builder.target.keyword.setCurrentText("DEMOGRAPHICS")
    builder.target.field.setCurrentText("session")
    window.add_rule_button.click()
    assert [d["session"] for d in window.demographics] == ["v1", "v1"]

    window.add_imported_rows([
        {"File": "4060-pair-v2-baby_002.snirf",
         "_path": str(tmp_path / "4060-pair-v2-baby_002.snirf"),
         "_demographics": {"subject": "new", "custom": "kept"}},
        {"File": "unmatched.snirf", "_path": str(tmp_path / "unmatched.snirf")},
    ])
    assert window.demographics[2]["session"] == "v2"
    assert window.demographics[2]["custom"] == "kept"
    assert window.demographics[3]["session"] == ""
    assert "unmatched.snirf" in window.rule_messages.toPlainText()
    assert "does not fit" in window.rule_messages.toPlainText()
    assert window._source_rows[0]["_demographics"]["session"] == ""
    window.close()


def test_invalid_rule_does_not_change_table_or_pipeline(tmp_path, monkeypatch):
    window = _main_with_files(tmp_path)
    messages = []
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QMessageBox.warning",
        lambda parent, title, text: messages.append(text),
    )
    builder = window.rule_builder
    builder.always.setChecked(True)
    builder.action.setCurrentIndex(builder.action.findData("split"))
    builder.pattern.setText("no placeholders")
    window.add_rule_button.click()
    assert len(window.ruleset) == 0
    assert "placeholders" in messages[0]
    assert window.table.rowCount() == 2
    assert window.demographics[0]["subject"] == "baby"
    window.close()


def test_runtime_error_keeps_existing_recipe_and_preview(tmp_path, monkeypatch):
    window = _main_with_files(tmp_path)
    messages = []
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QMessageBox.warning",
        lambda parent, title, text: messages.append(text),
    )
    builder = window.rule_builder
    builder.always.setChecked(True)
    builder.target.field.setCurrentText("run")
    builder.value.setText("2")
    window.add_rule_button.click()
    assert window.demographics[0]["run"] == 2

    builder.always.setChecked(False)
    condition = builder.conditions[0]
    condition.operator.setCurrentText("matches pattern")
    condition.value.setText("[")
    builder.value.setText("3")
    window.add_rule_button.click()

    assert messages
    assert len(window.ruleset) == 1
    assert window.demographics[0]["run"] == 2
    assert window.table.item(0, 4).text() == "2"
    window.close()


def test_constant_demographics_hidden_by_default_with_fixed_columns_visible(tmp_path):
    window = DatasetBidsManager(tmp_path)
    window.add_imported_rows([
        {
            "File": f"file-{index}.snirf", "_path": str(tmp_path / f"file-{index}.snirf"),
            "_demographics": {
                "subject": f"sub-{index}", "session": "ses-01",
                "task": "rest", "run": "1", "AuroraVersion": "1.4.0",
                "site": "Boston" if index == 1 else "Chicago",
            },
        }
        for index in (1, 2)
    ])
    headers = [
        window.table.horizontalHeaderItem(i).text()
        for i in range(window.table.columnCount())
    ]
    assert headers[:5] == ["filename", "subject", "session", "task", "run"]
    assert "AuroraVersion" not in headers
    assert "site" in headers
    for column in ("session", "task", "run"):
        assert column in headers

    window.show_all_checkbox.setChecked(True)
    headers = [
        window.table.horizontalHeaderItem(i).text()
        for i in range(window.table.columnCount())
    ]
    assert "AuroraVersion" in headers
    assert "AuroraVersion" in window.rule_builder.conditions[0].source._fields["DEMOGRAPHICS"]
    window.close()


def test_rules_context_operations_replay_in_new_order(tmp_path):
    window = _main_with_files(tmp_path)
    window.ruleset = RuleSet([
        {"set": "DEMOGRAPHICS['label']", "to": "first"},
        {"set": "DEMOGRAPHICS['label']", "to": "last"},
    ])
    assert window._apply_recipe(window.ruleset, window._source_rows)
    window._refresh_rules_view()
    assert window.demographics[0]["label"] == "last"

    window.move_rule(0, 1)
    assert window.demographics[0]["label"] == "first"
    assert "last" in window.rules_view.item(0).text()
    window.remove_rule(1)
    assert len(window.ruleset) == 1
    assert window.demographics[0]["label"] == "last"
    assert window.rules_view.count() == 1
    window.close()


def test_rules_json_export_and_import_replays_pipeline(tmp_path, monkeypatch):
    window = _main_with_files(tmp_path)
    rules_path = tmp_path / "reusable-rules.json"
    window.ruleset = RuleSet([
        {"set": "DEMOGRAPHICS['label']", "to": "reused"}
    ])
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QFileDialog.exec",
        lambda dialog: 1,
    )
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QFileDialog.selectedFiles",
        lambda dialog: [str(rules_path)],
    )
    window._export_rules_json()
    assert rules_path.is_file()

    window.ruleset = RuleSet()
    assert window._apply_recipe(window.ruleset, window._source_rows)
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (str(rules_path), "JSON files (*.json)"),
    )
    window._import_rules_json()

    assert len(window.ruleset) == 1
    assert [row["label"] for row in window.demographics] == ["reused", "reused"]
    assert window.rules_view.count() == 1
    window.close()


def test_rules_json_import_rejects_invalid_json_without_replacing_pipeline(
    tmp_path, monkeypatch
):
    window = _main_with_files(tmp_path)
    original = RuleSet([{"set": "DEMOGRAPHICS['label']", "to": "keep"}])
    window.ruleset = original
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text("{invalid json", encoding="utf-8")
    messages = []
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (str(invalid_path), "JSON files (*.json)"),
    )
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QMessageBox.warning",
        lambda parent, title, text: messages.append(text),
    )

    window._import_rules_json()

    assert list(window.ruleset) == list(original)
    assert messages
    window.close()


def test_builder_adds_else_if_condition_and_action(tmp_path):
    window = _main_with_files(tmp_path)
    builder = window.rule_builder
    primary = builder.conditions[0]
    primary.value.setText("baby")
    builder.target.field.setCurrentText("relationship")
    builder.value.setText("infant")

    builder.add_else_if()
    branch = builder.else_if_branches[0]
    branch_condition = branch["conditions"][0]
    branch_condition.value.setText("mom")
    branch["target"].field.setCurrentText("relationship")
    branch["value"].setText("mother")
    window.add_rule_button.click()

    assert len(window.ruleset) == 1
    rule = window.ruleset[0]
    assert rule["else if"][0]["if"]["contains"] == "mom"
    assert window.demographics[0]["relationship"] == "infant"
    assert window.demographics[1]["relationship"] == "mother"
    assert window.rules_view.count() == 1
    assert "ELSE IF" in window.rules_view.item(0).toolTip()
    window.close()


def test_table_change_value_adds_filename_membership_rule(tmp_path, monkeypatch):
    window = _main_with_files(tmp_path)
    window.table.selectRow(0)
    selected_file = window.table.item(0, 0).text()
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QInputDialog.getText",
        lambda *args, **kwargs: ("participant-new", True),
    )
    window._prompt_change_demographic("subject")

    assert len(window.ruleset) == 1
    rule = window.ruleset[0]
    assert rule["if"] == {
        "check": "FILENAME",
        "is member of": [selected_file],
    }
    assert rule["then"] == {
        "set": "DEMOGRAPHICS['subject']",
        "to": "participant-new",
    }
    values = {
        window.table.item(row, 0).text(): window.table.item(row, 1).text()
        for row in range(window.table.rowCount())
    }
    other_file = next(name for name in values if name != selected_file)
    assert values[selected_file] == "participant-new"
    assert values[other_file] in {"baby", "mom"}
    window.close()


def test_table_change_value_cancel_does_not_add_rule(tmp_path, monkeypatch):
    window = _main_with_files(tmp_path)
    window.table.selectRow(0)
    monkeypatch.setattr(
        "pyBrainAnalyzIR.vis.dataset_bids_manager.QInputDialog.getText",
        lambda *args, **kwargs: ("ignored", False),
    )
    window._prompt_change_demographic("subject")

    assert len(window.ruleset) == 0
    window.close()


def test_variables_table_displays_duration_and_events_and_stays_row_aligned(tmp_path):
    window = DatasetBidsManager(tmp_path)
    window.add_imported_rows([
        {
            "File": "a.snirf", "_path": str(tmp_path / "a.snirf"),
            "_demographics": {"subject": "sub-a"},
            "_variables": {"Scan duration (s)": "12.5", "tap": 3},
        },
        {
            "File": "b.snirf", "_path": str(tmp_path / "b.snirf"),
            "_demographics": {"subject": "sub-b"},
            "_variables": {"Scan duration (s)": "8", "rest": 1},
        },
    ])
    headers = [
        window.variables_table.horizontalHeaderItem(i).text()
        for i in range(window.variables_table.columnCount())
    ]
    assert headers == ["Scan duration (s)", "tap", "rest"]
    assert window.variables_panel.isVisible() is False
    window.show()
    assert window.variables_panel.isVisible()
    assert window.variables_table.item(0, 0).text() == "12.5"
    assert window.variables_table.item(0, 2).text() == ""
    assert window.variables_table.item(1, 1).text() == ""

    window.variables_table.horizontalHeader().sectionClicked.emit(0)
    rows = [
        (
            window.table.item(index, 0).text(),
            window.table.item(index, 1).text(),
            window.variables_table.item(index, 0).text(),
        )
        for index in range(2)
    ]
    assert rows == [("b.snirf", "sub-b", "8"), ("a.snirf", "sub-a", "12.5")]
    window.close()


def test_variable_condition_selector_lists_imported_variables_and_uses_them(tmp_path):
    window = DatasetBidsManager(tmp_path)
    window.add_imported_rows([
        {
            "File": "a.snirf", "_path": str(tmp_path / "a.snirf"),
            "_demographics": {"subject": "sub-a"},
            "_variables": {"Scan duration (s)": "12.5", "tap": 3},
        },
        {
            "File": "b.snirf", "_path": str(tmp_path / "b.snirf"),
            "_demographics": {"subject": "sub-b"},
            "_variables": {"Scan duration (s)": "8", "rest": 1},
        },
    ])
    condition = window.rule_builder.conditions[0]
    condition.source.keyword.setCurrentText("VARIABLE")
    field_selector = condition.source.field
    available = [
        field_selector.itemText(index)
        for index in range(field_selector.count())
    ]
    assert field_selector.isEditable()
    assert available == ["Scan duration (s)", "tap", "rest"]

    field_selector.setCurrentText("tap")
    condition.operator.setCurrentText("greater than")
    condition.value.setText("2")
    window.rule_builder.target.field.setCurrentText("has_tapping")
    window.rule_builder.value.setText("yes")
    window.add_rule_button.click()

    assert window.demographics[0]["has_tapping"] == "yes"
    assert "has_tapping" not in window.demographics[1]
    window.close()


def test_current_selection_condition_is_snapshotted_when_rule_is_added(tmp_path):
    window = _main_with_files(tmp_path)
    window.table.selectRow(0)
    selected_file = window.table.item(0, 0).text()
    condition = window.rule_builder.conditions[0]
    condition.source.keyword.setCurrentText("Current Selection")
    window.rule_builder.target.field.setCurrentText("selected")
    window.rule_builder.value.setText("yes")
    window.add_rule_button.click()

    assert window.ruleset[0]["if"] == {
        "check": "FILENAME",
        "is member of": [selected_file],
    }
    assert "selected" in window.demographics[0]
    assert "selected" not in window.demographics[1]

    window.add_imported_rows([{
        "File": "new-file.snirf",
        "_path": str(tmp_path / "new-file.snirf"),
        "_demographics": {"subject": "new"},
    }])
    assert "selected" not in window.demographics[2]
    window.close()


def test_excel_template_export_and_import_are_replayable_rules(tmp_path, monkeypatch):
    window = _main_with_files(tmp_path)
    template = tmp_path / "template.xlsx"
    assert window.export_template_table_to_excel(template) == template
    exported = pd.read_excel(template)
    assert list(exported.columns[:6]) == [
        "filename", "subject", "session", "task", "run", "exclude",
    ]
    assert exported.exclude.tolist() == [False, False]

    source = tmp_path / "edits.xlsx"
    pd.DataFrame([
        {"subject": "baby", "age": 0.5, "group": "pair"},
        {"subject": "mom", "age": 31, "group": "pair"},
    ]).to_excel(source, index=False)
    offered = {}

    def choose_match_columns(columns):
        offered.update(columns)
        return ["subject"]

    monkeypatch.setattr(window, "_choose_excel_match_columns", choose_match_columns)
    assert window.import_table_from_excel(source)
    assert offered == {
        "subject": "subject", "age": "age", "group": "group",
    }
    assert window.ruleset[-1] == {
        "name": "Import demographics from edits.xlsx",
        "import": {"file": str(source.resolve()), "match": ["subject"]},
    }
    assert [demo["age"] for demo in window.demographics] == [0.5, 31]
    assert window.demographics[0]["group"] == "pair"
    assert "import" in window.rules_view.item(window.rules_view.count() - 1).toolTip()
    window.close()


def test_excel_context_menu_opens_non_native_file_dialogs(tmp_path, monkeypatch):
    window = _main_with_files(tmp_path)
    template = tmp_path / "demographics.xlsx"
    source = tmp_path / "source.xlsx"
    pd.DataFrame({"subject": ["baby"], "age": [30]}).to_excel(source, index=False)
    selected_path = {"value": None}
    dialog_modes = []

    def run_file_dialog(dialog):
        assert dialog.testOption(QFileDialog.DontUseNativeDialog)
        dialog_modes.append(dialog.acceptMode())
        return QFileDialog.Accepted

    monkeypatch.setattr(QFileDialog, "exec", run_file_dialog)
    monkeypatch.setattr(
        QFileDialog, "selectedFiles", lambda dialog: [selected_path["value"]]
    )
    monkeypatch.setattr(
        window, "_choose_excel_match_columns", lambda columns: ["subject"]
    )

    export_menu = window._demographics_context_menu()
    selected_path["value"] = str(template)
    export_menu.actions()[0].trigger()
    assert template.is_file()

    selected_path["value"] = str(source)
    import_menu = window._demographics_context_menu()
    next(
        action for action in import_menu.actions()
        if action.text() == "Import table from Excel"
    ).trigger()
    assert window.ruleset
    assert dialog_modes == [
        QFileDialog.AcceptSave, QFileDialog.AcceptOpen,
    ]
    window.close()


def test_excel_match_picker_includes_filename_without_demographics_field(tmp_path, monkeypatch):
    window = _main_with_files(tmp_path)
    source = tmp_path / "by_filename.xlsx"
    pd.DataFrame([
        {"filename": "4058-pair-v1-baby_001.snirf", "age": 0.5},
        {"filename": "4058-pair-v1-mom_001.snirf", "age": 31},
    ]).to_excel(source, index=False)
    offered = {}
    monkeypatch.setattr(
        window, "_choose_excel_match_columns",
        lambda columns: (offered.update(columns) or ["filename"]),
    )

    assert window.import_table_from_excel(source)

    assert offered["filename"] == "filename"
    assert [demo["age"] for demo in window.demographics] == [0.5, 31]
    assert "filename" not in window.demographics[0]
    window.close()


def test_demographics_context_menu_offers_excel_actions_and_blank_area(tmp_path):
    window = DatasetBidsManager(tmp_path)
    actions = [action.text() for action in window._demographics_context_menu().actions()
               if not action.isSeparator()]
    assert actions == [
        "Export template table to Excel",
        "Import table from Excel",
        "Add Metadata Units and Descriptions",
        "Add Additional BIDS Variables",
        "Mark selected files for deletion from BIDS",
        "Cancel deletion of selected files",
    ]
    assert window.bids_menu.title() == "Add BIDS Information"
    assert [action.text() for action in window.bids_menu.actions()] == actions[2:4]
    assert [window.tabs.tabText(index) for index in range(window.tabs.count())] == [
        "Edit Demographics", "Edit Stimulus/Events", "Edit BIDS ReadME",
        "Edit Dataset Description",
    ]
    assert window.export_button.text() == "Export Data to BIDS"
    assert not window.export_button.isEnabled()
    window.table.setColumnCount(1)
    window.table.setHorizontalHeaderLabels(["filename"])
    window.table.horizontalHeader().setContextMenuPolicy(Qt.CustomContextMenu)
    assert window.table.contextMenuPolicy() == Qt.CustomContextMenu
    assert window.table.horizontalHeader().contextMenuPolicy() == Qt.CustomContextMenu
    window.close()


def _write_bids_ready_snirf(path, run="01", extra_samples=0):
    _write_snirf(path)
    with h5py.File(path, "a") as snirf:
        nirs = snirf["nirs"]
        del nirs["metaDataTags/run"]
        nirs["metaDataTags"].create_dataset("run", data=run)
        probe = nirs.create_group("probe")
        probe.create_dataset("sourcePos3D", data=[[0.0, 0.0, 0.0]])
        probe.create_dataset("detectorPos3D", data=[[30.0, 0.0, 0.0]])
        probe.create_dataset("wavelengths", data=[760.0, 850.0])
        for index, wavelength in enumerate((1, 2), 1):
            measurement = nirs["data1"].create_group(f"measurementList{index}")
            measurement.create_dataset("sourceIndex", data=1)
            measurement.create_dataset("detectorIndex", data=1)
            measurement.create_dataset("wavelengthIndex", data=wavelength)
            measurement.create_dataset("dataType", data=1)
        if extra_samples:
            nirs["data1"].create_dataset("padding", shape=(extra_samples,), dtype="f")


def _export_window(tmp_path, monkeypatch, runs=("01",)):
    from PySide6.QtWidgets import QMessageBox

    messages = []
    monkeypatch.setattr(QMessageBox, "information",
                        lambda *args, **kwargs: messages.append(args[2]))
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda *args, **kwargs: messages.append(args[2]))
    source_folder = tmp_path / "source"
    source_folder.mkdir(exist_ok=True)
    rows = []
    for run in runs:
        source = source_folder / f"rec_run{run}.snirf"
        _write_bids_ready_snirf(source, run=run)
        rows.append(_scan_file(source))
    root = tmp_path / "bids"
    root.mkdir(exist_ok=True)
    window = DatasetBidsManager(root)
    window.add_imported_rows(rows)
    return window, root, messages


def test_export_to_empty_bids_folder_then_reopen_loads_metadata(tmp_path, monkeypatch):
    window, root, messages = _export_window(tmp_path, monkeypatch)
    assert window.export_button.text() == "Export Data to BIDS"
    assert window.export_button.isEnabled()
    window.readme_editor.editors["Overview"].setPlainText("My study")
    window.column_descriptions["custom"] = "A custom field"

    assert window.export_to_bids()

    prefix = root / "sub-01" / "ses-baseline" / "sub-01_ses-baseline_task-tapping_run-01"
    assert prefix.with_name(prefix.name + "_nirs.snirf").is_file()
    events = pd.read_csv(prefix.with_name(prefix.name + "_events.tsv"), sep="\t")
    assert sorted(events["trial_type"]) == ["rest", "tap", "tap"]
    channels = pd.read_csv(prefix.with_name(prefix.name + "_channels.tsv"), sep="\t")
    assert list(channels["wavelength_nominal"]) == [760.0, 850.0]
    participants = pd.read_csv(root / "participants.tsv", sep="\t")
    assert participants.loc[0, "custom"] == "retained"
    assert window.export_button.text() == "Update BIDS Data"
    window.close()

    reopened = DatasetBidsManager(root)
    assert reopened.export_button.text() == "Update BIDS Data"
    assert len(reopened._source_rows) == 1
    demographics = reopened.demographics[0]
    assert (demographics["subject"], demographics["task"], demographics["run"]) == (
        "01", "tapping", "01"
    )
    assert demographics["custom"] == "retained"
    assert reopened._source_rows[0]["_variables"]["tap"] == 2
    assert reopened.readme_editor.editors["Overview"].toPlainText() == "My study"
    assert reopened.column_descriptions["custom"] == "A custom field"
    messages.clear()
    assert not reopened.export_to_bids()
    assert messages == ["The BIDS folder is already up to date."]
    reopened.close()


def test_export_persists_demographics_rules_and_reloads_them(tmp_path, monkeypatch):
    window, root, _ = _export_window(tmp_path, monkeypatch)
    window.ruleset = RuleSet(
        [{"set": "DEMOGRAPHICS['saved_rule_value']", "to": "restored"}],
        name="BIDS import rules",
        description="Rules used to import this dataset.",
    )
    saved_rules = root / "analysis" / "bids_import" / "demographics_rules.json"

    assert window.export_to_bids()
    assert saved_rules.is_file()
    stored = RuleSet.from_json(str(saved_rules))
    assert stored.name == "BIDS import rules"
    assert stored.description == "Rules used to import this dataset."
    assert list(stored) == list(window.ruleset)
    window.close()

    reopened = DatasetBidsManager(root)
    assert list(reopened.ruleset) == list(stored)
    assert reopened.ruleset.name == stored.name
    assert reopened.demographics[0]["saved_rule_value"] == "restored"
    assert reopened.rules_view.count() == 1
    reopened.close()


def test_background_load_restores_demographics_rules(tmp_path, monkeypatch):
    window, root, _ = _export_window(tmp_path, monkeypatch)
    window.ruleset = RuleSet([
        {"set": "DEMOGRAPHICS['loaded_in_background']", "to": True}
    ])
    assert window.export_to_bids()
    window.close()

    loaded = DatasetBidsManager(root, background_load=True)
    loaded.start_background_load()
    _wait_for_background_load(loaded)
    assert not loaded._load_incomplete
    assert list(loaded.ruleset) == [
        {"set": "DEMOGRAPHICS['loaded_in_background']", "to": True}
    ]
    assert loaded.demographics[0]["loaded_in_background"] is True
    loaded.close()


def test_changed_saved_rules_are_confirmed_before_overwrite(tmp_path, monkeypatch):
    window, root, _ = _export_window(tmp_path, monkeypatch)
    window.ruleset = RuleSet([{"set": "DEMOGRAPHICS['version']", "to": 1}])
    assert window.export_to_bids()
    rules_path = root / "analysis" / "bids_import" / "demographics_rules.json"
    original = rules_path.read_text(encoding="utf-8")

    window.ruleset = RuleSet([{"set": "DEMOGRAPHICS['version']", "to": 2}])
    prompts = []
    monkeypatch.setattr(
        window, "_confirm_bids_changes",
        lambda title, message: prompts.append(message) or False,
    )
    assert not window.export_to_bids()
    assert rules_path.read_text(encoding="utf-8") == original
    assert "analysis/bids_import/demographics_rules.json" in prompts[0]

    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: True)
    assert window.export_to_bids()
    assert RuleSet.from_json(str(rules_path))[0]["to"] == 2
    window.close()


def test_update_asks_before_changing_existing_sidecars(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    window, root, _ = _export_window(tmp_path, monkeypatch)
    assert window.export_to_bids()
    window.change_demographic_value("custom", ["rec_run01.snirf"], "edited")
    questions = []
    monkeypatch.setattr(
        window, "_confirm_bids_changes",
        lambda title, message: (questions.append(message), False)[1],
    )

    assert not window.export_to_bids()
    assert "participants.tsv" in questions[0]
    assert pd.read_csv(root / "participants.tsv", sep="\t").loc[0, "custom"] == "retained"

    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: True)
    assert window.export_to_bids()
    assert pd.read_csv(root / "participants.tsv", sep="\t").loc[0, "custom"] == "edited"
    window.close()


def test_export_button_disabled_until_bids_fields_are_complete(tmp_path, monkeypatch):
    window, _, _ = _export_window(tmp_path, monkeypatch)
    window.change_demographic_value("session", ["rec_run01.snirf"], "")

    assert not window.export_button.isEnabled()
    assert "subject, session, task and run" in window.export_message.text()

    window.change_demographic_value("exclude", ["rec_run01.snirf"], "true")
    assert not window.export_button.isEnabled()
    window.change_demographic_value("session", ["rec_run01.snirf"], "baseline")
    assert window.export_button.isEnabled()
    window.close()


def test_size_conflict_can_rename_existing_bids_file(tmp_path, monkeypatch):
    window, root, _ = _export_window(tmp_path, monkeypatch)
    assert window.export_to_bids()
    replacement = tmp_path / "source" / "replacement.snirf"
    _write_bids_ready_snirf(replacement, run="01", extra_samples=500)
    window._source_rows = [_scan_file(replacement)]
    assert window._apply_recipe(window.ruleset, window._source_rows)
    window._refresh_table()
    monkeypatch.setattr(window, "_resolve_snirf_conflict", lambda conflict: "rename")
    monkeypatch.setattr(
        window, "_prompt_bids_entities",
        lambda conflict: {"subject": "01", "session": "baseline",
                          "task": "tapping", "run": "02"},
    )
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: True)

    assert window.export_to_bids()

    folder = root / "sub-01" / "ses-baseline"
    run1 = folder / "sub-01_ses-baseline_task-tapping_run-01_nirs.snirf"
    run2 = folder / "sub-01_ses-baseline_task-tapping_run-02_nirs.snirf"
    assert run1.stat().st_size == replacement.stat().st_size
    assert run2.is_file()
    assert (folder / "sub-01_ses-baseline_task-tapping_run-02_events.tsv").is_file()
    assert sorted(row["File"] for row in window._source_rows)[-1] == run2.name
    window.close()


@pytest.mark.parametrize("excluded_runs", [("01",), ("01", "02")])
def test_excluded_recordings_are_exported_and_flags_survive_reopening(
    tmp_path, monkeypatch, excluded_runs
):
    window, root, messages = _export_window(tmp_path, monkeypatch, runs=("01", "02"))
    window.change_demographic_value(
        "exclude", [f"rec_run{run}.snirf" for run in excluded_runs], "true"
    )
    assert window.export_button.isEnabled()
    assert window.export_to_bids()
    assert len(list(root.rglob("*_nirs.snirf"))) == 2
    scans_path = next(root.rglob("*_scans.tsv"))
    scans = pd.read_csv(scans_path, sep="\t")
    assert scans["exclude"].tolist() == [run in excluded_runs for run in ("01", "02")]
    for row in window._source_rows:
        target = next(root.rglob(f"*run-{row['_demographics']['run']}_nirs.snirf"))
        assert target.read_bytes() == Path(row["_path"]).read_bytes()
    window.close()

    reopened = DatasetBidsManager(root)
    flags = {demo["run"]: demo["exclude"] for demo in reopened.demographics}
    assert flags == {run: run in excluded_runs for run in ("01", "02")}
    messages.clear()
    assert not reopened.export_to_bids()
    assert messages == ["The BIDS folder is already up to date."]
    reopened.close()


def test_add_bids_variables_and_units_from_snirf_headers(tmp_path, monkeypatch):
    from pyBrainAnalyzIR.vis import dataset_bids_manager as module

    window, _, _ = _export_window(tmp_path, monkeypatch)
    window.add_bids_variables()

    demographics = window.demographics[0]
    assert demographics["NIRSChannelCount"] == 2
    assert demographics["NIRSSourceOptodeCount"] == 1
    assert demographics["RecordingDuration"] == 1.0
    assert demographics["SamplingFrequency"] == 2.0
    assert window.column_descriptions["RecordingDuration"]

    class FakeUnitsDialog:
        def __init__(self, columns, units, descriptions, parent):
            assert "custom" in columns and "subject" not in columns

        def exec(self):
            return module.QDialog.Accepted

        def selected_units(self):
            return {"age": "year"}

        def descriptions(self):
            return {"age": "Age at scan"}

    monkeypatch.setattr(module, "UnitsDialog", FakeUnitsDialog)
    window.show_all_checkbox.setChecked(True)
    window.edit_units_and_descriptions()

    assert window.column_units["age"] == "year"
    column = window._column_index("age")
    assert window.table.horizontalHeaderItem(column).toolTip() == "Units: year\nAge at scan"
    window.close()


def test_string_builder_action_in_primary_and_else_if_branches(tmp_path):
    window = _main_with_files(tmp_path)
    builder = window.rule_builder
    builder.always.setChecked(True)
    builder.action.setCurrentIndex(builder.action.findData("template"))
    builder.target.field.setCurrentText("subject")
    builder.value.setText("{pair}_{relationship}")
    assert builder.rule() == {
        "set": "DEMOGRAPHICS['subject']", "template": "{pair}_{relationship}"
    }
    builder.always.setChecked(False)
    builder.conditions[0].value.setText("baby")
    builder.add_else_if()
    branch = builder.else_if_branches[0]
    branch["conditions"][0].value.setText("mom")
    branch["action"].setCurrentIndex(branch["action"].findData("template"))
    branch["target"].field.setCurrentText("subject")
    branch["value"].setText("{pair}_mother")
    assert builder.rule()["else if"][0]["then"]["template"] == "{pair}_mother"
    window.close()


@pytest.mark.parametrize("field,value", [
    ("subject", "newsubject"), ("session", "followup"), ("task", "newtask"), ("run", "03"),
])
def test_existing_bids_entity_changes_are_confirmed_and_rename_files(
    tmp_path, monkeypatch, field, value
):
    from PySide6.QtWidgets import QMessageBox

    window, root, _ = _export_window(tmp_path, monkeypatch)
    assert window.export_to_bids()
    window.close()
    window = DatasetBidsManager(root)
    old = Path(window._source_rows[0]["_path"])
    original_bytes = old.read_bytes()
    custom_sidecar = old.with_name(old.name.replace("_nirs.snirf", "_custom.json"))
    custom_sidecar.write_text('{"custom": true}')
    window.show_all_checkbox.setChecked(True)
    window.change_demographic_value(field, [old.name], value)
    questions = []
    monkeypatch.setattr(
        window, "_confirm_bids_changes",
        lambda title, message: (questions.append(message), False)[1],
    )
    assert not window.export_to_bids()
    assert old.read_bytes() == original_bytes
    assert "Rename:" in questions[0]
    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: True)
    assert window.export_to_bids()
    new = Path(window._source_rows[0]["_path"])
    assert new != old and not old.exists()
    assert new.read_bytes() == original_bytes
    assert new.with_name(new.name.replace("_nirs.snirf", "_custom.json")).read_text() == (
        '{"custom": true}'
    )
    assert not custom_sidecar.exists()
    if field in {"subject", "session"}:
        assert not old.parent.exists()
    if field == "subject":
        assert pd.read_csv(root / "participants.tsv", sep="\t")["participant_id"].tolist() == [
            "sub-newsubject"
        ]
    scans = next(root.rglob("*_scans.tsv"))
    assert pd.read_csv(scans, sep="\t")["filename"].tolist() == [new.name]
    window.close()
    reopened = DatasetBidsManager(root)
    assert reopened.demographics[0][field] == value
    assert not reopened.export_to_bids()
    reopened.close()


@pytest.mark.parametrize("delete_all", [False, True])
def test_deletions_are_pending_confirmed_and_keep_other_files(tmp_path, monkeypatch, delete_all):
    from PySide6.QtWidgets import QMessageBox

    window, root, _ = _export_window(tmp_path, monkeypatch, runs=("01", "02"))
    assert window.export_to_bids()
    window.close()
    window = DatasetBidsManager(root)
    originals = [Path(row["_path"]) for row in window._source_rows]
    unrelated = originals[0].parent / "keep.txt"
    unrelated.write_text("keep me")
    window.table.selectRow(0)
    if delete_all:
        window.table.selectAll()
    window.mark_selected_for_deletion()
    assert "[DELETE]" in window.table.item(0, 0).text()
    assert window.export_button.isEnabled()
    assert all(path.exists() for path in originals)
    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: False)
    assert not window.export_to_bids()
    assert all(path.exists() for path in originals)
    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: True)
    assert window.export_to_bids()
    assert not originals[0].exists()
    assert unrelated.read_text() == "keep me"
    assert len(window._source_rows) == (0 if delete_all else 1)
    if delete_all:
        assert not list(root.rglob("*_nirs.snirf"))
        assert not list(root.rglob("*_events.tsv"))
        assert not list(root.rglob("*_scans.tsv"))
        assert pd.read_csv(root / "participants.tsv", sep="\t").empty
    else:
        assert originals[1].exists()
        scans = pd.read_csv(next(root.rglob("*_scans.tsv")), sep="\t")
        assert scans["filename"].tolist() == [originals[1].name]
        assert list(root.rglob("*_optodes.tsv"))
    window.close()


def test_existing_run_names_can_be_swapped_without_overwriting_raw_data(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    window, root, _ = _export_window(tmp_path, monkeypatch, runs=("01", "02"))
    assert window.export_to_bids()
    window.close()
    window = DatasetBidsManager(root)
    paths = [Path(row["_path"]) for row in window._source_rows]
    with h5py.File(paths[0], "a") as snirf:
        snirf.create_dataset("unique_padding", shape=(500,), dtype="f")
    original = {path.name: path.read_bytes() for path in paths}
    for row in window._source_rows:
        row["_demographics"]["run"] = "02" if "run-01" in row["File"] else "01"
    assert window._apply_recipe(window.ruleset, window._source_rows)
    window._refresh_table()
    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: True)
    assert window.export_to_bids()
    assert paths[0].read_bytes() == original[paths[1].name]
    assert paths[1].read_bytes() == original[paths[0].name]
    assert not list(root.rglob(".bids-move-*"))
    window.close()


def test_cancel_deletion_restores_table_and_empty_folders_are_removed(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    window, root, _ = _export_window(tmp_path, monkeypatch)
    assert window.export_to_bids()
    window.close()


def test_deleting_recording_prunes_empty_nested_subject_folders(tmp_path, monkeypatch):
    window, root, _ = _export_window(tmp_path, monkeypatch, runs=("01", "02"))
    assert window.export_to_bids()
    window.close()
    window = DatasetBidsManager(root)
    window.table.selectRow(0)
    window.mark_selected_for_deletion()
    subject = root / "sub-01"
    empty_nested = subject / "ses-baseline" / "empty" / "nested"
    empty_nested.mkdir(parents=True)
    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: True)

    assert window.export_to_bids()

    assert not empty_nested.exists()
    assert not empty_nested.parent.exists()
    assert subject.exists()
    assert len(list(subject.rglob("*_nirs.snirf"))) == 1
    window.close()
    window = DatasetBidsManager(root)
    window.table.selectRow(0)
    window.mark_selected_for_deletion()
    window.table.selectRow(0)
    window.mark_selected_for_deletion(False)
    assert not window._pending_deletions
    assert "[DELETE]" not in window.table.item(0, 0).text()
    window.table.selectRow(0)
    window.mark_selected_for_deletion()
    monkeypatch.setattr(window, "_confirm_bids_changes", lambda title, message: True)
    assert window.export_to_bids()
    assert not (root / "sub-01").exists()
    assert root.exists()
    window.close()


def test_bids_change_confirmation_scrolls_and_keeps_buttons_visible(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QScrollArea

    window = DatasetBidsManager(tmp_path)
    captured = {}

    def fake_exec(dialog):
        captured["dialog"] = dialog
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    message = "\n".join(f"changed/file-{index}.tsv" for index in range(500))
    assert not window._confirm_bids_changes("Save BIDS", message)

    dialog = captured["dialog"]
    screen = dialog.screen()
    assert dialog.maximumHeight() <= screen.availableGeometry().height() // 2
    assert dialog.findChild(QScrollArea) is not None
    buttons = dialog.findChild(QDialogButtonBox)
    assert not buttons.button(QDialogButtonBox.Cancel).isHidden()
    assert buttons.button(QDialogButtonBox.Yes).text() == "Continue"
    window.close()


def test_stimulus_tab_opens_alignment_window_for_selected_task(tmp_path):
    source = tmp_path / "tap.snirf"
    _write_snirf(source)
    with h5py.File(source, "a") as snirf:
        del snirf["nirs/stim1/data"]
        snirf["nirs/stim1/data"] = [[5.0, 1.0, 1.0], [25.0, 1.0, 1.0]]
    window = DatasetBidsManager(tmp_path / "bids")
    window.add_imported_rows([
        _recording_inventory(source),
        {"File": "other.snirf", "_path": str(tmp_path / "other.snirf"),
         "_demographics": {"subject": "02", "task": "tapping"},
         "_events": [{"onset": 9.0, "duration": 1.0, "trial_type": "tap"}]},
        {"File": "rest.snirf", "_path": str(tmp_path / "rest.snirf"),
         "_demographics": {"subject": "03", "task": "rest"}, "_events": []},
    ])

    combo = window.stimulus_task_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "rest", "tapping", "(all tasks)",
    ]
    combo.setCurrentText("tapping")
    viewer = window.open_stimulus_alignment()

    assert [m.label for m in viewer.marks] == ["tap.snirf", "other.snirf"]
    assert viewer.marks[0].onsets.tolist() == [0.0, 0.0, 5.0, 25.0]
    viewer.types_table.item(1, 2).setCheckState(Qt.Unchecked)  # hide "tap"
    viewer.method_combo.setCurrentIndex(viewer.method_combo.findData("xcorr"))
    assert {str(n) for a in viewer.aligned for n in a.names} == {"rest"}
    assert viewer.offsets_table.rowCount() == 2
    viewer.close()


def test_stimulus_alignment_and_display_event_choices_are_independent():
    from pyBrainAnalyzIR.vis.stimulus_alignment_viewer import StimulusAlignmentWindow

    viewer = StimulusAlignmentWindow([
        ("one", [
            {"onset": 1, "trial_type": "other"},
            {"onset": 10, "trial_type": "reference"},
            {"onset": 20, "trial_type": "other"},
            {"onset": 30, "trial_type": "reference"},
        ]),
        ("two", [
            {"onset": 4, "trial_type": "other"},
            {"onset": 15, "trial_type": "reference"},
            {"onset": 25, "trial_type": "other"},
            {"onset": 35, "trial_type": "reference"},
        ]),
        ("no reference", [{"onset": 7, "trial_type": "other"}]),
    ])
    table = viewer.types_table
    table.item(0, 1).setCheckState(Qt.Unchecked)
    assert viewer.aligned[0].offset == 10
    assert viewer.aligned[0].times.tolist() == [-9, 0, 10, 20]
    assert "No alignment marks for 1 file(s)" in viewer.status_label.text()
    assert viewer.status_label.toolTip() == "no reference"
    assert viewer.aligned[2].times.tolist() == [7]

    table.item(1, 2).setCheckState(Qt.Unchecked)
    assert viewer.aligned[0].offset == 10
    assert viewer.aligned[0].names.tolist() == ["other", "other"]
    assert viewer.aligned[0].times.tolist() == [-9, 10]
    assert [line.get_label() for line in viewer.figure.axes[1].lines] == ["other"]

    viewer.method_combo.setCurrentIndex(viewer.method_combo.findData("last"))
    assert viewer.aligned[0].times.tolist() == [-29, -10]
    viewer.method_combo.setCurrentIndex(viewer.method_combo.findData("dilate"))
    assert viewer.aligned[0].scale == 20
    assert viewer.aligned[0].times.tolist() == pytest.approx([-0.45, 0.5])
    viewer.method_combo.setCurrentIndex(viewer.method_combo.findData("xcorr"))
    assert viewer.aligned[1].offset - viewer.aligned[0].offset == pytest.approx(5, abs=0.1)
    assert viewer.aligned[0].names.tolist() == ["other", "other"]

    table.item(1, 1).setCheckState(Qt.Unchecked)
    assert "No alignment marks" in viewer.status_label.text()
    assert viewer.aligned[0].times.tolist() == [1, 20]
    viewer.close()


def test_stimulus_alignment_window_fits_screen_with_many_missing_marks(qt_app):
    from pyBrainAnalyzIR.vis.stimulus_alignment_viewer import StimulusAlignmentWindow

    filenames = [f"sub-{i:03d}_task-example_recording.snirf" for i in range(30)]
    viewer = StimulusAlignmentWindow([(name, []) for name in filenames])
    viewer.show()
    qt_app.processEvents()

    available = viewer.screen().availableGeometry()
    assert viewer.width() <= available.width()
    assert viewer.height() <= available.height()
    assert viewer.width() / viewer.height() == pytest.approx(1100 / 720, abs=0.02)
    assert "No alignment marks for 30 file(s)" in viewer.status_label.text()
    assert viewer.status_label.toolTip().splitlines() == filenames
    viewer.method_combo.setCurrentIndex(viewer.method_combo.findData("none"))
    assert viewer.status_label.toolTip() == ""
    viewer.method_combo.setCurrentIndex(viewer.method_combo.findData("first"))
    qt_app.processEvents()
    assert viewer.width() <= available.width()
    assert viewer.status_label.toolTip().splitlines() == filenames
    viewer.close()


def test_stimulus_template_editor_validates_rows_and_preserves_input():
    from PySide6.QtWidgets import QDialog
    from pyBrainAnalyzIR.vis.stimulus_alignment_viewer import EventTemplateDialog

    dialog = EventTemplateDialog([])
    dialog.table.item(0, 0).setText("tap")
    dialog.table.item(0, 1).setText("[30 60 90]")
    dialog.table.item(0, 2).setText("10 20")
    dialog.accept()
    assert dialog.result() != QDialog.Accepted
    assert "single number" in dialog.error_label.text()
    dialog.table.item(0, 2).setText("10")
    dialog.add_row(("rest", "5", "2"))
    dialog.accept()
    assert dialog.result() == QDialog.Accepted
    assert [event.onset for event in dialog.events] == [30, 60, 90, 5]
    assert dialog.rows()[0] == ("tap", "[30 60 90]", "10")
    dialog.close()


def test_stimulus_template_alignment_editor_and_controls(monkeypatch):
    from PySide6.QtWidgets import QDialog
    from pyBrainAnalyzIR.vis.stimulus_alignment_viewer import (
        EventTemplateDialog, StimulusAlignmentWindow,
    )

    viewer = StimulusAlignmentWindow([("scan", [
        {"onset": time, "trial_type": "code"}
        for time in [37, 47, 67, 77, 102, 112]
    ] + [{"onset": 1, "trial_type": "unrelated"}])])
    index = viewer.method_combo.findData("template")
    assert not viewer.method_combo.model().item(index).isEnabled()

    def define(dialog):
        dialog.table.item(0, 0).setText("tap")
        dialog.table.item(0, 1).setText("[30 60 95]")
        dialog.table.item(0, 2).setText("10")
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(EventTemplateDialog, "exec", define)
    viewer.types_table.item(1, 1).setCheckState(Qt.Unchecked)
    viewer.edit_template()
    assert viewer.method_combo.currentData() == "template"
    assert viewer.aligned[0].offset == pytest.approx(7, abs=0.1)
    assert viewer.aligned[0].times.tolist() == pytest.approx([-6, 30, 40, 60, 70, 95, 105])
    assert len(viewer.figure.axes[0].lines) == 6

    monkeypatch.setattr(EventTemplateDialog, "exec", lambda dialog: QDialog.Rejected)
    viewer.edit_template()
    assert viewer.template_rows == [("tap", "[30 60 95]", "10")]
    assert viewer.method_combo.currentData() == "template"

    def clear(dialog):
        dialog.table.removeRow(0)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(EventTemplateDialog, "exec", clear)
    viewer.edit_template()
    assert viewer.method_combo.currentData() == "first"
    assert not viewer.method_combo.model().item(index).isEnabled()
    viewer.close()


def test_stimulus_rule_groups_are_task_specific_and_reorderable(tmp_path):
    from pyBrainAnalyzIR.utils.stimulus_rules import AlignmentRule

    window = DatasetBidsManager(tmp_path / "bids")
    window.add_imported_rows([
        {"File": "one.snirf", "_path": str(tmp_path / "one.snirf"),
         "_demographics": {"subject": "1", "task": "tap"},
         "_events": [{"trial_type": "1", "onset": 10, "duration": 0}]},
        {"File": "two.snirf", "_path": str(tmp_path / "two.snirf"),
         "_demographics": {"subject": "2", "task": "rest"},
         "_events": [{"trial_type": "2", "onset": 20, "duration": 0}]},
    ])
    window.stimulus_task_combo.setCurrentText("tap")
    page = window.stimulus_rules_panel.pages["tap"]
    first = page.add_group()
    entry = first.entry.add_condition()
    entry.names.setText("1")
    first.add_rule(AlignmentRule("first", ("1",), 1))
    second = page.add_group()
    second.add_rule(AlignmentRule("last", ("1",), 1))
    page.groups.tabBar().moveTab(1, 0)
    assert page.values()[0].rules[0].method == "last"

    window.run_stimulus_groups("tap")
    assert "1 verified" in page.messages.text()
    assert window._export_recordings()[0].events[0]["onset"] == 10
    viewer = window.open_stimulus_alignment()
    assert viewer.method_combo.currentData() == "pipeline"
    assert viewer.aligned[0].times.tolist() == [0]
    viewer.close()

    window.stimulus_task_combo.setCurrentText("rest")
    assert window.stimulus_rules_panel.pages["rest"].groups.count() == 0
    window.stimulus_task_combo.setCurrentText("tap")
    assert page.groups.count() == 2
    page.remove_group(0)
    assert page.groups.count() == 1
    assert page.values()[0].rules[0].method == "first"
    window.close()


def test_stimulus_rule_alignment_button_captures_configuration(tmp_path):
    from PySide6.QtWidgets import QPushButton

    window = DatasetBidsManager(tmp_path / "bids")
    window.add_imported_rows([{
        "File": "one.snirf", "_path": str(tmp_path / "one.snirf"),
        "_demographics": {"subject": "1", "task": "tap"},
        "_events": [{"trial_type": "1", "onset": 10, "duration": 0}],
    }])
    window.stimulus_task_combo.setCurrentText("tap")
    group = window.stimulus_rules_panel.pages["tap"].add_group()
    group.add_alignment.click()
    viewer = window.stimulus_alignment_window
    viewer.method_combo.setCurrentIndex(viewer.method_combo.findData("last"))
    viewer.bandwidth_spin.setValue(2)
    add_button = next(
        button for button in viewer.findChildren(QPushButton)
        if button.text() == "Add alignment rule"
    )
    add_button.click()
    assert group.rules[0].method == "last"
    assert group.rules[0].event_types == ("1",)
    assert group.rules[0].bandwidth == 2
    assert group.rules_list.count() == 1
    window.close()


def test_stimulus_group_gui_builds_entry_and_duration_verification(tmp_path):
    window = DatasetBidsManager(tmp_path / "bids")
    window.add_imported_rows([{
        "File": "one.snirf", "_path": str(tmp_path / "one.snirf"),
        "_demographics": {"subject": "1", "task": "tap"},
        "_events": [
            {"trial_type": "tap", "onset": 10, "duration": 10},
            {"trial_type": "tap", "onset": 30, "duration": 12},
        ],
    }])
    window.stimulus_task_combo.setCurrentText("tap")
    page = window.stimulus_rules_panel.pages["tap"]
    group = page.add_group()
    entry = group.entry.add_condition()
    entry.names.setText("tap")
    entry.operator.setCurrentIndex(entry.operator.findData("at_least"))
    entry.value.setText("2")
    verify = group.verify.add_condition()
    verify.names.setText("tap")
    verify.kind.setCurrentIndex(verify.kind.findData("duration"))
    verify.operator.setCurrentIndex(verify.operator.findData("between"))
    verify.value.setText("5")
    verify.upper.setText("15")
    window.run_stimulus_groups("tap")
    assert "1 verified" in page.messages.text()
    verify.upper.setText("11")
    window.run_stimulus_groups("tap")
    assert "1 failed" in page.messages.text()
    assert "Verification failed" in page.messages.toolTip()
    window.close()


def test_stimulus_tab_places_controls_left_and_groups_in_wide_right_panel(
    tmp_path, qt_app,
):
    window = DatasetBidsManager(tmp_path / "bids")
    window.add_imported_rows([{
        "File": "one.snirf", "_path": str(tmp_path / "one.snirf"),
        "_demographics": {"subject": "1", "task": "tap"},
        "_events": [{"trial_type": "tap", "onset": 1, "duration": 1}],
    }])
    window.show()
    window.tabs.setCurrentWidget(window.stimulus_tab)
    qt_app.processEvents()

    splitter = window.stimulus_rules_panel.parentWidget()
    assert isinstance(splitter, QSplitter)
    assert splitter.widget(0).isAncestorOf(window.stimulus_task_combo)
    assert splitter.widget(0).isAncestorOf(window.view_marks_button)
    assert splitter.widget(0).isAncestorOf(window.add_stimulus_group_button)
    assert splitter.widget(0).isAncestorOf(window.apply_stimulus_groups_button)
    assert splitter.widget(1) is window.stimulus_rules_panel
    sizes = splitter.sizes()
    assert sizes[1] > sizes[0] * 2
    assert window.stimulus_rules_panel.height() == splitter.height()
    assert window.add_stimulus_group_button.isEnabled()
    window.stimulus_task_combo.setCurrentText("(all tasks)")
    assert not window.add_stimulus_group_button.isEnabled()
    assert not window.apply_stimulus_groups_button.isEnabled()
    window.close()


def _wait_for_background_load(window, timeout_ms=30000):
    from PySide6.QtTest import QTest

    elapsed = 0
    while window._loading and elapsed < timeout_ms:
        QTest.qWait(20)
        elapsed += 20
    assert not window._loading, "Background metadata loader did not finish."


def test_background_bids_load_keeps_window_responsive_and_loads_metadata(tmp_path, qt_app):
    from PySide6.QtCore import QTimer
    from PySide6.QtTest import QTest

    root = tmp_path / "bids"
    folder = root / "sub-01" / "ses-baseline"
    folder.mkdir(parents=True)
    source = folder / "sub-01_ses-baseline_task-tapping_run-01_nirs.snirf"
    _write_snirf(source)
    window = DatasetBidsManager(root, background_load=True)
    window.show()
    window.start_background_load()
    assert window._loading
    assert not window.export_button.isEnabled()
    assert not window.tabs.isEnabled()
    heartbeat = []
    QTimer.singleShot(0, lambda: heartbeat.append(True))
    QTest.qWait(20)
    assert heartbeat
    _wait_for_background_load(window)
    assert not window._load_incomplete
    assert window.tabs.isEnabled()
    assert len(window._source_rows) == 1
    assert window.demographics[0]["task"] == "tapping"
    assert window._source_rows[0]["_variables"]["tap"] == 2
    assert window.export_button.text() == "Update BIDS Data"
    window.close()


def test_background_load_cancel_and_retry_after_unreadable_file(tmp_path):
    root = tmp_path / "bids"
    folder = root / "sub-01" / "ses-baseline"
    folder.mkdir(parents=True)
    source = folder / "sub-01_ses-baseline_task-tapping_run-01_nirs.snirf"
    source.write_bytes(b"not an HDF5 file")
    window = DatasetBidsManager(root, background_load=True)
    window.start_background_load()
    window._control_background_load()
    _wait_for_background_load(window)
    assert window._load_incomplete
    assert "canceled" in window.load_status.text().lower()
    assert not window.export_button.isEnabled()
    assert not window.tabs.isEnabled()

    window.start_background_load()
    _wait_for_background_load(window)
    assert window._load_incomplete
    assert "file signature not found" in window.load_status.toolTip()
    assert not window.export_button.isEnabled()
    _write_snirf(source)
    window.start_background_load()
    _wait_for_background_load(window)
    assert not window._load_incomplete
    assert len(window._source_rows) == 1
    window.close()


def test_manager_entry_point_shows_window_before_background_load(tmp_path, monkeypatch):
    import importlib

    manager_module = importlib.import_module("pyBrainAnalyzIR.vis.dataset_bids_manager")

    monkeypatch.setattr(manager_module, "_select_bids_folder", lambda: str(tmp_path))
    window = manager_module.dataset_bids_manager()
    assert window.isVisible()
    assert window._load_incomplete
    assert window._loader is None
    assert not window.export_button.isEnabled()
    window.close()


def test_closing_manager_stops_background_loader(tmp_path):
    from PySide6.QtCore import QProcess

    window = DatasetBidsManager(tmp_path, background_load=True)
    window.start_background_load()
    process = window._loader
    window.close()
    assert process.state() == QProcess.NotRunning
