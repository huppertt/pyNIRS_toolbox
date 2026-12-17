"""Editors for task-specific stimulus rule groups."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton,
    QScrollArea, QSpinBox, QStackedWidget, QTabWidget, QVBoxLayout, QWidget, QMessageBox,
    QFileDialog, QInputDialog, QMenu,
)
from dataclasses import replace

from pyBrainAnalyzIR.utils import stimulus_rules as sr
from pyBrainAnalyzIR.utils import stimulus_rules_io as sio
from pyBrainAnalyzIR.utils.stimulus_alignment import parse_time_values

AlignmentOpener = Callable[[str, Callable[[sr.AlignmentRule], None]], QDialog | None]


class ConditionEditor(QWidget):
    changed = Signal()

    def __init__(self, *, first: bool, verification: bool, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        self.join = QComboBox(self)
        self.join.addItems(["IF"] if first else ["AND", "OR"])
        header.addWidget(self.join)
        self.kind = QComboBox(self)
        self.kind.addItem("Scan contains", "count")
        if verification:
            self.kind.addItem("Event duration", "duration")
        else:
            self.kind.addItem("Previous rule group", "group_status")
        header.addWidget(self.kind)
        self.remove_button = QPushButton("Remove", self)
        header.addWidget(self.remove_button)
        layout.addLayout(header)
        self.names = QLineEdit(self)
        self.names.setPlaceholderText("Event name(s), comma-separated")
        layout.addWidget(self.names)
        self.previous_group = QComboBox(self)
        layout.addWidget(self.previous_group)
        comparison = QHBoxLayout()
        self.operator = QComboBox(self)
        self.value = QLineEdit(self)
        self.value.setPlaceholderText("Count")
        self.upper = QLineEdit(self)
        self.upper.setPlaceholderText("Upper (s)")
        comparison.addWidget(self.operator)
        comparison.addWidget(self.value)
        comparison.addWidget(self.upper)
        layout.addLayout(comparison)
        self.kind.currentIndexChanged.connect(self._update_operators)
        self.operator.currentIndexChanged.connect(self._update_fields)
        self._update_operators()
        for field in (self.names, self.value, self.upper):
            field.textChanged.connect(lambda _text: self.changed.emit())
        for combo in (self.join, self.kind, self.operator, self.previous_group):
            combo.currentIndexChanged.connect(lambda _index: self.changed.emit())

    def _update_operators(self) -> None:
        self.operator.clear()
        if self.kind.currentData() == "count":
            choices = [
                ("Any", "any"), ("None (zero events)", "none"),
                ("Exactly", "exactly"), ("Less than", "less"),
                ("More than", "more"), ("At least", "at_least"), ("At most", "at_most"),
            ]
        elif self.kind.currentData() == "duration":
            choices = [("Exactly (s)", "exactly"), ("Between (s)", "between")]
        else:
            choices = [("Passed", "passed"), ("Failed", "failed")]
        for label, value in choices:
            self.operator.addItem(label, value)
        self._update_fields()

    def _update_fields(self) -> None:
        previous = self.kind.currentData() == "group_status"
        self.names.setVisible(not previous)
        self.previous_group.setVisible(previous)
        self.value.setVisible(not previous and self.operator.currentData() not in {"any", "none"})
        self.value.setPlaceholderText("Count" if self.kind.currentData() == "count" else "Seconds")
        self.upper.setVisible(self.operator.currentData() == "between")

    def set_previous_groups(self, groups: list[tuple[str, str]]) -> None:
        blocker = QSignalBlocker(self.previous_group)
        current = self.previous_group.currentData()
        label = self.previous_group.currentText()
        self.previous_group.clear()
        for identifier, name in groups:
            self.previous_group.addItem(name, identifier)
        if current:
            index = self.previous_group.findData(current)
            if index < 0:
                self.previous_group.addItem(f"Unavailable: {label.removeprefix('Unavailable: ')}", current)
                index = self.previous_group.count() - 1
            self.previous_group.setCurrentIndex(index)
        del blocker

    def set_condition(self, condition: sr.Condition) -> None:
        self.names.setText(", ".join(condition.names))
        self.kind.setCurrentIndex(self.kind.findData(condition.kind))
        self.operator.setCurrentIndex(self.operator.findData(condition.operator))
        self.value.setText(str(condition.value))
        self.upper.setText("" if condition.upper is None else str(condition.upper))
        if self.join.currentText() != "IF":
            self.join.setCurrentText(condition.join)
        if condition.group_id:
            self.previous_group.setCurrentIndex(self.previous_group.findData(condition.group_id))

    def condition(self) -> sr.Condition:
        join = "AND" if self.join.currentText() == "IF" else self.join.currentText()
        if self.kind.currentData() == "group_status":
            identifier = self.previous_group.currentData()
            if not identifier:
                raise ValueError("Choose an existing previous rule group.")
            return sr.Condition(
                kind="group_status", operator=self.operator.currentData(),
                group_id=identifier, join=join,
            )
        names = tuple(name.strip() for name in self.names.text().split(","))
        if not all(names):
            raise ValueError("Enter one or more event names separated by commas.")
        try:
            value = 0.0 if self.operator.currentData() in {"any", "none"} else float(self.value.text())
            upper = float(self.upper.text()) if self.operator.currentData() == "between" else None
        except ValueError:
            raise ValueError("Enter a number for each condition value.") from None
        return sr.Condition(
            names=names, kind=self.kind.currentData(), operator=self.operator.currentData(),
            value=value, upper=upper, join=join,
        )


class ConditionsPanel(QWidget):
    changed = Signal()

    def __init__(self, title: str, *, verification: bool, parent=None):
        super().__init__(parent)
        self.verification = verification
        self.conditions: list[ConditionEditor] = []
        self.previous_groups: list[tuple[str, str]] = []
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(title, self))
        hint = QLabel(
            "Optional. Conditions are evaluated top to bottom; each name must match.",
            self,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.outcome = QComboBox(self)
        self.outcome.addItem("Pass", "pass")
        self.outcome.addItem("Fail", "fail")
        self.outcome.addItem("Scan Validated", "validated")
        self.outcome.setVisible(verification)
        self.outcome.setToolTip(
            "When the IF conditions pass: Pass commits and continues; Fail rolls back "
            "this group; Scan Validated commits and stops later groups for this scan."
        )
        if verification:
            layout.addWidget(QLabel("If conditions pass, THEN set outcome:", self))
            layout.addWidget(self.outcome)
            self.outcome.currentIndexChanged.connect(lambda _index: self.changed.emit())
        self.rows = QVBoxLayout()
        layout.addLayout(self.rows)
        add = QPushButton("Add condition", self)
        add.clicked.connect(self.add_condition)
        layout.addWidget(add)
        layout.addStretch()

    def add_condition(self) -> ConditionEditor:
        editor = ConditionEditor(first=not self.conditions, verification=self.verification)
        editor.set_previous_groups(self.previous_groups)
        editor.remove_button.clicked.connect(lambda: self.remove_condition(editor))
        self.conditions.append(editor)
        editor.changed.connect(self.changed.emit)
        self.rows.addWidget(editor)
        self.changed.emit()
        return editor

    def set_values(self, conditions: list[sr.Condition]) -> None:
        for editor in list(self.conditions):
            self.remove_condition(editor)
        for condition in conditions:
            self.add_condition().set_condition(condition)

    def set_previous_groups(self, groups: list[tuple[str, str]]) -> None:
        self.previous_groups = groups
        for editor in self.conditions:
            editor.set_previous_groups(groups)

    def remove_condition(self, editor: ConditionEditor) -> None:
        self.conditions.remove(editor)
        self.rows.removeWidget(editor)
        editor.deleteLater()
        if self.conditions:
            first = self.conditions[0].join
            first.clear()
            first.addItem("IF")
        self.changed.emit()

    def values(self) -> list[sr.Condition]:
        return [editor.condition() for editor in self.conditions]

    def outcome_value(self) -> str:
        return str(self.outcome.currentData())


class TimePointEditor(QWidget):
    def __init__(self, title: str, alignment_marks: dict[str, dict[str, float]], parent=None):
        super().__init__(parent)
        self.alignment_marks = alignment_marks
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(title, self))
        self.kind = QComboBox(self)
        for label, key in [
            ("Alignment mark", "alignment"), ("Event mark", "event"),
            ("Event relative to alignment mark", "relative"),
        ]:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(self.kind.findData("event"))
        layout.addWidget(self.kind)
        self.mark = QComboBox(self)
        layout.addWidget(self.mark)
        self.selection = QComboBox(self)
        layout.addWidget(self.selection)
        self.edge = QComboBox(self)
        self.edge.addItem("Event onset", "onset")
        self.edge.addItem("Event end (onset + duration)", "end")
        layout.addWidget(self.edge)
        self.event_type = QComboBox(self)
        self.event_type.setEditable(True)
        self.event_type.addItem("(any event type)", "")
        self.event_type.setToolTip("Pick an event type, type its exact name, or select any.")
        layout.addWidget(self.event_type)
        self.kind.currentIndexChanged.connect(self._update_fields)
        self.refresh_marks()
        self._update_fields()

    def _update_fields(self) -> None:
        kind = self.kind.currentData()
        self.mark.setVisible(kind in {"alignment", "relative"})
        self.event_type.setVisible(kind != "alignment")
        self.selection.setVisible(kind != "alignment")
        self.edge.setVisible(kind != "alignment")
        self.selection.clear()
        choices = (
            [("Closest event", "nearest"), ("Closest event after mark", "after"),
             ("Closest event before mark", "before")]
            if kind == "relative" else [("First event", "first"), ("Last event", "last")]
        )
        for label, key in choices:
            self.selection.addItem(label, key)

    def refresh_marks(self) -> None:
        current = self.mark.currentText()
        self.mark.clear()
        self.mark.addItems(sorted(self.alignment_marks))
        if current in self.alignment_marks:
            self.mark.setCurrentText(current)

    def set_event_types(self, names: list[str]) -> None:
        current = self.event_type.currentText()
        any_type = current == self.event_type.itemText(0)
        self.event_type.clear()
        self.event_type.addItem("(any event type)", "")
        for name in sorted(set(names)):
            self.event_type.addItem(name, name)
        if not any_type:
            self.event_type.setCurrentText(current)

    def point(self) -> sr.TimePoint:
        kind = self.kind.currentData()
        if kind in {"alignment", "relative"} and self.mark.currentText() not in self.alignment_marks:
            raise ValueError("Choose an existing alignment mark.")
        return sr.TimePoint(
            kind=kind, selection=self.selection.currentData(),
            edge=self.edge.currentData(),
            mark=self.mark.currentText(),
            event_type=(
                "" if self.event_type.currentText() == self.event_type.itemText(0)
                else self.event_type.currentText().strip()
            ),
        )


class RuleGroupEditor(QWidget):
    rules_changed = Signal()
    mark_renamed = Signal(str, str)

    def __init__(
        self, task: str, open_alignment: AlignmentOpener, parent=None,
        *, alignment_marks: dict[str, dict[str, float]] | None = None,
        group_id: str = "",
        group_kind: str = "rules",
    ):
        super().__init__(parent)
        self.task = task
        self.group_id = group_id
        self.group_kind = group_kind
        self.group_name = "Rule group"
        self.open_alignment = open_alignment
        self.alignment_marks = alignment_marks if alignment_marks is not None else {}
        self.rules: list[sr.StimulusRule] = []
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 12, 10, 10)
        self.section_tabs = QTabWidget(self)
        self.section_tabs.setTabPosition(QTabWidget.West)
        self.entry = ConditionsPanel("Entry logic", verification=False)
        self.verify = ConditionsPanel("Verification", verification=True)
        self.entry.changed.connect(self.rules_changed.emit)
        self.verify.changed.connect(self.rules_changed.emit)
        pipeline = QWidget()
        pipeline_layout = QVBoxLayout(pipeline)
        pipeline_layout.addWidget(QLabel("Rules pipeline", pipeline))
        self.rule_type = QComboBox(pipeline)
        self.rule_type.addItem("Define event based on offset", "offset")
        self.rule_type.addItem("Define event based on bookend marks", "bookends")
        self.rule_type.addItem("Rename Event", "rename")
        self.rule_type.addItem("Remove Events", "remove")
        self.rule_type.addItem("Remove short gaps", "short_gaps")
        pipeline_layout.addWidget(self.rule_type)
        self.event_controls = QWidget(pipeline)
        event_layout = QVBoxLayout(self.event_controls)
        event_layout.setContentsMargins(0, 0, 0, 0)
        self.output_name = QLineEdit(self.event_controls)
        self.output_name.setPlaceholderText("Output stimulus name")
        event_layout.addWidget(self.output_name)
        self.edit_controls = QWidget(self.event_controls)
        edit_layout = QVBoxLayout(self.edit_controls)
        edit_layout.setContentsMargins(0, 0, 0, 0)
        edit_layout.addWidget(QLabel("Existing event name:", self.edit_controls))
        self.edit_event_name = QComboBox(self.edit_controls)
        edit_layout.addWidget(self.edit_event_name)
        self.gap_controls = QWidget(self.edit_controls)
        gap_layout = QVBoxLayout(self.gap_controls)
        gap_layout.setContentsMargins(0, 0, 0, 0)
        gap_layout.addWidget(QLabel("Minimum block duration (s):", self.gap_controls))
        self.short_minimum = QLineEdit(self.gap_controls)
        gap_layout.addWidget(self.short_minimum)
        gap_layout.addWidget(QLabel("Maximum gap (s), blank = no limit:", self.gap_controls))
        self.maximum_gap = QLineEdit(self.gap_controls)
        gap_layout.addWidget(self.maximum_gap)
        gap_hint = QLabel(
            "Merge a short block with its next same-name block. Stop once the "
            "combined duration reaches the minimum. Gap time is included.",
            self.gap_controls,
        )
        gap_hint.setWordWrap(True)
        gap_layout.addWidget(gap_hint)
        edit_layout.addWidget(self.gap_controls)
        event_layout.addWidget(self.edit_controls)
        self.start_point = TimePointEditor("Offset / start time point", self.alignment_marks)
        event_layout.addWidget(self.start_point)
        self.offset_controls = QWidget(self.event_controls)
        offset_layout = QVBoxLayout(self.offset_controls)
        offset_layout.setContentsMargins(0, 0, 0, 0)
        offset_layout.addWidget(QLabel("Relative onsets (s):", self.offset_controls))
        self.output_onsets = QLineEdit("[0]", self.offset_controls)
        offset_layout.addWidget(self.output_onsets)
        offset_layout.addWidget(QLabel("Durations (s): scalar or one per onset", self.offset_controls))
        self.output_duration = QLineEdit("120", self.offset_controls)
        offset_layout.addWidget(self.output_duration)
        event_layout.addWidget(self.offset_controls)
        self.bookend_controls = QWidget(self.event_controls)
        bookend_layout = QVBoxLayout(self.bookend_controls)
        bookend_layout.setContentsMargins(0, 0, 0, 0)
        self.end_point = TimePointEditor(
            "End time point (searched after start)", self.alignment_marks,
        )
        bookend_layout.addWidget(self.end_point)
        bookend_layout.addWidget(QLabel("Number of repeats (maximum):", self.bookend_controls))
        self.repeats = QSpinBox(self.bookend_controls)
        self.repeats.setRange(1, 1000000)
        bookend_layout.addWidget(self.repeats)
        bookend_layout.addWidget(QLabel("Minimum duration (s):", self.bookend_controls))
        self.minimum_duration = QLineEdit("0", self.bookend_controls)
        bookend_layout.addWidget(self.minimum_duration)
        bookend_layout.addWidget(QLabel("Maximum duration (s), blank = no limit:", self.bookend_controls))
        self.maximum_duration = QLineEdit(self.bookend_controls)
        bookend_layout.addWidget(self.maximum_duration)
        hint = QLabel("Next start must be after the previous end. Keep all valid pairs found.", self.bookend_controls)
        hint.setWordWrap(True)
        bookend_layout.addWidget(hint)
        event_layout.addWidget(self.bookend_controls)
        self.add_event = QPushButton("Add event rule", self.event_controls)
        self.add_event.clicked.connect(self._add_event_rule)
        event_layout.addWidget(self.add_event)
        pipeline_layout.addWidget(self.event_controls)
        self.rule_type.currentIndexChanged.connect(self._update_rule_controls)
        self.refresh_marks()
        self._update_rule_controls()
        self.rules_list = QListWidget(pipeline)
        self.rules_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.rules_list.customContextMenuRequested.connect(self._show_rules_menu)
        pipeline_layout.addWidget(self.rules_list)
        self.alignment_hint = QLabel(
            "Save alignment and marker rules from the alignment window. A correlation "
            "template is fixed: delete and recreate the alignment rule/group to rebuild it.",
            pipeline,
        )
        self.alignment_hint.setWordWrap(True)
        pipeline_layout.addWidget(self.alignment_hint)
        self.add_alignment_button = QPushButton("Add timing alignment...", pipeline)
        self.add_alignment_button.clicked.connect(
            lambda: self.open_alignment(self.task, self._add_alignment_rule),
        )
        pipeline_layout.addWidget(self.add_alignment_button)
        for title, panel in [
            ("Entry logic", self.entry), ("Rules pipeline", pipeline), ("Validation", self.verify),
        ]:
            scroll = QScrollArea(self.section_tabs)
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            self.section_tabs.addTab(scroll, title)
        layout.addWidget(self.section_tabs)
        self._update_group_controls()

    def rules_menu(self, index: int = -1) -> QMenu:
        menu = QMenu(self)
        if 0 <= index < len(self.rules):
            self.rules_list.setCurrentRow(index)
            menu.addAction("Remove rule", self.remove_rule)
            up = menu.addAction("Move up", lambda: self.move_rule(-1))
            down = menu.addAction("Move down", lambda: self.move_rule(1))
            up.setEnabled(index > 0)
            down.setEnabled(index < len(self.rules) - 1)
            if isinstance(self.rules[index], sr.AlignmentMarkRule):
                menu.addAction("Rename alignment mark", self._rename_alignment_mark)
            menu.addSeparator()
        menu.addAction("Export Rules JSON", self.export_rules_json)
        menu.addAction("Import Rules JSON", self.import_rules_json)
        return menu

    def _rename_alignment_mark(self) -> None:
        index = self.rules_list.currentRow()
        if index < 0 or not isinstance(self.rules[index], sr.AlignmentMarkRule):
            return
        rule = self.rules[index]
        name, accepted = QInputDialog.getText(
            self, "Rename alignment mark", "Alignment mark name:", text=rule.name,
        )
        if not accepted:
            return
        name = name.strip()
        if not name or (name != rule.name and name in self.alignment_marks):
            QMessageBox.warning(self, "Alignment mark", "Enter a nonempty, unique alignment mark name.")
            return
        if name != rule.name:
            self.mark_renamed.emit(rule.name, name)

    def _show_rules_menu(self, position: QPoint) -> None:
        menu = self.rules_menu(self.rules_list.indexAt(position).row())
        menu.exec(self.rules_list.viewport().mapToGlobal(position))
        menu.deleteLater()

    def export_rules_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Rules JSON", f"{self.group_name}.json", "JSON files (*.json)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if not path:
            return
        try:
            sio.save_rules(path, self.rules)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Export Rules JSON", str(exc))

    def import_rules_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Rules JSON", "", "JSON files (*.json)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if not path:
            return
        try:
            rules = sio.load_rules(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Import Rules JSON", str(exc))
            return
        if self.rules and QMessageBox.question(
            self, "Import Rules JSON", "Replace this group's rules pipeline?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        self.rules = rules
        self.group_kind = (
            "alignment" if rules and all(isinstance(rule, (sr.AlignmentRule, sr.AlignmentMarkRule))
                                        for rule in rules) else "rules"
        )
        self._update_group_controls()
        self._refresh_rules()

    def _update_group_controls(self) -> None:
        alignment = self.group_kind == "alignment"
        self.rule_type.setVisible(not alignment)
        self.event_controls.setVisible(not alignment)
        self.alignment_hint.setVisible(alignment)
        self.add_alignment_button.setVisible(alignment)
        self.add_alignment_button.setEnabled(
            not any(isinstance(rule, sr.AlignmentRule) for rule in self.rules)
        )
        if alignment:
            self.section_tabs.setCurrentIndex(1)

    def _update_rule_controls(self) -> None:
        kind = self.rule_type.currentData()
        self.output_name.setVisible(kind in {"offset", "bookends", "rename"})
        self.output_name.setPlaceholderText("New event name" if kind == "rename" else "Output stimulus name")
        self.start_point.setVisible(kind in {"offset", "bookends"})
        self.offset_controls.setVisible(kind == "offset")
        self.bookend_controls.setVisible(kind == "bookends")
        self.edit_controls.setVisible(kind in {"rename", "remove", "short_gaps"})
        self.gap_controls.setVisible(kind == "short_gaps")

    def refresh_marks(self) -> None:
        self.start_point.refresh_marks()
        self.end_point.refresh_marks()

    def set_event_types(self, names: list[str]) -> None:
        self.start_point.set_event_types(names)
        self.end_point.set_event_types(names)
        current = self.edit_event_name.currentText()
        self.edit_event_name.clear()
        self.edit_event_name.addItems(sorted(set(names)))
        if current:
            if self.edit_event_name.findText(current) < 0:
                self.edit_event_name.addItem(current)
            self.edit_event_name.setCurrentText(current)

    def rename_mark(self, old: str, new: str) -> None:
        def renamed(point: sr.TimePoint) -> sr.TimePoint:
            return replace(point, mark=new) if point.mark == old else point

        updated = []
        for rule in self.rules:
            if isinstance(rule, sr.OffsetEventRule):
                rule = replace(rule, point=renamed(rule.point))
            elif isinstance(rule, sr.BookendEventRule):
                rule = replace(rule, start=renamed(rule.start), end=renamed(rule.end))
            elif isinstance(rule, sr.EventFromMarkRule) and rule.mark == old:
                rule = replace(rule, mark=new)
            elif isinstance(rule, sr.AlignmentMarkRule) and rule.name == old:
                rule = replace(rule, name=new)
            updated.append(rule)
        self.rules = updated
        for editor in (self.start_point, self.end_point):
            if editor.mark.currentText() == old:
                editor.refresh_marks()
                editor.mark.setCurrentText(new)
        self._refresh_rules()

    def _add_event_rule(self) -> None:
        try:
            kind = self.rule_type.currentData()
            rule: sr.OffsetEventRule | sr.BookendEventRule | sr.EventEditRule
            if kind == "offset":
                rule = sr.OffsetEventRule(
                    self.output_name.text().strip(), self.start_point.point(),
                    parse_time_values(self.output_onsets.text()),
                    parse_time_values(self.output_duration.text()),
                )
            elif kind == "bookends":
                rule = sr.BookendEventRule(
                    self.output_name.text().strip(), self.start_point.point(), self.end_point.point(),
                    self.repeats.value(), float(self.minimum_duration.text()),
                    float(self.maximum_duration.text()) if self.maximum_duration.text().strip() else None,
                )
            elif kind == "rename":
                rule = sr.RenameEventRule(self.edit_event_name.currentText(), self.output_name.text().strip())
            elif kind == "remove":
                rule = sr.RemoveEventsRule(self.edit_event_name.currentText())
            else:
                rule = sr.RemoveShortGapsRule(
                    self.edit_event_name.currentText(), float(self.short_minimum.text()),
                    float(self.maximum_gap.text()) if self.maximum_gap.text().strip() else None,
                )
            sr.validate_event_rule(rule)
        except ValueError as exc:
            QMessageBox.warning(self, "Event rule", str(exc))
            return
        self.add_rule(rule)

    def _refresh_rules(self) -> None:
        self._update_group_controls()
        self.rules_list.clear()
        for rule in self.rules:
            if isinstance(rule, sr.OffsetEventRule):
                label = f"{rule.name}: offset {rule.point}, onsets {rule.onsets}, durations {rule.durations}"
            elif isinstance(rule, sr.BookendEventRule):
                label = f"{rule.name}: bookends {rule.start} -> {rule.end}, up to {rule.repeats} repeats"
            elif isinstance(rule, sr.AlignmentRule):
                suffix = " (frozen template)" if rule.method == "xcorr" and rule.template else ""
                label = f"Adjust timing alignment: {rule.method}{suffix}"
            elif isinstance(rule, sr.AlignmentMarkRule):
                label = f"Alignment mark: {rule.name} at {rule.time:g} aligned units"
            elif isinstance(rule, sr.RenameEventRule):
                label = f"Rename {rule.old_name} -> {rule.new_name}"
            elif isinstance(rule, sr.RemoveEventsRule):
                label = f"Remove events: {rule.name}"
            elif isinstance(rule, sr.RemoveShortGapsRule):
                gap = "no limit" if rule.maximum_gap is None else f"{rule.maximum_gap:g} s"
                label = f"Remove short gaps: {rule.name}, minimum {rule.minimum:g} s, maximum gap {gap}"
            else:
                label = f"Create {rule.name}: {rule.selection} to {rule.mark}, {rule.duration:g} s"
            self.rules_list.addItem(label)
        self.rules_changed.emit()

    def add_rule(self, rule: sr.StimulusRule) -> None:
        self.rules.append(rule)
        self._refresh_rules()

    def _add_alignment_rule(self, rule: sr.AlignmentRule) -> None:
        self.rules.insert(0, rule)
        self._refresh_rules()

    def move_rule(self, direction: int) -> None:
        index = self.rules_list.currentRow()
        target = index + direction
        if index < 0 or not 0 <= target < len(self.rules):
            return
        self.rules[index], self.rules[target] = self.rules[target], self.rules[index]
        item = self.rules_list.takeItem(index)
        self.rules_list.insertItem(target, item)
        self.rules_list.setCurrentRow(target)
        self.rules_changed.emit()

    def remove_rule(self) -> None:
        index = self.rules_list.currentRow()
        if index >= 0:
            self.rules.pop(index)
            self.rules_list.takeItem(index)
            self._update_group_controls()
            self.rules_changed.emit()

    def group(self) -> sr.RuleGroup:
        return sr.RuleGroup(
            self.entry.values(), list(self.rules), self.verify.values(), self.group_id,
            self.group_kind, self.verify.outcome_value(),
        )


class TaskRulesPage(QWidget):
    changed = Signal()

    def __init__(
        self, task: str, open_alignment: AlignmentOpener,
        run_groups: Callable[[str], None], parent=None,
    ):
        super().__init__(parent)
        self.task = task
        self.open_alignment = open_alignment
        self.next_group = 1
        self.alignment_marks: dict[str, dict[str, float]] = {}
        self.event_types: list[str] = []
        self.generated_mark_names: set[str] = set()
        layout = QVBoxLayout(self)
        self.groups = QTabWidget(self)
        self.groups.setMovable(True)
        self.groups.setTabsClosable(True)
        self.groups.tabCloseRequested.connect(self.remove_group)
        self.groups.tabBar().tabMoved.connect(self._refresh_previous_groups)
        self.groups.tabBar().tabMoved.connect(lambda _source, _target: self.changed.emit())
        self.groups.tabBar().setContextMenuPolicy(Qt.CustomContextMenu)
        self.groups.tabBar().customContextMenuRequested.connect(self._show_group_menu)
        layout.addWidget(self.groups, 1)
        self.messages = QLabel(self)
        self.messages.setWordWrap(True)
        self.messages.setText("Add a rule group to begin.")
        layout.addWidget(self.messages)

    def add_group(
        self, *, name: str | None = None, identifier: str | None = None, kind: str = "rules",
    ) -> RuleGroupEditor:
        existing_ids = {self.groups.widget(index).group_id for index in range(self.groups.count())}
        existing_names = {self.groups.tabText(index).casefold() for index in range(self.groups.count())}
        while f"group-{self.next_group}" in existing_ids or f"rule group {self.next_group}" in existing_names:
            self.next_group += 1
        prefix = "Alignment group" if kind == "alignment" else "Rule group"
        while name is None and f"{prefix} {self.next_group}".casefold() in existing_names:
            self.next_group += 1
        name = sio.validate_group_name(name or f"{prefix} {self.next_group}")
        if name.casefold() in existing_names:
            raise ValueError(f"A rule group named '{name}' already exists for this task.")
        if identifier in existing_ids:
            raise ValueError("Rule group identifiers must be unique within a task.")
        group = RuleGroupEditor(
            self.task, self.open_alignment, self.groups, alignment_marks=self.alignment_marks,
            group_id=identifier or f"group-{self.next_group}",
            group_kind=kind,
        )
        group.group_name = name
        group.set_event_types(self.event_types)
        group.rules_changed.connect(self._refresh_rule_choices)
        group.rules_changed.connect(self.changed.emit)
        group.mark_renamed.connect(self.rename_mark)
        index = self.groups.addTab(group, name)
        self.next_group += 1
        self.groups.setCurrentIndex(index)
        self._refresh_previous_groups()
        self._refresh_rule_choices()
        self.changed.emit()
        return group

    def rename_group(self, index: int, name: str) -> None:
        name = sio.validate_group_name(name)
        if any(self.groups.tabText(other).casefold() == name.casefold()
               for other in range(self.groups.count()) if other != index):
            raise ValueError(f"A rule group named '{name}' already exists for this task.")
        editor = self.groups.widget(index)
        if not isinstance(editor, RuleGroupEditor):
            raise ValueError("Select an existing rule group.")
        editor.group_name = name
        self.groups.setTabText(index, name)
        self._refresh_previous_groups()
        self.changed.emit()

    def _show_group_menu(self, position: QPoint) -> None:
        index = self.groups.tabBar().tabAt(position)
        if index < 0:
            return
        menu = QMenu(self)
        menu.addAction("Rename rule group", lambda: self._prompt_group_name(index))
        menu.exec(self.groups.tabBar().mapToGlobal(position))
        menu.deleteLater()

    def _prompt_group_name(self, index: int) -> None:
        name, accepted = QInputDialog.getText(
            self, "Rename rule group", "Rule group name:", text=self.groups.tabText(index),
        )
        if accepted:
            try:
                self.rename_group(index, name)
            except ValueError as exc:
                QMessageBox.warning(self, "Rename rule group", str(exc))

    def _refresh_previous_groups(self) -> None:
        previous = []
        for index in range(self.groups.count()):
            editor = self.groups.widget(index)
            if isinstance(editor, RuleGroupEditor):
                editor.entry.set_previous_groups(list(previous))
                previous.append((editor.group_id, self.groups.tabText(index)))

    def refresh_marks(self) -> None:
        for index in range(self.groups.count()):
            editor = self.groups.widget(index)
            if isinstance(editor, RuleGroupEditor):
                editor.refresh_marks()

    def set_event_types(self, names: list[str]) -> None:
        self.event_types = names
        self._refresh_rule_choices()

    def _refresh_rule_choices(self) -> None:
        names = set(self.event_types)
        mark_names = set()
        for index in range(self.groups.count()):
            editor = self.groups.widget(index)
            if isinstance(editor, RuleGroupEditor):
                for rule in editor.rules:
                    if isinstance(rule, (sr.OffsetEventRule, sr.BookendEventRule, sr.EventFromMarkRule)):
                        names.add(rule.name)
                    elif isinstance(rule, sr.RenameEventRule):
                        names.update((rule.old_name, rule.new_name))
                    elif isinstance(rule, sr.AlignmentMarkRule):
                        mark_names.add(rule.name)
        for name in self.generated_mark_names - mark_names:
            self.alignment_marks.pop(name, None)
        for name in mark_names:
            self.alignment_marks.setdefault(name, {})
        self.generated_mark_names = mark_names
        for index in range(self.groups.count()):
            editor = self.groups.widget(index)
            if isinstance(editor, RuleGroupEditor):
                editor.set_event_types(sorted(names))
                editor.refresh_marks()

    def rename_mark(self, old: str, new: str) -> None:
        if old in self.alignment_marks:
            self.alignment_marks[new] = self.alignment_marks.pop(old)
        for index in range(self.groups.count()):
            editor = self.groups.widget(index)
            if isinstance(editor, RuleGroupEditor):
                editor.rename_mark(old, new)
        self.refresh_marks()

    def remove_group(self, index: int) -> None:
        group = self.groups.widget(index)
        self.groups.removeTab(index)
        group.deleteLater()
        self._refresh_previous_groups()
        self._refresh_rule_choices()
        self.changed.emit()

    def values(self) -> list[sr.RuleGroup]:
        groups = []
        for index in range(self.groups.count()):
            editor = self.groups.widget(index)
            if not isinstance(editor, RuleGroupEditor):
                raise ValueError("Invalid stimulus rule group.")
            groups.append(editor.group())
        return groups


class StimulusRulesPanel(QWidget):
    changed = Signal(str)

    def __init__(
        self, open_alignment: AlignmentOpener,
        run_groups: Callable[[str], None], parent=None,
    ):
        super().__init__(parent)
        self.open_alignment = open_alignment
        self.run_groups = run_groups
        self.pages: dict[str, TaskRulesPage] = {}
        self.stack = QStackedWidget(self)
        self.placeholder = QLabel("Select a specific task to edit its rule groups.", self)
        self.stack.addWidget(self.placeholder)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.stack)

    def set_task(self, task: str | None) -> None:
        if not task:
            self.stack.setCurrentWidget(self.placeholder)
            return
        if task not in self.pages:
            page = TaskRulesPage(task, self.open_alignment, self.run_groups, self.stack)
            self.pages[task] = page
            page.changed.connect(lambda task=task: self.changed.emit(task))
            self.stack.addWidget(page)
        self.stack.setCurrentWidget(self.pages[task])

    def add_group(self) -> RuleGroupEditor | None:
        page = self.stack.currentWidget()
        return page.add_group() if isinstance(page, TaskRulesPage) else None

    def saved_groups(self) -> list[sio.SavedGroup]:
        return [
            sio.SavedGroup(task, page.groups.tabText(index), group)
            for task, page in sorted(self.pages.items()) for index, group in enumerate(page.values())
        ]

    def restore_groups(self, groups: list[sio.SavedGroup]) -> None:
        blocker = QSignalBlocker(self)
        for page in self.pages.values():
            self.stack.removeWidget(page)
            page.deleteLater()
        self.pages.clear()
        for saved in groups:
            self.set_task(saved.task)
            page = self.pages[saved.task]
            editor = page.add_group(name=saved.name, identifier=saved.group.identifier, kind=saved.group.kind)
            editor.rules = list(saved.group.rules)
            editor.entry.set_values(saved.group.entry)
            editor.verify.set_values(saved.group.verify)
            editor.verify.outcome.setCurrentIndex(
                editor.verify.outcome.findData(saved.group.verify_outcome)
            )
            editor._refresh_rules()
        del blocker
