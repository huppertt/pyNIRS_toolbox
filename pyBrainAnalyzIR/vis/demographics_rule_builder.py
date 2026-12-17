"""Popup-based editor for the demographics recipe used by the BIDS manager."""

from __future__ import annotations

import json

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from pyBrainAnalyzIR.utils import rules_helpers


def _value(text: str):
    """Accept plain text as well as JSON numbers, booleans and lists."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if text.lstrip().startswith(("[", "{", '"')):
            raise rules_helpers.RuleError("Enter valid JSON for a list or quoted value.") from exc
        return text


class _ReferenceEditor(QWidget):
    def __init__(self, parent=None, writable=False, include_current_selection=False):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.keyword = QComboBox(self)
        self.keyword.addItems(
            ["DEMOGRAPHICS", "VARIABLE"] if writable
            else ["FILENAME", "FOLDER", "PATH", "DEMOGRAPHICS", "VARIABLE"]
        )
        if include_current_selection:
            self.keyword.addItem("Current Selection")
        self.field = QComboBox(self)
        self.field.setEditable(True)
        self.field.setPlaceholderText("Choose or enter a field")
        self._fields: dict[str, list[str]] = {}
        self.container_only = False
        self.keyword.currentTextChanged.connect(self._update_fields)
        layout.addWidget(self.keyword)
        layout.addWidget(self.field)
        self._update_fields()

    def set_fields(self, demographics: list[str], variables: list[str]) -> None:
        self._fields = {"DEMOGRAPHICS": demographics, "VARIABLE": variables}
        self._update_fields()

    def _update_fields(self) -> None:
        name = self.keyword.currentText()
        previous = self.field.currentText()
        self.field.clear()
        self.field.addItems(self._fields.get(name, []))
        if previous:
            self.field.setCurrentText(previous)
        self.field.setVisible(
            name in {"DEMOGRAPHICS", "VARIABLE"} and not self.container_only
        )

    def reference(self, container=False) -> str:
        name = self.keyword.currentText()
        if container or name not in {"DEMOGRAPHICS", "VARIABLE"}:
            return name
        field = self.field.currentText().strip()
        if not field:
            raise rules_helpers.RuleError(f"Choose or enter a field for {name}.")
        return str(rules_helpers.parse_reference(f"{name}[{field!r}]"))


class _ConditionEditor(QWidget):
    def __init__(self, parent=None, first=False):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.join = QComboBox(self)
        self.join.addItems(["IF"] if first else ["AND", "OR"])
        self.source = _ReferenceEditor(self, include_current_selection=True)
        top.addWidget(self.join)
        top.addWidget(self.source, 1)
        self.remove_button = QPushButton("Remove", self)
        self.remove_button.setVisible(not first)
        top.addWidget(self.remove_button)
        layout.addLayout(top)
        comparison = QHBoxLayout()
        self.operator = QComboBox(self)
        self.operator.addItems(list(rules_helpers.operators()))
        self.value = QLineEdit(self)
        self.value.setPlaceholderText('Value, number, or list: ["v1", "v2"]')
        self.case_sensitive = QCheckBox("Case sensitive", self)
        comparison.addWidget(self.operator)
        comparison.addWidget(self.value, 1)
        comparison.addWidget(self.case_sensitive)
        layout.addLayout(comparison)
        self._previous_operator = self.operator.currentText()
        self.source.keyword.currentTextChanged.connect(self._update_condition_controls)
        self.operator.currentTextChanged.connect(self._update_condition_controls)
        self._update_condition_controls()

    def _update_condition_controls(self) -> None:
        selected = self.source.keyword.currentText() == "Current Selection"
        if selected and self.operator.isEnabled():
            self._previous_operator = self.operator.currentText()
            self.operator.blockSignals(True)
            self.operator.setCurrentText("is member of")
            self.operator.blockSignals(False)
        elif not selected and not self.operator.isEnabled():
            self.operator.blockSignals(True)
            self.operator.setCurrentText(self._previous_operator)
            self.operator.blockSignals(False)
        self.operator.setEnabled(not selected)
        self.value.setEnabled(
            not selected and self.operator.currentText() not in {"is empty", "is not empty"}
        )
        self.value.setPlaceholderText(
            "Selected filenames are captured when adding the rule"
            if selected else 'Value, number, or list: ["v1", "v2"]'
        )
        self.case_sensitive.setEnabled(not selected)

    def condition(self, selected_filenames=None) -> dict:
        if self.source.keyword.currentText() == "Current Selection":
            filenames = list(dict.fromkeys(selected_filenames or []))
            if not filenames:
                raise rules_helpers.RuleError(
                    "Select one or more files in the demographics table first."
                )
            return {"check": "FILENAME", "is member of": filenames}
        name = self.operator.currentText()
        return {
            "check": self.source.reference(),
            name: _value(self.value.text()) if self.value.isEnabled() else True,
            "case_sensitive": self.case_sensitive.isChecked(),
        }


class DemographicsRuleBuilder(QWidget):
    """Build one IF/THEN rule; the parent owns and executes the recipe."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.always = QCheckBox("Always apply (no IF condition)", self)
        layout.addWidget(self.always)
        self.conditions_panel = QWidget(self)
        self.conditions_layout = QVBoxLayout(self.conditions_panel)
        self.conditions_layout.setContentsMargins(0, 0, 0, 0)
        self.conditions: list[_ConditionEditor] = []
        self._demographics: list[str] = []
        self._variables: list[str] = []
        self.add_condition()
        layout.addWidget(self.conditions_panel)
        self.add_condition_button = QPushButton("Add AND / OR condition", self)
        self.add_condition_button.clicked.connect(self.add_condition)
        layout.addWidget(self.add_condition_button)
        self.else_if_button = QPushButton("Add ELSE IF condition", self)
        self.else_if_button.clicked.connect(self.add_else_if)
        self.else_if_branches: list[dict] = []
        self.else_if_boxes: list[QGroupBox] = []
        hint = QLabel("Conditions are combined from top to bottom.", self)
        layout.addWidget(hint)
        self.always.toggled.connect(self.conditions_panel.setDisabled)
        self.always.toggled.connect(self.add_condition_button.setDisabled)
        self.always.toggled.connect(self.else_if_button.setDisabled)

        form = QFormLayout()
        self.action = QComboBox(self)
        for label, name in [
            ("Set a value", "set"), ("Build a string", "template"),
            ("Copy from a keyword", "copy"),
            ("Split text using a pattern", "split"), ("Delete a field", "delete"),
        ]:
            self.action.addItem(label, name)
        form.addRow("THEN", self.action)
        self.source = _ReferenceEditor(self)
        self.source_label = QLabel("Read from", self)
        form.addRow(self.source_label, self.source)
        self.pattern = QLineEdit(self)
        self.pattern.setPlaceholderText("{pair}-pair-{visit}-{relationship}_{scan}.snirf")
        self.pattern_label = QLabel("Split pattern", self)
        form.addRow(self.pattern_label, self.pattern)
        self.target = _ReferenceEditor(self, writable=True)
        form.addRow("Output to", self.target)
        self.value = QLineEdit(self)
        self.value.setPlaceholderText("Text, number, true/false, or JSON list")
        self.value_label = QLabel("Value", self)
        form.addRow(self.value_label, self.value)
        self.split_hint = QLabel(
            "Each {field} in the pattern becomes an output field; {} ignores a part.", self
        )
        self.split_hint.setWordWrap(True)
        layout.addLayout(form)
        layout.addWidget(self.split_hint)
        layout.addWidget(self.else_if_button)
        layout.addStretch()
        self.action.currentIndexChanged.connect(self._update_action)
        self._update_action()

    def add_condition(self) -> _ConditionEditor:
        condition = _ConditionEditor(self, first=not self.conditions)
        condition.source.set_fields(self._demographics, self._variables)
        condition.remove_button.clicked.connect(lambda: self._remove_condition(condition))
        self.conditions.append(condition)
        self.conditions_layout.addWidget(condition)
        return condition

    def _remove_condition(self, condition: _ConditionEditor) -> None:
        self.conditions.remove(condition)
        self.conditions_layout.removeWidget(condition)
        condition.deleteLater()

    def add_else_if(self) -> None:
        box = QGroupBox("ELSE IF", self)
        box_layout = QVBoxLayout(box)
        condition_layout = QVBoxLayout()
        condition_layout.setContentsMargins(0, 0, 0, 0)
        conditions = []
        first = _ConditionEditor(box, first=True)
        first.source.keyword.addItem("Current Selection")
        first.join.setItemText(0, "ELSE IF")
        first.source.set_fields(self._demographics, self._variables)
        conditions.append(first)
        condition_layout.addWidget(first)
        box_layout.addLayout(condition_layout)
        add_condition = QPushButton("Add AND / OR condition", box)
        add_condition.clicked.connect(
            lambda checked=False, parent=box, target=conditions, container=condition_layout:
            self._add_branch_condition(parent, target, container)
        )
        box_layout.addWidget(add_condition)

        action_form = QFormLayout()
        action = QComboBox(box)
        for label, name in [
            ("Set a value", "set"), ("Build a string", "template"),
            ("Copy from a keyword", "copy"),
            ("Split text using a pattern", "split"), ("Delete a field", "delete"),
        ]:
            action.addItem(label, name)
        action_form.addRow("THEN", action)
        source = _ReferenceEditor(box)
        source.set_fields(self._demographics, self._variables)
        source_label = QLabel("Read from", box)
        action_form.addRow(source_label, source)
        pattern = QLineEdit(box)
        pattern.setPlaceholderText("{pair}-pair-{visit}-{relationship}_{scan}.snirf")
        pattern_label = QLabel("Split pattern", box)
        action_form.addRow(pattern_label, pattern)
        target = _ReferenceEditor(box, writable=True)
        target.set_fields(self._demographics, self._variables)
        action_form.addRow("Output to", target)
        value = QLineEdit(box)
        value.setPlaceholderText("Text, number, true/false, or JSON list")
        value_label = QLabel("Value", box)
        action_form.addRow(value_label, value)
        box_layout.addLayout(action_form)

        def update_action():
            selected = action.currentData()
            source_label.setVisible(selected in {"copy", "split"})
            source.setVisible(selected in {"copy", "split"})
            pattern_label.setVisible(selected == "split")
            pattern.setVisible(selected == "split")
            target.container_only = selected == "split"
            target.field.setVisible(selected != "split")
            value_label.setVisible(selected in {"set", "template"})
            value.setVisible(selected in {"set", "template"})
            value.setPlaceholderText(
                "{pair}_{relationship}; also {VARIABLE['scan']}"
                if selected == "template" else "Text, number, true/false, or JSON list"
            )

        action.currentIndexChanged.connect(update_action)
        update_action()
        remove = QPushButton("Remove ELSE IF", box)
        remove.clicked.connect(lambda: self._remove_else_if(box))
        box_layout.addWidget(remove)
        self.layout().insertWidget(self.layout().indexOf(self.else_if_button), box)
        self.always.toggled.connect(box.setDisabled)
        self.else_if_boxes.append(box)
        self.else_if_branches.append({
            "conditions": conditions, "action": action, "source": source,
            "pattern": pattern, "target": target, "value": value,
        })

    def _add_branch_condition(self, parent, target, container) -> None:
        condition = _ConditionEditor(parent, first=False)
        condition.source.set_fields(self._demographics, self._variables)
        target.append(condition)
        container.addWidget(condition)
        condition.remove_button.clicked.connect(
            lambda: self._remove_branch_condition(condition, target, container)
        )

    @staticmethod
    def _remove_branch_condition(condition, target, container) -> None:
        if condition in target and len(target) > 1:
            target.remove(condition)
            container.removeWidget(condition)
            condition.deleteLater()

    def _remove_else_if(self, box) -> None:
        index = self.else_if_boxes.index(box)
        self.else_if_boxes.pop(index)
        self.else_if_branches.pop(index)
        self.layout().removeWidget(box)
        box.deleteLater()

    def _update_action(self) -> None:
        action = self.action.currentData()
        for widget in (self.source_label, self.source):
            widget.setVisible(action in {"copy", "split"})
        for widget in (self.pattern_label, self.pattern, self.split_hint):
            widget.setVisible(action == "split")
        for widget in (self.value_label, self.value):
            widget.setVisible(action in {"set", "template"})
        self.value.setPlaceholderText(
            "{pair}_{relationship}; also {VARIABLE['scan']}"
            if action == "template" else "Text, number, true/false, or JSON list"
        )
        self.value.setToolTip(
            "Bare {field} names prefer demographics, then variables. "
            "Use {DEMOGRAPHICS['field']} or {VARIABLE['field']} to select explicitly."
            if action == "template" else ""
        )
        self.target.container_only = action == "split"
        self.target.field.setVisible(not self.target.container_only)

    def set_fields(self, demographics: list[str], variables: list[str]) -> None:
        self._demographics, self._variables = demographics, variables
        editors = [self.source, self.target, *(c.source for c in self.conditions)]
        for branch in self.else_if_branches:
            editors.extend((branch["source"], branch["target"]))
            editors.extend(c.source for c in branch["conditions"])
        for editor in editors:
            editor.set_fields(demographics, variables)
        self._update_action()

    def rule(self, selected_filenames=None) -> dict:
        def action_step(action, source, pattern, target, value):
            operation = action.currentData()
            destination = target.reference(container=operation == "split")
            if operation == "split":
                return {"split": source.reference(), "pattern": pattern.text(),
                        "into": destination}
            if operation == "copy":
                return {"set": destination, "from": source.reference()}
            if operation == "delete":
                return {"delete": destination}
            if operation == "template":
                return {"set": destination, "template": value.text()}
            return {"set": destination, "to": _value(value.text())}

        def condition_group(editors):
            result = editors[0].condition(selected_filenames)
            for editor in editors[1:]:
                group = "all" if editor.join.currentText() == "AND" else "any"
                result = {
                    group: [
                        result,
                        editor.condition(selected_filenames),
                    ]
                }
            return result

        action = self.action.currentData()
        target = self.target.reference(container=action == "split")
        if action == "split":
            step = {
                "split": self.source.reference(), "pattern": self.pattern.text(),
                "into": target,
            }
        elif action == "copy":
            step = {"set": target, "from": self.source.reference()}
        elif action == "delete":
            step = {"delete": target}
        elif action == "template":
            step = {"set": target, "template": self.value.text()}
        else:
            step = {"set": target, "to": _value(self.value.text())}
        if not self.always.isChecked():
            step = {"if": condition_group(self.conditions), "then": step}
        if self.else_if_branches:
            branches = []
            for branch in self.else_if_branches:
                branches.append({
                    "if": condition_group(branch["conditions"]),
                    "then": action_step(
                        branch["action"], branch["source"], branch["pattern"],
                        branch["target"], branch["value"],
                    ),
                })
            if "if" not in step:
                raise rules_helpers.RuleError("Add an IF condition before adding ELSE IF branches.")
            step["else if"] = branches
        errors = rules_helpers.validate_ruleset([step])
        if errors:
            raise rules_helpers.RuleError("\n".join(errors))
        return step
