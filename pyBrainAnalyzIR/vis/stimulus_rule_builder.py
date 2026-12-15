"""Editors for task-specific stimulus rule groups."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QPushButton,
    QScrollArea, QSplitter, QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

from pyBrainAnalyzIR.utils import stimulus_rules as sr

AlignmentOpener = Callable[[str, Callable[[sr.AlignmentRule], None]], QDialog | None]


class ConditionEditor(QWidget):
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
        header.addWidget(self.kind)
        self.remove_button = QPushButton("Remove", self)
        header.addWidget(self.remove_button)
        layout.addLayout(header)
        self.names = QLineEdit(self)
        self.names.setPlaceholderText("Event name(s), comma-separated")
        layout.addWidget(self.names)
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

    def _update_operators(self) -> None:
        self.operator.clear()
        if self.kind.currentData() == "count":
            choices = [
                ("Any", "any"), ("Exactly", "exactly"), ("Less than", "less"),
                ("More than", "more"), ("At least", "at_least"), ("At most", "at_most"),
            ]
        else:
            choices = [("Exactly (s)", "exactly"), ("Between (s)", "between")]
        for label, value in choices:
            self.operator.addItem(label, value)
        self._update_fields()

    def _update_fields(self) -> None:
        self.value.setVisible(self.operator.currentData() != "any")
        self.value.setPlaceholderText("Count" if self.kind.currentData() == "count" else "Seconds")
        self.upper.setVisible(self.operator.currentData() == "between")

    def condition(self) -> sr.Condition:
        names = tuple(name.strip() for name in self.names.text().split(","))
        if not all(names):
            raise ValueError("Enter one or more event names separated by commas.")
        try:
            value = 0.0 if self.operator.currentData() == "any" else float(self.value.text())
            upper = float(self.upper.text()) if self.operator.currentData() == "between" else None
        except ValueError:
            raise ValueError("Enter a number for each condition value.") from None
        return sr.Condition(
            names=names, kind=self.kind.currentData(), operator=self.operator.currentData(),
            value=value, upper=upper, join="AND" if self.join.currentText() == "IF"
            else self.join.currentText(),
        )


class ConditionsPanel(QWidget):
    def __init__(self, title: str, *, verification: bool, parent=None):
        super().__init__(parent)
        self.verification = verification
        self.conditions: list[ConditionEditor] = []
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(title, self))
        hint = QLabel(
            "Optional. Conditions are evaluated top to bottom; each name must match.",
            self,
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.rows = QVBoxLayout()
        layout.addLayout(self.rows)
        add = QPushButton("Add condition", self)
        add.clicked.connect(self.add_condition)
        layout.addWidget(add)
        layout.addStretch()

    def add_condition(self) -> ConditionEditor:
        editor = ConditionEditor(first=not self.conditions, verification=self.verification)
        editor.remove_button.clicked.connect(lambda: self.remove_condition(editor))
        self.conditions.append(editor)
        self.rows.addWidget(editor)
        return editor

    def remove_condition(self, editor: ConditionEditor) -> None:
        self.conditions.remove(editor)
        self.rows.removeWidget(editor)
        editor.deleteLater()
        if self.conditions:
            first = self.conditions[0].join
            first.clear()
            first.addItem("IF")

    def values(self) -> list[sr.Condition]:
        return [editor.condition() for editor in self.conditions]


class RuleGroupEditor(QWidget):
    def __init__(self, task: str, open_alignment: AlignmentOpener, parent=None):
        super().__init__(parent)
        self.task = task
        self.open_alignment = open_alignment
        self.rules: list[sr.AlignmentRule] = []
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal, self)
        self.entry = ConditionsPanel("Entry logic", verification=False)
        self.verify = ConditionsPanel("Verification", verification=True)
        pipeline = QWidget()
        pipeline_layout = QVBoxLayout(pipeline)
        pipeline_layout.addWidget(QLabel("Rules pipeline", pipeline))
        self.rule_type = QComboBox(pipeline)
        self.rule_type.addItem("Adjust timing alignment", "alignment")
        pipeline_layout.addWidget(self.rule_type)
        self.add_alignment = QPushButton("Edit alignment && add rule...", pipeline)
        self.add_alignment.clicked.connect(self._add_alignment)
        pipeline_layout.addWidget(self.add_alignment)
        self.rules_list = QListWidget(pipeline)
        pipeline_layout.addWidget(self.rules_list)
        buttons = QHBoxLayout()
        for label, callback in [
            ("Up", lambda: self.move_rule(-1)), ("Down", lambda: self.move_rule(1)),
            ("Remove", self.remove_rule),
        ]:
            button = QPushButton(label, pipeline)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        pipeline_layout.addLayout(buttons)
        for panel in (self.entry, pipeline, self.verify):
            scroll = QScrollArea(splitter)
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            splitter.addWidget(scroll)
            splitter.setStretchFactor(splitter.count() - 1, 1)
        layout.addWidget(splitter)

    def _add_alignment(self) -> None:
        viewer = self.open_alignment(self.task, self.add_rule)
        if viewer is not None:
            self.destroyed.connect(viewer.reject)

    def add_rule(self, rule: sr.AlignmentRule) -> None:
        self.rules.append(rule)
        self.rules_list.addItem(f"Adjust timing alignment: {rule.method}")

    def move_rule(self, direction: int) -> None:
        index = self.rules_list.currentRow()
        target = index + direction
        if index < 0 or not 0 <= target < len(self.rules):
            return
        self.rules[index], self.rules[target] = self.rules[target], self.rules[index]
        item = self.rules_list.takeItem(index)
        self.rules_list.insertItem(target, item)
        self.rules_list.setCurrentRow(target)

    def remove_rule(self) -> None:
        index = self.rules_list.currentRow()
        if index >= 0:
            self.rules.pop(index)
            self.rules_list.takeItem(index)

    def group(self) -> sr.RuleGroup:
        return sr.RuleGroup(self.entry.values(), list(self.rules), self.verify.values())


class TaskRulesPage(QWidget):
    def __init__(
        self, task: str, open_alignment: AlignmentOpener,
        run_groups: Callable[[str], None], parent=None,
    ):
        super().__init__(parent)
        self.task = task
        self.open_alignment = open_alignment
        self.next_group = 1
        layout = QVBoxLayout(self)
        self.groups = QTabWidget(self)
        self.groups.setMovable(True)
        self.groups.setTabsClosable(True)
        self.groups.tabCloseRequested.connect(self.remove_group)
        layout.addWidget(self.groups, 1)
        self.messages = QLabel(self)
        self.messages.setWordWrap(True)
        self.messages.setText("Add a rule group to begin.")
        layout.addWidget(self.messages)

    def add_group(self) -> RuleGroupEditor:
        group = RuleGroupEditor(self.task, self.open_alignment, self.groups)
        index = self.groups.addTab(group, f"Rule group {self.next_group}")
        self.next_group += 1
        self.groups.setCurrentIndex(index)
        return group

    def remove_group(self, index: int) -> None:
        group = self.groups.widget(index)
        self.groups.removeTab(index)
        group.deleteLater()

    def values(self) -> list[sr.RuleGroup]:
        groups = []
        for index in range(self.groups.count()):
            editor = self.groups.widget(index)
            if not isinstance(editor, RuleGroupEditor):
                raise ValueError("Invalid stimulus rule group.")
            groups.append(editor.group())
        return groups


class StimulusRulesPanel(QWidget):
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
            self.stack.addWidget(page)
        self.stack.setCurrentWidget(self.pages[task])

    def add_group(self) -> RuleGroupEditor | None:
        page = self.stack.currentWidget()
        return page.add_group() if isinstance(page, TaskRulesPage) else None
