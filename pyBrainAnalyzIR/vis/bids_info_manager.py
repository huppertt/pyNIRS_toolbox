"""Tabbed GUI for editing BIDS README and dataset-description metadata."""
from __future__ import annotations

import json
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QPlainTextEdit,
    QMessageBox,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


class BidsTemplateEditor(QScrollArea):
    """Scrollable form with one text box per README or dataset-description field.

    String fields are edited as text, lists of strings as one item per line,
    and everything else as JSON.  ``include`` adds an "Include in ReadME"
    checkbox per field.
    """

    def __init__(
        self,
        name: str,
        template: dict,
        include: dict[str, bool] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.name = name
        self.editors: dict[str, QPlainTextEdit] = {}
        self.checkboxes: dict[str, QCheckBox] = {}
        self._with_include = include is not None
        self.set_template(template, include)

    def set_template(self, template: dict, include: dict[str, bool] | None = None) -> None:
        self.template = dict(template)
        self.editors = {}
        self.checkboxes = {}
        include = include or {}
        page = QWidget(self)
        form = QFormLayout(page)
        for key, value in self.template.items():
            editor = QPlainTextEdit(page)
            editor.setObjectName(f"{self.name}:{key}")
            editor.setPlainText(self.format_value(value))
            editor.setMinimumHeight(170 if isinstance(value, str) else 190)
            editor.setMinimumWidth(560)
            if self._with_include:
                row = QWidget(page)
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.addWidget(editor, stretch=1)
                checkbox = QCheckBox("Include in ReadME", row)
                checkbox.setChecked(include.get(key, True))
                row_layout.addWidget(checkbox)
                self.checkboxes[key] = checkbox
                form.addRow(key, row)
            else:
                form.addRow(key, editor)
            self.editors[key] = editor
        self.setWidget(page)

    @staticmethod
    def format_value(value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return "\n".join(value)
        return json.dumps(value, indent=2, ensure_ascii=False)

    def values(self) -> dict:
        """Return the edited values; raise ``ValueError`` for invalid JSON fields."""
        parsed = {}
        for key, editor in self.editors.items():
            text = editor.toPlainText()
            original = self.template[key]
            if isinstance(original, str):
                parsed[key] = text
            elif isinstance(original, list) and all(
                isinstance(item, str) for item in original
            ):
                parsed[key] = [line.strip() for line in text.splitlines() if line.strip()]
            else:
                try:
                    parsed[key] = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{key} must contain valid JSON.") from exc
        return parsed

    def include_values(self) -> dict[str, bool]:
        return {key: checkbox.isChecked() for key, checkbox in self.checkboxes.items()}


class BidsInfoManager(QDialog):
    """Edit the BIDS README and dataset-description dictionaries."""

    def __init__(self, dataset: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Edit BIDS Information")
        self.resize(1100, 850)
        self._dataset = dataset
        self._values: dict[str, dict] = {}

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        self.tabs.setTabPosition(QTabWidget.North)
        self.readme_editor = BidsTemplateEditor(
            "ReadMe", dataset.readme(), dataset.readme_include(), self.tabs
        )
        self.description_editor = BidsTemplateEditor(
            "Dataset Description", dataset.data_description(), parent=self.tabs
        )
        self.tabs.addTab(self.readme_editor, "ReadMe")
        self.tabs.addTab(self.description_editor, "Dataset Description")
        self._editors = {
            "ReadMe": self.readme_editor.editors,
            "Dataset Description": self.description_editor.editors,
        }
        self._readme_checkboxes = self.readme_editor.checkboxes
        layout.addWidget(self.tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Save | QDialogButtonBox.Cancel, self
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    _format_value = staticmethod(BidsTemplateEditor.format_value)

    def _accept_if_valid(self) -> None:
        try:
            self._values["readme"] = self.readme_editor.values()
            self._values["dataset_description"] = self.description_editor.values()
        except ValueError as exc:
            QMessageBox.warning(self, "Edit BIDS Information", str(exc))
            return
        self.accept()

    def readme_values(self) -> dict:
        return self._values["readme"].copy()

    def readme_include_values(self) -> dict[str, bool]:
        return self.readme_editor.include_values()

    def dataset_description_values(self) -> dict:
        return self._values["dataset_description"].copy()
