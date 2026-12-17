"""Metadata-only BIDS import, rule-based editing and sidecar export.

Demographics rules preview against imported metadata. Stimulus groups are
task-specific and tried in tab order until verification succeeds. Their timing
alignment rules affect visualization only, not saved event times or SNIRF data.
The standalone entry point loads existing folders in a cancellable subprocess;
editing and export remain disabled until all metadata is loaded.
"""

from __future__ import annotations

import sys
import copy
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pandas as pd
from PySide6.QtCore import QPoint, QProcess, QProcessEnvironment, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QPlainTextEdit,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyleOptionHeader,
    QHeaderView,
    QInputDialog,
    QListWidget,
    QListWidgetItem,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyBrainAnalyzIR.io import bids, bids_metadata
from pyBrainAnalyzIR.utils import rules_helpers
from pyBrainAnalyzIR.utils import participants_exclusions as exclusions_io
from pyBrainAnalyzIR.utils import stimulus_rules
from pyBrainAnalyzIR.utils import stimulus_rules_io as stimulus_io
from pyBrainAnalyzIR.vis.bids_info_manager import BidsTemplateEditor
from pyBrainAnalyzIR.vis.demographics_manager import UnitsDialog
from pyBrainAnalyzIR.vis.demographics_rule_builder import DemographicsRuleBuilder
from pyBrainAnalyzIR.vis.stimulus_alignment_viewer import StimulusAlignmentWindow
from pyBrainAnalyzIR.vis.stimulus_rule_builder import StimulusRulesPanel
from pyBrainAnalyzIR.vis.stimulus_event_matrix import StimulusEventMatrix

_ALL_TASKS = "(all tasks)"

_BASE_COLUMNS = [
    "import", "Error", "File", "Subject", "Group", "Age", "Gender",
    "Duration (s)", "Channels",
]
_ERROR_TEXT = "Error reading file"
_PATH_KEY = "_path"
_ERROR_DETAIL_KEY = "_error_detail"
_DEMOGRAPHICS_KEY = "_demographics"
_VARIABLES_KEY = "_variables"
_EVENTS_KEY = "_events"
_DEMOGRAPHICS_RULES_RELATIVE_PATH = Path("analysis/bids_import/demographics_rules.json")
_REQUIRED_DEMOGRAPHICS = ["subject", "session", "task", "run", "exclude"]
_SUBJECT_ALIASES = (
    "subject", "subj", "subjID", "subjectID", "ID", "name",
    "subject_id", "participant_id", "subjid", "sub",
)


def _snirf_groups(recording: h5py.Group, wrapper: str, prefix: str) -> list[h5py.Group]:
    collection = recording.get(wrapper)
    if isinstance(collection, h5py.Group):
        return [item for item in collection.values() if isinstance(item, h5py.Group)]
    return [
        item for name, item in recording.items()
        if name.startswith(prefix)
        and name[len(prefix):].isdigit()
        and isinstance(item, h5py.Group)
    ]


class _SortableItem(QTableWidgetItem):
    def __init__(self, text: str, sort_value: Any | None = None):
        super().__init__(text)
        if sort_value is not None:
            self.setData(Qt.UserRole, sort_value)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        left, right = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if (
            isinstance(left, (int, float))
            and not isinstance(left, bool)
            and isinstance(right, (int, float))
            and not isinstance(right, bool)
        ):
            return left < right
        return self.text().casefold() < other.text().casefold()


class _GroupedHeaderView(QHeaderView):
    GROUP_HEIGHT = 22

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        hint.setHeight(hint.height() + self.GROUP_HEIGHT)
        return hint

    @staticmethod
    def _group_for_section(section: int) -> str:
        if 3 <= section <= 6:
            return "Demographics"
        if section in (7, 8):
            return "File Info"
        if section >= len(_BASE_COLUMNS):
            return "Stimulus"
        return ""

    def paintSection(self, painter: QPainter, rect: QRect, logical_index: int) -> None:
        if not rect.isValid():
            return
        lower = rect.adjusted(0, self.GROUP_HEIGHT, 0, 0)
        super().paintSection(painter, lower, logical_index)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        painter.setClipRegion(event.region())
        visual = 0
        while visual < self.count():
            logical = self.logicalIndex(visual)
            group = self._group_for_section(logical)
            if not group or self.isSectionHidden(logical):
                visual += 1
                continue
            first_visual = visual
            last_visual = visual
            while last_visual + 1 < self.count():
                next_logical = self.logicalIndex(last_visual + 1)
                if (
                    self.isSectionHidden(next_logical)
                    or self._group_for_section(next_logical) != group
                ):
                    break
                last_visual += 1
            first_logical = self.logicalIndex(first_visual)
            last_logical = self.logicalIndex(last_visual)
            left = self.sectionViewportPosition(first_logical)
            right = (
                self.sectionViewportPosition(last_logical)
                + self.sectionSize(last_logical)
            )
            option = QStyleOptionHeader()
            option.initFrom(self)
            option.rect = QRect(left, 0, right - left, self.GROUP_HEIGHT)
            option.section = first_logical
            option.orientation = Qt.Horizontal
            option.text = group
            option.textAlignment = Qt.AlignCenter
            option.state |= QStyle.State_Raised
            self.style().drawControl(QStyle.CE_Header, option, painter, self)
            visual = last_visual + 1
        painter.end()


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, np.ndarray):
        return ", ".join(_text(item) for item in value.flat if _text(item))
    return str(value).strip() if value is not None else ""


def _recording_inventory(path: Path) -> dict[str, Any]:
    """Read SNIRF metadata, dimensions, and event labels without loading signal arrays."""
    events: dict[str, int] = {}
    with h5py.File(path, "r") as snirf:
        nirs_container = snirf.get("nirs")
        if nirs_container is None:
            raise ValueError(f"{path} has no SNIRF nirs group")
        group_names = sorted(
            (
                name for name, value in nirs_container.items()
                if name.startswith("nirs") and isinstance(value, h5py.Group)
            ),
            key=lambda name: int(name[4:]) if name[4:].isdigit() else 0,
        )
        duration = ""
        scan_bounds = None
        channels = 0
        recording_groups = (
            [nirs_container[name] for name in group_names]
            if group_names
            else [nirs_container]
        )
        metadata: dict[str, str] = {}
        demographics: dict[str, str] = {}
        for nirs in recording_groups:
            tags = nirs.get("metaDataTags")
            if tags is not None:
                for name, value in tags.items():
                    if isinstance(value, h5py.Dataset):
                        demographics.setdefault(name, _text(value[()]))
            for output, keys in {
                "Subject": _SUBJECT_ALIASES,
                "Group": ("Group", "group", "group_id"),
                "Age": ("SubjectAge", "age"),
                "Gender": ("SubjectSex", "gender", "sex"),
            }.items():
                if output in metadata or tags is None:
                    continue
                metadata[output] = next(
                    (
                        _text(tags[existing][()])
                        for key in keys
                        for existing in tags
                        if existing.casefold() == key.casefold()
                    ),
                    "",
                )

            for data_group in _snirf_groups(nirs, "data", "data"):
                timeseries = data_group.get("dataTimeSeries")
                if timeseries is not None and len(timeseries.shape) >= 2:
                    channels = max(channels, int(timeseries.shape[1]))
                time = data_group.get("time")
                if time is not None and time.size:
                    endpoints = np.asarray([time[0], time[-1]], dtype=float)
                    if time.size == 2 and timeseries is not None and timeseries.shape[0] > 2:
                        endpoints[1] = endpoints[0] + endpoints[1] * (timeseries.shape[0] - 1)
                    if not np.all(np.isfinite(endpoints)) or endpoints[1] < endpoints[0]:
                        raise ValueError(f"{path} has invalid recording time bounds")
                    scan_bounds = (
                        [float(endpoints[0]), float(endpoints[1])] if scan_bounds is None
                        else [min(scan_bounds[0], float(endpoints[0])),
                              max(scan_bounds[1], float(endpoints[1]))]
                    )
                    elapsed = abs(endpoints[1] - endpoints[0])
                    duration = f"{elapsed:.3f}".rstrip("0").rstrip(".")
            for stim in _snirf_groups(nirs, "stim", "stim"):
                event_name = _text(stim.get("name")[()]) if "name" in stim else ""
                event_data = stim.get("data")
                if event_name and event_data is not None:
                    events[event_name] = events.get(event_name, 0) + int(event_data.shape[0])

    for field, aliases in {
        "subject": _SUBJECT_ALIASES,
        "session": ("session", "session_id", "sessionID"),
        "task": ("task", "task_name", "taskName"),
        "run": ("run", "run_id", "runNumber"),
        "group": ("Group", "group", "group_id"),
        "age": ("SubjectAge", "age"),
        "gender": ("SubjectSex", "gender", "sex"),
    }.items():
        value = next(
            (value for alias in aliases for key, value in demographics.items()
             if key.casefold() == alias.casefold() and value),
            "",
        )
        for key in list(demographics):
            if key.casefold() in {alias.casefold() for alias in aliases}:
                del demographics[key]
        demographics[field] = value
    demographics["subject"] = metadata.get("Subject") or path.stem
    return {
        "import": True,
        "File": path.name,
        "Error": "",
        "Subject": metadata.get("Subject") or path.stem,
        "Group": metadata.get("Group", ""),
        "Age": metadata.get("Age", ""),
        "Gender": metadata.get("Gender", ""),
        "Duration (s)": duration,
        "Channels": str(channels) if channels else "",
        _VARIABLES_KEY: {"Scan duration (s)": duration, **events},
        _PATH_KEY: str(path),
        _DEMOGRAPHICS_KEY: demographics,
        "_scan_bounds": scan_bounds,
        **events,
    }


def _scan_file(path: Path) -> dict[str, Any]:
    try:
        return _recording_inventory(path)
    except Exception as exc:
        return {
            "import": False,
            "File": path.name,
            "Error": _ERROR_TEXT,
            "Subject": "",
            "Group": "",
            "Age": "",
            "Gender": "",
            "Duration (s)": "",
            "Channels": "",
            _PATH_KEY: str(path),
            _ERROR_DETAIL_KEY: f"{type(exc).__name__}: {exc}",
        }


def _bids_inventory_row(snirf_file: Path, bids_folder: Path) -> dict[str, Any]:
    inventory = _recording_inventory(snirf_file)
    stored = bids_metadata.read_bids_recording_metadata(snirf_file, bids_folder)
    demographics = {"exclude": False, **stored["demographics"]}
    variables = {"Scan duration (s)": inventory[_VARIABLES_KEY]["Scan duration (s)"]}
    row = {"File": snirf_file.name, _PATH_KEY: str(snirf_file),
           _DEMOGRAPHICS_KEY: demographics, _VARIABLES_KEY: variables,
           "_scan_bounds": inventory["_scan_bounds"]}
    if stored["events"] is None:
        variables.update({
            key: value for key, value in inventory[_VARIABLES_KEY].items()
            if key != "Scan duration (s)"
        })
    else:
        row[_EVENTS_KEY] = stored["events"]
        for event in stored["events"]:
            name = _text(event.get("trial_type", ""))
            if name and name != "n/a":
                variables[name] = variables.get(name, 0) + 1
    return row


class DatasetImportWindow(QDialog):
    """Choose a source folder and review its recordings and stimulus events."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Import data")
        self.resize(1100, 620)
        self._rows: list[dict[str, Any]] = []
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.import_folder_button = QPushButton("Import Folder", self)
        self.import_folder_button.clicked.connect(self.import_folder)
        toolbar.addWidget(self.import_folder_button)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        self.table = QTableWidget(0, len(_BASE_COLUMNS), self)
        self.table.setHorizontalHeader(_GroupedHeaderView(self.table))
        self.table.setHorizontalHeaderLabels(_BASE_COLUMNS)
        self.table.setColumnHidden(1, True)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSectionsClickable(True)
        self.table.setAlternatingRowColors(True)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_table_context_menu)
        layout.addWidget(self.table)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self
        )
        self.accept_button = self.button_box.button(QDialogButtonBox.Ok)
        self.accept_button.setText("Accept")
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box, alignment=Qt.AlignRight)

    def selected_rows(self) -> list[dict[str, Any]]:
        selected = []
        rows_by_path = {row.get(_PATH_KEY): row for row in self._rows}
        for visual_row in range(self.table.rowCount()):
            checkbox = self.table.item(visual_row, 0)
            file_item = self.table.item(visual_row, 2)
            error_item = self.table.item(visual_row, 1)
            if (
                checkbox is None
                or checkbox.checkState() != Qt.Checked
                or error_item is None
                or error_item.text()
                or file_item is None
            ):
                continue
            row = rows_by_path.get(file_item.data(Qt.UserRole))
            if row is not None:
                selected.append(row.copy())
        return selected

    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select NIRS data folder")
        if not folder:
            return
        try:
            files = sorted(
                path for path in Path(folder).rglob("*")
                if path.is_file() and path.suffix.casefold() == ".snirf"
            )
        except OSError as exc:
            QMessageBox.warning(self, "Import Dataset to BIDS", f"Could not read the selected folder:\n{exc}")
            return
        rows = [_scan_file(path) for path in files]
        if not rows:
            QMessageBox.information(self, "Import Dataset to BIDS", "No SNIRF files were found.")
            return
        subjects = {row["Subject"] for row in rows if row["Subject"]}
        answer = QMessageBox.question(
            self,
            "Confirm Import",
            f"{len(rows)} SNIRF files found ({len(subjects)} Subjects).\nImport these files into the table?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.add_rows(rows)

    def add_rows(self, rows: list[dict[str, Any]]) -> None:
        self._rows.extend(rows)
        event_names = list(dict.fromkeys(
            name for row in self._rows
            for name in row
            if name not in _BASE_COLUMNS and not name.startswith("_")
        ))
        headers = _BASE_COLUMNS + event_names
        self.table.setSortingEnabled(False)
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setColumnHidden(
            1, not any(row.get("Error") for row in self._rows)
        )
        self.table.setRowCount(len(self._rows))
        for row_index, values in enumerate(self._rows):
            checkbox = QTableWidgetItem()
            checkbox.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            checkbox.setCheckState(Qt.Checked if values.get("import", True) else Qt.Unchecked)
            self.table.setItem(row_index, 0, checkbox)
            for column_index, name in enumerate(headers[1:], start=1):
                value = values.get(name, "")
                sort_value = None
                if name == "Duration (s)" and value != "":
                    sort_value = float(value)
                elif name == "Channels" and value != "":
                    sort_value = int(value)
                elif name in event_names:
                    sort_value = int(value) if value != "" else -1
                item = _SortableItem(str(value), sort_value)
                if name == "File":
                    item.setData(Qt.UserRole, values.get(_PATH_KEY, ""))
                if name == "Error":
                    item.setToolTip(values.get(_ERROR_DETAIL_KEY, ""))
                if values.get("Error"):
                    item.setForeground(QColor("red"))
                self.table.setItem(row_index, column_index, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()

    def _show_table_context_menu(self, position: QPoint) -> None:
        index = self.table.indexAt(position)
        if not index.isValid():
            return
        error_item = self.table.item(index.row(), 1)
        file_item = self.table.item(index.row(), 2)
        if file_item is None or error_item is None or error_item.text() != _ERROR_TEXT:
            return
        path = file_item.data(Qt.UserRole)
        if not path:
            return
        menu = QMenu(self)
        rescan_action = menu.addAction("Rescan file")
        rescan_action.triggered.connect(
            lambda checked=False, file_path=path: self.rescan_file(file_path)
        )
        menu.exec(self.table.viewport().mapToGlobal(position))

    def rescan_file(self, file_path: str | Path) -> None:
        path = Path(file_path)
        replacement = _scan_file(path)
        for index, row in enumerate(self._rows):
            if row.get(_PATH_KEY) == str(path):
                self._rows[index] = replacement
                rows = self._rows
                self._rows = []
                self.add_rows(rows)
                return


class DatasetBidsManager(QMainWindow):
    """Main window for dataset BIDS management."""

    def __init__(self, bids_folder: str | Path, *, background_load: bool = False):
        super().__init__()
        self.setWindowTitle("Dataset BIDS Manager")
        self.resize(1200, 760)
        self.bids_folder = Path(bids_folder)
        self._loading = False
        self._load_incomplete = background_load
        self._loader: QProcess | None = None
        self._loader_cancelled = False
        self._loader_output = b""
        self._loader_stderr = b""
        self._loader_result: dict[str, Any] | None = None
        self._loader_error = ""
        self._closing = False
        self.import_window: DatasetImportWindow | None = None
        self._source_rows: list[dict[str, Any]] = []
        self._stimulus_source_cache: dict[str, Any] = {}
        self._pending_stimulus_updates: set[str] = set()
        self._stimulus_update_timer = QTimer(self)
        self._stimulus_update_timer.setSingleShot(True)
        self._stimulus_update_timer.setInterval(150)
        self._stimulus_update_timer.timeout.connect(self._auto_update_stimulus)
        self.stimulus_matrix: StimulusEventMatrix | None = None
        self._pending_deletions: set[Path] = set()
        self.participant_exclusions: list[dict[str, str]] = []
        self.demographics: list[dict[str, Any]] = []
        self.ruleset = rules_helpers.RuleSet()
        self._syncing_selection = False
        self._sort_field: tuple[str, str] | None = None
        self._sort_ascending = True
        self.column_units: dict[str, Any] = {}
        self.column_descriptions: dict[str, str] = {}
        menu_bar = self.menuBar()
        menu_bar.setNativeMenuBar(False)
        self.file_menu = menu_bar.addMenu("File")
        self.import_action = self.file_menu.addAction("Import data")
        self.import_action.triggered.connect(self.open_import_window)
        self.bids_menu = menu_bar.addMenu("Add BIDS Information")
        self.bids_menu.addAction(
            "Add Metadata Units and Descriptions",
            lambda checked=False: self.edit_units_and_descriptions(),
        )
        self.bids_menu.addAction(
            "Add Additional BIDS Variables",
            lambda checked=False: self.add_bids_variables(),
        )

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.addWidget(QLabel(f"BIDS folder: {self.bids_folder}", central))
        self.load_panel = QWidget(central)
        load_layout = QHBoxLayout(self.load_panel)
        load_layout.setContentsMargins(0, 0, 0, 0)
        self.load_status = QLabel(self.load_panel)
        load_layout.addWidget(self.load_status, 1)
        self.load_progress = QProgressBar(self.load_panel)
        self.load_progress.setMaximumWidth(180)
        load_layout.addWidget(self.load_progress)
        self.load_control = QPushButton("Cancel", self.load_panel)
        self.load_control.clicked.connect(self._control_background_load)
        load_layout.addWidget(self.load_control)
        layout.addWidget(self.load_panel)
        self.load_panel.hide()
        splitter = QSplitter(Qt.Vertical, central)
        self.upper_views = QStackedWidget(splitter)
        table_panel = QWidget(self.upper_views)
        self.upper_views.addWidget(table_panel)
        self.stimulus_matrix_panel = QWidget(self.upper_views)
        QVBoxLayout(self.stimulus_matrix_panel).setContentsMargins(0, 0, 0, 0)
        self.upper_views.addWidget(self.stimulus_matrix_panel)
        table_layout = QVBoxLayout(table_panel)
        table_layout.setContentsMargins(0, 0, 0, 0)
        self.show_all_checkbox = QCheckBox("Show all", table_panel)
        self.show_all_checkbox.setChecked(False)
        self.show_all_checkbox.toggled.connect(self._refresh_table)
        table_layout.addWidget(self.show_all_checkbox, alignment=Qt.AlignRight)
        self.table = QTableWidget(0, 0, table_panel)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(
            self._show_demographics_context_menu
        )
        self.table.horizontalHeader().setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.horizontalHeader().customContextMenuRequested.connect(
            self._show_demographics_header_context_menu
        )
        self.demographics_table = self.table

        self.variables_panel = QWidget(table_panel)
        variables_layout = QVBoxLayout(self.variables_panel)
        variables_layout.setContentsMargins(0, 0, 0, 0)
        variables_layout.addWidget(QLabel("VARIABLES", self.variables_panel))
        self.variables_table = QTableWidget(0, 0, self.variables_panel)
        self.variables_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.variables_table.setAlternatingRowColors(True)
        self.variables_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.variables_table.setSelectionMode(QTableWidget.ExtendedSelection)
        variables_layout.addWidget(self.variables_table)
        upper_splitter = QSplitter(Qt.Horizontal, table_panel)
        demographics_panel = QWidget(upper_splitter)
        demographics_layout = QVBoxLayout(demographics_panel)
        demographics_layout.setContentsMargins(0, 0, 0, 0)
        demographics_layout.addWidget(QLabel("DEMOGRAPHICS", demographics_panel))
        demographics_layout.addWidget(self.table)
        upper_splitter.addWidget(demographics_panel)
        upper_splitter.addWidget(self.variables_panel)
        upper_splitter.setStretchFactor(0, 1)
        upper_splitter.setStretchFactor(1, 1)
        table_layout.addWidget(upper_splitter)
        self.table.verticalScrollBar().valueChanged.connect(
            self.variables_table.verticalScrollBar().setValue
        )
        self.variables_table.verticalScrollBar().valueChanged.connect(
            self.table.verticalScrollBar().setValue
        )
        self.table.selectionModel().selectionChanged.connect(
            lambda selected, deselected: self._sync_table_selection(
                self.table, self.variables_table, selected
            )
        )
        self.variables_table.selectionModel().selectionChanged.connect(
            lambda selected, deselected: self._sync_table_selection(
                self.variables_table, self.table, selected
            )
        )
        self.table.horizontalHeader().sectionClicked.connect(
            lambda column: self._sort_dataset_table(self.table, column)
        )
        self.variables_table.horizontalHeader().sectionClicked.connect(
            lambda column: self._sort_dataset_table(self.variables_table, column)
        )
        self.tabs = QTabWidget(splitter)
        demographics_tab = QWidget(self.tabs)
        self.demographics_tab = demographics_tab
        tools_layout = QHBoxLayout(demographics_tab)
        scroll = QScrollArea(demographics_tab)
        scroll.setWidgetResizable(True)
        self.rule_builder = DemographicsRuleBuilder(scroll)
        scroll.setWidget(self.rule_builder)
        tools_layout.addWidget(scroll, 1)
        self.add_rule_button = QPushButton("Add rule ->", demographics_tab)
        self.add_rule_button.clicked.connect(self.add_rule)
        tools_layout.addWidget(self.add_rule_button)
        recipe_panel = QWidget(demographics_tab)
        recipe_layout = QVBoxLayout(recipe_panel)
        recipe_layout.addWidget(QLabel("Rules pipeline (applied in order)", recipe_panel))
        self.rules_view = QListWidget(recipe_panel)
        self.rules_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.rules_view.customContextMenuRequested.connect(self._show_rules_context_menu)
        recipe_layout.addWidget(self.rules_view)
        self.rule_messages = QPlainTextEdit(recipe_panel)
        self.rule_messages.setReadOnly(True)
        self.rule_messages.setPlaceholderText("Rule warnings appear here.")
        self.rule_messages.setMaximumHeight(80)
        recipe_layout.addWidget(self.rule_messages)
        tools_layout.addWidget(recipe_panel, 1)
        self.tabs.addTab(demographics_tab, "Edit Demographics")
        self.stimulus_tab = QWidget(self.tabs)
        stimulus_layout = QHBoxLayout(self.stimulus_tab)
        stimulus_layout.setContentsMargins(6, 6, 6, 6)
        stimulus_splitter = QSplitter(Qt.Horizontal, self.stimulus_tab)
        stimulus_controls = QWidget(stimulus_splitter)
        stimulus_controls.setMinimumWidth(170)
        controls_layout = QVBoxLayout(stimulus_controls)
        controls_layout.addWidget(QLabel("Task:", stimulus_controls))
        self.stimulus_task_combo = QComboBox(self.stimulus_tab)
        self.stimulus_task_combo.setMinimumWidth(0)
        self.stimulus_task_combo.setToolTip("Recordings whose 'task' demographic matches.")
        controls_layout.addWidget(self.stimulus_task_combo)
        self.view_marks_button = QPushButton("View event mark alignment...", stimulus_controls)
        self.view_marks_button.clicked.connect(
            lambda checked=False: self.open_stimulus_alignment()
        )
        controls_layout.addWidget(self.view_marks_button)
        self.add_stimulus_group_button = QPushButton("Add Rule Group", stimulus_controls)
        self.add_stimulus_group_button.clicked.connect(
            lambda checked=False: self.stimulus_rules_panel.add_group()
        )
        controls_layout.addWidget(self.add_stimulus_group_button)
        controls_layout.addStretch(1)
        self.stimulus_rules_panel = StimulusRulesPanel(
            self.open_rule_alignment, self.run_stimulus_groups, stimulus_splitter,
        )
        self.stimulus_rules_panel.changed.connect(self._schedule_stimulus_update)
        stimulus_splitter.addWidget(stimulus_controls)
        stimulus_splitter.addWidget(self.stimulus_rules_panel)
        stimulus_splitter.setStretchFactor(0, 1)
        stimulus_splitter.setStretchFactor(1, 3)
        stimulus_splitter.setSizes([250, 750])
        stimulus_layout.addWidget(stimulus_splitter)
        self.stimulus_task_combo.currentTextChanged.connect(self._stimulus_task_changed)
        self.stimulus_alignment_window: StimulusAlignmentWindow | None = None
        self.tabs.addTab(self.stimulus_tab, "Edit Stimulus/Events")
        self.readme_editor = BidsTemplateEditor(
            "ReadMe", bids.bids_README_template(),
            {key: True for key in bids.bids_README_template()}, self.tabs,
        )
        self.tabs.addTab(self.readme_editor, "Edit BIDS ReadME")
        self.description_editor = BidsTemplateEditor(
            "Dataset Description", bids.bids_dataset_description_template(),
            parent=self.tabs,
        )
        self.tabs.addTab(self.description_editor, "Edit Dataset Description")
        self.tabs.currentChanged.connect(self._update_upper_view)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 360])
        layout.addWidget(splitter)
        export_row = QHBoxLayout()
        self.export_message = QLabel(central)
        self.export_message.setStyleSheet("color: #b00020;")
        self.export_message.setWordWrap(True)
        export_row.addWidget(self.export_message, 1)
        self.export_button = QPushButton(central)
        self.export_button.clicked.connect(lambda checked=False: self.export_to_bids())
        export_row.addWidget(self.export_button)
        layout.addLayout(export_row)
        self.setCentralWidget(central)
        self._bids_has_data = False
        if background_load:
            self._set_loading_controls(False)
            self.load_panel.show()
            self.load_status.setText("Preparing to load BIDS metadata...")
            self.load_progress.setRange(0, 0)
            QTimer.singleShot(0, self.start_background_load)
        else:
            self._bids_has_data = bids_metadata.bids_folder_has_data(self.bids_folder)
            if self._bids_has_data:
                self.load_bids_folder()
        self._refresh_table()

    def open_import_window(self) -> DatasetImportWindow:
        self.import_window = DatasetImportWindow(self)
        self.import_window.accepted.connect(
            lambda dialog=self.import_window: self.add_imported_rows(
                dialog.selected_rows()
            )
        )
        self.import_window.show()
        return self.import_window

    def add_imported_rows(self, rows: list[dict[str, Any]]) -> None:
        paths = {row[_PATH_KEY] for row in self._source_rows}
        additions = []
        for row in rows:
            path = str(row.get(_PATH_KEY, ""))
            if path in paths or row.get("Error") or not row.get("import", True):
                continue
            if not path:
                QMessageBox.warning(self, "Import data", "An imported file has no source path.")
                return
            item = copy.deepcopy(row)
            item[_PATH_KEY] = path
            if _DEMOGRAPHICS_KEY not in item:
                item[_DEMOGRAPHICS_KEY] = {
                    field: row.get(field, row.get(field.capitalize(), ""))
                    for field in [*_REQUIRED_DEMOGRAPHICS, "group", "age", "gender"]
                }
            if item[_DEMOGRAPHICS_KEY].get("exclude") in (None, ""):
                item[_DEMOGRAPHICS_KEY]["exclude"] = False
            if _VARIABLES_KEY not in item:
                item[_VARIABLES_KEY] = {}
                if row.get("Duration (s)", "") != "":
                    item[_VARIABLES_KEY]["Scan duration (s)"] = row["Duration (s)"]
                item[_VARIABLES_KEY].update({
                    key: value for key, value in row.items()
                    if key not in _BASE_COLUMNS and not key.startswith("_")
                })
            additions.append(item)
            paths.add(path)
        candidate = self._source_rows + additions
        if self._apply_recipe(self.ruleset, candidate):
            self._apply_participant_exclusions()
            self._source_rows = candidate
            self._refresh_table()

    def add_rule(self) -> None:
        try:
            candidate = rules_helpers.RuleSet([
                *self.ruleset,
                self.rule_builder.rule(self._selected_filenames()),
            ])
        except (ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Invalid rule", str(exc))
            return
        if self._apply_recipe(candidate, self._source_rows):
            self.ruleset = candidate
            self._refresh_rules_view()
            self._refresh_table()

    def _refresh_rules_view(self) -> None:
        self.rules_view.clear()
        for index, rule in enumerate(self.ruleset, 1):
            description = rules_helpers.describe_ruleset([rule])
            first_line = description.splitlines()[0].split(".", 1)[-1].strip()
            label = f"{index}. {rule.get('name', first_line)}"
            item = QListWidgetItem(label)
            item.setToolTip(description)
            self.rules_view.addItem(item)

    def _show_rules_context_menu(self, position) -> None:
        item = self.rules_view.itemAt(position)
        menu = QMenu(self)
        if item is not None:
            index = self.rules_view.row(item)
            remove_action = menu.addAction("Remove rule")
            move_up_action = menu.addAction("Move up")
            move_down_action = menu.addAction("Move down")
            move_up_action.setEnabled(index > 0)
            move_down_action.setEnabled(index < len(self.ruleset) - 1)
            remove_action.triggered.connect(lambda: self.remove_rule(index))
            move_up_action.triggered.connect(lambda: self.move_rule(index, -1))
            move_down_action.triggered.connect(lambda: self.move_rule(index, 1))
            menu.addSeparator()
        export_action = menu.addAction("Export Rules JSON")
        import_action = menu.addAction("Import Rules JSON")
        export_action.triggered.connect(self._export_rules_json)
        import_action.triggered.connect(self._import_rules_json)
        menu.exec(self.rules_view.viewport().mapToGlobal(position))

    def _export_rules_json(self, checked: bool = False) -> None:
        dialog = QFileDialog(self, "Export Rules JSON")
        dialog.setOptions(QFileDialog.DontUseNativeDialog)
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setFileMode(QFileDialog.AnyFile)
        dialog.setNameFilter("JSON files (*.json);;All files (*)")
        dialog.setDefaultSuffix("json")
        dialog.selectFile("demographics_rules.json")
        dialog.setModal(True)
        if dialog.exec() != QFileDialog.Accepted:
            return
        path = dialog.selectedFiles()[0]
        try:
            rules_helpers.save_ruleset(self.ruleset, path)
        except OSError as exc:
            QMessageBox.warning(self, "Export Rules JSON", str(exc))

    def _import_rules_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Rules JSON", "",
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return
        try:
            candidate = rules_helpers.load_ruleset(path)
            errors = candidate.validate()
            if errors:
                raise rules_helpers.RuleError(
                    "The ruleset has problems:\n  " + "\n  ".join(errors)
                )
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Import Rules JSON", str(exc))
            return
        if self._apply_recipe(candidate, self._source_rows):
            self.ruleset = candidate
            self._refresh_rules_view()
            self._refresh_table()

    def remove_rule(self, index: int) -> None:
        candidate = rules_helpers.RuleSet(
            [rule for current, rule in enumerate(self.ruleset) if current != index]
        )
        if len(candidate) == len(self.ruleset):
            return
        if self._apply_recipe(candidate, self._source_rows):
            self.ruleset = candidate
            self._refresh_rules_view()
            self._refresh_table()

    def move_rule(self, index: int, offset: int) -> None:
        destination = index + offset
        if not (0 <= index < len(self.ruleset) and 0 <= destination < len(self.ruleset)):
            return
        rules = list(self.ruleset)
        rules[index], rules[destination] = rules[destination], rules[index]
        candidate = rules_helpers.RuleSet(rules)
        if self._apply_recipe(candidate, self._source_rows):
            self.ruleset = candidate
            self._refresh_rules_view()
            self._refresh_table()

    def _show_demographics_context_menu(self, position: QPoint) -> None:
        index = self.table.indexAt(position)
        column_name = self._select_demographics_context_row(index)
        menu = self._demographics_context_menu(column_name)
        menu.exec(self.table.viewport().mapToGlobal(position))

    def _select_demographics_context_row(self, index) -> str | None:
        """Select the row under a context click, including the filename column."""
        if not index.isValid():
            return None
        if not self.table.selectionModel().isRowSelected(index.row(), self.table.rootIndex()):
            self.table.clearSelection()
            self.table.selectRow(index.row())
        if index.column() > 0:
            return self.table.horizontalHeaderItem(index.column()).text()
        return None

    def _show_demographics_header_context_menu(self, position) -> None:
        menu = self._demographics_context_menu()
        menu.exec(self.table.horizontalHeader().mapToGlobal(position))

    def _demographics_context_menu(self, column_name=None) -> QMenu:
        menu = QMenu(self)
        if column_name is not None:
            change_action = menu.addAction("Change value…")
            change_action.triggered.connect(
                lambda: self._prompt_change_demographic(column_name)
            )
            menu.addSeparator()
        menu.addAction(
            "Export template table to Excel",
            lambda checked=False: self.export_template_table_to_excel(),
        )
        menu.addAction(
            "Import table from Excel",
            lambda checked=False: self.import_table_from_excel(),
        )
        menu.addSeparator()
        menu.addAction(
            "Add Metadata Units and Descriptions",
            lambda checked=False: self.edit_units_and_descriptions(),
        )
        menu.addAction(
            "Add Additional BIDS Variables",
            lambda checked=False: self.add_bids_variables(),
        )
        menu.addSeparator()
        deletion_action = menu.addAction("Mark selected files for deletion from BIDS")
        deletion_action.setEnabled(bool(self._selected_bids_paths()))
        deletion_action.triggered.connect(lambda checked=False: self.mark_selected_for_deletion())
        restore_action = menu.addAction("Cancel deletion of selected files")
        restore_action.setEnabled(bool(self._selected_bids_paths() & self._pending_deletions))
        restore_action.triggered.connect(
            lambda checked=False: self.mark_selected_for_deletion(False)
        )
        menu.addSeparator()
        reason_action = menu.addAction("Edit exclusion reason…")
        selected_excluded = self._selected_excluded_recordings()
        reason_action.setEnabled(len(selected_excluded) == 1)
        reason_action.triggered.connect(
            lambda checked=False: self._edit_exclusion_reason()
        )
        return menu

    def _selected_bids_paths(self) -> set[Path]:
        existing = {path.resolve() for path in bids_metadata.bids_snirf_files(self.bids_folder)}
        selected = {
            Path(self.table.item(index.row(), 0).data(Qt.UserRole)).resolve()
            for index in self.table.selectionModel().selectedRows()
        }
        return selected & existing

    def _selected_excluded_recordings(self) -> list[dict[str, Any]]:
        paths = {
            str(Path(self.table.item(index.row(), 0).data(Qt.UserRole)).resolve())
            for index in self.table.selectionModel().selectedRows()
            if self.table.item(index.row(), 0) is not None
        }
        return [
            row for row, demographics in zip(self._source_rows, self.demographics)
            if str(Path(row[_PATH_KEY]).resolve()) in paths
            and bids_metadata.is_excluded(demographics.get("exclude"))
        ]

    def _edit_exclusion_reason(self) -> None:
        selected = self._selected_excluded_recordings()
        if len(selected) != 1:
            return
        row = selected[0]
        demographics = next(
            demo for source, demo in zip(self._source_rows, self.demographics)
            if source is row
        )
        try:
            exact = exclusions_io.exact_for(demographics, self.participant_exclusions)
            selector = exclusions_io.selector_for(demographics)
        except ValueError as exc:
            QMessageBox.warning(self, "Edit exclusion reason", str(exc))
            return
        matches = [
            item for item in self.participant_exclusions
            if exclusions_io.matches(item, demographics)
        ]
        initial = exact.get("reason", "") if exact else (
            matches[0].get("reason", "") if matches else ""
        )
        value, accepted = QInputDialog.getMultiLineText(
            self, "Edit exclusion reason",
            f"Reason for excluding {row.get('File', 'this recording')}:", initial,
        )
        if not accepted:
            return
        if exact is None:
            exact = {**selector, "reason": ""}
            self.participant_exclusions.append(exact)
        exact["reason"] = value
        self._refresh_table()

    def _apply_participant_exclusions(self) -> None:
        for demographics in self.demographics:
            if any(
                exclusions_io.matches(exclusion, demographics)
                for exclusion in self.participant_exclusions
            ):
                demographics["exclude"] = True

    def _load_participant_exclusions(self, rows: list[dict[str, Any]]) -> None:
        self.participant_exclusions = exclusions_io.load(
            self.bids_folder / exclusions_io.EXCLUSIONS_FILE
        )
        exclusions_io.apply_to_rows(
            rows, self.participant_exclusions, _DEMOGRAPHICS_KEY,
        )

    def mark_selected_for_deletion(self, delete: bool = True) -> None:
        """Queue deletion without changing any file until export is confirmed."""
        selected = self._selected_bids_paths()
        if delete:
            self._pending_deletions.update(selected)
        else:
            self._pending_deletions.difference_update(selected)
        self._refresh_table()

    def _demographic_fields(self) -> list[str]:
        return list(dict.fromkeys([
            *_REQUIRED_DEMOGRAPHICS,
            *(key for demo in self.demographics for key in demo),
        ]))

    def edit_units_and_descriptions(self) -> None:
        columns = [
            field for field in self._demographic_fields()
            if field not in bids_metadata.RECORDING_COLUMNS
        ]
        if not columns:
            QMessageBox.information(
                self, "Add Metadata Units and Descriptions",
                "Import data before adding units and descriptions.",
            )
            return
        dialog = UnitsDialog(
            columns, self.column_units, self.column_descriptions, self
        )
        if dialog.exec() != QDialog.Accepted:
            return
        units, descriptions = dialog.selected_units(), dialog.descriptions()
        for column in columns:
            if column in units:
                self.column_units[column] = units[column]
            else:
                self.column_units.pop(column, None)
            if descriptions.get(column):
                self.column_descriptions[column] = descriptions[column]
            else:
                self.column_descriptions.pop(column, None)
        self._refresh_table()

    def add_bids_variables(self) -> None:
        """Add the standard BIDS ``_nirs.json`` fields, computed from SNIRF headers."""
        if not self._source_rows:
            QMessageBox.information(
                self, "Add Additional BIDS Variables",
                "Import data before adding BIDS variables.",
            )
            return
        failures = []
        for row in self._source_rows:
            try:
                defaults = bids_metadata.snirf_bids_defaults(row[_PATH_KEY])
            except (OSError, KeyError, ValueError) as exc:
                failures.append(f"{row['File']}: {exc}")
                continue
            for key, value in defaults.items():
                row[_DEMOGRAPHICS_KEY].setdefault(key, value)
        for key, (description, unit) in bids.BIDS_NIRS_DEFAULT_FIELDS.items():
            self.column_descriptions.setdefault(key, description)
            if unit != "n/a":
                self.column_units.setdefault(key, unit)
        if self._apply_recipe(self.ruleset, self._source_rows):
            self._refresh_table()
        message = (
            "Missing BIDS fields were added to the demographics. Fields with the "
            "same value for every file are hidden unless 'Show all' is checked."
        )
        if failures:
            message += "\n\nCould not read:\n" + "\n".join(failures)
        QMessageBox.information(self, "Add Additional BIDS Variables", message)

    # -- BIDS folder ---------------------------------------------------------
    def _update_export_button(self) -> None:
        self.export_button.setText(
            "Update BIDS Data" if self._bids_has_data else "Export Data to BIDS"
        )
        message = self._export_problem()
        self.export_message.setText(message)
        self.export_button.setEnabled(not message)
        self.export_button.setToolTip(message)

    def _export_problem(self) -> str:
        if self._load_incomplete:
            return "Finish loading the BIDS folder before editing or saving."
        recordings = self._export_recordings()
        if not recordings:
            return "" if self._pending_deletions else "Import data to export to BIDS."
        missing, targets = [], {}
        for recording in recordings:
            try:
                target = bids_metadata.bids_target(self.bids_folder, recording.demographics)
            except ValueError:
                missing.append(Path(recording.source).name)
                continue
            if target in targets:
                return (
                    f"{targets[target]} and {Path(recording.source).name} have the "
                    "same subject, session, task and run."
                )
            targets[target] = Path(recording.source).name
        if missing:
            return (
                f"{len(missing)} file(s) need subject, session, task and run "
                f"before export (e.g. {missing[0]})."
            )
        return ""

    def _export_recordings(
        self, *, apply_stimulus: bool = False,
    ) -> list[bids_metadata.BidsExportRecording]:
        """Include all recordings; exclusion applies to analysis, not storage."""
        edited = {}
        if apply_stimulus:
            for task, page in self.stimulus_rules_panel.pages.items():
                if not page.groups.count():
                    continue
                recordings = self.task_recordings(task)
                results = self._evaluate_stimulus_groups(task, recordings)
                if results is not None:
                    for key, result in zip(self._task_recording_ids(task), results):
                        if result.events is not None:
                            edited[key] = result.events
        return [
            bids_metadata.BidsExportRecording(
                source=Path(row[_PATH_KEY]),
                demographics=demographics,
                events=edited.get(row[_PATH_KEY], row.get(_EVENTS_KEY)),
            )
            for row, demographics in zip(self._source_rows, self.demographics)
            if Path(row[_PATH_KEY]).resolve() not in self._pending_deletions
        ]

    def _stimulus_export_files(self, recordings: list[bids_metadata.BidsExportRecording]) -> dict[str, str]:
        groups = self.stimulus_rules_panel.saved_groups()
        group_tasks = {saved.task for saved in groups}
        marks: dict[str, dict] = {}
        sources = {}
        rows = {row[_PATH_KEY]: row for row in self._source_rows}
        for recording in recordings:
            source = str(recording.source)
            target = bids_metadata.bids_target(self.bids_folder, recording.demographics)
            relative = target.relative_to(self.bids_folder).as_posix()
            task = _text(recording.demographics.get("task", ""))
            page = self.stimulus_rules_panel.pages.get(task)
            if page is not None:
                for name, positions in page.alignment_marks.items():
                    if name not in stimulus_rules.SCAN_BOUNDARY_MARKS \
                            and name not in page.generated_mark_names and source in positions:
                        marks.setdefault(task, {}).setdefault(name, {})[relative] = positions[source]
            if task in group_tasks:
                events = rows[source].get(_EVENTS_KEY)
                if events is None:
                    events = self._stimulus_source_cache.get(source)
                if events is None:
                    events = bids_metadata.snirf_events(source)
                sources[relative] = events.to_dict(orient="records") if isinstance(events, pd.DataFrame) else events
        return stimulus_io.build_files(groups, alignment_marks=marks, source_events=sources)

    def _restore_stimulus_bundle(self, bundle: dict | None) -> None:
        if bundle is None:
            return
        groups = stimulus_io.decode_bundle(bundle)
        self.stimulus_rules_panel.restore_groups(groups)
        for task, marks in bundle.get("alignment_marks", {}).items():
            self.stimulus_rules_panel.set_task(task)
            page = self.stimulus_rules_panel.pages[task]
            page.alignment_marks.update({
                name: {str(self.bids_folder / path): time for path, time in positions.items()}
                for name, positions in marks.items()
            })
            page.refresh_marks()
        sources = {
            str(self.bids_folder / path): events for path, events in bundle.get("source_events", {}).items()
        }
        for row in self._source_rows:
            if row[_PATH_KEY] in sources:
                row[_EVENTS_KEY] = copy.deepcopy(sources[row[_PATH_KEY]])

    def _row_from_bids(self, snirf_file: Path) -> dict[str, Any]:
        return _bids_inventory_row(snirf_file, self.bids_folder)

    def _set_loading_controls(self, enabled: bool) -> None:
        self.file_menu.setEnabled(enabled)
        self.bids_menu.setEnabled(enabled)
        self.tabs.setEnabled(enabled)
        self.table.setEnabled(enabled)
        self.variables_table.setEnabled(enabled)
        self.show_all_checkbox.setEnabled(enabled)

    def start_background_load(self) -> None:
        """Load metadata in a separate process, including slow cloud-backed files."""
        if self._loading or self._closing:
            return
        self._loading = True
        self._load_incomplete = True
        self._loader_cancelled = False
        self._loader_output = b""
        self._loader_stderr = b""
        self._loader_result = None
        self._loader_error = ""
        self._set_loading_controls(False)
        self._update_export_button()
        self.load_panel.show()
        self.load_status.setText("Starting BIDS metadata loader...")
        self.load_status.setToolTip("")
        self.load_progress.setRange(0, 0)
        self.load_progress.show()
        self.load_control.setText("Cancel")
        self.load_control.setEnabled(True)
        process = QProcess(self)
        self._loader = process
        environment = QProcessEnvironment.systemEnvironment()
        paths = [os.path.abspath(path or os.curdir) for path in sys.path]
        existing = environment.value("PYTHONPATH")
        if existing:
            paths.extend(existing.split(os.pathsep))
        environment.insert("PYTHONPATH", os.pathsep.join(dict.fromkeys(paths)))
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(self._read_loader_output)
        process.readyReadStandardError.connect(self._read_loader_stderr)
        process.errorOccurred.connect(self._loader_process_error)
        process.finished.connect(self._loader_finished)
        process.finished.connect(process.deleteLater)
        process.start(
            sys.executable,
            ["-u", "-m", "pyBrainAnalyzIR.vis._bids_inventory_worker", str(self.bids_folder)],
        )

    def _control_background_load(self) -> None:
        if self._loading and self._loader is not None:
            self._loader_cancelled = True
            self.load_status.setText("Canceling metadata load...")
            self.load_control.setEnabled(False)
            self._loader.kill()
        else:
            self.start_background_load()

    def _read_loader_stderr(self) -> None:
        if self._loader is not None:
            self._loader_stderr = (
                self._loader_stderr + bytes(self._loader.readAllStandardError())
            )[-32768:]

    def _read_loader_output(self) -> None:
        if self._loader is None:
            return
        self._loader_output += bytes(self._loader.readAllStandardOutput())
        while b"\n" in self._loader_output:
            line, self._loader_output = self._loader_output.split(b"\n", 1)
            try:
                message = json.loads(line)
                kind = message["type"]
                if kind == "status":
                    self.load_status.setText(message["text"])
                elif kind == "progress":
                    done, total = message["done"], message["total"]
                    self.load_progress.setRange(0, max(total, 1))
                    self.load_progress.setValue(done if total else 1)
                    self.load_status.setText(f"Loading BIDS recordings: {done} / {total}")
                    self.load_status.setToolTip(message.get("file", ""))
                elif kind == "result":
                    if (
                        not isinstance(message.get("has_data"), bool)
                        or not isinstance(message.get("rows"), list)
                        or not isinstance(message.get("failures"), list)
                        or "info" not in message
                        or not isinstance(message.get("ruleset"), dict)
                    ):
                        raise ValueError("Incomplete metadata result.")
                    self._loader_result = message
                else:
                    raise ValueError(f"Unknown loader message: {kind}")
            except (ValueError, KeyError, TypeError) as exc:
                self._loader_error = f"Invalid metadata loader response: {exc}"
                self._loader.kill()
                return

    def _loader_process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.FailedToStart and self._loading and self._loader is not None:
            self._finish_load_error(f"Could not start metadata loader: {self._loader.errorString()}")
            self._loader.deleteLater()

    def _finish_load_error(self, message: str, *, canceled: bool = False) -> None:
        self._loading = False
        self._load_incomplete = True
        self.load_status.setText(
            "Loading canceled. Reload to edit or save."
            if canceled else "BIDS metadata could not be fully loaded. Reload to retry."
        )
        self.load_status.setToolTip(message)
        self.load_progress.hide()
        self.load_control.setText("Reload")
        self.load_control.setEnabled(True)
        self._update_export_button()
        if not canceled and not self._closing:
            QMessageBox.warning(self, "Load BIDS folder", message)

    def _loader_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        if not self._loading or self._loader is None:
            return
        self._read_loader_output()
        self._read_loader_stderr()
        if self._loader_cancelled:
            self._finish_load_error("Loading was canceled.", canceled=True)
            return
        if (
            exit_code != 0 or exit_status != QProcess.NormalExit
            or self._loader_error or self._loader_result is None or self._loader_output.strip()
        ):
            details = self._loader_error or self._loader_stderr.decode("utf-8", errors="replace")
            self._finish_load_error(details or "The metadata loader exited without a result.")
            return
        result = self._loader_result
        failures = result["failures"]
        if failures:
            self._finish_load_error(
                f"{len(failures)} recording(s) could not be read. "
                "See the loading status tooltip for details, then reload to retry."
            )
            self.load_status.setToolTip("\n".join(failures))
            return
        info = result["info"]
        try:
            ruleset = rules_helpers.RuleSet(
                result["ruleset"]["rules"],
                name=result["ruleset"].get("name", ""),
                description=result["ruleset"].get("description", ""),
            )
            errors = ruleset.validate()
            if errors:
                raise rules_helpers.RuleError(
                    "The saved demographics rules have problems:\n  " + "\n  ".join(errors)
                )
        except (KeyError, TypeError, ValueError) as exc:
            self._finish_load_error(f"Could not load demographics rules: {exc}")
            return
        if info is not None:
            self.readme_editor.set_template(info["readme"], info["readme_include"])
            self.description_editor.set_template(info["dataset_description"])
            self.column_units.update(info["units"])
            self.column_descriptions.update(info["descriptions"])
        rows = result["rows"]
        try:
            self._load_participant_exclusions(rows)
        except (OSError, ValueError, TypeError) as exc:
            self._finish_load_error(f"Could not load participant exclusions: {exc}")
            return
        if not self._apply_recipe(ruleset, rows):
            self._finish_load_error("Could not apply the demographics rules to the loaded data.")
            return
        self.ruleset = ruleset
        self._refresh_rules_view()
        self._source_rows = rows
        self._stimulus_source_cache.clear()
        try:
            self._restore_stimulus_bundle(result.get("stimulus_rules"))
        except (ValueError, KeyError, TypeError) as exc:
            self._finish_load_error(f"Could not load stimulus rules: {exc}")
            return
        self._bids_has_data = result["has_data"]
        self._loading = False
        self._load_incomplete = False
        self._set_loading_controls(True)
        self.load_panel.hide()
        self._refresh_table()

    def closeEvent(self, event) -> None:
        self._closing = True
        if self._loading and self._loader is not None:
            self._loader_cancelled = True
            self._loader.kill()
            self._loader.waitForFinished(1000)
        super().closeEvent(event)

    def load_bids_folder(self) -> None:
        """Read metadata (not signals) from the BIDS folder into the manager."""
        info = bids_metadata.read_bids_folder_info(self.bids_folder)
        rules_path = self.bids_folder / _DEMOGRAPHICS_RULES_RELATIVE_PATH
        if rules_path.exists():
            try:
                candidate = rules_helpers.load_ruleset(rules_path)
                errors = candidate.validate()
                if errors:
                    raise rules_helpers.RuleError(
                        "The ruleset has problems:\n  " + "\n  ".join(errors)
                    )
                self.ruleset = candidate
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(
                    self, "Load demographics rules",
                    f"Could not load {rules_path.relative_to(self.bids_folder)}:\n{exc}",
                )
        self.readme_editor.set_template(info["readme"], info["readme_include"])
        self.description_editor.set_template(info["dataset_description"])
        self.column_units.update(info["units"])
        self.column_descriptions.update(info["descriptions"])
        rows, failures = [], []
        for snirf_file in bids_metadata.bids_snirf_files(self.bids_folder):
            try:
                rows.append(self._row_from_bids(snirf_file))
            except Exception as exc:  # noqa: BLE001 - report unreadable files
                failures.append(f"{snirf_file.name}: {exc}")
        try:
            self._load_participant_exclusions(rows)
        except (OSError, ValueError, TypeError) as exc:
            self._load_incomplete = True
            QMessageBox.warning(self, "Load participant exclusions", str(exc))
            return
        if self._apply_recipe(self.ruleset, rows):
            self._source_rows = rows
            self._stimulus_source_cache.clear()
            self._refresh_rules_view()
            try:
                self._restore_stimulus_bundle(stimulus_io.read_bundle(self.bids_folder))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._load_incomplete = True
                QMessageBox.warning(self, "Load stimulus rules", str(exc))
        if failures:
            QMessageBox.warning(
                self, "Load BIDS folder",
                "Some recordings could not be read:\n" + "\n".join(failures),
            )

    def _resolve_snirf_conflict(self, conflict: bids_metadata.SnirfConflict) -> str:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Existing BIDS file differs")
        box.setText(
            f"{conflict.target.relative_to(self.bids_folder)} already exists "
            f"({conflict.target_size:,} bytes) but {conflict.source.name} is "
            f"{conflict.source_size:,} bytes."
        )
        box.setInformativeText(
            "Cancel to edit the subject/session/task/run, rename the existing "
            "file, or overwrite it."
        )
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        rename = box.addButton("Rename existing…", QMessageBox.ActionRole)
        overwrite = box.addButton("Overwrite", QMessageBox.DestructiveRole)
        box.setDefaultButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        return "rename" if clicked is rename else "overwrite" if clicked is overwrite \
            else "cancel"

    def _prompt_bids_entities(self, conflict: bids_metadata.SnirfConflict) -> dict | None:
        entities = bids._bids_entities_from_path(conflict.target, self.bids_folder)
        dialog = QDialog(self)
        dialog.setWindowTitle("Rename existing BIDS file")
        form = QFormLayout(dialog)
        form.addRow(QLabel(f"New name for {conflict.target.name}:", dialog))
        edits = {}
        for field, key in (("subject", "sub"), ("session", "ses"),
                           ("task", "task"), ("run", "run")):
            edits[field] = QLineEdit(entities.get(key, ""), dialog)
            form.addRow(field, edits[field])
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.Accepted:
            return None
        return {field: edit.text().strip() for field, edit in edits.items()}

    def _confirm_bids_changes(self, title: str, message: str) -> bool:
        """Show a scrollable change list with buttons fixed on screen."""
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.WindowModal)
        layout = QVBoxLayout(dialog)
        scroll = QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        label = QLabel(message, content)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        content_layout.addWidget(label)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Cancel | QDialogButtonBox.Yes, dialog
        )
        buttons.button(QDialogButtonBox.Yes).setText("Continue")
        buttons.button(QDialogButtonBox.Yes).setDefault(True)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        screen = dialog.screen() or QApplication.primaryScreen()
        if screen is not None:
            maximum_height = max(240, screen.availableGeometry().height() // 2)
            dialog.setMaximumHeight(maximum_height)
            dialog.resize(
                min(720, max(420, screen.availableGeometry().width() // 2)),
                maximum_height,
            )
        return dialog.exec() == QDialog.Accepted

    def rename_existing_bids_file(self, target: Path, entities: dict) -> Path:
        """Queue a conflicting recording's new entities without touching files."""
        new_target = bids_metadata.bids_target(self.bids_folder, entities)
        if new_target.exists():
            raise ValueError(f"{new_target.relative_to(self.bids_folder)} already exists")
        rows = [row for row in self._source_rows if Path(row[_PATH_KEY]) != target]
        row = self._row_from_bids(target)
        row[_DEMOGRAPHICS_KEY].update(entities)
        rows.append(row)
        if self._apply_recipe(self.ruleset, rows):
            self._source_rows = rows
        return new_target

    def export_to_bids(self) -> bool:
        """Copy new SNIRF files and write sidecars; return ``True`` when written."""
        title = self.export_button.text()
        problem = self._export_problem()
        if problem:
            QMessageBox.warning(self, title, problem)
            return False
        try:
            readme = self.readme_editor.values()
            description = self.description_editor.values()
        except ValueError as exc:
            QMessageBox.warning(self, title, str(exc))
            return False
        overwrite: set[Path] = set()
        while True:
            try:
                recordings = self._export_recordings(apply_stimulus=True)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                QMessageBox.warning(self, title, f"Could not apply stimulus rules:\n{exc}")
                return False
            conflicts = [
                conflict for conflict in bids_metadata.find_snirf_conflicts(
                    self.bids_folder, recordings
                ) if conflict.target not in overwrite
                and conflict.target.resolve() not in self._pending_deletions
            ]
            if not conflicts:
                break
            choice = self._resolve_snirf_conflict(conflicts[0])
            if choice == "overwrite":
                overwrite.add(conflicts[0].target)
                continue
            if choice != "rename":
                return False
            entities = self._prompt_bids_entities(conflicts[0])
            if entities is None:
                return False
            try:
                self.rename_existing_bids_file(conflicts[0].target, entities)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, title, str(exc))
                return False
            self._refresh_table()
        with tempfile.TemporaryDirectory(prefix="bids_export_") as staging:
            try:
                stimulus_files = self._stimulus_export_files(recordings)
                previous = stimulus_io.read_bundle(self.bids_folder)
                obsolete = {
                    (stimulus_io.MANIFEST.parent / group["rules_file"]).as_posix()
                    for group in previous["groups"]
                } - set(stimulus_files) if previous is not None else set()
                plan = bids_metadata.stage_bids_export(
                    self.bids_folder, recordings, staging,
                    readme=readme,
                    readme_include=self.readme_editor.include_values(),
                    dataset_description=description,
                    units=self.column_units,
                    descriptions=self.column_descriptions,
                    extra_files={
                        str(_DEMOGRAPHICS_RULES_RELATIVE_PATH):
                            self.ruleset.to_json(indent=2) + "\n",
                        **stimulus_files,
                        exclusions_io.EXCLUSIONS_FILE: exclusions_io.dumps(
                            exclusions_io.include_flagged_recordings(
                                recordings, self.participant_exclusions,
                            )
                        ),
                    },
                    obsolete_extra_files=obsolete,
                    overwrite=overwrite,
                    delete=self._pending_deletions,
                )
            except (OSError, ValueError, KeyError) as exc:
                QMessageBox.warning(self, title, f"Could not prepare the BIDS files:\n{exc}")
                return False
            if not plan.has_work:
                QMessageBox.information(self, title, "The BIDS folder is already up to date.")
                return False
            changed = plan.changed_existing
            if self._bids_has_data and changed:
                listing = "\n".join(
                    str(path if not path.is_absolute()
                        else path.relative_to(self.bids_folder))
                    for path in changed[:25]
                )
                if len(changed) > 25:
                    listing += f"\n… and {len(changed) - 25} more"
                message = (
                    f"{len(changed)} existing file(s) in the BIDS folder will be "
                    f"changed:\n\n{listing}\n\n"
                    + "".join(
                        f"Rename: {source.relative_to(self.bids_folder)} -> "
                        f"{target.relative_to(self.bids_folder)}\n"
                        for source, target in plan.moves
                    )
                    + "".join(
                        f"DELETE recording: {path.relative_to(self.bids_folder.resolve())}\n"
                        for path in sorted(self._pending_deletions)
                    )
                    + "\nContinue?"
                )
                if not self._confirm_bids_changes(title, message):
                    return False
            try:
                bids_metadata.apply_bids_export(plan)
            except OSError as exc:
                QMessageBox.critical(self, title, f"Could not write the BIDS folder:\n{exc}")
                return False
        moved = {source: target for source, target in plan.moves}
        kept_rows = []
        for row, demographics in zip(self._source_rows, self.demographics):
            if Path(row[_PATH_KEY]).resolve() in self._pending_deletions:
                continue
            target = moved.get(Path(row[_PATH_KEY]))
            if target is not None:
                for page in self.stimulus_rules_panel.pages.values():
                    for positions in page.alignment_marks.values():
                        if row[_PATH_KEY] in positions:
                            positions[str(target)] = positions.pop(row[_PATH_KEY])
                row[_PATH_KEY], row["File"] = str(target), target.name
                row[_DEMOGRAPHICS_KEY] = copy.deepcopy(demographics)
            kept_rows.append(row)
        self._source_rows = kept_rows
        self.participant_exclusions = exclusions_io.include_flagged_recordings(
            recordings, self.participant_exclusions,
        )
        self._pending_deletions.clear()
        self._bids_has_data = True
        self._apply_recipe(self.ruleset, self._source_rows)
        self._refresh_table()
        QMessageBox.information(
            self, title,
            f"Wrote {len(plan.copies) + len(plan.moves)} SNIRF file(s) and "
            f"{len(plan.created) + len(plan.changed)} sidecar file(s) to "
            f"{self.bids_folder}.",
        )
        return True

    def _selected_filenames(self) -> list[str]:
        filenames = []
        for index in sorted(self.table.selectionModel().selectedRows(), key=lambda i: i.row()):
            file_item = self.table.item(index.row(), 0)
            path = file_item.data(Qt.UserRole) if file_item is not None else None
            source = next(
                (row for row in self._source_rows if row.get(_PATH_KEY) == path),
                None,
            )
            if source is not None and source.get("File"):
                filenames.append(source["File"])
        return list(dict.fromkeys(filenames))

    def export_template_table_to_excel(self, path: str | Path | None = None):
        if path is None:
            dialog = QFileDialog(self, "Export template table to Excel")
            dialog.setOptions(QFileDialog.DontUseNativeDialog)
            dialog.setAcceptMode(QFileDialog.AcceptSave)
            dialog.setFileMode(QFileDialog.AnyFile)
            dialog.setNameFilter("Excel workbook (*.xlsx)")
            dialog.setDefaultSuffix("xlsx")
            dialog.selectFile("demographics.xlsx")
            dialog.setModal(True)
            if dialog.exec() != QFileDialog.Accepted:
                return None
            path = dialog.selectedFiles()[0]
        if not path:
            return None
        fields = list(dict.fromkeys([
            *_REQUIRED_DEMOGRAPHICS,
            *(key for demo in self.demographics for key in demo),
        ]))
        frame = pd.DataFrame([
            {"filename": row.get("File", ""), **demographics}
            for row, demographics in zip(self._source_rows, self.demographics)
        ], columns=["filename", *fields])
        try:
            frame.to_excel(path, index=False, engine="openpyxl")
        except (OSError, ValueError, ImportError) as exc:
            QMessageBox.warning(self, "Export template table", str(exc))
            return None
        return Path(path)

    def import_table_from_excel(
        self, path: str | Path | None = None, match_columns: list[str] | None = None
    ) -> bool:
        if path is None:
            dialog = QFileDialog(self, "Import demographics from Excel")
            dialog.setOptions(QFileDialog.DontUseNativeDialog)
            dialog.setAcceptMode(QFileDialog.AcceptOpen)
            dialog.setFileMode(QFileDialog.ExistingFile)
            dialog.setNameFilter("Excel workbook (*.xlsx *.xls)")
            dialog.setModal(True)
            if dialog.exec() != QFileDialog.Accepted:
                return False
            path = dialog.selectedFiles()[0]
        if not path:
            return False
        try:
            excel_columns = [str(column).strip() for column in pd.read_excel(path, nrows=0).columns]
        except (OSError, ValueError, ImportError) as exc:
            QMessageBox.warning(self, "Import table from Excel", str(exc))
            return False
        demographic_fields = list(dict.fromkeys([
            *_REQUIRED_DEMOGRAPHICS,
            *(key for demo in self.demographics for key in demo),
        ]))
        fields_by_casefold = {field.casefold(): field for field in demographic_fields}
        fields_by_casefold["filename"] = "filename"
        matching = {
            excel: fields_by_casefold[excel.casefold()]
            for excel in excel_columns
            if excel.casefold() in fields_by_casefold
        }
        if match_columns is None:
            match_columns = self._choose_excel_match_columns(matching)
            if match_columns is None:
                return False
        return self.add_excel_import_rule(path, match_columns)

    def _choose_excel_match_columns(
        self, matching_columns: dict[str, str]
    ) -> list[str] | None:
        if not matching_columns:
            QMessageBox.warning(
                self, "Import table from Excel",
                "The workbook has no columns matching the current demographics.",
            )
            return None
        dialog = QDialog(self)
        dialog.setWindowTitle("Select matching columns")
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.addWidget(QLabel(
            "Select one or more columns used to match each Excel row to a recording:"
        ))
        choices = QListWidget(dialog)
        choices.setSelectionMode(QListWidget.MultiSelection)
        for excel_column, demographic in matching_columns.items():
            item = QListWidgetItem(
                "filename (recording filename)" if demographic == "filename"
                else excel_column if excel_column == demographic
                else f"{excel_column} (matches {demographic})"
            )
            item.setData(Qt.UserRole, demographic)
            choices.addItem(item)
        dialog_layout.addWidget(choices)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        dialog_layout.addWidget(buttons)
        if dialog.exec() != QDialog.Accepted:
            return None
        selected = [item.data(Qt.UserRole) for item in choices.selectedItems()]
        if not selected:
            QMessageBox.warning(
                self, "Import table from Excel", "Select at least one match column."
            )
            return None
        return selected

    def add_excel_import_rule(
        self, path: str | Path, match_columns: list[str]
    ) -> bool:
        rule = {
            "name": f"Import demographics from {Path(path).name}",
            "import": {"file": str(Path(path).expanduser().resolve()),
                       "match": list(match_columns)},
        }
        candidate = rules_helpers.RuleSet([*self.ruleset, rule])
        if self._apply_recipe(candidate, self._source_rows):
            self.ruleset = candidate
            self._refresh_rules_view()
            self._refresh_table()
            return True
        return False

    def _prompt_change_demographic(self, field: str) -> None:
        selected_rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()})
        filenames = []
        for table_row in selected_rows:
            file_item = self.table.item(table_row, 0)
            path = file_item.data(Qt.UserRole) if file_item is not None else None
            source = next(
                (row for row in self._source_rows if row.get(_PATH_KEY) == path),
                None,
            )
            if source is not None:
                filenames.append(source.get("File", ""))
        filenames = list(dict.fromkeys(name for name in filenames if name))
        if not filenames:
            return
        values = {
            self.table.item(row, self._column_index(field)).text()
            for row in selected_rows
            if self.table.item(row, self._column_index(field)) is not None
        }
        initial = next(iter(values)) if len(values) == 1 else ""
        value, accepted = QInputDialog.getText(
            self, "Change demographic value",
            f"Set {field} for {len(filenames)} selected file(s) to:",
            text=initial,
        )
        if accepted:
            self.change_demographic_value(field, filenames, value)

    def _column_index(self, name: str) -> int:
        for column in range(self.table.columnCount()):
            header = self.table.horizontalHeaderItem(column)
            if header is not None and header.text() == name:
                return column
        return -1

    def change_demographic_value(
        self, field: str, filenames: list[str], value: str
    ) -> None:
        """Append a filename-membership rule for selected table entries."""
        if not filenames or field == "filename" or self._column_index(field) < 1:
            return
        rule = {
            "name": f"Set {field} for selected files",
            "if": {"check": "FILENAME", "is member of": list(dict.fromkeys(filenames))},
            "then": {"set": f"DEMOGRAPHICS[{field!r}]", "to": value},
        }
        candidate = rules_helpers.RuleSet([*self.ruleset, rule])
        if self._apply_recipe(candidate, self._source_rows):
            self.ruleset = candidate
            self._refresh_rules_view()
            self._refresh_table()

    def _apply_recipe(
        self, recipe: rules_helpers.RuleSet, rows: list[dict[str, Any]]
    ) -> bool:
        result = []
        messages = []
        try:
            for row in rows:
                rec = SimpleNamespace(meta_data=copy.deepcopy(row[_DEMOGRAPHICS_KEY]))
                warnings = rules_helpers.apply_rules(
                    rec, recipe, path=row[_PATH_KEY],
                    variables=row.get(_VARIABLES_KEY, {}),
                )
                result.append(rec.meta_data)
                messages.extend(f"{row['File']}: {message}" for message in warnings)
        except (ValueError, TypeError, KeyError, OSError, ImportError, re.error) as exc:
            QMessageBox.warning(self, "Could not apply rules", str(exc))
            return False
        self.demographics = result
        self._apply_participant_exclusions()
        self.rule_messages.setPlainText("\n".join(messages))
        return True

    def _refresh_task_choices(self) -> None:
        current = self.stimulus_task_combo.currentText()
        tasks = sorted({_text(demo.get("task", "")) for demo in self.demographics} - {""})
        self.stimulus_task_combo.blockSignals(True)
        self.stimulus_task_combo.clear()
        self.stimulus_task_combo.addItems([*tasks, _ALL_TASKS] if self.demographics else [])
        if current and self.stimulus_task_combo.findText(current) >= 0:
            self.stimulus_task_combo.setCurrentText(current)
        self.stimulus_task_combo.blockSignals(False)
        self.view_marks_button.setEnabled(bool(self.demographics))
        self._stimulus_task_changed(self.stimulus_task_combo.currentText())

    def _stimulus_task_changed(self, task: str) -> None:
        selected = task if task != _ALL_TASKS else None
        self.stimulus_rules_panel.set_task(selected)
        self._alignment_marks_for_task(task)
        self.add_stimulus_group_button.setEnabled(selected is not None)
        if selected:
            self._schedule_stimulus_update(selected)
        self._refresh_event_matrix()

    def _alignment_marks_for_task(self, task: str) -> dict[str, dict[str, float]]:
        """Refresh immutable scan boundaries without reading signals or event arrays."""
        starts, ends, unavailable = {}, {}, []
        for row, demo in zip(self._source_rows, self.demographics):
            if task != _ALL_TASKS and _text(demo.get("task", "")) != task:
                continue
            key = row[_PATH_KEY]
            bounds = row.get("_scan_bounds")
            if bounds is not None:
                starts[key], ends[key] = bounds
                continue
            starts[key] = 0.0
            duration = row.get("Duration (s)")
            if duration in (None, ""):
                duration = row.get(_VARIABLES_KEY, {}).get("Scan duration (s)")
            if duration not in (None, ""):
                value = float(duration)
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"{row['File']}: invalid scan duration.")
                ends[key] = value
            else:
                unavailable.append(row["File"])
        automatic = dict(zip(stimulus_rules.SCAN_BOUNDARY_MARKS, (starts, ends)))
        page = self.stimulus_rules_panel.pages.get(task)
        if page is not None:
            page.alignment_marks.update(automatic)
            page.refresh_marks()
            if unavailable:
                page.messages.setText(
                    f"End of Scan unavailable for {len(unavailable)} file(s) without scan timing metadata."
                )
                page.messages.setToolTip("\n".join(unavailable))
            return page.alignment_marks
        return automatic

    def _update_upper_view(self) -> None:
        tab = self.tabs.currentWidget()
        self.upper_views.setVisible(tab in (self.demographics_tab, self.stimulus_tab))
        self.upper_views.setCurrentIndex(1 if tab is self.stimulus_tab else 0)
        self._refresh_event_matrix()

    def _refresh_event_matrix(self) -> None:
        if self.tabs.currentWidget() is not self.stimulus_tab:
            return
        if self.stimulus_matrix is None:
            self.stimulus_matrix = StimulusEventMatrix(self.stimulus_matrix_panel)
            self.stimulus_matrix_panel.layout().addWidget(self.stimulus_matrix)
        task = self.stimulus_task_combo.currentText()
        try:
            recordings = self.task_recordings(task)
            results = self._evaluate_stimulus_groups(task, recordings)
            if results is not None:
                recordings = [
                    (label, result.events if result.events is not None else events)
                    for (label, events), result in zip(recordings, results)
                ]
            durations = [
                float(row.get("Duration (s)") or 0)
                for row, demo in zip(self._source_rows, self.demographics)
                if task == _ALL_TASKS or _text(demo.get("task", "")) == task
            ]
            self.stimulus_matrix.set_recordings(
                recordings, durations,
                statuses=[
                    "validated" if result.validated else "unvalidated"
                    for result in results
                ] if results is not None else None,
            )
            page = self.stimulus_rules_panel.pages.get(task)
            if page is not None:
                names = set()
                for _, events in recordings:
                    rows = events.to_dict(orient="records") if isinstance(events, pd.DataFrame) else events
                    names.update(str(event.get("trial_type", "event")) for event in rows)
                page.set_event_types(sorted(names))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.stimulus_matrix.show_error(str(exc))

    def task_recordings(self, task: str) -> list[tuple[str, Any]]:
        """Return ``(file name, events)`` for recordings of ``task`` (stimulus groups only)."""
        recordings = []
        for row, demographics in zip(self._source_rows, self.demographics):
            if task != _ALL_TASKS and _text(demographics.get("task", "")) != task:
                continue
            events = row.get(_EVENTS_KEY)
            if events is None:
                key = row[_PATH_KEY]
                if key not in self._stimulus_source_cache:
                    self._stimulus_source_cache[key] = bids_metadata.snirf_events(key)
                events = self._stimulus_source_cache[key]
            recordings.append((row.get("File") or Path(row[_PATH_KEY]).name, events))
        return recordings

    def _task_recording_ids(self, task: str) -> list[str]:
        return [
            row[_PATH_KEY] for row, demo in zip(self._source_rows, self.demographics)
            if task == _ALL_TASKS or _text(demo.get("task", "")) == task
        ]

    def _connect_alignment_marks(self, viewer: StimulusAlignmentWindow, task: str) -> None:
        page = self.stimulus_rules_panel.pages.get(task)
        if page is not None:
            viewer.alignment_marks_changed.connect(page.refresh_marks)
            viewer.alignment_mark_renamed.connect(page.rename_mark)
            viewer.alignment_marks_changed.connect(lambda: self._schedule_stimulus_update(task))

    def _schedule_stimulus_update(self, task: str) -> None:
        self._pending_stimulus_updates.add(task)
        self._stimulus_update_timer.start()

    def _auto_update_stimulus(self) -> None:
        if self._loading or self._load_incomplete or self._closing:
            return
        pending = set(self._pending_stimulus_updates)
        self._pending_stimulus_updates.clear()
        for task in pending:
            page = self.stimulus_rules_panel.pages.get(task)
            if page is None:
                continue
            if not page.groups.count():
                page.messages.setText("Add a rule group to begin.")
                continue
            try:
                self._evaluate_stimulus_groups(task, self.task_recordings(task))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                page.messages.setText(f"Could not update stimulus rules: {exc}")
                page.messages.setToolTip(str(exc))
        self._refresh_event_matrix()

    def open_stimulus_alignment(self, task: str | None = None) -> StimulusAlignmentWindow | None:
        task = task or self.stimulus_task_combo.currentText()
        if not task:
            return None
        try:
            recordings = self.task_recordings(task)
            results = self._evaluate_stimulus_groups(task, recordings)
        except Exception as exc:  # noqa: BLE001 - show unreadable stimulus data
            QMessageBox.warning(self, "Event mark alignment", f"Could not prepare alignment:\n{exc}")
            return None
        if not recordings:
            QMessageBox.information(
                self, "Event mark alignment", f"No recordings have task '{task}'."
            )
            return None
        if task != _ALL_TASKS and task not in self.stimulus_rules_panel.pages:
            self.stimulus_rules_panel.set_task(task)
        page = self.stimulus_rules_panel.pages.get(task)
        group = page.add_group(kind="alignment") if page is not None else None
        viewer = StimulusAlignmentWindow(
            [
                (label, result.events if result.events is not None else events)
                for (label, events), result in zip(recordings, results)
            ] if results is not None else recordings,
            "" if task == _ALL_TASKS else task, self,
            pipeline_results=results,
            alignment_marks=copy.deepcopy(self._alignment_marks_for_task(task)),
            recording_ids=self._task_recording_ids(task),
            allow_alignment_marks=task != _ALL_TASKS,
            rule_mode=group is not None, group_mode=group is not None,
        )
        if group is not None:
            def save_group() -> None:
                if page.groups.indexOf(group) < 0:
                    QMessageBox.warning(self, "Alignment group", "The alignment group was removed.")
                    return
                group.rules = viewer.alignment_group_rules()
                group._refresh_rules()

            def discard_group() -> None:
                index = page.groups.indexOf(group)
                if index >= 0 and not group.rules:
                    page.remove_group(index)

            viewer.accepted.connect(save_group)
            viewer.rejected.connect(discard_group)
        self.stimulus_alignment_window = viewer
        viewer.show()
        return viewer

    def open_rule_alignment(
        self, task: str, add_rule: Callable[[stimulus_rules.AlignmentRule], None],
    ) -> StimulusAlignmentWindow | None:
        page = self.stimulus_rules_panel.pages[task]
        try:
            recordings = self.task_recordings(task)
            identifiers = self._task_recording_ids(task)
            groups = page.values()[:page.groups.currentIndex()]
            events = [
                (key, frame.to_dict(orient="records") if isinstance(frame, pd.DataFrame) else frame)
                for key, (_, frame) in zip(identifiers, recordings)
            ]
            self._alignment_marks_for_task(task)
            results = stimulus_rules.apply_groups(events, groups, alignment_marks={
                name: positions for name, positions in page.alignment_marks.items()
                if name not in page.generated_mark_names
            })
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "Event mark alignment", f"Could not prepare alignment:\n{exc}")
            return None
        if not recordings:
            QMessageBox.information(self, "Event mark alignment", f"No recordings have task '{task}'.")
            return None
        viewer = StimulusAlignmentWindow(
            [(label, result.events) for (label, _), result in zip(recordings, results)],
            task, self, rule_mode=True, allow_alignment_marks=False,
            alignment_marks=copy.deepcopy(page.alignment_marks), recording_ids=identifiers,
        )
        viewer.setWindowModality(Qt.WindowModal)
        viewer.accepted.connect(lambda: add_rule(viewer.alignment_rule()))
        self.stimulus_alignment_window = viewer
        viewer.show()
        return viewer

    def _evaluate_stimulus_groups(
        self, task: str, recordings: list[tuple[str, Any]],
    ) -> list[stimulus_rules.Result] | None:
        page = self.stimulus_rules_panel.pages.get(task)
        if task == _ALL_TASKS:
            combined = [stimulus_rules.Result("unmatched") for _ in recordings]
            tasks = [
                _text(demo.get("task", "")) for demo in self.demographics
            ]
            for name in dict.fromkeys(tasks):
                indices = [index for index, value in enumerate(tasks) if value == name]
                selected = [recordings[index] for index in indices]
                results = self._evaluate_stimulus_groups(name, selected)
                if results is not None:
                    for index, result in zip(indices, results):
                        combined[index] = result
            return combined
        if page is None or not page.groups.count():
            return None
        self._alignment_marks_for_task(task)
        groups = page.values()
        events = [
            (key, frame.to_dict(orient="records") if isinstance(frame, pd.DataFrame) else frame)
            for key, (_, frame) in zip(self._task_recording_ids(task), recordings)
        ]
        results = stimulus_rules.apply_groups(events, groups, alignment_marks={
            name: positions for name, positions in page.alignment_marks.items()
            if name not in page.generated_mark_names
        })
        for name in page.generated_mark_names:
            page.alignment_marks[name] = {
                key: result.alignment_marks[name]
                for (key, _), result in zip(events, results) if name in result.alignment_marks
            }
        page.refresh_marks()
        validated = sum(result.validated for result in results)
        failed = sum("failed" in result.group_statuses.values() for result in results)
        unvalidated = len(results) - validated
        passed = sum(
            "passed" in result.group_statuses.values() for result in results
        )
        page.messages.setText(
            f"{passed} passed, {validated} validated, {unvalidated} unvalidated "
            f"({failed} failed); hover for details."
        )
        page.messages.setToolTip("\n".join(
            f"{label}: "
            + ("validated" if result.validated else
               "passed (not validated)" if result.status == "verified" else result.status)
            + (f" (last executed group {result.group + 1})" if result.group is not None else "")
            + (f": {result.message}" if result.message else "")
            + "".join(
                f"\n  {page.groups.tabText(index)}: {result.group_statuses.get(group.identifier, 'skipped')}"
                + (f" - {result.group_messages[group.identifier]}"
                   if group.identifier in result.group_messages else "")
                for index, group in enumerate(groups)
            )
            for (label, _), result in zip(recordings, results)
        ))
        return results

    def run_stimulus_groups(self, task: str) -> None:
        try:
            self._evaluate_stimulus_groups(task, self.task_recordings(task))
            self._refresh_event_matrix()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            page = self.stimulus_rules_panel.pages.get(task)
            if page is not None:
                page.messages.setText("Could not apply rule groups.")
                page.messages.setToolTip(str(exc))
            QMessageBox.warning(self, "Stimulus rule groups", str(exc))

    def _refresh_table(self) -> None:
        self._refresh_task_choices()
        all_fields = list(dict.fromkeys([
            *_REQUIRED_DEMOGRAPHICS,
            *(key for demo in self.demographics for key in demo),
        ]))
        fields = all_fields
        if not self.show_all_checkbox.isChecked() and len(self.demographics) > 1:
            always_show = {"session", "task", "run", "exclude"}
            fields = [
                field for field in all_fields
                if field in always_show
                or len({_text(demo.get(field, "")) for demo in self.demographics}) > 1
            ]
        self.table.setSortingEnabled(False)
        self.table.setColumnCount(len(fields) + 1)
        self.table.setHorizontalHeaderLabels(["filename", *fields])
        for column, field in enumerate(fields, 1):
            tip = [
                f"Units: {self.column_units[field]}" if field in self.column_units else "",
                self.column_descriptions.get(field, ""),
            ]
            self.table.horizontalHeaderItem(column).setToolTip(
                "\n".join(text for text in tip if text)
            )
        self.table.setRowCount(len(self._source_rows))
        for index, (row, demographics) in enumerate(zip(self._source_rows, self.demographics)):
            file_item = _SortableItem(row["File"])
            file_item.setData(Qt.UserRole, row[_PATH_KEY])
            file_item.setToolTip(row[_PATH_KEY])
            if Path(row[_PATH_KEY]).resolve() in self._pending_deletions:
                file_item.setText(f"[DELETE] {row['File']}")
                file_item.setBackground(QColor("#ffd6d6"))
                file_item.setToolTip(
                    f"{row[_PATH_KEY]}\nPending deletion; applied only after save confirmation."
                )
            self.table.setItem(index, 0, file_item)
            for column, field in enumerate(fields, 1):
                value = demographics.get(field, "")
                item = _SortableItem(
                    _text(value), value if isinstance(value, (int, float)) else None
                )
                if field == "exclude" and bids_metadata.is_excluded(value):
                    matching = [
                        exclusion for exclusion in self.participant_exclusions
                        if exclusions_io.matches(exclusion, demographics)
                    ]
                    reason = next(
                        (exclusion["reason"] for exclusion in matching
                         if exclusion.get("reason")), "",
                    )
                    if reason:
                        item.setToolTip(f"Exclusion reason: {reason}")
                self.table.setItem(index, column, item)
        self.table.resizeColumnsToContents()
        self._refresh_variables_table()
        variables: list[str] = list(dict.fromkeys([
            key for row in self._source_rows
            for key in row.get(_VARIABLES_KEY, {})
        ]))
        self._recipe_fields(self.ruleset.rules, all_fields, variables)
        self.rule_builder.set_fields(
            list(dict.fromkeys(all_fields)), list(dict.fromkeys(variables))
        )
        self._update_export_button()

    def _refresh_variables_table(self) -> None:
        fields = list(dict.fromkeys([
            key for row in self._source_rows
            for key in row.get(_VARIABLES_KEY, {})
        ]))
        self.variables_panel.setVisible(bool(fields))
        self.variables_table.setUpdatesEnabled(False)
        self.variables_table.setColumnCount(len(fields))
        self.variables_table.setHorizontalHeaderLabels(fields)
        self.variables_table.setRowCount(len(self._source_rows))
        for index, row in enumerate(self._source_rows):
            values = row.get(_VARIABLES_KEY, {})
            for column, field in enumerate(fields):
                value = values.get(field, "")
                numeric = None
                try:
                    numeric = float(value) if value != "" else None
                except (TypeError, ValueError):
                    pass
                self.variables_table.setItem(
                    index, column, _SortableItem(_text(value), numeric)
                )
        self.variables_table.resizeColumnsToContents()
        self.variables_table.setUpdatesEnabled(True)

    def _sync_table_selection(self, source, target, selected) -> None:
        if self._syncing_selection:
            return
        self._syncing_selection = True
        try:
            target.clearSelection()
            for index in selected.indexes():
                target.selectRow(index.row())
        finally:
            self._syncing_selection = False

    def _sort_dataset_table(self, table, column: int) -> None:
        header = table.horizontalHeaderItem(column)
        if header is None:
            return
        if table is self.table:
            field = header.text()
            key = ("demographics", field)
        else:
            field = header.text()
            key = ("variables", field)
        if self._sort_field == key:
            self._sort_ascending = not self._sort_ascending
        else:
            self._sort_field = key
            self._sort_ascending = True
        demographics_by_path = {
            row[_PATH_KEY]: demographics
            for row, demographics in zip(self._source_rows, self.demographics)
        }

        def sort_value(row):
            if key[0] == "demographics":
                value = demographics_by_path.get(row[_PATH_KEY], {}).get(field, "")
            else:
                value = row.get(_VARIABLES_KEY, {}).get(field, "")
            try:
                return (0, float(value)) if value != "" else (1, "")
            except (TypeError, ValueError):
                return (0, _text(value).casefold()) if value != "" else (1, "")

        self._source_rows.sort(key=sort_value, reverse=not self._sort_ascending)
        if self._apply_recipe(self.ruleset, self._source_rows):
            self._refresh_table()

    def _recipe_fields(
        self, steps: list[dict[str, Any]], demographics: list[str], variables: list[str]
    ) -> None:
        for step in steps:
            if "if" in step:
                branch = step.get("then", [])
                self._recipe_fields(branch if isinstance(branch, list) else [branch],
                                    demographics, variables)
                alternatives = step.get("else if", step.get("elif", []))
                alternatives = alternatives if isinstance(alternatives, list) else [alternatives]
                for alternative in alternatives:
                    branch = alternative.get("then", [])
                    self._recipe_fields(
                        branch if isinstance(branch, list) else [branch],
                        demographics, variables,
                    )
                branch = step.get("else", [])
                self._recipe_fields(
                    branch if isinstance(branch, list) else [branch],
                    demographics, variables,
                )
                continue
            if "split" in step:
                target = variables if step["into"] == "VARIABLE" else demographics
                target.extend(name for name in re.findall(r"\{([^{}]+)\}", step["pattern"])
                              if name != "*")
            elif "set" in step:
                target = rules_helpers.parse_reference(step["set"])
                if target.field is not None:
                    fields = variables if target.keyword.name == "VARIABLE" else demographics
                    fields.append(target.field)


def _select_bids_folder() -> str | None:
    """Prompt for an existing dataset folder or a new folder created in the picker."""
    return QFileDialog.getExistingDirectory(
        None,
        "Select or create a BIDS dataset folder",
        str(Path.home()),
        QFileDialog.ShowDirsOnly | QFileDialog.DontUseNativeDialog,
    ) or None


def dataset_bids_manager() -> DatasetBidsManager | None:
    """Show the manager immediately and load the selected folder in the background."""
    app = QApplication.instance() or QApplication(sys.argv)
    bids_folder = _select_bids_folder()
    if bids_folder is None:
        return None
    window = DatasetBidsManager(bids_folder, background_load=True)
    window.show()
    window._application = app
    return window


if __name__ == "__main__":
    application = QApplication(sys.argv)
    manager = dataset_bids_manager()
    if manager is not None:
        sys.exit(application.exec())
