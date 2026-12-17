"""PySide6 GUI to browse the recordings stored in a `DataSet`.

Usage
-----
    from pyBrainAnalyzIR.vis.NIRSviewIR import NIRSviewIR

    NIRSviewIR()          # open an empty session
    NIRSviewIR(dataset)    # open an existing DataSet

By default, this returns immediately and integrates Qt's event loop with a
Jupyter/IPython kernel. In a standalone script, pass ``block=True`` to run
the event loop until the window closes.

From the command line, with a pickled `DataSet`::

    python -m pyBrainAnalyzIR.vis.NIRSviewIR mydataset.pkl
"""

from __future__ import annotations

import argparse
import io
import sys
import copy
import pickle
import re
import threading
import warnings
from collections import OrderedDict
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PySide6.QtCore import (
    Qt, QSortFilterProxyModel, QModelIndex, QEventLoop, QThread, Signal,
)
from PySide6.QtGui import QActionGroup, QCursor, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QStatusBar,
    QTableView,
    QTabWidget,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QTreeWidgetItemIterator,
    QVBoxLayout,
    QWidget,
)

from pyBrainAnalyzIR.vis.demographics_manager import DemographicsManager, _to_display_str
from pyBrainAnalyzIR.utils.metadata import meaningful_demographics, has_meaningful_value
from pyBrainAnalyzIR.dataclasses.connectivity import Connectivity
from pyBrainAnalyzIR.vis.plot_nirs_inline import (
    draw_probe, linecolors, to_string, _ROI_COLORS, _roi_probe_data,
    _roi_channel_contributions, _color_roi_channels, _roi_label_buttons,
    probe_views_available,
)
from pyBrainAnalyzIR.dataclasses.roi import get_geo_roi
from pyBrainAnalyzIR.vis.pipeline_manager import (
    PipelineManagerDialog,
    pipeline_to_json,
    pipeline_from_json,
)
from pyBrainAnalyzIR.vis.roi_manager import roi_manager
from pyBrainAnalyzIR.vis._about import get_about_text
from pyBrainAnalyzIR.pipelines.pipeline import cedalion_module
import pyBrainAnalyzIR.dataclasses.dataset as dataset_module
from pyBrainAnalyzIR.io.bids import read_bids_dataset, write_bids_dataset
from pyBrainAnalyzIR.dataclasses.statistics import Statistics
from pyBrainAnalyzIR.vis.statistics_viewer import StatisticsViewer
from pyBrainAnalyzIR.vis.connectivity_viewer import ConnectivityViewer
from cedalion.io.snirf import read_snirf
from statsmodels.stats.multitest import multipletests

#: Item role storing a leaf's index into `dataset.dataset`.
RECORDING_INDEX_ROLE = Qt.UserRole + 1


class _StatusStream:
    """Tee pipeline text to the original stream and a GUI-thread callback."""

    def __init__(self, stream, callback):
        self._stream = stream
        self._callback = callback
        self._thread = threading.get_ident()
        self._pending = ""
        self._last = ""

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def write(self, text):
        result = self._stream.write(text)
        if threading.get_ident() == self._thread:
            parts = re.split(r"[\r\n]", text)
            for index, part in enumerate(parts):
                self._pending = (self._pending + part)[-4096:]
                if index < len(parts) - 1:
                    self._publish()
                    self._pending = ""
        return result

    def _publish(self):
        message = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", self._pending).strip()
        if message and message != self._last:
            self._last = message
            self._callback(message)

    def flush(self):
        self._stream.flush()
        if threading.get_ident() == self._thread:
            self._publish()


@contextmanager
def _pipeline_status_output(callback):
    stdout = _StatusStream(sys.stdout, callback)
    stderr = _StatusStream(sys.stderr, callback)
    with warnings.catch_warnings(), redirect_stdout(stdout), redirect_stderr(stderr):
        showwarning = warnings.showwarning
        owner_thread = threading.get_ident()

        def show_pipeline_warning(message, category, filename, lineno, file=None, line=None):
            showwarning(message, category, filename, lineno, file=file, line=line)
            if threading.get_ident() == owner_thread:
                callback(f"{category.__name__}: {message}")

        warnings.showwarning = show_pipeline_warning
        try:
            yield
        finally:
            stdout.flush()
            stderr.flush()


SUBJECT_KEYS = (
    "subject", "subj", "subjID", "subjectID", "ID", "name", "participant_id",
)

#: Alternative meta_data names for each tree level, in order of preference.
#: Matching is case-insensitive.
GROUP_KEYS = ("group",)
SESSION_KEYS = ("session", "sess", "visit")


def _meta_lookup(rec: Any, keys: tuple) -> Optional[str]:
    """First non-empty meta_data value among `keys`, matched case-insensitively."""
    meta = getattr(rec, "meta_data", None) or {}
    lowered = {}
    for actual_key, value in meta.items():
        lowered.setdefault(str(actual_key).strip().lower(), value)
    for key in keys:
        value = lowered.get(key.lower())
        if has_meaningful_value(value):
            return _to_display_str(value).strip()
    return None


def _subject_label(rec: Any) -> Optional[str]:
    return _meta_lookup(rec, SUBJECT_KEYS)


def _group_label(rec: Any) -> Optional[str]:
    return _meta_lookup(rec, GROUP_KEYS)


def _session_label(rec: Any) -> Optional[str]:
    return _meta_lookup(rec, SESSION_KEYS)


def _build_labels(dataset: Any, subject_names: Optional[List[Optional[str]]] = None) -> List[str]:
    """Label each recording by subject, disambiguating repeats with a file index."""
    names = subject_names or [_subject_label(rec) for rec in dataset.dataset]
    counts = {}
    for name in names:
        if name is not None:
            counts[name] = counts.get(name, 0) + 1

    seen = {}
    labels = []
    for i, name in enumerate(names):
        if name is None:
            labels.append(f"[{i}] <no subject>")
        elif counts[name] == 1:
            labels.append(f"[{i}] {name}")
        else:
            seen[name] = seen.get(name, 0) + 1
            labels.append(f"[{i}] {name} (file {seen[name]} of {counts[name]})")
    return labels


# ---------------------------------------------------------------------------
# Stats table helpers
# ---------------------------------------------------------------------------

class _StatsFilterProxy(QSortFilterProxyModel):
    """Proxy that filters the stats table by category selections and numeric thresholds.

    Sorting uses Qt.UserRole data so numeric columns sort as numbers, not strings.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._condition_col = -1
        self._type_col = -1
        self._p_col = -1
        self._q_col = -1
        self._condition_filter: Optional[set] = None  # None = all
        self._type_filter: Optional[set] = None
        self._p_threshold: float = 1.0
        self._q_threshold: float = 1.0
        self.setSortRole(Qt.UserRole)

    def set_column_indices(self, condition_col: int, type_col: int,
                           p_col: int, q_col: int) -> None:
        self._condition_col = condition_col
        self._type_col = type_col
        self._p_col = p_col
        self._q_col = q_col

    def set_filters(self, condition_filter, type_filter,
                    p_threshold: float, q_threshold: float) -> None:
        self._condition_filter = condition_filter
        self._type_filter = type_filter
        self._p_threshold = p_threshold
        self._q_threshold = q_threshold

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        model = self.sourceModel()

        def cell_text(col):
            if col < 0:
                return None
            item = model.item(source_row, col)
            return item.text() if item else None

        def cell_float(col):
            if col < 0:
                return None
            item = model.item(source_row, col)
            if item is None:
                return None
            try:
                return float(item.data(Qt.UserRole))
            except (TypeError, ValueError):
                return None

        # Condition filter
        if self._condition_filter is not None:
            val = cell_text(self._condition_col)
            if val is not None and val not in self._condition_filter:
                return False

        # Type filter
        if self._type_filter is not None:
            val = cell_text(self._type_col)
            if val is not None and val not in self._type_filter:
                return False

        # P-value threshold (strict less-than)
        p_val = cell_float(self._p_col)
        if p_val is not None and p_val >= self._p_threshold:
            return False

        # Q-value threshold (strict less-than)
        q_val = cell_float(self._q_col)
        if q_val is not None and q_val >= self._q_threshold:
            return False

        return True


def _pick_values_dialog(parent: QWidget, title: str, all_values: List[str],
                        current: Optional[set] = None) -> Optional[set]:
    """Show a dialog with checkboxes for each value; return selected set or None if cancelled."""
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setMinimumWidth(260)
    layout = QVBoxLayout(dlg)

    scroll = QScrollArea(dlg)
    scroll.setWidgetResizable(True)
    container = QWidget()
    cb_layout = QVBoxLayout(container)
    cb_layout.setSpacing(2)

    checkboxes: List[QCheckBox] = []
    for val in all_values:
        cb = QCheckBox(val, container)
        cb.setChecked(current is None or val in current)
        cb_layout.addWidget(cb)
        checkboxes.append(cb)

    scroll.setWidget(container)
    layout.addWidget(scroll)

    # Select all / none helper buttons
    btn_row = QWidget(dlg)
    btn_row_layout = QHBoxLayout(btn_row)
    btn_row_layout.setContentsMargins(0, 0, 0, 0)
    sel_all = QPushButton("Select All", btn_row)
    sel_none = QPushButton("Select None", btn_row)
    sel_all.clicked.connect(lambda: [cb.setChecked(True) for cb in checkboxes])
    sel_none.clicked.connect(lambda: [cb.setChecked(False) for cb in checkboxes])
    btn_row_layout.addWidget(sel_all)
    btn_row_layout.addWidget(sel_none)
    layout.addWidget(btn_row)

    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    layout.addWidget(buttons)

    if dlg.exec() != QDialog.Accepted:
        return None  # cancelled
    return {cb.text() for cb in checkboxes if cb.isChecked()}


class _BidsDatasetLoader(QThread):
    progress = Signal(int, int, str)
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, folder: str, include_derivatives: bool, parent=None):
        super().__init__(parent)
        self.folder = folder
        self.include_derivatives = include_derivatives

    def run(self) -> None:
        try:
            loaded_dataset = read_bids_dataset(
                self.folder,
                include_derivatives=self.include_derivatives,
                progress_callback=self.progress.emit,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.loaded.emit(loaded_dataset)


class NIRSviewIRWindow(QMainWindow):
    def __init__(
        self,
        dataset: Any,
        parent: Optional[QWidget] = None,
        plot_on_scalp: bool = True,
    ):
        super().__init__(parent)
        self.setWindowTitle("NIRSviewIR")
        self.resize(1200, 700)

        self.dataset = dataset if dataset is not None else dataset_module.DataSet()
        self._hierarchy_roles: Dict[str, str] = {}
        self.plot_on_scalp = plot_on_scalp
        self._keep_global_scale = True
        self._visible_subtypes_by_key: Dict[str, set[str]] = {}
        self._known_subtypes_by_key: Dict[str, set[str]] = {}
        self._global_y_limits = None
        self._bids_loader: _BidsDatasetLoader | None = None
        self.rec = None
        self.data = None
        self.mllines = []
        self.line0 = None
        self.line1 = None
        self.selected_channels = [0]
        self._ts_lines = []
        self._stim_handles = []
        self._ts_legends = {"channels": None, "stim": None}
        self._roi_geometry = None
        self._roi_buttons = []
        self._roi_colors = []
        self._roi_contributions = None
        self._pipeline_modules: List[cedalion_module] = []  # current stored pipeline
        self.roi_tables: Dict[str, pd.DataFrame] = {}
        self._pipeline_dirty = True   # False once the pipeline ran on the current data
        self._pipeline_running = False
        self._current_stats_df = None       # last drawn statistics DataFrame (for export)
        self._current_stats_obj = None      # the Statistics object currently displayed
        self._statistics_viewer = None
        self._connectivity_viewer = None
        self._registration_window = None    # open Probe-Head Model Registration window
        self._stats_condition_filter: Optional[set] = None  # None = all
        self._stats_type_filter: Optional[set] = None        # None = all
        self.data_changed = False

        # ---------------------------------------------------------------- menus
        # Use setNativeMenuBar(False) so the menu bar is embedded inside the
        # window widget rather than being absorbed into the macOS system bar.
        menu_bar = QMenuBar(self)
        menu_bar.setNativeMenuBar(False)

        # File menu
        file_menu = menu_bar.addMenu("File")
        self._new_session_action = file_menu.addAction("New Session")
        self._new_session_action.triggered.connect(self._new_session)
        self._load_session_action = file_menu.addAction("Load Session")
        self._load_session_action.triggered.connect(self._load_session)
        self._save_session_action = file_menu.addAction("Save Session")
        self._save_session_action.triggered.connect(self._save_session)
        self._load_files_action = file_menu.addAction("Load File")
        self._load_files_action.triggered.connect(self._load_files)
        file_menu.addAction("Exit").triggered.connect(self._exit_application)

        # Edit Data menu
        edit_data_menu = menu_bar.addMenu("Edit Data")
        edit_data_menu.addAction("Edit BIDS information").triggered.connect(
            self._edit_bids_information
        )
        edit_data_menu.addAction("Edit Demographics").triggered.connect(
            self.edit_demographics
        )
        edit_data_menu.addAction("Edit Stimulus Timing").triggered.connect(
            self._edit_stimulus_timing
        )

        registration_menu = menu_bar.addMenu("Registration")
        registration_menu.addAction("Probe-Head Model Registration").triggered.connect(
            self._probe_head_model_registration
        )
        registration_menu.addAction("Define Region-of-Interest").triggered.connect(
            self._define_rois
        )

        # Analysis menu
        analysis_menu = menu_bar.addMenu("Analysis")
        self._run_pipeline_action = analysis_menu.addAction("Run Pipeline")
        self._run_pipeline_action.setEnabled(False)
        analysis_menu.addAction("Edit Pipeline").triggered.connect(self._edit_pipeline)
        analysis_menu.addAction("Save Pipeline").triggered.connect(self._save_pipeline)
        analysis_menu.addAction("Load Pipeline").triggered.connect(self._load_pipeline)

        # Data Review menu
        data_review_menu = menu_bar.addMenu("Data Review")
        data_review_menu.addAction("Data Quality Manager").triggered.connect(
            self._open_data_quality_manager
        )
        data_review_menu.addAction("Edit Data Quality Mask").triggered.connect(
            self._open_data_masking_manager
        )

        # Help menu
        help_menu = menu_bar.addMenu("Help")
        help_menu.addAction("About").triggered.connect(self._show_about)

        # ---------------------------------------------------------------- central
        central = QWidget(self)
        outer_layout = QVBoxLayout(central)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        outer_layout.addWidget(menu_bar)

        content_widget = QWidget(central)
        layout = QHBoxLayout(content_widget)
        outer_layout.addWidget(content_widget, stretch=1)

        left = QWidget(content_widget)
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Recordings"))
        self.file_tree = QTreeWidget(left)
        self.file_tree.setHeaderHidden(True)
        self.file_tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.file_tree.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._populate_file_tree()
        left_layout.addWidget(self.file_tree)
        left_layout.addWidget(QLabel("Selected recording summary"))
        self.summary_tabs = QTabWidget(left)
        self.summary_tabs.setMinimumHeight(170)
        self.demographics_panel = QTextEdit(left)
        self.data_quality_panel = QTextEdit(left)
        self.stimulus_panel = QTextEdit(left)
        for panel, title in (
            (self.demographics_panel, "Demographics"),
            (self.data_quality_panel, "Data Quality"),
            (self.stimulus_panel, "Stimulus Information"),
        ):
            panel.setReadOnly(True)
            self.summary_tabs.addTab(panel, title)
        left_layout.addWidget(self.summary_tabs)
        left_layout.addWidget(QLabel("Data type"))
        self.type_selector = QComboBox(left)
        left_layout.addWidget(self.type_selector)
        left.setMaximumWidth(280)
        layout.addWidget(left)

        # Right-clicking anywhere in the recordings panel offers the
        # demographics editor.
        for widget in (left, self.file_tree):
            widget.setContextMenuPolicy(Qt.CustomContextMenu)
            widget.customContextMenuRequested.connect(self._show_file_list_menu)

        self.figure = Figure(figsize=(12, 4))
        self.canvas = FigureCanvas(self.figure)
        self.ax_probe = self.figure.add_subplot(1, 2, 1)
        self.ax_ts = self.figure.add_subplot(1, 2, 2)
        self.ax_probe.set_position([0.02, 0.05, 0.22, 0.9])
        self.ax_ts.set_position([0.32, 0.12, 0.64, 0.8])

        right = QWidget(content_widget)
        right_layout = QVBoxLayout(right)

        run_bar = QWidget(right)
        run_bar_layout = QHBoxLayout(run_bar)
        run_bar_layout.setContentsMargins(0, 0, 0, 0)
        run_bar_layout.addStretch()
        self._run_pipeline_button = QPushButton("Run Pipeline", run_bar)
        self._run_pipeline_button.clicked.connect(self._run_pipeline)
        self._run_pipeline_button.setVisible(False)
        run_bar_layout.addWidget(self._run_pipeline_button)
        right_layout.addWidget(run_bar)

        # The button mirrors the Analysis > Run Pipeline action's availability.
        self._run_pipeline_action.changed.connect(
            lambda: self._run_pipeline_button.setVisible(
                self._run_pipeline_action.isEnabled()
            )
        )

        # Pages: timeseries, connectivity, shared StatisticsViewer.
        self._right_stack = QStackedWidget(right)

        # --- Page 0: timeseries (existing canvas) ---
        ts_page = QWidget()
        ts_layout = QVBoxLayout(ts_page)
        ts_layout.setContentsMargins(0, 0, 0, 0)
        ts_layout.addWidget(self.canvas)
        self._right_stack.addWidget(ts_page)   # index 0

        # --- Page 1: connectivity view ---
        stats_page = QWidget()
        stats_layout = QHBoxLayout(stats_page)
        stats_layout.setContentsMargins(0, 0, 0, 0)

        # Left half: stats figure canvas
        self._stats_figure = Figure(figsize=(7, 6))
        self._stats_canvas = FigureCanvas(self._stats_figure)
        stats_layout.addWidget(self._stats_canvas, stretch=1)

        # Right half: filter controls + table + export button
        stats_right = QWidget(stats_page)
        stats_right_layout = QVBoxLayout(stats_right)
        stats_right_layout.setContentsMargins(0, 0, 0, 0)
        stats_right_layout.setSpacing(4)

        # --- Filter bar ---
        filter_bar = QWidget(stats_right)
        filter_bar_layout = QHBoxLayout(filter_bar)
        filter_bar_layout.setContentsMargins(2, 2, 2, 2)
        filter_bar_layout.setSpacing(6)

        filter_bar_layout.addWidget(QLabel("Condition:", filter_bar))
        self._filter_condition_btn = QPushButton("All", filter_bar)
        self._filter_condition_btn.setMaximumWidth(110)
        self._filter_condition_btn.clicked.connect(self._pick_condition_filter)
        filter_bar_layout.addWidget(self._filter_condition_btn)

        filter_bar_layout.addWidget(QLabel("Type:", filter_bar))
        self._filter_type_btn = QPushButton("All", filter_bar)
        self._filter_type_btn.setMaximumWidth(110)
        self._filter_type_btn.clicked.connect(self._pick_type_filter)
        filter_bar_layout.addWidget(self._filter_type_btn)

        filter_bar_layout.addWidget(QLabel("P<", filter_bar))
        self._filter_p_spin = QDoubleSpinBox(filter_bar)
        self._filter_p_spin.setRange(0.0, 1.0)
        self._filter_p_spin.setSingleStep(0.01)
        self._filter_p_spin.setDecimals(4)
        self._filter_p_spin.setValue(1.0)
        self._filter_p_spin.setMaximumWidth(80)
        self._filter_p_spin.valueChanged.connect(self._apply_stats_filter)
        filter_bar_layout.addWidget(self._filter_p_spin)

        filter_bar_layout.addWidget(QLabel("Q<", filter_bar))
        self._filter_q_spin = QDoubleSpinBox(filter_bar)
        self._filter_q_spin.setRange(0.0, 1.0)
        self._filter_q_spin.setSingleStep(0.01)
        self._filter_q_spin.setDecimals(4)
        self._filter_q_spin.setValue(1.0)
        self._filter_q_spin.setMaximumWidth(80)
        self._filter_q_spin.valueChanged.connect(self._apply_stats_filter)
        filter_bar_layout.addWidget(self._filter_q_spin)

        filter_bar_layout.addWidget(QLabel("Display:", filter_bar))
        self._filter_vartype_combo = QComboBox(filter_bar)
        self._filter_vartype_combo.addItems(["tstat", "beta"])
        self._filter_vartype_combo.setMaximumWidth(80)
        self._filter_vartype_combo.currentTextChanged.connect(self._redraw_stats_figure)
        filter_bar_layout.addWidget(self._filter_vartype_combo)

        filter_bar_layout.addStretch()
        stats_right_layout.addWidget(filter_bar)

        # --- Table view backed by QStandardItemModel + proxy for sorting/filtering ---
        self._stats_model = QStandardItemModel(0, 0, self)
        self._stats_proxy = _StatsFilterProxy(self)
        self._stats_proxy.setSourceModel(self._stats_model)

        self._stats_table_view = QTableView(stats_right)
        self._stats_table_view.setModel(self._stats_proxy)
        self._stats_table_view.setSortingEnabled(True)
        self._stats_table_view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._stats_table_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._stats_table_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self._stats_table_view.horizontalHeader().setStretchLastSection(True)
        self._stats_table_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self._stats_table_view.customContextMenuRequested.connect(self._stats_table_context_menu)
        stats_right_layout.addWidget(self._stats_table_view, stretch=1)

        # --- Global FDR checkbox ---
        self._global_fdr_checkbox = QCheckBox("Global FDR correction", stats_right)
        self._global_fdr_checkbox.setChecked(True)
        self._global_fdr_checkbox.stateChanged.connect(self._on_global_fdr_changed)
        stats_right_layout.addWidget(self._global_fdr_checkbox)

        # --- Export buttons ---
        export_row = QWidget(stats_right)
        export_row_layout = QHBoxLayout(export_row)
        export_row_layout.setContentsMargins(0, 0, 0, 0)
        self._export_stats_button = QPushButton("Export Table to Excel…", export_row)
        self._export_stats_button.clicked.connect(lambda: self._export_stats_table(filtered_only=False))
        export_row_layout.addWidget(self._export_stats_button)
        self._export_stats_filtered_button = QPushButton("Export Filtered Rows…", export_row)
        self._export_stats_filtered_button.clicked.connect(lambda: self._export_stats_table(filtered_only=True))
        export_row_layout.addWidget(self._export_stats_filtered_button)
        stats_right_layout.addWidget(export_row)

        stats_layout.addWidget(stats_right, stretch=1)

        self._right_stack.addWidget(stats_page)   # index 1

        self._statistics_page = QWidget()
        self._statistics_layout = QVBoxLayout(self._statistics_page)
        self._statistics_layout.setContentsMargins(0, 0, 0, 0)
        self._right_stack.addWidget(self._statistics_page)   # index 2

        right_layout.addWidget(self._right_stack)
        layout.addWidget(right, stretch=1)

        self.setCentralWidget(central)

        # ---------------------------------------------------------------- status bar
        self._status_bar = QStatusBar(self)
        self.setStatusBar(self._status_bar)
        self._pipeline_progress = QProgressBar(self)
        self._pipeline_progress.setFixedWidth(180)
        self._pipeline_progress.setFormat("GLM %v/%m (%p%)")
        self._pipeline_progress.hide()
        self._status_bar.addPermanentWidget(self._pipeline_progress)
        self._bids_load_progress = QProgressBar(self)
        self._bids_load_progress.setFixedWidth(180)
        self._bids_load_progress.setFormat("BIDS %p%")
        self._bids_load_progress.hide()
        self._status_bar.addPermanentWidget(self._bids_load_progress)
        self._status_bar.showMessage("Ready.")

        self.file_tree.itemSelectionChanged.connect(self._on_file_selection_changed)
        self.type_selector.currentTextChanged.connect(self._on_type_changed)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self._stats_canvas.mpl_connect("button_press_event", self._on_stats_click)
        self._run_pipeline_action.triggered.connect(self._run_pipeline)

        if len(self.dataset.dataset) > 0:
            self._select_row(0)
            self._on_file_changed(0)
        else:
            self._show_empty_plot()
            self._update_summary(-1)

    # ------------------------------------------------------------------ slots

    # --------------------------------------------------------- pipeline helpers

    def _set_status(self, msg: str) -> None:
        self._status_bar.showMessage(msg)
        QApplication.processEvents()

    def _ensure_dataset(self) -> None:
        if self.dataset is None or not hasattr(self.dataset, "dataset"):
            self.dataset = dataset_module.DataSet()
            self._hierarchy_roles = {}

    def _append_dataset(self, new_dataset: Any) -> int:
        self._ensure_dataset()
        added = 0
        for rec in getattr(new_dataset, "dataset", []):
            self.dataset.import_data(rec)
            added += 1
        return added

    def _confirm_discard_unsaved_changes(self, title: str, action: str) -> bool:
        if not self.data_changed:
            return True
        confirm = QMessageBox.question(
            self,
            title,
            f"The current data session has unsaved changes. {action}?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return confirm == QMessageBox.Yes

    def _exit_application(self) -> None:
        self.close()

    def closeEvent(self, event) -> None:
        if self._confirm_discard_unsaved_changes("Exit", "Close the GUI and discard them"):
            event.accept()
        else:
            event.ignore()

    def _new_session(self) -> None:
        if not self._confirm_discard_unsaved_changes(
            "New Session",
            "Close the current data session and clear all loaded recordings",
        ):
            return

        self.dataset = dataset_module.DataSet()
        self.rec = None
        self.data = None
        self.mllines = []
        self.line0 = None
        self.line1 = None
        self.selected_channels = [0]
        self._ts_lines = []
        self._stim_handles = []
        self._ts_legends = {"channels": None, "stim": None}
        self._pipeline_modules = []
        self.roi_tables = {}
        self._pipeline_dirty = True
        self._current_stats_df = None
        self._current_stats_obj = None
        self._clear_statistics_viewer()
        self._stats_condition_filter = None
        self._stats_type_filter = None
        self._mark_data_saved()
        self._update_run_pipeline_enabled()
        self._right_stack.setCurrentIndex(0)
        self._refresh_labels()
        self._set_status("New session ready.")

    def _load_session(self) -> None:
        if self._bids_loader is not None and self._bids_loader.isRunning():
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Load BIDS Session", "", QFileDialog.ShowDirsOnly
        )
        if not folder:
            return

        include_derivatives = True
        if (Path(folder) / "bids_derivatives").exists():
            include_derivatives = QMessageBox.question(
                self,
                "Load BIDS Session",
                "This BIDS folder contains bids_derivatives. Load both raw data "
                "and derivatives?\n\nChoose No to load only raw data.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            ) == QMessageBox.Yes

        self._status_bar.showMessage("Searching for BIDS recordings...")
        self._status_bar.setToolTip("")
        self._bids_load_progress.setRange(0, 0)
        self._bids_load_progress.show()
        for action in (
            self._new_session_action,
            self._load_session_action,
            self._save_session_action,
            self._load_files_action,
        ):
            action.setEnabled(False)
        loader = _BidsDatasetLoader(folder, include_derivatives, self)
        self._bids_loader = loader
        loader.progress.connect(self._update_bids_load_progress)
        loader.loaded.connect(self._on_bids_load_succeeded)
        loader.failed.connect(self._on_bids_load_failed)
        loader.finished.connect(self._on_bids_loader_finished)
        loader.finished.connect(loader.deleteLater)
        loader.start()

    def _update_bids_load_progress(self, done: int, total: int, current_file: str) -> None:
        self._bids_load_progress.setRange(0, max(total, 1))
        self._bids_load_progress.setValue(done)
        if current_file:
            self._status_bar.showMessage(
                f"Loading BIDS recordings: {min(done + 1, total)} / {total}"
            )
        else:
            self._status_bar.showMessage(f"Loaded BIDS recordings: {done} / {total}")
        self._status_bar.setToolTip(current_file)

    def _on_bids_load_succeeded(self, loaded_dataset: Any) -> None:
        try:
            added = self._append_dataset(loaded_dataset)
            self._refresh_labels(preferred_row=max(len(self.dataset.dataset) - added, 0))
            if added:
                self._mark_dataset_changed()
            self._status_bar.showMessage(f"Loaded {added} recording(s) from BIDS session.")
        except Exception as exc:
            self._on_bids_load_failed(str(exc))

    def _on_bids_load_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Load Session", f"Failed to load BIDS session:\n{message}")
        self._status_bar.showMessage("BIDS session load failed.")

    def _on_bids_loader_finished(self) -> None:
        self._bids_load_progress.hide()
        self._status_bar.setToolTip("")
        for action in (
            self._new_session_action,
            self._load_session_action,
            self._save_session_action,
            self._load_files_action,
        ):
            action.setEnabled(True)
        self._bids_loader = None

    def _save_session(self) -> None:
        self._ensure_dataset()
        if not getattr(self.dataset, "dataset", []):
            QMessageBox.information(self, "Save Session", "No recordings loaded in dataset.")
            return

        folder = QFileDialog.getExistingDirectory(
            self, "Save BIDS Session", "", QFileDialog.ShowDirsOnly
        )
        if not folder:
            return

        self._set_status(f"Saving BIDS session to {folder}...")
        try:
            write_bids_dataset(self.dataset, folder)
            self._mark_data_saved()
            self._set_status(f"BIDS session saved to {folder}.")
        except Exception as exc:
            QMessageBox.critical(self, "Save Session", f"Failed to save BIDS session:\n{exc}")
            self._set_status("BIDS session save failed.")

    def _load_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Load SNIRF File(s)", "", "SNIRF Files (*.snirf);;All Files (*)"
        )
        if not paths:
            return

        self._ensure_dataset()
        start_row = len(self.dataset.dataset)
        loaded_count = 0
        self._set_status(f"Loading {len(paths)} SNIRF file(s)...")
        try:
            for path in paths:
                for rec in read_snirf(path):
                    if getattr(rec, "meta_data", None) is None:
                        rec.meta_data = {}
                    if _subject_label(rec) is None:
                        rec.meta_data["participant_id"] = Path(path).stem
                    self.dataset.import_data(rec)
                    loaded_count += 1
            self._refresh_labels(preferred_row=start_row)
            if loaded_count:
                self._mark_dataset_changed()
            self._set_status(f"Loaded {loaded_count} recording(s) from SNIRF file(s).")
        except Exception as exc:
            QMessageBox.critical(self, "Load File", f"Failed to load SNIRF file(s):\n{exc}")
            self._set_status("SNIRF file load failed.")

    def _mark_dataset_changed(self) -> None:
        """Track unsaved data changes and re-enable pipeline runs."""
        self.data_changed = True
        self._pipeline_dirty = True
        self._update_run_pipeline_enabled()

    def _mark_data_saved(self) -> None:
        self.data_changed = False

    def _update_run_pipeline_enabled(self) -> None:
        self._run_pipeline_action.setEnabled(
            bool(self._pipeline_modules) and self._pipeline_dirty and not self._pipeline_running
        )

    def _show_about(self) -> None:
        """Display the About dialog with author/version/build info."""
        dlg = QDialog(self)
        dlg.setWindowTitle("About pyBrainAnalyzIR")
        dlg.setMinimumWidth(420)
        layout = QVBoxLayout(dlg)
        text = QTextEdit(dlg)
        text.setReadOnly(True)
        text.setPlainText(get_about_text())
        text.setMinimumHeight(200)
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(dlg.accept)
        layout.addWidget(buttons)
        dlg.exec()

    def _open_data_quality_manager(self) -> None:
        if not getattr(self.dataset, "dataset", []):
            QMessageBox.information(
                self, "Data Quality Manager", "No recordings loaded."
            )
            return
        from pyBrainAnalyzIR.vis.data_quality_manager import data_quality_manager

        data_quality_manager(self.dataset, block=False)

    def _open_data_masking_manager(self) -> None:
        if not getattr(self.dataset, "dataset", []):
            QMessageBox.information(
                self, "Edit Data Quality Mask", "No recordings loaded."
            )
            return
        from pyBrainAnalyzIR.vis.data_masking_manager import data_masking_manager

        manager = data_masking_manager(self.dataset, block=False)
        manager.submitted.connect(self._mark_dataset_changed)

    def _edit_stimulus_timing(self) -> None:
        """Open the Stimulus Manager and refresh the view with its result."""
        from pyBrainAnalyzIR.vis.stimulus_manager import edit_stimulus_events

        if not getattr(self.dataset, "dataset", []):
            QMessageBox.information(self, "Edit Stimulus Timing", "No recordings loaded.")
            return

        self._set_status("Editing stimulus timing…")
        updated = edit_stimulus_events(self.dataset, self)
        self._refresh_labels(preferred_row=self._current_row())
        if updated:
            self._mark_dataset_changed()
        self._set_status(
            "Stimulus timing updated." if updated else "Stimulus editing cancelled."
        )

    def _edit_bids_information(self) -> None:
        """Edit the dataset README and dataset-description metadata."""
        if not getattr(self.dataset, "dataset", []):
            QMessageBox.information(
                self, "Edit BIDS Information", "No recordings are loaded."
            )
            return

        from pyBrainAnalyzIR.vis.bids_info_manager import BidsInfoManager

        dialog = BidsInfoManager(self.dataset, self)
        if not dialog.exec():
            return
        try:
            self.dataset.add_meta_readme(dialog.readme_values())
            self.dataset.add_meta_readme_include(dialog.readme_include_values())
            self.dataset.add_meta_dataset_description(
                dialog.dataset_description_values()
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Edit BIDS Information",
                f"Could not save BIDS information:\n{exc}",
            )
            return

        self._mark_dataset_changed()
        self._set_status("BIDS information updated.")

    def _edit_pipeline(self) -> None:
        self._set_status("Opening Pipeline Manager…")
        dialog = PipelineManagerDialog(
            initial_modules=self._pipeline_modules if self._pipeline_modules else None,
            parent=self,
            data=self.dataset,
            roi_tables=self.roi_tables,
        )
        if dialog.exec():
            self._pipeline_modules = dialog.selected_modules()
            n = len(self._pipeline_modules)
            self._mark_dataset_changed()
            self._set_status(
                f"Pipeline updated: {n} module(s)." if n else "Pipeline cleared."
            )
        else:
            self._set_status("Pipeline edit cancelled.")

    def _save_pipeline(self) -> None:
        if not self._pipeline_modules:
            QMessageBox.information(self, "Save Pipeline", "No pipeline to save.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Pipeline", "", "Pipeline JSON (*.json);;All Files (*)"
        )
        if not path:
            return
        if not path.endswith(".json"):
            path += ".json"
        try:
            json_str = pipeline_to_json(self._pipeline_modules)
            with open(path, "w", encoding="utf-8") as f:
                f.write(json_str)
            self._set_status(f"Pipeline saved to {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Pipeline", f"Failed to save pipeline:\n{exc}")
            self._set_status("Pipeline save failed.")

    def _load_pipeline(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Pipeline", "", "Pipeline JSON (*.json);;All Files (*)"
        )
        if not path:
            return
        self._set_status(f"Loading pipeline from {path}…")
        try:
            with open(path, "r", encoding="utf-8") as f:
                json_str = f.read()
            modules = pipeline_from_json(json_str)
            self._pipeline_modules = modules
            self._mark_dataset_changed()
            self._set_status(f"Pipeline loaded: {len(modules)} module(s) from {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Load Pipeline", f"Failed to load pipeline:\n{exc}")
            self._set_status("Pipeline load failed.")

    def _run_pipeline(self) -> None:
        if self._pipeline_running:
            return
        if not self._pipeline_modules:
            QMessageBox.information(self, "Run Pipeline", "No pipeline has been configured.")
            return
        recordings = getattr(self.dataset, "dataset", [])
        if not recordings:
            QMessageBox.information(self, "Run Pipeline", "No recordings loaded in dataset.")
            return

        # Build the linked pipeline tail
        modules_copy = [copy.deepcopy(m) for m in self._pipeline_modules]
        from pyBrainAnalyzIR.pipelines.modules.roi import ROIAverage
        from pyBrainAnalyzIR.pipelines.modules.glm import GLM
        for module in modules_copy:
            if isinstance(module, GLM):
                module.progress_callback = self._show_glm_progress
            if isinstance(module, ROIAverage):
                selected = module.selected_roi_names or module.options["roi_names"]
                tables = self.roi_tables or module.roi_tables or module.options["roi_tables"]
                module.set_roi_selection(tables, selected)
        previous = None
        for m in modules_copy:
            m.previous_job = previous
            previous = m
        job = previous

        self._pipeline_running = True
        self._update_run_pipeline_enabled()
        self._set_status("Running pipeline…")
        try:
            with _pipeline_status_output(self._show_pipeline_output):
                result = job.run(self.dataset)
            if result is not None:
                self.dataset = result
            self._set_status("Pipeline complete. Refreshing display…")
            self._refresh_labels(preferred_row=self._current_row())
            self._pipeline_dirty = False
            self.data_changed = True
            self._update_run_pipeline_enabled()
            self._set_status("Pipeline complete.")
        except Exception as exc:
            QMessageBox.critical(self, "Run Pipeline", f"Pipeline failed:\n{exc}")
            self._set_status("Pipeline run failed.")
        finally:
            self._pipeline_progress.hide()
            self._pipeline_running = False
            self._update_run_pipeline_enabled()

    def _show_pipeline_output(self, message: str) -> None:
        self._status_bar.showMessage(message)
        self._status_bar.setToolTip(message)
        self._status_bar.repaint()
        QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)

    def _show_glm_progress(self, completed: int, total: int) -> None:
        self._pipeline_progress.setRange(0, total)
        self._pipeline_progress.setValue(completed)
        self._pipeline_progress.show()
        self._show_pipeline_output(f"GLM: {completed}/{total} channel/signal fits completed")

    def _probe_head_model_registration(self) -> None:
        """Open the registration manager on the loaded data; OK stores the result in it."""
        window = self._registration_window
        if window is not None and window.isVisible():
            window.raise_()
            window.activateWindow()
            return
        self._ensure_dataset()
        try:
            from pyBrainAnalyzIR.vis.registration_manager import edit_dataset_registration

            self._registration_window = edit_dataset_registration(
                self.dataset, parent=self, on_accept=self._registration_accepted
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Probe-Head Model Registration",
                f"Could not open the registration manager:\n{exc}",
            )
            return
        self._registration_window.rejected.connect(
            lambda: self._set_status("Probe-head model registration cancelled.")
        )

    def _registration_accepted(self) -> None:
        self._mark_dataset_changed()
        recordings = getattr(self.dataset, "dataset", [])
        registered = sum(
            bool((getattr(rec, "aux_obj", None) or {}).get("probe_registration", {}).get("registered"))
            for rec in recordings
        )
        self._set_status(
            f"Stored {len(getattr(self.dataset, 'head_models', {}))} head model(s) and "
            f"{registered} of {len(recordings)} probe registration(s) with the data."
        )

    def _define_rois(self) -> None:
        if not getattr(self.dataset, "dataset", []):
            QMessageBox.information(
                self, "Define Regions-of-Interest", "Load a recording first."
            )
            return
        try:
            tables = roi_manager(self.dataset, self.roi_tables, parent=self)
        except Exception as exc:
            QMessageBox.critical(
                self, "Define Regions-of-Interest",
                f"Could not open the ROI manager:\n{exc}",
            )
            return
        if tables is None:
            self._set_status("ROI definition cancelled.")
            return
        self.roi_tables = tables
        from pyBrainAnalyzIR.pipelines.modules.roi import ROIAverage
        for module in self._pipeline_modules:
            if isinstance(module, ROIAverage):
                current_selection = module.selected_roi_names or module.options["roi_names"]
                selected = [name for name in current_selection if name in tables]
                module.set_roi_selection(tables, selected)
        self._pipeline_dirty = True
        self._update_run_pipeline_enabled()
        self._set_status(f"Saved {len(tables)} ROI definition(s).")

    # --------------------------------------------------------- file list menu

    def _show_file_list_menu(self, pos) -> None:
        widget = self.sender() or self.file_tree
        menu = QMenu(self)
        edit_action = menu.addAction("Edit Demographics...")
        remove_action = None
        target_row = -1
        if widget is self.file_tree:
            clicked = self.file_tree.itemAt(pos)
            if clicked is not None:
                self.file_tree.setCurrentItem(clicked)
                # Only leaves map to a recording; grouping rows have no index.
                target_row = self._current_row()
                if target_row >= 0:
                    remove_action = menu.addAction("Remove Recording...")
            menu.addSeparator()
            collapse_action = menu.addAction("Collapse All")
            expand_action = menu.addAction("Expand All")
        else:
            collapse_action = None
            expand_action = None

        chosen = menu.exec(widget.mapToGlobal(pos))
        if chosen == edit_action:
            self.edit_demographics()
        elif remove_action is not None and chosen == remove_action:
            self._remove_recording(target_row)
        elif chosen == collapse_action:
            self.file_tree.collapseAll()
        elif chosen == expand_action:
            self.file_tree.expandAll()

    def edit_demographics(self) -> None:
        """Edit the dataset demographics table and write the result back."""
        recordings = getattr(self.dataset, "dataset", [])
        if not recordings:
            QMessageBox.information(
                self, "Edit Demographics", "The dataset contains no recordings."
            )
            return

        # Pass the dataset itself (not a plain list of rows) so dataset-aware
        # actions such as "Add Additional BIDS Variables" behave exactly as they
        # do when the manager is launched from a notebook.
        editor = DemographicsManager(
            self.dataset, self, hierarchy_roles=self._hierarchy_roles,
        )
        editor.setWindowTitle("Edit Demographics")
        editor.exec()
        self._hierarchy_roles = {
            role: column for role, column in editor.hierarchy_roles.items()
            if column in editor._columns
        }

        # `DemographicsManager` writes back to `self.dataset` on both Done and
        # window close, so the edits are applied either way.
        self._refresh_labels(preferred_row=self._current_row())
        self._mark_dataset_changed()

    def _apply_demographics(self, rows: List[Dict[str, Any]]) -> None:
        """Write edited demographics rows back onto the recordings.

        `edit_demographics` now delegates this to `DemographicsManager`; this is
        kept for callers that already hold a plain list of rows.
        """
        recordings = self.dataset.dataset
        if len(rows) != len(recordings):
            QMessageBox.warning(
                self, "Edit Demographics",
                f"Edited table has {len(rows)} row(s) but the dataset has "
                f"{len(recordings)} recording(s); demographics were not applied.",
            )
            return

        for rec, row in zip(recordings, rows):
            old = getattr(rec, "meta_data", None)
            new = OrderedDict()
            for key, value in row.items():
                # Keep the original object when the displayed text is unchanged
                # so non-string meta data isn't flattened by a round trip.
                if old is not None and key in old and \
                        _to_display_str(old[key]) == _to_display_str(value):
                    new[key] = old[key]
                else:
                    new[key] = value
            if hasattr(old, "clear") and hasattr(old, "update"):
                old.clear()
                old.update(new)
            else:
                rec.meta_data = new

        self._refresh_labels(preferred_row=self._current_row())
        self._mark_dataset_changed()

    def _populate_file_tree(self) -> None:
        """Rebuild the recordings tree grouped by group / subject / session.

        Group and session levels are skipped when unavailable. A subject level
        is always shown, using participant/file names when no subject alias is
        available. Each leaf carries its recording index in
        `RECORDING_INDEX_ROLE`.
        """
        recordings = list(getattr(self.dataset, "dataset", []))
        self.file_tree.clear()
        if not recordings:
            return

        group_names = [
            self._hierarchy_label(rec, "group", GROUP_KEYS) for rec in recordings
        ]
        subject_names = [
            self._hierarchy_label(rec, "subject", SUBJECT_KEYS)
            or _meta_lookup(rec, SUBJECT_KEYS)
            or f"recording {index + 1}"
            for index, rec in enumerate(recordings)
        ]
        session_names = [
            self._hierarchy_label(rec, "session", SESSION_KEYS)
            for rec in recordings
        ]
        labels = _build_labels(self.dataset, subject_names)

        levels = []
        if any(name is not None for name in group_names):
            levels.append(group_names)
        levels.append(subject_names)
        if any(name is not None for name in session_names):
            levels.append(session_names)

        for index, rec in enumerate(recordings):
            parent = self.file_tree.invisibleRootItem()
            for level in levels:
                parent = self._child_named(parent, level[index] or "<unknown>")
            label = labels[index] if index < len(labels) else f"recording {index}"
            leaf = QTreeWidgetItem(parent, [label])
            leaf.setData(0, RECORDING_INDEX_ROLE, index)

        self.file_tree.expandAll()

    def _hierarchy_label(self, rec: Any, role: str, aliases: tuple) -> Optional[str]:
        column = self._hierarchy_roles.get(role)
        if column is not None:
            return _meta_lookup(rec, (column,))
        return _meta_lookup(rec, aliases)

    @staticmethod
    def _child_named(parent: QTreeWidgetItem, name: str) -> QTreeWidgetItem:
        """Find (case-insensitively) or create a grouping child under `parent`."""
        for i in range(parent.childCount()):
            child = parent.child(i)
            if child.data(0, RECORDING_INDEX_ROLE) is None and \
                    child.text(0).strip().lower() == name.strip().lower():
                return child
        return QTreeWidgetItem(parent, [name])

    def _item_for_row(self, row: int) -> Optional[QTreeWidgetItem]:
        """The leaf item representing recording index `row`."""
        iterator = QTreeWidgetItemIterator(self.file_tree)
        while iterator.value():
            item = iterator.value()
            if item.data(0, RECORDING_INDEX_ROLE) == row:
                return item
            iterator += 1
        return None

    def _current_row(self) -> int:
        """Recording index of the selected leaf, or -1 when none is selected."""
        item = self.file_tree.currentItem()
        if item is None:
            return -1
        value = item.data(0, RECORDING_INDEX_ROLE)
        return -1 if value is None else int(value)

    def _select_row(self, row: int) -> None:
        item = self._item_for_row(row)
        if item is not None:
            self.file_tree.setCurrentItem(item)

    def _remove_recording(self, row: int) -> None:
        recordings = getattr(self.dataset, "dataset", None)
        if recordings is None or row < 0 or row >= len(recordings):
            return

        label_item = self._item_for_row(row)
        label = label_item.text(0) if label_item is not None else f"recording {row}"
        confirm = QMessageBox.question(
            self,
            "Remove Recording",
            f"Remove '{label}' from the dataset?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        del recordings[row]
        self._mark_dataset_changed()
        self._refresh_labels(preferred_row=min(row, len(recordings) - 1))

    def _recording_metrics(self, rec: Any, key: Optional[str]) -> tuple[Optional[float], Optional[int]]:
        series = getattr(rec, "timeseries", None)
        if series is None:
            return None, None
        keys = list(series.keys())
        if not keys:
            return None, None
        selected_key = key if key in keys else keys[0]
        data = series[selected_key]

        duration = None
        time = getattr(data, "time", None)
        if time is not None and len(time) > 0:
            duration = float(time.max()) - float(time.min())

        channels = getattr(data, "channel", None)
        n_channels = int(len(channels)) if channels is not None else None
        return duration, n_channels

    def _update_summary(self, row: int, key: Optional[str] = None) -> None:
        recordings = getattr(self.dataset, "dataset", [])
        if row < 0 or row >= len(recordings):
            for panel in (self.demographics_panel, self.data_quality_panel,
                          self.stimulus_panel):
                panel.setPlainText("No recording selected.")
            return

        rec = recordings[row]
        meta = getattr(rec, "meta_data", None) or {}
        visible_meta = meaningful_demographics(meta)
        if visible_meta:
            demographic_lines = [
                f"  - {k}: {_to_display_str(v)}" for k, v in visible_meta.items()
            ]
        else:
            demographic_lines = ["  - <none>"]

        stim_names: List[str] = []
        stim_counts: Dict[str, int] = {}
        stim = getattr(rec, "stim", None)
        if stim is not None and "trial_type" in stim:
            for name in stim["trial_type"].dropna().to_list():
                name_str = str(name)
                if name_str not in stim_names:
                    stim_names.append(name_str)
                stim_counts[name_str] = stim_counts.get(name_str, 0) + 1

        duration, n_channels = self._recording_metrics(rec, key)
        duration_text = f"{duration:.2f}" if duration is not None else "N/A"
        channels_text = str(n_channels) if n_channels is not None else "N/A"
        descriptions = meta.get("_bids_descriptions", {})
        stim_text = (
            "\n".join(
                f"  - {name} ({stim_counts[name]})"
                + (f": {descriptions[f'event:{name}']}"
                   if has_meaningful_value(descriptions.get(f"event:{name}"))
                   else "")
                for name in stim_names
            )
            if stim_names else "  - <none>"
        )

        self.demographics_panel.setPlainText(
            "Demographics:\n" + "\n".join(demographic_lines)
        )
        self.data_quality_panel.setPlainText(
            f"Recording length (s): {duration_text}\n"
            f"Number of channels: {channels_text}"
        )
        self.stimulus_panel.setPlainText("Stimulus events:\n" + stim_text)

    def _refresh_labels(self, preferred_row: int = -1) -> None:
        recordings = getattr(self.dataset, "dataset", [])
        self.file_tree.blockSignals(True)
        self._populate_file_tree()
        self.file_tree.blockSignals(False)
        if recordings:
            row = max(preferred_row, 0)
            row = min(row, len(recordings) - 1)
            self._select_row(row)
            self._on_file_changed(row)
        else:
            self.rec = None
            self.data = None
            self.type_selector.blockSignals(True)
            self.type_selector.clear()
            self.type_selector.blockSignals(False)
            self._show_empty_plot()
            self._update_summary(-1)

    def _show_empty_plot(self) -> None:
        """Display a plain white plotting area when no recording is selected."""
        self.figure.clear()
        self.figure.patch.set_facecolor("white")
        self.ax_probe = self.figure.add_subplot(1, 2, 1)
        self.ax_ts = self.figure.add_subplot(1, 2, 2)
        self.ax_probe.set_position([0.02, 0.05, 0.22, 0.9])
        self.ax_ts.set_position([0.32, 0.12, 0.64, 0.8])
        for axes in (self.ax_probe, self.ax_ts):
            axes.set_facecolor("white")
            axes.set_axis_off()
        self.canvas.draw_idle()

    def _on_file_selection_changed(self) -> None:
        row = self._current_row()
        # Clicking a group/subject/session row is just navigation, so keep the
        # current plot instead of clearing it.
        if row < 0:
            return
        self._on_file_changed(row)

    def _on_file_changed(self, row: int) -> None:
        if row < 0 or row >= len(self.dataset.dataset):
            self._update_summary(-1)
            return
        self.rec = self.dataset.dataset[row]
        keys = list(self.rec.timeseries.keys())

        self.type_selector.blockSignals(True)
        self.type_selector.clear()
        self.type_selector.addItems(keys)
        for name in getattr(self.dataset, "statistics", {}):
            self.type_selector.addItem(f"Group: {name}", name)
        self.type_selector.blockSignals(False)

        if keys:
            self.type_selector.setCurrentIndex(0)
            self._draw(keys[0])
            self._update_summary(row, keys[0])
        else:
            self._clear_statistics_viewer()
            self._current_stats_obj = None
            self._right_stack.setCurrentIndex(0)
            self.figure.clear()
            self.canvas.draw_idle()
            self._update_summary(row, None)

    def _on_type_changed(self, key: str) -> None:
        if self.rec is not None and key:
            self._draw(key)
            self._update_summary(self._current_row(), key)

    # Right-clicks within this many pixels of a channel line toggle the channel.
    CHANNEL_CLICK_TOLERANCE_PX = 8.0

    def _on_click(self, event) -> None:
        if self._right_stack.currentIndex() != 0:
            return
        if event.button == 3 and event.inaxes is self.ax_ts:
            self._show_timecourse_menu()
            return
        if event.inaxes is not self.ax_probe:
            return
        if self._roi_geometry is not None or not self.mllines:
            if event.button == 3:
                self._show_probe_view_menu()
            return
        distances = self._channel_pixel_distances(event)
        clicked = int(np.argmin(distances))
        if event.button == 3 and distances[clicked] > self.CHANNEL_CLICK_TOLERANCE_PX:
            self._show_probe_view_menu()
            return
        if event.button == 3:   # right click adds to (or removes from) the selection
            if clicked in self.selected_channels:
                if len(self.selected_channels) > 1:
                    self.selected_channels.remove(clicked)
            else:
                self.selected_channels.append(clicked)
        else:
            self.selected_channels = [clicked]

        self._update_timecourse()
        self.canvas.draw_idle()

    def _channel_pixel_distances(self, event) -> np.ndarray:
        """Screen distance (pixels) from a mouse event to each channel line segment."""
        click = np.array([event.x, event.y], dtype=float)
        distances = []
        for line in self.mllines:
            xdata, ydata = line.get_data()
            ends = line.get_transform().transform(
                np.column_stack([np.asarray(xdata, float)[[0, -1]], np.asarray(ydata, float)[[0, -1]]])
            )
            segment = ends[1] - ends[0]
            length2 = float(segment @ segment)
            frac = 0.0 if length2 == 0 else float(np.clip((click - ends[0]) @ segment / length2, 0, 1))
            distances.append(float(np.linalg.norm(click - (ends[0] + frac * segment))))
        return np.asarray(distances)

    # -------------------------------------------------------- probe view menu

    def _probe_view_objects(self) -> list:
        """Objects (with geo2d/geo3d) whose probes the current view draws."""
        if self._right_stack.currentIndex() == 0:
            return [self.rec] if self.rec is not None else []
        stats = self._current_stats_obj
        if isinstance(stats, Connectivity):
            names = list(dict.fromkeys(stats.geo2d) | dict.fromkeys(stats.geo3d))
            return [SimpleNamespace(geo2d=stats.geo2d.get(name), geo3d=stats.geo3d.get(name))
                    for name in names]
        return [stats] if stats is not None else []

    def _probe_views_available(self) -> bool:
        """True when the shown probe(s) can be drawn both as a 10-20 view and in 2D."""
        objects = self._probe_view_objects()
        return bool(objects) and all(probe_views_available(obj) for obj in objects)

    def _build_probe_view_menu(self) -> QMenu:
        menu = QMenu(self)
        available = self._probe_views_available()
        group = QActionGroup(menu)
        group.setExclusive(True)
        for text, on_scalp in (("10-20 View", True), ("2D Probe View", False)):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(self.plot_on_scalp == on_scalp)
            action.setEnabled(available)
            action.setData(on_scalp)
            group.addAction(action)
            action.triggered.connect(
                lambda _checked=False, value=on_scalp: self._set_probe_view(value)
            )
        if not available:
            menu.addSeparator()
            note = menu.addAction("Requires both a 2D probe and a 3D probe with head landmarks")
            note.setEnabled(False)
        return menu

    def _show_probe_view_menu(self) -> None:
        """Context menu toggling the probe drawing between the 10-20 view and the 2D probe."""
        self._build_probe_view_menu().exec(QCursor.pos())

    def _build_timecourse_menu(self) -> QMenu:
        menu = QMenu(self)
        scale_action = menu.addAction("Keep global scale")
        scale_action.setCheckable(True)
        scale_action.setChecked(self._keep_global_scale)
        scale_action.toggled.connect(self._set_keep_global_scale)
        menu.addSeparator()

        data = self.data
        if data is not None and "channel" in data.dims:
            key = self.type_selector.currentText()
            available_subtypes = self._available_timecourse_subtypes(data)
            visible_subtypes = self._initialize_timecourse_subtypes(
                key, available_subtypes
            )
            for subtype in sorted(available_subtypes):
                action = menu.addAction(subtype or "Default")
                action.setCheckable(True)
                action.setChecked(subtype in visible_subtypes)
                action.toggled.connect(
                    lambda checked, value=subtype: self._set_subtype_visible(value, checked)
                )
        return menu

    def _show_timecourse_menu(self) -> None:
        self._build_timecourse_menu().exec(QCursor.pos())

    def _set_keep_global_scale(self, keep: bool) -> None:
        self._keep_global_scale = bool(keep)
        self._update_timecourse_ylim()
        self.canvas.draw_idle()

    def _set_subtype_visible(self, subtype: str, visible: bool) -> None:
        key = self.type_selector.currentText()
        enabled = self._visible_subtypes_by_key.setdefault(key, set())
        if visible:
            enabled.add(subtype)
        else:
            enabled.discard(subtype)
        self._update_timecourse()
        self.canvas.draw_idle()

    def _update_timecourse_ylim(self) -> None:
        if self._keep_global_scale:
            limits = self._global_y_limits
        else:
            finite = [
                np.asarray(line.get_ydata(), dtype=float)
                for line in self._ts_lines
            ]
            finite = [values[np.isfinite(values)] for values in finite]
            finite = [values for values in finite if values.size]
            limits = (
                (min(float(values.min()) for values in finite),
                 max(float(values.max()) for values in finite))
                if finite else None
            )
        if limits is not None:
            self.ax_ts.set_ylim(*limits)

    def _on_stats_click(self, event) -> None:
        if event.button == 3 and self._current_stats_obj is not None:
            self._show_probe_view_menu()

    def _set_probe_view(self, plot_on_scalp: bool) -> None:
        """Draw probes as the 10-20 view (True) or the 2D probe layout and redraw."""
        plot_on_scalp = bool(plot_on_scalp)
        if plot_on_scalp == self.plot_on_scalp:
            return
        self.plot_on_scalp = plot_on_scalp
        if self._right_stack.currentIndex() == 0:
            if self.rec is not None and self.type_selector.currentText():
                self._draw(self.type_selector.currentText())
        else:
            if self._statistics_viewer is not None:
                self._statistics_viewer._set_probe_view(plot_on_scalp)
            elif self._connectivity_viewer is not None:
                mode = "3d" if plot_on_scalp and self._connectivity_viewer.probe_3d_available else "2d"
                self._connectivity_viewer._set_map_mode(mode)
            else:
                self._redraw_stats_figure()
        self._set_status("Probe view: " + ("10-20" if plot_on_scalp else "2D probe") + ".")

    # ---------------------------------------------------------------- drawing

    def _channel_components(self, selchann):
        data = self.data
        if "wavelength" in data.dims:
            subtypes = [
                (value, f"{value}nm")
                for value in reversed(data.wavelength.values)
            ]
            dimension = "wavelength"
        elif "chromo" in data.dims:
            subtypes = [(value, str(value)) for value in data.chromo.values]
            dimension = "chromo"
        else:
            return [(data.sel(channel=selchann), "-", "")]

        styles = ("-", "--", ":", "-.")
        return [
            (
                data.sel(channel=selchann, **{dimension: value}),
                styles[index % len(styles)],
                label,
            )
            for index, (value, label) in enumerate(subtypes)
        ]

    def _available_timecourse_subtypes(self, data) -> set[str]:
        return {
            comp
            for _, _, comp in self._channel_components(to_string(data.channel[0]))
        }

    def _initialize_timecourse_subtypes(
        self, key: str, available_subtypes: set[str]
    ) -> set[str]:
        known_subtypes = self._known_subtypes_by_key.setdefault(key, set())
        visible_subtypes = self._visible_subtypes_by_key.setdefault(
            key, set(available_subtypes)
        )
        visible_subtypes.update(available_subtypes - known_subtypes)
        known_subtypes.update(available_subtypes)
        return visible_subtypes

    def _update_timecourse(self) -> None:
        data = self.data
        if data is None or not self.mllines:
            return

        key = self.type_selector.currentText()
        visible_subtypes = self._initialize_timecourse_subtypes(
            key, self._available_timecourse_subtypes(data)
        )

        for line in self._ts_lines:
            line.remove()
        self._ts_lines = []

        multi = len(self.selected_channels) > 1
        handles = []
        names = []
        for k, index in enumerate(self.selected_channels):
            selchann = to_string(data.channel[index])
            names.append(selchann)
            chancolor = (
                self._roi_colors[index] if self._roi_geometry is not None
                else linecolors[(k + 1) % len(linecolors)] if multi else None
            )
            for j, (series, style, comp) in enumerate(self._channel_components(selchann)):
                if comp not in visible_subtypes:
                    continue
                color = chancolor if multi or self._roi_geometry is not None else ("r" if j == 0 else "b")
                label = f"{selchann} {comp}" if multi or self._roi_geometry is not None else comp
                line, = self.ax_ts.plot(data.time, series, linestyle=style,
                                        color=color, label=label)
                self._ts_lines.append(line)
                handles.append(line)

        for line in self.mllines:
            line.set_color("k")
        if self._roi_geometry is not None:
            _color_roi_channels(
                self.mllines, self._roi_contributions, self.selected_channels,
                self._roi_colors,
            )
            for index, button in enumerate(self._roi_buttons):
                button.color = self._roi_colors[index] if index in self.selected_channels else "0.9"
                button.ax.set_facecolor(button.color)
                button.label.set_color("white" if index in self.selected_channels else "black")
        else:
            for k, index in enumerate(self.selected_channels):
                self.mllines[index].set_color(
                    linecolors[(k + 1) % len(linecolors)] if multi else "r"
                )

        for legend in self._ts_legends.values():
            if legend is not None:
                legend.remove()
        self._ts_legends["channels"] = (
            self.ax_ts.legend(handles=handles, loc="upper right", fontsize=8)
            if handles else None
        )
        if self._stim_handles:
            self._ts_legends["stim"] = self.ax_ts.legend(
                handles=self._stim_handles, loc="lower right"
            )
            if self._ts_legends["channels"] is not None:
                self.ax_ts.add_artist(self._ts_legends["channels"])

        if multi:
            kind = "regions" if self._roi_geometry is not None else "channels"
            self.ax_ts.set_title(f"{len(names)} {kind}: " + ", ".join(names), fontsize=9)
        else:
            self.ax_ts.set_title(names[0] if names else "")
        self._update_timecourse_ylim()

    def _draw(self, key: str, show_stim: bool = True) -> None:
        rec = self.rec
        group_name = self.type_selector.currentData()
        if group_name is not None and key == self.type_selector.currentText():
            self.data = self.dataset.statistics[group_name]
            self._draw_stats(self.data)
            return
        self.data = rec[key]
        data = self.data

        # Dispatch to the statistics viewer when the data object is a Statistics instance.
        if isinstance(data, (Statistics, Connectivity)):
            self._draw_stats(data, input_name=key)
            return

        # Switch to timeseries page
        self._clear_statistics_viewer()
        self._current_stats_obj = None
        self._right_stack.setCurrentIndex(0)

        for button in self._roi_buttons:
            button.disconnect_events()
        self._roi_buttons = []
        self._global_y_limits = None
        self.figure.clear()
        self.ax_probe = self.figure.add_subplot(1, 2, 1)
        self.ax_ts = self.figure.add_subplot(1, 2, 2)
        self.ax_probe.set_position([0.02, 0.05, 0.22, 0.9])
        self.ax_ts.set_position([0.32, 0.12, 0.64, 0.8])
        self._roi_geometry = get_geo_roi(rec, data)
        self.mllines = draw_probe(
            rec, data, self.ax_probe, plot_on_scalp=self.plot_on_scalp
        )

        if not self.mllines:
            self.canvas.draw_idle()
            return

        self.selected_channels = [0]
        self._ts_lines = []
        self._stim_handles = []
        self._ts_legends = {"channels": None, "stim": None}

        if self._roi_geometry is not None:
            self._roi_colors = [
                _ROI_COLORS[self._roi_geometry.region_names.index(name) % len(_ROI_COLORS)]
                for name in data.channel.values
            ]
            self._roi_contributions = _roi_channel_contributions(
                self._roi_geometry, data.channel.values, _roi_probe_data(rec, data)
            )
            self.ax_probe.set_position([0.02, 0.3, 0.22, 0.6])
            self._roi_buttons = _roi_label_buttons(
                self.figure, self.ax_probe, data.channel.values, self._roi_colors,
                self._toggle_roi,
            )

        values = data.to_numpy()
        finite = values[np.isfinite(values)]
        if not finite.size:
            self._global_y_limits = None
            self.ax_ts.text(0.5, 0.5, "No valid samples", ha="center", transform=self.ax_ts.transAxes)
            self._set_status(f"No valid samples in {key}.")
            self.canvas.draw_idle()
            return
        vmin, vmax = float(finite.min()), float(finite.max())
        self._global_y_limits = (vmin, vmax)

        stim = getattr(rec, "stim", None)
        if show_stim and stim is not None and len(stim) > 0:
            cond_names = np.unique(stim["trial_type"].to_numpy())
            for _, row in stim.iterrows():
                thiscolor = linecolors[np.argwhere(row["trial_type"] == cond_names)[0]][0]
                rectangle = patches.Rectangle(
                    (row["onset"], vmin), row["duration"], vmax - vmin,
                    facecolor=thiscolor, edgecolor=thiscolor, linewidth=2, alpha=0.1)
                self.ax_ts.add_patch(rectangle)

            for index in range(cond_names.shape[0]):
                l, = self.ax_ts.plot([data.time[0], data.time[0]], [vmin, vmin],
                                     color=linecolors[index], label=cond_names[index])
                self._stim_handles.append(l)

        self._update_timecourse()

        self.ax_ts.set_xlabel("time / s")
        self.ax_ts.set_ylabel(f"{key} / a.u.")
        self.ax_ts.set_xlim(float(data.time.min()), float(data.time.max()))

        self.canvas.draw_idle()

    def _toggle_roi(self, index: int) -> None:
        """Toggle an ROI using shared inline colors; covered by GUI ROI tests."""
        if index in self.selected_channels:
            if len(self.selected_channels) > 1:
                self.selected_channels.remove(index)
        else:
            self.selected_channels.append(index)
        self._update_timecourse()
        self.canvas.draw_idle()

    # ------------------------------------------------------------ statistics view

    def _clear_statistics_viewer(self) -> None:
        viewers = (
            ("_statistics_viewer", self._statistics_viewer),
            ("_connectivity_viewer", self._connectivity_viewer),
        )
        for attribute, viewer in viewers:
            if viewer is None:
                continue
            setattr(self, attribute, None)
            if isinstance(viewer, StatisticsViewer):
                viewer.probeViewChanged.disconnect(self._set_probe_view)
            self._statistics_layout.removeWidget(viewer)
            viewer.close()
            viewer.deleteLater()

    def _draw_stats(self, stats: Statistics | Connectivity, input_name=None) -> None:
        """Embed the shared statistics or connectivity viewer for the selected result."""
        self._clear_statistics_viewer()
        self._current_stats_obj = stats
        if isinstance(stats, Statistics):
            self._current_stats_df = None
            viewer = StatisticsViewer(stats, parent=self._statistics_page, plot_on_scalp=self.plot_on_scalp)
            viewer.setWindowFlags(Qt.Widget)
            viewer.probeViewChanged.connect(self._set_probe_view)
            self._statistics_layout.addWidget(viewer)
            self._statistics_viewer = viewer
            self._right_stack.setCurrentWidget(self._statistics_page)
            self._set_status("Statistics rendered.")
            return

        if isinstance(stats, Connectivity):
            self._current_stats_df = None
            input_name = self._connectivity_input_name(stats, input_name)
            viewer = ConnectivityViewer(
                stats, data=self.dataset, input_name=input_name,
                parent=self._statistics_page, plot_on_scalp=self.plot_on_scalp,
            )
            viewer.setWindowFlags(Qt.Widget)
            self._statistics_layout.addWidget(viewer)
            self._connectivity_viewer = viewer
            self._right_stack.setCurrentWidget(self._statistics_page)
            self._set_status("Connectivity results rendered.")
            return

        self._right_stack.setCurrentIndex(1)
        self._set_status("Rendering statistics…")

        self._filter_vartype_combo.blockSignals(True)
        self._filter_vartype_combo.clear()
        self._filter_vartype_combo.addItems(["r", "z", "t"])
        self._filter_vartype_combo.blockSignals(False)

        # Reset filters when loading new stats data
        self._stats_condition_filter = None
        self._stats_type_filter = None
        self._filter_condition_btn.setText("All")
        self._filter_type_btn.setText("All")
        self._filter_p_spin.blockSignals(True)
        self._filter_q_spin.blockSignals(True)
        self._filter_p_spin.setValue(1.0)
        self._filter_q_spin.setValue(1.0)
        self._filter_p_spin.blockSignals(False)
        self._filter_q_spin.blockSignals(False)

        # --- table (load full unfiltered data first) --------------------------
        try:
            df = stats.table().reset_index(drop=True)
            df = df.rename(columns={"Pvalue": "P-values", "Qvalue": "Q-values"})
            df["Type"] = self._connectivity_type_labels(df)
            self._current_stats_df = df
            self._populate_stats_model(df)
            self._export_stats_button.setEnabled(True)
            self._export_stats_filtered_button.setEnabled(True)
        except Exception as exc:
            self._current_stats_df = None
            self._stats_model.clear()
            self._stats_model.setHorizontalHeaderLabels(["Error"])
            self._stats_model.appendRow([QStandardItem(str(exc))])
            self._export_stats_button.setEnabled(False)
            self._export_stats_filtered_button.setEnabled(False)

        # --- figure (no filter active yet, draw all) -------------------------
        self._apply_stats_filter()
        self._set_status("Statistics rendered.")

    def _connectivity_input_name(self, connectivity: Connectivity, result_name=None) -> str:
        """Find the pipeline input series matching the displayed connectivity channels."""
        recordings = list(getattr(self.dataset, "dataset", []))
        if not recordings:
            return "conc"
        recording = recordings[0]
        if result_name and not str(result_name).startswith("Group:"):
            producer = next(
                (
                    module for module in self._pipeline_modules
                    if getattr(module, "outputName", None) == result_name
                ),
                None,
            )
            configured_input = getattr(producer, "inputName", None)
            if configured_input and configured_input != "last":
                if configured_input in recording.timeseries:
                    return configured_input
        channels = set(connectivity.coef.get("Channel_to", pd.Series(dtype=str)).astype(str))
        channels.update(connectivity.coef.get("Channel_from", pd.Series(dtype=str)).astype(str))
        best_name, best_score = "conc", 0
        for name, series in recording.timeseries.items():
            if name == result_name or not hasattr(series, "coords") or "channel" not in series.coords:
                continue
            labels = set(np.asarray(series.channel.values).astype(str))
            score = len(channels & labels)
            if score > best_score or (score == best_score and name == "conc"):
                best_name, best_score = name, score
        return best_name

    @staticmethod
    def _connectivity_type_labels(df):
        to_type, from_type = df["Type_to"].astype(str), df["Type_from"].astype(str)
        return to_type.where(to_type == from_type, from_type + " -> " + to_type)

    def _redraw_connectivity_figure(self, connectivity: Connectivity) -> None:
        shown = np.zeros(len(connectivity.coef), dtype=bool)
        for row in range(self._stats_proxy.rowCount()):
            source_row = self._stats_proxy.mapToSource(self._stats_proxy.index(row, 0)).row()
            shown[source_row] = True
        plot_data = copy.copy(connectivity)
        plot_data.coef = connectivity.coef.copy().reset_index(drop=True)
        # Mask significance in this display-only copy, retaining coefficients and original results.
        plot_data.coef["Pvalue"] = plot_data.coef["Pvalue"].where(shown, 1.0)
        if self._stats_type_filter is not None:
            labels = self._connectivity_type_labels(plot_data.coef)
            plot_data.coef = plot_data.coef.loc[labels.isin(self._stats_type_filter)]
        conditions = (sorted(self._stats_condition_filter)
                      if self._stats_condition_filter is not None else None)
        if plot_data.coef.empty or conditions == []:
            self._stats_figure.clear()
            ax = self._stats_figure.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, "No connectivity results match the selected conditions/types.",
                    ha="center", va="center", wrap=True)
            ax.axis("off")
            self._stats_canvas.draw_idle()
            return
        plot_data.coef = plot_data.coef.reset_index(drop=True)
        try:
            fig = plot_data.show(
                type=self._filter_vartype_combo.currentText(),
                threshold_type="p", thres=1.0,
                show_cross_types=bool(
                    (plot_data.coef.Type_to != plot_data.coef.Type_from).any()
                ),
                condnames=conditions,
                plot_on_scalp=self.plot_on_scalp,
            )
            self._embed_result_figure(fig if fig is not None else plt.gcf())
        except Exception as exc:
            self._stats_figure.clear()
            ax = self._stats_figure.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, f"Error rendering connectivity:\n{exc}",
                    ha="center", va="center", wrap=True)
            ax.axis("off")
            self._stats_canvas.draw_idle()

    def _embed_result_figure(self, figure) -> None:
        self._stats_figure.clear()
        figure.canvas.draw()
        buf = io.BytesIO()
        figure.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        plt.close(figure)
        img = mpimg.imread(buf)
        ax = self._stats_figure.add_subplot(1, 1, 1)
        ax.imshow(img)
        ax.axis("off")
        self._stats_canvas.draw_idle()

    def _redraw_stats_figure(self) -> None:
        """Re-render the legacy connectivity figure using its filters."""
        stats = self._current_stats_obj
        if isinstance(stats, Connectivity):
            self._redraw_connectivity_figure(stats)

    def _populate_stats_model(self, df) -> None:
        """Load DataFrame into QStandardItemModel; numeric columns use float user-data for sorting."""
        self._stats_model.clear()
        self._stats_model.setHorizontalHeaderLabels(list(df.columns))
        cols = list(df.columns)
        for _r_idx, row in df.iterrows():
            items = []
            for col in cols:
                val = row[col]
                if isinstance(val, float):
                    item = QStandardItem()
                    item.setData(f"{val:.4g}", Qt.DisplayRole)
                    item.setData(float(val), Qt.UserRole)
                else:
                    item = QStandardItem(str(val))
                    item.setData(str(val), Qt.UserRole)
                item.setEditable(False)
                items.append(item)
            self._stats_model.appendRow(items)

        col_map = {c.lower(): i for i, c in enumerate(cols)}
        self._stats_proxy.set_column_indices(
            condition_col=col_map.get("condition", -1),
            type_col=col_map.get("type", -1),
            p_col=col_map.get("p-values", col_map.get("p-value", -1)),
            q_col=col_map.get("q-values", col_map.get("q-value", -1)),
        )
        self._stats_table_view.sortByColumn(0, Qt.AscendingOrder)

    def _recompute_q_for_filtered(self) -> None:
        """When Global FDR is OFF (local) or Condition/Type filters are active with global FDR ON,
        recompute Q-values on the reduced set of rows and update the model."""
        if self._current_stats_df is None:
            return
        df = self._current_stats_df.copy()
        if "P-values" not in df.columns or "Q-values" not in df.columns:
            return

        # Determine which rows are in the filtered set (Condition + Type mask only,
        # not the p/q threshold — that comes after)
        cond_mask = pd.Series([True] * len(df), index=df.index)
        type_mask = pd.Series([True] * len(df), index=df.index)
        if self._stats_condition_filter is not None and "Condition" in df.columns:
            cond_mask = df["Condition"].astype(str).isin(self._stats_condition_filter)
        if self._stats_type_filter is not None and "Type" in df.columns:
            type_mask = df["Type"].astype(str).isin(self._stats_type_filter)
        subset_mask = cond_mask & type_mask

        q_new = df["Q-values"].values.copy()  # default: keep original q

        global_fdr = self._global_fdr_checkbox.isChecked()
        if isinstance(self._current_stats_obj, Connectivity):
            subset = df.loc[subset_mask & df["P-values"].notna()]
            groups = ([subset] if global_fdr else
                      [group for _, group in subset.groupby(["Condition", "Type"])])
            for group in groups:
                if not group.empty:
                    q_new[df.index.get_indexer(group.index)] = multipletests(
                        group["P-values"].values, method="fdr_bh"
                    )[1]
        elif not global_fdr or subset_mask.sum() < len(df):
            # Recompute Q only on the subset
            p_sub = df.loc[subset_mask, "P-values"].values
            if len(p_sub) > 1:
                _, q_sub, _, _ = multipletests(p_sub, alpha=0.05, method='fdr_bh')
            elif len(p_sub) == 1:
                q_sub = p_sub.copy()
            else:
                return
            q_new[subset_mask.values] = q_sub

        # Update the Q-values column in the model
        cols = list(self._current_stats_df.columns)
        if "Q-values" not in cols:
            return
        q_col_idx = cols.index("Q-values")
        for row_idx in range(self._stats_model.rowCount()):
            item = self._stats_model.item(row_idx, q_col_idx)
            if item is None:
                continue
            q_val = q_new[row_idx]
            item.setData(f"{q_val:.4g}", Qt.DisplayRole)
            item.setData(float(q_val), Qt.UserRole)

    def _apply_stats_filter(self) -> None:
        """Push current filter state into the proxy, recompute Q if needed, refresh figure."""
        # Recompute Q-values based on current Condition/Type filter
        self._recompute_q_for_filtered()

        self._stats_proxy.set_filters(
            condition_filter=self._stats_condition_filter,
            type_filter=self._stats_type_filter,
            p_threshold=self._filter_p_spin.value(),
            q_threshold=self._filter_q_spin.value(),
        )
        self._stats_proxy.invalidateFilter()
        self._redraw_stats_figure()

    def _on_global_fdr_changed(self) -> None:
        """Recompute Q-values and redraw when global FDR checkbox changes."""
        self._apply_stats_filter()

    def _pick_condition_filter(self) -> None:
        """Open a checkbox dialog to select visible Condition values."""
        if self._current_stats_df is None:
            return
        col = "Condition"
        if col not in self._current_stats_df.columns:
            return
        unique_vals = sorted(self._current_stats_df[col].astype(str).unique().tolist())
        selected = _pick_values_dialog(self, "Filter by Condition", unique_vals,
                                       current=self._stats_condition_filter)
        if selected is None:
            return  # cancelled
        self._stats_condition_filter = None if selected == set(unique_vals) else selected
        label = "All" if self._stats_condition_filter is None else f"{len(self._stats_condition_filter)} sel."
        self._filter_condition_btn.setText(label)
        self._apply_stats_filter()

    def _pick_type_filter(self) -> None:
        """Open a checkbox dialog to select visible Type values."""
        if self._current_stats_df is None:
            return
        col = "Type"
        if col not in self._current_stats_df.columns:
            return
        unique_vals = sorted(self._current_stats_df[col].astype(str).unique().tolist())
        selected = _pick_values_dialog(self, "Filter by Type", unique_vals,
                                       current=self._stats_type_filter)
        if selected is None:
            return  # cancelled
        self._stats_type_filter = None if selected == set(unique_vals) else selected
        label = "All" if self._stats_type_filter is None else f"{len(self._stats_type_filter)} sel."
        self._filter_type_btn.setText(label)
        self._apply_stats_filter()

    def _reset_stats_filters(self) -> None:
        """Reset all filters to their defaults."""
        self._stats_condition_filter = None
        self._stats_type_filter = None
        self._filter_condition_btn.setText("All")
        self._filter_type_btn.setText("All")
        self._filter_p_spin.blockSignals(True)
        self._filter_q_spin.blockSignals(True)
        self._filter_p_spin.setValue(1.0)
        self._filter_q_spin.setValue(1.0)
        self._filter_p_spin.blockSignals(False)
        self._filter_q_spin.blockSignals(False)
        self._apply_stats_filter()

    def _stats_table_context_menu(self, pos) -> None:
        """Right-click context menu on the stats table."""
        menu = QMenu(self)
        menu.addAction("Reset All Filters", self._reset_stats_filters)
        menu.exec(self._stats_table_view.viewport().mapToGlobal(pos))

    def _get_filtered_df(self):
        """Return a DataFrame containing only the currently visible (filtered) rows."""
        if self._current_stats_df is None:
            return None
        proxy = self._stats_proxy
        source = self._stats_model
        cols = [source.horizontalHeaderItem(c).text()
                for c in range(source.columnCount())]
        rows = []
        for proxy_row in range(proxy.rowCount()):
            source_row = proxy.mapToSource(proxy.index(proxy_row, 0)).row()
            row_data = {}
            for c_idx, col in enumerate(cols):
                item = source.item(source_row, c_idx)
                row_data[col] = item.data(Qt.UserRole) if item else None
            rows.append(row_data)
        return pd.DataFrame(rows, columns=cols)

    def _export_stats_table(self, filtered_only: bool = False) -> None:
        """Prompt for a file path and write the stats table to Excel or CSV."""
        if self._current_stats_df is None:
            QMessageBox.information(self, "Export Table", "No statistics table to export.")
            return
        df = self._get_filtered_df() if filtered_only else self._current_stats_df
        if df is None or len(df) == 0:
            QMessageBox.information(self, "Export Table", "No rows to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Statistics Table", "",
            "Excel Workbook (*.xlsx);;CSV (*.csv);;All Files (*)"
        )
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                df.to_csv(path, index=False)
            else:
                if not path.lower().endswith(".xlsx"):
                    path += ".xlsx"
                df.to_excel(path, index=False)
            self._set_status(f"Statistics table exported to {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Table", f"Export failed:\n{exc}")
            self._set_status("Statistics table export failed.")


# Windows opened from a notebook must be kept alive; Python would otherwise
# garbage-collect them as soon as the call returns.
_OPEN_WINDOWS: List["NIRSviewIRWindow"] = []


def _release_window(window) -> None:
    """Drop the reference kept for notebook windows once Qt has destroyed it."""
    if window in _OPEN_WINDOWS:
        _OPEN_WINDOWS.remove(window)


def _active_ipython():
    """Return the running IPython shell, or None outside IPython."""
    try:
        from IPython import get_ipython
    except ImportError:
        return None
    return get_ipython()


def NIRSviewIR(
    dataset: Any = None,
    block: Optional[bool] = False,
    plot_on_scalp: bool = True,
) -> "NIRSviewIRWindow":
    """Open the interactive browser, optionally initialized with a DataSet.

    The window lets users review recordings, analysis results, and dataset
    metadata. If ``dataset`` is omitted, an empty session opens and data can be
    loaded from the File menu. The default returns the window immediately,
    which is convenient in a notebook; ``block=True`` waits until the window
    closes when launching from a standalone script. ``plot_on_scalp`` controls
    the probe display.
    ROI time courses have region-selection buttons. ROI statistics show beta/SE
    bars with fixed color keys; select ``Group: <name>`` for dataset-level results.

    Notebook examples: ``examples/06_Example_GUI_use.ipynb`` and
    ``examples/11_Loading_CedalionExampleData.ipynb`` and
    ``examples/15_ROI_Analysis.ipynb``.
    Direct callers: notebook users; ``NIRSviewIRWindow._edit_stimulus_timing``,
    ``NIRSviewIRWindow._open_data_quality_manager``, and
    ``NIRSviewIRWindow._open_data_masking_manager`` open related tools.
    Direct dependencies: :class:`NIRSviewIRWindow` and
    :func:`_active_ipython` for notebook integration.
    Tests: ``tests/test_nirsviewir_gui.py``.
    """
    app = QApplication.instance() or QApplication(sys.argv or ["NIRSviewIR"])
    shell = _active_ipython()
    if block is None:
        block = shell is None

    window = NIRSviewIRWindow(dataset, plot_on_scalp=plot_on_scalp)
    # Without WA_DeleteOnClose the window (and the Qt event-loop hook installed
    # below) would outlive the notebook cell and block kernel shutdown.
    window.setAttribute(Qt.WA_DeleteOnClose, True)
    _OPEN_WINDOWS.append(window)
    window.destroyed.connect(lambda *_: _release_window(window))
    window.show()
    window.raise_()
    window.activateWindow()

    if not block and shell is not None and shell.active_eventloop != "qt":
        try:
            shell.enable_gui("qt")
        except Exception:
            block = True   # kernel cannot host the Qt loop; fall back to blocking

    # Keep the shared Qt application alive for integrated IPython use, but let
    # a normal blocking command-line launch exit when its last window closes.
    if block:
        app.setQuitOnLastWindowClosed(True)
    elif shell is not None:
        app.setQuitOnLastWindowClosed(False)

    if block:
        app.exec()

    return window


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Browse the recordings of a pyBrainAnalyzIR DataSet."
    )
    parser.add_argument("dataset", help="path to a pickled pyBrainAnalyzIR DataSet (.pkl)")
    args = parser.parse_args(argv)

    # Unpickling executes code from the file; only load files you trust.
    with open(args.dataset, "rb") as fid:
        dataset = pickle.load(fid)

    if not hasattr(dataset, "dataset"):
        parser.error(f"{args.dataset} does not contain a DataSet object")

    NIRSviewIR(dataset, block=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
