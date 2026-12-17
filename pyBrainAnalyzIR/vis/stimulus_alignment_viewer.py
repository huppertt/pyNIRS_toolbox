"""Window that overlays stimulus marks from many recordings after alignment.

The top plot is a raster (one row per file, one colour per event type). The
bottom plot is the mark density per event type averaged over files, so
clusters show where marks are expected and gaps reveal missing marks.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QHeaderView,
    QInputDialog,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pyBrainAnalyzIR.utils import stimulus_alignment as sa
from pyBrainAnalyzIR.utils import stimulus_rules


class EventTemplateDialog(QDialog):
    """Edit a task's template without changing it until the dialog is accepted."""

    def __init__(self, rows: list[tuple[str, str, str]], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Event alignment template")
        self.resize(600, 400)
        layout = QVBoxLayout(self)
        instructions = QLabel(
            "Enter one or more onsets per row, e.g. [30 60 90]. "
            "Duration must be a single nonnegative number (seconds).", self,
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Name", "Onset (s)", "Duration (s)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)
        for values in rows or [("", "", "")]:
            self.add_row(values)
        buttons = QHBoxLayout()
        add_button = QPushButton("Add row", self)
        add_button.clicked.connect(lambda: self.add_row())  # pylint: disable=unnecessary-lambda
        buttons.addWidget(add_button)
        remove_button = QPushButton("Remove selected rows", self)
        remove_button.clicked.connect(self.remove_rows)
        buttons.addWidget(remove_button)
        buttons.addStretch()
        layout.addLayout(buttons)
        self.error_label = QLabel(self)
        self.error_label.setStyleSheet("color: #b00020;")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)
        dialog_buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self,
        )
        dialog_buttons.accepted.connect(self.accept)
        dialog_buttons.rejected.connect(self.reject)
        layout.addWidget(dialog_buttons)
        self.events: list[sa.TemplateEvent] = []

    def add_row(self, values: tuple[str, str, str] = ("", "", "")) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, value in enumerate(values):
            self.table.setItem(row, column, QTableWidgetItem(value))

    def remove_rows(self) -> None:
        for row in sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)

    def rows(self) -> list[tuple[str, str, str]]:
        return [
            (self.table.item(row, 0).text(), self.table.item(row, 1).text(),
             self.table.item(row, 2).text())
            for row in range(self.table.rowCount())
        ]

    def accept(self) -> None:
        try:
            self.events = sa.parse_template_rows(self.rows())
        except ValueError as exc:
            self.error_label.setText(str(exc))
            return
        super().accept()


class StimulusAlignmentWindow(QDialog):
    """Visualise event marks of recordings (``(label, events)`` pairs) after alignment."""

    alignment_marks_changed = Signal()

    def __init__(
        self, recordings: list[tuple[str, Any]], task: str = "", parent=None,
        *, rule_mode: bool = False, pipeline_results: list[stimulus_rules.Result] | None = None,
        alignment_marks: dict[str, dict[str, float]] | None = None,
        recording_ids: list[str] | None = None,
        allow_alignment_marks: bool = True,
        group_mode: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Event mark alignment - {task}" if task else "Event mark alignment")
        screen = self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            scale = min(1.0, available.width() * 0.95 / 1100, available.height() * 0.95 / 720)
        else:
            scale = 1.0
        self.resize(round(1100 * scale), round(720 * scale))
        self.marks = [sa.marks_from_events(label, events) for label, events in recordings]
        self.aligned: list[sa.AlignedMarks] = []
        self.template_rows: list[tuple[str, str, str]] = []
        self.template_events: list[sa.TemplateEvent] = []
        self.pipeline_results = pipeline_results
        self.allow_alignment_marks = allow_alignment_marks
        self.group_mode = group_mode
        self.rule_mode = rule_mode
        self.group_mark_times: dict[str, float] = {}
        self.alignment_marks = alignment_marks if alignment_marks is not None else {}
        self.recording_ids = recording_ids if recording_ids is not None else [
            label for label, _ in recordings
        ]
        if len(self.recording_ids) != len(recordings) or len(set(self.recording_ids)) != len(recordings):
            raise ValueError("Alignment marks require a unique identifier for each recording.")
        types = sorted({str(name) for m in self.marks for name in m.names})

        controls = QWidget(self)
        form = QFormLayout(controls)
        task_row = QHBoxLayout()
        task_row.addWidget(QLabel(task or "(all)", controls))
        self.template_button = QPushButton("Edit template...", controls)
        self.template_button.clicked.connect(self.edit_template)
        task_row.addWidget(self.template_button)
        form.addRow("Task:", task_row)
        form.addRow("Files:", QLabel(str(len(self.marks)), controls))
        self.method_combo = QComboBox(controls)
        for key, label in sa.ALIGNMENT_METHODS.items():
            self.method_combo.addItem(label, key)
        if pipeline_results is not None:
            if len(pipeline_results) != len(recordings):
                raise ValueError("Pipeline results must match the recordings.")
            self.method_combo.addItem("Rule pipeline alignment", "pipeline")
        self.method_combo.model().item(self.method_combo.findData("template")).setEnabled(False)
        self.method_combo.setCurrentIndex(
            self.method_combo.findData(
                "pipeline" if pipeline_results is not None and not group_mode else "first"
            )
        )
        form.addRow("Align by:", self.method_combo)
        self.bandwidth_spin = QDoubleSpinBox(controls)
        self.bandwidth_spin.setRange(0.05, 60.0)
        self.bandwidth_spin.setSingleStep(0.25)
        self.bandwidth_spin.setValue(1.0)
        self.bandwidth_spin.setSuffix(" s")
        self.bandwidth_spin.setToolTip(
            "Gaussian width used for the density map and cross-correlation."
        )
        form.addRow("Kernel width:", self.bandwidth_spin)
        self.types_table = QTableWidget(len(types), 3, controls)
        self.types_table.setHorizontalHeaderLabels(
            ["Event type", "Include in alignment", "Show events"]
        )
        self.types_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.types_table.verticalHeader().setVisible(False)
        self.types_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.types_table.setToolTip(
            "Choose event types independently for alignment and display."
        )
        for row, name in enumerate(types):
            self.types_table.setItem(row, 0, QTableWidgetItem(name))
            for column in (1, 2):
                item = QTableWidgetItem()
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                self.types_table.setItem(row, column, item)
        form.addRow("Event types:", self.types_table)
        self.offsets_table = QTableWidget(0, 4, controls)
        self.offsets_table.setHorizontalHeaderLabels(["File", "Marks", "Offset (s)", "Scale"])
        self.offsets_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.offsets_table.verticalHeader().setVisible(False)
        form.addRow(self.offsets_table)

        self.figure = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect("button_press_event", self._plot_context_menu)
        splitter = QSplitter(Qt.Horizontal, self)
        splitter.addWidget(controls)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 780])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)
        row = QHBoxLayout()
        self.status_label = QLabel(self)
        row.addWidget(self.status_label, 1)
        if rule_mode:
            add_rule_button = QPushButton(
                "Save alignment group" if group_mode else "Add alignment rule", self,
            )
            add_rule_button.setToolTip(
                "Save the alignment and named marks as replayable rules. Cross-correlation "
                "uses a frozen template; delete and recreate its rule to rebuild it."
            )
            add_rule_button.clicked.connect(self.accept)
            row.addWidget(add_rule_button)
        layout.addLayout(row)

        self.method_combo.currentIndexChanged.connect(self.update_plot)
        self.bandwidth_spin.valueChanged.connect(self.update_plot)
        self.types_table.itemChanged.connect(self.update_plot)
        self.update_plot()
        if group_mode:
            self.setWindowModality(Qt.WindowModal)

    def selected_types(self, column: int) -> list[str]:
        return [
            self.types_table.item(row, 0).text()
            for row in range(self.types_table.rowCount())
            if self.types_table.item(row, column).checkState() == Qt.Checked
        ]

    def edit_template(self) -> None:
        dialog = EventTemplateDialog(self.template_rows, self)
        if dialog.exec() != QDialog.Accepted:
            return
        self.template_rows = dialog.rows()
        self.template_events = dialog.events
        index = self.method_combo.findData("template")
        if not self.template_events and self.method_combo.currentData() == "template":
            self.method_combo.setCurrentIndex(self.method_combo.findData("first"))
        self.method_combo.model().item(index).setEnabled(bool(self.template_events))
        if self.template_events:
            if self.method_combo.currentIndex() == index:
                self.update_plot()
            else:
                self.method_combo.setCurrentIndex(index)

    def alignment_rule(self) -> stimulus_rules.AlignmentRule:
        method = self.method_combo.currentData()
        if method == "pipeline":
            raise ValueError("Choose an alignment method to save, rather than the pipeline preview.")
        template = tuple(self.template_events)
        references: dict[str, sa.AlignmentReference] = {}
        if method == "xcorr":
            frozen = []
            for marks, item in zip(self.marks, self.aligned):
                selected = np.isin(marks.names, self.selected_types(1))
                source = sa.MarkSet(marks.label, marks.onsets[selected], marks.names[selected])
                if not source.onsets.size:
                    continue
                signature = sa.mark_signature(source)
                references[signature] = sa.AlignmentReference(signature, item.offset, item.scale)
                frozen.extend(
                    sa.TemplateEvent(str(name), float((time - item.offset) / item.scale), 0.0)
                    for time, name in zip(source.onsets, source.names)
                )
            if not frozen:
                raise ValueError("Select event marks before saving a correlation alignment.")
            template = tuple(sorted(frozen, key=lambda event: (event.onset, event.name)))
        return stimulus_rules.AlignmentRule(
            method=method,
            event_types=tuple(self.selected_types(1)),
            bandwidth=self.bandwidth_spin.value(),
            template=template, references=tuple(references.values()), absolute=True,
        )

    def alignment_group_rules(self) -> list[stimulus_rules.StimulusRule]:
        return [
            self.alignment_rule(),
            *(stimulus_rules.AlignmentMarkRule(name, time)
              for name, time in self.group_mark_times.items()),
        ]

    def accept(self) -> None:
        if self.rule_mode:
            try:
                stimulus_rules.apply_groups(
                    [], [stimulus_rules.RuleGroup(
                        rules=self.alignment_group_rules() if self.group_mode else [self.alignment_rule()],
                        kind="alignment",
                    )],
                )
            except ValueError as exc:
                QMessageBox.warning(self, "Alignment group", str(exc))
                return
        super().accept()

    def add_alignment_mark(self, name: str, time: float) -> None:
        if not self.allow_alignment_marks:
            raise ValueError("Use the task's alignment group window to add alignment marks.")
        name = name.strip()
        if not name or name in self.alignment_marks:
            raise ValueError("Enter a nonempty, unique alignment mark name.")
        if not np.isfinite(time):
            raise ValueError("Alignment mark time must be finite.")
        positions = {
            key: float(time * item.scale + item.offset)
            for key, item in zip(self.recording_ids, self.aligned)
        }
        if not positions:
            raise ValueError("There are no recordings to mark.")
        self.alignment_marks[name] = positions
        if self.group_mode:
            self.group_mark_times[name] = float(time)
        self.alignment_marks_changed.emit()
        self.update_plot()

    def rename_alignment_mark(self, name: str, new_name: str) -> None:
        if name in stimulus_rules.SCAN_BOUNDARY_MARKS:
            raise ValueError("Automatic scan boundary marks cannot be renamed.")
        if self.group_mode and name not in self.group_mark_times:
            raise ValueError("Rename this mark in its original alignment group's rule list.")
        new_name = new_name.strip()
        if not new_name or (new_name != name and new_name in self.alignment_marks):
            raise ValueError("Enter a nonempty, unique alignment mark name.")
        if name != new_name:
            self.alignment_marks[new_name] = self.alignment_marks.pop(name)
            if name in self.group_mark_times:
                self.group_mark_times[new_name] = self.group_mark_times.pop(name)
            # Consumers update references before receiving the general change signal.
            self.alignment_mark_renamed.emit(name, new_name)
            self.alignment_marks_changed.emit()
            self.update_plot()

    alignment_mark_renamed = Signal(str, str)

    def remove_alignment_mark(self, name: str) -> None:
        if name in stimulus_rules.SCAN_BOUNDARY_MARKS:
            raise ValueError("Automatic scan boundary marks cannot be removed.")
        if self.group_mode and name not in self.group_mark_times:
            raise ValueError("Remove this mark from its original alignment group's rule list.")
        del self.alignment_marks[name]
        self.group_mark_times.pop(name, None)
        self.alignment_marks_changed.emit()
        self.update_plot()

    def _prompt_alignment_mark(self, name: str | None = None, time: float = 0.0) -> None:
        text, accepted = QInputDialog.getText(
            self, "Rename alignment mark" if name is not None else "Add alignment mark",
            "Alignment mark name:", text=name or "",
        )
        if not accepted:
            return
        try:
            if name is None:
                self.add_alignment_mark(text, time)
            else:
                self.rename_alignment_mark(name, text)
        except ValueError as exc:
            QMessageBox.warning(self, "Alignment mark", str(exc))

    def _alignment_marks_menu(self, time: float) -> QMenu:
        menu = QMenu(self)
        add = menu.addAction("Add alignment mark", lambda: self._prompt_alignment_mark(time=time))
        add.setEnabled(self.allow_alignment_marks)
        if not self.allow_alignment_marks:
            add.setToolTip("Select a specific task in Edit Stimulus/Events to define alignment marks.")
            menu.setToolTipsVisible(True)
        if self.alignment_marks:
            rename = menu.addMenu("Rename alignment mark")
            remove = menu.addMenu("Remove alignment mark")
            for name in self.alignment_marks:
                rename_action = rename.addAction(
                    name, lambda checked=False, name=name: self._prompt_alignment_mark(name)
                )
                remove_action = remove.addAction(
                    name, lambda checked=False, name=name: self.remove_alignment_mark(name)
                )
                editable = self.allow_alignment_marks and (
                    name in self.group_mark_times if self.group_mode
                    else name not in stimulus_rules.SCAN_BOUNDARY_MARKS
                )
                rename_action.setEnabled(editable)
                remove_action.setEnabled(editable)
        return menu

    def _plot_context_menu(self, event) -> None:
        if (event.button != 3 or event.xdata is None
                or event.inaxes not in self.figure.axes):  # pylint: disable=unsupported-membership-test
            return
        menu = self._alignment_marks_menu(float(event.xdata))
        menu.exec(QCursor.pos())
        menu.deleteLater()

    def update_plot(self) -> None:
        method = self.method_combo.currentData()
        bandwidth = self.bandwidth_spin.value()
        alignment_types = self.selected_types(1)
        types = self.selected_types(2)
        if method == "pipeline":
            assert self.pipeline_results is not None
            references = [
                sa.AlignedMarks(
                    marks.label,
                    marks.onsets if result.aligned else np.empty(0),
                    marks.names if result.aligned else np.empty(0, dtype=object),
                    result.offset, result.scale,
                )
                for marks, result in zip(self.marks, self.pipeline_results)
            ]
        else:
            references = sa.align_marks(
                self.marks, method, event_types=alignment_types, bandwidth=bandwidth,
                template=self.template_events,
                scan_starts=[self.alignment_marks.get("Start of Scan", {}).get(key)
                             for key in self.recording_ids] if method == "scan_start" else None,
            )
        self.aligned = []
        for marks, reference in zip(self.marks, references):
            shown = np.isin(marks.names, types)
            self.aligned.append(sa.AlignedMarks(
                marks.label,
                (marks.onsets[shown] - reference.offset) / reference.scale,
                marks.names[shown],
                reference.offset,
                reference.scale,
            ))
        if self.group_mode:
            for name, time in self.group_mark_times.items():
                self.alignment_marks[name] = {
                    key: float(time * item.scale + item.offset)
                    for key, item in zip(self.recording_ids, self.aligned)
                }
        if method in {"dilate", "pipeline"}:
            spans = [a.scale for a in references if a.times.size > 1]
            bandwidth = bandwidth / (float(np.median(spans)) if spans else 1.0)
        self._fill_offsets()
        self.figure.clear()
        raster, density_ax = self.figure.subplots(
            2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2]},
        )
        colors = {name: f"C{i % 10}" for i, name in enumerate(types)}
        for row, item in enumerate(self.aligned):
            for name in types:
                times = item.times[item.names == name]
                if times.size:
                    raster.scatter(
                        times, np.full(times.size, row), marker="|", s=120,
                        color=colors[name], label=name if row == 0 else None,
                    )
        raster.set_yticks(range(len(self.aligned)))
        raster.set_yticklabels([a.label for a in self.aligned], fontsize=7)
        raster.set_ylim(len(self.aligned) - 0.5, -0.5)
        raster.set_ylabel("File")
        raster.set_title(
            "Rule pipeline alignment" if method == "pipeline" else sa.ALIGNMENT_METHODS[method]
        )
        for name, positions in self.alignment_marks.items():
            points = [
                (row, (positions[key] - item.offset) / item.scale)
                for row, (key, item) in enumerate(zip(self.recording_ids, self.aligned))
                if key in positions
            ]
            if points:
                rows, times = zip(*points)
                raster.plot(times, rows, marker="D", markersize=4, linestyle="--",
                            linewidth=1, label=f"Alignment: {name}")
                raster.annotate(name, (times[0], rows[0]), xytext=(3, 5),
                                textcoords="offset points", fontsize=8)
        if method == "template":
            for time in sa.template_mark_times(self.template_events):
                raster.axvline(time, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
                density_ax.axvline(time, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
        total = sum(a.times.size for a in self.aligned)
        if total:
            grid, density = sa.mark_density(self.aligned, bandwidth=bandwidth)
            for name, values in density.items():
                density_ax.plot(grid, values, color=colors.get(name), label=name)
                density_ax.fill_between(grid, values, color=colors.get(name), alpha=0.25)
            density_ax.legend(loc="upper right", fontsize=8)
        density_ax.set_ylabel("Marks / file / unit")
        density_ax.set_xlabel(
            "Normalized time (first = 0, last = 1)" if method == "dilate"
            else "Pipeline-aligned time (units depend on rules)" if method == "pipeline"
            else "Time (s)"
        )
        self.figure.tight_layout()
        self.canvas.draw_idle()
        status = (
            f"{total} marks from {len(self.aligned)} files; "
            f"{len(types)} event type(s) shown."
        )
        missing = [a.label for a in references if not a.times.size]
        if missing and method != "none":
            status += (
                f" {'No pipeline alignment' if method == 'pipeline' else 'No alignment marks'}"
                f" for {len(missing)} file(s); "
                "shown in recording time. Hover for filenames."
            )
            self.status_label.setToolTip("\n".join(missing))
        else:
            self.status_label.setToolTip("")
        self.status_label.setText(status)

    def _fill_offsets(self) -> None:
        self.offsets_table.setRowCount(len(self.aligned))
        for row, item in enumerate(self.aligned):
            values = [item.label, str(item.times.size), f"{item.offset:.3f}", f"{item.scale:.3f}"]
            for column, value in enumerate(values):
                self.offsets_table.setItem(row, column, QTableWidgetItem(value))
        self.offsets_table.resizeColumnsToContents()
