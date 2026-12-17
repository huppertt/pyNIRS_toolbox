"""Metadata-only, duration-aware file-by-time stimulus display."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QLabel, QMenu, QVBoxLayout, QWidget


def event_matrix(
    recordings: list[tuple[str, Any]], durations: list[float],
) -> tuple[np.ndarray, float, float, dict[str, tuple[float, ...]]]:
    """Bin intervals (including instantaneous marks); blend distinct overlapping types."""
    if len(durations) != len(recordings):
        raise ValueError("Recording durations must match the event tables.")
    parsed = []
    names = set()
    first, last = 0.0, 1.0
    for (_, events), recording_duration in zip(recordings, durations):
        if not math.isfinite(recording_duration) or recording_duration < 0:
            raise ValueError("Recording duration must be finite and nonnegative.")
        last = max(last, recording_duration)
        rows = events.to_dict(orient="records") if isinstance(events, pd.DataFrame) else events
        scan = []
        for event in rows:
            try:
                onset = float(event["onset"])
                duration = float(event.get("duration", 0))
            except (KeyError, TypeError, ValueError):
                raise ValueError("Cannot plot an event with an invalid onset or duration.") from None
            if not math.isfinite(onset) or not math.isfinite(duration) or duration < 0:
                raise ValueError("Event times must be finite and durations nonnegative.")
            end = onset + duration
            if not math.isfinite(end):
                raise ValueError("Event offset must be finite.")
            name = str(event.get("trial_type", "event"))
            names.add(name)
            scan.append((name, onset, end))
            first = min(first, math.floor(onset))
            last = max(last, math.ceil(end), math.floor(onset) + 1)
        parsed.append(scan)
    # Keep ordinary recordings at one second without allocating unbounded images.
    bin_width = float(max(1, math.ceil((last - first) * max(1, len(recordings)) / 2_000_000)))
    bins = max(1, math.ceil((last - first) / bin_width))
    palette = colormaps["tab20"] if len(names) <= 20 else colormaps["turbo"].resampled(len(names))
    colors = {name: tuple(palette(index)[:3]) for index, name in enumerate(sorted(names))}
    image = np.ones((len(recordings), bins, 3))
    for row, scan in enumerate(parsed):
        total = np.zeros((bins, 3))
        count = np.zeros(bins)
        for name in sorted({name for name, _, _ in scan}):
            occupied = np.zeros(bins, dtype=bool)
            for event_name, onset, end in scan:
                if event_name != name:
                    continue
                start_bin = math.floor((onset - first) / bin_width)
                end_bin = max(start_bin + 1, math.ceil((end - first) / bin_width))
                occupied[start_bin:end_bin] = True
            total[occupied] += colors[name]
            count[occupied] += 1
        active = count > 0
        image[row, active] = total[active] / count[active, None]
    return image, first, bin_width, colors


class StimulusEventMatrix(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel(self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.figure = Figure(figsize=(10, 3), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(self._show_context_menu)
        layout.addWidget(self.canvas, 1)
        self.image = np.ones((0, 1, 3))
        self.filter_mode = "all"
        self._recordings: list[tuple[str, Any]] = []
        self._durations: list[float] = []
        self._statuses: list[str] = []
        self._error: str | None = None

    def context_menu(self) -> QMenu:
        menu = QMenu(self)
        for label, mode in [
            ("Show all", "all"), ("Show All Validated", "validated"), ("Show Unvalidated", "unvalidated"),
        ]:
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(self.filter_mode == mode)
            action.triggered.connect(lambda checked=False, mode=mode: self.set_filter_mode(mode))
        return menu

    def _show_context_menu(self, position: QPoint) -> None:
        menu = self.context_menu()
        menu.exec(self.canvas.mapToGlobal(position))
        menu.deleteLater()

    def set_filter_mode(self, mode: str) -> None:
        if mode not in {"all", "validated", "unvalidated"}:
            raise ValueError(f"Unknown event display filter: {mode}")
        self.filter_mode = mode
        if self._error is None:
            self._render()

    def set_recordings(
        self, recordings: list[tuple[str, Any]], durations: list[float],
        *, statuses: list[str] | None = None,
    ) -> None:
        if len(recordings) != len(durations) or (statuses is not None and len(statuses) != len(recordings)):
            raise ValueError("Recording durations and validation statuses must match the event tables.")
        self._recordings, self._durations = recordings, durations
        self._statuses = statuses if statuses is not None else ["unmatched"] * len(recordings)
        self._error = None
        self._render()

    def _render(self) -> None:
        indices = [
            index for index, status in enumerate(self._statuses)
            if self.filter_mode == "all"
            or (self.filter_mode == "validated" and status == "validated")
            or (self.filter_mode == "unvalidated" and status != "validated")
        ]
        recordings = [self._recordings[index] for index in indices]
        durations = [self._durations[index] for index in indices]
        image, first, width, colors = event_matrix(recordings, durations)
        self.image = image
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        if recordings:
            axes.imshow(
                image, aspect="auto", interpolation="nearest", origin="upper",
                extent=(first, first + image.shape[1] * width, len(recordings) - 0.5, -0.5),
            )
            step = max(1, math.ceil(len(recordings) / 30))
            ticks = list(range(0, len(recordings), step))
            axes.set_yticks(ticks, [recordings[index][0][:45] for index in ticks], fontsize=7)
            if colors:
                axes.legend(
                    handles=[Patch(color=color, label=name) for name, color in colors.items()],
                    loc="upper left", bbox_to_anchor=(1, 1), fontsize=7,
                    ncol=max(1, math.ceil(len(colors) / 12)),
                )
        axes.set_xlabel("Recording time (s)")
        axes.set_ylabel("File")
        self.status.setText(
            f"{len(recordings)} of {len(self._recordings)} files ({self.filter_mode}); "
            f"{width:g} s bins. Overlapping event types use blended colors."
        )
        self.canvas.draw_idle()

    def show_error(self, message: str) -> None:
        self._error = message
        self.figure.clear()
        self.image = np.ones((0, 1, 3))
        self.status.setText(f"Could not plot stimulus events: {message}")
        self.canvas.draw_idle()
