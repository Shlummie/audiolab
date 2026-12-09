"""The Room map window: find the walls and the ceiling from sweeps played on the two speakers.

Flow: setup (speakers, clock mode, spacing, heights), start the session, level check, start calibration (mic at the
left speaker), spots (a countdown to step back, sweeps, echo profile and quality, Redo), end calibration, then the map
(walls, ceiling, heatmap of the other echoes). Sessions are kept in recordings/maps/<timestamp>; reopening one
rebuilds its map from the recordings without sound. Analysis and mapping run on a worker thread so the live window
keeps running. Layout: the plots on the left; a right-hand inspector (Setup / Measure / Spots) with the status line
under it.
"""

from __future__ import annotations

import dataclasses
import html
import json
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QSizePolicy, QStyle, QStyleOptionComboBox, QStylePainter, QTabWidget,
                               QVBoxLayout, QWidget)

from . import audio_io, paths, theme
from . import roommap as rm
from . import roommap_audio as ra
from .audio_io import Device
from .inspector import Inspector, field_row, info_tip, page_box, primary_button
from .widgets import divider, fit_screen, hbox, muted_label, section_label

MIN_SPOTS = 8                   # the map needs this many spots
GOOD_SPOTS = (15, 25)           # and is best with this many
LEVEL_STEP_DB = 3.0
LEVEL_RANGE_DB = (-60.0, -6.0)
CALIBRATION_BELOW_DB = 20.0     # calibrations play this much quieter than the spots (the mic is at the speaker)
INCH = 0.0254
FOOT = 0.3048
SPEAKER_COLOURS = ((79, 163, 255), (245, 150, 66))     # left, right
PROFILE_LABELS = 3             # strongest echoes labelled per speaker
PROFILE_FT = 20.0              # the echo plot's extra-path range (ft)
PROFILE_TOP_DB = 26.0          # the echo plot's top: room above 0 dB for the labels' rows
LABEL_ROWS_DB = (22.0, 14.0, 6.0)
LABEL_GAP_FT = 2.0             # a label row's next label at least this far along ("12 ft 5 in" is about 1.5 ft wide)
EMPTY_RANGE_FT = ((-10.0, 10.0), (-2.0, 15.0))     # Coverage and Map before any spot: across, out from the speakers
OMNI_TIP = ("Set the mic to its omni (all directions) pattern so it hears echoes from every side equally. "
            "Keep the room still while the sweeps play: no talking or walking, doors shut, fans off if you can.")
ABOVE_BELOW_NOTE = ("Spots at desk level can't tell above from below (a shelf above looks like a table below); hold "
                    "the mic higher or lower at some spots.")
SPOTS_TIP = ("Hold the mic at a spot, press Capture spot and step out of the way. Use a new spot each time, near the "
             "walls and corners as well as the middle.")
SPOTS_EMPTY = "Spots appear here after Capture spot (Measure page)."
SESSIONS_TIP = ("Each session is saved as it goes in recordings\\maps\\<date and time>. Opening one rebuilds its map "
                "from the recordings without playing sound.")
COVERAGE_TIP = ("Seen from above: the speakers are squares (L and R), the spots dots (green = fine, amber = had "
                "problems). Spread the spots around the room, near the walls and corners too, not only in the middle.")
SPEAKERS_TIP = ("The speakers the sweeps play on (left and right). Speakers on the G-Track's headphone jack share the "
                "mic's clock.")
END_CALIBRATION_TIP = ("Calibrate again once all the spots are done, so the map can follow the clocks' drift. "
                       + rm.CALIBRATION_HINT)
COLUMN_W = 340                 # the inspector column, as wide as the live window's


def ft_in(metres: float) -> str:
    """5 ft 3 in."""
    inches = abs(metres) / INCH
    feet, rest = divmod(round(inches), 12)
    sign = "-" if metres < 0 else ""
    return f"{sign}{feet} ft {rest} in" if feet else f"{sign}{rest} in"


def _spots(n: int) -> str:
    return f"{n} spot" if n == 1 else f"{n} spots"


def _short_path(path) -> str:
    """A session folder from the recordings folder's parent down: recordings\\maps\\<name> (the full path is the
    tooltip)."""
    try:
        return str(Path(path).relative_to(paths.RECORDINGS.parent))
    except ValueError:
        return str(path)


def _warn(text: str) -> str:
    return f"<span style='color:{theme.WARN}'>{html.escape(text)}</span>"


def _walls(n: int) -> str:
    return f"{n} wall" if n == 1 else f"{n} walls"


def _when(folder: Path) -> str:
    """A session folder's time stamp as '4 Nov, 18:08' (the raw name when it isn't one)."""
    try:
        t = datetime.strptime(folder.name, "%Y-%m-%d %H-%M-%S")
    except ValueError:
        return folder.name
    return f"{t.day} {t:%b}, {t:%H:%M}"


def _set_role(button: QPushButton, role: str) -> None:
    """"primary" (blue) for the next step only (one per page), "danger" (with the stop glyph) for the Stop of a
    running capture, else ""; the style sheet keys on the object name."""
    if button.objectName() != role:
        button.setObjectName(role)
        button.setIcon(theme.glyph("stop") if role == "danger" else QIcon())
        button.style().unpolish(button)
        button.style().polish(button)


def _plot(left: str, bottom: str) -> pg.PlotWidget:
    w = pg.PlotWidget()
    w.setMenuEnabled(False)
    w.setFocusPolicy(Qt.FocusPolicy.NoFocus)              # pictures, not Tab stops (the Spots list stays one)
    w.showGrid(x=True, y=True, alpha=0.15)
    w.setLabel("left", left)
    w.setLabel("bottom", bottom)
    return w


class _ElidedCombo(QComboBox):
    """A combo box whose closed face cuts a long name at the right with an ellipsis (the window sets the full name
    as its tooltip)."""

    def paintEvent(self, _event) -> None:
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        field = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, opt,
                                            QStyle.SubControl.SC_ComboBoxEditField, self)
        opt.currentText = self.fontMetrics().elidedText(opt.currentText, Qt.TextElideMode.ElideRight, field.width())
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)


class RoomMapWindow(QMainWindow):
    """One room-map session at a time (or a saved one reopened). `countdown_s`: the pause before each capture, so
    the user can step back."""

    def __init__(self, mic: Device | None = None, mic_channel: int = 0, outputs: list[Device] | None = None,
                 settings=None, countdown_s: float = 3.0, parent=None):
        super().__init__(parent)
        if parent is not None:
            self.setWindowFlag(Qt.WindowType.Window, True)
            parent.installEventFilter(self)             # the live window closing closes this one (and its sound)
        self.setWindowTitle("Room map · Audio Lab")
        fit_screen(self, 1400, 860)                     # the plots stretch
        self.mic = mic
        self.mic_channel = int(mic_channel)
        self.settings = settings
        self.countdown_s = float(countdown_s)
        self.outputs = list(outputs) if outputs is not None else self._list_outputs()
        self.audio: ra.RoomAudio | None = None
        self.session: rm.Session | None = None
        self.opened = False                              # a saved session reopened (no sound)
        self.level_db = rm.SweepPlan().level_db
        self.level: rm.LevelCheck | None = None
        self.calibrations: dict[str, rm.Calibration] = {}
        self.spot_results: dict[str, rm.SpotResult] = {}
        self.map_result: rm.MapResult | None = None
        self.error = ""                                  # the last failure, plain English
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._job: tuple[str, Future, dict] | None = None
        self._countdown: tuple[float, str, np.ndarray, int, dict] | None = None   # (deadline, kind, program, frames, extra)
        self._take: tuple[str, ra.Take, dict] | None = None
        self._stop_btn: QPushButton | None = None        # the button that started the capture: Stop while it runs
        self._countdown_prompt = ""                      # the task during the countdown (rich text)
        self._user_setup: dict | None = None             # the user's Setup values while an opened session's show
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

        self.tabs = QTabWidget()
        self.profile_plot = _plot("echo strength (dB vs the direct sound)", "extra path (ft)")
        self.profile_plot.setXRange(0, PROFILE_FT, padding=0)
        self.profile_plot.setYRange(-60, PROFILE_TOP_DB, padding=0)
        self.profile_plot.addLegend(offset=(-10, 10))
        self.coverage_plot = _plot("out from the speakers (ft)", "across (ft)")
        self.coverage_plot.setAspectLocked(True)
        self.map_plot = _plot("out from the speakers (ft)", "across (ft)")
        self.map_plot.setAspectLocked(True)
        for plot, name in ((self.profile_plot, "Echo profile"), (self.coverage_plot, "Coverage"),
                           (self.map_plot, "Room map")):
            plot.setAccessibleName(name)
        self.tabs.addTab(self._profile_tab(), "Echo profile")
        self.tabs.addTab(self._coverage_tab(), "Coverage")
        self.tabs.addTab(self._map_tab(), "Map")
        plots = QWidget()
        pl = QGridLayout(plots)
        pl.setContentsMargins(8, 4, 8, 8)
        pl.addWidget(self.tabs, 0, 0)
        pl.addWidget(self._countdown_plate(), 0, 0, Qt.AlignmentFlag.AlignCenter)     # over the plots

        self.inspector = Inspector()
        self.inspector.add_page("setup", "Setup", self._setup_page(), segment=True)
        self.inspector.add_page("measure", "Measure", self._measure_page(), segment=True)
        self.inspector.add_page("spots", "Spots", self._spot_page(), segment=True)
        column = QWidget()
        column.setFixedWidth(COLUMN_W)
        col = QVBoxLayout(column)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self.inspector, 1)
        col.addWidget(self._status_box())

        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(plots, 1)
        row.addWidget(column)
        self.setCentralWidget(central)
        self._restore_settings()
        self._output_changed()
        self._draw_coverage()
        self._say("Set up, then start a session or open a saved one.")
        self._show_state()

    # ==== inspector pages ==========================================================================
    def _setup_page(self) -> QWidget:
        page, lay = page_box()
        lay.addLayout(hbox(muted_label("Set the mic to omni and keep the room still."), info_tip(OMNI_TIP)))
        self.output_combo = _ElidedCombo()
        self.output_combo.setAccessibleName("Speakers")
        self.output_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.output_combo.setMinimumContentsLength(10)
        self.output_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._fill_outputs()
        self.output_combo.currentIndexChanged.connect(self._output_changed)
        speakers = QLabel("Speakers")                   # no stretch in this row: the combo takes the width
        speakers.setToolTip(SPEAKERS_TIP)
        lay.addLayout(hbox(speakers, self.output_combo, spacing=8))
        self.mic_label = QLabel(self.mic.name if self.mic is not None else "none found")
        self.mic_label.setWordWrap(True)
        self.mic_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(field_row("Mic", self.mic_label, "The live window's mic and channel."))
        self.clock_label = QLabel()
        lay.addLayout(field_row("Clock", self.clock_label))
        self.gtrack_label = QLabel(ra.GTRACK_WARNING)
        self.gtrack_label.setWordWrap(True)
        self.gtrack_label.setStyleSheet(f"color: {theme.WARN};")
        lay.addWidget(self.gtrack_label)
        lay.addWidget(divider())

        self.spacing_auto = QCheckBox("Measure the speaker spacing")
        self.spacing_auto.setChecked(True)
        self.spacing_auto.setToolTip("The calibration measures how far apart the speakers are. Untick to type the "
                                     "distance in (centre to centre).")
        self.spacing_in = self._inches(47.0, 4.0, 200.0, "Speaker spacing", "Centre-to-centre distance between the two "
                                       "speakers. While the box above is ticked it shows what the calibration measured.")
        self.spacing_auto.toggled.connect(lambda on: self.spacing_in.setEnabled(not on))
        self.spacing_in.setEnabled(False)
        lay.addWidget(self.spacing_auto)
        lay.addLayout(field_row("Speaker spacing", self.spacing_in))
        self.speaker_h = self._inches(41.0, 0.0, 120.0, "Speaker height",
                                      "From the floor to the middle of the speakers' cones.")
        lay.addLayout(field_row("Speaker height", self.speaker_h))
        self.mic_h = self._inches(40.0, 0.0, 120.0, "Mic height", "From the floor to the mic's head. Change it "
                                  "whenever you hold the mic higher or lower: each spot keeps its own height.")
        lay.addLayout(field_row("Mic height", self.mic_h))
        self.start_btn = primary_button("Start session")
        self.start_btn.setToolTip("Opens the speakers and the mic for the whole session (closed by Finish).")
        self.start_btn.clicked.connect(self.start_session)
        lay.addWidget(self.start_btn)
        lay.addWidget(divider())
        self.open_btn = QPushButton("Open session…")
        self.open_btn.setToolTip(SESSIONS_TIP)
        self.open_btn.clicked.connect(self._open_dialog)
        lay.addWidget(self.open_btn)
        lay.addStretch(1)
        return page

    def _inches(self, value: float, lo: float, hi: float, name: str, tip: str) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setDecimals(1)
        box.setSingleStep(0.5)
        box.setSuffix(" in")
        box.setValue(value)
        box.setToolTip(tip)
        box.setAccessibleName(name)
        return box

    def _measure_page(self) -> QWidget:
        page, lay = page_box()
        self.level_text = QLabel()
        self.level_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.quieter_btn = QPushButton("Quieter")
        self.quieter_btn.clicked.connect(lambda: self.set_level(self.level_db - LEVEL_STEP_DB))
        self.louder_btn = QPushButton("Louder")
        self.louder_btn.clicked.connect(lambda: self.set_level(self.level_db + LEVEL_STEP_DB))
        lay.addLayout(hbox(QLabel("Level"), None, self.quieter_btn, self.level_text, self.louder_btn))
        self.level_check_btn = QPushButton("Check level")
        self.level_check_btn.setToolTip("Plays one sweep from each speaker at the chosen level and measures how far "
                                        "the echoes stand above the background noise.")
        self.level_check_btn.clicked.connect(lambda: self._press(self.level_check_btn, self.check_level))
        lay.addWidget(self.level_check_btn)
        self.level_out = QLabel()
        self.level_out.setWordWrap(True)
        self.level_out.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.level_out)
        lay.addWidget(divider())

        lay.addLayout(hbox(section_label("Calibrate"), info_tip(rm.CALIBRATION_HINT), None))
        self.cal_btn = QPushButton("Calibrate")         # "Calibrate again" (the end calibration) once spots exist
        self.cal_btn.setToolTip(rm.CALIBRATION_HINT)
        self.cal_btn.clicked.connect(lambda: self._press(self.cal_btn,
                                                         lambda: self.calibrate(self._next_calibration())))
        lay.addWidget(self.cal_btn)
        self.cal_out = QLabel()
        self.cal_out.setWordWrap(True)
        self.cal_out.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.cal_out)
        lay.addWidget(divider())

        lay.addLayout(hbox(section_label("Spots"), info_tip(SPOTS_TIP), None))
        self.capture_btn = QPushButton("Capture spot")
        self.capture_btn.setToolTip(SPOTS_TIP)
        self.capture_btn.clicked.connect(lambda: self._press(self.capture_btn, self.capture_spot))
        lay.addWidget(self.capture_btn)
        self.map_btn = QPushButton("Map")
        self.map_btn.setToolTip(f"Find the walls and the ceiling (needs {MIN_SPOTS} spots or more).")
        self.map_btn.clicked.connect(self.build_map)
        self.save_btn = QPushButton("Save")             # "Save map" once there is a map
        self.save_btn.setToolTip("Save the map's picture (map.png) and numbers (map.json) in the session's folder.")
        self.save_btn.clicked.connect(self.save)
        lay.addLayout(hbox(self.map_btn, self.save_btn))
        self.files_out = muted_label()
        lay.addWidget(self.files_out)
        lay.addWidget(divider())
        self.finish_btn = QPushButton("Finish")
        self.finish_btn.setToolTip("Close the speakers and the mic. The session stays saved.")
        self.finish_btn.clicked.connect(self.finish_session)
        lay.addWidget(self.finish_btn)
        lay.addStretch(1)
        return page

    def _spot_page(self) -> QWidget:
        page, lay = page_box()
        self.spot_list = QListWidget()
        self.spot_list.setAccessibleName("Spots")
        self.spot_list.setMinimumHeight(200)
        self.spot_list.currentItemChanged.connect(self._spot_picked)
        self.spots_empty = muted_label(SPOTS_EMPTY)
        self.spots_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spots_empty.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        QVBoxLayout(self.spot_list.viewport()).addWidget(self.spots_empty)      # centred in the empty list
        lay.addWidget(self.spot_list, 1)
        self.quality_out = QLabel()
        self.quality_out.setWordWrap(True)
        self.quality_out.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.quality_out)
        self.redo_btn = QPushButton("Redo this spot")
        self.redo_btn.setToolTip("Put the mic back at this spot and measure it again. The old recording moves to "
                                 "the session's old folder.")
        self.redo_btn.clicked.connect(lambda: self._press(self.redo_btn, self.redo_spot))
        lay.addWidget(self.redo_btn)
        return page

    def _status_box(self) -> QFrame:
        """Under the inspector on every page: what is happening now, and the countdown or sweep progress."""
        box = QFrame()
        box.setObjectName("inspector")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(divider())
        inner = QVBoxLayout()
        inner.setContentsMargins(theme.PAGE_MARGIN, theme.ROW_GAP, theme.PAGE_MARGIN, theme.PAGE_MARGIN)
        inner.setSpacing(6)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        self.status.setStyleSheet("font-weight: 600;")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        inner.addWidget(self.status)
        inner.addWidget(self.progress)
        lay.addLayout(inner)
        return box

    def _countdown_plate(self) -> QFrame:
        """Big over the plots while a capture counts down or plays: the seconds left (or "Keep still") and the
        one-line task, readable from across the room. A glass plate: translucent plot black with a hairline edge."""
        self.plate = QFrame()
        self.plate.setObjectName("plate")
        self.plate.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self.plate.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay = QVBoxLayout(self.plate)
        lay.setContentsMargins(24, 14, 24, 16)
        lay.setSpacing(6)
        self.plate_big = QLabel()
        self.plate_big.setObjectName("big")
        self.plate_big.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = self.plate_big.font()
        font.setFeature(QFont.Tag("tnum"), 1)           # the digits keep their width as they count down
        self.plate_big.setFont(font)
        self.plate_task = QLabel()
        self.plate_task.setObjectName("title")
        self.plate_task.setTextFormat(Qt.TextFormat.RichText)
        self.plate_task.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.plate_big)
        lay.addWidget(self.plate_task)
        self.plate.hide()
        return self.plate

    def _profile_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.profile_plot, 1)
        self.profile_key = QLabel("Capture a spot to see its echoes.")
        self.profile_key.setTextFormat(Qt.TextFormat.RichText)
        self.profile_tip = info_tip("")
        self.profile_tip.hide()
        lay.addLayout(hbox(self.profile_key, self.profile_tip, None))
        return w

    def _coverage_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        self.coverage_text = QLabel()
        lay.addLayout(hbox(self.coverage_text, info_tip(COVERAGE_TIP), None))
        lay.addWidget(self.coverage_plot, 1)
        return w

    def _map_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.map_plot, 3)
        side = QWidget()
        side.setMinimumWidth(280)
        col = QVBoxLayout(side)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(theme.ROW_GAP)
        self.map_text = QLabel("Measure the spots, then press Map.")
        self.map_text.setWordWrap(True)
        self.map_text.setTextFormat(Qt.TextFormat.RichText)
        col.addWidget(self.map_text)
        self.heat_line = muted_label("Heatmap: other echoes, brighter = stronger", wrap=False)
        self.heat_tip = info_tip("")
        self.heat_row = QWidget()
        self.heat_row.setLayout(hbox(self.heat_line, self.heat_tip, None))
        col.addWidget(self.heat_row)
        self.height_line = QLabel("Hold the mic higher or lower at some spots")
        self.height_line.setWordWrap(True)
        col.addWidget(self.height_line)
        self.map_notes = QLabel()
        self.map_notes.setWordWrap(True)
        self.map_notes.setTextFormat(Qt.TextFormat.RichText)
        col.addWidget(self.map_notes)
        col.addStretch(1)
        self.heat_row.hide()
        self.height_line.hide()
        self.map_notes.hide()
        lay.addWidget(side, 1)
        return w

    # ==== setup ===================================================================================
    def _list_outputs(self) -> list[Device]:
        try:
            return ra.output_devices()
        except Exception:
            return []

    def _fill_outputs(self, keep: str = "") -> None:
        """The speakers list: `keep` (a name) if it is there, else the default speakers."""
        default = ra.default_output(self.outputs)
        if default is not None and all(d.index != default.index for d in self.outputs):
            self.outputs.insert(0, default)
        self.output_combo.blockSignals(True)
        self.output_combo.clear()
        for d in self.outputs:
            self.output_combo.addItem(d.name, d)
        i = next((k for k, d in enumerate(self.outputs) if d.name == keep), -1) if keep else -1
        if i < 0 and default is not None:
            i = next(k for k, d in enumerate(self.outputs) if d.index == default.index)
        if i >= 0:
            self.output_combo.setCurrentIndex(i)
        self.output_combo.blockSignals(False)

    def rescanned(self) -> None:
        """After the live window's Rescan (PortAudio restarted, so device numbers may have changed): list the
        speakers again, keeping the chosen ones by name, and take the live window's mic again."""
        self.outputs = self._list_outputs()
        self._fill_outputs(self.output_combo.currentText())
        self._output_changed()
        self._use_live_input()
        self._show_state()

    @property
    def output(self) -> Device | None:
        return self.output_combo.currentData()

    @property
    def clock(self) -> str:
        if self.session is not None:
            return self.session.setup.clock
        return self.audio.clock if self.audio is not None else ra.clock_for(self.output)

    def _output_changed(self, *_):
        self.clock_label.setText("Shared with the mic" if self.clock == ra.DUPLEX else "Separate")
        self.clock_label.setToolTip(ra.clock_text(self.clock))
        self.gtrack_label.setVisible(self.clock == ra.DUPLEX)
        name = self.output_combo.currentText()                  # the full name (the box may cut it short)
        self.output_combo.setToolTip(f"{name}\n{SPEAKERS_TIP}" if name else SPEAKERS_TIP)

    def set_level(self, level_db: float) -> None:
        self.level_db = float(min(max(level_db, LEVEL_RANGE_DB[0]), LEVEL_RANGE_DB[1]))
        self._show_state()

    def plan(self) -> rm.SweepPlan:
        """The sweeps at the chosen level (calibrations CALIBRATION_BELOW_DB quieter)."""
        return rm.SweepPlan(level_db=self.level_db, calibration_level_db=self.level_db - CALIBRATION_BELOW_DB)

    def setup(self) -> rm.Setup:
        spacing = None if self.spacing_auto.isChecked() else self.spacing_in.value() * INCH
        return rm.Setup(spacing_m=spacing, speaker_height_m=self.speaker_h.value() * INCH,
                        mic_height_m=self.mic_h.value() * INCH, clock=self.clock)

    def _show_setup(self, setup: rm.Setup) -> None:
        """An opened session's setup on the Setup page (its spacing, heights, clock and level)."""
        self.spacing_auto.setChecked(not setup.spacing_m)
        if setup.spacing_m:
            self.spacing_in.setValue(setup.spacing_m / INCH)
        self.speaker_h.setValue(setup.speaker_height_m / INCH)
        self.mic_h.setValue(setup.mic_height_m / INCH)
        if self.session is not None:
            self.level_db = self.session.plan.level_db
        self._output_changed()

    def _setup_values(self) -> dict:
        """The Setup boxes, keyed like their settings (roommap/<key>)."""
        return {"spacing_auto": self.spacing_auto.isChecked(), "spacing_in": self.spacing_in.value(),
                "speaker_height_in": self.speaker_h.value(), "mic_height_in": self.mic_h.value()}

    def _restore_user_setup(self) -> None:
        """The user's own Setup values back in the boxes after an opened session showed its own."""
        values, self._user_setup = self._user_setup, None
        if values is None:
            return
        self.spacing_auto.setChecked(values["spacing_auto"])
        self.spacing_in.setValue(values["spacing_in"])
        self.speaker_h.setValue(values["speaker_height_in"])
        self.mic_h.setValue(values["mic_height_in"])

    def start_session(self) -> bool:
        """Open the speakers and the mic for a new session (left open until Finish or the window closes). A stopped
        session with spots is only replaced once the user agrees (its spots stay saved in its folder)."""
        if self.audio is not None:
            return True
        if self.session is not None and not self.opened and self.spot_results and not self._confirm_new_session():
            return False
        self._use_live_input()
        try:
            audio = self._open_audio()
        except Exception as e:
            self._fail(str(e))
            return False
        self._reset(keep_level=True)
        self.audio = audio
        self._output_changed()
        self._say("Session open. Check the level, then calibrate. " + (audio.warning or ""))
        self.inspector.show_page("measure")
        self._show_state()
        return True

    def _open_audio(self) -> ra.RoomAudio:
        """The session's streams on the chosen speakers and the mic, opened."""
        if self.output is None or self.mic is None:
            raise ra.RoomAudioError("Pick the speakers, and a mic on the live window's Mic page first.")
        audio = ra.RoomAudio(self.output, self.mic, self.mic_channel)
        audio.open()
        return audio

    def _close_audio(self) -> None:
        if self.audio is not None:
            self.audio.close()
            self.audio = None

    def _confirm_new_session(self) -> bool:
        """Ask before a new session takes the place of this one in the window (its spots stay saved on disk)."""
        box = QMessageBox(QMessageBox.Icon.Question, "Room map", "Start a new session?",
                          QMessageBox.StandardButton.NoButton, self)
        box.setInformativeText(f"The {_spots(len(self.spot_results))} so far stay saved in "
                               f"{_short_path(self.session.folder)}; Open session… shows them again.")
        start = box.addButton("Start new session", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Cancel))
        box.exec()
        return box.clickedButton() is start

    def _use_live_input(self) -> None:
        """The live window's current mic and channel (its Mic page may have changed since this window opened); kept
        while a session's streams are open."""
        inp = getattr(self.parent(), "input", None)
        if self.audio is None and inp is not None and inp.device is not None:
            self.mic, self.mic_channel = inp.device, int(inp.channel)
            self.mic_label.setText(self.mic.name)

    def finish_session(self) -> None:
        """Close the speakers and the mic (the session stays saved and can still be mapped)."""
        self._close_audio()
        self._countdown = None
        self._take = None
        if self.session is not None:
            folder = self.session.folder
            self._say(f"Session finished: the speakers and the mic are closed. It's saved in {_short_path(folder)}.",
                      tip=str(folder))
        self._show_state()

    def _stopped(self, why: str) -> str:
        """`why`, then what the user can do with the session the window keeps (its spots are on disk already)."""
        n = len(self.spot_results)
        if self.session is None or not n:
            return f"{why} Press Start session to begin again (Setup page)."
        if n >= MIN_SPOTS:
            return (f"{why} The {n} spots so far are saved; press Map to use them, or Start session for a new one "
                    "(Setup page).")
        return f"{why} The {_spots(n)} so far are saved; press Start session for a new one (Setup page)."

    def _reset(self, keep_level: bool = False) -> None:
        self._restore_user_setup()
        self.session = None
        self.opened = False
        self.calibrations = {}
        self.spot_results = {}
        self.map_result = None
        if not keep_level:
            self.level = None
            self.level_out.setText("")
        self.cal_out.setText("")
        self.quality_out.setText("")
        self.spot_list.clear()
        self.profile_plot.clear()
        self.profile_key.setText("Capture a spot to see its echoes.")
        self.profile_tip.hide()
        self.map_plot.clear()
        self.map_text.setText("Measure the spots, then press Map.")
        for w in (self.heat_row, self.height_line, self.map_notes):
            w.hide()
        self.files_out.setText("")
        self._draw_coverage()

    # ==== actions =================================================================================
    @property
    def busy(self) -> bool:
        return self._countdown is not None or self._take is not None or self._job is not None

    def check_level(self) -> None:
        """Play one sweep per speaker at the chosen level now (no countdown) and measure the echoes' level."""
        if self.busy or self.audio is None:
            return
        plan = dataclasses.replace(self.plan(), repeats=1)
        prog, _ = rm.program(plan, self.audio.fs)
        self._stop_btn = self.level_check_btn
        self._play("level", prog, rm.capture_frames(plan, self.audio.fs), {"plan": plan})

    def calibrate(self, which: str) -> None:
        """The calibration with the mic at the left speaker: "start" before the spots, "end" after them (the one
        Calibrate button says "Calibrate again" then), so the map can follow the clocks' drift."""
        if self.busy or self.audio is None:
            return
        prog, _ = rm.program(self.plan() if self.session is None else self.session.plan, self.audio.fs, True)
        self._stop_btn = self.cal_btn
        self._begin(f"cal-{which}", prog, {"which": which},
                    "Hold the mic at the <b>left speaker</b>'s front centre, touching the grille")

    def _next_calibration(self) -> str:
        """What the Calibrate button does: the end calibration once there are spots, else the start one."""
        return "end" if self.spot_results and "start" in self.calibrations else "start"

    def capture_spot(self) -> None:
        if self.busy or self.audio is None or self.session is None or not self.calibrations:
            return
        prog, _ = rm.program(self.session.plan, self.audio.fs)
        self._stop_btn = self.capture_btn
        self._begin("spot", prog, {"mic_height_m": self.mic_h.value() * INCH}, "Step back and keep still")

    def redo_spot(self) -> None:
        item = self.spot_list.currentItem()
        if self.busy or self.audio is None or self.session is None or item is None:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        prog, _ = rm.program(self.session.plan, self.audio.fs)
        self._stop_btn = self.redo_btn
        self._begin("redo", prog, {"spot_id": sid, "mic_height_m": None},          # None: the spot's own height
                    f"Mic back at {html.escape(sid)}, then step back and keep still")

    def _press(self, button: QPushButton, action) -> None:
        """A capture button: its action, or Stop while its own countdown or sweeps run."""
        if button is self._stop_btn and (self._countdown is not None or self._take is not None):
            self.stop_capture()
        else:
            action()

    def stop_capture(self) -> None:
        """Stop the running countdown or sweeps. A countdown just ends (nothing has played). Sweeps only stop with
        the session's streams: before the first calibration nothing depends on those, so they open again at once;
        after it the session stops as if the speakers had (its spots stay saved, and Map works with enough)."""
        if self._countdown is not None:
            self._countdown = None
            self._say("Stopped: nothing was recorded.")
        elif self._take is not None:
            self._take = None
            self._close_audio()
            if self.session is None:
                try:
                    self.audio = self._open_audio()
                except Exception as e:
                    self._fail(self._stopped(f"Stopped, and the speakers or the mic didn't open again ({e})."))
                else:
                    self._say("Stopped: nothing was recorded.")
            else:
                self._say(self._stopped("Stopped: the speakers and the mic are closed."))
        self._show_state()

    def build_map(self) -> None:
        if self.busy or self.session is None or len(self.spot_results) < MIN_SPOTS:
            return
        session = self.session
        self._submit("map", lambda: session.analyse(), {})
        self._say("Working out the map…")
        self._show_state()

    def open_session(self, folder) -> None:
        """Reopen a saved session and rebuild its map from its recordings (no sound; the speakers and the mic
        stay closed)."""
        if self.busy:
            return
        self.finish_session()
        self._reset()

        def work():
            s = rm.Session.load(folder)
            return s, s.analyse(save=False)
        self._submit("open", work, {"folder": str(folder)})
        self._say(f"Opening {Path(folder).name}: rebuilding the map from its recordings (no sound)…")
        self._show_state()

    def _open_dialog(self) -> None:
        root = paths.RECORDINGS / "maps"
        folder = QFileDialog.getExistingDirectory(self, "Open a room-map session", str(root if root.is_dir()
                                                                                       else paths.RECORDINGS))
        if folder:
            self.open_session(folder)

    def save(self) -> Path | None:
        """The session is saved as it goes; this adds the map's picture and numbers to its folder."""
        if self.session is None:
            return None
        self.session.save()
        what = f"Saved in {self.session.folder.name}"
        if self.map_result is not None:
            (self.session.folder / "map.json").write_text(json.dumps(self.map_result.to_dict(), indent=1),
                                                          encoding="utf-8")
            if self.map_result.heatmap is not None:
                rm.write_png(self.map_result, self.session.folder / "map.png")
            what += ", with map.png and map.json"
        self.files_out.setText(what)
        self.files_out.setToolTip(str(self.session.folder))
        self.files_out.show()
        return self.session.folder

    # ==== capture pipeline ==========================================================================
    def _begin(self, kind: str, program: np.ndarray, extra: dict, prompt: str) -> None:
        """Count down (so the user can step back), then play the program and record. `prompt`: the task, rich
        text."""
        self._countdown = (time.monotonic() + self.countdown_s, kind, program, len(program), extra)
        self._countdown_prompt = prompt
        self._show_state()
        self._tick()

    def _play(self, kind: str, program: np.ndarray, frames: int, extra: dict) -> None:
        try:
            take = self.audio.play(program, frames)
        except Exception as e:
            if self.audio.alive:
                self._fail(str(e))
            else:                                        # the streams died during the countdown
                self._close_audio()
                self._fail(self._stopped("The speakers or the mic stopped."))
            self._show_state()
            return
        self._take = (kind, take, extra)
        self._say("Playing sweeps: keep still and quiet…")
        self.plate_big.setText("Keep still")
        self.plate_task.setText("Sweeps playing: no talking or walking")
        self._show_state()

    def _submit(self, kind: str, fn, extra: dict) -> None:
        self._job = (kind, self._pool.submit(fn), extra)

    def _tick(self) -> None:
        if self._countdown is not None:
            deadline, kind, prog, frames, extra = self._countdown
            left = deadline - time.monotonic()
            if left > 0:
                n = math.ceil(left)
                self._say_html(f"{self._countdown_prompt}: {n}…")
                self.plate_big.setText(str(n))
                self.plate_task.setText(self._countdown_prompt)
                self.progress.setValue(int(1000 * (1 - left / max(self.countdown_s, 1e-6))))
                return
            self._countdown = None
            if self.audio is None:
                self._show_state()
                return
            self._play(kind, prog, frames, extra)
        if self._take is not None:
            kind, take, extra = self._take
            self.progress.setValue(int(1000 * take.progress))
            if not take.done.is_set():
                if self.audio is None or not self.audio.alive:
                    self._take = None
                    self._close_audio()
                    self._fail(self._stopped("The speakers or the mic stopped."))
                    self._show_state()
                return
            self._take = None
            if take.error:
                self._fail(take.error)
                self._show_state()
                return
            self._analyse(kind, take, extra)
        if self._job is not None and self._job[1].done():
            kind, job, extra = self._job
            self._job = None
            try:
                result = job.result()
            except Exception as e:
                if kind.startswith("cal-"):
                    self._drop_empty_session()
                self._fail(str(e) or type(e).__name__)
            else:
                self._finished(kind, result, extra)
            self._show_state()

    def _analyse(self, kind: str, take: ra.Take, extra: dict) -> None:
        cap, start_s, fs = take.capture, take.start_s, take.fs
        extra = dict(extra, glitches=take.glitches)
        if kind == "level":
            plan, clock, level = extra["plan"], self.clock, self.level_db
            self._submit(kind, lambda: rm.level_check(cap, plan, fs, clock, level), extra)
        elif kind.startswith("cal-"):
            if self.session is None:
                self.session = rm.Session.new(self.setup(), self.plan(), fs)
            session = self.session
            self._submit(kind, lambda: session.add_calibration(cap, extra["which"], start_s), extra)
        elif kind == "spot":
            session = self.session
            self._submit(kind, lambda: session.add_spot(cap, start_s, extra["mic_height_m"]), extra)
        elif kind == "redo":
            session = self.session
            self._submit(kind, lambda: session.redo_spot(extra["spot_id"], cap, start_s, extra["mic_height_m"]),
                         extra)
        self._say("Working it out…")
        self._show_state()

    def _drop_empty_session(self) -> None:
        """A failed first calibration: forget the session it started, so Louder/Quieter and the setup stay usable,
        and remove its folder when it holds only session.json (so it never becomes the 'latest' map); any other
        file in it is kept."""
        s = self.session
        if s is None or s.calibrations or s.spots:
            return
        self.session = None
        try:
            if [p.name for p in s.folder.iterdir()] == ["session.json"]:
                (s.folder / "session.json").unlink()
                s.folder.rmdir()
        except OSError:
            pass

    def _finished(self, kind: str, result, extra: dict) -> None:
        self.error = ""
        glitch = (" " + _warn("The sound card skipped some samples during that recording: do it again.")
                  if extra.get("glitches") else "")
        if kind == "level":
            self.level = result
            if result.ok:
                head = f"Good: echoes {result.echo_snr_db:.0f} dB clear"
            elif result.clipped:
                head = f"Too loud: try {result.suggested_level_db:.0f} dBFS"
            else:
                head = f"Too quiet ({result.echo_snr_db:.0f} dB): try {result.suggested_level_db:.0f} dBFS"
            self.level_out.setText(f"<b style='color:{theme.GOOD if result.ok else theme.WARN}'>{head}</b>" + glitch)
            self.level_out.setToolTip(f"{result.advice} 30 dB or more is needed. The direct sound is "
                                      f"{result.snr_db:.0f} dB above the background. Suggested level: "
                                      f"{result.suggested_level_db:.0f} dBFS.")
            self._say("Level is fine: calibrate next." if result.ok else
                      "Use Louder or Quieter and check again, or calibrate.")
        elif kind.startswith("cal-"):
            self.calibrations[result.which] = result
            self._show_calibrations(glitch)
            self._say("Calibrated. " + ("Now capture the spots." if result.which == "start"
                                        else "Press Map to find the walls."))
            self._draw_coverage()
        elif kind in ("spot", "redo"):
            self.spot_results[result.spot_id] = result
            self._fill_spots(result.spot_id)
            self._show_spot(result, glitch)
            self.tabs.setCurrentIndex(0)
            n = len(self.spot_results)
            if n < MIN_SPOTS:
                more = f"{MIN_SPOTS - n} more to go before the map."
            elif self._wants_end_calibration():
                more = "Calibrate again (mic at the left speaker), then Map."
            else:
                more = f"Press Map whenever you like ({GOOD_SPOTS[0]}–{GOOD_SPOTS[1]} spots is best)."
            self._say(f"{result.spot_id} done ({'fine' if result.quality.ok else 'see its problems under Spots'}). "
                      + more)
            self._draw_coverage()
        elif kind in ("map", "open"):
            if kind == "open":
                self.session, result = result
                self.opened = True
                self.calibrations = dict(result.calibrations)
                self.files_out.setText(f"Opened {_when(self.session.folder)}")
                self.files_out.setToolTip(str(self.session.folder))
                self.inspector.show_page("measure")
                if self._user_setup is None:             # the user's own values come back with the next session
                    self._user_setup = self._setup_values()
                self._show_setup(self.session.setup)
            self.map_result = result
            self.spot_results = {s.spot_id: s for s in result.spots}
            self._fill_spots(None)
            self._show_calibrations("")
            self._draw_coverage()
            self._draw_map(result)
            self.tabs.setCurrentIndex(2)
            self._say(f"Map ready: {_walls(len(result.walls))}"
                      + (", the ceiling" if result.ceiling is not None else "") + " found."
                      + (" Rebuilt without playing any sound." if kind == "open" else ""))

    def _say(self, text: str, tip: str = "") -> None:
        self._say_html(html.escape(text), tip)

    def _say_html(self, text: str, tip: str = "") -> None:
        self.status.setText(text)
        self.status.setToolTip(tip)

    def _fail(self, text: str) -> None:
        """A failure, in amber (red is only for recording, clipping and Stop)."""
        self.error = text
        self._say_html(_warn(text))

    # ==== showing results ===========================================================================
    def _show_calibrations(self, glitch: str) -> None:
        lines, tips = [], []
        for which in ("start", "end"):
            c = self.calibrations.get(which)
            if c is None:
                continue
            spacing = (f"speakers {ft_in(c.spacing_m)} apart" if math.isfinite(c.spacing_m)
                       else "speaker spacing not measured")
            line = f"<b>{which.capitalize()}:</b> {c.latency_s * 1000:.1f} ms · {c.snr_db:.0f} dB clear"
            tip = (f"{which.capitalize()}: delay {c.latency_s * 1000:.1f} ms, {spacing}, sweeps "
                   f"{c.snr_db:.0f} dB above the background")
            if self.clock == rm.SEPARATE and abs(c.rate_ppm) > 0:
                line += f" · {c.rate_ppm:+.0f} ppm"
                tip += f", clocks {c.rate_ppm:+.0f} ppm apart"
            lines.append(line + "".join(" " + _warn(p) for p in c.problems))
            tips.append(f"<p>{html.escape(tip)}.</p>")
        self.cal_out.setText("<br>".join(lines) + glitch)
        self.cal_out.setToolTip("".join(tips))

    def _fill_spots(self, select: str | None) -> None:
        self.spot_list.blockSignals(True)
        self.spot_list.clear()
        for sid, r in self.spot_results.items():
            if r.position_m is None:
                where = "not found"
            else:
                where = f"{r.position_m[0] / FOOT:+.1f} ft across, {r.position_m[1] / FOOT:.1f} ft out"
            item = QListWidgetItem(f"{sid} · {where}" + ("" if r.quality.ok else " · redo"))
            item.setData(Qt.ItemDataRole.UserRole, sid)
            if not r.quality.ok:
                item.setForeground(pg.mkColor(theme.WARN))
                item.setToolTip("Had problems: " + " ".join(r.quality.problems))
            self.spot_list.addItem(item)
            if sid == select:
                self.spot_list.setCurrentItem(item)
        self.spot_list.blockSignals(False)

    def _spot_picked(self, item, _previous=None) -> None:
        if item is None:
            return
        r = self.spot_results.get(item.data(Qt.ItemDataRole.UserRole))
        if r is not None:
            self._show_spot(r, "")
        self._show_state()

    def _show_spot(self, r: rm.SpotResult, glitch: str) -> None:
        q = r.quality
        fit = ("not fitted" if not math.isfinite(q.fit_residual_cm) else
               f"fits within {max(q.fit_residual_cm / 2.54, 0.1):.1f} in")
        where = ("couldn't be placed" if r.position_m is None else
                 f"{r.position_m[0] / FOOT:+.1f} ft across, {r.position_m[1] / FOOT:.1f} ft out, "
                 f"mic {ft_in(r.mic_height_m)} up")
        text = (f"<b>{html.escape(r.spot_id)}</b>: {where}<br>Signal {q.snr_db:.0f} dB above the background · "
                f"repeats agree {q.consistency * 100:.0f}% · position {fit}")
        text += "".join("<br>" + _warn(p) for p in q.problems) + glitch
        self.quality_out.setText(text)
        p = self.profile_plot
        p.clear()
        p.setTitle(f"Echo profile · {html.escape(r.spot_id)}")
        peaks = []
        for k, prof in enumerate(r.profiles):
            m = np.asarray(prof.extra_m, float)
            keep = (m >= 0) & (m <= rm.MAX_EXTRA_M)
            p.plot(m[keep] / FOOT, np.asarray(prof.level_db, float)[keep],
                   pen=pg.mkPen(SPEAKER_COLOURS[k], width=1.5), name=f"{prof.speaker} speaker")
            peaks += [(pk.extra_m, pk.level_db, k, pk.label)
                      for pk in sorted(prof.peaks, key=lambda e: -e.level_db)[:PROFILE_LABELS]]
        last = [-math.inf] * len(LABEL_ROWS_DB)
        key, details = [], []
        for m, y, k, name in sorted(peaks):                           # the top peaks, labelled in rows above
            x, colour = m / FOOT, "#%02x%02x%02x" % SPEAKER_COLOURS[k]
            key.append(f"<span style='color:{colour}'>{ft_in(m)}</span>")
            details.append(f"{ft_in(m)} ({m * 100:.0f} cm), {rm.SPEAKERS[k]} speaker, {y:.0f} dB"
                           + (f": {name}" if name else ""))
            p.plot([x], [y], pen=None, symbol="o", symbolSize=6, symbolBrush=SPEAKER_COLOURS[k])
            row = next((i for i in range(len(last)) if x - last[i] >= LABEL_GAP_FT), None)
            if row is None or x > PROFILE_FT:                         # no room for its label: the key lists it
                continue
            last[row] = x
            top = LABEL_ROWS_DB[row]
            p.plot([x, x], [y, top], pen=pg.mkPen(SPEAKER_COLOURS[k], width=1, style=Qt.PenStyle.DotLine))
            edge = 0.0 if x < 0.7 else 1.0 if x > PROFILE_FT - 0.7 else 0.5
            t = pg.TextItem(ft_in(m), color=SPEAKER_COLOURS[k], anchor=(edge, 1.0))
            t.setPos(x, top)
            p.addItem(t)
        self.profile_key.setText("Strongest echoes: " + " · ".join(key))
        named = any(n for *_, n in peaks)
        self.profile_tip.setToolTip("How much farther each echo travelled than the direct sound.\n" + "\n".join(details)
                                    + ("" if named else "\nMap names the surfaces they came from."))
        self.profile_tip.show()
        p.setXRange(0, PROFILE_FT, padding=0)
        p.setYRange(-60, PROFILE_TOP_DB, padding=0)

    def _measured_spacing(self) -> float | None:
        """The speaker spacing (m) the map or the calibrations measured, if any."""
        if self.map_result is not None:
            return float(self.map_result.spacing_m)
        got = [c.spacing_m for c in self.calibrations.values() if math.isfinite(c.spacing_m)]
        return float(np.mean(got)) if got else None

    def _speakers_m(self) -> np.ndarray | None:
        if self.map_result is not None:
            return np.asarray(self.map_result.speakers_m)
        setup = self.session.setup if self.session is not None else self.setup()
        spacing = setup.spacing_m or self._measured_spacing()
        return None if not spacing else rm.speaker_positions(setup, spacing)

    def _draw_speakers(self, plot: pg.PlotWidget) -> None:
        """The speakers (when their spacing is known) as squares marked L and R (no legend box over the plot)."""
        spk = self._speakers_m()
        if spk is None:
            return
        for k, letter in ((rm.LEFT, "L"), (rm.RIGHT, "R")):
            x, y = spk[k, 0] / FOOT, spk[k, 1] / FOOT
            plot.plot([x], [y], pen=None, symbol="s", symbolSize=16, symbolBrush=SPEAKER_COLOURS[k],
                      name=f"{rm.SPEAKERS[k]} speaker")
            t = pg.TextItem(html=f"<span style='color:{theme.PLOT_BG}; font-weight:600'>{letter}</span>",
                            anchor=(0.5, 0.5))
            t.setPos(x, y)
            plot.addItem(t)

    def _draw_points(self, plot: pg.PlotWidget) -> None:
        self._draw_speakers(plot)
        for sid, r in self.spot_results.items():
            if r.position_m is None:
                continue
            x, y = r.position_m[0] / FOOT, r.position_m[1] / FOOT
            colour = theme.GOOD if r.quality.ok else theme.WARN
            plot.plot([x], [y], pen=None, symbol="o", symbolSize=10, symbolBrush=colour)
            t = pg.TextItem(sid.replace("spot-", ""), color=theme.TEXT, anchor=(-0.2, 0.5))
            t.setPos(x, y)
            plot.addItem(t)

    @staticmethod
    def _pin_empty(plot: pg.PlotWidget) -> None:
        """A room-sized view while there is nothing to fit (not 0-1 ft around nothing)."""
        (x0, x1), (y0, y1) = EMPTY_RANGE_FT
        plot.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)

    def _draw_coverage(self) -> None:
        """Coverage, and the Map tab until there is a map (the speakers alone, in a room-sized view)."""
        p = self.coverage_plot
        p.clear()
        self._draw_points(p)
        n = sum(r.position_m is not None for r in self.spot_results.values())
        if n < MIN_SPOTS:
            ask = f"{n} of {MIN_SPOTS} spots needed for a map."
        elif n < GOOD_SPOTS[0]:
            ask = f"{n} spots: enough for a map; {GOOD_SPOTS[0]}–{GOOD_SPOTS[1]} make it better."
        else:
            ask = f"{n} spots: plenty."
        self.coverage_text.setText(ask)
        if n:
            p.autoRange()
        else:
            self._pin_empty(p)
        if self.map_result is None:
            self.map_plot.clear()
            self._draw_speakers(self.map_plot)
            self._pin_empty(self.map_plot)

    def _draw_map(self, res: rm.MapResult) -> None:
        p = self.map_plot
        p.clear()
        hm = res.heatmap
        if hm is not None and hm.values.size:
            v = np.asarray(hm.values, float)
            lut = pg.colormap.get("inferno").map(np.linspace(0.0, 1.0, 256), mode="byte").astype(np.ubyte)
            idx = np.clip(np.nan_to_num(v, nan=0.0) * 255, 0, 255).astype(int)
            rgba = lut[idx]
            rgba[..., 3] = np.where(np.isfinite(v), 255, 0)
            img = pg.ImageItem(rgba, axisOrder="row-major")
            dx = float(hm.x_m[1] - hm.x_m[0]) if len(hm.x_m) > 1 else 0.05
            dy = float(hm.y_m[1] - hm.y_m[0]) if len(hm.y_m) > 1 else 0.05
            img.setRect(QRectF((hm.x_m[0] - dx / 2) / FOOT, (hm.y_m[0] - dy / 2) / FOOT,
                               len(hm.x_m) * dx / FOOT, len(hm.y_m) * dy / FOOT))
            p.addItem(img)
        for w in res.walls:
            n = w.normal
            foot = n * w.distance_m
            along = np.array([-n[1], n[0]])
            ends = np.array([foot - 12 * along, foot + 12 * along]) / FOOT
            p.plot(ends[:, 0], ends[:, 1], pen=pg.mkPen("w", width=2))
        self._draw_points(p)
        xs = [r.position_m[0] for r in res.spots if r.position_m is not None] + list(res.speakers_m[:, 0])
        ys = [r.position_m[1] for r in res.spots if r.position_m is not None] + list(res.speakers_m[:, 1])
        for w in res.walls:
            f = w.normal * w.distance_m
            xs.append(f[0])
            ys.append(f[1])
        if hm is not None:
            xs += [hm.x_m[0], hm.x_m[-1]]
            ys += [hm.y_m[0], hm.y_m[-1]]
        p.setXRange(min(xs) / FOOT - 1, max(xs) / FOOT + 1)
        p.setYRange(min(ys) / FOOT - 1, max(ys) / FOOT + 1)
        lines = [f"<b>{_walls(len(res.walls))} found</b>", f"<span style='color:{theme.MUTED}'>From the middle "
                 "between the speakers</span>"]
        for w in res.walls:
            lines.append(f"{html.escape(w.label.capitalize())}: {ft_in(w.distance_m)}")
        if res.ceiling is not None:
            lines.append(f"Ceiling: {ft_in(res.ceiling.height_m)} above the floor")
        size = res.room_size()
        if "width_m" in size or "depth_m" in size:
            dims = [ft_in(size[k]) for k in ("width_m", "depth_m") if k in size]
            lines.append("Room about " + " × ".join(dims))
        lines.append(f"Speakers {ft_in(res.spacing_m)} apart")
        self.map_text.setText("<br>".join(lines))
        self.heat_row.setVisible(hm is not None)
        if hm is not None:
            self.heat_tip.setToolTip(hm.note.replace(" " + rm.DESK_NOTE, ""))
        desk = hm is not None and rm.DESK_NOTE in hm.note        # every spot at one height: a real gap in the map
        self.height_line.setToolTip(rm.DESK_NOTE if desk else ABOVE_BELOW_NOTE)
        self.height_line.setStyleSheet(f"color: {theme.WARN if desk else theme.MUTED};")
        self.height_line.show()
        self.map_notes.setText("<br>".join(_warn(n) for n in res.notes))
        self.map_notes.setVisible(bool(res.notes))

    # ==== state ======================================================================================
    def _wants_end_calibration(self) -> bool:
        """Separate clocks drift: once there are enough spots, calibrate again before the map."""
        return (self.clock == rm.SEPARATE and "start" in self.calibrations and "end" not in self.calibrations
                and len(self.spot_results) >= MIN_SPOTS and self.map_result is None and not self.opened)

    def _show_state(self) -> None:
        busy, live = self.busy, self.audio is not None
        has_cal = bool(self.calibrations) and self.session is not None
        n = len(self.spot_results)
        stop = self._stop_btn if self._countdown is not None or self._take is not None else None
        self.output_combo.setEnabled(not live and not busy)
        locked = self.session is not None
        for w in (self.spacing_auto, self.speaker_h):
            w.setEnabled(not locked and not busy)
        measured = self._measured_spacing()
        if self.spacing_auto.isChecked() and measured is not None:     # the greyed box shows what was measured
            self.spacing_in.setValue(measured / INCH)
        self.spacing_in.setEnabled(not locked and not busy and not self.spacing_auto.isChecked())
        self.mic_h.setEnabled(not self.opened)
        self.start_btn.setEnabled(not live and not busy)
        self.start_btn.setText("Session open" if live else "Start session")
        self.level_text.setText(f"{self.level_db:.0f} dBFS")
        self.level_check_btn.setEnabled(stop is self.level_check_btn or (live and not busy))
        self.level_check_btn.setText("Stop" if stop is self.level_check_btn else "Check level")
        self.louder_btn.setEnabled(live and not busy and self.session is None and self.level_db < LEVEL_RANGE_DB[1])
        self.quieter_btn.setEnabled(live and not busy and self.session is None and self.level_db > LEVEL_RANGE_DB[0])
        again = self._next_calibration() == "end"
        self.cal_btn.setEnabled(stop is self.cal_btn or (live and not busy))
        self.cal_btn.setText("Stop" if stop is self.cal_btn else "Calibrate again" if again else "Calibrate")
        self.cal_btn.setToolTip(END_CALIBRATION_TIP if again else rm.CALIBRATION_HINT)
        self.capture_btn.setEnabled(stop is self.capture_btn or (live and not busy and has_cal))
        self.capture_btn.setText("Stop" if stop is self.capture_btn else "Capture spot")
        item = self.spot_list.currentItem()
        picked = None if item is None else self.spot_results.get(item.data(Qt.ItemDataRole.UserRole))
        self.redo_btn.setEnabled(stop is self.redo_btn or (live and not busy and has_cal and item is not None
                                                           and not self.opened))
        self.redo_btn.setText("Stop" if stop is self.redo_btn else "Redo this spot")
        self.map_btn.setEnabled(not busy and self.session is not None and n >= MIN_SPOTS and not self.opened)
        self.map_btn.setText(f"Map ({n}/{MIN_SPOTS} spots)" if n < MIN_SPOTS else "Map")
        self.finish_btn.setEnabled(live and not busy)
        self.save_btn.setEnabled(not busy and self.session is not None)
        self.save_btn.setText("Save map" if self.map_result is not None else "Save")
        self.save_btn.setToolTip("Save the map's picture (map.png) and numbers (map.json) in the session's folder."
                                 if self.map_result is not None else
                                 "Save the session in its folder (it's also saved as it goes). Once there is a map, "
                                 "this adds its picture and numbers.")
        self.open_btn.setEnabled(not busy)
        self.progress.setVisible(stop is not None)
        self.plate.setVisible(stop is not None)
        self.plate.raise_()
        self.spots_empty.setVisible(self.spot_list.count() == 0)
        for label in (self.level_out, self.cal_out, self.quality_out, self.files_out):     # no gap where empty
            label.setVisible(bool(label.text()))
        if stop is not None:
            nxt = None
        elif not live and self.session is None and not self.opened:
            nxt = self.start_btn
        elif live and self.session is None and self.level is None:
            nxt = self.level_check_btn
        elif live and not has_cal:
            nxt = self.cal_btn
        elif live and n < MIN_SPOTS:
            nxt = self.capture_btn
        elif live and self._wants_end_calibration():
            nxt = self.cal_btn
        elif self.map_btn.isEnabled() and self.map_result is None:
            nxt = self.map_btn
        elif not live and not self.opened and n < MIN_SPOTS:          # a stopped session too small to map
            nxt = self.start_btn
        else:
            nxt = None
        for b in (self.start_btn, self.level_check_btn, self.cal_btn, self.capture_btn, self.map_btn):
            _set_role(b, "danger" if b is stop else "primary" if b is nxt else "")
        bad = picked is not None and not picked.quality.ok and self.redo_btn.isEnabled()
        _set_role(self.redo_btn, "danger" if stop is self.redo_btn else "primary" if bad else "")

    # ==== settings and closing =========================================================================
    def _restore_settings(self) -> None:
        s = self.settings
        if s is None:
            return
        name = s.value("roommap/output", "", type=str)
        i = next((k for k, d in enumerate(self.outputs) if d.name == name), -1)
        if i >= 0:
            self.output_combo.setCurrentIndex(i)
        self.spacing_auto.setChecked(s.value("roommap/spacing_auto", True, type=bool))
        self.spacing_in.setValue(s.value("roommap/spacing_in", self.spacing_in.value(), type=float))
        self.speaker_h.setValue(s.value("roommap/speaker_height_in", self.speaker_h.value(), type=float))
        self.mic_h.setValue(s.value("roommap/mic_height_in", self.mic_h.value(), type=float))

    def _save_settings(self) -> None:
        """The Setup values as the user left them (not an opened session's, which the boxes may be showing)."""
        s = self.settings
        if s is None:
            return
        if self.output is not None:
            s.setValue("roommap/output", self.output.name)
        for key, value in (self._user_setup or self._setup_values()).items():
            s.setValue(f"roommap/{key}", value)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.parent() and event.type() == QEvent.Type.Close:
            self.close()
        return False

    def closeEvent(self, event) -> None:
        self._save_settings()
        self.finish_session()
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self.parent() is not None:
            self.parent().removeEventFilter(self)
        super().closeEvent(event)


# ==== the live window's experiment entry ==============================================================
def open_button(win) -> QPushButton:
    """'Open Room map' for the Guided experiments page (shown for entries with `opens`)."""
    btn = primary_button("Open Room map")
    btn.setToolTip("Opens the Room map window. The live picture keeps running.")
    btn.clicked.connect(lambda: show_for(win))
    return btn


def show_for(win) -> RoomMapWindow:
    """Show the live window's Room map window (one per live window), using its mic."""
    rmw = getattr(win, "roommap_window", None)
    if rmw is None:
        inp = getattr(win, "input", None)
        mic, channel = (inp.device, inp.channel) if inp is not None else (None, 0)
        if mic is None:
            devices = audio_io.input_devices()
            mic = audio_io.default_input(devices)
        rmw = RoomMapWindow(mic, channel, settings=getattr(win, "settings", None), parent=win)
        rmw.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        rmw.destroyed.connect(lambda *_: setattr(win, "roommap_window", None))
        win.roommap_window = rmw
    rmw._use_live_input()
    rmw.show()
    rmw.raise_()
    rmw.activateWindow()
    return rmw
