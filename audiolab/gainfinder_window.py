"""The Gain finder window and its live-window pieces (the toolbar headroom readout, the Mic page's Gain section).

The run: setup -> each knob mark (a quiet 1 kHz tone, a settle, RECORD_S of the room through an engine sink, tone
off), with the loud-sounds sample (Record or Skip) after MIN -> the result. Back and Redo per mark; Done turns the
headroom readout on. The live picture keeps running; measuring runs on a worker thread. The maths and the saved
sessions are in gainfinder.py. The readout is a `gainfinder.HeadroomMeter` engine sink with a toolbar label.
Layout: the plots on the left, the steps in a right-hand inspector column, as in the live window.
"""

from __future__ import annotations

import html
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QMainWindow, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QWidgetAction)

from . import audio_io, chat_gui, paths, theme
from . import gainfinder as gf
from .inspector import field_row, info_tip, page_box, primary_button
from .widgets import divider, fit_screen, hbox, muted_label, section_label

SHOW_KEY = "gain/show_headroom"         # the toolbar readout (off until a run finishes)
TONE_KEY = "gain/tone_db"               # the test tone's level (dBFS out of the speakers)
LAST_KEY = "gain/last"                  # the last run's verdict and when: "<verdict> (YYYY-MM-DD HH:MM)"
LABEL_EVERY_S = 0.25                    # the readout changes at most this often
TONE_RANGE_DB = (-70.0, -10.0)
RUN_STEPS = ("min", "loud", "1/4", "1/2", "3/4", "max")        # the order the user is walked through
MARK_COLOURS = ((124, 196, 255), (62, 207, 142), (245, 185, 66), (255, 140, 90), (255, 92, 92))
COLUMNS = ("Knob", "Gain", "Tone above floor", "Floor near 1 kHz", "Loudest peak", "Loud sounds peak")
FLOOR_TICKS_HZ = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
INTRO = ("Finds the best place for your mic's gain knob: enough gain to lift quiet sounds above the electronic "
         "hiss, and no more, so loud sounds still have room before they clip.\n\n"
         "You turn the knob to five marks (MIN, 1/4, 1/2, 3/4, MAX). At each one the speakers play a quiet 1 kHz "
         "tone while the app records the room. After MIN it asks for a few seconds of your normal loud sounds "
         "(typing, talking).\n\n"
         "Until the end, leave the mic, the speakers, their volume and the Windows recording level as they are.")
COLUMN_W = 340                          # the step column, as wide as the live window's inspector
READOUT_STYLE = "color: {colour}; padding: 0 4px 0 8px;"   # the toolbar headroom label, like the mic name beside it
READOUT_STATES = ("Headroom 88 dB", "Headroom 0 dB (clipped)", "Headroom — (silent)")   # its widest texts
TONE_TIP = ("How loud the 1 kHz test tone plays (0 dBFS = as loud as the computer can); it stays the same for the "
            "whole run. Keep it quiet: just clearly visible at MIN.")
TONE_MISSING = "Couldn't hear the test tone: turn the speakers up or raise Test tone, then Record again."
TABLE_ROWS = 5                          # the table shows every mark without scrolling
FLOOR_SPAN_DB = 30.0                    # the floor plot's smallest y span (flat hiss stays flat)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _step_name(step: str) -> str:
    return "Loud sounds" if step == "loud" else gf.label(step)


def _db(v: float | None, unit: str = "dB", sign: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:+.1f} {unit}" if sign else f"{v:.1f} {unit}"


def _reason(e: BaseException) -> str:
    """An exception in plain words: an OSError's text without '[Errno 28]'."""
    return getattr(e, "strerror", None) or str(e)


def _tone_db(value) -> float:
    """The saved test-tone level; a damaged, non-finite or out-of-range value gives the quiet default."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return gf.TONE_DB
    return v if math.isfinite(v) and TONE_RANGE_DB[0] <= v <= TONE_RANGE_DB[1] else gf.TONE_DB


def _last_text(saved: str) -> tuple[str, str]:
    """A saved gain/last "<verdict> (YYYY-MM-DD HH:MM)" as the Mic page's line ("Last: knob at 3/4 · 5 Nov 00:31")
    and the verdict (its tooltip)."""
    verdict, when = saved, ""
    if saved.endswith(")") and " (" in saved:
        head, stamp = saved[:-1].rsplit(" (", 1)
        try:
            d = datetime.strptime(stamp, "%Y-%m-%d %H:%M")
        except ValueError:
            pass
        else:
            verdict, when = head, f"{d.day} {_MONTHS[d.month - 1]} {d:%H:%M}"
    words = verdict.removeprefix("Set the knob to ").removeprefix("at least ").replace("(", " ").split()
    mark = words[0].rstrip(".,") if verdict.startswith("Set the knob to ") and words else ""
    what = (f"knob at {mark}" if mark in {gf.label(p) for p in gf.POSITIONS} else
            "no recommendation" if verdict.startswith("No recommendation") else verdict)
    return (f"Last: {what} · {when}" if when else f"Last: {what}"), verdict


def _short_path(path) -> str:
    """The session folder from the recordings folder's parent down (the full path is the tooltip)."""
    try:
        return str(path.relative_to(paths.RECORDINGS.parent))
    except ValueError:
        return str(path)


def _plot(name: str, left: str, bottom: str) -> pg.PlotWidget:
    w = pg.PlotWidget()
    w.setMenuEnabled(False)
    w.setFocusPolicy(Qt.FocusPolicy.NoFocus)        # a picture, not a Tab stop
    w.setAccessibleName(name)
    w.showGrid(x=True, y=True, alpha=0.15)
    w.setLabel("left", left)
    w.setLabel("bottom", bottom)
    w.setMinimumHeight(150)
    return w


def _knob_axis(w: pg.PlotWidget) -> None:
    w.getAxis("bottom").setTicks([[(i, gf.label(p)) for i, p in enumerate(gf.POSITIONS)]])
    w.setXRange(-0.3, len(gf.POSITIONS) - 0.7, padding=0)


class Take:
    """Engine sink for one recording: skips the first `skip` samples (the tone settling in), keeps the next
    `keep`. Written by the analysis thread; the GUI reads `count`/`done` and, once done, `samples()`."""

    def __init__(self, skip: int, keep: int):
        self.skip, self.keep = int(skip), int(keep)
        self.count = 0
        self.chunks: list[np.ndarray] = []
        self.done = False

    def write(self, x: np.ndarray) -> None:
        if self.done:
            return
        start = self.count
        self.count += len(x)
        lo, hi = max(0, self.skip - start), min(len(x), self.skip + self.keep - start)
        if hi > lo:
            self.chunks.append(np.array(x[lo:hi], np.float32))
        if self.count >= self.skip + self.keep:
            self.done = True

    @property
    def fraction(self) -> float:
        return min(1.0, self.count / max(1, self.skip + self.keep))

    def samples(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)


class GainFinderWindow(QMainWindow):
    """The guided run. Its steps can also be driven directly: `start()`, `record()`, `skip_loud()`, `redo(position)`,
    `back()`, `cancel()`, `finish()`; state in `step`, `busy`, `result`, `session`, `tone`."""

    def __init__(self, win, record_s: float = gf.RECORD_S, loud_s: float = gf.LOUD_S, settle_s: float = gf.SETTLE_S):
        super().__init__(win)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle("Gain finder · Audio Lab")
        fit_screen(self, 1400, 900)                     # the plots and the column stretch
        self.win = win
        self.record_s, self.loud_s, self.settle_s = float(record_s), float(loud_s), float(settle_s)
        self.tone = audio_io.TonePlayer()       # the gain finder's own test tone (never the manual one)
        self.tone.freq, self.tone.sweep = gf.TONE_HZ, False
        self.tone_db = _tone_db(win.settings.value(TONE_KEY, gf.TONE_DB))
        self.session: gf.Session | None = None
        self.result: gf.GainResult | None = None
        self.step = "setup"
        self.loud_state: str | None = None      # None (not yet), "measured" or "skipped"
        self._revisited = False                 # this step was reached by Redo or Back (the knob may be anywhere)
        self.started_note = ""                  # what Start turned off
        self.message = ""                       # the newest problem or event, plain English
        self._input = None                      # the live input this run records from
        self._take: tuple[str, Take] | None = None
        self._job: tuple[str, Future] | None = None
        self._paused_monitor = False            # this run paused the Room monitor (and resumes it)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        for page in (self._setup_card(), self._step_card(), self._result_card(), self._marks_card()):
            lay.addWidget(page)
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        column = QFrame()
        column.setObjectName("inspector")
        column.setFixedWidth(COLUMN_W)
        col = QVBoxLayout(column)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(scroll)

        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self._plots(), 1)
        row.addWidget(column)
        self.setCentralWidget(central)
        self._show_state()

    # ==== layout ==================================================================================
    def _setup_card(self) -> QWidget:
        self.setup_card, lay = page_box()
        title = QLabel("Gain finder")
        title.setObjectName("title")
        lay.addLayout(hbox(title, info_tip(INTRO), None))
        lay.addWidget(muted_label("Make the room quiet, then press Start."))
        self.tone_spin = self._tone_box()
        lay.addLayout(field_row("Test tone", self.tone_spin, TONE_TIP))
        self.start_btn = primary_button("Start")
        self.start_btn.clicked.connect(self.start)
        lay.addWidget(self.start_btn)
        self.setup_note = muted_label()
        self.setup_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.setup_note)
        return self.setup_card

    def _step_card(self) -> QWidget:
        self.step_card, lay = page_box()
        self.step_title = QLabel()
        self.step_title.setObjectName("title")
        self.step_count = muted_label(wrap=False)
        lay.addLayout(hbox(self.step_title, None, self.step_count))
        self.step_text = QLabel()
        self.step_text.setWordWrap(True)
        lay.addWidget(self.step_text)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress_text = muted_label()
        lay.addWidget(self.progress)
        lay.addWidget(self.progress_text)
        self.step_tone = self._tone_box()        # offered while no mark has heard the tone yet
        self.step_tone.valueChanged.connect(self._set_tone_db)
        self.step_tone_row = QWidget()
        self.step_tone_row.setLayout(field_row("Test tone", self.step_tone, TONE_TIP))
        lay.addWidget(self.step_tone_row)
        self.record_btn = primary_button("Record")
        self.record_btn.clicked.connect(self.record)
        lay.addWidget(self.record_btn)
        self.skip_btn = QPushButton("Skip")
        self.skip_btn.setToolTip("Don't record loud sounds. The result then can't check that they stay at or below "
                                 "-6 dBFS: watch the headroom readout instead.")
        self.skip_btn.clicked.connect(self.skip_loud)
        self.back_btn = QPushButton("Back")
        self.back_btn.setToolTip("Go back one step to record it again.")
        self.back_btn.clicked.connect(self.back)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Stop the run. Marks already recorded stay saved.")
        self.cancel_btn.clicked.connect(lambda: self.cancel())
        lay.addLayout(hbox(self.back_btn, self.skip_btn, None, self.cancel_btn))
        self.mark_text = muted_label()
        self.mark_text.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.mark_text)
        return self.step_card

    def _tone_box(self) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(*TONE_RANGE_DB)
        box.setDecimals(0)
        box.setSingleStep(5)
        box.setSuffix(" dBFS")
        box.setValue(self.tone_db)
        box.setToolTip(TONE_TIP)
        box.setAccessibleName("Test tone")
        return box

    def _result_card(self) -> QWidget:
        self.result_card, lay = page_box()
        self.verdict_label = QLabel()
        self.verdict_label.setWordWrap(True)
        f = QFont(self.verdict_label.font())
        f.setPointSizeF(f.pointSizeF() * 1.3)
        f.setBold(True)
        self.verdict_label.setFont(f)
        self.verdict_label.setStyleSheet(f"color: {theme.GOOD};")
        self.verdict_tip = info_tip("")             # why: the engine's lines and every note
        verdict_row = QHBoxLayout()
        verdict_row.setContentsMargins(0, 0, 0, 0)
        verdict_row.setSpacing(8)
        verdict_row.addWidget(self.verdict_label, 1)
        verdict_row.addWidget(self.verdict_tip, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(verdict_row)
        self.lines_label = muted_label()            # one short line: the recommended mark's numbers
        self.notes_label = QLabel()                 # the first warning that the verdict doesn't already say
        self.notes_label.setWordWrap(True)
        self.notes_label.setStyleSheet(f"color: {theme.WARN};")
        self.folder_label = muted_label()
        self.done_btn = primary_button("Done")
        self.done_btn.setToolTip("Close the gain finder and show the headroom readout next to the level meter.")
        self.done_btn.clicked.connect(self.finish)
        for w in (self.lines_label, self.notes_label, self.folder_label, self.done_btn):
            lay.addWidget(w)
        return self.result_card

    def _marks_card(self) -> QWidget:
        self.marks_card, lay = page_box()
        lay.addWidget(divider())
        lay.addWidget(section_label("Marks"))
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(theme.ROW_GAP)
        grid.setColumnStretch(1, 1)
        self.mark_rows: dict[str, tuple[QLabel, QPushButton]] = {}
        for row, step in enumerate(RUN_STEPS):
            status = muted_label(wrap=False)
            status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            btn = QPushButton("Redo")
            btn.setToolTip(f"Record {_step_name(step)} again (it replaces the old one).")
            btn.clicked.connect(lambda _=False, s=step: self.redo(s))
            grid.addWidget(QLabel(_step_name(step)), row, 0)
            grid.addWidget(status, row, 1)
            grid.addWidget(btn, row, 2)
            grid.setRowMinimumHeight(row, btn.sizeHint().height())      # rows keep their height when Redo hides
            self.mark_rows[step] = (status, btn)
        lay.addLayout(grid)
        return self.marks_card

    def _plots(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        self.snr_plot = _plot("Tone above the floor by knob mark", "tone above the floor (dB)", "knob position")
        self.snr_plot.setToolTip("How far the test tone stands above the noise floor at each mark. Where the line "
                                 "goes flat, more gain stops helping and only costs headroom.")
        _knob_axis(self.snr_plot)
        self.snr_plot.setYRange(0, 60, padding=0)
        self.snr_curve = self.snr_plot.plot([], [], pen=pg.mkPen(theme.CURVE, width=2), symbol="o", symbolSize=8,
                                            symbolBrush=theme.CURVE, symbolPen=None)
        self.snr_mark = pg.ScatterPlotItem(size=20, symbol="star", brush=pg.mkBrush(theme.GOOD),
                                           pen=pg.mkPen(theme.TEXT, width=1))
        self.snr_plot.addItem(self.snr_mark)
        self.snr_text = pg.TextItem("", color=theme.GOOD, anchor=(0.5, 1.6))
        self.snr_plot.addItem(self.snr_text)
        self.loud_plot = _plot("Loud sounds peak by knob mark", "loud sounds would peak at (dBFS)", "knob position")
        self.loud_plot.setToolTip("Your loud sounds, measured at MIN and scaled by the gain each mark adds. Above "
                                  "the amber line they would leave less than 6 dB before clipping.")
        _knob_axis(self.loud_plot)
        self.loud_curve = self.loud_plot.plot([], [], pen=pg.mkPen(theme.WARN, width=2), symbol="o", symbolSize=8,
                                              symbolBrush=theme.WARN, symbolPen=None)
        self.loud_mark = pg.ScatterPlotItem(size=20, symbol="star", brush=pg.mkBrush(theme.GOOD),
                                            pen=pg.mkPen(theme.TEXT, width=1))
        self.loud_plot.addItem(self.loud_mark)
        self.limit_line = pg.InfiniteLine(pos=-gf.HEADROOM_LIMIT_DB, angle=0, movable=False,
                                          pen=pg.mkPen(theme.WARN, width=1.5, style=Qt.PenStyle.DashLine),
                                          label=f"-{gf.HEADROOM_LIMIT_DB:g} dBFS",
                                          labelOpts={"color": theme.WARN, "position": 0.08})
        self.loud_plot.addItem(self.limit_line)
        self.loud_plot.setYRange(-60, 3, padding=0)
        self.loud_note = pg.TextItem("", color=theme.MUTED, anchor=(0.5, 0.5))
        self.loud_plot.addItem(self.loud_note)
        self.floor_plot = _plot("Noise floor by knob mark", "noise floor (dB/Hz)", "frequency (Hz)")
        self.floor_plot.setToolTip("The quiet room's noise floor at each mark, per third-octave band (the test "
                                   "tone left out).")
        self.floor_plot.setLogMode(x=True, y=False)
        self.floor_plot.getAxis("bottom").setTicks(
            [[(np.log10(f), f"{f // 1000}k" if f >= 1000 else str(f)) for f in FLOOR_TICKS_HZ], []])
        self.floor_plot.setXRange(np.log10(20), np.log10(20000), padding=0)
        self.floor_plot.setYRange(-150, -90, padding=0)
        # bottom-right in one row, below the curves (_draw leaves room); measured marks only
        self.floor_legend = self.floor_plot.addLegend(offset=(-10, -6), colCount=len(gf.POSITIONS))
        self.floor_curves: dict[str, pg.PlotDataItem] = {}
        for pos, colour in zip(gf.POSITIONS, MARK_COLOURS):
            self.floor_curves[pos] = self.floor_plot.plot([], [], pen=pg.mkPen(colour, width=2))
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)    # every row fits (_fit_table)
        self.table.setAccessibleName("Numbers per mark")
        self.table.setToolTip("Gain: how much louder the tone is than at the lowest mark where it was found. Tone "
                              "above floor: higher is better. Loud sounds peak: your loud sample scaled to each mark.")
        top = QHBoxLayout()
        top.addWidget(self.snr_plot)
        top.addWidget(self.loud_plot)
        lay.addLayout(top, 3)
        lay.addWidget(self.floor_plot, 3)
        self.table_empty = muted_label("Results appear after each recording.")
        self.table_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table_stack = QStackedWidget()                  # the placeholder holds the table's space
        self.table_stack.addWidget(self.table_empty)
        self.table_stack.addWidget(self.table)
        lay.addWidget(self.table_stack)
        self._fit_table()
        return w

    def _fit_table(self) -> None:
        """The table's height: the header and TABLE_ROWS rows exactly, so MAX never hides behind a scrollbar on a
        1280 x 720 screen; the floor plot takes what's left."""
        t = self.table
        t.ensurePolished()
        t.horizontalHeader().ensurePolished()
        self.table_stack.setFixedHeight(t.horizontalHeader().sizeHint().height()
                                        + TABLE_ROWS * t.verticalHeader().defaultSectionSize() + 2 * t.frameWidth())

    def showEvent(self, event) -> None:
        self._fit_table()                          # the style sheet's header padding applies once polished
        super().showEvent(event)

    # ==== the run =================================================================================
    @property
    def busy(self) -> bool:
        """Recording or measuring."""
        return self._take is not None or self._job is not None

    def _done(self, step: str) -> bool:
        if step == "loud":
            return self.loud_state is not None
        return self._measured(step) is not None

    def _measured(self, position: str) -> gf.PositionResult | None:
        if self.result is None:
            return None
        return next((p for p in self.result.positions if p.position == position), None)

    def _tone_heard(self) -> bool:
        """Some mark heard the test tone (from then on its level can't change: the gains are tone differences)."""
        return self.result is not None and any(p.tone_found for p in self.result.positions)

    def start(self) -> bool:
        """Setup -> MIN: turn off what would spoil it, pause the Room monitor, open a new session."""
        win = self.win
        if self.busy:
            return False
        if win.run is not None:
            self._say_setup("An experiment is running: stop it first.")
            return False
        inp = win.input
        if inp is None:
            self._say_setup("No microphone is open. Pick one on the Mic page first.")
            return False
        stopped = win.stop_manual_tools()
        self.tone_db = float(self.tone_spin.value())
        win.settings.setValue(TONE_KEY, self.tone_db)
        device = getattr(getattr(inp, "device", None), "name", "") or ""
        try:
            self.session = gf.Session.new(self.tone_db, int(inp.rate), device)
        except Exception as e:  # a folder that can't be made: say so
            self._say_setup(f"Couldn't start a session: {_reason(e)}")
            return False
        self._input = inp
        self.result, self.loud_state, self.message, self._revisited = None, None, "", False
        tools = ["the Play a tone tool" if s == "the test tone" else s for s in stopped]
        self.started_note = (f"Turned off {' and '.join(tools)} so {'they' if len(tools) > 1 else 'it'} "
                             "can't spoil the measurement." if tools else "")
        self._pause_monitor()
        self.step = "min"
        self._show_state()
        self._draw()
        return True

    def record(self) -> bool:
        """Record the current step: a knob mark (tone on, settle, record, tone off) or the loud sounds."""
        if self.step not in RUN_STEPS or self.busy:
            return False
        win = self.win
        inp = win.input
        if inp is None or inp is not self._input:
            self.message = "The microphone changed since Start, so this run can't continue. Start again."
            self._show_state()
            return False
        fs = int(inp.rate)
        if self.step == "loud":
            take = Take(0, round(self.loud_s * fs))
        else:
            self.tone.freq, self.tone.sweep, self.tone.level_db = gf.TONE_HZ, False, self.tone_db
            try:
                self.tone.start()
            except Exception as e:  # no speakers: say so
                self.message = f"Couldn't play the test tone: {_reason(e)}"
                self._show_state()
                return False
            take = Take(round(self.settle_s * fs), round(self.record_s * fs))
        self._pause_monitor()
        with win.engine.lock:
            win.engine.sinks.append(take)
        self._take = (self.step, take)
        self.message = ""
        self._show_state()
        return True

    def skip_loud(self) -> bool:
        """Skip the loud-sounds sample: the result says headroom wasn't checked."""
        if self.step != "loud" or self.busy:
            return False
        self._job = ("skip", self._pool.submit(self._measure, self.session, "skip", None, 0, None))
        self._show_state()
        return True

    def redo(self, step: str) -> bool:
        """Go back to a mark (or "loud") to record it again; the new recording replaces the old one."""
        if self.session is None or self.busy or step not in RUN_STEPS:
            return False
        if step == "loud" and self._measured("min") is None:
            return False
        if self._input is None or self.win.input is not self._input:
            self.message = "The microphone changed since this run, so it can't record more marks. Start again."
            self._show_state()
            return False
        self.step = step
        self._revisited = True
        self.message = ""
        self._pause_monitor()
        self._show_state()
        self._draw()                # the result's recommended mark and green row clear while re-measuring
        return True

    def back(self) -> bool:
        if self.step not in RUN_STEPS or self.busy:
            return False
        i = RUN_STEPS.index(self.step)
        if i == 0:
            return False
        return self.redo(RUN_STEPS[i - 1])

    def cancel(self, reason: str = "") -> None:
        """Stop the run: the tone off, the sink out; finished marks stay saved in the session folder."""
        measuring = self._job is not None
        self._end_run()
        self._job = None            # a running measurement still saves its mark into the session; nothing more
        if self.step != "setup":
            stopped = reason + " " if reason else "Stopped. "
            if self.session is not None and (measuring or self.session.path.exists()):
                self._say_setup(stopped + f"Marks recorded so far are saved in {_short_path(self.session.path)}.")
            else:
                self._say_setup(stopped + "Nothing was recorded.")
        self.step = "setup"
        self._show_state()

    def finish(self) -> bool:
        """Done: remember the verdict, turn the headroom readout on, close the window."""
        if self.step != "result" or self.result is None or self.busy:
            return False
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        last = f"{self.result.verdict} ({stamp})"
        self.win.settings.setValue(LAST_KEY, last)
        show_last(self.win, last)
        set_show_headroom(self.win, True)
        self._end_run()
        self.close()
        return True

    # ==== recording and measuring ==================================================================
    def _poll(self) -> None:
        self.tone.poll()
        if self._input is not None and self.win.input is not self._input:
            if self.step == "result" and not self.busy:
                self._input = None
            else:
                self.cancel("The microphone changed, so the run stopped.")
                return
        if self._take is not None:
            step, take = self._take
            if take.done:
                self._take = None
                self._drop_sink(take)
                self.tone.stop()
                quiet = self._measured("min")
                fs = int(self._input.rate)
                self._job = (step, self._pool.submit(self._measure, self.session, step, take.samples(), fs, quiet))
                self._show_state()
            else:
                self._show_progress(step, take)
        if self._job is not None and self._job[1].done():
            step, job = self._job
            self._job = None
            try:
                self.result = job.result()
            except Exception as e:  # shown in the window
                self.message = f"Couldn't measure {_step_name(step)}: {_reason(e)}"
                self._show_state()
                return
            if step == "loud":
                self.loud_state = "measured"
            elif step == "skip":
                self.loud_state = "skipped"
            self.started_note = ""          # said on the first step only
            if step == "min" and not self._tone_heard():
                self.message = TONE_MISSING     # stay on MIN: no mark's gain or tone-above-floor is known yet
            else:
                self.step = self._next_step("loud" if step == "skip" else step)
                self._revisited = False
            if self.step == "result":
                self._resume_monitor()
            self._show_state()
            self._draw()

    def _set_tone_db(self, value: float) -> None:
        """The step card's Test tone box: the run's tone level, changeable only while no mark has heard it."""
        if self.busy or self._tone_heard():
            return
        self.tone_db = float(value)
        if self.session is not None:
            self.session.tone_db = self.tone_db
        self.tone_spin.setValue(self.tone_db)
        self.win.settings.setValue(TONE_KEY, self.tone_db)

    @staticmethod
    def _measure(s: gf.Session, step: str, x: np.ndarray | None, fs: int,
                 quiet: gf.PositionResult | None) -> gf.GainResult:
        """Worker thread: measure one recording into the session, then re-analyse and save it."""
        if step == "skip":
            s.set_loud(None)
        elif step == "loud":
            s.set_loud(gf.measure_loud(x, fs, quiet), "min")
        else:
            s.add_position(step, x)
        res = s.analyse()
        s.save()
        return res

    def _next_step(self, after: str) -> str:
        pending = [s for s in RUN_STEPS if not self._done(s)]
        if not pending:
            return "result"
        later = [s for s in pending if RUN_STEPS.index(s) > RUN_STEPS.index(after)]
        return later[0] if later else pending[0]

    def _drop_sink(self, take: Take) -> None:
        with self.win.engine.lock:
            if take in self.win.engine.sinks:
                self.win.engine.sinks.remove(take)

    def _end_run(self) -> None:
        if self._take is not None:
            self._drop_sink(self._take[1])
            self._take = None
        self.tone.stop()
        self._input = None
        self._resume_monitor()

    def _pause_monitor(self) -> None:
        g = self.win.monitor_gui
        if not g.paused:
            g.set_paused(True)
            self._paused_monitor = True

    def _resume_monitor(self) -> None:
        g = self.win.monitor_gui
        if self._paused_monitor and g.paused:
            g.set_paused(False)
        self._paused_monitor = False

    # ==== showing it ==============================================================================
    def _say_setup(self, text: str) -> None:
        self.message = text
        self.setup_note.setText(text)
        self.setup_note.setVisible(bool(text))

    def _show_progress(self, step: str, take: Take) -> None:
        self.progress.setValue(round(1000 * take.fraction))
        self.progress_text.show()
        fs = self._input.rate
        if take.count < take.skip:
            self.progress_text.setText("Tone on, letting it settle…")
        else:
            left = max(0.0, (take.skip + take.keep - take.count) / fs)
            what = "Make your loud sounds now" if step == "loud" else "Recording: stay quiet"
            self.progress_text.setText(f"{what}… {math.ceil(left)} s left")

    def _step_text(self, step: str) -> str:
        if step == "loud":
            knob = "Turn the gain knob back to MIN" if self._revisited else "Leave the knob at MIN"
            return f"{knob}, press Record, then type and talk loudly for {self.loud_s:g} s."
        return f"Turn the gain knob to {gf.label(step)}, then press Record and stay quiet."

    def _step_tip(self, step: str) -> str:
        if step == "loud":
            return ("As loudly as you normally do. Only the loudness is kept, not the sound. Skip if you'd rather not: "
                    "the result then can't check that loud sounds stay at or below -6 dBFS.")
        return (f"A quiet 1 kHz tone plays while {self.record_s:g} s of the room are recorded. Don't touch the mic, "
                "the speakers or their volume.")

    def _show_state(self) -> None:
        step, busy = self.step, self.busy
        running = step in RUN_STEPS
        self.setup_card.setVisible(step == "setup")
        self.step_card.setVisible(running)
        self.result_card.setVisible(step == "result")
        self.marks_card.setVisible(self.session is not None and step != "setup")
        self.tone_spin.setEnabled(not busy)
        self.start_btn.setEnabled(not busy)
        if step == "setup" and not self.message:
            self._say_setup("")
        self.start_btn.setToolTip("Begin with the knob at MIN. The Room monitor pauses until the end. Sessions are "
                                  f"saved in {gf.folder()}.")
        if running:
            i = RUN_STEPS.index(step)
            self.step_count.setText(f"{i + 1} of {len(RUN_STEPS)}")
            self.step_title.setText("Loud sounds" if step == "loud" else f"Knob at {gf.label(step)}")
            self.step_text.setText(self._step_text(step))
            self.step_text.setToolTip(self._step_tip(step))
            self.record_btn.setText(f"Record {self.loud_s if step == 'loud' else self.record_s:g} s")
            self.record_btn.setEnabled(not busy)
            self.skip_btn.setVisible(step == "loud")
            self.skip_btn.setEnabled(not busy)
            self.back_btn.setEnabled(not busy and i > 0)
            self.progress.setVisible(busy)          # no empty track before Record
            if self._take is None:
                self.progress.setValue(1000 if self._job is not None else 0)
                self.progress_text.setText("Measuring…" if self._job is not None else self.message)
            problem = not busy and bool(self.message)
            self.progress_text.setStyleSheet(f"color: {theme.WARN};" if problem else "")
            self.progress_text.setVisible(bool(self.progress_text.text()))
            # the tone level can still change while no mark has heard it (TONE_MISSING says to raise it)
            self.step_tone_row.setVisible(step == "min" and self.result is not None and not self._tone_heard())
            self.step_tone.setEnabled(not busy)
            if self.step_tone.value() != self.tone_db:
                self.step_tone.blockSignals(True)
                self.step_tone.setValue(self.tone_db)
                self.step_tone.blockSignals(False)
            parts = [html.escape(self.started_note)] if self.started_note else []
            latest = self._latest_text()
            if latest:
                parts.append(latest)
            self.mark_text.setText("<br>".join(parts))
            self.mark_text.setVisible(bool(parts))
        for s, (status, btn) in self.mark_rows.items():
            status.setText(self._short_status(s))
            status.setToolTip(self._status_text(s))
            btn.setVisible(self._done(s))
            btn.setEnabled(self.session is not None and not busy and self._done(s) and self._input is not None)
        if step == "result" and self.result is not None:
            r = self.result
            self.verdict_label.setText(r.verdict)
            why = "\n".join(r.lines + r.notes)
            self.verdict_tip.setToolTip(why)
            self.verdict_tip.setAccessibleDescription(why)
            self.lines_label.setText(self._result_line(r))
            self.lines_label.setVisible(bool(self.lines_label.text()))
            notes = [n for n in r.notes if not self._repeats_verdict(n, r.verdict)]
            self.notes_label.setText(notes[0] if notes else "")
            self.notes_label.setToolTip("\n".join(notes))
            self.notes_label.setVisible(bool(notes))
            where = f"Saved in {_short_path(self.session.path)}." if self.session is not None else ""
            self.folder_label.setText(f"{where} {self.message}".strip())
            self.folder_label.setToolTip(str(self.session.path) if self.session is not None else "")
            self.done_btn.setEnabled(not busy)
        chat_gui.refresh_send_state(self.win)      # chat Send waits while a run is on

    def _result_line(self, r: gf.GainResult) -> str:
        """The recommended mark's numbers in one short line (the reasoning is the verdict's info tip)."""
        p = self._measured(r.recommended) if r.recommended else None
        if p is None:
            return ""
        bits = []
        if p.tone_found and p.tone_above_floor_db is not None:
            bits.append(f"tone {p.tone_above_floor_db:.0f} dB above the floor")
        peak = r.predicted_loud_peak_dbfs.get(r.recommended)
        if peak is not None:
            bits.append(f"loud sounds peak at {peak:.0f} dBFS")
        text = ", ".join(bits)
        return text[:1].upper() + text[1:] + "." if text else ""

    @staticmethod
    def _repeats_verdict(note: str, verdict: str) -> bool:
        """A warning the verdict already gives (headroom not checked; loud sounds too loud even at the lowest mark)."""
        return (("headroom wasn't checked" in note and "headroom not checked" in verdict)
                or (note.startswith("Loud sounds would peak above") and "even there" in verdict))

    def _latest_text(self) -> str:
        """The numbers of the step just recorded (the one before the current step)."""
        done = [s for s in RUN_STEPS if self._done(s)]
        if not done or self.result is None:
            return ""
        i = RUN_STEPS.index(self.step) if self.step in RUN_STEPS else len(RUN_STEPS)
        before = [s for s in done if RUN_STEPS.index(s) < i] or done
        s = before[-1]
        return f"<b>{html.escape(_step_name(s))}</b>: {html.escape(self._status_text(s))}"

    def _status_text(self, step: str) -> str:
        if step == "loud":
            if self.loud_state == "skipped":
                return "skipped (headroom not checked)"
            loud = self.result.loud if self.result is not None else None
            if self.loud_state is None or not loud:
                return "not yet"
            text = f"loudest peak {_db(loud.get('peak_dbfs'), 'dBFS')}"
            return text if loud.get("loud_enough", True) else text + " (not clearly louder than the room)"
        p = self._measured(step)
        if p is None:
            return "not yet"
        tone = (f"tone {_db(p.tone_above_floor_db)} above the floor" if p.tone_found and p.tone_above_floor_db
                is not None else "tone not found")
        gain = self.result.gain_db.get(step)
        out = f"{tone}; loudest peak {_db(p.peak_dbfs, 'dBFS')}"
        if gain is not None and step != self.result.reference:
            out = f"gain {_db(gain, sign=True)}; " + out
        return out + ("; CLIPPED" if p.clipped else "")

    def _short_status(self, step: str) -> str:
        """One short line for the Marks list (the full numbers are its tooltip and in the table)."""
        if step == "loud":
            if self.loud_state == "skipped":
                return "skipped"
            loud = self.result.loud if self.result is not None else None
            if self.loud_state is None or not loud:
                return "not yet"
            return f"peak {_db(loud.get('peak_dbfs'), 'dBFS')}"
        p = self._measured(step)
        if p is None:
            return "not yet"
        out = (f"{_db(p.tone_above_floor_db)} above the floor" if p.tone_found and p.tone_above_floor_db is not None
               else "tone not found")
        return out + (", clipped" if p.clipped else "")

    def _draw(self) -> None:
        r = self.result
        final = self.step == "result" and r is not None
        index = {p: i for i, p in enumerate(gf.POSITIONS)}
        xs, ys = [], []
        for p in (r.positions if r is not None else []):
            if p.tone_above_floor_db is not None:
                xs.append(index[p.position])
                ys.append(p.tone_above_floor_db)
        self.snr_curve.setData(xs, ys)
        lx, ly = [], []
        for pos, v in (r.predicted_loud_peak_dbfs.items() if r is not None else []):
            if v is not None:
                lx.append(index[pos])
                ly.append(v)
        self.loud_curve.setData(lx, ly)
        self.loud_note.setText("" if lx or r is None or not final else "Loud sounds not measured")
        self.loud_note.setPos(2, -30)
        rec = r.recommended if final else None
        if rec is not None:
            y = next((v for x, v in zip(xs, ys) if x == index[rec]), None)
            self.snr_mark.setData([index[rec]] if y is not None else [], [y] if y is not None else [])
            if y is not None:
                self.snr_text.setText("recommended")
                self.snr_text.setPos(index[rec], y)
            ly_rec = r.predicted_loud_peak_dbfs.get(rec)
            self.loud_mark.setData([index[rec]] if ly_rec is not None else [],
                                   [ly_rec] if ly_rec is not None else [])
        else:
            self.snr_mark.setData([], [])
            self.snr_text.setText("")
            self.loud_mark.setData([], [])
        if ys:
            self.snr_plot.setYRange(min(ys) - 3, max(ys) + 5, padding=0)
        else:
            self.snr_plot.setYRange(0, 60, padding=0)
        if ly:
            self.loud_plot.setYRange(min(-60.0, min(ly) - 5), max(3.0, max(ly) + 3), padding=0)
        measured = {p.position: p for p in (r.positions if r is not None else [])}
        self.floor_legend.clear()
        levels = []
        for pos, curve in self.floor_curves.items():
            p = measured.get(pos)
            if p is None:
                curve.setData([], [])
            else:
                ok = np.isfinite(p.floor_db) & (p.floor_hz > 0)
                curve.setData(p.floor_hz[ok], p.floor_db[ok])
                self.floor_legend.addItem(curve, gf.label(pos))
                levels.extend(p.floor_db[ok])
        if levels:          # at least FLOOR_SPAN_DB tall, centred on the curves, so flat hiss looks flat
            lo, hi = min(levels) - 8.0, max(levels) + 2.0       # 8 dB under the lowest curve: the legend's row
            mid, half = (lo + hi) / 2, max(hi - lo, FLOOR_SPAN_DB) / 2
            self.floor_plot.setYRange(mid - half, mid + half, padding=0)
        else:
            self.floor_plot.setYRange(-150, -90, padding=0)
        self._fill_table(r, rec)

    def _fill_table(self, r: gf.GainResult | None, rec: str | None) -> None:
        rows = []
        for p in (r.positions if r is not None else []):
            loud = r.predicted_loud_peak_dbfs.get(p.position)
            rows.append((p.position, loud, (gf.label(p.position), _db(r.gain_db.get(p.position), sign=True),
                                            _db(p.tone_above_floor_db) if p.tone_found else "not found",
                                            _db(p.floor_at_tone_db, "dB/Hz"),
                                            _db(p.peak_dbfs, "dBFS") + (" (clipped)" if p.clipped else ""),
                                            _db(loud, "dBFS", sign=True) + " (would clip)" if loud is not None
                                            and loud >= 0 else _db(loud, "dBFS"))))
        self.table.setRowCount(len(rows))
        self.table_stack.setCurrentWidget(self.table if rows else self.table_empty)
        for row, (pos, loud, cells) in enumerate(rows):
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if text.endswith(")"):              # "(would clip)" and "(clipped)" don't fit narrow columns
                    item.setToolTip(text)
                if pos == rec:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    item.setForeground(pg.mkColor(theme.GOOD))
                elif col == len(cells) - 1 and loud is not None and loud >= 0:
                    item.setForeground(pg.mkColor(theme.WARN))
                self.table.setItem(row, col, item)

    def closeEvent(self, event) -> None:
        if self.step in RUN_STEPS or self.busy:
            self.cancel()
        else:
            self._end_run()
        self.win.settings.setValue(TONE_KEY, float(self.tone_spin.value()))
        self._timer.stop()
        self.tone.close()
        self._pool.shutdown(wait=False)
        super().closeEvent(event)


def open_for(win) -> GainFinderWindow:
    """Show the live window's gain finder (one per live window)."""
    gw = getattr(win, "gain_window", None)
    if gw is None:
        gw = GainFinderWindow(win)
        gw.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        gw.destroyed.connect(lambda *_: setattr(win, "gain_window", None))
        win.gain_window = gw
    gw.show()
    gw.raise_()
    return gw


# ==== the live window's pieces: live_window calls add_toolbar, input_section, attach, tick, restore, save, close ====
class HeadroomReadout:
    """The toolbar label 'Headroom 18 dB' (amber under HEADROOM_LIMIT_DB, red '(clipped)' at 0 dB) and its engine
    sink."""

    def __init__(self, win, tb):
        self.win = win
        self.meter = gf.HeadroomMeter(48000)
        self.label = QLabel("Headroom —")
        self.label.setToolTip("How far the loudest sound of the last minute stayed below 0 dBFS, where the mic clips. "
                              f"Amber under {gf.HEADROOM_LIMIT_DB:g} dB: turn the gain knob down a little; red when "
                              "it clipped. Turn it on or off on the Mic page.")
        self.label.setStyleSheet(READOUT_STYLE.format(colour=theme.MUTED))
        font = self.label.font()
        font.setFeature(QFont.Tag("tnum"), 1)           # digits keep their width as the number changes
        self.label.setFont(font)
        # a QWidgetAction made here, not tb.addWidget's: PySide can drop the wrapper of an action Qt created (it
        # then raises 'Internal C++ object already deleted' while the action lives on)
        self.action = QWidgetAction(tb)
        self.action.setDefaultWidget(self.label)
        tb.addAction(self.action)
        self.action.setVisible(False)
        # as wide as its widest state (padding and the label's own margin included), so the toolbar doesn't shift
        self.label.ensurePolished()
        widths = []
        for t in READOUT_STATES:
            self.label.setText(t)
            widths.append(self.label.sizeHint().width())
        self.label.setText("Headroom —")
        self.label.setMinimumWidth(max(widths))
        self._last = 0.0
        self.shown: tuple[str, str] = ("Headroom —", theme.MUTED)

    def attach(self) -> None:
        """The input (re)opened: a fresh minute, counted at the new rate."""
        inp = self.win.input
        eng = self.win.engine
        with eng.lock:
            if inp is not None:
                self.meter.reset(int(inp.rate))
            if self.meter not in eng.sinks:
                eng.sinks.append(self.meter)
        self.refresh()

    def text(self) -> tuple[str, str]:
        hd = self.meter.headroom_db() if self.win.input is not None else None
        if hd is None:
            return "Headroom —", theme.MUTED
        if self.meter.peak_dbfs() <= gf._SILENT_DB:      # digital silence (exact zeros): no peak to measure from
            return "Headroom — (silent)", theme.MUTED
        if self.meter.clipped:
            return "Headroom 0 dB (clipped)", theme.BAD
        # rounded down so it never overstates the headroom (1e-6 absorbs float noise: a -3 dBFS peak gives 2.9999999);
        # the colour follows the shown number (amber exactly when it shows under 6 dB; red is for clipping only)
        shown = math.floor(hd + 1e-6)
        return f"Headroom {shown} dB", theme.WARN if shown < gf.HEADROOM_LIMIT_DB else theme.MUTED

    def refresh(self) -> None:
        shown = self.text()
        if shown != self.shown:
            self.shown = shown
            self.label.setText(shown[0])
            self.label.setStyleSheet(READOUT_STYLE.format(colour=shown[1]))

    def tick(self) -> None:
        now = time.monotonic()
        if now - self._last < LABEL_EVERY_S:
            return
        self._last = now
        if self.action.isVisible():
            self.refresh()


def add_toolbar(win, tb) -> None:
    """_build_toolbar, right after the level meter: the headroom readout (hidden until turned on)."""
    win.headroom_readout = HeadroomReadout(win, tb)


def input_section(win, lay) -> None:
    """The Mic page, at the end: the Gain group (narrow: one line, a full-width button, the last result)."""
    lay.addSpacing(theme.ROW_GAP)
    lay.addWidget(section_label("Gain"))
    lay.addWidget(muted_label("Set the mic's gain knob with a guided test."))
    btn = QPushButton("Gain finder…")
    btn.setToolTip("A guided run: turn the knob to five marks while a quiet test tone plays, then get a "
                   "recommendation: quiet sounds clear of the hiss, loud ones clear of clipping.")
    btn.clicked.connect(lambda: open_for(win))
    lay.addWidget(btn)
    win.gain_last_label = muted_label("No gain-finder result yet.")
    lay.addWidget(win.gain_last_label)
    win.gain_show = QCheckBox("Show headroom readout")
    win.gain_show.setToolTip("Next to the level meter: how far the loudest sound of the last minute stayed below "
                             f"clipping (amber under {gf.HEADROOM_LIMIT_DB:g} dB, red when it clipped).")
    win.gain_show.toggled.connect(lambda on: set_show_headroom(win, on))
    lay.addWidget(win.gain_show)


def show_last(win, saved: str) -> None:
    """The Mic page's line for gain/last ("Last: knob at 3/4 · 5 Nov 00:31"); the verdict is its tooltip."""
    line, verdict = _last_text(saved) if saved else ("No gain-finder result yet.", "")
    win.gain_last_label.setText(line)
    win.gain_last_label.setToolTip(verdict)


def set_show_headroom(win, on: bool) -> None:
    on = bool(on)
    win.gain_show.blockSignals(True)
    win.gain_show.setChecked(on)
    win.gain_show.blockSignals(False)
    r = win.headroom_readout
    r.action.setVisible(on)
    win.settings.setValue(SHOW_KEY, on)
    if on:
        r.refresh()


def restore(win, s) -> None:
    """_restore_settings: gain/show_headroom (off), gain/last."""
    show_last(win, s.value(LAST_KEY, "", type=str))
    set_show_headroom(win, s.value(SHOW_KEY, False, type=bool))


def save(win, s) -> None:
    s.setValue(SHOW_KEY, win.gain_show.isChecked())


def attach(win) -> None:
    """_open_input, once the input is open: the headroom sink listens to it."""
    win.headroom_readout.attach()


def tick(win) -> None:
    """_tick: the readout, at most every LABEL_EVERY_S."""
    win.headroom_readout.tick()


def close(win) -> None:
    """closeEvent (before the settings are saved): close the gain finder (tone off, Room monitor back on)."""
    gw = getattr(win, "gain_window", None)
    if gw is not None:
        gw.close()
