"""The Room monitor in the live window (Qt only): its own window (opened from More → Room monitor…), the
pause action and the readout chip.

Listening and analysis live in the engine modules (`monitor`, `humlog`, `sysstats`), so the app, the CLI and
the MCP server read the same data. The live window calls the hooks at the end of this file: `install`,
`restore`/`save` (settings `monitor/*`), `attach` (input opened or changed), `detach` (input failed), `chip` and
`close`. The GUI thread never waits on the monitor's analysis lock: once a second a worker thread takes a
snapshot, and the next poll only shows it.
"""

from __future__ import annotations

import datetime as dt
import html
import math
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QRect, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QFontMetrics, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFileDialog, QFrame, QHeaderView, QLabel, QMainWindow,
                               QPushButton, QScrollArea, QSizePolicy, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
                               QWidget)

from . import audio_io, humlog, monitor, paths, sysstats, theme
from .audio_io import Marker
from .dsp import format_hz
from .inspector import info_tip
from .widgets import Collapsible, fit_screen, hbox, muted_label

POLL_MS = 1000                      # the monitor's GUI poll
DISCOVERY_EVERY_S = 60.0            # the discovery views refresh this often while the window is open
KEEP_CLIPS_KEY = "monitor/keep_clips"
SPEECH_KEY = "monitor/dont_save_speech"
PAUSED_KEY = "monitor/paused"
AUDIO_FILTER = "Audio (*.wav *.flac *.ogg *.mp3 *.aif *.aiff);;All files (*)"
FOLLOW_S = 90.0                     # 'Does this line follow the grid?' uses this much of the mic's newest sound
HUM_PLOT_FROM_S = 120.0             # the mains hum plot shows once its log spans this long ('Collecting…' before)


# ---- small helpers ---------------------------------------------------------------------------------

def _clock(t: float | None) -> str:
    """Local time of a Unix time: '14:03:21', or 'Mon 04 Nov 14:03' when it isn't today."""
    if t is None:
        return "—"
    when = dt.datetime.fromtimestamp(t)
    return when.strftime("%H:%M:%S") if when.date() == dt.date.today() else when.strftime("%a %d %b %H:%M")


def _every(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 1:
        return "under 1 s apart"
    if seconds < 90:
        return f"every {seconds:.0f} s"
    if seconds < 90 * 60:
        return f"every {seconds / 60:.0f} min"
    return f"every {seconds / 3600:.1f} h"


def _image(values: np.ndarray, lo: float, hi: float, scale: int) -> QPixmap:
    """A (rows, cols) array as a picture in the app's colours (row 0 at the bottom); NaN = plot background.
    Each value becomes a `scale` x `scale` block."""
    lut = (theme.cmrmap(256) * 255).astype(np.uint32)
    lut = 0xFF000000 | (lut[:, 0] << 16) | (lut[:, 1] << 8) | lut[:, 2]
    v = np.asarray(values, np.float64)[::-1]
    ok = np.isfinite(v)
    idx = np.clip(np.round((np.where(ok, v, lo) - lo) / max(hi - lo, 1e-9) * 255), 0, 255).astype(np.int64)
    bg = int(theme.PLOT_BG[1:], 16) | 0xFF000000
    rgb = np.where(ok, lut[idx], np.uint32(bg)).astype(np.uint32)
    rgb = np.ascontiguousarray(np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1))
    h, w = rgb.shape
    img = QImage(rgb.data, w, h, 4 * w, QImage.Format.Format_RGB32).copy()
    return QPixmap.fromImage(img)


def _range(*arrays) -> tuple[float, float]:
    vals = np.concatenate([np.asarray(a, np.float64).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return -120.0, -60.0
    lo, hi = np.percentile(vals, [2, 98])
    return float(lo), float(max(hi, lo + 1.0))


class _Table(QTreeWidget):
    """A table that says, centred and muted, what will show in it while it has no rows."""

    def __init__(self, empty_text: str):
        super().__init__()
        self.empty_text = empty_text

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        if self.topLevelItemCount() == 0 and self.empty_text:
            p = QPainter(self.viewport())
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.viewport().rect().adjusted(12, 0, -12, 0),
                       int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), self.empty_text)
            p.end()


def _tree(title: str, headers: list[str], stretch: tuple[int, ...], empty: str) -> _Table:
    """A table named after its section `title`, whose `stretch` columns share the spare width (the others fit
    their contents); `empty` shows in it while it has no rows."""
    t = _Table(empty)
    t.setAccessibleName(title)
    t.setHeaderLabels(headers)
    t.setRootIsDecorated(False)
    t.setUniformRowHeights(True)
    t.setMinimumHeight(120)
    head = t.header()
    head.setStretchLastSection(False)
    for c in range(len(headers)):
        head.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c in stretch else
                                  QHeaderView.ResizeMode.ResizeToContents)
    return t


class _Chart(QWidget):
    """A discovery picture with its labels: panel titles above it, ticks under it, the low and high pitch at its
    left and a muted caption (what brightness means) at the bottom. The picture stretches to the width (its
    blocks stay sharp); the height follows the image."""

    GAP = 4                             # px between the picture and its tick labels

    def __init__(self, name: str):
        super().__init__()
        self.setAccessibleName(name)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._source: QPixmap | None = None
        self.cols = 1                                     # the image's columns (blocks)
        self.panels: list[tuple[int, int, str]] = []     # (first column, columns, title)
        self.ticks: list[tuple[float, str]] = []        # (column, label)
        self.pitch: tuple[str, str] = ("", "")          # (low, high)
        self.caption = ""
        self.small = self.font()
        self.small.setPointSizeF(9.0)

    def set_chart(self, pix: QPixmap, cols: int, panels: list[tuple[int, int, str]], ticks: list[tuple[float, str]],
                  pitch: tuple[str, str], caption: str) -> None:
        self._source, self.cols = pix, max(1, cols)
        self.panels, self.ticks, self.pitch, self.caption = panels, ticks, pitch, caption
        self.setAccessibleDescription(caption)
        self._layout_height()
        self.update()

    def pixmap(self) -> QPixmap | None:
        return self._source

    def clear(self) -> None:
        self._source = None
        self.setFixedHeight(0)
        self.update()

    def _rows(self) -> tuple[int, int]:
        """(title row height, small text row height)."""
        return (self.fontMetrics().height() + 2 if self.panels else 0), QFontMetrics(self.small).height() + 2

    def _layout_height(self) -> None:
        title_h, small_h = self._rows()
        self.setFixedHeight(title_h + self._source.height() + self.GAP + 2 * small_h)

    def paintEvent(self, ev) -> None:
        if self._source is None:
            return
        title_h, small_h = self._rows()
        p = QPainter(self)
        p.setFont(self.small)
        fm = p.fontMetrics()
        left = max(fm.horizontalAdvance(t) for t in self.pitch) + 6
        img = QRect(left, title_h, max(1, self.width() - left), self._source.height())
        p.drawPixmap(img, self._source)                  # no smoothing: the blocks stay sharp
        sx = img.width() / self.cols
        muted = QColor(theme.MUTED)
        p.setPen(muted)
        p.drawText(QRect(0, img.top(), left - 6, small_h), int(Qt.AlignmentFlag.AlignRight), self.pitch[1])
        p.drawText(QRect(0, img.bottom() - small_h, left - 6, small_h + 1),
                   int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom), self.pitch[0])
        y = img.bottom() + 1
        for col, text in self.ticks:
            x = round(img.left() + col * sx)
            p.drawLine(x, y, x, y + self.GAP - 1)
            w = fm.horizontalAdvance(text)
            tx = min(max(x - w // 2, img.left()), self.width() - w)
            p.drawText(QRect(tx, y + self.GAP, w + 1, small_h), int(Qt.AlignmentFlag.AlignLeft), text)
        p.drawText(QRect(img.left(), y + self.GAP + small_h, img.width(), small_h), int(Qt.AlignmentFlag.AlignLeft),
                   self.caption)
        p.setFont(self.font())
        p.setPen(QColor(theme.TEXT))
        for c0, n, title in self.panels:
            p.drawText(QRect(round(img.left() + c0 * sx), 0, round(n * sx), title_h),
                       int(Qt.AlignmentFlag.AlignCenter), title)
        p.end()


class _ClockAxis(pg.AxisItem):
    """Local clock time 'HH:MM' at whole-minute steps, about 3 to 6 ticks (the hum log spans minutes to a day)."""

    STEPS = (60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600)

    def tickValues(self, minVal, maxVal, size):
        span = maxVal - minVal
        if not span > 0:
            return []
        step = next((s for s in self.STEPS if span / s <= 6), self.STEPS[-1])
        off = time.localtime(minVal).tm_gmtoff                   # whole minutes and hours of local time
        first = math.ceil((minVal + off) / step) * step - off
        return [(step, list(np.arange(first, maxVal + 1e-6, step)))]

    def tickStrings(self, values, scale, spacing):
        return [time.strftime("%H:%M", time.localtime(v)) for v in values]


def _fill(tree: QTreeWidget, rows: list[tuple]) -> None:
    """Show `rows` (tuples of text), touching only what changed."""
    while tree.topLevelItemCount() > len(rows):
        tree.takeTopLevelItem(tree.topLevelItemCount() - 1)
    for i, row in enumerate(rows):
        item = tree.topLevelItem(i)
        if item is None:
            tree.addTopLevelItem(QTreeWidgetItem(list(row)))
            continue
        for c, text in enumerate(row):
            if item.text(c) != text:
                item.setText(c, text)


def _correlations_text(c: dict) -> str:
    """The CPU/GPU/fan correlations (monitor.summary()['correlations']) as a short list."""
    if not c.get("available"):
        return html.escape(c.get("note") or "CPU/GPU/fan logging isn't available.")
    rows = c.get("list") or []
    if not rows:
        return "No pitch range rose and fell with the PC's load today."
    return "<br>".join(f"• {html.escape(r['sentence'])}" for r in rows[:10])


# ---- the worker jobs (never on the GUI thread) -------------------------------------------------------

def _snapshot(mon: monitor.Monitor, hum: humlog.HumTracker) -> dict:
    return {"new": mon.take_new(), "steady": mon.steady_sources(), "groups": mon.groups(),
            "status": mon.status_text(), "storage": mon.storage_text(), "hum": hum.status_text()}


def _discovery(mon: monitor.Monitor, hum: humlog.HumTracker) -> dict:
    """Today's discovery views, the CPU/GPU/fan correlations and the hum log (saved, plus what the tracker
    measured since its last save)."""
    mon.flush()
    midnight = dt.datetime.combine(dt.date.today(), dt.time())
    out = {"discovery": monitor.discovery(root=mon.root)}
    try:
        out["correlations"] = monitor.summary(midnight, root=mon.root).get("correlations")
    except Exception as e:  # shown in the list
        out["correlations"] = {"available": False, "note": f"{type(e).__name__}: {e}"}
    log, live = humlog.read_log(midnight), hum.recent(3600)
    newer = live.times > (log.times[-1] if len(log) else midnight.timestamp())
    out["hum"] = (np.concatenate([log.times, live.times[newer]]), np.concatenate([log.enf_hz, live.enf_hz[newer]]))
    return out


def _when_recorded(path: Path) -> dict:
    """When was this recording made: its hum trace matched against the saved hum log."""
    data, fs = audio_io.read_audio(path)
    return humlog.match_recording(humlog.hum_trace(data[:, 0], fs))


# ---- the Room monitor window -------------------------------------------------------------------------

def _heading(text: str, tip: str):
    """A section title with its explanation behind an info icon."""
    label = QLabel(text)
    label.setObjectName("title")
    return hbox(label, info_tip(tip), None)


class MonitorPanel(QWidget):
    """Status, switches, steady sources, grouped events and the discovery views."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)
        lay.addLayout(_heading(
            "Room monitor",
            "While the mic is open, Audio Lab listens in the background: it learns how this room normally sounds, "
            "notes steady hums and whines, and logs sounds that stand out. It keeps no audio unless 'Keep clips' "
            "is ticked. Everything stays on this PC, in the recordings folder."))
        self.pause = QPushButton("Pause monitoring")
        self.pause.setCheckable(True)
        self.pause.setToolTip("Stop the room monitor listening. The picture and Record keep working.")
        self.keep_clips = QCheckBox("Keep clips")
        self.keep_clips.setToolTip("Save a short clip of each event, up to 500 MB (none of speech while 'Don't "
                                   "save speech' is on). Off: only numbers and small pictures are kept.")
        self.no_speech = QCheckBox("Don't save speech")
        self.no_speech.setChecked(True)
        self.no_speech.setToolTip("Speech the room monitor hears is only counted: no picture, no clip. Record and "
                                  "'Save last N s' always save what you ask for.")
        lay.addLayout(hbox(self.pause, self.keep_clips, self.no_speech, None, spacing=16))
        self.status = muted_label()
        self.storage = muted_label()
        self.privacy = muted_label()
        for w in (self.status, self.storage, self.privacy):
            lay.addWidget(w)

        lay.addSpacing(6)
        lay.addLayout(_heading("Steady sounds", "Pitches that stand out from their neighbours for most of 10 "
                               "minutes: hums, whines, fans. Ones that start or stop are marked on the timeline. "
                               "Click one to test it against the grid below."))
        self.steady = _tree("Steady sounds", ["Pitch", "Level", "First heard", "Last heard", "Now"],
                            stretch=(0, 1, 2, 3, 4), empty="No steady sounds yet: they show after about 10 minutes")
        lay.addWidget(self.steady)
        lay.addLayout(_heading("Sounds that stood out", "Sounds at least 10 dB above the room's background, "
                               "grouped when they look alike."))
        self.groups = _tree("Sounds that stood out", ["Sound", "Times", "Typically", "Pitches", "Last"], stretch=(0,),
                            empty="Nothing has stood out yet")
        lay.addWidget(self.groups)

        lay.addSpacing(6)
        lay.addLayout(_heading("Discover", "Today's saved data, read again every minute while this window is "
                               "open."))
        self.refresh = QPushButton("Refresh")
        self.refresh.setToolTip("Read today's saved data again.")
        self.disc_note = muted_label(wrap=False)
        lay.addLayout(hbox(self.refresh, self.disc_note, None, spacing=12))
        self.hours_img = _Chart("Quiet and loud hours")
        self.hours_img.setToolTip("The quietest, typical and loudest level of each pitch in each hour of today, "
                                  "side by side: midnight at the left of each, low pitches at the bottom, brighter "
                                  "= louder.")
        self.hours_box = Collapsible("Quiet and loud hours", self.hours_img, expanded=True)
        lay.addWidget(self.hours_box)
        self.rhythm_img = _Chart("Rhythms")
        self.rhythm_img.setToolTip("How strongly each pitch range's loudness rises and falls at each rate, from once "
                                   "every 10 s (left) to 20 times a second (right): ticking, beating, fluttering. "
                                   "Low pitches at the bottom.")
        self.rhythm_list = muted_label()
        self.rhythm_list.setTextFormat(Qt.TextFormat.RichText)
        rw = QWidget()
        rl = QVBoxLayout(rw)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.rhythm_img)
        rl.addWidget(self.rhythm_list)
        lay.addWidget(Collapsible("Rhythms", rw))
        self.corr_list = muted_label()
        self.corr_list.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(Collapsible("PC load and the sound (CPU, GPU, fans)", self.corr_list))

        hum = QWidget()
        hlay = QVBoxLayout(hum)
        hlay.setContentsMargins(0, 0, 0, 0)
        self.hum_plot = pg.PlotWidget(background=theme.PLOT_BG, axisItems={"bottom": _ClockAxis("bottom")})
        self.hum_plot.setAccessibleName("Mains hum log")
        self.hum_plot.setFocusPolicy(Qt.FocusPolicy.NoFocus)     # not a Tab stop: it takes no keys
        self.hum_plot.setMinimumHeight(150)
        self.hum_plot.setLabel("left", "mains", units="Hz")
        self.hum_plot.showGrid(x=True, y=True, alpha=0.15)
        self.hum_curve = self.hum_plot.plot(pen=pg.mkPen(theme.CURVE, width=1.4))
        self.hum_wait = muted_label("Collecting… the plot starts after 2 minutes of mains hum")
        self.hum_wait.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hum_wait.setMinimumHeight(150)
        self.hum_wait.setStyleSheet(f"background: {theme.PLOT_BG};")
        self.hum_plot.hide()
        hlay.addWidget(self.hum_plot)
        hlay.addWidget(self.hum_wait)
        self.hum_status = muted_label()
        self.hum_note = muted_label()
        hlay.addWidget(self.hum_status)
        hlay.addWidget(self.hum_note)
        self.when_made = QPushButton("When was this recording made?…")
        self.when_made.setToolTip("Pick a recording to find when it was made, by matching its mains hum with "
                                  "the hum this PC logged.")
        self.line_hz = QDoubleSpinBox()
        self.line_hz.setRange(20.0, 24000.0)          # the steady list reaches 20 kHz
        self.line_hz.setDecimals(1)
        self.line_hz.setValue(120.0)
        self.line_hz.setSuffix(" Hz")
        self.line_hz.setToolTip("The line to test. Click a steady sound above to fill this in.")
        self.line_hz.setAccessibleName("Line to test")
        self.follows = QPushButton("Does this line follow the grid?")
        self.follows.setToolTip("Mains-powered hum moves with the power grid's frequency; a fan or motor line "
                                "doesn't. Uses the last 90 s the mic heard.")
        hlay.addLayout(hbox(self.when_made, None))
        hlay.addLayout(hbox(self.line_hz, self.follows, None))
        self.tool_result = muted_label()
        self.tool_result.setTextFormat(Qt.TextFormat.PlainText)
        hlay.addWidget(self.tool_result)
        lay.addWidget(Collapsible("Mains hum log", hum))
        lay.addStretch(1)


class MonitorWindow(QMainWindow):
    """The Room monitor's own window (the live window's child: it closes with it); created hidden."""

    def __init__(self, win, panel: MonitorPanel):
        super().__init__(win)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle("Room monitor · Audio Lab")
        fit_screen(self, 900, 640)                      # tables and pictures stretch
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(panel)
        self.setCentralWidget(area)


# ---- the controller -----------------------------------------------------------------------------------

class MonitorGui(QObject):
    """Owns the window's `monitor.Monitor` (as `win.monitor`), its sinks, its window and the pause action."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mon: monitor.Monitor = win.monitor
        self.hum = humlog.HumTracker()          # a sink too: the mains hum lines once a second
        self.stats = None                       # sysstats.SystemLogger while listening (CPU, GPU, fans)
        self.sinks: list = []                   # what this monitor put in engine.sinks
        self._input = None                      # the input the sinks were last attached to
        self.poll_ms: deque = deque(maxlen=3600)   # GUI time per poll (ms)
        self._snap: Future | None = None
        self._disc: Future | None = None
        self._tool: Future | None = None
        self._disc_at = -1e9
        self._steady: list = []
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="monitor snapshot")
        self._slow = ThreadPoolExecutor(max_workers=1, thread_name_prefix="monitor discovery")

        self.panel = p = MonitorPanel()
        self.window = MonitorWindow(win, p)
        self.window.installEventFilter(self)                # shown: the discovery views load
        p.pause.toggled.connect(self.set_paused)
        p.keep_clips.toggled.connect(self._keep_clips)
        p.no_speech.toggled.connect(self._no_speech)
        p.refresh.clicked.connect(self._refresh_discovery)
        p.steady.itemClicked.connect(self._steady_picked)
        p.when_made.clicked.connect(self._when_made)
        p.follows.clicked.connect(self._follows)

        self.act = QAction(theme.glyph("monitor"), "Pause monitor", win)       # not the toolbar's pause glyph
        self.act.setCheckable(True)
        self.act.setToolTip("Pause the room monitor (it listens in the background while the mic is open). "
                            "Click again to resume.")
        self.act.triggered.connect(lambda checked: self.set_paused(bool(checked)))
        self.window_act = QAction(theme.glyph("view"), "Room monitor…", win)
        self.window_act.setToolTip("What the room monitor has heard: steady sounds, events, quiet and loud hours "
                                   "and the mains hum log.")
        self.window_act.triggered.connect(self.show_window)
        win.readout.chips.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        win.readout.chips.linkActivated.connect(self._chip_link)

        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        self._show_state()

    def show_window(self) -> None:
        """More → Room monitor…: show (or raise) the window."""
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()

    def eventFilter(self, obj, ev) -> bool:
        if obj is self.window and ev.type() == QEvent.Type.Show:
            self._refresh_discovery()
        return False

    # ---- state ---------------------------------------------------------------------------------------
    @property
    def paused(self) -> bool:
        return self.mon.paused

    @property
    def listening(self) -> bool:
        return bool(self.sinks) and not self.paused

    def attach(self) -> None:
        """(Re)connect the monitor's sinks to the engine for the current input (none while paused)."""
        win = self.win
        inp = win.input
        with win.engine.lock:
            for s in self.sinks:
                if s in win.engine.sinks:
                    win.engine.sinks.remove(s)
            self.sinks = []
            if inp is not None and not self.paused:
                if inp is not self._input:      # another mic, channel or rate: learn the room afresh
                    self.mon.relearn()
                    self._input = inp
                if self.hum.rate != inp.rate:
                    self.hum.reset(inp.rate)
                self.sinks = [self.mon.sink_for(inp.rate), self.hum]
                win.engine.sinks.extend(self.sinks)
        if self.sinks:
            self.mon.start()
            if self.stats is None:
                self.stats = sysstats.SystemLogger()
                self.stats.start()
        else:
            self._stop_stats()
        self._show_state()

    def _stop_stats(self, wait: bool = False) -> None:
        """Stop the CPU/GPU/fan logger; off the GUI thread unless `wait` (its close can take seconds)."""
        stats, self.stats = self.stats, None
        if stats is None:
            return
        if wait:
            stats.close()
        else:
            threading.Thread(target=stats.close, name="monitor system-stats close", daemon=True).start()

    def detach(self) -> None:
        with self.win.engine.lock:
            for s in self.sinks:
                if s in self.win.engine.sinks:
                    self.win.engine.sinks.remove(s)
            self.sinks = []
        self._stop_stats()
        self._show_state()

    def set_paused(self, paused: bool) -> None:
        if paused == self.paused:
            self._show_state()
            return
        if paused:
            self.mon.pause()
            self.detach()
        else:
            self.mon.resume()
            self.attach()
        self._show_state()

    def _keep_clips(self, on: bool) -> None:
        self.mon.keep_clips = bool(on)

    def _no_speech(self, on: bool) -> None:
        self.mon.dont_save_speech = bool(on)
        self._show_privacy()

    def _chip_link(self, link: str) -> None:
        if link == "monitor:pause":
            self.set_paused(True)
        elif link == "monitor:resume":
            self.set_paused(False)

    def chip(self) -> str:
        if self.win.input is None:
            return ""
        if self.paused:
            return (f"<a href='monitor:resume' style='color: {theme.WARN}; text-decoration: none' "
                    f"title='Click to resume the room monitor'>Monitoring paused</a>")
        if not self.sinks:
            return ""
        return (f"<a href='monitor:pause' style='color: {theme.GOOD}; text-decoration: none' "
                f"title='The room monitor is listening. Click to pause it.'>Monitoring</a>")

    def _show_state(self) -> None:
        paused = self.paused
        for w, value in ((self.act, paused), (self.panel.pause, paused)):
            w.blockSignals(True)
            w.setChecked(value)
            w.blockSignals(False)
        self.act.setText("Resume monitor" if paused else "Pause monitor")
        self.panel.pause.setText("Resume monitoring" if paused else "Pause monitoring")
        if paused:
            self.panel.status.setText("Room monitor: paused (not listening)")
        self._show_privacy()

    def _show_privacy(self) -> None:
        self.panel.privacy.setText(
            "Speech: counted only, never saved (no picture, no clip)." if self.mon.dont_save_speech else
            "Speech: saved like other sounds (picture, and a clip when 'Keep clips' is on).")

    # ---- once a second -----------------------------------------------------------------------------
    def poll(self) -> None:
        t0 = time.perf_counter()
        snap = self._snap
        if snap is not None and snap.done():
            self._snap = None
            try:
                self._apply(snap.result())
            except Exception as e:  # the monitor's own problem; keep the window alive
                self.panel.status.setText(f"Room monitor problem: {type(e).__name__}: {e}")
        if self._snap is None:
            self._snap = self._pool.submit(_snapshot, self.mon, self.hum)
        if self._disc is not None and self._disc.done():
            disc, self._disc = self._disc, None
            self._apply_discovery(disc)
        if self._tool is not None and self._tool.done():
            tool, self._tool = self._tool, None
            self._apply_tool(tool)
        if (self.window.isVisible() and self._disc is None
                and time.monotonic() - self._disc_at >= DISCOVERY_EVERY_S):
            self._refresh_discovery()
        self.poll_ms.append((time.perf_counter() - t0) * 1000.0)

    def _apply(self, s: dict) -> None:
        p = self.panel
        self._mark(s["new"])
        if not self.paused:
            p.status.setText(s["status"])
        p.storage.setText(s["storage"])
        p.hum_status.setText(s["hum"])
        self._steady = s["steady"]
        _fill(p.steady, [(format_hz(x.freq_hz), f"{x.level_db:.0f} dB/Hz", _clock(x.first_seen),
                          _clock(x.last_seen), "yes" if x.present else "gone") for x in self._steady])
        groups = sorted(s["groups"], key=lambda g: -g.count)
        _fill(p.groups, [(g.name, str(g.count), _every(g.typical_interval_s), monitor.hz_range(g.f_lo_hz, g.f_hi_hz),
                          _clock(g.last)) for g in groups])

    def _mark(self, new: list) -> None:
        """Steady sounds that appeared or stopped: marks on the timeline (its clock: seconds since the mic
        opened)."""
        tl = self.win.timeline
        if tl is None:
            return
        now_tl, now = tl.now, time.time()
        for ch in new:
            if not isinstance(ch, monitor.LineChange):
                continue
            t = now_tl - (now - ch.time)
            if t < 0:
                continue                        # before this mic was opened
            label = f"steady {format_hz(ch.freq_hz)} " + ("appeared" if ch.kind == "appeared" else "stopped")
            self.win.marks.append(Marker(t, label))

    # ---- discovery ---------------------------------------------------------------------------------------
    def _refresh_discovery(self) -> None:
        if self._disc is None:
            self._disc_at = time.monotonic()
            self.panel.disc_note.setText("Reading today's data…")
            self._disc = self._slow.submit(_discovery, self.mon, self.hum)

    def _apply_discovery(self, job: Future) -> None:
        p = self.panel
        try:
            d = job.result()
        except Exception as e:
            p.disc_note.setText(f"Couldn't read the monitor's data: {type(e).__name__}: {e}")
            return
        disc = d["discovery"]
        hours = disc["hours"]
        heard = round(sum(h["seconds"] for h in hours.values()) / 60)
        p.disc_note.setText(("Nothing saved today yet." if not hours else
                             f"Today: {heard} minute{'' if heard == 1 else 's'} heard." if heard < 90 else
                             f"Today: {heard / 60:.1f} hours heard."))
        mel = disc["mel_hz"]
        nb = len(mel)
        cube = np.full((3, nb, 24), np.nan)
        for h, rec in hours.items():
            for k, key in enumerate(("quietest_db", "typical_db", "loudest_db")):
                cube[k, :, int(h)] = rec[key]
        lo, hi = _range(cube)
        gap = np.full((nb, 2), np.nan)
        panels = [(26 * k, 24, title) for k, title in enumerate(("Quietest", "Typical", "Loudest"))]
        p.hours_img.set_chart(_image(np.hstack([cube[0], gap, cube[1], gap, cube[2]]), lo, hi, 4), 3 * 24 + 4,
                              panels, [(c0 + h, f"{h:02d}:00") for c0, _n, _t in panels for h in (0, 6, 12, 18)],
                              (monitor.hz_short(mel[0]), monitor.hz_short(mel[-1])) if nb else ("", ""),
                              f"Brighter = louder: {lo:.0f} to {hi:.0f} dB/Hz")
        rh = disc["rhythm"]
        by_hour = list(rh["by_hour_db"].values())
        if by_hour:
            mean = 10 * np.log10(np.mean(10 ** (np.asarray(by_hour, np.float64) / 10), axis=0))
            rlo, rhi = _range(mean)
            rates = np.log(np.asarray(rh["rate_hz"], np.float64))
            ticks = [(int(np.argmin(np.abs(rates - math.log(r)))) + 0.5, text)
                     for r, text in ((0.1, "every 10 s"), (1.0, "once a second"), (10.0, "10 a second"))]
            bands = rh["bands_hz"]
            p.rhythm_img.set_chart(_image(mean, rlo, rhi, 5), mean.shape[1], [], ticks,
                                   (monitor.hz_short(bands[0][0]), monitor.hz_short(bands[-1][1])),
                                   f"Brighter = a stronger rhythm: {rlo:.0f} to {rhi:.0f} dB")
        else:
            p.rhythm_img.clear()
        lines = rh["lines"]
        p.rhythm_list.setText("<br>".join(html.escape(x["text"]) for x in lines[:10]) if lines else
                              ("Nothing ticks or beats regularly yet." if by_hour else "No rhythm data yet."))
        p.corr_list.setText(_correlations_text(d.get("correlations") or {}))
        t, f = d["hum"]
        ok = np.isfinite(f)
        t, f = t[ok], f[ok]
        span = float(t[-1] - t[0]) if len(t) else 0.0
        p.hum_curve.setData(t, f)
        p.hum_plot.setVisible(span > HUM_PLOT_FROM_S)
        p.hum_wait.setVisible(span <= HUM_PLOT_FROM_S)
        p.hum_note.setText(f"Today's mains frequency, {int(ok.sum()):,} seconds logged." if ok.any() else
                           "No clear mains hum logged today (the mic may not pick any up).")

    # ---- hum tools ---------------------------------------------------------------------------------------
    def _steady_picked(self, item: QTreeWidgetItem, _col: int) -> None:
        i = self.panel.steady.indexOfTopLevelItem(item)
        if 0 <= i < len(self._steady):
            self.panel.line_hz.setValue(self._steady[i].freq_hz)

    def _when_made(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self.win, "When was this recording made?", str(paths.RECORDINGS),
                                              AUDIO_FILTER)
        if path:
            self._run_tool(_when_recorded, Path(path))

    def _follows(self) -> None:
        tl = self.win.timeline
        got = self.win._newest_audio(min(FOLLOW_S, tl.now)) if tl is not None else None
        if got is None:
            self.panel.tool_result.setText("Open a mic first: this uses the last 90 s it heard.")
            return
        x, fs = got
        self._run_tool(humlog.follows_grid, x, fs, float(self.panel.line_hz.value()))

    def _run_tool(self, fn, *args) -> None:
        if self._tool is not None:
            self.panel.tool_result.setText("Still working on the last question…")
            return
        self.panel.tool_result.setText("Working…")
        self._tool = self._slow.submit(fn, *args)

    def _apply_tool(self, job: Future) -> None:
        try:
            r = job.result()
        except humlog.HumError as e:
            self.panel.tool_result.setText(str(e))
            return
        except Exception as e:
            self.panel.tool_result.setText(f"Couldn't answer: {type(e).__name__}: {e}")
            return
        self.panel.tool_result.setText(r["sentence"])

    # ---- closing -----------------------------------------------------------------------------------------
    def close(self) -> None:
        self.timer.stop()
        self.window.close()
        self._stop_stats(wait=True)
        self.detach()
        self.mon.close()
        self.hum.close()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._slow.shutdown(wait=False, cancel_futures=True)


# ---- hooks the live window calls ------------------------------------------------------------------------

def install(win) -> None:
    """End of LiveWindow._build_ui: the running monitor (`win.monitor`), its hidden window, actions and chip."""
    win.monitor = monitor.Monitor()
    win.monitor_gui = MonitorGui(win)


def restore(win, s) -> None:
    """_restore_settings (before the mic opens): monitor/keep_clips (off), monitor/dont_save_speech (on),
    monitor/paused (off)."""
    g = win.monitor_gui
    g.panel.keep_clips.setChecked(s.value(KEEP_CLIPS_KEY, False, type=bool))
    g.panel.no_speech.setChecked(s.value(SPEECH_KEY, True, type=bool))
    g._keep_clips(g.panel.keep_clips.isChecked())
    g._no_speech(g.panel.no_speech.isChecked())
    g.set_paused(s.value(PAUSED_KEY, False, type=bool))


def save(win, s) -> None:
    g = win.monitor_gui
    s.setValue(KEEP_CLIPS_KEY, g.panel.keep_clips.isChecked())
    s.setValue(SPEECH_KEY, g.panel.no_speech.isChecked())
    s.setValue(PAUSED_KEY, g.paused)


def attach(win) -> None:
    win.monitor_gui.attach()


def detach(win) -> None:
    win.monitor_gui.detach()


def chip(win) -> str:
    g = getattr(win, "monitor_gui", None)
    return g.chip() if g is not None else ""


def close(win) -> None:
    win.monitor_gui.close()
