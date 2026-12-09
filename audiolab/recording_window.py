"""A recording up close: whole-recording spectrogram, a selectable stretch with its spectrum, playback.

`RecordingCanvas` (graphs with the readout plate on the picture) is also what the command line renders offscreen
to PNG.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QLabel, QMainWindow, QMessageBox, QSizePolicy, QSplitter,
                               QToolBar, QVBoxLayout, QWidget)

from . import audio_io, callquality, sounds, theme, video
from .audio_io import ClipPlayer, Marker
from .colour_modes import monitor_normal, recording_normal, recording_start, rolling_average
from .display import Display
from .doppler_gui import DopplerCard
from .dsp import (ABSOLUTE, CHANGES, DEFAULT_RANGES, UNUSUAL, SpectrogramAnalyzer, ToneAnalyzer, ViewSettings,
                  format_hz, format_span)
from .inspector import Inspector, NavRow, field_row, page_box, primary_button
from .paths import PICTURES
from .plots import Hover, SpectroView, describe_hover
from .sounds_gui import APP_THREADS, Background, SoundsCard, lanes
from .spectrogram import ColumnStore, analyse_recording
from .video_panel import VideoPanel
from .video_panel import describe as describe_video
from .widgets import Readout, ViewControls, fit_screen, hbox, install_keys_to_focus, muted_label

KEPT = 4                    # stretches whose slow measures a canvas keeps (the selection, the baseline, a few more)
ANALYSE_AT_ONCE = 3_000_000     # samples (about a minute at 48 kHz): longer recordings are analysed on a
                                # background thread while their window is already open
PLATE_WIDTH = 330           # px: the window's readout plate (longer lines wrap)
PLATE_BIG_PT = 18           # its tone, smaller than the live window's: the plate lies over part of the recording
COMPACT_BELOW = 360         # px: a graph area shorter than this (picture under ~300 px, e.g. under a video) gets the
                            # one-line plate (a message on it still wraps)
DRAG_HINT = "Drag across the picture to pick a stretch"
STATUS_S = 6.0              # a message in the window's toolbar gives way to the usual line after this long


def save_failed(what: str, e: OSError) -> str:
    """'Couldn't save the picture: Access is denied' (the reason without the path, when the system gives one)."""
    return f"Couldn't save {what}: {getattr(e, 'strerror', None) or e}"


def _seconds(t: float) -> str:
    """'0.25 s', or '0.021 ms' for what rounds to 0.00 s."""
    return f"{t:.2f} s" if t >= 0.005 else f"{t * 1000:.2g} ms"


def _kept(memo: dict, key, make):
    """memo[key], made by make() when missing; only the KEPT most recently used keys stay."""
    value = memo.pop(key) if key in memo else make()
    memo[key] = value
    while len(memo) > KEPT:
        del memo[next(iter(memo))]
    return value


def _stretch_rows(x: np.ndarray, fs: int, view: ViewSettings, first: int, end: int) -> np.ndarray | None:
    """The stretch's mean spectrum on the view's grid rows (None if it's empty)."""
    part = x[first:end]
    return SpectrogramAnalyzer(fs, view).average_rows(part) if len(part) else None


def _analysis(x: np.ndarray, fs: int, view: ViewSettings, span: tuple[int, int], power=None) -> tuple:
    """The slow part of RecordingCanvas.set_view, for any thread: the spectrogram of all of x, and what select
    shows for the stretch span = (first, end sample): its mean spectrum on the grid rows and its tone power
    (`power` when it's known already). Raises ValueError if the view can't work for this sound."""
    an, store = analyse_recording(x, fs, view)
    if power is None:
        power = ToneAnalyzer(fs).mean_power(x[span[0]:span[1]])
    return an, store, span, _stretch_rows(x, fs, view, *span), power


def whole_analysis(x: np.ndarray, fs: int, view: ViewSettings) -> tuple:
    """RecordingCanvas.set_view's `done` for a canvas given all of x (set_audio selects all of it), worked out on
    any thread. Raises ValueError if the view can't work for this sound."""
    x, fs = np.asarray(x, np.float32), int(fs)
    return _analysis(x, fs, view, (0, int(len(x) / fs * fs)))


class RecordingCanvas(QWidget):
    """The whole-recording spectrogram with the readout plate on it; the side spectrum shows the selected stretch.
    `compactChanged(on)`: the picture got too short for the full plate (the window then shows the selection line,
    `span_line`, in its toolbar)."""

    selectionChanged = Signal(float, float)
    compactChanged = Signal(bool)

    def __init__(self, interactive: bool = True, parent=None):
        super().__init__(parent)
        self.interactive = interactive
        self.x = np.zeros(0, np.float32)
        self.fs = 48000
        self.markers: list[Marker] = []
        self.analysis: ViewSettings | None = None
        self.store: ColumnStore | None = None
        self.tones: ToneAnalyzer | None = None
        self.sel = (0.0, 0.0)
        self.colours: dict = {"mode": ABSOLUTE}
        self.note = ""                          # the recording's name: saved pictures show it beside the selection
        self.monitor_normal: tuple | None = None    # Unusual: the Room monitor's normal for this recording, if known
        self.status = ""                        # sample rate and analysis, once analysed
        self.span_line = ""                     # the selection in words ("Selected 4.00 – 18.00 s (14 s of 24 s)")
        self.shortest_s = 0.0                   # the shortest stretch the analysis can measure
        self.compact = False                    # the one-line plate (a short picture)
        self._placing = False                   # the drawn selection is being moved to self.sel
        self._extra: list[str] = []             # the plate's selection line after the selection itself
        # select's slow measures of recent stretches, so a display change or the same stretch again doesn't
        # redo them: (analysis, first, end sample) -> grid rows; (first, end) -> tone power
        self._rows_kept: dict = {}
        self._power_kept: dict = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 8, 8, 4)
        lay.setSpacing(6)
        self.readout = Readout()                # compact: in the window it lies over the recording
        self.readout.layout().setContentsMargins(10, 6, 10, 8)
        self.readout.setStyleSheet(f"QLabel#big {{ font-size: {PLATE_BIG_PT}pt; }}")
        self.readout.big.setMinimumWidth(0)
        for label in (self.readout.line1, self.readout.line2):
            label.setWordWrap(True)             # a long message or file name wraps rather than being cut
        self.view = SpectroView(live=False)
        self.view.regionChanged.connect(self._region_set)
        if interactive:                         # over the picture's top-left corner
            self.readout.setFixedWidth(PLATE_WIDTH)
            self.readout.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)     # the selection lies under it
            self.view.pin_overlay(self.readout)
        else:                                   # saved pictures: a strip above the graphs, so it hides no data
            self.readout.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
            lay.addWidget(self.readout)
        lay.addWidget(self.view, 1)
        self.hover = muted_label(wrap=False)    # what the pointer is over, only while it is
        policy = self.hover.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        policy.setRetainSizeWhenHidden(interactive)     # the picture doesn't jump when it shows
        self.hover.setSizePolicy(policy)
        self.hover.hide()
        lay.addWidget(self.hover)
        self.view.hovered.connect(self._hovered)
        if not interactive:
            self.view.region.hide()

    @property
    def duration(self) -> float:
        return len(self.x) / self.fs

    @property
    def mode(self) -> int:
        return int(self.colours.get("mode", ABSOLUTE))

    def set_audio(self, x: np.ndarray, fs: int, markers: list[Marker]) -> None:
        self.x, self.fs, self.markers = np.asarray(x, np.float32), int(fs), markers
        self.tones = ToneAnalyzer(self.fs)
        self.sel = (0.0, self.duration)
        self._rows_kept.clear()
        self._power_kept.clear()
        # a saved experiment marks its baseline phase: Changes compares with it
        self.baseline = next(((m.start, m.end) for m in markers if m.label == "baseline" and m.end is not None),
                             None)

    def _span(self, a: float, b: float) -> tuple[int, int]:
        return int(a * self.fs), int(b * self.fs)

    def analysis_job(self, view: ViewSettings):
        """The slow part of set_view(view) as work for any thread (it takes the sound and the selection as they
        are now); its result goes to set_view(view, done)."""
        x, fs, span = self.x, self.fs, self._span(*self.sel)
        power = self._power_kept.get(span)          # (the tone power doesn't depend on the view)
        return lambda: _analysis(x, fs, view, span, power)

    def show_axes(self, view: ViewSettings) -> None:
        """Before a slow first analysis: the axes and the colour scale it will have (cheap), so the window lays
        out as it will look; set_view brings the picture. Nothing happens if the view can't work for this sound
        (set_view says why)."""
        try:
            grid = SpectrogramAnalyzer(self.fs, view).grid
        except ValueError:
            return
        self._place(grid)
        mode, ranges, shown = self._scale()
        has = self.colours.get("baseline") is not None or self.baseline is not None
        self.view.set_colors(mode, ranges[mode], ranges[ABSOLUTE], has_baseline=has, display=shown)

    def _place(self, grid) -> None:
        self.view.set_grid(grid, self.store)
        self.view.set_time_extent(0.0, max(self.duration, 1e-3))
        self.view.set_marks([(m.start, m.label) for m in self.markers if m.end is None])
        self.view.set_spans([(m.start, m.end) for m in self.markers if m.end is not None])
        self._draw_selection()

    def _draw_selection(self) -> None:
        """Move the drawn selection to self.sel (when it was set from code, or dragged past an end and clamped)."""
        region = self.view.region
        if region is None or max(abs(r - s) for r, s in zip(region.getRegion(), self.sel)) < 1e-9:
            return
        self._placing = True
        try:
            region.setRegion(self.sel)
        finally:
            self._placing = False

    def _region_set(self, a: float, b: float) -> None:
        if not self._placing:                   # a drag (or a click) chose a stretch
            self.select(a, b)

    def set_view(self, view: ViewSettings, done: tuple | None = None) -> None:
        """Analyse with new settings, or show `done`: what analysis_job(view) worked out (e.g. on another
        thread) for this sound. Raises ValueError if they can't work for this sound."""
        an, self.store, span, rows, power = done if done is not None else self.analysis_job(view)()
        self.analysis = view
        for memo, key, value in ((self._rows_kept, (view, *span), rows), (self._power_kept, span, power)):
            memo.pop(key, None)                 # what was just worked out replaces anything kept
            _kept(memo, key, lambda v=value: v)
        self._place(an.grid)
        self.status = f"{self.fs:,} Hz  ·  {an.describe()}"
        # what select can measure: a stretch must hold one slice of the picture and one of the tone finder
        self.shortest_s = max(max(band.window_s for band in an.bands), self.tones.n / self.fs)
        self.set_colors(self.colours)

    def _scale(self) -> tuple:
        """(mode, colour range per mode, display options or None) from self.colours."""
        c = self.colours
        ranges = {**DEFAULT_RANGES, **{int(k): tuple(v) for k, v in c.get("ranges", {}).items()}}
        if isinstance(c.get("range"), (tuple, list)):
            ranges[self.mode] = tuple(c["range"])
        shown = c.get("display")
        if shown is not None and not isinstance(shown, Display):
            shown = Display.from_dict(shown)
        return self.mode, ranges, shown

    def set_colors(self, colours: dict) -> None:
        """{"mode", "ranges": {mode: (lo, hi)} (as the app keeps them), or "range": (lo, hi), "fit" or "auto"
        for this mode, "auto": {mode: bool} (Auto range per mode, as the app keeps it), "baseline": (t0, t1)
        seconds for Changes, "normal": (freqs_hz, level_db) for Unusual (default: the recording's own
        20th percentile per row), and "display": a display.Display or its dict (missing: unchanged)}.
        Ranges hold; "fit" sets one once from the picture; Auto follows the whole picture's peak."""
        self.colours = dict(colours)
        c = self.colours
        mode, ranges, shown = self._scale()
        if c.get("baseline") is not None:
            self.baseline = tuple(c["baseline"])
        redraw = False
        if self.store is not None and self.baseline != self.store.baseline_span:
            if self.baseline is None or not self.store.set_baseline(self.baseline):
                self.baseline = None
                self.store.set_baseline(None)
            redraw = mode == CHANGES
        has = self.baseline is not None
        if mode == UNUSUAL and self.store is not None and self.store.normal_rows() is None:
            normal = c.get("normal", self.monitor_normal)
            if normal is not None:
                self.store.set_normal(*normal)
            else:
                own = recording_normal(self.store)
                self.store.set_normal(None if own is None else self.store.grid.freqs, own)
        self.view.set_colors(mode, ranges[mode], ranges[ABSOLUTE], has_baseline=has, redraw=redraw, display=shown)
        if c.get("range") == "fit":
            found = self.view.fit_levels(self.duration)
            if found is not None:
                self.view.set_colors(mode, found, found if mode == ABSOLUTE else ranges[ABSOLUTE], has_baseline=has)
        auto = {int(k): bool(v) for k, v in c.get("auto", {}).items()}     # Auto range per mode
        self.view.set_auto(c.get("range") == "auto" or (auto.get(mode, False) and "range" not in c))
        if self.store is not None:
            self.select(*self.sel)

    def set_sounds(self, result: dict | None) -> None:
        """Lanes of recognised sounds (a sounds.recognize result) along the top of the picture; None clears."""
        self.view.set_sounds(lanes(result) if result else [])

    def _rows(self, a: float, b: float) -> np.ndarray | None:
        key = (self.analysis, *self._span(a, b))
        return _kept(self._rows_kept, key, lambda: _stretch_rows(self.x, self.fs, *key))

    def _power(self, a: float, b: float) -> np.ndarray | None:
        first, end = key = self._span(a, b)
        return _kept(self._power_kept, key, lambda: self.tones.mean_power(self.x[first:end]))

    def select(self, a: float, b: float) -> None:
        a, b = (min(max(0.0, t), self.duration) for t in sorted((a, b)))
        self.sel = (a, b)
        self._draw_selection()
        whole = a <= 0 and b >= self.duration
        self.span_line = (f"Whole recording ({format_span(self.duration)})" if whole else
                          f"Selected {a:.2f} – {b:.2f} s ({format_span(b - a)} of {format_span(self.duration)})")
        self._extra = []
        if self.store is None:                  # no picture yet (still analysing): the selection waits for it
            return
        rows = self._rows(a, b)
        power = self._power(a, b)
        if rows is None or power is None:
            self.view.set_spectrum(None, None)
            self.view.set_peak(None)
            if self.duration < self.shortest_s:
                self.readout.show_message(f"Too short to analyse: this recording lasts {_seconds(self.duration)} "
                                          f"(the picture needs at least {_seconds(self.shortest_s)}).")
            else:
                self.readout.show_message("Select a longer stretch: it has to hold at least one analysis slice.")
            self._show_line2()
            self.selectionChanged.emit(a, b)
            return
        d = self.view.display
        if self.mode == CHANGES and d.changes_rolling:      # rolling Changes compares with the N s before
            base = rolling_average(self.store, a, d.rolling_s)
            what = f"grey line: the {d.rolling_s:g} s before the selection"
        else:
            base = self._rows(*self.baseline) if self.baseline is not None else None
            what = "grey line: the baseline"
        self.view.set_spectrum(rows, None, base)
        tone = self.tones.strongest(power, self.analysis.fmin, self.analysis.fmax)
        self.readout.show_tone(tone, context="selection")
        self.view.set_peak(tone.freq if tone is not None else None, format_hz(tone.freq) if tone is not None else "")
        self._extra = [what] if base is not None else []
        self._show_line2()
        self.selectionChanged.emit(a, b)

    def _strip_line(self) -> str:
        """The selection line of a saved picture: the recording's name, the selection, what the grey line is."""
        return "  ·  ".join(p for p in (self.note, self.span_line, *self._extra) if p)

    def _show_line2(self) -> None:
        if not self.interactive:                # the strip above a saved picture
            self.readout.set_line2(self._strip_line())
            return
        whole = self.sel[0] <= 0 and self.sel[1] >= self.duration
        self.readout.set_line2("  ·  ".join([DRAG_HINT if whole else self.span_line, *self._extra]))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        compact = self.interactive and self.view.height() < COMPACT_BELOW
        if compact != self.compact:             # a short picture (under a video): the plate shrinks to one line
            self.compact = compact
            self._plate_compact(compact)
            self.compactChanged.emit(compact)

    def _plate_compact(self, on: bool) -> None:
        plate = self.readout
        plate.set_compact(on)                   # its lines still wrap: the plate ignores the mouse, so a line cut
                                                # short could never show its tooltip (a tone's line is short anyway)
        if on:
            plate.setMinimumWidth(0)
        else:
            plate.setFixedWidth(PLATE_WIDTH)

    def picture(self) -> QPixmap:
        """What a saved picture shows: the graphs, with the readout in a strip above them rather than over the
        picture (an interactive canvas's plate lies over it), naming the recording. The pointer's readings (the
        crosshair, its box and the line under the graphs) stay out of it."""
        plate = self.readout
        hover = self.hover.isVisible()
        self.hover.hide()
        self.view.hide_hover()
        try:
            if not self.interactive or not plate.isVisible():
                return self.grab()
            plate.hide()
            graphs = self.grab()
            plate.show()
            shot = self._strip(plate)
        finally:
            self.hover.setVisible(hover)
        top = self.layout().contentsMargins().top()
        dpr = graphs.devicePixelRatio()
        out = QPixmap(graphs.width(), graphs.height() + round((top + shot.height() / dpr) * dpr))
        out.setDevicePixelRatio(dpr)
        out.fill(QColor(theme.BG))
        p = QPainter(out)
        p.drawPixmap(QPointF(self.layout().contentsMargins().left(), top), shot)
        p.drawPixmap(QPointF(0, top + shot.height() / dpr), graphs)
        p.end()
        return out

    def _strip(self, plate: Readout) -> QPixmap:
        """The plate as a saved picture's strip: in full (even while it's one line), with the recording's name."""
        line2, geometry = plate.line2.text(), plate.geometry()
        if self.compact:
            self._plate_compact(False)
        plate.set_line2(self._strip_line())
        plate.layout().activate()
        width = max(PLATE_WIDTH, plate.minimumWidth())
        plate.resize(width, plate.heightForWidth(width) if plate.hasHeightForWidth() else plate.sizeHint().height())
        try:
            return plate.grab()
        finally:
            plate.set_line2(line2)
            if self.compact:
                self._plate_compact(True)
            plate.setGeometry(geometry)

    def _hovered(self, h: Hover | None) -> None:
        if h is None or not self.interactive:
            self.hover.hide()
        else:
            self.hover.setText(describe_hover(h, self.mode, False, self.view.display))
            self.hover.show()


class RecordingWindow(QMainWindow):
    """Opens one recording: pick a stretch, read its tones, play it back, save a picture."""

    def __init__(self, path: Path, view: ViewSettings, colours: dict):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.path = path
        # A video shows its frames above the spectrogram. The panel opens the file once (decoder thread and facts);
        # if building the window then fails it must close, else its thread lives on and keeps the file locked.
        self.video: VideoPanel | None = None
        if video.is_video_path(path):
            try:
                self.video = VideoPanel(path)
            except video.VideoError:
                pass                                # no picture to show (read_audio says if the file is unreadable)
        try:
            self._build(path, view, colours)
        except BaseException:
            if self.video is not None:
                self.video.close()
                self.video = None
            self.deleteLater()                      # don't leave a half-built window among the top-level ones
            raise

    def _build(self, path: Path, view: ViewSettings, colours: dict) -> None:
        if self.video is not None:                  # Video: its decoder has probed the file already
            self.data, self.fs = video.read_audio(path, self.video.server.probed)
        else:
            self.data, self.fs = audio_io.read_audio(path)
        if not len(self.data):
            raise ValueError("The file holds no sound.")
        # a damaged or odd float file may hold NaN/inf: they read as silence (as on the command line)
        self.data, self.non_finite = audio_io.finite(self.data)
        self.player = ClipPlayer()
        self.play_from = 0.0
        self.setWindowTitle(f"{path.name} · Audio Lab")
        fit_screen(self, *((1320, 820) if self.video is None else (1560, 960)))

        self.canvas = RecordingCanvas(interactive=True)
        self.canvas.note = path.name
        self.controls = ViewControls(live=False)
        self.controls.set_nyquist(self.fs / 2)
        self.controls.set_view(view)
        self.controls.set_colour_state(colours)
        self.controls.analysisChanged.connect(self._analyze)
        self.controls.displayChanged.connect(self._show_colours)
        self.controls.fitRequested.connect(self._fit)
        self.controls.baselineRequested.connect(self._use_selection_as_baseline)
        self.controls.hover_popup.toggled.connect(self.canvas.view.popup.set_on)
        self.canvas.view.rangeEdited.connect(lambda lo, hi: self.controls.set_range(self.controls.color_mode, lo, hi))
        self.canvas.view.rangeReset.connect(lambda: self.controls.set_range(
            self.controls.color_mode, *DEFAULT_RANGES[self.controls.color_mode]))
        # the auto range shows in the range boxes; a manual range turns it off
        self.canvas.view.autoLevels.connect(self.controls.show_auto_range)
        self.controls.autoTurnedOff.connect(lambda _m: self.say("Auto range is off for this colouring: your range "
                                                                "holds."))
        start = recording_start(path, len(self.data) / self.fs)
        self.canvas.monitor_normal = monitor_normal(start) if start is not None else None
        # a baseline set from the selection holds over display changes and channel switches (else the marker's)
        self.chosen_baseline: tuple | None = None
        self.canvas.colours = self._colour_state()

        channels = self.data.shape[1]
        self.channel = QComboBox()
        for ch in range(channels):
            self.channel.addItem(f"Channel {ch + 1}", ch)
        self.channel.currentIndexChanged.connect(lambda _: self._load_channel())
        self.recognized: dict | None = None
        self.recognition = Background(self)
        self.recognition.done.connect(self._sounds_found)
        self.call_quality_windows: list = []                      # codec comparisons opened from here
        self.inspector = Inspector()

        page, lay = page_box()                      # Tools: the file, then the tools that open a page
        name = QLabel(path.name)
        name.setObjectName("title")
        name.setWordWrap(True)
        lay.addWidget(name)
        lay.addWidget(muted_label(f"{len(self.data) / self.fs:.1f} s  ·  {self.fs:,} Hz  ·  "
                                  f"{channels} channel{'s' if channels > 1 else ''}"))
        if self.non_finite:
            lay.addWidget(muted_label(f"{self.non_finite:,} sample{'s' if self.non_finite > 1 else ''} weren't "
                                      "numbers and are read as silence"))
        if self.video is not None:
            lay.addWidget(muted_label(f"Video: {describe_video(self.video.info)}"))
        if channels > 1:
            lay.addLayout(field_row("Channel", self.channel, "The channel the picture, readout and tools use"))
        self.sel_from, self.sel_to = self._time_box("Selection start"), self._time_box("Selection end")
        lay.addLayout(field_row("Selection", hbox(self.sel_from, QLabel("to"), self.sel_to),
                                "The stretch the readout, Play, Doppler and Call quality use. Drag across the "
                                "picture to pick one; double-click it, Esc or Ctrl+A for the whole recording"))
        lay.addSpacing(8)
        self.doppler_row = NavRow("Doppler")
        self.doppler_row.setToolTip("Speed and closest distance of a car, train or siren going past")
        self.doppler_row.clicked.connect(lambda: self.inspector.show_page("doppler"))
        self.cq_row = NavRow("Call quality")
        self.cq_row.setToolTip("How the selection would come through a voice call")
        self.cq_row.clicked.connect(lambda: self.inspector.show_page("callquality"))
        lay.addWidget(self.doppler_row)
        lay.addWidget(self.cq_row)
        lay.addStretch(1)
        self.inspector.add_page("tools", "Tools", page, segment=True)

        page, lay = page_box()
        lay.addWidget(self.controls)
        lay.addStretch(1)
        self.inspector.add_page("view", "View", page, segment=True)
        for anchor, widget in self.controls.anchors.items():
            self.inspector.add_anchor("view", anchor, widget)

        page, lay = page_box()
        self.sounds_card = SoundsCard()
        self.sounds_card.on_picture.toggled.connect(lambda _on: self._draw_sounds())
        self.sounds_card.downloadRequested.connect(self._download_sounds)
        lay.addWidget(self.sounds_card)
        lay.addStretch(1)
        self.inspector.add_page("sounds", "Sounds", page, segment=True)

        page, lay = page_box()
        self.doppler_card = DopplerCard(self)
        self.doppler_card.summaryChanged.connect(self.doppler_row.set_value)
        lay.addWidget(self.doppler_card)
        lay.addStretch(1)
        self.inspector.add_page("doppler", "Doppler", page, back="tools")

        page, lay = page_box()
        self.cq_span = QLabel()
        lay.addLayout(field_row("Compares", self.cq_span, "The selection, or the whole recording when less than "
                                f"{callquality.MIN_SECONDS:g} s is selected. At most {callquality.MAX_SECONDS} s"))
        lay.addLayout(field_row("With", QLabel("Opus 64/32/16 kbps · MP3 128 kbps"),
                                "Opus at 64, 32 and 16 kbps (most voice and video calls: 16 is a poor connection, "
                                "64 a good one) and MP3 at 128 kbps, side by side"))
        self.compare_btn = primary_button("Compare")
        self.compare_btn.clicked.connect(self.call_quality)
        lay.addWidget(self.compare_btn)
        lay.addStretch(1)
        self.inspector.add_page("callquality", "Call quality", page, back="tools")
        for changed in (self.canvas.view.regionChanged, self.canvas.selectionChanged, self.inspector.pageChanged):
            changed.connect(lambda *_: self._show_compared())
        self.canvas.selectionChanged.connect(lambda *_: self._show_selection())

        splitter = QSplitter()
        if self.video is None:
            splitter.addWidget(self.canvas)
        else:                                       # Video: the frames on top, the spectrogram below
            left = QSplitter(Qt.Orientation.Vertical)
            left.addWidget(self.video)
            left.addWidget(self.canvas)
            left.setStretchFactor(0, 1)
            left.setStretchFactor(1, 1)
            left.setSizes([470, 490])
            splitter.addWidget(left)
        splitter.addWidget(self.inspector)
        splitter.setCollapsible(1, False)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([980, 340] if self.video is None else [1220, 340])
        self.setCentralWidget(splitter)
        self.canvas.view.barClicked.connect(lambda: self.inspector.show_page("view", focus="colours"))
        self.canvas.view.freqRulerClicked.connect(lambda: self.inspector.show_page("view", focus="frequency"))

        tb = QToolBar("Recording")
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        self.play_act = QAction(theme.glyph("play"), "Play selection", self)
        self.play_act.setShortcut(QKeySequence("Space"))
        self.play_act.setToolTip("Play the selected stretch on the speakers (Space). Drag across the picture to "
                                 "choose it" + ("." if self.video is None else
                                                "; the video shows the edge you moved last."))
        self.play_act.triggered.connect(self.toggle_play)
        pic = QAction(theme.glyph("picture"), "Save picture", self)
        pic.setShortcut(QKeySequence("P"))
        pic.setToolTip("Save the picture as a PNG in the pictures folder (P)")
        pic.triggered.connect(self.save_picture)
        folder = QAction(theme.glyph("open"), "Show in folder", self)
        folder.setShortcut(QKeySequence("Ctrl+Shift+O"))
        folder.setToolTip("Open the folder that holds this recording (Ctrl+Shift+O)")
        folder.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent))))
        for act in (self.play_act, pic, folder):
            tb.addAction(act)
        play = tb.widgetForAction(self.play_act)    # as wide as "Play selection" while it says "Stop": the
        play.setMinimumWidth(play.sizeHint().width())   # buttons beside it don't move
        whole = QAction("Select the whole recording", self)
        whole.setShortcut(QKeySequence("Ctrl+A"))
        whole.triggered.connect(self.select_all)
        self.addAction(whole)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.status = muted_label(wrap=False)
        tb.addWidget(self.status)
        self._said = QTimer(self)                   # a message gives way to the usual line after STATUS_S
        self._said.setSingleShot(True)
        self._said.setInterval(round(STATUS_S * 1000))
        self._said.timeout.connect(self._show_rest)
        self.canvas.compactChanged.connect(lambda _on: self._show_rest())

        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._play_tick)
        self.analysing = False                      # a long recording's analysis is running in the background
        self.analysis_failed = False                # …or failed (it ran out of memory, say)
        self.analysis_worker = Background(self)
        self.analysis_worker.done.connect(self._analysed)
        self._download_asked = False                # the sound model may be downloaded (the user pressed Download)
        self._load_channel()
        if self.video is not None:                  # Video: the stopped video shows a selection edge
            self._edge = 0                          # 0 = start (the default), 1 = end: the one moved last
            self._region = self.canvas.sel          # where the analysis puts the selection (it may still run)
            self.canvas.view.region.sigRegionChanged.connect(self._region_moved)
            self.video.set_time(self._region[0])
        install_keys_to_focus(self)                 # Space and letters reach a focused checkbox, list or button
        self.canvas.view.setFocus()                 # opens with the keys on the picture, not a ring on the Tools pill

    def _time_box(self, name: str) -> QDoubleSpinBox:
        """One end of the selection, in seconds (the Tools page's keyboard route to it)."""
        box = QDoubleSpinBox()
        box.setDecimals(2)
        box.setSuffix(" s")
        box.setSingleStep(0.1)
        box.setRange(0.0, len(self.data) / self.fs)
        box.setKeyboardTracking(False)              # typing 12 doesn't select 1 s first
        box.setAccessibleName(name)
        box.valueChanged.connect(lambda _v: self.canvas.select(self.sel_from.value(), self.sel_to.value()))
        return box

    def _show_selection(self) -> None:
        """The selection in the From/To boxes (and, with the one-line plate, in the toolbar)."""
        for box, t in zip((self.sel_from, self.sel_to), self.canvas.sel):
            box.blockSignals(True)
            box.setValue(t)
            box.blockSignals(False)
        self._show_rest()

    def select_all(self) -> None:
        self.canvas.select(0.0, self.canvas.duration)

    def say(self, text: str) -> None:
        """A message in the toolbar; after STATUS_S it gives way to the usual line."""
        self.status.setText(text)
        self._said.start()

    def _show_rest(self) -> None:
        """The toolbar's usual line (unless a message is showing): the analysis, or the selection while the plate
        is one line."""
        if self._said.isActive():
            return
        if self.analysing:
            text = "Analysing the recording…"
        elif self.analysis_failed:
            text = "Couldn't analyse the recording"
        else:
            text = self.canvas.span_line if self.canvas.compact else self.canvas.status
        self.status.setText(text)

    def _load_channel(self) -> None:
        ch = self.channel.currentData() or 0
        self.canvas.set_audio(self.data[:, ch], self.fs, audio_io.read_markers(self.path))
        self._show_selection()
        self._show_compared()
        self._analyze()
        x, fs = self.canvas.x, self.fs
        self._sounds_found(None)
        self.recognition.cancel()                   # the other channel's sounds no longer apply
        # after a background analysis, as after one done at once: side by side they'd need the memory of both
        self._listen = lambda: self.recognition.run(lambda: sounds.recognize(x, fs, sounds.recognizer(APP_THREADS)))
        self._listening = False
        if sounds.have_model() or self._download_asked:
            self.sounds_card.show_busy()
        else:                                       # nothing downloads until the user asks
            self.sounds_card.show_offer()
        if not self.analysing:
            self._start_listening()

    def _start_listening(self) -> None:
        """Sound recognition of the channel shown, if it hasn't started yet and the model is here (or the user
        asked for its download)."""
        if self._listen is None or self._listening:
            return
        if not sounds.have_model():
            if not self._download_asked:
                self.sounds_card.show_offer()
                return
            self.sounds_card.show_downloading()
        self._listening = True
        self._listen()

    def _download_sounds(self) -> None:
        """The Sounds page's Download (or Try again): fetch the model, then name the sounds."""
        self._download_asked = True
        if self.analysing:                          # recognition (and with it the download) follows the analysis
            self.sounds_card.show_busy()
        else:
            self._start_listening()

    def _sounds_found(self, result: dict | str | None) -> None:
        if isinstance(result, str) and not sounds.have_model():     # the download failed: offer it again
            self._download_asked = self._listening = False
            self.sounds_card.show_download_failed(result)
        elif result is not None:
            self.sounds_card.show_result(result)
        self.recognized = result if isinstance(result, dict) else None
        self._draw_sounds()

    def _draw_sounds(self) -> None:
        self.canvas.set_sounds(self.recognized if self.sounds_card.on_picture.isChecked() else None)

    def _show_compared(self) -> None:
        """The Call quality page's stretch, as open_from will compare it; Compare is off (with the reason) when
        the comparison couldn't run."""
        from .callquality_window import stretch     # here: that module imports this one
        a, b, whole = stretch(self.canvas)
        length = b - a
        if length < callquality.MIN_SECONDS:
            problem = f"{_seconds(length)}: needs at least {callquality.MIN_SECONDS:g} s"
        elif length > callquality.MAX_SECONDS:
            problem = f"{length:,.0f} s: select {callquality.MAX_SECONDS} s or less"
        else:
            problem = ""
        self.cq_span.setText(f"<span style='color: {theme.WARN}'>{problem}</span>" if problem else
                             "Whole recording" if whole else f"{a:.2f} – {b:.2f} s")
        self.compare_btn.setEnabled(not problem)

    def _analyze(self) -> None:
        """Analyse with the View controls' settings: a short recording at once; a long one on a background
        thread, so the window opens (and stays usable) at once and the picture and readout follow."""
        view = self.controls.view_settings()
        work = self.canvas.analysis_job(view)
        if len(self.canvas.x) <= ANALYSE_AT_ONCE:
            try:
                done = work()
            except ValueError as e:
                done = str(e)
            self._show_analysis(view, done)
            return
        x = self.canvas.x

        def job() -> tuple:
            try:
                return x, view, work(), False
            except Exception as e:      # shown in the window rather than lost with the thread
                if isinstance(e, ValueError):
                    return x, view, str(e), False
                return x, view, f"Couldn't analyse it: {type(e).__name__}: {e}", True
        self.analysing = True
        self.analysis_failed = False
        self._show_rest()
        if self.canvas.store is None:               # the first: its axes now, the picture when it's done
            self.canvas.show_axes(view)
            self.canvas.readout.show_message("Working out the spectrogram of the whole recording…", theme.MUTED)
        self.analysis_worker.run(job)

    def _analysed(self, result: tuple) -> None:
        """A background analysis is done: show it (the Doppler overlay follows the new frequency axis), then let
        sound recognition start if it waited for it (not after a failure such as running out of memory)."""
        x, view, done, failed = result
        if x is not self.canvas.x or view != self.controls.view_settings():
            return                                  # for another channel or view: the newer analysis follows
        self.analysing = False
        self.analysis_failed = failed
        self._show_analysis(view, done)
        self.doppler_card.redraw()
        if failed:
            self._listen = None
            self.sounds_card.show_result("Sound names wait for the spectrogram, which couldn't be worked out.")
        self._start_listening()

    def _show_analysis(self, view: ViewSettings, done: tuple | str) -> None:
        """`done`: what the canvas's analysis_job worked out, or why it couldn't (a message)."""
        try:
            if isinstance(done, str):
                raise ValueError(done)
            self.canvas.set_view(view, done)
        except ValueError as e:
            self.canvas.readout.show_message(str(e))
        else:
            self._show_baseline()
        self._show_rest()

    def _show_colours(self) -> None:
        """The View controls' colours on the picture (kept for it while the first analysis is still running)."""
        if self.canvas.store is None and self.analysing:
            self.canvas.colours = self._colour_state()
        else:
            self.canvas.set_colors(self._colour_state())

    def _fit(self) -> None:
        found = self.canvas.view.fit_levels(self.canvas.duration)
        if found is not None:
            self.controls.set_range(self.controls.color_mode, *found)

    def _colour_state(self) -> dict:
        """The View controls' colours, plus the baseline chosen from the selection (if any)."""
        state = self.controls.colour_state()
        if self.chosen_baseline is not None:
            state["baseline"] = self.chosen_baseline
        return state

    def _use_selection_as_baseline(self) -> None:
        a, b = self.canvas.sel
        if b - a < 0.2:
            self.say("Select at least 0.2 s to use as the baseline.")
            return
        self.chosen_baseline = (a, b)
        self._show_colours()
        self._show_baseline()

    def _show_baseline(self) -> None:
        span = self.canvas.baseline
        self.controls.set_baseline_text("No baseline: select a quiet stretch and use it." if span is None else
                                        f"Baseline: {span[0]:.2f} – {span[1]:.2f} s.")

    def _region_moved(self) -> None:
        """Video: follow the selection edge being moved (as it's dragged) while nothing plays."""
        a, b = self.canvas.view.region.getRegion()
        if a != self._region[0]:
            self._edge = 0
        elif b != self._region[1]:
            self._edge = 1
        self._region = (a, b)
        if not self.player.playing:
            self.video.set_time(self._region[self._edge])

    def toggle_play(self) -> None:
        if self.player.playing:
            self._stop()
            return
        a, b = self.canvas.sel
        clip = self.canvas.x[int(a * self.fs):int(b * self.fs)]
        if not len(clip):
            self.say("Select a stretch to play")
            return
        try:
            self.player.play(clip, self.fs)
        except Exception as e:
            QMessageBox.warning(self, "Audio Lab", f"Couldn't play the recording:\n{e}")
            return
        self.play_from = a
        self.play_act.setText("Stop")
        self.play_act.setIcon(theme.glyph("stop"))
        self.timer.start()

    def _play_tick(self) -> None:
        if self.player.playing:
            t = self.play_from + self.player.position_s
            self.canvas.view.set_playhead(t)
            if self.video is not None:              # the frame for the middle of the coming tick (it stays up
                self.video.set_time(t + self.timer.interval() / 2000)     # until the next tick)
        else:
            self._stop()

    def _stop(self) -> None:
        self.player.stop()
        self.timer.stop()
        self.canvas.view.set_playhead(None)
        if self.video is not None:                  # back to the selection edge
            self.video.set_time(self._region[self._edge])
        self.play_act.setText("Play selection")
        self.play_act.setIcon(theme.glyph("play"))

    def save_picture(self) -> None:
        try:
            path = audio_io.capture_path(PICTURES, self.path.stem, ".png")
            with audio_io.removed_on_error(path):
                audio_io.save_image(self.canvas.picture(), path)
        except OSError as e:
            self.say(save_failed("the picture", e))
            return
        self.say(f"Saved {path.name}")

    def call_quality(self) -> None:
        """Open the codec comparison for the selection (not when it can't run: the page says why)."""
        self._show_compared()
        if not self.compare_btn.isEnabled():
            return
        from .callquality_window import open_from
        win = open_from(self)
        self.call_quality_windows.append(win)
        win.destroyed.connect(lambda _=None, w=win: self.call_quality_windows.remove(w)
                              if w in self.call_quality_windows else None)

    def closeEvent(self, event) -> None:
        self.analysis_worker.cancel()               # nothing more from a background analysis or recognition
        self.recognition.cancel()
        self._listen = None
        if self.video is not None:                  # first, so _stop doesn't ask it for one more frame
            self.video.close()                      # stops its decoder thread (joined)
        self._stop()
        for win in [*self.call_quality_windows, *self.doppler_card.windows]:     # what was opened from here
            win.close()
        super().closeEvent(event)
