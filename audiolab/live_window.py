"""The live window: microphone → scrolling spectrogram and spectrum, guided experiments and their tools."""

from __future__ import annotations

import math
import re
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf
from PySide6.QtCore import QProcess, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
                               QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox, QToolBar, QToolButton,
                               QVBoxLayout, QWidget)

from . import audio_io, clockcheck, display, spoof, theme
from .audio_io import ClipPlayer, Device, LiveInput, Marker, Recorder, TonePlayer
from .cpuload import CpuLoad
from .dsp import (ABSOLUTE, ANALYSES, BASELINE_S, CHANGES, DEFAULT_RANGES, FIT_RECENT_S, FOUND_DB,
                  MODE_KEYS, RETAIN_S, SCALES, TONES, UNUSUAL, SampleRing, SpectrogramAnalyzer, Tone, ToneAnalyzer,
                  ViewSettings, format_hz, format_span)
from . import colour_modes
from .experiments import EXPERIMENTS, Experiment
from .live_engine import LiveEngine
from .live_experiment import ExperimentRun, result_html
from .paths import PICTURES, RECORDINGS, SETTINGS_FILE, SPOOFS
from .plots import Band, Hover, SpectroView, describe_hover, level_unit
from .sounds_gui import LiveHearing
from .spectrogram import ColumnStore
from .spectrum_panel import LATEST, column_at
from .spectrum_panel import title as spectrum_title
from .inspector import PREVIOUS, Inspector, NavRow, field_row, info_tip, page_box, primary_button
from .widgets import (Card, Collapsible, LevelMeter, Readout, Segmented, ViewControls, divider, hbox,
                      install_keys_to_focus, muted_label)
from .zebra import PERIODS, Pattern, ScreenInfo, ZebraScreen, screen_label
from . import look_row
from . import settings_ux
from . import monitor_gui
from . import transmitter_gui
from . import roommap_window
from . import gainfinder_window
from . import chat_gui

GEOMETRY_EVERY_S = 0.1          # while a ruler is dragged, a new picture geometry at most this often
READOUT_EVERY_S = 0.025         # readout ticks (see _tick) at least this far apart: every frame at 30 fps, every
                                # 2nd at 60, 3rd at 120, 4th at 144, 5th at 180
BACKFILL_COLUMNS = 100          # history re-analysed per step after a settings change (1 s)
NORMAL_EVERY_S = 5.0            # Unusual fetches the Room monitor's normal level this often
MIC_STALL_S = 2.0               # an open mic that delivers nothing this long has stopped (unplugged)
MIC_STALLED = "The mic stopped sending sound. Plug it back in, then press Rescan on the Mic page."
TONES_MOVED_KEY = "colours/tones_range_moved"   # true once the Tones range migration (0…40 → 6…40) has run
SETTINGS_VERSION = 4           # 4 adds view/dc_block and view/look; 3's old Explore setup moves to the Friture look
TOOL_TITLES = {"tone": "Tone and sweep", "load": "Keep the CPU busy", "spoof": "Spoof generator",
               "zebra": "Stripes on a screen"}     # the tool pages, by the names Experiment.tools uses
PAGES = ("tools", "view", "mic", "chat", *TOOL_TITLES, "experiments", "learn")    # the inspector's pages

LEARN = """
<h3>What am I looking at?</h3>
<p><b>The picture</b> (spectrogram) is a history of sound: <i>now</i> is at the right edge, higher pitches sit
higher and brighter is louder. <b>The spectrum</b> beside it is how loud each pitch is right now.</p>
<h3>Shapes</h3>
<ul>
<li><b>Thin horizontal line:</b> a steady tone (whistle, beep, whine).</li>
<li><b>Ladder of evenly spaced lines:</b> a voice or instrument and its harmonics.</li>
<li><b>Thin vertical streak:</b> a click, clap or tap.</li>
<li><b>Fuzzy cloud:</b> noise: hiss, wind, fans or water.</li>
</ul>
<h3>Hertz and decibels</h3>
<p>Hertz (Hz) is vibrations per second: 440 Hz is the A orchestras tune to, and doubling it is an octave up.
People hear from about 20 Hz to 16,000–20,000 Hz, less with age. The highest pitch shown is half the sample
rate (Mic page).</p>
<p>+6 dB is twice the amplitude, +20 dB ten times. 0 dBFS is the loudest the mic can record, so everyday sounds
read negative.</p>
<h3>Detail</h3>
<p>Long slices of sound separate close pitches but smear quick events; short ones do the opposite.
<i>Standard</i> uses 85 ms everywhere, <i>Detail</i> runs from 300 ms at 50 Hz to 20 ms at 20,000 Hz, and
<i>Custom</i> uses one length you pick.</p>
<h3>Colourings</h3>
<p>The picture's title says what colour means. Each colouring keeps its range until you change it or tick
<b>Auto range</b>, which follows the loudest of the last 10 seconds.</p>
<ul>
<li><b>Absolute:</b> loudness, −140 to 0 dB. For everyday sounds and music.</li>
<li><b>Tones:</b> how far a pitch stands above its neighbours, +6 to +40 dB. For faint whines and screen
leaks.</li>
<li><b>Changes:</b> red louder, blue quieter than a baseline, −20 to +20 dB. Press <b>B</b> to freeze the last
5 seconds as the baseline; experiments set their own.</li>
<li><b>Unusual:</b> how far above what the room monitor has learnt is normal, 0 to +30 dB.</li>
</ul>
<h3>Experiments</h3>
<p><b>Start</b> switches to the experiment's view, records a baseline, then switches the source on and off in a
fixed rhythm. The result names the pitches that followed: within about 0.2 s points to electronics, a slow ramp
to fans or heat. The recording, picture and result go to the recordings folder.</p>
<h3>Sound names</h3>
<p><b>Name sounds</b> (N) names what the mic hears, every second; 50% or more is a confident call. It hears up to
8,000 Hz.</p>
<h3>Secret chat</h3>
<p>The <b>Chat</b> page sends short messages as sound between 18,000 and 20,000 Hz, which most adults can't hear.
Everyone in the room picks the same number of lanes and a lane of their own; every lane is decoded at once.
<b>Heard back</b> means this PC's own mic decoded your message: a handy range test.</p>
<h3>Keys and mouse</h3>
<ul>
<li><b>Space</b> pause, <b>R</b> record, <b>Ctrl+S</b> save the seconds on screen; in More: <b>M</b> marker,
<b>B</b> baseline, <b>N</b> name sounds, <b>Ctrl+O</b> open a recording, <b>P</b> save a picture, <b>F1</b>
this page.</li>
<li><b>+</b> / <b>−</b> or Ctrl+scroll: fewer or more seconds.</li>
<li><b>Tab</b> moves between controls, arrow keys switch pages and options, and <b>Space</b> or <b>Enter</b> presses
the button in focus.</li>
<li>In a recording's window: <b>Space</b> plays the selection, <b>P</b> saves a picture.</li>
<li>Drag the frequency ruler, the time ruler or the colour bar to stretch it; double-click to reset; click it
to open its settings.</li>
<li>Scroll on the graphs to zoom, drag the picture to move it, double-click to reset.</li>
<li>Drop an audio or video file on the window to open it.</li>
</ul>
"""


class Timeline:
    """Live analysis: raw sample history, the spectrogram analyser and its column store, the tone
    finder. Times are seconds since the mic opened; the store's column n is centred on n * hop.
    While paused, new columns wait in `pending` so the frozen picture keeps its history."""

    def __init__(self, fs: int, view: ViewSettings):
        self.fs = fs
        self.raw = SampleRing(int((RETAIN_S + 2) * fs))
        self.tones = ToneAnalyzer(fs)
        self.paused = False
        self.pending: list[tuple[int, np.ndarray]] = []
        self.pending_lost = False
        self.set_view(view)

    @property
    def now(self) -> float:
        """Time of the newest sample."""
        return self.raw.end / self.fs

    def set_view(self, view: ViewSettings) -> None:
        """Re-analyse with new settings: the newest moment at once, older history a chunk per frame
        (`backfill`). Raises ValueError if the band can't work."""
        probe = SpectrogramAnalyzer(self.fs, view, warm=True)
        prime = probe.next_n                    # columns of signal a warm analyser needs before its first column
        hop, lag_cols = probe.hop, -(-probe.lag // probe.hop)
        raw = self.raw
        start = raw.end - (prime + lag_cols) * hop
        if start >= raw.start:
            an = SpectrogramAnalyzer(self.fs, view, start=start, warm=True, track_spectrum=True)
        else:                                   # the mic opened moments ago: before it is silence
            start = raw.start
            an = SpectrogramAnalyzer(self.fs, view, start=start, track_spectrum=True)
        store = ColumnStore(an)
        self.fill_to = an.next_n                # columns before this still need analysing
        store.write(*an.process(raw.segment(start, raw.end)))
        self.view, self.analyzer, self.store = view, an, store
        self.prime, self.hop, self.lag = prime, hop, probe.lag
        self.pending.clear()
        self.pending_lost = False

    def feed(self, x: np.ndarray) -> None:
        self.raw.write(x)
        self.tones.process(x)
        n0, cols = self.analyzer.process(x)
        if not len(cols):
            return
        if not self.paused:
            self.store.write(n0, cols)
            return
        self.pending.append((n0, cols))
        excess = sum(len(c) for _, c in self.pending) - (self.store.cap - 8)
        while excess > 0:
            m, c = self.pending[0]
            cut = min(excess, len(c))
            self.pending[0] = (m + cut, c[cut:])
            if cut == len(c):
                self.pending.pop(0)
            excess -= cut
            self.pending_lost = True

    def resume(self) -> None:
        self.paused = False
        if self.pending_lost:                   # paused longer than the history: start a fresh store
            self.store = ColumnStore(self.analyzer)
            self.fill_to = self.pending[0][0] if self.pending else self.store.end
        for n0, cols in self.pending:
            self.store.write(n0, cols)
        self.pending.clear()
        self.pending_lost = False

    # ---- re-analysing history -------------------------------------------------------------------
    def _fill_min(self) -> int:
        start = self.raw.start
        first = 0 if start == 0 else -(-start // self.hop) + self.prime
        return max(first, self.store.end - self.store.cap + 3)

    @property
    def filling(self) -> bool:
        return self.fill_to > self._fill_min()

    @property
    def filled_from_s(self) -> float:
        """History before this time (column clock) is still being re-analysed."""
        return self.fill_to * self.hop / self.fs if self.filling else -math.inf

    def backfill(self) -> None:
        """Analyse the next chunk of older history, newest first."""
        lo = self._fill_min()
        if self.fill_to <= lo:
            return
        a, b = max(lo, self.fill_to - BACKFILL_COLUMNS), self.fill_to
        if a < self.prime and self.raw.start == 0:
            s, an = 0, SpectrogramAnalyzer(self.fs, self.view)
        else:
            s = (a - self.prime) * self.hop
            an = SpectrogramAnalyzer(self.fs, self.view, start=s, warm=True)
        n0, cols = an.process(self.raw.segment(s, min(self.raw.end, b * self.hop + self.lag + self.hop)))
        i, j = max(0, a - n0), max(0, min(len(cols), b - n0))
        if j > i:
            self.store.write(n0 + i, cols[i:j])
        self.fill_to = a

    def average(self, t0: float, t1: float) -> np.ndarray | None:
        """Mean spectrum of t0…t1 on the grid rows (dB per Hz), from the kept samples."""
        x = self.raw.segment(int(t0 * self.fs), int(t1 * self.fs))
        return SpectrogramAnalyzer(self.fs, self.view).average_rows(x) if len(x) else None

    def tone_power(self, t0: float, t1: float) -> np.ndarray | None:
        x = self.raw.segment(int(t0 * self.fs), int(t1 * self.fs))
        return self.tones.mean_power(x) if len(x) else None


class Snapshot:
    """What the spectrum panel and the readout show while paused."""

    def __init__(self, spectrum: np.ndarray | None, power: np.ndarray | None, strongest: Tone | None,
                 latest: np.ndarray | None = None):
        self.spectrum, self.power, self.strongest = spectrum, power, strongest
        self.latest = latest                    # the analysis column at the paused moment (the panel's default)


class ViewState(NamedTuple):
    """What the graph shows (view_state), an experiment's view (experiment_view) or a look's: apply_view."""
    view: ViewSettings          # as shown: the top cut to the mic's half sample rate
    mode: int                   # colouring (dsp.ABSOLUTE, …)
    span: float                 # seconds on screen
    top: float                  # the top asked for (uncut), kept as controls.top_wanted


def _save_spoof(shape: spoof.Shape, values: dict, level_db: float, suffix: str) -> tuple[Path, float]:
    """Make a spoof and save it in recordings/ as a `suffix` file (audio_io.SOUND_FORMATS): (path, seconds)."""
    x = spoof.generate(shape, values, level_db)
    path = audio_io.capture_path(RECORDINGS, f"Spoof {shape.title}", suffix)
    with audio_io.removed_on_error(path):
        audio_io.write_audio(path, x, spoof.RATE)
    return path, len(x) / spoof.RATE


def _stacked(label: str, widget: QWidget, beside: QWidget | None = None) -> QVBoxLayout:
    """A label over a full-width field (with `beside` to its right): for combos whose items (device or monitor
    names) need the width. The label names the field for screen readers (its buddy)."""
    lay = QVBoxLayout()
    lay.setSpacing(4)
    text = QLabel(label)
    text.setBuddy(widget)
    lay.addWidget(text)
    if beside is None:
        lay.addWidget(widget)
    else:
        row = hbox(widget, beside)
        row.setStretch(0, 1)
        lay.addLayout(row)
    return lay


def _fit(combo: QComboBox) -> QComboBox:
    """A combo box whose long items (device or monitor names) don't widen the inspector."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(12)
    return combo


_HTML_PARTS = re.compile(r"<[^>]*>|[^<]+")     # a chip's tags and the text between them


def _nbsp(part: re.Match) -> str:
    """A chip's text with non-breaking spaces (its tags as they are)."""
    s = part.group()
    return s if s.startswith("<") else s.replace(" ", "&nbsp;")


class LiveWindow(QMainWindow):
    def __init__(self, settings_path: Path | None = None):
        super().__init__()
        self.setWindowTitle("Audio Lab")
        self.resize(1440, 880)
        self.settings = QSettings(str(settings_path or SETTINGS_FILE), QSettings.Format.IniFormat)
        self.devices: list[Device] = []
        self.input: LiveInput | None = None
        self.input_error = ""
        self.timeline: Timeline | None = None
        self.paused_now = 0.0                   # column clock of the frozen picture's right edge
        self.snapshot: Snapshot | None = None
        self.recorder: Recorder | None = None
        self.rec_start = 0.0
        self.marks: list[Marker] = []           # times on the timeline clock (seconds since the mic opened)
        self.mark_count = 0
        self.load = CpuLoad()
        self.load_since: float | None = None
        self.tone = TonePlayer()
        self.clock_watch = clockcheck.ClockWatch()      # tone tool: the clock check, measured off the GUI thread
        self._clock_from: tuple | None = None           # (what is measured, first sample index to use)
        self.spoof_player = ClipPlayer()
        self.spoof_pool = ThreadPoolExecutor(max_workers=1)     # makes spoofs without stalling the picture
        self.spoof_job: tuple[Future, spoof.Shape, bool] | None = None   # being made: (job, shape, save?)
        self.spoof_playing: spoof.Shape | None = None
        self.spoof_seconds = 0.0
        self.learn_job: Future | None = None                     # learning a room for the spoofs
        self.applying_preset = False
        self.zebra: ZebraScreen | None = None
        self.zebra_pattern: Pattern | None = None
        self.experiment: Experiment = EXPERIMENTS[0]
        self.hold: np.ndarray | None = None     # peak hold of the absolute spectrum
        self.baseline_span: tuple[float, float] | None = None    # Changes: the frozen stretch (column clock)
        self.baseline_spectrum: np.ndarray | None = None
        self._auto_tick: float | None = None    # the last frame the auto range eased at
        self._normal_at = -math.inf             # when Unusual last fetched the normal level
        self._rolling_ref: tuple | None = None  # rolling Changes' grey spectrum line: (key, curve)
        self.run: ExperimentRun | None = None
        self.engine = LiveEngine()              # the analysis thread; the GUI only draws
        self._drawn: tuple | None = None        # (frame, settings) the spectrum panel last drew
        self._geometry_sent = 0.0
        self._readout_in = 0                    # frames until _tick's next readout tick (0: this one)
        self._overlays_shown = (False, False)   # markers, shaded spans: on the picture (else already cleared)
        self._hover: tuple[Hover | None] | None = None      # the pointer's newest reading, not yet in the label
        self.silent_since: float | None = None
        self._mic_stalled = False               # the open mic stopped delivering sound (MIC_STALL_S)
        self._monitor_paused_shown: bool | None = None      # what Unusual's "No normal yet" overlay was told
        self.recording_windows: list[QMainWindow] = []
        self.saved_path: Path | None = None
        self._status = ""
        self.hearing = LiveHearing(self._newest_audio, self)
        self._build_ui()
        self.engine.picture = self.view.picture
        self.engine.start()
        self.load_timer = QTimer(self)          # before _restore_settings: a saved Pulse period restarts it
        self.load_timer.timeout.connect(lambda: self._set_busy(not self.load.busy))
        self._restore_settings()
        self.timer = QTimer(self)
        settings_ux.apply_fps(self)                              # the redraw limit paces this timer
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self.setAcceptDrops(True)

    # ==== layout ==================================================================================
    def _build_ui(self) -> None:
        """The picture area (banners, picture with the readout over its corner, hover line) and the inspector:
        Tools, View, Mic and Chat, plus a page per tool, Guided experiments and Learn."""
        self._build_toolbar()
        root = QWidget()
        self.setCentralWidget(root)
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.center = QWidget()                 # the picture area: what Save picture saves
        row.addWidget(self.center, 1)
        self.inspector = Inspector()
        row.addWidget(self.inspector)

        lay = QVBoxLayout(self.center)
        lay.setContentsMargins(6, 8, 8, 4)
        lay.setSpacing(6)
        lay.addWidget(self._silence_banner())
        self.run_banner = self._run_banner()
        lay.addWidget(self.run_banner)
        self.view = SpectroView(live=True)
        self.view.home_span = lambda: look_row.home_span(self)
        self.view.hovered.connect(self._hovered)
        self.view.spanChanged.connect(self._span_changed)
        self.view.spanChanged.connect(lambda _: look_row.show(self))
        self.view.rangeEdited.connect(lambda lo, hi: self.controls.set_range(self.controls.color_mode, lo, hi))
        self.view.rangeReset.connect(lambda: self.controls.set_range(
            self.controls.color_mode, *DEFAULT_RANGES[self.controls.color_mode]))
        self.view.autoLevels.connect(lambda lo, hi: self.controls.show_auto_range(lo, hi))
        self.view.barClicked.connect(lambda: self.inspector.show_page("view", "colours"))
        self.view.freqRulerClicked.connect(lambda: self.inspector.show_page("view", "frequency"))
        self.view.timeRulerClicked.connect(lambda: self.inspector.show_page("view", "time"))
        lay.addWidget(self.view, 1)
        self.readout = Readout()
        self.view.pin_overlay(self.readout)
        for label in (self.readout.big, self.readout.line1, self.readout.line2):    # the picture stays pointable
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hover_label = muted_label(wrap=False)      # what the pointer is over, only while it is
        policy = self.hover_label.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        policy.setRetainSizeWhenHidden(True)            # the picture doesn't jump when it shows
        self.hover_label.setSizePolicy(policy)
        self.hover_label.hide()
        lay.addWidget(self.hover_label)

        ins = self.inspector
        ins.add_page("tools", "Tools", self._tools_page(), segment=True)
        ins.add_page("view", "View", self._view_page(), segment=True)
        ins.add_page("mic", "Mic", self._mic_page(), segment=True)
        chat_gui.install(self)                                   # the Chat segment: secret chat (chat_gui.py)
        builds = {"tone": self._tone_page, "load": self._load_page, "spoof": self._spoof_page,
                  "zebra": self._zebra_page}
        for key, title in TOOL_TITLES.items():
            ins.add_page(key, title, builds[key](), back="tools")
        ins.add_page("experiments", "Guided experiments", self._experiments_page(), back="tools")
        ins.add_page("learn", "Learn", self._learn_page(), back=PREVIOUS,     # F1: back to the page it opened over
                     scroll_focus=True)                 # its scroll area is a Tab stop: arrows and Page Down scroll
        for name, widget in self.controls.anchors.items():
            ins.add_anchor("view", name, widget)

        self.status_info = QLabel()
        self.status_link = QLabel()
        self.status_link.setTextFormat(Qt.TextFormat.RichText)
        self.status_link.linkActivated.connect(self._status_link)
        self.statusBar().addWidget(self.status_info, 1)
        self.statusBar().addPermanentWidget(self.status_link)
        monitor_gui.install(self)                                # the room monitor, its window, action and chip
        g = self.monitor_gui
        self.more_menu.addActions([self.mark_act, self.base_act, self.sounds_act, g.act, g.window_act])
        self.more_menu.addSeparator()
        self.more_menu.addActions([self.open_act, self.pic_act])
        self.more_menu.addSeparator()
        self.more_menu.addAction(self.help_act)
        install_keys_to_focus(self)             # Space, Enter and typed letters go to the control in focus
        self.view.setFocus()                    # opens with the keys on the picture, not a focus ring on More

    def _action(self, text: str, icon: str, shortcut: str, tip: str, slot, checkable: bool = False) -> QAction:
        """An action whose shortcut works anywhere in the window, also while it only sits in the More menu."""
        act = QAction(theme.glyph(icon), text, self)
        act.setShortcut(QKeySequence(shortcut))
        act.setToolTip(f"{tip}  ({shortcut})")
        act.setCheckable(checkable)
        act.triggered.connect(lambda _checked=False: slot())
        self.addAction(act)
        return act

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        self.pause_act = self._action("Pause", "pause", "Space",
                                      "Freeze the picture to look closely; the sound is still analysed.",
                                      self.toggle_pause, checkable=True)
        self.rec_act = self._action("Record", "record", "R",
                                    "Record the microphone to a WAV file in the recordings folder.",
                                    self.toggle_record, checkable=True)
        self.save_act = self._action("Save last 20 s", "save", "Ctrl+S",
                                     "Save the sound that's on screen as a WAV file you can open later.",
                                     self.save_history)
        self.mark_act = self._action("Marker", "marker", "M",
                                     "Drop a numbered marker at this moment, e.g. when you switch something on.",
                                     self.add_marker)
        self.base_act = self._action("Set baseline", "baseline", "B",
                                     f"Freeze the last {BASELINE_S:g} seconds as the Changes colouring's "
                                     "reference: afterwards red = louder, blue = quieter than it.",
                                     self.set_baseline)
        self.sounds_act = self._action("Name sounds", "sounds", "N",
                                       "Let a machine-learning model name what the mic hears, every second.",
                                       self._toggle_hearing, checkable=True)
        self.open_act = self._action("Open recording…", "open", "Ctrl+O",
                                     "Open a WAV, FLAC, MP3 or OGG file, or a video (MP4, MOV, MKV…), to look at "
                                     "it closely and play parts of it.",
                                     self.open_recording)
        self.pic_act = self._action("Save picture", "picture", "P",
                                    "Save a PNG of the graphs in the pictures folder.", self.save_picture)
        self.help_act = self._action("Learn", "help", "F1", "What am I looking at?",
                                     lambda: self.inspector.show_page("learn"))
        for act in (self.pause_act, self.rec_act, self.save_act):
            tb.addAction(act)
        # the toggles keep one width whatever they say, so the buttons after them don't jump
        for act, texts in ((self.pause_act, ("Pause", "Resume")), (self.rec_act, ("Record", "Stop recording"))):
            button = tb.widgetForAction(act)
            button.ensurePolished()
            shown = act.text()
            widths = []
            for text in texts:
                act.setText(text)
                widths.append(button.sizeHint().width())
            act.setText(shown)
            button.setMinimumWidth(max(widths))
        tb.addSeparator()
        self.more_menu = QMenu("More", self)            # filled at the end of _build_ui (the monitor's actions)
        more = QToolButton()
        more.setObjectName("more")
        more.setIcon(theme.glyph("more"))
        more.setToolTip("More: markers, baseline, sound names, room monitor, files and Learn")
        more.setAccessibleName("More")
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more.setMenu(self.more_menu)
        tb.addWidget(more)
        for keys, factor, tip in (((Qt.Key.Key_Plus, Qt.Key.Key_Equal), 1 / 1.25, "Show fewer seconds"),
                                  ((Qt.Key.Key_Minus, Qt.Key.Key_Underscore), 1.25, "Show more seconds")):
            act = QAction(tip, self)
            act.setShortcuts([QKeySequence(k) for k in keys])
            act.triggered.connect(lambda _=False, f=factor: self.view.zoom_span(f))
            self.addAction(act)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.mic_button = QToolButton()
        self.mic_button.setIcon(theme.glyph("mic"))
        self.mic_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.mic_button.setAutoRaise(True)
        self.mic_button.clicked.connect(lambda: self.inspector.show_page("mic"))
        tb.addWidget(self.mic_button)
        self.meter = LevelMeter()
        self.meter.setFixedWidth(150)
        tb.addWidget(self.meter)
        gainfinder_window.add_toolbar(self, tb)                  # the headroom readout after the meter

    def _show_mic(self, name: str) -> None:
        """The toolbar's mic button: the device name (shortened to fit), or 'No mic'."""
        text = self.mic_button.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 220) if name else "No mic"
        self.mic_button.setText(text)
        self.mic_button.setToolTip(f"{name}: microphone settings" if name else "Pick a microphone")
        self.mic_button.setAccessibleName(f"Microphone: {name}" if name else "Microphone: none")

    def _close_button(self, frame: QFrame) -> QToolButton:
        close = QToolButton()
        close.setIcon(theme.glyph("close"))
        close.setAutoRaise(True)
        close.setToolTip("Hide this line")
        close.setAccessibleName("Hide this line")
        close.clicked.connect(frame.hide)
        return close

    def _silence_banner(self) -> QFrame:
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        text = QLabel("The mic is sending pure silence: it may be muted, or Windows may be blocking it.")
        text.setWordWrap(True)
        text.setToolTip("Windows can block microphone access for desktop apps: see Microphone privacy.")
        privacy = QPushButton("Microphone privacy…")
        privacy.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("ms-settings:privacy-microphone")))
        other = QPushButton("Choose another mic")
        other.clicked.connect(lambda: self.inspector.show_page("mic"))
        lay = QHBoxLayout(self.banner)
        lay.setContentsMargins(12, 6, 8, 6)
        lay.addWidget(text, 1)
        lay.addWidget(privacy)
        lay.addWidget(other)
        lay.addWidget(self._close_button(self.banner))
        self.banner.hide()
        return self.banner

    def _run_banner(self) -> QFrame:
        """One line over the graph while an experiment changes the view: what changed, with Undo; after
        it ends: the previous view is back, with Keep this view."""
        banner = QFrame()
        banner.setObjectName("banner")
        self.run_banner_text = QLabel()
        self.run_banner_text.setWordWrap(True)
        self.run_banner_btn = QPushButton()
        self.run_banner_btn.clicked.connect(lambda: self.run_banner_action())
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(12, 4, 8, 4)
        lay.addWidget(self.run_banner_text, 1)
        lay.addWidget(self.run_banner_btn)
        lay.addWidget(self._close_button(banner))
        self.run_banner_action = lambda: None
        banner.hide()
        return banner

    def show_run_banner(self, text: str, button: str, action) -> None:
        self.run_banner_text.setText(text)
        self.run_banner_btn.setText(button)
        self.run_banner_action = action
        self.run_banner.show()

    # ---- Tools page and the tool pages -------------------------------------------------------------
    def _tools_page(self) -> QWidget:
        w, lay = page_box()
        self.tool_rows: dict[str, NavRow] = {}
        for key, title, tip, open_page, window in (
                ("tone", "Play a tone", "A steady test tone on the speakers.", lambda: self._open_tone(False), False),
                ("sweep", "Play a sweep", "A tone that climbs from low to high, then starts over.",
                 lambda: self._open_tone(True), False),
                ("load", TOOL_TITLES["load"], "Work every CPU core, to hear what the PC's load does to the sound.",
                 lambda: self.inspector.show_page("load"), False),
                ("spoof", TOOL_TITLES["spoof"], "Make sounds that copy real ones and play them on the speakers.",
                 lambda: self.inspector.show_page("spoof"), False),
                ("zebra", TOOL_TITLES["zebra"], "Black and white stripes that can make a monitor sing.",
                 lambda: self.inspector.show_page("zebra"), False),
                ("gain", "Gain finder…", "Opens a window: a guided run to find the best place for the mic's gain "
                 "knob.", lambda: gainfinder_window.open_for(self), True),
                ("roommap", "Room map…", "Opens a window: map the room's echoes with the speakers and the mic.",
                 lambda: roommap_window.show_for(self), True)):
            row = NavRow(title, opens_window=window)
            row.setToolTip(tip)
            row.clicked.connect(lambda _=False, f=open_page: f())
            lay.addWidget(row)
            self.tool_rows[key] = row
        lay.addStretch(1)
        lay.addWidget(divider())
        self.exp_row = NavRow("Guided experiments")
        self.exp_row.setToolTip("Step-by-step tests: switch a source on and off in a rhythm and see what follows it.")
        self.exp_row.clicked.connect(lambda: self.inspector.show_page("experiments"))
        lay.addWidget(self.exp_row)
        self._rows_shown: dict[str, tuple[bool, str]] = {}
        return w

    def _open_tone(self, sweep: bool) -> None:
        """Play a tone / Play a sweep: the tone page in that mode (left as it is while a tone plays)."""
        if not self.tone.playing:
            self.tone_mode.set_index(1 if sweep else 0)
            self._tone_params()
        self.inspector.show_page("tone")

    def _show_tool_rows(self) -> None:
        """Light the Tools rows of what runs, with a short value."""
        t = self.tone
        load = self.load_mode.index()
        gw = getattr(self, "gain_window", None)
        rmw = getattr(self, "roommap_window", None)
        states = {
            "tone": (t.playing and not t.sweep, format_hz(t.freq) if t.playing and not t.sweep else ""),
            "sweep": (t.playing and t.sweep, "On" if t.playing and t.sweep else ""),
            "load": (load != 0, ("", "Pulse", "Steady")[load]),
            "spoof": (self.spoof_playing is not None or self.spoof_job is not None,
                      "Playing" if self.spoof_playing is not None else "Making" if self.spoof_job is not None
                      else ""),
            "zebra": (self.zebra is not None, "On" if self.zebra is not None else ""),
            "gain": (gw is not None and gw.isVisible(), ""),
            "roommap": (rmw is not None and rmw.isVisible(), ""),
            "experiments": (self.run is not None, "Running" if self.run is not None else ""),
        }
        for key, state in states.items():
            if self._rows_shown.get(key) != state:
                self._rows_shown[key] = state
                row = self.exp_row if key == "experiments" else self.tool_rows[key]
                row.set_active(state[0])
                row.set_value(state[1])

    def _tone_page(self) -> QWidget:
        w, lay = page_box()
        self.tone_mode = Segmented(["Steady", "Sweep"], ["One pitch, on and on.",
                                                         "A pitch that rises from low to high, then starts over."])
        self.tone_mode.changed.connect(lambda _: self._tone_params())
        self.tone_freq = self._spin_hz(20, 23000, 1000)
        self.sweep_from = self._spin_hz(20, 23000, 40)
        self.sweep_to = self._spin_hz(20, 23000, 20000)
        self.sweep_s = QDoubleSpinBox()
        self.sweep_s.setRange(1, 60)
        self.sweep_s.setValue(10)
        self.sweep_s.setSuffix(" s")
        self.sweep_s.setDecimals(0)
        self.sweep_s.valueChanged.connect(lambda _: self._tone_params())
        self.tone_level = QSlider(Qt.Orientation.Horizontal)
        self.tone_level.setRange(-60, -6)
        self.tone_level.setValue(-30)
        self.tone_level.setToolTip("Loudness of the tone in dB below full scale. Start low.")
        self.tone_level.setAccessibleName("Tone level")
        self.tone_level_text = QLabel()
        self.tone_level.valueChanged.connect(lambda _: self._tone_params())
        self.tone_btn = primary_button("Play", "play")
        self.tone_btn.setToolTip("Start with a low speaker volume. Tones above about 15,000 Hz can bother pets even "
                                 "when you can't hear them.")
        self.tone_btn.clicked.connect(self.toggle_tone)
        self.steady_row = QWidget()
        self.steady_row.setLayout(field_row("Frequency", self.tone_freq))
        self.sweep_row = QWidget()
        sweep = QVBoxLayout(self.sweep_row)
        sweep.setContentsMargins(0, 0, 0, 0)
        sweep.setSpacing(theme.ROW_GAP)
        sweep.addLayout(field_row("From", self.sweep_from))
        sweep.addLayout(field_row("To", self.sweep_to))
        sweep.addLayout(field_row("Climb in", self.sweep_s, "Seconds for one climb from low to high."))
        self.tone_out = muted_label()
        self.tone_clock_out = muted_label()
        self.tone_clock_out.setToolTip(
            "While a steady tone plays: the pitch the mic hears over the last few seconds, and how far the speakers' "
            "and mic's sample clocks disagree in parts per million (+ = the speakers' clock runs fast, − slow; a few "
            "tens of ppm is normal). Dropouts are gaps where the speakers ran out of sound (0 is right).")
        self.tone_clock_out.hide()
        self.tone_bigbuf = QCheckBox("Larger tone buffer (0.2 s)")
        self.tone_bigbuf.setToolTip(
            "Fewer dropouts if the PC is busy; sound starts and stops 0.2 s later. Takes effect the next time the "
            "tone starts.")
        self.tone_bigbuf.toggled.connect(lambda on: setattr(self.tone, "large_buffer", on))
        lay.addWidget(self.tone_mode)
        lay.addWidget(self.steady_row)
        lay.addWidget(self.sweep_row)
        lay.addLayout(field_row("Level", self.tone_level_text, "Loudness of the tone in dB below full scale."))
        lay.addWidget(self.tone_level)
        lay.addWidget(self.tone_bigbuf)
        lay.addWidget(self.tone_btn)
        lay.addWidget(self.tone_out)
        lay.addWidget(self.tone_clock_out)
        lay.addStretch(1)
        self._tone_params()
        return w

    def _spin_hz(self, lo: int, hi: int, value: int) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(value)
        s.setSuffix(" Hz")
        s.setGroupSeparatorShown(True)
        s.setStepType(QSpinBox.StepType.AdaptiveDecimalStepType)
        s.setMinimumWidth(110)
        s.valueChanged.connect(lambda _: self._tone_params())
        return s

    def _load_page(self) -> QWidget:
        w, lay = page_box()
        self.load_mode = Segmented(["Off", "Pulse", "Steady"], [
            "No extra work.",
            "Busy, then idle, then busy… so you can see what changes in step.",
            "Busy until you switch it off."])
        self.load_mode.changed.connect(self._set_load_mode)
        self.load_period = QSpinBox()
        self.load_period.setRange(1, 30)
        self.load_period.setValue(3)
        self.load_period.setSuffix(" s")
        self.load_period.valueChanged.connect(lambda _: self._set_load_mode(self.load_mode.index()))
        self.load_state = QLabel()
        lay.addWidget(self.load_mode)
        lay.addLayout(field_row("Pulse length", self.load_period, "Pulse: busy this long, then idle as long."))
        lay.addLayout(field_row("Now", self.load_state,
                                "Runs maths on every CPU core. Busy moments are shaded on the graph; fans may speed "
                                "up."))
        self.priority_row = settings_ux.PriorityRow()            # below normal (default) | normal
        self.priority_row.changed.connect(self.load.set_priority)
        lay.addWidget(self.priority_row)
        lay.addStretch(1)
        self._show_load_state()
        return w

    def _spoof_page(self) -> QWidget:
        """Sound, the picked sound's preset and settings in one grid (one field column, fields as wide as it),
        then the level, Play and Save."""
        w, lay = page_box()
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(theme.ROW_GAP)
        grid.setHorizontalSpacing(8)
        grid.setColumnStretch(1, 1)                     # labels as wide as they need, fields fill the rest
        self.spoof_shape = _fit(QComboBox())
        for shape in spoof.SHAPES:
            self.spoof_shape.addItem(shape.title, shape.key)
        sound = QLabel("Sound")
        sound.setBuddy(self.spoof_shape)
        grid.addWidget(sound, 0, 0)
        grid.addWidget(self.spoof_shape, 0, 1)
        row = 1
        self.spoof_inputs: dict[str, dict[str, QWidget]] = {}
        self.spoof_presets: dict[str, QComboBox] = {}
        self.spoof_rows: dict[str, list[QWidget]] = {}   # each shape's labels and fields, shown while it's picked
        for shape in spoof.SHAPES:
            self.spoof_inputs[shape.key] = {}
            shown = self.spoof_rows[shape.key] = []
            if shape.presets:
                presets = _fit(QComboBox())
                presets.addItem("Custom")
                for preset in shape.presets:
                    presets.addItem(preset.name)
                presets.activated.connect(lambda i, s=shape: self._spoof_preset(s, i))
                label = QLabel("Preset")
                label.setBuddy(presets)
                grid.addWidget(label, row, 0)
                grid.addWidget(presets, row, 1)
                shown += [label, presets]
                self.spoof_presets[shape.key] = presets
                row += 1
            for p in shape.params:
                field = self._spoof_field(shape, p)
                label = QLabel(p.label)
                label.setBuddy(self.spoof_inputs[shape.key][p.key])     # names the box (a file's: its line)
                for widget in (label, field):
                    widget.setToolTip(p.tip)
                grid.addWidget(label, row, 0)
                grid.addWidget(field, row, 1)
                shown += [label, field]
                row += 1
            if shape.key == "learned":
                mic = QPushButton("Learn from the microphone")
                mic.setToolTip("Learns from the sound on screen. Play the sounds to copy first, with quiet in "
                               "between.")
                mic.clicked.connect(lambda: self._learn_room(None))
                rec = QPushButton("Learn from a recording…")
                rec.clicked.connect(lambda: self._learn_room(self._pick_recording()))
                self.learn_out = muted_label()          # shown only while it says something (_say_learn)
                for widget in (mic, rec, self.learn_out):
                    grid.addWidget(widget, row, 0, 1, 2)
                    row += 1
                shown += [mic, rec]
        lay.addLayout(grid)
        self.spoof_shape.currentIndexChanged.connect(lambda _: self._spoof_shape_changed())
        self.spoof_level = QSlider(Qt.Orientation.Horizontal)
        self.spoof_level.setRange(-60, -6)
        self.spoof_level.setToolTip("How loud its loudest moment is, on the same scale as the tone's level. "
                                    "Start low.")
        self.spoof_level_text = QLabel()
        self.spoof_level.valueChanged.connect(lambda v: self.spoof_level_text.setText(f"{v} dB"))
        self.spoof_level.setValue(-30)
        self.spoof_btn = primary_button("Play", "play")
        self.spoof_btn.setToolTip("Plays on the speakers, so the microphone hears it like the real thing. Start "
                                  "with a low speaker volume.")
        self.spoof_btn.clicked.connect(self.toggle_spoof)
        self.spoof_save_btn = QPushButton("Save to recordings")
        self.spoof_save_btn.setToolTip("Save the sound to the recordings folder, in the format picked beside it, "
                                       "instead of playing it. The status bar link opens it with its picture.")
        self.spoof_save_btn.clicked.connect(lambda: self._make_spoof(save=True))
        self.spoof_format = _fit(QComboBox())
        self.spoof_format.setAccessibleName("Format")
        for name, ext in audio_io.SOUND_FORMATS:
            self.spoof_format.addItem(name, ext)
        self.spoof_format.setToolTip("WAV keeps every detail (32-bit float, like recordings); FLAC and AIFF are "
                                     "lossless 24-bit; MP3, M4A (AAC), Ogg Vorbis and Opus are small files for "
                                     "phones and other apps.")
        self.spoof_level.setAccessibleName("Spoof level")
        self.spoof_out = muted_label()
        self.spoof_error = ""                           # why the last Play or Save failed (until the next one)
        lay.addLayout(field_row("Level", self.spoof_level_text, "How loud its loudest moment is."))
        lay.addWidget(self.spoof_level)
        lay.addWidget(self.spoof_btn)
        lay.addLayout(hbox(self.spoof_save_btn, self.spoof_format))
        lay.addWidget(self.spoof_out)
        lay.addStretch(1)
        self._spoof_shape_changed()
        return w

    def _zebra_page(self) -> QWidget:
        w, lay = page_box()
        self.screen_combo = _fit(QComboBox())
        self.screen_combo.currentIndexChanged.connect(self._zebra_predictions)
        self.zebra_hold = QSpinBox()
        self.zebra_hold.setRange(2, 30)
        self.zebra_hold.setValue(4)
        self.zebra_hold.setSuffix(" s")
        self.zebra_btn = primary_button("Show stripes", "play")
        self.zebra_btn.setToolTip("On the stripes: Esc closes, Space pauses, ← → switch patterns. With one monitor "
                                  "the stripes cover this window; press Esc to come back.")
        self.zebra_btn.clicked.connect(self.toggle_zebra)
        self.zebra_predict = muted_label()
        self.zebra_period = QComboBox()
        for p in PERIODS[1:]:
            self.zebra_period.addItem(f"{p} px", p)
        self.zebra_period.setCurrentIndex(1)
        lay.addLayout(_stacked("Monitor", self.screen_combo))
        lay.addLayout(field_row("Change every", self.zebra_hold, "How long each pattern stays on screen."))
        lay.addLayout(field_row("Experiment stripes", self.zebra_period,
                                "The stripes the Screen leak experiment switches on and off."))
        lay.addWidget(self.zebra_btn)
        lay.addWidget(self.zebra_predict)
        lay.addStretch(1)
        app = QGuiApplication.instance()
        app.screenAdded.connect(lambda _s: self._fill_screens())
        app.screenRemoved.connect(lambda _s: self._fill_screens())
        self._fill_screens()
        return w

    # ---- Guided experiments page -------------------------------------------------------------------
    def _experiments_page(self) -> QWidget:
        w, lay = page_box()
        self.exp_combo = _fit(QComboBox())
        self.exp_combo.setAccessibleName("Experiment")
        for e in EXPERIMENTS:
            self.exp_combo.addItem(e.title, e.key)
        self.exp_combo.currentIndexChanged.connect(self._experiment_chosen)
        lay.addWidget(self.exp_combo)
        self.apply_on_pick = settings_ux.apply_on_pick_box()     # off = picking shows only the card
        lay.addWidget(self.apply_on_pick)
        lay.addWidget(divider())

        self.exp_question = QLabel()                    # the picker already names it: the question heads the card
        self.exp_question.setObjectName("title")
        self.exp_question.setWordWrap(True)
        self.exp_steps = QGridLayout()
        self.exp_steps.setHorizontalSpacing(8)
        self.exp_steps.setVerticalSpacing(6)
        self.exp_steps.setColumnStretch(1, 1)
        self.exp_look = info_tip("")
        self.exp_read = info_tip("")
        self.exp_tools = QLabel()                       # links to the tools it uses
        self.exp_tools.setTextFormat(Qt.TextFormat.RichText)
        self.exp_tools.linkActivated.connect(self.inspector.show_page)
        self.exp_start = primary_button("Start", "play")
        self.exp_start.clicked.connect(self.toggle_run)
        self.exp_apply = QPushButton("Apply view")
        self.exp_apply.setToolTip("Switch the graph to this experiment's view without starting it (with Undo).")
        self.exp_apply.clicked.connect(lambda: settings_ux.apply_experiment_view(self))
        self.exp_free = muted_label("Free play: nothing to start.")
        self.exp_open = roommap_window.open_button(self)         # entries with `opens` open a window
        self.exp_progress = QProgressBar()
        self.exp_progress.setRange(0, 1000)
        self.exp_progress.setTextVisible(False)
        self.exp_progress.setFixedHeight(8)
        self.exp_phase = QLabel()
        self.exp_phase.setWordWrap(True)
        self.exp_task = QLabel()
        self.exp_task.setWordWrap(True)
        self.exp_task.setStyleSheet(f"font-size: 13pt; font-weight: 600; color: {theme.TEXT};")
        self.tx_row = transmitter_gui.MessageRow(self)          # Message box (message experiments only)
        lay.addWidget(self.exp_question)
        lay.addLayout(self.exp_steps)
        lay.addLayout(hbox(QLabel("What to look for"), self.exp_look, None))
        lay.addLayout(hbox(QLabel("Reading the colours"), self.exp_read, None))
        lay.addWidget(self.exp_tools)
        lay.addWidget(self.tx_row)
        lay.addWidget(self.exp_start)
        lay.addWidget(self.exp_open)                    # the card's primary first, then Apply view
        lay.addWidget(self.exp_apply)
        lay.addWidget(self.exp_free)
        lay.addWidget(self.exp_progress)
        lay.addWidget(self.exp_phase)
        lay.addWidget(self.exp_task)

        self.result_card = Card()
        self.result_title = QLabel()
        self.result_title.setWordWrap(True)
        self.result_title.setStyleSheet("font-weight: 600;")
        self.result_lines = QLabel()
        self.result_lines.setWordWrap(True)
        self.result_lines.setTextFormat(Qt.TextFormat.RichText)
        self.result_card.layout_.addWidget(self.result_title)
        self.result_card.layout_.addWidget(self.result_lines)
        self.result_card.hide()
        lay.addWidget(self.result_card)
        lay.addStretch(1)
        return w

    # ---- View, Mic and Learn pages -----------------------------------------------------------------
    def _view_page(self) -> QWidget:
        w, lay = page_box()
        self.controls = ViewControls(live=True)
        self.controls.analysisChanged.connect(self._analysis_changed)
        self.controls.displayChanged.connect(self._display_changed)
        self.controls.spanChanged.connect(lambda s: self.view.set_span(s))
        self.controls.hover_popup.toggled.connect(lambda on: self.view.popup.set_on(on))
        self.controls.holdReset.connect(self._reset_hold)
        self.controls.fitRequested.connect(self.fit_colours)
        self.controls.baselineRequested.connect(lambda: self.set_baseline())
        self.controls.autoTurnedOff.connect(self._auto_turned_off)
        self.look_row = look_row.LookRow()                               # [Friture look] [Lab look]
        self.look_row.chosen.connect(lambda key: look_row.apply(self, key))
        for signal in (self.controls.analysisChanged, self.controls.displayChanged, self.controls.spanChanged):
            signal.connect(lambda *_: look_row.show(self))
        lay.addWidget(self.look_row)
        lay.addWidget(self.controls)
        self.redraw_row = settings_ux.RedrawRow()                # 30 (default) | 60 | 120 | screen rate
        self.redraw_row.changed.connect(lambda _fps: settings_ux.apply_fps(self))
        lay.addWidget(Collapsible("Redraw limit", self.redraw_row))
        lay.addStretch(1)
        return w

    def _mic_page(self) -> QWidget:
        w, lay = page_box()
        self.device_combo = _fit(QComboBox())
        self.device_combo.setPlaceholderText("No microphone found")
        self.device_combo.currentIndexChanged.connect(self._device_chosen)
        self.rescan_btn = QPushButton("Rescan")
        self.rescan_btn.setToolTip("Look for microphones again, e.g. after plugging one in. Sound that is playing "
                                   "stops, and the mic reopens.")
        self.rescan_btn.clicked.connect(self.rescan_devices)
        self.every_driver = QCheckBox("Show every driver (advanced)")
        self.every_driver.setToolTip("Also list the MME, DirectSound and WDM-KS routes to each device.\n"
                                     "WDM-KS skips Windows' sound processing, which can help with faint tones.")
        self.every_driver.toggled.connect(lambda _: self._fill_devices(
            self._current_device(), channel=self.channel_combo.currentData() or 0,
            rate=self.rate_combo.currentData() or 0))
        self.channel_combo = _fit(QComboBox())
        self.channel_combo.currentIndexChanged.connect(lambda _: self._open_input())
        self.rate_combo = QComboBox()
        self.rate_combo.currentIndexChanged.connect(lambda _: self._open_input())
        self.rate_hint = muted_label()
        sound = QPushButton("Windows recording settings…")
        sound.setToolTip("Mic level, 'enhancements' and the sample rate (Properties → Advanced). If faint steady "
                         "tones keep vanishing, turn off noise suppression and other enhancements there.")
        sound.clicked.connect(lambda: QProcess.startDetached("control.exe", ["mmsys.cpl,,1"]))
        privacy = QPushButton("Microphone privacy…")
        privacy.setToolTip("Windows' switch for which apps may use the microphone.")
        privacy.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("ms-settings:privacy-microphone")))
        self.speakers = muted_label()
        self._show_speakers()
        lay.addLayout(_stacked("Device", self.device_combo, self.rescan_btn))
        lay.addWidget(self.every_driver)
        lay.addLayout(field_row("Channel", self.channel_combo, "Which input of the device to analyse. On many USB "
                                "mics channel 1 is the microphone and channel 2 an instrument input."))
        lay.addLayout(field_row("Sample rate", self.rate_combo, "Samples per second. The highest pitch you can see "
                                "is half of this."))
        lay.addWidget(self.rate_hint)
        lay.addWidget(sound)
        lay.addWidget(privacy)
        lay.addWidget(divider())
        lay.addLayout(field_row("Speakers", self.speakers, "Tones and recordings play on the Windows default output."))
        lay.addWidget(divider())
        gainfinder_window.input_section(self, lay)               # Gain finder…, last result, headroom
        lay.addStretch(1)
        return w

    def _learn_page(self) -> QWidget:
        w, lay = page_box()
        text = QLabel(LEARN)
        text.setWordWrap(True)
        text.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(text)
        lay.addStretch(1)
        return w

    # ==== input ===================================================================================
    def _current_device(self) -> Device | None:
        i = self.device_combo.currentIndex()
        return self.devices[i] if 0 <= i < len(self.devices) else None

    def _show_speakers(self) -> None:
        out = audio_io.output_device()
        self.speakers.setText(out[1] if out else "No speakers found")

    def _fill_devices(self, keep: Device | None = None, keep_name: str = "", keep_api: str = "",
                      channel: int = 0, rate: int = 0) -> None:
        """List the mics and open one: the kept one (by name, preferring the same driver) on `channel` at `rate`
        when it is still there, else the default mic on its first channel at its highest rate."""
        self.input_error = ""
        try:
            self.devices = audio_io.input_devices(self.every_driver.isChecked())
        except Exception as e:
            self.devices = []
            self.input_error = f"Couldn't list sound devices: {e}"
        if keep is not None:
            keep_name, keep_api = keep.name, keep.api
        match = next((d for d in self.devices if d.name == keep_name and d.api == keep_api), None)
        match = match or next((d for d in self.devices if d.name == keep_name), None)
        match = match or audio_io.default_input(self.devices)
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        for d in self.devices:
            self.device_combo.addItem(d.label)
        if match is not None:
            self.device_combo.setCurrentIndex(self.devices.index(match))
        self.device_combo.blockSignals(False)
        same = match is not None and match.name == keep_name
        self._device_chosen(channel=channel if same else 0, rate=rate if same else 0)

    def _device_chosen(self, _index: int = -1, channel: int = 0, rate: int = 0) -> None:
        dev = self._current_device()
        for combo in (self.channel_combo, self.rate_combo):
            combo.blockSignals(True)
            combo.clear()
        if dev is not None:
            for ch in range(dev.channels):
                side = {0: " (left)", 1: " (right)"}.get(ch, "") if dev.channels == 2 else ""
                self.channel_combo.addItem(f"{ch + 1}{side}", ch)
            self.channel_combo.setCurrentIndex(min(channel, dev.channels - 1))
            rates = audio_io.supported_rates(dev)
            for r in rates:
                self.rate_combo.addItem(f"{r:,} Hz", r)
            self.rate_combo.setCurrentIndex(rates.index(rate) if rate in rates else len(rates) - 1)
            self.rate_combo.setEnabled(len(rates) > 1)
        for combo in (self.channel_combo, self.rate_combo):
            combo.blockSignals(False)
        self._open_input()

    def _set_timeline(self, tl: Timeline | None) -> None:
        """The GUI and the analysis thread share one timeline; swap it under the engine's lock."""
        with self.engine.lock:
            self.timeline = tl
            self.engine.timeline = tl
            self.engine.request = None
        self.engine.forget()
        self._drawn = None

    def _open_input(self) -> None:
        if self.run is not None:
            self.run.stop()
        if self.recorder is not None:
            self.toggle_record()
        with self.engine.lock:
            self.engine.input = None
            if self.input is not None:
                self.input.close()
                self.input = None
        dev = self._current_device()
        rate = self.rate_combo.currentData()
        channel = self.channel_combo.currentData() or 0
        if dev is None or rate is None:
            self.input_error = self.input_error or "No microphone found. Plug one in, then press Rescan on the Mic page."
            self._input_failed()
            return
        try:
            self.input = LiveInput(dev, int(rate), int(channel))
        except Exception as e:
            self.input_error = f"Couldn't open {dev.name}: {e}"
            self._input_failed()
            return
        self.input_error = ""
        self.engine.last_audio = time.monotonic()               # the new mic has 2 s to start sending sound
        self._mic_stalled = False
        self.view.ring.show()
        if self.timeline is not None and self.timeline.paused:
            self.toggle_pause()
        self.marks.clear()
        self.load_since = 0.0 if self.load.busy else None      # the new timeline's clock starts at 0
        look = look_row.current(self)                                    # a look reaching the top…
        self.controls.set_nyquist(rate / 2)
        look_row.follow_top(self, look)                                  # …follows the new rate's top
        self._set_timeline(None)
        self._clear_baseline()
        with self.engine.lock:
            self.engine.input = self.input
        monitor_gui.attach(self)                                 # the room monitor listens to this input
        chat_gui.attach(self)                                    # so does the chat receiver
        gainfinder_window.attach(self)                           # the headroom readout listens to this input
        self.silent_since = None
        self.banner.hide()
        self._show_mic(dev.name)
        self.rate_hint.setText(f"Pitches up to {format_hz(rate / 2)}")
        self.rate_hint.setToolTip("Half the sample rate." + ("" if self.rate_combo.isEnabled() else
                                  " Windows sets this rate for the mic: Windows recording settings → "
                                  "Properties → Advanced."))
        self._zebra_predictions()
        self._analysis_changed()
        if self.timeline is None:               # the view's band is above this rate's top (Hand sonar on a 16 kHz
            for exp in (self.experiment, EXPERIMENTS[0]):       # headset): the experiment's view, or Explore's
                self.controls.set_view(replace(exp.view, smooth_s=self.controls.view_settings().smooth_s))
                self._analysis_changed()
                if self.timeline is not None:
                    look_row.show(self)
                    self.statusBar().showMessage(f"That view doesn't fit this mic (it records up to "
                                                 f"{format_hz(rate / 2)}), so it shows the {exp.short} view.", 15000)
                    break

    def _input_failed(self) -> None:
        """No mic: nothing from the last one stays on screen (picture, spectrum, peak, marks, meter), and the
        reason shows in the readout and the status bar."""
        self._set_timeline(None)
        self._mic_stalled = False
        self.banner.hide()
        monitor_gui.detach(self)
        chat_gui.detach(self)
        self._show_mic("")
        self.view.ring.hide()
        self.view.set_spectrum(None)
        self.view.set_peak(None)
        self.view.set_bands([])
        self.view.set_marks([])
        self.view.set_spans([])
        self._overlays_shown = (False, False)
        self.hover_label.hide()
        self.meter.reset()
        self.readout.set_line2("")
        self.readout.show_message(self.input_error)             # amber (WARN): red is for recording and clipping
        self.status_info.setText(self.input_error)

    def rescan_devices(self) -> None:
        """Rescan (Mic page): ask the drivers for their devices again, so a mic plugged in since shows up.
        PortAudio re-lists devices only when it restarts, and a restart ends every stream, so everything that plays
        or records stops first (the experiment, the recording, the tone, the spoof, a chat message, every recording
        window's playback), then the mic reopens on the same channel and rate. Refused while the Gain finder is
        measuring or a Room map session has its speakers and mic open."""
        gw = getattr(self, "gain_window", None)
        rmw = getattr(self, "roommap_window", None)
        if gw is not None and (gw.step in gainfinder_window.RUN_STEPS or gw.busy):
            self.statusBar().showMessage("Finish or cancel the Gain finder first, then Rescan.", 8000)
            return
        if rmw is not None and (rmw.busy or rmw.audio is not None):
            self.statusBar().showMessage("Finish the Room map session first (Finish on its Measure page), then "
                                         "Rescan.", 8000)
            return
        keep, channel, rate = self._current_device(), self.channel_combo.currentData(), self.rate_combo.currentData()
        if self.run is not None:
            self.run.stop()                     # its tone, spoof and stripes go off; the result is still worked out
        if self.recorder is not None:
            self.toggle_record()
        if self.tone.playing:
            self.toggle_tone()
        self.tone.close()
        self._stop_spoof()
        self.spoof_player.stop()
        chat_gui.stop_send(self)
        self.chat_gui.player.stop()             # also a stream left open after a message ended
        if gw is not None:
            gw.tone.close()
        from .recording_window import RecordingWindow
        for win in QApplication.topLevelWidgets():      # also the Doppler page's steadied sounds
            if isinstance(win, RecordingWindow):
                if win.player.playing:
                    win.toggle_play()
                win.player.stop()
        with self.engine.lock:
            self.engine.input = None
            if self.input is not None:
                self.input.close()
                self.input = None
        failed = ""
        try:
            audio_io.rescan_devices()
        except Exception as e:
            failed = f"Couldn't rescan the sound devices: {e}"
        self._show_speakers()
        self._fill_devices(keep, channel=channel or 0, rate=rate or 0)
        if rmw is not None:
            rmw.rescanned()                     # device numbers may have changed under its speaker list
        if failed:
            self.statusBar().showMessage(failed, 10000)
        elif self.devices:
            n = len(self.devices)
            self.statusBar().showMessage(f"Rescanned: {n} microphone{'s' if n != 1 else ''} found.", 6000)

    # ==== analysis and drawing ====================================================================
    def _analysis_changed(self) -> None:
        view = self.controls.view_settings()
        if view.fmin >= view.fmax:
            self.statusBar().showMessage("The lowest frequency has to be below the highest one.", 8000)
            return
        rate = self.rate_combo.currentData()
        if self.input is None or rate is None:
            return
        try:
            with self.engine.lock:
                tl = self.timeline
                if tl is None or tl.fs != rate:
                    tl = Timeline(int(rate), view)
                else:
                    tl.set_view(view)
                self.engine.request = None      # the old geometry doesn't fit the new store (_tick sends a new one)
        except ValueError as e:
            self.statusBar().showMessage(str(e), 10000)
            return
        self._set_timeline(tl)
        an = tl.analyzer
        self.hold = None
        self.view.set_grid(an.grid, tl.store)
        self.view.set_span(self.view.span, emit=False)
        with self.engine.lock:
            if tl.paused:
                self.snapshot = self._snapshot_at(self.paused_now)
            if self.baseline_span is not None:
                self.baseline_spectrum = tl.average(*self.baseline_span)
        self._status = f"{self.input.rate:,} Hz  ·  {an.describe()}  ·  picture trails the sound by {an.lag_s:.2f} s"
        self._sync_colors()

    def _sync_colors(self) -> None:
        c = self.controls
        self.view.set_colors(c.color_mode, c.levels, c.abs_levels, has_baseline=self.baseline_span is not None,
                             display=c.display_options())
        self.view.set_auto(c.auto_on)           # this mode's Auto range
        if c.color_mode == UNUSUAL:
            self._feed_normal(force=True)

    # ---- Auto range, Unusual's normal, rolling Changes' spectrum line ------------------------------
    def _auto_turned_off(self, mode: int) -> None:
        self.statusBar().showMessage(f"Auto range is off for {MODE_KEYS[mode].capitalize()}: the range you set by "
                                     "hand now holds. Tick “Auto range” to let it follow again.", 8000)

    def _ease_auto(self) -> None:
        """On _tick's readout ticks: the auto range eases (plots.SpectroView.ease_auto); the time between
        calls is its clock."""
        now = time.monotonic()
        dt = None if self._auto_tick is None else min(0.5, now - self._auto_tick)
        self._auto_tick = now
        self.view.ease_auto(dt)

    def _feed_normal(self, force: bool = False) -> None:
        """Unusual: give the store the normal level, every NORMAL_EVERY_S at most: the Room monitor's normal
        for this hour (a running monitor's `normal_for`/`background`, else the saved hourly normals)."""
        tl = self.timeline
        now = time.monotonic()
        if tl is None or (not force and now - self._normal_at < NORMAL_EVERY_S):
            return
        self._normal_at = now
        mon = getattr(self, "monitor", None)    # a running Room monitor (monitor.Monitor), when the window has one
        if mon is not None:
            normal = mon.normal_for(datetime.now()) or mon.background()
        else:
            normal = colour_modes.monitor_normal(datetime.now())
        if normal is not None:
            try:
                tl.store.set_normal(*normal)
            except ValueError:                  # nothing learnt at any of this view's pitches yet
                pass
        self.view.refresh_missing()

    def _reference_curve(self, tl) -> np.ndarray | None:
        """The spectrum panel's faint grey line: the frozen baseline, or in rolling Changes the average
        (each row's median) of the last N s, which is what the picture compares with."""
        d = self.view.display
        if self.controls.color_mode != CHANGES or not d.changes_rolling:
            return self.baseline_spectrum
        t1 = self.view.displayed_now
        key = (id(tl.store), int(colour_modes.rolling_step(t1)), d.rolling_s, tl.store.version)
        if self._rolling_ref is None or self._rolling_ref[0] != key:
            self._rolling_ref = (key, colour_modes.rolling_average(tl.store, t1, d.rolling_s))
        return self._rolling_ref[1]

    def _display_changed(self) -> None:
        self._sync_colors()
        self._drawn = None
        self._update_chips()

    def _reset_hold(self) -> None:
        self.hold = None
        self._drawn = None

    def _span_changed(self, seconds: float) -> None:
        self.controls.set_span(seconds)
        self.save_act.setText(f"Save last {format_span(seconds)}")
        self.engine.span = seconds

    def fit_colours(self) -> None:
        """Set the colour range once from the newest seconds; it then holds."""
        mode = self.controls.color_mode
        if mode == CHANGES and self.baseline_span is None and not self.view.display.changes_rolling:
            self.statusBar().showMessage("Set a baseline first: Changes has nothing to compare with yet.", 6000)
            return
        found = self.view.fit_levels(FIT_RECENT_S)
        if found is None:
            tl = self.timeline
            no_normal = mode == UNUSUAL and (tl is None or tl.store.normal_rows() is None)
            self.statusBar().showMessage("Unusual has no normal to compare with yet." if no_normal else
                                         "Nothing to fit the colours to yet.", 5000)
            return
        self.controls.set_range(mode, *found)
        unit = level_unit(self.view.display) if mode == ABSOLUTE else self.controls.UNITS[mode]
        self.statusBar().showMessage(f"Colours fitted to the last {FIT_RECENT_S:g} s: {found[0]:g} to {found[1]:g} "
                                     f"{unit}. They hold until you change them.", 8000)

    def set_baseline(self, span: tuple[float, float] | None = None) -> bool:
        """Freeze the Changes baseline: `span` (column clock; an experiment's baseline phase, set quietly), or the
        newest BASELINE_S seconds."""
        by_hand = span is None
        tl = self.timeline
        ok = False
        if tl is not None:
            with self.engine.lock:
                if span is None:
                    t1 = self.paused_now if tl.paused else tl.store.newest_s
                    span = (t1 - BASELINE_S, t1)
                ok = tl.store.set_baseline(span)
                if ok:
                    self.baseline_span = span
                    self.baseline_spectrum = tl.average(*span)
        if not ok:
            self.statusBar().showMessage("Not enough sound yet to set a baseline. Try again in a moment.", 6000)
            return False
        self.controls.set_baseline_text(f"Baseline: {format_span(span[1] - span[0])} recorded at "
                                        f"{time.strftime('%H:%M:%S')}. Red = louder, blue = quieter than it.")
        if by_hand:
            self.statusBar().showMessage(f"Baseline set from the last {format_span(span[1] - span[0])}. Changes "
                                         "colours everything louder (red) or quieter (blue) than it.", 6000)
        self._sync_colors()
        self._drawn = None
        return True

    def _clear_baseline(self) -> None:
        self.baseline_span = self.baseline_spectrum = None
        self.controls.set_baseline_text("No baseline yet.")
        self._sync_colors()
        self._drawn = None

    def _keep_baseline(self, tl: Timeline) -> None:
        """After a re-analysis, freeze the Changes baseline again once its stretch is re-analysed."""
        if self.baseline_span is None or tl.store.frozen is not None or tl.filled_from_s > self.baseline_span[0]:
            return
        with self.engine.lock:
            ok = tl.store.set_baseline(self.baseline_span)
        if not ok:
            self._clear_baseline()
            self.statusBar().showMessage("The baseline has scrolled out of the kept history. Set a new one.", 8000)

    def _tick(self) -> None:
        """Every frame (the redraw limit): the analysis thread's newest picture (nothing queues up), the
        spectrum panel and tone readout when there is a new spectrum, and the markers and busy spans. Every
        readout tick (at least READOUT_EVERY_S apart): meter, the readout's second line and bands, hover line,
        chips, tool polls, baseline keeping, picture requests (at once when none is pending), Auto range
        easing, Unusual's normal level and mark pruning."""
        slow = self._readout_in <= 0
        if slow:
            self._readout_in = max(1, math.ceil(READOUT_EVERY_S * self.redraw_row.fps() - 1e-9)) - 1
        else:
            self._readout_in -= 1
        if self.input is not None and self.timeline is not None:
            self.view.sync_live()               # first: the picture's frame clock (settings_ux paces the timer)
        if slow:
            self.tone.poll()
            self._tone_clock_tick()
            self._poll_spoof()
        eng = self.engine
        if eng.error:
            print(eng.error, file=sys.stderr)
            self.statusBar().showMessage("Analysis problem: " + eng.error.strip().splitlines()[-1], 15000)
            eng.error = ""
        if eng.failed_sinks:
            with eng.lock:
                failed, eng.failed_sinks = eng.failed_sinks, []
            for sink, reason in failed:
                self._sink_failed(sink, reason)
        if slow:
            self._watch_stall()
        tl = self.timeline
        if self.input is not None and tl is not None:
            peak = eng.take_peak()
            if peak is not None:                # the meter's level falls per reading: read it every tick
                self.meter.set_peak(20 * math.log10(peak) if peak > 0 else -120.0)
                self._watch_silence(peak)
            if slow or eng.request is None:
                if slow:
                    self._keep_baseline(tl)
                now = time.monotonic()
                req = self.view.live_request()
                if req is not None and (eng.request is None or eng.request[2] != req[2] or (
                        eng.request[0] != req[0] and now - self._geometry_sent >= GEOMETRY_EVERY_S)):
                    # while a ruler is dragged the picture follows at GEOMETRY_EVERY_S; in between it is
                    # stretched into place, so the analysis thread keeps up with the sound
                    if eng.request is None or eng.request[0] != req[0]:
                        self._geometry_sent = now
                    eng.request = req
            if slow:
                self._ease_auto()
                if self.controls.color_mode == UNUSUAL:
                    self._feed_normal()
            self._draw(eng.frame, slow)
            if slow:
                self._prune_marks()
        if self.run is not None:
            self.run.tick()                     # an experiment's phases: switched on time, every tick
        if slow:
            self.meter.refresh()
            self._show_hover()
            self._update_chips()
            gainfinder_window.tick(self)                         # headroom readout (at most 4x/s)

    def _watch_stall(self) -> None:
        """An open mic that has sent nothing for MIC_STALL_S (unplugged, or its driver stopped calling back): say
        so in the readout and the status bar, and drop what it no longer feeds (the meter, the monitor's chip). It
        clears itself when sound arrives again. (A silent mic still sends samples: that is the silence banner.)"""
        stalled = self.input is not None and time.monotonic() - self.engine.last_audio > MIC_STALL_S
        if stalled == self._mic_stalled:
            return
        self._mic_stalled = stalled
        if stalled:
            self.meter.reset()
            self.banner.hide()
            self.silent_since = None
            self.readout.show_message(MIC_STALLED)
        else:
            self._drawn = None                  # the tone readout comes back with the next frame

    def _sink_failed(self, sink, reason: str) -> None:
        """The analysis thread took out a sink whose write failed (a full disk): stop what it fed and say so."""
        if sink is self.recorder:
            self.toggle_record()                # as Stop: close the file and write its markers
            self.statusBar().showMessage(f"Recording stopped: {reason}", 15000)
            QMessageBox.warning(self, "Audio Lab", f"Recording stopped: {reason}")
            return
        gw = getattr(self, "gain_window", None)
        if self.run is not None and sink is self.run.sink:
            what = "The experiment"
            self.run.note = " ".join(p for p in (self.run.note, f"It stopped early: {reason}.") if p)
            self.run.stop()                     # as Stop: the rounds that completed are analysed, the view comes back
        elif sink in self.monitor_gui.sinks:
            what = "The room monitor"
            self.monitor_gui.set_paused(True)   # its chip says 'Monitoring paused'; clicking it tries again
        elif sink is self.headroom_readout.meter:
            what = "The headroom readout"
            self.headroom_readout.meter.reset(int(self.input.rate) if self.input is not None else 48000)
            self.headroom_readout.refresh()     # 'Headroom —' (attach() puts it back when a mic opens)
        elif gw is not None and isinstance(sink, gainfinder_window.Take):
            what = "The gain finder"
            gw.cancel(f"Stopped: {reason}.")
        else:
            what = "Part of the analysis"
        self.statusBar().showMessage(f"{what} stopped: {reason}", 15000)

    def _watch_silence(self, peak: float) -> None:
        now = time.monotonic()
        if peak > 0:
            self.silent_since = None
        elif self.silent_since is None:
            self.silent_since = now
        show = self.silent_since is not None and now - self.silent_since > 2.0
        if show == self.banner.isHidden():
            self.banner.setVisible(show)

    def _snapshot_at(self, t: float) -> Snapshot:
        """The paused spectrum and tones, re-analysed from the kept samples (after a settings change)."""
        tl = self.timeline
        power = tl.tone_power(t - 0.5, t)
        return Snapshot(tl.average(t - tl.view.smooth_s, t), power,
                        tl.tones.strongest(power, tl.view.fmin, tl.view.fmax), column_at(tl, t))

    def _draw(self, frame, readouts: bool = True) -> None:
        """The spectrum panel and readout from the newest frame (redrawn only when something changed),
        then the overlays. Without `readouts` (the ticks between _tick's readout updates) only a new frame
        is drawn and the markers follow the picture."""
        tl = self.timeline
        if tl is None:
            return
        if tl.paused and self.snapshot is not None:
            key = ("paused", id(self.snapshot))
            spectrum, power, tone = self.snapshot.spectrum, self.snapshot.power, self.snapshot.strongest
        elif frame is not None:
            key = ("live", frame.seq)
            spectrum, power, tone = frame.spectrum, frame.power, frame.strongest
        else:
            key, spectrum, power, tone = None, None, None, None
        if readouts or self._drawn is None or self._drawn[0] != key:
            shows = self.controls.spectrum_shows
            if shows == LATEST and key is not None:     # the newest slice (default); "Average": the running average
                spectrum = (self.snapshot if key[0] == "paused" else frame).latest
            ref = self._reference_curve(tl)         # frozen baseline, or rolling Changes' last N s
            state = (key, self.controls.hold_on, id(ref), self.view.y_view(),
                     self.controls.abs_levels, shows, self.controls.auto_scale_on)
            if state != self._drawn:
                if spectrum is not None and key[0] == "live" and (self._drawn is None or self._drawn[0] != key):
                    same = self.hold is not None and len(self.hold) == len(spectrum)
                    self.hold = np.maximum(self.hold, spectrum) if same else spectrum.copy()
                self.view.set_spectrum_options(spectrum_title(shows, tl.view.smooth_s, self.controls.hold_on),
                                               self.controls.auto_scale_on)
                self.view.set_spectrum(spectrum, self.hold if self.controls.hold_on else None, ref,
                                       frozen=tl.paused)
                if not self._mic_stalled:           # its message stays until sound arrives again
                    self.readout.show_tone(tone, waiting=power is None)
                self.view.set_peak(tone.freq if tone is not None else None,
                                   format_hz(tone.freq) if tone is not None else "")
                self._drawn = state
        if readouts:
            self._draw_context(tl, power)
        self._draw_marks(tl, self.view.displayed_now)

    def _draw_context(self, tl: Timeline, power: np.ndarray | None) -> None:
        """Expected-tone bands and the readout's second line."""
        grid = tl.analyzer.grid
        bands: list[Band] = []
        line2 = ""
        pattern = self.zebra_pattern
        if pattern is not None and pattern.expected is not None:
            lo, hi = pattern.expected
            if lo >= grid.hi or hi <= grid.lo:
                side = "above" if lo >= grid.hi else "below"
                line2 = (f"Stripes {pattern.period} px: expected near {format_hz(lo)}, {side} the range shown "
                         f"({settings_ux.range_hz(grid.lo, grid.hi)}).")
            else:
                bands.append(Band(float(grid.to_y(max(lo, grid.lo))), float(grid.to_y(min(hi, grid.hi))),
                                  theme.ZEBRA_BAND, f"stripes {pattern.period} px: expected here"))
                found = tl.tones.best_in(power, lo * 0.995, hi * 1.005)
                if found is not None and found.prominence_db >= FOUND_DB:
                    line2 = (f"<span style='color: {theme.GOOD}'>Found {format_hz(found.freq)} in the green band, "
                             f"{found.prominence_db:.0f} dB above its surroundings.</span>")
                else:
                    line2 = (f"Stripes every {pattern.period} px: looking for a tone between {format_hz(lo)} and "
                             f"{format_hz(hi)}… nothing clear yet.")
        elif pattern is not None:
            line2 = "Plain white screen: any stripe tone should be gone now."
        if self.tone.playing and not self.tone.sweep and grid.lo <= self.tone.freq <= grid.hi:
            f = self.tone.freq
            w = 2 * tl.fs / tl.tones.n                  # ±2 bins of the tone finder
            bands.append(Band(float(grid.to_y(max(grid.lo, f - w))), float(grid.to_y(min(grid.hi, f + w))),
                              theme.TONE_BAND, f"tone playing: {format_hz(f)}"))
            heard = tl.tones.best_in(power, f - 1.5 * w, f + 1.5 * w)
            if not line2 and heard is not None:
                line2 = (f"Playing {format_hz(f)}: the mic hears it {heard.prominence_db:.0f} dB above its "
                         "surroundings." if heard.prominence_db >= FOUND_DB else
                         f"Playing {format_hz(f)}: the mic can't hear it yet. Turn the speakers up a little or "
                         "move the mic closer.")
        if not line2 and tl.paused:
            line2 = "Paused: the picture is frozen. Press Space to go live again."
        if not line2 and tl.filling:
            line2 = "Re-drawing the history with the new settings…"
        self.readout.set_line2(line2)
        self.view.set_bands(bands)

    def _draw_marks(self, tl: Timeline, now: float) -> None:
        """Markers and busy spans, placed against the picture's right edge `now` (they scroll with it); an
        empty set is sent once."""
        start = now - self.view.span
        marks = [(m.start - now, m.label) for m in self.marks if m.end is None and m.start >= start]
        spans = [(m.start - now, m.end - now) for m in self.marks if m.end is not None and m.end >= start]
        if self.load_since is not None:
            spans.append((self.load_since - now, tl.now - now))
        if self.run is not None and self.run.on_since is not None:
            spans.append((self.run.on_since - now, tl.now - now))
        marks_shown, spans_shown = self._overlays_shown
        if marks or marks_shown:
            self.view.set_marks(marks)
        if spans or spans_shown:
            self.view.set_spans(spans)
        self._overlays_shown = (bool(marks), bool(spans))

    def _prune_marks(self) -> None:
        if self.timeline is None or len(self.marks) < 200:
            return
        keep_from = self.timeline.now - RETAIN_S
        if self.recorder is not None:
            keep_from = min(keep_from, self.rec_start)
        self.marks = [m for m in self.marks if (m.end if m.end is not None else m.start) >= keep_from]

    def _hovered(self, h: Hover | None) -> None:
        """The pointer moved over the graphs: the line under them follows at _tick's readout rate (pointer moves
        come far more often than frames, and each new text re-lays out the window)."""
        self._hover = (h,)

    def _show_hover(self) -> None:
        if self._hover is not None:
            (h,), self._hover = self._hover, None
            if h is None:
                self.hover_label.hide()
            else:
                self.hover_label.setText(describe_hover(h, self.controls.color_mode, True, self.view.display))
                self.hover_label.show()

    def _update_chips(self) -> None:
        chips = []
        if self.recorder is not None:
            s = int(self.recorder.seconds)
            chips.append(f"<span style='color: {theme.BAD}'>REC {s // 60}:{s % 60:02d}</span>")
        if self.timeline is not None and self.timeline.paused:
            chips.append(f"<span style='color: {theme.WARN}'>Paused</span>")
        if self.zebra_pattern is not None:
            label = self.zebra_pattern.label
            chips.append(f"<span style='color: {theme.GOOD}'>{label[:1].upper()}{label[1:]}</span>")
        if self.tone.playing:
            what = "Sweep" if self.tone.sweep else "Tone"
            chips.append(f"<span style='color: {theme.ACCENT}'>{what} {format_hz(self.tone.current_freq())}</span>")
        if self.spoof_playing is not None:
            chips.append(f"<span style='color: {theme.ACCENT}'>Spoof: {self.spoof_playing.title} "
                         f"{self.spoof_player.position_s:.0f} / {self.spoof_seconds:.0f} s</span>")
        if self.load_mode.index() != 0 or (self.run is not None and self.load.busy):
            chips.append(f"<span style='color: {theme.WARN if self.load.busy else theme.MUTED}'>"
                         f"CPU {'busy' if self.load.busy else 'idle'}</span>")
        if self.run is not None:
            chips.append(f"<span style='color: {theme.GOOD}'>{self.run.chip()}</span>")
        if hearing := self.hearing.chip():
            chips.append(hearing)
        if chat := chat_gui.chip(self):                          # 'Sending' / 'Receiving Anna' (the lane's name)
            chips.append(chat)
        if not self._mic_stalled and (mon_chip := monitor_gui.chip(self)):     # 'Monitoring' / '… paused'
            chips.append(mon_chip)
        paused = bool(getattr(self.monitor_gui, "paused", False))   # Unusual's "No normal yet" names a paused monitor
        if paused != self._monitor_paused_shown:
            self._monitor_paused_shown = paused
            self.view.refresh_missing(monitor_paused=paused)
        # a chip never breaks inside (its spaces don't break); the plate wraps between chips
        self.readout.set_chips("&nbsp;&nbsp; ".join(_HTML_PARTS.sub(_nbsp, chip) for chip in chips))
        self._show_tool_rows()
        status = MIC_STALLED if self._mic_stalled else self._status
        if self.input is not None and self.input.overflows:
            status += f"  ·  {self.input.overflows} dropouts"
        if self.input is not None and self.status_info.text() != status:
            self.status_info.setText(status)

    # ==== toolbar actions =========================================================================
    def toggle_pause(self) -> None:
        tl = self.timeline
        if tl is not None and not tl.paused:
            with self.engine.lock:
                tl.paused = True
                self.paused_now = self.engine.paused_now = tl.store.newest_s
            frame = self.engine.frame
            self.snapshot = Snapshot(frame.spectrum, frame.power, frame.strongest, frame.latest) \
                if frame is not None else Snapshot(None, None, None)
        elif tl is not None:
            with self.engine.lock:
                tl.resume()
            self.snapshot = None
        paused = tl is not None and tl.paused
        self.pause_act.setText("Resume" if paused else "Pause")
        self.pause_act.setIcon(theme.glyph("play" if paused else "pause"))
        self.pause_act.setChecked(paused)
        self._draw(None)

    def _file_tag(self, free: str) -> str:
        """What saved files are named after: the experiment running, else `free` ("Recording", "Picture"…)."""
        return self.run.exp.title if self.run is not None and self.run.running else free

    def toggle_record(self) -> None:
        if self.recorder is None and self.timeline is not None:
            path = None
            try:
                path = audio_io.capture_path(RECORDINGS, self._file_tag("Recording"), ".wav")
                rec = Recorder(path, self.timeline.fs)
            except Exception as e:
                if path is not None:
                    path.unlink(missing_ok=True)        # the empty file capture_path claimed
                QMessageBox.warning(self, "Audio Lab", f"Couldn't start recording:\n{e}")
            else:
                with self.engine.lock:                  # the analysis thread writes it from now on
                    self.recorder = rec
                    self.rec_start = self.timeline.now
                    self.engine.sinks.append(rec)
                self.rec_act.setText("Stop recording")
                self.rec_act.setIcon(theme.glyph("stop", theme.BAD))
        elif self.recorder is not None:
            with self.engine.lock:
                rec, self.recorder = self.recorder, None
                if rec in self.engine.sinks:            # a failed write already took it out (_sink_failed)
                    self.engine.sinks.remove(rec)
            rec.close()
            audio_io.write_markers(rec.path, self._markers_between(self.rec_start, self.rec_start + rec.seconds))
            self.rec_act.setText("Record")
            self.rec_act.setIcon(theme.glyph("record"))
            self._saved(rec.path, f"Recorded {rec.seconds:.1f} s")
        self.rec_act.setChecked(self.recorder is not None)

    def save_history(self) -> None:
        """Save the seconds on screen (up to the picture's right edge; frozen while paused)."""
        tl = self.timeline
        if tl is None or tl.raw.end == 0:
            self.statusBar().showMessage("Nothing to save yet.", 5000)
            return
        with self.engine.lock:
            t1 = self.paused_now if tl.paused else tl.store.newest_s
            t0 = max(t1 - self.view.span, tl.raw.start / tl.fs)
            x = tl.raw.segment(int(round(t0 * tl.fs)), int(round(t1 * tl.fs)))
        if not len(x):
            self.statusBar().showMessage("Nothing to save yet.", 5000)
            return
        try:
            path = audio_io.capture_path(RECORDINGS, self._file_tag(f"Last {len(x) / tl.fs:.0f} s"), ".wav")
            with audio_io.removed_on_error(path):
                audio_io.write_wav(path, x, tl.fs)
                audio_io.write_markers(path, self._markers_between(t0, t0 + len(x) / tl.fs))
        except (OSError, sf.SoundFileError) as e:       # a full disk, a locked file (libsndfile: SoundFileError)
            self.statusBar().showMessage(f"Couldn't save the last {format_span(len(x) / tl.fs)}: {e}", 15000)
            return
        self._saved(path, f"Saved the last {format_span(len(x) / tl.fs)}")

    def _markers_between(self, t0: float, t1: float) -> list[Marker]:
        """Markers inside t0..t1 on the timeline clock, re-timed from t0."""
        out = []
        marks = list(self.marks)
        if self.load_since is not None:
            marks.append(Marker(self.load_since, "CPU busy", t1))
        for m in marks:
            if m.end is None and t0 <= m.start <= t1:
                out.append(Marker(m.start - t0, m.label))
            elif m.end is not None and m.end >= t0 and m.start <= t1:
                out.append(Marker(max(m.start, t0) - t0, m.label, min(m.end, t1) - t0))
        return sorted(out, key=lambda m: m.start)

    def add_marker(self) -> None:
        if self.timeline is None:
            return
        self.mark_count += 1
        self.marks.append(Marker(self.timeline.now, f"M{self.mark_count}"))

    def _toggle_hearing(self) -> None:
        on = self.sounds_act.isChecked()
        self.hearing.set_on(on)
        self.sounds_act.setText("Stop naming sounds" if on else "Name sounds")     # the menu shows no tick
        self._update_chips()

    def _newest_audio(self, seconds: float) -> tuple[np.ndarray, int] | None:
        """The mic's newest `seconds` (for the sound names), or None while there is no mic."""
        with self.engine.lock:                  # the analysis thread writes the samples
            tl = self.timeline
            if tl is None or self.input is None:
                return None
            return tl.raw.segment(tl.raw.end - int(seconds * tl.fs), tl.raw.end), tl.fs

    def open_recording(self, path: str | None = None) -> None:
        if not path:
            RECORDINGS.mkdir(exist_ok=True)
            path, _ = QFileDialog.getOpenFileName(self, "Open a recording or video", str(RECORDINGS),
                                                  audio_io.AUDIO_FILTER)
            if not path:
                return
        from .recording_window import RecordingWindow
        try:
            win = RecordingWindow(Path(path), self.controls.view_settings(), self.controls.colour_state())
        except Exception as e:                  # a message that names the file already stands alone
            name = Path(path).name
            QMessageBox.warning(self, "Audio Lab", str(e) if str(e).startswith(name) else f"Couldn't open {name}:\n{e}")
            return
        win.controls.hover_popup.setChecked(self.controls.hover_popup.isChecked())
        self.recording_windows.append(win)
        win.destroyed.connect(lambda _=None, w=win: self.recording_windows.remove(w)
                              if w in self.recording_windows else None)
        win.show()

    def save_picture(self) -> None:
        try:
            path = audio_io.capture_path(PICTURES, self._file_tag("Picture"), ".png")
        except OSError as e:                            # the folder can't be made (a file in the way, no rights)
            self.statusBar().showMessage(f"Couldn't save the picture: {e.strerror or e}", 10000)
            return
        try:
            with audio_io.removed_on_error(path):
                audio_io.save_image(self.center.grab(), path)
        except OSError as e:
            self.statusBar().showMessage(str(e), 10000)
            return
        self._saved(path, "Saved a picture")

    def _saved(self, path: Path, what: str) -> None:
        self.saved_path = path
        self.status_link.setText(f"{what}: <a href='open' style='color: {theme.ACCENT}'>{path.name}</a>"
                                 f" &nbsp;·&nbsp; <a href='folder' style='color: {theme.ACCENT}'>show folder</a>")

    def _status_link(self, link: str) -> None:
        if self.saved_path is None:
            return
        if link == "folder":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.saved_path.parent)))
        elif self.saved_path.suffix == ".png":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.saved_path)))
        else:
            self.open_recording(str(self.saved_path))

    # ==== experiments and tools ===================================================================
    def _show_experiment(self, exp: Experiment) -> None:
        """Show an experiment's card. Only the card: the graph changes when Start is pressed."""
        self.experiment = exp
        self.exp_question.setText(exp.question)
        self.exp_question.setToolTip(exp.summary)
        self.exp_look.setToolTip(exp.look_for)
        self.exp_read.setToolTip(exp.how_to_read)
        while self.exp_steps.count():
            item = self.exp_steps.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        for i, step in enumerate(exp.steps):
            num = QLabel(f"{i + 1}")
            num.setFixedSize(22, 22)
            num.setAlignment(Qt.AlignmentFlag.AlignCenter)
            num.setStyleSheet(f"background: {theme.BUTTON}; color: {theme.TEXT}; border: 1px solid "
                              f"{theme.BUTTON_BORDER}; border-radius: 11px; font-weight: 600;")   # not blue: not a button
            text = QLabel(step)
            text.setWordWrap(True)
            self.exp_steps.addWidget(num, i, 0, Qt.AlignmentFlag.AlignTop)
            self.exp_steps.addWidget(text, i, 1)
        p = exp.protocol
        self.exp_start.setVisible(p is not None)
        self.exp_free.setVisible(p is None and exp.opens is None)
        self.exp_open.setVisible(exp.opens is not None)                  # "Open Room map"
        if p is not None:
            self.exp_start.setToolTip(f"About {format_span(p.seconds)}: a {p.baseline_s:g} s baseline, then "
                                      f"{p.rounds} rounds of {p.on_label} {p.on_s:g} s / {p.off_label} "
                                      f"{p.off_s:g} s.")
        transmitter_gui.show_for(self, exp)                     # Message row and Start's tooltip
        self._show_run_state()
        links = " · ".join(f"<a href='{key}' style='color: {theme.ACCENT}'>{TOOL_TITLES[key]}</a>"
                           for key in exp.tools)
        self.exp_tools.setText(f"Uses {links}" if links else "")
        self.exp_tools.setVisible(bool(links))

    def _experiment_chosen(self, index: int) -> None:
        self._show_experiment(EXPERIMENTS[index])
        if self.apply_on_pick.isChecked():
            settings_ux.apply_experiment_view(self)

    def view_state(self) -> ViewState:
        """What the graph shows: analysis settings, colouring, seconds, and the top asked for."""
        return ViewState(self.controls.view_settings(), self.controls.color_mode, self.view.span,
                         self.controls.top_wanted)

    def experiment_view(self, exp: Experiment) -> ViewState:
        """An experiment's view, keeping the spectrum averaging and clipped to what the mic records; its own
        top stays the one asked for, so a faster mic later shows it."""
        nyquist = self.input.rate / 2 if self.input is not None else exp.view.fmax
        view = replace(exp.view, fmax=min(exp.view.fmax, nyquist), smooth_s=self.controls.view_settings().smooth_s)
        return ViewState(view, exp.colors, exp.span_s, exp.view.fmax)

    def apply_view(self, state: ViewState) -> None:
        view, mode, span, top = state
        look_row.experiment_display(self, state)                         # an experiment's look's units
        same = view == self.controls.view_settings()
        self.controls.set_view(view)
        self.controls.top_wanted = top          # the view comes cut to this mic's top; a faster mic shows more
        self.controls.set_display(mode)
        self.view.set_span(span)
        if not same:
            self._analysis_changed()
        self._display_changed()
        look_row.show(self)

    def toggle_run(self) -> None:
        if self.run is not None:
            self.run.stop()
            return
        exp = self.experiment
        if exp.protocol is None:
            return
        if self.timeline is None or self.input is None:
            QMessageBox.information(self, "Audio Lab", "Pick a working microphone first (Mic page).")
            return
        exp = transmitter_gui.with_message(self, exp)           # the Message box's text and bit time
        if exp is None:
            return
        gw = getattr(self, "gain_window", None)                  # its takes share this input
        if gw is not None and (gw.step in gainfinder_window.RUN_STEPS or gw.busy):
            QMessageBox.information(self, "Audio Lab", "Finish or cancel the Gain finder first.")
            return
        if self.timeline.paused:
            self.toggle_pause()
        self.result_card.hide()
        run = ExperimentRun(self, exp)
        self.run = run
        try:
            run.start()
        except Exception as e:
            run.running = False
            run._all_off()
            with self.engine.lock:
                if run.sink in self.engine.sinks:
                    self.engine.sinks.remove(run.sink)
            if run.previous is not None:
                self.apply_view(run.previous)
            self.run_banner.hide()
            self.run = None
            QMessageBox.warning(self, "Audio Lab", f"Couldn't start the experiment:\n{e}")
        self._show_run_state()

    def _show_run_state(self) -> None:
        running = self.run is not None and self.run.running
        busy = self.run is not None
        self.exp_start.setText("Stop" if running else "Start")
        self.exp_start.setIcon(theme.glyph("stop" if running else "play"))
        self.exp_start.setEnabled(running or (not busy and transmitter_gui.can_start(self)))
        self.exp_start.setObjectName("danger" if running else "primary")
        self.exp_start.style().unpolish(self.exp_start)
        self.exp_start.style().polish(self.exp_start)
        self.exp_combo.setEnabled(not busy)
        self.exp_apply.setEnabled(not busy)
        # the run switches these itself (and plays its own tone: the page can't change it under the run)
        for w in (self.tone_btn, self.tone_mode, self.tone_freq, self.sweep_from, self.sweep_to, self.sweep_s,
                  self.tone_level, self.tone_bigbuf, self.load_mode, self.load_period):
            w.setEnabled(not running)
        self._show_tone_out()
        self._show_spoof_state()
        chat_gui.refresh_send_state(self)                        # Send waits for the run
        for w in (self.exp_progress, self.exp_phase):
            w.setVisible(running)
        if not running:
            self.exp_task.hide()

    def show_result(self, title: str, lines: list[str], saved: Path | None = None) -> None:
        self.result_title.setText(title)
        self.result_lines.setText(result_html(lines))
        self.result_lines.setVisible(bool(lines))
        self.result_card.show()
        if saved is not None:
            self._saved(Path(saved), "Experiment saved")

    def _fill_screens(self) -> None:
        screens = QGuiApplication.screens()
        primary = QGuiApplication.primaryScreen()
        previous = self.screen_combo.currentText()
        self.screen_combo.blockSignals(True)
        self.screen_combo.clear()
        for i, s in enumerate(screens):
            self.screen_combo.addItem(screen_label(i, s))
        index = self.screen_combo.findText(previous)
        if index < 0:
            index = next((i for i, s in enumerate(screens) if s != primary), 0)
        self.screen_combo.setCurrentIndex(index)
        self.screen_combo.blockSignals(False)
        self._zebra_predictions()

    def _zebra_predictions(self) -> None:
        screens = QGuiApplication.screens()
        i = self.screen_combo.currentIndex()
        if not 0 <= i < len(screens):
            return
        info = ScreenInfo.of(screens[i])
        nyquist = self.input.rate / 2 if self.input is not None else 24000
        parts = []
        for p in PERIODS[1:]:                           # non-breaking spaces: "16 px → 1,234 Hz" never splits
            lo, _ = info.expected(p)
            part = f"{p} px → {format_hz(lo)}" + (" (too high for the mic)" if lo > nyquist else "")
            parts.append(part.replace(" ", "\N{NO-BREAK SPACE}"))
        self.zebra_predict.setText("Expected tones on this monitor: " + ", ".join(parts) + ".")

    def toggle_zebra(self) -> None:
        if self.zebra is not None:
            self.zebra.close()
            return
        screens = QGuiApplication.screens()
        i = self.screen_combo.currentIndex()
        if not 0 <= i < len(screens):
            return
        nyquist = self.input.rate / 2 if self.input is not None else 24000
        self.zebra = ZebraScreen(screens[i], float(self.zebra_hold.value()), nyquist)
        self.zebra.patternChanged.connect(self._zebra_pattern)
        self.zebra.closed.connect(self._zebra_closed)
        self.show_zebra_state()
        self.zebra.start()

    def show_zebra_state(self) -> None:
        """Show stripes / Hide stripes (with a Stop glyph, in red) as the stripes window opens and closes."""
        on = self.zebra is not None
        self.zebra_btn.setText("Hide stripes" if on else "Show stripes")
        self.zebra_btn.setIcon(theme.glyph("stop" if on else "play"))
        self.zebra_btn.setObjectName("danger" if on else "primary")
        self.zebra_btn.style().unpolish(self.zebra_btn)
        self.zebra_btn.style().polish(self.zebra_btn)

    def _zebra_pattern(self, pattern: Pattern) -> None:
        self.zebra_pattern = pattern
        if self.timeline is not None:
            self.marks.append(Marker(self.timeline.now, pattern.label))

    def _zebra_closed(self) -> None:
        self.zebra = None
        self.zebra_pattern = None
        self.show_zebra_state()
        if self.timeline is not None:
            self.marks.append(Marker(self.timeline.now, "stripes off"))

    def _tone_params(self) -> None:
        sweep = self.tone_mode.index() == 1
        self.tone_level_text.setText(f"{self.tone_level.value()} dB")
        self.steady_row.setVisible(not sweep)
        self.sweep_row.setVisible(sweep)
        if self.run is not None and self.run.running:   # the run sets the player to its own tone
            return
        t = self.tone
        t.sweep = sweep
        t.freq = float(self.tone_freq.value())
        t.sweep_from = float(self.sweep_from.value())
        t.sweep_to = float(self.sweep_to.value())
        t.sweep_s = float(self.sweep_s.value())
        t.level_db = float(self.tone_level.value())

    def _show_tone_out(self) -> None:
        """The tone page's line: the speakers the tone plays on, or the experiment's own tone while one runs."""
        run = self.run if self.run is not None and self.run.running else None
        setup = run.p.tone if run is not None else None
        if setup is not None:
            what = (f"sweep ({settings_ux.range_hz(setup.sweep_from, setup.sweep_to)}" if setup.sweep else
                    f"tone ({format_hz(setup.freq)}")
            text = f"The experiment plays its own {what}, {setup.level_db:g} dB)."
        elif run is not None:
            text = "The tone is off while the experiment runs."
        else:
            text = f"Playing on {self.tone.device_name}." if self.tone.playing else ""
        self.tone_out.setText(text)

    def _tone_clock_tick(self) -> None:
        """Tone tool: dropouts while a tone plays and, for a steady tone, the clock check (measured on a worker
        thread every few seconds from the newest kept samples)."""
        t, tl = self.tone, self.timeline
        lines = []
        if t.playing and not t.sweep and tl is not None and t.freq < tl.fs / 2:
            key = (id(tl), t.freq)
            if self._clock_from is None or self._clock_from[0] != key:
                self._clock_from = (key, tl.raw.end + int(clockcheck.WATCH_SETTLE_S * tl.fs))
            first = self._clock_from[1]

            def fetch(tl=tl, first=first):
                with self.engine.lock:
                    end = tl.raw.end
                    a = max(first, end - int(clockcheck.WATCH_SECONDS * tl.fs), tl.raw.start)
                    if end - a < clockcheck.WATCH_MIN_S * tl.fs:
                        return None
                    return tl.raw.segment(a, end), tl.fs

            self.clock_watch.update(self._clock_from, fetch, t.freq)
            if self.clock_watch.result is not None:
                lines.append(clockcheck.describe(self.clock_watch.result))
        elif self._clock_from is not None:
            self._clock_from = None
            self.clock_watch.reset()
        if t.playing:
            lines.append(f"Dropouts: {t.underflows}")
        text = "\n".join(lines)
        if text != self.tone_clock_out.text():
            self.tone_clock_out.setText(text)
            self.tone_clock_out.setVisible(bool(text))

    def stop_manual_tools(self) -> list[str]:
        """Turn off the manual tools (test tone, CPU load, spoof, a chat message on air) before an experiment or
        the Gain finder, so they can't spoil it; what was on, in words ("the test tone", …)."""
        stopped = []
        if self.tone.playing:
            self.toggle_tone()
            stopped.append("the test tone")
        if self.load_mode.index() != 0 or self.load.busy:
            self.load_mode.set_index(0)
            self._set_load_mode(0)
            stopped.append("the CPU load")
        if self.spoof_playing is not None or (self.spoof_job is not None and not self.spoof_job[2]):
            self._stop_spoof()
            stopped.append("the spoof")
        if chat_gui.stop_send(self):
            stopped.append("the chat message")
        return stopped

    def toggle_tone(self) -> None:
        now = self.timeline.now if self.timeline is not None else None
        if self.tone.playing:
            self.tone.stop()
            self.tone_btn.setText("Play")
            self.tone_btn.setIcon(theme.glyph("play"))
            self.tone_btn.setObjectName("primary")
            label = "tone off"
        else:
            self._tone_params()
            try:
                self.tone.start()
            except Exception as e:
                QMessageBox.warning(self, "Audio Lab", f"Couldn't play the tone:\n{e}")
                return
            self.tone_btn.setText("Stop")
            self.tone_btn.setIcon(theme.glyph("stop"))
            self.tone_btn.setObjectName("danger")
            label = "sweep on" if self.tone.sweep else f"tone {format_hz(self.tone.freq)}"
        self._show_tone_out()
        self.tone_btn.style().unpolish(self.tone_btn)
        self.tone_btn.style().polish(self.tone_btn)
        if now is not None:
            self.marks.append(Marker(now, label))

    def _set_load_mode(self, index: int) -> None:
        self.load_timer.stop()
        if index == 0:
            self._set_busy(False)
        elif index == 1:
            self._set_busy(True)
            self.load_timer.start(self.load_period.value() * 1000)
        else:
            self._set_busy(True)
        self._show_load_state()

    def _set_busy(self, busy: bool) -> None:
        if busy == self.load.busy:
            return
        try:
            self.load.set_busy(busy)
        except Exception as e:
            self.load_mode.set_index(0)
            self.load_timer.stop()
            QMessageBox.warning(self, "Audio Lab", f"Couldn't start the CPU load helper:\n{e}")
            return
        now = self.timeline.now if self.timeline is not None else None
        if busy:
            self.load_since = now
        elif self.load_since is not None and now is not None:
            self.marks.append(Marker(self.load_since, "CPU busy", now))
            self.load_since = None
        else:
            self.load_since = None
        self._show_load_state()

    def _show_load_state(self) -> None:
        busy = self.load.busy
        self.load_state.setText("CPU busy" if busy else "CPU idle")
        self.load_state.setStyleSheet(f"color: {theme.WARN if busy else theme.MUTED}; font-weight: 600;")

    def _spoof_selected(self) -> spoof.Shape:
        return spoof.SHAPES[max(0, self.spoof_shape.currentIndex())]

    def _spoof_field(self, shape: spoof.Shape, p: spoof.Param) -> QWidget:
        """The input for one setting: a number box, a list, a line of text, or a file with Browse…"""
        if p.kind == spoof.NUMBER:
            field = QDoubleSpinBox()
            field.setRange(p.lo, p.hi)
            field.setDecimals(p.decimals)
            field.setValue(p.default)
            field.setSuffix(f" {p.unit}" if p.unit else "")
            field.setGroupSeparatorShown(True)
            field.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
            field.setMinimumWidth(100)
            field.valueChanged.connect(lambda _v, s=shape: self._spoof_edited(s))
            self.spoof_inputs[shape.key][p.key] = field
            return field
        if p.kind == spoof.CHOICE:
            field = QComboBox()
            field.addItems(list(p.options))
            field.setCurrentText(str(p.default))
            self.spoof_inputs[shape.key][p.key] = field
            return field
        line = QLineEdit(str(p.default))
        self.spoof_inputs[shape.key][p.key] = line
        if p.kind == spoof.TEXT:
            return line
        line.setPlaceholderText("No file picked")
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self._browse_spoof_file(line, p))
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line, 1)
        row.addWidget(browse)
        return box

    def _browse_spoof_file(self, line: QLineEdit, p: spoof.Param) -> None:
        start = line.text() or str(SPOOFS if p.options[0] == spoof.BANKS else Path.home() / "Pictures")
        path, _ = QFileDialog.getOpenFileName(self, p.label, start, f"{p.options[0]};;All files (*)")
        if path:
            line.setText(path)

    def spoof_values(self, shape: spoof.Shape) -> dict:
        """The shape's settings as they stand in the panel."""
        out: dict = {}
        for key, field in self.spoof_inputs[shape.key].items():
            if isinstance(field, QDoubleSpinBox):
                out[key] = field.value()
            elif isinstance(field, QComboBox):
                out[key] = field.currentText()
            else:
                out[key] = field.text().strip()
        return out

    def _set_spoof_value(self, shape_key: str, key: str, value) -> None:
        field = self.spoof_inputs[shape_key].get(key)
        if isinstance(field, QDoubleSpinBox):
            field.setValue(float(value))
        elif isinstance(field, QComboBox):
            field.setCurrentText(str(value))
        elif field is not None:
            field.setText(str(value))

    def _spoof_preset(self, shape: spoof.Shape, index: int) -> None:
        """Fill in a preset's settings (index 0 is Custom: nothing to fill in)."""
        if index <= 0:
            self._show_preset_note(shape)
            return
        preset = shape.presets[index - 1]
        self.applying_preset = True
        for key, value in preset.values:
            self._set_spoof_value(shape.key, key, value)
        self.applying_preset = False
        self._show_preset_note(shape)

    def _spoof_edited(self, shape: spoof.Shape) -> None:
        """A setting changed by hand: the settings are no longer the preset's."""
        presets = self.spoof_presets.get(shape.key)
        if presets is not None and not self.applying_preset and presets.currentIndex() > 0:
            presets.setCurrentIndex(0)
            self._show_preset_note(shape)

    def _show_preset_note(self, shape: spoof.Shape) -> None:
        """The preset box's tooltip: the picked preset's note, else what presets are for."""
        presets = self.spoof_presets.get(shape.key)
        if presets is not None:
            i = presets.currentIndex()
            presets.setToolTip(shape.presets[i - 1].note if i > 0 else
                               "Fills in the settings for a real one; change any setting afterwards.")

    def _spoof_shape_changed(self) -> None:
        shape = self._spoof_selected()
        self.spoof_shape.setToolTip(shape.summary)
        for key, widgets in self.spoof_rows.items():
            for widget in widgets:
                widget.setVisible(key == shape.key)
        self.learn_out.setVisible(shape.key == "learned" and bool(self.learn_out.text()))
        self._show_preset_note(shape)

    def _say_learn(self, text: str) -> None:
        """The line under Learn from…: shown only while it says something."""
        self.learn_out.setText(text)
        self.learn_out.setVisible(bool(text) and self._spoof_selected().key == "learned")

    def _pick_recording(self) -> str:
        path, _ = QFileDialog.getOpenFileName(self, "Learn from a recording", str(RECORDINGS),
                                              "Audio (*.wav *.flac *.ogg *.mp3 *.aif *.aiff);;All files (*)")
        return path

    def _learn_room(self, path: str | None) -> None:
        """Learn the room from a recording (`path`), or from the sound on screen (None), in the background;
        `_poll_learn` points the Learned setting at the result."""
        if self.learn_job is not None or path == "":
            return
        x: np.ndarray | None = None
        fs = 0
        if path is None:
            tl = self.timeline
            if tl is None or tl.raw.end == 0:
                self._say_learn("Start the microphone first.")
                return
            with self.engine.lock:
                t1 = self.paused_now if tl.paused else tl.store.newest_s
                t0 = max(t1 - self.view.span, tl.raw.start / tl.fs)
                x = tl.raw.segment(int(round(t0 * tl.fs)), int(round(t1 * tl.fs))).copy()
            fs, name = tl.fs, "microphone"
            what = f"{format_span(len(x) / fs)} of the microphone"
        else:
            name = what = Path(path).stem

        def work() -> Path:
            samples, rate = x, fs
            if samples is None:                         # a recording: read here, so a big file can't stall the window
                data, rate = audio_io.read_audio(Path(path))
                samples = data[:, 0]
            bank = spoof.learn(samples, rate)
            SPOOFS.mkdir(parents=True, exist_ok=True)
            out = audio_io.capture_path(SPOOFS, f"Room from {name}", ".npz")
            spoof.save_bank(bank, out)
            return out

        self.learn_job = self.spoof_pool.submit(work)
        self._say_learn(f"Learning from {what}…")

    def _poll_learn(self) -> None:
        if self.learn_job is None or not self.learn_job.done():
            return
        job, self.learn_job = self.learn_job, None
        try:
            path = job.result()
        except Exception as e:
            self._say_learn(f"Couldn't learn: {e}")
            return
        bank = spoof.load_bank(path)
        self._set_spoof_value("learned", "file", str(path))
        self._say_learn(f"Learned {len(bank['sounds'])} sounds ({bank['per_minute']:.0f} a minute) and the room's "
                        f"quiet: {path.name}.")

    def toggle_spoof(self) -> None:
        if self.spoof_playing is None:
            self._make_spoof(save=False)
            return
        self.spoof_player.stop()
        self._spoof_ended()

    def _make_spoof(self, save: bool) -> None:
        """Make the picked spoof in the background (saving it there too, as the picked format); `_poll_spoof`
        plays it, or links the saved file, once it's ready."""
        if self.spoof_job is not None:
            return
        shape = self._spoof_selected()
        args = (shape, self.spoof_values(shape), float(self.spoof_level.value()))
        job = (self.spoof_pool.submit(_save_spoof, *args, self.spoof_format.currentData()) if save else
               self.spoof_pool.submit(spoof.generate, *args))
        self.spoof_job = (job, shape, save)
        self.spoof_error = ""
        self._show_spoof_state()

    def _poll_spoof(self) -> None:
        self._poll_learn()
        if self.spoof_playing is not None and not self.spoof_player.playing:
            self._spoof_ended()                         # played to the end
        if self.spoof_job is None or not self.spoof_job[0].done():
            return
        job, shape, save = self.spoof_job
        self.spoof_job = None
        try:
            result = job.result()
            if save:
                path, seconds = result
                self._saved(path, f"Saved a {format_span(seconds)} spoof")
            else:
                self.spoof_player.play(result, spoof.RATE)
                self.spoof_playing, self.spoof_seconds = shape, len(result) / spoof.RATE
                if self.timeline is not None:
                    self.marks.append(Marker(self.timeline.now, f"spoof: {shape.title}"))
        except Exception as e:                          # said on the page (e.g. "Pick a picture first.")
            self.spoof_error = f"Couldn't {'save' if save else 'play'} the spoof: {e}"
            self._show_spoof_state()
            return
        self._show_spoof_state()

    def _spoof_ended(self) -> None:
        self.spoof_playing = None
        self.spoof_player.release()                     # the finished stream closes and the clip is let go
        self._show_spoof_state()
        if self.timeline is not None:
            self.marks.append(Marker(self.timeline.now, "spoof off"))

    def _stop_spoof(self) -> None:
        """Stop the spoof, and drop one still being made to play."""
        if self.spoof_job is not None and not self.spoof_job[2]:
            self.spoof_job = None
            self._show_spoof_state()
        if self.spoof_playing is not None:
            self.toggle_spoof()

    def _show_spoof_state(self) -> None:
        busy, playing = self.spoof_job is not None, self.spoof_playing is not None
        running = self.run is not None and self.run.running     # a run plays its own spoof
        self.spoof_btn.setEnabled(not running and (playing or not busy))
        self.spoof_save_btn.setEnabled(not busy)
        self.spoof_btn.setText("Stop" if playing else "Play")
        self.spoof_btn.setIcon(theme.glyph("stop" if playing else "play"))
        self.spoof_btn.setObjectName("danger" if playing else "primary")
        self.spoof_btn.style().unpolish(self.spoof_btn)
        self.spoof_btn.style().polish(self.spoof_btn)
        self.spoof_out.setText("Making the sound…" if busy else
                               f"Playing on {self.spoof_player.device_name}." if playing else self.spoof_error)

    # ==== settings, drag and drop, closing ========================================================
    def _restore_settings(self) -> None:
        s = self.settings
        if s.contains("window/geometry"):
            self.restoreGeometry(s.value("window/geometry"))
        page = s.value("window/inspector", "tools", type=str)
        self.inspector.show_page(page if page in PAGES else "tools")
        key = s.value("experiment", EXPERIMENTS[0].key)
        index = next((i for i, e in enumerate(EXPERIMENTS) if e.key == key), 0)
        self.exp_combo.blockSignals(True)
        self.exp_combo.setCurrentIndex(index)
        self.exp_combo.blockSignals(False)
        exp = EXPERIMENTS[index]
        self._show_experiment(exp)
        self.sounds_act.setChecked(s.value("sounds/live", False, type=bool))
        self._toggle_hearing()
        version = s.value("view/version", 0, type=int)                    # v3 views restore, then may
        if version in (look_row.OLD_VERSION, SETTINGS_VERSION):            # move to the Friture look (below)
            scale = s.value("view/scale", exp.view.scale, type=str)
            analysis = s.value("view/analysis", exp.view.analysis, type=str)
            self.controls.set_view(ViewSettings(
                fmin=s.value("view/fmin", 50.0, type=float), fmax=s.value("view/fmax", 20000.0, type=float),
                scale=scale if scale in SCALES else exp.view.scale,
                analysis=analysis if analysis in ANALYSES else exp.view.analysis,
                window_s=s.value("view/window_s", 0.05, type=float),
                smooth_s=s.value("view/smooth_s", 1.0, type=float),
                dc_block=s.value("view/dc_block", True, type=bool)))
            mode = s.value("colours/mode", MODE_KEYS[exp.colors], type=str)
            self.controls.set_display(MODE_KEYS.index(mode) if mode in MODE_KEYS else exp.colors)
            self.view.set_span(s.value("view/span_s", exp.span_s, type=float))
        else:                                   # first start, or settings older than version 3
            self.controls.set_view(exp.view)
            self.controls.set_display(exp.colors)
            self.view.set_span(exp.span_s)
        ranges = {m: (s.value(f"colours/{key}_lo", DEFAULT_RANGES[m][0], type=float),
                      s.value(f"colours/{key}_hi", DEFAULT_RANGES[m][1], type=float))
                  for m, key in enumerate(MODE_KEYS)}
        if not s.value(TONES_MOVED_KEY, False, type=bool):     # Tones' old standard 0…40 → 6…40, once
            ranges[TONES] = colour_modes.migrate_tones_range(*ranges[TONES])
            s.setValue(TONES_MOVED_KEY, True)
        auto = {m: s.value(f"colours/{key}_auto", False, type=bool) for m, key in enumerate(MODE_KEYS)}
        self.controls.set_colour_state({"mode": self.controls.color_mode, "ranges": ranges,
                                        "display": display.read_settings(s), "auto": auto})
        look_row.restore(self, s, version, version in (look_row.OLD_VERSION, SETTINGS_VERSION), exp)
        settings_ux.restore(self, s)                             # display/fps, cpu/priority, apply_on_pick
        monitor_gui.restore(self, s)                             # monitor/*
        chat_gui.restore(self, s)                                # chat/*
        gainfinder_window.restore(self, s)                       # gain/show_headroom, gain/last
        self._sync_colors()
        self.zebra_hold.setValue(s.value("zebra/hold_s", 4, type=int))
        self.controls.set_spectrum_shows(s.value("spectrum/mode", LATEST, type=str))
        self.controls.auto_scale.setChecked(s.value("spectrum/auto_scale", False, type=bool))
        self.controls.hover_popup.setChecked(s.value("view/hover_popup", True, type=bool))
        self.load_period.setValue(s.value("load/period_s", 3, type=int))
        self.tone_mode.set_index(s.value("tone/sweep", 0, type=int))
        self.tone_freq.setValue(s.value("tone/freq", 1000, type=int))
        self.sweep_from.setValue(s.value("tone/sweep_from", 40, type=int))
        self.sweep_to.setValue(s.value("tone/sweep_to", 20000, type=int))
        self.sweep_s.setValue(s.value("tone/sweep_s", 10.0, type=float))
        self.tone_level.setValue(s.value("tone/level_db", -30, type=int))
        self.tone_bigbuf.setChecked(s.value("tone/large_buffer", False, type=bool))
        self._tone_params()
        self.spoof_shape.setCurrentIndex(max(0, self.spoof_shape.findData(s.value("spoof/shape", "", type=str))))
        for shape in spoof.SHAPES:
            for p in shape.params:
                name = f"spoof/{shape.key}/{p.key}"
                if s.contains(name):
                    self._set_spoof_value(shape.key, p.key, s.value(name, type=float if p.kind == spoof.NUMBER
                                                                    else str))
        self.spoof_level.setValue(s.value("spoof/level_db", -30, type=int))
        self.spoof_format.setCurrentIndex(max(0, self.spoof_format.findData(s.value("spoof/format", ".wav", type=str))))
        self.every_driver.blockSignals(True)
        self.every_driver.setChecked(s.value("input/every_driver", False, type=bool))
        self.every_driver.blockSignals(False)
        self._fill_devices(keep_name=s.value("input/name", ""), keep_api=s.value("input/api", ""),
                           channel=s.value("input/channel", 0, type=int), rate=s.value("input/rate", 0, type=int))

    def _save_settings(self) -> None:
        s = self.settings
        s.setValue("window/geometry", self.saveGeometry())
        s.setValue("window/inspector", self.inspector.current())
        s.remove("window/splitter")                              # the old two-column layout's
        s.setValue("experiment", self.experiment.key)
        v = self.controls.view_settings()
        s.setValue("view/version", SETTINGS_VERSION)
        # the top asked for, not the one this mic cuts it to: a faster mic shows it again after a restart
        for key, value in (("fmin", v.fmin), ("fmax", self.controls.top_wanted), ("scale", v.scale),
                           ("analysis", v.analysis), ("window_s", v.window_s), ("smooth_s", v.smooth_s),
                           ("span_s", self.view.span)):
            s.setValue(f"view/{key}", value)
        for old in ("history_s", "colors", "contrast", "contrast_other", "log", "multires"):
            s.remove(f"view/{old}")
        c = self.controls.colour_state()
        s.setValue("colours/mode", MODE_KEYS[c["mode"]])
        for m, key in enumerate(MODE_KEYS):
            s.setValue(f"colours/{key}_lo", c["ranges"][m][0])
            s.setValue(f"colours/{key}_hi", c["ranges"][m][1])
            s.setValue(f"colours/{key}_auto", bool(c["auto"].get(m, False)))
        s.setValue(TONES_MOVED_KEY, True)
        for old in ("range", "abs_lo", "abs_hi", "tones_top", "changes", "locked"):
            s.remove(f"colours/{old}")
        display.write_settings(s, c["display"])
        s.setValue("view/dc_block", v.dc_block)
        look_row.save(self, s)                                           # view/look
        settings_ux.save(self, s)
        monitor_gui.save(self, s)                                # monitor/*
        chat_gui.save(self, s)                                   # chat/*
        gainfinder_window.save(self, s)                          # gain/show_headroom
        s.setValue("zebra/hold_s", self.zebra_hold.value())
        s.setValue("spectrum/mode", self.controls.spectrum_shows)
        s.setValue("spectrum/auto_scale", self.controls.auto_scale_on)
        s.setValue("view/hover_popup", self.controls.hover_popup.isChecked())
        s.setValue("sounds/live", self.sounds_act.isChecked())
        s.setValue("load/period_s", self.load_period.value())
        for key, value in (("sweep", self.tone_mode.index()), ("freq", self.tone_freq.value()),
                           ("sweep_from", self.sweep_from.value()), ("sweep_to", self.sweep_to.value()),
                           ("sweep_s", self.sweep_s.value()), ("level_db", self.tone_level.value())):
            s.setValue(f"tone/{key}", value)
        s.setValue("tone/large_buffer", self.tone_bigbuf.isChecked())
        s.setValue("spoof/shape", self._spoof_selected().key)
        for shape in spoof.SHAPES:
            for key, value in self.spoof_values(shape).items():
                s.setValue(f"spoof/{shape.key}/{key}", value)
        s.setValue("spoof/level_db", self.spoof_level.value())
        s.setValue("spoof/format", self.spoof_format.currentData())
        s.setValue("input/every_driver", self.every_driver.isChecked())
        dev = self._current_device()
        if dev is not None:
            s.setValue("input/name", dev.name)
            s.setValue("input/api", dev.api)
            s.setValue("input/channel", self.channel_combo.currentData() or 0)
            s.setValue("input/rate", self.rate_combo.currentData() or 0)
        s.sync()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.open_recording(url.toLocalFile())

    def closeEvent(self, event) -> None:
        if self.run is not None:
            self.run.close()                    # everything off, the previous view back, the run saved
        gainfinder_window.close(self)                            # tone off, Room monitor back on (before saving)
        self._save_settings()
        self.timer.stop()
        self.load_timer.stop()
        self.engine.stop()
        self.hearing.set_on(False)
        if self.recorder is not None:
            self.toggle_record()
        if self.zebra is not None:
            self.zebra.close()
        self.tone.close()
        self.spoof_player.stop()
        chat_gui.close(self)                                     # a message on air stops; the receiver ends
        self.spoof_pool.shutdown(wait=False, cancel_futures=True)
        self.load.shutdown()
        monitor_gui.close(self)                                  # detach, finish and save the monitor
        with self.engine.lock:
            if self.input is not None:
                self.input.close()
                self.input = None
        for win in list(self.recording_windows):
            win.close()
        super().closeEvent(event)
