"""Call quality window: a recording (or its selected stretch) next to how it would come through a call.

Original + Opus 64/32/16 kbps + MP3 128 kbps, each drawn with the app's recording spectrogram (one view, one
colouring for all five, one shared colour bar) and a table of what survived. The work (encode, decode, measure)
is callquality.py, run in a worker thread; this module only draws. `ComparePanel` is also what
`audiolab compare --png` saves.
"""

from __future__ import annotations

import html
import threading

import pyqtgraph as pg
from PySide6.QtCore import QObject, QPointF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QGridLayout, QHeaderView, QLabel, QMainWindow, QPushButton,
                               QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem, QToolBar, QVBoxLayout,
                               QWidget)

from . import audio_io, callquality, paths, theme
from .dsp import UNUSUAL, format_hz
from .inspector import info_tip
from .plots import ColorBar
from .recording_window import RecordingCanvas, save_failed, whole_analysis
from .widgets import fit_screen, hbox, install_keys_to_focus, muted_label

COLUMNS = (("Version", "The original, or the sound after that codec at that bitrate"),
           ("Bitrate", "The bitrate asked for and the one the encoder used (kbit per second)"),
           ("Size", "File size (the original as a plain 16-bit WAV)"),
           ("Bandwidth", "The highest pitch that still comes through: above it the codec drops the sound or "
                         "fills in look-alike noise"),
           ("Sound vs error", "How far the sound is above the codec's error once lined up in time (dB). Codecs "
                              "keep how it sounds, not the exact wave, so even good ones score low"))
NOTE = "Opus 16 kbps is a poor call, 64 kbps a good one"
ENCODING = "Encoding as Opus 64, 32 and 16 kbps and MP3 128 kbps…"
BAR_WIDTH = 96                  # px: the shared colour bar beside the table
EXPLAIN = ("Most voice and video calls (Teams, Zoom, WhatsApp, Discord) use Opus. MP3 128 kbps is a typical music "
           "download. All five pictures share one view and colour range. Above its bandwidth a codec may fill in "
           "look-alike noise, so trust the Bandwidth column over a busy picture.")


def _kb(n: int) -> str:
    return f"{n / 1024:,.0f} KB" if n >= 10240 else f"{n / 1024:.1f} KB"


def _entries(result: dict) -> list[dict]:
    return [result["original"], *result["versions"]]


def _compared(x, fs: int, view) -> tuple:
    """For the worker's thread: the comparison, and its five spectrograms with `view` (None when the view can't
    work for this sound: show_result then says why)."""
    result = callquality.compare(x, fs)
    try:
        done = [whole_analysis(e["audio"], result["rate_hz"], view) for e in _entries(result)]
    except ValueError:
        done = None
    return result, done


class ComparePanel(QWidget):
    """Five spectrograms in a grid (original first) sharing one view and colouring (each the picture alone; one
    colour bar beside the results table)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.result: dict | None = None
        self.colours: dict = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setSpacing(8)
        self.titles: list[QLabel] = []
        self.canvases: list[RecordingCanvas] = []
        for i in range(1 + len(callquality.TARGETS)):
            tile = QWidget()
            lay = QVBoxLayout(tile)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(2)
            title = QLabel("Original" if i == 0 else "")
            title.setObjectName("title")
            canvas = RecordingCanvas(interactive=False)
            canvas.readout.hide()               # the table says it all; the room goes to the picture
            canvas.view.set_compact(True)       # the picture alone: the colour bar is shared, beside the table
            lay.addWidget(title)
            lay.addWidget(canvas, 1)
            self.titles.append(title)
            self.canvases.append(canvas)
            grid.addWidget(tile, i // 3, i % 3)
        side = QWidget()
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setAccessibleName("Call quality results")
        for col, (name, tip) in enumerate(COLUMNS):
            item = QTableWidgetItem(name)
            item.setToolTip(tip)
            self.table.setHorizontalHeaderItem(col, item)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.bar_view = pg.GraphicsLayoutWidget()   # all five pictures' colour scale (read only)
        self.bar_view.setBackground(theme.BG)
        self.bar_view.setFixedWidth(BAR_WIDTH)
        self.bar_view.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.bar_view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.bar_view.setToolTip("The colour range of all five pictures")
        self.bar = ColorBar()
        self.bar.setToolTip("")
        self.bar_view.addItem(self.bar)
        self.bar_view.hide()                    # until there is a result
        lay.addLayout(hbox(self.table, self.bar_view), 1)
        self.note = muted_label(NOTE, wrap=False)
        lay.addLayout(hbox(self.note, info_tip(EXPLAIN), None))
        grid.addWidget(side, 1, 2)
        for r in range(2):
            grid.setRowStretch(r, 1)
        for c in range(3):
            grid.setColumnStretch(c, 1)

    def entries(self) -> list[dict]:
        return [] if self.result is None else _entries(self.result)

    def show_result(self, result: dict, view, colours: dict, note: str = "", done: list | None = None) -> None:
        """Draw a callquality.compare result with `view` (ViewSettings) and `colours` (as RecordingCanvas takes
        them); `done`: each entry's recording_window.whole_analysis with that view, when worked out already.
        Raises ValueError if the view can't work for this sound."""
        self.result, self.colours = result, dict(colours)
        fs = result["rate_hz"]
        for i, (entry, canvas, title) in enumerate(zip(self.entries(), self.canvases, self.titles)):
            canvas.colours = dict(colours)
            canvas.note = note
            canvas.set_audio(entry["audio"], fs, [])
            canvas.set_view(view, done[i] if done is not None else None)
            title.setText(entry["label"] if entry is result["original"] else
                          f"{entry['label']}  ·  up to {format_hz(entry['bandwidth_hz'])}")
        self._fill_table()

    def share_colours(self) -> None:
        """Every version takes the original's colour range (and Unusual's normal), so equal colours mean equal
        levels across the five pictures even when the range was fitted or automatic; the shared colour bar
        shows it."""
        if self.result is None:
            return
        orig = self.canvases[0]
        shared = {k: v for k, v in self.colours.items() if k != "auto"}
        shared["range"] = tuple(orig.view.shown_levels)
        if orig.mode == UNUSUAL and orig.store is not None and orig.store.normal_rows() is not None:
            shared["normal"] = (orig.store.grid.freqs, orig.store.normal_rows())
        for canvas in self.canvases[1:]:
            canvas.set_colors(shared)
        scale = orig.view.bar                   # the original's (hidden) bar holds the scale as drawn
        self.bar.set_scale(orig.mode, *scale.levels, scale.gradient.lut, scale.getAxis("right").labelText)
        self.bar_view.show()

    def _fill_table(self) -> None:
        rows = self.entries()
        self.table.setRowCount(len(rows))
        for r, e in enumerate(rows):
            if "codec" in e:
                rate = f"{e['target_kbps']:g} → {e['achieved_kbps']:.1f} kbps"
                snr = "–" if e["snr_db"] is None else f"{e['snr_db']:.1f} dB"
            else:
                rate, snr = f"{e['kbps']:g} kbps (WAV)", "–"
            cells = (e["label"], rate, _kb(e["bytes"]), format_hz(e["bandwidth_hz"]), snr)
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, item)
        # its column of the grid widens to the whole table rather than scrolling it sideways
        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        header.resizeSections(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumWidth(header.length() + 2 * self.table.frameWidth())
        header.setStretchLastSection(True)


class _Worker(QObject):
    """Runs the comparison in a daemon thread; `done` brings the result or an error message (str)."""

    done = Signal(object)

    def run(self, work) -> None:
        def target() -> None:
            try:
                result = work()
            except callquality.LabError as e:
                result = str(e)
            except Exception as e:      # shown in the window rather than lost with the thread
                result = f"Couldn't compare: {type(e).__name__}: {e}"
            try:
                self.done.emit(result)
            except RuntimeError:        # the window closed meanwhile
                pass

        threading.Thread(target=target, daemon=True).start()


class CallQualityWindow(QMainWindow):
    """Compares a sound with its Opus 64/32/16 kbps and MP3 128 kbps versions (computed in the background).
    `name` titles it ("speech.wav, 2.00–6.00 s"); `tag` names its saved pictures (default: `name`)."""

    def __init__(self, x, fs: int, view, colours: dict, name: str, parent=None, tag: str | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.name, self.view_settings, self.colours = name, view, dict(colours)
        self.tag = tag or name
        self.result: dict | None = None
        self.error: str | None = None
        self.setWindowTitle(f"Call quality · {name} · Audio Lab")
        fit_screen(self, 1880, 1000)
        self.panel = ComparePanel()
        # until the comparison is done: one centred line (encoding…, or what went wrong) instead of empty plots
        state = QWidget()
        lay = QVBoxLayout(state)
        self.state_text = muted_label(ENCODING)
        self.state_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        self.close_btn.hide()
        lay.addStretch(1)
        lay.addWidget(self.state_text)
        lay.addLayout(hbox(None, self.close_btn, None))
        lay.addStretch(1)
        self.pages = QStackedWidget()
        self.pages.addWidget(state)
        self.pages.addWidget(self.panel)
        self.setCentralWidget(self.pages)
        tb = QToolBar("Call quality")
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        self.pic = QAction(theme.glyph("picture"), "Save picture", self)
        self.pic.setShortcut(QKeySequence("P"))
        self.pic.setToolTip("Save all five pictures and the table as one PNG in the pictures folder (P)")
        self.pic.triggered.connect(self.save_picture)
        self.pic.setEnabled(False)
        folder = QAction(theme.glyph("open"), "Show in folder", self)
        folder.setShortcut(QKeySequence("Ctrl+Shift+O"))
        folder.setToolTip("Open the pictures folder (Ctrl+Shift+O)")
        folder.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.PICTURES))))
        tb.addAction(self.pic)
        tb.addAction(folder)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        self.status = muted_label(wrap=False)       # (the centred line says what's going on until the result)
        tb.addWidget(self.status)
        install_keys_to_focus(self)
        self.worker = _Worker(self)
        self.worker.done.connect(self._done)
        self.worker.run(lambda: _compared(x, fs, view))

    @property
    def busy(self) -> bool:
        return self.result is None and self.error is None

    def _failed(self, message: str) -> None:
        self.error = message
        self.state_text.setText(f"<span style='color: {theme.WARN}'>{html.escape(message)}</span>")
        self.close_btn.show()

    def _done(self, result) -> None:
        if isinstance(result, str):
            self._failed(result)
            return
        result, done = result
        try:
            self.panel.show_result(result, self.view_settings, self.colours, self.name, done)
        except ValueError as e:
            self._failed(str(e))
            return
        self.result = result
        self.pages.setCurrentWidget(self.panel)
        self.panel.canvases[0].view.autoLevels.connect(lambda *_: self.panel.share_colours())
        QTimer.singleShot(0, self.panel.share_colours)
        self.pic.setEnabled(True)
        self.status.setText(f"{result['seconds']:.1f} s compared")

    def picture(self) -> QPixmap:
        """What Save picture saves: the recording's name and stretch above the five pictures and the table."""
        grid = self.panel.grab()
        title = QLabel(self.name)
        title.setObjectName("title")
        title.setStyleSheet(f"color: {theme.TEXT}; background: {theme.BG};")
        margin = self.panel.layout().contentsMargins().left()
        title.setFixedWidth(max(1, round(grid.width() / grid.devicePixelRatio()) - 2 * margin))
        title.adjustSize()
        shot = title.grab()
        dpr = grid.devicePixelRatio()
        top = round(shot.height() / shot.devicePixelRatio()) + margin
        out = QPixmap(grid.width(), grid.height() + round(top * dpr))
        out.setDevicePixelRatio(dpr)
        out.fill(QColor(theme.BG))
        p = QPainter(out)
        p.drawPixmap(QPointF(margin, margin), shot)
        p.drawPixmap(QPointF(0, top), grid)
        p.end()
        return out

    def save_picture(self) -> None:
        try:
            path = audio_io.capture_path(paths.PICTURES, f"{self.tag} call quality", ".png")
            with audio_io.removed_on_error(path):
                audio_io.save_image(self.picture(), path)
        except OSError as e:
            self.status.setText(save_failed("the picture", e))
            return
        self.status.setText(f"Saved {path.name}")


def stretch(canvas) -> tuple[float, float, bool]:
    """(start s, end s, whole) a RecordingCanvas's comparison uses: its selection, or the whole recording when
    nothing shorter is selected or the selection is under callquality.MIN_SECONDS."""
    a, b = canvas.sel
    whole = b - a < callquality.MIN_SECONDS or (a <= 0 and b >= canvas.duration)
    return (0.0, canvas.duration, True) if whole else (a, b, False)


def open_from(rec) -> CallQualityWindow:
    """From a RecordingWindow: its stretch (see `stretch`), with its view and colours."""
    canvas = rec.canvas
    a, b, whole = stretch(canvas)
    x = canvas.x[int(a * canvas.fs):int(b * canvas.fs)]
    colours = rec.controls.colour_state()
    if canvas.baseline is not None:             # Changes: the same baseline, counted from the stretch's start
        t0, t1 = canvas.baseline[0] - a, canvas.baseline[1] - a
        if t0 >= 0 and t1 <= b - a:
            colours["baseline"] = (t0, t1)
    span = "whole recording" if whole else f"{a:.2f}–{b:.2f} s"
    tag = rec.path.stem if whole else f"{rec.path.stem} {a:.0f}-{b:.0f} s"     # saved as "speech 2-6 s call quality"
    win = CallQualityWindow(x, canvas.fs, rec.controls.view_settings(), colours, f"{rec.path.name}, {span}",
                            tag=tag)
    win.show()
    return win
