"""The recording window's Doppler page: runs doppler.py on a worker thread and draws its answer on the picture:
the tracked points (white dots), the fitted pass (green curves, one per harmonic), when it was closest (a dashed
line) and the chosen box (dashed)."""

from __future__ import annotations

import html
import tempfile
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton, QVBoxLayout, QWidget

from . import audio_io, doppler, paths, theme
from .dsp import format_hz, note_name
from .inspector import info_tip, primary_button
from .sounds_gui import Background
from .widgets import hbox

OVERLAY_Z = 9                   # above the picture, below the blue selection (10)
CURVE_POINTS = 600              # samples along each fitted curve


class BoxPicker(pg.GraphicsObject):
    """Lies over the picture while choosing a line: a left-drag draws a time × pitch box; when the button is
    let go, `picked(t0, t1, f_lo, f_hi)` gets it in seconds and Hz."""

    def __init__(self, view, picked):
        super().__init__()
        self.view, self.picked = view, picked
        self.vb = view.gram.vb
        self.setParentItem(self.vb)
        self.setZValue(1e6)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._rect: QRectF | None = None
        self.vb.sigResized.connect(self.prepareGeometryChange)

    def boundingRect(self) -> QRectF:
        return self.vb.boundingRect()

    def paint(self, p, *args) -> None:
        if self._rect is not None:
            p.setPen(pg.mkPen(theme.WARN, width=1.5, style=Qt.PenStyle.DashLine))
            p.drawRect(self._rect)

    def mouseClickEvent(self, ev) -> None:
        ev.accept()                 # while choosing, clicks don't reach the picture

    def mouseDragEvent(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        a, b = ev.buttonDownPos(), ev.pos()
        self._rect = QRectF(a, b).normalized()
        self.update()
        if ev.isFinish() and self.view.grid is not None:
            pa, pb = self.vb.mapToView(a), self.vb.mapToView(b)
            t0, t1 = sorted((pa.x(), pb.x()))
            y0, y1 = sorted((pa.y(), pb.y()))
            box = (t0, t1, float(self.view.grid.from_y(y0)), float(self.view.grid.from_y(y1)))
            QTimer.singleShot(0, lambda: self.picked(*box))     # this item goes away; not inside its own event


class DopplerCard(QWidget):
    """Speed and closest distance of something passing the microphone, from the drop in its pitch.
    `summaryChanged` brings a few words for the Tools list ("55 mph", "Line found", "No clear pass", "" when
    cleared)."""

    summaryChanged = Signal(str)

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.rec = window                   # the RecordingWindow: its canvas (sound, picture) and controls
        self.canvas = window.canvas
        self.box: tuple[float, float, float, float] | None = None      # chosen (t0, t1, f_lo, f_hi); None = auto
        self.track: doppler.Track | None = None
        self.fit: doppler.PassFit | None = None
        self.dd: doppler.DeDoppler | None = None
        self.busy = False
        self.windows: list = []             # steadied recordings opened from here
        self.picker: BoxPicker | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.select_btn = QPushButton("Select line")
        self.select_btn.setCheckable(True)
        self.select_btn.setToolTip("Turn on, then drag a box around the line on the picture: across the whole "
                                   "pitch drop, from just below the line to just above it")
        self.select_btn.toggled.connect(self._choosing)
        self.auto_btn = QPushButton("Auto-detect")
        self.auto_btn.clicked.connect(self.auto_detect)
        lay.addLayout(hbox(self.select_btn, self.auto_btn, info_tip(
            "A car, train or siren going past sounds higher as it comes and lower as it goes. Pick its line, or "
            "let Auto-detect find the strongest one; Fit works out how fast it went and how close it came.")))
        self.siren = QCheckBox("Siren mode")
        self.siren.setToolTip("For a wailing siren: each wail tops out at the same pitch, so the tops are the "
                              "reference and the siren's own sweep isn't counted as Doppler")
        self.harmonics = QCheckBox("Use harmonics")
        self.harmonics.setChecked(True)
        self.harmonics.setToolTip("Also follow the line's multiples (2×, 3×… its pitch) and fit them together, for "
                                  "steadier numbers")
        lay.addLayout(hbox(self.siren, self.harmonics, None))
        self.fit_btn = primary_button("Fit")
        self.fit_btn.clicked.connect(lambda: self.stop() if self.busy else self.fit_pass())
        lay.addWidget(self.fit_btn)
        self.result = QLabel()
        self.result.setTextFormat(Qt.TextFormat.RichText)
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.result)
        self.dedop_btn = QPushButton("De-Doppler")
        self.dedop_btn.setToolTip("Undo the pitch slide: warp time along the fitted pass so the source's tones "
                                  "become steady lines, then average them")
        self.dedop_btn.clicked.connect(self.de_doppler)
        lay.addLayout(hbox(self.dedop_btn, None))
        self.open_btn = QPushButton("Open steadied")
        self.open_btn.setToolTip("Open the steadied sound in a new recording window")
        self.open_btn.clicked.connect(self.open_steadied)
        self.save_btn = QPushButton("Save WAV")
        self.save_btn.setToolTip("Save the steadied sound as a new WAV in the recordings folder (never overwrites)")
        self.save_btn.clicked.connect(self.save_wav)
        lay.addLayout(hbox(self.open_btn, self.save_btn, None))

        self.worker = Background(self)
        self.worker.done.connect(self._done)
        gram = self.canvas.view.gram
        self.points = pg.ScatterPlotItem(size=4, pen=pg.mkPen(None), brush=pg.mkBrush(255, 255, 255, 170))
        self.box_item = pg.PlotCurveItem(pen=pg.mkPen(theme.WARN, width=1.2, style=Qt.PenStyle.DashLine))
        self.closest = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.GOOD, width=1.2, style=Qt.PenStyle.DashLine))
        self.curves: list[pg.PlotCurveItem] = []
        for item in (self.box_item, self.points, self.closest):
            item.setZValue(OVERLAY_Z)
            gram.addItem(item, ignoreBounds=True)
        window.controls.analysisChanged.connect(self.redraw)        # after the window's own re-analysis
        window.channel.currentIndexChanged.connect(lambda _: self.clear())
        self.canvas.selectionChanged.connect(lambda *_: self._show_auto())
        self._show_auto()
        self.clear()

    # ---- actions ------------------------------------------------------------------------------------
    def auto_detect(self) -> None:
        self.select_btn.setChecked(False)
        self.box = None
        self._run("track")

    def fit_pass(self) -> None:
        self.select_btn.setChecked(False)
        self._run("fit")

    def de_doppler(self) -> None:
        self.select_btn.setChecked(False)
        self._run("dedoppler")

    def stop(self) -> None:
        """Stop the work in progress (its answer is dropped) and go back to what was shown before."""
        self.worker.cancel()
        self._set_busy(False)
        self._show_state()

    def clear(self) -> None:
        self.select_btn.setChecked(False)
        self.worker.cancel()                # a job still running answers for the old sound (or channel)
        self._set_busy(False)
        self.box = self.track = self.fit = self.dd = None
        self.redraw()
        self._show_state()
        self.summaryChanged.emit("")

    def result_text(self) -> str:
        return self.result.text()

    def _show_state(self) -> None:
        """The result line for what's found so far."""
        if self.track is None:
            self._say(f"<span style='color: {theme.MUTED}'>No line yet: Select line and drag a box around it, or "
                      f"Auto-detect.</span>")
        else:
            self._say(*self._describe())
        self._show_steadied()

    def _stretch(self) -> tuple[float, float] | None:
        """The selection, when a stretch is selected (Auto-detect looks only there); None: the whole recording."""
        a, b = self.canvas.sel
        return None if a <= 0 and b >= self.canvas.duration else (a, b)

    def _show_auto(self) -> None:
        inside = self._stretch() is not None
        self.auto_btn.setText("Auto-detect in the selection" if inside else "Auto-detect")
        self.auto_btn.setToolTip("Find the strongest continuous line in the " +
                                 ("selection" if inside else "whole recording"))

    # ---- choosing a box -------------------------------------------------------------------------------
    def _choosing(self, on: bool) -> None:
        if on and self.picker is None and self.canvas.view.grid is not None:
            self.picker = BoxPicker(self.canvas.view, self._picked)
            self._say(f"<span style='color: {theme.ACCENT}'>Drag a box around the line on the picture.</span>")
        elif not on and self.picker is not None:
            scene = self.picker.scene()
            if scene is not None:
                scene.removeItem(self.picker)
            self.picker = None

    def _picked(self, t0: float, t1: float, f_lo: float, f_hi: float) -> None:
        self.select_btn.setChecked(False)
        if t1 - t0 < 1.0 or f_hi < f_lo * 1.02:
            self._say(f"<span style='color: {theme.WARN}'>That box is too small: make it at least a second wide "
                      f"and a little taller than the line.</span>")
            return
        self.box = (t0, t1, f_lo, f_hi)
        self.track = self.fit = self.dd = None
        self.redraw()
        self._run("track")

    # ---- the work ------------------------------------------------------------------------------------
    def _band(self) -> tuple[float, float]:
        """Where auto-detect looks: the usual band within what the picture shows."""
        view = self.rec.controls.view_settings()
        top = 0.45 * self.canvas.fs
        lo, hi = max(doppler.DEFAULT_FMIN, view.fmin), min(doppler.DEFAULT_FMAX, view.fmax, top)
        if hi < lo * 1.2:
            lo, hi = view.fmin, min(view.fmax, top)
        return lo, hi

    def _run(self, what: str) -> None:
        if not len(self.canvas.x):
            return
        x, fs, box = self.canvas.x, self.canvas.fs, self.box
        start, end = self._stretch() or (None, None)        # no box: the selection (or the whole recording)
        siren, harmonics = self.siren.isChecked(), self.harmonics.isChecked()
        lo, hi = self._band()

        def work():
            try:
                tr = doppler.track(x, fs, box, start=start, end=end, fmin=lo, fmax=hi, harmonics=harmonics,
                                   siren=siren)
                fit = doppler.fit_pass(tr) if what != "track" else None
                dd = doppler.dedoppler(x, fs, fit, tr) if what == "dedoppler" else None
                return {"track": tr, "fit": fit, "dd": dd}
            except doppler.DopplerError as e:
                return str(e)
            except Exception as e:      # reported on the page rather than lost with the thread
                return f"Couldn't work out the pass: {type(e).__name__}: {e}"

        self._set_busy(True)
        doing = {"track": "Following the line…", "fit": "Fitting the pass…",
                 "dedoppler": "Fitting the pass and steadying it…"}[what]
        self._say(f"<span style='color: {theme.MUTED}'>{doing}</span>")
        self.worker.run(work)

    def _done(self, result) -> None:
        if not self.busy:                   # cleared or stopped while its answer was on the way
            return
        self._set_busy(False)
        if isinstance(result, str):
            self._say(f"<span style='color: {theme.WARN}'>{html.escape(result)}</span>")
            return
        self.track, self.fit, self.dd = result["track"], result["fit"], result["dd"]
        self.redraw()
        self._show_state()
        self.summaryChanged.emit("Line found" if self.fit is None else
                                 f"{self.fit.speed_m_s * doppler.MPH:.0f} mph" if self._clear() else "No clear pass")

    def _set_busy(self, busy: bool) -> None:
        """While working, Fit becomes Stop and the other buttons wait."""
        self.busy = busy
        for b in (self.select_btn, self.auto_btn, self.dedop_btn, self.open_btn, self.save_btn):
            b.setEnabled(not busy)
        self.fit_btn.setText("Stop" if busy else "Fit")
        self.fit_btn.setIcon(theme.glyph("stop") if busy else QIcon())
        self.fit_btn.setToolTip("Stop the work in progress" if busy else
                                "Fit a steady-speed, straight-line pass to the line: its own pitch, speed, closest "
                                "distance and when it was closest")
        self.fit_btn.setObjectName("danger" if busy else "primary")
        self.fit_btn.style().unpolish(self.fit_btn)
        self.fit_btn.style().polish(self.fit_btn)

    def _clear(self) -> bool:
        """Whether the fit shows a real pass (clearly audible, and not a poor fit)."""
        return self.fit is not None and self.fit.clearly_audible and self.fit.quality != "poor"

    # ---- drawing and words ----------------------------------------------------------------------------
    def redraw(self) -> None:
        """Place the overlay on the picture (again after a new analysis: the frequency axis may have changed)."""
        grid = self.canvas.view.grid
        gram = self.canvas.view.gram
        if grid is None or self.box is None:
            self.box_item.setData([], [])
        else:
            t0, t1, f0, f1 = self.box
            self.box_item.setData([t0, t1, t1, t0, t0], grid.to_y(np.array([f0, f0, f1, f1, f0])))
        if grid is None or self.track is None:
            self.points.setData([], [])
        else:
            self.points.setData(x=self.track.t, y=grid.to_y(self.track.f))
        clear = grid is not None and self._clear()     # no curves for a pass that isn't there
        want = list(self.fit.harmonics) if clear else []
        while len(self.curves) > len(want):
            gram.removeItem(self.curves.pop())
        while len(self.curves) < len(want):
            c = pg.PlotCurveItem(pen=pg.mkPen(theme.GOOD, width=1.6))
            c.setZValue(OVERLAY_Z)
            gram.addItem(c, ignoreBounds=True)
            self.curves.append(c)
        if want:
            t = np.linspace(*self.fit.span, CURVE_POINTS)
            for item, k in zip(self.curves, want):
                item.setData(t, grid.to_y(self.fit.curve(t, k)))
            self.closest.setValue(self.fit.closest_heard_s)
        self.closest.setVisible(bool(want))

    def _describe(self) -> tuple[str, str]:
        """(the result as rich text, the details behind it for its tooltip)."""
        tr, fit = self.track, self.fit
        found = (f"Followed a line from {tr.t.min():.1f} to {tr.t.max():.1f} s, "
                 f"{format_hz(float(tr.ridge_f.min()))} – {format_hz(float(tr.ridge_f.max()))} (white dots)")
        if len(tr.harmonics) > 1:
            found += f", with harmonics {', '.join(f'{k}×' for k in tr.harmonics)}"
        if fit is None:
            return f"{found}. Press Fit to work out the pass.", ""
        v, d = fit.speed_m_s, fit.distance_m
        numbers = (f"{v * doppler.MPH:.0f} mph ({v * doppler.KMH:.0f} km/h) · closest {d * doppler.FT:,.0f} ft "
                   f"({d:,.0f} m) at {fit.closest_heard_s:.1f} s")
        quality = {"good": "good fit", "rough": "rough fit", "poor": "poor fit"}[fit.quality]
        audible = "clearly audible" if fit.clearly_audible else "not clearly audible"
        own = (f"Wail tops at {format_hz(fit.f0_hz)}" if fit.siren else
               f"Own pitch {format_hz(fit.f0_hz)} ({note_name(fit.f0_hz)})")
        heard = f"{format_hz(fit.f0_hz * fit.c / (fit.c - v))} → {format_hz(fit.f0_hz * fit.c / (fit.c + v))}"
        if self._clear():
            colour = theme.GOOD if fit.quality == "good" else theme.WARN
            head = (f"<span style='color: {colour}'><b>{v * doppler.MPH:.0f} mph</b> ({v * doppler.KMH:.0f} km/h) · "
                    f"closest <b>{d * doppler.FT:,.0f} ft</b> ({d:,.0f} m) at {fit.closest_heard_s:.1f} s</span>")
            parts = [head, html.escape(f"{own} · heard {heard} · {quality}")]
            drawn = "green: the fitted pass; dashed: when it was closest"
        else:                               # numbers for nothing would mislead: they go to the tooltip
            why = "Not clearly audible" if not fit.clearly_audible else "Poor fit"
            parts = [f"<span style='color: {theme.WARN}'><b>No clear pass found</b></span>",
                     html.escape(f"{why}: point here for the best guess")]
            drawn = f"best guess: {numbers}"
        tip = (f"<p>{html.escape(fit.sentence())}</p><p>{html.escape(found)}; {html.escape(drawn)}; {audible}, "
               f"{quality}; sound at {fit.c:.0f} m/s.</p>")
        if self.dd is not None:
            line, more = self._steadied(fit, self.dd)
            parts.append(html.escape(line, quote=False))
            tip += f"<p>{html.escape(more)}</p>"
        return "<br>".join(parts), tip

    @staticmethod
    def _steadied(fit: doppler.PassFit, dd: doppler.DeDoppler) -> tuple[str, str]:
        """(De-Doppler's one line, the details behind it)."""
        lines = ", ".join(format_hz(line["hz"]) for line in dd.lines) or "none stand out"
        more = f"Steadied {len(dd.audio) / dd.fs:.1f} s. Steady lines: {lines}."
        if fit.siren:
            return ("Steadied: the Doppler slide is gone; the siren's own wail stays",
                    f"{more} A siren keeps its own wail ({format_hz(fit.wail_low_hz or 0)} – {format_hz(fit.f0_hz)} "
                    f"every {fit.wail_period_s or 0:.1f} s), so its line still sweeps.")
        if dd.spread_after_hz is None:
            before = f" It wandered {dd.spread_before_hz:.1f} Hz before." if dd.spread_before_hz is not None else ""
            return "Steadied, but its line couldn't be followed afterwards", f"{more}{before}"
        if dd.spread_before_hz is None:
            return f"Steadied: the line now wanders {dd.spread_after_hz:.1f} Hz", more
        return f"Steadied: wander {dd.spread_before_hz:.1f} → {dd.spread_after_hz:.1f} Hz", more

    def _say(self, text: str, tip: str = "") -> None:
        self.result.setText(text)
        self.result.setToolTip(tip)

    def _show_steadied(self) -> None:
        on = self.dd is not None
        self.open_btn.setVisible(on)
        self.save_btn.setVisible(on)

    # ---- the steadied sound -----------------------------------------------------------------------------
    def _write(self, folder: Path) -> Path:
        path = audio_io.capture_path(folder, f"{self.rec.path.stem} de-Doppler", ".wav")
        with audio_io.removed_on_error(path):
            audio_io.write_wav(path, self.dd.audio, self.dd.fs)
        return path

    def open_steadied(self):
        """Open the steadied sound in a new recording window (from a temporary file, deleted when the window
        goes: it has read the whole file by then); returns the window (None if it couldn't open: the window's
        toolbar says why)."""
        if self.dd is None:
            return None
        from .recording_window import RecordingWindow, save_failed  # here: that module builds this card
        try:
            path = self._write(Path(tempfile.gettempdir()) / "audiolab-dedoppler")
        except OSError as e:
            self.rec.say(save_failed("the steadied sound", e))
            return None
        try:
            win = RecordingWindow(path, self.rec.controls.view_settings(), self.rec.controls.colour_state())
        except Exception as e:
            path.unlink(missing_ok=True)
            self.rec.say(f"Couldn't open the steadied sound: {e}")
            return None
        win.show()
        self.windows.append(win)
        win.destroyed.connect(lambda *_: self.windows.remove(win) if win in self.windows else None)
        win.destroyed.connect(lambda *_: path.unlink(missing_ok=True))
        return win

    def save_wav(self) -> Path | None:
        """Save the steadied sound as a new WAV in the recordings folder (never overwrites); returns its path (None
        if it couldn't: the window's toolbar says why)."""
        if self.dd is None:
            return None
        from .recording_window import save_failed       # here: that module builds this card
        try:
            path = self._write(paths.RECORDINGS)
        except OSError as e:
            self.rec.say(save_failed("the steadied sound", e))
            return None
        self.rec.say(f"Saved {path.name}")
        return path
