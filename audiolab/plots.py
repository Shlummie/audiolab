"""The spectrogram view: the picture (time → right, frequency ↑), a colour bar and the spectrum panel
sharing its frequency axis, plus overlays: expected-tone bands, time markers, shaded spans, lanes of
recognised sounds, a selection and a crosshair. A recording's picture is drawn at the screen's pixel size
from a `ColumnStore` (spectrogram.py); the live one comes from live_picture.py.

Each colour mode has a fixed range that changes only when the user changes it (or Auto range follows the
peak). The colour bar is a ruler like the frequency and time rulers (`ColorBar`, `FreqAxis`, `TimeAxis`).
The spectrum panel always shows absolute level.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import time
from dataclasses import dataclass, replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLineF, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QRegion
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsView, QWidget
from pyqtgraph.graphicsItems.ScatterPlotItem import renderSymbol

from . import theme
from .colour_modes import auto_target, ease
from .display import FRITURE, FRITURE_DB, Display, level_offsets
from .dsp import (ABSOLUTE, AUTO_RECENT_S, CHANGES, DEFAULT_RANGES, EVEN, MEANINGS, MEL, SPAN_DEFAULT_S, SPAN_MAX_S,
                  SPAN_MIN_S, TONES, UNUSUAL, FreqGrid, Resampler, format_axis_hz, format_hz, format_span,
                  note_name)
from .hover_popup import MINUS, HoverPopup, time_text, value_text
from .live_picture import Geometry, LivePicture, RingImageItem, rgb_table
from .spectrogram import QUANT, ColumnStore, fit_range, quantize, render, value_of
from .spectrum_panel import LATEST, AutoScale
from .spectrum_panel import title as spectrum_title

HOVER_HINT = ("Point at the graphs to read pitch and level  ·  drag across the picture to select a stretch  ·  "
              "scroll to zoom, right-drag to move  ·  drag the frequency ruler to stretch it  ·  drag or scroll "
              "the colour bar to change the colours  ·  double-click to select all and reset")
LIVE_HOVER_HINT = ("Point at the graphs to read pitch and level  ·  drag either ruler to stretch it  ·  scroll to "
                   "zoom pitch, drag to move  ·  Ctrl+scroll or + / − for seconds  ·  drag or scroll the colour "
                   "bar to change the colours  ·  double-click to reset")
_MINOR = -1.0                   # tick level tag: unlabelled
_UNITS = {ABSOLUTE: "level (dB/Hz)", TONES: "above nearby pitches (dB)", CHANGES: "vs baseline (dB)",
          UNUSUAL: "above normal (dB)"}
_BAR_TITLES = {ABSOLUTE: "LEVEL", TONES: "TONES", CHANGES: "CHANGES", UNUSUAL: "UNUSUAL"}
BAR_END = 0.15                 # the colour bar's top and bottom this share of its height stretch one end
RANGE_LIMITS_DB = (-250.0, 100.0)     # colour ranges stay inside this (the range boxes' limits)
NO_BASELINE = "Set a baseline first"
NO_NORMAL = "No normal yet: leave the Room monitor on for a few minutes"    # Unusual without a normal level
NO_NORMAL_PAUSED = "No normal yet: resume the Room monitor so it can learn one"    # …while the monitor is paused
AUTO_LUT_EVERY_S = 0.25        # Auto range: the colour table (a whole-picture recolour) changes at most this often
LABEL_GAP_PX, MINOR_GAP_PX = 16, 4    # least room between frequency labels / unlabelled ticks
SOUND_LANE = 0.045             # each lane of recognised sounds: this much of the picture's height, from the top
SOUND_LABEL_PAD_PX = 4         # …or, if more, its label's height plus this
SELECTION_DIM = 0.45           # recordings: plot black at this opacity over the picture outside the selection
OVERLAY_SHARE = 0.6            # a pinned overlay (the readout plate) is at most this share of the picture's width
MARK_GAP_PX = 4                # marker labels: from the lanes or the plate above them, and between their rows
LABEL_CHIP_ALPHA = 0.9         # sound-lane labels sit on plot black this opaque (the readout plate's glass)
FRAME_S = 0.03                 # redraw at most about 30 times a second; changes in between are drawn together
UNLIMITED_PX = 16777215        # Qt's QWIDGETSIZE_MAX: no largest size
CMRMAP_BYTES = (theme.cmrmap(256) * 255).astype(np.ubyte)     # Friture's 8-bit colours (cut, not rounded, like it)
_PALETTE_BYTES: dict[str, np.ndarray] = {}                     # inferno, viridis: sampled once


def palette_bytes(palette: str = FRITURE) -> np.ndarray:
    """(256, 3) 8-bit colours of a sequential palette: "friture" (Friture's own CMRmap, a modified CMRmap,
    not matplotlib's) or pyqtgraph's bundled "inferno"/"viridis", sampled at 256 even steps."""
    if palette == FRITURE:
        return CMRMAP_BYTES
    table = _PALETTE_BYTES.get(palette)
    if table is None:
        table = pg.colormap.get(palette).map(np.linspace(0.0, 1.0, 256), mode="byte")[:, :3].astype(np.ubyte)
        _PALETTE_BYTES[palette] = table
    return table


def level_unit(display: Display | None = None) -> str:
    """The unit of absolute levels under `display` (range boxes, messages): "dB/Hz" (dB per hertz re a
    full-scale sine) or Friture's "PSD (dB)"."""
    return "PSD (dB)" if display is not None and display.units == FRITURE_DB else "dB/Hz"


def level_label(display: Display | None = None) -> str:
    """Axis label for absolute levels: "level (dB/Hz)", "PSD (dB)", plus ", A-weighted" when it is on."""
    weighted = ", A-weighted" if display is not None and display.a_weight else ""
    if display is not None and display.units == FRITURE_DB:
        return f"PSD (dB{weighted})"
    return f"level (dB/Hz{weighted})"


def display_note(display: Display | None, mode: int) -> str:
    """What the active display options add to "colour = …" in the picture's title, e.g.
    "  ·  A-weighted  ·  PSD (dB)  ·  cleaned"."""
    if display is None:
        return ""
    words = []
    if mode == ABSOLUTE:
        words = [w for on, w in ((display.a_weight, "A-weighted"), (display.units == FRITURE_DB, "PSD (dB)")) if on]
    if display.clean:
        words.append("cleaned")
    if display.hide_insignificant:
        words.append("insignificant hidden")
    return "".join(f"  ·  {w}" for w in words)


def _label_text(text: str) -> str:
    """InfiniteLine labels are format strings; keep braces literal."""
    return text.replace("{", "{{").replace("}", "}}")


def color_table(mode: int, lo: float, hi: float, palette: str = FRITURE) -> np.ndarray:
    """(256, 4) colours for the picture's indices: 0 = transparent, then values lo…hi across the map.
    Absolute, Tones and Unusual use `palette` (default Friture's CMRmap), looked up the way Friture does (the
    value's share of the range, cut to one of 256 colours); Changes keeps its diverging map whatever the
    palette: blue (quieter) through dark to red (louder)."""
    q_lo, step = QUANT[mode]
    frac = np.clip((q_lo + np.arange(256) * step - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    if mode == CHANGES:
        pos, colors = zip(*theme.CHANGES_STOPS)
        rgb = pg.ColorMap(np.array(pos), np.array(colors, np.ubyte)).map(frac, mode="byte")[:, :3]
    else:
        rgb = palette_bytes(palette)[(frac * 255).astype(int)]
    rgba = np.empty((256, 4), np.ubyte)
    rgba[:, :3], rgba[:, 3] = rgb, 255
    if mode == UNUSUAL:                     # at or below normal is black whatever the palette
        rgba[(q_lo + np.arange(256) * step) <= 0.0, :3] = 0
    rgba[0] = (0, 0, 0, 0)
    return rgba


def nice_steps(span: float, size_px: float, minutes: bool) -> float:
    """Tick step giving roughly 8-12 labels (fewer when the axis is short): 1-2-5 steps, plus 15 s
    and 30 s once labels read m:ss."""
    want = max(3.0, min(11.0, size_px / 75 + 1))           # labels, counting both ends
    cands = [m * 10 ** e for e in range(-2, 4) for m in (1, 2, 5)]
    if minutes:
        cands += [15.0, 30.0, 60.0, 120.0]

    def labels(step: float) -> int:
        return math.floor(span / step + 1e-9) + 1

    return min(sorted(set(cands)), key=lambda s: (abs(labels(s) - want) + (1.5 if labels(s) > 12 else 0), s))


def _axis_hz(freq: float, decimals: int) -> str:
    """`format_axis_hz`, with `decimals` decimals in Hz where its usual precision (whole Hz from 10 Hz,
    10 Hz steps in kHz) is coarser: ticks that close apart read apart. Trailing zeros dropped."""
    if freq >= 1000:
        if decimals < 0:
            return format_axis_hz(freq)
        return f"{freq / 1000:.{decimals + 3}f}".rstrip("0").rstrip(".") + "k"
    if decimals <= (0 if freq >= 10 else 1):
        return format_axis_hz(freq)
    return f"{freq:.{decimals}f}".rstrip("0").rstrip(".")


class FreqAxis(pg.AxisItem):
    """Frequency axis in Hz/kHz: labelled 1-2-5 ticks (on a Mel axis from 100 Hz up, where the lowest
    octaves crowd together), unlabelled minor ticks, and on log and even axes the lowest frequency (the
    floor) labelled at the bottom. Coordinates follow the grid: log10(Hz), mel or Hz.

    The ruler stretches the frequency view like the time ruler sets the span: drag it and the grabbed
    frequency stays under the pointer while the bottom edge stays put. Dragging down squeezes more in,
    dragging up stretches. Double-click resets; a plain click emits the view's `freqRulerClicked`."""

    def __init__(self, view: SpectroView | None = None):
        super().__init__("left")
        self.view = view
        self.freq_grid: FreqGrid | None = None              # (pyqtgraph's AxisItem owns `grid`)
        self.enableAutoSIPrefix(False)
        self.setStyle(hideOverlappingLabels=False)          # the floor label sits on the bottom edge
        self._grab: tuple[float, float] | None = None       # (bottom edge, grabbed frequency)
        if view is not None:
            self.setCursor(Qt.CursorShape.SizeVerCursor)
            self.setToolTip("Frequency ruler: drag to stretch or squeeze the view, double-click to reset. "
                            "Click for the frequency settings.")

    def set_scale(self, grid: FreqGrid) -> None:
        self.freq_grid = grid
        self.picture = None
        self.update()

    def majors(self, lo_y: float, hi_y: float, size: float) -> tuple[list[float], list[float]]:
        """(labelled, unlabelled) tick positions in plot coordinates for a visible range."""
        g = self.freq_grid
        if g is None:
            return [], []
        if g.scale == EVEN:
            step = nice_steps(hi_y - lo_y, size * 0.9, False)
            labelled = list(np.arange(math.ceil(lo_y / step) * step, hi_y + step * 1e-6, step))
            sub = step / (5 if str(step)[0] in "15" else 4)
            minor = [v for v in np.arange(math.ceil(lo_y / sub) * sub, hi_y, sub)
                     if min(abs(v - m) for m in labelled) > sub * 0.1] if labelled else []
        else:
            labelled, minor = self._ruler_ticks(g, lo_y, hi_y, size)
        if g.scale != MEL:
            fy = float(g.to_y(g.lo))
            if lo_y - 1e-9 <= fy <= hi_y:
                px = size / max(hi_y - lo_y, 1e-12)
                labelled = [v for v in labelled if abs(v - fy) * px >= 24] + [fy]
        return sorted(labelled), minor

    @staticmethod
    def _ruler_ticks(g: FreqGrid, lo_y: float, hi_y: float, size: float) -> tuple[list[float], list[float]]:
        """Log and Mel axes: 1-2-5 labels (decades first, then the 5s, then the 2s, wherever they fit)
        and unlabelled ticks at the other multiples; even steps once zoomed in too far for three labels."""
        px = size / max(hi_y - lo_y, 1e-12)                 # pixels per plot unit
        lo, hi = float(g.from_y(lo_y)), float(g.from_y(hi_y))
        decades = range(math.floor(math.log10(max(lo, 1e-9))), math.ceil(math.log10(max(hi, 1e-9))) + 1)
        least = 100.0 if g.scale == MEL else 0.0

        def at(freq: float) -> float | None:
            y = float(g.to_y(freq))
            return y if lo_y - 1e-9 <= y <= hi_y + 1e-9 else None

        labelled: list[float] = []
        for m in (1, 5, 2):
            for e in decades:
                y = at(m * 10.0 ** e) if m * 10.0 ** e >= least else None
                if y is not None and all(abs(y - v) * px >= LABEL_GAP_PX for v in labelled):
                    labelled.append(y)
        if len(labelled) < 3:                               # zoomed in: even steps
            step = nice_steps(hi - lo, size * 0.9, False)
            return [float(g.to_y(f)) for f in np.arange(math.ceil(lo / step) * step, hi + step * 1e-6, step)
                    if f > 0], []
        minor: list[float] = []
        for e in decades:
            for m in range(1, 10):
                y = at(m * 10.0 ** e)
                if y is not None and all(abs(y - v) * px >= MINOR_GAP_PX for v in labelled + minor):
                    minor.append(y)
        return labelled, minor

    def label_length(self) -> float:
        """The length (logical pixels) pyqtgraph lays the labels out over, the `size` it gives `tickValues`:
        AxisItem.generateDrawSpecs measures from 1 px above the axis to 1 px below it, so its height + 2.
        The grid lines use it too, so they sit at the labelled ticks (screen scaling doesn't change it)."""
        return self.size().height() + 2.0

    def tickValues(self, minVal, maxVal, size):
        major, minor = self.majors(minVal, maxVal, size)
        return [(1.0, major), (_MINOR, minor)]

    def tickStrings(self, values, scale, spacing):
        if spacing == _MINOR or self.freq_grid is None:
            return []
        hz = [round(float(self.freq_grid.from_y(v)), 6) for v in values]
        gaps = np.diff(np.sort(hz))
        gaps = gaps[gaps > 0]
        if not len(gaps):
            return [format_axis_hz(f) for f in hz]
        # zoomed in, ticks can be closer than the labels' usual precision: enough decimals to tell them apart
        decimals = -math.floor(math.log10(float(gaps.min())) + 1e-9)
        return [_axis_hz(f, decimals) for f in hz]

    def generateDrawSpecs(self, p):
        """Labels at the very top or bottom (the floor) are nudged inside the axis, so they never reach
        into the time ruler's labels below or the heading above."""
        specs = super().generateDrawSpecs(p)
        if specs is None:
            return specs
        axis, ticks, texts = specs
        h = self.size().height()
        moved = []
        for rect, flags, text in texts:
            r = QRectF(rect)
            if r.bottom() > h:
                r.moveBottom(h)
            if r.top() < 0:
                r.moveTop(0)
            moved.append((r, flags, text))
        return axis, ticks, moved

    # ---- the ruler stretches the frequency view --------------------------------------------------
    def _fraction(self, scene_y: float) -> float:
        """Height above the picture's bottom edge, 0…1."""
        r = self.linkedView().sceneBoundingRect()
        return (r.bottom() - scene_y) / max(1.0, r.height())

    def mouseDragEvent(self, ev):
        if self.view is None or self.view.grid is None or ev.button() != Qt.MouseButton.LeftButton:
            return super().mouseDragEvent(ev)
        ev.accept()
        if ev.isStart():
            y0, y1 = (float(v) for v in self.linkedView().viewRange()[1])
            v0 = min(0.98, max(0.02, self._fraction(ev.buttonDownScenePos().y())))
            self._grab = (y0, y0 + v0 * (y1 - y0))
        if self._grab is None:
            return
        y0, grabbed = self._grab
        v = min(0.98, max(0.02, self._fraction(ev.scenePos().y())))
        self.view.set_freq_view(y0, y0 + (grabbed - y0) / v)   # the grabbed frequency at height v
        if ev.isFinish():
            self._grab = None

    def mouseClickEvent(self, ev):
        if self.view is not None and ev.double():
            self.view.reset_freq_zoom()
            ev.accept()
            return
        if self.view is not None and ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            self.view.freqRulerClicked.emit()
            return
        super().mouseClickEvent(ev)


class TimeAxis(pg.AxisItem):
    """Seconds (m:ss beyond a minute). Live: values are negative ("seconds ago"), 0 reads "now", the
    ruler sets the span shown, and a plain click emits the view's `timeRulerClicked`."""

    def __init__(self, live: bool, view: SpectroView | None = None):
        super().__init__("bottom")
        self.live = live
        self.view = view
        self.enableAutoSIPrefix(False)
        self.setStyle(hideOverlappingLabels=False)          # keep "now" at the right edge
        self._grab: tuple[float, float] | None = None
        if live:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
            self.setToolTip("Time ruler: drag or scroll to show more or fewer seconds, double-click to reset. "
                            "Click for the time settings.")

    def tickValues(self, minVal, maxVal, size):
        span = maxVal - minVal
        step = nice_steps(span, size, span > 60)
        start = math.ceil(minVal / step - 1e-9) * step
        return [(step, list(np.arange(start, maxVal + step * 1e-6, step)))]

    def tickStrings(self, values, scale, spacing):
        lo, hi = self.range
        minutes = hi - lo > 60
        decimals = max(0, -math.floor(math.log10(spacing) + 1e-9)) if spacing > 0 else 0
        out = []
        for v in values:
            if self.live and abs(v) < spacing * 1e-3:
                out.append("now")
                continue
            s = abs(v) if self.live else v
            if minutes:
                total = int(round(s))
                out.append(f"{total // 60}:{total % 60:02d}")
            else:
                out.append(f"{s:.{decimals}f}")
        return out

    # ---- live: the ruler sets the span ---------------------------------------------------------
    def _fraction(self, scene_x: float) -> float:
        vb = self.linkedView()
        r = vb.sceneBoundingRect()
        return (scene_x - r.left()) / max(1.0, r.width())

    def mouseDragEvent(self, ev):
        if not self.live or self.view is None:
            return super().mouseDragEvent(ev)
        if ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        if ev.isStart():
            self._grab = (self.view.span, min(0.98, self._fraction(ev.buttonDownScenePos().x())))
        if self._grab is None:
            return
        span0, u0 = self._grab
        u = self._fraction(ev.scenePos().x())
        self.view.set_span(span0 * (1 - u0) / max(1e-3, 1 - u))   # the grabbed moment stays under the pointer
        if ev.isFinish():
            self._grab = None

    def wheelEvent(self, ev):
        if not self.live or self.view is None:
            return super().wheelEvent(ev)
        self.view.zoom_span(1.25 ** (-ev.delta() / 120))
        ev.accept()

    def mouseClickEvent(self, ev):
        if self.view is not None and ev.double():
            if self.live:
                self.view.set_span(self.view.home_span())
            else:
                self.view.reset_time_zoom()
            ev.accept()
            return
        if self.live and self.view is not None and ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            self.view.timeRulerClicked.emit()
            return
        super().mouseClickEvent(ev)


class GramViewBox(pg.ViewBox):
    """The picture's view box; Ctrl+scroll changes the live span instead of zooming frequency. On a recording
    with a selection, a left-drag across the picture draws a new selection and a right-drag moves the view
    (drags on the rulers move or stretch it as before)."""

    def __init__(self, view: SpectroView):
        super().__init__()
        self.view = view

    def wheelEvent(self, ev, axis=None):
        if self.view.live and ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.view.zoom_span(1.25 ** (-ev.delta() / 120))
            ev.accept()
            return
        super().wheelEvent(ev, axis)

    def mouseDragEvent(self, ev, axis=None):
        sel = self.view.region
        if axis is not None or sel is None or not sel.isVisible():
            super().mouseDragEvent(ev, axis)
            return
        if ev.button() == Qt.MouseButton.LeftButton and ev.modifiers() == Qt.KeyboardModifier.NoModifier:
            ev.accept()
            sel.draw(self.mapSceneToView(ev.buttonDownScenePos()).x(), self.mapSceneToView(ev.scenePos()).x(),
                     ev.isFinish())
            return
        if ev.button() == Qt.MouseButton.RightButton:     # move the view, as a left-drag does elsewhere
            ev.accept()
            tr = pg.functions.invertQTransform(self.childGroup.transform())
            d = tr.map(ev.lastPos() - ev.pos()) - tr.map(QPointF(0.0, 0.0))
            on = self.state["mouseEnabled"]
            self._resetTarget()
            self.translateBy(x=d.x() if on[0] else None, y=d.y() if on[1] else None)
            self.sigRangeChangedManually.emit(on)
            return
        super().mouseDragEvent(ev, axis)


class PlainAxis(pg.AxisItem):
    def __init__(self, orientation: str):
        super().__init__(orientation)
        self.enableAutoSIPrefix(False)


class FitTitle(pg.LabelItem):
    """A plot title that never sets the plot's least width: in a plot narrower than the text it ends in "…".
    pyqtgraph's own title makes the text's width the plot's minimum, which pushes a narrow picture's spectrum
    panel off its edge. `text` stays the whole title."""

    def __init__(self, parent):
        self._full_w = 0.0              # the whole title's width: the preferred width
        self._shown = ""
        super().__init__("", size="11pt", parent=parent)

    @classmethod
    def install(cls, plot: pg.PlotItem) -> None:
        """Put one in place of `plot`'s own (hidden) title."""
        old = plot.titleLabel
        plot.layout.removeItem(old)
        old.setParentItem(None)
        if old.scene() is not None:
            old.scene().removeItem(old)
        plot.titleLabel = cls(plot)
        plot.layout.addItem(plot.titleLabel, 0, 1)
        plot.setTitle(None)

    def setText(self, text, **args) -> None:
        self._shown = text
        super().setText(text, **args)
        self._full_w = self.itemRect().width()
        self.updateMin()
        self._fit()

    def updateMin(self) -> None:
        h = self.itemRect().height()
        self.setMinimumWidth(0)
        self.setMinimumHeight(h)
        self._sizeHint = {Qt.SizeHint.MinimumSize: (0, h), Qt.SizeHint.PreferredSize: (self._full_w, h),
                          Qt.SizeHint.MaximumSize: (-1, -1), Qt.SizeHint.MinimumDescent: (0, 0)}
        self.updateGeometry()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        if ev is not None:              # (setText calls it with None)
            self._fit()

    def _fit(self) -> None:
        width = self.width()
        if width <= 0:
            return
        full = self.text
        if self._full_w > width:
            font = self.item.font()
            size = str(self.opts.get("size", ""))
            if size.endswith("pt"):
                font.setPointSizeF(float(size[:-2]))
            want = QFontMetricsF(font).elidedText(" ".join(full.split()), Qt.TextElideMode.ElideRight, width - 4)
        else:
            want = full
        if want != self._shown:
            self._shown = want
            super().setText(want)
            self.text = full
            self.updateMin()


class BarViewBox(pg.ViewBox):
    """The colour bar's box: it handles the bar's drags, scrolls and double-clicks (its axis passes
    its own on to here)."""

    def __init__(self, bar: ColorBar):
        super().__init__()
        self.bar = bar
        self._grab: tuple | None = None
        self.setCursor(Qt.CursorShape.SizeVerCursor)

    def _fraction(self, scene_y: float) -> float:
        r = self.sceneBoundingRect()
        return (r.bottom() - scene_y) / max(1.0, r.height())

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        lo, hi = self.bar.levels
        if ev.isStart():
            f0 = min(1.0, max(0.0, self._fraction(ev.buttonDownScenePos().y())))
            part = "top" if f0 > 1 - BAR_END else "bottom" if f0 < BAR_END else "slide"
            self._grab = (part, lo, hi, lo + f0 * (hi - lo))
        if self._grab is None:
            return
        part, lo0, hi0, v0 = self._grab
        f = self._fraction(ev.scenePos().y())
        if part == "slide":                     # the grabbed value stays under the pointer
            lo = v0 - f * (hi0 - lo0)
            hi = lo + (hi0 - lo0)
        elif part == "top":                     # the bottom stays put, the grabbed value follows
            lo, hi = lo0, lo0 + (v0 - lo0) / min(1.0, max(0.05, f))
        else:
            lo, hi = hi0 - (hi0 - v0) / min(1.0, max(0.05, 1 - f)), hi0
        self.bar.edit(lo, hi, slide=part == "slide")
        if ev.isFinish():
            self._grab = None

    def wheelEvent(self, ev, axis=None):
        lo, hi = self.bar.levels
        k = 1.25 ** (-ev.delta() / 120)
        f = min(1.0, max(0.0, self._fraction(ev.scenePos().y())))
        v = lo + f * (hi - lo)                  # stretch or squeeze around the value under the pointer
        self.bar.edit(v - (v - lo) * k, v + (hi - v) * k)
        ev.accept()

    def mouseClickEvent(self, ev):
        if ev.double():
            self.bar.rangeReset.emit()
        elif ev.button() == Qt.MouseButton.LeftButton:
            self.bar.clicked.emit()
        ev.accept()


class ColorBar(pg.PlotItem):
    """The picture's colour scale, labelled for the colour mode. A ruler for the colour range: drag to
    slide it, drag an end or scroll to stretch or squeeze it, double-click to reset it; a plain click
    emits `clicked`."""

    rangeEdited = Signal(float, float)
    rangeReset = Signal()
    clicked = Signal()
    LEAST_DB, MOST_DB = 5.0, 200.0

    def __init__(self):
        super().__init__(viewBox=BarViewBox(self), axisItems={"right": PlainAxis("right"),
                                                              "bottom": PlainAxis("bottom")})
        self.hideAxis("left")
        self.showAxis("right")
        self.hideButtons()
        self.setMenuEnabled(False)
        bottom = self.getAxis("bottom")
        bottom.setTicks([[], []])
        bottom.setStyle(showValues=False, tickLength=0)
        bottom.setPen(pg.mkPen(None))
        self.vb.disableAutoRange()
        self.vb.setXRange(0, 1, padding=0)
        self.gradient = pg.ImageItem()
        self.addItem(self.gradient)
        right = self.getAxis("right")
        right.setStyle(tickLength=4)
        right.setCursor(Qt.CursorShape.SizeVerCursor)
        self.levels = (0.0, 1.0)
        self.setToolTip("Colour range: drag to slide it, drag an end or scroll to stretch or squeeze it, "
                        "double-click to reset. Click for the colour settings.")

    def set_scale(self, mode: int, lo: float, hi: float, lut: np.ndarray, label: str) -> None:
        self.levels = (lo, hi)
        values = np.linspace(lo, hi, 256)
        self.gradient.setImage(quantize(values, mode)[:, None], autoLevels=False)
        self.gradient.setLookupTable(lut)
        self.gradient.setRect(QRectF(0, lo, 1, hi - lo))
        self.vb.setYRange(lo, hi, padding=0)
        self.getAxis("right").setLabel(label, color=theme.MUTED, size="9pt")

    def edit(self, lo: float, hi: float, slide: bool = False) -> None:
        """A new range from the pointer: whole dB, at least LEAST_DB and at most MOST_DB wide, inside
        RANGE_LIMITS_DB (the range boxes' limits). A slide past a limit is slid back (same width); a stretch
        (an end dragged, or the wheel) stops at the limit and leaves the other end where it is."""
        lo, hi = round(lo), round(hi)
        least, most = RANGE_LIMITS_DB
        if slide:
            if lo < least:
                lo, hi = least, least + (hi - lo)
            if hi > most:
                lo, hi = most - (hi - lo), most
        else:
            lo, hi = max(lo, least), min(hi, most)
        if hi - lo < self.LEAST_DB or hi - lo > self.MOST_DB:
            return
        if (lo, hi) != self.levels:
            self.rangeEdited.emit(float(lo), float(hi))


class Trace(pg.GraphicsObject):
    """A spectrum-panel line: one polyline through the finite (x, y) points (plot coordinates), drawn with a
    cosmetic pen the way pyqtgraph's PlotCurveItem draws it, without that item's per-frame bookkeeping.
    `double` adds a second stroke one pixel right and one up, so two 1-px strokes read as a 1.5-px line (Qt
    draws 1-px cosmetic lines on a fast path; a wider pen is far slower on a jagged slice)."""

    def __init__(self, pen: QPen, double: bool = False):
        super().__init__()
        self.pen = pen
        self.double = double
        self.antialias = bool(pg.getConfigOption("antialias"))
        self.xData: np.ndarray | None = None
        self.yData: np.ndarray | None = None
        self._poly = QPolygonF()
        self._edge: QPolygonF | None = None     # the second stroke, one pixel right and one up
        self._rect = QRectF()

    def setData(self, x, y, pixel: tuple[float, float] = (0.0, 0.0)) -> None:
        """The line's points; `pixel`: the plot units of one screen pixel (x, y), for the second stroke
        and the repainted area."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        self.prepareGeometryChange()
        self.xData, self.yData = x, y
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.all():
            x, y = x[ok], y[ok]
        px, py = abs(float(pixel[0])), abs(float(pixel[1]))
        if len(x) < 2:
            self._poly, self._edge, self._rect = QPolygonF(), None, QRectF()
        else:
            self._poly = pg.functions.arrayToQPolygonF(x, y)
            self._edge = pg.functions.arrayToQPolygonF(x + px, y + py) if self.double else None
            x0, x1, y0, y1 = float(x.min()), float(x.max()), float(y.min()), float(y.max())
            more = 1 if self.double else 0
            self._rect = QRectF(x0 - px, y0 - py, x1 - x0 + (2 + more) * px, y1 - y0 + (2 + more) * py)
        self.update()

    def clear(self) -> None:
        """No line (nothing to do when there is none: emptying a line repaints the whole graph)."""
        if self.xData is None or len(self.xData):
            self.setData([], [])

    def getData(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self.xData, self.yData

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, p: QPainter, *_args) -> None:
        if self._poly.isEmpty():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, self.antialias)
        p.setPen(self.pen)
        p.drawPolyline(self._poly)
        if self._edge is not None:
            p.drawPolyline(self._edge)


class GridLines(pg.GraphicsObject):
    """Horizontal lines at given heights (plot coordinates) across the whole view, drawn the way pyqtgraph's
    InfiniteLine draws one but all from one item: one paint call per frame instead of one per line."""

    def __init__(self):
        super().__init__()
        self.pen = pg.mkPen(theme.GRIDLINE, width=1)
        self.values: list[float] = []
        self._rect = QRectF()

    def set_values(self, values) -> None:
        self.values = [float(v) for v in values]
        self._bound()
        self.update()

    def viewRangeChanged(self) -> None:
        self._bound()

    def _bound(self) -> None:
        vb, rect = self.getViewBox(), QRectF()
        if isinstance(vb, pg.ViewBox) and self.values:
            vr, py = vb.viewRect(), vb.viewPixelSize()[1]
            lo, hi = min(self.values), max(self.values)
            rect = QRectF(vr.left(), lo - 2 * py, vr.width(), hi - lo + 4 * py)
        if rect != self._rect:
            self.prepareGeometryChange()
            self._rect = rect

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, p: QPainter, *_args) -> None:
        vb = self.getViewBox()
        if not isinstance(vb, pg.ViewBox) or not self.values:
            return
        vr = vb.viewRect()
        left, right = vr.left(), vr.right()
        p.setPen(self.pen)
        p.drawLines([QLineF(left, y, right, y) for y in self.values])


class SoundLane(pg.GraphicsObject):
    """One lane of recognised sounds: a bar for each stretch (a, b) seconds, from `lo` to `hi` of the view's
    height (shares, bottom = 0), drawn like a pen-less LinearRegionItem per stretch (overlaps still blend),
    but as one item whose bounds are worked out when the view moves rather than at every repaint."""

    def __init__(self, spans: list[tuple[float, float]], lo: float, hi: float, brush):
        super().__init__()
        self.spans = [(float(min(a, b)), float(max(a, b))) for a, b in spans]
        self.lo, self.hi, self.brush = lo, hi, brush
        self._rects: list[QRectF] = []
        self._rect = QRectF()

    def set_extent(self, lo: float, hi: float) -> None:
        """From `lo` to `hi` of the view's height (shares, bottom = 0)."""
        if (lo, hi) != (self.lo, self.hi):
            self.lo, self.hi = lo, hi
            self.viewRangeChanged()

    def viewRangeChanged(self) -> None:
        vb, rects = self.getViewBox(), []
        if isinstance(vb, pg.ViewBox) and self.spans:
            vr = vb.viewRect()
            y0, y1 = vr.top() + vr.height() * self.lo, vr.top() + vr.height() * self.hi
            rects = [QRectF(a, y0, b - a, y1 - y0).normalized() for a, b in self.spans]
        rect = QRectF()
        for r in rects:
            rect = rect.united(r)
        self._rects = rects
        if rect != self._rect:
            self.prepareGeometryChange()
            self._rect = rect
        self.update()

    viewTransformChanged = viewRangeChanged

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, p: QPainter, *_args) -> None:
        p.setBrush(self.brush)
        p.setPen(pg.mkPen(None))
        for r in self._rects:
            p.drawRect(r)


class Selection(pg.LinearRegionItem):
    """A recording's selected seconds: two Signal Blue edges that drag (kept inside the recording by
    `setBounds`), with the picture outside dimmed (SelectionShade). The middle doesn't drag: a drag across
    the picture draws a new selection instead (GramViewBox calls `draw`). `region`/`sigRegionChanged`/
    `sigRegionChangeFinished` work as on any LinearRegionItem."""

    def __init__(self):
        edge = QColor(theme.ACCENT)
        super().__init__(orientation="vertical", brush=pg.mkBrush(None), pen=pg.mkPen(edge, width=1.5),
                         hoverPen=pg.mkPen(edge, width=3))
        self.movable = False                 # only the edges drag (setMovable(False) would fix them too)
        for line in self.lines:
            line.setCursor(Qt.CursorShape.SizeHorCursor)
        self.shade = SelectionShade(self)

    def draw(self, a: float, b: float, finish: bool = True) -> None:
        """Select a…b seconds (either order; kept inside the bounds): `sigRegionChanged` now, and
        `sigRegionChangeFinished` when `finish` (the end of a drag)."""
        self.blockLineSignal = True
        self.lines[0].setValue(min(a, b))
        self.lines[1].setValue(max(a, b))
        self.blockLineSignal = False
        self.lineMoved(1)
        if finish:
            self.lineMoveFinished()


class SelectionShade(pg.GraphicsObject):
    """Plot black at SELECTION_DIM over the picture left and right of a Selection (the Glass Plate rule: the
    picture still shows), so what is selected stands out in every colouring."""

    def __init__(self, selection: Selection):
        super().__init__()
        self.selection = selection
        dim = QColor(theme.PLOT_BG)
        dim.setAlphaF(SELECTION_DIM)
        self.brush = pg.mkBrush(dim)
        self._rect = QRectF()
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(False)
        selection.sigRegionChanged.connect(lambda *_: self.update())
        selection.visibleChanged.connect(lambda: self.setVisible(selection.isVisible()))

    def viewRangeChanged(self) -> None:
        vb = self.getViewBox()
        rect = vb.viewRect() if isinstance(vb, pg.ViewBox) else QRectF()
        if rect != self._rect:
            self.prepareGeometryChange()
            self._rect = rect
        self.update()

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, p: QPainter, *_args) -> None:
        r = self._rect
        if r.isEmpty():
            return
        a, b = self.selection.getRegion()
        p.setBrush(self.brush)
        p.setPen(pg.mkPen(None))
        if a > r.left():
            p.drawRect(QRectF(r.left(), r.top(), min(a, r.right()) - r.left(), r.height()))
        if b < r.right():
            left = max(b, r.left())
            p.drawRect(QRectF(left, r.top(), r.right() - left, r.height()))



class Dot(pg.GraphicsObject):
    """A round marker `size` pixels across, centred on the item's position: the image pyqtgraph's
    ScatterPlotItem renders for such a spot (renderSymbol) drawn with the same call, minus that item's
    per-paint Python. Move it with setPos."""

    def __init__(self, size: float, brush):
        super().__init__()
        self.size, self.brush = size, brush
        self._pixmap: QPixmap | None = None
        self._dpr = 0.0
        self._rect = QRectF()

    def viewTransformChanged(self) -> None:
        vb = self.getViewBox()
        rect = QRectF()
        if isinstance(vb, pg.ViewBox):
            px, py = vb.viewPixelSize()
            rect = QRectF(-self.size * px, -self.size * py, 2 * self.size * px, 2 * self.size * py)
        if rect != self._rect:
            self.prepareGeometryChange()
            self._rect = rect

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, p: QPainter, _opt, widget=None) -> None:
        dpr = widget.devicePixelRatioF() if widget is not None else 1.0
        if self._pixmap is None or dpr != self._dpr:
            img = renderSymbol("o", self.size, pg.mkPen(None), self.brush, dpr=dpr)
            img.setDevicePixelRatio(1.0)
            self._pixmap, self._dpr = QPixmap.fromImage(img), dpr
        centre = p.transform().map(QPointF(0.0, 0.0))
        p.resetTransform()
        frag = QPainter.PixmapFragment.create(centre, QRectF(self._pixmap.rect()), 1 / dpr, 1 / dpr, 0.0, 1.0)
        p.drawPixmapFragments(frag, 1, self._pixmap)


@dataclass(frozen=True)
class Band:
    """A shaded frequency range across both plots (plot coordinates), e.g. where a tone should appear."""
    lo: float
    hi: float
    color: tuple[int, int, int]
    label: str


@dataclass(frozen=True)
class Hover:
    freq: float               # Hz under the pointer
    x: float | None           # spectrogram time coordinate (None over the spectrum)
    value: float | None       # picture or spectrum value in the colour mode's units
    on_spectrum: bool


class SpectroView(pg.GraphicsLayoutWidget):
    hovered = Signal(object)              # Hover | None
    regionChanged = Signal(float, float)  # recording view: selected seconds
    spanChanged = Signal(float)           # live view: seconds on screen
    rangeEdited = Signal(float, float)    # the colour bar was dragged or scrolled: a new range
    rangeReset = Signal()                 # the colour bar was double-clicked
    autoLevels = Signal(float, float)     # the auto range shown moved
    barClicked = Signal()                 # plain clicks (no drag): the colour bar,
    freqRulerClicked = Signal()           # the frequency ruler,
    timeRulerClicked = Signal()           # and the live time ruler

    AXIS_HEIGHT = 44

    def __init__(self, live: bool, parent=None):
        super().__init__(parent)
        self.live = live
        self.grid: FreqGrid | None = None
        self.store: ColumnStore | None = None
        self.span = SPAN_DEFAULT_S
        self.home_span: Callable[[], float] = lambda: SPAN_DEFAULT_S    # live: the ruler's double-click goes here
        self.mode = ABSOLUTE
        self.levels: tuple[float, float] = DEFAULT_RANGES[ABSOLUTE]
        self.abs_levels: tuple[float, float] = DEFAULT_RANGES[ABSOLUTE]    # the spectrum's axis
        self.has_baseline = False
        self.monitor_paused = False                        # Unusual's overlay: the Room monitor isn't learning
        self.display = Display()                           # display options (display.py): palette, units, …
        self.auto = False                                  # Auto range: this mode's range follows the recent peak
        self.auto_levels: tuple[float, float] | None = None    # …the range shown while it does (None: not known yet)
        self._auto_eased: tuple[float, float] | None = None
        self._auto_at = -math.inf
        self.lut = np.zeros((256, 4), np.ubyte)
        self.ring_lut = np.zeros(256, np.uint32)          # live: the same colours for the picture's ring
        self._lut_key: tuple | None = None
        self.picture = LivePicture() if live else None
        self._img: np.ndarray | None = None
        self._img_x = (0.0, 1.0)
        self._img_y = (0.0, 1.0)
        self._rows_y = np.zeros(0)
        self._rows_v = np.zeros(0)
        self._rowmap_key: tuple | None = None
        self._rowmap: Resampler | None = None
        self.spectrum_auto = AutoScale()                 # the spectrum's opt-in Auto-scale axis (spectrum_panel.py)
        self.auto_scaling = False                        # off: the spectrum's axis is the Absolute colour range
        self._side_title = ""
        self._offsets_key: tuple | None = None
        self._offsets: np.ndarray | None = None
        self._peak_text = ""
        self._bands_key: tuple | None = None
        self._band_items: list[tuple] = []
        self._mark_items: list[tuple[pg.InfiniteLine, list]] = []     # (line, [label text, label place])
        self._marks: list[tuple[float, str]] = []
        self._span_items: list[pg.LinearRegionItem] = []
        self._sound_items: list[pg.GraphicsObject] = []     # recognised-sound lanes: bars and labels
        self._sound_labels: list[tuple[pg.TextItem, list, SoundLane]] = []   # (label, stretches, its lane)
        self._lane_label_px = 0.0                           # the tallest sound label (pixels)
        self._grid_lines = (GridLines(), GridLines())   # the labelled frequencies across the picture and the spectrum
        self._x_extent = (0.0, 1.0)
        self.compact = False                            # set_compact: the picture alone, short caption

        # out of the Tab chain (arrow keys do nothing here); a recording's picture takes focus on a click,
        # so Esc selects the whole recording
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus if live else Qt.FocusPolicy.ClickFocus)
        self.setAccessibleName("Spectrogram")
        self.setAccessibleDescription(LIVE_HOVER_HINT if live else HOVER_HINT)
        self.setBackground(theme.PLOT_BG)
        self.setCacheMode(QGraphicsView.CacheModeFlag.CacheNone)     # see drawBackground
        lay = self.ci.layout
        lay.setContentsMargins(4, 6, 12, 4)
        lay.setHorizontalSpacing(14)
        label_style = {"color": theme.MUTED, "font-size": "9pt"}

        self.freq_axis = FreqAxis(self)
        self.time_axis = TimeAxis(live, self)
        self.gram = self.addPlot(row=0, col=0, viewBox=GramViewBox(self),
                                 axisItems={"left": self.freq_axis, "bottom": self.time_axis})
        self.bar = ColorBar()
        self.bar.rangeEdited.connect(self.rangeEdited)
        self.bar.rangeReset.connect(self.rangeReset)
        self.bar.clicked.connect(self.barClicked)
        self.addItem(self.bar, row=0, col=1)
        self.side = self.addPlot(row=0, col=2, axisItems={"bottom": PlainAxis("bottom")})
        lay.setColumnStretchFactor(0, 5)
        lay.setColumnFixedWidth(1, 72)
        lay.setColumnStretchFactor(2, 1)
        self.side.setPreferredWidth(170)
        self.side.setMinimumWidth(100)          # narrow pictures (Call quality's) shrink it too, not just the picture
        for plot in (self.gram, self.side):
            FitTitle.install(plot)
        self._title()
        self.side.setTitle(spectrum_title(LATEST, 1.0, False) if live else "SPECTRUM  ·  the selection",
                           color=theme.MUTED, size="9pt")
        self.bar.setTitle("COLOURS", color=theme.MUTED, size="9pt")
        self.gram.setLabel("left", "frequency (Hz)", **label_style)
        self.gram.setLabel("bottom", "seconds ago" if live else "seconds", **label_style)
        self.side.setLabel("bottom", "level (dB/Hz)", **label_style)
        self.bar.getAxis("bottom").setLabel(" ", **label_style)
        for plot in (self.gram, self.side, self.bar):
            plot.getAxis("bottom").setHeight(self.AXIS_HEIGHT)
        for axis in (self.freq_axis, self.time_axis, self.side.getAxis("bottom"), self.bar.getAxis("right"),
                     self.bar.getAxis("bottom")):
            # the picture and the spectrum change every frame and touch the axes; replaying their
            # tick drawings each time costs more than everything else in a frame
            axis.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)
        self.side.hideAxis("left")
        self.side.showGrid(x=True, y=False, alpha=0.12)
        self.side.setYLink(self.gram)
        for plot in (self.gram, self.side):
            plot.setMenuEnabled(False)
            plot.hideButtons()
            plot.disableAutoRange()
        self.gram.setMouseEnabled(x=not live, y=True)
        self.side.setMouseEnabled(x=False, y=True)

        self.image = pg.ImageItem()                   # a recording's picture
        self.ring: RingImageItem | None = None        # the live picture
        if live:
            self.ring = RingImageItem(self.picture)
            self.gram.addItem(self.ring)
        else:
            self.gram.addItem(self.image)
        self.no_base = pg.TextItem(NO_BASELINE, color=theme.TEXT, anchor=(0.5, 0.5),
                                   fill=pg.mkBrush(17, 19, 23, 210))
        self.no_base.setZValue(12)
        self.gram.addItem(self.no_base, ignoreBounds=True)
        self.no_base.hide()

        self.fill = QGraphicsPathItem()               # the area under the curve, built straight from the arrays
        self.fill.setBrush(pg.mkBrush(*theme.CURVE_FILL))
        self.fill.setPen(pg.mkPen(None))
        self.curve = Trace(pg.mkPen(theme.CURVE, width=1), double=True)      # the spectrum line (1.5 px)
        self.base_curve = Trace(pg.mkPen(QColor(*theme.BASELINE_CURVE), width=1))
        self.hold = Trace(pg.mkPen(theme.HOLD, width=1, style=Qt.PenStyle.DashLine))
        self.peak = Dot(8, pg.mkBrush(theme.PEAK))   # the strongest tone, moved with setPos (set_peak)
        self.peak_label = pg.TextItem(color=theme.TEXT, anchor=(1.05, 1.0), fill=pg.mkBrush(17, 19, 23, 190))
        for item in (self.fill, self.base_curve, self.curve, self.hold, self.peak, self.peak_label):
            self.side.addItem(item, ignoreBounds=True)
        self.peak.hide()
        self.peak_label.hide()

        cross = pg.mkPen(theme.CROSSHAIR, width=1)
        self.cross_h = pg.InfiniteLine(angle=0, pen=cross)
        self.cross_v = pg.InfiniteLine(angle=90, pen=cross)
        self.cross_side = pg.InfiniteLine(angle=0, pen=cross)
        self.gram.addItem(self.cross_h, ignoreBounds=True)
        self.gram.addItem(self.cross_v, ignoreBounds=True)
        self.side.addItem(self.cross_side, ignoreBounds=True)
        for plot, lines in zip((self.gram, self.side), self._grid_lines):
            lines.setZValue(3)
            plot.addItem(lines, ignoreBounds=True)
        self.popup = HoverPopup(self)
        self.hide_hover()

        self.region: Selection | None = None
        self.playhead: pg.InfiniteLine | None = None
        if not live:
            self.region = Selection()
            self.region.setZValue(10)
            self.region.shade.setZValue(2)            # dims the picture, under the grid lines and overlays
            self.region.sigRegionChangeFinished.connect(
                lambda: self.regionChanged.emit(*self.region.getRegion()))
            self.gram.addItem(self.region, ignoreBounds=True)
            self.gram.addItem(self.region.shade, ignoreBounds=True)
            self.playhead = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.GOOD, width=2))
            self.playhead.setZValue(11)
            self.gram.addItem(self.playhead, ignoreBounds=True)
            self.playhead.hide()

        self._redraw = QTimer(self)          # recordings: redraw once after zooming or resizing
        self._redraw.setSingleShot(True)
        self._redraw.setInterval(0)
        self._redraw.timeout.connect(self._draw_static)
        self.gram.vb.sigRangeChanged.connect(self._range_changed)
        self.gram.vb.sigResized.connect(self._range_changed)
        self.scene().sigMouseMoved.connect(self._mouse_moved)
        self.scene().sigMouseClicked.connect(self._mouse_clicked)
        self._apply_colors()
        self.side.setXRange(*self.abs_levels, padding=0)
        self.side.vb.sigXRangeChanged.connect(lambda *_: self._set_fill())

        # Repaint at most once per FRAME_S, so a burst of drags never queues frames behind each other.
        # Changes collect per area (the picture, the spectrum, the rest) as one rectangle each: painting
        # through a clip of many small rectangles costs more than the extra pixels. Live, the window's frame
        # timer paces this: a frame's changes (sync_live, then the spectrum and overlays) paint together as
        # soon as they are in; changes between frames wait for the next one (or 2 FRAME_S if frames stop).
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.NoViewportUpdate)
        self._dirty = [QRect(), QRect(), QRect()]       # the picture's box, the spectrum's box, the rest
        self._painted_at = 0.0
        self._synced_at = -math.inf                    # live: the last frame (sync_live)…
        self._frame_due = False                         # …whose changes aren't painted yet
        self._areas = [QRect(), QRect()]                # the picture's and the spectrum's boxes (view pixels)
        self._overlays: list[tuple[QWidget, int]] = []  # pin_overlay's widgets and their margins
        for p in (self.gram, self.side):
            p.vb.geometryChanged.connect(self._place_areas)
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._flush_timer.timeout.connect(self._flush)
        self.scene().changed.connect(self._scene_changed)

    def _place_areas(self) -> None:
        self._areas = [self.mapFromScene(p.vb.sceneBoundingRect()).boundingRect() for p in (self.gram, self.side)]
        self._place_overlays()

    def pin_overlay(self, widget: QWidget, margin: int = 10) -> None:
        """Draw `widget` over the picture's top-left corner (below any sound lanes), `margin` px in, as wide as
        it needs up to 60 % of the picture's width; it follows the picture on resizes and re-sizes itself when
        its contents change. Pointer moves over it still read the picture beneath (crosshair, popup, the line
        under the graphs), while its own links and buttons keep their clicks."""
        widget.setParent(self)
        widget.installEventFilter(self)
        for w in [widget, *widget.findChildren(QWidget)]:
            w.setMouseTracking(True)
            if w is not widget:
                w.installEventFilter(self)
        self._overlays.append((widget, margin))
        widget.setVisible(True)
        widget.raise_()
        self._place_overlays()

    def _picture_box(self) -> QRect:
        """The picture's box in this widget's pixels."""
        r = self.mapFromScene(self.gram.vb.sceneBoundingRect()).boundingRect()
        r.translate(self.viewport().pos())
        return r

    def _place_overlays(self) -> None:
        if not self._overlays:
            return
        r = self._picture_box()
        top = r.top() + round(len(self._sound_labels) * self._lane_px())
        for w, margin in self._overlays:
            hint = w.sizeHint()
            most = max(w.minimumSizeHint().width(), round(OVERLAY_SHARE * r.width()))
            width = max(1, min(max(hint.width(), w.minimumWidth()), w.maximumWidth(), r.width() - 2 * margin, most))
            height = w.heightForWidth(width) if w.hasHeightForWidth() else hint.height()
            w.setGeometry(r.left() + margin, top + margin, width, height)

    def _overlay_box(self) -> QRect | None:
        """The shown overlays' box in the picture's pixels (0, 0 = its top-left corner), None without any."""
        box = QRect()
        for w, _ in self._overlays:
            if w.isVisible():
                box = box.united(w.geometry())
        if box.isEmpty():
            return None
        r = self._picture_box()
        return box.translated(-r.left(), -r.top())

    def eventFilter(self, obj, ev) -> bool:
        kind = ev.type()
        if kind == QEvent.Type.LayoutRequest and any(obj is w for w, _ in self._overlays):
            self._place_overlays()
        elif kind == QEvent.Type.MouseMove and isinstance(obj, QWidget) and not ev.buttons():
            # over a pinned overlay: read the picture beneath it, as if the overlay weren't there
            at = self.viewport().mapFrom(self, obj.mapTo(self, ev.position().toPoint()))
            self._mouse_moved(self.mapToScene(at), covered=True)
        return super().eventFilter(obj, ev)

    def _scene_changed(self, rects) -> None:
        areas = self._areas
        dirty = self._dirty
        for r in rects:
            vr = self.mapFromScene(r).boundingRect().adjusted(-2, -2, 2, 2)
            c = vr.center()
            i = 0 if areas[0].contains(c) else 1 if areas[1].contains(c) else 2
            dirty[i] = dirty[i].united(vr)
        if all(r.isEmpty() for r in dirty):
            return
        if self._frame_due:
            self._frame_due = False
            self._flush()
            return
        if self._flush_timer.isActive():
            return
        now = time.perf_counter()
        if now - self._synced_at < 0.25:               # frames are coming: the next one paints this
            self._flush_timer.start(int(2 * FRAME_S * 1000) + 1)
            return
        wait = FRAME_S - (now - self._painted_at)
        if wait <= 0:
            self._flush()
        else:
            self._flush_timer.start(int(wait * 1000) + 1)

    def _flush(self) -> None:
        self._flush_timer.stop()
        self._painted_at = time.perf_counter()
        region = QRegion()
        for r in self._dirty:
            if not r.isEmpty():
                region += r
        self._dirty = [QRect(), QRect(), QRect()]
        self.viewport().update(region)

    def drawBackground(self, p: QPainter, rect: QRectF) -> None:
        """The plain background colour, filled rather than copied from a cached picture of it (cheaper),
        and left out inside the live picture, whose opaque pixels cover its box anyway (one pixel in from
        its edges, so partly covered pixels still get the background first)."""
        brush, ring, view = self.backgroundBrush(), self.ring, self.viewportTransform()
        if ring is None or not ring.isVisible() or ring.boundingRect().isEmpty() or view.isScaling() or \
                view.isRotating():
            p.fillRect(rect, brush)
            return
        c = ring.mapRectToScene(ring.boundingRect()).intersected(self.gram.vb.sceneBoundingRect())
        inside = QRect(QPoint(math.ceil(c.left()) + 1, math.ceil(c.top()) + 1),
                       QPoint(math.floor(c.right()) - 2, math.floor(c.bottom()) - 2))
        rest = QRegion(rect.toAlignedRect()).subtracted(QRegion(inside))
        for r in rest:
            p.fillRect(r, brush)

    # ---- geometry ------------------------------------------------------------------------------
    def _title(self) -> None:
        what = f"last {format_span(self.span)}" if self.live else "the whole recording"
        meaning = MEANINGS[self.mode]
        if self.mode == CHANGES and self.display.changes_rolling:
            meaning = f"louder/quieter than the last {self.display.rolling_s:g} s (rolling)"
        full = f"SPECTROGRAM  ·  {what}  ·  colour = {meaning}{display_note(self.display, self.mode)}"
        self.gram.setTitle("SPECTROGRAM" if self.compact else full, color=theme.MUTED, size="9pt")
        self.gram.titleLabel.setToolTip(full if self.compact else "")

    def set_compact(self, on: bool) -> None:
        """A small tile (e.g. Call quality's grid): the picture alone, without the colour bar and the spectrum
        panel, captioned "SPECTROGRAM" with the whole caption as its tooltip. Off: back to the full view."""
        on = bool(on)
        if on == self.compact:
            return
        self.compact = on
        lay = self.ci.layout
        for col, item in ((1, self.bar), (2, self.side)):    # out of the layout, so the picture takes their room
            if on:
                lay.removeItem(item)
            else:
                lay.addItem(item, 0, col)
            item.setVisible(not on)
        if not on:
            lay.setColumnFixedWidth(1, 72)
            lay.setColumnStretchFactor(2, 1)
        self._title()

    def pixel_size(self) -> tuple[int, int]:
        vb = self.gram.vb
        dpr = self.devicePixelRatioF() or 1.0
        return max(8, int(round(vb.width() * dpr))), max(8, int(round(vb.height() * dpr)))

    def y_view(self) -> tuple[float, float]:
        y0, y1 = self.gram.vb.viewRange()[1]
        if self.grid is not None:
            y0, y1 = max(y0, self.grid.y0), min(y1, self.grid.y1)
        return float(y0), float(y1)

    def set_grid(self, grid: FreqGrid, store: ColumnStore | None = None) -> None:
        """A new analysis: frequency rows and axis scale; the frequency view resets."""
        self.grid = grid
        self.store = store
        self.freq_axis.set_scale(grid)
        for plot in (self.gram, self.side):        # the spectrum is linked to the picture and zooms or drags too
            plot.setLimits(yMin=grid.y0, yMax=grid.y1, minYRange=(grid.y1 - grid.y0) / 200)
        self.gram.setYRange(grid.y0, grid.y1, padding=0)
        self._bands_key = None
        self._update_grid_lines()

    def set_time_extent(self, x0: float, x1: float) -> None:
        """Recording view: the whole recording's time range (the selection stays inside it)."""
        self._x_extent = (x0, x1)
        self.gram.setLimits(xMin=x0, xMax=x1, minXRange=max((x1 - x0) / 2000, 0.005))
        self.gram.setXRange(x0, x1, padding=0)
        if self.region is not None:
            self.region.setBounds((x0, x1))

    def select_all(self) -> None:
        """Recording view: select the whole recording (as double-click or Esc on the picture do)."""
        if self.region is not None and self.region.isVisible():
            self.region.draw(*self._x_extent)

    def reset_zoom(self) -> None:
        self.reset_freq_zoom()
        self.reset_time_zoom()

    def reset_time_zoom(self) -> None:
        if not self.live:
            self.gram.setXRange(*self._x_extent, padding=0)

    def reset_freq_zoom(self) -> None:
        if self.grid is not None:
            self.gram.setYRange(self.grid.y0, self.grid.y1, padding=0)

    def set_freq_view(self, lo: float, hi: float) -> None:
        """Show lo…hi (plot coordinates), kept inside the analysed range and at least 1/200 of it."""
        g = self.grid
        if g is None:
            return
        least = (g.y1 - g.y0) / 200
        lo = min(max(lo, g.y0), g.y1 - least)
        hi = min(max(hi, lo + least), g.y1)
        self.gram.setYRange(lo, hi, padding=0)

    # ---- live span -----------------------------------------------------------------------------
    def set_span(self, seconds: float, emit: bool = True) -> None:
        seconds = float(min(SPAN_MAX_S, max(SPAN_MIN_S, seconds)))
        changed = abs(seconds - self.span) > 1e-9
        self.span = seconds
        if self.live:
            self.gram.setLimits(xMin=-SPAN_MAX_S, xMax=0.0)
            self.gram.setXRange(-seconds, 0.0, padding=0)
            self._title()
        if changed and emit:
            self.spanChanged.emit(seconds)

    def zoom_span(self, factor: float) -> None:
        self.set_span(self.span * factor)

    # ---- colours -------------------------------------------------------------------------------
    def set_colors(self, mode: int, levels: tuple[float, float], abs_levels: tuple[float, float],
                   has_baseline: bool = True, redraw: bool = False, display: Display | None = None) -> None:
        """The colour mode and its range, which holds until the next call; the Absolute range (the
        spectrum's axis); whether Changes has a baseline to compare with; the display options (None keeps
        the current ones). A recording redraws its picture when the mode or a display option other than
        the palette changes (or `redraw`); a new range or palette only recolours it."""
        redraw = redraw or mode != self.mode
        if mode != self.mode:                   # another mode's auto range starts afresh
            self.auto_levels = self._auto_eased = None
        if display is not None and display != self.display:
            redraw = redraw or replace(display, palette=FRITURE) != replace(self.display, palette=FRITURE)
            self.display = display
            self.side.getAxis("bottom").setLabel(level_label(display))
        self.mode, self.levels, self.has_baseline = mode, (float(levels[0]), float(levels[1])), has_baseline
        if tuple(abs_levels) != self.abs_levels:
            self.abs_levels = (float(abs_levels[0]), float(abs_levels[1]))
            self.side.setXRange(*self.abs_levels, padding=0)
        self._title()
        self._show_missing()
        self._place_no_base()
        self._apply_colors()
        if not self.live and (redraw or self._img is None):
            self._draw_static()

    def _apply_colors(self) -> None:
        lo, hi = self.shown_levels
        label = level_label(self.display) if self.mode == ABSOLUTE else _UNITS[self.mode]
        if self.mode == CHANGES and self.display.changes_rolling:
            label = f"vs last {self.display.rolling_s:g} s (dB)"
        key = (self.mode, lo, hi, self.display.palette, label)
        if key == self._lut_key:
            return
        self._lut_key = key
        self.lut = color_table(self.mode, lo, hi, self.display.palette)
        self.image.setLookupTable(self.lut)
        bg = QColor(theme.PLOT_BG)
        self.ring_lut = rgb_table(self.lut, (bg.red(), bg.green(), bg.blue()))
        self.bar.set_scale(self.mode, lo, hi, self.lut, label)
        self.bar.setTitle(_BAR_TITLES[self.mode], color=theme.MUTED, size="9pt")

    # ---- what a mode lacks, and the auto range ----------------------------------------------------
    def _show_missing(self) -> None:
        """The overlay when the mode has nothing to compare with: Changes without a frozen baseline
        (unless it compares with the last N s), Unusual without a normal level (saying what would get one)."""
        if self.mode == UNUSUAL:
            missing = self.store is None or self.store.normal_rows() is None
            text = NO_NORMAL_PAUSED if self.monitor_paused else NO_NORMAL
        else:
            missing = self.mode == CHANGES and not self.has_baseline and not self.display.changes_rolling
            text = NO_BASELINE
        if self.no_base.textItem.toPlainText() != text:
            self.no_base.setText(text)
        self.no_base.setVisible(missing)

    def refresh_missing(self, monitor_paused: bool | None = None) -> None:
        """Re-check the overlay (e.g. after a normal level arrived); `monitor_paused`: whether the Room
        monitor (which learns Unusual's normal) is paused now (None: unchanged)."""
        if monitor_paused is not None:
            self.monitor_paused = bool(monitor_paused)
        self._show_missing()
        self._place_no_base()

    @property
    def shown_levels(self) -> tuple[float, float]:
        """The colour range on screen: the auto range while Auto is on (once known), else the fixed one."""
        return self.auto_levels if self.auto and self.auto_levels is not None else self.levels

    def set_auto(self, on: bool) -> None:
        """Auto range for the current mode on or off (off: its fixed range shows again). Live it then
        follows `ease_auto`; a recording takes it at once from its whole picture."""
        on = bool(on)
        if on == self.auto:
            return
        self.auto, self.auto_levels, self._auto_eased, self._auto_at = on, None, None, -math.inf
        if on and not self.live:
            self._auto_static()
        else:
            self._apply_colors()

    def ease_auto(self, dt: float | None) -> None:
        """Live, called regularly with the seconds since the last call (`dt`, so how often doesn't change
        the result): the auto range eases towards its target (colour_modes.auto_target) for the
        newest AUTO_RECENT_S of the picture; it first jumps there. The colour table (a recolour of the
        whole picture on the analysis thread) follows at most every AUTO_LUT_EVERY_S."""
        if not (self.live and self.auto) or self.picture.geom is None or self.picture.geom.mode != self.mode:
            return
        target = self._auto_target(self.picture.recent(AUTO_RECENT_S))
        if target is None:
            return
        self._auto_eased = ease(self._auto_eased, target, dt if self._auto_eased is not None else None)
        now = time.monotonic()
        if now - self._auto_at < AUTO_LUT_EVERY_S:
            return
        shown = (round(self._auto_eased[0], 1), round(self._auto_eased[1], 1))
        if shown != self.auto_levels:
            self.auto_levels, self._auto_at = shown, now
            self._apply_colors()
            self.autoLevels.emit(*shown)

    def _auto_target(self, idx: np.ndarray | None) -> tuple[float, float] | None:
        if idx is None or not idx.size:
            return None
        peak = value_of(int(idx.max()), self.mode)
        if peak is None:
            return None
        lo, hi = self.levels
        return auto_target(self.mode, peak, hi - lo)

    def _auto_static(self) -> None:
        """A recording: the auto range from the whole picture's peak."""
        target = self._auto_target(self._img)
        if target is None:
            return
        shown = (round(target[0], 1), round(target[1], 1))
        if shown != self.auto_levels:
            self.auto_levels = shown
            self._apply_colors()
            self.autoLevels.emit(*shown)

    def fit_levels(self, seconds: float) -> tuple[float, float] | None:
        """Fit colours: a range from the newest `seconds` of the live picture (a recording: what's on
        screen); None if there is nothing to fit."""
        if self.live:
            idx = self.picture.recent(seconds)
        else:
            idx = self._img
        return None if idx is None else fit_range(idx, self.mode)

    def _place_no_base(self) -> None:
        if self.no_base.isVisible():
            (x0, x1), (y0, y1) = ((float(a), float(b)) for a, b in self.gram.vb.viewRange())
            self.no_base.setPos((x0 + x1) / 2, (y0 + y1) / 2)

    # ---- the picture -----------------------------------------------------------------------------
    def live_request(self) -> tuple[Geometry, np.ndarray, tuple] | None:
        """Live: what the analysis thread should draw: geometry, colour table and its key."""
        if self.grid is None:
            return None
        w, h = self.pixel_size()
        y0, y1 = self.y_view()
        if y1 <= y0:
            return None
        # the palette only recolours (it is in the colour table's key), so it doesn't make a new geometry
        return (Geometry(w, h, y0, y1, self.span, self.mode, replace(self.display, palette=FRITURE)),
                self.ring_lut, self._lut_key)

    def sync_live(self) -> None:
        """Live, once per frame (the window's frame timer): show the analysis thread's newest picture at the
        display clock's time. This frame's changes are painted as soon as they are all in."""
        self._synced_at, self._frame_due = time.perf_counter(), True
        self.ring.sync(-self.span, 0.0)
        self.popup.tick()                             # re-read the value under a still pointer

    @property
    def displayed_now(self) -> float:
        """Live: the column-clock time at the picture's right edge this frame (the display clock's, see
        live_picture.DisplayClock): everything placed in time is placed relative to it."""
        return self.ring.shown_now

    @property
    def painted_now(self) -> float | None:
        """Live: the column-clock time at the picture's right edge in the last paint (None before the first,
        and in a recording's view)."""
        return self.ring.painted_now if self.ring is not None else None

    def _range_changed(self, *_args) -> None:
        self._update_grid_lines()
        self._place_sound_labels()
        self._place_no_base()
        if not self.live and self._marks:              # live, the window re-places them every frame
            self.set_marks(self._marks)
        if not self.live:
            self._redraw.start()

    def _draw_static(self) -> None:
        if self.live or self.store is None or self.grid is None:
            return
        w, h = self.pixel_size()
        x0, x1 = (float(v) for v in self.gram.vb.viewRange()[0])
        y0, y1 = self.y_view()
        if x1 <= x0 or y1 <= y0:
            return
        self._img = render(self.store, x0, x1, w, h, y0, y1, self.mode, self.display)
        self._img_x, self._img_y = (x0, x1), (y0, y1)
        self.image.setImage(self._img, autoLevels=False)
        self.image.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        if self.auto:                           # a recording's auto range follows its picture
            self._auto_static()

    def _update_grid_lines(self) -> None:
        if self.grid is None:
            return
        y0, y1 = self.y_view()
        major, _ = self.freq_axis.majors(y0, y1, self.freq_axis.label_length())
        for lines in self._grid_lines:
            lines.set_values(major)

    # ---- the spectrum ----------------------------------------------------------------------------
    def _rows(self) -> tuple[Resampler, np.ndarray]:
        y0, y1 = self.y_view()
        _, h = self.pixel_size()
        key = (id(self.grid), y0, y1, h)
        if key != self._rowmap_key:
            edges = np.linspace(y0, y1, h + 1)
            self._rowmap = Resampler(self.grid.row_y, edges)
            self._rows_y = 0.5 * (edges[:-1] + edges[1:])
            self._rowmap_key = key
        return self._rowmap, self._rows_y

    def set_spectrum(self, values: np.ndarray | None, hold: np.ndarray | None = None,
                     baseline: np.ndarray | None = None, frozen: bool = False) -> None:
        """The spectrum on the grid rows in absolute level (dB/Hz; the display options' units and
        A-weighting are added here): `values` now (None clears it), the peak hold and the frozen baseline
        (faint grey). The axis is the Absolute colour range: it never moves on its own, unless Auto-scale
        is on (`set_spectrum_options`; `frozen` = paused: it jumps straight to its target)."""
        if values is None or self.grid is None:
            for item in (self.curve, self.hold, self.base_curve):
                item.clear()
            self.fill.setPath(QPainterPath())
            self._rows_v = np.zeros(0)
            return
        off = self._level_offsets()
        if off is not None and len(off) == len(values):
            values, hold, baseline = (None if a is None or len(a) != len(off) else a + off
                                      for a in (values, hold, baseline))
        rowmap, ys = self._rows()
        v = rowmap(values[None, :], axis=1)[0]
        self._rows_v = v
        if self.auto_scaling:
            hv = rowmap(hold[None, :], axis=1)[0] if hold is not None and len(hold) == len(values) else None
            lo, hi = self.spectrum_auto.update(v, hv, frozen)
            x0, x1 = self.side.vb.viewRange()[0]
            if abs(x0 - lo) > 1e-6 or abs(x1 - hi) > 1e-6:      # re-labelling the axis costs more than a frame's maths
                self.side.setXRange(lo, hi, padding=0)
        self._set_fill()
        pixel = self.side.vb.viewPixelSize()
        self.curve.setData(v, ys, pixel)
        for item, extra in ((self.hold, hold), (self.base_curve, baseline)):
            if extra is None or len(extra) != len(values):
                item.clear()
            else:
                item.setData(rowmap(extra[None, :], axis=1)[0], ys, pixel)

    def _set_fill(self) -> None:
        """The area under the spectrum curve, closed 2 pixels beyond the panel's left edge (so the graph only
        repaints the panel when it changes); redrawn when the panel's dB range moves."""
        v, ys = self._rows_v, self._rows_y
        if not len(v) or len(v) != len(ys):
            self.fill.setPath(QPainterPath())
            return
        base = self.side.vb.viewRange()[0][0] - 2 * self.side.vb.viewPixelSize()[0]
        path = pg.arrayToQPath(np.concatenate(([base], v, [base])), np.concatenate((ys[:1], ys, ys[-1:])))
        path.closeSubpath()
        self.fill.setPath(path)

    def set_spectrum_options(self, title: str, auto_scale: bool) -> None:
        """Live panel: its title (what it shows: spectrum_panel.title) and its dB axis: the Absolute colour
        range (default) or Auto-scale (follows the curve: widens at once, narrows after NARROW_AFTER_S)."""
        if title != self._side_title:
            self.side.setTitle(title, color=theme.MUTED, size="9pt")
            self._side_title = title
        if auto_scale != self.auto_scaling:
            self.auto_scaling = auto_scale
            self.spectrum_auto.reset()
            if not auto_scale:
                self.side.setXRange(*self.abs_levels, padding=0)

    def _level_offsets(self) -> np.ndarray | None:
        """dB the display options add to absolute levels on the grid rows (display.level_offsets: Friture
        units, A-weighting); None when they add nothing."""
        d, g = self.display, self.grid
        fo = self.store.friture_offset_db if self.store is not None else 0.0
        key = (d.units, d.a_weight, id(g), len(g.freqs), fo)
        if key != self._offsets_key:
            off = level_offsets(d, g.freqs, fo)
            self._offsets = off if np.any(off) else None
            self._offsets_key = key
        return self._offsets

    def set_peak(self, freq: float | None, text: str = "") -> None:
        if freq is None or self.grid is None or not len(self._rows_v):
            self.peak.hide()
            self.peak_label.hide()
            return
        y = float(self.grid.to_y(freq))
        i = int(np.argmin(np.abs(self._rows_y - y)))
        x = float(self._rows_v[i])
        self.peak.setPos(x, y)
        self.peak.show()
        if text != self._peak_text:
            self.peak_label.setText(text)
            self._peak_text = text
        self.peak_label.setPos(x, y)
        self.peak_label.show()

    # ---- overlays --------------------------------------------------------------------------------
    def set_bands(self, bands: list[Band]) -> None:
        key = tuple(bands)
        if key == self._bands_key:
            return
        self._bands_key = key
        for gram_item, side_item, label in self._band_items:
            self.gram.removeItem(gram_item)
            self.side.removeItem(side_item)
            self.gram.removeItem(label)
        self._band_items = []
        for b in bands:
            brush = pg.mkBrush(*b.color, 40)
            pen = pg.mkPen(*b.color, 170, width=1, style=Qt.PenStyle.DashLine)
            gram_item = pg.LinearRegionItem((b.lo, b.hi), orientation="horizontal", movable=False,
                                            brush=brush, pen=pen)
            side_item = pg.LinearRegionItem((b.lo, b.hi), orientation="horizontal", movable=False,
                                            brush=brush, pen=pen)
            label = pg.InfiniteLine(pos=b.hi, angle=0, pen=pg.mkPen(None), label=_label_text(b.label),
                                    labelOpts={"position": 0.02, "color": b.color, "anchors": [(0, 1), (0, 1)],
                                               "fill": pg.mkBrush(17, 19, 23, 170)})
            for item in (gram_item, side_item, label):
                item.setZValue(5)
            self.gram.addItem(gram_item, ignoreBounds=True)
            self.side.addItem(side_item, ignoreBounds=True)
            self.gram.addItem(label, ignoreBounds=True)
            self._band_items.append((gram_item, side_item, label))

    def set_marks(self, marks: list[tuple[float, str]]) -> None:
        """Dashed vertical lines labelled near the top, e.g. 'stripes 16 px' or 'M1': below the sound lanes,
        on the line's left when the right edge is near, and below the readout plate while they pass under it.
        Labels that would crowd a newer one are left off (the line stays)."""
        self._marks = list(marks)
        while len(self._mark_items) < len(marks):
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.MARK, width=1, style=Qt.PenStyle.DashLine),
                                   label="", labelOpts={"position": 0.97, "color": theme.MARK,
                                                        "fill": pg.mkBrush(17, 19, 23, 200),
                                                        "anchors": [(0, 0), (0, 0)]})
            line.setZValue(6)
            self.gram.addItem(line, ignoreBounds=True)
            self._mark_items.append((line, ["", None]))
        vb = self.gram.vb
        x0, x1 = (float(v) for v in vb.viewRange()[0])
        w, h = max(1.0, vb.width()), max(1.0, vb.height())
        per_px = (x1 - x0) / w
        last_labelled = math.inf
        shown_texts: dict[int, str] = {}
        for i in sorted(range(len(marks)), key=lambda j: -marks[j][0]):
            x, text = marks[i]
            if (last_labelled - x) / per_px >= 70:
                shown_texts[i] = text
                last_labelled = x
        top = len(self._sound_labels) * self._lane_px() + MARK_GAP_PX
        plate = self._overlay_box() if shown_texts else None
        for i, (line, shown) in enumerate(self._mark_items):
            if i >= len(marks):
                line.hide()
                continue
            x, _ = marks[i]
            text = shown_texts.get(i, "")
            line.setValue(x)
            label = line.label
            if shown[0] != text:
                label.setFormat(_label_text(text))
                shown[0] = text
            label.setVisible(bool(text))
            line.show()
            if not text:
                continue
            box = label.boundingRect()
            px = (x - x0) / per_px
            left = px + box.width() > w - 2                 # near the right edge: the label goes left of the line
            span = (px - box.width(), px) if left else (px, px + box.width())
            step = (i % 3) * (box.height() + MARK_GAP_PX)
            y = top + step
            if plate is not None and span[1] > plate.left() - 2 and span[0] < plate.right() + 2 \
                    and y < plate.bottom() + MARK_GAP_PX:
                y = plate.bottom() + MARK_GAP_PX + step
            place = (left, round(1.0 - y / h, 4))
            if shown[1] != place:
                shown[1] = place
                label.anchors = [(1, 0), (1, 0)] if left else [(0, 0), (0, 0)]
                label.setPosition(place[1])

    def set_spans(self, spans: list[tuple[float, float]]) -> None:
        """Shaded time ranges, e.g. while the CPU was busy."""
        while len(self._span_items) < len(spans):
            item = pg.LinearRegionItem(orientation="vertical", movable=False,
                                       brush=pg.mkBrush(*theme.LOAD_SPAN), pen=pg.mkPen(None))
            item.setZValue(4)
            self.gram.addItem(item, ignoreBounds=True)
            self._span_items.append(item)
        for i, item in enumerate(self._span_items):
            if i < len(spans):
                item.setRegion(spans[i])
                item.show()
            else:
                item.hide()

    def set_sounds(self, lanes: list[tuple[str, list[tuple[float, float]]]]) -> None:
        """Recognised sounds as labelled bars along the top of the picture, one lane per (label, stretches):
        lane 1 in Spectrum Ice, the rest fainter (theme.SOUND_LANES), each label on a glass-plate chip."""
        for item in self._sound_items:
            self.gram.removeItem(item)
        self._sound_items, self._sound_labels = [], []
        font = self.font()
        font.setPointSizeF(9.0)
        chip = QColor(theme.PLOT_BG)
        chip.setAlphaF(LABEL_CHIP_ALPHA)
        for i, (text, spans) in enumerate(lanes):
            color = theme.SOUND_LANES[i % len(theme.SOUND_LANES)]
            lane = SoundLane(spans, 0.0, 0.0, pg.mkBrush(*color))
            lane.setZValue(7)
            self._sound_items.append(lane)
            label = pg.TextItem(text, color=theme.TEXT, anchor=(0, 0.5), fill=pg.mkBrush(chip),
                                border=pg.mkPen(theme.BORDER, width=1))
            label.setFont(font)
            label.textItem.document().setDocumentMargin(2)
            label.setZValue(8)
            self._sound_items.append(label)
            self._sound_labels.append((label, spans, lane))
        self._lane_label_px = max((lab.boundingRect().height() for lab, _, _ in self._sound_labels), default=0.0)
        for item in self._sound_items:
            self.gram.addItem(item, ignoreBounds=True)
        self._place_sound_labels()
        self._place_overlays()

    def _lane_px(self) -> float:
        """Each sound lane's height in pixels: SOUND_LANE of the picture's, or its label's height plus
        SOUND_LABEL_PAD_PX if more."""
        if not self._sound_labels:
            return 0.0
        return max(SOUND_LANE * self.gram.vb.height(), self._lane_label_px + SOUND_LABEL_PAD_PX)

    def _place_sound_labels(self) -> None:
        """Each lane's bars and label: lanes stack down from the picture's top; the label starts where the
        lane's first stretch on screen does, or ends at the right edge if it would run past it."""
        if not self._sound_labels:
            return
        (x0, x1), (y0, y1) = ((float(a), float(b)) for a, b in self.gram.vb.viewRange())
        h = max(1.0, self.gram.vb.height())
        per_px = (x1 - x0) / max(1.0, self.gram.vb.width())
        lane_px = self._lane_px()
        for i, (label, spans, lane) in enumerate(self._sound_labels):
            top = 1.0 - i * lane_px / h
            bar = (lane_px - 2) / h                     # a 2 px gap between lanes
            lane.set_extent(top - bar, top)
            shown = [(a, b) for a, b in spans if b > x0 and a < x1]
            label.setVisible(bool(shown))
            if shown:
                x = max(shown[0][0], x0)
                past = x + label.boundingRect().width() * per_px > x1
                label.setAnchor((1, 0.5) if past else (0, 0.5))
                label.setPos(x1 if past else x, y0 + (top - bar / 2) * (y1 - y0))

    def set_playhead(self, x: float | None) -> None:
        if self.playhead is None:
            return
        if x is None:
            self.playhead.hide()
        else:
            self.playhead.setValue(x)
            self.playhead.show()

    # ---- pointer ---------------------------------------------------------------------------------
    def hide_hover(self) -> None:
        """Hide the crosshair and the hover popup (e.g. for a saved picture); the next pointer move shows
        them again."""
        for line in (self.cross_h, self.cross_v, self.cross_side):
            line.hide()
        self.popup.hide()

    def _mouse_moved(self, pos, covered: bool = False) -> None:
        """The pointer is at scene position `pos` (`covered`: over a pinned overlay, where the popup isn't shown)."""
        for plot, on_spectrum in ((self.gram, False), (self.side, True)):
            if plot.isVisible() and plot.vb.sceneBoundingRect().contains(pos):
                p = plot.vb.mapSceneToView(pos)
                h = self._hover(p.x(), p.y(), on_spectrum)
                self.hovered.emit(h)
                self.popup.show_at(plot, on_spectrum, pos, h, covered)
                return
        self.hide_hover()
        self.hovered.emit(None)

    def _hover(self, x: float, y: float, on_spectrum: bool) -> Hover | None:
        if self.grid is None or not self.grid.y0 <= y <= self.grid.y1:
            self.hide_hover()
            return None
        for line in (self.cross_h, self.cross_side):
            line.setValue(y)
            line.show()
        freq = float(self.grid.from_y(y))
        if on_spectrum:
            self.cross_v.hide()
            value = None
            if len(self._rows_v):
                value = float(self._rows_v[int(np.argmin(np.abs(self._rows_y - y)))])
            return Hover(freq, None, value, True)
        self.cross_v.setValue(x)
        self.cross_v.show()
        value = None
        if self.live:
            value = value_of(self.picture.index_at(self.ring.shown_now + x, y), self.mode)
        elif self._img is not None and self._img.size:
            rows, cols = self._img.shape
            (x0, x1), (y0, y1) = self._img_x, self._img_y
            c = int((x - x0) / (x1 - x0) * cols) if x1 > x0 else -1
            r = int((y - y0) / (y1 - y0) * rows) if y1 > y0 else -1
            if 0 <= r < rows and 0 <= c < cols:
                value = value_of(int(self._img[r, c]), self.mode)
        return Hover(freq, x, value, False)

    def _mouse_clicked(self, ev) -> None:
        """Double-click on the picture: back to the whole view, and on a recording the whole recording
        selected."""
        if ev.double() and self.gram.vb.sceneBoundingRect().contains(ev.scenePos()):
            self.reset_zoom()
            self.select_all()

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape and ev.modifiers() == Qt.KeyboardModifier.NoModifier \
                and self.region is not None and self.region.isVisible():
            self.select_all()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def leaveEvent(self, ev) -> None:
        self.hide_hover()
        self.hovered.emit(None)
        super().leaveEvent(ev)


def describe_hover(h: Hover | None, mode: int, ago: bool, display: Display | None = None) -> str:
    """One line for the label under the graphs: the hover popup's reading in the same order and words
    (hover_popup.time_text/value_text), with the pitch in full ("2,200 Hz · C#7 +3¢")."""
    if h is None:
        return LIVE_HOVER_HINT if ago else HOVER_HINT
    parts = [time_text(h, ago), format_hz(h.freq), note_name(h.freq).replace("-", MINUS),
             value_text(h, mode, display)]
    return "   ·   ".join(p for p in parts if p)
