"""Hover popup: a small white box beside the pointer reading what is under it, like Friture's spectrogram:
"5.85 s ago, 2.2 kHz (C#7), −92 dB/Hz" live, "at 12.40 s, …" on a recording, no time over the spectrum.
Values read in the colour mode's terms; absolute levels in the display's units ("−92 dB/Hz", or Friture's
"PSD −92 dB"). The line under the graphs (`plots.describe_hover`) reads the same reading through the same
`time_text`/`value_text`, so the two always agree.

It is one light item in the view's own scene (no tooltip window), so it shares the view's batched repaint.
It sits up and right of the pointer, flips left near the plot's right edge and below near its top, and
hides when the pointer leaves the plots or the window, or is over the readout plate (whose glass would cover
it; the crosshair and the line still read there). Live, the picture scrolls under a still pointer,
so `tick` (every frame) re-reads the value at most every REFRESH_S and sends it to the view's `hovered`
too (the line follows even with the popup turned off).
"""

from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPen
from PySide6.QtWidgets import QGraphicsItem

from .display import FRITURE_DB, Display
from .dsp import ABSOLUTE, CHANGES, TONES, UNUSUAL, note_name

REFRESH_S = 0.1          # live: re-read the value under a still pointer at most this often (~10 Hz)
GAP_PX = 14.0            # from the pointer to the box
PAD_X, PAD_Y = 6.0, 3.0  # inside the box
Z = 1e6                  # above everything in the scene
MINUS = "\u2212"


def signed_db(v: float, plus: bool = False) -> str:
    """Whole dB with a real minus sign (and "+" when asked); never "-0" or "+0"."""
    r = round(v)
    if r == 0:
        return "0"
    text = f"{r:+d}" if plus else f"{r:d}"
    return text.replace("-", MINUS)


def short_hz(freq: float) -> str:
    """'62.5 Hz', '440 Hz', '2.2 kHz', '15.2 kHz' (three significant figures)."""
    return f"{freq / 1000:.3g} kHz" if freq >= 999.5 else f"{freq:.3g} Hz"


def time_text(h, live: bool) -> str:
    """When the reading is from: '5.85 s ago' live, 'at 12.40 s' on a recording, '' over the spectrum."""
    if h.x is None:
        return ""
    return f"{abs(h.x):.2f} s ago" if live else f"at {h.x:.2f} s"


def value_text(h, mode: int, display: Display | None = None) -> str:
    """The value of a `plots.Hover` in the colour mode's terms (the spectrum always reads absolute level):
    '−92 dB/Hz', 'PSD −92 dB' (Friture's units), '+12 dB above nearby pitches', '+5 dB vs baseline',
    '+8 dB above normal' / 'at or below normal'; '' without a value."""
    v = h.value
    if v is None:
        return ""
    if mode == ABSOLUTE or h.on_spectrum:
        weighted = " (A-weighted)" if display is not None and display.a_weight else ""
        if display is not None and display.units == FRITURE_DB:
            return f"PSD {signed_db(v)} dB{weighted}"
        return f"{signed_db(v)} dB/Hz{weighted}"
    if mode == TONES:
        return f"{signed_db(v, True)} dB above nearby pitches"
    if mode == UNUSUAL:
        return f"{signed_db(v, True)} dB above normal" if round(v) > 0 else "at or below normal"
    if mode == CHANGES:
        than = f"the last {display.rolling_s:g} s" if display is not None and display.changes_rolling else "baseline"
        return f"{signed_db(v, True)} dB vs {than}"
    return ""


def popup_text(h, mode: int, live: bool, display: Display | None = None) -> str:
    """The popup's line for a `plots.Hover` `h`: time (spectrogram only), frequency and note, value."""
    note = note_name(h.freq).split(" ")[0]
    pitch = f"{short_hz(h.freq)} ({note})" if note else short_hz(h.freq)
    return ", ".join(p for p in (time_text(h, live), pitch, value_text(h, mode, display)) if p)


class PopupItem(QGraphicsItem):
    """A white box with one line of black text; scene coordinates are the view's pixels."""

    def __init__(self, font: QFont):
        super().__init__()
        self.font = QFont(font)
        self.font.setPointSizeF(9.0)
        self.metrics = QFontMetricsF(self.font)
        self.text = ""
        self.rect = QRectF()
        self.pen = QPen(QColor(90, 90, 90))
        self.pen.setWidthF(1.0)
        self.setZValue(Z)
        self.setAcceptHoverEvents(False)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def set_text(self, text: str) -> None:
        if text == self.text:
            return
        self.prepareGeometryChange()
        self.text = text
        self.rect = QRectF(0.0, 0.0, self.metrics.horizontalAdvance(text) + 2 * PAD_X,
                           self.metrics.height() + 2 * PAD_Y)
        self.update()

    def boundingRect(self) -> QRectF:
        return self.rect.adjusted(-1.0, -1.0, 1.0, 1.0)

    def paint(self, p, _option, _widget=None) -> None:
        p.setPen(self.pen)
        p.setBrush(QColor(255, 255, 255))
        p.drawRect(self.rect.adjusted(0.5, 0.5, -0.5, -0.5))
        p.setFont(self.font)
        p.setPen(QColor(0, 0, 0))
        p.drawText(self.rect, Qt.AlignmentFlag.AlignCenter, self.text)


class HoverPopup:
    """The popup of one `plots.SpectroView`: `show_at` on each pointer move over a plot, `hide` when the
    pointer leaves, `tick` every live frame, `set_on` for the View page's "Hover popup" option."""

    def __init__(self, view):
        self.view = view
        self.on = True
        self.item = PopupItem(view.font())
        self.item.hide()
        view.scene().addItem(self.item)
        self._where: tuple | None = None          # (plot, on_spectrum, scene position) of the pointer
        self._at = 0.0                            # when the value was last read
        self.covered = False                      # the pointer is over a widget pinned on the picture

    @property
    def visible(self) -> bool:
        return self.item.isVisible()

    @property
    def text(self) -> str:
        return self.item.text

    def set_on(self, on: bool) -> None:
        self.on = bool(on)
        if not self.on and self.item.isVisible():
            self.item.hide()

    def _wanted(self) -> bool:
        """Shown at all: the option is on and the pointer isn't over a widget pinned on the picture (the
        readout plate would cover the box; the crosshair and the line under the graphs still read)."""
        return self.on and not self.covered

    def hide(self) -> None:
        self._where = None
        if self.item.isVisible():
            self.item.hide()

    def show_at(self, plot, on_spectrum: bool, pos: QPointF, h, covered: bool = False) -> None:
        """The pointer is at scene position `pos` over `plot` (the spectrogram or the spectrum), reading `h`;
        `covered`: it is over a widget pinned on the picture. Followed even with the popup off, so `tick` keeps
        the line under the graphs current."""
        self.covered = covered
        if h is None:
            self.hide()
            return
        self._where = (plot, on_spectrum, QPointF(pos))
        self._at = time.perf_counter()
        if self._wanted():
            self._show(plot, pos, h)
        elif self.item.isVisible():
            self.item.hide()

    def _show(self, plot, pos: QPointF, h) -> None:
        v = self.view
        self.item.set_text(popup_text(h, v.mode, v.live, v.display))
        r = plot.vb.sceneBoundingRect()
        w, ht = self.item.rect.width(), self.item.rect.height()
        x = pos.x() + GAP_PX
        if x + w > r.right():                     # the right edge: the left side of the pointer
            x = pos.x() - GAP_PX - w
        y = pos.y() - GAP_PX - ht
        if y < r.top():                           # the top edge: below the pointer
            y = pos.y() + GAP_PX
        if self.item.pos() != QPointF(x, y):
            self.item.setPos(x, y)
        if not self.item.isVisible():
            self.item.show()

    def tick(self) -> None:
        """Live, every frame: the picture (and the spectrum) move under a still pointer; re-read its value
        at most every REFRESH_S, for the popup and the view's `hovered` (the line under the graphs)."""
        if self._where is None:
            return
        now = time.perf_counter()
        if now - self._at < REFRESH_S:
            return
        self._at = now
        plot, on_spectrum, pos = self._where
        view = self.view
        if not plot.vb.sceneBoundingRect().contains(pos):
            view.hide_hover()
            view.hovered.emit(None)
            return
        p = plot.vb.mapSceneToView(pos)
        h = view._hover(p.x(), p.y(), on_spectrum)
        view.hovered.emit(h)
        if h is not None and self._where is not None and self._wanted():
            self._show(plot, pos, h)
