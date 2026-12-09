"""Full-screen black/white stripes for the screen side-channel ("zebra") experiment.

A screen redraws its rows one after another, refresh-rate times a second. Stripes that repeat every P
rows make the panel electronics' power draw pulse (rows ÷ P) × refresh times a second, which can leak
out as a faint tone (Genkin et al., "Synesthesia: Detecting Screen Content via Remote Acoustic Side
Channels", IEEE S&P 2019). The real tone sits a few percent higher, because every frame also has some
invisible blanking rows.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QScreen
from PySide6.QtWidgets import QLabel, QWidget

from . import theme
from .dsp import format_hz

PERIODS = (0, 8, 16, 24, 32, 40)    # stripe period in device pixels; 0 = plain white
BLANKING = 1.06                     # the tone can sit up to ~6 % above rows ÷ P × refresh


@dataclass(frozen=True)
class ScreenInfo:
    rows: int
    refresh: float

    @staticmethod
    def of(screen: QScreen) -> ScreenInfo:
        return ScreenInfo(round(screen.geometry().height() * screen.devicePixelRatio()), screen.refreshRate())

    def expected(self, period: int) -> tuple[float, float] | None:
        """Frequency range (Hz) where the stripe tone should appear."""
        if not period:
            return None
        base = self.rows / period * self.refresh
        return base, base * BLANKING


def screen_label(index: int, screen: QScreen) -> str:
    geo, dpr = screen.geometry(), screen.devicePixelRatio()
    name = f"{screen.manufacturer()} {screen.model()}".strip() or screen.name()
    main = " · main" if screen == QGuiApplication.primaryScreen() else ""
    return (f"{index + 1}. {name} · {round(geo.width() * dpr)}×{round(geo.height() * dpr)} "
            f"@ {screen.refreshRate():.0f} Hz{main}")


@dataclass(frozen=True)
class Pattern:
    period: int
    expected: tuple[float, float] | None
    label: str


class ZebraScreen(QWidget):
    """Shows the stripe patterns full screen on one monitor and steps through them."""

    patternChanged = Signal(object)   # Pattern
    closed = Signal()

    def __init__(self, screen: QScreen, hold_s: float, nyquist: float):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Audio Lab · stripes")
        self.target = screen
        self.info = ScreenInfo.of(screen)
        self.hold_s = hold_s
        self.nyquist = nyquist
        self.index = 0
        self.paused = False
        self._changed_at = time.monotonic()
        self._image: QImage | None = None
        self._image_key: tuple | None = None
        self._text = ""
        self.box = QLabel(self)
        self.box.setStyleSheet(f"background: {theme.PLATE_BG}; color: {theme.TEXT}; padding: 10px 14px;"
                               f"border: 1px solid {theme.BORDER}; border-radius: 8px; font-size: 11pt;")
        self.box.setWordWrap(True)
        self.box.setFixedWidth(600)
        self.box.move(16, 16)
        self.setCursor(Qt.CursorShape.BlankCursor)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        geo = self.target.geometry()
        self.move(geo.topLeft())
        self.resize(geo.size())
        self.showFullScreen()
        self.raise_()
        self.activateWindow()
        self._timer.start()
        self._announce()

    def step(self, delta: int) -> None:
        self.index = (self.index + delta) % len(PERIODS)
        self._changed_at = time.monotonic()
        self.update()
        self._announce()

    def show_period(self, period: int) -> None:
        """Show one pattern (0 = plain white). With hold_s = inf it stays until the next call: experiments
        switch the stripes on and off themselves."""
        self.index = PERIODS.index(period)
        self._changed_at = time.monotonic()
        self.update()
        self._announce()

    def _announce(self) -> None:
        period = PERIODS[self.index]
        self._update_box()
        self.patternChanged.emit(Pattern(period, self.info.expected(period),
                                         f"stripes {period} px" if period else "plain white"))

    def _tick(self) -> None:
        if not self.paused and time.monotonic() - self._changed_at >= self.hold_s:
            self.step(1)
        else:
            self._update_box()

    def _update_box(self) -> None:
        period = PERIODS[self.index]
        grey = f"color: {theme.MUTED}"
        lines = []
        if period:
            lo, hi = self.info.expected(period)
            lines.append(f"<b>Stripes every {period} pixels</b>: look for a tone near <b>{format_hz(lo)}</b> "
                         f"(up to about {format_hz(hi)})")
            lines.append(f"<span style='{grey}'>{self.info.rows} screen rows ÷ {period} × "
                         f"{self.info.refresh:.0f} Hz refresh. The real tone often sits a few % higher.</span>")
            if lo > self.nyquist:
                lines.append(f"<span style='color: {theme.WARN}'>That is higher than your mic can record "
                             f"({format_hz(self.nyquist)} max). The wider stripes will land lower.</span>")
        else:
            lines.append("<b>Plain white</b>: the baseline. The stripe tone should disappear.")
        if self.experiment_mode:
            status = "switched by the experiment"
            keys = "H hide box · Esc stop"
        else:
            left = max(0, int(self.hold_s - (time.monotonic() - self._changed_at) + 0.999))
            status = "paused" if self.paused else f"next pattern in {left} s"
            keys = "Space pause · ← → change · H hide box · F11 full screen · Esc or double-click close"
        lines.append(f"<span style='{grey}'>Pattern {self.index + 1} of {len(PERIODS)} · {status}<br>{keys}</span>")
        text = "<br>".join(lines)
        if text != self._text:
            self._text = text
            self.box.setText(text)
            self.box.adjustSize()

    def _stripes(self) -> QImage:
        dpr = self.devicePixelRatioF()
        w, h = max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr))
        period = PERIODS[self.index]
        key = (w, h, dpr, period)
        if key != self._image_key:
            rows = np.full(h, 255, np.uint8)
            if period:
                rows[(np.arange(h) % period) < period // 2] = 0
            pixels = np.ascontiguousarray(np.broadcast_to(rows[:, None], (h, w)))
            img = QImage(pixels.tobytes(), w, h, w, QImage.Format.Format_Grayscale8).copy()
            img.setDevicePixelRatio(dpr)
            self._image, self._image_key = img, key
        return self._image

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.drawImage(0, 0, self._stripes())
        p.end()

    @property
    def experiment_mode(self) -> bool:
        """hold_s = inf: an experiment switches the stripes (show_period), so the keys mustn't."""
        return self.hold_s == float("inf")

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if self.experiment_mode and key in (Qt.Key.Key_Space, Qt.Key.Key_Right, Qt.Key.Key_Left):
            event.accept()                      # ignored: the on/off rhythm belongs to the experiment
        elif key == Qt.Key.Key_Space:
            self.paused = not self.paused
            self._changed_at = time.monotonic()
            self._update_box()
        elif key == Qt.Key.Key_Right:
            self.step(1)
        elif key == Qt.Key.Key_Left:
            self.step(-1)
        elif key == Qt.Key.Key_H:
            self.box.setVisible(not self.box.isVisible())
        elif key == Qt.Key.Key_Escape:
            self.close()
        elif key == Qt.Key.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        else:
            super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.close()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.closed.emit()
        super().closeEvent(event)
