"""The Doom-through-sound window: the client's first-person view, rebuilt only from what the mic heard, scaled to
fit (4:3, like Doom on a CRT), with prompts on top. Esc quits, F11 toggles full screen; the game itself is played
from a controller app that sends button tones (see `sounddoom`, `controltones`)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QMainWindow, QWidget

from . import theme
from .sounddoom import SoundDoom

FRAME_MS = 16
ASPECT = 4 / 3


class DoomView(QWidget):
    """Draws the latest frame (nearest-neighbour, letterboxed) and the prompt lines."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._image: QImage | None = None
        self._lines: list[str] = []

    def set_frame(self, frame: np.ndarray | None) -> None:
        if frame is not None:
            frame = np.ascontiguousarray(frame)
            h, w, _ = frame.shape
            self._image = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.update()

    def set_lines(self, lines: list[str]) -> None:
        self._lines = list(lines)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("black"))
        if self._image is not None:
            w, h = self.width(), self.height()
            tw = min(w, h * ASPECT)
            th = tw / ASPECT
            p.drawImage(QRectF((w - tw) / 2, (h - th) / 2, tw, th), self._image)
        if self._lines:
            font = QFont(self.font())
            font.setPointSizeF(max(11.0, self.height() / 40))
            font.setBold(True)
            p.setFont(font)
            fm = p.fontMetrics()
            pad = fm.height() * 0.6
            width = max(fm.horizontalAdvance(s) for s in self._lines) + 2 * pad
            height = fm.height() * len(self._lines) + 2 * pad
            box = QRectF((self.width() - width) / 2, self.height() * 0.08, width, height)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 190))
            p.drawRoundedRect(box, 8, 8)
            p.setPen(QColor(theme.TEXT))
            y = box.top() + pad
            for line in self._lines:
                p.drawText(QRectF(box.left(), y, width, fm.height()), Qt.AlignmentFlag.AlignCenter, line)
                y += fm.height()
        p.end()


class SoundDoomWindow(QMainWindow):
    def __init__(self, game: SoundDoom):
        super().__init__()
        self.game = game
        self.setWindowTitle("Audio Lab: Doom through sound")
        self.view = DoomView()
        self.setCentralWidget(self.view)
        self._lines: list[str] | None = None
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self._next_frame)
        self._timer.start()
        self._closed = False

    def _next_frame(self) -> None:
        frame = self.game.picture()
        if frame is not None:
            self.view.set_frame(frame)
        lines = self.game.overlay()
        if lines != self._lines:
            self._lines = lines
            self.view.set_lines(lines)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif event.key() == Qt.Key.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if not self._closed:
            self._closed = True
            self._timer.stop()
            self.game.close()
        super().closeEvent(event)


def play(game: SoundDoom) -> dict:
    """Open the window (maximised), run the game until the window closes, return `game.summary()`."""
    from .lab import qt_app
    app = qt_app(offscreen=False)
    app.setWindowIcon(theme.app_icon())
    win = SoundDoomWindow(game)
    game.start()
    win.showMaximized()
    app.exec()
    win.close()
    return game.summary()
