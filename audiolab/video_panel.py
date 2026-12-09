"""The video above a recording's spectrogram: frames decoded on video.FrameServer's thread, drawn here.

The GUI thread only asks for a time (`set_time`), picks up the finished frame (a QTimer polls `latest()` while
a request is outstanding, so an idle panel costs nothing) and draws it letterboxed. Decoding and scaling to
the panel's size in device pixels happen on the server's thread.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from . import theme, video
from .widgets import muted_label

POLL_MS = 5                 # how often a waiting panel looks for its frame
GAP = 4                     # px between the picture and the caption


def describe(info: video.VideoInfo) -> str:
    """'1920×1080, 29.97 fps, h264' (the parts the file knows)."""
    parts = [f"{info.width}×{info.height}"]
    if info.fps:
        parts.append(f"{round(info.fps, 2):g} fps")
    if info.video_codec:
        parts.append(info.video_codec)
    return ", ".join(parts)


class VideoPanel(QWidget):
    """One video file's frames: `set_time(t)` shows the frame on screen at t seconds."""

    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.server = video.FrameServer(path)       # VideoError if the file has no video stream
        self.info = self.server.info
        self.time = 0.0                             # the newest time asked for
        self.frame: video.Frame | None = None       # the frame on screen
        self._image: QImage | None = None           # draws from self.frame.rgb (kept alive with it)
        self._size: tuple[int, int] | None = None   # device pixels of the newest request
        self._closed = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAccessibleName("Video")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(GAP)
        lay.addStretch(1)
        self.caption = muted_label(wrap=False)
        # the caption's text changes every frame: don't let it resize the panel or the splitter
        self.caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.caption)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self._poll)

    def sizeHint(self) -> QSize:
        return QSize(640, 400)

    def minimumSizeHint(self) -> QSize:
        return QSize(160, 120)

    def _area(self) -> QRect:
        """Where the picture goes (logical pixels): everything above the caption."""
        return QRect(0, 0, self.width(), max(0, self.height() - self.caption.sizeHint().height() - GAP))

    def set_time(self, t: float) -> None:
        self.time = max(0.0, float(t))
        self._request()

    def _request(self) -> None:
        area = self._area()
        if self._closed or area.width() < 1 or area.height() < 1:
            return                                   # not laid out yet: resizeEvent asks
        dpr = self.devicePixelRatioF()
        size = (max(1, round(area.width() * dpr)), max(1, round(area.height() * dpr)))
        f = self.frame
        if (f is not None and size == self._size and not self.timer.isActive()
                and f.t - 1e-6 <= self.time < f.end - 1e-6):
            return                                   # that frame is already on screen at this size
        self._size = size
        self.server.request(self.time, size)
        if not self.timer.isActive():
            self.timer.start()

    def _poll(self) -> None:
        done = not self.server.pending              # read first: once it's False, latest() answers the newest request
        frame = self.server.latest()
        changed = frame is not None and frame is not self.frame
        if changed:
            self.frame = frame
            rgb = frame.rgb
            self._image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
            self.update(self._area())
        if done:
            self.timer.stop()
        if changed or done:
            self._caption()

    def _caption(self) -> None:
        f, info = self.frame, self.info
        if self.server.error:
            self.caption.setText(f"Couldn't show the video at {self.time:.2f} s: {self.server.error}")
            return
        if f is None:
            self.caption.setText(describe(info).replace(", ", " · "))
            return
        count = f" of {info.frames}" if info.frames else ""
        self.caption.setText(f"{f.t:.2f} s · frame {f.index + 1}{count} · {describe(info).replace(', ', ' · ')}")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._request()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        area = self._area()
        p.fillRect(self.rect(), QColor(theme.PLOT_BG))
        img = self._image
        if img is None or area.isEmpty():
            return
        dpr = self.devicePixelRatioF()
        iw, ih = img.width(), img.height()
        w = min(area.width(), area.height() * iw / ih)            # letterboxed, aspect kept
        h = w * ih / iw
        x, y = (area.width() - w) / 2, (area.height() - h) / 2
        if round(w * dpr) == iw and round(h * dpr) == ih:          # decoded at this size: a plain copy
            img.setDevicePixelRatio(dpr)
            p.drawImage(QPointF(round(x), round(y)), img)
        else:                                                      # resized since (or small video): scale it
            img.setDevicePixelRatio(1.0)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(QRectF(x, y, w, h), img)

    def close(self) -> bool:
        """Stop polling and the decoder thread (joined)."""
        self._closed = True
        self.timer.stop()
        self.server.close()
        return super().close()
