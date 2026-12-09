"""The scrolling live picture, coloured once.

`LivePicture` runs on the analysis thread. It keeps the picture as a ring of pixel columns, each a fixed
slot of time (`dt` seconds), so scrolling only computes and colours the newest columns: colour indices
(see spectrogram.py) and, through the colour table, their RGB pixels. A colour column never changes
after it is drawn: the whole picture is recoloured only when the colour range or mode changes, and
recomputed only when the geometry (size, frequency view, seconds shown) or the analysis changes. The ring
holds MARGIN_S more than the screen shows, on the left, because the picture is drawn a little behind its
newest column (`DisplayClock`).

`RingImageItem` draws it on the GUI thread: two straight copies of the ring (oldest part, then newest)
at the screen's pixels, placed at the display clock's time, so it scrolls the same amount every frame
instead of jumping whenever a batch of columns arrives. While a new geometry is still being computed it
shows the old picture stretched into place.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter

from .clean import RADIUS
from .colour_modes import ROLLING_STEP_S
from .display import Display
from .dsp import CHANGES
from .spectrogram import ColumnStore, Raster

MARGIN_S = 0.25                 # the ring's columns beyond the screen's left edge, in seconds


@dataclass(frozen=True)
class Geometry:
    """What the picture covers: `width` x `height` pixels, frequency y0…y1 (plot coordinates), `span`
    seconds, one colour mode, drawn with `display` options."""
    width: int
    height: int
    y0: float
    y1: float
    span: float
    mode: int
    display: Display = Display()

    @property
    def dt(self) -> float:
        return self.span / self.width

    @property
    def columns(self) -> int:
        """The ring's pixel columns: the screen's width plus MARGIN_S (and the partly shown column)."""
        return self.width + math.ceil(MARGIN_S / self.dt) + 2


class LivePicture:
    """The live picture's pixels (analysis thread). `lock` guards the pixel ring against the GUI's
    painting; everything else is written by `update` only.

    A new geometry (or analysis, baseline, re-analysed history) never stalls the picture: the old pixels
    are moved into place at once where they still fit, the newest columns stay live, and the rest are
    recomputed newest first, CHUNK columns per update. Re-analysed history only redraws the pixel columns
    it reaches on screen (none while it is off screen)."""

    CHUNK = 96

    def __init__(self):
        self.lock = threading.Lock()
        self.geom: Geometry | None = None
        self.cols = 0                           # the ring's pixel columns (geom.columns)
        self.idx: np.ndarray | None = None      # (height, cols) colour indices, row 0 = y0, slot = q % cols
        self.rgb: np.ndarray | None = None      # (height, cols) 0xffRRGGBB, row 0 = y1 (image order)
        self.q_end = 0                          # pixel columns before this are drawn; q covers [q*dt, (q+1)*dt)
        self.now = 0.0                          # the picture's "now" (column clock): its newest column
        self.generation = 0                     # bumps whenever `rgb` is replaced or recoloured as a whole
        self._raster: Raster | None = None
        self._key: tuple | None = None          # (store, geometry): the pixels' layout
        self._content: tuple | None = None      # (history version, baseline): what the pixels show
        self._lut_key: tuple | None = None
        self._todo: tuple[int, int] | None = None   # columns [lo, hi) still to compute

    @property
    def complete(self) -> bool:
        return self._todo is None

    def update(self, store: ColumnStore, geom: Geometry, lut: np.ndarray, lut_key: tuple, now: float) -> bool:
        """Bring the picture up to `now`. `lut`: (256,) uint32 colours for the indices. Returns whether
        anything changed."""
        dt = geom.dt
        q_end = int(math.floor(now / dt)) + 1
        key, content = (id(store), geom), (store.version, store.baseline_epoch)
        if key != self._key or not 0 <= q_end - self.q_end < self.cols:
            n = geom.columns
            same_store = self._key is not None and self._key[0] == id(store)
            self._raster = Raster(store, geom.height, geom.y0, geom.y1, dt, geom.mode, geom.display)
            if same_store and content == self._content:
                idx, rgb = self._moved(geom, q_end, lut, lut_key)
            else:
                idx = np.zeros((geom.height, n), np.uint8)
                rgb = np.full((geom.height, n), lut[0], np.uint32)
            with self.lock:
                self.idx, self.rgb, self.geom, self.cols = idx, rgb, geom, n
                self.q_end, self.now = q_end, now
                self.generation += 1
            self._key, self._content, self._lut_key = key, content, lut_key
            self._todo = (q_end - n, q_end)
            self._fill(lut)
            return True
        changed = False
        if content != self._content:            # history re-analysed or a new baseline: recompute, newest first
            redo = self._redo(store, content, geom, q_end)
            self._content = content
            if redo is not None:
                todo = self._todo
                self._todo = redo if todo is None else (min(todo[0], redo[0]), max(todo[1], redo[1]))
        if lut_key != self._lut_key:            # new colours: recolour the whole picture, once
            rgb = np.take(lut, self.idx[::-1])
            with self.lock:
                self.rgb = rgb
                self.generation += 1
            self._lut_key = lut_key
            changed = True
        if now != self.now:
            redo = max(q_end - self.cols, int(math.floor(self.now / dt)))   # the newest pixel held the newest column
            self._write(redo, q_end, lut, (q_end, now))
            changed = True
        if self._todo is not None:
            self._fill(lut)
            changed = True
        return changed

    def _redo(self, store: ColumnStore, content: tuple, geom: Geometry, q_end: int) -> tuple[int, int] | None:
        """The pixel columns [lo, hi) to recompute for new content (None: nothing on screen changed). A
        new baseline redoes the whole picture; re-analysed history the columns it reaches: a pixel column
        lies between two stored columns, Clean looks RADIUS stored columns further, and rolling Changes
        compares with the N s before each moment (the first moments with the next reference known)."""
        lo, hi = q_end - self.cols, self.q_end
        span = store.rewritten_since(self._content[0]) if content[1] == self._content[1] else None
        if span is not None:
            m0, m1 = span
            if m1 <= m0:
                return None
            d, col = geom.display, store.pool * store.hop_s        # seconds per stored column
            pad = (2 + (RADIUS if d.clean else 0)) * col              # interpolation (and pooled columns' centres)
            if geom.mode == CHANGES and d.changes_rolling:
                pad += d.rolling_s + ROLLING_STEP_S
            lo = max(lo, int(math.floor((m0 * col - pad) / geom.dt)))
            hi = min(hi, int(math.ceil((m1 * col + pad) / geom.dt)))
        return (lo, hi) if hi > lo else None

    def _write(self, a: int, b: int, lut: np.ndarray, end: tuple[int, float] | None = None) -> None:
        """Compute and colour columns a…b-1; `end`: the new (q_end, now) when they scroll the picture, set
        together with their pixels (a paint in between would show them at the left edge)."""
        g, n = self.geom, self.cols
        cols = self._raster.indices(a * g.dt, b - a).T                       # (height, b - a)
        pixels = np.take(lut, cols[::-1])
        s = a % n                                # the ring's slots: one run, or two when it wraps around
        k = min(b - a, n - s)
        with self.lock:
            self.idx[:, s:s + k] = cols[:, :k]
            self.rgb[:, s:s + k] = pixels[:, :k]
            if k < b - a:
                self.idx[:, :b - a - k] = cols[:, k:]
                self.rgb[:, :b - a - k] = pixels[:, k:]
            if end is not None:
                self.q_end, self.now = end

    def _fill(self, lut: np.ndarray) -> None:
        """The next chunk of columns still to compute, newest first."""
        lo, hi = self._todo
        lo = max(lo, self.q_end - self.cols)    # columns that scrolled off need nothing
        hi = min(hi, self.q_end)
        if hi <= lo:
            self._todo = None
            return
        a = max(lo, hi - self.CHUNK)
        self._write(a, hi, lut)
        self._todo = (lo, a) if a > lo else None

    def _moved(self, geom: Geometry, q_end: int, lut: np.ndarray, lut_key: tuple) -> tuple[np.ndarray, np.ndarray]:
        """The current pixels moved into a new geometry (same analysis and colour mode), blank where they
        don't reach: a stand-in until the columns are recomputed. Returns (indices, pixels). A new
        frequency view keeps every column in its slot (only rows move), so pixels in the same colours are
        moved as they are instead of being looked up again."""
        old, g0, n0 = self.idx, self.geom, self.cols
        h, n = geom.height, geom.columns
        if g0.mode != geom.mode:
            return np.zeros((h, n), np.uint8), np.full((h, n), lut[0], np.uint32)
        ys = geom.y0 + (np.arange(h) + 0.5) * (geom.y1 - geom.y0) / h
        r = np.floor((ys - g0.y0) / (g0.y1 - g0.y0) * g0.height).astype(np.intp)
        rows = (r >= 0) & (r < g0.height)
        if not rows.any():
            return np.zeros((h, n), np.uint8), np.full((h, n), lut[0], np.uint32)
        r0, r1 = int(np.argmax(rows)), h - int(np.argmax(rows[::-1]))     # rows inside the old view: one run
        src = r[r0:r1]
        if geom.dt == g0.dt and n == n0:        # same columns: rows move, slots stay
            gone = np.r_[q_end - n:min(q_end, self.q_end - n), max(q_end - n, self.q_end):q_end] % n  # not held
            idx = np.zeros((h, n), np.uint8)
            idx[r0:r1] = old.take(src, axis=0)
            idx[:, gone] = 0
            if lut_key == self._lut_key:
                rgb = np.full((h, n), lut[0], np.uint32)
                rgb[h - r1:h - r0] = self.rgb.take(g0.height - 1 - src[::-1], axis=0)
                rgb[:, gone] = lut[0]
            else:
                rgb = np.take(lut, idx[::-1])
            return idx, rgb
        q = np.arange(q_end - n, q_end)
        q_old = np.floor((q + 0.5) * geom.dt / g0.dt).astype(np.intp)
        cols = (q_old >= self.q_end - n0) & (q_old < self.q_end)
        idx = np.zeros((h, n), np.uint8)
        if cols.any():
            moved = old.take(src, axis=0).take(q_old[cols] % n0, axis=1)
            idx[r0:r1, q[cols] % n] = moved
        return idx, np.take(lut, idx[::-1])

    def _snapshot(self) -> tuple[Geometry | None, np.ndarray | None, int]:
        """(geometry, indices, q_end) as one consistent set: a new geometry replaces all three together."""
        with self.lock:
            return self.geom, self.idx, self.q_end

    def index_at(self, t: float, y: float) -> int:
        """The colour index at time t (column clock) and frequency y (plot coordinates); 0 = none."""
        g, idx, q_end = self._snapshot()
        if g is None or not g.y0 <= y < g.y1:
            return 0
        n = idx.shape[1]
        q = int(math.floor(t / g.dt))
        if not q_end - n <= q < q_end:
            return 0
        r = int((y - g.y0) / (g.y1 - g.y0) * g.height)
        return int(idx[min(r, g.height - 1), q % n])

    def recent(self, seconds: float) -> np.ndarray | None:
        """Colour indices of the newest `seconds` (for Fit colours)."""
        g, idx, q_end = self._snapshot()
        if g is None:
            return None
        n = max(1, min(g.width, int(round(seconds / g.dt))))
        return idx[:, np.arange(q_end - n, q_end) % idx.shape[1]]


def rgb_table(colors: np.ndarray, background: tuple[int, int, int]) -> np.ndarray:
    """(256, 4) RGBA bytes to the (256,) 0xffRRGGBB table the ring uses; index 0 (nothing recorded)
    shows the plot background."""
    c = np.asarray(colors, np.uint32)
    lut = (0xFF000000 | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).astype(np.uint32)
    r, g, b = background
    lut[0] = 0xFF000000 | (r << 16) | (g << 8) | b
    return lut


class DisplayClock:
    """The time at the live picture's right edge, frame by frame. The picture's newest column arrives in
    steps (a batch of columns per analysis pass, picked up by whichever frame comes next), so showing it as
    it is makes the picture jump and stand still in turns. This clock runs steadily instead, LATENCY_S
    behind the newest column:
    - frames are timed by a smoothed frame clock (the average frame interval, nudged FOLLOW of the way
      towards the wall clock each frame), so a frame that runs a millisecond late doesn't scroll further;
    - how far the newest column runs ahead of the wall clock is learned from the earliest arrivals: when
      they come earlier the clock speeds up by at most CATCH_UP (a jump beyond JUMP_S, such as the end of
      a pause, is taken at once); when later it comes down by SETTLE_PER_S;
    - it never shows more than the picture has, never runs backwards and never falls more than MARGIN_S
      behind. A picture that stops (paused) is caught up with, then shown exactly as it is; one whose time
      goes backwards (a new timeline) is followed at once."""

    LATENCY_S = 0.04
    FOLLOW = 0.1
    CATCH_UP = 0.25                             # share of a frame's time the clock may gain per frame
    JUMP_S = 0.1
    SETTLE_PER_S = 0.05                         # how fast the learned lead comes down (seconds per second)

    def __init__(self):
        self.lead: float | None = None          # the newest column's time minus the wall clock, at the earliest
        self.shown: float | None = None
        self._t = 0.0                           # the last frame's wall-clock time…
        self._frame = 0.0                       # …and its smoothed time
        self._step: float | None = None         # the average frame interval

    def at(self, newest: float, t: float) -> float:
        """The time to show for a picture whose newest column is at `newest`, at wall-clock time `t`."""
        lead = newest - t
        if self.lead is None or self.shown is None or newest < self.shown:
            self.lead, self.shown, self._frame, self._step = lead, newest - self.LATENCY_S, t, None
            self._t = t
            return self.shown
        step = t - self._t
        if self._step is not None and self._step / 1.5 < step < 1.5 * self._step:
            self._step += 0.05 * (step - self._step)
            frame = self._frame + self._step
            frame += self.FOLLOW * (t - frame)
        else:                                   # the first frames, a stall or a new frame rate (30 -> 60 doubles
            self._step, frame = step, t         # or halves it): time afresh
        goal = max(lead, self.lead - self.SETTLE_PER_S * step)
        self.lead = goal if goal > self.lead + self.JUMP_S else min(goal, self.lead + self.CATCH_UP * step)
        self.shown = max(self.shown, min(newest, frame + self.lead - self.LATENCY_S), newest - MARGIN_S)
        self._t, self._frame = t, frame
        return self.shown


class RingImageItem(pg.GraphicsObject):
    """Draws a LivePicture in the plot: x is seconds relative to the display clock's time (0 = right edge)."""

    def __init__(self, picture: LivePicture):
        super().__init__()
        self.picture = picture
        self.clock = DisplayClock()
        self._snap: tuple | None = None         # (generation, image, geometry, columns, q_end) at the last sync
        self._rect = QRectF()
        self.shown_now = 0.0                    # the display clock's time at the last sync: the right edge
        self.painted_now: float | None = None   # …and at the last paint

    def sync(self, x0: float, x1: float) -> None:
        """Pick up the picture's newest state and advance the display clock; call once per frame. x0…x1:
        the seconds the view shows, which bound the area repainted (the ring reaches past the left edge)."""
        pic = self.picture
        with pic.lock:
            g = pic.geom
            if g is None:
                return
            image = self._snap[1] if self._snap is not None and self._snap[0] == pic.generation else \
                pg.functions.ndarray_to_qimage(pic.rgb, QImage.Format.Format_RGB32)
            self._snap = (pic.generation, image, g, pic.cols, pic.q_end)
            newest = pic.now
        self.shown_now = self.clock.at(newest, time.perf_counter())
        n, q_end = self._snap[3], self._snap[4]
        left = max(x0, (q_end - n) * g.dt - self.shown_now)
        rect = QRectF(left, g.y0, max(0.0, min(x1, q_end * g.dt - self.shown_now) - left), g.y1 - g.y0)
        if rect != self._rect:
            self.prepareGeometryChange()
            self._rect = rect
        self.update()

    def boundingRect(self) -> QRectF:
        return QRectF(self._rect)

    def paint(self, p: QPainter, *_args) -> None:
        if self._snap is None:
            return
        pic = self.picture
        with pic.lock:
            generation, img, g, n, q_end = self._snap
            if pic.generation == generation:        # same pixels, maybe a few columns newer: show them all
                q_end = pic.q_end
            # (otherwise the snapshot's pixels are a replaced array that no longer changes)
            h, w = g.height, g.width
            # placed by its newest `w` columns (the screen's width), the older ones whole pixels to their left
            dev = p.transform().mapRect(QRectF((q_end - w) * g.dt - self.shown_now, g.y0, g.span, g.y1 - g.y0))
            split = q_end % n                           # slots split…n-1 hold the oldest columns
            p.save()
            p.resetTransform()
            sx = dev.width() / w
            if abs(sx - 1) < 1e-3 and abs(dev.height() - h) < 0.5:     # screen pixels: plain copies
                x0, y0 = round(dev.left()) - (n - w), round(dev.top())
                if split < n:
                    p.drawImage(x0, y0, img, split, 0, n - split, h)
                if split:
                    p.drawImage(x0 + n - split, y0, img, 0, 0, split, h)
            else:                                       # a new geometry is on its way: stretch this one
                old = QRectF(dev.left() - (n - w) * sx, dev.top(), (n - split) * sx, dev.height())
                if split < n:
                    p.drawImage(old, img, QRectF(split, 0, n - split, h))
                if split:
                    p.drawImage(QRectF(old.right(), dev.top(), split * sx, dev.height()), img,
                                QRectF(0, 0, split, h))
            p.restore()
        self.painted_now = self.shown_now
