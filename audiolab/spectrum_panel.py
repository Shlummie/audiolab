"""The live spectrum panel: what it shows, and its optional self-scaling dB axis (no Qt).

`spectrum/mode` LATEST (default) shows the newest analysis column exactly as the picture's newest column
has it (dB per Hz on the grid rows); AVERAGE shows the analyser's exponential average over the View page's
"Average" seconds (`ViewSettings.smooth_s`), so a stopped tone fades about 4.3 dB per that many seconds.
Peak hold keeps the maximum of whichever is shown. The dB axis is the Absolute colour range unless the
opt-in `AutoScale` (`spectrum/auto_scale`) is on: it widens at once to fit the curve and narrows only
after a narrower range has held for NARROW_AFTER_S.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .dsp import SpectrogramAnalyzer
from .spectrogram import NODATA

LATEST, AVERAGE = "latest", "average"
MODES = (LATEST, AVERAGE)
NARROW_AFTER_S = 3.0            # Auto-scale: the axis shrinks only once a narrower range has held this long


def title(mode: str, smooth_s: float, hold: bool) -> str:
    """The panel's title: what it shows."""
    what = f"average of {smooth_s:g} s" if mode == AVERAGE else "latest slice"
    return "SPECTRUM  ·  " + what + ("  ·  peak hold" if hold else "")


def latest_column(store) -> np.ndarray | None:
    """A ColumnStore's newest stored column (dB per Hz on the grid rows) as a float32 copy; None if it
    holds nothing yet."""
    col = store.take(np.array([store.done - 1]))[0].astype(np.float32)
    return col if float(col.max()) > NODATA else None


def column_at(tl, t: float) -> np.ndarray | None:
    """The live timeline's analysis column at `t` (column clock): the stored one if it is analysed, else
    analysed now from the kept samples like `Timeline.backfill` (paused after a settings change). None if
    those samples are no longer kept."""
    store = tl.store
    n = int(round(t / store.hop_s))
    if tl.fill_to <= n < store.done:
        col = store.take(np.array([n]))[0].astype(np.float32)
        if float(col.max()) > NODATA:
            return col
    if n < tl.prime and tl.raw.start == 0:
        s, an = 0, SpectrogramAnalyzer(tl.fs, tl.view)
    else:
        s = (n - tl.prime) * tl.hop
        if s < tl.raw.start:
            return None
        an = SpectrogramAnalyzer(tl.fs, tl.view, start=s, warm=True)
    n0, cols = an.process(tl.raw.segment(s, min(tl.raw.end, n * tl.hop + tl.lag + tl.hop)))
    i = n - n0
    return cols[i].astype(np.float32) if 0 <= i < len(cols) else None


class AutoScale:
    """The opt-in self-scaling dB axis for an absolute-level spectrum: right edge at least 5 dB above
    the recent peak, rounded up to 10 dB; left edge below the quietest 2 %; never touching the curve.
    An edge moves out to a wider target at once, and in to a narrower one only after it has held for
    NARROW_AFTER_S (the least narrowing seen meanwhile), then eases in."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.range: tuple[float, float] | None = None
        self._peak_recent = -math.inf
        self._narrow: dict[str, tuple[float, float]] = {}    # edge -> (narrower since, target)

    def update(self, v: np.ndarray, hv: np.ndarray | None = None, frozen: bool = False,
               now: float | None = None) -> tuple[float, float]:
        """The axis for the curve `v` (and peak hold `hv`) as shown; `frozen` (paused) jumps straight to
        the target."""
        top = float(np.max(v)) if hv is None else float(max(np.max(v), np.max(hv)))
        bottom = float(np.min(v))
        self._peak_recent = max(top, self._peak_recent - 0.15) if np.isfinite(self._peak_recent) else top
        right = math.ceil((self._peak_recent + 5) / 10) * 10
        left = math.floor((float(np.percentile(v, 2)) - 8) / 10) * 10
        left = min(left, right - 40, math.floor((bottom - 3) / 10) * 10)
        if self.range is None or frozen:
            self.range = (float(left), float(right))
            self._narrow.clear()
        else:
            a, b = self.range
            now = time.monotonic() if now is None else now
            a = self._settle("left", a, left, left < a, now)
            b = self._settle("right", b, right, right > b, now)
            self.range = (min(a, bottom - 3), max(b, top + 5))
        return self.range

    def _settle(self, edge: str, current: float, target: float, wider: bool, now: float) -> float:
        if wider or abs(target - current) < 0.1:
            self._narrow.pop(edge, None)
            return float(target)
        since, goal = self._narrow.get(edge, (now, target))
        goal = min(goal, target) if edge == "left" else max(goal, target)
        self._narrow[edge] = (since, goal)
        if now - since < NARROW_AFTER_S:
            return current
        step = current + 0.1 * (goal - current)
        return float(goal) if abs(goal - step) < 0.1 else step
