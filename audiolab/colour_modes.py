"""Colour-mode extras shared by the live window, the recording viewer, the CLI and MCP (no Qt).

- Auto range (off by default): the top sits AUTO_HEADROOM_DB above the loudest recent value (live: the
  newest AUTO_RECENT_S, eased with AUTO_EASE_S; a recording: its whole picture at once). Absolute spans
  AUTO_RANGE_DB; other modes keep their own width.
- Rolling Changes: each row's median over the N s before each pixel column, instead of the frozen baseline (the
  default, since loud moments leave a fake quieter shadow in the rolling one).
- Unusual: how far each pitch sits above its normal level (the Room monitor's, or a recording's own).
- `migrate_tones_range` moves a saved old Tones default (0…40 dB) to the current 6…40 dB.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from .dsp import (ABSOLUTE, AUTO_EASE_S, AUTO_HEADROOM_DB, AUTO_RANGE_DB, DEFAULT_RANGES, EMPTY_DB,
                  OLD_TONES_RANGE, RETAIN_S, TONES, median_last)

ROLLING_STEP_S = 0.5            # rolling Changes: each row's reference is refreshed this often…
ROLLING_SAMPLES = 64            # …as its median over up to this many stored columns of the N s before
ROLLING_MIN_S, ROLLING_MAX_S = 2.0, 60.0
NORMAL_PERCENTILE = 20.0        # a recording's own "normal" level per row (CLI Unusual without a saved normal)
_NODATA = EMPTY_DB + 5.0        # as spectrogram.NODATA: stored values below this mean nothing was recorded


# ---- auto range -----------------------------------------------------------------------------------
def auto_target(mode: int, peak: float, width: float) -> tuple[float, float]:
    """The range Auto aims for given the loudest recent value `peak` (in the mode's units) and the
    mode's fixed range `width` (dB): the top AUTO_HEADROOM_DB above the peak; Absolute AUTO_RANGE_DB
    deep, other modes `width` deep."""
    top = float(peak) + AUTO_HEADROOM_DB
    return top - (AUTO_RANGE_DB if mode == ABSOLUTE else float(width)), top


def ease(current: tuple[float, float] | None, target: tuple[float, float],
         dt: float | None) -> tuple[float, float]:
    """One step of the live range easing towards `target` after `dt` seconds (None: jump there)."""
    if current is None or dt is None:
        return float(target[0]), float(target[1])
    a = 1.0 - math.exp(-max(0.0, dt) / AUTO_EASE_S)
    return tuple(float(c + a * (t - c)) for c, t in zip(current, target))


# ---- Tones' standard range --------------------------------------------------------------------------
def migrate_tones_range(lo: float, hi: float) -> tuple[float, float]:
    """A saved Tones range: the old standard 0…40 dB becomes the new one; anything else is kept."""
    if (float(lo), float(hi)) == OLD_TONES_RANGE:
        return DEFAULT_RANGES[TONES]
    return float(lo), float(hi)


# ---- rolling Changes ------------------------------------------------------------------------------
def rolling_step(t) -> np.ndarray:
    """Moments (column clock) to rolling-reference steps."""
    return np.floor(np.asarray(t, float) / ROLLING_STEP_S).astype(np.int64)


def rolling_baseline(store, step: int, seconds: float) -> np.ndarray | None:
    """Each of the store's rows' median level over the `seconds` before step * ROLLING_STEP_S (column
    clock), float32; None if nothing was recorded then. Cached on the store per (step, seconds) once all
    its columns are in, until the history is re-analysed."""
    cache = store.rolling_cache
    if cache.get("version") != store.version:
        cache.clear()
        cache["version"] = store.version
    key = (int(step), round(float(seconds), 3))
    hit = cache.get(key, cache)                 # the GUI (spectrum line) and the analysis thread share it
    if hit is not cache:
        return hit
    t1 = step * ROLLING_STEP_S
    want_hi = int(math.floor(store.position(t1)))
    m_hi = min(want_hi, store.done - 1)
    m_lo = max(int(math.floor(store.position(t1 - seconds))) + 1, store._oldest())
    b = None
    if m_hi >= m_lo:
        ms = np.unique(np.linspace(m_lo, m_hi, min(ROLLING_SAMPLES, m_hi - m_lo + 1)).round().astype(np.int64))
        cols = store.take(ms).astype(np.float32)
        cols = cols[cols.max(axis=1) > _NODATA]
        if len(cols):
            b = median_last(np.ascontiguousarray(cols.T)).astype(np.float32)
    if want_hi <= store.done - 1:               # complete: it never changes again
        cache[key] = b
        if len(cache) > 2 * RETAIN_S / ROLLING_STEP_S + 64:
            for old in sorted(k for k in list(cache) if k != "version")[:len(cache) // 4]:
                cache.pop(old, None)
    return b


def rolling_rows(store, t: np.ndarray, seconds: float, on_rows, height: int) -> np.ndarray:
    """(len(t), height) rolling reference for pixel columns centred at `t`: each one's step's reference
    (the first moments, with nothing before them, take the next one known) mapped to the picture's
    `height` rows by `on_rows`; NaN where there is none."""
    steps = rolling_step(t)
    out = np.full((len(steps), height), np.nan, np.float32)
    for s in np.unique(steps):
        for ahead in range(max(1, int(seconds / ROLLING_STEP_S))):
            b = rolling_baseline(store, int(s) + ahead, seconds)
            if b is not None:
                out[steps == s] = on_rows(b)
                break
    return out


def rolling_average(store, t1: float, seconds: float) -> np.ndarray | None:
    """The spectrum panel's grey reference in rolling Changes: each row's median over the `seconds`
    before `t1` (dB/Hz on the store's rows), as the picture compares with."""
    return rolling_baseline(store, int(rolling_step(t1)), seconds)


# ---- Unusual --------------------------------------------------------------------------------------
def normal_on_rows(freqs_hz, level_db, rows_hz: np.ndarray) -> np.ndarray:
    """A normal level (dB/Hz at `freqs_hz`) on other rows, interpolated in log-frequency, ends held."""
    f = np.asarray(freqs_hz, float)
    v = np.asarray(level_db, float)
    keep = (f > 0) & np.isfinite(v)
    f, v = f[keep], v[keep]
    if not len(f):
        raise ValueError("a normal needs at least one level at a positive frequency")
    order = np.argsort(f)
    x = np.log(np.maximum(np.asarray(rows_hz, float), 1e-6))
    return np.interp(x, np.log(f[order]), v[order]).astype(np.float32)


def recording_normal(store) -> np.ndarray | None:
    """A recording's own normal: each row's NORMAL_PERCENTILE-th percentile over its recorded columns."""
    cols = store.take(np.arange(max(store._oldest(), 0), store.done)).astype(np.float32)
    cols = cols[cols.max(axis=1) > _NODATA] if len(cols) else cols
    if not len(cols):
        return None
    return np.percentile(cols, NORMAL_PERCENTILE, axis=0).astype(np.float32)


def monitor_normal(when: datetime) -> tuple[np.ndarray, np.ndarray] | None:
    """The Room monitor's saved normal (freqs_hz, level_db) for the hour of `when`, or None when nothing
    is learnt yet or its file can't be read."""
    from . import monitor
    try:
        return monitor.normal_for(when)
    except (OSError, ValueError, KeyError) as e:
        print(f"Couldn't read the Room monitor's normal for Unusual ({e})", file=sys.stderr)
        return None


def recording_start(path, duration_s: float) -> datetime | None:
    """When a recording file began: its last change minus its length (files are written as they end)."""
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime - duration_s)
    except (OSError, ValueError, OverflowError):
        return None
