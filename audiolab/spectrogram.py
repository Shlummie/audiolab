"""The spectrogram behind the pictures, shared by the live window, the recording viewer and the CLI.

`ColumnStore` keeps an analyser's columns on its frequency rows (float16: the last five-plus minutes live,
or a whole recording, long ones pooling columns in twos, fours… keeping the loudest) and the colour modes'
references: each column's ±1/3-octave background (Tones), a frozen baseline of each row's median over one
stretch (Changes; frozen, so a loud moment leaves no "quieter" shadow; colour_modes.py adds a rolling
option) and a normal level per row (Unusual).

`Raster` turns a stretch of time into picture columns at the screen's pixel size the way Friture draws:
each pixel row is a straight line in dB between the two analysis rows around its frequency, and each pixel
column one between the two analysis columns around its moment. Nothing is averaged, pooled or blurred, so
every bin keeps its grain; zoomed out, the columns are sampled rather than pooled, as Friture does.
Pictures are uint8 colour indices: 0 = nothing recorded (or no baseline yet), 1…255 = values (`QUANT`), so
changing the colour range only changes the colour table. The scrolling live picture is in live_picture.py.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .clean import ROWS_REACH, Cleaner
from .colour_modes import normal_on_rows, rolling_rows
from .display import Display, friture_offset_for, level_offsets
from .dsp import (ABSOLUTE, CHANGES, EMPTY_DB, FIT_PERCENTILES, RETAIN_S, TONES, UNUSUAL, NeighbourhoodMedian,
                  SpectrogramAnalyzer, ViewSettings, median_last)

MAX_RECORDING_COLUMNS = 32768   # longer recordings pool columns in twos, fours… (about 11 min at 21 ms)
BASE_SAMPLES = 64               # Changes: a baseline is each row's median over up to this many columns
NODATA = EMPTY_DB + 5.0         # stored values below this mean nothing was recorded there
QUANT = {ABSOLUTE: (-170.0, 0.67), TONES: (-30.0, 0.4), CHANGES: (-40.0, 80.0 / 254),   # lo + i * step
         UNUSUAL: (-20.1, 0.3)}                         # Unusual: index 67 is exactly 0 dB (normal: black)
BLOCK_BYTES = 1 << 18          # pictures are computed in blocks of pixel columns about this big per array


class ColumnStore:
    """Spectrogram columns on the analyser's frequency rows, addressed by column index. Each stored
    column pools `pool` = 2**base analysis columns (1 live; more in long recordings), so stored column m
    is centred (m * pool + (pool - 1) / 2) * hop seconds after the stream or recording began."""

    def __init__(self, analyzer: SpectrogramAnalyzer, seconds: float = RETAIN_S, base: int = 0):
        self.grid = analyzer.grid
        self.rows = self.grid.rows
        self.hop_s = analyzer.hop_s
        self.median = NeighbourhoodMedian(self.grid.freqs, anchors=48, samples=32)
        self.base, self.pool = base, 1 << base
        self.cap = int(math.ceil(seconds / (self.hop_s * self.pool))) + 4
        self.data = np.full((self.cap, self.rows), EMPTY_DB, np.float16)
        self.top = np.full(self.cap, EMPTY_DB, np.float16)    # each stored column's loudest row (NODATA test)
        self.unfinite = 0                                   # stored columns holding a NaN or infinite value
        self.bg = np.full((self.cap, len(self.median.anchor_freqs)), EMPTY_DB, np.float16)
        self.end = analyzer.next_n                          # analysis columns end here (exclusive)
        self.done = self.end >> base                        # stored columns below this are final
        self._carry = np.zeros((0, self.rows), np.float32)  # pooled stores: analysis columns not yet pooled
        self._carry_start = self.end
        self.frozen: np.ndarray | None = None               # Changes: each row's baseline level
        self.baseline_span: tuple[float, float] | None = None
        self.version = 0                                    # bumps when stored columns change in place
        self._rewrites: deque = deque(maxlen=64)            # (version, m0, m1): the latest in-place rewrites
        self.baseline_epoch = 0                             # bumps when the Changes baseline changes
        self.friture_offset_db = friture_offset_for(analyzer)    # display units: dB/Hz + this = Friture's PSD dB
        self.normal: np.ndarray | None = None               # Unusual: each row's normal level
        self.rolling_cache: dict = {}                       # rolling Changes references (colour_modes.py)

    # ---- facts ---------------------------------------------------------------------------------
    @property
    def newest_s(self) -> float:
        """Centre time of the newest analysis column (the live picture's "now")."""
        return (self.end - 1) * self.hop_s

    def position(self, seconds):
        """Moments on the column clock as (fractional) stored-column positions."""
        return (np.asarray(seconds, float) / self.hop_s - (self.pool - 1) / 2) / self.pool

    def _oldest(self) -> int:
        return self.done - self.cap + 2

    # ---- writing -------------------------------------------------------------------------------
    def write(self, n0: int, cols: np.ndarray) -> None:
        """Store analysis columns n0, n0+1, … : new ones at the end, or older ones re-analysed in place."""
        if not len(cols):
            return
        if self.base:
            self._write_pooled(n0, cols)
            return
        n1 = n0 + len(cols)
        end = max(self.end, n1)
        oldest = end - self.cap + 2
        if n1 <= oldest:
            return
        if n0 < oldest:
            cols, n0 = cols[oldest - n0:], oldest
        older = n0 < self.end
        self._put(n0, cols)
        self.end = self.done = end
        if older:
            self.version += 1
            self._rewrites.append((self.version, n0, n1))

    def _write_pooled(self, n0: int, cols: np.ndarray) -> None:
        """Long recordings: pool analysis columns `pool` at a time, keeping the loudest."""
        if n0 != self._carry_start + len(self._carry):
            raise ValueError("pooled stores take columns in order")
        self._carry = np.concatenate((self._carry, cols))
        full = len(self._carry) // self.pool * self.pool
        if full:
            pooled = self._carry[:full].reshape(-1, self.pool, self.rows).max(axis=1)
            self._put(self._carry_start >> self.base, pooled)
            self._carry, self._carry_start = self._carry[full:], self._carry_start + full
        self.end = n0 + len(cols)
        self.done = self._carry_start >> self.base

    def finish(self) -> None:
        """A recording is complete: pool its last partial column."""
        if self.base and len(self._carry):
            m = self._carry_start >> self.base
            self._put(m, self._carry.max(axis=0, keepdims=True))
            self._carry = self._carry[:0]
            self.done = m + 1

    def _put(self, m0: int, cols: np.ndarray) -> None:
        slots = np.arange(m0, m0 + len(cols)) % self.cap
        top = cols.max(axis=1).astype(np.float16)  # rounding to float16 keeps the order: the stored values' max
        self.unfinite += (int(np.count_nonzero(~np.isfinite(top)))
                          - int(np.count_nonzero(~np.isfinite(self.top[slots]))))
        self.data[slots] = cols
        self.top[slots] = top
        self.bg[slots] = self.median.at_anchors(cols)

    # ---- reading -------------------------------------------------------------------------------
    def take(self, ms: np.ndarray, bg: bool = False, rows: slice = slice(None)) -> np.ndarray:
        """Stored columns `ms` (or their Tones backgrounds; `rows` of them), EMPTY where nothing is kept."""
        src = self.bg if bg else self.data
        ms = np.asarray(ms)
        out = np.full((len(ms), len(range(*rows.indices(src.shape[1])))), EMPTY_DB, np.float16)
        kept = (ms >= self._oldest()) & (ms < self.done)
        out[kept] = src[ms[kept] % self.cap, rows]
        return out

    def rewritten_since(self, version: int) -> tuple[int, int] | None:
        """The stored columns [m0, m1) changed in place since `version` (m0 == m1: none); None when
        that is no longer known (assume everything)."""
        spans = [(m0, m1) for v, m0, m1 in self._rewrites if v > version]
        if len(spans) != self.version - version:
            return None
        return (min(m0 for m0, _ in spans), max(m1 for _, m1 in spans)) if spans else (0, 0)

    # ---- Changes: the frozen baseline ------------------------------------------------------------
    def baseline(self) -> np.ndarray | None:
        """Each row's baseline level; None until one is set."""
        return self.frozen

    def set_baseline(self, span: tuple[float, float] | None) -> bool:
        """Freeze the Changes baseline: each row's median over t0…t1 (column clock), from up to
        BASE_SAMPLES stored columns. None clears it. False (and no change) if that stretch holds nothing."""
        if span is None:
            self.frozen, self.baseline_span = None, None
        else:
            t0, t1 = span
            reach = max(0.0, (self.pool * self.hop_s - (t1 - t0)) / 2)    # pooled columns wider than it: the nearest
            m_lo = max(int(math.ceil(self.position(t0 - reach))), self._oldest())
            m_hi = min(int(math.floor(self.position(t1 + reach))), self.done - 1)
            if m_hi < m_lo:
                return False
            ms = np.unique(np.linspace(m_lo, m_hi, min(BASE_SAMPLES, m_hi - m_lo + 1)).round().astype(int))
            cols = self.data[ms % self.cap].astype(np.float32)
            cols = cols[cols.max(axis=1) > NODATA]
            if not len(cols):
                return False
            self.frozen, self.baseline_span = median_last(np.ascontiguousarray(cols.T)), (t0, t1)
        self.baseline_epoch += 1
        return True

    # ---- Unusual: the normal level ----------------------------------------------------------------
    def set_normal(self, freqs_hz, level_db) -> None:
        """Unusual's reference: a normal level (dB/Hz re a full-scale sine) at `freqs_hz`, interpolated in
        log-frequency onto the store's rows; None clears it. Columns drawn from now on use it (the picture
        already drawn is not redrawn)."""
        if freqs_hz is None or level_db is None:
            self.normal = None
            return
        self.normal = normal_on_rows(freqs_hz, level_db, self.grid.freqs)

    def normal_rows(self) -> np.ndarray | None:
        """The normal level on the store's rows (float32 dB/Hz), None until one is set."""
        return self.normal


def analyse_recording(x: np.ndarray, fs: float, view: ViewSettings) -> tuple[SpectrogramAnalyzer, ColumnStore]:
    """Spectrogram of a whole recording (raises ValueError if the view can't work for it)."""
    an = SpectrogramAnalyzer(fs, view)
    columns = int(len(x) / an.hop) + 2
    base = 0
    while columns >> base > MAX_RECORDING_COLUMNS:
        base += 1
    store = ColumnStore(an, seconds=len(x) / fs + 2 * an.hop_s * (1 << base) + 1, base=base)
    step = max(an.hop, int(5 * fs) // an.hop * an.hop)
    for a in range(0, len(x), step):
        store.write(*an.process(x[a:a + step]))
    store.write(*an.flush())
    store.finish()
    return an, store


class Raster:
    """Picture columns for one geometry: `height` pixel rows spanning y0…y1 (plot coordinates), `dt`
    seconds per pixel column, one colour mode, drawn the way Friture draws (see the module docstring).
    Values are dB per hertz (Absolute), dB above the column's ±1/3-octave median (Tones) or dB against
    the frozen baseline (Changes)."""

    def __init__(self, store: ColumnStore, height: int, y0: float, y1: float, dt: float, mode: int,
                 display: Display | None = None):
        self.store, self.mode, self.dt = store, mode, dt
        self.display = display or Display()
        edges = np.linspace(y0, y1, height + 1)
        self.row_y = 0.5 * (edges[:-1] + edges[1:])
        freqs = store.grid.from_y(self.row_y)
        # each pixel row: the two analysis rows around its frequency, and how far it lies towards the upper
        rows = store.grid.freqs
        self._j = np.clip(np.searchsorted(rows, freqs, side="right") - 1, 0, max(len(rows) - 2, 0))
        self._j1 = np.minimum(self._j + 1, len(rows) - 1)
        gap = rows[self._j1] - rows[self._j]
        self._f = np.clip(np.divide(freqs - rows[self._j], gap, out=np.zeros(len(freqs)), where=gap > 0),
                          0.0, 1.0).astype(np.float32)
        if mode == TONES:
            self._aj, self._af = store.median.weights(freqs)
            self._aj1 = np.minimum(self._aj + 1, len(store.median.anchor_freqs) - 1)
        # Absolute levels in the chosen units (Friture's PSD dB) and/or A-weighted, per pixel row
        self._offsets = level_offsets(self.display, freqs, store.friture_offset_db) if mode == ABSOLUTE else None
        if self._offsets is not None and not self._offsets.any():
            self._offsets = None
        self._base: tuple[int, np.ndarray | None] | None = None     # (baseline epoch, rows)
        self._normal: tuple = (None, None)      # Unusual: (store's normal, on the pixel rows)
        # Clean / Hide insignificant work on the stored columns (clean.py); None = the raw picture
        self._cleaner = Cleaner(store, self.display.clean, self.display.hide_insignificant) \
            if self.display.clean or self.display.hide_insignificant else None
        # the analysis rows the pixel rows read, and each pixel row's two as positions in them
        r0, r1 = (int(self._j.min()), int(self._j1.max()) + 1) if len(self._j) else (0, 0)
        self._read = slice(r0, r1)
        self._rj, self._rj1 = self._j - r0, self._j1 - r0
        # pixel columns are worked through in blocks whose arrays stay small (in the CPU cache, and clear of
        # the page faults that fresh large arrays cost): `height` values per pixel column, and the stored
        # columns' read rows (up to two per pixel column when zoomed out)
        per_column = 4 * max(height, (r1 - r0) * min(2.0, dt / (store.hop_s * store.pool)))
        self._block = max(4, int(BLOCK_BYTES // max(per_column, 1)))
        # Clean / Hide insignificant: the rows they work on (those read, and those these depend on)
        self._clean_rows = slice(max(0, r0 - ROWS_REACH), min(store.rows, r1 + ROWS_REACH))

    def _on_rows(self, values: np.ndarray) -> np.ndarray:
        """dB on the analysis rows (last axis) to the pixel rows."""
        lo = values[..., self._j]
        return lo + (values[..., self._j1] - lo) * self._f

    def _read_rows(self, values: np.ndarray) -> np.ndarray:
        """`_on_rows` for (n, read rows) values: (n, height), computed the same way in place."""
        lo = values[:, self._rj]
        v = values[:, self._rj1]
        v -= lo
        v *= self._f
        v += lo
        return v

    def columns(self, t0: float, count: int) -> np.ndarray:
        """(count, height) values for pixel columns covering t0 + i*dt … t0 + (i+1)*dt on the column
        clock, each a straight line between the two stored columns around its middle; NaN where nothing
        was recorded."""
        out = np.empty((max(count, 0), len(self.row_y)), np.float32)
        for v, none in self._blocks(t0, count, out):
            if none.any():
                v[none] = np.nan
        return out

    def indices(self, t0: float, count: int) -> np.ndarray:
        """quantize(columns(t0, count), mode), bit for bit, a block at a time without the values in between."""
        out = np.empty((max(count, 0), len(self.row_y)), np.uint8)
        lo, step = QUANT[self.mode]
        # beyond the columns with nothing recorded (index 0 here), a value is NaN only where a Changes / Unusual
        # reference is missing or a stored value isn't finite
        nan_free = self.mode in (ABSOLUTE, TONES) and not self.store.unfinite
        c0 = 0
        with np.errstate(invalid="ignore"):
            for v, none in self._blocks(t0, count, None):
                c1 = c0 + len(v)
                gaps = none.any()
                if gaps:
                    v[none] = 0.0
                v -= lo
                v /= step
                np.rint(v, out=v)
                np.clip(v, 1, 255, out=v)
                if not nan_free:
                    v[np.isnan(v)] = 0
                q = out[c0:c1]
                q[...] = v
                if gaps:
                    q[none] = 0
                c0 = c1
        return out

    def _blocks(self, t0: float, count: int, out: np.ndarray | None):
        """The values of `columns` a block of pixel columns at a time: yields (values, columns with nothing
        recorded, whose values are still to be blanked). The values are rows of `out`, or (None) of one
        scratch block that the next block reuses."""
        st = self.store
        if count <= 0:
            return
        scratch = np.empty((min(count, self._block), len(self.row_y)), np.float32) if out is None else None
        t = t0 + (np.arange(count) + 0.5) * self.dt
        pos = st.position(t)
        k = np.floor(pos).astype(np.int64)
        a = (pos - k).astype(np.float32)[:, None]
        # the stored columns around each moment, ms = every k and k + 1 in order (k never decreases), and each
        # pixel column's lower one as an index into ms (its upper one is the next)
        step = np.empty(count, bool)
        step[0] = True
        np.not_equal(k[1:], k[:-1], out=step[1:])
        ks = k[step]
        both = np.empty(2 * len(ks), np.int64)
        both[0::2], both[1::2] = ks, ks + 1
        new = np.empty(len(both), bool)
        new[0] = True
        np.not_equal(both[1:], both[:-1], out=new[1:])
        ms = both[new]
        lower = (np.cumsum(new) - 1)[2 * (np.cumsum(step) - 1)]
        kept = (ms >= st._oldest()) & (ms < st.done)
        slots = ms % st.cap
        stored = hidden = None                  # rolling Changes: which stored cells Hide insignificant faded
        read = self._read                       # the rows of `stored` (or the store) the pixel rows read
        if self._cleaner is not None:          # cleaned / insignificant faded, before any reference
            # only the rows read and those their cleaned values depend on (all of them when a value isn't
            # finite: it would spread through the rows)
            rows = self._clean_rows if not st.unfinite else slice(0, st.rows)
            stored, faded = self._cleaner.columns(ms, st.take(ms, rows=rows).astype(np.float32), rows)
            if self.mode == CHANGES and faded is not None and faded.any():
                # faded cells show no change (0 dB, the neutral colour), not the fade's depth below the reference
                ref = self._changes_reference(ms)
                if ref is not None:
                    ref = ref[..., rows]
                    np.copyto(stored, ref, where=faded & ~np.isnan(ref))
                    hidden = faded if self.display.changes_rolling else None
            have = stored.max(axis=1) > NODATA  # (a recorded column's cleaned rows all stay above NODATA)
            read = slice(read.start - rows.start, read.stop - rows.start)
        else:                                   # a stored column is recorded in all its rows or none
            have = kept & (st.top[slots].astype(np.float32) > NODATA)
        bg = st.take(ms, bg=True).astype(np.float32) if self.mode == TONES else None
        for c0 in range(0, count, self._block):
            c1 = min(count, c0 + self._block)
            s0, s1 = int(lower[c0]), int(lower[c1 - 1]) + 2
            lo_i = lower[c0:c1] - s0
            hi_i = lo_i + 1
            hb = have[s0:s1]
            has_lo, has_hi = hb[lo_i], hb[hi_i]
            # a moment with only one neighbour recorded (the newest edge, a gap) holds that one
            lo_i, hi_i = np.where(has_lo, lo_i, hi_i), np.where(has_hi, hi_i, lo_i)
            if stored is not None:
                rows = stored[s0:s1, read]
            else:
                rows = st.data[slots[s0:s1], self._read].astype(np.float32)
                if not kept[s0:s1].all():
                    rows[~kept[s0:s1]] = EMPTY_DB
            on = self._read_rows(rows)
            v = out[c0:c1] if out is not None else scratch[:c1 - c0]
            low = np.take(on, lo_i, axis=0)
            np.take(on, hi_i, axis=0, out=v, mode="clip")       # (indices are in range: "clip" skips a copy)
            v -= low
            v *= a[c0:c1]
            v += low
            if self._offsets is not None:      # units / A-weighting (Absolute only)
                v += self._offsets
            if self.mode == TONES:
                b = _lerp(bg[s0:s1], lo_i, hi_i, a[c0:c1])
                low = b[:, self._aj]
                med = b[:, self._aj1]
                med -= low
                med *= self._af
                med += low
                v -= med
            elif self.mode == CHANGES and self.display.changes_rolling:    # vs the N s before each
                v -= rolling_rows(st, t[c0:c1], self.display.rolling_s, self._on_rows, len(self.row_y))
                if hidden is not None:          # wholly faded pixels show no change exactly: one across a step
                    # boundary compares with its own step's reference, not those its stored columns took
                    fz = _lerp(self._read_rows(hidden[s0:s1, read].astype(np.float32)), lo_i, hi_i, a[c0:c1])
                    v[(fz >= np.float32(1 - 1e-6)) & ~np.isnan(v)] = 0.0
            elif self.mode == CHANGES:
                v -= self._baseline_rows()
            elif self.mode == UNUSUAL:          # above each row's normal level (NaN without one)
                v -= self._normal_rows()
            yield v, ~(has_lo | has_hi)

    def _changes_reference(self, ms: np.ndarray) -> np.ndarray | None:
        """Changes: what stored columns `ms` are compared with, on the store's rows (NaN or None: nothing)."""
        st = self.store
        if self.display.changes_rolling:
            t = (ms * st.pool + (st.pool - 1) / 2) * st.hop_s
            return rolling_rows(st, t, self.display.rolling_s, lambda b: b, st.rows)
        return st.baseline()

    def _baseline_rows(self) -> np.ndarray:
        """The frozen baseline on the picture's rows (NaN everywhere without one)."""
        epoch = self.store.baseline_epoch
        if self._base is None or self._base[0] != epoch:
            b = self.store.baseline()
            self._base = (epoch, None if b is None else self._on_rows(b.astype(np.float32)))
        rows = self._base[1]
        return np.full(len(self.row_y), np.nan, np.float32) if rows is None else rows

    def _normal_rows(self) -> np.ndarray:
        """Unusual: the store's normal level on the picture's rows (NaN everywhere without one)."""
        n = self.store.normal_rows()
        if n is None:
            return np.full(len(self.row_y), np.nan, np.float32)
        if self._normal[0] is not n:
            self._normal = (n, self._on_rows(n).astype(np.float32))
        return self._normal[1]


def _lerp(values: np.ndarray, lo: np.ndarray, hi: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Rows lo and hi of `values` joined by a straight line, `a` of the way from lo to hi."""
    low = values[lo]
    return low + (values[hi] - low) * a


def quantize(values: np.ndarray, mode: int) -> np.ndarray:
    """Values to colour indices (0 = nothing recorded), a block at a time."""
    lo, step = QUANT[mode]
    values = np.asarray(values)
    out = np.empty(values.shape, np.uint8)
    flat, dest = values.reshape(-1), out.reshape(-1)
    n = BLOCK_BYTES // 4
    with np.errstate(invalid="ignore"):
        for a in range(0, flat.size, n):
            q = np.subtract(flat[a:a + n], lo)
            q /= step
            np.rint(q, out=q)
            np.clip(q, 1, 255, out=q)
            q[np.isnan(q)] = 0
            dest[a:a + n] = q
    return out


def value_of(index: int, mode: int) -> float | None:
    lo, step = QUANT[mode]
    return None if index <= 0 else lo + index * step


def fit_range(image: np.ndarray, mode: int) -> tuple[float, float] | None:
    """Fit colours: about the 1st to 99.9th percentile of a picture's values, rounded out to 10 dB
    (None if it holds nothing)."""
    hist = np.bincount(image.ravel(), minlength=256)[1:]
    total = hist.sum()
    if not total:
        return None
    cdf = np.cumsum(hist) / total
    lo = value_of(int(np.searchsorted(cdf, FIT_PERCENTILES[0] / 100)) + 1, mode)
    hi = value_of(int(np.searchsorted(cdf, FIT_PERCENTILES[1] / 100)) + 1, mode)
    lo, hi = math.floor(lo / 10) * 10.0, math.ceil(hi / 10) * 10.0
    return (lo, hi) if hi > lo else (lo, lo + 10.0)


def render(store: ColumnStore, t0: float, t1: float, width: int, height: int, y0: float, y1: float,
           mode: int, display: Display | None = None) -> np.ndarray:
    """A whole picture of t0…t1: (height, width) colour indices, row 0 at y0."""
    raster = Raster(store, height, y0, y1, (t1 - t0) / width, mode, display)
    return np.ascontiguousarray(raster.indices(t0, width).T)
