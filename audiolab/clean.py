"""Clean and Hide insignificant (`Display.clean`, `Display.hide_insignificant`); pure numpy.

`Cleaner.columns` works on the stored columns (dB per Hz on the store's rows) before they are mapped to pixel
rows and before the Tones / Changes / Unusual references are subtracted, so every mode and picture draws the
same values. The stored columns are never changed: both options off gives the raw picture back, bit for bit.

Noise model: steady noise's Hann periodogram values scatter ~5.6 dB whatever the level (`noise_stats`; pooled
stores less); the Tones background gives each cell's noise level, and a cell S times above it (power ratio)
scatters about `spread * sqrt(2S + 1) / (S + 1)`.
Clean: an edge-preserving average in dB over ±2 slices (Tukey biweight to `MATCH_Z`, judged on a 3-row guide;
a side matching clearly worse fades out, so onsets stay sharp), then over ±2 rows (stricter `PITCH_Z`). Noise
smooths, tones keep their level and width, sweeps and edges never match. Averaging in dB keeps noise's mean
brightness, so references measured on the raw values still compare. Live, the newest columns are cleaned once
with only the slices that exist (past-only at the edge); a recording or a recomputed live picture uses both sides.
Hide insignificant: cells noise alone reaches less than ~1 % of the time (`FALSE_ALARM_Z`) stay; the rest drop
to the noise's mean level minus `FADE_DB` (Changes draws them as no change), except rows next to one that stays.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .dsp import EMPTY_DB, FLOOR_DB

RADIUS = 2                       # slices and rows on each side
SPATIAL = {1: 1.0, 2: 1.0}       # weight by distance (slices or rows): all alike; similarity alone keeps edges
MATCH_Z = 5.0                    # time pass: a neighbour this many sigma away from the centre gets no weight
PITCH_Z = 2.5                    # pitch pass: stricter, so a weak steady tone isn't spread over its Hann sidelobes
GUIDE_VAR = 0.5                  # variance of the 3-row guide relative to a single cell (neighbouring bins overlap)
SIDE_KEEP, SIDE_DROP = 0.3, 0.7  # one-sided rule: a side matching this much worse than the other is faded…dropped
ROWS_REACH = RADIUS + 2          # a cleaned / faded row depends on the rows this far either side (pitch pass, its
                                 # guide's neighbouring rows, Hide's kept neighbours)
TIME_VAR = 1.5                   # the time pass's result scatters this many times more than its weights alone
                                 # predict (overlapping slices; weights favour the centre's value): measured on noise
CLEAN_SPREAD = 0.40              # Hide insignificant: cleaned noise scatters this fraction of a single value's spread
                                 # with its whole neighbourhood present (measured 0.39 Standard, 0.42 Detail)
FALSE_ALARM_Z = 2.326            # Hide insignificant: noise alone exceeds the threshold 1 % of the time
FADE_DB = 30.0                   # Hide insignificant: faded cells sit this far below the noise's mean level
CHUNK = 32                       # stored columns cleaned at a time (small arrays stay in the CPU cache)
DENSE = 2.0                      # a sampled picture wanting at least 1 in DENSE columns cleans all of them instead
_NODATA = EMPTY_DB + 5.0         # spectrogram.NODATA (not imported: spectrogram imports this module)
_DB = 10.0 / math.log(10.0)


class NoiseStats(NamedTuple):
    spread: float       # standard deviation of a stored noise value in dB
    mean_off: float     # its mean dB minus its median dB (the Tones background is a median)
    power_off: float    # its mean power in dB minus its median dB
    z_single: float     # a single value's 1 % false-alarm level: spreads above its mean dB


@lru_cache(maxsize=8)
def noise_stats(pool: int = 1) -> NoiseStats:
    """Steady noise as stored: each value the loudest of `pool` Hann periodogram values (1 = not pooled).
    Pool 1: spread 5.57 dB, mean -0.92 dB and mean power +1.59 dB re the median, 1 % level 1.65 spreads."""
    u = np.linspace(-30.0, 6.0, 200001)                 # ln(power / a single value's mean power)
    x = np.exp(u)
    pdf = pool * (-np.expm1(-x)) ** (pool - 1) * np.exp(-x) * x     # density in u
    du = u[1] - u[0]
    pdf /= pdf.sum() * du
    db = _DB * u
    mean = float((db * pdf).sum() * du)
    spread = math.sqrt(float(((db - mean) ** 2 * pdf).sum() * du))
    cdf = np.cumsum(pdf) * du
    median = float(db[np.searchsorted(cdf, 0.5)])
    q99 = float(db[np.searchsorted(cdf, 0.99)])
    mean_power = _DB * math.log(float((x * pdf).sum() * du))
    return NoiseStats(spread, mean - median, mean_power - median, (q99 - mean) / spread)


class Cleaner:
    """Clean and/or Hide insignificant for one ColumnStore (see the module docstring)."""

    def __init__(self, store, clean: bool = True, hide: bool = False):
        self.store, self.clean, self.hide = store, bool(clean), bool(hide)
        self.noise = noise_stats(int(store.pool))
        self.var_n = self.noise.spread ** 2
        # the Tones background (medians at anchor frequencies) onto every row, as one matrix product
        j, f = store.median.weights(store.grid.freqs)
        anchors = len(store.median.anchor_freqs)
        self._to_rows = np.zeros((anchors, store.rows), np.float32)
        r = np.arange(store.rows)
        np.add.at(self._to_rows, (j, r), 1.0 - f)
        np.add.at(self._to_rows, (np.minimum(j + 1, anchors - 1), r), f)
        # Hide insignificant: how many rows each row's pitch neighbourhood holds (fewer at the ends)
        self._rows_near = (1 + np.minimum(r, RADIUS) + np.minimum(store.rows - 1 - r, RADIUS)).astype(np.float32)

    def columns(self, ms: np.ndarray, stored: np.ndarray,
                rows: slice = slice(None)) -> tuple[np.ndarray, np.ndarray | None]:
        """Stored columns `ms` (sorted, unique) whose raw values are `stored` ((len(ms), rows) float32 dB)
        cleaned and/or with insignificant cells faded; columns with nothing recorded come back unchanged.
        Also returns which cells were faded ((len(ms), rows) bool; None without Hide insignificant).
        `rows`: only these rows of the store (`stored` holds them); within ROWS_REACH of either end of the
        range the results lack neighbours beyond it (a picture showing part of the rows asks for more)."""
        ms = np.asarray(ms, np.int64)
        if not len(ms) or stored.shape[1] < 1:
            return stored, (np.zeros(stored.shape, bool) if self.hide else None)
        span = int(ms[-1] - ms[0]) + 1
        if self.clean and len(ms) < span <= DENSE * len(ms):
            # most columns in the stretch are wanted: cleaning all of them (as neighbouring slices) is cheaper
            every = np.arange(ms[0], ms[-1] + 1)
            y, faded = self.columns(every, self.store.take(every, rows=rows).astype(np.float32), rows)
            return y[ms - ms[0]], (None if faded is None else faded[ms - ms[0]])
        out = np.empty_like(stored)
        faded = np.zeros(stored.shape, bool) if self.hide else None
        for a in range(0, len(ms), CHUNK):
            out[a:a + CHUNK], f = self._chunk(ms[a:a + CHUNK], stored[a:a + CHUNK], rows)
            if f is not None:
                faded[a:a + CHUNK] = f
        return out, faded

    # ---- one chunk of columns --------------------------------------------------------------------
    def _chunk(self, ms: np.ndarray, raw: np.ndarray, rows: slice) -> tuple[np.ndarray, np.ndarray | None]:
        st = self.store
        have = raw.max(axis=1) > _NODATA
        if not have.any():
            return raw, None
        if self.clean:
            n = len(ms)
            consecutive = ms[-1] - ms[0] + 1 == n
            if consecutive:                             # neighbours are slices
                ext = np.arange(ms[0] - RADIUS, ms[-1] + RADIUS + 1)

                def pick(a, dt):
                    return a[RADIUS + dt:RADIUS + dt + n]
            else:                                       # a zoomed-out picture samples the columns
                ext = np.unique((ms[:, None] + np.arange(-RADIUS, RADIUS + 1)).ravel())
                at = {dt: np.searchsorted(ext, ms + dt) for dt in range(-RADIUS, RADIUS + 1)}

                def pick(a, dt):
                    return a[at[dt]]
            x = st.take(ext, rows=rows).astype(np.float32)
            bg = (st.take(ext, bg=True).astype(np.float32) @ self._to_rows)[:, rows]
            y, near = self._clean(x, x.max(axis=1) > _NODATA, bg + np.float32(self.noise.power_off), pick,
                                  consecutive)
            bg = pick(bg, 0)
        else:
            bg = (st.take(ms, bg=True).astype(np.float32) @ self._to_rows)[:, rows]
            y, near = raw.copy(), None
        faded = self._hide(y, near, bg, rows) if self.hide else None
        if not have.all():
            y[~have] = raw[~have]
            if faded is not None:
                faded[~have] = False
        return y, faded

    def _var(self, level: np.ndarray, pn: np.ndarray, scale: float) -> np.ndarray:
        """`scale` times the expected scatter (variance, dB^2) of a single value at `level` dB over noise of
        mean power `pn`: spread^2 (2S + 1) / (S + 1)^2 = spread^2 u (2 - u), u = 1 / (S + 1)."""
        u = pn - level
        u *= np.float32(1.0 / _DB)
        np.minimum(u, 0.0, out=u)
        np.exp(u, out=u)
        v = np.subtract(np.float32(2.0), u)
        v *= u
        v *= np.float32(self.var_n * scale)
        return v

    @staticmethod
    def _match(d: np.ndarray, var: np.ndarray, spatial: float, z: float) -> np.ndarray:
        """Weights (in place of `d`) of neighbours `d` dB from the centre, `var` the variance of that
        difference: Tukey's biweight, 1 for no difference, 0 beyond `z` sigma."""
        d *= d
        d /= var
        d *= np.float32(-1.0 / z ** 2)
        d += 1.0
        np.maximum(d, 0.0, out=d)
        d *= d
        if spatial != 1.0:
            d *= np.float32(spatial)
        return d

    def _clean(self, x, valid, pn, pick, consecutive):
        """The two passes over the extended columns `x` (`pick(a, dt)`: rows of `a` dt columns from each
        centre). Returns the cleaned centre columns and how many slices each one's neighbourhood holds."""
        # ---- pass 1: along time, guided by each cell averaged with its neighbouring rows
        guide = x.copy()
        if x.shape[1] > 2:
            guide[:, 1:-1] += x[:, :-2]
            guide[:, 1:-1] += x[:, 2:]
            guide[:, 1:-1] *= np.float32(1.0 / 3.0)
        gvar = self._var(guide, pn, GUIDE_VAR)
        all_valid = bool(valid.all())
        vf = valid.astype(np.float32)[:, None]
        near = 1.0 + sum(pick(vf, dt) for dt in (-2, -1, 1, 2))
        w = {}
        if consecutive:                                 # each pair of columns d apart once, for both sides
            n = len(x) - 2 * RADIUS
            for d in (1, 2):
                pair = self._match(guide[d:] - guide[:-d], gvar[d:] + gvar[:-d], SPATIAL[d], MATCH_Z)
                if not all_valid:
                    pair *= (valid[d:] & valid[:-d]).astype(np.float32)[:, None]
                w[d], w[-d] = pair[RADIUS:RADIUS + n].copy(), pair[RADIUS - d:RADIUS - d + n].copy()
        else:
            gc, vc = pick(guide, 0), pick(gvar, 0)
            for dt in (-2, -1, 1, 2):
                w[dt] = self._match(pick(guide, dt) - gc, pick(gvar, dt) + vc, SPATIAL[abs(dt)], MATCH_Z)
                if not all_valid:
                    w[dt] *= pick(vf, dt)
        # one-sided windows: the side (before / after) matching clearly worse than the other fades out
        if all_valid:
            can_b = can_a = np.float32(SPATIAL[1] + SPATIAL[2])
        else:
            can_b = SPATIAL[1] * pick(vf, -1) + SPATIAL[2] * pick(vf, -2)
            can_a = SPATIAL[1] * pick(vf, 1) + SPATIAL[2] * pick(vf, 2)
        before = w[-1] + w[-2]
        after = w[1] + w[2]
        np.divide(before, can_b, out=before, where=can_b > 0)
        np.divide(after, can_a, out=after, where=can_a > 0)
        best = np.maximum(before, after)
        for mine, side in ((before, (-1, -2)), (after, (1, 2))):
            mine -= best
            mine += np.float32(SIDE_DROP)
            mine *= np.float32(1.0 / (SIDE_DROP - SIDE_KEEP))
            np.clip(mine, 0.0, 1.0, out=mine)
            for dt in side:
                w[dt] *= mine
        yt, den, tmp = pick(x, 0).copy(), np.ones_like(best), best
        for dt, wt in w.items():
            np.multiply(wt, pick(x, dt), out=tmp)
            yt += tmp
            den += wt
        qt = np.reciprocal(den, out=den)                # >= sum(w^2) / sum(w)^2 as every weight is <= 1
        yt *= qt

        # ---- pass 2: along pitch, on the time-smoothed values with their smaller scatter
        vt = self._var(yt, pick(pn, 0), TIME_VAR)
        vt *= qt
        y, den = yt.copy(), np.ones_like(yt)
        for d in (1, 2):                                # each pair of rows d apart once, for both of them
            pair = self._match(yt[:, d:] - yt[:, :-d], vt[:, d:] + vt[:, :-d], SPATIAL[d], PITCH_Z)
            np.multiply(pair, yt[:, :-d], out=tmp[:, d:])
            y[:, d:] += tmp[:, d:]
            np.multiply(pair, yt[:, d:], out=tmp[:, :-d])
            y[:, :-d] += tmp[:, :-d]
            den[:, d:] += pair
            den[:, :-d] += pair
        np.reciprocal(den, out=den)
        y *= den
        return y, near

    def _hide(self, y: np.ndarray, near: np.ndarray | None, bg: np.ndarray, rows: slice) -> np.ndarray:
        """Fade (in place) cells noise alone would reach more than 1 % of the time, except the rows right
        next to a significant cell; `near`: how many slices each cleaned column's neighbourhood held (None:
        raw values); `rows`: the store's rows `y` holds. Returns which cells were faded."""
        ns = self.noise
        mean = bg + np.float32(ns.mean_off)             # the noise's mean dB level
        if near is None:
            r = np.float32(1.0)
        else:                                           # cleaned noise's spread, in single spreads
            full = (2 * RADIUS + 1) ** 2
            r = np.minimum(np.float32(CLEAN_SPREAD) * np.sqrt(full / (near * self._rows_near[rows])), 1.0)
        # the false-alarm level: a single value's exact one, approaching the normal one as averaging grows
        z = FALSE_ALARM_Z + (ns.z_single - FALSE_ALARM_Z) * r
        threshold = mean + np.float32(ns.spread) * r * z
        significant = y >= threshold
        # a significant cell's neighbouring rows (a tone's own Hann skirt) stay too: pixel rows are drawn
        # between two analysis rows, and a faded neighbour would darken a ridge lying between them
        keep = significant.copy()
        keep[:, 1:] |= significant[:, :-1]
        keep[:, :-1] |= significant[:, 1:]
        mean -= np.float32(FADE_DB)
        np.maximum(mean, np.float32(FLOOR_DB), out=mean)  # never below the quietest stored value (not "no data")
        faded = ~keep
        np.copyto(y, np.minimum(y, mean), where=faded)
        return faded
