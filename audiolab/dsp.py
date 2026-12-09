"""Signal analysis for Audio Lab: the spectrogram analyser and the tone finder (no Qt).

Spectrogram: Hann-windowed FFT slices, all centred on the same moments, scaled as power spectral density
in dB per hertz relative to a full-scale sine, so every analysis agrees on the noise floor.
- *Standard* (the default) is Friture's FFT: 4096-sample slices (about 85 ms at 48 kHz) every quarter slice
  (75 % overlap), not zero-padded; its bins are the rows, so a picture can draw every bin as Friture does.
- *Custom*: the same with one slice length of your choice.
- *Detail*: one band per octave, the slice shrinking smoothly from ~300 ms at 50 Hz to ~20 ms at 20 kHz
  (low bands on a decimated signal), zero-padded 4x on a 10 ms hop; neighbouring bands crossfade in power
  over an octave. Its rows lie on a fixed grid (even on a log, Mel or linear axis), each the mean power
  over the row of the straight lines joining the bins (`RowAverage`).

Tones: ~100 ms slices of the DC-free signal averaged over ~0.5 s (or a whole recording); local maxima are
ranked by prominence (the peak minus the median within ±1/3 octave, its own bins left out) and refined by
parabolic interpolation. Tone levels are dBFS: a full-scale sine reads 0 dB.
"""

from __future__ import annotations

import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# ---- colour modes, thresholds, limits ------------------------------------------------------------
ABSOLUTE, TONES, CHANGES, UNUSUAL = 0, 1, 2, 3
MODE_KEYS = ("absolute", "tones", "changes", "unusual")
DEFAULT_RANGES = {ABSOLUTE: (-140.0, 0.0), TONES: (6.0, 40.0), CHANGES: (-20.0, 20.0),   # colour ranges (dB);
                  UNUSUAL: (0.0, 30.0)}                         # Absolute: Friture's -140…0 dB
OLD_TONES_RANGE = (0.0, 40.0)  # Tones' former standard range (saved settings holding it move to 6…40)
MEANINGS = ("loudness", "how far above nearby pitches", "louder/quieter than baseline",    # "colour = …"
            "how far above normal")
AUTO_HEADROOM_DB = 5.0         # Auto range: the top sits this far above the loudest value of the recent picture…
AUTO_RANGE_DB = 100.0          # …Absolute spans this much (other modes keep their own width)…
AUTO_RECENT_S = 10.0           # …live, "recent" = the newest this many seconds…
AUTO_EASE_S = 0.7             # …and the range eases towards it with this time constant (95 % in about 2 s)
BASELINE_S = 5.0               # free play: Set baseline takes this many newest seconds
FIT_RECENT_S = 10.0            # Fit colours looks at this many newest seconds…
FIT_PERCENTILES = (1.0, 99.9)  # …and spans these percentiles of their values, rounded out to 10 dB
CLEAR_TONE_DB = 10.0            # a peak this far above its surroundings is called a tone
FOUND_DB = 8.0                  # where a tone is expected (screen stripes) this much is enough
FLOORS = (20.0, 50.0, 100.0)    # lowest-frequency choices; the mic is rated from 50 Hz
DEFAULT_FLOOR = 50.0
SPAN_MIN_S, SPAN_MAX_S, SPAN_DEFAULT_S = 2.0, 300.0, 20.0
RETAIN_S = SPAN_MAX_S + 5.0     # spectrogram history kept
EMPTY_DB = -200.0               # no data
FLOOR_DB = -190.0               # the quietest value stored (digital silence)

# ---- spectrogram ---------------------------------------------------------------------------------
LOG, MEL, EVEN = "log", "mel", "even"                       # frequency axis
SCALES = (LOG, MEL, EVEN)
STANDARD, DETAIL, CUSTOM = "standard", "detail", "custom"   # how slices are cut
ANALYSES = (STANDARD, DETAIL, CUSTOM)
GRID_ROWS = 1024                # Detail's analysis rows; the picture maps rows onto its pixel rows
HOP_S = 0.01                    # Detail's hop; one-FFT analyses (Standard, Custom) hop a quarter slice
ZERO_PAD = 4                    # Detail (and the tone finder) zero-pad their slices 4x
STANDARD_WINDOW_S = 4096 / 48000                # Standard: 4096 samples at 48 kHz, about 85 ms (Friture's FFT)
DETAIL_AT = ((50.0, 0.3), (20000.0, 0.02))      # Detail: slice length (s) at two frequencies (Hz), a
DETAIL_LONGEST_S = 0.4                          # power law between them, never longer than this
DETAIL_CENTRE_HZ = 1000.0                       # Detail band centres: 1 kHz × 2^k, one per octave
SINE_POWER = 0.5                # mean power of a full-scale sine: the 0 dB reference
DC_CUTOFF_HZ = 10.0
SLOW_AVERAGE_S = 10.0           # the spectrum's "Changes" reference
_STOPBAND_DB = 90.0             # decimation filters
_BATCH = 256                    # slices per FFT batch
_PARALLEL_FROM = 32             # columns analysed at once from which the bands share worker threads
_STREAM = 1 << 19               # a whole stretch is averaged about this many samples at a time
_WORKERS = min(4, max(1, (os.cpu_count() or 2) // 2))     # worker threads for long stretches

# ---- tones ---------------------------------------------------------------------------------------
TONE_WINDOW_S = 0.1
TONE_AVERAGE_S = 0.5
TONE_MIN_HZ = 40.0
TONE_MAX_HZ = 20000.0
NEIGHBOURHOOD = 2.0 ** (1 / 3)  # ±1/3 octave
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


# ---- formatting -----------------------------------------------------------------------------------

def note_name(freq: float) -> str:
    """Nearest musical note with the offset in cents, e.g. 'A4 +3¢'."""
    if not freq > 0:
        return ""
    midi = 69 + 12 * math.log2(freq / 440.0)
    nearest = round(midi)
    cents = round((midi - nearest) * 100)
    name = f"{NOTE_NAMES[nearest % 12]}{nearest // 12 - 1}"
    return name if cents == 0 else f"{name} {cents:+d}¢"


def format_hz(freq: float) -> str:
    """'62.5 Hz', '440 Hz', '15,240 Hz'."""
    return f"{freq:.1f} Hz" if freq < 100 else f"{freq:,.0f} Hz"


def format_axis_hz(freq: float) -> str:
    """Compact axis label: '20', '500', '1k', '1.5k', '18.25k'."""
    if freq >= 1000:
        return f"{freq / 1000:.2f}".rstrip("0").rstrip(".") + "k"
    if freq >= 10:
        return f"{freq:.0f}"
    return f"{freq:.1f}".rstrip("0").rstrip(".")


def format_span(seconds: float) -> str:
    """Seconds shown: '2 s', '7.5 s', '45 s', '1:30', '5:00'."""
    if seconds < 59.5:
        return (f"{seconds:.0f} s" if seconds >= 9.95 or abs(seconds - round(seconds)) < 0.05
                else f"{seconds:.1f} s")
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:.3g} ms" if seconds < 1 else f"{seconds:.3g} s"


def _hz_label(freq: float) -> str:
    return f"{freq / 1000:g} kHz" if freq >= 1000 else f"{freq:g} Hz"


# ---- settings and results -------------------------------------------------------------------------

@dataclass(frozen=True)
class ViewSettings:
    fmin: float = DEFAULT_FLOOR     # lowest frequency shown (Hz)
    fmax: float = 20000.0           # highest frequency shown (Hz); clipped to half the sample rate
    scale: str = MEL                # frequency axis: LOG (musical), MEL (like hearing) or EVEN (linear)
    analysis: str = STANDARD        # STANDARD, DETAIL, or CUSTOM: one slice length (window_s)
    window_s: float = 0.05          # custom: slice length
    smooth_s: float = 1.0           # live: seconds averaged for the spectrum panel
    dc_block: bool = True           # ~10 Hz DC/rumble high-pass before the spectrogram (Friture: none)


@dataclass(frozen=True)
class Tone:
    freq: float                     # Hz
    level_db: float                 # dBFS (a full-scale sine = 0)
    prominence_db: float            # dB above the median within ±1/3 octave, its own bins left out


def detail_window_s(freq: float) -> float:
    """Detail's slice length at `freq` Hz: ~300 ms at 50 Hz shrinking smoothly to ~20 ms at 20 kHz."""
    (f0, t0), (f1, t1) = DETAIL_AT
    return min(DETAIL_LONGEST_S, t0 * (freq / f0) ** (math.log(t1 / t0) / math.log(f1 / f0)))


def hz_to_mel(freq):
    return 2595.0 * np.log10(1.0 + freq / 700.0)


def mel_to_hz(mel):
    return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)


# ---- building blocks ------------------------------------------------------------------------------

def median_last(values: np.ndarray):
    """np.median(values, axis=-1), bit for bit (NaN where a row holds one), but faster: one partition point
    (numpy's several are slow), the lower middle value being the largest one below it. Empty rows and dtypes
    other than float32 / float64 (float16 sums can overflow) go to np.median itself."""
    n = values.shape[-1]
    if n == 0 or values.dtype not in (np.float32, np.float64):
        return np.median(values, axis=-1)
    h = n // 2
    part = np.partition(values, h, axis=-1)
    mid = part[..., h]
    mid = (part[..., :h].max(axis=-1) + mid) / 2 if n % 2 == 0 else mid.copy()
    nan = np.isnan(values).any(axis=-1)
    if np.ndim(mid) == 0:
        return part.dtype.type(np.nan) if nan else mid
    mid[nan] = np.nan
    return mid


class FreqGrid:
    """Analysis rows from `lo` to `hi` Hz: either `rows` of them evenly spaced on the frequency axis
    (Detail; `edges` holds their edges in Hz), or at given frequencies (`freqs`: a one-FFT analysis's own
    bins). Plot coordinates are log10(Hz) on a LOG axis, mel on a MEL axis and Hz on an EVEN one."""

    def __init__(self, lo: float, hi: float, scale: str, rows: int = GRID_ROWS, freqs: np.ndarray | None = None):
        if scale not in SCALES:
            raise ValueError(f"Unknown frequency scale {scale!r}: use one of {', '.join(SCALES)}.")
        self.lo, self.hi, self.scale = float(lo), float(hi), scale
        self.y0, self.y1 = float(self.to_y(self.lo)), float(self.to_y(self.hi))
        if freqs is None:
            self.rows = int(rows)
            edge_y = np.linspace(self.y0, self.y1, self.rows + 1)
            self.row_y = 0.5 * (edge_y[:-1] + edge_y[1:])
            self.freqs = self.from_y(self.row_y)
            self.edges = self.from_y(edge_y)        # row edges in Hz
        else:
            self.freqs = np.asarray(freqs, float)
            self.rows = len(self.freqs)
            self.row_y = self.to_y(self.freqs)

    def to_y(self, freq):
        """Frequency (Hz) to plot coordinate."""
        if self.scale == LOG:
            return np.log10(freq)
        return hz_to_mel(freq) if self.scale == MEL else freq * 1.0

    def from_y(self, y):
        """Plot coordinate to frequency (Hz)."""
        if self.scale == LOG:
            return np.power(10.0, y)
        return mel_to_hz(y) if self.scale == MEL else y * 1.0


class RowAverage:
    """Puts values known at increasing positions onto increasing intervals as the mean, over each
    interval, of the straight lines joining the values: an interval narrower than the spacing reads the
    interpolated value, a wider one averages the values it spans (each by how much of the interval it
    covers). The end values hold beyond the first and last positions. Use it on power: noise averages
    smoothly and a tone keeps its energy."""

    def __init__(self, positions, edges):
        x = np.asarray(positions, float)
        e = np.asarray(edges, float)
        n, self.m = len(x), len(e) - 1
        pts = np.sort(np.concatenate((e, x[(x > e[0]) & (x < e[-1])])))
        s, t = pts[:-1], pts[1:]
        s, t = s[t > s], t[t > s]                       # pieces inside one interval and one line
        mid, length = 0.5 * (s + t), t - s
        row = np.clip(np.searchsorted(e, mid, side="right") - 1, 0, self.m - 1)
        j = np.searchsorted(x, mid, side="right") - 1
        lo, hi = np.clip(j, 0, n - 1), np.clip(j + 1, 0, n - 1)
        gap = x[hi] - x[lo]
        u = np.clip(np.divide(mid - x[lo], gap, out=np.zeros(len(mid)), where=gap > 0), 0.0, 1.0)
        key, inverse = np.unique(np.concatenate((row * n + lo, row * n + hi)), return_inverse=True)
        weights = np.bincount(inverse, weights=np.concatenate((length * (1 - u), length * u)))
        rows = key // n
        self.index = key % n
        self.weights = (weights / np.diff(e)[rows]).astype(np.float32)
        self.starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])   # every interval has some

    def __call__(self, values: np.ndarray, axis: int = -1) -> np.ndarray:
        a = np.asarray(values)
        last = axis in (-1, a.ndim - 1)
        if not last:
            a = np.moveaxis(a, axis, -1)
        out = np.add.reduceat(a[..., self.index] * self.weights, self.starts, axis=-1)
        return out if last else np.moveaxis(out, -1, axis)


class Resampler:
    """Puts values known at increasing positions onto increasing intervals: an interval holding one
    or more positions keeps the largest value (a click survives zooming out), an interval between
    positions gets a linear interpolation."""

    def __init__(self, positions, edges):
        src = np.asarray(positions, float)
        e = np.asarray(edges, float)
        self.n, self.m = len(src), len(e) - 1
        first = np.searchsorted(src, e[:-1], side="left")
        last = np.searchsorted(src, e[1:], side="left")
        pooled = last > first
        self.pool_dst = np.flatnonzero(pooled)
        self.pool_from = int(first[pooled][0]) if len(self.pool_dst) else 0
        self.pool_to = int(last[pooled][-1]) if len(self.pool_dst) else 0
        self.pool_starts = first[pooled] - self.pool_from
        self.lerp_dst = np.flatnonzero(~pooled)
        mid = 0.5 * (e[:-1] + e[1:])[~pooled]
        k = np.clip(np.searchsorted(src, mid, side="right") - 1, 0, max(self.n - 2, 0))
        k1 = np.minimum(k + 1, max(self.n - 1, 0))
        gap = src[k1] - src[k] if self.n else np.zeros(len(k))
        frac = np.divide(mid - src[k], gap, out=np.zeros(len(k)), where=gap > 0) if self.n else gap
        self.lerp_k, self.lerp_k1 = k, k1
        self.lerp_f = np.clip(frac, 0.0, 1.0).astype(np.float32)

    def __call__(self, values: np.ndarray, axis: int = -1) -> np.ndarray:
        a = np.asarray(values)
        axis %= a.ndim
        shape = list(a.shape)
        shape[axis] = self.m
        out = np.empty(shape, np.float32)

        def along(index):
            sel = [slice(None)] * a.ndim
            sel[axis] = index
            return tuple(sel)

        if len(self.pool_dst):
            seg = a[along(slice(self.pool_from, self.pool_to))]
            out[along(self.pool_dst)] = np.maximum.reduceat(seg, self.pool_starts, axis=axis)
        if len(self.lerp_dst):
            lo = np.take(a, self.lerp_k, axis=axis).astype(np.float32)
            hi = np.take(a, self.lerp_k1, axis=axis).astype(np.float32)
            f = self.lerp_f.reshape([-1 if d == axis else 1 for d in range(a.ndim)])
            out[along(self.lerp_dst)] = lo + (hi - lo) * f
        return out


class NeighbourhoodMedian:
    """Median of a spectrum within ±1/3 octave around each frequency, evaluated at anchors spread
    evenly in octaves and interpolated in between."""

    def __init__(self, freqs: np.ndarray, anchors: int = 48, samples: int = 32):
        self.freqs = np.asarray(freqs, float)
        n = len(self.freqs)
        wanted = np.geomspace(self.freqs[0], self.freqs[-1], anchors)
        ia = np.unique(np.clip(np.searchsorted(self.freqs, wanted), 0, n - 1))
        self.anchor_freqs = self.freqs[ia]
        a = np.searchsorted(self.freqs, self.anchor_freqs / NEIGHBOURHOOD, side="left")
        b = np.searchsorted(self.freqs, self.anchor_freqs * NEIGHBOURHOOD, side="right")
        b = np.maximum(b, np.minimum(a + 1, n))
        steps = np.linspace(0.0, 1.0, samples)[None, :] * (b - a - 1)[:, None]
        self.index = (a[:, None] + np.round(steps).astype(int)).clip(0, n - 1)
        self._log_anchor = np.log2(self.anchor_freqs)

    def at_anchors(self, values: np.ndarray) -> np.ndarray:
        """(…, n) values to (…, anchors) medians."""
        return median_last(np.asarray(values, np.float32)[..., self.index])

    def weights(self, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Anchor index and fraction to interpolate anchor medians at `freqs` (log-frequency)."""
        x = np.log2(np.maximum(np.asarray(freqs, float), 1e-9))
        j = np.clip(np.searchsorted(self._log_anchor, x, side="right") - 1, 0, max(len(self._log_anchor) - 2, 0))
        j1 = np.minimum(j + 1, len(self._log_anchor) - 1)
        gap = self._log_anchor[j1] - self._log_anchor[j]
        f = np.divide(x - self._log_anchor[j], gap, out=np.zeros(len(j)), where=gap > 0)
        return j, np.clip(f, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def interpolate(anchor_values: np.ndarray, j: np.ndarray, f: np.ndarray) -> np.ndarray:
        lo = anchor_values[..., j]
        hi = anchor_values[..., np.minimum(j + 1, anchor_values.shape[-1] - 1)]
        return lo + (hi - lo) * f

    def __call__(self, values: np.ndarray) -> np.ndarray:
        j, f = self.weights(self.freqs)
        return self.interpolate(self.at_anchors(values), j, f)


class DCBlocker:
    """First-order high-pass (about 10 Hz) that removes DC and slow rumble, run block by block."""

    def __init__(self, fs: float, cutoff: float = DC_CUTOFF_HZ):
        self.r = math.exp(-2 * math.pi * cutoff / fs)
        self.block = max(64, int(10 / -math.log(self.r)))      # keeps r**-k well inside float64
        k = np.arange(self.block)
        self._pow, self._inv = self.r ** k, self.r ** -k
        self.x_prev = 0.0
        self.y_prev = 0.0

    @property
    def settle_samples(self) -> int:
        """Samples the filter needs to forget how it started (four time constants)."""
        return int(4 / -math.log(self.r))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        out = np.empty(len(x), np.float32)
        for s in range(0, len(x), self.block):
            seg = x[s:s + self.block]
            n = len(seg)
            y = np.empty(n)                         # the differences, then (in place) the filter's output
            y[0] = seg[0] - self.x_prev
            np.subtract(seg[1:], seg[:-1], out=y[1:])
            y *= self._inv[:n]
            np.cumsum(y, out=y)
            y += self.r * self.y_prev
            y *= self._pow[:n]
            out[s:s + n] = y
            self.x_prev, self.y_prev = float(seg[-1]), float(y[-1])
        return out


class NoDCBlock:
    """DCBlocker's stand-in when ViewSettings.dc_block is off: passes the signal through unchanged (as
    float32, like DCBlocker) and needs no settling."""

    settle_samples = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, np.float32)


def _frames(x: np.ndarray, start: int, count: int, length: int, step: int) -> np.ndarray:
    """`count` slices of `length` samples of the contiguous array `x`, the first at `start` and one every
    `step` samples, as a view (sliding_window_view's, without its overheads)."""
    if start < 0:
        raise IndexError("slices start before the signal")
    size = x.itemsize
    return np.ndarray((count, length), x.dtype, buffer=x, offset=start * size, strides=(step * size, size))


@lru_cache(maxsize=1)
def _workers() -> ThreadPoolExecutor:
    """Worker threads for long stretches (a recording, re-analysed history): numpy's FFTs run outside the
    GIL, so bands analysed side by side finish sooner; every result is the same as one after another."""
    return ThreadPoolExecutor(_WORKERS, thread_name_prefix="audiolab bands")


class _BatchSums:
    """Σ power(slice) over slices arriving in blocks of any size, summed in batches of _BATCH slices (the
    batches one call over all of them would cut, so the sums come out the same) on the worker threads."""

    def __init__(self, power):
        self.power = power
        self.pending: list[np.ndarray] = []
        self.held = 0
        self.jobs: list = []

    def add(self, frames: np.ndarray) -> None:
        """The next slices ((k, n) samples, an array of their own)."""
        if len(frames):
            self.pending.append(frames)
            self.held += len(frames)
        while self.held >= _BATCH:
            self._submit(_BATCH)

    def _submit(self, k: int) -> None:
        block = np.concatenate(self.pending) if len(self.pending) > 1 else self.pending[0]
        self.pending = [block[k:]] if len(block) > k else []
        self.held -= k
        if len(self.jobs) >= _WORKERS:         # at most one batch per worker in hand (memory)
            self.jobs[-_WORKERS].result()
        self.jobs.append(_workers().submit(lambda f: self.power(f).sum(axis=0), block[:k]))

    def total(self, size: int) -> np.ndarray:
        """The sum of everything added (float64, `size` bins)."""
        if self.held:
            self._submit(self.held)
        total = np.zeros(size)
        for job in self.jobs:
            total += job.result()
        return total


def _lowpass(cutoff: float, length: int) -> np.ndarray:
    """Kaiser-windowed sinc low-pass; `cutoff` as a fraction of the sample rate; unity gain at DC."""
    beta = 0.1102 * (_STOPBAND_DB - 8.7)
    n = np.arange(length) - (length - 1) / 2
    h = np.sinc(2 * cutoff * n) * np.kaiser(length, beta)
    return (h / h.sum()).astype(np.float32)


class _Decimator:
    """Streaming FIR low-pass and downsample by `factor`. Output j lines up with input sample
    j * factor (the filter delay is compensated), so all rates share one time axis."""

    _BLOCK = 1 << 16

    def __init__(self, factor: int, passband_hz: float, rate: float, start: int):
        self.factor = factor
        out_rate = rate / factor
        width = max(out_rate - 2 * passband_hz, 0.1 * out_rate)
        length = int(math.ceil((_STOPBAND_DB - 8) / (2.285 * 2 * math.pi * width / rate))) + 1
        length += 1 - length % 2
        self.taps = _lowpass(0.5 / factor, length)
        self.half = (length - 1) // 2
        self.buf = np.zeros(length - 1, np.float32)                 # silence before the start
        self.buf_start = start - (length - 1)
        self.next = -(-(start - self.half) // factor)

    def __call__(self, x: np.ndarray) -> tuple[int, np.ndarray]:
        """Feed the samples that follow the previous ones; returns (index of the first output, outputs)."""
        self.buf = np.concatenate((self.buf, np.asarray(x, np.float32)))
        end = self.buf_start + len(self.buf)
        last = (end - 1 - self.half) // self.factor
        first = self.next
        if last < first:
            return first, np.zeros(0, np.float32)
        count = last - first + 1
        out = np.empty(count, np.float32)
        base = first * self.factor - self.half - self.buf_start
        for a in range(0, count, self._BLOCK):
            b = min(count, a + self._BLOCK)
            out[a:b] = _frames(self.buf, base + a * self.factor, b - a, len(self.taps), self.factor) @ self.taps
        self.next = last + 1
        drop = self.next * self.factor - self.half - self.buf_start
        self.buf = self.buf[drop:].copy()
        self.buf_start += drop
        return first, out


# ---- the spectrogram analyser ---------------------------------------------------------------------

def _slice_samples(window_s: float, rate: float) -> int:
    """A slice's length in samples at `rate`: even, at least 32."""
    return 2 * max(16, int(round(window_s * rate / 2)))


@dataclass
class _Band:
    window_s: float                 # slice length (s)
    factor: int                     # input samples per band sample
    rate: float
    n: int                          # slice length in band samples
    nfft: int
    window: np.ndarray
    scale: float                    # |X|² to power per Hz relative to SINE_POWER
    k0: int                         # FFT bins used: k0 … k1-1
    k1: int
    rows: slice                     # grid rows this band feeds
    weights: np.ndarray             # its blend weight on those rows
    to_rows: RowAverage | None      # bins → those rows (mean power); None: the bins are the rows
    step: int                       # band samples per hop
    delay: int                      # input samples the decimation filters need past a band sample
    reach: int                      # …and before it
    buf: np.ndarray                 # band signal kept for the coming slices: buf[lo:lo + size]…
    start: int                      # …whose first sample has this absolute band-sample index
    lo: int = 0
    size: int = 0
    fast: np.ndarray | None = None  # live spectrum: averaged power per bin
    slow: np.ndarray | None = None

    @property
    def data(self) -> np.ndarray:
        """The kept band signal."""
        return self.buf[self.lo:self.lo + self.size]

    def append(self, y: np.ndarray) -> None:
        """Keep `y` after the kept signal (in spare room: the kept signal moves to the front, or into a new,
        roomier array, only now and then)."""
        end = self.lo + self.size
        if end + len(y) > len(self.buf):
            if self.size + len(y) <= len(self.buf):
                self.buf[:self.size] = self.data
            else:
                buf = np.empty(2 * (self.size + len(y)) + self.n, np.float32)
                buf[:self.size] = self.data
                self.buf = buf
            self.lo, end = 0, self.size
        self.buf[end:end + len(y)] = y
        self.size += len(y)

    def drop(self, count: int) -> None:
        """Forget the first `count` kept samples."""
        count = min(count, self.size)
        self.lo += count
        self.size -= count

    def on_rows(self, power: np.ndarray) -> np.ndarray:
        """Power per bin on the grid rows this band feeds."""
        return power if self.to_rows is None else self.to_rows(power)


class SpectrogramAnalyzer:
    """Streaming spectrogram on its frequency rows (see the module docstring).

    Column n is centred on input sample n * hop. `start` is the absolute index of the first sample
    fed. With `warm=False` everything before it counts as silence (a stream that just opened) and
    columns start at the first hop; with `warm=True` the first stretch only primes the filters and
    columns start once every slice lies inside real data (re-analysing a stretch of history).
    """

    def __init__(self, fs: float, view: ViewSettings, start: int = 0, warm: bool = False,
                 track_spectrum: bool = False):
        self.fs = float(fs)
        self.view = view
        nyquist = self.fs / 2
        lo, hi = max(float(view.fmin), 1.0), min(float(view.fmax), nyquist)
        if hi <= lo * 1.02 or hi - lo < 20:
            raise ValueError(f"{format_hz(lo)} to {format_hz(hi)} is too narrow. Widen the frequency range.")
        if view.analysis not in ANALYSES:
            raise ValueError(f"Unknown analysis {view.analysis!r}: use one of {', '.join(ANALYSES)}.")
        if view.analysis == CUSTOM and view.window_s * self.fs < 32:
            raise ValueError("The slice is too short for this sample rate. Choose finer pitch detail.")
        self.track = track_spectrum
        if view.analysis == DETAIL:
            self.grid = FreqGrid(lo, hi, view.scale)
            specs = self._detail_specs()
        else:                                           # one FFT (Standard, Custom), sliced the way Friture does
            specs = [(STANDARD_WINDOW_S if view.analysis == STANDARD else view.window_s, nyquist, None)]

        factors = sorted({self._factor(top, hi) for _, top, _ in specs})
        self.max_factor = factors[-1]
        if view.analysis == DETAIL:
            hop_s = HOP_S
        else:
            # the FFT's bins are the rows (one beyond each end, so every frequency shown lies between
            # two), and a slice starts every quarter slice (Friture's 75 % overlap)
            rate = self.fs / self.max_factor
            n = _slice_samples(specs[0][0], rate)
            df = rate / n
            k0, k1 = max(1, int(math.floor(lo / df))), min(n // 2, int(math.ceil(hi / df)))
            self.grid = FreqGrid(lo, hi, view.scale, freqs=np.arange(k0, k1 + 1) * df)
            hop_s = n / 4 / rate
        self.hop = max(self.max_factor, int(round(hop_s * self.fs)) // self.max_factor * self.max_factor)

        # the decimation chain: each stage passes everything the bands after it need
        self._hp = DCBlocker(self.fs) if view.dc_block else NoDCBlock()
        self._chain: list[tuple[int, _Decimator]] = []
        delays, reaches = {1: 0}, {1: 0}
        prev, prev_start = 1, start
        for f in (f for f in factors if f > 1):
            passband = max(min(top, hi) for _, top, _ in specs if self._factor(top, hi) >= f)
            dec = _Decimator(f // prev, passband, self.fs / prev, prev_start)
            self._chain.append((f, dec))
            delays[f] = delays[prev] + dec.half * prev
            reaches[f] = reaches[prev] + dec.half * prev
            prev, prev_start = f, dec.next

        self.bands: list[_Band] = []
        for window_s, top, weights in specs:
            factor = self._factor(top, hi)
            rate = self.fs / factor
            n = _slice_samples(window_s, rate)
            window = np.hanning(n).astype(np.float32)
            if weights is None:                         # one FFT, not zero-padded: its bins are the rows
                nfft = n
                k0 = int(round(self.grid.freqs[0] / (rate / n)))
                k1 = k0 + self.grid.rows
                rows, weights, to_rows = slice(0, self.grid.rows), np.ones(self.grid.rows, np.float32), None
            else:
                nfft = ZERO_PAD * n
                df = rate / nfft
                used = np.flatnonzero(weights > 1e-6)
                r0, r1 = int(used[0]), int(used[-1]) + 1
                edges = self.grid.edges[r0:r1 + 1]
                k0 = max(1, int(math.floor(edges[0] / df)) - 1)
                k1 = min(nfft // 2 + 1, int(math.ceil(edges[-1] / df)) + 2)
                rows, weights = slice(r0, r1), weights[r0:r1].astype(np.float32)
                to_rows = RowAverage(np.arange(k0, k1) * df, edges)
            self.bands.append(_Band(
                window_s=n / rate, factor=factor, rate=rate, n=n, nfft=nfft, window=window,
                scale=2.0 / (rate * float(np.sum(window.astype(np.float64) ** 2)) * SINE_POWER),
                k0=k0, k1=k1, rows=rows, weights=weights, to_rows=to_rows,
                step=self.hop // factor, delay=delays[factor], reach=reaches[factor],
                buf=np.zeros(0, np.float32), start=0))

        # where the first column sits, and where each band's kept signal starts
        self.lag = max((b.n // 2 - 1) * b.factor + b.delay for b in self.bands)
        if warm:
            settle = self._hp.settle_samples
            need = max(b.n // 2 * b.factor + b.reach for b in self.bands)
            self.next_n = -(-(start + settle + need) // self.hop)
        else:
            self.next_n = -(-start // self.hop)
        for b in self.bands:
            b.start = self.next_n * b.step - b.n // 2
        self._in_next = start
        # the live spectrum's averages: each new slice's weight (an exponential moving average)
        self._ema = tuple((name, 1 - math.exp(-self.hop_s / max(seconds, 1e-3)))
                          for name, seconds in (("fast", view.smooth_s), ("slow", SLOW_AVERAGE_S)))

    # ---- set-up helpers ------------------------------------------------------------------------
    def _detail_specs(self) -> list[tuple[float, float, np.ndarray]]:
        """Detail: (slice length, highest frequency the band needs, its weight on each grid row) per band."""
        x = np.log2(self.grid.freqs / DETAIL_CENTRE_HZ)    # octaves from the 1 kHz band
        specs = []
        for k in range(math.floor(x[0]), math.ceil(x[-1]) + 1):
            weights = np.cos(0.5 * np.pi * np.clip(x - k, -1.0, 1.0)) ** 2     # 1 at its centre, 0 an octave away
            if weights.max() > 1e-6:
                centre = DETAIL_CENTRE_HZ * 2.0 ** k
                specs.append((detail_window_s(centre), 2 * centre, weights))
        return specs

    def _factor(self, top: float, hi: float) -> int:
        """Largest power-of-two decimation that still leaves room for `top` (and `hi`, the top shown)."""
        need = min(top, hi * 1.01)
        factor = 1
        while self.fs / (factor * 2) >= 2.4 * need and factor < 64:
            factor *= 2
        return factor

    # ---- facts about the analysis --------------------------------------------------------------
    @property
    def hop_s(self) -> float:
        return self.hop / self.fs

    @property
    def lag_s(self) -> float:
        """How far the newest column trails the newest sample."""
        return self.lag / self.fs

    def describe(self) -> str:
        if self.view.analysis == DETAIL:
            lo, hi = self.grid.lo, self.grid.hi
            return (f"Detail: {_ms(detail_window_s(lo))} slices at {_hz_label(lo)} shrinking smoothly to "
                    f"{_ms(detail_window_s(hi))} at {_hz_label(hi)}, one band per octave")
        w = self.bands[0].window_s
        name = "Standard" if self.view.analysis == STANDARD else "Custom"
        return f"{name}: {_ms(w)} slices ({1 / w:.3g} Hz pitch detail)"

    # ---- streaming -----------------------------------------------------------------------------
    def _route(self, x: np.ndarray) -> None:
        outputs = {1: (self._in_next, x)}
        self._in_next += len(x)
        prev = x
        for factor, dec in self._chain:
            first, prev = dec(prev)
            outputs[factor] = (first, prev)
        for b in self.bands:
            first, y = outputs[b.factor]
            end = b.start + b.size
            if first > end:
                b.append(np.zeros(first - end, np.float32))
            elif first < end:
                y = y[end - first:]
            if len(y):
                b.append(y)

    def _ready(self) -> int:
        """The last column every band has enough signal for."""
        return min((b.start + b.size - b.n // 2) // b.step for b in self.bands)

    def process(self, x: np.ndarray) -> tuple[int, np.ndarray]:
        """Feed samples (following the previous ones). Returns (index of the first new column,
        columns (k, rows) in dB per Hz)."""
        self._route(self._hp(x))
        first, last = self.next_n, self._ready()
        if last < first:
            return first, np.zeros((0, self.grid.rows), np.float32)
        if last + 1 - first <= _BATCH:
            cols = self._columns(first, last + 1 - first)
        else:
            cols = np.concatenate([self._columns(a, min(last + 1, a + _BATCH) - a)
                                   for a in range(first, last + 1, _BATCH)])
        self.next_n = last + 1
        for b in self.bands:
            keep = self.next_n * b.step - b.n // 2
            if keep > b.start:
                b.drop(keep - b.start)
                b.start = keep
        return first, cols

    def flush(self) -> tuple[int, np.ndarray]:
        """End of a recording: silence after it, so the last columns come out."""
        return self.process(np.zeros(self.lag + self.hop, np.float32))

    @staticmethod
    def _power(b: _Band, frames: np.ndarray) -> np.ndarray:
        """Power per used bin of band b's slices `frames` ((k, b.n) samples)."""
        spec = np.fft.rfft(frames * b.window, n=b.nfft, axis=1)[:, b.k0:b.k1]
        power = spec.real ** 2
        power += spec.imag ** 2
        power *= b.scale
        return power

    def _columns(self, n0: int, count: int) -> np.ndarray:
        """Columns n0 … n0 + count - 1 (dB per Hz on the grid rows)."""
        power = np.zeros((count, self.grid.rows), np.float32)

        def band(b: _Band) -> tuple[np.ndarray, np.ndarray]:
            p = self._power(b, _frames(b.data, n0 * b.step - b.n // 2 - b.start, count, b.n, b.step))
            return p, b.weights * b.on_rows(p)
        if count >= _PARALLEL_FROM and len(self.bands) > 1:
            done = _workers().map(band, self.bands)
        else:
            done = map(band, self.bands)
        for b, (p, rows) in zip(self.bands, done):
            if self.track:
                self._average(b, p)
            power[:, b.rows] += rows
        power += 1e-30
        np.log10(power, out=power)
        power *= 10
        return np.maximum(power, FLOOR_DB, out=power)

    def _average(self, b: _Band, power: np.ndarray) -> None:
        k = len(power)
        for name, a in self._ema:
            ema = getattr(b, name)
            if ema is None:
                setattr(b, name, power.mean(axis=0).astype(np.float64))
            elif k == 1:                        # (the usual live case: the same sums as below, without the setup)
                setattr(b, name, ema * (1 - a) + a * power[0].astype(np.float64))
            else:
                w = a * (1 - a) ** np.arange(k - 1, -1, -1)
                setattr(b, name, ema * (1 - a) ** k + w @ power)

    # ---- the spectrum panel ----------------------------------------------------------------------
    def rows_from_power(self, powers: list[np.ndarray]) -> np.ndarray:
        """Per-band power per bin (one array per band) to grid rows in dB per Hz."""
        col = np.zeros(self.grid.rows)
        for b, p in zip(self.bands, powers):
            col[b.rows] += b.weights * b.on_rows(np.asarray(p, float))
        return np.maximum(10 * np.log10(col + 1e-30), FLOOR_DB).astype(np.float32)

    def spectrum(self, which: str = "fast") -> np.ndarray | None:
        """Live spectrum on the grid rows: "fast" averages `smooth_s`, "slow" about 10 s."""
        powers = [getattr(b, which) for b in self.bands]
        return None if any(p is None for p in powers) else self.rows_from_power(powers)

    def average_rows(self, x: np.ndarray, max_columns: int = 1500) -> np.ndarray | None:
        """Mean power spectrum of a stretch on the grid rows (dB per Hz), from up to `max_columns`
        evenly spread columns. Use on a fresh analyser (start=0). The stretch goes through a piece at a time,
        keeping only the slices those columns need."""
        x = np.asarray(x, np.float32)
        first = self.next_n
        last = (len(x) - 1) // self.hop         # the silence fed after the stretch makes every column to here ready
        if last < first:
            return None
        ns = np.unique(np.linspace(first, last, min(max_columns, last - first + 1)).round().astype(int))
        sums = [_BatchSums(lambda f, b=b: self._power(b, f)) for b in self.bands]
        taken = [0] * len(self.bands)
        total = len(x) + self.lag + self.hop
        unit = getattr(self._hp, "block", 1)    # whole DC-blocker blocks, as one call would cut them
        step = max(1, _STREAM // unit) * unit
        for a in range(0, total, step):
            piece = x[a:a + step]
            want = min(step, total - a)
            if len(piece) < want:
                piece = np.concatenate((piece, np.zeros(want - len(piece), np.float32)))
            self._route(self._hp(piece))
            for i, b in enumerate(self.bands):
                offs = ns[taken[i]:] * b.step - b.n // 2 - b.start
                k = int(np.searchsorted(offs + b.n, b.size, side="right"))     # slices wholly in the kept signal
                if k:
                    sums[i].add(np.lib.stride_tricks.sliding_window_view(b.data, b.n)[offs[:k]])
                    taken[i] += k
                gone = min(int(offs[k]) if k < len(offs) else b.size, b.size)  # up to the next slice
                if gone > 0:
                    b.drop(gone)
                    b.start += gone
        return self.rows_from_power([s.total(b.k1 - b.k0) / len(ns) for s, b in zip(sums, self.bands)])


# ---- tones ---------------------------------------------------------------------------------------

class ToneAnalyzer:
    """Steady tones: ~100 ms Hann slices (zero-padded 4x) of the DC-free signal, averaged, local
    maxima ranked by prominence. Feed live audio with `process()` and read `power()` (the last
    ~0.5 s), or average a whole stretch with `mean_power()`."""

    def __init__(self, fs: float, window_s: float = TONE_WINDOW_S, average_s: float = TONE_AVERAGE_S):
        self.fs = float(fs)
        self.n = 2 * max(32, int(round(window_s * self.fs / 2)))
        self.hop = self.n // 2
        self.nfft = ZERO_PAD * self.n
        self.window = np.hanning(self.n).astype(np.float32)
        wsum = float(self.window.sum())
        self.scale = (2.0 / wsum) ** 2                      # a sine of amplitude A peaks at A²
        self.to_psd = wsum ** 2 / (2 * self.fs * float(np.sum(self.window.astype(np.float64) ** 2)) * SINE_POWER)
        self.df = self.fs / self.nfft
        self.own = 2 * ZERO_PAD                             # the Hann main lobe: ±2 unpadded bins
        top = min(TONE_MAX_HZ * NEIGHBOURHOOD, self.fs / 2)
        self.bins = min(self.nfft // 2 + 1, int(math.ceil(top / self.df)) + 2 * self.own + 2)
        self.freqs = np.arange(self.bins) * self.df
        lo = max(self.df * (2 * self.own + 2), TONE_MIN_HZ / NEIGHBOURHOOD)
        self._coarse = NeighbourhoodMedian(self.freqs[int(lo / self.df):], anchors=96, samples=48)
        self._coarse_from = int(lo / self.df)
        # below this bin ±1/3 octave is narrower than one main lobe either side of a tone's own, and
        # _surroundings measures that ring instead
        self._ring = np.r_[-2 * self.own:-self.own, self.own + 1:2 * self.own + 1]
        self._ring_below = int(math.ceil(2 * self.own / (NEIGHBOURHOOD - 1)))
        self._hp = DCBlocker(self.fs)
        self._buf = np.zeros(0, np.float32)
        self._recent: deque[np.ndarray] = deque(maxlen=max(1, int(round(average_s * self.fs / self.hop))))
        self._mean: np.ndarray | None = None    # power() of the slices in _recent (None: not worked out yet)

    # ---- spectra -------------------------------------------------------------------------------
    def _power(self, frames: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(frames * self.window, n=self.nfft, axis=1)[:, :self.bins]
        return (spec.real ** 2 + spec.imag ** 2) * self.scale

    def process(self, x: np.ndarray) -> None:
        self._buf = np.concatenate((self._buf, self._hp(x)))
        if len(self._buf) < self.n:
            return
        count = (len(self._buf) - self.n) // self.hop + 1
        self._recent.extend(self._power(_frames(self._buf, 0, count, self.n, self.hop)))
        self._mean = None
        self._buf = self._buf[count * self.hop:].copy()

    def power(self) -> np.ndarray | None:
        """Average power per bin over the last ~0.5 s (None before the first slice). Read only: the same
        array comes back until a new slice arrives."""
        if self._mean is None and self._recent:
            self._mean = np.mean(self._recent, axis=0)
        return self._mean

    def reset(self) -> None:
        self._recent.clear()
        self._mean = None
        self._buf = np.zeros(0, np.float32)

    def mean_power(self, x: np.ndarray, max_frames: int = 3000) -> np.ndarray | None:
        """Average power per bin over a whole stretch (None if shorter than one slice). The stretch goes
        through a piece at a time, keeping only the slices it needs."""
        if len(x) < self.n:
            return None
        count = (len(x) - self.n) // self.hop + 1
        starts = np.arange(count) * self.hop
        if count > max_frames:
            starts = starts[np.unique(np.linspace(0, count - 1, max_frames).round().astype(int))]
        hp = DCBlocker(self.fs)
        step = max(1, _STREAM // hp.block) * hp.block       # whole DC-blocker blocks, as one call would cut them
        sums = _BatchSums(self._power)
        kept, kept_from, i = np.zeros(0, np.float32), 0, 0  # the filtered signal from sample kept_from on
        for a in range(0, len(x), step):
            kept = np.concatenate((kept, hp(x[a:a + step])))
            end = kept_from + len(kept)
            j = int(np.searchsorted(starts, end - self.n, side="right"))      # slices wholly filtered
            if j > i:
                sums.add(np.lib.stride_tricks.sliding_window_view(kept, self.n)[starts[i:j] - kept_from])
                i = j
            cut = min(int(starts[i]) if i < len(starts) else end, end)
            kept, kept_from = kept[cut - kept_from:].copy(), cut
        return sums.total(self.bins) / len(starts)

    # ---- reading tones -------------------------------------------------------------------------
    def _db(self, power: np.ndarray) -> np.ndarray:
        return 10 * np.log10(np.maximum(power, 1e-30))

    def _range(self, lo: float | None, hi: float | None) -> tuple[int, int]:
        lo = max(lo or TONE_MIN_HZ, TONE_MIN_HZ)
        hi = min(hi or TONE_MAX_HZ, TONE_MAX_HZ, 0.98 * self.fs / 2)
        return max(1, int(math.ceil(lo / self.df))), min(self.bins - 2, int(math.floor(hi / self.df)))

    def _surroundings(self, db: np.ndarray, k: int) -> float:
        """Median level within ±1/3 octave of bin k, leaving out its own main lobe."""
        f = self.freqs[k]
        a = int(np.searchsorted(self.freqs, f / NEIGHBOURHOOD, side="left"))
        b = int(np.searchsorted(self.freqs, f * NEIGHBOURHOOD, side="right"))
        a = max(1, min(a, k - 2 * self.own))
        b = min(len(db), max(b, k + 2 * self.own + 1))
        around = np.concatenate((db[a:max(a, k - self.own)], db[min(b, k + self.own + 1):b]))
        if len(around) > 512:
            around = around[np.linspace(0, len(around) - 1, 512).round().astype(int)]
        return float(median_last(around)) if len(around) else float(db[k])

    def _tone(self, db: np.ndarray, k: int) -> Tone:
        """The peak at bin k, refined between bins by a parabola through its neighbours."""
        freq, level = float(self.freqs[k]), float(db[k])
        left, mid, right = float(db[k - 1]), float(db[k]), float(db[k + 1])
        den = left - 2 * mid + right
        if den < 0:
            shift = min(0.5, max(-0.5, 0.5 * (left - right) / den))
            freq += shift * self.df
            level -= 0.25 * (left - right) * shift
        return Tone(freq, level, level - self._surroundings(db, k))

    def _candidates(self, db: np.ndarray, ka: int, kb: int) -> np.ndarray:
        mid = db[ka:kb + 1]
        return ka + np.flatnonzero((mid > db[ka - 1:kb]) & (mid >= db[ka + 1:kb + 2]))

    def tones(self, power: np.ndarray, count: int = 8, min_prominence: float = CLEAR_TONE_DB,
              lo: float | None = None, hi: float | None = None) -> list[Tone]:
        """Distinct tones at least `min_prominence` dB above their surroundings, most prominent first."""
        db = self._db(power)
        ka, kb = self._range(lo, hi)
        if kb < ka:
            return []
        k = self._candidates(db, ka, kb)
        if not len(k):
            return []
        c = self._coarse
        j, f = c.weights(self.freqs[k])
        rough = db[k] - c.interpolate(c.at_anchors(db[self._coarse_from:]), j, f)
        # Low down the ±1/3 octave fits inside a tone's own main lobe, so the coarse median is the
        # peak itself: measure the ring _surroundings uses there instead.
        n = int(np.searchsorted(k, self._ring_below))
        if n:
            ring = np.sort(db[np.maximum(k[:n, None] + self._ring, 1)], axis=1)
            rough[:n] = db[k[:n]] - (ring[:, self.own - 1] + ring[:, self.own]) / 2
        keep = rough >= min_prominence - 4
        k, rough = k[keep], rough[keep]
        if len(k) > 64:
            k = k[np.argsort(rough)[::-1][:64]]
        found = sorted((self._tone(db, int(i)) for i in k), key=lambda t: -t.prominence_db)
        chosen: list[Tone] = []
        for t in found:
            if t.prominence_db < min_prominence or len(chosen) >= count:
                break
            if not any(self._shadowed(t, c2) for c2 in chosen):
                chosen.append(t)
        return chosen

    def _shadowed(self, t: Tone, by: Tone) -> bool:
        """True if `t` is part of the stronger tone `by`: inside its main lobe, or no louder than the
        Hann window's side lobes around it (plus a margin)."""
        d = abs(t.freq - by.freq) / (self.fs / self.n)          # distance in unpadded bins
        if d <= 2.2:
            return True
        leak = 20 * math.log10(1 / (math.pi * d * (d * d - 1)))
        return t.level_db <= by.level_db + leak + 6

    def strongest(self, power: np.ndarray | None, lo: float | None = None,
                  hi: float | None = None) -> Tone | None:
        """The most prominent tone, if it stands at least 10 dB above its surroundings."""
        if power is None:
            return None
        found = self.tones(power, 1, CLEAR_TONE_DB, lo, hi)
        return found[0] if found else None

    def best_in(self, power: np.ndarray | None, lo: float, hi: float) -> Tone | None:
        """The most prominent peak between lo and hi Hz, however weak (None if the band is empty)."""
        if power is None:
            return None
        db = self._db(power)
        ka = max(1, int(math.ceil(lo / self.df)))
        kb = min(self.bins - 2, int(math.floor(hi / self.df)))
        if kb < ka:
            return None
        k = self._candidates(db, ka, kb)
        if not len(k):
            k = np.array([ka + int(np.argmax(db[ka:kb + 1]))])
        return max((self._tone(db, int(i)) for i in k), key=lambda t: t.prominence_db)

    def level_at(self, power: np.ndarray, freq: float) -> float:
        """Level (dBFS) of the loudest bin within the main lobe around `freq`."""
        k = int(round(freq / self.df))
        a, b = max(1, k - self.own), min(self.bins, k + self.own + 1)
        return float(self._db(power[a:b]).max()) if b > a else EMPTY_DB

    def noise_floor(self, power: np.ndarray, lo: float | None = None, hi: float | None = None) -> float:
        """Median level of the searched band as power per hertz (dB re a full-scale sine)."""
        ka, kb = self._range(lo, hi)
        return float(np.median(self._db(power[ka:kb + 1] * self.to_psd)))


# ---- raw audio history ------------------------------------------------------------------------------

class SampleRing:
    """The most recent `capacity` samples of one channel, addressed by absolute sample index."""

    def __init__(self, capacity: int):
        self.buf = np.zeros(max(1, capacity), np.float32)
        self.end = 0            # absolute index after the newest sample

    @property
    def start(self) -> int:
        return max(0, self.end - len(self.buf))

    def write(self, x: np.ndarray) -> None:
        cap = len(self.buf)
        x = np.asarray(x, np.float32)
        if len(x) >= cap:
            self.buf[:] = x[-cap:]
            self.end += len(x)
            self.buf = np.roll(self.buf, self.end % cap)
            return
        pos = self.end % cap
        first = min(len(x), cap - pos)
        self.buf[pos:pos + first] = x[:first]
        self.buf[:len(x) - first] = x[first:]
        self.end += len(x)

    def segment(self, a: int, b: int) -> np.ndarray:
        """Samples a…b-1 (absolute), clipped to what is still kept."""
        a, b = max(a, self.start), min(b, self.end)
        if b <= a:
            return np.zeros(0, np.float32)
        cap = len(self.buf)
        pa = a % cap
        if pa + (b - a) <= cap:
            return self.buf[pa:pa + (b - a)].copy()
        return np.concatenate((self.buf[pa:], self.buf[:b - a - (cap - pa)]))
