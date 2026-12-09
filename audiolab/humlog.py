"""Mains hum log: the exact frequency of the mains hum lines (60, 120, 180 Hz), once a second.

The grid frequency wanders by a few hundredths of a hertz, the same everywhere on the grid (the "electrical network
frequency", ENF), and hum the mic picks up carries that wander. So a recording's hum trace can be matched against the
log to find when it was made (`match_recording`), and a mains-locked line moves with the grid in proportion to its
harmonic number while a motor's or fan's line doesn't (`follows_grid`). Engine module (numpy, no Qt). Units: Hz, dB re
a full-scale sine, Unix seconds (seconds from the start for recordings). The log is one `YYYY-MM-DD.bin` per local day
(HUM_RECORD, 26 bytes a second) under `folder()`, resolved at call time.
"""

from __future__ import annotations

import datetime as dt
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import paths

MAINS_HZ = 60.0
HARMONICS = (1, 2, 3)               # the lines tracked: mains x 1, 2, 3 (60, 120, 180 Hz)
TARGET_FS = 1000.0                  # the decimated rate the lines are measured at
WINDOW_S = 8.0                      # each measurement looks at this much sound (long window: fine frequency)...
HOP_S = 1.0                         # ...once a second
PAD = 8                             # zero-padding factor of the FFT (then log-parabolic interpolation)
SEARCH_HZ = 0.2                     # each line is looked for within +-SEARCH_HZ x its harmonic number
SNR_DB = 10.0                       # a line is "clear" this far above the noise around it
NOISE_SPAN_HZ, NOISE_GAP_HZ = 3.0, 0.6      # the noise reference: +-3 Hz around the line, without +-0.6 Hz
SAVE_EVERY_S = 60.0
QUEUE_BLOCKS = 4000                 # audio blocks waiting for the thread (more are dropped: a gap in the log)
DRAIN_S = 0.25                      # the tracker's thread measures what was queued this often, in one go
CHUNK = 1 << 19                     # samples per step when tracing a file
LINE_AT_HZ = 100.0                  # follows_grid shifts the line it checks down to here (in the decimated band)
HUM_RECORD = np.dtype([("t", "<u4"), ("enf", "<f4"), ("f", "<f4", (3,)), ("db", "<f2", (3,))])


class HumError(Exception):
    pass


def folder() -> Path:
    return paths.RECORDINGS / "monitor" / "hum"


@dataclass
class HumTrace:
    times: np.ndarray
    enf_hz: np.ndarray
    line_hz: np.ndarray
    level_db: np.ndarray
    mains_hz: float = MAINS_HZ
    duration_s: float = 0.0

    def __len__(self) -> int:
        return len(self.times)

    def to_dict(self, points: bool = False) -> dict:
        ok = np.isfinite(self.enf_hz)
        out = {"seconds": int(len(self)), "clear_seconds": int(ok.sum()), "nominal_mains_hz": self.mains_hz,
               "duration_s": round(float(self.duration_s), 2)}
        if ok.any():
            e = self.enf_hz[ok]
            out["mains_hz"] = {"mean": round(float(e.mean()), 4), "min": round(float(e.min()), 4),
                               "max": round(float(e.max()), 4), "swing_mhz": round(float(e.max() - e.min()) * 1e3, 1)}
        lines = []
        for k, h in enumerate(HARMONICS):
            f = self.line_hz[:, k]
            good = np.isfinite(f)
            lv = self.level_db[:, k]
            lines.append({"nominal_hz": self.mains_hz * h, "clear_share": round(float(good.mean()), 3) if len(f) else 0.0,
                          "freq_hz": round(float(np.mean(f[good])), 4) if good.any() else None,
                          "level_db": round(float(np.nanmedian(lv)), 1) if np.isfinite(lv).any() else None})
        out["lines"] = lines
        if points:
            out["times"] = np.round(self.times, 2).tolist()
            out["enf_hz"] = [None if not np.isfinite(v) else round(float(v), 5) for v in self.enf_hz]
        return out


def _empty_trace(mains_hz: float = MAINS_HZ) -> HumTrace:
    k = len(HARMONICS)
    return HumTrace(np.zeros(0), np.zeros(0), np.zeros((0, k)), np.zeros((0, k)), mains_hz)


# ---- measurement ----------------------------------------------------------------------------------

class _Decimator:
    """Low-pass + downsample to about TARGET_FS (windowed-sinc FIR: flat to fs/4, -74 dB from 3fs/4), streaming;
    real or complex samples."""

    def __init__(self, rate: float):
        self.rate = float(rate)
        self.factor = max(1, int(self.rate // TARGET_FS))
        self.fs = self.rate / self.factor
        self.pending = np.zeros(0, np.float32)
        if self.factor == 1:
            self.h, self.delay_s = None, 0.0
            return
        taps = int(math.ceil(5.5 * self.rate / (self.fs / 2))) | 1
        n = np.arange(taps) - (taps - 1) / 2
        fc = (self.fs / 2) / self.rate
        h = 2 * fc * np.sinc(2 * fc * n) * np.blackman(taps)
        self.h = (h / h.sum()).astype(np.float32)
        self.delay_s = (taps - 1) / 2 / self.rate      # output k is centred on input k*factor + delay

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x).ravel()
        cplx = np.iscomplexobj(x)
        x = x.astype(np.complex64 if cplx else np.float32, copy=False)
        if self.h is None:
            return x.astype(np.complex128 if cplx else np.float64)
        buf = np.concatenate((self.pending, x)) if len(self.pending) else x
        L, D = len(self.h), self.factor
        if len(buf) < L:
            self.pending = buf.copy()
            return np.zeros(0)
        nout = (len(buf) - L) // D + 1
        win = sliding_window_view(buf, L)[::D][:nout]
        y = win.real @ self.h + 1j * (win.imag @ self.h) if cplx else win @ self.h     # (complex @ real is slow)
        self.pending = buf[nout * D:].copy()
        return y.astype(np.complex128 if cplx else np.float64)

    def split(self, xs: list[np.ndarray]) -> list[np.ndarray]:
        """process() of real blocks one after another, done in one go: the output each block would have given (numpy
        works out each output row the same way whenever a call makes two or more, as any block of 2 ms or more does)."""
        if len(xs) == 1:
            return [self.process(xs[0])]
        lengths = [len(x) for x in xs]
        p = len(self.pending)
        y = self.process(np.concatenate(xs))
        if self.h is None:
            counts = lengths
        else:
            L, D = len(self.h), self.factor
            counts = []
            for n in lengths:                           # how many outputs each block completes
                p += n
                k = (p - L) // D + 1 if p >= L else 0
                counts.append(k)
                p -= k * D
        return np.split(y, np.cumsum(counts)[:-1])


_HANN: dict[int, np.ndarray] = {}


def _measure(seg: np.ndarray, fs: float, centres, halves) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequency, level (dB re a full-scale sine) and SNR (dB) of the strongest peak within +-half of each centre."""
    n = len(seg)
    w = _HANN.get(n)
    if w is None:
        w = _HANN[n] = np.hanning(n)
    nfft = 1 << int(math.ceil(math.log2(PAD * n)))
    z = (seg - seg.mean()) * w
    p = np.abs(np.fft.fft(z, nfft)[:nfft // 2 + 1] if np.iscomplexobj(z) else np.fft.rfft(z, nfft)) ** 2
    df = fs / nfft
    f_out, db_out, snr_out = (np.full(len(centres), np.nan) for _ in range(3))
    for i, (c, half) in enumerate(zip(centres, halves)):
        lo, hi = int(math.floor((c - half) / df)), int(math.ceil((c + half) / df))
        if lo < 2 or hi >= len(p) - 2:
            continue
        k = lo + int(np.argmax(p[lo:hi + 1]))
        a, b, cc = np.log(p[k - 1:k + 2] + 1e-300)
        den = a - 2 * b + cc
        d = 0.5 * (a - cc) / den if den < 0 else 0.0
        d = min(max(d, -0.5), 0.5)
        f = (k + d) * df
        peak = math.exp(b - 0.25 * (a - cc) * d)
        amp = 2 * math.sqrt(peak) / w.sum()
        nlo, nhi = int((f - NOISE_SPAN_HZ) / df), int((f + NOISE_SPAN_HZ) / df) + 1
        idx = np.arange(max(nlo, 1), min(nhi, len(p)))
        idx = idx[np.abs(idx * df - f) > NOISE_GAP_HZ]
        noise = float(np.median(p[idx])) if len(idx) else 0.0
        if not (noise > 0 and math.isfinite(peak) and peak > 1e-30):    # silence, DC or NaN: no line to measure
            continue
        f_out[i], db_out[i] = f, 20 * math.log10(max(amp, 1e-12))
        snr_out[i] = 10 * math.log10(peak / noise)
    return f_out, db_out, snr_out


def _enf(f: np.ndarray, snr: np.ndarray, multiples) -> float:
    """The grid frequency from the clear lines: f_k / k, weighted by k^2 x SNR (inverse variance)."""
    good = np.isfinite(f) & (snr >= SNR_DB)
    if not good.any():
        return math.nan
    m = np.asarray(multiples, float)[good]
    wts = m ** 2 * 10 ** (np.minimum(snr[good], 60.0) / 10)
    return float(np.sum(wts * f[good] / m) / wts.sum())


class _Stream:
    """Decimates a stream and yields one window per HOP_S, centred at `align`ed times."""

    def __init__(self, rate: float, t0: float, align: bool):
        self.dec = _Decimator(rate)
        self.fs = self.dec.fs
        self.rate = float(rate)
        self.t_in0, self.n_in = t0, 0                         # time of the first input sample, samples seen
        self.buf = np.zeros(0)
        self.buf_t0 = t0 + self.dec.delay_s
        self.n_win = int(round(WINDOW_S * self.fs))
        self.align = align
        self.next_t: float | None = None

    def expected(self) -> float:
        return self.t_in0 + self.n_in / self.rate

    def slew(self, err: float) -> None:
        self.t_in0 += err
        self.buf_t0 += err

    def push(self, x: np.ndarray, y: np.ndarray | None = None):
        """Add input x (y: x already decimated by this stream's _Decimator.split) and yield the windows it completes."""
        self.n_in += len(x)
        if y is None:
            y = self.dec.process(x)
        if len(y):
            self.buf = np.concatenate((self.buf, y))
        if self.next_t is None:
            first = self.buf_t0 + WINDOW_S / 2
            self.next_t = float(math.ceil(first)) if self.align else first
        half = WINDOW_S / 2
        while True:
            i0 = int(round((self.next_t - half - self.buf_t0) * self.fs))
            if i0 + self.n_win > len(self.buf):
                break
            if i0 >= 0:
                yield self.next_t, self.buf[i0:i0 + self.n_win]
            self.next_t += HOP_S
        keep = max(0, int(round((self.next_t - half - self.buf_t0) * self.fs)) - 1)
        if keep:
            self.buf = self.buf[keep:]
            self.buf_t0 += keep / self.fs


def _track(x: np.ndarray, fs: float, centres, halves, t0: float = 0.0, shift_hz: float = 0.0):
    """Measure the peaks near `centres` once a second through a whole recording. With shift_hz, the recording is
    first shifted down by that much (complex mixing, so nothing folds over): a line anywhere below fs/2 is measured
    at centre = line - shift_hz on the decimated stream, at the same cost as a hum line."""
    x = np.asarray(x, np.float32).ravel()
    st = _Stream(fs, t0, align=False)
    times, fr, db, sn = [], [], [], []
    if shift_hz:                                                # mixer for one CHUNK; each chunk adds its phase
        mix = np.exp(-2j * np.pi * ((shift_hz / fs * np.arange(min(CHUNK, len(x)))) % 1.0)).astype(np.complex64)
    for s in range(0, len(x), CHUNK):
        part = x[s:s + CHUNK]
        if shift_hz:
            part = part * (mix[:len(part)] * np.complex64(np.exp(-2j * np.pi * ((shift_hz / fs * s) % 1.0))))
        for t, seg in st.push(part):
            f, d, r = _measure(seg, st.fs, centres, halves)
            times.append(t)
            fr.append(f)
            db.append(d)
            sn.append(r)
    k = len(centres)
    if not times:
        return np.zeros(0), np.zeros((0, k)), np.zeros((0, k)), np.zeros((0, k))
    return np.array(times), np.array(fr), np.array(db), np.array(sn)


def _line_centres(mains_hz: float):
    return [mains_hz * h for h in HARMONICS], [SEARCH_HZ * h for h in HARMONICS]


def hum_trace(x: np.ndarray, fs: float, mains_hz: float = MAINS_HZ, t0: float = 0.0) -> HumTrace:
    """The mains hum lines of a recording, once a second (window centres from t0 + WINDOW_S/2)."""
    centres, halves = _line_centres(mains_hz)
    times, fr, db, sn = _track(x, fs, centres, halves, t0)
    enf = np.array([_enf(fr[i], sn[i], HARMONICS) for i in range(len(times))]) if len(times) else np.zeros(0)
    fr = np.where(sn >= SNR_DB, fr, np.nan)
    return HumTrace(times, enf, fr, db, float(mains_hz), len(np.ravel(x)) / float(fs))


# ---- the live tracker -----------------------------------------------------------------------------

class HumTracker:
    """Tracks the mains hum lines once a second from a live input and logs them by day."""

    def __init__(self, rate: float = 48000, mains_hz: float = MAINS_HZ, folder: Path | None = None,
                 save: bool = True, keep_s: int = 3600):
        self.rate = float(rate)
        self.mains_hz = float(mains_hz)
        self.save = save
        self._folder = folder
        self._centres, self._halves = _line_centres(self.mains_hz)
        self._q: queue.Queue = queue.Queue(maxsize=QUEUE_BLOCKS)
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._wake = threading.Event()
        self._stream: _Stream | None = None
        self._recent: deque = deque(maxlen=int(keep_s))
        self._unsaved: list[tuple] = []
        self._last_save = time.time()
        self._thread: threading.Thread | None = None
        self.dropped = 0                                        # audio blocks dropped (queue full)
        self.error: str | None = None                           # the last error on the tracker's thread

    # audio in
    def write(self, x) -> None:
        """A LiveEngine sink: queues the block; the tracker's daemon thread (started here) measures it."""
        if self._thread is None:
            with self._start_lock:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._run, name="hum-tracker", daemon=True)
                    self._thread.start()
        try:
            self._q.put_nowait((time.time(), self.rate, np.array(x, np.float32).ravel()))
        except queue.Full:
            self.dropped += 1

    def reset(self, rate: float) -> None:
        """The input's sample rate changed: start a new stream (the log continues)."""
        self.rate = float(rate)
        with self._lock:
            self._stream = None

    def feed_audio(self, x, t0: float) -> None:
        """Simulation path: measure x synchronously, with x[0] at Unix time t0."""
        self._consume([(float(t0), self.rate, np.asarray(x, np.float32).ravel())], exact=True)

    def _run(self) -> None:
        while True:
            self._wake.wait(DRAIN_S)                            # flush() and close() wake it early
            self._wake.clear()
            blocks, stop = [], False
            while not stop:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    stop = True
                else:
                    now, rate, x = item
                    blocks.append((now - len(x) / rate, rate, x))
            try:
                if blocks:
                    self._consume(blocks, exact=False)
                if self.save and time.time() - self._last_save >= SAVE_EVERY_S:
                    self._save()
            except Exception as e:                              # never let the tracker kill the engine
                self.error = f"{type(e).__name__}: {e}"
            finally:
                for _ in range(len(blocks) + stop):
                    self._q.task_done()
            if stop:
                return

    def _consume(self, blocks: list[tuple[float, float, np.ndarray]], exact: bool) -> None:
        """Measure blocks [(time of x[0], rate, x)] exactly as if they came one at a time (each may start a new
        stream or nudge its clock), decimating each run of blocks at one rate in one go."""
        with self._lock:
            recs = []
            ready: deque = deque()                              # the next blocks, decimated by the current stream
            for j, (t_start, rate, x) in enumerate(blocks):
                st = self._stream
                if st is None or st.rate != rate or abs(t_start - st.expected()) > 0.5:
                    st = self._stream = _Stream(rate, t_start, align=True)
                    ready.clear()
                elif not exact:
                    st.slew(0.02 * (t_start - st.expected()))  # follow the PC clock slowly (sample clocks drift)
                if not ready:
                    run = [x]
                    for _, r, x2 in blocks[j + 1:]:
                        if r != rate:
                            break
                        run.append(x2)
                    ready.extend(st.dec.split(run))
                for t, seg in st.push(x, ready.popleft()):
                    f, d, s = _measure(seg, st.fs, self._centres, self._halves)
                    recs.append((float(t), _enf(f, s, HARMONICS), np.where(s >= SNR_DB, f, np.nan), d))
            self._recent.extend(recs)
            if self.save:
                self._unsaved.extend(recs)

    # results
    def latest(self) -> dict | None:
        """The newest second: {time, mains_hz, lines [{nominal_hz, freq_hz, level_db, clear}]}, or None."""
        with self._lock:
            if not self._recent:
                return None
            t, enf, f, d = self._recent[-1]
        return {"time": t, "mains_hz": None if math.isnan(enf) else round(enf, 4),
                "lines": [{"nominal_hz": self.mains_hz * h, "freq_hz": None if math.isnan(f[k]) else round(float(f[k]), 4),
                           "level_db": round(float(d[k]), 1) if np.isfinite(d[k]) else None,
                           "clear": bool(np.isfinite(f[k]))} for k, h in enumerate(HARMONICS)]}

    def recent(self, seconds: float = 600) -> HumTrace:
        with self._lock:
            recs = list(self._recent)
        if recs:
            cut = recs[-1][0] - seconds
            recs = [r for r in recs if r[0] > cut]
        if not recs:
            return _empty_trace(self.mains_hz)
        return HumTrace(np.array([r[0] for r in recs]), np.array([r[1] for r in recs]),
                        np.array([r[2] for r in recs]), np.array([r[3] for r in recs]), self.mains_hz,
                        recs[-1][0] - recs[0][0] + 1.0)

    def status_text(self) -> str:
        last = self.latest()
        if last is None:
            return "Listening for mains hum…"
        if last["mains_hz"] is None:
            return "No clear mains hum"
        loud = max((ln for ln in last["lines"] if ln["clear"]), key=lambda ln: ln["level_db"] or -999)
        return f"Mains {last['mains_hz']:.3f} Hz; hum {loud['nominal_hz']:.0f} Hz at {loud['level_db']:.0f} dB"

    def flush(self) -> None:
        """Wait for the queued audio, then write the log."""
        if self._thread is not None and self._thread.is_alive():
            self._wake.set()
            self._q.join()
        if self.save:
            self._save()

    def close(self) -> None:
        self.flush()
        if self._thread is not None and self._thread.is_alive():
            self._q.put(None)
            self._wake.set()
            self._thread.join(timeout=5)

    def _save(self) -> None:
        with self._lock:
            recs, self._unsaved = self._unsaved, []
        self._last_save = time.time()
        if not recs:
            return
        arr = np.zeros(len(recs), HUM_RECORD)
        arr["t"] = [int(round(r[0])) for r in recs]
        arr["enf"] = [r[1] for r in recs]
        arr["f"] = np.array([r[2] for r in recs])
        arr["db"] = np.array([r[3] for r in recs])
        _append(arr, self._folder or folder())


# ---- the saved log --------------------------------------------------------------------------------

def _append(arr: np.ndarray, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    days = np.array([dt.date.fromtimestamp(int(t)).isoformat() for t in arr["t"]])
    for day in dict.fromkeys(days):
        with open(root / f"{day}.bin", "ab") as fh:
            extra = fh.seek(0, 2) % HUM_RECORD.itemsize           # a torn record (crash mid-write): drop it
            if extra:
                fh.truncate(fh.tell() - extra)
            fh.write(arr[days == day].tobytes())


def save_log(trace: HumTrace, root: Path | None = None) -> None:
    """Append a HumTrace with Unix times to the day files (what HumTracker writes)."""
    arr = np.zeros(len(trace), HUM_RECORD)
    arr["t"] = np.round(trace.times).astype(np.uint32)
    arr["enf"] = trace.enf_hz
    arr["f"] = trace.line_hz
    arr["db"] = trace.level_db
    _append(arr, root or folder())


def _ts(when) -> float | None:
    if when is None:
        return None
    if isinstance(when, dt.datetime):
        return when.timestamp()
    return float(when)


def read_log(since=None, until=None, root: Path | None = None) -> HumTrace:
    """The saved hum log between since and until (datetimes or Unix seconds; None = everything)."""
    root = root or folder()
    t0, t1 = _ts(since), _ts(until)
    parts = []
    for path in sorted(root.glob("*.bin")) if root.exists() else []:
        try:
            day = dt.date.fromisoformat(path.stem)
        except ValueError:
            continue
        start = dt.datetime.combine(day, dt.time()).timestamp()
        if (t1 is not None and start > t1) or (t0 is not None and start + 90000 < t0):
            continue
        data = path.read_bytes()
        parts.append(np.frombuffer(data[:len(data) // HUM_RECORD.itemsize * HUM_RECORD.itemsize], HUM_RECORD))
    if not parts:
        return _empty_trace()
    rec = np.concatenate(parts)
    t = rec["t"].astype(np.float64)
    sel = np.ones(len(rec), bool)
    if t0 is not None:
        sel &= t >= t0
    if t1 is not None:
        sel &= t < t1
    rec, t = rec[sel], t[sel]
    order = np.argsort(t, kind="stable")
    rec, t = rec[order], t[order]
    enf = rec["enf"].astype(np.float64)
    mains = 50.0 if np.isfinite(enf).any() and np.nanmedian(enf) < 55 else MAINS_HZ
    return HumTrace(t, enf, rec["f"].astype(np.float64), rec["db"].astype(np.float64), mains,
                    float(t[-1] - t[0] + 1) if len(t) else 0.0)


def summary(since, until=None, root: Path | None = None) -> dict:
    """What the hum log holds between since and until (for `monitor summary` and `hum summary`)."""
    log = read_log(since, until, root)
    out = {"available": len(log) > 0, "folder": str(root or folder()), **log.to_dict()}
    out["note"] = ("The mains grid frequency and the hum lines' frequency and level (dB re a full-scale sine), "
                   "measured once a second from 8 s of sound while the Room monitor listens.")
    return out


# ---- when was a recording made? -------------------------------------------------------------------

def _xcorr(a: np.ndarray, b: np.ndarray, n_out: int) -> np.ndarray:
    """sum_j a[k + j] b[j] for k = 0..n_out-1 (FFT)."""
    nf = 1 << int(math.ceil(math.log2(len(a) + len(b))))
    return np.fft.irfft(np.fft.rfft(a, nf) * np.conj(np.fft.rfft(b, nf)), nf)[:n_out]


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t).isoformat(timespec="seconds")


def match_recording(trace: HumTrace, log: HumTrace | None = None, top: int = 3) -> dict:
    """Find when a recording was made: slide its grid-frequency trace along the log (Pearson r of the
    wander, any steady offset allowed: recorders' clocks are a few ppm off) and report the best places.

    log=None reads the whole saved log. Returns {matches [{start, start_iso, end_iso, r, rms_mhz, offset_mhz,
    overlap_s}] best first, confidence high/medium/low, margin, sentence, ...}. Raises HumError when the
    recording has too little clear hum or the log is empty or doesn't overlap it."""
    if log is None:
        log = read_log()
    y = np.asarray(trace.enf_hz, float)
    ny = int(np.isfinite(y).sum())
    if ny < 30:
        raise HumError("The recording has under 30 seconds of clear mains hum; it can't be matched.")
    if not len(log):
        raise HumError("No hum log yet: the Room monitor logs the mains hum while the app is listening.")
    lt = np.round(log.times).astype(np.int64)
    g0 = int(lt.min())
    G = int(lt.max()) - g0 + 1
    M = len(y)
    pad = M - 1                                                 # the recording may run past either end of the log
    x = np.full(G + 2 * pad, np.nan)
    x[lt - g0 + pad] = log.enf_hz
    mx, my = np.isfinite(x), np.isfinite(y)
    x0 = np.where(mx, x - np.nanmean(x), 0.0)
    y0 = np.where(my, y - np.nanmean(y), 0.0)
    fx, fy = mx.astype(float), my.astype(float)
    K = len(x) - M + 1
    n = np.round(_xcorr(fx, fy, K))
    sx, sy = _xcorr(x0, fy, K), _xcorr(fx, y0, K)
    sxy, sxx, syy = _xcorr(x0, y0, K), _xcorr(x0 ** 2, fy, K), _xcorr(fx, y0 ** 2, K)
    need = max(30, int(0.6 * ny))
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n
        vx, vy = sxx - sx ** 2 / n, syy - sy ** 2 / n
        r = np.where((n >= need) & (vx > 0) & (vy > 0), cov / np.sqrt(np.abs(vx * vy)), np.nan)
    if not np.isfinite(r).any():
        raise HumError("No stretch of the hum log overlaps the recording's hum for long enough.")
    step = float(np.median(np.diff(trace.times))) if len(trace.times) > 1 else HOP_S
    rr = np.where(np.isfinite(r), r, -np.inf)
    picks = []
    for _ in range(max(1, top) + 1):
        k = int(np.argmax(rr))
        if not np.isfinite(rr[k]):
            break
        d = 0.0
        if 0 < k < K - 1 and np.isfinite(r[k - 1]) and np.isfinite(r[k + 1]):
            den = r[k - 1] - 2 * r[k] + r[k + 1]
            d = float(min(max(0.5 * (r[k - 1] - r[k + 1]) / den, -0.5), 0.5)) if den < 0 else 0.0
        start = g0 - pad + k + d - float(trace.times[0]) if len(trace.times) else g0 - pad + k
        nn = n[k]
        rms = math.sqrt(max(vx[k] + vy[k] - 2 * cov[k], 0.0) / nn)
        offset = (sx[k] - sy[k]) / nn + np.nanmean(x) - np.nanmean(y)
        picks.append({"start": round(start, 2), "start_iso": _iso(start),
                      "end_iso": _iso(start + max(trace.duration_s, M * step)), "r": round(float(r[k]), 3),
                      "rms_mhz": round(rms * 1e3, 2), "offset_mhz": round(-offset * 1e3, 2), "overlap_s": int(nn)})
        lo, hi = max(0, k - M // 2), min(K, k + M // 2 + 1)
        rr[lo:hi] = -np.inf
    best = picks[0]
    second = picks[1]["r"] if len(picks) > 1 else 0.0
    margin = best["r"] - max(second, 0.0)
    conf = ("high" if best["r"] >= 0.8 and margin >= 0.15 else
            "medium" if best["r"] >= 0.6 and margin >= 0.08 else "low")
    sentence = (f"This recording best matches the hum log at {best['start_iso'].replace('T', ' ')} "
                f"(r = {best['r']:.2f}, {conf} confidence; the next best place has r = {second:.2f}).")
    if conf == "low":
        sentence += " That isn't clearly better than other places, so it may not have been recorded here or then."
    return {"matches": picks[:max(1, top)], "confidence": conf, "margin": round(margin, 3), "sentence": sentence,
            "log_from_iso": _iso(g0), "log_to_iso": _iso(g0 + G - 1), "recording": trace.to_dict(),
            "note": "r: how alike the grid frequency's wander is (1 = identical). offset_mhz: the recording's steady "
                    "frequency offset (its recorder's clock). start: Unix time of the recording's first sample."}


# ---- does a line follow the grid? -----------------------------------------------------------------

def _ordinal(k: float) -> str:
    n = int(round(k))
    if abs(k - n) > 0.02:
        return f"{k:.2f}x"
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')} harmonic"


def follows_grid(x: np.ndarray, fs: float, line_hz: float, mains_hz: float = MAINS_HZ) -> dict:
    """Whether the line near `line_hz` moves with the mains grid (mains-locked: it shifts line_hz/mains_hz
    times as much as the grid frequency) or not (a motor, fan or other source with its own speed).

    Returns {follows (bool | None), correlation, ratio (Hz the line moves per Hz of grid), expected_ratio,
    ratio_vs_expected, line_hz, grid_swing_mhz, line_swing_mhz, level_db, seconds, sentence, ...}. Raises
    HumError when the line is above 0.45 x fs, the recording is too short or there's no clear line."""
    line_hz = float(line_hz)
    if line_hz >= 0.45 * fs:
        raise HumError(f"A recording at {fs:g} Hz can't measure a line at {line_hz:g} Hz: pick one below "
                       f"{0.45 * fs:g} Hz.")
    wide = max(1.0, 0.05 * line_hz / mains_hz)     # a mains-locked line swings line/mains x the grid's +-50 mHz
    low = line_hz + wide + NOISE_SPAN_HZ <= _Decimator(fs).fs / 4      # inside the plain stream's flat band
    shift = 0.0 if low else line_hz - LINE_AT_HZ                # a higher line is measured shifted to LINE_AT_HZ
    seen = _track(x, fs, [line_hz - shift], [wide], shift_hz=shift)     # the strongest peak within +-wide
    ok = seen[3][:, 0] >= SNR_DB if len(seen[0]) else np.zeros(0, bool)
    if len(seen[0]) < 30:
        raise HumError(f"The recording is too short: it needs at least {30 + WINDOW_S:.0f} s.")
    if ok.sum() < 30:
        raise HumError(f"There's no clear line within {wide:.3g} Hz of {line_hz:g} Hz.")
    found = float(np.median(seen[1][ok, 0])) + shift
    refs = [h for h in HARMONICS if abs(mains_hz * h - found) > 1.0]
    ref_c, ref_h = [mains_hz * h for h in refs], [SEARCH_HZ * h for h in refs]
    half = max(0.3, 0.05 * found / mains_hz)
    if low:                                                     # one pass: the line and the hum lines
        times, fr, db, sn = _track(x, fs, [found] + ref_c, [half] + ref_h)
        lf, ls, fr, sn = fr[:, :1], sn[:, :1], fr[:, 1:], sn[:, 1:]
    else:                                                       # the shifted line, then the hum lines plain
        times, lf, db, ls = _track(x, fs, [found - shift], [half], shift_hz=shift)
        if refs:
            _, fr, _, sn = _track(x, fs, ref_c, ref_h)
    line = np.where(ls[:, 0] >= SNR_DB, lf[:, 0] + shift, np.nan)
    grid = np.array([_enf(fr[i], sn[i], refs) for i in range(len(times))]) if refs else np.full(len(times), np.nan)
    expected = found / mains_hz
    good = np.isfinite(line) & np.isfinite(grid)
    out = {"requested_hz": line_hz, "line_hz": round(found, 4), "mains_hz": mains_hz,
           "expected_ratio": round(expected, 3), "seconds": int(good.sum()),
           "level_db": round(float(np.nanmedian(db[:, 0])), 1),
           "grid_reference": [mains_hz * h for h in refs]}
    if good.sum() < 30:
        out.update(follows=None, correlation=None, ratio=None, ratio_vs_expected=None,
                   sentence=f"There's not enough clear mains hum besides the {found:.2f} Hz line to compare it with "
                            "the grid.")
        return out
    dl = line[good] - line[good].mean()
    dg = grid[good] - grid[good].mean()
    r = float(np.sum(dl * dg) / math.sqrt(np.sum(dl ** 2) * np.sum(dg ** 2))) if np.any(dl) and np.any(dg) else 0.0
    slope = float(np.sum(dl * dg) / np.sum(dg ** 2)) if np.any(dg) else 0.0
    rel = slope / expected
    out.update(correlation=round(r, 3), ratio=round(slope, 3), ratio_vs_expected=round(rel, 3),
               grid_swing_mhz=round(float(np.ptp(grid[good])) * 1e3, 1),
               line_swing_mhz=round(float(np.ptp(line[good])) * 1e3, 1))
    if np.std(dg) * 1e3 < 0.5:
        out.update(follows=None, sentence=f"The grid barely moved during this recording, so there's no telling "
                                          f"whether the {found:.2f} Hz line follows it.")
        return out
    follows = bool(r >= 0.7 and 0.6 <= rel <= 1.4)
    out["follows"] = follows
    if follows:
        out["sentence"] = (f"The {found:.2f} Hz line moves with the mains grid (r = {r:.2f}; it shifts {slope:.1f}x as "
                           f"much as the {mains_hz:g} Hz grid frequency, as its {_ordinal(expected)} should): it "
                           "comes from mains-powered electrics (a transformer, power supply or wiring).")
    else:
        out["sentence"] = (f"The {found:.2f} Hz line doesn't follow the mains grid (r = {r:.2f}, it shifts {slope:.1f}x "
                           f"where a mains-locked line would shift {expected:.1f}x): it's probably a motor, fan or "
                           "other source with its own speed.")
    return out
