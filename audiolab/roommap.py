"""Room map engine: where the mic, the walls and the ceiling are, from log sweeps played on two speakers. Pure
numpy (no Qt, no scipy); used by the Room map window, the CLI (`map`) and the MCP server (`room_map`).

Frame (metres): origin on the floor between the speakers, x along them (left at -spacing/2, right at +spacing/2),
y into the room (grilles at y = 0), z up. Spots must be in front (y > 0): two distances can't tell front from back.
JSON fields are SI (`_m`, `_s`, `_hz`, `_db`), plus `_cm` / `_ft` where handy.

A spot's `program(plan, fs)` plays sweeps LEFT, RIGHT, LEFT, ... (`plan.repeats` each, `plan.interval_s` apart),
then silence for the room's decay and up to `plan.max_latency_s` of playback->capture latency.
Capture contract: capture[0] is the mic frame recorded at the nominal moment program frame 0 was written (duplex:
the same callback block; separate: the same frame index, each stream counting from when it opened and both kept
open all session); float, full scale 1.0, first channel used. start_s: when program frame 0 played, in seconds on
the playback clock since the session started. Calibrations (mic touching the LEFT speaker's grille, at the start
and the end) give the latency, the spacing when `Setup.spacing_m` is None, and the latency drift between them.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import functools
import json
import math
import shutil
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import paths

LEFT, RIGHT = 0, 1
SPEAKERS = ("left", "right")
DUPLEX, SEPARATE = "duplex", "separate"
SESSION_VERSION = 1
CALIBRATION_HINT = ("Hold the mic at the front centre of the LEFT speaker, touching the grille, and keep still "
                    "while the sweeps play.")
RIGHT_NOT_HEARD = "Couldn't hear the right speaker. Check both speakers play, then redo the calibration."
DESK_NOTE = ("All spots were at about the same height, so the heatmap can't tell above from below (a shelf above "
             "looks like a table below).")
HEATMAP_NOTE = ("Heatmap: where else sound bounced (furniture, objects), leaving out the walls, floor and ceiling "
                "already found. Brighter = a stronger echo from there.")

IR_PRE_S = 0.02             # IR kept before each sweep's emission (noise reference)
IR_POST_S = 0.1             # IR kept after the latest possible latency
MAX_RANGE_M = 15.0          # farthest a direct sound is looked for
MAX_EXTRA_M = 12.0          # echo profiles reach this far past the direct sound
MIN_EXTRA_M = 0.08          # echoes closer than this to the direct sound are its own tail
HALF_TAPS = 24              # windowed-sinc half length for resampling / fractional delays
WALL_BLOCK = 20_000         # wall search: values (rows x angles x distances) scored at once (small blocks stay fast)


class RoomMapError(ValueError):
    """A plain-English reason the room map can't be made (bad capture, missing calibration, unknown session)."""


def speed_of_sound(temp_c: float = 20.0) -> float:
    """Speed of sound in air (m/s) at `temp_c` degrees Celsius."""
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)


def _r(x, nd: int = 4):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v, nd) for v in x]
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


# ---------------------------------------------------------------------------------------------- stimulus


@dataclass(frozen=True)
class SweepPlan:
    """What plays at each spot. interval_s is from one sweep's start to the next (left, right, left, ...).
    The levels don't enter the analysis, so a session's plan may be replaced with another level between spots
    (`session.plan = dataclasses.replace(plan, level_db=...)`); the timing fields must stay the same."""
    f1_hz: float = 100.0
    f2_hz: float = 20000.0
    sweep_s: float = 0.75
    fade_in_s: float = 0.02
    fade_out_s: float = 0.005
    repeats: int = 3
    interval_s: float = 1.25
    lead_s: float = 0.25
    max_latency_s: float = 0.35
    tail_s: float = 0.5
    level_db: float = -30.0
    calibration_level_db: float = -50.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> SweepPlan:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass(frozen=True)
class Event:
    index: int
    speaker: int        # LEFT = 0, RIGHT = 1
    repeat: int
    start: int          # program sample where the sweep starts


@dataclass(frozen=True)
class Schedule:
    fs: int
    events: tuple
    length: int         # program samples (= capture_frames)
    sweep_len: int

    def to_dict(self) -> dict:
        return {"fs": self.fs, "length": self.length, "sweep_len": self.sweep_len,
                "events": [{"speaker": SPEAKERS[e.speaker], "repeat": e.repeat, "start_s": e.start / self.fs}
                           for e in self.events]}


def schedule(plan: SweepPlan, fs: int) -> Schedule:
    """When each sweep starts in the program."""
    n_sweep = int(round(plan.sweep_s * fs))
    if plan.interval_s < plan.sweep_s + 0.2 or plan.repeats < 1:
        raise RoomMapError("The sweep plan needs at least one repeat and 0.2 s of quiet between sweeps.")
    if IR_PRE_S + plan.max_latency_s + IR_POST_S > plan.interval_s - 0.05:
        raise RoomMapError("The sweeps are too close together for that much latency: leave more time between them.")
    events = tuple(Event(k, k % 2, k // 2, int(round((plan.lead_s + k * plan.interval_s) * fs)))
                   for k in range(2 * plan.repeats))
    length = events[-1].start + n_sweep + int(round((plan.max_latency_s + plan.tail_s) * fs))
    return Schedule(int(fs), events, int(length), n_sweep)


def sweep(plan: SweepPlan, fs: int) -> np.ndarray:
    """One exponential (log) sweep, unit peak, with raised-cosine fades."""
    f1, f2 = plan.f1_hz, min(plan.f2_hz, 0.45 * fs)
    n = int(round(plan.sweep_s * fs))
    t = np.arange(n) / fs
    k = math.log(f2 / f1)
    x = np.sin(2 * np.pi * f1 * plan.sweep_s / k * (np.exp(t * k / plan.sweep_s) - 1.0))
    fades = ((int(round(plan.fade_in_s * fs)), slice(None)), (int(round(plan.fade_out_s * fs)), slice(None, None, -1)))
    for m, sl in fades:
        if m > 1:
            ramp = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
            x[sl][:m] *= ramp
    return x


def program(plan: SweepPlan, fs: int, calibration: bool = False) -> tuple[np.ndarray, Schedule]:
    """Stereo float32 (n, 2) to play at a spot at plan.level_db (dBFS peak), or a calibration (quieter), and its
    schedule."""
    sch = schedule(plan, fs)
    sw = sweep(plan, fs) * 10 ** ((plan.calibration_level_db if calibration else plan.level_db) / 20)
    out = np.zeros((sch.length, 2), np.float32)
    for e in sch.events:
        out[e.start:e.start + sch.sweep_len, e.speaker] = sw
    return out, sch


def capture_frames(plan: SweepPlan, fs: int) -> int:
    """How many mic frames to record per spot (from the frame aligned with program sample 0)."""
    return schedule(plan, fs).length


@dataclass
class Setup:
    """The user's setup. spacing_m None = 'auto' (from the calibration). Heights are from the floor to the speaker
    centres / the mic. calib_offset_m: the calibrating mic's distance from the left speaker's acoustic centre.
    clock: "duplex" (one stream, shared clock) or "separate" (input and output streams)."""
    spacing_m: float | None = None
    speaker_height_m: float = 1.0
    mic_height_m: float = 1.0
    temperature_c: float = 20.0
    calib_offset_m: float = 0.02
    clock: str = DUPLEX

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> Setup:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


# ---------------------------------------------------------------------------------------------- signal helpers


def _mono(capture) -> np.ndarray:
    x = np.asarray(capture, dtype=np.float64)
    if x.ndim == 2:
        x = x[:, 0]
    return x


def _warp(x: np.ndarray, start: float, step: float, n_out: int, half: int = HALF_TAPS, tol: float = 0.01) -> np.ndarray:
    """y[m] = x(start + m * step) by windowed-sinc interpolation (Blackman window); outside x = 0. The fractional
    delay is held constant over blocks short enough that it drifts by under `tol` samples (cheap for the tiny rate
    differences between sound-card clocks)."""
    xp = np.concatenate([np.zeros(half + 2), np.asarray(x, float), np.zeros(half + 2)])
    k = np.arange(-half + 1, half + 1)
    block = n_out if step == 1.0 else int(max(32, min(1 << 15, tol / abs(step - 1.0))))
    m0s = np.arange(0, n_out, block)
    m1s = np.minimum(m0s + block, n_out)
    mc = 0.5 * (m0s + m1s - 1)
    off = start + mc * step - mc
    whole = np.floor(off)
    t = k[None, :] - (off - whole)[:, None]                  # every block's taps at once
    taps = np.sinc(t) * (0.42 + 0.5 * np.cos(np.pi * t / half) + 0.08 * np.cos(2 * np.pi * t / half))
    y = np.empty(n_out)
    for m0, m1, w, h in zip(m0s.tolist(), m1s.tolist(), whole.astype(np.int64).tolist(), taps):
        a = m0 + w + half + 2 + int(k[0])
        b = m1 - 1 + w + half + 2 + int(k[-1]) + 1
        if 0 <= a and b <= len(xp):
            seg = xp[a:b]
        else:
            seg = np.zeros(b - a)
            lo, hi = max(a, 0), min(b, len(xp))
            if hi > lo:
                seg[lo - a:hi - a] = xp[lo:hi]
        y[m0:m1] = np.convolve(seg, h[::-1], "valid")
    return y


def _envelope(x: np.ndarray) -> np.ndarray:
    """Magnitude of the analytic signal along the last axis."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return np.abs(np.fft.ifft(np.fft.fft(x, axis=-1) * h, axis=-1))


def _peak(y: np.ndarray, i: int) -> tuple[float, float]:
    """Sub-sample peak position and height near index i (Gaussian / log-parabola fit)."""
    if i <= 0 or i >= len(y) - 1:
        return float(i), float(y[i])
    a, b, c = np.log(np.maximum(y[i - 1:i + 2], 1e-30))
    den = a - 2 * b + c
    if den >= 0:
        return float(i), float(y[i])
    d = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return i + d, float(np.exp(b - 0.25 * (a - c) * d))


def _first_strong(env: np.ndarray, lo: int, hi: int, frac: float = 0.5) -> tuple[float, float] | None:
    """The first peak in env[lo:hi] that reaches `frac` of the window's maximum (sub-sample)."""
    lo, hi = max(int(lo), 1), min(int(hi), len(env) - 1)
    if hi - lo < 3:
        return None
    w = env[lo:hi]
    i = int(np.flatnonzero(w >= frac * w.max())[0])
    while i + 1 < len(w) and w[i + 1] > w[i]:
        i += 1
    return _peak(env, lo + i)


def _running(a: np.ndarray, half: int, fn) -> np.ndarray:
    """Running `fn` (np.max / np.median ...) over 2*half+1 samples along the last axis (edges repeated)."""
    if half < 1:
        return a.copy()
    pad = [(0, 0)] * (a.ndim - 1) + [(half, half)]
    return fn(sliding_window_view(np.pad(a, pad, mode="edge"), 2 * half + 1, axis=-1), axis=-1)


@functools.lru_cache(maxsize=8)
def _inverse(plan: SweepPlan, fs: int, n: int) -> np.ndarray:
    """Band-limited inverse filter of the sweep for an n-point FFT."""
    s = np.fft.rfft(sweep(plan, fs), n)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    f1, f2 = plan.f1_hz, min(plan.f2_hz, 0.45 * fs)
    lf = np.log(np.maximum(f, 1e-3))
    lo = np.clip((lf - math.log(f1)) / math.log(1.5), 0, 1)
    hi = np.clip((math.log(0.98 * f2) - lf) / math.log(0.98 / 0.85), 0, 1)
    band = (0.5 - 0.5 * np.cos(np.pi * lo)) * (0.5 - 0.5 * np.cos(np.pi * hi))
    p = np.abs(s) ** 2
    return np.conj(s) * band / (p + 1e-4 * p.max())


def _deconvolve_all(x: np.ndarray, plan: SweepPlan, fs: int) -> np.ndarray:
    n = 1 << int(math.ceil(math.log2(len(x) + int(plan.sweep_s * fs) + 16)))
    return np.fft.irfft(np.fft.rfft(x, n) * _inverse(plan, fs, n), n)


def _segments(raw: np.ndarray, sch: Schedule, pre: int, post: int) -> np.ndarray:
    """(2, repeats, pre + post) IR segments, sample `pre` = the sweep's emission."""
    reps = len(sch.events) // 2
    out = np.zeros((2, reps, pre + post))
    for e in sch.events:
        a, b = e.start - pre, e.start + post
        seg = raw[max(a, 0):min(b, len(raw))]
        out[e.speaker, e.repeat, max(0, -a):max(0, -a) + len(seg)] = seg
    return out


def _xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int, up: int = 16) -> float:
    """Sub-sample lag of a relative to b (positive = a later): cross-correlation band-limited-interpolated `up`
    times finer (zero-padded FFT), then a parabola through the top three points."""
    n = 1 << int(math.ceil(math.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n * up)
    lags = np.arange(-max_lag * up, max_lag * up + 1)
    vals = c[lags]
    i = int(np.argmax(vals))
    if 0 < i < len(vals) - 1:
        y0, y1, y2 = vals[i - 1], vals[i], vals[i + 1]
        den = y0 - 2 * y1 + y2
        return float((lags[i] + (0.5 * (y0 - y2) / den if den < 0 else 0.0)) / up)
    return float(lags[i] / up)


def _estimate_rate(segs: np.ndarray, sch: Schedule) -> float:
    """Capture clock minus playback clock (ppm) from how the repeats' IRs drift against the known spacing."""
    d, ds = [], []
    for spk in (LEFT, RIGHT):
        ref = segs[spk, 0]
        ip = int(np.argmax(_envelope(ref)))
        a = max(ip - 256, 0)
        r0 = ref[a:a + 2048]
        starts = {e.repeat: e.start for e in sch.events if e.speaker == spk}
        for rep in range(1, segs.shape[1]):
            d.append(_xcorr_lag(segs[spk, rep, a:a + 2048], r0, 256))
            ds.append(starts[rep] - starts[0])
    if not d:
        return 0.0
    d, ds = np.array(d), np.array(ds, float)
    eps = float(np.sum(d * ds) / np.sum(ds ** 2))
    good = np.abs(d - eps * ds) <= 1.0                   # a repeat that locked onto another arrival
    if not good.all() and good.sum() >= 2:
        eps = float(np.sum(d[good] * ds[good]) / np.sum(ds[good] ** 2))
    return eps * 1e6


@dataclass
class Measured:
    """Deconvolved impulse responses of one capture. Time axis of `irs`/`repeats`: sample `pre` = the sweep's
    emission (program time), so the direct sound sits at pre + (latency + distance / c) * fs."""
    fs: int
    pre: int
    irs: np.ndarray             # (2, n) averaged over the repeats, per speaker
    repeats: np.ndarray         # (2, repeats, n)
    rate_ppm: float             # capture clock minus playback clock (estimated; 0 for duplex)
    drift_corrected: bool
    peak_dbfs: float
    clipped: bool


def deconvolve(capture, plan: SweepPlan, fs: int, clock: str = DUPLEX, drift_correction: bool = True) -> Measured:
    """Impulse responses of one capture: inverse-filter (FFT) deconvolution of the whole capture; with separate
    clocks the rate mismatch is estimated from the repeats' spacing and (if drift_correction) the capture is
    resampled onto the playback clock first; then the repeats are cut out and averaged."""
    x = _mono(capture)
    sch = schedule(plan, fs)
    if len(x) < sch.events[-1].start + sch.sweep_len:
        raise RoomMapError("The recording is shorter than the sweeps: record the whole program, including the "
                           "quiet after the last sweep.")
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    pre, post = int(round(IR_PRE_S * fs)), int(round((plan.max_latency_s + IR_POST_S) * fs))
    raw = _deconvolve_all(x, plan, fs)
    rate, corrected = 0.0, False
    if clock == SEPARATE and plan.repeats > 1:
        rate = _estimate_rate(_segments(raw, sch, pre, post), sch)
        if drift_correction and abs(rate) > 0.01:
            b = 1.0 + rate * 1e-6
            x = _warp(x, 0.0, b, int((len(x) - 1) / b))
            raw = _deconvolve_all(x, plan, fs)
            corrected = True
    segs = _segments(raw, sch, pre, post)
    return Measured(int(fs), pre, segs.mean(axis=1), segs, rate, corrected,
                    20 * math.log10(max(peak, 1e-12)), peak >= 0.98)


def _noise_rms(env: np.ndarray, end: int, fs: int) -> float:
    end = max(min(end, len(env)), int(0.005 * fs))
    return float(np.sqrt(np.mean(env[:end] ** 2))) + 1e-15


# ---------------------------------------------------------------------------------------------- level check


@dataclass
class LevelCheck:
    snr_db: float                # direct sound above the background, in the averaged IR
    echo_snr_db: float           # strongest echo above the background
    peak_dbfs: float             # loudest sample the mic recorded
    clipped: bool
    ok: bool
    advice: str
    suggested_level_db: float    # sweep level to use next

    def to_dict(self) -> dict:
        return {"snr_db": _r(self.snr_db, 1), "echo_snr_db": _r(self.echo_snr_db, 1),
                "peak_dbfs": _r(self.peak_dbfs, 1), "clipped": self.clipped, "ok": self.ok, "advice": self.advice,
                "suggested_level_db": _r(self.suggested_level_db, 1)}


def level_check(capture, plan: SweepPlan, fs: int, clock: str = DUPLEX, level_db: float | None = None) -> LevelCheck:
    """How well the sweeps (played at `level_db`, default plan.level_db) stand above the room's noise, for the
    Measure page's level check: echoes need about 30 dB to be mapped."""
    level = plan.level_db if level_db is None else level_db
    m = deconvolve(capture, plan, fs, clock, drift_correction=False)
    c = speed_of_sound()
    env = _envelope(m.irs)
    snr, echo = [], []
    for spk in (LEFT, RIGHT):
        hi = m.pre + int((plan.max_latency_s + MAX_RANGE_M / c) * fs)
        i = m.pre + int(np.argmax(env[spk, m.pre:hi]))
        pk = env[spk, i]
        noise = _noise_rms(env[spk], m.pre - int(0.002 * fs), fs)
        a, b = i + int(0.3 / c * fs), i + int(10.0 / c * fs)
        snr.append(20 * math.log10(max(pk, 1e-30) / noise))          # silence: very negative, not a crash
        echo.append(20 * math.log10(max(float(env[spk, a:b].max()) if b > a else 0.0, 1e-15) / noise))
    snr_db, echo_db = min(snr), min(echo)
    headroom = level + (-6.0 - m.peak_dbfs)                 # keeps the mic's loudest sample at -6 dBFS or below
    ok = (not m.clipped) and echo_db >= 30.0
    if m.clipped:
        suggested = level - 12.0
    elif ok:
        suggested = min(level, headroom)
    else:
        suggested = min(level + (40.0 - echo_db), headroom, -6.0)
    suggested = float(suggested)
    if m.clipped:
        advice = "Too loud: the mic overloaded. Turn the sweeps down."
    elif echo_db < 30.0:
        advice = (f"Too quiet: the echoes are only {echo_db:.0f} dB above the background noise (30 dB or more "
                  "is needed). Turn the sweeps up, or make the room quieter.")
    elif snr_db > 75.0 and m.peak_dbfs > -12.0:
        advice = "Fine, but close to overloading the mic: you can turn it down a little."
    else:
        advice = f"Good: the echoes stand {echo_db:.0f} dB above the background noise."
    return LevelCheck(snr_db, echo_db, m.peak_dbfs, m.clipped, ok, advice, suggested)


# ---------------------------------------------------------------------------------------------- calibration


@dataclass
class Calibration:
    which: str                   # "start" | "end"
    latency_s: float             # playback -> capture delay (sound leaving the speaker to the mic frame)
    spacing_m: float             # measured left-right speaker spacing
    rate_ppm: float              # capture clock minus playback clock
    snr_db: float
    problems: list
    ok: bool
    start_s: float = 0.0

    def to_dict(self) -> dict:
        return {"which": self.which, "latency_s": _r(self.latency_s, 7), "spacing_m": _r(self.spacing_m, 4),
                "spacing_in": _r(self.spacing_m / 0.0254, 1), "rate_ppm": _r(self.rate_ppm, 2),
                "snr_db": _r(self.snr_db, 1), "problems": list(self.problems), "ok": self.ok,
                "start_s": _r(self.start_s, 4)}


def analyse_calibration(capture, plan: SweepPlan, fs: int, setup: Setup, which: str = "start", start_s: float = 0.0,
                        drift_correction: bool = True) -> Calibration:
    """Latency and (auto) speaker spacing from a capture with the mic at the left speaker's front centre."""
    return _calibration(deconvolve(capture, plan, fs, setup.clock, drift_correction), plan, setup, which, start_s)


def _calibration(m: Measured, plan: SweepPlan, setup: Setup, which: str, start_s: float) -> Calibration:
    fs, c, off = m.fs, speed_of_sound(setup.temperature_c), setup.calib_offset_m
    env = _envelope(m.irs)
    left = _first_strong(env[LEFT], m.pre, m.pre + int(plan.max_latency_s * fs) + int(0.01 * fs))
    if left is None:
        raise RoomMapError("Couldn't hear the left speaker's sweeps: check the speakers are on and the mic works.")
    noise = _noise_rms(env[LEFT], int(left[0]) - int(0.003 * fs), fs)
    snr = 20 * math.log10(max(left[1], 1e-30) / noise)              # silence: very negative, not a crash
    if snr < 10:
        raise RoomMapError("Couldn't hear the left speaker's sweeps: check the speakers are on and the mic works.")
    latency = (left[0] - m.pre) / fs - off / c
    right = _first_strong(env[RIGHT], int(left[0]) + int(0.05 / c * fs), int(left[0]) + int(5.0 / c * fs))
    problems = []
    spacing = float("nan")
    right_snr = -math.inf if right is None else 20 * math.log10(
        max(right[1], 1e-30) / _noise_rms(env[RIGHT], int(right[0]) - int(0.003 * fs), fs))
    if right_snr < 10:                         # the right speaker's "arrival" is only a noise peak: not heard
        right = None
        problems.append(RIGHT_NOT_HEARD)
    else:
        dist = ((right[0] - m.pre) / fs - latency) * c
        spacing = math.sqrt(max(dist * dist - off * off, 0.0))
        snr = min(snr, right_snr)
        if not 0.1 < spacing < 5.0:
            problems.append(f"The right speaker's sound arrived at an odd time (spacing {spacing:.2f} m). Check "
                            "both speakers play and the mic is at the LEFT speaker, then redo the calibration.")
    if m.clipped:
        problems.append("The mic overloaded. Turn the volume down and redo the calibration.")
    if snr < 25:
        problems.append(f"The sweeps were hard to hear over the background noise ({snr:.0f} dB). Turn the volume "
                        "up a little or make the room quieter, then redo the calibration.")
    cons = _consistency(m, [left[0], right[0] if right else None])
    if cons < 0.9:
        problems.append("The repeats didn't match (did the mic move?). Keep it still at the speaker and redo the "
                        "calibration.")
    return Calibration(which, latency, spacing, m.rate_ppm, snr, problems, not problems, float(start_s))


def _consistency(m: Measured, direct: list) -> float:
    """Lowest mean correlation between the repeats' IRs around the direct sound (1 = identical); a speaker whose
    direct sound is None (not heard) is skipped."""
    if m.repeats.shape[1] < 2:
        return 1.0
    worst = 1.0
    for spk in (LEFT, RIGHT):
        if direct[spk] is None:
            continue
        a = int(direct[spk]) - int(0.001 * m.fs)
        seg = m.repeats[spk, :, max(a, 0):a + int(0.04 * m.fs)]
        seg = seg - seg.mean(axis=1, keepdims=True)
        nrm = np.linalg.norm(seg, axis=1) + 1e-30
        cc = (seg @ seg.T) / np.outer(nrm, nrm)
        k = cc.shape[0]
        worst = min(worst, float((cc.sum() - k) / (k * (k - 1))))
    return worst


# ---------------------------------------------------------------------------------------------- one spot


@dataclass
class Quality:
    snr_db: float                # direct sound above the background (dB, worst speaker)
    consistency: float           # correlation between the repeats (1 = identical)
    spread_cm: float             # how far apart the repeats put the mic
    fit_residual_cm: float       # how badly the two distances + mic height fit one position
    clipped: bool
    problems: list               # plain English; empty = fine
    ok: bool

    def to_dict(self) -> dict:
        return {"snr_db": _r(self.snr_db, 1), "consistency": _r(self.consistency, 4),
                "spread_cm": _r(self.spread_cm, 2), "fit_residual_cm": _r(self.fit_residual_cm, 2),
                "clipped": self.clipped, "problems": list(self.problems), "ok": self.ok}


@dataclass
class EchoPeak:
    extra_m: float               # path length beyond the direct sound
    level_db: float              # re the direct sound
    delay_s: float               # after the direct sound
    label: str = ""              # "floor", "ceiling", "wall behind the speakers", "something else" (after the map)

    def to_dict(self) -> dict:
        return {"extra_m": _r(self.extra_m, 4), "extra_cm": _r(self.extra_m * 100, 1),
                "extra_in": _r(self.extra_m / 0.0254, 1), "level_db": _r(self.level_db, 1),
                "delay_ms": _r(self.delay_s * 1000, 3), "label": self.label}


@dataclass
class EchoProfile:
    speaker: str                 # "left" | "right"
    extra_m: np.ndarray          # extra path length (m) for each value
    level_db: np.ndarray         # envelope re the direct sound (dB)
    peaks: list                  # strongest echoes (EchoPeak), nearest first

    def to_dict(self, curves: bool = False) -> dict:
        d = {"speaker": self.speaker, "peaks": [p.to_dict() for p in self.peaks]}
        if curves:
            grid = np.arange(0.0, min(MAX_EXTRA_M, float(self.extra_m[-1])), 0.01)
            d["extra_cm"] = _r(grid * 100, 1)
            d["level_db"] = _r(np.interp(grid, self.extra_m, self.level_db), 1)
        return d


@dataclass
class SpotResult:
    spot_id: str
    name: str
    position_m: np.ndarray | None        # (x, y, z) in the speaker frame; None = couldn't be found
    distances_m: np.ndarray              # (left, right) direct-sound distances
    latency_s: float
    rate_ppm: float
    quality: Quality
    profiles: list                       # [EchoProfile left, EchoProfile right]
    mic_height_m: float
    start_s: float = 0.0
    fs: int = 48000
    de_m: float = 0.0                    # echo grid step (m)
    echo_e0: np.ndarray = field(default=None, repr=False)     # (2,) extra path of echo_env[:, 0]
    echo_env: np.ndarray = field(default=None, repr=False)    # (2, n) envelope re the direct sound (linear)
    irs: np.ndarray = field(default=None, repr=False)         # (2, n) averaged IRs (Measured.irs)
    ir_pre: int = 0

    def to_dict(self, curves: bool = False) -> dict:
        pos = None if self.position_m is None else _r(self.position_m, 4)
        return {"id": self.spot_id, "name": self.name, "position_m": pos,
                "position_ft": None if pos is None else _r(np.asarray(self.position_m) / 0.3048, 3),
                "distances_m": {"left": _r(self.distances_m[0], 4), "right": _r(self.distances_m[1], 4)},
                "mic_height_m": _r(self.mic_height_m, 4), "latency_s": _r(self.latency_s, 7),
                "rate_ppm": _r(self.rate_ppm, 2), "start_s": _r(self.start_s, 3), "quality": self.quality.to_dict(),
                "echoes": {p.speaker: p.to_dict(curves) for p in self.profiles}}


def speaker_positions(setup: Setup, spacing_m: float) -> np.ndarray:
    """(2, 3) left and right speaker centres in the frame."""
    h = setup.speaker_height_m
    return np.array([[-spacing_m / 2, 0.0, h], [spacing_m / 2, 0.0, h]])


def _fit_position(spk: np.ndarray, ranges: np.ndarray, z: float) -> tuple[np.ndarray, float]:
    """Least-squares (x, y >= 0) at height z from distances `ranges` (rows: [speaker index, metres])."""
    S = spk[ranges[:, 0].astype(int)]
    r = ranges[:, 1]
    rl = np.mean(r[ranges[:, 0] == LEFT])
    rr = np.mean(r[ranges[:, 0] == RIGHT])
    xl, xr = spk[LEFT, 0], spk[RIGHT, 0]
    hl = max(rl * rl - (z - spk[LEFT, 2]) ** 2, 0.0)
    hr = max(rr * rr - (z - spk[RIGHT, 2]) ** 2, 0.0)
    x = 0.5 * (xl + xr) + (hl - hr) / (2 * (xr - xl))
    y = math.sqrt(max(hl - (x - xl) ** 2, 0.0))
    p = np.array([x, max(y, 0.05)])
    mu = 1e-3
    for _ in range(30):
        d = np.column_stack([p[0] - S[:, 0], p[1] - S[:, 1], np.full(len(S), z) - S[:, 2]])
        dist = np.linalg.norm(d, axis=1) + 1e-12
        res = dist - r
        J = d[:, :2] / dist[:, None]
        step = np.linalg.solve(J.T @ J + mu * np.eye(2), -J.T @ res)
        p = p + step
        p[1] = abs(p[1])
        if np.linalg.norm(step) < 1e-7:
            break
    d = np.column_stack([p[0] - S[:, 0], p[1] - S[:, 1], np.full(len(S), z) - S[:, 2]])
    res = np.linalg.norm(d, axis=1) - r
    return np.array([p[0], p[1], z]), float(np.sqrt(np.mean(res ** 2)))


def _echo_peaks(extra: np.ndarray, level: np.ndarray, count: int = 6) -> list:
    de = float(extra[1] - extra[0])
    med = _running(level, max(int(0.3 / de), 1), np.median)
    loc = (level[1:-1] >= level[:-2]) & (level[1:-1] > level[2:])
    idx = np.flatnonzero(loc) + 1
    idx = idx[(extra[idx] >= MIN_EXTRA_M) & (level[idx] > -45.0) & (level[idx] - med[idx] > 6.0)]
    idx = idx[np.argsort(-level[idx])]
    keep: list[int] = []
    for i in idx:
        if all(abs(extra[i] - extra[j]) > 0.05 for j in keep):
            keep.append(int(i))
        if len(keep) == count:
            break
    out = []
    for i in sorted(keep):
        pos, val = _peak(10 ** (level / 20), i)
        e = float(np.interp(pos, np.arange(len(extra)), extra))
        out.append(EchoPeak(e, 20 * math.log10(max(val, 1e-12)), 0.0))
    return out


def analyse_spot(capture, plan: SweepPlan, fs: int, setup: Setup, latency_s: float, spacing_m: float,
                 mic_height_m: float | None = None, spot_id: str = "", name: str = "", start_s: float = 0.0,
                 drift_correction: bool = True) -> SpotResult:
    """Position, echo profiles and quality of one spot's capture, given the latency at its time and the spacing."""
    m = deconvolve(capture, plan, fs, setup.clock, drift_correction)
    return _spot(m, setup, latency_s, spacing_m, mic_height_m, spot_id, name, start_s)


def _spot(m: Measured, setup: Setup, latency_s: float, spacing_m: float,
          mic_height_m: float | None, spot_id: str, name: str, start_s: float) -> SpotResult:
    fs, c = m.fs, speed_of_sound(setup.temperature_c)
    z = setup.mic_height_m if mic_height_m is None else float(mic_height_m)
    spk = speaker_positions(setup, spacing_m)
    env = _envelope(m.irs)
    env_rep = _envelope(m.repeats)
    lo = m.pre + int(round((latency_s - 0.005) * fs))
    hi = m.pre + int(round((latency_s + MAX_RANGE_M / c) * fs))
    de = c / fs
    n_echo = int(math.ceil(MAX_EXTRA_M / de)) + 16
    direct, dist, snr, ranges = [], [], [], []
    echo_env = np.zeros((2, n_echo))
    echo_e0 = np.zeros(2)
    profiles = []
    problems = []
    for s in (LEFT, RIGHT):
        pk = _first_strong(env[s], lo, hi)
        if pk is None:
            raise RoomMapError("The recording is too short for the expected latency.")
        direct.append(pk[0])
        dist.append(((pk[0] - m.pre) / fs - latency_s) * c)
        snr.append(20 * math.log10(max(pk[1], 1e-30) / _noise_rms(env[s], int(pk[0]) - int(0.003 * fs), fs)))
        for rep in range(m.repeats.shape[1]):
            pr = _first_strong(env_rep[s, rep], int(pk[0]) - int(0.002 * fs), int(pk[0]) + int(0.002 * fs))
            if pr is not None:
                ranges.append((s, ((pr[0] - m.pre) / fs - latency_s) * c))
        j0 = int(math.floor(pk[0])) - 8
        seg = env[s, max(j0, 0):j0 + n_echo] / max(pk[1], 1e-30)
        echo_env[s, :len(seg)] = seg
        echo_e0[s] = (j0 - pk[0]) * de
        extra = echo_e0[s] + np.arange(n_echo) * de
        level = 20 * np.log10(np.maximum(echo_env[s], 1e-6))
        pks = _echo_peaks(extra, level)
        for p in pks:
            p.delay_s = p.extra_m / c
        profiles.append(EchoProfile(SPEAKERS[s], extra.astype(np.float32), level.astype(np.float32), pks))
    snr_db = min(snr)
    position = None
    residual = float("nan")
    spread = 0.0
    ranges = np.array(ranges, float)
    if snr_db < 10.0:
        problems.append("Couldn't hear the sweeps here. Check the speakers are on and turn them up, then redo "
                        "this spot.")
    else:
        position, residual = _fit_position(spk, ranges, z)
        for s in (LEFT, RIGHT):
            rs = ranges[ranges[:, 0] == s, 1]
            if len(rs) > 1:
                spread = max(spread, float(rs.max() - rs.min()) * 100)
    cons = _consistency(m, direct)
    if m.clipped:
        problems.append("The mic overloaded. Turn the volume down and redo this spot.")
    if 10.0 <= snr_db < 25.0:
        problems.append(f"The sweeps were hard to hear over the background noise ({snr_db:.0f} dB). Turn the "
                        "volume up or make the room quieter, then redo this spot.")
    if cons < 0.9 and snr_db >= 10.0:
        problems.append("The repeats didn't match (something moved or made a noise during the sweeps). Keep still "
                        "and redo this spot.")
    if spread > 2.0:
        problems.append(f"The repeats put the mic {spread:.0f} cm apart. Keep the mic still and redo this spot.")
    if position is not None and residual * 100 > 3.0:
        problems.append(f"The distances to the two speakers don't fit together ({residual * 100:.0f} cm off). "
                        "Check the speaker spacing and the mic height, or redo this spot.")
    if position is not None and position[1] < 0.15:
        problems.append("The mic seems to be beside or behind the speakers; spots need to be in front of them.")
    q = Quality(snr_db, cons, spread, residual * 100, m.clipped, problems, not problems)
    return SpotResult(spot_id, name, position, np.array(dist), float(latency_s), m.rate_ppm, q, profiles, z,
                      float(start_s), fs, de, echo_e0, echo_env, m.irs.astype(np.float32), m.pre)


# ---------------------------------------------------------------------------------------------- the map


@dataclass
class Wall:
    """A vertical plane n.(x, y) = distance_m, n = (cos angle, sin angle) pointing out of the room."""
    distance_m: float
    angle_deg: float
    score: float = 0.0
    support: float = 0.0          # fraction of spot x speaker IRs that show its reflection
    label: str = ""

    @property
    def normal(self) -> np.ndarray:
        a = math.radians(self.angle_deg)
        return np.array([math.cos(a), math.sin(a)])

    def to_dict(self) -> dict:
        n = self.normal
        return {"distance_m": _r(self.distance_m, 4), "distance_ft": _r(self.distance_m / 0.3048, 3),
                "angle_deg": _r(self.angle_deg, 2), "normal": _r(n, 5),
                "foot_m": _r(n * self.distance_m, 4), "label": self.label, "score": _r(self.score, 4),
                "support": _r(self.support, 3)}


@dataclass
class Ceiling:
    height_m: float
    score: float = 0.0
    support: float = 0.0

    def to_dict(self) -> dict:
        return {"height_m": _r(self.height_m, 4), "height_ft": _r(self.height_m / 0.3048, 3),
                "score": _r(self.score, 4), "support": _r(self.support, 3)}


@dataclass
class Heatmap:
    x_m: np.ndarray               # (nx,) cell centres
    y_m: np.ndarray               # (ny,)
    z_m: float                    # slice height
    values: np.ndarray            # (ny, nx) 0..1, NaN outside the walls
    note: str = ""

    def to_dict(self) -> dict:
        v = self.values
        hot = []
        if np.isfinite(v).any():
            flat = np.where(np.isfinite(v), v, -1).ravel()
            for i in np.argsort(-flat)[:200]:
                if flat[i] < 0.5:
                    break
                y, x = divmod(int(i), v.shape[1])
                p = (float(self.x_m[x]), float(self.y_m[y]))
                if all(math.hypot(p[0] - h["x_m"], p[1] - h["y_m"]) > 0.4 for h in hot):
                    hot.append({"x_m": _r(p[0], 3), "y_m": _r(p[1], 3), "value": _r(flat[i], 3)})
                if len(hot) == 5:
                    break
        return {"x_m": [_r(self.x_m[0], 3), _r(self.x_m[-1], 3)], "y_m": [_r(self.y_m[0], 3), _r(self.y_m[-1], 3)],
                "z_m": _r(self.z_m, 3), "cell_m": _r(float(self.x_m[1] - self.x_m[0]), 4), "note": self.note,
                "hot_spots": hot}


@dataclass
class MapResult:
    spots: list
    calibrations: dict
    speakers_m: np.ndarray
    spacing_m: float
    clock: str
    rate_ppm: float
    walls: list
    ceiling: Ceiling | None
    floor_m: float | None         # where the floor reflection says the floor is (check of the heights; ~0)
    heatmap: Heatmap | None
    notes: list
    drift_correction: bool = True
    png: str | None = None

    def room_size(self) -> dict:
        out = {}
        for i, a in enumerate(self.walls):
            for b in self.walls[i + 1:]:
                diff = abs((a.angle_deg - b.angle_deg + 180) % 360 - 180)
                if diff > 175:
                    across = abs(math.cos(math.radians(a.angle_deg)))
                    key = "width_m" if across > 0.7 else "depth_m"
                    out.setdefault(key, _r(a.distance_m + b.distance_m, 4))
        if self.ceiling is not None:
            out["height_m"] = _r(self.ceiling.height_m, 4)
        return out

    def to_dict(self, curves: bool = False) -> dict:
        return {"spots": [s.to_dict(curves) for s in self.spots],
                "calibrations": {k: v.to_dict() for k, v in self.calibrations.items()},
                "speakers_m": {"left": _r(self.speakers_m[LEFT], 4), "right": _r(self.speakers_m[RIGHT], 4)},
                "spacing_m": _r(self.spacing_m, 4), "clock": self.clock, "rate_ppm": _r(self.rate_ppm, 2),
                "drift_correction": self.drift_correction,
                "walls": [w.to_dict() for w in self.walls],
                "ceiling": None if self.ceiling is None else self.ceiling.to_dict(),
                "floor_m": _r(self.floor_m, 4), "room": self.room_size(),
                "heatmap": None if self.heatmap is None else self.heatmap.to_dict(),
                "notes": list(self.notes), "png": self.png,
                "frame": "metres; x along the speakers (right speaker +), origin on the floor between them, "
                         "y into the room, z up"}


def _wall_label(angle_deg: float) -> str:
    names = {-90: "wall behind the speakers", 90: "wall facing the speakers", 0: "wall on the right speaker's side",
             180: "wall on the left speaker's side"}
    best = min(names, key=lambda a: abs((angle_deg - a + 180) % 360 - 180))
    return names[best] if abs((angle_deg - best + 180) % 360 - 180) <= 30 else "slanted wall"


class _Echoes:
    """All usable spots x speakers' echo envelopes, scored for the image-source search."""

    def __init__(self, spots: list, speakers: np.ndarray):
        rows = [(s, k) for s in spots for k in (LEFT, RIGHT)]
        self.M = np.array([s.position_m for s, _ in rows])
        self.S = np.array([speakers[k] for _, k in rows])
        self.e0 = np.array([s.echo_e0[k] for s, k in rows])
        n = min(s.echo_env.shape[1] for s in spots)
        env = np.array([s.echo_env[k, :n] for s, k in rows])
        self.de = spots[0].de_m
        self.n = n
        db = 20 * np.log10(np.maximum(env, 1e-6))
        med = _running(db, max(int(0.3 / self.de), 1), np.median)
        T = np.clip((db - med - 3.0) / 20.0, 0.0, 2.0)
        extra = self.e0[:, None] + np.arange(n)[None, :] * self.de
        T[extra < MIN_EXTRA_M] = 0.0
        self.T = T
        self.T_fine = _running(T, max(int(round(0.015 / self.de)), 1), np.max)
        self.T_coarse = _running(T, max(int(round(0.08 / self.de)), 1), np.max)
        self.u = self.M[:, :2] - self.S[:, :2]
        self.u2 = np.sum(self.u ** 2, axis=1)
        self.D = np.linalg.norm(self.M - self.S, axis=1)
        self.zm, self.zs = self.M[:, 2], self.S[:, 2]

    def at(self, A: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """A (rows, n) linearly interpolated at extra path lengths delta (rows, ...); 0 outside A. In-place steps:
        the wall search calls this on many large blocks."""
        lead = (-1,) + (1,) * (delta.ndim - 1)
        f = delta - self.e0.reshape(lead)
        f /= self.de
        whole = np.floor(f)
        ok = whole >= 0
        ok &= whole < self.n - 1
        f -= whole                                              # fraction past the sample below
        i0 = whole.astype(np.int64)
        np.maximum(i0, 0, out=i0)
        np.minimum(i0, self.n - 2, out=i0)
        i0 += (np.arange(A.shape[0]) * self.n).reshape(lead)
        flat = A.ravel()
        out = np.take(flat, i0)
        out *= 1 - f
        i0 += 1
        f *= np.take(flat, i0)
        out += f
        out[~ok] = 0.0
        return out

    # vertical planes -----------------------------------------------------------------------------------
    def planes(self, thetas) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Speakers, spots and speaker-to-spot offsets along the normals at angles thetas (rad): (rows, angles)."""
        normals = [np.array([math.cos(t), math.sin(t)]) for t in thetas]
        return tuple(np.stack([X @ n for n in normals], axis=1) for X in (self.S[:, :2], self.M[:, :2], self.u))

    def wall_valid(self, planes: tuple, p: np.ndarray) -> np.ndarray:
        """(angles, P): the plane lies more than 5 cm beyond every speaker and spot."""
        sn, mn, _ = planes
        return ((p[None, :] - sn.max(axis=0)[:, None]) > 0.05) & ((p[None, :] - mn.max(axis=0)[:, None]) > 0.05)

    def wall_paths(self, planes: tuple, p: np.ndarray, ceiling: float | None) -> list:
        """Extra paths (first order, + floor, + ceiling), each (rows, angles, P), for the planes at distances p."""
        sn, _, un = planes
        ds = p[None, None, :] - sn[:, :, None]                     # speaker -> plane (rows, angles, P)
        ds4 = 4 * ds
        h2 = ds4 * un[:, :, None]
        np.subtract(self.u2[:, None, None], h2, out=h2)
        ds4 *= ds
        h2 += ds4                                                  # |M - S'|^2, S' = S + 2 ds n
        np.maximum(h2, 0.0, out=h2)
        D = self.D[:, None, None]
        dz2 = [((self.zm - self.zs) ** 2, 1.0), ((self.zm + self.zs) ** 2, 0.5)]
        if ceiling is not None:
            dz2.append(((2 * ceiling - self.zs - self.zm) ** 2, 0.5))
        out = []
        for z2, w in dz2:
            d = h2 + z2[:, None, None]
            np.sqrt(d, out=d)
            d -= D
            out.append((d, w))
        return out

    def wall_score(self, A: np.ndarray, thetas, p: np.ndarray, ceiling: float | None) -> np.ndarray:
        """(angles, P) scores, -1 for planes not beyond every speaker and spot (those aren't scored at all). The
        angles are done a block at a time so the arrays stay small."""
        step = max(1, WALL_BLOCK // (A.shape[0] * len(p)))
        out = np.full((len(thetas), len(p)), -1.0)
        for a in range(0, len(thetas), step):
            planes = self.planes(thetas[a:a + step])
            valid = self.wall_valid(planes, p)
            cols = np.flatnonzero(valid.any(axis=0))
            if not len(cols):
                continue
            j0, j1 = int(cols[0]), int(cols[-1]) + 1
            sc = sum(w * self.at(A, d).mean(axis=0) for d, w in self.wall_paths(planes, p[j0:j1], ceiling))
            out[a:a + step, j0:j1] = np.where(valid[:, j0:j1], sc, -1.0)
        return out

    def support(self, deltas: np.ndarray, A: np.ndarray | None = None) -> float:
        """Fraction of rows whose envelope shows an echo (>= 6 dB above its surroundings) at `deltas` (rows,)."""
        return float(np.mean(self.at(self.T_fine if A is None else A, deltas[:, None]) >= 0.3))

    def masked(self, A: np.ndarray, deltas: list, width: float = 0.03) -> np.ndarray:
        """A copy of A with each row's echoes at the given extra paths (list of (rows,) arrays) removed."""
        A = A.copy()
        extra = self.e0[:, None] + np.arange(self.n)[None, :] * self.de
        for d in deltas:
            A[np.abs(extra - np.asarray(d)[:, None]) < width] = 0.0
        return A

    # horizontal planes ---------------------------------------------------------------------------------
    def height_paths(self, h: np.ndarray, ceiling: bool) -> list:
        """Extra paths for a horizontal plane at heights h (P,): first order (+ floor combos for a ceiling)."""
        u2, zs, zm, D = self.u2[:, None], self.zs[:, None], self.zm[:, None], self.D[:, None]
        h = h[None, :]
        out = [(np.sqrt(u2 + (2 * h - zs - zm) ** 2) - D, 1.0)]
        if ceiling:
            out += [(np.sqrt(u2 + (2 * h + zs - zm) ** 2) - D, 0.5),
                    (np.sqrt(u2 + (2 * h - zs + zm) ** 2) - D, 0.5)]
        return out

    def height_score(self, A: np.ndarray, h: np.ndarray, ceiling: bool) -> np.ndarray:
        return sum(w * self.at(A, d).mean(axis=0) for d, w in self.height_paths(h, ceiling))


def _search_height(ech: _Echoes, lo: float, hi: float, ceiling: bool) -> tuple[float, float, float] | None:
    if hi - lo < 0.05:
        return None
    h = np.arange(lo, hi, 0.01)
    sc = ech.height_score(ech.T_coarse, h, ceiling)
    best = float(h[int(np.argmax(sc))])
    for span, step, A in ((0.03, 0.001, ech.T_fine), (0.02, 0.0005, ech.T), (0.001, 0.00005, ech.T)):
        h = np.arange(max(best - span, lo), min(best + span, hi) + step / 2, step)
        sc = ech.height_score(A, h, ceiling)
        best = float(h[int(np.argmax(sc))])
    score = float(ech.height_score(ech.T, np.array([best]), ceiling)[0])
    return best, score, ech.support(ech.height_paths(np.array([best]), False)[0][0][:, 0])


def _search_walls(ech: _Echoes, ceiling: float | None, explained: list, max_walls: int = 6) -> list:
    """Coarse (angle, distance) grid on widened envelopes, refine the best candidates on sharper ones, then accept
    them strongest first, each one's echoes (and the floor's / ceiling's, `explained`) taken out before the next
    is judged so near-copies of a found wall don't count."""
    thetas = np.radians(np.arange(0.0, 360.0, 1.0))
    p = np.arange(0.1, 10.0, 0.02)
    grid = ech.wall_score(ech.T_coarse, thetas, p, ceiling)                          # (angles, distances)
    cands = []
    g = grid.copy()
    for _ in range(14):
        i, j = np.unravel_index(int(np.argmax(g)), g.shape)
        if g[i, j] <= 0.02:
            break
        cands.append((float(thetas[i]), float(p[j])))
        di = np.abs((np.arange(len(thetas)) - i + 180) % 360 - 180) <= 12
        g[np.ix_(di, np.abs(p - p[j]) <= 0.6)] = -1.0
    refined = []
    for th, pp in cands:
        for span_t, step_t, span_p, step_p, A in ((1.5, 0.1, 0.08, 0.005, ech.T_fine),
                                                  (0.6, 0.02, 0.03, 0.001, ech.T),
                                                  (0.03, 0.002, 0.0015, 0.0001, ech.T)):
            ts = np.radians(np.arange(-span_t, span_t + step_t / 2, step_t)) + th
            ps = np.arange(pp - span_p, pp + span_p + step_p / 2, step_p)
            sc = ech.wall_score(A, ts, ps, ceiling)
            i, j = np.unravel_index(int(np.argmax(sc)), sc.shape)
            th, pp = float(ts[i]), float(ps[j])
        planes, at_pp = ech.planes([th]), np.array([pp])
        if ech.wall_valid(planes, at_pp)[0, 0]:
            refined.append((float(ech.wall_score(ech.T, [th], at_pp, ceiling)[0, 0]), th, pp,
                            [d[:, 0, 0] for d, _ in ech.wall_paths(planes, at_pp, ceiling)]))
    walls: list[Wall] = []
    left = ech.masked(ech.T_fine, explained)
    for score, th, pp, deltas in sorted(refined, key=lambda c: -c[0]):
        ang = (math.degrees(th) + 180.0) % 360.0 - 180.0
        if any(abs((ang - w.angle_deg + 180) % 360 - 180) < 12 and abs(pp - w.distance_m) < 0.6 for w in walls):
            continue
        sup = ech.support(deltas[0], left)
        if sup < 0.35:
            continue
        walls.append(Wall(pp, ang, score, ech.support(deltas[0]), _wall_label(ang)))
        left = ech.masked(left, deltas)
        if len(walls) == max_walls:
            break
    return sorted(walls, key=lambda w: w.angle_deg)


def _explained(ech: _Echoes, walls: list, ceiling: Ceiling | None, floor_h: float) -> list:
    """Every row's extra paths already explained by the found surfaces: [(label, (rows,) metres)]."""
    out = [("floor", ech.height_paths(np.array([floor_h]), False)[0][0][:, 0])]
    if ceiling is not None:
        for k, (d, _) in enumerate(ech.height_paths(np.array([ceiling.height_m]), True)):
            out.append(("ceiling" if k == 0 else "floor and ceiling", d[:, 0]))
    for w in walls:
        paths = ech.wall_paths(ech.planes([math.radians(w.angle_deg)]), np.array([w.distance_m]),
                               None if ceiling is None else ceiling.height_m)
        names = [w.label, f"floor and {w.label}", f"ceiling and {w.label}"]
        out += [(names[k], d[:, 0, 0]) for k, (d, _) in enumerate(paths)]
    return out


def _heatmap(ech: _Echoes, walls: list, explained: list, cell: float = 0.05) -> Heatmap:
    T = ech.T.copy()
    extra = ech.e0[:, None] + np.arange(ech.n)[None, :] * ech.de
    for _, d in explained:
        T[np.abs(extra - d[:, None]) < 0.04] = 0.0
    A = _running(T, max(int(round(0.02 / ech.de)), 1), np.max)
    pts = np.vstack([ech.M[:, :2], ech.S[:, :2]])
    lo, hi = pts.min(axis=0) - 1.5, pts.max(axis=0) + 1.5
    for w in walls:
        foot = w.normal * w.distance_m
        if np.linalg.norm(foot) < 8.0:
            lo, hi = np.minimum(lo, foot - 0.2), np.maximum(hi, foot + 0.2)
    xs = np.arange(lo[0], hi[0] + cell / 2, cell)
    ys = np.arange(lo[1], hi[1] + cell / 2, cell)
    z = float(np.median(ech.zm))
    gx, gy = np.meshgrid(xs, ys)
    g = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
    acc = np.zeros(len(g))
    for r in range(ech.M.shape[0]):
        d = np.linalg.norm(g - ech.S[r], axis=1) + np.linalg.norm(g - ech.M[r], axis=1) - ech.D[r]
        acc += _row_at(A[r], ech.e0[r], ech.de, d)
    vals = np.clip(acc / ech.M.shape[0] / 0.5, 0.0, 1.0).reshape(gx.shape)
    for w in walls:
        outside = (gx * w.normal[0] + gy * w.normal[1]) > w.distance_m
        vals[outside] = np.nan
    note = HEATMAP_NOTE + (" " + DESK_NOTE if float(np.ptp(ech.zm)) < 0.3 else
                           f" Slice at the spots' middle height ({z:.2f} m).")
    return Heatmap(xs, ys, z, vals.astype(np.float32), note)


def _row_at(a: np.ndarray, e0: float, de: float, d: np.ndarray) -> np.ndarray:
    idx = (d - e0) / de
    i0 = np.floor(idx).astype(np.int64)
    f = idx - i0
    ok = (i0 >= 0) & (i0 < len(a) - 1)
    i0 = np.clip(i0, 0, len(a) - 2)
    return np.where(ok, a[i0] * (1 - f) + a[i0 + 1] * f, 0.0)


def build_map(spots: list, speakers_m: np.ndarray, setup: Setup, calibrations: dict | None = None,
              rate_ppm: float = 0.0, drift_correction: bool = True, heatmap: bool = True) -> MapResult:
    """Walls (vertical planes) and ceiling by image-source search over every spot x speaker's echo envelope,
    a floor check, a backprojection heatmap of the rest, and echo labels. No sound needed."""
    notes = []
    usable = [s for s in spots if s.position_m is not None and s.quality.snr_db >= 15.0
              and not (s.quality.fit_residual_cm > 10.0)]
    left_out = [s.spot_id for s in spots if s not in usable]
    if left_out:
        notes.append(f"Left out of the map (couldn't place them reliably): {', '.join(left_out)}.")
    speakers_m = np.asarray(speakers_m, float)
    spacing = float(speakers_m[RIGHT, 0] - speakers_m[LEFT, 0])
    res = MapResult(list(spots), dict(calibrations or {}), speakers_m, spacing, setup.clock, rate_ppm, [], None,
                    None, None, notes, drift_correction)
    if len(usable) < 3:
        notes.append("Measure at least 3 good spots to find walls (15-25 spread around the room is best).")
        return res
    ech = _Echoes(usable, speakers_m)
    top = float(max(ech.zm.max(), ech.zs.max()))
    low = float(min(ech.zm.min(), ech.zs.min()))
    fl = _search_height(ech, -0.6, min(0.4, low - 0.1), ceiling=False)
    floor_h = 0.0
    if fl is not None and fl[2] >= 0.35:
        res.floor_m = floor_h = fl[0]
        if abs(fl[0]) > 0.1:
            notes.append(f"The floor echo says the floor is {fl[0] * 100:+.0f} cm from where the heights put it: "
                         "check the speaker and mic heights.")
    ce = _search_height(ech, top + 0.15, 6.0, ceiling=True)
    if ce is not None and ce[2] >= 0.35:
        res.ceiling = Ceiling(ce[0], ce[1], ce[2])
    else:
        notes.append("No clear ceiling echo.")
    res.walls = _search_walls(ech, None if res.ceiling is None else res.ceiling.height_m,
                              [d for _, d in _explained(ech, [], res.ceiling, floor_h)])
    if len(res.walls) < 4:
        notes.append(f"Found {len(res.walls)} wall(s); more spots near the room's sides help find the rest.")
    explained = _explained(ech, res.walls, res.ceiling, floor_h)
    _label_peaks(usable, explained, len(usable))
    if heatmap:
        res.heatmap = _heatmap(ech, res.walls, explained)
    return res


def _label_peaks(spots: list, explained: list, count: int) -> None:
    for i, s in enumerate(spots[:count]):
        for k, prof in enumerate(s.profiles):
            row = 2 * i + k
            for p in prof.peaks:
                best, err = "something else", 0.03
                for label, d in explained:
                    if abs(d[row] - p.extra_m) < err:
                        best, err = label, abs(d[row] - p.extra_m)
                p.label = best


# ---------------------------------------------------------------------------------------------- PNG


_CMAP = np.array([(0, 0, 4), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66), (245, 125, 21),
                  (250, 193, 39), (252, 255, 164)], float)


def _png_bytes(rgb: np.ndarray) -> bytes:
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (len(data).to_bytes(4, "big") + kind + data
                + (zlib.crc32(kind + data) & 0xFFFFFFFF).to_bytes(4, "big"))

    ihdr = w.to_bytes(4, "big") + h.to_bytes(4, "big") + bytes([8, 2, 0, 0, 0])
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def write_png(result, path) -> Path:
    """The heatmap (inferno colours, dark grey outside the walls) with walls (white lines), speakers (green
    squares) and spots (cyan dots; red = had problems) marked; +y (into the room) points up. No Qt needed."""
    hm = result.heatmap if isinstance(result, MapResult) else result
    if hm is None:
        raise RoomMapError("There's no heatmap to draw (too few good spots).")
    px = 4
    v = hm.values[::-1]                                          # y up
    idx = np.clip(np.nan_to_num(v, nan=0.0) * (len(_CMAP) - 1), 0, len(_CMAP) - 1)
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, len(_CMAP) - 1)
    f = (idx - i0)[..., None]
    rgb = _CMAP[i0] * (1 - f) + _CMAP[i1] * f
    rgb[~np.isfinite(v)] = (45, 45, 48)
    img = np.repeat(np.repeat(rgb, px, axis=0), px, axis=1).astype(np.uint8)
    h, w = img.shape[:2]
    cell = float(hm.x_m[1] - hm.x_m[0])
    x0, ytop = float(hm.x_m[0]) - cell / 2, float(hm.y_m[-1]) + cell / 2

    def to_px(x, y):
        return (x - x0) / cell * px, (ytop - y) / cell * px

    def dot(x, y, r, colour, square=False):
        cx, cy = to_px(x, y)
        if not (math.isfinite(cx) and math.isfinite(cy)):
            return
        # only the pixels around it can be inside (a pixel to spare against rounding)
        ya, yb = max(0, math.floor(cy - r) - 1), min(h, math.floor(cy + r) + 2)
        xa, xb = max(0, math.floor(cx - r) - 1), min(w, math.floor(cx + r) + 2)
        if ya >= yb or xa >= xb:
            return
        yy, xx = np.mgrid[ya:yb, xa:xb]
        m = (np.maximum(abs(xx - cx), abs(yy - cy)) <= r) if square else ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r)
        img[ya:yb, xa:xb][m] = colour

    if isinstance(result, MapResult):
        for wall in result.walls:
            n = wall.normal
            t = np.array([-n[1], n[0]])
            foot = n * wall.distance_m
            s = np.arange(-30.0, 30.0, cell / px / 2)
            pts = foot[None, :] + s[:, None] * t[None, :]
            cx, cy = to_px(pts[:, 0], pts[:, 1])
            ok = (cx >= 0) & (cx < w - 1) & (cy >= 0) & (cy < h - 1)
            for dx in (0, 1):
                img[cy[ok].astype(int), cx[ok].astype(int) + dx] = (255, 255, 255)
        for sp in result.speakers_m:
            dot(sp[0], sp[1], 5, (60, 220, 90), square=True)
        for s in result.spots:
            if s.position_m is not None:
                dot(s.position_m[0], s.position_m[1], 4, (60, 220, 240) if s.quality.ok else (240, 70, 60))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(img))
    return path


# ---------------------------------------------------------------------------------------------- sessions


def _maps_root() -> Path:
    return paths.RECORDINGS / "maps"


def sessions() -> list[dict]:
    """Saved room-map sessions, newest first: name, folder, spots, created."""
    root = _maps_root()
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir(), reverse=True):
            f = d / "session.json"
            if f.is_file():
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                out.append({"name": d.name, "folder": str(d), "spots": len(data.get("spots", [])),
                            "calibrations": sorted(data.get("calibrations", {})), "clock":
                            data.get("setup", {}).get("clock"), "created": data.get("created")})
    return out


def find_session(spec: str | Path) -> Path:
    """A session folder from its path, its name under recordings/maps, part of its name, or "latest" (the newest
    with a calibration: one whose first calibration failed has nothing to map)."""
    p = Path(spec)
    if (p / "session.json").is_file():
        return p
    if p.name == "session.json" and p.is_file():
        return p.parent
    root = _maps_root()
    if (root / str(spec) / "session.json").is_file():
        return root / str(spec)
    found = sessions()
    if str(spec) == "latest" and found:
        return Path(([s for s in found if s["calibrations"]] or found)[0]["folder"])
    hits = [s for s in found if str(spec).lower() in s["name"].lower()]
    if len(hits) == 1:
        return Path(hits[0]["folder"])
    if hits:
        raise RoomMapError(f"More than one room-map session matches {spec!r}: "
                           + ", ".join(h["name"] for h in hits[:6]))
    if p.is_dir():                                    # a real folder (the window's Open session…) without one
        raise RoomMapError("That folder isn't a room-map session (no session.json).")
    raise RoomMapError(f"No room-map session called {spec!r} (they're in {root}).")


class Session:
    """A room-map session folder: session.json, calibration-start/-end.wav, spot-NN.wav (float WAV captures) and
    spot-NN-ir.npz (impulse responses). Redone spots' old captures move to old/. Reopening rebuilds the map from
    the captures without any sound."""

    def __init__(self, folder: Path, setup: Setup, plan: SweepPlan, fs: int, created: str, spots: list,
                 calibrations: dict):
        self.folder = Path(folder)
        self.setup, self.plan, self.fs, self.created = setup, plan, int(fs), created
        self.spots = spots                    # [{"id", "name", "file", "start_s", "mic_height_m", "redos", ...}]
        self.calibrations = calibrations      # {"start": {"file", "start_s", "result"}, "end": {...}}

    # creation / storage --------------------------------------------------------------------------------
    @classmethod
    def new(cls, setup: Setup, plan: SweepPlan | None = None, fs: int = 48000, root: Path | None = None) -> Session:
        root = Path(root) if root is not None else _maps_root()
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H-%M-%S")
        folder, n = root / stamp, 2
        while folder.exists():
            folder, n = root / f"{stamp} ({n})", n + 1
        folder.mkdir(parents=True)
        s = cls(folder, setup, plan or SweepPlan(), fs, dt.datetime.now().isoformat(timespec="seconds"), [], {})
        s.save()
        return s

    @classmethod
    def load(cls, spec: str | Path) -> Session:
        folder = find_session(spec)
        d = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        return cls(folder, Setup.from_dict(d.get("setup")), SweepPlan.from_dict(d.get("plan")), d.get("fs", 48000),
                   d.get("created", ""), d.get("spots", []), d.get("calibrations", {}))

    def save(self) -> None:
        d = {"version": SESSION_VERSION, "created": self.created, "fs": self.fs, "setup": self.setup.to_dict(),
             "plan": self.plan.to_dict(), "calibrations": self.calibrations, "spots": self.spots}
        tmp = self.folder / "session.json.tmp"
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.folder / "session.json")

    @property
    def name(self) -> str:
        return self.folder.name

    def _write(self, name: str, capture) -> str:
        import soundfile as sf
        sf.write(str(self.folder / name), _mono(capture).astype(np.float32), self.fs, subtype="FLOAT")
        return name

    def _read(self, name: str) -> np.ndarray:
        import soundfile as sf
        data, fs = sf.read(str(self.folder / name), dtype="float32", always_2d=True)
        if int(fs) != self.fs:
            raise RoomMapError(f"{name} was recorded at {fs} Hz but the session is {self.fs} Hz.")
        return data[:, 0]

    def _save_ir(self, stem: str, irs: np.ndarray, pre: int, **extra) -> None:
        np.savez_compressed(self.folder / f"{stem}-ir.npz", irs=irs.astype(np.float32), pre=pre, fs=self.fs,
                            **{k: np.asarray(v) for k, v in extra.items()})

    # calibration / latency -----------------------------------------------------------------------------
    def add_calibration(self, capture, which: str = "start", start_s: float = 0.0) -> Calibration:
        """Save and analyse a calibration capture (mic at the left speaker's front centre)."""
        if which not in ("start", "end"):
            raise RoomMapError("A calibration is either 'start' or 'end'.")
        m = deconvolve(capture, self.plan, self.fs, self.setup.clock)
        cal = _calibration(m, self.plan, self.setup, which, start_s)
        old = self.calibrations.get(which)
        if old:
            self._retire(old["file"])
        name = self._write(f"calibration-{which}.wav", capture)
        self._save_ir(f"calibration-{which}", m.irs, m.pre)
        self.calibrations[which] = {"file": name, "start_s": float(start_s), "result": cal.to_dict()}
        self.save()
        return cal

    def _cals(self, drift_correction: bool = True) -> dict:
        out = {}
        for which, rec in self.calibrations.items():
            if drift_correction and rec.get("result") and rec["result"].get("latency_s") is not None:
                r = rec["result"]
                out[which] = Calibration(which, r["latency_s"], r["spacing_m"] if r["spacing_m"] is not None
                                         else float("nan"), r["rate_ppm"] or 0.0, r["snr_db"] or 0.0,
                                         r["problems"], r["ok"], rec["start_s"])
            else:
                cap = self._read(rec["file"])
                out[which] = analyse_calibration(cap, self.plan, self.fs, self.setup, which, rec["start_s"],
                                                 drift_correction)
        return out

    def spacing(self, cals: dict | None = None) -> float:
        """Speaker spacing (m): the setup's, or the calibrations' mean when it is 'auto'."""
        if self.setup.spacing_m:
            return float(self.setup.spacing_m)
        cals = self._cals() if cals is None else cals
        got = [c.spacing_m for c in cals.values() if math.isfinite(c.spacing_m) and 0.1 < c.spacing_m < 5.0]
        if not got:
            raise RoomMapError("The speaker spacing is 'auto' but no calibration measured it: calibrate first "
                               f"({CALIBRATION_HINT}) or enter the spacing.")
        return float(np.mean(got))

    def _rates(self) -> list:
        rates = [rec["result"]["rate_ppm"] for rec in self.calibrations.values() if rec.get("result")]
        rates += [s["result"]["rate_ppm"] for s in self.spots if s.get("result")]
        return [r for r in rates if r is not None]

    def latency_at(self, start_s: float, cals: dict | None = None, rates: list | None = None,
                   drift_correction: bool = True) -> float:
        """Playback -> capture latency for a program started at start_s: duplex = the calibrations' mean;
        separate clocks = interpolated between the start and end calibrations (or extrapolated from one with the
        measured clock-rate mismatch); with drift_correction off, the first calibration's value."""
        cals = self._cals(drift_correction) if cals is None else cals
        if not cals:
            raise RoomMapError(f"Calibrate first: {CALIBRATION_HINT}")
        first = cals.get("start") or cals["end"]
        if self.setup.clock == DUPLEX:
            return float(np.mean([c.latency_s for c in cals.values()]))
        if not drift_correction:
            return first.latency_s
        if "start" in cals and "end" in cals and cals["end"].start_s - cals["start"].start_s > 1.0:
            a, b = cals["start"], cals["end"]
            return a.latency_s + (b.latency_s - a.latency_s) * (start_s - a.start_s) / (b.start_s - a.start_s)
        rates = self._rates() if rates is None else rates
        rate = float(np.median(rates)) if rates else 0.0
        return first.latency_s + rate * 1e-6 * (start_s - first.start_s)

    # spots ---------------------------------------------------------------------------------------------
    def _next_id(self) -> str:
        nums = [int(s["id"].split("-")[1]) for s in self.spots if s["id"].startswith("spot-")]
        return f"spot-{(max(nums) + 1) if nums else 1:02d}"

    def _retire(self, name: str) -> None:
        src = self.folder / name
        if src.exists():
            (self.folder / "old").mkdir(exist_ok=True)
            stem, n = src.stem, 1
            while (dst := self.folder / "old" / f"{stem} ({n}){src.suffix}").exists():
                n += 1
            shutil.move(str(src), str(dst))

    def _analyse_record(self, rec: dict, capture, drift_correction: bool = True, cals: dict | None = None,
                        rates: list | None = None, spacing: float | None = None,
                        m: Measured | None = None) -> SpotResult:
        cals = self._cals() if cals is None else cals
        m = deconvolve(capture, self.plan, self.fs, self.setup.clock, drift_correction) if m is None else m
        if rates is None:
            rates = self._rates() + [m.rate_ppm]
        lat = self.latency_at(rec["start_s"], cals, rates, drift_correction)
        spacing = self.spacing(cals) if spacing is None else spacing
        return _spot(m, self.setup, lat, spacing, rec.get("mic_height_m"), rec["id"], rec.get("name", ""),
                     rec["start_s"])

    def add_spot(self, capture, start_s: float, mic_height_m: float | None = None, name: str = "") -> SpotResult:
        """Save and analyse a new spot (needs a calibration first). Look at result.quality.problems to offer Redo."""
        rec = {"id": self._next_id(), "name": name, "start_s": float(start_s),
               "mic_height_m": float(self.setup.mic_height_m if mic_height_m is None else mic_height_m), "redos": 0}
        res = self._analyse_record(rec, capture)
        rec["file"] = self._write(f"{rec['id']}.wav", capture)
        rec["result"] = res.to_dict()
        self._save_ir(rec["id"], res.irs, res.ir_pre, latency_s=res.latency_s, rate_ppm=res.rate_ppm)
        self.spots.append(rec)
        self.save()
        return res

    def redo_spot(self, spot_id: str, capture, start_s: float, mic_height_m: float | None = None) -> SpotResult:
        """Replace a spot's capture (the old one moves to old/) and analyse it again."""
        rec = next((s for s in self.spots if s["id"] == spot_id), None)
        if rec is None:
            raise RoomMapError(f"There's no {spot_id} in this session.")
        rec = dict(rec, start_s=float(start_s), redos=rec.get("redos", 0) + 1)
        if mic_height_m is not None:
            rec["mic_height_m"] = float(mic_height_m)
        res = self._analyse_record(rec, capture)
        self._retire(rec["file"])
        rec["file"] = self._write(f"{rec['id']}.wav", capture)
        rec["result"] = res.to_dict()
        self._save_ir(rec["id"], res.irs, res.ir_pre, latency_s=res.latency_s, rate_ppm=res.rate_ppm)
        self.spots[[s["id"] for s in self.spots].index(spot_id)] = rec
        self.save()
        return res

    def analyse(self, drift_correction: bool = True, png: bool = False, save: bool = True) -> MapResult:
        """Rebuild everything from the saved captures (no sound): calibrations, every spot, the map.
        save: refresh session.json results and the IR files (only when drift_correction is on)."""
        cals = {}
        for which, rec in self.calibrations.items():
            m = deconvolve(self._read(rec["file"]), self.plan, self.fs, self.setup.clock, drift_correction)
            cals[which] = _calibration(m, self.plan, self.setup, which, rec["start_s"])
            if save and drift_correction:
                rec["result"] = cals[which].to_dict()
                self._save_ir(f"calibration-{which}", m.irs, m.pre)
        if not cals:
            raise RoomMapError(f"This session has no calibration. {CALIBRATION_HINT}")
        measured = [deconvolve(self._read(rec["file"]), self.plan, self.fs, self.setup.clock, drift_correction)
                    for rec in self.spots]
        rates = [c.rate_ppm for c in cals.values()] + [m.rate_ppm for m in measured]
        spacing = self.spacing(cals)
        results = [self._analyse_record(rec, None, drift_correction, cals, rates, spacing, m)
                   for rec, m in zip(self.spots, measured)]
        rate = float(np.median(rates)) if rates and self.setup.clock == SEPARATE else 0.0
        res = build_map(results, speaker_positions(self.setup, spacing), self.setup, cals, rate, drift_correction)
        if not drift_correction:
            res.notes.append("Drift correction was OFF (for comparison): the clocks' rate mismatch and the latency's "
                             "drift were ignored.")
        if png and res.heatmap is not None:
            res.png = str(write_png(res, self.folder / ("map.png" if drift_correction else "map-no-drift.png")))
        if save and drift_correction:
            for rec, r in zip(self.spots, results):
                rec["result"] = r.to_dict()
                self._save_ir(rec["id"], r.irs, r.ir_pre, latency_s=r.latency_s, rate_ppm=r.rate_ppm)
            self.save()
        return res


# ---------------------------------------------------------------------------------------------- simulation


@dataclass(frozen=True)
class Room:
    """A shoebox for simulation. The room's own frame has a corner at its origin and extents size_m; that corner
    sits at corner_m (x, y) in the speaker frame and the room is turned by rotation_deg (counter-clockwise)."""
    size_m: tuple = (4.0, 5.0, 2.6)
    corner_m: tuple = (-2.0, -0.5)
    rotation_deg: float = 0.0
    absorption: float = 0.3       # fraction of energy each bounce absorbs (all surfaces)

    def _rot(self, sign: float = 1.0) -> np.ndarray:
        a = math.radians(sign * self.rotation_deg)
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    def to_room(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return np.r_[self._rot(-1.0) @ (p[:2] - np.asarray(self.corner_m, float)), p[2]]

    @property
    def ceiling_m(self) -> float:
        return float(self.size_m[2])

    def walls(self) -> list:
        """The four walls as Wall planes in the speaker frame."""
        out = []
        R, c = self._rot(), np.asarray(self.corner_m, float)
        W, D = self.size_m[0], self.size_m[1]
        for n_room, point in (((-1, 0), (0, 0)), ((1, 0), (W, 0)), ((0, -1), (0, 0)), ((0, 1), (0, D))):
            n = R @ np.array(n_room, float)
            p = float(n @ (c + R @ np.array(point, float)))
            ang = math.degrees(math.atan2(n[1], n[0]))
            out.append(Wall(p, ang, 1.0, 1.0, _wall_label(ang)))
        return out

    def contains(self, p, margin: float = 0.0) -> bool:
        q = self.to_room(p)
        return bool(np.all(q[:2] >= margin) and np.all(q[:2] <= np.asarray(self.size_m[:2]) - margin))


def _images(room: Room, src: np.ndarray, max_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Image sources (room frame) of src and their reflection counts, up to max_order."""
    axes = []
    for a in range(3):
        L, s = room.size_m[a], src[a]
        opts = [((1 - 2 * q) * s + 2 * n * L, abs(n - q) + abs(n)) for n in range(-2, 3) for q in (0, 1)]
        axes.append([o for o in opts if o[1] <= max_order])
    pos, order = [], []
    for x, ox in axes[0]:
        for y, oy in axes[1]:
            for z, oz in axes[2]:
                if ox + oy + oz <= max_order:
                    pos.append((x, y, z))
                    order.append(ox + oy + oz)
    return np.array(pos), np.array(order)


def _room_ir(room: Room, src, mic, fs: int, beta: float, max_order: int, c: float, n: int,
             diffuse_db: float, rng, objects=()) -> np.ndarray:
    s, m = room.to_room(src), room.to_room(mic)
    img, order = _images(room, s, max_order)
    d = np.linalg.norm(img - m, axis=1)
    tau, amp = d / c, beta ** order / np.maximum(d, 0.01)
    for ob in objects:                                      # point scatterers: (x, y, z, gain) in the speaker frame
        o = room.to_room(ob[:3])
        a, b = np.linalg.norm(o - s), np.linalg.norm(m - o)
        tau, amp = np.r_[tau, (a + b) / c], np.r_[amp, ob[3] / max(a * b, 1e-4)]
    f = np.fft.rfftfreq(n, 1.0 / fs)
    H = np.zeros(len(f), complex)
    for i in range(0, len(d), 16):
        H += (amp[i:i + 16, None] * np.exp(-2j * np.pi * f[None, :] * tau[i:i + 16, None])).sum(axis=0)
    H *= np.clip((0.5 * fs - f) / (0.08 * fs), 0, 1) ** 2         # gentle roll-off before Nyquist
    h = np.fft.irfft(H, n)
    if diffuse_db is not None and diffuse_db > -200:
        W, D, Hh = room.size_m
        alpha = 1 - beta ** 2
        rt60 = 0.161 * W * D * Hh / (2 * (W * D + W * Hh + D * Hh) * max(alpha, 1e-3))
        t0 = d.min() / c + 0.003
        t = np.arange(n) / fs - t0
        ramp = np.clip(t / 0.02, 0, 1)
        h += 10 ** (diffuse_db / 20) * rng.standard_normal(n) * ramp * np.exp(-6.91 * np.maximum(t, 0) / rt60)
    return h


def simulate_capture(room: Room, speakers, mic, plan: SweepPlan, fs: int, clock: str = DUPLEX, drift_ppm: float = 0.0,
                     latency_s: float = 0.02, start_s: float = 0.0, noise_db: float = -80.0,
                     absorption: float | None = None, max_order: int = 2, diffuse_db: float | None = -40.0,
                     calibration: bool = False, temperature_c: float = 20.0, objects=(), seed: int = 0) -> np.ndarray:
    """What the mic would record for program(plan, fs, calibration) in `room` (image-source method: direct, first
    and second-order reflections with band-limited fractional delays and 1/r spreading, plus an optional diffuse
    tail and point scatterers `objects` [(x, y, z, gain)]), on the capture clock: separate clocks run drift_ppm fast
    with latency latency_s + drift * start_s; duplex has a fixed latency_s. noise_db = white background noise
    (dBFS RMS). Returns float32 (capture_frames,)."""
    prog, sch = program(plan, fs, calibration)
    beta = math.sqrt(1.0 - (room.absorption if absorption is None else absorption))
    c = speed_of_sound(temperature_c)
    rng = np.random.default_rng(seed)
    far = max(np.linalg.norm(np.asarray(sp, float) - np.asarray(mic, float)) for sp in speakers)
    n_h = 1 << int(math.ceil(math.log2((far + 3 * sum(room.size_m)) / c * fs + 0.6 * fs)))
    n = 1 << int(math.ceil(math.log2(len(prog) + n_h)))
    clean = np.zeros(n)
    for k in (LEFT, RIGHT):
        h = _room_ir(room, speakers[k], mic, fs, beta, max_order, c, n_h, diffuse_db, rng, objects)
        clean += np.fft.irfft(np.fft.rfft(prog[:, k], n) * np.fft.rfft(h, n), n)
    eps = drift_ppm * 1e-6 if clock == SEPARATE else 0.0
    lat = latency_s + (eps * start_s if clock == SEPARATE else 0.0)
    y = _warp(clean, -lat * fs, 1.0 / (1 + eps), sch.length)
    y += 10 ** (noise_db / 20) * rng.standard_normal(len(y))
    return y.astype(np.float32)
