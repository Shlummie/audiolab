"""Clock check: measure a played tone's pitch very precisely and turn it into a clock difference.

When the PC plays a steady tone and the mic records it, the speaker and the mic each count time with their
own sample clock; if the clocks disagree, the mic hears the tone slightly off the set pitch. `measure_tone`
finds the pitch to a few hundredths of a hertz on a few seconds of sound; `clock_ppm` turns it into parts
per million. Pure numpy (no Qt), shared by the app, the CLI (`listen --tone`) and MCP.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

import numpy as np

MIN_SNR_DB = 12.0          # a tone must stand this far above the noise in its search band to count as found
MIN_SECONDS = 0.5          # shortest stretch measured
WATCH_EVERY_S = 2.0        # the app re-measures this often…
WATCH_SECONDS = 5.0        # …on this many newest seconds…
WATCH_MIN_S = 1.0          # …once at least this many seconds of the steady tone have been heard…
WATCH_SETTLE_S = 0.5       # …not counting this long after it starts or changes pitch (speaker buffer, fade)
_BH4 = (0.35875, 0.48829, 0.14128, 0.01168)     # 4-term Blackman-Harris: sidelobes below -92 dB


def blackman_harris(n: int) -> np.ndarray:
    """The symmetric 4-term Blackman-Harris window (sidelobes below -92 dB)."""
    if n < 2:
        return np.ones(max(n, 0))
    x = 2 * np.pi * np.arange(n) / (n - 1)
    a0, a1, a2, a3 = _BH4
    return a0 - a1 * np.cos(x) + a2 * np.cos(2 * x) - a3 * np.cos(3 * x)


def _phases(x: np.ndarray, fs: float, f: float, seg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each segment's complex amplitude at `f` (Hann-weighted, on the absolute time axis): (centre times s,
    phases (unwrapped), magnitudes as sine amplitudes)."""
    k = len(x) // seg
    h = np.hanning(seg + 2)[1:-1]
    m = np.arange(seg)
    z = np.empty(k, complex)
    for i in range(k):
        idx = i * seg + m
        z[i] = np.sum(h * x[idx] * np.exp(-2j * np.pi * f * idx / fs))
    t = (np.arange(k) * seg + (seg - 1) / 2) / fs
    return t, np.unwrap(np.angle(z)), 2 * np.abs(z) / h.sum()


def measure_tone(x, fs: float, expected_hz: float, search_hz: float = 50.0) -> dict | None:
    """Pitch of the steady tone near `expected_hz` (within ±`search_hz`) in mono samples `x` at `fs`.

    1. Coarse: the loudest bin of a Blackman-Harris-windowed FFT of the whole stretch, refined by a parabola
       through the log power of it and its neighbours.
    2. Fine: the stretch is cut into 4 to 10 segments; each segment's phase at the coarse pitch is measured and a
       straight line fitted through the phases: its slope is the remaining pitch error (done twice).
    Accurate to about 0.01 Hz on 3-5 s of a clear tone. Returns None if the stretch is too short or no tone
    stands at least MIN_SNR_DB above the noise of the search band.

    Returns dict(freq_hz, uncertainty_hz (one standard error of the phase-line fit), level_db (dBFS: a
    full-scale sine = 0), snr_db (dB the tone stands above the median noise of the search band, both in one
    FFT bin of fs/len(x) Hz)).
    """
    x = np.asarray(x, np.float64).ravel()
    fs, f0 = float(fs), float(expected_hz)
    n = len(x)
    if n < max(64, MIN_SECONDS * fs) or not 0 < f0 < fs / 2:
        return None
    x = x - x.mean()
    spec = np.fft.rfft(x * blackman_harris(n))
    df = fs / n
    k0 = max(1, int(math.floor((f0 - search_hz) / df)))
    k1 = min(len(spec) - 2, int(math.ceil((f0 + search_hz) / df)))
    if k1 - k0 < 8:
        return None
    power = spec.real[k0:k1 + 1] ** 2 + spec.imag[k0:k1 + 1] ** 2
    j = int(np.argmax(power))
    k = k0 + j
    if j == 0 or j == len(power) - 1 or power[j] <= 0:
        return None
    noise = np.delete(power, np.arange(max(0, j - 8), min(len(power), j + 9)))
    floor = float(np.median(noise)) if len(noise) else 0.0
    snr = 10 * math.log10(power[j] / floor) if floor > 0 else math.inf
    if snr < MIN_SNR_DB:
        return None
    a, b, c = (math.log(max(v, 1e-300)) for v in (power[j - 1], power[j], power[j + 1]))
    den = a - 2 * b + c
    f = (k + (0.5 * (a - c) / den if den < 0 else 0.0)) * df

    seg = min(max(n // 10, int(0.25 * fs)), n // 4)        # 4 to 10 segments, each at least 0.125 s
    se = math.nan
    amps = np.zeros(1)
    for _ in range(2):
        t, ph, amps = _phases(x, fs, f, seg)
        slope, icept = np.polyfit(t, ph, 1)
        f += slope / (2 * np.pi)
        if len(t) > 2:
            resid = ph - (slope * t + icept)
            se = math.sqrt(float(np.sum(resid ** 2)) / (len(t) - 2) / float(np.sum((t - t.mean()) ** 2)))
    amp = float(np.mean(amps))
    return {"freq_hz": float(f), "uncertainty_hz": float(se / (2 * np.pi)) if math.isfinite(se) else math.nan,
            "level_db": 20 * math.log10(amp) if amp > 0 else -math.inf, "snr_db": float(snr)}


def clock_ppm(measured_hz: float, set_hz: float) -> float:
    """How far the two sample clocks disagree, in parts per million: (measured / set - 1) * 1e6.

    Positive: the mic hears a higher pitch than was set, i.e. the speaker's clock runs fast compared with
    the mic's (or the mic's runs slow). Negative: the speaker's clock runs slow compared with the mic's.
    """
    return (float(measured_hz) / float(set_hz) - 1.0) * 1e6


def check_clock(x, fs: float, set_hz: float, search_hz: float = 50.0) -> dict | None:
    """`measure_tone` plus the clock difference: adds clock_ppm and clock_ppm_uncertainty. None if not found."""
    m = measure_tone(x, fs, set_hz, search_hz)
    if m is None:
        return None
    m["clock_ppm"] = clock_ppm(m["freq_hz"], set_hz)
    m["clock_ppm_uncertainty"] = m["uncertainty_hz"] / float(set_hz) * 1e6
    return m


def listen_fields(x, fs: float, set_hz: float) -> dict:
    """The fields `listen --tone HZ` adds: tone_measured_hz, tone_uncertainty_hz, clock_ppm (None when
    the tone wasn't found in the recording)."""
    m = check_clock(x, fs, set_hz)
    if m is None:
        return {"tone_measured_hz": None, "tone_uncertainty_hz": None, "clock_ppm": None}
    unc = m["uncertainty_hz"]
    return {"tone_measured_hz": round(m["freq_hz"], 3),
            "tone_uncertainty_hz": round(unc, 6) if math.isfinite(unc) else None,
            "clock_ppm": round(m["clock_ppm"], 1)}


def describe(m: dict) -> str:
    """'Measured 18,999.62 Hz · clocks differ by −20 ppm' (plain-English line for the app)."""
    ppm = m["clock_ppm"]
    sign = "−" if round(ppm) < 0 else "+" if round(ppm) > 0 else "±"
    return f"Measured {m['freq_hz']:,.2f} Hz · clocks differ by {sign}{abs(ppm):.0f} ppm"


class ClockWatch:
    """Re-measures a steady tone in the background (never on the caller's thread).

    Call `update(key, fetch, set_hz)` often (e.g. every GUI frame) while the tone plays: at most every
    WATCH_EVERY_S it starts one worker thread that calls `fetch() -> (samples, fs) | None` and measures them.
    `key` names what is being measured (the tone's pitch, where it started…); a result for an older key is
    dropped. `result` is the newest `check_clock` dict for the current key, or None."""

    def __init__(self):
        self.result: dict | None = None
        self._key = None
        self._busy = False
        self._last = -math.inf
        self._mutex = threading.Lock()

    def reset(self) -> None:
        with self._mutex:
            self._key, self.result, self._last = None, None, -math.inf

    def update(self, key, fetch: Callable[[], tuple[np.ndarray, float] | None], set_hz: float) -> None:
        now = time.monotonic()
        with self._mutex:
            if key != self._key:
                self._key, self.result, self._last = key, None, -math.inf
            if self._busy or now - self._last < WATCH_EVERY_S:
                return
            self._busy, self._last = True, now
        threading.Thread(target=self._work, args=(key, fetch, float(set_hz)), daemon=True,
                         name="tone clock check").start()

    def _work(self, key, fetch, set_hz: float) -> None:
        result = None
        try:
            got = fetch()
            if got is not None:
                result = check_clock(got[0], got[1], set_hz)
        finally:
            with self._mutex:
                self._busy = False
                if key == self._key:
                    self.result = result
