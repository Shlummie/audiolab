"""Doppler: how fast a passing sound source went and how close it came, from the drop in its pitch.

A source moving at a steady speed v along a straight line passes the mic at d metres (its closest) at time t0.
Sound made at time tau arrives at tau + r(tau)/c, its pitch scaled by c / (c + radial speed at tau), so the heard
pitch slides from f0·c/(c-v) to f0·c/(c+v): how far it slides gives the speed, how quickly it slides past the
middle gives the distance. `track` follows a line (and its harmonics), `fit_pass` fits (f0, v, d, t0) to it,
`dedoppler` warps the recording as if the source stood still, and `analyse` returns it all as a JSON-ready dict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .dsp import format_hz, note_name

SPEED_OF_SOUND = 343.0          # m/s in air at about 20 °C
MPH = 2.2369362920544           # m/s → miles per hour
KMH = 3.6                       # m/s → km/h
FT = 3.280839895                # metres → feet

DEFAULT_FMIN = 80.0             # Hz: where auto-detect looks for the line by default…
DEFAULT_FMAX = 4000.0           # …up to here
WINDOW_S, HOP_S = 0.1, 0.025    # steady sources: slices long enough for fine pitch
SIREN_WINDOW_S, SIREN_HOP_S = 0.05, 0.02    # sirens sweep fast: shorter slices
MAX_SECONDS = 300.0             # longest stretch tracked at once
ZERO_PAD = 2                    # FFT length ≥ this × the slice (finer bins for the peak refinement)
FLOOR_BLOCK = 48                # bins per block of the "nearby pitches" level (block medians)
PATH_DB = 6.0                   # the line search rewards slices where the line stands this far above nearby pitches
POINT_DB = 8.0                  # a tracked point is used when it stands this far out
PRESENT_DB = 10.0               # a harmonic is used when its median point stands this far out
AUDIBLE_DB = 10.0               # "clearly audible": the line's median stands this far above nearby pitches…
AUDIBLE_COVERAGE = 0.6          # …and is found in this share of its slices
SLEW_PER_S = 1.5                # the line may move up to this × the top of the search band per second
JUMP_DB_PER_HZ = 0.1            # cost of the line moving between slices
MAX_HARMONICS = 8
HARMONIC_TOP_HZ = 8000.0        # harmonics are followed up to here
WAIL_TERMS = 6                  # Fourier terms of the siren's repeating wail
SIREN_MIN_TOPS = 3


class DopplerError(ValueError):
    """A problem to report as a plain message (the CLI turns it into a LabError)."""


NO_FIT = "Couldn't fit a pass to this line: no speed and distance explain it. Pick the whole pitch drop."


# ---- physics ----------------------------------------------------------------------------------------

def emission_time(t, v: float, d: float, t0: float, c: float = SPEED_OF_SOUND) -> np.ndarray:
    """When the sound heard at time(s) `t` left the source (straight line at speed v, closest d at t0).
    Solves t = tau + r(tau)/c, r(tau) = sqrt(d² + v²(tau - t0)²) exactly (v < c)."""
    T = np.asarray(t, float) - t0
    c2v2 = c * c - v * v
    return t0 + (c * c * T - np.sqrt((c * v * T) ** 2 + d * d * c2v2)) / c2v2


def doppler_factor(t, v: float, d: float, t0: float, c: float = SPEED_OF_SOUND) -> np.ndarray:
    """Heard pitch ÷ emitted pitch at time(s) `t`: c / (c + radial speed at the emission time)."""
    u = emission_time(t, v, d, t0, c) - t0
    r = np.hypot(d, v * u)
    return c / (c + v * v * u / r)


def _wail_terms(phase_cycles: np.ndarray, terms: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(cos, sin) of 2πk·phase for k = 1…terms: the wail's Fourier columns."""
    ph = 2 * np.pi * phase_cycles
    return [(np.cos((i + 1) * ph), np.sin((i + 1) * ph)) for i in range(terms)]


def _wail(q: np.ndarray, cols: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """1 + Σ a_k cos(2πk·phase) + b_k sin(2πk·phase); q = [a1, b1, a2, b2, …], cols = _wail_terms(phase,
    len(q) // 2)."""
    w = np.ones_like(cols[0][0])
    for i, (cos, sin) in enumerate(cols):
        w += q[2 * i] * cos + q[2 * i + 1] * sin
    return w


class _Model:
    """Heard pitch of harmonic k at times t for a parameter vector
    [f_ref, ln v, ln d, t0] (+ [ln P, a1, b1, …] for a wail with period P measured from emission time tc).
    The fit calls it with most parameters unchanged (the Jacobian moves one at a time), so the pass's shape
    (from ln v, ln d, t0) and the wail's Fourier columns (also ln P) are kept from the last call and reused
    while those parameters are the same."""

    def __init__(self, t: np.ndarray, k: np.ndarray, terms: int = 0, tc: float = 0.0, c: float = SPEED_OF_SOUND):
        self.t, self.k, self.terms, self.tc, self.c = t, k.astype(float), terms, tc, c
        self._pass: tuple | None = None         # ((ln v, ln d, t0), u, c + radial speed)
        self._cols: tuple | None = None         # ((ln v, ln d, t0, ln P), wail columns)

    def __call__(self, p: np.ndarray) -> np.ndarray | None:
        if not (np.all(np.isfinite(p)) and -5 < p[1] < 6 and -3 < p[2] < 12 and p[0] > 0
                and (not self.terms or -4 < p[4] < 5)):
            return None
        key = (float(p[1]), float(p[2]), float(p[3]))
        if self._pass is None or self._pass[0] != key:
            v, d = math.exp(p[1]), math.exp(p[2])
            if not (0.01 < v < 0.9 * self.c and 0.05 < d < 1e5):
                return None
            u = emission_time(self.t, v, d, p[3], self.c) - p[3]
            r = np.hypot(d, v * u)
            self._pass = (key, u, self.c + v * v * u / r)
        _, u, den = self._pass
        f = p[0] * self.c / den
        if self.terms:
            wkey = (*key, float(p[4]))
            if self._cols is None or self._cols[0] != wkey:
                self._cols = (wkey, _wail_terms((u + p[3] - self.tc) / math.exp(p[4]), len(p[5:]) // 2))
            f = f * _wail(p[5:], self._cols[1])
        return self.k * f


# ---- spectrogram and line tracking -------------------------------------------------------------------

@dataclass
class _Spec:
    times: np.ndarray       # slice centres, s (the recording's clock)
    f_lo: float             # Hz of bin 0
    df: float               # Hz per bin
    db: np.ndarray          # (slices, bins) float32 power, dB
    prom: np.ndarray        # (slices, bins) float32 dB above nearby pitches (block medians)
    window_s: float
    hop_s: float

    @property
    def bins(self) -> int:
        return self.db.shape[1]


def _spectrogram(x: np.ndarray, fs: int, t0: float, t1: float, f_lo: float, f_hi: float, window_s: float,
                 hop_s: float) -> _Spec:
    n = max(64, int(round(window_s * fs)))
    hop = max(1, int(round(hop_s * fs)))
    nfft = 1 << int(math.ceil(math.log2(n * ZERO_PAD)))
    w = np.hanning(n).astype(np.float32)
    a = int(round(t0 * fs))
    b = min(len(x), int(round(t1 * fs)))
    if b - a < n + 4 * hop:
        raise DopplerError("The stretch is too short: pick at least a second.")
    frames = np.lib.stride_tricks.sliding_window_view(x[a:b], n)[::hop]
    k0 = max(1, int(math.floor(f_lo * nfft / fs)))
    k1 = min(nfft // 2 - 1, int(math.ceil(f_hi * nfft / fs)))
    scale = 4.0 / (fs * float(np.sum(w.astype(float) ** 2)))
    db = np.empty((len(frames), k1 - k0 + 1), np.float32)
    for i in range(0, len(frames), 256):
        X = np.fft.rfft(frames[i:i + 256] * w, nfft, axis=1)[:, k0:k1 + 1]
        db[i:i + 256] = 10 * np.log10((X.real ** 2 + X.imag ** 2) * scale + 1e-20)
    times = (a + np.arange(len(frames)) * hop + n / 2) / fs
    return _Spec(times, k0 * fs / nfft, fs / nfft, db, db - _floor(db), n / fs, hop / fs)


def _floor(db: np.ndarray) -> np.ndarray:
    """The level of nearby pitches in every slice: medians of blocks of bins, interpolated between blocks."""
    T, F = db.shape
    nb = max(1, int(math.ceil(F / FLOOR_BLOCK)))
    pad = nb * FLOOR_BLOCK - F
    blocks = np.pad(db, ((0, 0), (0, pad)), mode="edge").reshape(T, nb, FLOOR_BLOCK)
    med = np.median(blocks, axis=2)
    if nb == 1:
        return np.repeat(med, F, axis=1)
    centres = (np.arange(nb) + 0.5) * FLOOR_BLOCK - 0.5
    pos = np.clip(np.interp(np.arange(F), centres, np.arange(nb)), 0, nb - 1)
    j = np.minimum(pos.astype(int), nb - 2)
    frac = (pos - j).astype(np.float32)
    return med[:, j] * (1 - frac) + med[:, j + 1] * frac


def _ridge(prom: np.ndarray, jump: int, penalty_db: float) -> tuple[int, np.ndarray]:
    """The strongest continuous line through the slices: a best-path search where each slice adds
    (prominence − PATH_DB) and moving between slices costs `penalty_db` per bin; the path may start and end
    anywhere (its score never drops below zero before it starts). Returns (first slice, bin per slice)."""
    T, F = prom.shape
    local = np.clip(prom - PATH_DB, -PATH_DB, 30.0)
    offsets = np.arange(-jump, jump + 1)
    cost = (penalty_db * np.abs(offsets)).astype(np.float32)
    back = np.empty((T, F), np.int8)
    START = -128
    score = np.maximum(local[0], 0.0)
    back[0] = START
    best, best_at = float(score.max()), (0, int(score.argmax()))
    padded = np.full(F + 2 * jump, -np.inf, np.float32)        # the last slice's scores, -inf either side
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * jump + 1)
    cand = np.empty(windows.shape, np.float32)
    rows = np.arange(F)
    for t in range(1, T):
        padded[jump:jump + F] = score
        np.subtract(windows, cost, out=cand)
        arg = cand.argmax(axis=1)
        prev = cand[rows, arg]
        fresh = prev <= 0
        back[t] = np.where(fresh, START, arg - jump).astype(np.int8)
        score = local[t] + np.where(fresh, 0.0, prev)
        m = int(score.argmax())
        if score[m] > best:
            best, best_at = float(score[m]), (t, m)
    t, j = best_at
    path = [j]
    while back[t, j] != START and t > 0:
        j += int(back[t, j])
        t -= 1
        path.append(j)
    return t, np.array(path[::-1], int)


def _peaks(spec: _Spec, frames: np.ndarray, centre_hz: np.ndarray, half: int) -> tuple[np.ndarray, np.ndarray]:
    """In each slice, the highest bin within ±half bins of centre_hz, refined between bins (parabola through
    the dB of the bin and its neighbours). Returns (Hz, dB above nearby pitches)."""
    F = spec.bins
    centre = np.clip(np.round((centre_hz - spec.f_lo) / spec.df).astype(int), 1, F - 2)
    idx = np.clip(centre[:, None] + np.arange(-half, half + 1), 1, F - 2)
    rows = frames[:, None]
    j = idx[np.arange(len(idx)), spec.db[rows, idx].argmax(axis=1)]
    y0, y1, y2 = (spec.db[frames, j + o].astype(float) for o in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    delta = np.clip(np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1.0), 0.0), -0.5, 0.5)
    level = y1 - 0.25 * (y0 - y2) * delta
    floor = spec.db[frames, j] - spec.prom[frames, j]
    return spec.f_lo + (j + delta) * spec.df, level - floor


@dataclass
class Track:
    """A followed line (and its harmonics) on the spectrogram. Times in seconds on the recording's clock."""
    t: np.ndarray                   # every point used: time…
    f: np.ndarray                   # …pitch (Hz)…
    k: np.ndarray                   # …which harmonic of the fundamental (1 = the fundamental)…
    prom: np.ndarray                # …and how far it stands above nearby pitches (dB)
    frame: np.ndarray               # slice index of each point
    ridge_t: np.ndarray             # the main line itself (all its slices, weak ones too)
    ridge_f: np.ndarray
    ridge_prom: np.ndarray
    ridge_harmonic: int             # which harmonic the main line is
    harmonics: list[int]
    box: tuple[float, float, float, float]      # (t0, t1, f_lo, f_hi) searched
    window_s: float
    hop_s: float
    siren: bool
    auto: bool                      # found automatically rather than in a chosen box

    @property
    def snr_db(self) -> float:
        """The main line's median height above nearby pitches over its whole stretch."""
        return float(np.median(self.ridge_prom))

    @property
    def coverage(self) -> float:
        """Share of the main line's slices where it stands out enough to be used."""
        return float(np.mean(self.ridge_prom >= POINT_DB))

    def pitch(self) -> tuple[np.ndarray, np.ndarray]:
        """The fundamental's pitch per slice, combining every harmonic (each weighted by k²)."""
        frames = np.unique(self.frame)
        pos = np.searchsorted(frames, self.frame)
        w = self.k.astype(float) ** 2
        num = np.bincount(pos, w * self.f / self.k, len(frames))
        den = np.bincount(pos, w, len(frames))
        t = np.bincount(pos, self.t, len(frames)) / np.bincount(pos, None, len(frames))
        return t, num / den


def track(x: np.ndarray, fs: int, box: tuple[float, float, float, float] | None = None, *,
          start: float | None = None, end: float | None = None, fmin: float = DEFAULT_FMIN,
          fmax: float = DEFAULT_FMAX, harmonics: bool = True, siren: bool = False) -> Track:
    """Follow one line: the strongest continuous one inside `box` = (t0, t1, f_lo, f_hi) (seconds, Hz), or
    without a box between start…end and fmin…fmax. With `harmonics`, the line's fundamental is found (the
    line may itself be a harmonic) and every multiple that stands out is followed too."""
    x = np.asarray(x, np.float32).ravel()
    dur = len(x) / fs
    auto = box is None
    t0, t1, f_lo, f_hi = box if box is not None else (start or 0.0, dur if end is None else end, fmin, fmax)
    t0, t1 = max(0.0, min(t0, t1)), min(dur, max(t0, t1))
    f_lo, f_hi = sorted((float(f_lo), float(f_hi)))
    f_hi = min(f_hi, 0.45 * fs)
    f_lo = max(f_lo, 20.0)
    if t1 - t0 < 1.0:
        raise DopplerError("The stretch is too short: pick at least a second.")
    if t1 - t0 > MAX_SECONDS:
        raise DopplerError(f"The stretch is too long: pick at most {MAX_SECONDS / 60:.0f} minutes.")
    if f_hi < f_lo * 1.02:
        raise DopplerError("The pitch range is too narrow (or above half the sample rate).")
    window, hop = (SIREN_WINDOW_S, SIREN_HOP_S) if siren else (WINDOW_S, HOP_S)
    spec_lo = max(20.0, f_lo / 4 if harmonics else f_lo * 0.98)
    spec_hi = min(0.47 * fs, max(f_hi * 1.02, min(f_hi * 4, HARMONIC_TOP_HZ)) if harmonics else f_hi * 1.02)
    spec = _spectrogram(x, fs, t0, t1, spec_lo, spec_hi, window, hop)

    j0 = max(1, int(math.ceil((f_lo - spec.f_lo) / spec.df)))
    j1 = min(spec.bins - 2, int(math.floor((f_hi - spec.f_lo) / spec.df)))
    if j1 - j0 < 4:
        raise DopplerError("The pitch range is too narrow for the analysis.")
    jump = int(np.clip(math.ceil(SLEW_PER_S * f_hi * spec.hop_s / spec.df), 2, 60))
    first, path = _ridge(spec.prom[:, j0:j1 + 1], jump, JUMP_DB_PER_HZ * spec.df)
    frames = np.arange(first, first + len(path))
    rf, rp = _peaks(spec, frames, spec.f_lo + (path + j0) * spec.df, 2)
    good = rp >= POINT_DB
    if good.sum() < 10:
        raise DopplerError("No clear line found: nothing stands out steadily from the background there.")

    m = 1
    found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    half = 2
    if harmonics:
        for cand in (4, 3, 2):
            b = rf[good] / cand
            if b.min() < spec.f_lo + 3 * spec.df:
                continue
            _, p = _peaks(spec, frames[good], b, half)
            if np.median(p) >= PRESENT_DB:
                m = cand
                break
        base = rf / m
        for k in range(1, MAX_HARMONICS + 1):
            if k == m:
                continue
            kf = k * base[good]
            if kf.max() > spec.f_lo + (spec.bins - 3) * spec.df:
                break
            hk = max(half, int(math.ceil(0.004 * kf.max() / spec.df)))
            f, p = _peaks(spec, frames[good], kf, hk)
            if np.median(p) >= PRESENT_DB:
                found[k] = (f, p)
    ts, fs_, ks, ps, fr = [spec.times[frames[good]]], [rf[good]], [np.full(good.sum(), m)], [rp[good]], [frames[good]]
    for k, (f, p) in found.items():
        ok = p >= POINT_DB
        ts.append(spec.times[frames[good]][ok])
        fs_.append(f[ok])
        ks.append(np.full(ok.sum(), k))
        ps.append(p[ok])
        fr.append(frames[good][ok])
    order = np.argsort(np.concatenate(fr), kind="stable")
    cat = [np.concatenate(a)[order] for a in (ts, fs_, ks, ps, fr)]
    return Track(t=cat[0], f=cat[1], k=cat[2].astype(int), prom=cat[3], frame=cat[4].astype(int),
                 ridge_t=spec.times[frames], ridge_f=rf, ridge_prom=rp, ridge_harmonic=m,
                 harmonics=sorted([m, *found]), box=(t0, t1, f_lo, f_hi), window_s=spec.window_s,
                 hop_s=spec.hop_s, siren=siren, auto=auto)


# ---- fitting ----------------------------------------------------------------------------------------

def _lm(fun, p0: np.ndarray, steps: np.ndarray, iterations: int = 200) -> tuple[np.ndarray, float]:
    """Levenberg–Marquardt on residuals fun(p) (None = outside the allowed parameters)."""
    p = np.array(p0, float)
    r = fun(p)
    if r is None:
        return p, math.inf
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iterations):
        J = _jacobian(fun, p, steps, r)
        A, g = J.T @ J, J.T @ r
        diag = np.maximum(np.diag(A), 1e-12)
        improved = done = False
        while lam < 1e12:
            try:
                dp = np.linalg.solve(A + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 4
                continue
            rn = fun(p + dp)
            cn = float(rn @ rn) if rn is not None else math.inf
            if math.isfinite(cn) and cn < cost:
                done = cost - cn < 1e-10 * cost or np.all(np.abs(dp) < steps * 1e-3)
                p, r, cost, improved = p + dp, rn, cn, True
                lam = max(lam / 3, 1e-12)
                break
            lam *= 4
        if not improved or done:
            break
    return p, cost


def _jacobian(fun, p: np.ndarray, steps: np.ndarray, r0: np.ndarray) -> np.ndarray:
    J = np.empty((len(r0), len(p)))
    for i, h in enumerate(steps):
        e = np.zeros_like(p)
        e[i] = h
        up, down = fun(p + e), fun(p - e)
        if up is not None and down is not None:
            J[:, i] = (up - down) / (2 * h)
        elif up is not None:
            J[:, i] = (up - r0) / h
        elif down is not None:
            J[:, i] = (r0 - down) / h
        else:
            J[:, i] = 0.0
    return J


def _steps(p: np.ndarray) -> np.ndarray:
    s = np.full(len(p), 1e-6)
    s[0] = 1e-6 * abs(p[0])
    s[3] = 1e-4
    return s


def _robust_fit(model: _Model, f: np.ndarray, p0: np.ndarray, rounds: int = 3):
    """Weight each harmonic by its own scatter about the current curve (the start's first) and leave out points
    far off it, then fit; repeat. Weighing before the first fit keeps a few stray points (the ridge hopping to
    another harmonic where the line is faint) from dragging the whole pass away."""
    p = np.array(p0, float)
    keep, w = _weights(model, f, p)
    for _ in range(rounds):
        def fun(q, keep=keep, w=w):
            m = model(q)
            return None if m is None else ((f - m) * w)[keep]
        p, _cost = _lm(fun, p, _steps(p))
        keep, w = _weights(model, f, p, keep, w)
    return p, keep, w


def _weights(model: _Model, f: np.ndarray, p: np.ndarray, keep: np.ndarray | None = None,
             w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(points kept, weights) about the curve at p: each harmonic weighted by its own scatter, points more than
    4 of those off left out. Outside the allowed parameters: the ones given (or all points, equal weights)."""
    pred = model(p)
    if pred is None:
        return (np.ones(len(f), bool) if keep is None else keep), (np.ones(len(f)) if w is None else w)
    k = model.k.astype(int)
    res = f - pred
    w = np.ones(len(f))
    for kk in np.unique(k):
        sel = k == kk
        sig = max(1.4826 * float(np.median(np.abs(res[sel]))), 1e-3)
        w[sel] = 1.0 / sig
    keep = np.abs(res * w) < 4.0
    if keep.sum() < len(p) + 3:
        keep = np.ones(len(f), bool)
    return keep, w


def _clipped_cost(model: _Model, f: np.ndarray, p: np.ndarray) -> float:
    """A cost that stays comparable between starting points: residuals over a robust scale, clipped."""
    m = model(p)
    if m is None:
        return math.inf
    res = f - m
    s = max(1.4826 * float(np.median(np.abs(res))), 1e-6)
    return float(np.sum(np.minimum((res / s) ** 2, 16.0))) + len(f) * math.log(s)


def _steady_starts(t: np.ndarray, g: np.ndarray, c: float) -> list[np.ndarray]:
    """Starting guesses [f0, ln v, ln d, t0] read off a pitch curve that falls as the source goes past."""
    lo, hi = float(np.percentile(g, 5)), float(np.percentile(g, 95))
    hi = max(hi, lo * (1 + 1e-4))
    v0 = float(np.clip(c * (hi - lo) / (hi + lo), 0.3, 0.6 * c))
    f0 = 2 * hi * lo / (hi + lo)
    mid = np.abs(g - f0) < 0.3 * (hi - lo)
    tc = float(np.median(t[mid])) if mid.sum() else float(t[np.argmin(np.abs(g - f0))])
    slope = 0.0
    if mid.sum() >= 3 and np.ptp(t[mid]) > 0:
        slope = abs(float(np.polyfit(t[mid], g[mid], 1)[0]))
    if not slope > 0:
        slope = (hi - lo) / max(float(np.ptp(t)), 1e-3)
    d0 = float(np.clip(f0 * v0 * v0 / (c * slope), 0.5, 5000.0))
    starts = []
    for dm in (0.3, 1.0, 3.0):
        for vm in (1.0, 1.4):
            d = d0 * dm
            starts.append(np.array([f0, math.log(min(v0 * vm, 0.6 * c)), math.log(d), tc - d / c]))
    return starts


def _best_steady(t: np.ndarray, f: np.ndarray, k: np.ndarray, starts: list[np.ndarray], c: float):
    """The start that fits best after one robust round (a plain fit lets stray points pick the start)."""
    model = _Model(t, k, c=c)
    best, best_cost = None, math.inf
    for p0 in starts:
        p, _keep, _w = _robust_fit(model, f, p0, rounds=1)
        cost = _clipped_cost(model, f, p)
        if cost < best_cost:
            best, best_cost = p, cost
    return model, best


def _wail_tops(t: np.ndarray, g: np.ndarray, hop: float) -> tuple[np.ndarray, np.ndarray, float]:
    """The top of each wail cycle of a siren's pitch curve: (times, pitches, observed period)."""
    if len(t) < 20:
        raise DopplerError("Too little of the line was followed to find the siren's wail.")
    tt = np.arange(t[0], t[-1] + hop / 2, hop)
    gg = np.interp(tt, t, g)
    n = max(1, int(round(0.08 / hop)))
    gs = np.convolve(np.pad(gg, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, mode="valid")
    dg = np.diff(gs)
    dg = dg - dg.mean()
    L = len(dg)
    spec = np.fft.rfft(dg, 2 * L)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:L]
    if ac[0] <= 0:
        raise DopplerError("The line's pitch doesn't change: turn Siren mode off for a steady sound.")
    ac = ac / ac[0]
    lo, hi = int(0.3 / hop), min(L - 2, int(min(15.0, (tt[-1] - tt[0]) / 2) / hop))
    if hi <= lo + 2:
        raise DopplerError("The stretch is too short to see the siren's wail repeat: pick more of it.")
    seg = ac[lo:hi + 1]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1]]
    if not peaks or max(seg[i] for i in peaks) < 0.25:
        raise DopplerError("No repeating wail found: turn Siren mode off for a steady sound.")
    top = max(seg[i] for i in peaks)
    lag = (lo + next(i for i in peaks if seg[i] >= 0.8 * top)) * hop
    half = max(1, int(0.35 * lag / hop))
    tops_t, tops_f = [], []
    for i in range(half, len(gs) - half):
        win = gs[i - half:i + half + 1]
        if gs[i] == win.max() and gs[i] > win.min() + 0.5 * np.ptp(win) and np.ptp(win) > 0:
            near = np.abs(t - tt[i]) <= 0.1 * lag
            if near.sum() >= 3:
                a2, a1, a0 = np.polyfit(t[near] - tt[i], g[near], 2)
                x = -a1 / (2 * a2) if a2 < 0 else 0.0
                if abs(x) > 0.1 * lag:
                    x = 0.0
                tops_t.append(tt[i] + x)
                tops_f.append(a0 + a1 * x + a2 * x * x)
            else:
                tops_t.append(tt[i])
                tops_f.append(gs[i])
    if len(tops_t) < SIREN_MIN_TOPS:
        raise DopplerError(f"Siren mode needs at least {SIREN_MIN_TOPS} wail cycles in the stretch; "
                           f"found {len(tops_t)}. Pick more of the pass.")
    return np.array(tops_t), np.array(tops_f), lag


@dataclass
class PassFit:
    """A fitted straight-line pass. SI units; `report()` adds US units and the plain-English sentence."""
    f0_hz: float                    # the source's own pitch (siren: the top of its wail)
    speed_m_s: float
    distance_m: float               # at the closest
    closest_s: float                # when it was closest (the recording's clock)
    f0_err_hz: float
    speed_err_m_s: float
    distance_err_m: float
    closest_err_s: float
    rms_hz: float                   # scatter of the points about the fitted curve (fundamental Hz)
    points: int
    span: tuple[float, float]       # the tracked stretch, s
    harmonics: list[int]
    snr_db: float
    coverage: float
    siren: bool
    method: str                     # "steady tone" | "siren tops" | "siren wail"
    c: float = SPEED_OF_SOUND
    params: np.ndarray = field(default_factory=lambda: np.zeros(4))
    terms: int = 0
    tc: float = 0.0
    tops: list[tuple[float, float]] = field(default_factory=list)
    wail_period_s: float | None = None
    wail_low_hz: float | None = None

    @property
    def closest_heard_s(self) -> float:
        return self.closest_s + self.distance_m / self.c

    @property
    def clearly_audible(self) -> bool:
        return self.snr_db >= AUDIBLE_DB and self.coverage >= AUDIBLE_COVERAGE

    @property
    def quality(self) -> str:
        """good: tight numbers on a pass seen through its closest point; rough; poor."""
        rv = self.speed_err_m_s / self.speed_m_s
        rd = self.distance_err_m / self.distance_m
        inside = self.span[0] <= self.closest_heard_s <= self.span[1]
        if inside and rv <= 0.05 and rd <= 0.12:
            return "good"
        if inside and rv <= 0.15 and rd <= 0.35:
            return "rough"
        return "poor"

    def curve(self, t, k: int = 1) -> np.ndarray:
        """The fitted heard pitch of harmonic k at time(s) t (siren: including the wail)."""
        t = np.atleast_1d(np.asarray(t, float))
        out = _Model(t, np.full(len(t), k), self.terms, self.tc, self.c)(self.params)
        return out if out is not None else np.full(len(t), np.nan)

    def report(self) -> dict:
        v, d = self.speed_m_s, self.distance_m
        out = {
            "mode": "siren" if self.siren else "steady",
            "method": self.method,
            "true_pitch_hz": round(self.f0_hz, 2),
            "true_pitch_err_hz": round(self.f0_err_hz, 2),
            "note": note_name(self.f0_hz),
            "speed_m_s": round(v, 2), "speed_err_m_s": round(self.speed_err_m_s, 2),
            "speed_km_h": round(v * KMH, 1), "speed_mph": round(v * MPH, 1),
            "speed_err_mph": round(self.speed_err_m_s * MPH, 1),
            "distance_m": round(d, 1), "distance_err_m": round(self.distance_err_m, 1),
            "distance_ft": round(d * FT), "distance_err_ft": round(self.distance_err_m * FT),
            "closest_time_s": round(self.closest_s, 2), "closest_time_err_s": round(self.closest_err_s, 2),
            "closest_heard_s": round(self.closest_heard_s, 2),
            "approach_pitch_hz": round(self.f0_hz * self.c / (self.c - v), 2),
            "recede_pitch_hz": round(self.f0_hz * self.c / (self.c + v), 2),
            "clearly_audible": self.clearly_audible,
            "fit_quality": self.quality,
            "snr_db": round(self.snr_db, 1),
            "coverage": round(self.coverage, 2),
            "rms_residual_hz": round(self.rms_hz, 3),
            "points": self.points,
            "harmonics_used": self.harmonics,
            "tracked_from_s": round(self.span[0], 2), "tracked_to_s": round(self.span[1], 2),
            "speed_of_sound_m_s": self.c,
            "sentence": self.sentence(),
        }
        if self.siren:
            out["wail_period_s"] = round(self.wail_period_s, 3) if self.wail_period_s else None
            out["wail_low_hz"] = round(self.wail_low_hz, 1) if self.wail_low_hz else None
            out["tops"] = [{"time_s": round(a, 2), "pitch_hz": round(b, 1)} for a, b in self.tops]
        return out

    def sentence(self) -> str:
        v, d = self.speed_m_s, self.distance_m
        mph, ft = v * MPH, d * FT
        dist = f"{ft:,.0f} ft ({d:,.0f} m)" if d >= 3 else f"{ft:.1f} ft ({d:.1f} m)"
        own = (f"The siren's own wail tops out at {format_hz(self.f0_hz)}" if self.siren else
               f"Its own pitch is {format_hz(self.f0_hz)} ({note_name(self.f0_hz)})")
        dv, dd = self.speed_err_m_s * MPH, self.distance_err_m * FT
        dv_text = f"± {dv:.0f} mph" if dv >= 0.5 else "± under 1 mph"
        dd_text = f"± {dd:,.0f} ft" if dd >= 0.5 else "± under 1 ft"
        text = (f"Something passed at about {mph:.0f} mph ({v * KMH:.0f} km/h, {dv_text}), "
                f"{dist} from the microphone at its closest ({dd_text}), "
                f"{self.closest_heard_s:.1f} s into the recording. {own}; you heard "
                f"{format_hz(self.f0_hz * self.c / (self.c - v))} as it came and "
                f"{format_hz(self.f0_hz * self.c / (self.c + v))} as it went.")
        if not self.clearly_audible:
            return text + (f" These numbers are unreliable: the line isn't clearly audible (only {self.snr_db:.0f} dB "
                           f"above the background, found {self.coverage:.0%} of the time).")
        q = self.quality
        if q == "good":
            return text + " The pass is clear and the fit is tight."
        if q == "rough":
            return text + " The fit is loose: treat these as rough estimates."
        return text + (" These numbers are unreliable: the fit is poor (the closest point may be outside the "
                       "stretch, or the pitch barely changes).")


def fit_pass(tr: Track, c: float = SPEED_OF_SOUND) -> PassFit:
    """Fit a constant-speed straight-line pass to a track (siren mode when the track was made for one)."""
    if len(tr.t) < 12:
        raise DopplerError("Too few points on the line to fit a pass.")
    gt, g = tr.pitch()
    tops: list[tuple[float, float]] = []
    period = low = None
    if not tr.siren:
        model, p = _best_steady(tr.t, tr.f, tr.k, _steady_starts(gt, g, c), c)
        if p is None:
            raise DopplerError(NO_FIT)
        p, keep, w = _robust_fit(model, tr.f, p)
        method = "steady tone"
    else:
        model, p, keep, w, method, tops, period = _fit_siren(tr, gt, g, c)
    if model(p) is None:                        # every start was outside the allowed speeds and distances
        raise DopplerError(NO_FIT)
    cov, rms = _covariance(model, tr.f, p, keep, w, overlap=tr.window_s / tr.hop_s)
    v, d = math.exp(p[1]), math.exp(p[2])
    if model.terms:
        f0, f0_err, low = _wail_top(model, p, cov)
    else:
        f0, f0_err = float(p[0]), float(math.sqrt(max(cov[0, 0], 0.0)))
    return PassFit(
        f0_hz=f0, speed_m_s=v, distance_m=d, closest_s=float(p[3]), f0_err_hz=f0_err,
        speed_err_m_s=v * math.sqrt(max(cov[1, 1], 0.0)), distance_err_m=d * math.sqrt(max(cov[2, 2], 0.0)),
        closest_err_s=math.sqrt(max(cov[3, 3], 0.0)), rms_hz=rms, points=int(keep.sum()),
        span=(float(tr.t.min()), float(tr.t.max())), harmonics=list(tr.harmonics), snr_db=tr.snr_db,
        coverage=tr.coverage, siren=tr.siren, method=method, c=c, params=p, terms=model.terms, tc=model.tc,
        tops=tops, wail_period_s=period, wail_low_hz=low)


def _covariance(model: _Model, f: np.ndarray, p: np.ndarray, keep: np.ndarray, w: np.ndarray,
                overlap: float) -> tuple[np.ndarray, float]:
    """Parameter covariance (J'J)⁻¹ scaled by the residual variance, and by the slices' overlap (neighbouring
    slices share samples, so their errors are not independent)."""
    def fun(q):
        m = model(q)
        return None if m is None else ((f - m) * w)[keep]
    r = fun(p)
    J = _jacobian(fun, p, _steps(p), r)
    dof = max(1, len(r) - len(p))
    s2 = float(r @ r) / dof
    try:
        cov = np.linalg.pinv(J.T @ J) * s2 * max(1.0, overlap)
    except np.linalg.LinAlgError:
        cov = np.full((len(p), len(p)), np.inf)
    res = (f - model(p))[keep] / model.k[keep]
    return cov, float(np.sqrt(np.mean(res ** 2)))


def _fit_siren(tr: Track, gt: np.ndarray, g: np.ndarray, c: float):
    """Siren: fit the tops of the wail (the emitted top is the same every cycle), then the whole repeating
    wail with the same pass, starting from the tops' answer."""
    tt, tf, lag = _wail_tops(gt, g, tr.hop_s)
    tops = list(zip(tt.tolist(), tf.tolist()))
    starts = _steady_starts(tt, tf, c)
    if len(tt) >= 5:
        _, p_top = _best_steady(tt, tf, np.ones(len(tt), int), starts, c)
    else:
        p_top = starts[2]
    v, d, t0 = math.exp(p_top[1]), math.exp(p_top[2]), p_top[3]
    tau_tops = emission_time(tt, v, d, t0, c)
    P0 = float(np.median(np.diff(tau_tops))) if len(tt) > 1 else lag
    idx = np.round((tau_tops - tau_tops[0]) / P0)
    if np.ptp(idx) > 0:
        P, a = np.polyfit(idx, tau_tops, 1)
    else:
        P, a = P0, tau_tops[0]
    best = None
    for dm in (1.0, 0.3, 3.0):
        dd = d * dm
        t0d = t0 + (d - dd) / c
        D = doppler_factor(tr.t, v, dd, t0d, c)
        phase = (emission_time(tr.t, v, dd, t0d, c) - a) / P
        cols = [np.ones_like(phase)]
        for i in range(1, WAIL_TERMS + 1):
            cols += [np.cos(2 * np.pi * i * phase), np.sin(2 * np.pi * i * phase)]
        coef = np.linalg.lstsq(np.column_stack(cols), tr.f / (tr.k * D), rcond=None)[0]
        p0 = np.concatenate([[coef[0], math.log(v), math.log(dd), t0d, math.log(P)], coef[1:] / coef[0]])
        model = _Model(tr.t, tr.k, WAIL_TERMS, a, c)
        p, keep, w = _robust_fit(model, tr.f, p0)
        cost = _clipped_cost(model, tr.f, p)
        if best is None or cost < best[0]:
            best = (cost, model, p, keep, w)
    _, model, p, keep, w = best
    return model, p, keep, w, "siren wail", tops, float(math.exp(p[4]))


def _wail_top(model: _Model, p: np.ndarray, cov: np.ndarray) -> tuple[float, float, float]:
    """The emitted wail's top (and its uncertainty from the covariance) and its bottom."""
    cols = _wail_terms(np.linspace(0, 1, 2048, endpoint=False), len(p[5:]) // 2)

    def top(q):
        return float(q[0] * _wail(q[5:], cols).max())
    w = _wail(p[5:], cols)
    grad = np.zeros(len(p))
    for i in (0, *range(5, len(p))):
        h = 1e-6 * max(abs(p[i]), 1e-3)
        e = np.zeros(len(p))
        e[i] = h
        grad[i] = (top(p + e) - top(p - e)) / (2 * h)
    var = float(grad @ cov @ grad)
    return float(p[0] * w.max()), math.sqrt(max(var, 0.0)), float(p[0] * w.min())


# ---- de-Doppler ------------------------------------------------------------------------------------

@dataclass
class DeDoppler:
    """The recording as if the source had stood still (time-warped along the fitted path)."""
    audio: np.ndarray               # float32 mono at `fs`
    fs: int
    start_s: float                  # emission time of its first sample (the recording's clock)
    freqs: np.ndarray               # averaged spectrum of the warped audio: Hz…
    level_db: np.ndarray            # …dB/Hz re a full-scale sine
    before_db: np.ndarray           # the same stretch of the recording as it was, averaged the same way
    lines: list[dict]               # the strongest steady lines in the averaged spectrum
    spread_before_hz: float | None  # how far the main line wanders (5th–95th percentile) before…
    spread_after_hz: float | None   # …and after (None: too little of the line was followed to tell)

    def report(self) -> dict:
        return {"seconds": round(len(self.audio) / self.fs, 2), "start_s": round(self.start_s, 2),
                "lines": self.lines, "spread_before_hz": _round(self.spread_before_hz),
                "spread_after_hz": _round(self.spread_after_hz)}


def dedoppler(x: np.ndarray, fs: int, fit: PassFit, tr: Track | None = None) -> DeDoppler:
    """Warp the tracked stretch so the source's pitch holds still: sample the recording at the times the
    source's evenly spaced moments were heard. Loudness is left as recorded."""
    x = np.asarray(x, np.float32).ravel()
    v, d, t0, c = fit.speed_m_s, fit.distance_m, fit.closest_s, fit.c
    a, b = fit.span
    tau_a, tau_b = (float(v) for v in emission_time(np.array([a, b]), v, d, t0, c))
    n = int((tau_b - tau_a) * fs)
    if n < fs:
        raise DopplerError("The fitted stretch is too short to steady.")
    tau = tau_a + np.arange(n) / fs
    heard = (tau + np.hypot(d, v * (tau - t0)) / c) * fs
    i = np.clip(np.floor(heard).astype(np.int64), 0, len(x) - 2)
    frac = (heard - i).astype(np.float32)
    y = x[i] * (1 - frac) + x[i + 1] * frac
    orig = x[int(a * fs):int(b * fs)]
    freqs, after = _welch(y, fs)
    _, before = _welch(orig, fs)
    top = min(fs / 2, HARMONIC_TOP_HZ)
    lines = _lines(freqs, after, top)
    spread_before = _spread(tr.ridge_f[tr.ridge_prom >= POINT_DB]) if tr is not None else None
    spread_after = None
    if tr is not None:
        lo, hi = float(tr.ridge_f.min()), float(tr.ridge_f.max())
        try:
            after_tr = track(y, fs, (0.0, n / fs, lo * 0.9, hi * 1.1), harmonics=False, siren=tr.siren)
            spread_after = _spread(after_tr.ridge_f[after_tr.ridge_prom >= POINT_DB])
        except DopplerError:
            pass
    return DeDoppler(y.astype(np.float32), fs, tau_a, freqs, after, before, lines, spread_before, spread_after)


def _spread(f: np.ndarray) -> float | None:
    return float(np.percentile(f, 95) - np.percentile(f, 5)) if len(f) >= 5 else None


def _round(x: float | None) -> float | None:
    return round(x, 2) if x is not None else None


def _welch(x: np.ndarray, fs: int, seconds: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    n = 1 << int(math.ceil(math.log2(max(256, seconds * fs))))
    n = min(n, 1 << int(math.floor(math.log2(max(256, len(x))))))
    w = np.hanning(n).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::n // 2]
    power = np.zeros(n // 2 + 1)
    for i in range(0, len(frames), 128):
        X = np.fft.rfft(frames[i:i + 128] * w, axis=1)
        power += np.sum(X.real ** 2 + X.imag ** 2, axis=0)
    power *= 4.0 / (fs * float(np.sum(w.astype(float) ** 2)) * max(1, len(frames)))
    return np.fft.rfftfreq(n, 1 / fs), 10 * np.log10(power + 1e-20)


def _lines(freqs: np.ndarray, db: np.ndarray, top_hz: float, count: int = 6) -> list[dict]:
    keep = (freqs >= 20) & (freqs <= top_hz)
    f, y = freqs[keep], db[keep]
    prom = y - _floor(y[None, :].astype(np.float32))[0]
    peaks = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (prom[1:-1] >= 10))[0] + 1
    peaks = peaks[np.argsort(y[peaks])[::-1][:count]]
    return [{"hz": round(float(f[i]), 1), "level_db": round(float(y[i]), 1), "prominence_db": round(float(prom[i]), 1)}
            for i in sorted(peaks)]


# ---- one call for the CLI / MCP -----------------------------------------------------------------------

def analyse(x: np.ndarray, fs: int, *, start: float | None = None, end: float | None = None,
            fmin: float = DEFAULT_FMIN, fmax: float = DEFAULT_FMAX, siren: bool = False, harmonics: bool = True,
            box: tuple[float, float, float, float] | None = None, dedoppler_audio: bool = False,
            c: float = SPEED_OF_SOUND) -> tuple[dict, DeDoppler | None]:
    """Track, fit and describe one pass. Returns (JSON-ready report, de-Doppler result when asked)."""
    tr = track(x, fs, box, start=start, end=end, fmin=fmin, fmax=fmax, harmonics=harmonics, siren=siren)
    fit = fit_pass(tr, c)
    out = fit.report()
    out["tracked_low_hz"] = round(float(tr.ridge_f.min()), 1)
    out["tracked_high_hz"] = round(float(tr.ridge_f.max()), 1)
    out["ridge_harmonic"] = tr.ridge_harmonic
    out["auto_detected"] = tr.auto
    dd = None
    if dedoppler_audio:
        dd = dedoppler(x, fs, fit, tr)
        out["dedoppler"] = dd.report()
    return out, dd


# ---- synthetic passes (checks, demonstrations) ---------------------------------------------------------

def simulate_pass(fs: int, seconds: float, f0: float, speed_m_s: float, distance_m: float,
                  closest_s: float, *, harmonics: tuple[float, ...] = (1.0,), siren: tuple[float, float, float]
                  | None = None, level: float = 1.0, noise: float = 0.003, seed: int = 0,
                  c: float = SPEED_OF_SOUND) -> np.ndarray:
    """A source passing in a straight line, heard with proper propagation: the sound heard at t left the
    source at the retarded time tau (t = tau + r/c) and is `level`/r loud (amplitude at 1 m = `level`).
    `harmonics` are the amplitudes of k·f; `siren` = (low Hz, top Hz, period s) wails between them instead of
    holding f0. Noise: pink (traffic-like rumble) plus white, `noise` RMS each, fixed `seed`."""
    n = int(seconds * fs)
    t = np.arange(n) / fs
    tau = emission_time(t, speed_m_s, distance_m, closest_s, c)
    r = np.hypot(distance_m, speed_m_s * (tau - closest_s))
    if siren is None:
        phase = 2 * np.pi * f0 * tau
    else:
        lo, hi, period = siren
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        phase = 2 * np.pi * (mid * tau + half * period / (2 * np.pi) * np.sin(2 * np.pi * tau / period))
    x = np.zeros(n)
    top = hi if siren is not None else f0
    for k, amp in enumerate(harmonics, start=1):
        if amp and k * top * 1.1 < fs / 2:
            x += amp * np.sin(k * phase)
    x *= level / r
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    spec *= 1 / np.sqrt(np.maximum(f, 20.0))
    pink = np.fft.irfft(spec, n)
    pink *= noise / max(float(np.std(pink)), 1e-12)
    return (x + noise * white + pink).astype(np.float32)
