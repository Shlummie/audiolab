"""Rhythm analysis for guided experiments: which pitches followed the stimulus switching on and off.

A run is a baseline, then rounds of the stimulus on and off (experiments.Protocol). Every frequency row's
level is compared between the later part of each round's on and off phase; a row that changes by 6 dB or
more the same way in most rounds follows the rhythm. How fast it follows the switch hints at the cause:
at once is electrical (coil whine, a screen leak), a slow ramp over seconds is a fan or heat. With
`track_pitch`, steady hum lines whose pitch moves with the stimulus (a fan speeding up) are reported too.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from . import transmitter
from .audio_io import Marker
from .dsp import CLEAR_TONE_DB, CUSTOM, format_hz
from .experiments import LOAD, SPOOF, STRIPES, TONE, Experiment, Protocol

BASELINE, ON, OFF = "baseline", "on", "off"
FOLLOW_DB = 6.0             # a row follows a round when on and off differ by this much
FOLLOW_SHARE = 2 / 3        # …in this share of the complete rounds (and at least MIN_ROUNDS)
MIN_ROUNDS = 2
COMPLETE = 0.9              # a phase counts when it lasted this share of its planned length
LATE = 0.5                  # only the later half of each phase is compared, so slow ramps count
FRAME_S = 0.1               # analysis slice when the view doesn't set one
HOP_S = 0.05                # slice step at most: delay precision
LOWEST_HZ = 20.0
ELECTRICAL_S = (0.2, 0.5)   # delay and rise under these: electrical
SLOW_S = (0.5, 1.5)         # delay or rise at least these: fans or heat
TIMING_DB = 3.0             # timing needs an epoch step at least this big
BAND_OCTAVES = 1 / 3        # a follower wider than this is a band, not a tone
BAND_ROWS = 6
NEAR_PEAK_DB = 10.0         # a follower's width: its rows within this of its biggest change
TOP = 8
SHIFT_SEARCH = 0.15         # a hum line is searched within ±15 % in the other phase
LINE_DB = CLEAR_TONE_DB     # a hum line stands this far above its ±1/3-octave surroundings
SAME_LINE = 0.03            # peaks this close (relative) are the same line


@dataclass(frozen=True)
class Phase:
    kind: str                   # BASELINE, ON or OFF
    round: int                  # 0 for the baseline, then 1…N
    start: float                # seconds from the start of the recording
    end: float


# ---- schedule and markers ------------------------------------------------------------------------

def schedule(p: Protocol, rounds: int | None = None) -> list[Phase]:
    """The planned phases from t = 0: the baseline, then on and off for each round."""
    out, t = [], 0.0
    if p.baseline_s > 0:
        out.append(Phase(BASELINE, 0, 0.0, p.baseline_s))
        t = p.baseline_s
    if p.pattern is not None:                   # the transmitter's explicit slot pattern
        return out + _pattern_phases(p, t)
    for k in range(1, (p.rounds if rounds is None else rounds) + 1):
        out.append(Phase(ON, k, t, t + p.on_s))
        out.append(Phase(OFF, k, t + p.on_s, t + p.on_s + p.off_s))
        t += p.on_s + p.off_s
    return out


def _pattern_phases(p: Protocol, t: float) -> list[Phase]:
    """The transmitter's slot pattern from `t` as phases (equal neighbouring slots merge), numbered 1…N, then
    an idle tail (N+1) that keeps recording while the last bit's sound arrives late."""
    out, i, n = [], 0, len(p.pattern)
    while i < n:
        j = i
        while j < n and p.pattern[j] == p.pattern[i]:
            j += 1
        out.append(Phase(ON if p.pattern[i] else OFF, len(out) + 1, t + i * p.slot_s, t + j * p.slot_s))
        i = j
    end = t + n * p.slot_s
    out.append(Phase(OFF, len(out) + 1, end, end + transmitter.TAIL_S))
    return out


def phase_label(p: Protocol, ph: Phase, rounds: int) -> str:
    """'Baseline', 'CPU busy, round 3 of 8', 'CPU idle, round 3 of 8'."""
    if ph.kind == BASELINE:
        return "Baseline"
    if p.pattern is not None:                   # a message run: 'CPU busy, sending bit 3 of 23'
        if ph.round > transmitter.step_count(p.pattern):
            return f"{p.off_label}, listening for the last bit"
        bit = int((ph.start - p.baseline_s) / (2 * p.slot_s) + 1e-6) + 1
        return f"{p.on_label if ph.kind == ON else p.off_label}, sending bit {bit} of {len(p.pattern) // 2}"
    return f"{p.on_label if ph.kind == ON else p.off_label}, round {ph.round} of {rounds}"


def phase_task(p: Protocol, ph: Phase) -> str:
    """What the person does in this phase (empty when nothing)."""
    return p.tasks[(BASELINE, ON, OFF).index(ph.kind)]


def phase_markers(phases: list[Phase], p: Protocol, rounds: int) -> list[Marker]:
    """Shaded spans: 'baseline', 'CPU busy 3/8', 'CPU idle 3/8'."""
    out = []
    for ph in phases:
        if ph.kind == BASELINE:
            label = "baseline"
        else:
            label = f"{p.on_label if ph.kind == ON else p.off_label} {ph.round}/{rounds}"
        out.append(Marker(ph.start, label, ph.end))
    return out


_ROUND_LABEL = re.compile(r"^(.*) (\d+)/(\d+)$")


def phases_from_markers(markers: list[Marker], p: Protocol) -> list[Phase]:
    """The phases of a saved run, read back from its markers (phase_markers' inverse)."""
    out = []
    for m in markers:
        if m.end is None:
            continue
        if m.label == "baseline":
            out.append(Phase(BASELINE, 0, m.start, m.end))
            continue
        match = _ROUND_LABEL.match(m.label)
        if match and match[1] in (p.on_label, p.off_label):
            kind = ON if match[1] == p.on_label else OFF
            if p.on_label == p.off_label:       # never in practice; keep the order on, off
                kind = OFF if any(ph.kind == ON and ph.round == int(match[2]) for ph in out) else ON
            out.append(Phase(kind, int(match[2]), m.start, m.end))
    return sorted(out, key=lambda ph: ph.start)



# ---- levels --------------------------------------------------------------------------------------

def _fast_len(n: int) -> int:
    """The smallest 2^a·3^b·5^c at least `n`: FFTs of these lengths are quick."""
    n = max(1, n)
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            v = p35
            while v < n:
                v *= 2
            best = min(best, v)
            p35 *= 3
        p5 *= 5
    return best


def _downsample(x: np.ndarray, fs: float, rate: float) -> tuple[np.ndarray, float]:
    """`x` at about `rate` samples a second: its spectrum cut off at the new half rate (no aliasing)."""
    m = _fast_len(len(x))
    m2 = _fast_len(int(math.ceil(m * rate / fs)))
    y = np.fft.irfft(np.fft.rfft(x, m)[:m2 // 2 + 1], m2) * (m2 / m)
    new = fs * m2 / m
    return y[:int(len(x) * m2 / m)].astype(np.float32), new


@dataclass
class _Levels:
    t: np.ndarray               # slice centres (s)
    f: np.ndarray               # row frequencies (Hz)
    power: np.ndarray           # (slices, rows) float32
    rate: float                 # sample rate the slices were cut at
    n: int                      # slice length in samples
    window: np.ndarray
    hop_s: float

    @property
    def frame_s(self) -> float:
        return self.n / self.rate


def _levels(x: np.ndarray, fs: int, lo: float, hi: float, frame_s: float, pad: int) -> _Levels | None:
    """Power of every row between `lo` and `hi` Hz in centred slices `frame_s` long."""
    rate = float(fs)
    if 2.5 * hi * 2 <= rate:                    # the band sits far below half the rate: work at a lower rate
        x, rate = _downsample(x, rate, 2.5 * hi)
    n = 2 * max(16, int(round(frame_s * rate / 2)))
    hop = max(1, int(round(min(HOP_S, frame_s / 2) * rate)))
    if len(x) < n:
        return None
    nfft = _fast_len(n * pad)
    k0 = max(1, math.ceil(lo * nfft / rate))
    k1 = min(nfft // 2 + 1, math.floor(hi * nfft / rate) + 1)
    window = np.hanning(n).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    power = np.empty((len(frames), k1 - k0), np.float32)
    step = max(1, 4_000_000 // nfft)
    for a in range(0, len(frames), step):
        spec = np.fft.rfft(frames[a:a + step] * window, nfft)[:, k0:k1]
        power[a:a + step] = spec.real ** 2 + spec.imag ** 2
    t = (np.arange(len(frames)) * hop + (n - 1) / 2) / rate
    return _Levels(t, np.arange(k0, k1) * rate / nfft, power, rate, n, window, hop / rate)


def _db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-30))


def _late(lv: _Levels, ph: Phase) -> slice:
    """Slices whose window lies in the later part of the phase."""
    a = ph.start + LATE * (ph.end - ph.start)
    b = ph.end - lv.frame_s / 2
    i0, i1 = np.searchsorted(lv.t, [a, b], side="left")
    if i1 <= i0:                                # very short phases: the slice nearest the late middle
        i0 = int(np.clip(np.searchsorted(lv.t, (a + ph.end) / 2), 0, len(lv.t) - 1))
        i1 = i0 + 1
    return slice(int(i0), int(i1))


def _late_power(lv: _Levels, ph: Phase) -> np.ndarray:
    return lv.power[_late(lv, ph)].mean(axis=0, dtype=np.float64)


# ---- timing --------------------------------------------------------------------------------------

def _window_share(lv: _Levels, tau: np.ndarray) -> np.ndarray:
    """Share of a slice's window energy after a switch at 0, for slices centred at `tau`."""
    w2 = lv.window.astype(np.float64) ** 2
    after = np.concatenate((np.cumsum(w2[::-1])[::-1], [0.0])) / w2.sum()
    first = np.ceil((lv.n - 1) / 2 - tau * lv.rate).astype(np.int64)
    return after[np.clip(first, 0, lv.n)]


def _crossing(tau: np.ndarray, s: np.ndarray, level: float) -> float:
    """First time the normalised step reaches `level` (linear between samples)."""
    above = np.flatnonzero(s >= level)
    if not len(above):
        return float(tau[-1])
    i = int(above[0])
    if i == 0:
        return float(tau[0])
    a, b = s[i - 1], s[i]
    return float(tau[i - 1] + (tau[i] - tau[i - 1]) * (level - a) / (b - a))


def _step_times(tau: np.ndarray, trace: np.ndarray, low: float, high: float) -> tuple[float, float, float]:
    s = (trace - low) / (high - low)
    s = np.convolve(np.pad(s, 1, mode="edge"), np.ones(3) / 3, mode="valid")     # light smoothing
    return _crossing(tau, s, 0.1), _crossing(tau, s, 0.5), _crossing(tau, s, 0.9)


def _timing(lv: _Levels, trace: np.ndarray, epochs: list[tuple[Phase, Phase]]) -> tuple[float, float] | None:
    """(delay, rise) in seconds of a level trace after the on-switches: the epoch average across rounds,
    with the smear of the slice length taken out (an instant step reads 0 delay and 0 rise)."""
    if not epochs:
        return None
    pre = min(0.5 * (prev.end - prev.start) for prev, _ in epochs)
    post = min(on.end - on.start for _, on in epochs)
    step = lv.hop_s / 2
    tau = np.arange(-pre, post + 1e-9, step)
    avg = np.mean([np.interp(on.start + tau, lv.t, trace) for _, on in epochs], axis=0)
    half = lv.frame_s / 2
    before = tau <= -half
    late = (tau >= LATE * post) & (tau <= post - half)
    if not before.any() or not late.any():
        return None
    low, high = float(avg[before].mean()), float(avg[late].mean())
    if abs(high - low) < TIMING_DB:
        return None
    seen = tau >= -half                         # earlier slices can't see the switch
    t10, t50, t90 = _step_times(tau[seen], avg[seen], low, high)
    # the same for an instant step through the same slices
    gain = 10 ** ((high - low) / 10)
    ideal = []
    for _, on in epochs:
        near = (lv.t >= on.start - pre - lv.frame_s) & (lv.t <= on.start + post + lv.frame_s)
        rel = lv.t[near] - on.start
        ideal.append(np.interp(tau, rel, 10 * np.log10(1 + (gain - 1) * _window_share(lv, rel))))
    ideal = np.mean(ideal, axis=0)
    i10, i50, i90 = _step_times(tau[seen], ideal[seen], 0.0, high - low)
    return max(0.0, t50 - i50), max(0.0, (t90 - t10) - (i90 - i10))


def _cause(timing: tuple[float, float] | None) -> str:
    if timing is None:
        return "unclear"
    delay, rise = timing
    if delay < ELECTRICAL_S[0] and rise < ELECTRICAL_S[1]:
        return "electrical"
    if delay >= SLOW_S[0] or rise >= SLOW_S[1]:
        return "fans or heat"
    return "unclear"


# ---- words ---------------------------------------------------------------------------------------

def stimulus_phrase(p: Protocol) -> str:
    """'the CPU load', 'the stripes'…: what switched on and off."""
    if p.stimulus == LOAD:
        return "the CPU load"
    if p.stimulus == TONE:
        return "the sweep" if p.tone is not None and p.tone.sweep else "the tone"
    if p.stimulus == STRIPES:
        return "the stripes"
    if p.stimulus == SPOOF:
        return "the spoof"
    return f"the {p.on_label} / {p.off_label} rhythm"


def _cause_phrase(p: Protocol, cause: str) -> str:
    if not any(p.causes):
        return ""
    if cause == "electrical":
        return p.causes[0]
    if cause == "fans or heat":
        return p.causes[1]
    return "cause unclear"


def _seconds(s: float) -> str:
    return f"{s:.1f} s" if s < 10 else f"{s:.0f} s"


def _hz_shift(d: float) -> str:
    return f"{d:+.1f} Hz" if abs(d) < 10 else f"{d:+,.0f} Hz"


def _how_often(followed: int, rounds: int, when: str) -> str:
    return f"every time {when}" if followed == rounds else f"when {when}"


def _follower_sentence(p: Protocol, f: dict) -> str:
    if f["kind"] == "band":
        what = f"Everything from {format_hz(f['band_hz'][0])} to {format_hz(f['band_hz'][1])}"
    else:
        what = format_hz(f["freq_hz"])
    verb = "rose" if f["change_db"] > 0 else "fell"
    detail = [f"{f['rounds_followed']} of {f['rounds']} rounds"]
    if f["delay_s"] is not None:
        if f["rise_s"] >= 1.0:
            detail.append(f"{_seconds(f['rise_s'])} ramp")
        elif f["delay_s"] >= 0.1:
            detail.append(f"{_seconds(f['delay_s'])} delay")
        else:
            detail.append("no delay")
    text = (f"{what} {verb} {abs(f['change_db']):.0f} dB {_how_often(f['rounds_followed'], f['rounds'], p.when)} "
            f"({', '.join(detail)})")
    cause = _cause_phrase(p, f["cause"])
    return f"{text}: {cause}" if cause else text


def _shift_sentence(p: Protocol, s: dict) -> str:
    up = s["shift_hz"] > 0
    text = (f"The {format_hz(s['from_hz'])} hum line {'rose' if up else 'sank'} to {format_hz(s['to_hz'])} "
            f"({_hz_shift(s['shift_hz'])}) {_how_often(s['rounds_followed'], s['rounds'], p.when)} "
            f"({s['rounds_followed']} of {s['rounds']} rounds) and {'sank' if up else 'rose'} back after")
    if p.causes[1]:
        text += f": likely a fan {'speeding up' if up else 'slowing down'}"
    return text


def result_text(result: dict) -> tuple[str, list[str]]:
    """The result card: (verdict headline, detail lines)."""
    return result["verdict"], list(result["lines"])


# ---- analysis ------------------------------------------------------------------------------------

def _complete_rounds(phases: list[Phase], p: Protocol, duration: float) -> list[tuple[Phase, Phase, Phase | None]]:
    """(on, off, phase before on) of every round that ran to the end."""
    ordered = sorted(phases, key=lambda ph: ph.start)
    out = []
    for i, on in enumerate(ordered):
        if on.kind != ON:
            continue
        off = next((ph for ph in ordered[i + 1:] if ph.kind == OFF and ph.round == on.round), None)
        if off is None or off.end > duration + 0.05:
            continue
        if on.end - on.start < COMPLETE * p.on_s or off.end - off.start < COMPLETE * p.off_s:
            continue
        out.append((on, off, ordered[i - 1] if i else None))
    return out


def _clusters(follows: np.ndarray, sign: np.ndarray, f: np.ndarray) -> list[np.ndarray]:
    """Runs of following rows with the same sign, bridging small gaps (3 rows, 1/24 octave, or a quarter of the
    run so far: noisy rows inside a wide band)."""
    rows = np.flatnonzero(follows)
    out: list[list[int]] = []
    for r in rows:
        if out:
            first, last = out[-1][0], out[-1][-1]
            gap_ok = r - last <= max(3, (last - first) / 4) or f[r] / f[last] <= 2 ** (1 / 24)
            if gap_ok and sign[r] == sign[last]:
                out[-1].append(int(r))
                continue
        out.append([int(r)])
    return [np.array(c) for c in out]


def _refine(db: np.ndarray, f: np.ndarray, i: int) -> float:
    """Peak frequency of row `i`, refined between its neighbours (parabola)."""
    if 0 < i < len(db) - 1:
        a, b, c = db[i - 1], db[i], db[i + 1]
        d = a - 2 * b + c
        if d < 0:
            return float(f[i] + (f[1] - f[0]) * 0.5 * (a - c) / d)
    return float(f[i])


def _prominence(db: np.ndarray, f: np.ndarray, i: int) -> float:
    """dB above the median within ±1/3 octave, the peak's own rows left out."""
    lo, hi = np.searchsorted(f, [f[i] * 2 ** (-1 / 3), f[i] * 2 ** (1 / 3)])
    around = np.concatenate((db[lo:max(lo, i - 3)], db[i + 4:hi]))
    return float(db[i] - np.median(around)) if len(around) >= 4 else 0.0


def _lines(db: np.ndarray, f: np.ndarray, count: int) -> list[tuple[int, float]]:
    """(row, prominence) of the most prominent steady lines."""
    peaks = np.flatnonzero((db[1:-1] > db[:-2]) & (db[1:-1] >= db[2:])) + 1
    found = [(int(i), _prominence(db, f, int(i))) for i in peaks]
    found = [x for x in found if x[1] >= LINE_DB]
    return sorted(found, key=lambda x: -x[1])[:count]


def _strongest(db: np.ndarray, f: np.ndarray, centre: float, rel: float) -> float | None:
    """Frequency of the strongest peak within ±rel of `centre` (at least ±2 rows); None when that is just
    the slope of something outside the search."""
    lo, mid, hi = np.searchsorted(f, [centre / (1 + rel), centre, centre * (1 + rel)])
    lo, hi = max(1, min(lo, mid - 2)), min(len(db) - 1, max(hi, mid + 3))
    if hi - lo < 3:
        return None
    i = lo + int(np.argmax(db[lo:hi]))
    if db[i] < db[i - 1] or db[i] < db[i + 1]:
        return None
    return _refine(db, f, i)


def _pitch_shifts(lv: _Levels, on_db: np.ndarray, off_db: np.ndarray, need: int) -> list[dict]:
    """Hum lines whose pitch moves with the stimulus: (from, to, rounds) per line."""
    rounds = len(on_db)
    df = float(lv.f[1] - lv.f[0])
    on_avg, off_avg = _db(np.mean(10 ** (on_db / 10), axis=0)), _db(np.mean(10 ** (off_db / 10), axis=0))
    found: list[tuple[float, dict]] = []
    for home_avg, home, away, home_is_off in ((off_avg, off_db, on_db, True), (on_avg, on_db, off_db, False)):
        for row, prom in _lines(home_avg, lv.f, 12):
            pairs = []
            for k in range(rounds):
                here = _strongest(home[k], lv.f, float(lv.f[row]), SAME_LINE)
                there = _strongest(away[k], lv.f, here, SHIFT_SEARCH) if here else None
                back = _strongest(home[k], lv.f, there, SHIFT_SEARCH) if there else None
                if back is None or abs(back - here) > SAME_LINE * here:      # not the same line both ways
                    pairs.append(None)
                    continue
                pairs.append((here, there) if home_is_off else (there, here))      # (idle, busy)
            shifts = np.array([pr[1] - pr[0] if pr else 0.0 for pr in pairs])
            least = max(2 * df, 0.01 * float(lv.f[row]))
            moved = shifts[np.abs(shifts) >= least]
            sign = float(np.sign(np.median(moved))) if len(moved) else 0.0
            ok = [k for k in range(rounds) if pairs[k] and sign and shifts[k] * sign >= least]
            if len(ok) < need:
                continue
            f_off = float(np.median([pairs[k][0] for k in ok]))
            f_on = float(np.median([pairs[k][1] for k in ok]))
            found.append((prom, {"from_hz": round(f_off, 1), "to_hz": round(f_on, 1),
                                 "shift_hz": round(f_on - f_off, 1), "rounds_followed": len(ok),
                                 "rounds": rounds}))
    out: list[dict] = []
    for _, s in sorted(found, key=lambda x: -x[0]):
        if any(abs(s["from_hz"] - o["from_hz"]) <= SAME_LINE * o["from_hz"]
               or abs(s["to_hz"] - o["to_hz"]) <= SAME_LINE * o["to_hz"] for o in out):
            continue
        out.append(s)
    return sorted(out[:TOP], key=lambda s: s["from_hz"])


def analysis_band(exp: Experiment, fs: int) -> tuple[float, float]:
    """The rows analysed: the experiment view's band, within what the recording holds."""
    return max(LOWEST_HZ, exp.view.fmin), min(exp.view.fmax, fs / 2)


def analyse(x: np.ndarray, fs: int, phases: list[Phase], exp: Experiment) -> dict:
    """What followed the rhythm in a guided-experiment recording, as a JSON-ready dict with a plain-English
    verdict. Rounds that didn't complete are left out."""
    p = exp.protocol
    if p is None:
        raise ValueError(f"{exp.title} is free play; it has no rhythm to analyse.")
    if p.pattern is not None:                   # a transmitter message run is decoded, not compared by rounds
        return transmitter.analyse(x, fs, phases, exp)
    x = np.asarray(x, np.float32).ravel()
    duration = len(x) / fs
    lo, hi = analysis_band(exp, fs)
    planned = max([p.rounds, *(ph.round for ph in phases)])
    complete = _complete_rounds(phases, p, duration)
    result = {
        "experiment": exp.key, "title": exp.title, "question": exp.question,
        "protocol": {"stimulus": p.stimulus, "on_s": p.on_s, "off_s": p.off_s, "rounds": planned,
                     "baseline_s": p.baseline_s},
        "duration_s": round(duration, 3),
        "rounds_completed": len(complete),
        "phases": [{"kind": ph.kind, "round": ph.round, "start_s": round(ph.start, 3), "end_s": round(ph.end, 3),
                    "task": phase_task(p, ph)} for ph in sorted(phases, key=lambda ph: ph.start)],
        "band_hz": [round(lo, 1), round(hi, 1)],
        "followers": [], "pitch_shifts": [],
    }
    if hi - lo < 1:
        result["verdict"] = f"This recording can't show {format_hz(lo)} and up"
        result["lines"] = [f"Its sample rate ({fs:,} Hz) holds pitches up to {format_hz(fs / 2)} only; this experiment "
                           f"needs a sample rate above {2 * lo:,.0f} Hz."]
        return result
    frame_s = exp.view.window_s if exp.view.analysis == CUSTOM else FRAME_S
    lv = _levels(x, fs, lo, hi, frame_s, 2 if p.track_pitch else 1) if len(complete) >= MIN_ROUNDS else None
    if lv is None or len(lv.f) < 2:
        result["verdict"] = (f"Not enough rounds to tell: {len(complete)} of {planned} completed; at least "
                             f"{MIN_ROUNDS} are needed.")
        result["lines"] = [f"Let a run finish at least {MIN_ROUNDS} rounds ({p.on_label}, then {p.off_label})."]
        return result

    rounds = len(complete)
    need = max(MIN_ROUNDS, math.ceil(FOLLOW_SHARE * rounds - 1e-9))
    on_db = np.array([_db(_late_power(lv, on)) for on, _, _ in complete])
    off_db = np.array([_db(_late_power(lv, off)) for _, off, _ in complete])
    change = on_db - off_db                                     # (rounds, rows): + = louder when on
    sign = np.sign(np.median(change, axis=0))
    followed = (change * sign >= FOLLOW_DB).sum(axis=0)
    follows = (followed >= need) & (sign != 0)
    median = np.median(change, axis=0)

    shifts = _pitch_shifts(lv, on_db, off_db, need) if p.track_pitch else []
    margin = 3 * float(lv.f[1] - lv.f[0])
    explained = [(min(s["from_hz"], s["to_hz"]) * (1 - SAME_LINE) - margin,
                  max(s["from_hz"], s["to_hz"]) * (1 + SAME_LINE) + margin) for s in shifts]
    epochs = [(prev, on) for on, _, prev in complete if prev is not None]

    findings = []
    for rows in _clusters(follows, sign, lv.f):
        peak = int(rows[np.argmax(np.abs(median[rows]))])
        if any(a <= lv.f[peak] <= b for a, b in explained):
            continue
        big = rows[np.abs(median[rows]) >= max(FOLLOW_DB, abs(median[peak]) - NEAR_PEAK_DB)]
        f_lo, f_hi = float(lv.f[big.min()]), float(lv.f[big.max()])
        band = len(big) > BAND_ROWS and f_hi / f_lo > 2 ** BAND_OCTAVES
        if band:
            use = big if len(big) <= 400 else big[np.linspace(0, len(big) - 1, 400).astype(int)]
            trace = _db(lv.power[:, use]).mean(axis=1)
            freq = float(lv.f[peak])
            change_db, times = float(np.median(median[big])), int(np.median(followed[big]))
        else:
            near = np.arange(max(0, peak - 1), min(len(lv.f), peak + 2))
            trace = _db(lv.power[:, near].mean(axis=1, dtype=np.float64))
            loud = on_db if median[peak] > 0 else off_db
            loud_avg = loud.mean(axis=0)
            top = int(near[np.argmax(loud_avg[near])])
            freq = _refine(loud_avg, lv.f, top)
            change_db, times = float(median[peak]), int(followed[peak])
        timing = _timing(lv, trace, epochs)
        f = {"freq_hz": round(freq, 1), "band_hz": [round(f_lo, 1), round(f_hi, 1)],
             "kind": "band" if band else "tone", "change_db": round(change_db, 1),
             "louder_when": "on" if change_db > 0 else "off",
             "rounds_followed": times, "rounds": rounds,
             "delay_s": None if timing is None else round(timing[0], 2),
             "rise_s": None if timing is None else round(timing[1], 2),
             "cause": _cause(timing)}
        findings.append(f)
    findings = sorted(findings, key=lambda f: -abs(f["change_db"]))[:TOP]
    for f in findings:
        f["sentence"] = _follower_sentence(p, f)
    for s in shifts:
        s["sentence"] = _shift_sentence(p, s)
    result["followers"], result["pitch_shifts"] = findings, shifts

    phrase = stimulus_phrase(p)
    lines = [s["sentence"] for s in shifts] + [f["sentence"] for f in findings]
    count = len(lines)
    if not count:
        result["verdict"] = f"Nothing followed {phrase}"
        lines = [f"No pitch changed by {FOLLOW_DB:.0f} dB or more, or moved, in step with {phrase} "
                 f"({rounds} rounds compared)."]
    elif count == 1:
        if shifts:
            subject = f"The {format_hz(shifts[0]['from_hz'])} hum line"
        elif findings[0]["kind"] == "band":
            subject = (f"Everything from {format_hz(findings[0]['band_hz'][0])} to "
                       f"{format_hz(findings[0]['band_hz'][1])}")
        else:
            subject = format_hz(findings[0]["freq_hz"])
        result["verdict"] = f"{subject} followed {phrase}"
    else:
        result["verdict"] = f"{count} sounds followed {phrase}"
    if rounds < planned:
        lines.append(f"{rounds} of {planned} rounds completed; only those were compared.")
    result["lines"] = lines
    return result
