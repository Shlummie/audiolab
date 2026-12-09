"""Gain finder engine: which gain-knob mark gives the cleanest recording without running out of headroom.

At five knob marks (MIN, 1/4, 1/2, 3/4, MAX) the app records the quiet room while the speakers play a quiet 1 kHz
tone. The knob scales the sound and the mic's own noise but not the converter's floor after it, so the tone rises
above the floor about 1 dB per dB of gain until room and mic noise dominate; above that knee more gain only costs
headroom. Levels are re a full-scale sine (it reads 0 dBFS); spectra are dB/Hz, scaled like `dsp`.

`HeadroomMeter` feeds the live headroom readout. `Session` stores a run under paths.RECORDINGS/gain/<YYYY-MM-DD
HH-MM-SS>: one float WAV per mark plus session.json (the loud sample's audio is never saved, only its numbers).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths

POSITIONS = ("min", "1/4", "1/2", "3/4", "max")      # knob marks in order
TONE_HZ = 1000.0
TONE_DB = -40.0
RECORD_S = 10.0
LOUD_S = 5.0
SETTLE_S = 0.5
HEADROOM_LIMIT_DB = 6.0
STOP_IMPROVING_DB = 1.0
HEADROOM_WINDOW_S = 60.0

SLICE_S = 0.1              # analysis slice: 10 Hz bins
TONE_FOUND_DB = 3.0        # the tone counts as found this far above the floor
TONE_EXCLUDE_HZ = 30.0     # tone/harmonic bins left out of the floor: ±this
TONE_SEARCH_HZ = 20.0      # the tone's peak bin is looked for within ±this
TONE_BINS = 2              # bins either side of the peak summed into the tone's power
TONE_TRIM = 4.0            # slices whose tone-lobe power exceeds this times its median are left out (clicks)
LINE_DB = 3.0              # bins this far above a band's median are lines, left out of the floor
CLIP_LEVEL = 0.999         # |sample| at or above this counts as clipped
LOUD_MARGIN_DB = 10.0      # the loud sample is "clearly louder" when it peaks this far above the quiet room
SESSION_VERSION = 1
_SILENT_DB = -200.0

_LABELS = {"min": "MIN", "1/4": "1/4", "1/2": "1/2", "3/4": "3/4", "max": "MAX"}
_FILES = {"min": "min.wav", "1/4": "1-4.wav", "1/2": "1-2.wav", "3/4": "3-4.wav", "max": "max.wav"}


class GainError(ValueError):
    """Plain-English failure (the CLI turns it into LabError)."""


def label(position: str) -> str:
    """Display name of a mark: "MIN", "1/4", "1/2", "3/4", "MAX"."""
    return _LABELS.get(position, str(position))


def _check_position(position: str) -> str:
    if position not in POSITIONS:
        raise GainError(f"Unknown knob mark {position!r}: use one of {', '.join(POSITIONS)}.")
    return position


def _db(power: float) -> float:
    return 10.0 * math.log10(power) if power > 0 else _SILENT_DB


def _dbfs(peak: float) -> float:
    return 20.0 * math.log10(peak) if peak > 0 else _SILENT_DB


def _r(v, nd: int = 2):
    return None if v is None else round(float(v), nd)


def _mono(x) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim == 2:
        a = a[:, 0]
    return a.reshape(-1)


# ---------------------------------------------------------------------------------------------- measurement


@dataclass
class PositionResult:
    position: str
    fs: int
    seconds: float
    tone_found: bool
    tone_dbfs: float | None              # tone level, 0 dBFS = full-scale sine
    tone_db_per_hz: float | None         # the tone line's peak in the analysis (dB/Hz re a full-scale sine)
    floor_hz: np.ndarray                 # 1/3-octave band centres
    floor_db: np.ndarray                 # noise floor per band, dB/Hz re a full-scale sine (median-based, robust)
    floor_at_tone_db: float              # floor within ±1/3 octave of the tone, tone (and harmonic) bins left out
    tone_above_floor_db: float | None
    peak_dbfs: float                     # loudest sample peak, 20*log10(max|x|)
    clipped: bool

    def to_dict(self) -> dict:
        """JSON-friendly (lists, rounded)."""
        return {"position": self.position, "label": label(self.position), "fs": int(self.fs),
                "seconds": _r(self.seconds, 3), "tone_found": bool(self.tone_found),
                "tone_dbfs": _r(self.tone_dbfs), "tone_db_per_hz": _r(self.tone_db_per_hz),
                "tone_above_floor_db": _r(self.tone_above_floor_db), "floor_at_tone_db": _r(self.floor_at_tone_db),
                "peak_dbfs": _r(self.peak_dbfs), "clipped": bool(self.clipped),
                "floor_hz": [round(float(f), 1) for f in self.floor_hz],
                "floor_db": [round(float(v), 2) for v in self.floor_db]}

    @classmethod
    def from_dict(cls, d: dict) -> PositionResult:
        return cls(position=d["position"], fs=int(d["fs"]), seconds=float(d["seconds"]),
                   tone_found=bool(d["tone_found"]), tone_dbfs=d.get("tone_dbfs"),
                   tone_db_per_hz=d.get("tone_db_per_hz"), floor_hz=np.asarray(d.get("floor_hz", []), float),
                   floor_db=np.asarray(d.get("floor_db", []), float), floor_at_tone_db=float(d["floor_at_tone_db"]),
                   tone_above_floor_db=d.get("tone_above_floor_db"), peak_dbfs=float(d["peak_dbfs"]),
                   clipped=bool(d["clipped"]))


def third_octave_bands(fs: int, slice_s: float = SLICE_S) -> list[tuple[float, float, float]]:
    """(centre, low edge, high edge) in Hz of the 1/3-octave bands measured at this rate: centres 1000*2^(k/3) from
    about 20 Hz, upper edge at or below half the rate, at least one analysis bin inside."""
    df = 1.0 / (round(slice_s * fs) / fs)
    out = []
    for k in range(-17, 15):
        c = 1000.0 * 2.0 ** (k / 3.0)
        lo, hi = c * 2.0 ** (-1 / 6), c * 2.0 ** (1 / 6)
        if hi > fs / 2:
            break
        if math.ceil(lo / df) * df < hi:
            out.append((c, lo, hi))
    return out


def _spectra(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(bin freqs, power per slice and bin in dB/Hz-linear units re a full-scale sine, bin width, noise bandwidth)."""
    n = int(round(SLICE_S * fs))
    if x.size < 2 * n:
        raise GainError(f"The recording is too short to measure ({x.size / fs:.2f} s; it needs at least "
                        f"{2 * SLICE_S:.1f} s).")
    w = np.hanning(n)
    frames = np.lib.stride_tricks.sliding_window_view(x - x.mean(), n)[::n // 2]
    spec = np.fft.rfft(frames * w, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2) * (4.0 / (fs * float(np.sum(w ** 2))))
    enbw = fs * float(np.sum(w ** 2)) / float(np.sum(w)) ** 2
    return np.fft.rfftfreq(n, 1.0 / fs), power, fs / n, enbw


def _robust_median(values: np.ndarray, usable: np.ndarray) -> float:
    """Median of `values[usable]` with steady lines left out: bins more than LINE_DB above that median, and one bin
    either side of each, don't count (when nothing would remain, the plain median is kept)."""
    if not usable.any():
        usable = np.ones(values.size, bool)
    m = float(np.median(values[usable]))
    hot = values > m * 10 ** (LINE_DB / 10)
    if hot.any():
        spread = hot.copy()
        spread[1:] |= hot[:-1]
        spread[:-1] |= hot[1:]
        keep = usable & ~spread
        if keep.any():
            m = float(np.median(values[keep]))
    return m


def _not_tone(freqs: np.ndarray, tone_hz: float, fs: int) -> np.ndarray:
    ok = np.ones(freqs.size, bool)
    if tone_hz and tone_hz > 0:
        for h in range(1, int((fs / 2) // tone_hz) + 1):
            ok &= np.abs(freqs - h * tone_hz) > TONE_EXCLUDE_HZ
    return ok


def measure_position(x, fs, position: str, tone_hz: float = TONE_HZ) -> PositionResult:
    """Measure one quiet-room-plus-tone recording (mono float samples, full scale = ±1).

    - Hann slices of SLICE_S (10 Hz bins at any rate that is a multiple of 10 Hz, so 1 kHz sits on a bin), half
      overlap, mean removed; power |X|^2 * 4 / (fs * sum(w^2)), i.e. dB/Hz re a full-scale sine (white noise of RMS
      L dBFS reads L + 10*log10(2/fs)).
    - Floor per bin = its median power over time / ln 2 (the median of noise power is ln 2 times its mean): unbiased
      for noise, yet a cough, click or typing covering under half the slices doesn't raise it. Per 1/3-octave band,
      and within ±1/3 octave of the tone for `floor_at_tone_db`: the median of those, without the tone's and its
      harmonics' bins or steady lines (`_robust_median`).
    - Tone: the strongest bin within TONE_SEARCH_HZ plus TONE_BINS either side (the main lobe), its power per slice
      averaged without slices over TONE_TRIM times the median, minus the floor, times the bin width. Summing the lobe
      makes it independent of where the tone falls between bins; a mean (not a median) stays unbiased near the
      floor. `tone_db_per_hz` = that minus 10*log10(the window's noise bandwidth, 15 Hz) = the line's peak when it
      sits on a bin. The tone is found when it stands TONE_FOUND_DB above the floor."""
    fs = int(fs)
    x = _mono(x).astype(np.float64)
    freqs, power, df, enbw = _spectra(x, fs)
    floor_bins = np.median(power, axis=0) / math.log(2.0)
    med = floor_bins * math.log(2.0)
    usable = _not_tone(freqs, tone_hz, fs)

    centres, levels = [], []
    for c, lo, hi in third_octave_bands(fs):
        sel = slice(int(math.ceil(lo / df)), int(math.ceil(hi / df)))
        if sel.start >= sel.stop or sel.start < 1:
            continue
        centres.append(c)
        levels.append(_db(_robust_median(floor_bins[sel], usable[sel])))

    t0, t1 = int(math.ceil(tone_hz * 2 ** (-1 / 3) / df)), int(math.floor(tone_hz * 2 ** (1 / 3) / df)) + 1
    floor_t = _robust_median(floor_bins[t0:t1], usable[t0:t1])
    floor_at_tone_db = _db(floor_t)

    k = int(round(tone_hz / df))
    reach = max(1, int(round(TONE_SEARCH_HZ / df)))
    lo_k, hi_k = max(1, k - reach), min(med.size - 1, k + reach + 1)
    kp = lo_k + int(np.argmax(med[lo_k:hi_k]))
    k0, k1 = max(1, kp - TONE_BINS), min(med.size, kp + TONE_BINS + 1)
    lobe = np.sum(power[:, k0:k1], axis=1)                      # the main lobe's power per slice
    steady = lobe[lobe <= TONE_TRIM * np.median(lobe)]          # slices hit by a cough/click left out
    tone_power = max(0.0, float(np.mean(steady)) - (k1 - k0) * floor_t) * df
    tone_db_per_hz = _db(tone_power) - 10 * math.log10(enbw)
    above = tone_db_per_hz - floor_at_tone_db
    found = tone_power > 0 and above >= TONE_FOUND_DB

    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return PositionResult(
        position=position, fs=fs, seconds=x.size / fs, tone_found=bool(found),
        tone_dbfs=_db(tone_power) if found else None, tone_db_per_hz=tone_db_per_hz if found else None,
        floor_hz=np.asarray(centres, float), floor_db=np.asarray(levels, float), floor_at_tone_db=floor_at_tone_db,
        tone_above_floor_db=above if found else None, peak_dbfs=_dbfs(peak), clipped=bool(peak >= CLIP_LEVEL))


def _louder_than(peak: float, ref: float, margin: float, what: str) -> dict:
    """{"loud_enough", "note"}: the loud sample (peaking at `peak` dBFS) is clearly louder when it peaks `margin` dB
    or more above `ref` (described by `what`)."""
    enough = peak - ref >= margin
    if enough:
        note = f"Loud sounds peaked at {peak:.1f} dBFS, {peak - ref:.1f} dB above {what}."
    else:
        note = (f"The loud-sounds sample peaked at {peak:.1f} dBFS, only {peak - ref:.1f} dB above {what}: it wasn't "
                f"clearly louder, so headroom can't be checked from it.")
    return {"loud_enough": bool(enough), "note": note}


def _louder_than_room(peak: float, quiet: PositionResult) -> dict:
    return _louder_than(peak, quiet.peak_dbfs, LOUD_MARGIN_DB,
                        f"the quiet room's loudest peak ({quiet.peak_dbfs:.1f} dBFS)")


def measure_loud(x, fs, quiet: PositionResult | None = None) -> dict:
    """The loud-sounds sample's numbers: {"peak_dbfs", "rms_dbfs" (re a full-scale sine), "seconds", "loud_enough",
    "note"}. loud_enough = clearly louder than the quiet room: it peaks LOUD_MARGIN_DB above the quiet recording at
    the same mark (`quiet`), or without one 20 dB above the sample's own quietest tenth (0.1 s blocks)."""
    fs = int(fs)
    x = _mono(x).astype(np.float64)
    if x.size == 0:
        raise GainError("The loud-sounds sample is empty.")
    peak = _dbfs(float(np.max(np.abs(x))))
    rms = _db(float(np.mean(x ** 2)) * 2.0)
    if quiet is not None:
        judged = _louder_than_room(peak, quiet)
    else:
        n = max(1, int(round(SLICE_S * fs)))
        blocks = x[: x.size // n * n].reshape(-1, n) if x.size >= n else x.reshape(1, -1)
        ref = _db(float(np.percentile(np.mean(blocks ** 2, axis=1), 10)) * 2.0)
        judged = _louder_than(peak, ref, 20.0, f"the sample's own quiet moments ({ref:.1f} dBFS)")
    return {"peak_dbfs": round(peak, 2), "rms_dbfs": round(rms, 2), "seconds": round(x.size / fs, 3), **judged}


# ---------------------------------------------------------------------------------------------- analysis


@dataclass
class GainResult:
    positions: list[PositionResult]      # in POSITIONS order, only the marks measured
    gain_db: dict[str, float | None]     # knob gain re the reference mark (the lowest where the tone was found)
    reference: str | None
    loud: dict | None
    loud_at: str | None
    predicted_loud_peak_dbfs: dict[str, float | None]
    best: str | None                     # where tone-above-floor stops improving (ignoring headroom)
    recommended: str | None
    headroom_checked: bool
    verdict: str                         # one plain-English sentence, e.g. "Set the knob to 1/2."
    lines: list[str]                     # plain-English explanation (numbers in dB / dBFS)
    notes: list[str]                     # warnings
    headroom_cost_db: float | None = None   # tone-above-floor given up by stepping down from `best` for headroom

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "recommended": self.recommended,
                "recommended_label": label(self.recommended) if self.recommended else None, "best": self.best,
                "headroom_checked": bool(self.headroom_checked), "headroom_cost_db": _r(self.headroom_cost_db),
                "headroom_limit_dbfs": -HEADROOM_LIMIT_DB, "stop_improving_db": STOP_IMPROVING_DB,
                "reference": self.reference, "gain_db": {k: _r(v) for k, v in self.gain_db.items()},
                "predicted_loud_peak_dbfs": {k: _r(v) for k, v in self.predicted_loud_peak_dbfs.items()},
                "loud": self.loud, "loud_at": self.loud_at, "lines": list(self.lines), "notes": list(self.notes),
                "positions": [p.to_dict() for p in self.positions]}


def _plateau(marks: list[str], above: dict[str, float]) -> str | None:
    """The lowest mark from which no higher mark improves tone-above-floor by STOP_IMPROVING_DB or more."""
    for i, m in enumerate(marks):
        if all(above[h] - above[m] < STOP_IMPROVING_DB for h in marks[i + 1:]):
            return m
    return None


def analyse(positions: list[PositionResult], loud: dict | None = None, loud_at: str | None = "min") -> GainResult:
    """Gains, where tone-above-floor stops improving, predicted loud peaks and the recommended mark, with a
    plain-English verdict, explanation lines and warnings.

    Gain at a mark = its tone level minus the reference mark's (the lowest where the tone was found). `best` =
    `_plateau` of the unclipped marks. The loud sample is scaled to every mark by the gain steps; if it would peak
    above -HEADROOM_LIMIT_DB dBFS at `best`, the recommendation steps down to the highest lower mark that keeps it at
    or below (else the lowest unclipped mark, with a warning). Clipped marks are never recommended."""
    by = {p.position: p for p in positions if p.position in POSITIONS}
    order = [m for m in POSITIONS if m in by]
    ps = [by[m] for m in order]
    notes: list[str] = []
    lines: list[str] = []
    limit = -HEADROOM_LIMIT_DB
    missing = [m for m in POSITIONS if m not in by]
    if missing:
        notes.append(f"Only {len(order)} of {len(POSITIONS)} marks were measured (missing: "
                     f"{', '.join(label(m) for m in missing)}), so the recommendation covers only those.")

    found = [m for m in order if by[m].tone_found and by[m].tone_dbfs is not None]
    reference = found[0] if found else None
    gain = {m: (by[m].tone_dbfs - by[reference].tone_dbfs) if m in found else None for m in order}
    for m in order:
        if m not in found:
            notes.append(f"The test tone wasn't found at {label(m)} (it stood less than {TONE_FOUND_DB:g} dB above the "
                         f"floor), so that mark's gain and tone-above-floor are unknown.")
    if reference and reference != order[0]:
        notes.append(f"Gains are measured from {label(reference)}, the lowest mark where the tone was found.")
    for m in order:
        if by[m].clipped:
            notes.append(f"The quiet recording at {label(m)} clipped (reached full scale), so {label(m)} isn't "
                         f"recommended.")
    if len(found) >= 2 and found[-1] == "max" and reference is not None:
        span = gain["max"]
        if span < 3.0:
            notes.append(f"The knob barely changes the level (only {span:.1f} dB from {label(reference)} to MAX): "
                         f"is the right microphone selected, or is automatic gain control on?")
    for a, b in zip(found, found[1:]):
        if gain[b] < gain[a] - 0.5:
            notes.append(f"The level didn't rise from {label(a)} to {label(b)} (it fell {gain[a] - gain[b]:.1f} dB): "
                         f"was the knob turned the other way, or did the speaker volume change?")

    # loud sounds: measured at one mark, scaled to the others by the gain steps
    predicted: dict[str, float | None] = {m: None for m in order}
    loud_ok = False
    if loud is not None and loud_at in by and loud.get("peak_dbfs") is not None:
        # judged again against the quiet room as measured now (that mark may have been redone since)
        loud = {**loud, **_louder_than_room(float(loud["peak_dbfs"]), by[loud_at])}
    if loud is None:
        notes.append("The loud-sounds sample was skipped, so headroom wasn't checked: watch the headroom readout "
                     "while you type and talk.")
    elif not loud.get("loud_enough", False):
        notes.append("The loud-sounds sample wasn't clearly louder than the quiet room, so headroom wasn't checked: "
                     "watch the headroom readout while you type and talk.")
    elif loud_at not in gain or gain.get(loud_at) is None:
        notes.append(f"The loud-sounds sample can't be scaled to the other marks because the tone wasn't measured at "
                     f"{label(loud_at) if loud_at else 'its mark'}, so headroom wasn't checked: watch the headroom "
                     f"readout.")
    else:
        loud_ok = True
        for m in order:
            if gain[m] is not None:
                predicted[m] = float(loud["peak_dbfs"]) + gain[m] - gain[loud_at]

    for m in order:
        p = by[m]
        bits = [f"{label(m)}:"]
        if p.tone_found:
            bits.append(f"tone {p.tone_above_floor_db:.1f} dB above the floor, gain {gain[m]:+.1f} dB,")
        else:
            bits.append("tone not found,")
        bits.append(f"floor at {TONE_HZ / 1000:g} kHz {p.floor_at_tone_db:.1f} dB/Hz, loudest peak {p.peak_dbfs:.1f} "
                    f"dBFS" + (" (clipped)" if p.clipped else ""))
        if predicted[m] is not None:
            bits[-1] += f", loud sounds would peak at {predicted[m]:.1f} dBFS" + (
                " (they'd clip)" if predicted[m] >= 0 else "")
        lines.append(" ".join(bits) + ".")

    above = {m: float(by[m].tone_above_floor_db) for m in found if not by[m].clipped}
    candidates = [m for m in order if m in above]
    best = _plateau(candidates, above)
    recommended, cost, headroom_checked = best, None, False
    if best is None:
        verdict = ("No recommendation: the test tone wasn't heard cleanly at any mark. Check that the speakers are on "
                   "and unmuted and the right microphone is selected, then run it again.")
    else:
        higher = [h for h in candidates if candidates.index(h) > candidates.index(best)]
        if higher:
            gainmore = max(above[h] - above[best] for h in higher)
            more = ("add nothing" if round(gainmore, 1) <= 0 else
                    f"add at most {gainmore:.1f} dB (less than {STOP_IMPROVING_DB:g} dB)")
            lines.append(f"Tone-above-floor stops improving at {label(best)} ({above[best]:.1f} dB): higher marks "
                         f"{more}, and only cost headroom.")
        elif len(candidates) > 1:
            lines.append(f"Tone-above-floor keeps improving up to {label(best)} ({above[best]:.1f} dB), the highest "
                         f"usable mark.")
        # still improving at the highest mark measured, with the marks above it never measured
        open_top = best == order[-1] and best != POSITIONS[-1]
        verdict = f"Set the knob to {label(best)}."
        if loud_ok and predicted.get(best) is not None:
            headroom_checked = True
            if predicted[best] <= limit:
                lines.append(f"At {label(best)} loud sounds would peak at {predicted[best]:.1f} dBFS, at or below the "
                             f"{limit:g} dBFS limit.")
                if open_top:     # a higher mark might clip them: say how much room is left, not "at least"
                    verdict = (f"Set the knob to {label(best)} (higher marks weren't measured; loud sounds already "
                               f"peak at {predicted[best]:.1f} dBFS there, {limit - predicted[best]:.1f} dB under the "
                               f"{limit:g} dBFS limit).")
            else:
                lower = [m for m in order[:order.index(best)] if not by[m].clipped and predicted[m] is not None]
                fits = [m for m in lower if predicted[m] <= limit]
                if fits:
                    recommended = fits[-1]
                    lines.append(f"At {label(best)} loud sounds would peak at {predicted[best]:.1f} dBFS, above the "
                                 f"{limit:g} dBFS limit, so the recommendation steps down to {label(recommended)}, "
                                 f"where they'd peak at {predicted[recommended]:.1f} dBFS.")
                    if recommended in above:
                        cost = above[best] - above[recommended]
                        lines.append(f"That costs {cost:.1f} dB of tone-above-floor ({above[recommended]:.1f} dB "
                                     f"instead of {above[best]:.1f} dB at {label(best)}).")
                    else:
                        lines.append(f"The tone wasn't measured at {label(recommended)}, so the cost in "
                                     f"tone-above-floor is unknown.")
                    verdict = (f"Set the knob to {label(recommended)} ({label(best)} would let loud sounds peak above "
                               f"{limit:g} dBFS).")
                else:
                    unclipped = [m for m in order if not by[m].clipped]
                    recommended = unclipped[0] if unclipped else None
                    worst = predicted.get(recommended) if recommended else None
                    at = f" (about {worst:.1f} dBFS)" if worst is not None else ""
                    notes.append(f"Loud sounds would peak above {limit:g} dBFS even at {label(recommended)}{at}: move "
                                 f"the mic further away from where you type and talk, or keep loud sounds quieter.")
                    if recommended is not None and recommended in above:
                        cost = above[best] - above[recommended]
                    verdict = (f"Set the knob to {label(recommended)}, and move the mic further away or keep loud "
                               f"sounds quieter: even there they'd peak above {limit:g} dBFS.")
        else:
            caveats = ["higher marks weren't measured"] if open_top else []
            caveats.append("headroom not checked: watch the headroom readout")
            verdict = f"Set the knob to {'at least ' if open_top else ''}{label(best)} ({'; '.join(caveats)})."
            lines.append("Headroom wasn't checked; the live headroom readout shows how far the loudest peak of the "
                         f"last minute sits below 0 dBFS (keep it above {HEADROOM_LIMIT_DB:g} dB).")
    return GainResult(positions=ps, gain_db=gain, reference=reference, loud=loud, loud_at=loud_at if loud else None,
                      predicted_loud_peak_dbfs=predicted, best=best, recommended=recommended,
                      headroom_checked=headroom_checked, verdict=verdict, lines=lines, notes=notes,
                      headroom_cost_db=cost)


# ---------------------------------------------------------------------------------------------- headroom


class HeadroomMeter:
    """Engine sink: the loudest sample peak over the last `window_s` seconds of audio.

    Peaks are binned per second of samples (pauses in wall time don't count); the window is the current partial
    second plus the ceil(window_s) - 1 seconds before it. Readers are safe from any thread (a short lock)."""

    def __init__(self, fs: int, window_s: float = HEADROOM_WINDOW_S):
        self.window_s = float(window_s)
        self._lock = threading.Lock()
        self.reset(fs)

    def reset(self, fs: int) -> None:
        with self._lock:
            self.fs = int(fs)
            self._bins = [0.0] * max(1, int(math.ceil(self.window_s)))
            self._i = 0                  # current bin
            self._filled = 0             # samples in the current bin
            self._any = False

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x)
        n = x.shape[0] if x.ndim else 0
        if n == 0:
            return
        start = 0
        with self._lock:
            while start < n:
                take = min(n - start, self.fs - self._filled)
                peak = float(np.max(np.abs(x[start:start + take])))
                if peak > self._bins[self._i]:
                    self._bins[self._i] = peak
                self._filled += take
                start += take
                if self._filled >= self.fs:
                    self._i = (self._i + 1) % len(self._bins)
                    self._bins[self._i] = 0.0
                    self._filled = 0
            self._any = True

    def _peak(self) -> float | None:
        with self._lock:
            return max(self._bins) if self._any else None

    def peak_dbfs(self) -> float | None:
        """The loudest sample peak in the window in dBFS; None before any audio."""
        p = self._peak()
        return None if p is None else _dbfs(p)

    def headroom_db(self) -> float | None:
        """How far that peak sits below 0 dBFS (0.0 when clipped); None before any audio."""
        p = self._peak()
        if p is None:
            return None
        return 0.0 if p >= CLIP_LEVEL else -_dbfs(p)

    @property
    def clipped(self) -> bool:
        """A sample reached full scale within the window."""
        p = self._peak()
        return p is not None and p >= CLIP_LEVEL


# ---------------------------------------------------------------------------------------------- sessions


def folder() -> Path:
    """Where gain-finder sessions live: paths.RECORDINGS / "gain" (looked up at call time)."""
    return paths.RECORDINGS / "gain"


def sessions() -> list[Path]:
    """Saved session folders (those with a session.json), newest first."""
    root = folder()
    if not root.is_dir():
        return []
    return sorted((d for d in root.iterdir() if (d / "session.json").is_file()), key=lambda d: d.name, reverse=True)


def describe(path: Path) -> dict:
    """A short listing entry for one session folder: name, folder, created, marks, recommended, verdict."""
    path = Path(path)
    try:
        d = json.loads((path / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    result = d.get("result") or {}
    return {"name": path.name, "folder": str(path), "created": d.get("created"),
            "marks": [m for m in POSITIONS if m in d.get("positions", {})], "tone_db": d.get("tone_db"),
            "recommended": result.get("recommended"), "verdict": result.get("verdict")}


def find_session(name: str) -> Path:
    """A session folder from its path, its name under recordings/gain, part of its name, or "latest"."""
    p = Path(str(name))
    if (p / "session.json").is_file():
        return p
    if p.name == "session.json" and p.is_file():
        return p.parent
    root = folder()
    if (root / str(name) / "session.json").is_file():
        return root / str(name)
    found = sessions()
    if str(name) == "latest":
        if found:
            return found[0]
        raise GainError(f"There are no gain-finder sessions yet (they go in {root}); run the Gain finder in the app.")
    hits = [s for s in found if str(name).lower() in s.name.lower()]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise GainError(f"More than one gain-finder session matches {name!r}: " + ", ".join(h.name for h in hits[:6]))
    raise GainError(f"No gain-finder session called {name!r} (they're in {root}).")


class Session:
    """One gain-finder run: a folder with one float WAV per mark (the quiet room + tone recordings) and session.json
    (tone level, rate, device, each mark's numbers, the loud-sounds sample's numbers, the result). The folder is
    created on the first save; a redone mark replaces that mark's WAV; nothing else is ever deleted."""

    def __init__(self, path: Path, tone_db: float, fs: int, device: str, created: str):
        self.path = Path(path)
        self.tone_db, self.fs, self.device, self.created = float(tone_db), int(fs), str(device or ""), created
        self.tone_hz = TONE_HZ
        self.positions: dict[str, PositionResult] = {}
        self.loud: dict | None = None
        self.loud_at: str | None = None
        self.result: GainResult | None = None
        self.notes: list[str] = []      # problems found while loading, added to the result's warnings

    @classmethod
    def new(cls, tone_db: float, fs: int, device: str = "", root: Path | None = None) -> Session:
        """A new session (nothing is written until the first mark, loud sample or save)."""
        root = Path(root) if root is not None else folder()
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H-%M-%S")
        path, n = root / stamp, 2
        while path.exists():
            path, n = root / f"{stamp} ({n})", n + 1
        return cls(path, tone_db, fs, device, dt.datetime.now().isoformat(timespec="seconds"))

    @classmethod
    def load(cls, spec: str | Path) -> Session:
        """Reopen a saved session and re-measure its marks from the WAVs (stored numbers when a WAV is missing or
        can't be read)."""
        import soundfile as sf
        path = find_session(str(spec))
        try:
            d = json.loads((path / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise GainError(f"Couldn't read {path / 'session.json'}: {e}") from e
        s = cls(path, d.get("tone_db", TONE_DB), d.get("fs", 48000), d.get("device", ""), d.get("created", ""))
        s.tone_hz = float(d.get("tone_hz", TONE_HZ))
        for m in POSITIONS:
            entry = d.get("positions", {}).get(m)
            if not entry:
                continue
            wav = path / entry.get("file", _FILES[m])
            measured = None
            if wav.is_file():
                try:
                    x, fs = sf.read(str(wav), dtype="float32", always_2d=True)
                    measured = measure_position(x[:, 0], fs, m, s.tone_hz)
                except (GainError, RuntimeError, OSError) as e:   # LibsndfileError is a RuntimeError
                    use = "its saved numbers are used" if entry.get("measured") else "that mark is left out"
                    s.notes.append(f"Couldn't measure {wav.name} again ({e}), so {use}.")
            if measured is None and entry.get("measured"):
                measured = PositionResult.from_dict(entry["measured"])
            if measured is not None:
                s.positions[m] = measured
        s.loud, s.loud_at = d.get("loud"), d.get("loud_at")
        return s

    @property
    def name(self) -> str:
        return self.path.name

    def add_position(self, position: str, x) -> PositionResult:
        """Store one mark's quiet-room + tone recording (float32 mono WAV; a redo replaces it), measure it, save."""
        from .audio_io import write_wav
        position = _check_position(position)
        x = np.ascontiguousarray(_mono(x), dtype=np.float32)
        self.path.mkdir(parents=True, exist_ok=True)
        write_wav(self.path / _FILES[position], x, self.fs)
        result = measure_position(x, self.fs, position, self.tone_hz)
        self.positions[position] = result
        self.result = None
        self.save()
        return result

    def set_loud(self, loud: dict | None, at: str | None = "min") -> None:
        """The loud-sounds sample's numbers (from measure_loud; None = skipped) and the mark it was recorded at."""
        self.loud = dict(loud) if loud else None
        self.loud_at = _check_position(at) if (loud and at) else None
        self.result = None
        self.save()

    def analyse(self) -> GainResult:
        """Analyse the marks measured so far (keeps it as .result; call save() to store it)."""
        self.result = analyse([self.positions[m] for m in POSITIONS if m in self.positions], self.loud,
                              self.loud_at or "min")
        self.result.notes[:0] = self.notes
        if self.result.loud is not None:     # re-judged against the marks as measured now: save that, not the old one
            self.loud = dict(self.result.loud)
        return self.result

    def save(self) -> None:
        d = {"version": SESSION_VERSION, "created": self.created, "fs": self.fs, "tone_db": self.tone_db,
             "tone_hz": self.tone_hz, "device": self.device,
             "positions": {m: {"file": _FILES[m], "measured": p.to_dict()} for m, p in self.positions.items()},
             "loud": self.loud, "loud_at": self.loud_at,
             "result": self.result.to_dict() if self.result is not None else None}
        self.path.mkdir(parents=True, exist_ok=True)
        tmp = self.path / "session.json.tmp"
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path / "session.json")


# ---------------------------------------------------------------------------------------------- simulation

_ROOM_LOW_HZ = 20.0        # simulated room noise has nothing below this
_HUM_HZ = 59.97            # mains a little off 60 Hz, like the real grid (so lines fall between bins)


def _room_shape(f: np.ndarray, slope_db_per_oct: float) -> np.ndarray:
    f = np.asarray(f, float)
    out = np.zeros_like(f)
    on = f >= _ROOM_LOW_HZ
    out[on] = 10.0 ** (slope_db_per_oct * np.log2(f[on] / 1000.0) / 10.0)
    return out


def _room_norm(n: int, fs: int, slope_db_per_oct: float) -> float:
    """Mean of the room shape over the two-sided spectrum of an n-sample signal (so the shaped noise has unit power)."""
    shape = _room_shape(np.fft.rfftfreq(n, 1.0 / fs), slope_db_per_oct)
    weights = np.full(shape.size, 2.0)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    return float(np.sum(shape * weights) / n)


def simulated_floor_db(freqs, gain_db: float, fs: int = 48000, seconds: float = RECORD_S, *, room_dbfs,
                       room_slope_db_per_oct=-3.0, self_noise_dbfs, adc_noise_dbfs, **_ignored) -> np.ndarray:
    """The analytic noise PSD (dB/Hz re a full-scale sine) of `simulate_recording` at these frequencies."""
    n = int(round(seconds * fs))
    g = 10 ** (gain_db / 10)
    room = 2 * 10 ** (room_dbfs / 10) * _room_shape(freqs, room_slope_db_per_oct) / (
        _room_norm(n, fs, room_slope_db_per_oct) * fs)
    mic = 2 * 10 ** (self_noise_dbfs / 10) / fs
    adc = 2 * 10 ** (adc_noise_dbfs / 10) / fs
    return 10 * np.log10(g * (room + mic) + adc)


def _white(rng: np.random.Generator, n: int, dbfs: float) -> np.ndarray:
    return rng.standard_normal(n) * math.sqrt(10 ** (dbfs / 10) / 2)


def _pre_gain_noise(rng: np.random.Generator, n: int, fs: int, room_dbfs: float, slope: float,
                    self_noise_dbfs: float) -> np.ndarray:
    spec = np.fft.rfft(_white(rng, n, room_dbfs))
    spec *= np.sqrt(_room_shape(np.fft.rfftfreq(n, 1.0 / fs), slope) / _room_norm(n, fs, slope))
    return np.fft.irfft(spec, n) + _white(rng, n, self_noise_dbfs)


def _hum(rng: np.random.Generator, n: int, fs: int, hum_dbfs: float) -> np.ndarray:
    """A buzz: the 60 Hz line at hum_dbfs and its harmonics (up to the 20th) falling as 1/k."""
    t = np.arange(n) / fs
    x = np.zeros(n)
    for k in range(1, 21):
        if k * _HUM_HZ < fs / 2:
            x += 10 ** ((hum_dbfs - 20 * math.log10(k)) / 20) * np.sin(2 * np.pi * k * _HUM_HZ * t
                                                                       + rng.uniform(0, 2 * np.pi))
    return x


def _transient(rng: np.random.Generator, n: int, fs: int, spec: dict) -> np.ndarray:
    """A cough (a smooth noise burst) or clicks (short decaying noise bursts every 25 ms) at spec["at_s"] for
    spec["seconds"] with RMS spec["dbfs"] (re a full-scale sine) over that time."""
    a = int(round(float(spec.get("at_s", 1.0)) * fs))
    m = max(1, min(n - a, int(round(float(spec.get("seconds", 0.3)) * fs))))
    burst = rng.standard_normal(m)
    if spec.get("kind", "cough") == "click":
        env = np.zeros(m)
        decay = np.exp(-np.arange(int(0.004 * fs)) / (0.001 * fs))
        for s in range(0, m, int(0.025 * fs)):
            e = min(m, s + decay.size)
            env[s:e] = decay[:e - s]
    else:
        edge = min(m // 2, int(0.02 * fs))
        env = np.ones(m)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge, endpoint=False))
        env[:edge], env[m - edge:] = ramp, ramp[::-1]
    burst *= env
    burst *= 10 ** (float(spec["dbfs"]) / 20) / math.sqrt(2) / max(1e-12, math.sqrt(float(np.mean(burst ** 2))))
    out = np.zeros(n)
    out[a:a + m] = burst
    return out


def simulate_recording(gain_db, seconds, fs=48000, *, room_dbfs, room_slope_db_per_oct=-3.0, self_noise_dbfs,
                       adc_noise_dbfs, tone_dbfs, tone_hz=TONE_HZ, hum_dbfs=None, transient=None,
                       seed=0) -> np.ndarray:
    """A synthetic quiet-room recording at one knob gain (float32, deterministic by seed):
    x = 10**(gain_db/20) * (room + mic self-noise + tone [+ hum] [+ transient]) + converter noise, clipped to ±1.
    Levels are at gain 0 dB, RMS re a full-scale sine: room_dbfs = broadband room noise (none below 20 Hz, its
    spectrum falling room_slope_db_per_oct per octave), self_noise_dbfs = white pre-gain noise, adc_noise_dbfs =
    white post-gain noise; tone_dbfs = sine level (None = no tone); hum_dbfs = the 60 Hz hum line (with harmonics
    falling as 1/k); transient = {"at_s", "seconds", "dbfs", "kind": "cough"|"click"}."""
    fs = int(fs)
    n = int(round(seconds * fs))
    rng = np.random.default_rng(seed)
    x = _pre_gain_noise(rng, n, fs, room_dbfs, room_slope_db_per_oct, self_noise_dbfs)
    adc = _white(rng, n, adc_noise_dbfs)           # every noise drawn first: adding a tone, hum or transient
    if tone_dbfs is not None:                      # leaves the same seed's noise unchanged
        x += 10 ** (tone_dbfs / 20) * np.sin(2 * np.pi * tone_hz * np.arange(n) / fs + rng.uniform(0, 2 * np.pi))
    if hum_dbfs is not None:
        x += _hum(rng, n, fs, hum_dbfs)
    if transient:
        x += _transient(rng, n, fs, transient)
    x = 10 ** (gain_db / 20) * x + adc
    return np.clip(x, -1.0, 1.0).astype(np.float32)


_LOUD_NOISE = {"room_dbfs": -95.0, "room_slope_db_per_oct": -3.0, "self_noise_dbfs": -105.0,
               "adc_noise_dbfs": -100.0, "hum_dbfs": None}


def simulate_loud(gain_db, seconds, fs=48000, *, peak_dbfs, seed=0, **noise) -> np.ndarray:
    """A synthetic loud-sounds sample at one knob gain: speech-like voiced syllables plus typing clicks whose loudest
    sample at gain 0 is peak_dbfs, plus the same noises as simulate_recording (keywords room_dbfs,
    room_slope_db_per_oct, self_noise_dbfs, adc_noise_dbfs, hum_dbfs), scaled and clipped the same way."""
    fs = int(fs)
    n = int(round(seconds * fs))
    opts = {**_LOUD_NOISE, **{k: v for k, v in noise.items() if k in _LOUD_NOISE}}
    rng = np.random.default_rng(seed)
    sound = np.zeros(n)
    t = 0.05
    while t < seconds - 0.1:                                    # syllables: a gliding voice with harmonics
        dur = float(rng.uniform(0.12, 0.35))
        a, m = int(t * fs), int(min(dur, seconds - t) * fs)
        f0 = float(rng.uniform(100, 220)) * np.linspace(1.0, float(rng.uniform(0.85, 1.15)), m)
        phase = 2 * np.pi * np.cumsum(f0) / fs
        voice = sum(np.sin(k * phase) / k * (1.6 if 400 < k * f0[0] < 900 else 1.0)
                    for k in range(1, 30) if k * f0.max() < min(4000, fs / 2))
        sound[a:a + m] += voice * np.sin(np.linspace(0, np.pi, m)) ** 2 * float(rng.uniform(0.4, 1.0))
        t += dur + float(rng.uniform(0.05, 0.25))
    decay = np.exp(-np.arange(int(0.005 * fs)) / (0.0008 * fs))
    for when in np.sort(rng.uniform(0, seconds - 0.01, int(6 * seconds))):   # typing: about 6 keys a second
        a = int(when * fs)
        e = min(n, a + decay.size)
        sound[a:e] += rng.standard_normal(e - a) * decay[:e - a] * float(rng.uniform(0.2, 0.7))
    sound *= 10 ** (peak_dbfs / 20) / max(1e-12, float(np.max(np.abs(sound))))
    x = sound + _pre_gain_noise(rng, n, fs, opts["room_dbfs"], opts["room_slope_db_per_oct"], opts["self_noise_dbfs"])
    if opts["hum_dbfs"] is not None:
        x += _hum(rng, n, fs, opts["hum_dbfs"])
    x = 10 ** (gain_db / 20) * x + _white(rng, n, opts["adc_noise_dbfs"])
    return np.clip(x, -1.0, 1.0).astype(np.float32)
