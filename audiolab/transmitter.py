"""Power-supply transmitter: send a short text by switching the CPU load on and off, and read it back from
the mic through the tone that follows the load best (coil whine in the power supply or graphics card).

Encoding: the text's UTF-8 bits behind the 7-bit Barker start pattern, each bit sent Manchester-coded as two
equal slots (1 = busy then idle, 0 = idle then busy): self-clocking and DC-balanced, so a drifting level still
decodes. An idle baseline comes first and an idle tail (TAIL_S) last. `decode` finds the rows that follow the
start pattern best, then compares each bit's halves. Pure numpy; experiments.Protocol carries the slots
(`pattern`, `slot_s`).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .experiments import Experiment, Protocol
    from .rhythm import Phase

DEFAULT_TEXT = "HI"
BIT_S = 1.0                     # seconds a bit (two slots)
MIN_BIT_S, MAX_BIT_S = 0.5, 5.0
MAX_TEXT_BYTES = 32
PREAMBLE = (1, 1, 1, 0, 0, 1, 0)    # Barker 7: the start pattern the decoder looks for
MAX_DELAY_S = 1.0               # the sound may follow the switches this late…
TAIL_S = MAX_DELAY_S            # …so the run stays idle and keeps recording this long after the last slot
FRAME_S = 0.1                   # level slices at most this long…
SLOT_FRAMES = 2.5               # …and at least this many to a slot
RISE_GUARD = 0.15               # each half-bit's first share left out (the level still settling)
BASELINE_BITS = 2.0             # this many bit lengths of the idle baseline join the start pattern's search
TOP_ROWS = 6                    # rows combined at most…
ALSO_SHARE = 0.75               # …each following the start pattern at least this share as well as the best
MIN_MATCH = 0.5                 # the best row's correlation with the start pattern: below this, nothing followed
NEAR_ROWS = 3                   # rows this close to a chosen one are the same tone


# ---- encoding ------------------------------------------------------------------------------------

def check_text(text: str) -> str:
    """The text, or ValueError when it is empty or longer than MAX_TEXT_BYTES in UTF-8."""
    if not text:
        raise ValueError("Type a message to send (a few letters).")
    size = len(text.encode("utf-8"))
    if size > MAX_TEXT_BYTES:
        raise ValueError(f"The message is {size} bytes; keep it to {MAX_TEXT_BYTES} (letters and digits are 1 byte "
                         "each).")
    return text


def check_bit_s(bit_s: float) -> float:
    if not MIN_BIT_S <= bit_s <= MAX_BIT_S:
        raise ValueError(f"Seconds a bit must be {MIN_BIT_S:g} to {MAX_BIT_S:g}.")
    return float(bit_s)


def text_bits(text: str) -> tuple[int, ...]:
    """The text's UTF-8 bytes as bits, most significant first."""
    return tuple((b >> (7 - i)) & 1 for b in text.encode("utf-8") for i in range(8))


def bits_text(bits) -> str:
    """Bits (8 to a byte, most significant first; a ragged end is dropped) as text; bytes that aren't UTF-8
    or are control characters read as '�'."""
    bits = list(bits)
    data = bytes(int("".join(str(int(b)) for b in bits[i:i + 8]), 2) for i in range(0, len(bits) - 7, 8))
    return "".join(c if c.isprintable() else "\ufffd" for c in data.decode("utf-8", errors="replace"))


def frame_bits(text: str) -> tuple[int, ...]:
    """What is sent: the start pattern, then the text's bits."""
    return PREAMBLE + text_bits(text)


def manchester(bits) -> tuple[int, ...]:
    """Two slots a bit: 1 = busy (1) then idle (0), 0 = idle then busy."""
    return tuple(s for b in bits for s in ((1, 0) if b else (0, 1)))


def pattern(text: str) -> tuple[int, ...]:
    """The busy (1) / idle (0) slots that send `text`."""
    return manchester(frame_bits(check_text(text)))


def step_count(slots) -> int:
    """Phases a slot pattern switches through (equal neighbours merge)."""
    return sum(1 for i, s in enumerate(slots) if i == 0 or s != slots[i - 1])


def sent_bits(p: Protocol) -> tuple[int, ...]:
    """The bits a pattern protocol sends (start pattern included): each bit's first slot."""
    return tuple(int(s) for s in p.pattern[0::2])


def sent_text(p: Protocol) -> str:
    return bits_text(sent_bits(p)[len(PREAMBLE):])


def protocol_for(p: Protocol, text: str | None = None, bit_s: float | None = None) -> Protocol:
    """`p` sending `text` (default: what it sends now, else DEFAULT_TEXT) at `bit_s` seconds a bit (default:
    its own, else BIT_S); `rounds` becomes the number of phases (the idle tail included), so progress and
    markers count them."""
    if text is None:
        text = sent_text(p) if p.pattern is not None else DEFAULT_TEXT
    if bit_s is None:
        bit_s = 2 * p.slot_s if p.pattern is not None else BIT_S
    slots = pattern(text)
    return dataclasses.replace(p, pattern=slots, slot_s=check_bit_s(bit_s) / 2, rounds=step_count(slots) + 1)


def with_message(exp: Experiment, text: str | None = None, bit_s: float | None = None) -> Experiment:
    """The experiment sending `text` at `bit_s` seconds a bit; ValueError for a bad message or bit time, or
    a message for an experiment that sends none."""
    p = exp.protocol
    if p is None or p.pattern is None:
        if text is not None or bit_s is not None:
            raise ValueError(f"{exp.title} sends no message; text and bit time are for the transmitter.")
        return exp
    return dataclasses.replace(exp, protocol=protocol_for(p, text, bit_s))


# ---- decoding ------------------------------------------------------------------------------------

def _slots(phases: list[Phase], p: Protocol) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) in seconds of every slot that was sent, from the phases as they ran: a phase's slots
    share its actual length; a phase cut short keeps the slots that fitted."""
    runs = []
    for i, s in enumerate(p.pattern):
        if i and s == p.pattern[i - 1]:
            runs[-1] += 1
        else:
            runs.append(1)
    starts, ends = [], []
    ordered = [ph for ph in sorted(phases, key=lambda ph: ph.start)
               if ph.kind != "baseline" and 1 <= ph.round <= len(runs)]
    for k, ph in enumerate(ordered):
        count = runs[ph.round - 1]
        length = ph.end - ph.start
        if k < len(ordered) - 1 or length >= 0.75 * count * p.slot_s:
            step = length / count
        else:                                   # the run stopped during this phase
            step, count = p.slot_s, min(count, int(length / p.slot_s + 0.25))
        for j in range(count):
            starts.append(ph.start + j * step)
            ends.append(ph.start + (j + 1) * step)
    return np.array(starts), np.array(ends)


def _state(t: np.ndarray, starts: np.ndarray, ends: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """The sent state (1 busy, 0 idle) at times `t`; idle before the first slot and after the last."""
    i = np.searchsorted(starts, t, side="right") - 1
    inside = (i >= 0) & (t < ends[np.clip(i, 0, len(ends) - 1)])
    return np.where(inside, slots[np.clip(i, 0, len(slots) - 1)], 0).astype(np.float64)


def _row_levels(power: np.ndarray) -> np.ndarray:
    """dB of each row's power summed with its two neighbours (a tone between rows still counts)."""
    c = np.cumsum(np.pad(power.astype(np.float64), ((0, 0), (2, 1))), axis=1)
    near = c[:, 3:] - c[:, :-3]
    return (10 * np.log10(np.maximum(near, 1e-30))).astype(np.float32)


def _correlations(levels: np.ndarray, t: np.ndarray, delays: np.ndarray, window: tuple[float, float],
                  state) -> np.ndarray:
    """(delays, rows): correlation of each row's level with the sent state delayed, over `window` (sent
    times), both with a straight-line trend taken out (slow drift doesn't count)."""
    out = np.zeros((len(delays), levels.shape[1]))
    for k, d in enumerate(delays):
        idx = np.flatnonzero((t - d >= window[0]) & (t - d <= window[1]))
        if len(idx) < 8:
            continue
        tt = t[idx]
        q, _ = np.linalg.qr(np.stack((np.ones(len(idx)), tt - tt.mean()), axis=1))
        s = state(tt - d)
        s = s - q @ (q.T @ s)
        ns = float(np.linalg.norm(s))
        if ns < 1e-9:
            continue
        lw = levels[idx].astype(np.float64)
        lw -= lw.mean(axis=0)
        var = (lw ** 2).sum(axis=0) - ((q.T @ lw) ** 2).sum(axis=0)
        out[k] = (s @ lw) / (ns * np.sqrt(np.maximum(var, 1e-12)))
    return out


def _pick_rows(score: np.ndarray, best: int) -> list[int]:
    """The best row, then other separate peaks that follow nearly as well."""
    a = np.abs(score)
    chosen = [best]
    peaks = np.flatnonzero((a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:])) + 1
    for r in peaks[np.argsort(-a[peaks])]:
        if len(chosen) >= TOP_ROWS or a[r] < max(MIN_MATCH, ALSO_SHARE * a[best]):
            break
        if all(abs(int(r) - c) > NEAR_ROWS for c in chosen):
            chosen.append(int(r))
    return chosen


def _mean_in(series: np.ndarray, t: np.ndarray, a: float, b: float) -> float:
    """Mean of the slices centred in [a, b]; the nearest slice when none is."""
    i0, i1 = np.searchsorted(t, [a, b], side="left")
    if i1 <= i0:
        i0 = int(np.clip(np.searchsorted(t, (a + b) / 2), 0, len(t) - 1))
        i1 = i0 + 1
    return float(series[i0:i1].mean())


def decode(x: np.ndarray, fs: int, phases: list[Phase], p: Protocol, band: tuple[float, float]) -> dict:
    """Read the message back from a recording of a pattern run (`phases` as they ran, seconds into `x`):
    the bits decoded, compared with the bits sent, and how (tone, delay, margins). JSON-ready.

    Rows (three neighbouring frequency rows summed) are correlated with the sent states delayed by
    0-MAX_DELAY_S; a row may get louder or quieter when busy. Bit timing = the recorded switch times + the delay."""
    from . import rhythm
    x = np.asarray(x, np.float32).ravel()
    bits = np.array(sent_bits(p))
    n_pre = len(PREAMBLE)
    payload_sent = bits[n_pre:]
    bit_s = 2 * p.slot_s
    out = {"sent_text": sent_text(p), "sent_bits": "".join(map(str, payload_sent)), "bits_sent": len(payload_sent),
           "preamble_bits": n_pre, "bit_s": round(bit_s, 3), "decoded_text": None, "decoded_bits": "",
           "bits_compared": 0, "bit_errors": None, "bit_error_rate": None, "bit_rate_bps": round(1 / bit_s, 3),
           "tone_hz": None, "tones_hz": [], "louder_when": None, "delay_s": None, "preamble_match": None,
           "preamble_errors": None, "margin_db": None, "weakest_margin_db": None}
    starts, ends = _slots(phases, p)
    slots = np.array(p.pattern[:len(starts)], np.float64)
    if len(starts) < 2 * n_pre:
        out["problem"] = "too short"
        return out
    frame_s = min(FRAME_S, p.slot_s / SLOT_FRAMES)
    lv = rhythm._levels(x, fs, band[0], band[1], frame_s, 1)
    if lv is None or len(lv.f) < 3:
        out["problem"] = "too short"
        return out
    levels = _row_levels(lv.power)

    def state(tt):
        return _state(tt, starts, ends, slots)

    pre_end = float(ends[2 * n_pre - 1])
    window = (max(0.0, float(starts[0]) - BASELINE_BITS * bit_s), pre_end)
    delays = np.arange(0.0, MAX_DELAY_S + 1e-9, lv.hop_s)
    corr = _correlations(levels, lv.t, delays, window, state)
    k, best = (int(v) for v in np.unravel_index(int(np.argmax(np.abs(corr))), corr.shape))
    delay = float(delays[k])
    rows = _pick_rows(corr[k], best)
    signs = np.sign(corr[k, rows])
    # + = busy-like: rows that got quieter when busy count upside down
    oriented = np.mean([s * (levels[:, r] - np.median(levels[:, r])) for s, r in zip(signs, rows)], axis=0)

    # each bit: its first half against its second
    nbits = min(len(starts), len(ends)) // 2
    g0, g1 = lv.frame_s / 2 + RISE_GUARD * p.slot_s, lv.frame_s / 2
    decided, eye = [], []
    for i in range(nbits):
        a, mid, b = starts[2 * i] + delay, ends[2 * i] + delay, ends[2 * i + 1] + delay
        a2 = starts[2 * i + 1] + delay
        if a2 + g0 > lv.t[-1]:                  # the recording ends before this bit's second half
            break
        first = _mean_in(oriented, lv.t, a + g0, mid - g1)
        second = _mean_in(oriented, lv.t, a2 + g0, b - g1)
        diff = first - second
        decided.append(1 if diff > 0 else 0)
        eye.append(diff if bits[i] else -diff)
    decided, eye = np.array(decided, int), np.array(eye)
    pre_got = decided[:n_pre]
    pay_got, pay_eye = decided[n_pre:], eye[n_pre:]
    m = len(pay_got)
    errors = int((pay_got != payload_sent[:m]).sum())

    # the tone: each chosen row refined on the louder state's average spectrum
    busy = state(lv.t - delay) > 0.5
    louder_busy = bool(signs[0] > 0)
    pick = busy if louder_busy else ~busy
    avg = rhythm._db((lv.power[pick] if pick.any() else lv.power).mean(axis=0, dtype=np.float64))
    tones = []
    for r in rows:
        rn = np.arange(max(0, r - 1), min(len(lv.f), r + 2))
        tones.append(round(rhythm._refine(avg, lv.f, int(rn[np.argmax(avg[rn])])), 1))
    used_s = float(ends[2 * (n_pre + m) - 1] - starts[2 * n_pre]) if m else 0.0
    out.update({
        "decoded_text": bits_text(pay_got), "decoded_bits": "".join(map(str, pay_got)), "bits_compared": m,
        "bit_errors": errors, "bit_error_rate": round(errors / m, 4) if m else None,
        "bit_rate_bps": round(m / used_s, 3) if used_s > 0 else round(1 / bit_s, 3),
        "tone_hz": tones[0], "tones_hz": tones, "louder_when": "busy" if louder_busy else "idle",
        "delay_s": round(delay, 3), "preamble_match": round(float(abs(corr[k, best])), 3),
        "preamble_errors": int((pre_got != bits[:len(pre_got)]).sum()),
        "margin_db": round(float(np.median(pay_eye)), 1) if m else None,
        "weakest_margin_db": round(float(pay_eye.min()), 1) if m else None,
    })
    if m < len(payload_sent):
        out["problem"] = "cut short"
    return out


# ---- the experiment's result ---------------------------------------------------------------------

def _quote(text: str) -> str:
    return f"\u201c{text}\u201d"


def analyse(x: np.ndarray, fs: int, phases: list[Phase], exp: Experiment) -> dict:
    """A pattern run's result, shaped like rhythm.analyse's (verdict, lines, phases…) plus the decode."""
    from . import rhythm
    from .dsp import format_hz
    p = exp.protocol
    x = np.asarray(x, np.float32).ravel()
    lo, hi = rhythm.analysis_band(exp, fs)
    result = {
        "experiment": exp.key, "title": exp.title, "question": exp.question,
        "protocol": {"stimulus": p.stimulus, "baseline_s": p.baseline_s, "bit_s": 2 * p.slot_s,
                     "slot_s": p.slot_s, "slots": len(p.pattern), "steps": step_count(p.pattern)},
        "duration_s": round(len(x) / fs, 3),
        "phases": [{"kind": ph.kind, "round": ph.round, "start_s": round(ph.start, 3), "end_s": round(ph.end, 3),
                    "task": rhythm.phase_task(p, ph)} for ph in sorted(phases, key=lambda ph: ph.start)],
        "band_hz": [round(lo, 1), round(hi, 1)],
        "followers": [], "pitch_shifts": [],
    }
    sent = sent_text(p)
    bit_s = 2 * p.slot_s
    if hi - lo < 1:
        result.update(decode(np.zeros(0, np.float32), fs, [], p, (lo, hi)))
        result["verdict"] = f"This recording can't show {format_hz(lo)} and up"
        result["lines"] = [f"Its sample rate ({fs:,} Hz) holds pitches up to {format_hz(fs / 2)} only."]
        return result
    d = decode(x, fs, phases, p, (lo, hi))
    result.update(d)
    n = d["bits_sent"]
    send_line = (f"Sent {_quote(sent)} as {n} bits at {bit_s:g} s a bit ({1 / bit_s:.2f} bits a second, "
                 f"{60 / (8 * bit_s):.1f} letters a minute), after a {len(PREAMBLE)}-bit start pattern.")
    if d["bits_compared"] < 8:                  # not one whole letter: nothing to read
        result["verdict"] = "Too short to decode"
        result["lines"] = [send_line, "The run stopped before the first letter was sent in full, so there was "
                                      "nothing to read. Let it run to the end."]
        return result
    m, errors = d["bits_compared"], d["bit_errors"]
    others = [format_hz(f) for f in d["tones_hz"][1:]]
    louder = "louder" if d["louder_when"] == "busy" else "quieter"
    heard = (f"The mic read it from the {format_hz(d['tone_hz'])} tone, which got {louder} when the CPU was busy, "
             f"{d['delay_s']:.2f} s after each switch" + (f" (with {', '.join(others)}, which followed too)"
                                                           if others else "") +
             f". It followed the start pattern {d['preamble_match']:.2f} (1 = perfectly).")
    if errors == 0:
        wrong = f"Every one of the {m} bits came out right ({d['bit_rate_bps']:.2f} bits a second)."
    else:
        wrong = (f"{errors} of {m} bits came out wrong: a bit error rate of {d['bit_error_rate']:.0%} "
                 f"({d['bit_rate_bps']:.2f} bits a second).")
    margin = (f"Each bit's busy and idle halves typically differed by {d['margin_db']:.1f} dB, the weakest by "
              f"{d['weakest_margin_db']:.1f} dB" + (" (below 0 = read the wrong way)." if d["weakest_margin_db"] < 0
                                                    else "."))
    lines = [send_line, heard, wrong, margin]
    if d["preamble_match"] < MIN_MATCH:
        result["verdict"] = f"No pitch clearly followed the CPU load; best guess {_quote(d['decoded_text'])}"
        lines.insert(1, f"The best match to the start pattern was only {d['preamble_match']:.2f}; below "
                        f"{MIN_MATCH:.1f} it is likely chance. Move the mic closer to the power supply or graphics "
                        "card, or try a longer bit time.")
    elif errors == 0:
        result["verdict"] = f"Decoded {_quote(d['decoded_text'])} with no bit errors"
    else:
        result["verdict"] = f"Decoded {_quote(d['decoded_text'])}: {errors} of {m} bits wrong"
    if m < n:
        lines.append(f"Only {m} of {n} bits were recorded before it stopped; only those were compared.")
    result["lines"] = lines
    return result
