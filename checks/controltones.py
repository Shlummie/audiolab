"""Control tones (audiolab/controltones.py): the reference sender into the receiver through a simulated room (RT60
0.3-0.5 s, pink room noise at -60 dBFS), under the game's picture sound (192 tones from 1.5 kHz, -30 dBFS, new levels
every 0.12 s with 5 ms ramps, leaking 88 dB under it below 1.2 kHz). The controller sits near the mic (direct-to-
reverberant 6-12 dB, no button pitch in a room null: all within 6 dB), its tones sent 20-30 dB under the picture;
other sounds come from across the room (0-6 dB). Fed in 256-sample blocks (5.3 ms), buttons()/presses() read after
each.
- every button alone, every pair, larger sets and all 8, at the nominal pitches, with the sender's clock 1.3 % fast
  and slow (+-15 Hz at 1150 Hz) and with every tone shifted +-15 Hz: held exactly from 0.1 s after the press to
  the release, nothing from 0.15 s after it; press latency (from the sender's set_buttons) median <= 55 ms, 95 %
  <= 70 ms; release median <= 45 ms, 95 % <= 90 ms;
- 60 ms taps of random buttons: each caught by presses(), nothing else;
- 2 minutes of no controller: speech-like syllables and held vowels, hums (gliding, and steady with a harmonic
  exactly on a button pitch), claps, broadband noise bursts, all through the room: no press at all;
- the real-time factor on one core (< 0.02); stereo/NaN input and strict-JSON state; the sender's tones: pitch,
  level, no clicks.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import json
import math
import time

import numpy as np

from audiolab import controltones as C

START = time.perf_counter()
FS = 48000
BLOCK = 256
NEAR_DRR = (6, 12)              # the controller's direct-to-reverberant ratio (a phone within about half a metre)
RNG = np.random.default_rng(5)
problems = []


# ------------------------------------------------------------------------------------------------- the room

def smooth_noise(n, rate_hz, rng):
    k = max(2, int(n / FS * rate_hz) + 2)
    return np.interp(np.arange(n), np.linspace(0, n, k), rng.standard_normal(k))


def shaped_noise(n, rng, gain_of_f):
    spec = np.fft.rfft(rng.standard_normal(n))
    return np.fft.irfft(spec * gain_of_f(np.maximum(np.fft.rfftfreq(n, 1 / FS), 1.0)), n)


def room_ir(rng, drr_db=(0, 6)):
    """Direct sound plus an exponentially decaying noise tail (RT60 0.3-0.5 s, direct-to-reverberant ratio drawn
    from `drr_db`: 0-6 dB a source across the room, 6-12 dB one near the mic)."""
    rt60, drr = rng.uniform(0.3, 0.5), rng.uniform(*drr_db)
    n = int(rt60 * 1.2 * FS)
    t = np.arange(n) / FS
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60) * (t > 0.0025)
    ir *= math.sqrt(10 ** (-drr / 10) / np.sum(ir ** 2))
    ir[0] = 1.0
    return ir


def convolve(x, ir):
    m = 1 << (x.size + ir.size - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:x.size]


def room(x, rng, drr_db=(0, 6)):
    return convolve(x, room_ir(rng, drr_db))


def near_ir(rng, freqs):
    """The controller's room: near the mic (direct-to-reverberant 6-12 dB), placed so that no button pitch sits in
    a room null: every pitch arrives within 6 dB of the others (moving the phone fixes a null)."""
    while True:
        ir = room_ir(rng, NEAR_DRR)
        n = np.arange(ir.size)
        gain = 20 * np.log10(np.abs(np.exp(-2j * np.pi * np.outer(freqs, n) / FS) @ ir))
        if gain.max() - gain.min() <= 6.0:
            return ir


_BINS = 128 + 5 * np.arange(192)
_PERIOD = 4096
_TONES = np.sin(2 * np.pi * np.outer(_BINS, np.arange(_PERIOD)) / _PERIOD + RNG.uniform(0, 6.3, (_BINS.size, 1)))


def background(n, rng):
    """The picture (192 tones 1.5-12.7 kHz, -30 dBFS, levels -40..0 dB re the loudest, new every 0.12 s with 5 ms
    ramps; tones on the 4096-point grid so phases run on), its leakage 88 dB under it below 1.2 kHz, pink room
    noise at -60 dBFS."""
    hop = int(0.12 * FS)
    frames = n // hop + 2
    amps = 10 ** (-40 * (1 - rng.uniform(0, 1, (frames + 1, _BINS.size))) / 20)
    r = np.minimum(1.0, np.arange(hop) / (0.005 * FS))
    out = np.empty(frames * hop)
    idx = np.arange(frames * hop) % _PERIOD
    for i in range(frames):
        seg = slice(i * hop, (i + 1) * hop)
        tones = _TONES[:, idx[seg]]
        out[seg] = (1 - r) * (amps[i] @ tones) + r * (amps[i + 1] @ tones)
    out = out[:n] * 10 ** (-30 / 20) / math.sqrt(2) / np.sqrt(np.mean(out[:n] ** 2))
    leak = shaped_noise(n, rng, lambda f: (f < 1200).astype(float))
    leak *= 10 ** (-118 / 20) / np.sqrt(np.mean(leak ** 2))
    pink = shaped_noise(n, rng, lambda f: 1 / np.sqrt(f))
    pink *= 10 ** (-60 / 20) / np.sqrt(np.mean(pink ** 2))
    return out + leak + pink


def place(dst, src, at_s):
    i = int(at_s * FS)
    m = min(src.size, dst.size - i)
    dst[i:i + m] += src[:m]


# ------------------------------------------------------------------------------------------------- driving

def controller(events, seconds, level_db, freqs=C.FREQS, fs=FS):
    """The sender's output for `events` [(time_s, 8 bools)], rendered in blocks at the sender's own rate `fs`
    (another clock), then played on the mic's clock (FS)."""
    snd = C.ControlSender(fs, level_db, freqs)
    out = np.zeros(int(seconds * FS))
    pos = 0
    for t, b in sorted(events, key=lambda e: e[0]) + [(seconds, None)]:
        end = min(int(round(t * FS)), out.size)
        if end > pos:
            out[pos:end] = snd.render(end - pos)
            pos = end
        if b is not None:
            snd.set_buttons(b)
    return out


def session(src, rng, near=None, freqs=C.FREQS, block=BLOCK):
    """Calibrate on 0.8 s of the room (no controller), then the test: `src` from across the room and `near` (the
    controller, phone near the PC, its pitches `freqs`) from close by; one stream under the picture. Returns the receiver and per
    block: end time (s from the test's start), buttons (n, 8), presses (n, 8)."""
    cal = int(0.8 * FS)
    n = (src if near is None else near).size
    full = np.zeros(cal + n)
    full[cal:] += src if src is not None else 0.0
    x = room(full, rng) + background(full.size, rng)
    if near is not None:
        tone = np.zeros(cal + n)
        tone[cal:] = near
        x += convolve(tone, near_ir(rng, freqs))
    rx = C.ControlReceiver(FS)
    rx.start_calibration()
    ts, bs, ps = [], [], []
    for i in range(0, x.size, block):
        rx.feed(x[i:i + block])
        ts.append(min(i + block, x.size) / FS - cal / FS)
        bs.append(rx.buttons())
        ps.append(rx.presses())
    ts, bs, ps = np.array(ts), np.array(bs, dtype=bool), np.array(ps, dtype=bool)
    sel = ts > 0
    if rx.state()["phase"] != "ready":
        problems.append("receiver not calibrated")
    return rx, ts[sel], bs[sel], ps[sel]


def as_bools(ids):
    return tuple(i in ids for i in range(8))


# ------------------------------------------------------------------------------------------------- checks

# 1. combinations and latency, at nominal pitch, both clock offsets and both +-15 Hz shifts
singles = [(i,) for i in range(8)]
pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
bigger = [tuple(sorted(RNG.choice(8, size=int(RNG.integers(3, 8)), replace=False))) for _ in range(8)] + [tuple(range(8))]
clock = 15 / 1150
conditions = [("nominal", C.FREQS, FS, singles + pairs + bigger),
              ("clock +1.3 %", C.FREQS, FS * (1 + clock), singles + pairs[::3] + bigger[-3:]),
              ("clock -1.3 %", C.FREQS, FS * (1 - clock), singles + pairs[1::3] + bigger[-3:]),
              ("+15 Hz", tuple(f + 15 for f in C.FREQS), FS, singles + pairs[2::3] + bigger[-3:]),
              ("-15 Hz", tuple(f - 15 for f in C.FREQS), FS, singles + pairs[::4] + bigger[-3:])]
hold, gap = 0.35, 0.3
press_lat, release_lat, combo_rows = [], [], []
for name, freqs, sfs, combos in conditions:
    events, spans = [], []
    t = 0.3
    for combo in combos:
        events += [(t, as_bools(combo)), (t + hold, as_bools(()))]
        spans.append((t, combo))
        t += hold + gap
    level = RNG.uniform(-60, -50)
    played = np.array(freqs) * FS / sfs
    rx, ts, bs, ps = session(None, RNG, near=controller(events, t + 0.3, level, freqs, sfs), freqs=played)
    ok = 0
    for (on, combo) in spans:
        want = np.array(as_bools(combo))
        mid = (ts > on + 0.1) & (ts <= on + hold)
        after = (ts > on + hold + 0.15) & (ts <= on + hold + gap)
        good = bool(np.all(bs[mid] == want) and not bs[after].any())
        ok += good
        if not good:
            problems.append(f"{name} {combo}: held {sorted(set(np.flatnonzero(bs[mid].any(axis=0))))}, "
                            f"after {sorted(set(np.flatnonzero(bs[after].any(axis=0))))}")
        for b in combo:
            up = np.flatnonzero((ts > on) & bs[:, b])
            if up.size:
                press_lat.append(ts[up[0]] - on)
            down = np.flatnonzero((ts > on + hold) & ~bs[:, b])
            if down.size:
                release_lat.append(ts[down[0]] - (on + hold))
    combo_rows.append({"condition": name, "combinations": len(combos), "exact": ok, "level_db": round(level, 1)})

if H.median(press_lat) > 0.055 or H.pct(press_lat, 95) > 0.07:
    problems.append(f"press latency median {H.median(press_lat):.3f} s, p95 {H.pct(press_lat, 95):.3f} s")
if H.median(release_lat) > 0.045 or H.pct(release_lat, 95) > 0.09:
    problems.append(f"release latency median {H.median(release_lat):.3f} s, p95 {H.pct(release_lat, 95):.3f} s")

# 2. 60 ms taps
taps, events, t = [], [], 0.3
for _ in range(40):
    b = int(RNG.integers(8))
    events += [(t, as_bools((b,))), (t + 0.06, as_bools(()))]
    taps.append((t, b))
    t += RNG.uniform(0.2, 0.4)
rx, ts, bs, ps = session(None, RNG, near=controller(events, t + 0.3, RNG.uniform(-60, -50)))
tap_hits, tap_extra = 0, 0
used = np.zeros_like(ps)
for t0, b in taps:
    k = np.flatnonzero((ts > t0) & (ts <= t0 + 0.15) & ps[:, b] & ~used[:, b])
    if k.size:
        tap_hits += 1
        used[k[0], b] = True
tap_extra = int(ps.sum()) - tap_hits
if tap_hits < len(taps) or tap_extra:
    problems.append(f"taps: {tap_hits}/{len(taps)} caught, {tap_extra} extra presses")


# 3. two minutes without a controller
def voice(f0, level_db, rng, formants=True, attack=0.02, release=0.04):
    """A voice along the pitch contour f0 (Hz per sample): harmonics to 4 kHz, formants (a vowel) or a 1/k^1.5
    roll-off (a hum), jitter and shimmer."""
    n = f0.size
    ph = 2 * np.pi * np.cumsum(f0 * 2 ** (0.08 * smooth_noise(n, 40, rng) / 12)) / FS
    f1, f2 = rng.uniform(300, 800), rng.uniform(900, 2200)
    x = np.zeros(n)
    for k in range(1, int(4000 / f0.max()) + 1):
        f = k * f0.mean()
        g = ((3 / np.sqrt(1 + ((f - f1) / 80) ** 2) + 1.5 / np.sqrt(1 + ((f - f2) / 120) ** 2) + 0.1) / k
             if formants else k ** -1.5)
        x += g * np.sin(k * ph + rng.uniform(0, 6.3))
    x *= (1 + 0.06 * smooth_noise(n, 20, rng)) * 10 ** (level_db / 20) / math.sqrt(2) / np.sqrt(np.mean(x ** 2))
    na, nr = max(1, int(attack * FS)), max(1, int(release * FS))
    x[:na] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(na) / na)
    x[-nr:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(nr) / nr)
    return x


def clap(rng, peak_db):
    n = int(0.08 * FS)
    t = np.arange(n) / FS
    x = shaped_noise(n, rng, lambda f: 1 / (1 + (300 / f) ** 2) / (1 + (f / 3500) ** 4))
    x *= np.minimum(1, t / 0.0005) * np.exp(-t / rng.uniform(0.003, 0.007))
    return x * 10 ** (peak_db / 20) / np.abs(x).max()


dur = 120.0
src = np.zeros(int(dur * FS))
kinds = {"syllables": 0, "held vowels": 0, "gliding hums": 0, "steady hums": 0, "claps": 0, "noise bursts": 0}
t = 0.2
while t < dur - 3:
    kind = list(kinds)[int(RNG.integers(len(kinds)))]
    kinds[kind] += 1
    if kind == "syllables":                                    # a phrase of 3-8 syllables, pitch falling and rising
        for _ in range(int(RNG.integers(3, 9))):
            d, f0 = RNG.uniform(0.12, 0.3), RNG.uniform(90, 260)
            place(src, voice(np.linspace(f0 * RNG.uniform(0.85, 1.15), f0, int(d * FS)), RNG.uniform(-36, -22), RNG), t)
            t += d + RNG.uniform(0.03, 0.12)
    elif kind == "held vowels":                                # f0 with a harmonic on a button pitch
        f0 = C.FREQS[int(RNG.integers(8))] / int(RNG.integers(2, 7))
        d = RNG.uniform(0.4, 1.5)
        place(src, voice(np.full(int(d * FS), f0), RNG.uniform(-34, -22), RNG), t)
        t += d
    elif kind == "gliding hums":
        d = RNG.uniform(0.5, 2.0)
        a, b = RNG.uniform(80, 400, 2)
        place(src, voice(np.geomspace(a, b, int(d * FS)), RNG.uniform(-36, -24), RNG, formants=False), t)
        t += d
    elif kind == "steady hums":                                # a harmonic exactly on a button pitch
        f0 = C.FREQS[int(RNG.integers(8))] / int(RNG.integers(2, 7))
        d = RNG.uniform(0.5, 2.0)
        place(src, voice(np.full(int(d * FS), f0), RNG.uniform(-36, -24), RNG, formants=False), t)
        t += d
    elif kind == "claps":
        for _ in range(int(RNG.integers(1, 6))):
            place(src, clap(RNG, RNG.uniform(-20, -3)), t)
            t += RNG.uniform(0.15, 0.6)
    else:
        d = RNG.uniform(0.2, 2.0)
        n = int(d * FS)
        slope = RNG.uniform(0, 1)
        x = shaped_noise(n, RNG, lambda f: f ** (-slope / 2)) * np.hanning(n) ** 0.2
        place(src, x * 10 ** (RNG.uniform(-50, -30) / 20) / np.sqrt(np.mean(x ** 2)), t)
        t += d
    t += RNG.uniform(0.1, 0.8)
rx, ts, bs, ps = session(src, RNG)
false_presses = {C.NAMES[b]: int(ps[:, b].sum()) for b in range(8) if ps[:, b].any()}
if false_presses:
    problems.append(f"false presses without a controller: {false_presses}")

# 4. real-time factor
x = background(int(60 * FS), RNG) + controller([(1.0, as_bools((0, 6))), (30.0, as_bools((2,)))], 60.0, -55)
rx = C.ControlReceiver(FS)
rx.start_calibration()
c0 = time.perf_counter()
for i in range(0, x.size, 1024):
    rx.feed(x[i:i + 1024])
    rx.buttons()
    rx.presses()
rtf = (time.perf_counter() - c0) / 60.0
if rtf > 0.02:
    problems.append(f"real-time factor {rtf:.4f}")

# 5. the sender: pitch and level of each tone, no clicks (nothing above 1.4 kHz beyond -80 dB re the tone)
snd = C.ControlSender(FS, -30.0)
snd.set_buttons(as_bools((6,)))
y = np.concatenate([snd.render(int(n)) for n in RNG.integers(1, 700, 400)])
snd.set_buttons(as_bools(()))
y = np.concatenate((y, snd.render(4800))).astype(np.float64)
spec = np.abs(np.fft.rfft(y * np.blackman(y.size)))
f = np.fft.rfftfreq(y.size, 1 / FS)
peak_hz = float(f[np.argmax(spec)])
held = y[int(0.02 * FS):int(0.02 * FS) + 48000 // 10]
level_db = 20 * math.log10(math.sqrt(2) * np.sqrt(np.mean(held ** 2)))
splatter_db = 20 * math.log10(spec[f > 1400].max() / spec.max())
if abs(peak_hz - 1050) > 2 or abs(level_db + 30) > 0.1 or splatter_db > -80:
    problems.append(f"sender: peak {peak_hz:.1f} Hz, level {level_db:.2f} dB, splatter {splatter_db:.1f} dB")

# 6. input robustness and strict JSON
rx = C.ControlReceiver(FS)
rx.start_calibration()
st = np.stack([background(9600, RNG)] * 2, axis=1)
st[100, 0] = np.nan
st[200, 1] = np.inf
rx.feed(st)
rx.feed(np.zeros(0))
rx.feed(np.zeros(7))
rx.feed(background(48000, RNG))
try:
    json.dumps(rx.state(), allow_nan=False)
    strict_json = rx.state()["phase"] == "ready"
except ValueError:
    strict_json = False
if not strict_json:
    problems.append(f"state after odd input: {rx.state()}")


def ms(xs, q):
    return None if not len(xs) else round(1000 * H.pct(xs, q), 1)


H.report(
    "controltones", not problems,
    problems=problems[:20],
    combinations=combo_rows,
    press_latency_ms={"median": ms(press_lat, 50), "p95": ms(press_lat, 95), "max": ms(press_lat, 100)},
    release_latency_ms={"median": ms(release_lat, 50), "p95": ms(release_lat, 95), "max": ms(release_lat, 100)},
    taps_60ms={"caught": f"{tap_hits}/{len(taps)}", "extra_presses": tap_extra},
    no_controller_2min={"events": kinds, "false_presses": false_presses},
    real_time_factor=round(rtf, 5),
    cpu_percent_of_core=round(100 * rtf, 2),
    sender={"peak_hz": round(peak_hz, 2), "level_db": round(level_db, 2), "splatter_above_1400_db": round(splatter_db, 1)},
    strict_json=strict_json,
    calibrated_floor_db=rx.state()["floor_db"],
    seconds=round(time.perf_counter() - START, 1),
)
