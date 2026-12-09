"""Secret chat engine (audiolab/chat.py) on synthetic sound: the frozen protocol (encode()'s samples, bit for bit),
round trips for every plan and mode at 48 and 44.1 kHz, block-size independence, receiving()/progress() while a
message comes in (only its own lane, never a loud message's neighbours), two lanes at once, a room with echoes + clock
offset + movement, a message 6 dB above the threshold, wrong-plan receivers, input errors, NaN input, minutes of
non-chat sound (nothing decoded, in bounded memory), leakage below 17 kHz, the envelope, strict JSON and the
receiver's speed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import hashlib
import json
import math
import time
import tracemalloc

import numpy as np

from audiolab import chat as C

START = time.perf_counter()
TEXT = "hello, are you there?"


# ------------------------------------------------------------------------------------------------- helpers

def lane_power(x, fs, band, seconds):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    sel = (f >= band[0]) & (f <= band[1])
    return 2 * float(np.sum(np.abs(spec[sel]) ** 2)) / len(x) / (seconds * fs)


def with_noise(sig, fs, plan, lane, seconds, snr_db, rng, lead=0.4, tail=0.4):
    """sig placed after `lead` s, white noise giving that in-lane SNR."""
    p = lane_power(sig, fs, plan.lane_band(lane), seconds)
    sigma = math.sqrt(p / 10 ** (snr_db / 10) * (fs / 2) / plan.chirp_hz)
    x = np.zeros(int(lead * fs) + len(sig) + int(tail * fs))
    x[int(lead * fs):int(lead * fs) + len(sig)] = sig
    return x + sigma * rng.standard_normal(len(x))


def time_scale(x, fs, eps, f0=19_000.0):
    """y(t) = x((1 + eps) t) for a signal near f0 (clock offset, constant Doppler)."""
    n = len(x)
    spec = np.fft.fft(x)
    spec[n // 2 + 1:] = 0
    spec[1:n // 2] *= 2
    z = np.fft.ifft(spec) * np.exp(-2j * np.pi * f0 * np.arange(n) / fs)
    p = np.arange(int(n / (1 + eps)) - 3) * (1 + eps)
    i = np.floor(p).astype(np.int64)
    mu = p - i
    zb = (z[np.clip(i - 1, 0, n - 1)] * (-mu * (mu - 1) * (mu - 2) / 6) + z[i] * ((mu + 1) * (mu - 1) * (mu - 2) / 2)
          + z[np.clip(i + 1, 0, n - 1)] * (-(mu + 1) * mu * (mu - 2) / 2)
          + z[np.clip(i + 2, 0, n - 1)] * ((mu + 1) * mu * (mu - 1) / 6))
    return np.real(zb * np.exp(2j * np.pi * f0 * p / fs))


def room(x, fs, rng):
    """Direct path + 3-6 reflections (1-30 ms, -3..-15 dB) + a diffuse tail (RT60 0.3 s, -20 dB)."""
    h = np.zeros(int(0.6 * fs))
    h[0] = 1.0
    for _ in range(rng.integers(3, 7)):
        h[int(rng.uniform(0.001, 0.030) * fs)] += rng.choice([-1, 1]) * 10 ** (rng.uniform(-15, -3) / 20)
    tail = rng.standard_normal(len(h)) * np.exp(-6.91 * np.arange(len(h)) / fs / 0.3)
    tail[:int(0.005 * fs)] = 0
    h += tail * 0.1 / math.sqrt(np.sum(tail ** 2))
    size = 1 << (len(x) + len(h) - 2).bit_length()
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:len(x) + len(h) - 1]


def tilt(x, fs, db=-6.0):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return np.fft.irfft(spec * 10 ** (db * np.clip((f - 18_000) / 2000, 0, 1) / 20), len(x))


def stream(rx, x, rng, lo=64, hi=4800):
    out, i = [], 0
    while i < len(x):
        n = int(rng.integers(lo, hi + 1))
        out += rx.feed(x[i:i + n].astype(np.float32))
        i += n
    return out + rx.flush()


def got(msgs, text, lane, mode):
    return any(m.text == text and m.lane == lane and m.mode == mode for m in msgs) and len(msgs) == 1


failures: list[str] = []

# ------------------------------------------------------------------------- round trips, every plan and mode
round_trips = []
for fs in (48000, 44100):
    for lanes in C.LANE_COUNTS:
        plan = C.Plan(lanes)
        for mode in C.MODES:
            lane = 1 + (lanes + len(mode) + fs // 1000) % lanes
            text = TEXT if mode == "fast" else "far: ok ✓"
            x = C.encode(text, plan, lane, fs, mode=mode)
            sig = np.concatenate([np.zeros(int(0.3 * fs), np.float32), x, np.zeros(int(0.2 * fs), np.float32)])
            msgs = C.decode(sig, fs)                                   # plan None: tries every lane count
            ok = got(msgs, text, lane, mode)
            m = msgs[0] if msgs else None
            timing_ok = m is not None and abs(m.start_s - 0.3) < 0.01 and abs(m.end_s - (0.3 + len(x) / fs)) < 0.02
            seconds_ok = abs(plan.seconds(text, mode) - len(x) / fs) < 2 / fs
            round_trips.append({"fs": fs, "lanes": lanes, "mode": mode, "lane": lane, "ok": ok,
                                "timing_ok": timing_ok, "seconds_ok": seconds_ok,
                                "snr_db": None if m is None else m.snr_db})
            if not (ok and timing_ok and seconds_ok):
                failures.append(f"round trip {fs} Hz {lanes} lanes {mode} lane {lane}: {[x.to_json() for x in msgs]}")

# --------------------------------------------------------------- block-size independence, NaN as silence
rng = np.random.default_rng(1)
plan2 = C.Plan(2)
x = with_noise(C.encode(TEXT, plan2, 2, 48000), 48000, plan2, 2, plan2.seconds(TEXT, "fast"), 3.0, rng)
whole = C.Receiver(plan2, 48000)
ref = [m.to_json() for m in whole.feed(x) + whole.flush()]
chunked = []
for seed, (lo, hi) in enumerate([(1, 64), (64, 4800), (4800, 30000)]):
    rx = C.Receiver(plan2, 48000)
    chunked.append([m.to_json() for m in stream(rx, x, np.random.default_rng(seed), lo, hi)])
chunks_ok = len(ref) == 1 and ref[0]["text"] == TEXT and all(c == ref for c in chunked)
if not chunks_ok:
    failures.append(f"block sizes changed the result: {ref} vs {chunked}")
y = x.copy()
y[:2000] = np.nan
y[5000:5100] = np.inf
y[-3000:] = -np.inf
rx = C.Receiver(plan2, 48000)
nan_msgs = rx.feed(y) + rx.flush()
nan_ok = [m.text for m in nan_msgs] == [TEXT]
if not nan_ok:
    failures.append(f"NaN/inf input: {[m.to_json() for m in nan_msgs]}")

# ------------------------------------------------------- receiving() while a message is coming in
rx = C.Receiver(plan2, 48000, lanes=[2])
half = int(0.4 * 48000 + 0.6 * len(C.encode(TEXT, plan2, 2, 48000)))
rx.feed(x[:half])
progress = rx.receiving()
receiving_ok = set(progress) == {2} and 0.5 < progress[2] < plan2.seconds(TEXT, "fast")
if not receiving_ok:
    failures.append(f"receiving() mid-message: {progress}")
full = rx.progress()
progress_ok = set(full) == {2} and full[2][1] is not None and abs(full[2][0] - progress[2]) < 1e-9 \
    and abs(full[2][1] - (plan2.seconds(TEXT, "fast") - 2 * C.FADE_S)) < 0.05
if not progress_ok:
    failures.append(f"progress() mid-message: {full} (on air {plan2.seconds(TEXT, 'fast')} s)")

# ----------------------------- receiving() names only the sending lane, not a loud message's neighbours
ghosts = {}
for key, text, lanes, lane, level, seed, lead in (("8/5", "hi from five", 8, 5, -30.0, 5, 24000),
                                                 ("4/2", "hi from five", 4, 2, -30.0, 5, 24000),
                                                 ("2/1", "hi from five", 2, 1, -30.0, 5, 24000),
                                                 # these two once passed a neighbour's header checksum by chance
                                                 ("8/5 header", "on my way, ten minutes", 8, 5, -30.0, 2, 24000),
                                                 ("4/2 header", "on my way, ten minutes", 4, 2, -24.0, 1, 24000)):
    plan = C.Plan(lanes)
    rng = np.random.default_rng(seed)
    if key == "4/2 header":                                     # (the same draws as the run that found it)
        for skip_lanes, skip_lane, skip_level in ((8, 5, -30.0), (8, 4, -24.0)):
            n_skip = len(C.encode(text, C.Plan(skip_lanes), skip_lane, 48000, level_db=skip_level))
            rng.standard_normal(n_skip + 72000)
    sig = C.encode(text, plan, lane, 48000, mode="fast", level_db=level)
    sig = np.concatenate([np.zeros(lead), sig, np.zeros(48000)])
    sig = sig + 0.001 * rng.standard_normal(len(sig))
    rx = C.Receiver(plan, 48000)
    seen: set[int] = set()
    for i in range(0, len(sig), 1600):
        rx.feed(sig[i:i + 1600])
        seen |= set(rx.receiving())
    ghosts[key] = sorted(seen)
ghosts_ok = ghosts == {"8/5": [5], "4/2": [2], "2/1": [1], "8/5 header": [5], "4/2 header": [2]}
if not ghosts_ok:
    failures.append(f"receiving() lit lanes nobody sent on: {ghosts}")

# --------------------------------------------- the protocol is frozen: encode()'s samples, bit for bit
FROZEN = {("hi", 2, 1, 48000, "fast", -30.0): "dee9493ade7a12f723625eb94fb84ad7093a07c6b4aa0465af2073136a5a1d3c",
          ("hi", 2, 2, 48000, "far", -30.0): "f12705c38c7692a7e4c7796c2e44b59831f89e68b25e5468751ac5b6348a5c66",
          ("meet at the cafe at 6", 4, 3, 44100, "fast", -20.0):
              "0c6a434cfc482a248aee026af072b902c8742160061bb42999c5743c960c0461",
          ("Zoë ☕ ok", 4, 4, 96000, "far", -40.0): "0dd89ed0253c9e2abcc26db200d28808e81cae37f98e428af0869b0b5b3bedd8",
          ("x" * 64, 8, 8, 48000, "fast", -30.0): "7002982627440e81c46a7ce364b46294e5dafa050af7132e6563a250458de2b9",
          ("hello there", 8, 5, 192000, "far", -12.0):
              "8907d870f9289364eaf8e8272bc32bb893b50889d67ff7d372566d74950a7c7e"}
changed = [k[:2] + k[3:5] for k, digest in FROZEN.items()
           if hashlib.sha256(C.encode(k[0], C.Plan(k[1]), k[2], k[3], mode=k[4], level_db=k[5]).tobytes()).hexdigest()
           != digest]
frozen_ok = not changed
if not frozen_ok:
    failures.append(f"encode() changed (the iPhone port must match it sample for sample): {changed}")

# -------------------------------------------------------------------- two lanes at once (and both modes)
rng = np.random.default_rng(2)
a = C.encode("lane one speaking", plan2, 1, 48000, mode="fast")
b = C.encode("lane two here", plan2, 2, 48000, mode="far")
mix = np.zeros(int(0.5 * 48000) + len(b))
mix[int(0.5 * 48000):int(0.5 * 48000) + len(a)] += a
mix[:len(b)] += b
mix = with_noise(mix, 48000, plan2, 1, len(mix) / 48000, 6.0, rng)
two = C.decode(mix, 48000, plan2)
two_ok = sorted((m.lane, m.mode, m.text) for m in two) == [(1, "fast", "lane one speaking"),
                                                           (2, "far", "lane two here")]
if not two_ok:
    failures.append(f"two lanes at once: {[m.to_json() for m in two]}")
plan8 = C.Plan(8)                               # two real neighbours at once (one 6 dB quieter): both reported
pair = np.zeros(48000 * 12)
n4 = C.encode("lane four here", plan8, 4, 48000, level_db=-30.0)
n5 = C.encode("lane five too", plan8, 5, 48000, level_db=-36.0)
pair[12000:12000 + len(n4)] += n4
pair[30000:30000 + len(n5)] += n5
pair += 0.001 * np.random.default_rng(9).standard_normal(len(pair))
rx = C.Receiver(plan8, 48000)
both_seen, pair_msgs = False, []
for i in range(0, len(pair), 1600):
    pair_msgs += rx.feed(pair[i:i + 1600])
    both_seen = both_seen or set(rx.receiving()) == {4, 5}
if not (both_seen and sorted(m.lane for m in pair_msgs) == [4, 5]):
    failures.append(f"two neighbours sending at once weren't both reported: {[m.to_json() for m in pair_msgs]}")

# ------------------------------------------------- threshold + 6 dB in white noise; room + clock + movement
hard = []
for lanes, mode, seeds in ((2, "fast", range(4)), (8, "fast", range(2)), (2, "far", range(2)), (4, "far", range(1))):
    plan = C.Plan(lanes)
    for s in seeds:
        rng = np.random.default_rng(100 + s)
        lane = 1 + s % lanes
        text = TEXT if mode == "fast" else "see you"
        sig = C.encode(text, plan, lane, 48000, mode=mode).astype(np.float64)
        snr = plan.threshold_db(mode) + 6
        xs = with_noise(sig, 48000, plan, lane, plan.seconds(text, mode), snr, rng)
        ok_awgn = got(stream(C.Receiver(plan, 48000, lanes=[lane]), xs, rng), text, lane, mode)
        # room, +-100 ppm, 0.3 m/s, speaker tilt, at the threshold + 10 dB (fast) / + 8 dB (far)
        eps = (1 + (100e-6 if s % 2 else -100e-6)) / (1 - (0.3 if s % 2 else -0.3) / 343.0) - 1
        ch = time_scale(np.concatenate([room(tilt(sig, 48000), 48000, rng), np.zeros(2400)]), 48000, eps)
        xs = with_noise(ch, 48000, plan, lane, plan.seconds(text, mode), snr + (4 if mode == "fast" else 2), rng)
        msgs = stream(C.Receiver(plan, 48000, lanes=[lane]), xs, rng)
        ok_room = got(msgs, text, lane, mode)
        hard.append({"lanes": lanes, "mode": mode, "seed": s, "awgn_ok": ok_awgn, "room_ok": ok_room,
                     "freq_offset_hz": msgs[0].freq_offset_hz if msgs else None})
        if not (ok_awgn and ok_room):
            failures.append(f"{lanes} lanes {mode} seed {s}: awgn {ok_awgn}, room+clock+movement {ok_room}")

# ------------------------------------------------------------------------------- wrong plans ignore it
sig = with_noise(C.encode(TEXT, plan2, 1, 48000), 48000, plan2, 1, plan2.seconds(TEXT, "fast"), 10.0,
                 np.random.default_rng(3))
wrong = []
for rx in (C.Receiver(C.Plan(4), 48000), C.Receiver(C.Plan(8), 48000), C.Receiver(plan2, 48000, lanes=[2])):
    wrong += [m.to_json() for m in rx.feed(sig) + rx.flush()]
right = [m.text for m in C.decode(sig, 48000, plan2)]
wrong_ok = not wrong and right == [TEXT]
if not wrong_ok:
    failures.append(f"wrong-plan receivers decoded {wrong}; right plan {right}")

# ------------------------------------------------------------------------------------------------ errors


def raises(fn) -> bool:
    try:
        fn()
    except C.ChatError:
        return True
    return False


errors = {
    "empty": raises(lambda: C.encode("", plan2, 1, 48000)),
    "too_long": raises(lambda: C.encode("é" * 33, plan2, 1, 48000)),
    "max_ok": not raises(lambda: C.encode("x" * C.MAX_BYTES, plan2, 1, 48000)),
    "lane_0": raises(lambda: C.encode("hi", plan2, 0, 48000)),
    "lane_3_of_2": raises(lambda: C.encode("hi", plan2, 3, 48000)),
    "bad_lanes": raises(lambda: C.Plan(3)),
    "bad_mode": raises(lambda: C.encode("hi", plan2, 1, 48000, mode="slow")),
    "low_fs": raises(lambda: C.encode("hi", plan2, 1, 32000)) and raises(lambda: C.Receiver(plan2, 22050))
    and raises(lambda: plan2.check_rate(16000)),
    "loud": raises(lambda: C.encode("hi", plan2, 1, 48000, level_db=3.0)),
    "receiver_bad_lane": raises(lambda: C.Receiver(plan2, 48000, lanes=[5])),
    "rates_ok": not raises(lambda: [C.Plan(n).check_rate(fs) for n in C.LANE_COUNTS for fs in (44100, 48000, 96000)]),
}
errors_ok = all(errors.values())
if not errors_ok:
    failures.append(f"errors: {errors}")

# ------------------------------------------------------- the signal: level, envelope, leakage below 17 kHz
leaks = {}
env_ok = True
for lanes in C.LANE_COUNTS:
    for mode in C.MODES:
        plan = C.Plan(lanes)                         # lane 1 sits nearest 17 kHz
        x = C.encode("leak test 64" if mode == "fast" else "hi", plan, 1, 48000, mode=mode,
                     level_db=-30.0).astype(np.float64)
        spec = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / 48000)
        lo, hi = plan.lane_band(1)
        leaks[f"{lanes}_{mode}"] = round(10 * math.log10(spec[f < 17000].sum() / spec[(f >= lo) & (f <= hi)].sum()), 1)
        z = np.fft.irfft(np.where(f > 0, np.fft.rfft(x), 0) * 2, len(x))           # 2 x the signal
        q = np.fft.irfft(np.fft.rfft(x) * -1j * 2 * (f > 0), len(x))               # 2 x its Hilbert transform
        mid = np.hypot(z, q)[int(0.1 * len(x)):int(0.9 * len(x))] / 2               # the envelope
        peak_db = 20 * math.log10(np.max(np.abs(x)))
        env_ok &= bool(abs(peak_db + 30) < 0.1 and np.ptp(mid) / np.mean(mid) < 0.05 and abs(x[0]) < 1e-4
                       and abs(x[-1]) < 1e-4)
leak_ok = max(leaks.values()) <= -50
if not (leak_ok and env_ok):
    failures.append(f"leakage {leaks} (<= -50 dB) / envelope ok {env_ok}")

# ---------------------------------------------------- minutes of non-chat sound: nothing is ever delivered
rng = np.random.default_rng(5)
fs = 48000
secs = 40
n = secs * fs
t = np.arange(n) / fs
f_ = np.fft.rfftfreq(n, 1 / fs)
pink = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.sqrt(np.maximum(f_, 20)), n)
tones = sum(np.sin(2 * np.pi * f0 * k * t * (1 + 0.004 * np.sin(2 * np.pi * 5 * t)) + k) / k
            for f0 in (440.0, 1975.5) for k in range(1, 11))
sweep = np.sin(2 * np.pi * np.cumsum(17000 + 3000 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t))) / fs)
clicks = 1e-4 * rng.standard_normal(n)
for c in rng.integers(0, n - 4, secs * 8):
    clicks[c:c + 3] += rng.uniform(-0.8, 0.8, 3)
fp_inputs = {"white": 0.05 * rng.standard_normal(n), "pink": 0.1 * pink / pink.std(),
             "tones_and_sweep": 0.02 * tones + 0.01 * sweep, "clicks": clicks}
fp_found = {}
for name, xs in fp_inputs.items():
    fp_found[name] = [m.to_json() for m in C.decode(xs, fs)]
fp_minutes = round(len(fp_inputs) * secs / 60, 1)
fp_ok = not any(fp_found.values())
if not fp_ok:
    failures.append(f"false positives: {fp_found}")
long = np.concatenate([np.zeros(fs * 60), C.encode(TEXT, plan2, 1, fs), np.zeros(fs * 60)]).astype(np.float32)
long += (0.001 * np.random.default_rng(8).standard_normal(len(long))).astype(np.float32)
tracemalloc.start()
long_found = [m.text for m in C.decode(long, fs)]
decode_peak_mb = round(tracemalloc.get_traced_memory()[1] / 1e6, 1)
tracemalloc.stop()
long_ok = long_found == [TEXT] and decode_peak_mb < 60
if not long_ok:
    failures.append(f"decode() of 2 minutes: {long_found}, peak {decode_peak_mb} MB (a long file must not need GBs)")

# ----------------------------------------------------------------------------------------- strict JSON
msg = C.Message(text="x", lanes=2, lane=1, mode="fast", start_s=0.0, end_s=1.0, snr_db=None, spare_db=None,
                freq_offset_hz=float("nan"))
capped = C.Message(text="x", lanes=2, lane=1, mode="fast", start_s=0.0, end_s=1.0, snr_db=C.SNR_CAP_DB,
                   spare_db=C.SNR_CAP_DB + 3.3, freq_offset_hz=0.0)
try:
    json.dumps([m.to_json() for m in two] + [msg.to_json()], allow_nan=False)
    keys_ok = set(msg.to_json()) == {"text", "lanes", "lane", "mode", "start_s", "end_s", "snr_db", "spare_db",
                                     "snr_at_least", "freq_offset_hz"}
    json_ok = keys_ok and msg.to_json()["snr_db"] is None and msg.to_json()["snr_at_least"] is False \
        and capped.to_json()["snr_at_least"] is True
except ValueError:
    json_ok = False
if not json_ok:
    failures.append(f"to_json not strict JSON (or snr_at_least wrong): {msg.to_json()} {capped.to_json()}")

# ------------------------------------------------------------------------- receiver speed (one process)
noise = (0.01 * np.random.default_rng(6).standard_normal(60 * 48000)).astype(np.float32)
rx = C.Receiver(plan2, 48000)
t0 = time.perf_counter()
for i in range(0, len(noise), 4800):
    rx.feed(noise[i:i + 4800])
speed_x = round(60 / (time.perf_counter() - t0), 1)
speed_ok = speed_x >= 20
if not speed_ok:
    failures.append(f"receiver only {speed_x}x real time (2 lanes x 2 modes)")

H.report("chat", not failures, failures=failures, round_trips=sum(r["ok"] for r in round_trips),
         round_trip_cases=len(round_trips), frozen_ok=frozen_ok, chunks_ok=chunks_ok, nan_ok=nan_ok,
         receiving_ok=receiving_ok, progress_ok=progress_ok, ghosts=ghosts, two_lanes_ok=two_ok, hard=hard,
         wrong_plan_ok=wrong_ok, errors=errors, leakage_db=leaks, envelope_ok=env_ok,
         false_positive_minutes=fp_minutes, false_positives=sum(len(v) for v in fp_found.values()),
         decode_2min_peak_mb=decode_peak_mb, json_ok=json_ok, receiver_x_real_time=speed_x,
         seconds=round(time.perf_counter() - START, 1))
