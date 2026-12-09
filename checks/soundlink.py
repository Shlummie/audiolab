"""Sound link (audiolab/soundlink.py) on synthetic sound, streamed block by block like the game would: Transmitter ->
speaker clock (+-400 ppm, 64-tap resampling) -> speaker roll-off (12 dB/octave under 2 kHz, -4 dB/octave over 6 kHz)
-> room (anechoic; RT60 0.3 / 0.5 s at 1 / 3 m) -> room noise (quiet -75 dBFS; two noisier rooms) -> Receiver, at 48
and 44.1 kHz. In each room:
the start-up (sounding, training, plan handed to the transmitter), then a game's traffic (a 2 KB world, then 20
packets a second: 40-byte deltas, every tenth a 150-byte keyframe) and a saturated stretch (150-byte packets back
to back). Reports goodput, loss, latency per packet size, CPU, and counts wrong packets (must be 0). Also: the
Reed-Solomon codec, framing, random bits never passing as a header, the signal's band and level, input errors."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import math
import time

import numpy as np

from audiolab import soundlink as L

START = time.perf_counter()
failures: list[str] = []
B = 1024
GAME_S, SAT_S = 6.0, 3.0
Q = -75.0                                            # a quiet room's noise (dBFS)
# name, rate, RT60, distance (m), speaker clock (ppm), noise (dBFS). Latency is held to 150 ms in the quiet rooms
# only: in the noisy ones the link may carry less than the game sends, so it is reported (game_load) not checked.
CONDITIONS = (("anechoic 1 m", 48000, None, 1.0, 400, Q), ("RT60 0.3 s, 1 m", 48000, 0.3, 1.0, -400, Q),
              ("RT60 0.3 s, 3 m", 48000, 0.3, 3.0, 400, Q), ("RT60 0.5 s, 1 m", 48000, 0.5, 1.0, -400, Q),
              ("RT60 0.5 s, 3 m", 48000, 0.5, 3.0, 400, Q), ("RT60 0.5 s, 3 m, 0 ppm", 48000, 0.5, 3.0, 0, Q),
              ("RT60 0.3 s, 1 m, 44.1 kHz", 44100, 0.3, 1.0, -400, Q),
              ("RT60 0.5 s, 3 m, noise -70 dBFS", 48000, 0.5, 3.0, -400, -70.0),
              ("RT60 0.5 s, 1 m, noise -60 dBFS", 48000, 0.5, 1.0, 400, -60.0))


# ------------------------------------------------------------------------------------------------- the air

def rolloff(fs: int, taps: int = 255) -> np.ndarray:
    n = 4096
    f = np.fft.rfftfreq(n, 1 / fs)
    mag = np.minimum(1.0, (np.maximum(f, 1.0) / 2000.0) ** 2) * np.minimum(1.0, (np.maximum(f, 1.0) / 6000.0) ** -0.66)
    h = np.roll(np.fft.irfft(mag, n), taps // 2)[:taps] * np.hanning(taps)
    return h


class Air:
    """Streams transmitter samples to what the mic records: the speaker's clock (ppm fast), roll-off + room
    (block convolution), noise (pink-ish)."""

    def __init__(self, fs, rt60, dist, ppm, seconds, noise_dbfs, seed=1):
        self.fs, self.eps = fs, ppm * 1e-6
        room = H.room_response(fs, rt60, dist, seed=seed) if rt60 else \
            np.concatenate([np.zeros(round(dist / 343 * fs)), [10 ** -0.5 / dist]])
        self.ir = np.convolve(room, rolloff(fs))
        self.n = 1 << int(math.ceil(math.log2(B + len(self.ir))))
        self.irs = np.fft.rfft(self.ir, self.n)
        self.tail = np.zeros(self.n - B)
        self.noise = H.pink_noise(int(seconds * fs) + 4 * B, fs, noise_dbfs, seed=seed + 10)
        self.v = 0                                   # mic samples made
        self.x = np.zeros(0)                         # transmitter samples, from index self.x0
        self.x0 = 0
        t = np.arange(-31, 33)[None, :] - np.arange(1025)[:, None] / 1024
        w = np.i0(9.0 * np.sqrt(np.clip(1 - (t / 32) ** 2, 0, 1))) / np.i0(9.0)
        k = np.sinc(0.9 * t) * w
        self.k = k / k.sum(axis=1, keepdims=True)

    def need(self) -> int:
        """Transmitter samples needed (absolute count) for the next mic block."""
        return int(math.ceil((self.v + B) * (1 + self.eps))) + 40

    def push(self, x):
        self.x = np.concatenate([self.x, x])

    def block(self) -> np.ndarray:
        pos = (self.v + np.arange(B)) * (1 + self.eps)
        i = np.floor(pos).astype(np.int64)
        ph = np.rint((pos - i) * 1024).astype(np.int64)
        idx = (i - self.x0)[:, None] + np.arange(-31, 33)[None, :]
        idx = np.clip(idx, 0, len(self.x) - 1)
        s = np.einsum("ij,ij->i", self.x[idx], self.k[ph])
        drop = int(i[0]) - 64 - self.x0
        if drop > 0:
            self.x, self.x0 = self.x[drop:], self.x0 + drop
        y = np.fft.irfft(np.fft.rfft(s, self.n) * self.irs, self.n)
        y[:self.n - B] += self.tail
        self.tail = y[B:].copy()
        out = y[:B] + self.noise[self.v:self.v + B]
        self.v += B
        return out


# ------------------------------------------------------------------------------------------------- a game over the link

def run(name, fs, rt60, dist, ppm, noise_dbfs, seed=1):
    rng = np.random.default_rng(seed)
    tx, rx = L.Transmitter(fs), L.Receiver(fs)
    air = Air(fs, rt60, dist, ppm, 6.0 + GAME_S + SAT_S + 2, noise_dbfs, seed)
    sent: dict = {}                                  # (seq, payload) -> (true send time, phase)
    got, t_plan, k_game = [], None, 0
    cpu_tx = cpu_rx = 0.0
    tx_n = 0
    while True:
        now = air.v / fs                             # true time (the mic's clock)
        if t_plan is None and rx.plan is not None:
            tx.set_plan(rx.plan)
            t_plan, next_game = now, now + 1.0
            payload = rng.integers(0, 256, 2000).astype(np.uint8).tobytes()
            sent[(tx.send(payload), payload)] = (tx_n / fs / (1 + air.eps), "world")
        if t_plan is not None:
            if now >= t_plan + 1.0 + GAME_S + SAT_S + 1.0:
                break
            if now < t_plan + 1.0 + GAME_S and now >= next_game:
                size = 150 if k_game % 10 == 0 else 40
                payload = rng.integers(0, 256, size).astype(np.uint8).tobytes()
                sent[(tx.send(payload), payload)] = (tx_n / fs / (1 + air.eps), "game")
                k_game += 1
                next_game += 0.05
            elif t_plan + 1.0 + GAME_S <= now < t_plan + 1.0 + GAME_S + SAT_S:
                while tx.queued < 2:
                    payload = rng.integers(0, 256, 150).astype(np.uint8).tobytes()
                    sent[(tx.send(payload), payload)] = (tx_n / fs / (1 + air.eps), "sat")
        elif now > 8.0:
            break
        while tx_n < air.need():
            t0 = time.perf_counter()
            x = tx.render(B)
            cpu_tx += time.perf_counter() - t0
            air.push(x)
            tx_n += B
        y = air.block()
        t0 = time.perf_counter()
        for p in rx.feed(y):
            got.append(p)
        cpu_rx += time.perf_counter() - t0
    seconds = air.v / fs
    st = rx.stats()
    res = {"lock": st["lock"], "state": st["state"], "clock_ppm_measured": st["clock_ppm"], "clock_ppm_true": ppm,
           "raw_kbps": st["raw_kbps"], "plan_after_s": round(t_plan, 2) if t_plan else None,
           "cpu_tx_pct": round(100 * cpu_tx / seconds, 2), "cpu_rx_pct": round(100 * cpu_rx / seconds, 2)}
    if rx.plan is not None and rx.plan.slot_bits:
        # share of slots the game's 20 packets a second need (whole slots each); above 1 the queue grows
        sb = rx.plan.slot_bits
        res["game_load"] = round((18 * math.ceil(len(L.frame_packet(bytes(40), 0)) / sb)
                                  + 2 * math.ceil(len(L.frame_packet(bytes(150), 0)) / sb)) * L.SLOT_S, 2)
    if t_plan is None:
        return res
    wrong = 0
    lat: dict = {}
    delivered = set()
    sat_bytes = 0
    t_sat = (t_plan + 1.0 + GAME_S + 0.3, t_plan + 1.0 + GAME_S + SAT_S)
    for p in got:
        key = (p.seq, p.payload)
        if key not in sent:
            wrong += 1
            continue
        delivered.add(key)
        t_send, phase = sent[key]
        if phase in ("game", "world"):
            lat.setdefault(len(p.payload), []).append(p.time - t_send)
        if phase == "sat" and t_sat[0] <= p.time <= t_sat[1]:
            sat_bytes += len(p.payload)
    game = [k for k, v in sent.items() if v[1] in ("game", "world")]
    lost = sum(1 for k in game if k not in delivered)

    def ms(v, q):
        return round(1000 * float(np.percentile(v, q)))

    res.update({"wrong_packets": wrong, "game_packets": len(game), "game_lost": lost,
                "loss": round(lost / max(1, len(game)), 4),
                "goodput_saturated_kbps": round(sat_bytes * 8 / (t_sat[1] - t_sat[0]) / 1000, 2),
                "latency_ms": {f"{n} B": {"median": ms(v, 50), "p95": ms(v, 95), "max": ms(v, 100), "count": len(v)}
                               for n, v in sorted(lat.items())},
                "receiver_dropped": st["packets_dropped"],
                "bits_per_subcarrier": st["bits"]})
    return res


table = {}
for cond in CONDITIONS:
    r = table[cond[0]] = run(*cond)
    if not r["lock"]:
        failures.append(f"{cond[0]}: no link ({r['state']})")
        continue
    if r["wrong_packets"]:
        failures.append(f"{cond[0]}: {r['wrong_packets']} wrong packets delivered")
    if r["loss"] > 0.01:
        failures.append(f"{cond[0]}: lost {r['game_lost']} of {r['game_packets']} game packets")
    for size in ("40 B", "150 B"):
        lt = r["latency_ms"].get(size)
        if lt is None or (cond[5] == Q and lt["p95"] > 150):
            failures.append(f"{cond[0]}: {size} latency {lt}")
    if abs(r["clock_ppm_measured"] - r["clock_ppm_true"]) > 2:
        failures.append(f"{cond[0]}: clock measured {r['clock_ppm_measured']} ppm, true {r['clock_ppm_true']}")
    if r["cpu_tx_pct"] + r["cpu_rx_pct"] > 10:
        failures.append(f"{cond[0]}: CPU {r['cpu_tx_pct']} + {r['cpu_rx_pct']} %")

# ------------------------------------------------------------------------------------------------- pieces

rng = np.random.default_rng(3)
rs_ok = rs_caught = rs_miscorrected = 0
for _ in range(300):
    k, nsym = int(rng.integers(1, 200)), 2 * int(rng.integers(1, 12))
    msg = rng.integers(0, 256, k).astype(np.uint8).tobytes()
    cw = bytearray(L.rs_encode(msg, nsym))
    ne = int(rng.integers(0, nsym // 2 + 1))
    for p in rng.choice(len(cw), ne, replace=False):
        cw[p] ^= int(rng.integers(1, 256))
    rs_ok += L.rs_decode(bytes(cw), nsym) == msg
    cw = bytearray(L.rs_encode(msg, nsym))                       # too many errors: caught or miscorrected
    for p in rng.choice(len(cw), min(len(cw), nsym // 2 + 1 + int(rng.integers(0, 4))), replace=False):
        cw[p] ^= int(rng.integers(1, 256))
    d = L.rs_decode(bytes(cw), nsym)
    rs_caught += d is None
    rs_miscorrected += d is not None and d != msg
if rs_ok != 300:
    failures.append(f"Reed-Solomon corrected only {rs_ok} of 300 codewords within its power")

frames_ok = True
for n in (1, 40, 150, 251, 2000, L.MAX_PAYLOAD):
    p = rng.integers(0, 256, n).astype(np.uint8).tobytes()
    bits = L.frame_packet(p, n & 0xFF)
    frames_ok &= len(bits) == L.packet_bits(n) and L.parse_header(bits) == (n, n & 0xFF) \
        and L.parse_body(bits[L.HEADER_BITS:], n) == p
    bad = bits.copy()
    bad[L.HEADER_BITS + 8 * 5:L.HEADER_BITS + 8 * 5 + 8 * 60] ^= 1                 # 60 bytes wrong: dropped
    frames_ok &= L.parse_body(bad[L.HEADER_BITS:], n) in (None,) or n < 8
if not frames_ok:
    failures.append("packet framing round trip failed")
fake_headers = sum(L.parse_header(rng.integers(0, 2, L.HEADER_BITS).astype(np.uint8)) is not None
                   for _ in range(20000))
if fake_headers:
    failures.append(f"{fake_headers} random bit strings passed as headers")

qam_ok = all((L.qam_decide(L.qam_map(b, n) + 0.02, n)[1] == b).all()
             for n in (1, 2, 4, 6) for b in [rng.integers(0, 2, (500, n)).astype(np.uint8)])
if not qam_ok:
    failures.append("QAM map/decide round trip failed")

# the signal itself: band, level
tx = L.Transmitter()
x = np.concatenate([tx.render(B) for _ in range(160)])                 # sounding
plan = L.LinkPlan(48000, tuple(4 if k not in L.PILOTS else 0 for k in range(L.N_SUB)))
tx.set_plan(plan)
for _ in range(40):
    tx.send(rng.integers(0, 256, 150).astype(np.uint8).tobytes())
d = np.concatenate([tx.render(B) for _ in range(300)])


def band_db(v, lo, hi):
    n = len(v)
    win = np.blackman(n)
    p = np.abs(np.fft.rfft(v * win)) ** 2
    f = np.fft.rfftfreq(n, 1 / 48000)
    return 10 * math.log10((float(np.sum(p[(f >= lo) & (f < hi)])) + 1e-300) / float(np.sum(p[(f >= 1400) & (f < 15000)])))


sig = {"rms_sounding_dbfs": round(20 * math.log10(float(np.sqrt(np.mean(x[4800:-4800] ** 2)))), 2),
       "rms_data_dbfs": round(20 * math.log10(float(np.sqrt(np.mean(d[4800:] ** 2)))), 2),
       "below_1400_db": round(max(band_db(x, 0, 1400), band_db(d, 0, 1400)), 1),
       "at_or_above_15k_db": round(max(band_db(x, 15000, 24000), band_db(d, 15000, 24000)), 1),
       "crest_data_db": round(20 * math.log10(float(np.max(np.abs(d[4800:])) / np.sqrt(np.mean(d[4800:] ** 2)))), 1)}
if abs(sig["rms_data_dbfs"] + 30) > 1 or abs(sig["rms_sounding_dbfs"] + 30) > 1:
    failures.append(f"level: {sig}")
if sig["below_1400_db"] > -60 or sig["at_or_above_15k_db"] > -60:
    failures.append(f"out of band: {sig}")


def raises(fn):
    try:
        fn()
    except L.LinkError as e:
        return str(e)
    return None


errors = {"22.05 kHz": raises(lambda: L.Receiver(22050)), "loud": raises(lambda: L.Transmitter(level_db=0.0)),
          "empty packet": raises(lambda: L.Transmitter().send(b"")),
          "huge packet": raises(lambda: L.Transmitter().send(bytes(L.MAX_PAYLOAD + 1))),
          "plan for another rate": raises(lambda: L.Transmitter(44100).set_plan(plan))}
for k, v in errors.items():
    if not v:
        failures.append(f"no clear error for {k}")

H.report("soundlink", not failures, failures=failures,
         parameters={"subcarriers": L.N_SUB, "spacing_hz": L.SUB_STEP * L.BIN_HZ,
                     "band_hz": [float(L.SUB_HZ[0]), float(L.SUB_HZ[-1])], "slot_ms": L.SLOT_S * 1000,
                     "pilots": len(L.PILOTS), "loadings_bits": list(L.BITS), "need_db": L.NEED_DB,
                     "margin_db": L.MARGIN_DB, "echo_taps_s": L.TAPS_S, "sounding_s": round(4 * L.SOUND_N / 48000, 2),
                     "train_slots": L.TRAIN_SLOTS},
         conditions=table, signal=sig, reed_solomon={"corrected": rs_ok, "beyond_power_caught": rs_caught,
                                                      "beyond_power_miscorrected": rs_miscorrected},
         fake_headers_in_20000=fake_headers, errors=errors, seconds=round(time.perf_counter() - START, 1))
