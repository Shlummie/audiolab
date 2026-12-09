"""Mains hum log: the grid frequency is measured to about a millihertz, a recording is found in the log by its
hum, and a mains-locked line is told apart from a fan's line.

Synthetic hum only (60/120/180 Hz following an ENF random walk within +-0.02 Hz, plus noise):
1. HumTracker (the live sink's code, fed with known times) traces the grid frequency with < 2 mHz RMS error and
   logs it by day; read_log gives it back. The live write() path (paced in real time) logs whole seconds.
2. A 5-minute excerpt (its recorder's clock 20 ppm off) is located within +-1 s in a 2-hour log
   (CLI `hum match`); so are excerpts that run 40 s past the log's end or start 40 s before it.
3. follows_grid: a mains-locked 120 Hz line follows; an independent 118 Hz fan line doesn't (CLI `hum line`);
   mains-locked 600 Hz (16 kHz file) and 3 kHz (48 kHz file) lines, above the 1 kHz hum-measuring rate's band,
   follow; a line too close to half the sample rate gets a plain error.
4. Robustness: digital silence, a DC offset or a NaN sample is no clear hum (not a 59.8 Hz line), and a
   torn record at the end of a day file (a crash mid-write) doesn't garble what's appended after it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import io
import json
import time

import numpy as np

from audiolab import audio_io, cli, humlog

T0 = 1793000000.0          # a Unix time (2026-10-26) for the synthetic log


def walk(seconds: int, seed: int, std: float = 0.008, lim: float = 0.02, tau: float = 300.0) -> np.ndarray:
    """Mean-reverting random walk, one value a second, kept within +-lim (Hz)."""
    rng = np.random.default_rng(seed)
    a = 1.0 - 1.0 / tau
    sig = std * np.sqrt(1 - a * a)
    out = np.empty(seconds)
    f = 0.0
    for k in range(seconds):
        f = float(np.clip(a * f + sig * rng.standard_normal(), -lim, lim))
        out[k] = f
    return out


def tone(dev: np.ndarray, base: float, fs: int, start_s: float, n: int, amp: float, mult: float = 1.0,
         clock_ppm: float = 0.0, phase0: float = 0.0) -> np.ndarray:
    """A line at mult * (base + dev(t)) Hz; dev is one value a second from t = 0; the recorder's clock runs
    clock_ppm fast (so every frequency reads that much low)."""
    t = start_s + np.arange(n) / fs * (1 + clock_ppm * 1e-6)
    f = mult * (base + np.interp(t, np.arange(len(dev)), dev)) / (1 + clock_ppm * 1e-6)
    return (amp * np.sin(phase0 + 2 * np.pi * np.cumsum(f) / fs)).astype(np.float32)


def hum(dev, fs, start_s, seconds, seed, clock_ppm=0.0, noise=0.02):
    n = int(seconds * fs)
    rng = np.random.default_rng(seed)
    x = noise * rng.standard_normal(n).astype(np.float32)
    for k, amp in ((1, 0.010), (2, 0.006), (3, 0.004)):
        x += tone(dev, 60.0, fs, start_s, n, amp, k, clock_ppm, phase0=k)
    return x


def run_cli(argv: list[str]) -> tuple[int, dict]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(argv)
    return code, json.loads(buf.getvalue())


def main() -> None:
    t_start = time.time()
    facts, fails = {}, []

    # 1. tracker accuracy (48 kHz, 3 minutes) and the day log
    dev = walk(400, seed=1)
    fs = 48000
    x = hum(dev, fs, 20.0, 180, seed=2)
    tr = humlog.HumTracker(fs)
    t_audio0 = T0 + 20.0 + 0.37                         # x[0] at this Unix time (not on a whole second)
    block = 4800
    for i in range(0, len(x), block):
        tr.feed_audio(x[i:i + block], t_audio0 + i / fs)
    tr.flush()
    got = tr.recent(3600)
    truth = 60.0 + np.interp(got.times - (T0 + 0.37), np.arange(len(dev)), dev)
    ok = np.isfinite(got.enf_hz)
    err = (got.enf_hz - truth)[ok]
    rms_mhz = float(np.sqrt(np.mean(err ** 2)) * 1e3)
    log = humlog.read_log()
    facts.update(trace_seconds=len(got), trace_clear=int(ok.sum()), trace_rms_mhz=round(rms_mhz, 3),
                 trace_max_mhz=round(float(np.max(np.abs(err))) * 1e3, 3),
                 whole_seconds=bool(np.all(got.times == np.round(got.times))),
                 log_seconds=len(log), log_files=[p.name for p in humlog.folder().glob("*.bin")],
                 log_bytes_per_s=humlog.HUM_RECORD.itemsize, status=tr.status_text())
    if not (len(got) >= 165 and ok.sum() >= 160 and rms_mhz < 2.0):
        fails.append("trace accuracy")
    if len(log) != len(got) or not np.allclose(log.enf_hz, got.enf_hz, atol=1e-4):
        fails.append("log round trip")

    # 1b. the live sink path: write() paced in real time stamps whole Unix seconds with the right frequency
    live = humlog.HumTracker(fs, save=False)
    const = np.full(60, 0.012)
    n_live, step = int(12.5 * fs), 2400
    xl = hum(const, fs, 0.0, n_live / fs, seed=3)
    t_live = time.time()
    for i in range(0, n_live, step):
        live.write(xl[i:i + step])
        lag = t_live + (i + step) / fs - time.time()
        if lag > 0:
            time.sleep(lag)
    live.flush()
    lt = live.recent(60)
    live.close()
    live_err = float(np.nanmax(np.abs(lt.enf_hz - 60.012)) * 1e3) if len(lt) else None
    facts.update(live_seconds=len(lt), live_max_err_mhz=None if live_err is None else round(live_err, 3),
                 live_whole_seconds=bool(len(lt) and np.all(lt.times == np.round(lt.times))))
    if not (len(lt) >= 3 and live_err is not None and live_err < 2.0 and facts["live_whole_seconds"]):
        fails.append("live write path")

    # 2. find a 5-minute excerpt in a 2-hour log
    for p in humlog.folder().glob("*.bin"):
        p.unlink()
    long_dev = walk(7400, seed=11)
    rng = np.random.default_rng(12)
    k = len(humlog.HARMONICS)
    secs = np.arange(7200, dtype=float)
    enf = 60.0 + long_dev[:7200] + 0.0003 * rng.standard_normal(7200)
    humlog.save_log(humlog.HumTrace(T0 + secs, enf, np.outer(enf, humlog.HARMONICS), np.full((7200, k), -60.0)))
    start_in_log = 3725.4
    fs2 = 16000
    clip = hum(long_dev, fs2, start_in_log, 300, seed=13, clock_ppm=20.0)
    wav = H.TMP / "excerpt.wav"
    audio_io.write_wav(wav, clip, fs2)
    code, res = run_cli(["hum", "match", str(wav)])
    best = res.get("matches", [{}])[0] if code == 0 else {}
    found_err = abs(best.get("start", 0) - (T0 + start_in_log)) if best else None
    facts.update(match_exit=code, match_error_s=None if found_err is None else round(found_err, 3),
                 match_r=best.get("r"), match_confidence=res.get("confidence"), match_margin=res.get("margin"),
                 match_offset_mhz=best.get("offset_mhz"), match_sentence=res.get("sentence"))
    if code != 0 or found_err is None or found_err > 1.0 or res.get("confidence") != "high":
        fails.append("match")
    # ...and excerpts that run past either end of the log (not saved yet / recorded before monitoring started)
    edge = {}
    for label, start_s, since in (("past_end", 7200 - 260.0, None), ("before_start", 260.0, T0 + 300)):
        tr_e = humlog.hum_trace(hum(long_dev, fs2, start_s, 300, seed=14, clock_ppm=20.0), fs2)
        try:
            res_e = humlog.match_recording(tr_e, humlog.read_log(since))
        except humlog.HumError as e:
            res_e = {"matches": [{"start": 0.0, "r": None}], "confidence": str(e)}
        err_e = abs(res_e["matches"][0]["start"] - (T0 + start_s))
        edge[label] = {"error_s": round(err_e, 3), "r": res_e["matches"][0]["r"], "confidence": res_e["confidence"]}
        if err_e > 1.0:
            fails.append(f"match {label}")
    facts["match_edges"] = edge

    # 3. mains-locked 120 Hz vs a 118 Hz fan
    fs3, secs3 = 16000, 240
    grid = walk(300, seed=21)
    fan = walk(300, seed=22, std=0.03, lim=0.08, tau=60.0)
    x3 = hum(grid, fs3, 0.0, secs3, seed=23)
    x3 += tone(fan, 118.0, fs3, 0.0, len(x3), 0.006)
    wav3 = H.TMP / "lines.wav"
    audio_io.write_wav(wav3, x3, fs3)
    code120, res120 = run_cli(["hum", "line", str(wav3), "--hz", "120"])
    res118 = humlog.follows_grid(x3, fs3, 118.0)
    facts.update(line120={kk: res120.get(kk) for kk in ("line_hz", "follows", "correlation", "ratio", "sentence")},
                 line118={kk: res118.get(kk) for kk in ("line_hz", "follows", "correlation", "ratio", "sentence")})
    if code120 != 0 or res120.get("follows") is not True:
        fails.append("120 Hz should follow")
    if res118.get("follows") is not False:
        fails.append("118 Hz should not follow")
    x6 = x3 + tone(grid, 60.0, fs3, 0.0, len(x3), 0.006, mult=10.0)
    try:
        res600 = humlog.follows_grid(x6, fs3, 600.0)
    except humlog.HumError as e:
        res600 = {"error": str(e)}
    facts["line600"] = {kk: res600.get(kk) for kk in ("line_hz", "follows", "correlation", "ratio", "error")}
    if res600.get("follows") is not True or abs((res600.get("line_hz") or 0) - 600.0) > 0.5:
        fails.append("600 Hz should follow")
    fs48, secs48 = 48000, 150
    grid48 = walk(200, seed=41, std=0.015, lim=0.03, tau=120.0)     # the 50th harmonic swings up to +-1.5 Hz
    x48 = hum(grid48, fs48, 0.0, secs48, seed=42)
    x48 += tone(grid48, 60.0, fs48, 0.0, len(x48), 0.006, mult=50.0)
    try:
        res3k = humlog.follows_grid(x48, fs48, 3000.0)
    except humlog.HumError as e:
        res3k = {"error": str(e)}
    facts["line3000"] = {kk: res3k.get(kk) for kk in ("line_hz", "follows", "correlation", "ratio", "error")}
    if res3k.get("follows") is not True or abs((res3k.get("line_hz") or 0) - 3000.0) > 0.5:
        fails.append("3 kHz should follow")
    try:
        humlog.follows_grid(x3, fs3, 7500.0)
        too_high = None
    except humlog.HumError as e:
        too_high = str(e)
    facts["line7500_at_16k"] = too_high
    if not too_high or "pick one below" not in too_high:
        fails.append("line near Nyquist should get a plain error")
    # a 6000 Hz line typed as 6000 while the grid sits ~+0.03 Hz high (the 100th harmonic is then ~3 Hz above it)
    g6 = 0.03 + walk(200, seed=43, std=0.008, lim=0.015, tau=60.0)
    x6k = hum(g6, fs3, 0.0, 120, seed=44) + tone(g6, 60.0, fs3, 0.0, 120 * fs3, 0.006, mult=100.0)
    try:
        res6k = humlog.follows_grid(x6k, fs3, 6000.0)
    except humlog.HumError as e:
        res6k = {"error": str(e)}
    facts["line6000_grid_high"] = {kk: res6k.get(kk) for kk in ("line_hz", "follows", "correlation", "ratio", "error")}
    if res6k.get("follows") is not True:
        fails.append("6 kHz line with the grid off 60 Hz should be found and follow")
    # a high line costs about what a hum line does (60 s at 48 kHz: 18 kHz vs 120 Hz)
    x60 = x48[:60 * fs48]
    x18k = x60 + tone(grid48, 60.0, fs48, 0.0, len(x60), 0.006, mult=300.0)
    took = {}
    for label, xs, hz in (("120", x60, 120.0), ("18000", x18k, 18000.0)):
        t = time.perf_counter()
        try:
            humlog.follows_grid(xs, fs48, hz)
        except humlog.HumError as e:
            took[f"error_{label}"] = str(e)
        took[label] = round(time.perf_counter() - t, 2)
    facts["follows_grid_s_60s_48k"] = took
    if took["18000"] > 5 * max(took["120"], 0.3) or any(k.startswith("error") for k in took):
        fails.append("high line much slower than a hum line")

    # 4. silence, DC and NaN are no clear hum; a torn record doesn't garble the appended ones
    quiet = {}
    nan_x = hum(np.zeros(40), fs3, 0.0, 20, seed=31)      # real 60 Hz hum with one NaN sample in it
    nan_x[5 * fs3] = np.nan
    for label, xq in (("silence", np.zeros(20 * fs3, np.float32)), ("dc", np.full(20 * fs3, 0.3, np.float32))):
        tq = humlog.hum_trace(xq, fs3)
        quiet[label] = int(np.isfinite(tq.enf_hz).sum() + np.isfinite(tq.line_hz).sum())
    tq = humlog.hum_trace(nan_x, fs3)
    quiet["nan"] = int(np.sum(np.abs(tq.enf_hz[np.isfinite(tq.enf_hz)] - 60.0) > 0.05))     # off-grid readings
    mute = humlog.HumTracker(fs3, save=False)
    mute.feed_audio(np.zeros(12 * fs3, np.float32), T0)
    quiet["silence_status"] = mute.status_text()
    facts["no_hum"] = quiet
    if any(quiet[k] for k in ("silence", "dc", "nan")) or quiet["silence_status"] != "No clear mains hum":
        fails.append("silence/DC/NaN read as hum")
    torn = H.TMP / "torn-hum"
    k = len(humlog.HARMONICS)
    part = [humlog.HumTrace(T0 + t + np.arange(100, dtype=float), np.full(100, 60.01), np.full((100, k), 60.0),
                            np.full((100, k), -60.0)) for t in (0, 200)]
    humlog.save_log(part[0], torn)
    day_file = next(torn.glob("*.bin"))
    day_file.write_bytes(day_file.read_bytes()[:-11])
    humlog.save_log(part[1], torn)
    back = humlog.read_log(root=torn)
    facts.update(torn_records=len(back), torn_t_max=float(back.times.max()) if len(back) else None)
    if not (len(back) == 199 and back.times.max() == T0 + 299 and np.allclose(back.enf_hz, 60.01, atol=1e-4)):
        fails.append("torn record garbles the log")

    facts["fails"] = fails
    facts["runtime_s"] = round(time.time() - t_start, 1)
    H.report("humlog", not fails, **facts)


if __name__ == "__main__":
    main()
