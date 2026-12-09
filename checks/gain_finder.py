"""Gain finder engine on simulated recordings (an electronic floor after the knob plus room + mic noise and a 1 kHz
tone before it, at the gains of five knob marks): floor/tone/gain/peak accuracy at 48 and 44.1 kHz, robustness to a
cough, clicks and hum, the recommendation in seven scenarios against the same rule applied to the analytic numbers,
partial runs ("at least" + the missing marks named), the loud sample judged against MIN as measured now, predicted
vs actual loud peaks, the HeadroomMeter window, and a saved session reopened (also with one mark's WAV unreadable)
plus `audiolab gain` in-process."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import dataclasses
import io
import json
import math
import time

import numpy as np

from audiolab import cli, paths
from audiolab import gainfinder as gf

T0 = time.perf_counter()
UNIFORM = (0.0, 10.0, 20.0, 30.0, 40.0)
TAPER = (0.0, 9.0, 19.0, 30.0, 41.0)            # a non-uniform knob taper
ADC_DBFS = -100.0                               # converter noise after the knob (RMS re a full-scale sine)
MIN_BINS = 5                                    # floor accuracy is judged on bands with at least this many bins
failures: list[str] = []


def expect(ok: bool, what: str) -> None:
    if not ok:
        failures.append(what)


def bins(fs: int) -> tuple[np.ndarray, float]:
    n = int(round(gf.SLICE_S * fs))
    return np.arange(n // 2 + 1) * fs / n, 10 * math.log10(fs * np.sum(np.hanning(n) ** 2) / np.sum(np.hanning(n)) ** 2)


def noise_for(ratio_db: float, fs: int = 48000, room_share: float = 0.7, slope: float = -3.0) -> dict:
    """Noise levels whose acoustic part (room + mic self-noise) at 1 kHz and gain 0 sits ratio_db below the converter's
    electronic floor (positive = the electronic floor dominates at MIN)."""
    adc_psd = 2 * 10 ** (ADC_DBFS / 10) / fs
    acoustic = adc_psd / 10 ** (ratio_db / 10)
    norm = gf._room_norm(int(round(gf.RECORD_S * fs)), fs, slope)
    room_dbfs = 10 * math.log10(room_share * acoustic * norm * fs / 2)
    self_dbfs = 10 * math.log10((1 - room_share) * acoustic * fs / 2)
    return {"room_dbfs": room_dbfs, "room_slope_db_per_oct": slope, "self_noise_dbfs": self_dbfs,
            "adc_noise_dbfs": ADC_DBFS}


def analytic_floor_at_tone(fs: int, gain: float, noise: dict) -> float:
    f, _ = bins(fs)
    sel = (f >= 1000 * 2 ** (-1 / 3)) & (f <= 1000 * 2 ** (1 / 3)) & gf._not_tone(f, gf.TONE_HZ, fs)
    return float(np.median(gf.simulated_floor_db(f[sel], gain, fs, **noise)))


def analytic_bands(fs: int, gain: float, noise: dict) -> list:
    """(centre, analytic floor, bin count) per band, the same bins the engine uses (tone harmonics left out)."""
    f, _ = bins(fs)
    ok = gf._not_tone(f, gf.TONE_HZ, fs)
    out = []
    for c, lo, hi in gf.third_octave_bands(fs):
        sel = (f >= lo) & (f < hi) & (f > 0) & ok
        out.append((c, float(np.median(gf.simulated_floor_db(f[sel], gain, fs, **noise))) if sel.any() else None,
                    int(sel.sum())))
    return out


def analytic_above(fs: int, gain: float, noise: dict, tone0: float) -> float:
    return tone0 + gain - bins(fs)[1] - analytic_floor_at_tone(fs, gain, noise)


def expected(above: dict, loud_peak: dict | None) -> tuple:
    """The rule written out again on analytic numbers: (best, recommended, margin of the plateau decisions in dB)."""
    marks = [m for m in gf.POSITIONS if above.get(m) is not None and above[m] >= gf.TONE_FOUND_DB]
    best = next(m for i, m in enumerate(marks) if all(above[h] - above[m] < 1.0 for h in marks[i + 1:]))
    margin = min([abs(above[h] - above[m] - 1.0) for i, m in enumerate(marks[:marks.index(best) + 1])
                  for h in marks[i + 1:]] or [99.0])
    rec = best
    if loud_peak is not None and loud_peak[best] > -6.0:
        fits = [m for m in gf.POSITIONS[:gf.POSITIONS.index(best)] if loud_peak[m] <= -6.0]
        rec = fits[-1] if fits else "min"
    return best, rec, margin


def record(gains, noise: dict, tone0: float, fs: int = 48000, seed: int = 1, **extra) -> list:
    out = []
    for i, (m, g) in enumerate(zip(gf.POSITIONS, gains)):
        x = gf.simulate_recording(g, gf.RECORD_S, fs, tone_dbfs=tone0, seed=seed * 10 + i, **noise, **extra)
        r = gf.measure_position(x, fs, m)
        expect(abs(r.peak_dbfs - 20 * math.log10(float(np.max(np.abs(x))))) < 1e-6, f"peak at {m}")
        out.append((r, x))
    return out


acc = {"floor_err_db": 0.0, "floor_bands_checked": 0, "above_err_db": 0.0, "gain_err_db": 0.0,
       "gain_err_tone_hidden_db": 0.0, "marks": 0}


def accuracy(name: str, results: list, gains, noise: dict, tone0: float, fs: int, gain_tol: float = 0.3) -> None:
    ref_gain = None
    for (r, _x), g in zip(results, gains):
        for (c, ana, nb), got in zip(analytic_bands(fs, g, noise), r.floor_db):
            if ana is not None and nb >= MIN_BINS:
                err = got - ana
                acc["floor_err_db"] = max(acc["floor_err_db"], abs(err))
                acc["floor_bands_checked"] += 1
                expect(abs(err) <= 1.0, f"{name} {r.position} floor at {c:.0f} Hz off by {err:+.2f} dB")
        want = analytic_above(fs, g, noise, tone0)
        if want >= 6.0:
            expect(r.tone_found and abs(r.tone_above_floor_db - want) <= 1.0,
                   f"{name} {r.position} tone above floor {r.tone_above_floor_db} vs {want:.2f}")
            if r.tone_found:
                acc["above_err_db"] = max(acc["above_err_db"], abs(r.tone_above_floor_db - want))
        if r.tone_found:
            if ref_gain is None:
                ref_gain, ref_tone = g, r.tone_dbfs
            err = (r.tone_dbfs - ref_tone) - (g - ref_gain)
            key = "gain_err_db" if gain_tol <= 0.3 else "gain_err_tone_hidden_db"   # hidden: the reference is ~6 dB up
            acc[key] = max(acc[key], abs(err))
            expect(abs(err) <= gain_tol, f"{name} {r.position} gain step off by {err:+.2f} dB")
        acc["marks"] += 1


def scenario(name: str, gains, ratio_db: float, tone0: float = -80.0, loud0: float | None = -40.0, fs: int = 48000,
             seed: int = 1, gain_tol: float = 0.3) -> dict:
    noise = noise_for(ratio_db, fs)
    results = record(gains, noise, tone0, fs, seed)
    accuracy(name, results, gains, noise, tone0, fs, gain_tol)
    above = {m: analytic_above(fs, g, noise, tone0) for m, g in zip(gf.POSITIONS, gains)}
    loud = None
    if loud0 is not None:
        x = gf.simulate_loud(gains[0], gf.LOUD_S, fs, peak_dbfs=loud0, seed=seed + 500, **noise)
        loud = gf.measure_loud(x, fs, results[0][0])
    return {"name": name, "gains": gains, "noise": noise, "tone0": tone0, "loud0": loud0, "fs": fs, "above": above,
            "positions": [r for r, _ in results], "audio": [x for _, x in results], "loud": loud}


recs: dict = {}


def judge(name: str, s: dict, loud: dict | None, want_best: str, want_rec: str, loud0: float | None = None) -> dict:
    """The engine's recommendation vs the rule on the analytic numbers (which must also be the scenario's intent)."""
    loud0 = s["loud0"] if loud0 is None else loud0
    loud_peak = None if loud is None else {m: loud0 + g for m, g in zip(gf.POSITIONS, s["gains"])}
    best, rec, margin = expected(s["above"], loud_peak)
    res = gf.analyse(s["positions"], loud, "min")
    recs[name] = {"best": res.best, "recommended": res.recommended, "analytic": rec, "intended": want_rec,
                  "margin_db": round(margin, 2), "headroom_checked": res.headroom_checked, "verdict": res.verdict}
    expect(best == want_best and rec == want_rec, f"{name}: analytic expectation is {best}/{rec}, not the intended "
                                                  f"{want_best}/{want_rec}")
    expect(margin >= 0.4, f"{name}: analytic margin only {margin:.2f} dB")
    expect(res.best == best and res.recommended == rec, f"{name}: got {res.best}/{res.recommended}, expected "
                                                        f"{best}/{rec}")
    return res


# ---------------------------------------------------------------------------------------------- (a) + (c)
half = scenario("plateau 1/2", UNIFORM, 7.0)
r = judge("plateau 1/2", half, half["loud"], "1/2", "1/2")
expect(r.headroom_checked and r.loud.get("loud_enough"), "plateau 1/2: headroom should be checked")

half44 = scenario("plateau 1/2 @44.1k", UNIFORM, 7.0, fs=44100, seed=2)
judge("plateau 1/2 @44.1k", half44, half44["loud"], "1/2", "1/2")

noisy = scenario("noisy room", UNIFORM, -3.0, seed=3)
judge("noisy room", noisy, noisy["loud"], "1/4", "1/4")

quiet = scenario("quiet room + quiet mic", UNIFORM, 30.0, loud0=-50.0, seed=4)
r = judge("quiet room + quiet mic", quiet, quiet["loud"], "max", "max")
clipped_max = [dataclasses.replace(p, clipped=True) if p.position == "max" else p for p in quiet["positions"]]
r = gf.analyse(clipped_max, quiet["loud"])
recs["clipped MAX"] = {"recommended": r.recommended}
expect(r.recommended == "3/4" and any("clipped" in n for n in r.notes), "a clipped MAX must not be recommended")

head = scenario("headroom-limited", TAPER, 17.0, loud0=-33.0, seed=5)
r = judge("headroom-limited", head, head["loud"], "3/4", "1/2")
cost = head["above"]["3/4"] - head["above"]["1/2"]
expect(r.headroom_cost_db is not None and abs(r.headroom_cost_db - cost) <= 0.5,
       f"headroom-limited: cost {r.headroom_cost_db} vs analytic {cost:.2f}")
expect(any(f"costs {r.headroom_cost_db:.1f} dB" in line for line in r.lines), "headroom-limited: cost not stated")
recs["headroom-limited"]["cost_db"] = r.headroom_cost_db

x = gf.simulate_loud(0.0, gf.LOUD_S, peak_dbfs=-4.0, seed=600, **half["noise"])
too_loud = gf.measure_loud(x, 48000, half["positions"][0])
r = judge("too loud at MIN", half, too_loud, "1/2", "min", loud0=-4.0)
expect(any("even at MIN" in n for n in r.notes), "too loud at MIN: no warning")

hidden0 = -1.4 + bins(48000)[1] + analytic_floor_at_tone(48000, 0.0, noise_for(10.0))   # tone 1.4 dB under the floor
hidden = scenario("tone hidden at MIN", UNIFORM, 10.0, tone0=hidden0, seed=6, gain_tol=1.0)
r = judge("tone hidden at MIN", hidden, hidden["loud"], "1/2", "1/2")
expect(r.reference == "1/4" and r.gain_db["1/4"] == 0.0 and r.gain_db["min"] is None
       and abs(r.gain_db["1/2"] - 10.0) <= 1.0, f"tone hidden: gains {r.gain_db} re {r.reference}")
expect(any("wasn't found at MIN" in n for n in r.notes), "tone hidden: no note")
recs["tone hidden at MIN"]["reference"] = r.reference

r = judge("loud sample skipped", half, None, "1/2", "1/2")
expect(not r.headroom_checked and any("skipped" in n for n in r.notes), "skipped: headroom must be unchecked")

agc_noise = noise_for(7.0)
agc = [gf.measure_position(gf.simulate_recording(g, gf.RECORD_S, tone_dbfs=-80.0, seed=70 + i, **agc_noise), 48000, m)
       for i, (m, g) in enumerate(zip(gf.POSITIONS, (0.0, 0.5, 1.0, 1.5, 2.0)))]
r = gf.analyse(agc, None)
expect(any("barely changes" in n for n in r.notes), "AGC: no 'knob barely changes the level' note")

# higher marks that add nothing (or less): "add nothing", never "add at most -0.1 dB"
top = {p.position: p for p in half["positions"]}["1/2"].tone_above_floor_db
flat = [dataclasses.replace(p, tone_above_floor_db=top - 0.3) if p.position in ("3/4", "max") else p
        for p in half["positions"]]
r = gf.analyse(flat, half["loud"])
recs["flat above 1/2"] = {"best": r.best, "line": next((t for t in r.lines if "stops improving" in t), None)}
expect(r.best == "1/2" and any("higher marks add nothing, and only cost headroom" in t for t in r.lines)
       and not any("at most -" in t for t in r.lines), f"higher marks adding nothing: {r.lines}")
up = [dataclasses.replace(p, tone_above_floor_db=top + 0.5) if p.position == "max" else p for p in flat]
r = gf.analyse(up, half["loud"])
expect(any("higher marks add at most 0.5 dB (less than 1 dB)" in t for t in r.lines),
       f"higher marks adding a little: {r.lines}")

# a partial (cancelled) run, still improving at the highest mark measured: the missing marks named; with headroom
# checked it names that mark and how far loud sounds peak under the limit there, without it it says "at least"
full = gf.analyse(half["positions"], half["loud"])
expect(not any("marks were measured" in n for n in full.notes), "a full run mustn't say marks are missing")
partial = gf.analyse(half["positions"][:2], half["loud"])
recs["partial MIN + 1/4"] = {"recommended": partial.recommended, "verdict": partial.verdict}
expect(partial.recommended == "1/4" and "at least" not in partial.verdict
       and partial.verdict.startswith("Set the knob to 1/4 (higher marks weren't measured; loud sounds already peak")
       and any("Only 2 of 5 marks" in n and "1/2, 3/4, MAX" in n for n in partial.notes),
       f"partial run: verdict {partial.verdict!r} / notes {partial.notes} don't say higher marks weren't measured")
partial = gf.analyse(half["positions"][:2], None)
expect(partial.recommended == "1/4" and partial.verdict.startswith(
    "Set the knob to at least 1/4 (higher marks weren't measured; headroom not checked"),
    f"partial run without the loud sample: {partial.verdict!r}")
partial = gf.analyse(head["positions"][:3], head["loud"])         # the full run steps 3/4 down to 1/2 for headroom
peak = partial.predicted_loud_peak_dbfs.get("1/2")
recs["partial MIN..1/2, headroom-limited"] = {"recommended": partial.recommended, "verdict": partial.verdict}
expect(partial.recommended == "1/2" and peak is not None and "at least" not in partial.verdict
       and f"higher marks weren't measured; loud sounds already peak at {peak:.1f} dBFS there, "
           f"{-gf.HEADROOM_LIMIT_DB - peak:.1f} dB under the -6 dBFS limit" in partial.verdict,
       f"partial headroom-limited run mustn't say 'at least': {partial.verdict!r}")
partial = gf.analyse(half["positions"][:4], half["loud"])         # stopped after 3/4: the plateau (1/2) is known
expect(partial.recommended == "1/2" and partial.verdict == "Set the knob to 1/2."
       and any("Only 4 of 5 marks" in n and "MAX" in n for n in partial.notes),
       f"partial run up to 3/4: {partial.verdict!r} / {partial.notes}")

# the loud sample is judged against MIN as measured now (MIN redone after a cough / with more noise)
loud_x = gf.simulate_loud(UNIFORM[0], gf.LOUD_S, 48000, peak_dbfs=-40.0, seed=501, **half["noise"])
coughed = dataclasses.replace(half["positions"][0], peak_dbfs=half["loud"]["peak_dbfs"] - 3.0)
stale = gf.measure_loud(loud_x, 48000, coughed)                    # judged against the coughed MIN: not louder
r = gf.analyse(half["positions"], stale)
expect(not stale["loud_enough"] and r.headroom_checked and r.loud["loud_enough"] and r.recommended == "1/2",
       "MIN redone cleanly: the loud sample must be judged again (headroom checked)")
noisier = [coughed] + half["positions"][1:]
r = gf.analyse(noisier, half["loud"])
expect(half["loud"]["loud_enough"] and not r.headroom_checked and not r.loud["loud_enough"]
       and any("wasn't clearly louder" in n for n in r.notes),
       "MIN redone with a louder peak: the loud sample must no longer count as clearly louder")

# ---------------------------------------------------------------------------------------------- (b) robustness
noise = half["noise"]
g = UNIFORM[2]
base = half["positions"][2]
floor_1k = analytic_floor_at_tone(48000, g, noise)
loud_db = floor_1k + 30.0 - g - 10 * math.log10(2 / 48000)      # burst PSD 30 dB above the floor at 1 kHz
robust = {}
for kind in ("cough", "click"):
    xr = gf.simulate_recording(g, gf.RECORD_S, tone_dbfs=-80.0, seed=12,
                               transient={"at_s": 4.0, "seconds": 0.3, "dbfs": loud_db, "kind": kind}, **noise)
    rr = gf.measure_position(xr, 48000, "1/2")
    shift = max(abs(a - b) for (c, _, nb), a, b in zip(analytic_bands(48000, g, noise), rr.floor_db, base.floor_db)
                if nb >= MIN_BINS)
    robust[f"{kind}_floor_shift_db"] = round(shift, 3)
    robust[f"{kind}_tone_above_shift_db"] = round(rr.tone_above_floor_db - base.tone_above_floor_db, 3)
    expect(shift < 0.5, f"a 0.3 s {kind} moved the floor by {shift:.2f} dB")
    expect(abs(rr.tone_above_floor_db - base.tone_above_floor_db) < 0.5, f"a {kind} moved tone-above-floor")
xh = gf.simulate_recording(g, gf.RECORD_S, tone_dbfs=-80.0, hum_dbfs=-75.0, seed=12, **noise)
rh = gf.measure_position(xh, 48000, "1/2")
robust["hum_floor_at_1k_shift_db"] = round(rh.floor_at_tone_db - base.floor_at_tone_db, 3)
robust["hum_floor_at_1k_vs_analytic_db"] = round(rh.floor_at_tone_db - floor_1k, 3)
expect(abs(rh.floor_at_tone_db - base.floor_at_tone_db) < 0.5 and abs(rh.floor_at_tone_db - floor_1k) <= 1.0,
       "hum raised the 1 kHz floor")
i60 = int(np.argmin(np.abs(rh.floor_hz - 60.0)))                  # the band holding the 60 Hz line: informational
robust["hum_60hz_band_above_analytic_db"] = round(float(rh.floor_db[i60]) - analytic_bands(48000, g, noise)[i60][1], 2)

# ---------------------------------------------------------------------------------------------- (d) loud peaks
res = gf.analyse(head["positions"], head["loud"], "min")
loud_err = {}
for m, gm in zip(gf.POSITIONS, TAPER):
    actual = 20 * math.log10(float(np.max(np.abs(gf.simulate_loud(gm, gf.LOUD_S, peak_dbfs=-33.0, seed=505,
                                                                  **head["noise"])))))
    if actual < -0.5:
        err = res.predicted_loud_peak_dbfs[m] - actual
        loud_err[m] = round(err, 2)
        expect(abs(err) <= 1.0, f"predicted loud peak at {m} off by {err:+.2f} dB")
expect(len(loud_err) >= 4, "too few unclipped loud peaks compared")

# ---------------------------------------------------------------------------------------------- (e) HeadroomMeter
fs = 48000
meter = gf.HeadroomMeter(fs)
expect(meter.headroom_db() is None and meter.peak_dbfs() is None, "meter must read None before audio")
rng = np.random.default_rng(9)
quiet_audio = rng.uniform(-0.01, 0.01, fs * 80).astype(np.float32)          # about -40 dBFS peaks
quiet_audio[10 * fs:10 * fs + fs // 5] = 10 ** (-3 / 20) * np.sin(2 * np.pi * 1000 * np.arange(fs // 5) / fs)
quiet_level = -20 * math.log10(float(np.max(np.abs(quiet_audio[:10 * fs]))))
readings = {}
t_meter = time.perf_counter()
block = 480
for i in range(0, quiet_audio.size, block):
    meter.write(quiet_audio[i:i + block])
    t = (i + block) / fs
    for when in (5.0, 10.5, 40.0, 69.5, 70.5, 75.0):
        if abs(t - when) < 0.5 * block / fs:
            readings[when] = meter.headroom_db()
write_us = (time.perf_counter() - t_meter) / (quiet_audio.size / block) * 1e6
t_read = time.perf_counter()
for _ in range(1000):
    meter.headroom_db()
read_us = (time.perf_counter() - t_read) * 1e3
expect(abs(readings[5.0] - quiet_level) < 1.0, "meter: quiet level")
expect(all(abs(readings[w] - 3.0) < 0.1 for w in (10.5, 40.0, 69.5)), f"meter: burst not held for a minute {readings}")
expect(all(abs(readings[w] - readings[5.0]) < 1.0 for w in (70.5, 75.0)), f"meter: burst not dropped {readings}")
meter.reset(fs)
expect(meter.headroom_db() is None and not meter.clipped, "meter: reset doesn't clear")
meter.write(np.array([0.1, -1.0, 0.2], np.float32))
expect(meter.clipped and meter.headroom_db() == 0.0, "meter: full scale isn't flagged as clipped")

# ---------------------------------------------------------------------------------------------- (f) sessions + CLI
session = gf.Session.new(-40.0, 48000, "Simulated G-Track")
for p, xm in zip(gf.POSITIONS, head["audio"]):
    session.add_position(p, xm)
session.add_position("1/2", head["audio"][2])                          # a redo replaces the mark
session.set_loud(head["loud"], "min")
original = session.analyse().to_dict()
session.save()
expect(str(session.path).startswith(str(H.TMP)) and session.path.parent == paths.RECORDINGS / "gain",
       "session isn't under the temp recordings folder")
wavs = sorted(p.name for p in session.path.glob("*.wav"))
expect(wavs == sorted(gf._FILES.values()), f"session WAVs {wavs}")
reloaded = gf.Session.load(session.name).analyse().to_dict()
expect(reloaded == original, "reloaded session gives a different result")


def run_cli(argv: list) -> tuple[int, dict]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(argv)
    return code, json.loads(out.getvalue())


code, by_path = run_cli(["gain", str(session.path)])
expect(code == 0 and by_path.get("recommended") == original["recommended"] and by_path.get("session") == str(
    session.path) and by_path.get("verdict") == original["verdict"], "cli gain SESSION")
code, latest = run_cli(["gain", "latest"])
expect(code == 0 and latest.get("recommended") == original["recommended"], "cli gain latest")
code, listing = run_cli(["gain"])
expect(code == 0 and [s["name"] for s in listing.get("sessions", [])] == [session.name], "cli gain (list)")
code, missing = run_cli(["gain", "no such run"])
expect(code == 1 and "error" in missing, "cli gain with an unknown session should be a plain error")

# one unreadable mark WAV: the session still loads, from that mark's saved numbers, and says so
bad = session.path / gf._FILES["1/4"]
unreadable = {}
for what, data in (("truncated", bad.read_bytes()[:3000]), ("garbage", b"not a wav " * 100)):
    bad.write_bytes(data)
    try:
        res_bad = gf.Session.load(session.name).analyse().to_dict()
    except Exception as e:
        res_bad = {"error": f"{type(e).__name__}: {e}"}
    code, by_cli = run_cli(["gain", str(session.path)])
    unreadable[what] = {"recommended": res_bad.get("recommended"), "error": res_bad.get("error"), "cli_code": code}
    expect(res_bad.get("recommended") == original["recommended"] and res_bad.get("positions") == original["positions"]
           and any(bad.name in n for n in res_bad.get("notes", [])),
           f"a {what} {bad.name}: the session must load from its saved numbers with a note ({res_bad.get('error')})")
    expect(code == 0 and by_cli.get("recommended") == original["recommended"], f"cli gain with a {what} {bad.name}")

# MIN redone after the loud sample: session.json's loud judgement agrees with the result's (both re-judged)
loud_head = gf.simulate_loud(TAPER[0], gf.LOUD_S, 48000, peak_dbfs=-33.0, seed=505, **head["noise"])
coughed_head = dataclasses.replace(head["positions"][0], peak_dbfs=head["loud"]["peak_dbfs"] - 3.0)
rejudge = gf.Session.new(-40.0, 48000, "Simulated G-Track", root=H.TMP / "rejudge")
for p, xm in zip(gf.POSITIONS, head["audio"]):
    rejudge.add_position(p, xm)
rejudge.set_loud(gf.measure_loud(loud_head, 48000, coughed_head), "min")    # recorded while MIN had a cough
rejudge.add_position("min", head["audio"][0])                              # MIN redone cleanly
rejudge.analyse()
rejudge.save()
saved = json.loads((rejudge.path / "session.json").read_text(encoding="utf-8"))
expect(saved["result"]["loud"]["loud_enough"] and saved["loud"] == saved["result"]["loud"],
       f"session.json: top-level loud {saved['loud'].get('loud_enough')} vs result "
       f"{saved['result']['loud'].get('loud_enough')} after a MIN redo")

H.report("gain_finder", not failures, failures=failures, recommendations=recs, accuracy={
    "floor_max_err_db": round(acc["floor_err_db"], 3), "floor_bands_checked": acc["floor_bands_checked"],
    "tone_above_floor_max_err_db": round(acc["above_err_db"], 3), "gain_step_max_err_db": round(acc["gain_err_db"], 3),
    "gain_step_err_tone_hidden_db": round(acc["gain_err_tone_hidden_db"], 3), "marks_measured": acc["marks"]},
    robustness=robust, loud_peak_err_db=loud_err,
    headroom={"readings_db": readings, "quiet_level_db": round(quiet_level, 2), "write_us_per_10ms_block":
              round(write_us, 2), "read_us": round(read_us, 2)},
    session={"name": session.name, "recommended": original["recommended"], "verdict": original["verdict"],
             "unreadable_wav": unreadable},
    runtime_s=round(time.perf_counter() - T0, 1))
