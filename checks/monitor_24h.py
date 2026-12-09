"""Room monitor (audiolab/monitor.py): a simulated 24-hour day through the frame-level feed, a few minutes of
raw synthetic audio, the sink's own thread, and the CLI summary.

Asserts: event starts within 0.1 s (clicks, thumps, bursts, speech, probe clicks right after bursts), no
background shadow after bursts, line appear/disappear times within 10 s, speech logged without pictures or
clips, under 10 MB stored for the day, flat memory (process private bytes, slope per simulated hour), the
hourly normal close to the simulated room, the rhythm view finding a 2 Hz flutter (also as a merged line: one per
run of neighbouring bands sharing a rate, its range with an en dash), keep-clips with its size
cap (nothing deleted), the raw-audio path (background level, events, speech, a line, clicks during a newly
appeared loud line still logged as their own events), and `monitor summary` JSON from the CLI in-process.
Sessions: at 44.1 kHz white noise makes no steady sound near the top pitch (a real line is still found); a
rate change and a pause before a louder room relearn the background (no fake long event, the status says it
is learning); an idle session, or the same hum heard again the next day, keeps the earlier sighting in the
summary (one saved entry per pitch); 'today' counts and storage include earlier sessions (over 500 events) and
existing clips.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import ctypes
import datetime as dt
import io
import json
import time
from ctypes import wintypes

import numpy as np

from audiolab import cli, monitor as M

FPS = round(1 / M.FRAME_S)
F = M.ROWS_HZ
FLOOR = (-112.0 - 8.0 * np.log10(F / 1000.0)).astype(np.float32)
DAY0 = dt.datetime(2026, 10, 1).timestamp()          # local midnight
DAY = "2026-10-01"
CLOCK0 = time.perf_counter()


def offset_db(t):
    return 2.5 * np.sin(2 * np.pi * (np.asarray(t) - DAY0) / 86400.0)


def private_mb() -> float:
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PrivateUsage / 1e6


def rows_between(lo, hi):
    return (F >= lo) & (F < hi)


def nearest_row(f):
    return int(np.argmin(np.abs(np.log(F / f))))


# ---- the simulated day ----------------------------------------------------------------------------------

def schedule():
    rng = np.random.default_rng(7)
    items = []      # (start frame number from DAY0, n frames, kind, params)

    def add(t_s, n, kind, **kw):
        items.append({"f": int(round(t_s * FPS)), "n": int(n), "kind": kind, **kw})

    bursts = [(2.5, 10), (6.2, 30), (9.9, 60), (15.3, 20), (19.7, 45), (22.1, 15)]
    for h, d in bursts:
        add(h * 3600 + 11.3, d * FPS, "burst")
        add(h * 3600 + 11.3 + d + 1.5, 3, "probe")
    speech = [(0.7, 4.0, 150), (1.9, 6.0, 120), (4.4, 3.0, 200), (7.75, 8.0, 135), (8.6, 5.0, 180), (11.1, 4.5, 110),
              (12.4, 7.0, 160), (13.9, 3.5, 210), (16.6, 6.5, 125), (18.2, 5.5, 175), (20.9, 4.0, 145), (23.3, 6.0, 190)]
    for h, d, f0 in speech:
        add(h * 3600 + 37.0, d * FPS, "speech", f0=f0)
    t = 120.0
    while t < 86390:
        add(t + rng.uniform(-20, 20), 3, "click")
        t += 240.0
    t = 500.0
    while t < 86390:
        add(t, 8, "thump")
        t += 1020.0
    items.sort(key=lambda it: it["f"])
    kept = []
    for it in items:                    # nothing starts within 3 s of another sound's span
        if kept and it["f"] < kept[-1]["f"] + kept[-1]["n"] + 3 * FPS:
            if it["kind"] in ("click", "thump"):
                continue
            if kept[-1]["kind"] in ("click", "thump"):
                kept.pop()
        kept.append(it)
    lines = [(1000.0, 1 * 3600 + 0.4, 5.5 * 3600 + 0.7), (4000.0, 3 * 3600 + 727.0, 3 * 3600 + 2400.3),
             (150.0, 10 * 3600 + 13.2, 20 * 3600 + 5.0), (7500.0, 13 * 3600 + 2013.4, 13 * 3600 + 3130.0)]
    return kept, lines


ITEMS, LINES = schedule()
FLUTTER = (14 * 3600, 16 * 3600, 2.0)            # 2-3 kHz loudness flutters at 2 Hz (+-3 dB)
SPEECH_ROWS = {}


def apply(rows, f0, t0):
    """Overlay the schedule on frames f0.. (rows: (n, NROWS) dB, frame times t0 + i*FRAME_S)."""
    n = len(rows)
    for it in ITEMS:
        a, b = max(it["f"], f0), min(it["f"] + it["n"], f0 + n)
        if a >= b:
            continue
        s = slice(a - f0, b - f0)
        k = it["kind"]
        if k == "click":
            rows[s, rows_between(2000, 6000)] += 25.0
        elif k == "probe":
            rows[s, rows_between(1000, 4000)] += 15.0
        elif k == "thump":
            rows[s, rows_between(80, 300)] += 22.0
        elif k == "burst":
            rows[s, rows_between(100, 10000)] += 20.0
        elif k == "speech":
            f0hz = it["f0"]
            if f0hz not in SPEECH_ROWS:
                idx, add = [], []
                for h in range(1, int(3400 // f0hz) + 1):
                    fk = h * f0hz
                    form = max(np.exp(-0.5 * ((fk - c) / 300.0) ** 2) for c in (500.0, 1500.0, 2500.0))
                    idx.append(nearest_row(fk))
                    add.append(14.0 + 20.0 * form)
                SPEECH_ROWS[f0hz] = (np.array(idx), np.array(add, np.float32))
            idx, add = SPEECH_ROWS[f0hz]
            fr = np.arange(a, b) - it["f"]
            on = (fr % 10) < 6                                  # syllables: 150 ms on, 100 ms off (4 Hz)
            sel = np.arange(a - f0, b - f0)[on]
            rows[np.ix_(sel, idx)] += add
    t = t0 + M.FRAME_S * np.arange(n)
    for f, on, off in LINES:
        m = (t >= DAY0 + on) & (t < DAY0 + off)
        rows[m, nearest_row(f)] += 14.0
    m = (t >= DAY0 + FLUTTER[0]) & (t < DAY0 + FLUTTER[1])
    if m.any():
        rows[np.ix_(np.flatnonzero(m), np.flatnonzero(rows_between(2000, 3000)))] += (
            3.0 + 3.0 * np.sin(2 * np.pi * FLUTTER[2] * t[m]))[:, None]


def simulate_day() -> dict:
    rng = np.random.default_rng(11)
    mon = M.Monitor(48000, name_sounds=False)
    assert mon.keep_clips is False and mon.dont_save_speech is True
    checkpoints = set()
    for it in ITEMS:
        if it["kind"] == "burst":
            checkpoints.add(it["f"] - 5 * FPS)
            checkpoints.add(it["f"] + it["n"] + 10 * FPS)
    stops = sorted(set(range(0, 86400 * FPS + 1, 60 * FPS)) | checkpoints)
    bg_at, mem, new = {}, [], []
    t_sim = time.perf_counter()
    for f0, f1 in zip(stops[:-1], stops[1:]):
        n = f1 - f0
        t0 = DAY0 + f0 * M.FRAME_S
        t = t0 + M.FRAME_S * np.arange(n)
        rows = FLOOR[None, :] + offset_db(t)[:, None].astype(np.float32) + rng.normal(0, 1.0, (n, M.NROWS)).astype(
            np.float32)
        apply(rows, f0, t0)
        mon.feed_frames(t0, rows)
        if f1 in checkpoints:
            bg_at[f1] = mon.background()[1].copy()
        if f1 % (3600 * FPS) == 0:
            new += mon.take_new()
            mem.append((f1 / (3600 * FPS), private_mb()))
    mon.close()
    new += mon.take_new()
    return {"mon": mon, "bg_at": bg_at, "mem": mem, "new": new, "seconds": time.perf_counter() - t_sim}


def read_log(day):
    recs = [json.loads(x) for x in (M.folder() / day / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in recs if r["kind"] == "event"], [r for r in recs if r["kind"] == "line"]


def check_day(sim: dict) -> dict:
    events, lines = read_log(DAY)
    starts = np.array([e["start"] for e in events])
    out, fails = {}, []
    errs, missed = {}, {}
    matched = set()
    speech_ok = speech_bad = 0
    for it in ITEMS:
        ts = DAY0 + it["f"] * M.FRAME_S
        j = int(np.argmin(np.abs(starts - ts))) if len(starts) else -1
        err = abs(starts[j] - ts) if j >= 0 else np.inf
        errs.setdefault(it["kind"], []).append(err)
        if err > 0.1:
            missed[it["kind"]] = missed.get(it["kind"], 0) + 1
            continue
        matched.add(j)
        if (it["kind"] == "speech") == bool(events[j]["speech"]):
            speech_ok += 1
        else:
            speech_bad += 1
    spans = [(DAY0 + it["f"] * M.FRAME_S - 0.2, DAY0 + (it["f"] + it["n"]) * M.FRAME_S + 1.0) for it in ITEMS]
    spurious = [e for i, e in enumerate(events) if i not in matched and not any(a <= e["start"] <= b for a, b in spans)]
    out["events_logged"] = len(events)
    out["truth_sounds"] = len(ITEMS)
    out["missed"] = missed
    out["spurious"] = len(spurious)
    out["start_error_max_s"] = {k: round(float(np.max(v)), 3) for k, v in errs.items()}
    out["speech_flag_right"], out["speech_flag_wrong"] = speech_ok, speech_bad
    if missed or max(float(np.max(v)) for v in errs.values()) > 0.1:
        fails.append("event starts")
    if speech_bad or len(spurious) > 3:
        fails.append("speech flags / spurious events")
    # speech: logged, but no picture and no clip
    speech = [e for e in events if e["speech"]]
    pics = {p.stem for p in (M.folder() / DAY / "pictures").glob("*.png")}
    out["speech_events"] = len(speech)
    out["speech_with_picture"] = sum(1 for e in speech if e["picture"] or e["id"] in pics or e["clip"])
    out["other_events_with_picture"] = sum(1 for e in events if not e["speech"] and e["picture"] and
                                           e["id"] in pics)
    sizes = [p.stat().st_size for p in (M.folder() / DAY / "pictures").glob("*.png")]
    out["picture_bytes_max"] = max(sizes) if sizes else 0
    if not speech or out["speech_with_picture"] or out["picture_bytes_max"] > 2048:
        fails.append("speech privacy / pictures")
    # shadows: background 10 s after each burst vs 5 s before it; the probe click right after was caught
    shadow = []
    for it in ITEMS:
        if it["kind"] == "burst":
            before, after = sim["bg_at"][it["f"] - 5 * FPS], sim["bg_at"][it["f"] + it["n"] + 10 * FPS]
            shadow.append(float(np.nanmedian(np.abs(after - before)[rows_between(100, 10000)])))
    out["shadow_db_max"] = round(max(shadow), 2)
    out["probe_clicks_missed"] = missed.get("probe", 0)
    if max(shadow) > 1.0 or missed.get("probe", 0):
        fails.append("background shadow after bursts")
    # lines
    line_err = []
    for f, on, off in LINES:
        rec_on = [r for r in lines if r["change"] == "appeared" and abs(r["freq_hz"] / f - 1) < 0.03]
        rec_off = [r for r in lines if r["change"] == "disappeared" and abs(r["freq_hz"] / f - 1) < 0.03]
        e_on = min((abs(r["time"] - (DAY0 + on)) for r in rec_on), default=np.inf)
        e_off = min((abs(r["time"] - (DAY0 + off)) for r in rec_off), default=np.inf)
        line_err.append({"freq_hz": f, "appear_err_s": round(float(e_on), 1), "disappear_err_s": round(float(e_off), 1)})
    out["lines"] = line_err
    out["line_changes_logged"] = len(lines)
    out["line_changes_from_take_new"] = sum(isinstance(x, M.LineChange) for x in sim["new"])
    if any(x["appear_err_s"] > 10 or x["disappear_err_s"] > 10 for x in line_err) or len(lines) != 2 * len(LINES):
        fails.append("line appear/disappear")
    # storage, memory
    st = M.storage()["days"][DAY]
    out["storage_day_mb"] = st["total_mb"]
    out["storage_detail"] = st
    if st["total_mb"] >= 10.0:
        fails.append("storage")
    hrs, mb = np.array(sim["mem"]).T
    sel = hrs >= 2
    slope = float(np.polyfit(hrs[sel], mb[sel], 1)[0])
    out["private_mb_first_last"] = [round(float(mb[0]), 1), round(float(mb[-1]), 1)]
    out["memory_slope_mb_per_hour"] = round(slope, 4)
    if abs(slope) > 0.25:
        fails.append("memory not flat")
    # hourly normal (saved, read by the module function like the CLI/colour mode would)
    noon = M.normal_for(dt.datetime(2026, 10, 2, 12, 20))
    expect = FLOOR + offset_db(DAY0 + 12.5 * 3600)
    dev = float(np.nanmedian(np.abs(noon[1] - expect)[rows_between(100, 15000)])) if noon else np.inf
    out["normal_noon_median_err_db"] = round(dev, 2)
    if dev > 1.5:
        fails.append("hourly normal")
    # groups (live) and discovery
    groups = sim["mon"].groups()
    out["groups_top"] = [g.text for g in groups[:5]]
    click = next((g for g in groups if g.name == "unknown click" and g.count > 100), None)
    out["click_group"] = click.to_dict() if click else None
    if click is None or not (200 <= (click.typical_interval_s or 0) <= 280):
        fails.append("groups")
    disc = M.discovery(DAY)
    out["discovery_hours"] = len(disc["hours"])
    flutter = [p for p in disc["rhythm"]["peaks"] if abs(p["rate_hz"] / FLUTTER[2] - 1) < 0.1
               and p["band_hz"][0] < 3000 and p["band_hz"][1] > 2000]
    out["rhythm_flutter_peak"] = flutter[0] if flutter else None
    merged = [x for x in disc["rhythm"]["lines"] if abs(x["rate_hz"] / FLUTTER[2] - 1) < 0.1
              and x["band_hz"][0] < 3000 and x["band_hz"][1] > 2000]
    out["rhythm_flutter_line"] = merged[0] if merged else None
    same_rate = {}
    for x in disc["rhythm"]["lines"]:
        same_rate.setdefault(x["rate_hz"], []).append(x["band_hz"])
    touching = [r for r, bands in same_rate.items() if any(a[1] >= b[0] and b[1] >= a[0]
                                                           for i, a in enumerate(bands) for b in bands[i + 1:])]
    if len(disc["hours"]) != 24 or not flutter or not merged or touching or "–" not in merged[0]["text"]:
        fails.append("discovery")
    out["sim_seconds"] = round(sim["seconds"], 1)
    return out, fails


# ---- raw audio ---------------------------------------------------------------------------------------------

RAW_FS = 48000
RAW_T0 = DAY0 + 86400 + 3600.0                       # the next day, 01:00
RAW_LEN = 400
RAW_CLICKS = [20.0, 95.31, 200.77]
RAW_SPEECH = (120.0, 126.0)
RAW_BURST = (150.0, 160.0)
RAW_PROBE = 161.5
RAW_LINE = (3000.0, 0.0, 340.0)                     # confirming takes 5 minutes of presence
RAW_NEW_LINE = (5000.0, 230.0)                      # a loud line appears (an event while it is new)...
RAW_LINE_CLICKS = [245.0 + 3.0 * k for k in range(16)]     # ...and clicks during it are still events of their own


def raw_audio(n0: int, n: int) -> np.ndarray:
    """Deterministic synthetic room: white noise (sigma 0.01), a 3 kHz line, clicks, a burst, speech-like sound."""
    out = np.empty(n, np.float32)
    for a in range(n0, n0 + n, RAW_FS):
        sec = a // RAW_FS
        rng = np.random.default_rng(1000 + sec)
        x = rng.standard_normal(RAW_FS) * 0.01
        t = sec + np.arange(RAW_FS) / RAW_FS
        x += 0.003 * np.sin(2 * np.pi * RAW_LINE[0] * t) * (t < RAW_LINE[2])
        x += 0.05 * np.sin(2 * np.pi * RAW_NEW_LINE[0] * t) * (t >= RAW_NEW_LINE[1])
        for c in RAW_CLICKS + [RAW_PROBE] + RAW_LINE_CLICKS:
            i = int(round((c - sec) * RAW_FS))
            if 0 <= i < RAW_FS:
                x[i:i + 240] += rng.standard_normal(len(x[i:i + 240])) * 0.3
        b = (t >= RAW_BURST[0]) & (t < RAW_BURST[1])
        x[b] += rng.standard_normal(int(b.sum())) * 0.1
        s = (t >= RAW_SPEECH[0]) & (t < RAW_SPEECH[1])
        if s.any():
            ts = t[s] - RAW_SPEECH[0]
            ph = 2 * np.pi * (130 * ts - 130 * 0.03 / (2 * np.pi * 0.5) * np.cos(2 * np.pi * 0.5 * ts))
            v = np.zeros_like(ts)
            for k in range(1, 26):
                amp = sum(np.exp(-0.5 * ((130 * k - c) / 200) ** 2) for c in (500, 1500, 2500)) + 0.05
                v += amp * np.sin(k * ph)
            x[s] += 0.03 * v * np.maximum(0, np.sin(2 * np.pi * 4 * ts)) ** 0.7
        lo = max(a, n0) - a
        hi = min(a + RAW_FS, n0 + n) - a
        out[max(a, n0) - n0:max(a, n0) - n0 + hi - lo] = x[lo:hi]
    return out


def check_raw() -> tuple[dict, list]:
    out, fails = {}, []
    mon = M.Monitor(RAW_FS, name_sounds=False, keep_clips=True, clip_cap_mb=0.3)
    t_cpu = time.perf_counter()
    for k in range(RAW_LEN):
        mon.feed_audio(raw_audio(k * RAW_FS, RAW_FS), RAW_T0 + k)
    mon.close()
    out["raw_seconds_per_audio_minute"] = round((time.perf_counter() - t_cpu) / (RAW_LEN / 60), 3)
    f, bg = mon.background()
    expect = 10 * np.log10(4 * 0.01 ** 2 / RAW_FS)
    out["raw_background_db"] = round(float(np.nanmedian(bg[(f > 200) & (f < 15000)])), 2)
    out["raw_background_expected_db"] = round(float(expect), 2)
    if abs(out["raw_background_db"] - expect) > 1.5:
        fails.append("raw background level")
    evs = mon.events()
    truth = [(c, "click") for c in RAW_CLICKS] + [(RAW_SPEECH[0], "speech"), (RAW_BURST[0], "burst"),
                                                 (RAW_PROBE, "probe"), (RAW_NEW_LINE[1], "new line")]
    truth += [(c, "click during new line") for c in RAW_LINE_CLICKS]
    errs = {}
    for c, kind in truth:
        e = min(evs, key=lambda e: abs(e.start - RAW_T0 - c), default=None)
        err = abs(e.start - RAW_T0 - c) if e else np.inf
        errs[kind] = max(errs.get(kind, 0.0), round(float(err), 3))
        if err > 0.1:
            fails.append(f"raw {kind} start")
        elif (kind == "speech") != e.speech:
            fails.append(f"raw {kind} speech flag")
        elif kind == "speech" and (e.picture or e.clip):
            fails.append("raw speech saved")
    out["raw_start_errors_s"] = errs
    out["raw_events"] = [[round(e.start - RAW_T0, 3), round(e.duration_s, 3), e.group_name, e.speech,
                          bool(e.picture), bool(e.clip)] for e in evs]
    if len(evs) != len(truth):
        fails.append("raw event count")
    onset = min(evs, key=lambda e: abs(e.start - RAW_T0 - RAW_NEW_LINE[1]), default=None)
    out["raw_new_line_event_s"] = round(onset.duration_s, 2) if onset else None
    if onset is None or onset.duration_s > M.LINE_STEADY_S + 3:
        fails.append("new line event too long")
    clips = list(M.folder().glob("*/clips/*.flac"))
    out["raw_clips_saved"] = len(clips)
    out["raw_storage_text"] = mon.storage_text()
    if not clips or "limit reached" not in out["raw_storage_text"]:
        fails.append("keep clips / size cap")
    changes = [c for c in mon.take_new() if isinstance(c, M.LineChange)]
    out["raw_line_changes"] = [c.to_dict() for c in changes]
    on = [c for c in changes if c.kind == "appeared" and abs(c.freq_hz / RAW_LINE[0] - 1) < 0.03]
    off = [c for c in changes if c.kind == "disappeared" and abs(c.freq_hz / RAW_LINE[0] - 1) < 0.03]
    if not on or not off or abs(on[0].time - RAW_T0 - RAW_LINE[1]) > 10 or abs(off[0].time - RAW_T0 - RAW_LINE[2]) > 10:
        fails.append("raw line")
    return out, fails


def check_sink_thread() -> tuple[dict, list]:
    """The live path: MonitorSink.write on the caller's thread, analysis on the monitor's own thread."""
    out, fails = {}, []
    mon = M.Monitor(RAW_FS, name_sounds=False)
    mon.start()
    sink = mon.sink
    costs = []
    t_start = time.time()
    rng = np.random.default_rng(5)
    for k in range(120):                                # 12 s in 0.1 s blocks, at about real time
        x = (rng.standard_normal(4800) * 0.01).astype(np.float32)
        if k == 110:
            x[1000:1240] += (rng.standard_normal(240) * 0.3).astype(np.float32)
        c = time.perf_counter()
        sink.write(x)
        costs.append(time.perf_counter() - c)
        time.sleep(max(0.0, t_start + (k + 1) * 0.1 - time.time()))
    time.sleep(0.6)
    mon.pause()
    sink.write(np.zeros(4800, np.float32))
    out["sink_paused_inbox"] = len(mon._inbox)
    mon.close()
    out["sink_write_us_median"] = round(H.median(costs) * 1e6, 1)
    out["sink_events"] = len(mon.events())
    out["sink_background"] = mon.background() is not None
    if not mon.events() or not out["sink_background"] or out["sink_paused_inbox"] or out["sink_write_us_median"] > 500:
        fails.append("sink thread path")
    return out, fails


def check_naming() -> dict:
    from audiolab import sounds
    if not sounds.MODEL_FILE.exists():
        return {"naming": "model not downloaded: skipped"}
    mon = M.Monitor(RAW_FS, name_sounds=True)
    for k in range(110, 130):
        mon.feed_audio(raw_audio(k * RAW_FS, RAW_FS), RAW_T0 + 86400 + k)
    mon.close()
    return {"naming": [[e.group_name, e.speech, e.names] for e in mon.events()]}


def check_cli() -> tuple[dict, list]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(["monitor", "summary", "--since", "2026-10-01T00:00", "--until", "2026-10-02T00:00"])
    data = json.loads(buf.getvalue())
    events, lines = read_log(DAY)
    out = {"cli_exit": code, "cli_events": data["events"]["count"], "cli_groups": [g["text"] for g in data["groups"][:4]],
           "cli_steady_sources": len(data["steady_sources"]), "cli_correlations": data.get("correlations"),
           "cli_storage_mb": data["storage"]["total_mb"]}
    fails = []
    if code != 0 or data["events"]["count"] != len(events) or len(data["line_changes"]) != len(lines):
        fails.append("cli summary")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(["monitor", "summary", "--since", "2h"])
    out["cli_since_2h_ok"] = code == 0 and "events" in json.loads(buf.getvalue())
    if not out["cli_since_2h_ok"]:
        fails.append("cli --since 2h")
    return out, fails


def white(fs: int, sec: int, sigma: float = 0.01, line_hz: float = 0.0) -> np.ndarray:
    x = np.random.default_rng(3000 + sec).standard_normal(fs) * sigma
    if line_hz:
        x += 0.003 * np.sin(2 * np.pi * line_hz * (sec + np.arange(fs) / fs))
    return x.astype(np.float32)


def check_sessions() -> tuple[dict, list]:
    out, fails = {}, []
    t0 = RAW_T0 + 2 * 86400
    # 44.1 kHz: the rows above 0.45 x rate are unheard, not a steady sound just below them
    mon = M.Monitor(44100, name_sounds=False, folder=H.TMP / "s441")
    for k in range(420):
        mon.feed_audio(white(44100, k, line_hz=3000.0), t0 + k)
    mon.close()
    out["s441_steady_hz"] = [round(s.freq_hz) for s in mon.steady_sources()]
    if not out["s441_steady_hz"] or any(abs(f / 3000.0 - 1) > 0.03 for f in out["s441_steady_hz"]):
        fails.append("44.1 kHz: steady sounds other than the 3 kHz line")
    # a new rate (16 -> 48 kHz) relearns the background: no fake event over the rows the old rate couldn't hear
    mon = M.Monitor(16000, name_sounds=False, folder=H.TMP / "srate")
    for k in range(30):
        mon.feed_audio(white(16000, k), t0 + k)
    mon.sink_for(48000)
    for k in range(30, 70):
        mon.feed_audio(white(48000, k), t0 + k)
        if k == 32:
            out["srate_status"] = mon.status_text()
    mon.close()
    out["srate_events"] = [[round(e.start - t0, 2), round(e.duration_s, 1), round(e.above_db, 1)]
                           for e in mon.events() if e.start >= t0 + 30]
    if out["srate_events"] or "learning the room" not in out["srate_status"]:
        fails.append("rate change: the background is relearned")
    # pause, then the room (or the gain) is 15 dB louder: relearned, not one long event
    mon = M.Monitor(48000, name_sounds=False, folder=H.TMP / "spause")
    for k in range(30):
        mon.feed_audio(white(48000, k), t0 + k)
    mon.pause()
    mon.resume()
    t1 = t0 + 3600
    for k in range(30):
        mon.feed_audio(white(48000, k, sigma=0.01 * 10 ** (15 / 20)), t1 + k)
        if k == 2:
            out["spause_status"] = mon.status_text()
    mon.close()
    out["spause_events"] = [[round(e.start - t1, 2), round(e.duration_s, 1), round(e.above_db, 1)]
                            for e in mon.events() if e.start >= t1]
    if out["spause_events"] or "learning the room" not in out["spause_status"]:
        fails.append("pause/resume: the background is relearned")
    # an idle session, then the same hum heard again the next day, keep the earlier sighting in the summary
    root = H.TMP / "ssteady"
    rng = np.random.default_rng(4)
    r = nearest_row(987.0)

    def hum_session(start):
        mon = M.Monitor(48000, name_sounds=False, folder=root)
        for m in range(7):
            rows = FLOOR[None, :] + rng.normal(0, 1.0, (60 * FPS, M.NROWS)).astype(np.float32)
            rows[:, r] += 25.0
            mon.feed_frames(start + 60 * m, rows)
        mon.close()

    def day1():
        return [round(s["freq_hz"]) for s in M.summary(t0 + 400, t0 + 3600, root=root)["steady_sources"]]

    hum_session(t0)
    seen = {"session 1": day1()}
    M.Monitor(48000, name_sounds=False, folder=root).close()
    seen["idle session"] = day1()
    hum_session(t0 + 86400)
    seen["heard again next day"] = day1()
    M.Monitor(48000, name_sounds=False, folder=root).close()
    seen["idle session after"] = day1()
    saved = json.loads((root / "steady.json").read_text(encoding="utf-8"))["sources"]
    out["ssteady_day1_summary"] = seen
    out["ssteady_saved"] = [[round(s["freq_hz"]), s["first_seen_iso"], s["last_seen_iso"]] for s in saved]
    if any(len(v) != 1 or abs(v[0] / 987.0 - 1) > 0.03 for v in seen.values()):
        fails.append("later sessions drop earlier steady sources")
    if len(saved) != 1:
        fails.append("one saved entry per steady pitch")
    # 'today': more than 500 events, counted again after a restart, with the clips already on disk
    root = H.TMP / "stoday"
    today0 = dt.datetime.combine(dt.date.today(), dt.time()).timestamp() + 60
    day = time.strftime("%Y-%m-%d", time.localtime(today0))
    mon = M.Monitor(48000, name_sounds=False, folder=root)
    rows = FLOOR[None, :] + rng.normal(0, 1.0, (640 * FPS, M.NROWS)).astype(np.float32)
    for k in range(15, 635):
        rows[k * FPS + 10:k * FPS + 12] += 40.0
    mon.feed_frames(today0, rows)
    out["stoday_status"] = mon.status_text()
    mon.close()
    logged = sum('"kind": "event"' in x for x in (root / day / "events.jsonl").read_text(encoding="utf-8").splitlines())
    (root / day / "clips").mkdir()
    (root / day / "clips" / "earlier.flac").write_bytes(b"\0" * 3_000_000)
    mon = M.Monitor(48000, name_sounds=False, keep_clips=True, folder=root)
    out["stoday_restart_storage"] = mon.storage_text()
    mon.feed_frames(today0 + 1000, FLOOR[None, :] + rng.normal(0, 1.0, (15 * FPS, M.NROWS)).astype(np.float32))
    out["stoday_restart_status"] = mon.status_text()
    mon.close()
    out["stoday_logged"] = logged
    if logged != 620 or f"Listening: {logged} events today" not in out["stoday_status"]:
        fails.append("today's event count over 500")
    if f"Listening: {logged} events today" not in out["stoday_restart_status"]:
        fails.append("today's event count after a restart")
    if f"{logged} pictures" not in out["stoday_restart_storage"] or "clips 3 of" not in out["stoday_restart_storage"]:
        fails.append("today's storage and clips after a restart")
    return out, fails


def main():
    facts, fails = {}, []
    sim = simulate_day()
    o, f = check_day(sim)
    facts.update(o)
    fails += f
    o, f = check_raw()
    facts.update(o)
    fails += f
    o, f = check_sink_thread()
    facts.update(o)
    fails += f
    o, f = check_cli()
    facts.update(o)
    fails += f
    o, f = check_sessions()
    facts.update(o)
    fails += f
    facts.update(check_naming())
    facts["runtime_s"] = round(time.perf_counter() - CLOCK0, 1)
    facts["failed"] = fails
    H.report("monitor_24h", not fails, **facts)


if __name__ == "__main__":
    main()
