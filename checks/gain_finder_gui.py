"""Gain finder window and headroom readout (audiolab/gainfinder_window.py) in an offscreen live window.

The fake mic is `gainfinder.simulate_recording` at the knob gain the check sets before each step (an electronic floor
after the knob, white room + mic noise before it), plus the 1 kHz tone ONLY while the gain finder's own tone stream
is actually playing on the fake speakers (its newest played block sets the tone's level), so the recordings prove
the tone was on while recording and off in between. The loud step plays `simulate_loud`. Asserts:
- the recommendation and per-mark numbers equal `gainfinder.analyse` on the same scenario (+-0.5 dB) and the
  analytic expectation (the knee at 3/4, stepped down to 1/2 for the loud sounds);
- plots, table and verdict shown (the reasoning in the verdict's info tip, one short line under it; all five rows
  without scrolling); Redo replaces a mark and clears the recommended mark while re-measuring (TW-18);
  one WAV per mark under the temp folder and no loud audio;
- the loud-sounds card says "Leave the knob at MIN" on the first pass and "Turn the gain knob back to MIN" when
  reached by Redo (from the result) or Back (from 1/4);
- Start refuses during an experiment run, stops a playing manual tone (saying so on the first step only), pauses the
  Room monitor (resumed after), hides the progress track until Record, and locks chat Send until the run ends;
- a damaged gain/tone_db (abc, nan, inf, out of range) opens at the default quiet tone (CODE-11);
- Done shows the headroom readout and gain/show_headroom survives reopening the gain finder and the live window; the
  Mic page says "Last: knob at <mark> · <day> <month> <time>" with the verdict as its tooltip;
- the readout, rounded down so number and colour agree: bursts of -6.2 / -5.7 / -3 / 0 dBFS -> 'Headroom 6 dB' (muted)
  / '5 dB' (amber) / '3 dB' (amber) / '0 dB (clipped)' (red), all at one width; 60 s of audio later back above 6 dB
  and muted; under 0.1 ms per _tick; digital silence -> 'Headroom — (silent)' (muted);
- Cancel right after Start says nothing was recorded (no folder named);
- closing mid-recording stops the tone and removes the sink, keeping the finished marks;
- the tone unheard at MIN (TW-05): the run stays on MIN with one amber line and the Test tone box, which sets the
  run's level; a measuring failure shows amber without "[Errno 28]".
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import re
import time

import numpy as np
import soundfile as sf
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor

from audiolab import gainfinder as gf
from audiolab import gainfinder_window as gfw
from audiolab import theme

T_START = time.perf_counter()
H.SPEED[0] = 4.0
RECORD_S, LOUD_S, SETTLE_S = 3.0, 2.0, 0.4
GAINS = {"min": 0.0, "1/4": 12.0, "1/2": 24.0, "3/4": 36.0, "max": 48.0}     # the knob's true gain at each mark
NOISE = {"room_dbfs": -128.0, "room_slope_db_per_oct": 0.0, "self_noise_dbfs": -128.0, "adc_noise_dbfs": -100.0}
MIC_TONE_DB = [-90.0]           # the speakers' tone at the mic at gain 0 (when they play gf.TONE_DB)
LOUD_PEAK_DB = -35.0            # the user's loud sounds at gain 0
LOOP_S = 4.0
BURSTS = ((-6.2, "Headroom 6 dB", theme.MUTED), (-5.7, "Headroom 5 dB", theme.WARN),
          (-3.0, "Headroom 3 dB", theme.WARN), (0.0, "Headroom 0 dB (clipped)", theme.BAD))

failures: list[str] = []
facts: dict = {}


def need(ok, what: str) -> None:
    if not ok:
        failures.append(what)


def wait(cond, limit_s: float = 60.0) -> bool:
    t0 = time.perf_counter()
    while not cond() and time.perf_counter() - t0 < limit_s:
        H.run_for(0.05)
    return bool(cond())


repo = Path(__file__).resolve().parent.parent


def repo_files() -> dict:
    out = {}
    for name in ("recordings", "pictures"):
        d = repo / name
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    out[str(p)] = p.stat().st_mtime_ns
    ini = repo / "settings.ini"
    if ini.exists():
        out[str(ini)] = ini.stat().st_mtime_ns
    return out


# ---- the scenario's sound --------------------------------------------------------------------------------------
LOOPS = {g: gf.simulate_recording(g, LOOP_S, H.FS, tone_dbfs=None, seed=1 + i, **NOISE).astype(np.float32)
         for i, g in enumerate(sorted(set(GAINS.values())))}
LOUD = gf.simulate_loud(0.0, LOUD_S, H.FS, peak_dbfs=LOUD_PEAK_DB, seed=3, **NOISE).astype(np.float32)
KNOB = [0.0]                    # the knob's gain now (dB)
MODE = ["quiet"]                # "quiet" or "loud"
BURST = [None, 0.0]             # [sample index where the burst starts (None: none; -1: next block), its peak dBFS]
NOW = [0]                       # the newest mic sample index
SILENT = [False]                # the mic delivers exact zeros (muted in Windows)
LOG: list[tuple] = []           # (take no., kept, tone level ratio) per mic block while a gain-finder take is listening
TAKES: list = []                # every take seen, in order (held, so takes are numbered by position, never by id())
WIN = [None]


def tone_ratio() -> float:
    """The gain finder's tone as the fake speakers play it now: 1 = fully on at its level, 0 = off."""
    gw = getattr(WIN[0], "gain_window", None)
    st = getattr(getattr(gw, "tone", None), "_stream", None)
    if st is None or not st.active or not st.played:
        return 0.0
    return float(np.max(np.abs(st.played[-1][:, 0]))) / 10 ** (gw.tone_db / 20)


def mic(n0: int, n: int) -> np.ndarray:
    g = KNOB[0]
    idx = n0 + np.arange(n)
    if MODE[0] == "loud":
        x = LOUD[idx % len(LOUD)].copy()            # the loop is exactly one take long: the take sees all of it
    else:
        x = LOOPS[g][idx % len(LOOPS[g])].copy()
    r = tone_ratio()
    if r > 0:
        x += (r * 10 ** ((MIC_TONE_DB[0] + g) / 20) * np.sin(2 * np.pi * gf.TONE_HZ * idx / H.FS)).astype(np.float32)
    if BURST[0] == -1:
        BURST[0] = n0
    if BURST[0] is not None and BURST[0] <= n0 < BURST[0] + int(0.05 * H.FS):
        t = (idx - BURST[0]) / H.FS
        # replaces the room's sound (whole blocks), so the minute's peak is exactly the burst's level
        x = (10 ** (BURST[1] / 20) * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    win = WIN[0]
    if win is not None:
        take = next((s for s in list(win.engine.sinks) if isinstance(s, gfw.Take)), None)
        if take is not None:
            n_take = next((i for i, t in enumerate(TAKES) if t is take), len(TAKES))
            if n_take == len(TAKES):
                TAKES.append(take)
            LOG.append((n_take, take.count >= take.skip, r, MODE[0]))
    if SILENT[0]:
        x = np.zeros_like(x)
    NOW[0] = n0 + n
    return x


# ---- the reference: the engine on the same scenario -----------------------------------------------------------
ref_pos = [gf.measure_position(gf.simulate_recording(GAINS[p], RECORD_S, H.FS, tone_dbfs=MIC_TONE_DB[0], seed=0,
                                                     **NOISE), H.FS, p) for p in gf.POSITIONS]
ref_loud = gf.measure_loud(gf.simulate_loud(0.0, LOUD_S, H.FS, peak_dbfs=LOUD_PEAK_DB, seed=0, **NOISE), H.FS,
                           ref_pos[0])
ref = gf.analyse(ref_pos, ref_loud, "min")


def analytic_mark() -> str:
    """Tone above floor from the levels alone (white noise; the converter's floor after the knob), the 'stops
    improving' rule, then the step down for the loud sounds."""
    pre = 10 * np.log10(10 ** (NOISE["room_dbfs"] / 10) + 10 ** (NOISE["self_noise_dbfs"] / 10))
    taf = {p: MIC_TONE_DB[0] + g - 10 * np.log10(10 ** ((pre + g) / 10) + 10 ** (NOISE["adc_noise_dbfs"] / 10))
           for p, g in GAINS.items()}
    order = list(gf.POSITIONS)
    best = next(p for i, p in enumerate(order) if all(taf[q] - taf[p] < gf.STOP_IMPROVING_DB for q in order[i + 1:]))
    ok = [p for p in order[:order.index(best) + 1] if LOUD_PEAK_DB + GAINS[p] <= -gf.HEADROOM_LIMIT_DB]
    facts["analytic_taf_rel_db"] = {p: round(float(v - taf["min"]), 1) for p, v in taf.items()}
    return ok[-1] if ok else "min"


expected = analytic_mark()
facts["expected_mark"] = expected
facts["reference"] = {"recommended": ref.recommended, "best": ref.best, "verdict": ref.verdict}

before = repo_files()
win = H.make_window(mic)
WIN[0] = win
H.run_for(1.5)
mon = win.monitor_gui
facts["readout_default_hidden"] = not win.headroom_readout.action.isVisible()
need(not win.headroom_readout.action.isVisible() and not win.gain_show.isChecked(),
     "the headroom readout is off by default")
need(not mon.paused, "the Room monitor runs before the gain finder")

# ---- a damaged gain/tone_db opens at the default quiet tone, not the loudest (CODE-11) ----------------------------
saved_settings = win.settings
damaged = {}
for raw in ("abc", "nan", "inf", "-200", "0", "-55"):
    ini = H.TMP / f"tone-{len(damaged)}.ini"
    ini.write_text(f"[gain]\ntone_db={raw}\n", encoding="utf-8")
    win.settings = QSettings(str(ini), QSettings.Format.IniFormat)
    probe = gfw.GainFinderWindow(win)
    damaged[raw] = probe.tone_spin.value()
    probe.close()
    probe.deleteLater()
win.settings = saved_settings
H.app().processEvents()
facts["damaged_tone_db"] = damaged
need(all(v == gf.TONE_DB for k, v in damaged.items() if k != "-55") and damaged["-55"] == -55.0,
     "a damaged or out-of-range gain/tone_db opens at the default tone; a valid one is kept")

# ---- Start: refused during an experiment run; stops a manual tone; pauses the Room monitor --------------------------
gw = gfw.open_for(win)
gw.record_s, gw.loud_s, gw.settle_s = RECORD_S, LOUD_S, SETTLE_S
gw.resize(1280, 720)                # the smallest supported screen: the table must show all five rows there
need(all(b is not None and b.accessibleName() == "Test tone" for b in (gw.tone_spin, getattr(gw, "step_tone", None))),
     "the Test tone boxes have an accessible name")
need(all(p.focusPolicy() == Qt.FocusPolicy.NoFocus and p.accessibleName()
         for p in (gw.snr_plot, gw.loud_plot, gw.floor_plot)), "the plots are named and out of the Tab chain")
chat = win.chat_gui
chat.text.setText("hi")
need(chat.send_btn.isEnabled(), "chat Send is enabled with a message typed and nothing running")


class _Run:                        # an experiment run in progress (only for the refusal; removed before any tick)
    on_since, running = None, True


win.run = _Run()
refused = not gw.start()
facts["refused_note"] = gw.setup_note.text()
win.run = None
need(refused and gw.step == "setup" and "experiment" in gw.setup_note.text().lower(),
     "Start refuses while an experiment run is active")
win.toggle_tone()
H.run_for(0.3)
manual_on = win.tone.playing
need(gw.start(), "Start works")
facts["started_note"] = gw.started_note
need(manual_on and not win.tone.playing and "Play a tone tool" in gw.started_note,
     "Start stops a playing manual tone and says so")
need(mon.paused, "the Room monitor is paused during the run")
need(gw.session is not None and gw.step == "min", "Start opens a session at MIN")
need(not chat.send_btn.isEnabled() and "Gain finder" in chat.send_btn.toolTip(),
     "chat Send is locked as soon as the gain finder starts (CODE-05)")
need(not gw.progress.isVisibleTo(gw), "no progress track before Record")

# ---- the marks (1/2 first recorded with the knob left at 1/4, then redone) -----------------------------------------
between: list[float] = []
monitor_paused: list[bool] = []
take_ms: dict = {}


def record(step: str, gain: float, mode: str = "quiet") -> None:
    need(gw.step == step, f"the window asks for {step} (it shows {gw.step})")
    KNOB[0], MODE[0] = gain, mode
    t0 = time.perf_counter()
    started = gw.record()
    need(started, f"Record starts at {step}")
    monitor_paused.append(mon.paused)
    wait(lambda: not gw.busy, 60.0)
    take_ms[step] = round(time.perf_counter() - t0, 2)
    H.run_for(0.3)                                  # between steps: the tone must be off
    between.append(tone_ratio())
    need(not gw.tone.playing, f"the tone is off after {step}")


record("min", GAINS["min"])
need(gw.started_note == "" and "Turned off" not in gw.mark_text.text(),
     "'Turned off the Play a tone tool…' shows on the first step only")
facts["loud_text_first_pass"] = gw.step_text.text()
need(gw.step_text.text().startswith("Leave the knob at MIN"), "the first pass asks to leave the knob at MIN")
record("loud", GAINS["min"], "loud")
record("1/4", GAINS["1/4"])
record("1/2", GAINS["1/4"])                      # forgot to turn the knob
record("3/4", GAINS["3/4"])
record("max", GAINS["max"])
need(gw.step == "result" and gw.result is not None, "the result shows after MAX")
need(not mon.paused, "the Room monitor resumes at the result")
need(chat.send_btn.isEnabled(), "chat Send is enabled again at the result")
wrong = next(p for p in gw.result.positions if p.position == "1/2").tone_above_floor_db
# Redo the loud sounds from the result (the knob is at MAX): it must ask for MIN again
need(gw.redo("loud") and gw.step == "loud", "Redo goes back to the loud sounds")
facts["loud_text_redo"] = gw.step_text.text()
need(gw.step_text.text().startswith("Turn the gain knob back to MIN"),
     "Redo of the loud sounds asks to turn back to MIN")
green = [r for r in range(gw.table.rowCount())
         if gw.table.item(r, 0).foreground().color().name() == QColor(theme.GOOD).name()]
facts["redo_marks"] = {"star": len(gw.snr_mark.getData()[0]), "label": gw.snr_text.toPlainText(), "green_rows": green}
need(len(gw.snr_mark.getData()[0]) == 0 and len(gw.loud_mark.getData()[0]) == 0
     and gw.snr_text.toPlainText() == "" and not green,
     "Redo from the result clears the recommended star, label and green row (TW-18)")
need(not chat.send_btn.isEnabled(), "chat Send is locked again while redoing a mark")
need(gw.redo("1/2") and gw.step == "1/2", "Redo goes back to 1/2")
record("1/2", GAINS["1/2"])
redone = next(p for p in gw.result.positions if p.position == "1/2").tone_above_floor_db
ref_half = ref_pos[2].tone_above_floor_db
facts["redo_1_2_taf_db"] = {"before": round(wrong, 2), "after": round(redone, 2), "reference": round(ref_half, 2)}
need(abs(redone - ref_half) <= 0.5 and abs(wrong - ref_half) > 3.0, "Redo replaces the 1/2 mark")
need(gw.step == "result", "after the redo the result shows again")
need(all(monitor_paused), "the Room monitor is paused while recording (including the redo)")

# ---- the tone: on while recording, off between steps and for the loud sounds --------------------------------------
takes: dict = {}
for take, kept, r, mode in LOG:
    takes.setdefault(take, {"mode": mode, "kept": []})
    if kept:
        takes[take]["kept"].append(r)
quiet = [min(t["kept"]) for t in takes.values() if t["mode"] == "quiet" and t["kept"]]
loud = [max(t["kept"]) for t in takes.values() if t["mode"] == "loud" and t["kept"]]
facts["tone"] = {"takes": len(takes), "quiet_min_ratio": [round(v, 3) for v in quiet],
                 "loud_max_ratio": [round(v, 3) for v in loud], "between": [round(v, 3) for v in between]}
need(len(quiet) == 6 and min(quiet) > 0.95, "the tone plays at its level throughout every quiet recording")
need(len(loud) == 1 and loud[0] == 0.0, "no tone during the loud sounds")
need(max(between) == 0.0, "the tone is off between steps")

# ---- the result equals the engine on the same scenario -----------------------------------------------------------
res = gw.result
diffs = {}
for p in res.positions:
    q = next(r for r in ref.positions if r.position == p.position)
    diffs[p.position] = {
        "taf": round(p.tone_above_floor_db - q.tone_above_floor_db, 2),
        "floor": round(p.floor_at_tone_db - q.floor_at_tone_db, 2),
        "gain": round((res.gain_db[p.position] or 0.0) - (ref.gain_db[p.position] or 0.0), 2),
        "loud": round((res.predicted_loud_peak_dbfs[p.position] or 0.0) - (ref.predicted_loud_peak_dbfs[p.position]
                                                                        or 0.0), 2),
        "peak": round(p.peak_dbfs - q.peak_dbfs, 2)}
facts["diff_vs_reference_db"] = diffs
facts["result"] = {"recommended": res.recommended, "best": res.best, "headroom_checked": res.headroom_checked,
                   "verdict": res.verdict, "lines": res.lines, "notes": res.notes,
                   "taf_db": {p.position: round(p.tone_above_floor_db, 1) for p in res.positions},
                   "gain_db": {k: (round(v, 1) if v is not None else None) for k, v in res.gain_db.items()},
                   "loud_peak_dbfs": {k: (round(v, 1) if v is not None else None)
                                      for k, v in res.predicted_loud_peak_dbfs.items()}}
need(len(res.positions) == 5, "all five marks measured")
need(all(abs(d[k]) <= 0.5 for d in diffs.values() for k in ("taf", "floor", "gain", "loud")),
     "per-mark numbers equal the engine's on the same scenario (+-0.5 dB)")
need(all(abs(d["peak"]) <= 1.0 for d in diffs.values()), "loudest peaks within 1 dB of the engine's")
need(res.recommended == ref.recommended == expected, "the recommendation equals the engine's and the analytic mark")
need(res.best == ref.best == "3/4" and res.headroom_checked, "best 3/4 by the tone, stepped down for the loud sounds")

# ---- plots, table, verdict ---------------------------------------------------------------------------------------------
H.app().processEvents()
sx, sy = gw.snr_curve.getData()
mx, my = gw.snr_mark.getData()
lx, ly = gw.loud_curve.getData()
floors = {p: len(c.getData()[0]) if c.getData()[0] is not None else 0 for p, c in gw.floor_curves.items()}
rec_i = list(gf.POSITIONS).index(res.recommended)
table = [[gw.table.item(r, c).text() for c in range(gw.table.columnCount())] for r in range(gw.table.rowCount())]
facts["shown"] = {"snr_points": len(sx), "mark_x": list(mx), "loud_points": len(lx), "floor_points": floors,
                  "limit_line": gw.limit_line.value(), "table": table, "verdict": gw.verdict_label.text()}
need(len(sx) == 5 and np.allclose(sy, [p.tone_above_floor_db for p in res.positions]), "tone-above-floor plot drawn")
need(list(mx) == [rec_i], "the recommended mark is highlighted")
need(len(lx) == 5 and abs(gw.limit_line.value() + gf.HEADROOM_LIMIT_DB) < 1e-9, "loud-peak plot with the -6 dBFS line")
need(all(n > 5 for n in floors.values()), "a floor curve per mark")
need(len(table) == 5 and table[rec_i][0] == gf.label(res.recommended), "the table has a row per mark")
tip = getattr(gw, "verdict_tip", None)
facts["shown"]["result_line"] = gw.lines_label.text()
need(gw.result_card.isVisible() and gw.verdict_label.text() == res.verdict and res.lines and gw.lines_label.text()
     and tip is not None and all(t in tip.toolTip() for t in res.lines),
     "the verdict, one short line and the reasoning in the verdict's info tip")
need(gw.table.verticalScrollBar().maximum() == 0, "the table shows all five marks without scrolling")

# ---- the session folder ------------------------------------------------------------------------------------------------
folder = gw.session.path
wavs = sorted(folder.glob("*.wav"))
lengths = [round(sf.info(str(p)).frames / H.FS, 2) for p in wavs]
facts["session"] = {"folder": str(folder.relative_to(H.TMP)), "files": sorted(p.name for p in folder.iterdir()),
                    "wav_s": lengths}
need(folder.resolve().is_relative_to(H.TMP.resolve()), "the session is saved under the temp folder")
need(len(wavs) == 5 and all(abs(s - RECORD_S) < 0.05 for s in lengths), "one WAV per mark (the redo replaced 1/2)")
need(not any("loud" in p.name.lower() for p in wavs), "the loud sounds' audio isn't saved")
need((folder / "session.json").is_file(), "session.json saved")

# ---- Done: the readout on, remembered --------------------------------------------------------------------------------
need(gw.finish(), "Done works")
H.run_for(0.5)
need(win.gain_window is None, "Done closes the gain finder")
need(win.headroom_readout.action.isVisible() and win.headroom_readout.label.isVisible(), "Done shows the readout")
need(win.settings.value(gfw.SHOW_KEY, False, type=bool) and win.gain_show.isChecked(), "gain/show_headroom saved")
last_ok = re.fullmatch(rf"Last: knob at {re.escape(gf.label(res.recommended))} · \d{{1,2}} [A-Z][a-z]{{2}} \d\d:\d\d",
                       win.gain_last_label.text())
facts["last_label"] = [win.gain_last_label.text(), win.gain_last_label.toolTip()]
need(last_ok and win.gain_last_label.toolTip() == res.verdict,
     "the Mic page shows 'Last: knob at <mark> · <date>' with the verdict as its tooltip")
saved_last = win.settings.value(gfw.LAST_KEY, "", type=str)
gfw.show_last(win, "Set the knob to 3/4 (headroom not checked: watch the headroom readout). (2026-11-05 00:31)")
old_ok = (win.gain_last_label.text() == "Last: knob at 3/4 · 5 Nov 00:31"
          and win.gain_last_label.toolTip() == "Set the knob to 3/4 (headroom not checked: watch the headroom readout).")
gfw.show_last(win, "Set the knob to at least 1/4 (higher marks weren't measured). (2026-01-09 21:05)")
old_ok &= win.gain_last_label.text() == "Last: knob at 1/4 · 9 Jan 21:05"
gfw.show_last(win, "No recommendation: the test tone wasn't heard cleanly at any mark. (2026-11-05 00:31)")
old_ok &= win.gain_last_label.text() == "Last: no recommendation · 5 Nov 00:31"
gfw.show_last(win, saved_last)
need(old_ok, "a saved gain/last value reads as 'Last: knob at 3/4 · 5 Nov 00:31'")
need(not mon.paused, "the Room monitor runs after Done")
gw2 = gfw.open_for(win)
H.run_for(0.3)
need(win.gain_show.isChecked() and win.headroom_readout.action.isVisible() and gw2.step == "setup",
     "reopening the gain finder keeps the readout on")
gw2.close()
H.run_for(0.3)

# ---- the headroom readout ---------------------------------------------------------------------------------------------
KNOB[0], MODE[0] = GAINS["min"], "quiet"
H.run_for(0.5)
tick_s: list[float] = []
_tick = gfw.tick


def timed_tick(w) -> None:
    t0 = time.perf_counter()
    _tick(w)
    tick_s.append(time.perf_counter() - t0)


gfw.tick = timed_tick
r = win.headroom_readout
bursts = []
widths = []
for level, want, colour_want in BURSTS:       # each louder than the last, so each sets the minute's peak
    BURST[1] = level
    BURST[0] = -1
    got = wait(lambda w=want: r.label.text() == w, 5.0)
    H.run_for(0.6)                           # it stays (and isn't replaced by a rounding of the same peak)
    text, colour = r.label.text(), r.shown[1]
    bursts.append([level, text, colour])
    widths.append(r.label.width())
    need(got and text == want and colour == colour_want and colour_want in r.label.styleSheet(),
         f"a {level:g} dBFS burst: '{want}' in {colour_want}")
burst_at = BURST[0]
t_wait = time.perf_counter()
wait(lambda: NOW[0] - burst_at > (gf.HEADROOM_WINDOW_S + 2.0) * H.FS, 60.0)
H.run_for(0.6)
after_text, after_colour = r.label.text(), r.shown[1]
gfw.tick = _tick
try:
    after_db = float(after_text.split()[1])
except (IndexError, ValueError):
    after_db = float("nan")
ticks = np.array(tick_s) * 1000
facts["headroom"] = {"bursts": bursts, "after_60s": [after_text, after_colour],
                     "wall_s_for_62s_audio": round(time.perf_counter() - t_wait, 1),
                     "tick_ms": {"n": len(ticks), "mean": round(float(ticks.mean()), 4),
                                 "p95": round(H.pct(ticks, 95), 4), "max": round(float(ticks.max()), 3)}}
need(after_db >= gf.HEADROOM_LIMIT_DB and after_colour == theme.MUTED, "60 s of audio later: above 6 dB, muted")
need(len(ticks) > 100 and ticks.mean() < 0.1 and H.pct(ticks, 95) < 0.1, "readout costs under 0.1 ms per _tick")

# digital silence (exact zeros): no number, not "Headroom 200 dB"
SILENT[0] = True
H.run_for(0.3)
r.attach()                                    # a fresh minute: only zeros in it
got = wait(lambda: r.label.text() == "Headroom — (silent)", 5.0)
facts["headroom"]["silent"] = [r.label.text(), r.shown[1]]
widths.append(r.label.width())
facts["headroom"]["widths"] = widths
need(got and r.shown[1] == theme.MUTED, f"digital silence shows 'Headroom — (silent)', not '{r.label.text()}'")
need(len(set(widths)) == 1, f"the readout keeps one width in every state ({widths})")
SILENT[0] = False
H.run_for(0.3)
r.attach()

# ---- closing mid-recording -----------------------------------------------------------------------------------------
gw = gfw.open_for(win)
gw.record_s, gw.loud_s, gw.settle_s = RECORD_S, LOUD_S, SETTLE_S

# Cancel right after Start: nothing recorded, no folder to point at
need(gw.start(), "a run starts")
empty = gw.session.path
gw.cancel()
facts["cancel_at_start"] = gw.setup_note.text()
need(not empty.exists() and "Nothing was recorded" in gw.setup_note.text() and str(empty) not in gw.setup_note.text(),
     "Cancel before any mark says nothing was recorded (no folder)")
need(gw.start(), "a second run starts")
record("min", GAINS["min"])
KNOB[0] = GAINS["1/4"]
need(gw.skip_loud(), "Skip the loud sounds")
wait(lambda: not gw.busy and gw.step == "1/4", 20.0)
# Back from 1/4 (the knob already turned to 1/4) to the loud sounds: it must ask for MIN again
need(gw.back() and gw.step == "loud" and gw.step_text.text().startswith("Turn the gain knob back to MIN"),
     "Back to the loud sounds asks to turn back to MIN")
need(gw.redo("1/4") and gw.step == "1/4", "Redo returns to 1/4")
need(gw.record(), "recording 1/4")
H.run_for(0.5)
take = gw._take[1] if gw._take is not None else None
stream = gw.tone._stream
need(take is not None and take in win.engine.sinks and stream is not None and stream.active, "recording mid-way")
folder2 = gw.session.path
gw.close()
H.run_for(0.5)
facts["closed_mid_run"] = {"stream_active": bool(stream.active), "sink_in_engine": take in win.engine.sinks,
                           "files": sorted(p.name for p in folder2.iterdir()) if folder2.exists() else []}
need(not stream.active and tone_ratio() == 0.0, "closing mid-run stops the tone")
need(take not in win.engine.sinks, "closing mid-run removes the sink")
need(len(list(folder2.glob("*.wav"))) == 1 and (folder2 / "session.json").is_file(), "the finished mark stays saved")
need(not mon.paused, "the Room monitor resumes after closing mid-run")
need(chat.send_btn.isEnabled(), "chat Send is enabled again after closing mid-run")

# ---- the test tone unheard at MIN (TW-05), a measuring failure (TW-20) ----------------------------------------------
gw = gfw.open_for(win)
gw.record_s, gw.loud_s, gw.settle_s = RECORD_S, LOUD_S, SETTLE_S
need(gw.start(), "a run starts (speakers too quiet)")
MIC_TONE_DB[0] = -200.0
record("min", GAINS["min"])
step_tone = getattr(gw, "step_tone", None)
row = getattr(gw, "step_tone_row", None)
facts["tone_missing"] = {"step": gw.step, "message": gw.progress_text.text(),
                         "style": gw.progress_text.styleSheet(), "box": row is not None and row.isVisibleTo(gw)}
need(gw.step == "min" and gw.progress_text.text() == "Couldn't hear the test tone: turn the speakers up or raise Test "
     "tone, then Record again." and theme.WARN in gw.progress_text.styleSheet() and row is not None
     and row.isVisibleTo(gw),
     "tone not found at MIN: the run stays on MIN with an amber line and the Test tone box")
if step_tone is not None:
    step_tone.setValue(-30.0)
need(gw.tone_db == -30.0 and gw.session.tone_db == -30.0 and gw.tone_spin.value() == -30.0,
     "the step card's Test tone box sets the run's tone level")
MIC_TONE_DB[0] = -90.0                         # the speakers turned up
record("min", GAINS["min"])
need(gw.step == "loud" and not gw.progress_text.isVisibleTo(gw) and row is not None and not row.isVisibleTo(gw),
     "with the tone heard at MIN the run moves on and the Test tone box goes")
need(gw.skip_loud(), "Skip the loud sounds")
wait(lambda: not gw.busy and gw.step == "1/4", 20.0)
add_position = gf.Session.add_position


def full_disk(self, *a, **k):
    raise OSError(28, "No space left on device")


gf.Session.add_position = full_disk
KNOB[0] = GAINS["1/4"]
need(gw.record(), "recording 1/4 (the disk is full)")
wait(lambda: not gw.busy, 20.0)
gf.Session.add_position = add_position
facts["measure_failed"] = [gw.progress_text.text(), gw.progress_text.styleSheet()]
need(gw.step == "1/4" and gw.progress_text.text() == "Couldn't measure 1/4: No space left on device"
     and theme.WARN in gw.progress_text.styleSheet(), "a measuring failure shows in amber without '[Errno 28]'")
gw.close()
H.run_for(0.3)

# ---- reopening the live window keeps gain/show_headroom ------------------------------------------------------------
path = Path(win.settings.fileName())
win.close()
H.app().processEvents()
from audiolab import live_window  # noqa: E402

win2 = live_window.LiveWindow(path)
WIN[0] = win2
win2.resize(2560, 1400)
win2.show()
H.run_for(1.0)
need(win2.gain_show.isChecked() and win2.headroom_readout.action.isVisible(), "the readout is still on after reopening")
last_ok = re.fullmatch(rf"Last: knob at {re.escape(gf.label(res.recommended))} · \d{{1,2}} [A-Z][a-z]{{2}} \d\d:\d\d",
                       win2.gain_last_label.text())
need(last_ok and win2.gain_last_label.toolTip() == res.verdict, "the last recommendation is remembered")
facts["reopened"] = {"label": win2.headroom_readout.label.text(), "last": win2.gain_last_label.text()}
win2.close()

need(repo_files() == before, "nothing written to the repo's recordings/, pictures/ or settings.ini")
facts["take_wall_s"] = take_ms
facts["runtime_s"] = round(time.perf_counter() - T_START, 1)
H.report("gain_finder_gui", not failures, failures=failures, **facts)
