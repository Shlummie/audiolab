"""Room monitor in the live window (audiolab/monitor_gui.py): an offscreen live window fed a synthetic room
(noise, a 120 Hz hum and a 1 kHz tone from the start, a click every 2 s from 11 s, a steady 3.1 kHz line from
20 s).

Asserts: the chip says 'Monitoring' while the mic is open and the monitor's sinks are in the engine; the
Unusual colour mode, fed from the running monitor's background, shows the new 3.1 kHz line bright while the
room (noise, the old 120 Hz / 1 kHz lines) stays black; the Room monitor window starts hidden and More → Room
monitor… shows it with the discovery views; the line appears in its steady list
(picking it fills in its 3.1 kHz pitch to test against the grid) and is marked on the timeline near 20 s; the
clicks are grouped with a count and a typical interval ('under 1 s apart' below a second); pitch ranges read
'39 Hz–20.2 kHz' / '5–6.7 kHz'; neighbouring rhythm bands sharing a rate merge into one line; the status counts
the steady sounds heard now; the empty Steady sounds and Sounds that stood out tables show a muted line and are
named after their sections; the hours picture has panel titles, hour ticks, pitch labels and its dB range; a hum
log under 2 minutes shows 'Collecting…' and the hum axis reads HH:MM; defaults (keep clips off, don't save speech
on); Pause (chip link) takes the sinks out of the engine, the chip says 'Monitoring paused' and nothing more is
analysed or saved; the More-menu action resumes; opening the mic again makes the monitor relearn the room; files
only under the temp folder (features, event log); GUI time per one-second poll.

The only shortcut: a steady line counts as confirmed after 20 s present (monitor.LINE_CONFIRM) instead of
the 5 minutes the app uses, so the check takes about 75 s.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import re
import time

import numpy as np
from PySide6.QtGui import QColor

from audiolab import monitor, monitor_gui
from audiolab.dsp import UNUSUAL
from audiolab.spectrogram import QUANT

T_START = time.perf_counter()
LINE_HZ, LINE_FROM_S = 3100.0, 20.0
CLICK_EVERY_S, CLICK_FROM_S = 2.0, 11.0
monitor.LINE_CONFIRM = 20

_rng = np.random.default_rng(7)
_click = (np.random.default_rng(3).standard_normal(int(0.03 * H.FS)) * np.exp(-np.arange(int(0.03 * H.FS))
                                                                             / (0.008 * H.FS))).astype(np.float32)


def room(n0: int, n: int) -> np.ndarray:
    t = (n0 + np.arange(n)) / H.FS
    x = 0.002 * _rng.standard_normal(n)
    x += 0.004 * np.sin(2 * np.pi * 120.0 * t) + 0.002 * np.sin(2 * np.pi * 1000.0 * t)
    x += np.where(t >= LINE_FROM_S, 0.003, 0.0) * np.sin(2 * np.pi * LINE_HZ * t)
    period, first, m = int(CLICK_EVERY_S * H.FS), int(CLICK_FROM_S * H.FS), len(_click)
    for k in range(max(0, (n0 - m - first) // period), max(0, (n0 + n - first) // period + 1)):
        a = first + k * period - n0                 # the click's start in this block
        lo, hi = max(a, 0), min(a + m, n)
        if hi > lo:
            x[lo:hi] += 0.2 * _click[lo - a:hi - a]
    return x.astype(np.float32)


failures: list[str] = []
facts: dict = {}


def need(ok, what: str) -> None:
    if not ok:
        failures.append(what)


def audio_s(win) -> float:
    return win.timeline.now if win.timeline is not None else 0.0


def run_until(win, t_audio: float, limit_s: float = 200.0) -> None:
    t0 = time.perf_counter()
    while audio_s(win) < t_audio and time.perf_counter() - t0 < limit_s:
        H.run_for(0.5)


repo = Path(__file__).resolve().parent.parent


def repo_files() -> dict:
    out = {}
    for name in ("recordings", "pictures"):
        for f in (repo / name).rglob("*"):
            if f.is_file():
                out[str(f)] = f.stat().st_mtime_ns
    s = repo / "settings.ini"
    if s.exists():
        out[str(s)] = s.stat().st_mtime_ns
    return out


before = repo_files()
win = H.make_window(room)
g = win.monitor_gui
mon = win.monitor
H.run_for(3.0)
t_open = time.time() - audio_s(win)            # Unix time of the mic's first sample (the monitor's clock)

# ---- on while the mic is open ------------------------------------------------------------------------------
def chip_text() -> str:
    """The readout's chips, with the non-breaking spaces they use read as spaces."""
    return win.readout.chips.text().replace("&nbsp;", " ")


chips = chip_text()
facts["chip_on"] = re.sub("<[^>]+>", "", chips)
need(">Monitoring</a>" in chips, "the chip says 'Monitoring' while the mic is open")
need(mon.sink in win.engine.sinks and g.hum in win.engine.sinks, "monitor and hum sinks in the engine")
need(not g.panel.keep_clips.isChecked() and not mon.keep_clips, "Keep clips is off by default")
need(g.panel.no_speech.isChecked() and mon.dont_save_speech, "Don't save speech is on by default")
need(not g.window.isVisible() and g.panel.window() is g.window and g.window.windowTitle().startswith("Room monitor")
     and g.window_act in win.more_menu.actions() and g.act in win.more_menu.actions(),
     "a hidden Room monitor window, opened from the More menu")
need(monitor.folder().resolve().is_relative_to(H.TMP.resolve()), "the monitor's folder is in the temp folder")

# ---- empty tables say what will show in them; inputs are named for screen readers ------------------------------


def bright_pixels(widget) -> int:
    """Pixels of text-like brightness in a grab (the tables' background is dark)."""
    img = widget.grab().toImage()
    return sum(QColor(img.pixel(x, y)).lightness() > 110 for y in range(0, img.height(), 2)
               for x in range(0, img.width(), 2))


empty_tables = {}
for name, tree in (("steady", g.panel.steady), ("groups", g.panel.groups)):
    tree.resize(560, 140)
    empty_tables[name] = {"rows": tree.topLevelItemCount(), "text": tree.empty_text,
                          "bright_px": bright_pixels(tree.viewport()), "name": tree.accessibleName()}
    tree.empty_text, kept = "", tree.empty_text
    empty_tables[name]["bright_px_without_text"] = bright_pixels(tree.viewport())
    tree.empty_text = kept
facts["empty_tables"] = empty_tables
need(all(t["rows"] == 0 and t["text"] and t["bright_px"] > t["bright_px_without_text"] + 20
         for t in empty_tables.values()), "the empty Steady sounds and Sounds that stood out tables show a line")
need(empty_tables["steady"]["name"] == "Steady sounds" and empty_tables["groups"]["name"] == "Sounds that stood out"
     and g.panel.line_hz.accessibleName(), "the tables are named after their sections; the line box has a name")

# ---- number formats: intervals, pitch ranges, merged rhythm lines --------------------------------------------
formats = {"every_0.4": monitor_gui._every(0.4), "every_2": monitor_gui._every(2.0),
           "range": monitor.hz_range(39.4, 20186.0), "range_k": monitor.hz_range(5031.0, 6702.0),
           "range_low": monitor.hz_range(60.0, 900.0)}
facts["formats"] = formats
need(formats == {"every_0.4": "under 1 s apart", "every_2": "every 2 s", "range": "39 Hz–20.2 kHz",
                 "range_k": "5–6.7 kHz", "range_low": "60–900 Hz"}, "intervals and pitch ranges read plainly")
peaks = [{"band_hz": [lo, hi], "rate_hz": 0.5, "above_db": db, "text": ""}
         for lo, hi, db in ((1400, 2000, 7.0), (2000, 5000, 9.0), (5000, 20000, 8.0), (100, 200, 6.5))]
peaks.append({"band_hz": [2000, 5000], "rate_hz": 2.0, "above_db": 6.1, "text": ""})
merged = [x["text"] for x in monitor._rhythm_lines(peaks)]
facts["rhythm_lines"] = merged
need(merged == ["1.4–20 kHz rises and falls about every 2 s", "100–200 Hz rises and falls about every 2 s",
                "2–5 kHz rises and falls about 2.0 times a second"],
     "neighbouring rhythm bands sharing a rate merge into one line")

# ---- Unusual: the new line bright, the room black -----------------------------------------------------------
win.controls.colors.group.button(UNUSUAL).click()
H.app().processEvents()
run_until(win, 50.0)
H.run_for(1.0)
pic = win.view.picture
idx = pic.recent(4.0).astype(np.float32)
geom = pic.geom
ys = geom.y0 + (np.arange(geom.height) + 0.5) * (geom.y1 - geom.y0) / geom.height
freqs = win.view.grid.from_y(ys)
lo_q, step = QUANT[UNUSUAL]
values = np.where(idx > 0, lo_q + idx * step, np.nan)
line_rows = np.abs(freqs / LINE_HZ - 1) < 0.01
room_rows = (np.abs(freqs / LINE_HZ - 1) > 0.1) & (freqs > 60) & (freqs < 0.45 * H.FS)
old_rows = (np.abs(freqs / 1000.0 - 1) < 0.01) | (np.abs(freqs / 120.0 - 1) < 0.01)
lo, hi = win.view.levels
line_db = float(np.nanmedian(np.nanmax(values[line_rows], axis=0))) if line_rows.any() else float("nan")
room_vals = values[room_rows].ravel()
room_vals = room_vals[np.isfinite(room_vals)]
black = float(np.mean(room_vals <= lo)) if len(room_vals) else 0.0
dark = float(np.mean(room_vals <= lo + 0.2 * (hi - lo))) if len(room_vals) else 0.0
old_db = float(np.nanmedian(values[old_rows])) if old_rows.any() else float("nan")
facts["unusual"] = {"at_audio_s": round(audio_s(win), 1), "range": [lo, hi], "line_db": round(line_db, 1),
                    "room_black_share": round(black, 3), "room_dark_share": round(dark, 3),
                    "room_median_db": round(float(np.median(room_vals)), 2) if len(room_vals) else None,
                    "old_lines_median_db": round(old_db, 1),
                    "normal_rows": win.timeline.store.normal_rows() is not None}
need(line_db >= lo + 0.6 * (hi - lo), "Unusual: the new 3.1 kHz line is bright")
need(black >= 0.5 and dark >= 0.95, "Unusual: the room's background is black")
need(old_db <= lo + 0.2 * (hi - lo), "Unusual: the lines that were there all along stay dark")

# ---- the steady list, the timeline mark, the grouped clicks --------------------------------------------------
g.window_act.trigger()                          # the window shows, and the discovery views load
need(g.window.isVisible(), "More → Room monitor… shows the window")
run_until(win, 62.0)
H.run_for(2.5)
steady = [(g.panel.steady.topLevelItem(i).text(0), g.panel.steady.topLevelItem(i).text(4))
          for i in range(g.panel.steady.topLevelItemCount())]
facts["steady_list"] = steady


def hz(text: str) -> float:
    return float(text.replace(",", "").split()[0])


need(any(abs(hz(f) / LINE_HZ - 1) < 0.02 and now == "yes" for f, now in steady),
     "the 3.1 kHz line is in the Room monitor window's steady list")
picked = next((i for i in range(g.panel.steady.topLevelItemCount())
               if abs(hz(g.panel.steady.topLevelItem(i).text(0)) / LINE_HZ - 1) < 0.02), None)
if picked is not None:
    g.panel.steady.itemClicked.emit(g.panel.steady.topLevelItem(picked), 0)
facts["line_to_test_hz"] = g.panel.line_hz.value()
need(abs(g.panel.line_hz.value() / LINE_HZ - 1) < 0.02, "picking the 3.1 kHz steady sound fills in its pitch to test")
marks = [(round(m.start, 1), m.label) for m in win.marks if m.label.startswith("steady")]
facts["marks"] = marks
line_marks = [t for t, label in marks if "appeared" in label and abs(hz(label.split()[1]) / LINE_HZ - 1) < 0.02]
need(any(abs(t - LINE_FROM_S) <= 3.0 for t in line_marks), "the line's appearance is marked on the timeline at ~20 s")
groups = [tuple(g.panel.groups.topLevelItem(i).text(c) for c in range(5))
          for i in range(g.panel.groups.topLevelItemCount())]
facts["groups"] = groups[:5]
facts["events"] = [(round(e.start - t_open, 1), round(e.duration_s, 2), round(e.f_lo_hz), round(e.f_hi_hz),
                    e.speech, e.group_name) for e in mon.events()]
need(any(int(r[1]) >= 4 and r[2] == f"every {CLICK_EVERY_S:.0f} s" for r in groups),
     "the clicks are one group with a count (>= 4) and 'every 2 s'")
facts["status"] = g.panel.status.text()
facts["storage"] = g.panel.storage.text()
facts["discovery_note"] = g.panel.disc_note.text()
need(re.search(r"\d+ steady sounds? now", facts["status"]), "the status counts the steady sounds heard now")
need(groups and all(re.fullmatch(r"\d+(\.\d)?( k?Hz)?–\d+(\.\d)? k?Hz", r[3]) for r in groups),
     "group pitch ranges in one unit with an en dash")
hours_chart = g.panel.hours_img
facts["hours_chart"] = {"panels": [t for _c, _n, t in hours_chart.panels], "ticks": len(hours_chart.ticks),
                        "pitch": hours_chart.pitch, "caption": hours_chart.caption}
need(facts["hours_chart"]["panels"] == ["Quietest", "Typical", "Loudest"] and len(hours_chart.ticks) == 12
     and all(hours_chart.pitch) and "dB/Hz" in hours_chart.caption,
     "the hours picture has panel titles, hour ticks, pitch labels and its dB range")
facts["hum_view"] = {"plot_shown": not g.panel.hum_plot.isHidden(), "collecting": not g.panel.hum_wait.isHidden()}
need(g.panel.hum_plot.isHidden() and not g.panel.hum_wait.isHidden(),
     "a hum log under 2 minutes shows 'Collecting…', not the plot")
axis = g.panel.hum_plot.getAxis("bottom")
t_now = time.time()
hum_ticks = axis.tickValues(t_now, t_now + 600.0, 600)
hum_labels = axis.tickStrings(hum_ticks[0][1], 1.0, hum_ticks[0][0]) if hum_ticks else []
facts["hum_axis_10min"] = hum_labels
need(hum_ticks and hum_ticks[0][0] >= 60 and len(set(hum_labels)) == len(hum_labels) >= 3
     and all(re.fullmatch(r"\d\d:\d\d", s) for s in hum_labels), "the hum time axis reads HH:MM")
need(g.panel.hours_img.pixmap() is not None and not g.panel.hours_img.pixmap().isNull(),
     "the hourly quietest/typical/loudest picture is drawn")

# ---- Pause (the chip's link), then resume (the More-menu action) ----------------------------------------------
win.readout.chips.linkActivated.emit("monitor:pause")
H.run_for(1.5)
chips = chip_text()
facts["chip_paused"] = re.sub("<[^>]+>", "", chips)
need(">Monitoring paused</a>" in chips and ">Monitoring</a>" not in chips, "the chip says 'Monitoring paused'")
need(mon.sink not in win.engine.sinks and g.hum not in win.engine.sinks, "paused: the sinks are out of the engine")
need(g.act.isChecked() and g.act.text() == "Resume monitor", "the More-menu action shows Resume")
day = time.strftime("%Y-%m-%d")
feat = monitor.folder() / day / "features.bin"
mon.flush()
size0 = feat.stat().st_size if feat.exists() else -1
H.run_for(4.0)
mon.flush()
size1 = feat.stat().st_size if feat.exists() else -1
facts["paused_features_bytes"] = [size0, size1]
need(size0 > 0 and size1 == size0, "paused: nothing more is analysed or saved")
g.act.trigger()
H.run_for(3.0)
mon.flush()
size2 = feat.stat().st_size if feat.exists() else -1
facts["resumed_features_bytes"] = size2
need(">Monitoring</a>" in chip_text() and mon.sink in win.engine.sinks, "the More-menu action resumes")
need(size2 > size1, "resumed: features are saved again")

# ---- the mic is opened again (another mic at the same rate): the room is learned afresh -------------------------
t0 = time.perf_counter()
while "learning the room" in mon.status_text() and time.perf_counter() - t0 < 20.0:
    H.run_for(0.5)
facts["status_before_reopen"] = mon.status_text()
win._open_input()
H.run_for(2.0)
facts["status_after_reopen"] = g.panel.status.text()
need("learning the room" not in facts["status_before_reopen"] and "learning the room" in facts["status_after_reopen"],
     "after the mic is opened again the monitor relearns the room")

# ---- files ----------------------------------------------------------------------------------------------------
files = sorted(str(p.relative_to(monitor.folder())) for p in monitor.folder().rglob("*") if p.is_file())
facts["monitor_files"] = files[:20]
need((monitor.folder() / day / "features.bin").is_file(), "features file saved")
need((monitor.folder() / day / "events.jsonl").is_file(), "event log saved")
need(not any("clips" in f for f in files), "no audio clips kept by default")
need(repo_files() == before, "nothing written to the repo's recordings/, pictures/ or settings.ini")

# ---- GUI time per poll -----------------------------------------------------------------------------------------
polls = np.array(g.poll_ms)
facts["poll_ms"] = {"n": len(polls), "median": round(H.median(polls), 3), "p95": round(H.pct(polls, 95), 3),
                    "max": round(float(polls.max()), 3) if len(polls) else None}
feeds = []                                      # Unusual's normal fetch (live_window._feed_normal, every 5 s)
for _ in range(10):
    t0 = time.perf_counter()
    win._feed_normal(force=True)
    feeds.append((time.perf_counter() - t0) * 1000.0)
    H.run_for(0.2)
facts["feed_normal_ms"] = {"median": round(H.median(feeds), 3), "max": round(max(feeds), 3)}
need(len(polls) >= 30 and H.pct(polls, 95) < 2.0, "GUI time per poll under 2 ms (95th percentile)")
facts["runtime_s"] = round(time.perf_counter() - T_START, 1)
H.report("monitor_gui", not failures, failures=failures, **facts)
