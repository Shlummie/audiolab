"""Colour modes: opt-in Auto range per mode, Tones' standard range (+6…+40 dB) and its one-time migration,
rolling Changes, the Unusual mode (app, engine and CLI), the colour bar's drag / scroll / double-click / Fit
in every mode, and a plain click on the colour bar or either ruler opening the inspector's View page at those
settings. Silent and offscreen: synthetic sound only, settings and pictures in the harness's temp folder.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import numpy as np
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtWidgets import QPushButton

from audiolab import cli, colour_modes, live_window, monitor
from audiolab.audio_io import write_wav
from audiolab.display import Display
from audiolab.dsp import (ABSOLUTE, CHANGES, DEFAULT_RANGES, EVEN, MODE_KEYS, STANDARD, TONES, UNUSUAL,
                          SpectrogramAnalyzer, ViewSettings)
from audiolab.live_picture import Geometry, LivePicture
from audiolab.plots import NO_BASELINE, NO_NORMAL, color_table
from audiolab.recording_window import RecordingCanvas
from audiolab.spectrogram import ColumnStore, Raster, analyse_recording, quantize, value_of
from audiolab.widgets import Collapsible

T0 = time.perf_counter()
facts: dict = {}
fails: list[str] = []


def need(ok: bool, what: str) -> None:
    if not ok:
        fails.append(what)


# ---- fake pointer events for the colour bar ------------------------------------------------------------
class _Ev:
    def __init__(self, start=None, end=None, delta=0, double=False):
        self._start, self._end, self._delta, self._double = start, end, delta, double

    def button(self):
        return Qt.MouseButton.LeftButton

    def isStart(self):
        return True

    def isFinish(self):
        return True

    def buttonDownScenePos(self):
        return self._start

    def scenePos(self):
        return self._end

    def delta(self):
        return self._delta

    def double(self):
        return self._double

    def accept(self):
        pass

    def ignore(self):
        pass


def _bar_point(view, f: float) -> QPointF:
    r = view.bar.vb.sceneBoundingRect()
    return QPointF(r.center().x(), r.bottom() - f * r.height())


def bar_drag(view, f0: float, f1: float) -> None:
    view.bar.vb.mouseDragEvent(_Ev(_bar_point(view, f0), _bar_point(view, f1)))


def bar_scroll(view, notches: int) -> None:
    view.bar.vb.wheelEvent(_Ev(end=_bar_point(view, 0.5), delta=120 * notches))


def bar_double_click(view) -> None:
    view.bar.vb.mouseClickEvent(_Ev(double=True))


def open_window(path: Path):
    H.patch()
    a = H.app()
    win = live_window.LiveWindow(path)
    win.resize(2560, 1400)
    win.show()
    a.processEvents()
    return win


def click_mode(win, mode: int) -> None:
    win.controls.colors.group.button(mode).click()
    H.app().processEvents()


# ==== (a) Auto range, live ==================================================================================
win = H.make_window()
path = Path(win.settings.fileName())
c = win.controls
need(all(v is False for v in c.colour_state()["auto"].values()) and len(c.colour_state()["auto"]) == 4,
     "auto off by default in all modes")
need(not c.auto_box.isChecked(), "auto checkbox unticked by default")
H.run_for(4.0)
click_mode(win, ABSOLUTE)
before = dict(c.ranges)
c.auto_box.setChecked(True)                      # the user ticks "Auto range"
H.run_for(3.0)
recent = win.view.picture.recent(10.0)
peak = value_of(int(recent.max()), ABSOLUTE)
lo, hi = win.view.shown_levels
facts["a_peak_db"], facts["a_auto_range"] = peak, (lo, hi)
need(peak is not None and abs(hi - (peak + 5.0)) <= 1.0, "auto top = peak + 5 ± 1 within 3 s")
need(abs((hi - lo) - 100.0) <= 0.5, "auto Absolute range 100 dB deep")
need(tuple(win.view.bar.levels) == (lo, hi), "colour bar shows the auto range")
need(dict(c.ranges) == before, "auto leaves every mode's fixed range untouched")
need(c.colour_state()["auto"] == {ABSOLUTE: True, TONES: False, CHANGES: False, UNUSUAL: False},
     "only Absolute's auto on")
win.close()
H.app().processEvents()

win = open_window(path)                          # reopened: remembered
c = win.controls
need(c.colour_state()["auto"][ABSOLUTE] is True and c.auto_box.isChecked() and win.view.auto,
     "auto remembered after reopening")
need(QSettings(str(path), QSettings.Format.IniFormat).value("colours/absolute_auto", False, type=bool),
     "settings key colours/absolute_auto")
H.run_for(2.0)
shown = tuple(win.view.bar.levels)
bar_drag(win.view, 0.5, 0.6)                     # a manual drag while auto is on
H.app().processEvents()
need(not c.auto[ABSOLUTE] and not c.auto_box.isChecked() and not win.view.auto, "manual drag turns auto off")
need("Auto range is off" in win.statusBar().currentMessage(), "status message when auto turns off")
facts["a_after_drag"] = {"shown_before": shown, "fixed_now": c.ranges[ABSOLUTE]}
need(abs((c.ranges[ABSOLUTE][1] - c.ranges[ABSOLUTE][0]) - (shown[1] - shown[0])) <= 1.0,
     "the drag moved the range on screen (width kept)")

# ---- the colour bar's drag, scroll, double-click and Fit, every mode --------------------------------------
bar_facts = {}
win.set_baseline()                               # Changes needs one for Fit
for mode in (ABSOLUTE, TONES, CHANGES, UNUSUAL):
    click_mode(win, mode)
    if mode == UNUSUAL:                          # no Room monitor in the temp folder yet: empty, with the overlay
        H.run_for(1.5)
        bar_facts["unusual_overlay"] = win.view.no_base.isVisible() and \
            win.view.no_base.textItem.toPlainText() == NO_NORMAL
        bar_facts["unusual_empty"] = int(win.view.picture.recent(1.0).max())
        need(bar_facts["unusual_overlay"], "Unusual without a normal: overlay 'No normal yet'")
        need(bar_facts["unusual_empty"] == 0, "Unusual without a normal: picture empty")
        st = win.timeline.store
        with win.engine.lock:
            m = np.arange(st.done - 200, st.done)
            cols = st.take(m).astype(np.float32)
        st.set_normal(st.grid.freqs, np.median(cols, axis=0))
        win.view.refresh_missing()
        H.run_for(1.5)
        need(not win.view.no_base.isVisible(), "Unusual overlay hides once a normal arrives")
        need(int(win.view.picture.recent(0.5).max()) > 0, "Unusual draws once a normal arrives")
    r0 = c.ranges[mode]
    bar_drag(win.view, 0.5, 0.4)
    r1 = c.ranges[mode]
    bar_scroll(win.view, 1)
    r2 = c.ranges[mode]
    bar_double_click(win.view)
    r3 = c.ranges[mode]
    c.fitRequested.emit()
    H.app().processEvents()
    r4 = c.ranges[mode]
    bar_facts[MODE_KEYS[mode]] = {"start": r0, "drag": r1, "scroll": r2, "double_click": r3, "fit": r4}
    need(r1 != r0 and abs((r1[1] - r1[0]) - (r0[1] - r0[0])) <= 1, f"{MODE_KEYS[mode]}: drag slides the range")
    need(r2[1] - r2[0] < r1[1] - r1[0], f"{MODE_KEYS[mode]}: scroll squeezes the range")
    need(r3 == DEFAULT_RANGES[mode], f"{MODE_KEYS[mode]}: double-click resets")
    said = win.statusBar().currentMessage()
    need(said.startswith("Colours fitted") and f"{r4[0]:g} to {r4[1]:g}" in said,
         f"{MODE_KEYS[mode]}: Fit sets the fitted range")
    need(win.view.levels == r4 and tuple(win.view.bar.levels) == r4, f"{MODE_KEYS[mode]}: picture follows")
facts["bar"] = bar_facts
clicks = {}
for name, item, anchor in (("colour bar", win.view.bar.vb, "colours"), ("frequency ruler", win.view.freq_axis,
                                                                        "frequency"),
                           ("time ruler", win.view.time_axis, "time")):
    win.inspector.show_page("tools")
    section = c.anchors[anchor]
    if isinstance(section, Collapsible):
        section.set_expanded(False)
    before = (dict(c.ranges), win.view.span)
    item.mouseClickEvent(_Ev())                 # press and release without a drag
    H.app().processEvents()
    opened = not isinstance(section, Collapsible) or section.button.isChecked()
    clicks[name] = {"page": win.inspector.current(), "opened": opened}
    need(win.inspector.current() == "view" and opened and (dict(c.ranges), win.view.span) == before,
         f"a plain click on the {name} opens View at its settings and changes nothing")
facts["ruler_clicks"] = clicks
click_mode(win, TONES)
c.set_range(TONES, 2.0, 30.0)
reset = next(b for b in c.findChildren(QPushButton) if b.text() == "Reset" and
             b.toolTip().startswith("Back to this colouring"))
reset.click()
need(c.ranges[TONES] == (6.0, 40.0), "Tones Reset gives +6…+40")
win.close()
H.app().processEvents()


# ==== (b) Tones' standard range and the one-time migration ==================================================
def tones_after(saved: tuple[float, float] | None, moved: bool = False) -> tuple[float, float]:
    p = H.TMP / f"tones-{time.perf_counter_ns()}.ini"
    s = QSettings(str(p), QSettings.Format.IniFormat)
    if saved is not None:
        s.setValue("colours/tones_lo", saved[0])
        s.setValue("colours/tones_hi", saved[1])
    if moved:
        s.setValue(live_window.TONES_MOVED_KEY, True)
    s.sync()
    w = open_window(p)
    got = w.controls.ranges[TONES]
    w.close()
    H.app().processEvents()
    return got


migr = {"fresh": tones_after(None), "saved_0_40": tones_after((0.0, 40.0)), "saved_2_30": tones_after((2.0, 30.0)),
        "saved_0_40_already_moved": tones_after((0.0, 40.0), moved=True)}
facts["b_tones"] = migr
need(DEFAULT_RANGES[TONES] == (6.0, 40.0), "DEFAULT_RANGES[TONES] = (6, 40)")
need(migr["fresh"] == (6.0, 40.0), "fresh settings: Tones 6..40")
need(migr["saved_0_40"] == (6.0, 40.0), "saved 0..40 migrates to 6..40")
need(migr["saved_2_30"] == (2.0, 30.0), "saved 2..30 stays")
need(migr["saved_0_40_already_moved"] == (0.0, 40.0), "migration runs once")
_help = argparse.ArgumentParser()
cli._picture_args(_help)
need("tones 6:40" in " ".join(_help.format_help().split()), "CLI help says tones 6:40")

# ==== (c) rolling Changes: steady noise with a 3 s +20 dB burst ==============================================
FS = H.FS
rng = np.random.default_rng(7)
dur = 25.0
t = np.arange(int(dur * FS)) / FS
x = (0.01 * rng.standard_normal(len(t))).astype(np.float32)
x[(t >= 8.0) & (t < 11.0)] *= 10.0               # +20 dB for 3 s
view = ViewSettings(fmin=200.0, fmax=8000.0, scale=EVEN, analysis=STANDARD)
an, store = analyse_recording(x, FS, view)
g = store.grid
dt = 0.05
times = (np.arange(int(dur / dt)) + 0.5) * dt


def column_medians(display: Display) -> np.ndarray:
    """Each pixel column's median over its rows, averaged over 0.5 s (the picture's grain left out)."""
    v = Raster(store, 400, g.y0, g.y1, dt, CHANGES, display).columns(0.0, len(times))
    return np.convolve(np.nanmedian(v, axis=1), np.ones(10) / 10, mode="same")


after = (times > 11.5) & (times < 20.0)         # from 0.5 s after the burst (the 0.5 s averaging reaches back)
roll = {}
for n in (5.0, 10.0):
    med = column_medians(Display(changes_rolling=True, rolling_s=n))
    shadow = med[after]
    roll[n] = {"lowest_median_db": float(np.nanmin(shadow)),
               "seconds_at_or_below_-3db": float(np.sum(shadow <= -3.0) * dt)}
store.set_baseline((0.5, 5.5))
frozen = column_medians(Display())[after]
facts["c_rolling"] = {f"N={k:g}s": v for k, v in roll.items()}
facts["c_frozen_after_burst_max_abs_median_db"] = float(np.nanmax(np.abs(frozen)))
need(roll[5.0]["seconds_at_or_below_-3db"] >= 1.0, "rolling (N=5 s) shows a quieter shadow (≤ -3 dB for ≥ 1 s)")
need(roll[10.0]["lowest_median_db"] <= -2.0, "rolling (default N=10 s) shows a quieter shadow (≤ -2 dB)")
need(float(np.nanmax(np.abs(frozen))) < 1.0, "frozen baseline: no shadow (|median| < 1 dB)")

canvas = RecordingCanvas(interactive=False)
canvas.resize(1400, 760)
canvas.set_audio(x, FS, [])
canvas.show()
H.app().processEvents()
canvas.colours = {"mode": CHANGES}
canvas.set_view(view)
H.app().processEvents()
default_overlay = canvas.view.no_base.isVisible() and canvas.view.no_base.textItem.toPlainText() == NO_BASELINE
canvas.set_colors({"mode": CHANGES, "display": Display(changes_rolling=True)})
H.app().processEvents()
title = canvas.view.gram.titleLabel.text
facts["c_title"] = title
need(default_overlay, "frozen Changes without a baseline: 'Set a baseline first' (old behaviour kept)")
need(not canvas.view.no_base.isVisible(), "rolling Changes needs no baseline (no overlay)")
need("louder/quieter than the last 10 s (rolling)" in title, "title says rolling")
canvas.close()

# the live picture computes and colours each new column once: the same pixels as drawing it all afresh
an2 = SpectrogramAnalyzer(FS, view)
live_store = ColumnStore(an2)
pic = LivePicture()
geom = Geometry(400, 120, g.y0, g.y1, 20.0, CHANGES, Display(changes_rolling=True, rolling_s=5.0))
lut = np.arange(256, dtype=np.uint32)
step = int(0.1 * FS)
for a in range(0, len(x), step):
    live_store.write(*an2.process(x[a:a + step]))
    pic.update(live_store, geom, lut, ("k",), live_store.newest_s)
while not pic.complete:
    pic.update(live_store, geom, lut, ("k",), live_store.newest_s)
q = np.arange(pic.q_end - geom.width, pic.q_end - 2)
fresh = quantize(Raster(live_store, geom.height, geom.y0, geom.y1, geom.dt, CHANGES, geom.display)
                 .columns(q[0] * geom.dt, len(q)), CHANGES).T
same = float(np.mean(pic.idx[:, q % pic.cols] == fresh))
facts["c_live_columns_same_as_fresh"] = same
need(same >= 0.99, "live rolling picture: each column drawn once equals a fresh drawing")

# ==== (d) Unusual: a steady background and a new tone 20 dB above it =======================================
view_u = ViewSettings(fmin=300.0, fmax=4000.0, scale=EVEN, analysis=STANDARD)
probe = SpectrogramAnalyzer(FS, view_u)
band = probe.bands[0]
df = band.rate / band.n
ks = np.arange(int(np.ceil(500 / df / 3)) * 3, int(3000 / df), 3)    # sines every 3rd bin: a steady spectrum
tone_k = int(ks[len(ks) // 2])
dur_u = 20.0
tu = np.arange(int(dur_u * FS)) / FS
xu = np.zeros(len(tu))
for k in ks:
    xu += 0.002 * np.sin(2 * np.pi * k * df * tu)
xu += 9 * 0.002 * np.sin(2 * np.pi * tone_k * df * tu) * (tu >= 10.0)    # that pitch 10x (+20 dB) from 10 s
xu = xu.astype(np.float32)
_, bg_store = analyse_recording(xu[:int(9.5 * FS)], FS, view_u)
normal = colour_modes.recording_normal(bg_store)            # the steady background's level per pitch
_, u_store = analyse_recording(xu, FS, view_u)
ug = u_store.grid
f_lo, f_hi = 600.0, 2800.0
height = 1100
empty = Raster(u_store, height, ug.to_y(f_lo), ug.to_y(f_hi), 0.05, UNUSUAL).columns(0.0, 400)
need(bool(np.all(np.isnan(empty))), "Unusual without a normal: nothing drawn")
u_store.set_normal(ug.freqs, normal)
rast = Raster(u_store, height, ug.to_y(f_lo), ug.to_y(f_hi), 0.05, UNUSUAL)
v = rast.columns(0.0, 400)
tu_cols = (np.arange(400) + 0.5) * 0.05
row_f = ug.from_y(rast.row_y)
tone_f = tone_k * df
near = np.abs(row_f - tone_f) <= df
far = np.abs(row_f - tone_f) > 3 * df
tone_read = float(np.median(np.nanmax(v[(tu_cols > 11) & (tu_cols < 19)][:, near], axis=1)))
idx = quantize(v[(tu_cols > 1) & (tu_cols < 19)][:, far], UNUSUAL)
table = color_table(UNUSUAL, *DEFAULT_RANGES[UNUSUAL])
black = float(np.mean(np.all(table[idx, :3] == 0, axis=-1) & (idx > 0)))
low = (np.arange(256) > 0) & ((-20.1 + np.arange(256) * 0.3) <= 0)
facts["d_unusual"] = {"tone_hz": tone_f, "tone_reads_db": tone_read, "background_black_share": black,
                      "table_black_at_or_below_0": bool(np.all(table[low, :3] == 0))}
need(abs(tone_read - 20.0) <= 2.0, "Unusual: the new tone reads +20 ± 2 dB")
need(black >= 0.99, "Unusual: background pixels map to black")
need(bool(np.all(table[low, :3] == 0)), "Unusual colour table: values ≤ 0 are black")

# ==== (e) CLI --colors unusual / --range auto ==================================================================
wav = H.TMP / "unusual-check.wav"
write_wav(wav, xu[:int(14 * FS)], FS)


def run_cli(*argv: str) -> dict:
    args = cli.build_parser().parse_args(list(argv))
    return args.run(args)


png1 = H.TMP / "unusual-own.png"
r1 = run_cli("analyze", str(wav), "--fmin", "300", "--fmax", "4000", "--scale", "even", "--png", str(png1),
             "--colors", "unusual")
real_normal_for = monitor.normal_for
monitor.normal_for = lambda when: (ug.freqs.astype(float), normal.astype(float))    # a learnt hourly normal
try:
    png2 = H.TMP / "unusual-monitor.png"
    r2 = run_cli("analyze", str(wav), "--fmin", "300", "--fmax", "4000", "--scale", "even", "--png", str(png2),
                 "--colors", "unusual")
finally:
    monitor.normal_for = real_normal_for
png3 = H.TMP / "auto.png"
r3 = run_cli("analyze", str(wav), "--png", str(png3), "--colors", "absolute", "--range", "auto")
facts["e_cli"] = {"own": {k: r1.get(k) for k in ("png", "picture_colors", "picture_normal", "picture_range_db")},
                  "monitor": {k: r2.get(k) for k in ("picture_normal", "picture_normal_for")},
                  "auto": {k: r3.get(k) for k in ("picture_colors", "picture_range_db")}}
need(Path(r1["png"]).is_file() and Path(r1["png"]).stat().st_size > 10000, "CLI unusual: PNG")
need(r1.get("picture_colors") == "unusual" and r1.get("picture_range_db") == [0.0, 30.0], "CLI unusual: colours")
need(r1.get("picture_normal") == "recording", "CLI unusual without a monitor normal: the recording's own")
need(r2.get("picture_normal") == "monitor" and Path(r2["png"]).is_file(), "CLI unusual with a monitor normal")
need(Path(r3["png"]).is_file() and r3.get("picture_range_db") == "auto", "CLI --range auto")

facts["runtime_s"] = round(time.perf_counter() - T0, 1)
H.report("colour_modes", not fails, failed=fails, **facts)
