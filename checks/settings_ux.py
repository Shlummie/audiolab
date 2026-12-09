"""Settings UX: the redraw limit (30 fps default; 60, 120 and the screen's own rate as options), the CPU load
helper's priority (below normal default, normal option) and the experiment card's Apply view (+ Undo) and
'Apply view when picking'.

- Redraw limit: a fresh window draws at 30 fps (frames paced every 1/30 s) and offers 30/60/120 fps (the
  offscreen screen reports 60 Hz); switching to 60 fps on the View page repaints the graph about 60 times a second
  (offscreen, measured over 3 s, within 15 %), 180 fps set from code about 180 times a second with the spectrum
  still at most 60/s, saved rates the screen can't offer fall back to the fastest offered below them, and a
  new window opened on the same settings comes back at 60 fps.
- Priority: the real helper is started (idle, a few seconds at most) and the Windows priority class of the
  process doing the work (the pid it reports, not the venv launcher's) is read with GetPriorityClass: below
  normal by default; picking Normal in the tool switches the running helper to normal (within 2 s), and
  CpuLoad("normal") starts at normal. Each helper is shut down at once.
- Apply view: applies the picked experiment's view without running, shows the banner with Undo, and Undo
  restores the previous view and display options exactly. Apply view when picking: off by default (picking
  leaves the view alone); on, picking applies the experiment's view.
- Start turns the manual tools off: a fresh window with the manual tone playing and the CPU load on Pulse (a
  stand-in that records busy/idle), then Start of a short coil-whine run: during the baseline the tone is off,
  the CPU idle and the load tool on Off, the status bar says what was turned off, and afterwards the tone
  button says Play.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import ctypes
import dataclasses
import os
import time
from ctypes import wintypes

from PySide6.QtCore import QEvent, QObject, QSettings

from audiolab import cpuload, lab, live_engine, live_window, plots, runs, settings_ux
from audiolab.experiments import BY_KEY, EXPERIMENTS

BELOW_NORMAL, NORMAL = 0x4000, 0x20


class PaintCounter(QObject):
    def __init__(self):
        super().__init__()
        self.count = 0

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Paint:
            self.count += 1
        return False


def paint_rate(win, seconds: float) -> float:
    counter = PaintCounter()
    win.view.viewport().installEventFilter(counter)
    H.run_for(0.5)                                      # settle after a change
    counter.count = 0
    t0 = time.perf_counter()
    H.run_for(seconds)
    rate = counter.count / (time.perf_counter() - t0)
    win.view.viewport().removeEventFilter(counter)
    return rate


class FakeLoad:
    """Stands in for the window's CpuLoad in the Start section: records busy/idle, never starts a helper."""

    def __init__(self):
        self.busy, self.priority = False, "below_normal"

    def set_busy(self, busy: bool) -> None:
        self.busy = busy

    def warm(self) -> None:
        pass

    prepare = warm

    def shutdown(self) -> None:
        self.busy = False

    def set_priority(self, priority: str) -> None:
        self.priority = priority


def priority_class(pid: int) -> int:
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    try:
        return int(k32.GetPriorityClass(handle))
    finally:
        k32.CloseHandle(handle)


def started_class(load: cpuload.CpuLoad) -> tuple[int, float]:
    t0 = time.perf_counter()
    load.prepare(timeout=5.0)
    return priority_class(load.pid), time.perf_counter() - t0


facts: dict = {}
ok = True


def expect(name: str, cond: bool) -> None:
    global ok
    facts.setdefault("failed", [])
    if not cond:
        facts["failed"].append(name)
        ok = False


t_start = time.perf_counter()

# ---- redraw limit ---------------------------------------------------------------------------------
win = H.make_window(size=(1280, 800))
H.run_for(1.0)
facts["default_fps"] = win.redraw_row.fps()
facts["offered"] = list(win.redraw_row.rates)
period = win.timer.findChild(settings_ux.Pacer).period
facts["default_period_ms"] = round(period * 1000, 3)
expect("default 30 fps", facts["default_fps"] == 30 and abs(period - 1 / 30) < 1e-12)
expect("30/60/120 offered (the offscreen screen is 60 Hz)", facts["offered"] == [30, 60, 120])
expect("default pacing", plots.FRAME_S == 0.03 and live_engine.SPECTRUM_EVERY_S == 1 / 30)
facts["paint_rate_30"] = round(paint_rate(win, 3.0), 1)
win.redraw_row.choice.group.button(1).click()           # the user picks 60 fps
period = win.timer.findChild(settings_ux.Pacer).period
facts["period_ms_60"] = round(period * 1000, 3)
expect("60 fps pacing", abs(period - 1 / 60) < 1e-12 and plots.FRAME_S == 0.015
       and abs(live_engine.SPECTRUM_EVERY_S - 1 / 60) < 1e-12)
facts["paint_rate_60"] = round(paint_rate(win, 3.0), 1)
expect("~60 frames/s at 60 fps", abs(facts["paint_rate_60"] - 60) <= 0.15 * 60)
expect("30 fps limit holds", facts["paint_rate_30"] <= 30 * 1.15)
win.redraw_row.set_fps(180)                             # a rate this screen doesn't offer, set from code
settings_ux.apply_fps(win)
facts["paint_rate_180"] = round(paint_rate(win, 3.0), 1)
expect("~180 frames/s at 180 fps, spectrum still at most 60/s", abs(facts["paint_rate_180"] - 180) <= 0.15 * 180
       and abs(live_engine.SPECTRUM_EVERY_S - 1 / 60) < 1e-12)
facts["fallback"] = {"180 on 60 Hz": settings_ux.fallback(180, settings_ux.offered(60)),
                     "180 on 144 Hz": settings_ux.fallback(180, settings_ux.offered(144)),
                     "75 on 60 Hz": settings_ux.fallback(75, settings_ux.offered(60))}
expect("saved rates fall back to the fastest offered below", facts["fallback"] == {
    "180 on 60 Hz": 120, "180 on 144 Hz": 144, "75 on 60 Hz": 60})
facts["offered_75_hz"] = list(settings_ux.offered(75))
expect("a screen's own rate is offered in order", facts["offered_75_hz"] == [30, 60, 75, 120])
win.redraw_row.choice.group.button(1).click()           # back to 60 fps for the settings below

# ---- apply view, apply-on-pick --------------------------------------------------------------------
expect("apply on pick off by default", not win.apply_on_pick.isChecked())
before, display_before = win.view_state(), win.controls.display_options()
pick = next(i for i, e in enumerate(EXPERIMENTS) if e is not win.experiment and win.experiment_view(e) != before)
win.exp_combo.setCurrentIndex(pick)                     # pick: the card changes, the view stays
H.run_for(0.2)
facts["pick_off_view_unchanged"] = win.view_state() == before and win.controls.display_options() == display_before
expect("pick (off) leaves the view", facts["pick_off_view_unchanged"])
exp = EXPERIMENTS[pick]
facts["apply_experiment"] = exp.key
win.exp_apply.click()
H.run_for(0.2)
facts["applied"] = win.view_state() == win.experiment_view(exp)
facts["banner"] = win.run_banner_text.text()
expect("Apply view applies", facts["applied"] and win.view_state() != before)
expect("banner with Undo", win.run_banner.isVisible() and win.run_banner_btn.text() == "Undo"
       and exp.short in facts["banner"])
win.run_banner_btn.click()                              # Undo
H.run_for(0.2)
facts["undo_exact"] = win.view_state() == before and win.controls.display_options() == display_before
expect("Undo restores exactly", facts["undo_exact"] and not win.run_banner.isVisible())

win.apply_on_pick.setChecked(True)
pick2 = next(i for i, e in enumerate(EXPERIMENTS) if i != pick and win.experiment_view(e) != win.view_state())
win.exp_combo.setCurrentIndex(pick2)
H.run_for(0.2)
facts["pick_on_experiment"] = EXPERIMENTS[pick2].key
facts["pick_on_applied"] = win.view_state() == win.experiment_view(EXPERIMENTS[pick2])
expect("pick (on) applies the view", facts["pick_on_applied"])

# ---- priority -------------------------------------------------------------------------------------
expect("tool default below normal", win.priority_row.priority() == "below_normal"
       and win.load.priority == "below_normal")
helper_s = 0.0
if os.name == "nt":
    try:
        cls, dt = started_class(win.load)
        helper_s += dt
        facts["default_class"] = hex(cls)
        expect("helper below normal by default", cls == BELOW_NORMAL)
        win.priority_row.choice.group.button(1).click()     # the user picks Normal while the helper runs
        deadline = time.perf_counter() + 2.0                # the helper switches itself on its next command
        while priority_class(win.load.pid) != NORMAL and time.perf_counter() < deadline:
            time.sleep(0.02)
        facts["switched_class"] = hex(priority_class(win.load.pid))
        facts["worker_is_launcher"] = win.load.pid == win.load._proc.pid
        expect("running helper switches to normal", int(facts["switched_class"], 16) == NORMAL)
    finally:
        win.load.shutdown()
    load = cpuload.CpuLoad("normal")
    try:
        cls, dt = started_class(load)
        helper_s += dt
        facts["normal_class"] = hex(cls)
        expect("CpuLoad('normal') starts normal", cls == NORMAL)
    finally:
        load.shutdown()
facts["helper_start_s"] = round(helper_s, 2)
expect("default CpuLoad below normal", cpuload.CpuLoad().priority == "below_normal")
expect("runs default below normal", runs.LoadStimulus().cpu.priority == "below_normal"
       and runs.LoadStimulus("normal").cpu.priority == "normal")
try:
    lab.capture(1.0, load="steady", priority="high")
    expect("capture rejects a bad priority", False)
except lab.LabError:
    pass

# ---- persistence ----------------------------------------------------------------------------------
win._save_settings()
path = win.settings.fileName()
saved = QSettings(path, QSettings.Format.IniFormat)
facts["saved"] = {k: saved.value(k) for k in ("display/fps", "cpu/priority", "experiments/apply_on_pick")}
win.close()
H.run_for(0.3)
again = live_window.LiveWindow(Path(path))
again.show()
H.run_for(0.3)
facts["reopened"] = {"fps": again.redraw_row.fps(),
                     "period_ms": round(again.timer.findChild(settings_ux.Pacer).period * 1000, 3),
                     "priority": again.load.priority, "apply_on_pick": again.apply_on_pick.isChecked()}
expect("settings persist", facts["reopened"] == {"fps": 60, "period_ms": round(1000 / 60, 3), "priority": "normal",
                                                 "apply_on_pick": True})
again.close()
H.run_for(0.3)

# ---- Start turns the manual tools off -------------------------------------------------------------
tw = H.make_window(size=(1280, 800))
tw.load.shutdown()
tw.load = FakeLoad()
H.run_for(0.5)
whine = BY_KEY["whine"]
tw._show_experiment(dataclasses.replace(whine, protocol=dataclasses.replace(
    whine.protocol, baseline_s=1.0, on_s=1.0, off_s=1.0, rounds=2)))
tw.toggle_tone()                                        # the manual tone on…
tw.load_mode.set_index(1)                               # …and the CPU load on Pulse
tw._set_load_mode(1)
facts["tools_before_start"] = {"tone": tw.tone.playing, "busy": tw.load.busy, "load_mode": tw.load_mode.index()}
tw.toggle_run()                                         # Start turns the tools off before it returns: read at once
facts["tools_in_baseline"] = {"phase": tw.run.plan[tw.run.index].kind if tw.run else None,
                              "tone": tw.tone.playing, "busy": tw.load.busy, "load_mode": tw.load_mode.index(),
                              "status": tw.statusBar().currentMessage()}
manual_tools = (tw.tone_btn, tw.load_mode, tw.load_period, tw.spoof_btn)
facts["tools_enabled_in_run"] = [w.isEnabled() for w in manual_tools]
deadline = time.perf_counter() + 30
while tw.run is not None and time.perf_counter() < deadline:
    H.run_for(0.3)
facts["tools_after_run"] = {"tone": tw.tone.playing, "tone_button": tw.tone_btn.text(), "run_over": tw.run is None}
facts["tools_enabled_after_run"] = [w.isEnabled() for w in manual_tools]
expect("tools on before Start", facts["tools_before_start"] == {"tone": True, "busy": True, "load_mode": 1})
b = facts["tools_in_baseline"]
expect("Start turns the tone and CPU load off", b["phase"] == "baseline" and not b["tone"] and not b["busy"]
       and b["load_mode"] == 0 and "test tone" in b["status"] and "CPU load" in b["status"])
expect("tone button says Play after the run", facts["tools_after_run"] == {"tone": False, "tone_button": "Play",
                                                                            "run_over": True})
expect("manual tools locked during the run, back after", not any(facts["tools_enabled_in_run"])
       and all(facts["tools_enabled_after_run"]))
tw.close()
H.run_for(0.3)
facts["runtime_s"] = round(time.perf_counter() - t_start, 1)
H.report("settings_ux", ok, **facts)
