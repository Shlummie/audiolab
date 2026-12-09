"""Live window (audiolab/live_window.py): offscreen live windows fed synthetic sound, checking what a user
would notice.

- Re-analysis between spacings (Apply view Even -> Log, six times) gives no overflow warning (the analysis
  thread never pairs the new store with the old picture geometry).
- A sink whose write fails: the picture keeps updating; a failing recording is stopped like Stop (file closed,
  Record button back) and the user is told 'Recording stopped: …'; a failing room-monitor sink pauses the
  monitor, a failing gain-finder take cancels the gain finder, a failing experiment sink ends the run early
  (the result says so); any other sink is reported in the status line.
- While an experiment runs, the manual tone, CPU load and spoof can't be used; they work again after it.
- A mic whose half-rate is below the view's band (Hand sonar on a 16 kHz mic, when switching and at startup)
  still gets a picture: the view falls back to one that fits, and the user is told. Back on a 48 kHz mic (also
  after Apply view + Undo on the slow mic) the view reaches 24 kHz again, and a 40 kHz top typed on a 96 kHz
  mic comes back after a restart on a 48 kHz mic.
- Start is refused while the Gain finder is measuring.
- A saved Pulse period other than 3 s opens without an error; a stale `window/splitter` from the old layout
  doesn't break the restore and is dropped; the inspector page comes back; the More menu's shortcuts work with
  the menu closed (registered on the window); Learn (F1) goes back to the page it opened over.
- The 'pure silence' banner goes away when the mic then fails to open.
- Start on the transmitter with a message that can't be sent leaves a paused picture paused.
- A Record start or a picture save that fails says so and leaves no empty file behind.

Prints one JSON object; exit 0 = pass.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import shutil
import time
import traceback
import warnings

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QMessageBox

from audiolab import audio_io, gainfinder_window, live_window
from audiolab.experiments import BY_KEY, EXPERIMENTS

T_START = time.perf_counter()
failures: list[str] = []
facts: dict = {}


def need(ok, what: str) -> None:
    if not ok:
        failures.append(what)


boxes: list[str] = []                   # message boxes the window showed (answered at once)


def _box(parent, title, text, *a, **k):
    boxes.append(text)
    return QMessageBox.StandardButton.Ok


QMessageBox.warning = QMessageBox.information = QMessageBox.critical = _box

errors: list[str] = []                  # exceptions raised in Qt slots (printed as tracebacks otherwise)


def _hook(t, e, tb) -> None:
    errors.append("".join(traceback.format_exception(t, e, tb)))
    print(errors[-1], file=sys.stderr)


sys.excepthook = _hook

overflows: list[str] = []               # RuntimeWarnings from any thread (the analysis thread's overflow)
warnings.simplefilter("always", RuntimeWarning)
_show = warnings.showwarning


def _warned(message, category, filename, lineno, file=None, line=None):
    if issubclass(category, RuntimeWarning):
        overflows.append(f"{Path(filename).name}:{lineno}: {message}")
    else:
        _show(message, category, filename, lineno, file, line)


warnings.showwarning = _warned


def silence(n0: int, n: int) -> np.ndarray:
    return np.zeros(n, np.float32)


def settings_path() -> Path:
    return H.TMP / f"settings-{time.perf_counter_ns()}.ini"


def open_window(path: Path):
    H.app()
    win = live_window.LiveWindow(path)
    win.resize(1280, 800)
    win.show()
    H.app().processEvents()
    return win


def short(exp_key: str):
    """An experiment with a short protocol (so a run that wrongly starts ends quickly)."""
    import dataclasses
    exp = BY_KEY[exp_key]
    return dataclasses.replace(exp, protocol=dataclasses.replace(exp.protocol, baseline_s=1.0, on_s=1.0, off_s=1.0,
                                                                 rounds=1))


def close(win) -> None:
    win.close()
    H.run_for(0.3)


# ---- C-6: a saved Pulse period other than 3 s; the layout's settings ----------------------------------------
path = settings_path()
s = QSettings(str(path), QSettings.Format.IniFormat)
s.setValue("load/period_s", 5)
s.setValue("window/splitter", b"\x00\xff stale splitter state")
s.setValue("window/inspector", "mic")
s.sync()
n_err = len(errors)
win = open_window(path)
H.run_for(0.5)
facts["c6_errors"] = [e.strip().splitlines()[-1] for e in errors[n_err:]]
need(not errors[n_err:] and win.load_period.value() == 5, "C-6: a saved Pulse period of 5 s opens without an error")
need(win.inspector.current() == "mic", "the saved inspector page comes back")
keyed = [a for a in win.more_menu.actions() if not a.shortcut().isEmpty()]
facts["more_menu_shortcuts"] = [a.shortcut().toString() for a in keyed]
need(len(keyed) >= 6 and all(a in win.actions() for a in keyed),
     "the More menu's shortcuts are registered on the window (they work with the menu closed)")
ins = win.inspector
ins.show_page("tone")
win.help_act.trigger()
facts["learn_crumb"] = ins._crumb_link.text()
need(ins.current() == "learn" and ins._crumb_link.text() == "Tone and sweep", "F1's Learn page leads back to its page")
ins.go_back()
need(ins.current() == "tone", "back from Learn returns to the page open before")
ins.show_page("mic")
close(win)
s = QSettings(str(path), QSettings.Format.IniFormat)
need(not s.contains("window/splitter") and s.value("window/inspector") == "mic",
     "closing drops the old window/splitter and saves the inspector page")

# ---- C-5: Apply view between spacings, six times -----------------------------------------------------------
win = H.make_window(size=(1280, 800))
H.run_for(1.5)
even, log = win.experiment_view(BY_KEY["whine"]), win.experiment_view(BY_KEY["sweep"])
facts["c5_scales"] = [even.view.scale, log.view.scale]
n_over = len(overflows)
for _ in range(6):
    win.apply_view(even)
    H.run_for(0.6)
    win.apply_view(log)
    H.run_for(0.6)
facts["c5_runtime_warnings"] = overflows[n_over:][:5]
need(not overflows[n_over:], "C-5: six Even -> Log applies give no RuntimeWarning (overflow)")

# ---- B-3: a sink that fails -------------------------------------------------------------------------------
win.toggle_record()
H.run_for(1.0)
rec = win.recorder
need(rec is not None and win.rec_act.isChecked(), "B-3: recording started")


def full_disk(x):
    raise OSError(28, "No space left on device")


class BrokenSink:
    def write(self, x):
        raise RuntimeError("broken on purpose")


n_box = len(boxes)
now0, frame0 = win.timeline.now, win.engine.frame
rec.write = full_disk                                   # the next write fails, as on a full disk
H.run_for(1.5)
facts["b3_after_rec_fail"] = {"recorder": win.recorder is not None, "rec_button": win.rec_act.text(),
                              "rec_checked": win.rec_act.isChecked(), "status": win.statusBar().currentMessage(),
                              "boxes": boxes[n_box:], "picture_s": round(win.timeline.now - now0, 2)}
need(win.recorder is None and not win.rec_act.isChecked() and win.rec_act.text() == "Record",
     "B-3: a failing recording is stopped and the Record button is back")
need(any("Recording stopped" in b and "No space left" in b for b in boxes[n_box:]),
     "B-3: a message box says 'Recording stopped: <reason>'")
need("Recording stopped" in win.statusBar().currentMessage(), "B-3: the status line says the recording stopped")
need(rec.path.is_file() and rec._file.closed, "B-3: the recording's file is closed and kept")
need(win.timeline.now - now0 > 1.0 and win.engine.frame is not frame0, "B-3: the picture keeps updating")
broken = BrokenSink()
with win.engine.lock:
    win.engine.sinks.append(broken)
n_box = len(boxes)
now0 = win.timeline.now
H.run_for(1.0)
facts["b3_other_sink"] = {"status": win.statusBar().currentMessage(), "boxes": boxes[n_box:],
                          "picture_s": round(win.timeline.now - now0, 2)}
need(broken not in win.engine.sinks and "stopped: RuntimeError: broken on purpose" in win.statusBar().currentMessage(),
     "B-3: another failing sink is reported in the status line")
need(win.timeline.now - now0 > 0.5, "B-3: the picture keeps updating after another sink failed")
need(not getattr(win.engine, "failed_sinks", []), "B-3: the failed sinks were taken")
if win.recorder is not None:                            # not stopped: let the rest of the check run
    with win.engine.lock:
        win.recorder = None
    rec.close()


def fail_with(sink, error: Exception) -> None:
    """The sink's next write raises `error` (as the analysis thread would see on a full disk)."""
    def write(x):
        raise error
    sink.write = write


# ---- B-3 / R1-1: a failing room-monitor sink pauses the monitor --------------------------------------------
g = win.monitor_gui
need(g.listening and ">Monitoring</a>" in win.readout.chips.text(), "R1-1: the room monitor listens at first")
mon_sink = g.sinks[0]
fail_with(mon_sink, OSError(28, "No space left on device"))
H.run_for(0.6)
facts["r1_1_monitor"] = {"listening": g.listening, "paused": g.paused, "status": win.statusBar().currentMessage(),
                         "chip": "Monitoring paused" in win.readout.chips.text().replace("&nbsp;", " ")}
need(not g.listening and g.paused and facts["r1_1_monitor"]["chip"],
     "R1-1: a failing monitor sink pauses the room monitor (chip 'Monitoring paused')")
need(win.statusBar().currentMessage().startswith("The room monitor stopped: OSError"),
     "R1-1: the status line says the room monitor stopped")
del mon_sink.write                                      # the disk has room again: resume from the chip
win.readout.chips.linkActivated.emit("monitor:resume")
H.run_for(0.6)
need(g.listening and not win.engine.failed_sinks, "R1-1: the room monitor resumes from its chip")

# ---- B-3 / R1-1: a failing gain-finder take cancels the gain finder ----------------------------------------
gw = gainfinder_window.open_for(win)
started = gw.start()
recording = gw.record()
H.run_for(0.2)
need(started and recording and gw.busy and gw.tone.playing, "R1-1: the gain finder records its first mark")
fail_with(gw._take[1], MemoryError("out of memory"))
H.run_for(0.6)
facts["r1_1_gain"] = {"busy": gw.busy, "step": gw.step, "tone": gw.tone.playing, "note": gw.setup_note.text(),
                      "status": win.statusBar().currentMessage()}
need(not gw.busy and gw.step == "setup" and not gw.tone.playing and "out of memory" in gw.setup_note.text(),
     "R1-1: a failing take cancels the gain finder (tone off, reason shown)")
need(win.statusBar().currentMessage().startswith("The gain finder stopped: MemoryError"),
     "R1-1: the status line says the gain finder stopped")
gw.close()
H.run_for(0.3)

# ---- B-3 / R1-1: a failing experiment sink ends the run; R5-2: the manual tools are off-limits meanwhile ------
win._show_experiment(short("pitch"))
win.toggle_run()
H.run_for(0.5)
tools = (win.tone_btn, win.load_mode, win.load_period, win.spoof_btn)
facts["r5_2_tools_enabled_in_run"] = [w.isEnabled() for w in tools]
need(win.run is not None and win.run.running and not any(facts["r5_2_tools_enabled_in_run"]),
     "R5-2: tone, CPU load and spoof can't be used while an experiment runs")
fail_with(win.run.sink, MemoryError("out of memory"))
H.run_for(0.6)
run = win.run
facts["r1_1_run"] = {"running": run is not None and run.running, "start": win.exp_start.text(),
                     "status": win.statusBar().currentMessage()}
need(run is None or not run.running, "R1-1: a failing experiment sink ends the run")
need(win.exp_start.text() == "Start" and win.statusBar().currentMessage().startswith("The experiment stopped"),
     "R1-1: Start reads 'Start' and the status line says the experiment stopped")
deadline = time.perf_counter() + 20
while win.run is not None and time.perf_counter() < deadline:
    H.run_for(0.2)
facts["r1_1_run"]["result"] = win.result_lines.text()[-200:]
need(win.run is None and "stopped early" in win.result_lines.text(), "R1-1: the result says it stopped early")
facts["r5_2_tools_enabled_after"] = [w.isEnabled() for w in tools]
need(all(facts["r5_2_tools_enabled_after"]), "R5-2: the manual tools work again after the run")
if win.run is not None:
    win.run.stop()
    H.run_for(0.5)

# ---- R9-2: a failing Record start or picture save leaves no empty file behind ------------------------------
def files_in(folder: str) -> set:
    return {p.name for p in (H.TMP / folder).glob("*")}


recs_before, pics_before = files_in("recordings"), files_in("pictures")
real_recorder = live_window.Recorder


def no_disk(path, fs):
    raise OSError(28, "No space left on device")


live_window.Recorder = no_disk
n_box = len(boxes)
win.toggle_record()
live_window.Recorder = real_recorder
facts["r9_2_record"] = {"boxes": boxes[n_box:], "new_files": sorted(files_in("recordings") - recs_before),
                        "recording": win.recorder is not None}
need(any("Couldn't start recording" in b for b in boxes[n_box:]) and win.recorder is None
     and not facts["r9_2_record"]["new_files"], "R9-2: a failing Record start says so and leaves no file")
real_grab = win.center.grab
win.center.grab = lambda *a: QPixmap()                  # an image Qt can't save (QPixmap.save returns False)
win.save_picture()
win.center.grab = real_grab
facts["r9_2_picture"] = {"status": win.statusBar().currentMessage(),
                         "new_files": sorted(files_in("pictures") - pics_before)}
need(win.statusBar().currentMessage().startswith("Couldn't save the picture")
     and not facts["r9_2_picture"]["new_files"], "R9-2: a failing picture save says so and leaves no file")
win.save_picture()                                      # and a working one still saves
need(len(files_in("pictures") - pics_before) == 1, "R9-2: a picture still saves normally")
real_write_wav = audio_io.write_wav


def full_disk_wav(path, samples, fs):
    raise OSError(28, "No space left on device")


audio_io.write_wav = full_disk_wav
recs_before = files_in("recordings")
try:
    win.save_history()                                  # Ctrl+S on a full disk
    escaped = None
except Exception as e:
    escaped = repr(e)
audio_io.write_wav = real_write_wav
facts["r9_2_save_history"] = {"escaped": escaped, "status": win.statusBar().currentMessage(),
                              "new_files": sorted(files_in("recordings") - recs_before)}
need(escaped is None and win.statusBar().currentMessage().startswith("Couldn't save the last")
     and "No space left on device" in win.statusBar().currentMessage()
     and not facts["r9_2_save_history"]["new_files"],
     "R9-2: a failing 'save the last seconds' says why in the status line and leaves no file")

# ---- C-4: Start while the Gain finder is measuring ----------------------------------------------------------
gw = gainfinder_window.open_for(win)
gw.step = "min"                                         # on its first knob step (as after its Start)
win._show_experiment(short("pitch"))
n_box = len(boxes)
win.toggle_run()
H.run_for(0.3)
facts["c4"] = {"run_started": win.run is not None, "boxes": boxes[n_box:]}
need(win.run is None and any("Gain finder" in b for b in boxes[n_box:]),
     "C-4: Start is refused while the Gain finder is measuring")
if win.run is not None:
    win.run.stop()
    H.run_for(0.5)
gw.step = "setup"
gw.close()
H.run_for(0.3)

# ---- H2-3: transmitter Start with an unsendable message, picture paused --------------------------------------
win._show_experiment(BY_KEY["transmitter"])
win.tx_row.text.setText("é" * 20)                       # 40 UTF-8 bytes, set directly (typing stops at 32)
win.toggle_pause()
H.run_for(0.2)
n_box = len(boxes)
win.toggle_run()
H.run_for(0.3)
facts["h2_3"] = {"paused": win.timeline.paused, "run_started": win.run is not None,
                 "start_enabled": win.exp_start.isEnabled(), "reason": win.tx_row.length.text()}
need(win.run is None and not win.exp_start.isEnabled() and win.tx_row.length.text()
     and not win.tx_row.length.text().startswith("About"),
     "H2-3: the unsendable message is refused (Start off, the reason under the Message box)")
need(win.timeline.paused, "H2-3: the picture stays paused")
if win.run is not None:
    win.run.stop()
    H.run_for(0.5)
win._show_experiment(EXPERIMENTS[0])

# ---- C-1: a 16 kHz mic while the view is Hand sonar ----------------------------------------------------------
if win.timeline.paused:
    win.toggle_pause()
win.apply_view(win.experiment_view(BY_KEY["sonar"]))
H.run_for(0.5)
win._show_experiment(BY_KEY["sonar"])
win._save_settings()                                    # for the startup case below: sonar view and experiment
win.settings.sync()
sonar_path = settings_path()
shutil.copyfile(win.settings.fileName(), sonar_path)
win._show_experiment(EXPERIMENTS[0])
audio_io.supported_rates = lambda device: [16000]
win._fill_devices()
H.run_for(0.2)
now0 = win.timeline.now if win.timeline is not None else None
H.run_for(1.0)
view = win.controls.view_settings()
facts["c1_switch"] = {"rate": win.input.rate if win.input else None, "timeline": win.timeline is not None,
                      "view": [view.fmin, view.fmax], "status": win.statusBar().currentMessage(),
                      "picture_s": round(win.timeline.now - now0, 2) if win.timeline and now0 is not None else None}
need(win.input is not None and win.timeline is not None and win.timeline.fs == 16000,
     "C-1: switching to a 16 kHz mic under the sonar view still analyses")
need(view.fmax <= 8000 and view.fmin < view.fmax, "C-1: the view falls back to one that fits 16 kHz")
need(facts["c1_switch"]["picture_s"] is not None and facts["c1_switch"]["picture_s"] > 0.5,
     "C-1: the picture keeps updating at 16 kHz")
need("too narrow" not in facts["c1_switch"]["status"] and facts["c1_switch"]["status"],
     "C-1: the user is told the view changed")


def switch_rate(rates: list[int]) -> tuple[float, float]:
    """Another mic (offering `rates`; the fastest opens): the view's range once it runs."""
    audio_io.supported_rates = lambda device: rates
    win._fill_devices()
    H.run_for(0.3)
    v = win.controls.view_settings()
    return v.fmin, v.fmax


# R1-2: the fallback (Explore) reaches its own top again on the 48 kHz mic, not the 16 kHz mic's 8 kHz
facts["r1_2_back_at_48k"] = switch_rate([H.FS])
need(facts["r1_2_back_at_48k"] == (20.0, H.FS / 2) and win.timeline is not None,
     "R1-2: sonar view at 48 kHz -> 16 kHz mic -> 48 kHz mic shows Explore's 20-24,000 Hz")
switch_rate([16000])                                    # Apply view and its Undo on the slow mic keep the whole top
win._show_experiment(BY_KEY["hum"])
win.exp_apply.click()
H.run_for(0.2)
win.run_banner_btn.click()
H.run_for(0.2)
win._show_experiment(EXPERIMENTS[0])
facts["r1_2_after_undo_16k_then_48k"] = switch_rate([H.FS])
need(facts["r1_2_after_undo_16k_then_48k"] == (20.0, H.FS / 2),
     "R1-2: Apply view + Undo on a 16 kHz mic, then a 48 kHz mic: the top reaches 24,000 Hz again")
# …also when the user's view and the applied one look the same on the slow mic (both 20-8,000 Hz) but ask for
# different tops: Undo puts back the user's 24 kHz top, not Explore's "up to the mic's top"
win.controls.fmax.setValue(20000)
win.controls.fmax.setValue(24000)                       # typed: the user's top is 24 kHz
H.run_for(0.2)
switch_rate([16000])
win.exp_apply.click()                                   # Explore's view: also 20-8,000 Hz here
H.run_for(0.2)
win.run_banner_btn.click()                              # Undo
H.run_for(0.2)
facts["r1_2_same_cut_undo_then_96k"] = switch_rate([H.FS, 96000])
need(facts["r1_2_same_cut_undo_then_96k"] == (20.0, 24000.0),
     "R1-2: Undo restores the user's own top even when the applied view looked the same on the slow mic")
audio_io.supported_rates = lambda device: [16000]
close(win)

win = open_window(sonar_path)                           # at startup: saved sonar view, the mic is 16 kHz
H.run_for(1.0)
view = win.controls.view_settings()
facts["c1_startup"] = {"rate": win.input.rate if win.input else None, "timeline": win.timeline is not None,
                       "view": [view.fmin, view.fmax], "experiment": win.experiment.key,
                       "status": win.statusBar().currentMessage()}
need(win.input is not None and win.timeline is not None and view.fmax <= 8000 and view.fmin < view.fmax,
     "C-1: opening with a saved sonar view (Hand sonar picked) on a 16 kHz mic still analyses")
need("too narrow" not in facts["c1_startup"]["status"] and facts["c1_startup"]["status"],
     "C-1: at startup the user is told the view changed")
close(win)

# ---- R1-3: a 40 kHz top set on a 96 kHz mic survives closing the app on a 48 kHz mic --------------------------
audio_io.supported_rates = lambda device: [H.FS, 96000]
win = open_window(settings_path())                      # (make_window would put the 48 kHz-only mic back)
H.run_for(0.5)
win.view.set_span(30.0)                                 # a custom view (no look), so the look row keeps out of it
win.controls.fmax.setValue(40000)                       # typed on the 96 kHz mic
H.run_for(0.3)
facts["r1_3_on_96k"] = win.controls.view_settings().fmax
win._device_chosen(rate=H.FS)
H.run_for(0.3)
facts["r1_3_on_48k"] = win.controls.view_settings().fmax
path = Path(win.settings.fileName())
close(win)                                              # saves the settings
win = open_window(path)
H.run_for(0.5)
facts["r1_3_reopened_48k"] = win.controls.view_settings().fmax
win._device_chosen(rate=96000)
H.run_for(0.3)
facts["r1_3_reopened_96k"] = win.controls.view_settings().fmax
need(facts["r1_3_on_96k"] == 40000 and facts["r1_3_on_48k"] == H.FS / 2 and facts["r1_3_reopened_96k"] == 40000,
     "R1-3: a 40 kHz top set on a 96 kHz mic comes back on the 96 kHz mic after a restart on the 48 kHz mic")
close(win)
audio_io.supported_rates = lambda device: [H.FS]

# ---- C-7: the silence banner after the mic fails to open ----------------------------------------------------
win = H.make_window(silence, size=(1280, 800))
H.run_for(3.0)
shown = win.banner.isVisible()
real = live_window.LiveInput


def unplugged(*a, **k):
    raise OSError("device unplugged")


live_window.LiveInput = unplugged
win._open_input()
H.run_for(0.3)
live_window.LiveInput = real
facts["c7"] = {"banner_on_silence": shown, "banner_after_fail": win.banner.isVisible(), "input": win.input is not None}
need(shown, "C-7: the silence banner shows for a silent mic")
need(win.input is None and not win.banner.isVisible(), "C-7: the banner goes away when the mic fails to open")
close(win)

# ---- L9 / L1 / L20: the tone page's line; the tone page during an experiment that plays its own sweep --------
win = H.make_window(size=(1280, 800))
H.run_for(1.0)
win.inspector.show_page("tone")
win.toggle_tone()
playing_line = win.tone_out.text()
win.toggle_tone()
facts["l9_tone_out"] = [playing_line, win.tone_out.text()]
need(playing_line.startswith("Playing on") and win.tone_out.text() == "",
     "L9: 'Playing on …' shows while the tone plays and goes when it stops")
H.run_for(0.3)
win._show_experiment(short("sweep"))
win.toggle_run()
H.run_for(1.5)                                          # past the 1 s baseline: the run's sweep is on
tone_fields = (win.tone_btn, win.tone_mode, win.tone_freq, win.sweep_from, win.sweep_to, win.sweep_s, win.tone_level,
               win.tone_bigbuf)
facts["l1"] = {"run_tone": [win.tone.playing, win.tone.sweep, win.tone.level_db],
               "fields_enabled": [w.isEnabled() for w in tone_fields], "line": win.tone_out.text(),
               "status": win.statusBar().currentMessage()}
win.tone_mode.set_index(0)                              # Steady and the loudest level, as the audit's clicks did
win._tone_params()
win.tone_level.setValue(-6)
H.run_for(0.1)
facts["l1"]["after_edits"] = [win.tone.sweep, win.tone.level_db]
need(win.run is not None and win.run.running and win.tone.playing, "L1: the sweep experiment plays its sweep")
need(not any(facts["l1"]["fields_enabled"]), "L1: the tone page can't be edited while an experiment runs")
need(win.tone.sweep and win.tone.level_db == -30.0,
     "L1: editing the tone page during a run leaves the run's sweep at -30 dB")
need("plays its own sweep" in win.tone_out.text(), "L1: the tone page says the experiment plays its own sweep")
need(not win.statusBar().currentMessage().startswith("Baseline set"),
     "L20: the run's own baseline sets no 'Baseline set …' status message")
deadline = time.perf_counter() + 20
while win.run is not None and time.perf_counter() < deadline:
    H.run_for(0.2)
need(all(w.isEnabled() for w in tone_fields) and win.tone_out.text() == "",
     "L1: after the run the tone page works again and says nothing")
win.tone_mode.set_index(0)
win.tone_level.setValue(-30)

# ---- REC-01 / CODE-07: the clip player's guard; a finished spoof lets its stream and clip go -----------------
clean, bad = audio_io.finite(np.array([1.0, np.nan, np.inf, -np.inf, 0.5], np.float32))
need(bad == 3 and clean.tolist() == [1.0, 0.0, 0.0, 0.0, 0.5], "REC-01: audio_io.finite zeroes NaN/inf and counts them")
player = audio_io.ClipPlayer()
player.play(np.tile(np.array([np.nan, np.inf, -np.inf, 2.0, -3.0, 0.5], np.float32), 200), H.FS)
H.run_for(0.3)
played = np.concatenate(player._stream.played) if player._stream is not None and player._stream.played else None
facts["rec01_played_max"] = None if played is None else float(np.nanmax(np.abs(played)))
need(played is not None and np.all(np.isfinite(played)) and np.abs(played).max() <= 1.0,
     "REC-01: the clip player sends no NaN/inf and nothing past ±1 to the speakers")
player.release()
need(player._stream is None and len(player._data) == 0, "CODE-07: ClipPlayer.release() closes the stream and frees the clip")
win.spoof_player.play(np.zeros(H.FS // 10, np.float32), H.FS)          # a 0.1 s spoof that ends by itself
win.spoof_playing = live_window.spoof.SHAPES[0]
H.run_for(0.8)
facts["code07_spoof"] = {"playing": win.spoof_playing is not None, "stream": win.spoof_player._stream is not None,
                         "clip": len(win.spoof_player._data)}
need(win.spoof_playing is None and win.spoof_player._stream is None and len(win.spoof_player._data) == 0,
     "CODE-07: a spoof that played to the end closes its stream and lets the clip go")

# ---- L5: Space, Enter and letters go to the control in focus; Space pauses elsewhere ------------------------
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

win.activateWindow()
H.app().processEvents()
win.inspector.show_page("spoof")
win.spoof_shape.setFocus()
H.app().processEvents()
QTest.keyClick(win.spoof_shape, Qt.Key.Key_R)
H.run_for(0.2)
facts["l5_r_in_combo"] = {"recording": win.recorder is not None, "focus": type(QApplication.focusWidget()).__name__}
need(win.recorder is None, "L5: R typed in a focused combo doesn't start a recording")
if win.recorder is not None:
    win.toggle_record()
win.inspector.show_page("tone")
win.tone_btn.setFocus()
H.app().processEvents()
QTest.keyClick(win.tone_btn, Qt.Key.Key_Space)
H.run_for(0.2)
facts["l5_space_on_play"] = {"tone": win.tone.playing, "paused": win.timeline.paused}
need(win.tone.playing and not win.timeline.paused, "L5: Space on a focused Play button plays (and doesn't pause)")
if win.tone.playing:
    win.toggle_tone()
if win.timeline.paused:
    win.toggle_pause()
focused = QApplication.focusWidget()
if focused is not None:
    focused.clearFocus()
H.app().processEvents()
QTest.keyClick(win, Qt.Key.Key_Space)
H.run_for(0.2)
facts["l5_space_unfocused"] = win.timeline.paused
need(win.timeline.paused, "L5: Space with no control in focus still pauses")
if win.timeline.paused:
    win.toggle_pause()

# ---- REC-06: Save picture when the pictures folder can't be made ------------------------------------------
blocker = H.TMP / "not a folder"
blocker.write_text("a file where the pictures folder should go")
real_pictures = live_window.PICTURES
live_window.PICTURES = blocker / "pictures"
try:
    win.save_picture()
    escaped = None
except Exception as e:
    escaped = repr(e)
live_window.PICTURES = real_pictures
facts["rec06_picture"] = {"escaped": escaped, "status": win.statusBar().currentMessage()}
need(escaped is None and win.statusBar().currentMessage().startswith("Couldn't save the picture:"),
     "REC-06: a picture folder that can't be made is reported in the status line")

# ---- CODE-02: a mic that stops delivering sound -----------------------------------------------------------
H.run_for(1.0)
had_monitor_chip = ">Monitoring</a>" in win.readout.chips.text()
win.input._stop.set()                                   # the fake mic stops calling back, as PortAudio does on unplug
H.run_for(3.0)
facts["code02"] = {"status": win.status_info.text(), "line": win.readout.line1.plain(),
                   "chips": win.readout.chips.text()[-120:], "banner": win.banner.isVisible()}
need(had_monitor_chip, "CODE-02: the monitor chip shows while the mic sends sound")
need("stopped sending sound" in win.status_info.text() and "stopped sending sound" in win.readout.line1.plain(),
     "CODE-02: a mic that sends nothing for 2 s is reported in the readout and the status bar")
need(">Monitoring" not in win.readout.chips.text(), "CODE-02: the stale Monitoring chip goes")

# ---- L2 / L12: Rescan closes every stream, re-initialises PortAudio, then reopens the mic ---------------------
rescans: list[dict] = []
real_rescan, real_devices = audio_io.rescan_devices, audio_io.input_devices


def rescan_now() -> None:
    """Stands in for PortAudio's restart: which streams were still open at that moment."""
    rescans.append({"input": win.input is not None, "tone": win.tone._stream is not None,
                    "spoof": win.spoof_player._stream is not None, "chat": win.chat_gui.player._stream is not None})


audio_io.rescan_devices = rescan_now
win.toggle_tone()                                       # something on every output stream
win.spoof_player.play(np.zeros(5 * H.FS, np.float32), H.FS)
win.spoof_playing = live_window.spoof.SHAPES[0]
win.chat_gui.player.play(np.zeros(5 * H.FS, np.float32), H.FS)
H.run_for(0.2)
open_before = {"tone": win.tone._stream is not None, "spoof": win.spoof_player.playing,
               "chat": win.chat_gui.player.playing}
audio_io.input_devices = lambda every_driver=False: []  # the mic was unplugged
win.rescan_btn.click()
H.run_for(0.5)
facts["l2_unplugged"] = {"open_before": open_before, "at_rescan": rescans[:1], "devices": win.device_combo.count(),
                         "placeholder": win.device_combo.placeholderText(), "status": win.status_info.text(),
                         "line": win.readout.line1.plain(), "picture": win.view.ring.isVisible()}
need(all(open_before.values()), "L2: tone, spoof and chat streams were open before Rescan")
need(rescans and not any(rescans[0].values()),
     "L2: Rescan closes the input, tone, spoof and chat streams before PortAudio restarts")
need(win.input is None and win.device_combo.count() == 0
     and win.device_combo.placeholderText() == "No microphone found", "L2: no mic: an empty list with a placeholder")
need("press Rescan" in win.status_info.text() and "press Rescan" in win.readout.line1.plain(),
     "L2: the no-mic message points at Rescan")
need(not win.view.ring.isVisible() and not win.view.peak.isVisible(), "L12: no picture or peak from the old mic stays")
audio_io.input_devices = lambda every_driver=False: [H.DEVICE]      # plugged back in
win.rescan_btn.click()
H.run_for(1.0)
facts["l2_plugged"] = {"input": win.input is not None, "status": win.status_info.text(),
                       "picture": win.view.ring.isVisible(), "rescans": len(rescans)}
need(win.input is not None and win.timeline is not None and win.view.ring.isVisible()
     and "stopped sending" not in win.status_info.text(), "L2: Rescan finds the mic again and it opens")
audio_io.rescan_devices, audio_io.input_devices = real_rescan, real_devices
close(win)

facts["slot_errors"] = [e.strip().splitlines()[-1] for e in errors][:5]
need(not errors, "no errors in Qt slots")
facts["runtime_s"] = round(time.perf_counter() - T_START, 1)
H.report("live_window_fixes", not failures, failures=failures, **facts)
