"""Power-supply transmitter: text sent by switching the CPU load busy/idle, decoded from the mic.

The PSU is simulated: a 9.3 kHz tone whose level follows the busy/idle states 50 ms late with a 40 ms ramp and a
slow +-20 % level drift, plus an 18.6 kHz tone that gets QUIETER when busy, distractors (steady 3.1 and 15 kHz
tones, a 6 kHz tone switching on its own 1.7 s rhythm, 120 Hz hum) and white noise. The real CPU helper never runs.

- Engine, good SNR: 'HI' (1 s and 0.5 s a bit, switch times jittered +-20 ms) decodes with 0 bit errors, 9.3 kHz
  (within 20 Hz) among the tones used, delay 0-0.2 s, start-pattern match >= 0.8, louder/quieter matching the
  first tone (9.3 kHz louder when busy, 18.6 kHz quieter).
- Engine, poor SNR (tone change buried in noise): 0 < bit error rate <= 1, bit_errors equals the decoded/sent
  bit mismatches, every bit compared, and the verdict names the errors or says nothing clearly followed.
- Engine, late sound: the PSU follows the switches 0.25 s late at 0.5 s a bit: the run's idle tail still
  records the last bit, so 'HI' decodes in full with nothing reported cut short; the last phase is labelled as
  listening, not as one more bit.
- Engine, stopped early: a run stopped after 3 message bits (no whole letter) says it is too short to decode,
  not 'Decoded “”'.
- `run transmitter --text OK --bit-s 0.5` through cli.cmd_run in-process, with runs.run_experiment given a
  synthetic source and a stimulus that records the busy/idle switches: decodes 'OK' with 0 errors and writes the
  result JSON next to the recording (in the harness's temp folder).
- `runs.run_experiment` with the late PSU and the picture on: decodes 'HI', and the saved .result.json is the
  returned result (picture_display included).
- App: offscreen live window, Transmitter card. An empty Message turns Start off, with the reason in its tooltip
  and in the line under the Message row (no dialog); 32 letters at 5 s a bit read 'About N min' there. Then
  Message 'HI' at 0.5 s a bit; the window's CPU load is replaced by a recorder of busy/idle states that drives the
  fake mic. The result card shows the decoded text, the bit rate and the bit errors.
- Zebra stripes in experiment mode (hold_s = inf, never shown): Left, Right and Space change nothing and emit no
  pattern, and the box offers only 'H hide box · Esc stop'; with a hold time Right still steps.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import json
import time

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from audiolab import cli, rhythm, runs, transmitter, transmitter_gui
from audiolab.experiments import BY_KEY, EXPERIMENTS
from audiolab.zebra import ZebraScreen

FS = H.FS
PSU_HZ = 9300.0


class Psu:
    """The simulated mic near a power supply: tone levels follow the switches given to `switch`."""

    def __init__(self, seed: int, noise: float = 0.002, on_amp: float = 0.01, off_amp: float = 0.002,
                 delay_s: float = 0.05, tau_s: float = 0.04, second: tuple[float, float] = (0.003, 0.0012)):
        self.rng = np.random.default_rng(seed)
        self.noise, self.on_amp, self.off_amp = noise, on_amp, off_amp
        self.delay, self.tau = int(delay_s * FS), tau_s * FS
        self.second = second                    # 18.6 kHz: (idle, busy) amplitude: quieter when busy
        self.ev_n, self.ev_s = [0], [0]
        self.env = np.array([off_amp, second[0]])
        self.position = 0                       # samples produced so far

    def switch(self, on: bool, at: int | None = None) -> None:
        self.ev_n.append(self.position if at is None else at)
        self.ev_s.append(1 if on else 0)

    def block(self, n0: int, n: int) -> np.ndarray:
        idx = n0 + np.arange(n) - self.delay
        k = np.searchsorted(np.array(self.ev_n), idx, side="right") - 1
        st = np.array(self.ev_s)[np.maximum(k, 0)]
        targets = np.stack((np.where(st, self.on_amp, self.off_amp),
                            np.where(st, self.second[1], self.second[0])), axis=1)
        env = np.empty((n, 2))
        edges = [0, *(np.flatnonzero(np.diff(st)) + 1), n]
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            decay = np.exp(-np.arange(1, b - a + 1) / self.tau)[:, None]
            env[a:b] = targets[a] + (self.env - targets[a]) * decay
            self.env = env[b - 1].copy()
        t = (n0 + np.arange(n)) / FS
        drift = 1 + 0.2 * np.sin(2 * np.pi * t / 30.0)
        x = env[:, 0] * drift * np.sin(2 * np.pi * PSU_HZ * t) + env[:, 1] * np.sin(2 * np.pi * 2 * PSU_HZ * t)
        x += 0.005 * np.sin(2 * np.pi * 3100 * t) + 0.002 * np.sin(2 * np.pi * 15000 * t)
        x += 0.004 * (np.floor(t / 1.7) % 2) * np.sin(2 * np.pi * 6000 * t)
        x += 0.004 * np.sin(2 * np.pi * 120 * t)
        x += self.noise * self.rng.standard_normal(n)
        self.position = n0 + n
        return x.astype(np.float32)


def offline(text: str, bit_s: float, seed: int, stop_s: float | None = None, **psu) -> dict:
    """Synthesise a whole run on the planned schedule (switch times jittered +-20 ms) and decode it; `stop_s`:
    the run stopped then."""
    exp = transmitter.with_message(BY_KEY["transmitter"], text, bit_s)
    rng = np.random.default_rng(seed + 100)
    plan = rhythm.schedule(exp.protocol)
    bounds = [0.0]
    for ph in plan:
        bounds.append(max(bounds[-1] + 0.05, ph.end + float(rng.uniform(-0.02, 0.02))))
    bounds[-1] = plan[-1].end
    phases = [rhythm.Phase(ph.kind, ph.round, a, b) for ph, a, b in zip(plan, bounds[:-1], bounds[1:])]
    if stop_s is not None:
        phases = [rhythm.Phase(ph.kind, ph.round, ph.start, min(ph.end, stop_s)) for ph in phases
                  if ph.start < stop_s]
    sim = Psu(seed, **psu)
    for ph in phases:
        sim.switch(ph.kind == rhythm.ON, int(round(ph.start * FS)))
    n = int(round((bounds[-1] if stop_s is None else stop_s) * FS))
    x = np.concatenate([sim.block(a, min(FS, n - a)) for a in range(0, n, FS)])
    return rhythm.analyse(x, FS, phases, exp)


def mismatches(r: dict) -> int:
    return sum(a != b for a, b in zip(r["decoded_bits"], r["sent_bits"]))


class SynthSource:
    """runs.run_experiment's mic: 0.1 s of simulated PSU sound a read (so a run goes ~10x real time)."""
    rate = FS
    name = "synthetic PSU"

    def __init__(self, sim: Psu):
        self.sim, self.n = sim, 0

    def read(self) -> np.ndarray:
        x = self.sim.block(self.n, FS // 10)
        self.n += len(x)
        return x

    def close(self) -> None:
        pass


class RecordingStimulus(runs.Stimulus):
    """Stands in for the CPU load: records each busy/idle switch and drives the simulated PSU."""

    def __init__(self, sim: Psu):
        self.sim, self.states = sim, []

    def set_on(self, on: bool) -> None:
        self.states.append(on)
        self.sim.switch(on)


class FakeLoad:
    """Stands in for the live window's CpuLoad: records busy/idle and drives the simulated PSU."""

    def __init__(self, sim: Psu):
        self.sim, self.busy, self.states = sim, False, []

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.states.append(busy)
        self.sim.switch(busy)

    def warm(self) -> None:
        pass

    prepare = warm

    def shutdown(self) -> None:
        pass

    def set_priority(self, priority: str) -> None:
        pass


facts: dict = {}
ok = True
t_start = time.perf_counter()

# ---- encoding and defaults ----
exp = BY_KEY["transmitter"]
p = exp.protocol
facts["default_text"] = transmitter.sent_text(p)
facts["default_bit_s"] = 2 * p.slot_s
facts["default_slots"] = len(p.pattern)
facts["default_seconds"] = p.seconds
roundtrip = transmitter.bits_text(transmitter.text_bits("Hi 42!")) == "Hi 42!"
whine = rhythm.schedule(BY_KEY["whine"].protocol)
old_schedules = all(e.protocol.pattern is None for e in EXPERIMENTS if e.protocol and e.key != "transmitter") and \
    len(whine) == 1 + 2 * 8 and whine[1].end - whine[1].start == 5.0
ok &= (facts["default_text"] == "HI" and facts["default_bit_s"] == 1.0 and facts["default_slots"] == 46
       and roundtrip and old_schedules and p.stimulus == "load")
facts["encoding_ok"] = bool(roundtrip and old_schedules)

# ---- engine, good SNR ----
for name, bit_s in (("good_1s", 1.0), ("good_0.5s", 0.5)):
    r = offline("HI", bit_s, seed=3)
    first_louder = abs(r["tone_hz"] - PSU_HZ) <= 20
    good = (r["decoded_text"] == "HI" and r["bit_errors"] == 0 and r["bits_compared"] == 16
            and any(abs(f - PSU_HZ) <= 20 for f in r["tones_hz"]) and 0.0 <= r["delay_s"] <= 0.2
            and r["preamble_match"] >= 0.8 and r["louder_when"] == ("busy" if first_louder else "idle"))
    ok &= good
    facts[name] = {k: r[k] for k in ("verdict", "decoded_text", "bit_errors", "bit_error_rate", "bit_rate_bps",
                                     "tone_hz", "tones_hz", "delay_s", "preamble_match", "margin_db",
                                     "weakest_margin_db")} | {"passed": good}

# ---- engine, poor SNR ----
r = offline("HI", 1.0, seed=5, noise=0.02, on_amp=0.0012, off_amp=0.0008, second=(0.0, 0.0))
poor = (r["bits_compared"] == 16 and r["bit_errors"] == mismatches(r) and 0 < r["bit_errors"] <= 16
        and 0 < r["bit_error_rate"] <= 1 and ("wrong" in r["verdict"] or "No pitch clearly" in r["verdict"]))
ok &= poor
facts["poor"] = {k: r[k] for k in ("verdict", "decoded_text", "bit_errors", "bit_error_rate", "preamble_match",
                                   "margin_db")} | {"passed": poor}

# ---- engine, late sound (the idle tail records the last bit) ----
r = offline("HI", 0.5, seed=3, delay_s=0.25)
late_p = transmitter.with_message(BY_KEY["transmitter"], "HI", 0.5).protocol
tail = rhythm.schedule(late_p)[-1]
late = (r["decoded_text"] == "HI" and r["bits_compared"] == 16 and r["bit_errors"] == 0 and "problem" not in r
        and rhythm.phase_label(late_p, tail, late_p.rounds) == "CPU idle, listening for the last bit"
        and tail.round == late_p.rounds and late_p.seconds == tail.end)
ok &= late
facts["late_0.25s"] = {k: r.get(k) for k in ("verdict", "decoded_text", "bits_compared", "delay_s", "problem")} | {
    "tail": [tail.start, tail.end], "passed": late}

# ---- engine, stopped before the first letter was complete ----
r = offline("HI", 1.0, seed=3, stop_s=5 + 7 + 3.5)     # baseline, start pattern, 3 message bits
early = (1 <= r["bits_compared"] < 8 and r["verdict"] == "Too short to decode"
         and not r["verdict"].startswith("Decoded"))
ok &= early
facts["stopped_early"] = {k: r.get(k) for k in ("verdict", "bits_compared", "problem")} | {"passed": early}

# ---- `run transmitter` in-process ----
sim = Psu(seed=7)
stim = RecordingStimulus(sim)
original = runs.run_experiment
runs.run_experiment = lambda *a, **k: original(*a, **k, source=SynthSource(sim), stimulus=stim)
try:
    args = cli.build_parser().parse_args(["run", "transmitter", "--text", "OK", "--bit-s", "0.5", "--no-png"])
    t0 = time.perf_counter()
    r = args.run(args)
    cli_s = time.perf_counter() - t0
finally:
    runs.run_experiment = original
saved = json.loads(Path(r["result_json"]).read_text(encoding="utf-8"))
cli_ok = (r["decoded_text"] == "OK" and r["bit_errors"] == 0 and r["sent_text"] == "OK" and r["bit_s"] == 0.5
          and saved["decoded_text"] == "OK" and Path(r["result_json"]).is_relative_to(H.TMP)
          and stim.states.count(True) > 0 and r["load_priority"] == "below_normal")
ok &= cli_ok
facts["cli"] = {"verdict": r["verdict"], "bit_rate_bps": r["bit_rate_bps"], "switches": len(stim.states),
                "seconds": round(cli_s, 1), "passed": cli_ok}

# ---- runs.run_experiment, late PSU, picture on: the saved result is the returned one ----
sim = Psu(seed=13, delay_s=0.25)
r = runs.run_experiment("transmitter", text="HI", bit_s=0.5, source=SynthSource(sim), stimulus=RecordingStimulus(sim))
saved = json.loads(Path(r["result_json"]).read_text(encoding="utf-8"))
run_ok = (r["decoded_text"] == "HI" and r["bit_errors"] == 0 and "problem" not in r and "picture_display" in r
          and Path(r["png"]).is_file() and Path(r["result_json"]).is_relative_to(H.TMP)
          and saved == json.loads(json.dumps(r)))
ok &= run_ok
facts["run_late_picture"] = {"verdict": r["verdict"], "saved_equals_returned": saved == json.loads(json.dumps(r)),
                             "missing_in_saved": sorted(set(r) - set(saved)), "passed": run_ok}

# ---- the app ----
sim = Psu(seed=11)
win = H.make_window(signal=sim.block)
win.load.shutdown()
win.load = FakeLoad(sim)
win.inspector.show_page("experiments")             # where the picker and its Message row live
win.exp_combo.setCurrentIndex(next(i for i, e in enumerate(EXPERIMENTS) if e.key == "transmitter"))
row_visible = win.tx_row.isVisible() and win.tx_row.text.text() == "HI"
row_default = win.tx_row.length.text()
win.tx_row.text.setText("")
H.run_for(0.1)
empty = {"start_enabled": win.exp_start.isEnabled(), "tooltip": win.exp_start.toolTip(),
         "line": win.tx_row.length.text(), "can_start": transmitter_gui.can_start(win)}
win.toggle_run()                                    # refused quietly: no run, no dialog
empty["run_started"] = win.run is not None
win.tx_row.text.setText("x" * transmitter.MAX_TEXT_BYTES)
win.tx_row.bit_s.setValue(5.0)
H.run_for(0.1)
long_line = win.tx_row.length.text()
row_ok = (row_default.startswith("About ") and row_default.endswith(" s")
          and not empty["start_enabled"] and not empty["can_start"] and not empty["run_started"]
          and empty["tooltip"] and empty["line"] == empty["tooltip"]
          and long_line.startswith("About ") and long_line.endswith(" min") and win.exp_start.isEnabled()
          and win.exp_start.toolTip().startswith(long_line))
ok &= row_ok
facts["message_row"] = {"default": row_default, "empty": empty, "long_32_at_5s": long_line, "passed": row_ok}
win.tx_row.text.setText("HI")
win.tx_row.bit_s.setValue(0.5)
H.run_for(1.0)
win.toggle_run()
started = win.run is not None and win.run.running
deadline = time.perf_counter() + 60
while win.run is not None and time.perf_counter() < deadline:
    H.run_for(0.5)
title, lines = win.result_title.text(), win.result_lines.text()
app_ok = (row_visible and started and win.run is None and "HI" in title and "no bit errors" in title
          and "bits a second" in lines and "came out right" in lines and win.load.states.count(True) >= 10
          and not win.load.busy)
ok &= app_ok
facts["app"] = {"title": title, "lines": lines[:400], "switches": len(win.load.states), "row_visible": row_visible,
                "passed": app_ok}

# ---- zebra stripes: an experiment's on/off rhythm can't be changed from the keyboard ----
screen = QApplication.primaryScreen()
shown: list[str] = []
z = ZebraScreen(screen, float("inf"), 24000.0)
z.patternChanged.connect(lambda pat: shown.append(pat.label))
z.show_period(0)
shown.clear()
for key in (Qt.Key.Key_Right, Qt.Key.Key_Left, Qt.Key.Key_Space):
    QTest.keyClick(z, key)
box = z.box.text()
manual: list[str] = []
zm = ZebraScreen(screen, 5.0, 24000.0)
zm.patternChanged.connect(lambda pat: manual.append(pat.label))
QTest.keyClick(zm, Qt.Key.Key_Right)
zebra_ok = (shown == [] and z.index == 0 and not z.paused and "H hide box · Esc stop" in box
            and "change" not in box and "Space" not in box and manual == ["stripes 8 px"])
ok &= zebra_ok
facts["zebra_experiment_keys"] = {"emitted": shown, "paused": z.paused, "manual_right": manual,
                                  "keys_line": box.rsplit("<br>", 1)[-1], "passed": zebra_ok}
z.deleteLater()
zm.deleteLater()
facts["runtime_s"] = round(time.perf_counter() - t_start, 1)
H.report("transmitter", bool(ok), **facts)
