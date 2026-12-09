"""Room map window, offscreen, in both clock modes on the harness's fake streams: the speakers on a (fake) G-Track
headphone jack (one duplex stream) and on other speakers (separate input and output streams, the mic's clock
60 ppm fast). The mic is synthesised from what the fake speakers play: each program the window starts is found in
the played audio (its start frame and level) and roommap's shoebox simulation of it is mixed into the mic at the
frame the capture contract says. Level check, start calibration, 8 spots, clicking an earlier spot at another
height (the Mic height box keeps its value), a Redo of it (it keeps its own height) and one more spot (at the box's
height), end calibration, map (walls reported), session saved under H.TMP, then reopened in a new window: the same
map, no new stream opened, the measured spacing in the greyed spacing box, and the user's saved Setup values
untouched after closing it. The blue next step follows the flow: Check level, Calibrate, Capture spot, then (separate
clocks) Calibrate again before Map. A start calibration that hears nothing leaves no session behind (Louder and the
setup stay usable, no new folder under recordings/maps). The speakers stopping mid-capture keeps the session (its
spots, Map) and says so; Start session asks first (declining keeps it all and Map still builds; agreeing starts
afresh). Stop during a countdown or the level check's sweeps: the button turns into a red Stop with the countdown
plate over the plots, and stopping leaves the window idle with its streams open. Also: the live window's Room map
entry shows "Open Room map", opens the window without opening any stream, and after the live window switches mic,
Start session uses the new mic and channel."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import json
import math
import threading
import time
from dataclasses import replace

import numpy as np

from audiolab import roommap as rm
from audiolab.audio_io import WASAPI, Device

FS = H.FS
ROOM = rm.Room(size_m=(4.0, 5.0, 2.6), corner_m=(-1.9, -0.45), rotation_deg=4.0, absorption=0.35)
SPACING, SPEAKER_H = 1.2, 1.05
SPOTS = 8
LATENCY = {rm.DUPLEX: 0.0123, rm.SEPARATE: 0.0873}
DRIFT_PPM = {rm.DUPLEX: 0.0, rm.SEPARATE: 60.0}
NOISE_DB = -75.0
NEW_PROGRAM_S = 0.8          # silence before a program's first sweep (between programs >= 1.1 s; inside one <= 0.5 s)
SPEAKERS = rm.speaker_positions(rm.Setup(speaker_height_m=SPEAKER_H), SPACING)
CALIB_MIC = SPEAKERS[rm.LEFT] + np.array([0.0, rm.Setup().calib_offset_m, 0.0])
OUTPUTS = [Device(999, "Fake speakers (checks)", WASAPI, 2, FS),
           Device(998, "Headphones (G-Track Pro) (checks)", WASAPI, 2, FS)]


def spot_positions() -> list:
    rng = np.random.default_rng(7)
    out = []
    while len(out) < SPOTS:
        p = np.array([rng.uniform(-2.5, 2.5), rng.uniform(0.6, 5.0), rng.choice([1.0, 1.1, 1.2, 1.35])])
        if ROOM.contains(p, 0.45) and all(np.linalg.norm(p[:2] - q[:2]) > 0.5 for q in out):
            out.append(p)
    return out


class SyntheticMic:
    """H.INPUT[0]: room noise plus, for every program the fake speakers play, roommap's simulation of the room's
    answer at the mic's current position `pos`, placed at the program's start frame (duplex: the same stream's
    frame; separate: the input frame with the output's index, the mic clock drifting)."""

    def __init__(self, clock: str):
        self.clock, self.drift, self.latency = clock, DRIFT_PPM[clock], LATENCY[clock]
        self.pos = CALIB_MIC
        self.plan = rm.SweepPlan()
        sw = rm.sweep(self.plan, FS)
        self.s0 = int(np.flatnonzero(sw)[0])
        self.first = rm.schedule(self.plan, FS).events[0].start + self.s0     # program frame of the first sample
        self.sweep = sw
        self.renders: list[dict] = []
        self.ring = np.zeros((10 * FS, 2), np.float32)       # recent played frames by absolute index
        self.scanned = 0                                      # played frames looked at
        self.blocks = 0
        self.silent = 10 * FS
        self.stream = None
        self.programs: list[dict] = []                        # found: start frame, level, mic position
        self.lock = threading.Lock()

    def _speakers(self):
        outs = [s for s in H.STREAMS if s.out_channels and not s.closed]
        return outs[-1] if outs else None

    def _scan(self, out) -> None:
        if out is not self.stream:
            self.stream, self.blocks, self.scanned, self.silent = out, 0, 0, 10 * FS
            self.renders = []
        while self.blocks < len(out.played):
            b = out.played[self.blocks][:, :2]
            self.blocks += 1
            n0, n = self.scanned, len(b)
            idx = (n0 + np.arange(n)) % len(self.ring)
            self.ring[idx] = b
            loud = np.flatnonzero(np.any(b != 0, axis=1))
            if len(loud) and self.silent + loud[0] >= NEW_PROGRAM_S * FS:
                self._start(n0 + int(loud[0]), b[loud[0]:])
            self.silent = (n - 1 - int(loud[-1])) if len(loud) else self.silent + n
            self.scanned = n0 + n
            self._verify()

    def _start(self, q: int, x: np.ndarray) -> None:
        """A new program: its first sample went out at frame q; its level from the sweep's known shape."""
        P = q - self.first
        k = int(np.argmax(np.abs(self.sweep[self.s0:self.s0 + len(x)])))
        level = 20 * math.log10(abs(float(x[k, 0]) / self.sweep[self.s0 + k]))
        for r in self.renders:                                  # a new program: earlier ones have ended
            r["end"] = min(r["end"], P)
        plan = replace(self.plan, level_db=level)
        sig = rm.simulate_capture(ROOM, SPEAKERS, self.pos, plan, FS, clock=self.clock, drift_ppm=self.drift,
                                  latency_s=self.latency, start_s=P / FS, noise_db=-200.0, seed=len(self.programs))
        sch = rm.schedule(plan, FS)
        self.renders.append({"start": P, "sig": sig, "end": P + len(sig),
                             "events": [P + e.start + self.s0 for e in sch.events[1:]]})
        self.programs.append({"start": P, "level_db": round(level, 2), "pos": [round(float(v), 3) for v in self.pos]})

    def _verify(self) -> None:
        """Sweeps the simulation assumed but the speakers didn't play (a shorter program) are cut off."""
        for r in self.renders:
            while r["events"] and self.scanned >= r["events"][0] + 16:
                e = r["events"].pop(0)
                seg = self.ring[np.arange(e, e + 16) % len(self.ring)]
                if not np.any(seg != 0):
                    r["end"] = min(r["end"], e - self.s0)
                    r["events"] = []

    def __call__(self, n0: int, frames: int, channels: int) -> np.ndarray:
        with self.lock:
            out = self._speakers()
            if out is not None and self.clock == rm.SEPARATE:      # the speakers' thread may lag the mic's a little
                need = n0 + frames - int(self.latency * FS) + 1
                deadline = time.perf_counter() + 2.0
                while out.frames_done < need and out.active and time.perf_counter() < deadline:
                    time.sleep(0.0005)
            y = 10 ** (NOISE_DB / 20) * np.random.default_rng(n0 + 17).standard_normal(frames)
            if out is not None:
                self._scan(out)
                for r in self.renders:
                    a, b = max(n0, r["start"]), min(n0 + frames, r["end"])
                    if b > a:
                        y[a - n0:b - n0] += r["sig"][a - r["start"]:b - r["start"]]
            return np.repeat(y.astype(np.float32)[:, None], channels, axis=1)


def primary(win) -> str | None:
    """The text of the window's blue next-step button on the Setup and Measure pages (None when there is none)."""
    for b in (win.start_btn, win.level_check_btn, win.cal_btn, win.capture_btn, win.map_btn):
        if b.objectName() == "primary":
            return b.text()
    return None


def wait(win, timeout: float = 180.0) -> float:
    t0 = time.perf_counter()
    H.run_for(0.05)
    while win.busy and time.perf_counter() - t0 < timeout:
        H.run_for(0.05)
    return time.perf_counter() - t0


def map_facts(res: rm.MapResult, truth: list) -> dict:
    pos = [float(np.linalg.norm(np.asarray(s.position_m) - p)) * 100 if s.position_m is not None else math.inf
           for s, p in zip(res.spots, truth)]
    walls = []
    for f in res.walls:
        best = min(ROOM.walls(), key=lambda w: abs((f.angle_deg - w.angle_deg + 180) % 360 - 180))
        walls.append({"label": f.label, "found_m": round(f.distance_m, 3), "true_m": round(best.distance_m, 3),
                      "err_cm": round(abs(f.distance_m - best.distance_m) * 100, 2)})
    return {"pos_err_cm_max": round(max(pos), 2), "walls_found": len(res.walls), "walls": walls,
            "ceiling_m": None if res.ceiling is None else round(res.ceiling.height_m, 3),
            "spacing_m": round(res.spacing_m, 4), "notes": res.notes}


def same_map(a: rm.MapResult, b: rm.MapResult) -> bool:
    da, db = a.to_dict(), b.to_dict()
    return (json.dumps(da["walls"]) == json.dumps(db["walls"]) and json.dumps(da["ceiling"]) == json.dumps(db["ceiling"])
            and [s["position_m"] for s in da["spots"]] == [s["position_m"] for s in db["spots"]])


def run_mode(clock: str, truth: list) -> dict:
    from PySide6.QtCore import QSettings

    from audiolab.roommap_window import INCH, RoomMapWindow
    mic = SyntheticMic(clock)
    H.INPUT[0] = mic
    t0 = time.perf_counter()
    win = RoomMapWindow(H.DEVICE, 0, outputs=OUTPUTS, countdown_s=0.2)
    win.show()
    win.output_combo.setCurrentIndex(1 if clock == rm.DUPLEX else 0)
    win.speaker_h.setValue(SPEAKER_H / INCH)
    facts: dict = {"clock_shown": win.clock, "gtrack_warning_shown": not win.gtrack_label.isHidden()}
    before = len(H.STREAMS)
    facts["session_started"] = win.start_session()
    opened = H.STREAMS[before:]
    facts["streams_opened"] = [s.kind for s in opened]
    facts["level_start_db"] = win.level_db
    facts["next_after_start"] = primary(win)

    mic.pos = truth[0]                                    # the level check: the mic out in the room
    win.check_level()
    wait(win)
    facts["level_check"] = None if win.level is None else win.level.to_dict()
    facts["level_status"] = win.status.text()
    facts["next_after_level"] = primary(win)
    win.louder_btn.click()
    facts["louder_db"] = win.level_db
    win.quieter_btn.click()

    mic.pos = CALIB_MIC
    win.calibrate("start")
    wait(win)
    for p in truth:
        mic.pos = p
        win.mic_h.setValue(p[2] / INCH)
        win.capture_spot()
        wait(win)
    k = next((i for i, p in enumerate(truth) if abs(p[2] - truth[-1][2]) > 0.05), 0)   # not at the last height
    sid = f"spot-{k + 1:02d}"
    box_in = win.mic_h.value()                            # the last spot's height
    win.spot_list.setCurrentRow(k)                        # click an earlier spot to look at it
    after_click_in = win.mic_h.value()
    mic.pos = truth[k]                                    # the mic back at that spot, then Redo
    win.redo_spot()
    wait(win)
    r = win.spot_results.get(sid)
    mic.pos = truth[-1]                                   # one more spot, at the box's height
    win.capture_spot()
    wait(win)
    new = win.spot_results.get(f"spot-{SPOTS + 1:02d}")
    truth = truth + [truth[-1]]
    facts["redo"] = {"spot": sid, "true_height_m": round(float(truth[k][2]), 3),
                     "box_m": round(box_in * INCH, 4), "box_after_click_m": round(after_click_in * INCH, 4),
                     "height_used_m": None if r is None else round(r.mic_height_m, 4),
                     "pos_err_cm": None if r is None or r.position_m is None else
                     round(float(np.linalg.norm(np.asarray(r.position_m) - truth[k])) * 100, 2),
                     "next_spot_height_m": None if new is None else round(new.mic_height_m, 4)}
    facts["next_before_end"] = primary(win)
    mic.pos = CALIB_MIC
    win.calibrate("end")
    wait(win)
    facts["next_after_end"] = primary(win)
    facts["calibrations"] = {k: c.to_dict() for k, c in win.calibrations.items()}
    facts["spots"] = len(win.spot_results)
    facts["spot_problems"] = {k: r.quality.problems for k, r in win.spot_results.items() if r.quality.problems}
    facts["map_enabled"] = win.map_btn.isEnabled()
    win.build_map()
    wait(win)
    res = win.map_result
    facts["error"] = win.error
    facts["map"] = None if res is None else map_facts(res, truth)
    folder = win.save()
    facts["saved_under_tmp"] = folder is not None and Path(folder).is_relative_to(H.TMP)
    facts["saved_files"] = sorted(p.name for p in Path(folder).iterdir()) if folder else []
    win.finish_session()
    facts["streams_closed"] = all(s.closed for s in opened)
    facts["programs_heard"] = len(mic.programs)
    win.close()

    n = len(H.STREAMS)
    settings = QSettings(str(H.TMP / f"roommap-{clock}.ini"), QSettings.Format.IniFormat)
    mine = {"spacing_auto": False, "spacing_in": 50.0, "speaker_height_in": 30.0, "mic_height_in": 20.0}
    for k, v in mine.items():
        settings.setValue(f"roommap/{k}", v)
    again = RoomMapWindow(H.DEVICE, 0, outputs=OUTPUTS, countdown_s=0.2, settings=settings)
    again.show()
    again.open_session(folder)
    wait(again)
    facts["reopen_error"] = again.error
    facts["reopened_same_map"] = bool(res is not None and again.map_result is not None
                                      and same_map(res, again.map_result))
    facts["reopen_new_streams"] = len(H.STREAMS) - n
    facts["opened_shows"] = {"speaker_height_in": again.speaker_h.value(), "spacing_auto": again.spacing_auto.isChecked(),
                             "spacing_in": again.spacing_in.value(),
                             "measured_in": None if again.map_result is None else
                             round(again.map_result.spacing_m / INCH, 2)}
    again.close()
    settings.sync()
    facts["settings_after_viewing"] = {k: settings.value(f"roommap/{k}", type=type(v)) for k, v in mine.items()}
    facts["seconds"] = round(time.perf_counter() - t0, 1)
    m = facts["map"] or {}
    shows = facts["opened_shows"]
    flow = (facts["next_after_start"] == "Check level" and facts["next_after_level"] == "Calibrate"
            and "Level is fine: calibrate next" in facts["level_status"]
            and facts["next_before_end"] == ("Calibrate again" if clock == rm.SEPARATE else "Map")
            and facts["next_after_end"] == "Map")
    facts["ok"] = bool(facts["session_started"] and facts["streams_closed"] and facts["saved_under_tmp"]
                       and facts["spots"] == SPOTS + 1 and facts["map_enabled"] and m.get("walls_found", 0) >= 1
                       and m.get("pos_err_cm_max", math.inf) <= 5.0 and facts["reopened_same_map"]
                       and facts["reopen_new_streams"] == 0 and set(facts["calibrations"]) == {"start", "end"}
                       and facts["level_check"] is not None and facts["louder_db"] == facts["level_start_db"] + 3
                       and facts["redo"]["box_after_click_m"] == facts["redo"]["box_m"]
                       and facts["redo"]["height_used_m"] is not None
                       and abs(facts["redo"]["height_used_m"] - facts["redo"]["true_height_m"]) < 0.005
                       and facts["redo"]["pos_err_cm"] is not None and facts["redo"]["pos_err_cm"] <= 5.0
                       and facts["redo"]["next_spot_height_m"] == facts["redo"]["box_m"] and flow
                       and shows["speaker_height_in"] != mine["speaker_height_in"] and shows["spacing_auto"]
                       and shows["measured_in"] is not None and abs(shows["spacing_in"] - shows["measured_in"]) < 0.06
                       and facts["settings_after_viewing"] == mine)
    return facts


def stream_failure_facts(truth: list) -> dict:
    """The speakers stop in the middle of a capture after MIN_SPOTS spots: the window keeps the stopped session (its
    spots, Map enabled) and says the spots are saved; Start session asks first, declining keeps everything and Map
    still builds; agreeing starts a fresh session."""
    from audiolab.roommap_window import INCH, MIN_SPOTS, RoomMapWindow
    mic = SyntheticMic(rm.DUPLEX)
    H.INPUT[0] = mic
    win = RoomMapWindow(H.DEVICE, 0, outputs=OUTPUTS, countdown_s=0.2)
    win.show()
    win.output_combo.setCurrentIndex(1)
    win.speaker_h.setValue(SPEAKER_H / INCH)
    win.start_session()
    mic.pos = CALIB_MIC
    win.calibrate("start")
    wait(win)
    for p in truth[:MIN_SPOTS]:
        mic.pos = p
        win.mic_h.setValue(p[2] / INCH)
        win.capture_spot()
        wait(win)
    folder = None if win.session is None else win.session.folder
    win.capture_spot()
    t0 = time.perf_counter()
    while win._take is None and win.busy and time.perf_counter() - t0 < 10:
        H.run_for(0.02)
    for s in H.STREAMS:
        if not s.closed and s.out_channels:
            s.active = False
    wait(win, 10)
    facts = {"error": win.error, "spots": len(win.spot_results), "streams_closed": win.audio is None,
             "map_enabled": win.map_btn.isEnabled()}
    asked = []
    win._confirm_new_session = lambda: asked.append(True) and False
    facts["start_again"] = win.start_session()
    facts["asked"] = bool(asked)
    facts["spots_after_declining"] = len(win.spot_results)
    facts["same_session"] = win.session is not None and win.session.folder == folder
    facts["map_enabled_after_declining"] = win.map_btn.isEnabled()
    win.build_map()
    wait(win)
    facts["map_walls"] = None if win.map_result is None else len(win.map_result.walls)
    win._confirm_new_session = lambda: True
    facts["start_new"] = win.start_session()
    facts["spots_in_new"] = len(win.spot_results)
    win.finish_session()
    win.close()
    facts["ok"] = bool(f"The {MIN_SPOTS} spots so far are saved; press Map" in facts["error"]
                       and facts["spots"] == MIN_SPOTS and facts["streams_closed"] and facts["map_enabled"]
                       and not facts["start_again"] and facts["asked"] and facts["spots_after_declining"] == MIN_SPOTS
                       and facts["same_session"] and facts["map_enabled_after_declining"]
                       and (facts["map_walls"] or 0) >= 1 and facts["start_new"] and facts["spots_in_new"] == 0)
    return facts


def stop_facts() -> dict:
    """Stop during a start calibration's countdown and during the level check's sweeps: the pressed button becomes a
    red "Stop" with the countdown plate over the plots; stopping ends the countdown before any sound, or closes the
    streams mid-sweep and opens them again (no session yet), leaving the window idle and usable."""
    from audiolab.roommap_window import RoomMapWindow
    win = RoomMapWindow(H.DEVICE, 0, outputs=OUTPUTS, countdown_s=30.0)
    win.show()
    win.output_combo.setCurrentIndex(0)
    win.start_session()
    first = win.audio
    win.calibrate("start")
    H.run_for(0.2)
    facts = {"countdown_button": [win.cal_btn.text(), win.cal_btn.objectName()],
             "countdown_plate": [win.plate.isVisible(), win.plate_big.text()]}
    win.cal_btn.click()
    H.run_for(0.2)
    facts["after_countdown_stop"] = {"busy": win.busy, "button": win.cal_btn.text(), "plate": win.plate.isVisible(),
                                     "same_streams": win.audio is first, "session": win.session is not None}
    win.check_level()
    H.run_for(0.05)
    facts["sweep_running"] = win._take is not None
    facts["sweep_button"] = [win.level_check_btn.text(), win.level_check_btn.objectName()]
    facts["sweep_plate"] = [win.plate.isVisible(), win.plate_big.text()]
    win.level_check_btn.click()
    H.run_for(0.3)
    facts["after_sweep_stop"] = {"busy": win.busy, "button": win.level_check_btn.text(), "plate": win.plate.isVisible(),
                                 "old_streams_closed": not first.is_open,
                                 "reopened": win.audio is not None and win.audio is not first and win.audio.alive,
                                 "level": win.level is not None, "status": win.status.text()}
    win.finish_session()
    win.close()
    a, b = facts["after_countdown_stop"], facts["after_sweep_stop"]
    facts["ok"] = bool(facts["countdown_button"] == ["Stop", "danger"] and facts["countdown_plate"][0]
                       and facts["countdown_plate"][1].isdigit() and not a["busy"] and a["button"] == "Calibrate"
                       and not a["plate"] and a["same_streams"] and not a["session"] and facts["sweep_running"]
                       and facts["sweep_button"] == ["Stop", "danger"] and facts["sweep_plate"][0]
                       and not b["busy"] and b["button"] == "Check level" and not b["plate"]
                       and b["old_streams_closed"] and b["reopened"] and not b["level"])
    return facts


def failed_calibration_facts() -> dict:
    """Start session, then a start calibration that hears nothing (speakers off): the plain-English error, and
    no session left behind: Louder and Speaker height stay usable and nothing is added under recordings/maps."""
    from audiolab import paths
    from audiolab.roommap_window import RoomMapWindow
    root = paths.RECORDINGS / "maps"
    before = set(root.iterdir()) if root.is_dir() else set()
    mic = H.INPUT[0]
    H.INPUT[0] = lambda n0, frames, channels: np.zeros((frames, channels), np.float32)
    try:
        win = RoomMapWindow(H.DEVICE, 0, outputs=OUTPUTS, countdown_s=0.2)
        win.show()
        win.start_session()
        win.calibrate("start")
        wait(win)
        facts = {"error": win.error, "session_kept": win.session is not None,
                 "louder_enabled": win.louder_btn.isEnabled(), "speaker_height_enabled": win.speaker_h.isEnabled(),
                 "new_under_maps": sorted(p.name for p in (set(root.iterdir()) if root.is_dir() else set())
                                          - before)}
        win.finish_session()
        win.close()
    finally:
        H.INPUT[0] = mic
    facts["ok"] = (facts["error"].startswith("Couldn't hear the left speaker") and not facts["session_kept"]
                   and facts["louder_enabled"] and facts["speaker_height_enabled"] and not facts["new_under_maps"])
    return facts


def entry_facts() -> dict:
    from audiolab.experiments import EXPERIMENTS
    win = H.make_window()
    i = next(k for k, e in enumerate(EXPERIMENTS) if e.key == "roommap")
    win.exp_combo.setCurrentIndex(i)
    H.run_for(0.2)
    facts = {"open_button_shown": not win.exp_open.isHidden(), "start_hidden": win.exp_start.isHidden(),
             "free_play_hidden": win.exp_free.isHidden()}
    win.exp_combo.setCurrentIndex(0)
    facts["explore_free_play_shown"] = not win.exp_free.isHidden() and win.exp_open.isHidden()
    win.exp_combo.setCurrentIndex(i)
    n = len(H.STREAMS)
    win.exp_open.click()
    H.run_for(0.3)
    rmw = getattr(win, "roommap_window", None)
    facts["window_opened"] = rmw is not None and rmw.isVisible()
    facts["streams_opened_by_opening"] = len(H.STREAMS) - n
    other = Device(997, "Other mic (checks)", WASAPI, 2, FS)
    win.input.close()
    win.input = H.FakeInput(other, FS, 1)                # the Mic page switched to another mic, channel 2
    win.exp_open.click()                                  # the same Room map window again
    H.run_for(0.3)
    rmw.output_combo.addItem(OUTPUTS[0].name, OUTPUTS[0])
    rmw.output_combo.setCurrentIndex(rmw.output_combo.count() - 1)
    started = rmw.start_session()
    facts["after_mic_switch"] = {"same_window": getattr(win, "roommap_window", None) is rmw, "started": started,
                                 "label": rmw.mic_label.text(),
                                 "session_mic": None if rmw.audio is None else rmw.audio.mic.name,
                                 "session_channel": None if rmw.audio is None else rmw.audio.channel}
    rmw.finish_session()
    win.close()
    H.run_for(0.3)
    facts["closes_with_live_window"] = getattr(win, "roommap_window", None) is None or not rmw.isVisible()
    sw = facts["after_mic_switch"]
    facts["ok"] = (facts["open_button_shown"] and facts["start_hidden"] and facts["free_play_hidden"]
                   and facts["explore_free_play_shown"] and facts["window_opened"]
                   and facts["streams_opened_by_opening"] == 0 and facts["closes_with_live_window"]
                   and sw["same_window"] and sw["session_mic"] == other.name and sw["session_channel"] == 1
                   and other.name in sw["label"])
    return facts


def main() -> None:
    t0 = time.perf_counter()
    H.SPEED[0] = 4.0
    H.patch()
    H.app().setQuitOnLastWindowClosed(False)
    truth = spot_positions()
    facts = {"duplex": run_mode(rm.DUPLEX, truth), "separate": run_mode(rm.SEPARATE, truth)}
    facts["failed_calibration"] = failed_calibration_facts()
    facts["stream_failure"] = stream_failure_facts(truth)
    H.SPEED[0] = 1.0
    facts["stop"] = stop_facts()
    facts["entry"] = entry_facts()
    facts["seconds"] = round(time.perf_counter() - t0, 1)
    passed = (facts["duplex"]["ok"] and facts["separate"]["ok"] and facts["failed_calibration"]["ok"]
              and facts["stream_failure"]["ok"] and facts["stop"]["ok"] and facts["entry"]["ok"])
    H.report("roommap_gui", passed, **facts)


if __name__ == "__main__":
    main()
