"""Room map engine on a simulated shoebox: mic positions, walls and ceiling for a duplex stream and for separate
clocks (+40 ppm, unknown latency), the same with drift correction off (should miss the targets), a saved session
reopened and rebuilt without sound, and `audiolab map <session>` in-process. Also: digital silence (a muted mic)
gives the plain-English answers, a calibration with the right speaker silent says so and measures no spacing, and
"latest" skips a newer session whose first calibration failed, and a folder without session.json says it isn't a
room-map session."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import io
import json
import math
import shutil
import time

import numpy as np

from audiolab import cli
from audiolab import roommap as rm

FS = H.FS
ROOM = rm.Room(size_m=(4.0, 5.0, 2.6), corner_m=(-1.9, -0.45), rotation_deg=4.0, absorption=0.35)
SPACING, SPEAKER_H = 1.2, 1.05                      # speakers on a desk
SPOTS = 18
POS_CM, WALL_CM, WALL_DEG, CEIL_CM = 2.0, 5.0, 3.0, 5.0
OBJECT = (0.9, 2.6, 1.15, 0.3)                      # a point scatterer (x, y, z, gain) in the duplex room


def spot_positions() -> list:
    rng = np.random.default_rng(7)
    out = []
    while len(out) < SPOTS:
        p = np.array([rng.uniform(-2.5, 2.5), rng.uniform(0.6, 5.0), rng.choice([1.0, 1.1, 1.2, 1.35])])
        if ROOM.contains(p, 0.45) and all(np.linalg.norm(p[:2] - q[:2]) > 0.5 for q in out):
            out.append(p)
    return out


def make_session(clock: str, drift_ppm: float, latency_s: float, truth: list, objects=()) -> rm.Session:
    setup = rm.Setup(spacing_m=None, speaker_height_m=SPEAKER_H, mic_height_m=1.0, clock=clock)
    plan = rm.SweepPlan()
    s = rm.Session.new(setup, plan, FS)
    spk = rm.speaker_positions(setup, SPACING)
    calib_mic = spk[rm.LEFT] + np.array([0.0, setup.calib_offset_m, 0.0])

    def sim(mic, start_s, seed, calibration=False):
        return rm.simulate_capture(ROOM, spk, mic, plan, FS, clock=clock, drift_ppm=drift_ppm, latency_s=latency_s,
                                   start_s=start_s, noise_db=-75.0, calibration=calibration, objects=objects,
                                   seed=seed)

    s.add_calibration(sim(calib_mic, 0.0, 1, True), "start", 0.0)
    for k, p in enumerate(truth):
        start = 20.0 + 12.0 * k
        s.add_spot(sim(p, start, 100 + k), start, mic_height_m=float(p[2]))
    end = 20.0 + 12.0 * len(truth) + 5.0
    s.add_calibration(sim(calib_mic, end, 2, True), "end", end)
    return s


def _num(x: float, nd: int):
    """JSON-safe: None for 'not found' (infinite)."""
    return round(x, nd) if math.isfinite(x) else None


def score(res: rm.MapResult, truth: list) -> dict:
    """Errors against the simulated truth; a wall with no found wall within 15 degrees counts as missed."""
    pos = [float(np.linalg.norm(np.asarray(sp.position_m) - p)) * 100 if sp.position_m is not None else math.inf
           for sp, p in zip(res.spots, truth)]
    walls, err_cm, err_deg = [], [], []
    for w in ROOM.walls():
        best = None
        for f in res.walls:
            da = abs((f.angle_deg - w.angle_deg + 180) % 360 - 180)
            if da < 15 and (best is None or da < best[1]):
                best = (f, da)
        err_cm.append(math.inf if best is None else abs(best[0].distance_m - w.distance_m) * 100)
        err_deg.append(math.inf if best is None else best[1])
        walls.append({"label": w.label, "true_m": round(w.distance_m, 3),
                      "found_m": None if best is None else round(best[0].distance_m, 4),
                      "err_cm": _num(err_cm[-1], 2), "err_deg": _num(err_deg[-1], 3)})
    ceil = abs(res.ceiling.height_m - ROOM.ceiling_m) * 100 if res.ceiling is not None else math.inf
    meets = bool(max(pos) <= POS_CM and max(err_cm) <= WALL_CM and max(err_deg) <= WALL_DEG and ceil <= CEIL_CM)
    return {"pos_err_cm_max": _num(max(pos), 3), "pos_err_cm_median": _num(float(np.median(pos)), 3),
            "walls_matched": sum(math.isfinite(e) for e in err_cm), "walls_found": len(res.walls),
            "wall_err_cm_max": _num(max(err_cm), 2), "wall_err_deg_max": _num(max(err_deg), 3),
            "ceiling_err_cm": _num(ceil, 3), "spacing_m": round(res.spacing_m, 4), "rate_ppm": round(res.rate_ppm, 2),
            "walls": walls, "meets_targets": meets}


def silence_facts(failures: list) -> dict:
    """Level check, calibration and a spot on an all-zero capture: plain English, never 'math domain error'."""
    plan = rm.SweepPlan()
    setup = rm.Setup(spacing_m=None, speaker_height_m=SPEAKER_H, mic_height_m=1.0)
    zeros = np.zeros(rm.capture_frames(plan, FS), np.float32)
    out = {}
    for name, fn in (("level", lambda: rm.level_check(zeros, plan, FS).advice),
                     ("calibration", lambda: rm.analyse_calibration(zeros, plan, FS, setup).problems),
                     ("spot", lambda: rm.analyse_spot(zeros, plan, FS, setup, 0.0123, SPACING, 1.0).quality.problems)):
        try:
            out[name] = fn()
        except rm.RoomMapError as e:
            out[name] = str(e)
        except Exception as e:
            out[name] = f"{type(e).__name__}: {e}"
    if not str(out["level"]).startswith("Too quiet"):
        failures.append(f"silence: level check said {out['level']!r}")
    if not str(out["calibration"]).startswith("Couldn't hear the left speaker"):
        failures.append(f"silence: calibration said {out['calibration']!r}")
    if not any("Couldn't hear the sweeps here" in p for p in out["spot"] if isinstance(out["spot"], list)):
        failures.append(f"silence: spot said {out['spot']!r}")
    return out


def right_silent_facts(failures: list) -> dict:
    """Start calibrations with the right speaker silent (unplugged): 'Couldn't hear the right speaker', no
    spacing measured (so 'auto' spacing isn't taken from noise), and the left speaker's level kept."""
    setup = rm.Setup(spacing_m=None, speaker_height_m=SPEAKER_H, mic_height_m=1.0)
    plan = rm.SweepPlan()
    spk = rm.speaker_positions(setup, SPACING)
    calib_mic = spk[rm.LEFT] + np.array([0.0, setup.calib_offset_m, 0.0])
    both = rm.program

    def left_only(p, fs, calibration=False):
        prog, sch = both(p, fs, calibration)
        prog = prog.copy()
        prog[:, rm.RIGHT] = 0.0
        return prog, sch
    rm.program = left_only                      # simulate_capture plays what program() returns
    try:
        caps = [rm.simulate_capture(ROOM, spk, calib_mic, plan, FS, latency_s=0.0123, noise_db=-75.0,
                                    calibration=True, seed=seed) for seed in range(5)]
    finally:
        rm.program = both
    cals = [rm.analyse_calibration(cap, plan, FS, setup) for cap in caps]
    out = {"spacing_m": [_num(c.spacing_m, 3) for c in cals], "snr_db": [round(c.snr_db, 1) for c in cals],
           "problems": [c.problems for c in cals]}
    for k, c in enumerate(cals):
        if not any(p.startswith("Couldn't hear the right speaker") for p in c.problems):
            failures.append(f"right speaker silent (seed {k}): not reported: {c.problems}")
        if math.isfinite(c.spacing_m):
            failures.append(f"right speaker silent (seed {k}): spacing {c.spacing_m:.3f} m measured from noise")
        if c.snr_db < 25:
            failures.append(f"right speaker silent (seed {k}): sweeps called hard to hear ({c.snr_db:.0f} dB)")
    s = rm.Session.new(setup, plan, FS)
    s.add_calibration(caps[1], "start")
    try:
        out["auto_spacing_m"] = round(s.spacing(), 4)
        failures.append(f"right speaker silent: auto spacing {out['auto_spacing_m']} m taken from noise")
    except rm.RoomMapError as e:
        out["auto_spacing_m"] = str(e)
    shutil.rmtree(s.folder)                     # not a session to map ("latest" below)
    return out



def main() -> None:
    t0 = time.perf_counter()
    truth = spot_positions()
    facts: dict = {}

    duplex = make_session(rm.DUPLEX, 0.0, 0.0123, truth, objects=(OBJECT,))
    res_d = duplex.analyse(png=True)
    facts["duplex"] = score(res_d, truth)
    hot = res_d.heatmap.to_dict()["hot_spots"] if res_d.heatmap is not None else []
    near = min((math.hypot(h["x_m"] - OBJECT[0], h["y_m"] - OBJECT[1]) for h in hot[:3]), default=math.inf)
    facts["heatmap_object_err_cm"] = round(near * 100, 1)
    facts["heatmap_png"] = res_d.png

    sep = make_session(rm.SEPARATE, 40.0, 0.0873, truth)
    spk = rm.speaker_positions(sep.setup, SPACING)
    cap = rm.simulate_capture(ROOM, spk, truth[2], sep.plan, FS, clock=rm.SEPARATE, drift_ppm=40.0, latency_s=0.0873,
                              start_s=200.0, noise_db=-75.0, seed=999)
    redo = sep.redo_spot("spot-03", cap, 200.0, mic_height_m=float(truth[2][2]))
    facts["redo_err_cm"] = round(float(np.linalg.norm(redo.position_m - truth[2])) * 100, 3)
    facts["redo_old_capture_kept"] = (sep.folder / "old" / "spot-03 (1).wav").is_file()
    lc = rm.level_check(cap, sep.plan, FS, rm.SEPARATE)
    facts["level_check"] = lc.to_dict()
    res_sep = sep.analyse(png=True)
    facts["separate"] = score(res_sep, truth)
    facts["separate_drift_off"] = score(sep.analyse(drift_correction=False, save=False), truth)

    again = rm.Session.load(sep.name).analyse()
    a, b = res_sep.to_dict(), again.to_dict()
    same = (json.dumps(a["walls"]) == json.dumps(b["walls"]) and json.dumps(a["ceiling"]) == json.dumps(b["ceiling"])
            and [s["position_m"] for s in a["spots"]] == [s["position_m"] for s in b["spots"]])
    facts["reopened_same_map"] = same
    facts["session_folder_under_tmp"] = Path(sep.folder).is_relative_to(H.TMP)

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(["map", sep.name, "--png"])
    cj = json.loads(out.getvalue())
    facts["cli"] = {"exit": code, "walls": len(cj.get("walls", [])), "spots": len(cj.get("spots", [])),
                    "png_exists": bool(cj.get("png")) and Path(cj["png"]).is_file(),
                    "ceiling_m": (cj.get("ceiling") or {}).get("height_m")}
    cli_ok = (code == 0 and cj.get("walls") == b["walls"] and facts["cli"]["png_exists"]
              and len(cj["spots"]) == SPOTS)
    failures: list = []
    facts["silence"] = silence_facts(failures)
    facts["right_speaker_silent"] = right_silent_facts(failures)
    empty = rm.Session.new(sep.setup, sep.plan, FS)           # a newer session whose first calibration failed
    latest = rm.find_session("latest")
    facts["latest_skips_uncalibrated"] = {"latest": latest.name, "expected": sep.name, "uncalibrated": empty.name}
    if latest.name != sep.name:
        failures.append(f"'latest' is {latest.name} (no calibration), not {sep.name}")
    plain = H.TMP / "not a session"                           # a folder without session.json (Open session…)
    plain.mkdir(parents=True, exist_ok=True)
    try:
        rm.find_session(str(plain))
        facts["not_a_session"] = "opened"
    except rm.RoomMapError as e:
        facts["not_a_session"] = str(e)
    if facts["not_a_session"] != "That folder isn't a room-map session (no session.json).":
        failures.append(f"a folder without session.json says {facts['not_a_session']!r}")
    facts["seconds"] = round(time.perf_counter() - t0, 1)
    passed = (facts["duplex"]["meets_targets"] and facts["separate"]["meets_targets"]
              and not facts["separate_drift_off"]["meets_targets"] and same and cli_ok
              and facts["session_folder_under_tmp"] and facts["heatmap_object_err_cm"] <= 15.0
              and facts["redo_err_cm"] <= POS_CM and facts["redo_old_capture_kept"] and lc.ok and not failures)
    H.report("roommap_sim", passed, failures=failures, **facts)


if __name__ == "__main__":
    main()
