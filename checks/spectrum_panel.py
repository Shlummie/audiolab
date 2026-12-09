"""The live spectrum panel: 'Latest slice' (default) drops a stopped tone at once, 'Average over N s' still
shows it, peak hold keeps it; the dB axis is the Absolute colour range unless Auto-scale is
ticked, which widens at once and narrows only after 3 s; both choices survive reopening the window.

Synthetic sound: white noise plus a 2 kHz tone about 30 dB above it, switched on and off on the sound's clock.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import numpy as np

from audiolab.spectrum_panel import AVERAGE, LATEST, NARROW_AFTER_S

NOISE = 0.003
TONE_HZ = 2000.0
TONE_AMP = 0.018                # about 30 dB above the noise at 2 kHz (dB/Hz, power mean over ±200 Hz, Latest slice)
LOUD_AMP = 0.09                 # the auto-scale burst: about 14 dB louder
BURSTS = ((0.5, 5.0, TONE_AMP), (7.0, 11.0, TONE_AMP), (14.0, 18.0, LOUD_AMP))   # (on, off, amplitude), sound clock
STOP_A, STOP_B, STOP_C = 5.0, 11.0, 18.0
END_S = 25.0
_rng = np.random.default_rng(7)


def signal(n0: int, n: int) -> np.ndarray:
    t = (n0 + np.arange(n)) / H.FS
    x = NOISE * _rng.standard_normal(n)
    for on, off, amp in BURSTS:
        x += np.where((t >= on) & (t < off), amp * np.sin(2 * np.pi * TONE_HZ * t), 0.0)
    return x.astype(np.float32)


def band_db(xs: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    m = (freqs >= lo) & (freqs <= hi)
    return float(10 * np.log10(np.mean(np.power(10.0, 0.1 * xs[m])))) if m.any() else float("nan")


def reading(win, item) -> tuple[float, float] | None:
    """(level at 2 kHz, noise floor) of a spectrum-panel curve, dB: power means over 1800-2200 Hz (wide, so
    a single slice's noise averages out) and 2400-4000 Hz."""
    xs, ys = item.getData()
    if xs is None or not len(xs):
        return None
    freqs = win.view.grid.from_y(np.asarray(ys))
    return band_db(xs, freqs, TONE_HZ - 200, TONE_HZ + 200), band_db(xs, freqs, 2400.0, 4000.0)


def mean_db(values: list[float]) -> float:
    return float(10 * np.log10(np.mean(np.power(10.0, 0.1 * np.asarray(values))))) if values else float("nan")


def main() -> None:
    t_start = time.perf_counter()
    win = H.make_window(signal)
    c = win.controls
    facts: dict = {"defaults": {"spectrum_shows": c.spectrum_shows, "auto_scale": c.auto_scale_on,
                                "smooth_s": c.view_settings().smooth_s,
                                "title": win.view.side.titleLabel.text}}
    c.hold.setChecked(True)
    rec: dict[str, list] = {k: [] for k in ("pre_a", "post_a", "floor_a", "hold_a", "pre_b", "post_b", "axis_off",
                                            "axis_c", "title_b", "pre_c_level")}
    stage = {"b": False, "c": False}

    def during(_t: float) -> None:
        tl = win.timeline
        if tl is None or win.view.grid is None:
            return
        now = tl.now
        x0, x1 = (float(v) for v in win.view.side.vb.viewRange()[0])
        r = reading(win, win.view.curve)
        if not stage["b"]:
            rec["axis_off"].append((x0, x1))
            if r is not None and 3.5 <= now < 4.9:
                rec["pre_a"].append(r)
            if r is not None and STOP_A + 0.3 <= now < STOP_A + 0.45:
                rec["post_a"].append(r)
                h = reading(win, win.view.hold)
                if h is not None:
                    rec["hold_a"].append(h)
            if r is not None and STOP_A + 0.7 <= now < 6.0:    # the 2 kHz band with only noise there
                rec["floor_a"].append(r)
            if now >= 6.0:                       # switch to Average over 1 s
                c.spectrum_mode.group.button(1).click()
                stage["b"] = True
        elif not stage["c"]:
            rec["axis_off"].append((x0, x1))
            rec["title_b"].append(win.view.side.titleLabel.text)
            if r is not None and 9.5 <= now < 10.9:
                rec["pre_b"].append(r)
            if r is not None and STOP_B + 1.0 <= now < STOP_B + 1.15:
                rec["post_b"].append(r)
            if now >= 12.5:                      # back to Latest slice, peak hold off, Auto-scale on
                c.spectrum_mode.group.button(0).click()
                c.hold.setChecked(False)
                c.auto_scale.setChecked(True)
                stage["c"] = True
        else:
            rec["axis_c"].append((now, x0, x1))
            if r is not None and 15.0 <= now < 17.9:
                rec["pre_c_level"].append(r[0])

    H.run_for(END_S + 3.0, during)
    tl = win.timeline
    facts["sound_clock_s"] = round(tl.now, 2)

    abs_axis = tuple(c.abs_levels)
    # Latest slice: the 2 kHz band against the same band's noise-only reading (0.7-1 s after the stop), so
    # both go through the same per-bin statistics
    floor_2k = float(np.mean([a for a, _b in rec["floor_a"]])) if rec["floor_a"] else float("nan")
    pre_level = float(np.mean([a for a, _b in rec["pre_a"]])) if rec["pre_a"] else float("nan")
    pre_a = pre_level - floor_2k
    facts["tone_above_floor_before_stop_db"] = round(pre_a, 1)
    post_a = [a - floor_2k for a, _b in rec["post_a"]]
    facts["latest_0p3s_after_stop_vs_floor_db"] = round(float(np.mean(post_a)), 2) if post_a else None
    facts["latest_readings"] = {"post": len(post_a), "floor": len(rec["floor_a"])}
    hold_a = [a for a, _b in rec["hold_a"]]
    facts["hold_0p3s_after_stop_vs_tone_db"] = round(float(np.mean(hold_a)) - pre_level, 1) if hold_a else None
    post_b = [a - b for a, b in rec["post_b"]]
    facts["average_1s_after_stop_vs_floor_db"] = round(float(np.mean(post_b)), 1) if post_b else None
    facts["average_title"] = rec["title_b"][-1] if rec["title_b"] else None
    off_ok = bool(rec["axis_off"]) and all(abs(x0 - abs_axis[0]) < 1e-6 and abs(x1 - abs_axis[1]) < 1e-6
                                            for x0, x1 in rec["axis_off"])
    facts["auto_off_axis_is_absolute_range"] = off_ok
    facts["absolute_range"] = abs_axis

    # Auto-scale: widens at once when the loud tone starts, narrows only >= 3 s after it stops
    ax = rec["axis_c"]
    before = [r for r in ax if r[0] < BURSTS[2][0]]
    loud = mean_db(rec["pre_c_level"]) if rec["pre_c_level"] else float("nan")
    widen_at = next((now for now, _x0, x1 in ax if now >= BURSTS[2][0] and x1 >= loud + 5 - 0.5), None)
    at_stop = next(((now, x1) for now, _x0, x1 in ax if now >= STOP_C), None)
    narrow_at = None
    if at_stop is not None:
        narrow_at = next((now for now, _x0, x1 in ax if now > at_stop[0] and x1 < at_stop[1] - 0.05), None)
    facts["auto"] = {"axis_before_tone": [round(v, 1) for v in before[-1][1:]] if before else None,
                     "loud_tone_level_db": round(loud, 1),
                     "widened_s_after_start": None if widen_at is None else round(widen_at - BURSTS[2][0], 2),
                     "right_edge_at_stop": None if at_stop is None else round(at_stop[1], 1),
                     "narrowed_s_after_stop": None if narrow_at is None else round(narrow_at - STOP_C, 2),
                     "axis_end": [round(v, 1) for v in ax[-1][1:]] if ax else None}
    auto_ok = (bool(before) and (abs(before[-1][1] - abs_axis[0]) > 1 or abs(before[-1][2] - abs_axis[1]) > 1)
               and widen_at is not None and widen_at - BURSTS[2][0] <= 0.5
               and narrow_at is not None and narrow_at - STOP_C >= NARROW_AFTER_S)

    # Settings: Average + Auto-scale survive closing and reopening the window
    c.spectrum_mode.group.button(1).click()
    settings_path = Path(win.settings.fileName())
    win.close()
    H.app().processEvents()
    from audiolab import live_window
    again = live_window.LiveWindow(settings_path)
    again.resize(1600, 1000)
    again.show()
    H.run_for(0.8)
    facts["reopened"] = {"spectrum_shows": again.controls.spectrum_shows, "auto_scale": again.controls.auto_scale_on,
                         "title": again.view.side.titleLabel.text}
    settings_ok = again.controls.spectrum_shows == AVERAGE and again.controls.auto_scale_on

    d = facts["defaults"]
    defaults_ok = (d["spectrum_shows"] == LATEST and not d["auto_scale"] and d["smooth_s"] == 1.0
                   and "latest slice" in d["title"])
    checks = {
        "defaults": defaults_ok,
        "tone_about_30db": 25.0 <= pre_a <= 36.0,
        "latest_drops_within_3db_0p3s": bool(post_a) and abs(float(np.mean(post_a))) <= 3.0,
        "peak_hold_keeps_it": bool(hold_a) and float(np.mean(hold_a)) >= pre_level - 1.0,
        "average_still_10db_1s": bool(post_b) and float(np.mean(post_b)) >= 10.0,
        "average_title": bool(rec["title_b"]) and "average of 1 s" in rec["title_b"][-1],
        "auto_off_axis_absolute": off_ok,
        "auto_on_adapts_narrows_after_3s": auto_ok,
        "settings_remembered": settings_ok,
    }
    facts["checks"] = checks
    facts["runtime_s"] = round(time.perf_counter() - t_start, 1)
    H.report("spectrum_panel", all(checks.values()), **facts)


if __name__ == "__main__":
    main()
