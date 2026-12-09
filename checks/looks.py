"""Looks (looks.py, the View page's Look row): the Friture look is the fresh default for Explore sounds, the
Lab look brings back the old Explore setup, the choice survives a restart, version-3 settings migrate (the old
Explore setup → Friture look, a customised view stays), the DC blocker can be off (a 12 Hz tone keeps its
level), `analyze --look friture` draws a picture in Friture's units, and other mic rates: a top above 24 kHz
(96 kHz mic) survives a restart, the Lab look stays the Lab look on a 32 kHz mic (top 16 kHz) and gets its
20 kHz back on a 48 kHz one."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import io
import json
import time

import numpy as np

FS = H.FS


def open_window(path: Path, rates: tuple[int, ...] = (FS,)):
    from audiolab import audio_io, live_window
    H.patch()
    audio_io.supported_rates = lambda device: list(rates)       # the fake mic's rates (default 48 kHz)
    win = live_window.LiveWindow(path)
    win.resize(1600, 1000)
    win.show()
    H.app().processEvents()
    H.run_for(1.2)
    return win


def state(win) -> dict:
    """What the window shows: the look, the view, seconds, colouring, range, units, analysis facts."""
    from audiolab.dsp import ABSOLUTE, MODE_KEYS
    c = win.controls
    v = c.view_settings()
    d = c.display_options()
    out = {"look": win.look_row.key, "look_text": win.look_row.text.text(), "fmin": v.fmin, "fmax": v.fmax,
           "scale": v.scale, "analysis": v.analysis, "dc_block": v.dc_block, "span_s": win.view.span,
           "mode": MODE_KEYS[c.color_mode], "absolute_range": list(c.ranges[ABSOLUTE]),
           "units": d.units, "palette": d.palette, "bar_label": win.view.bar.getAxis("right").labelText,
           "rate": win.input.rate if win.input is not None else None}
    tl = win.timeline
    if tl is not None and v.analysis != "detail":           # one FFT: its slice and hop (Detail has many bands)
        an = tl.analyzer
        out.update(fft_samples=an.bands[0].n, hop_samples=an.hop, overlap=round(1 - an.hop / an.bands[0].n, 3))
    return out


def close(win) -> Path:
    path = Path(win.settings.fileName())
    win.close()
    H.app().processEvents()
    return path


def check_window() -> dict:
    """Fresh start → Friture look; Lab look; Custom; reopen remembers."""
    win = open_window(H.TMP / f"fresh-{time.perf_counter_ns()}.ini")
    fresh = state(win)
    fresh_ok = (win.experiment.key == "explore" and fresh["look"] == "friture" and fresh["fmin"] == 20
                and fresh["fmax"] == FS / 2 and fresh["scale"] == "mel" and fresh["analysis"] == "standard"
                and fresh["dc_block"] is False and fresh.get("fft_samples") == 4096 and fresh.get("overlap") == 0.75
                and abs(fresh["span_s"] - 10) < 0.01 and fresh["mode"] == "absolute"
                and fresh["absolute_range"] == [-140.0, 0.0] and fresh["units"] == "friture"
                and fresh["palette"] == "friture" and "PSD" in fresh["bar_label"])

    win.look_row.buttons.group.button(1).click()            # Lab look
    H.run_for(0.8)
    lab = state(win)
    lab_ok = (lab["look"] == "lab" and lab["fmin"] == 50 and lab["fmax"] == 20000 and abs(lab["span_s"] - 20) < 0.01
              and lab["units"] == "dbhz" and "dB/Hz" in lab["bar_label"] and lab["dc_block"] is True
              and lab["mode"] == "absolute")

    win.view.set_span(15.0)                                 # the user changes something: Custom
    H.run_for(0.2)
    custom = state(win)
    win.view.set_span(20.0)                                 # …and back: Lab again
    H.run_for(0.2)
    back = state(win)
    custom_ok = custom["look"] is None and custom["look_text"].startswith("Custom") and back["look"] == "lab"

    path = close(win)
    again = open_window(path)
    reopened = state(again)
    reopen_ok = (reopened["look"] == "lab" and reopened["fmin"] == 50 and reopened["fmax"] == 20000
                 and abs(reopened["span_s"] - 20) < 0.01 and reopened["units"] == "dbhz"
                 and reopened["dc_block"] is True)
    again.look_row.buttons.group.button(0).click()          # Friture look, then reopen once more
    H.run_for(0.5)
    path = close(again)
    third = open_window(path)
    reopened_friture = state(third)
    close(third)
    reopen_ok = reopen_ok and reopened_friture["look"] == "friture" and reopened_friture["dc_block"] is False
    return {"fresh": fresh, "lab": lab, "custom": custom, "reopened_lab": reopened,
            "reopened_friture": reopened_friture,
            "passed": bool(fresh_ok and lab_ok and custom_ok and reopen_ok),
            "fresh_ok": fresh_ok, "lab_ok": lab_ok, "custom_ok": custom_ok, "reopen_ok": reopen_ok}


def v3_settings(name: str, **view) -> Path:
    """A version-3 settings file (before looks) holding `view`."""
    from PySide6.QtCore import QSettings
    path = H.TMP / f"{name}-{time.perf_counter_ns()}.ini"
    s = QSettings(str(path), QSettings.Format.IniFormat)
    s.setValue("experiment", "explore")
    s.setValue("view/version", 3)
    for key, value in view.items():
        s.setValue(f"view/{key}", value)
    s.setValue("colours/mode", view.pop("mode", "absolute"))
    s.sync()
    return path


def check_migration() -> dict:
    old = dict(fmin=50.0, fmax=20000.0, scale="mel", analysis="standard", window_s=0.05, smooth_s=1.0, span_s=20.0)
    win = open_window(v3_settings("v3-explore", **old))
    migrated = state(win)
    close(win)
    custom_view = dict(fmin=100.0, fmax=8000.0, scale="log", analysis="detail", window_s=0.05, smooth_s=1.0,
                       span_s=30.0)
    win = open_window(v3_settings("v3-custom", **custom_view))
    kept = state(win)
    close(win)
    migrated_ok = (migrated["look"] == "friture" and migrated["fmin"] == 20 and migrated["fmax"] == FS / 2
                   and abs(migrated["span_s"] - 10) < 0.01 and migrated["units"] == "friture"
                   and migrated["dc_block"] is False)
    kept_ok = (kept["look"] is None and kept["fmin"] == 100 and kept["fmax"] == 8000 and kept["scale"] == "log"
               and kept["analysis"] == "detail" and abs(kept["span_s"] - 30) < 0.01 and kept["dc_block"] is True
               and kept["units"] == "dbhz")
    return {"old_explore_v3": migrated, "custom_v3": kept, "migrated_ok": migrated_ok, "kept_ok": kept_ok,
            "passed": bool(migrated_ok and kept_ok)}


def tone_level(freq: float, dc_block: bool, seconds: float = 4.0, amp: float = 0.1) -> float:
    """Median level (dB/Hz) of the strongest row near `freq` once settled, Standard analysis at 48 kHz."""
    from audiolab.dsp import MEL, STANDARD, SpectrogramAnalyzer, ViewSettings
    t = np.arange(int(seconds * FS)) / FS
    x = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    an = SpectrogramAnalyzer(FS, ViewSettings(fmin=5.0, fmax=20000.0, scale=MEL, analysis=STANDARD,
                                              dc_block=dc_block))
    _n0, cols = an.process(x)
    df = FS / an.bands[0].n
    near = np.abs(an.grid.freqs - freq) <= 1.5 * df
    settled = cols[len(cols) // 3: -4]                      # skip the start (filter and slice ramps) and the end
    return float(np.median(settled[:, near].max(axis=1)))


def check_dc_block() -> dict:
    ref = tone_level(85 * FS / 4096, dc_block=True)          # ~996 Hz, on a bin: the blocker leaves it alone
    off = tone_level(12.0, dc_block=False)
    on = tone_level(12.0, dc_block=True)
    expected_cut = 20 * np.log10(12.0 / np.hypot(12.0, 10.0))     # first-order 10 Hz high-pass at 12 Hz
    out = {"reference_996hz_db_per_hz": round(ref, 2), "tone_12hz_dc_block_off_db": round(off, 2),
           "tone_12hz_dc_block_on_db": round(on, 2), "off_minus_reference_db": round(off - ref, 2),
           "on_minus_off_db": round(on - off, 2), "expected_cut_db": round(float(expected_cut), 2)}
    out["passed"] = bool(abs(off - ref) <= 1.0 and on - off <= -1.5)
    return out


def check_cli() -> dict:
    from audiolab import audio_io, cli
    t = np.arange(3 * FS) / FS
    x = (0.05 * np.sin(2 * np.pi * 1000 * t) + 0.01 * np.sin(2 * np.pi * 12 * t)).astype(np.float32)
    wav = H.TMP / "look.wav"
    audio_io.write_wav(wav, x, FS)
    results = {}
    for name, extra in (("friture", ["--look", "friture"]), ("no_look", [])):
        png = H.TMP / f"look-{name}.png"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["analyze", str(wav), "--png", str(png), *extra])
        r = json.loads(buf.getvalue())
        results[name] = {"exit_code": code, "picture_display": r.get("picture_display"),
                         "band_hz": r.get("analysis", {}).get("band_hz"), "png_exists": png.exists(),
                         "png_bytes": png.stat().st_size if png.exists() else 0}
    f, n = results["friture"], results["no_look"]
    results["passed"] = bool(f["exit_code"] == 0 and f["picture_display"]["units"] == "friture"
                             and f["picture_display"]["palette"] == "friture" and f["png_bytes"] > 0
                             and f["band_hz"][0] == 20.0 and f["band_hz"][1] == FS / 2
                             and n["exit_code"] == 0 and n["picture_display"]["units"] == "dbhz"
                             and n["band_hz"] == [50.0, 20000.0])
    return results


def check_rates() -> dict:
    """A 96 kHz mic: 25-40 kHz typed in comes back after a restart. A 32 kHz mic: the Lab look (top clipped to
    16 kHz) shows as the Lab look and is remembered; switching that mic to 48 kHz brings its 20 kHz back, also
    when the view was changed in between (Lab look on 32 kHz, then 30 s on screen: Custom). The Friture look
    with 40 kHz typed as the top on a 96 kHz mic stays Custom on a 48 kHz mic (both show 24 kHz) and through a
    restart there, so the 96 kHz mic shows 40 kHz again."""
    win = open_window(H.TMP / f"rate96-{time.perf_counter_ns()}.ini", rates=(96000,))
    win.controls.fmin.setValue(25000)                       # typed in the range boxes
    win.controls.fmax.setValue(40000)
    H.run_for(0.3)
    typed = state(win)
    again = open_window(close(win), rates=(96000,))
    reopened = state(again)
    close(again)
    high_ok = (typed["fmin"] == 25000 and typed["fmax"] == 40000 and reopened["rate"] == 96000
               and reopened["fmin"] == 25000 and reopened["fmax"] == 40000)

    win = open_window(H.TMP / f"rate32-{time.perf_counter_ns()}.ini", rates=(32000,))
    win.look_row.buttons.group.button(1).click()            # Lab look
    H.run_for(0.8)
    lab32 = state(win)
    again = open_window(close(win), rates=(32000, 48000))   # the saved 32 kHz is picked again
    lab32_reopened = state(again)
    again.rate_combo.setCurrentIndex(again.rate_combo.findData(48000))
    H.run_for(0.5)
    lab48 = state(again)
    again.rate_combo.setCurrentIndex(again.rate_combo.findData(32000))     # back to 32 kHz: Lab, top 16 kHz
    H.run_for(0.5)
    back32 = state(again)
    again.view.set_span(15.0)                                              # Custom, then the Lab look clicked
    H.run_for(0.2)
    again.look_row.buttons.group.button(1).click()
    H.run_for(0.5)
    clicked32 = state(again)
    again.view.set_span(30.0)                                              # the user changes something: Custom
    H.run_for(0.2)
    again.rate_combo.setCurrentIndex(again.rate_combo.findData(48000))
    H.run_for(0.5)
    custom48 = state(again)
    close(again)
    lab_ok = (lab32["rate"] == 32000 and lab32["look"] == "lab" and lab32["fmax"] == 16000
              and lab32_reopened["rate"] == 32000 and lab32_reopened["look"] == "lab"
              and lab32_reopened["fmax"] == 16000
              and lab48["rate"] == 48000 and lab48["look"] == "lab" and lab48["fmax"] == 20000
              and back32["look"] == "lab" and back32["fmax"] == 16000
              and clicked32["look"] == "lab" and clicked32["fmax"] == 16000
              and custom48["rate"] == 48000 and custom48["look"] is None and custom48["fmax"] == 20000)

    win = open_window(H.TMP / f"friture40-{time.perf_counter_ns()}.ini", rates=(48000, 96000))   # 96 kHz picked
    friture96 = state(win)
    win.controls.fmax.setValue(40000)                       # typed: otherwise the Friture look
    H.run_for(0.3)
    win.rate_combo.setCurrentIndex(win.rate_combo.findData(48000))
    H.run_for(0.5)
    top40_48k = state(win)
    again = open_window(close(win), rates=(48000, 96000))   # the saved 48 kHz is picked again
    top40_reopened = state(again)
    again.rate_combo.setCurrentIndex(again.rate_combo.findData(96000))
    H.run_for(0.5)
    top40_96k = state(again)
    close(again)
    wanted_ok = (friture96["look"] == "friture" and friture96["fmax"] == 48000
                 and top40_48k["rate"] == 48000 and top40_48k["look"] is None and top40_48k["fmax"] == 24000
                 and top40_reopened["rate"] == 48000 and top40_reopened["look"] is None
                 and top40_reopened["fmax"] == 24000
                 and top40_96k["rate"] == 96000 and top40_96k["look"] is None and top40_96k["fmax"] == 40000)
    return {"typed_96k": typed, "reopened_96k": reopened, "lab_32k": lab32, "lab_32k_reopened": lab32_reopened,
            "lab_then_48k": lab48, "lab_back_32k": back32, "lab_clicked_32k": clicked32, "custom_then_48k": custom48,
            "friture_96k": friture96, "top40_on_48k": top40_48k, "top40_reopened_48k": top40_reopened,
            "top40_back_on_96k": top40_96k, "high_top_ok": high_ok, "lab_ok": lab_ok, "wanted_top_ok": wanted_ok,
            "passed": bool(high_ok and lab_ok and wanted_ok)}


def main() -> None:
    t0 = time.perf_counter()
    H.app()
    w = check_window()
    m = check_migration()
    d = check_dc_block()
    c = check_cli()
    r = check_rates()
    H.report("looks", all(p["passed"] for p in (w, m, d, c, r)), window=w, migration=m, dc_block=d, cli=c,
             rates=r, import_errors=H.IMPORT_ERRORS, seconds=round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    main()
