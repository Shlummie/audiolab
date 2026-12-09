"""The hover popup (audiolab/hover_popup.py): an offscreen live window hears a steady 2.2 kHz tone that stops at
TONE_OFF_S; synthesized pointer moves over the picture and the spectrum panel must show a white box reading
'N s ago, 2.2 kHz (C#7), PSD −NN dB' with the level the picture/curve holds there (±1 dB) and the units of the
display (Friture's "PSD … dB" by default, "dB/Hz" when chosen). It sits left of the pointer near the plot's right
edge and below it near the top, hides when the pointer leaves, keeps reading while paused, re-reads a still
pointer while the picture scrolls under it (the tone stopping), and goes away when the option is unticked.
The line under the graphs reads the same reading (it follows a still pointer too, popup on or off), and the
picture under the readout plate still reads (the plate doesn't freeze the crosshair).
Also measured: UI time per pointer move and per frame.
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import re

import numpy as np
from PySide6.QtCore import QEvent, QPointF
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from audiolab.display import Display, level_offsets
from audiolab.dsp import ABSOLUTE, CHANGES, TONES, UNUSUAL, Resampler
from audiolab.hover_popup import popup_text
from audiolab.plots import Hover, describe_hover

TONE_HZ = 2200.0                # C#7 (−14 cents)
TONE_AMP = 0.05
NOISE = 0.002
TONE_OFF_S = 10.0               # sound clock: the tone stops here
_rng = np.random.default_rng(11)
POPUP = re.compile(r"^(?:([\d.]+) s ago, )?([\d.]+) (kHz|Hz) \(([A-G]#?\d+)\), (PSD )?([\u2212+]?\d+) (dB/Hz|dB)$")


def signal(n0: int, n: int) -> np.ndarray:
    t = (n0 + np.arange(n)) / H.FS
    x = NOISE * _rng.standard_normal(n) + TONE_AMP * np.sin(2 * np.pi * TONE_HZ * t) * (t < TONE_OFF_S)
    return x.astype(np.float32)


def parse(text: str) -> dict | None:
    m = POPUP.match(text)
    if m is None:
        return None
    ago, num, unit, note, psd, db, db_unit = m.groups()
    return {"ago": float(ago) if ago else None, "hz": float(num) * (1000 if unit == "kHz" else 1), "note": note,
            "db": float(db.replace("\u2212", "-")), "unit": "PSD (dB)" if psd and db_unit == "dB" else db_unit}


def same_reading(popup: str, line: str) -> bool:
    """The line under the graphs ('1.00 s ago · 2,200 Hz · C#7 −14¢ · PSD −96 dB') reads the popup's time and
    value ('1.00 s ago, 2.2 kHz (C#7), PSD −96 dB')."""
    parts = popup.split(", ")
    return len(parts) == 3 and line.startswith(parts[0] + "   ·   ") and line.endswith("   ·   " + parts[2])


def main() -> None:
    t_start = time.perf_counter()
    win = H.make_window(signal)
    view = win.view
    popup = view.popup
    H.run_for(4.0)
    grid = win.timeline.analyzer.grid
    y_tone = float(grid.to_y(TONE_HZ))
    facts, checks = {}, {}
    move_ms: list[float] = []
    show_ms: list[float] = []

    orig_show = popup.show_at

    def timed_show(*a):
        t0 = time.perf_counter()
        orig_show(*a)
        show_ms.append((time.perf_counter() - t0) * 1000)

    popup.show_at = timed_show
    tick_ms: list[float] = []
    orig_tick = popup.tick

    def timed_tick():
        t0 = time.perf_counter()
        orig_tick()
        tick_ms.append((time.perf_counter() - t0) * 1000)

    popup.tick = timed_tick

    def scene_at(plot, x: float, y: float) -> QPointF:
        return plot.vb.mapViewToScene(QPointF(x, y))

    def move(scene: QPointF) -> QPointF:
        """A real pointer move on the view's viewport; returns the scene position it landed on."""
        pt = view.mapFromScene(scene)
        t0 = time.perf_counter()
        QTest.mouseMove(view.viewport(), pt)
        move_ms.append((time.perf_counter() - t0) * 1000)
        H.run_for(0.04)
        return view.mapToScene(pt)

    def picture_ref(x: float, y: float) -> float:
        """The level the picture holds at view (x, y): the stored column there on the picture's pixel row,
        with the display's units/A-weighting offsets."""
        g = view.picture.geom
        r = int((y - g.y0) / (g.y1 - g.y0) * g.height)
        yc = g.y0 + (r + 0.5) * (g.y1 - g.y0) / g.height
        store = win.timeline.store
        with win.engine.lock:
            m = int(round(float(store.position(view.displayed_now + x))))
            col = store.take(np.array([m]))[0].astype(np.float64)
        col = col + level_offsets(view.display, grid.freqs, store.friture_offset_db)
        return float(np.interp(yc, grid.row_y, col))

    def curve_ref(values: np.ndarray, y: float) -> float:
        """The spectrum curve's level on the pixel row at y (as the panel draws it, with display offsets)."""
        y0, y1 = view.y_view()
        _, h = view.pixel_size()
        edges = np.linspace(y0, y1, h + 1)
        v = values + level_offsets(view.display, grid.freqs, win.timeline.store.friture_offset_db)
        rows = Resampler(grid.row_y, edges)(v[None, :].astype(np.float64), axis=1)[0]
        return float(rows[int(np.clip(np.searchsorted(edges, y) - 1, 0, h - 1))])

    def over_tone(x: float, label: str) -> dict:
        landed = move(scene_at(view.gram, x, y_tone))
        p = view.gram.vb.mapSceneToView(landed)
        got = parse(popup.text) if popup.visible else None
        ref = picture_ref(p.x(), p.y())
        facts[f"{label}_text"] = popup.text
        facts[f"{label}_ref_db"] = round(ref, 2)
        checks[f"{label}_shown"] = popup.visible and got is not None
        if got is not None:
            checks[f"{label}_hz_note"] = abs(got["hz"] - TONE_HZ) <= 50 and got["note"] == "C#7"
            checks[f"{label}_db"] = abs(got["db"] - ref) <= 1.0
            checks[f"{label}_ago"] = got["ago"] is not None and abs(got["ago"] - abs(p.x())) <= 0.01 \
                and abs(got["ago"] - abs(x)) <= 0.05
        return got or {}

    # defaults: on, Friture units ("dB")
    checks["on_by_default"] = win.controls.hover_popup.isChecked() and popup.on and not popup.visible
    got = over_tone(-1.5, "live")
    checks["live_unit_friture_psd"] = got.get("unit") == "PSD (dB)"
    item = popup.item
    pointer = move(scene_at(view.gram, -1.5, y_tone))
    checks["normally_right_of_pointer"] = item.pos().x() > pointer.x()
    checks["normally_above_pointer"] = item.pos().y() + item.rect.height() < pointer.y()
    vb_rect = view.gram.vb.sceneBoundingRect()

    # right edge: left of the pointer; top edge: below it
    pointer = move(QPointF(vb_rect.right() - 5, scene_at(view.gram, 0, y_tone).y()))
    checks["right_edge_left_of_pointer"] = popup.visible and item.pos().x() + item.rect.width() < pointer.x()
    pointer = move(QPointF(vb_rect.center().x(), vb_rect.top() + 4))
    checks["top_edge_below_pointer"] = popup.visible and item.pos().y() > pointer.y()

    # leaving: over the colour bar (outside both plots), then out of the window
    move(view.bar.vb.sceneBoundingRect().center())
    checks["hidden_over_colour_bar"] = not popup.visible
    over_tone(-2.0, "again")
    QApplication.sendEvent(view, QEvent(QEvent.Type.Leave))
    H.run_for(0.04)
    checks["hidden_after_leaving_window"] = not popup.visible

    # dB/Hz units
    win.controls.set_display_options(replace(win.controls.display_options(), units="dbhz"))
    H.run_for(1.0)
    got = over_tone(-1.0, "dbhz")
    checks["dbhz_unit"] = got.get("unit") == "dB/Hz"

    # paused: the frozen picture still reads (the tone still on), and the reading holds
    win.toggle_pause()
    H.run_for(0.3)
    over_tone(-2.0, "paused")
    a = popup.text
    H.run_for(0.5)
    checks["paused_reading_steady"] = popup.text == a and popup.visible

    # the spectrum panel (still paused: its curve is the frozen latest slice)
    landed = move(scene_at(view.side, float(np.mean(view.side.vb.viewRange()[0])), y_tone))
    got = parse(popup.text) if popup.visible else None
    ref = curve_ref(win.snapshot.latest, view.side.vb.mapSceneToView(landed).y())
    facts["spectrum_text"], facts["spectrum_ref_db"] = popup.text, round(ref, 2)
    checks["spectrum_shown"] = got is not None and got["ago"] is None and got["note"] == "C#7" \
        and abs(got["hz"] - TONE_HZ) <= 50
    checks["spectrum_db"] = got is not None and abs(got["db"] - ref) <= 1.0
    pointer = move(QPointF(view.side.vb.sceneBoundingRect().right() - 5, landed.y()))
    checks["spectrum_right_edge_left_of_pointer"] = popup.visible and item.pos().x() + item.rect.width() < pointer.x()
    win.toggle_pause()
    H.run_for(0.3)

    # a still pointer: the picture scrolls under it, so the value follows (the tone stops at TONE_OFF_S)
    move(scene_at(view.gram, -1.0, y_tone))
    readings: list[tuple[float, str]] = []
    lines: list[str] = []
    texts_before = popup.text
    moves_before = len(move_ms)
    n_ticks0 = len(tick_ms)
    t_still = time.perf_counter()

    def watch(_t):
        if not readings or readings[-1][1] != popup.text:
            readings.append((time.perf_counter() - t_still, popup.text))
        if not lines or lines[-1] != win.hover_label.text():
            lines.append(win.hover_label.text())

    while win.timeline.store.newest_s < TONE_OFF_S + 2.0 and time.perf_counter() - t_still < 12:
        H.run_for(0.25, during=watch, every_ms=20)
    still_ticks = tick_ms[n_ticks0:]
    first, last = parse(texts_before), parse(popup.text)
    checks["still_pointer_follows_scroll"] = (len(move_ms) == moves_before and popup.visible and first is not None
                                             and last is not None and last["db"] < first["db"] - 20)
    changes_per_s = (len(readings) - 1) / max(1e-6, time.perf_counter() - t_still)
    checks["refresh_throttled_10hz"] = changes_per_s <= 11.0
    facts["still_db_before_after"] = [first and first["db"], last and last["db"]]
    facts["still_text_changes_per_s"] = round(changes_per_s, 1)
    # the line under the graphs follows the still pointer too, and reads what the popup reads (compared once
    # the picture holds still)
    checks["line_follows_still_pointer"] = len(move_ms) == moves_before and len(lines) >= 3
    win.toggle_pause()
    H.run_for(0.5)
    facts["paused_popup_and_line"] = [popup.text, win.hover_label.text()]
    checks["line_matches_popup"] = same_reading(popup.text, win.hover_label.text())
    win.toggle_pause()
    H.run_for(0.3)

    # turning the option off hides it (the readout under the graphs keeps working); on again shows it
    move(scene_at(view.gram, -2.0, y_tone))
    win.controls.hover_popup.setChecked(False)
    H.run_for(0.05)
    hidden_now = not popup.visible
    move(scene_at(view.gram, -2.5, y_tone))
    checks["off_hides"] = hidden_now and not popup.visible and "s ago" in win.hover_label.text()
    off_lines = {win.hover_label.text()}
    t_off = time.perf_counter()
    while time.perf_counter() - t_off < 1.5:            # popup off, pointer still: the line still follows
        H.run_for(0.05)
        off_lines.add(win.hover_label.text())
    checks["line_follows_with_popup_off"] = len(off_lines) >= 2
    win._save_settings()
    checks["off_saved"] = win.settings.value("view/hover_popup", True, type=bool) is False
    win.controls.hover_popup.setChecked(True)
    move(scene_at(view.gram, -2.0, y_tone))
    checks["on_again_shows"] = popup.visible

    # over the readout plate: the picture beneath still reads (crosshair and line at the plate's point)
    win.toggle_pause()
    H.run_for(0.3)
    plate = win.readout
    at = plate.rect().center()
    QTest.mouseMove(plate, at)
    H.run_for(0.2)
    vp_at = view.viewport().mapFrom(view, plate.mapTo(view, at))
    x_under = view.gram.vb.mapSceneToView(view.mapToScene(vp_at)).x()
    facts["plate_point_s"] = round(x_under, 3)
    facts["plate_line"] = win.hover_label.text()
    checks["plate_reads_beneath"] = (view.cross_v.isVisible() and abs(view.cross_v.value() - x_under) < 0.05
                                     and win.hover_label.text().startswith(f"{abs(x_under):.2f} s ago")
                                     and not popup.visible)      # the plate would cover the box: the line reads
    win.toggle_pause()
    H.run_for(0.2)

    # wording in the other colourings and over a recording
    h = Hover(TONE_HZ, 12.4, -92.3, False)
    friture = Display(units="friture")
    texts = {"recording": popup_text(h, ABSOLUTE, False),
             "tones": popup_text(Hover(TONE_HZ, -5.85, 12.2, False), TONES, True),
             "changes": popup_text(Hover(TONE_HZ, -5.85, 5.1, False), CHANGES, True),
             "changes_zero": popup_text(Hover(TONE_HZ, -5.85, -0.2, False), CHANGES, True),
             "unusual": popup_text(Hover(TONE_HZ, -5.85, 8.0, False), UNUSUAL, True),
             "unusual_zero": popup_text(Hover(TONE_HZ, -5.85, 0.3, False), UNUSUAL, True),
             "spectrum": popup_text(Hover(TONE_HZ, None, -92.3, True), TONES, True),
             "friture": popup_text(Hover(TONE_HZ, -5.85, -95.6, False), ABSOLUTE, True, friture),
             "line_tones": describe_hover(Hover(TONE_HZ, -5.85, 12.2, False), TONES, True),
             "line_friture": describe_hover(Hover(TONE_HZ, -5.85, -95.6, False), ABSOLUTE, True, friture)}
    facts["wording"] = texts
    checks["wording"] = (texts["recording"] == "at 12.40 s, 2.2 kHz (C#7), \u221292 dB/Hz"
                         and texts["tones"] == "5.85 s ago, 2.2 kHz (C#7), +12 dB above nearby pitches"
                         and texts["changes"] == "5.85 s ago, 2.2 kHz (C#7), +5 dB vs baseline"
                         and texts["changes_zero"] == "5.85 s ago, 2.2 kHz (C#7), 0 dB vs baseline"
                         and texts["unusual"] == "5.85 s ago, 2.2 kHz (C#7), +8 dB above normal"
                         and texts["unusual_zero"] == "5.85 s ago, 2.2 kHz (C#7), at or below normal"
                         and texts["spectrum"] == "2.2 kHz (C#7), \u221292 dB/Hz"
                         and texts["friture"] == "5.85 s ago, 2.2 kHz (C#7), PSD \u221296 dB"
                         and texts["line_tones"] == "5.85 s ago   ·   2,200 Hz   ·   C#7 \u221214¢   ·   +12 dB above "
                                                    "nearby pitches"
                         and texts["line_friture"] == "5.85 s ago   ·   2,200 Hz   ·   C#7 \u221214¢   ·   PSD \u221296 dB")

    facts["move_ms_median"] = round(H.median(move_ms), 3)
    facts["move_ms_p95"] = round(H.pct(move_ms, 95), 3)
    facts["popup_show_ms_median"] = round(H.median(show_ms), 4)
    facts["frame_tick_ms_mean"] = round(float(np.mean(still_ticks)), 4) if still_ticks else None
    facts["frame_tick_ms_p95"] = round(H.pct(still_ticks, 95), 4)
    facts["frame_tick_ms_max"] = round(float(np.max(still_ticks)), 4) if still_ticks else None
    checks["frame_cost_under_0_2ms"] = bool(still_ticks) and float(np.mean(still_ticks)) < 0.2
    facts["checks"] = checks
    facts["runtime_s"] = round(time.perf_counter() - t_start, 1)
    H.report("hover_popup", all(checks.values()), **facts)


if __name__ == "__main__":
    main()
