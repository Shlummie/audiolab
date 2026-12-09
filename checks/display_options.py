"""Display options: palettes, A-weighting, Friture's level units, remembered in the app and offered by the CLI.

(a) the default colour tables match those from before palettes (Friture's CMRmap; Changes' blue/red), Inferno
    and Viridis are pyqtgraph's maps; (b) A-weighting reads a 100 Hz tone 19.1 dB below an equally loud 1 kHz
    tone (equal without it); (c) Friture units read +0.41 dB and the colour bar says PSD; (d) the live window
    remembers the palette and A-weighting, fresh settings give the defaults; (e) the CLI draws with the options and
    reports them; (f) the rulers: the spectrum stays lined up with the picture whatever you scroll or drag over
    it, a colour-bar drag stays inside the range boxes' limits, zoomed-in frequency labels never repeat, and on
    a scaled display (150 %) every grid line has a label; (g) a recording's picture: drag-to-select inside the
    recording, select all, compact tiles, sound lanes as tall as their labels, marker labels clear of the plate.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import io
import json
import time
from dataclasses import replace

import numpy as np

FS = 48000
SECONDS = 4.0
TONES_HZ = (100.0, 1000.0)
TONE_DB = -30.0


def old_color_table(mode, lo, hi):
    """color_table as it was before palettes: the defaults must still match it."""
    import pyqtgraph as pg

    from audiolab import theme
    from audiolab.dsp import CHANGES
    from audiolab.spectrogram import QUANT
    cmrmap = (theme.cmrmap(256) * 255).astype(np.ubyte)
    q_lo, step = QUANT[mode]
    frac = np.clip((q_lo + np.arange(256) * step - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    if mode == CHANGES:
        pos, colors = zip(*theme.CHANGES_STOPS)
        rgb = pg.ColorMap(np.array(pos), np.array(colors, np.ubyte)).map(frac, mode="byte")[:, :3]
    else:
        rgb = cmrmap[(frac * 255).astype(int)]
    rgba = np.empty((256, 4), np.ubyte)
    rgba[:, :3], rgba[:, 3] = rgb, 255
    rgba[0] = (0, 0, 0, 0)
    return rgba


def check_tables() -> dict:
    import pyqtgraph as pg

    from audiolab.dsp import ABSOLUTE, CHANGES, DEFAULT_RANGES, TONES
    from audiolab.plots import color_table
    out = {"default_same": True, "friture_arg_same": True}
    for mode in (ABSOLUTE, TONES, CHANGES):
        for lo, hi in (DEFAULT_RANGES[mode], (DEFAULT_RANGES[mode][0] + 7, DEFAULT_RANGES[mode][1] - 3)):
            old = old_color_table(mode, lo, hi)
            out["default_same"] &= bool(np.array_equal(color_table(mode, lo, hi), old))
            out["friture_arg_same"] &= bool(np.array_equal(color_table(mode, lo, hi, "friture"), old))
    lo, hi = DEFAULT_RANGES[ABSOLUTE]
    friture = color_table(ABSOLUTE, lo, hi)
    for name in ("inferno", "viridis"):
        table = color_table(ABSOLUTE, lo, hi, name)
        ends = pg.colormap.get(name).map(np.array([0.0, 1.0]), mode="byte")[:, :3]
        out[name] = {
            "differs_from_friture": bool(not np.array_equal(table, friture)),
            "low_end": table[1, :3].tolist(), "high_end": table[255, :3].tolist(),
            "matches_pyqtgraph_ends": bool(np.array_equal(table[1, :3], ends[0])
                                           and np.array_equal(table[255, :3], ends[1])),
            "nothing_recorded_transparent": bool(table[0, 3] == 0),
            "changes_unchanged": bool(np.array_equal(color_table(CHANGES, -20, 20, name),
                                                     color_table(CHANGES, -20, 20))),
        }
    out["passed"] = bool(out["default_same"] and out["friture_arg_same"] and all(
        all(v for k, v in out[n].items() if k not in ("low_end", "high_end")) for n in ("inferno", "viridis")))
    return out


def two_tones() -> np.ndarray:
    t = np.arange(int(FS * SECONDS)) / FS
    amp = 10 ** (TONE_DB / 20)
    return sum(amp * np.sin(2 * np.pi * f * t) for f in TONES_HZ).astype(np.float32)


def tone_levels(img: np.ndarray, grid, value) -> list[float]:
    """Median over the middle columns of each tone's peak (within ±1/12 octave) in a picture, row 0 at y0."""
    h = img.shape[0]
    freqs = grid.from_y(grid.y0 + (np.arange(h) + 0.5) * (grid.y1 - grid.y0) / h)
    w = img.shape[1]
    out = []
    for f in TONES_HZ:
        rows = np.abs(np.log2(freqs / f)) < 1 / 12
        peaks = np.nanmax(img[rows][:, w // 4:3 * w // 4], axis=0)
        out.append(float(np.median([value(p) for p in peaks])))
    return out


def check_levels(x: np.ndarray) -> tuple[dict, dict]:
    """(b) on the offscreen recording canvas (the picture the app and the CLI save) and on the engine's
    unquantised values; (c) Friture units on the engine values and the colour bar's label."""
    from audiolab.display import Display
    from audiolab.dsp import ABSOLUTE, ViewSettings
    from audiolab.recording_window import RecordingCanvas
    from audiolab.spectrogram import Raster, analyse_recording, value_of
    app = H.app()
    view = ViewSettings()                               # Standard analysis
    _an, store = analyse_recording(x, FS, view)
    g = store.grid

    def engine(display):
        r = Raster(store, 1200, g.y0, g.y1, SECONDS / 400, ABSOLUTE, display)
        return r.columns(0.0, 400).T                     # (rows, columns), row 0 at y0

    def canvas(display):
        c = RecordingCanvas(interactive=False)
        c.resize(1400, 760)
        c.colours = {"mode": ABSOLUTE, "display": display.to_dict()}
        c.set_audio(x, FS, [])
        c.show()
        app.processEvents()
        c.set_view(view)
        app.processEvents()
        img = c.view._img
        label = c.view.bar.getAxis("right").labelText
        lv = tone_levels(img, c.view.grid, lambda i: value_of(int(i), ABSOLUTE))
        c.close()
        return lv, label

    plain_e = tone_levels(engine(Display()), g, float)
    weighted_e = tone_levels(engine(Display(a_weight=True)), g, float)
    plain_p, plain_label = canvas(Display())
    weighted_p, weighted_label = canvas(Display(a_weight=True))
    b = {
        "engine_db": {"plain": plain_e, "a_weighted": weighted_e},
        "picture_db": {"plain": plain_p, "a_weighted": weighted_p},
        "engine_1k_minus_100_plain": round(plain_e[1] - plain_e[0], 2),
        "engine_1k_minus_100_a_weighted": round(weighted_e[1] - weighted_e[0], 2),
        "picture_1k_minus_100_plain": round(plain_p[1] - plain_p[0], 2),
        "picture_1k_minus_100_a_weighted": round(weighted_p[1] - weighted_p[0], 2),
        "bar_label_plain": plain_label, "bar_label_a_weighted": weighted_label,
    }
    b["passed"] = bool(all(abs(b[f"{s}_1k_minus_100_plain"]) <= 1.0 for s in ("engine", "picture"))
                       and all(abs(b[f"{s}_1k_minus_100_a_weighted"] - 19.1) <= 1.0 for s in ("engine", "picture"))
                       and "A-weighted" in weighted_label and "A-weighted" not in plain_label)

    dbhz, friture = engine(Display()), engine(Display(units="friture"))
    shift = friture - dbhz
    _lv, friture_label = canvas(Display(units="friture"))
    c = {"friture_offset_db": round(float(np.nanmedian(shift)), 3),
         "offset_spread_db": round(float(np.nanmax(shift) - np.nanmin(shift)), 4),
         "store_offset_db": round(store.friture_offset_db, 3),
         "bar_label_friture": friture_label, "bar_label_dbhz": plain_label}
    c["passed"] = bool(abs(c["friture_offset_db"] - 0.41) <= 0.1 and c["offset_spread_db"] < 1e-3
                       and "PSD" in friture_label and "PSD" not in plain_label)
    return b, c


def check_settings() -> dict:
    """(d) the live window remembers the palette and A-weighting; fresh settings give the defaults; the
    colour bar and the colouring's description name the display's level units."""
    H.patch()
    from audiolab import live_window, looks
    from audiolab.display import Display
    from audiolab.dsp import ABSOLUTE
    from audiolab.plots import color_table
    app = H.app()

    def open_window(path):
        win = live_window.LiveWindow(path)
        win.resize(1600, 1000)
        win.show()
        app.processEvents()
        return win

    path = H.TMP / f"display-{time.perf_counter_ns()}.ini"
    win = open_window(path)
    box = win.controls.display_box
    box.palette.setCurrentIndex(box.palette.findData("viridis"))
    box.a_weight.setChecked(True)
    H.run_for(0.3)
    shown = win.view.display
    lo, hi = win.view.levels
    lut_viridis = bool(np.array_equal(win.view.lut, color_table(win.view.mode, lo, hi, "viridis")))
    win.close()
    app.processEvents()
    again = open_window(path)
    remembered = again.controls.display_options()
    again_view = again.view.display
    again.close()
    fresh = open_window(H.TMP / f"fresh-{time.perf_counter_ns()}.ini")
    fresh_options = fresh.controls.display_options()
    fresh.controls.set_display(ABSOLUTE)
    texts = {}
    for units in ("friture", "dbhz"):
        fresh.controls.set_display_options(replace(fresh.controls.display_options(), units=units))
        H.run_for(0.4)
        texts[units] = {"bar": fresh.view.bar.getAxis("right").labelText, "meaning": fresh.controls.mode_text.text()}
    fresh.close()
    app.processEvents()
    # a fresh window shows the default look (the Friture look: Friture's units); everything else is Display()
    expected_fresh = looks.display_for(looks.DEFAULT_LOOK)
    out = {"chosen": shown.to_dict(), "picture_uses_viridis": lut_viridis, "remembered": remembered.to_dict(),
           "reopened_picture": again_view.to_dict(), "fresh": fresh_options.to_dict(),
           "fresh_expected": expected_fresh.to_dict(), "display_defaults": Display().to_dict(), "texts": texts}
    units_ok = ("PSD (dB)" in texts["friture"]["bar"] and "dB/Hz" not in texts["friture"]["bar"]
                and "PSD" in texts["friture"]["meaning"] and "dB per hertz" not in texts["friture"]["meaning"]
                and "dB/Hz" in texts["dbhz"]["bar"] and "dB per hertz" in texts["dbhz"]["meaning"])
    out["bar_follows_units"] = units_ok
    out["passed"] = bool(shown.palette == "viridis" and shown.a_weight and lut_viridis
                         and remembered.palette == "viridis" and remembered.a_weight
                         and again_view.palette == "viridis" and again_view.a_weight
                         and fresh_options == expected_fresh and fresh_options.palette == "friture"
                         and not fresh_options.a_weight and Display().units == "dbhz" and units_ok)
    return out


def check_cli(x: np.ndarray) -> dict:
    """(e) `analyze --png --palette viridis --a-weight` in-process."""
    from audiolab import audio_io, cli
    wav = H.TMP / "two-tones.wav"
    audio_io.write_wav(wav, x, FS)
    png = H.TMP / "two-tones.png"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(["analyze", str(wav), "--png", str(png), "--palette", "viridis", "--a-weight"])
    result = json.loads(buf.getvalue())
    shown = result.get("picture_display", {})
    out = {"exit_code": code, "picture_display": shown, "png_exists": png.exists(),
           "png_bytes": png.stat().st_size if png.exists() else 0}
    out["passed"] = bool(code == 0 and shown.get("palette") == "viridis" and shown.get("a_weight") is True
                         and shown.get("units") == "dbhz" and png.exists() and out["png_bytes"] > 0)
    return out


class BarDrag:
    """A left-button drag on the colour bar from `start` to `now` (scene y)."""

    def __init__(self, x: float, start: float, now: float, first: bool, last: bool):
        from PySide6.QtCore import QPointF
        self.down, self.pos, self.first, self.last = QPointF(x, start), QPointF(x, now), first, last

    def button(self):
        from PySide6.QtCore import Qt
        return Qt.MouseButton.LeftButton

    def accept(self) -> None:
        pass

    def isStart(self) -> bool:
        return self.first

    def isFinish(self) -> bool:
        return self.last

    def buttonDownScenePos(self):
        return self.down

    def scenePos(self):
        return self.pos


class BarWheel:
    """A wheel turn of `delta` (120 = one notch, negative = towards you) over the colour bar at scene y."""

    def __init__(self, x: float, y: float, delta: int):
        from PySide6.QtCore import QPointF
        self.pos, self.turn = QPointF(x, y), delta

    def delta(self) -> int:
        return self.turn

    def scenePos(self):
        return self.pos

    def accept(self) -> None:
        pass


def check_rulers() -> dict:
    """(f) on offscreen views: the spectrum panel zoomed out and dragged over keeps the picture's frequency
    range; dragging the colour bar's middle far below it gives a range the range boxes show (same width), and
    typing one end then keeps the other; dragging the bar's top end, or scrolling, past +100 dB stops there and
    leaves the bottom where it was; at the deepest zoom every frequency label differs from its neighbours (the
    unzoomed labels stay as they were); the grid lines sit at the labelled frequencies with a 1.5 device-pixel
    ratio and at an axis height where pyqtgraph's 2 px longer length changes the labels."""
    from audiolab.dsp import ABSOLUTE, EVEN, LOG, MEL, TONES, FreqGrid
    from audiolab.plots import SpectroView
    from audiolab.widgets import ViewControls
    app = H.app()

    def view(scale, top=20000.0, size=(1400, 760)):
        v = SpectroView(live=False)
        v.resize(*size)
        v.show()
        app.processEvents()
        v.set_grid(FreqGrid(50.0, top, scale))
        app.processEvents()
        return v

    def y_range(plot):
        return [round(float(a), 3) for a in plot.vb.viewRange()[1]]

    def labels(v) -> list[str]:
        """The frequency labels the axis gives its labelled ticks when painted (offscreen; pyqtgraph then
        leaves out those wider than this offscreen axis)."""
        axis, asked = v.freq_axis, []
        values = type(axis).tickValues
        axis.tickValues = lambda lo, hi, size: (asked.append((lo, hi, size)), values(axis, lo, hi, size))[1]
        axis.picture = None
        axis.update()
        v.grab()
        del axis.tickValues
        return axis.tickStrings(values(axis, *asked[-1])[0][1], 1, 1.0) if asked else []

    # the spectrum panel lines up with the picture
    v = view(MEL)
    lined = {}
    v.side.vb.scaleBy((1, 3))                               # scroll out over the spectrum
    app.processEvents()
    lined["zoomed_out"] = {"picture": y_range(v.gram), "spectrum": y_range(v.side)}
    v.side.vb.translateBy((0, 1500))                        # drag over it
    app.processEvents()
    lined["dragged"] = {"picture": y_range(v.gram), "spectrum": y_range(v.side)}
    v.set_freq_view(1000, 1500)                             # zoomed in, then dragged past the top
    v.side.vb.translateBy((0, 5000))
    app.processEvents()
    lined["zoomed_in_dragged"] = {"picture": y_range(v.gram), "spectrum": y_range(v.side)}
    lined_ok = all(s["picture"] == s["spectrum"] and v.grid.y0 - 1e-3 <= s["spectrum"][0]
                   and s["spectrum"][1] <= v.grid.y1 + 1e-3 for s in lined.values())

    # a colour-bar drag far past its end stays inside what the range boxes show
    c = ViewControls(live=True)
    c.set_display(ABSOLUTE)
    v.rangeEdited.connect(lambda lo, hi: c.set_range(c.color_mode, lo, hi))
    lo0, hi0 = v.bar.levels
    r = v.bar.vb.sceneBoundingRect()
    x, mid, far = r.center().x(), r.center().y(), r.bottom() + 3 * r.height()
    v.bar.vb.mouseDragEvent(BarDrag(x, mid, mid, True, False))
    v.bar.vb.mouseDragEvent(BarDrag(x, mid, far, False, True))
    used = c.ranges[ABSOLUTE]
    boxes = (float(c.lo.value()), float(c.hi.value()))
    c.lo.setValue(boxes[0] - 10)                            # then type a new low end
    typed = c.ranges[ABSOLUTE]
    bar = {"before": [lo0, hi0], "dragged": list(used), "boxes_show": list(boxes), "after_typing_low": list(typed)}
    slide_ok = (used == boxes and abs((used[1] - used[0]) - (hi0 - lo0)) < 1e-9 and used != (lo0, hi0)
                and typed == (boxes[0] - 10, boxes[1]))

    # stretching one end past a limit stops there; the other end (or the value under the pointer) stays put
    edits = []
    v.rangeEdited.connect(lambda lo, hi: edits.append((lo, hi)))
    v.set_colors(TONES, (6.0, 40.0), (-140.0, 0.0))
    top_end, low = r.top() + 0.05 * r.height(), r.bottom() - 0.2 * r.height()
    v.bar.vb.mouseDragEvent(BarDrag(x, top_end, top_end, True, False))       # grab the top end…
    v.bar.vb.mouseDragEvent(BarDrag(x, top_end, low, False, True))           # …and pull it down to 20 %
    bar["top_end_dragged"] = list(edits[-1]) if edits else None
    v.set_colors(TONES, (60.0, 95.0), (-140.0, 0.0))
    v.bar.vb.wheelEvent(BarWheel(x, r.bottom(), -120))                      # scroll out at the bottom (60 dB)
    bar["wheel_out_at_60"] = list(edits[-1]) if edits else None
    bar_ok = (slide_ok and bar["top_end_dragged"] == [6.0, 100.0] and bar["wheel_out_at_60"] == [60.0, 100.0])
    v.close()

    # zoomed in to the limit, the labels still differ; unzoomed they are as before
    zoomed = {}
    for scale, top, at in ((LOG, 20000.0, 50.0), (LOG, 20000.0, 1000.0), (MEL, 20000.0, 1000.0),
                           (EVEN, 2000.0, 1000.0)):
        v = view(scale, top)
        unzoomed = labels(v)
        g = v.grid
        y = float(g.to_y(at))
        v.set_freq_view(y, y + (g.y1 - g.y0) / 200)
        app.processEvents()
        shown = labels(v)
        zoomed[f"{scale} {at:g} Hz"] = {"labels": shown, "unzoomed": unzoomed,
                                        "repeats": len(set(shown)) < len(shown)}
        v.close()
    zoomed_ok = (not any(z["repeats"] for z in zoomed.values())
                 and zoomed["mel 1000 Hz"]["unzoomed"] == ["100", "200", "500", "1k", "2k", "5k", "10k", "20k"]
                 and zoomed["log 50 Hz"]["unzoomed"] == ["50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])

    # the grid lines are where the labels are: on a scaled display (Windows at 150 %), and at axis heights
    # where pyqtgraph's length (the axis + 2 px) gives other labels than the bare axis height
    scaled = {}
    for scale, ratio, axis_px in ((EVEN, 1.5, None), (MEL, 1.5, None), (EVEN, 1.0, 498)):
        v = view(scale)
        v.devicePixelRatioF = lambda ratio=ratio: ratio
        v.resize(1400, 500)
        app.processEvents()
        if axis_px is not None:
            v.resize(1400, 500 + axis_px - round(v.freq_axis.size().height()))
            app.processEvents()
        lines = sorted(v._grid_lines[0].values)
        scaled[f"{scale} x{ratio:g} axis {v.freq_axis.size().height():g} px"] = {
            "labels": labels(v), "grid_lines": v.freq_axis.tickStrings(lines, 1, 1.0)}
        v.close()
    scaled_ok = all(s["labels"] == s["grid_lines"] for s in scaled.values())
    return {"spectrum_lined_up": lined, "colour_bar_drag": bar, "zoomed_labels": zoomed, "scaled_display": scaled,
            "lined_ok": lined_ok, "bar_ok": bar_ok, "zoomed_ok": zoomed_ok, "scaled_ok": scaled_ok,
            "passed": bool(lined_ok and bar_ok and zoomed_ok and scaled_ok)}


def check_picture() -> dict:
    """(g) a recording's picture: a left-drag across it selects that stretch (also inside the current selection,
    which never moves whole), an edge dragged past the end stops at the end, a right-drag moves the view,
    double-click and Esc select the whole recording; compact (Call quality's tiles) leaves the picture alone with
    a short caption; sound lanes are at least their label's height and the labels sit on a chip; marker labels
    stay inside the picture at its right edge and drop below the readout plate."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLabel

    from audiolab.dsp import EVEN, FreqGrid
    from audiolab.plots import SOUND_LABEL_PAD_PX, SpectroView
    H.app()
    v = SpectroView(live=False)
    v.resize(1000, 560)
    v.show()
    H.run_for(0.02)
    v.set_grid(FreqGrid(50.0, 8000.0, EVEN))
    v.set_time_extent(0.0, 24.0)
    v.region.setRegion((0.0, 24.0))
    H.run_for(0.02)
    emitted = []
    v.regionChanged.connect(lambda a, b: emitted.append((round(a, 2), round(b, 2))))

    def at(t: float):
        vb = v.gram.vb
        y0, y1 = vb.viewRange()[1]
        return v.mapFromScene(vb.mapViewToScene(QPointF(t, y0 + 0.4 * (y1 - y0))))

    def drag(t0: float, t1: float, button=Qt.MouseButton.LeftButton) -> list:
        vp, a, b = v.viewport(), at(t0), at(t1)
        QTest.mouseMove(vp, a)
        QTest.mousePress(vp, button, Qt.KeyboardModifier.NoModifier, a)
        for k in range(1, 11):
            QTest.mouseMove(vp, a + (b - a) * (k / 10))
            H.run_for(0.02)
        QTest.mouseRelease(vp, button, Qt.KeyboardModifier.NoModifier, b)
        H.run_for(0.02)
        return [round(x, 2) for x in v.region.getRegion()]

    def near(got, want, tol=0.1) -> bool:
        return all(abs(g - w) <= tol for g, w in zip(got, want))

    sel = {"drag_12_16": drag(12.0, 16.0)}
    sel["emitted_once"] = list(emitted)
    sel["drag_inside_13_15"] = drag(13.0, 15.0)
    sel["right_edge_to_30"] = drag(15.0, 30.0)               # grabs the edge at 15 s, pulls it past the end
    sel["backwards_20_18"] = drag(20.0, 18.0)
    v.gram.vb.setXRange(4.0, 12.0, padding=0)
    H.run_for(0.02)
    drag(8.0, 6.0, Qt.MouseButton.RightButton)
    sel["right_drag_view"] = [round(float(x), 2) for x in v.gram.vb.viewRange()[0]]
    sel["right_drag_kept_selection"] = [round(x, 2) for x in v.region.getRegion()]
    v.reset_zoom()
    drag(2.0, 5.0)
    v.setFocus()
    QTest.keyClick(v, Qt.Key.Key_Escape)
    H.run_for(0.02)
    sel["esc"] = [round(x, 2) for x in v.region.getRegion()]
    drag(2.0, 5.0)
    for click in (QTest.mouseClick, QTest.mouseDClick, QTest.mouseRelease):    # pyqtgraph reports the double
        click(v.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(10.0))   # on release
    H.run_for(0.02)
    sel["double_click"] = [round(x, 2) for x in v.region.getRegion()]
    sel_ok = (near(sel["drag_12_16"], (12, 16)) and sel["emitted_once"] == [tuple(sel["drag_12_16"])]
              and near(sel["drag_inside_13_15"], (13, 15)) and sel["right_edge_to_30"][1] == 24.0
              and near(sel["right_edge_to_30"], (13, 24)) and near(sel["backwards_20_18"], (18, 20))
              and near(sel["right_drag_view"], (6, 14), 0.2) and sel["right_drag_kept_selection"] == sel["backwards_20_18"]
              and sel["esc"] == [0.0, 24.0] and sel["double_click"] == [0.0, 24.0])

    # sound lanes on a small picture: each at least its label's height (+ pad), labels on a chip
    v.resize(700, 300)
    H.run_for(0.02)
    v.set_sounds([("Sine wave 81%", [(1.0, 9.0)]), ("Beep, bleep 49%", [(3.0, 6.0)])])
    H.run_for(0.02)
    labels = [lab for lab, _, _ in v._sound_labels]
    lanes = {"picture_px": round(v.gram.vb.height()), "lane_px": round(v._lane_px(), 1),
             "label_px": [round(lab.boundingRect().height(), 1) for lab in labels],
             "chips": [lab.fill.style() != Qt.BrushStyle.NoBrush for lab in labels]}
    tops = [lab.mapToScene(lab.boundingRect().topLeft()).y() for lab in labels]
    lanes["labels_overlap"] = tops[1] - tops[0] < max(lanes["label_px"])
    lanes_ok = (lanes["lane_px"] >= max(lanes["label_px"]) + SOUND_LABEL_PAD_PX and all(lanes["chips"])
                and not lanes["labels_overlap"])

    # marker labels: at the right edge on the line's left, inside the picture; under the plate, below it
    plate = QLabel("A readout plate standing in for the real one")
    plate.setFixedSize(300, 60)
    v.pin_overlay(plate)
    H.run_for(0.02)
    x0, x1 = v.gram.vb.viewRange()[0]
    v.set_marks([(x1 - 0.05 * (x1 - x0), "tone 1,000 Hz"), (x0 + 0.05 * (x1 - x0), "under the plate")])
    H.run_for(0.02)
    vb_box = v.gram.vb.sceneBoundingRect()
    edge_label, plate_label = (line.label for line, _ in v._mark_items[:2])
    edge_box = edge_label.mapRectToScene(edge_label.boundingRect())
    plate_box = plate_label.mapRectToScene(plate_label.boundingRect())
    plate_scene_bottom = v.mapToScene(v.viewport().mapFrom(v, plate.geometry().bottomLeft())).y()
    marks = {"edge_label_right": round(edge_box.right(), 1), "picture_right": round(vb_box.right(), 1),
             "plate_label_top": round(plate_box.top(), 1), "plate_bottom": round(plate_scene_bottom, 1)}
    marks_ok = edge_box.right() <= vb_box.right() + 1 and plate_box.top() >= plate_scene_bottom

    # compact: the picture alone, a short caption with the whole one as its tooltip; and back
    v.set_marks([])
    v.resize(400, 300)
    v.set_compact(True)
    H.run_for(0.02)
    compact = {"bar_shown": v.bar.isVisible(), "spectrum_shown": v.side.isVisible(),
               "picture_share": round(v.gram.width() / v.width(), 2), "caption": v.gram.titleLabel.text,
               "tooltip": v.gram.titleLabel.toolTip()}
    v.set_compact(False)
    H.run_for(0.02)
    compact["after_off"] = {"bar_shown": v.bar.isVisible(), "spectrum_shown": v.side.isVisible(),
                            "caption": v.gram.titleLabel.text}
    compact_ok = (not compact["bar_shown"] and not compact["spectrum_shown"] and compact["picture_share"] >= 0.9
                  and compact["caption"] == "SPECTROGRAM" and compact["tooltip"].startswith("SPECTROGRAM  ·  ")
                  and compact["after_off"]["bar_shown"] and compact["after_off"]["spectrum_shown"]
                  and compact["after_off"]["caption"] == compact["tooltip"])
    v.close()
    return {"selection": sel, "sound_lanes": lanes, "marker_labels": marks, "compact": compact,
            "selection_ok": sel_ok, "lanes_ok": lanes_ok, "marks_ok": marks_ok, "compact_ok": compact_ok,
            "passed": bool(sel_ok and lanes_ok and marks_ok and compact_ok)}


def main() -> None:
    t0 = time.perf_counter()
    x = two_tones()
    a = check_tables()
    b, c = check_levels(x)
    d = check_settings()
    e = check_cli(x)
    f = check_rulers()
    g = check_picture()
    H.report("display_options", all(p["passed"] for p in (a, b, c, d, e, f, g)),
             tables=a, a_weighting=b, friture_units=c, settings=d, cli=e, rulers=f, picture=g,
             seconds=round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    main()
