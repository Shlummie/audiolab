"""Clean and Hide insignificant (clean.py, `Display.clean` / `Display.hide_insignificant`) on synthetic
recordings analysed with `analyse_recording` and drawn with `render`:
(a) a steady tone in noise: the noise's pixel spread at least halves, the tone's level stays within 1 dB;
(b) an abrupt tone onset: the 10-90 % rise is no wider than raw + 1 column;
(c) a fast sweep (2 -> 8 kHz in 1 s): ridge width within raw + 1 pixel row, peak level within 2 dB;
(d) Hide insignificant: >= 90 % of noise-only pixels faded, a tone 10 dB above the noise not faded;
(e) both off: bit-identical to the raw picture in every colour mode;
(g) Hide insignificant in Changes (frozen and rolling baseline): faded noise shows no change (the neutral
    0 dB colour), not the "quieter" end of the scale, also across a level step in rolling Changes;
also Detail analysis and a pooled (long recording) store, the live newest edge, and timings (f).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import numpy as np

from audiolab import spectrogram as S
from audiolab.display import Display
from audiolab.dsp import (ABSOLUTE, CHANGES, DEFAULT_RANGES, DETAIL, TONES, SpectrogramAnalyzer,
                          ViewSettings)
from audiolab.plots import color_table

FS = 48000
HEIGHT = 1400
VIEW = ViewSettings()                       # Standard, mel, 50 Hz…20 kHz
NOISE = 0.01                                # white noise standard deviation
BIN_HZ = FS / 4096
RAW, CLEAN = Display(), Display(clean=True)
t_start = time.perf_counter()


def noise(seconds, seed):
    return (np.random.default_rng(seed).standard_normal(int(seconds * FS)) * NOISE).astype(np.float32)


def tone_amp(excess_db):
    """Amplitude of an on-bin sine whose peak bin is `excess_db` above the noise's mean power (Standard:
    peak / noise = A^2 n / (6 sigma^2) for a Hann slice of n samples)."""
    return NOISE * np.sqrt(6.0 * 10 ** (excess_db / 10) / 4096)


def picture(store, display, t0, t1, width=None, mode=ABSOLUTE):
    """Values (dB) of a rendered picture: (height, width), row 0 at the bottom; NaN where nothing."""
    g = store.grid
    width = width or int(round((t1 - t0) / store.hop_s / store.pool))
    idx = S.render(store, t0, t1, width, HEIGHT, g.y0, g.y1, mode, display)
    lo, step = S.QUANT[mode]
    return np.where(idx > 0, lo + idx.astype(np.float32) * step, np.nan)


def rows_between(store, f0, f1):
    """Pixel rows whose frequencies lie in f0…f1."""
    g = store.grid
    edges = np.linspace(g.y0, g.y1, HEIGHT + 1)
    f = g.from_y(0.5 * (edges[:-1] + edges[1:]))
    return np.flatnonzero((f >= f0) & (f <= f1))


facts, ok = {}, {}

# ---- (a) steady tone in noise ------------------------------------------------------------------------
x = noise(6.0, 1)
f_tone = 85 * BIN_HZ                                                  # ~996 Hz, on a bin
x += tone_amp(40.0) * np.sin(2 * np.pi * f_tone * np.arange(len(x)) / FS).astype(np.float32)
_, st = S.analyse_recording(x, FS, VIEW)
raw, cln = picture(st, RAW, 1.0, 5.0), picture(st, CLEAN, 1.0, 5.0)
bgr = rows_between(st, 3000, 8000)
std_raw, std_cln = float(np.nanstd(raw[bgr])), float(np.nanstd(cln[bgr]))
tr = rows_between(st, f_tone - 30, f_tone + 30)
lvl_raw, lvl_cln = float(np.median(np.nanmax(raw[tr], axis=0))), float(np.median(np.nanmax(cln[tr], axis=0)))
mean_raw, mean_cln = float(np.nanmean(raw[bgr])), float(np.nanmean(cln[bgr]))
facts["a_noise_std_db"] = {"raw": round(std_raw, 2), "clean": round(std_cln, 2), "ratio": round(std_raw / std_cln, 2)}
facts["a_noise_mean_db"] = {"raw": round(mean_raw, 2), "clean": round(mean_cln, 2)}
facts["a_tone_db"] = {"raw": round(lvl_raw, 2), "clean": round(lvl_cln, 2)}
ok["a"] = std_raw >= 2 * std_cln and abs(lvl_cln - lvl_raw) <= 1.0

# ---- (b) abrupt onset (and offset), a strong and a moderate tone --------------------------------------
x = noise(5.0, 2)
n = np.arange(len(x))
gate = (n >= int(2.0 * FS)) & (n < int(3.5 * FS))                     # on at 2.0 s, off at 3.5 s
TONES_B = {"40dB": (256 * BIN_HZ, 40.0), "20dB": (128 * BIN_HZ, 20.0)}   # 3 kHz, 1.5 kHz
for f_b, level in TONES_B.values():
    x += np.where(gate, tone_amp(level) * np.sin(2 * np.pi * f_b * n / FS), 0).astype(np.float32)
_, st = S.analyse_recording(x, FS, VIEW)


def edge_width(v, cols, t_edge):
    """10-90 % width (pixel columns; in dB between the levels before and after) of a step at t_edge."""
    before = np.median(v[(cols > t_edge - 0.6) & (cols < t_edge - 0.3)])
    after = np.median(v[(cols > t_edge + 0.3) & (cols < t_edge + 0.6)])
    near = (cols > t_edge - 0.3) & (cols < t_edge + 0.3)
    v, rising = v[near], after > before
    if not rising:                                                     # a fall: read it backwards
        v, before, after = v[::-1], after, before
    lo, hi = before + 0.1 * (after - before), before + 0.9 * (after - before)
    c90 = int(np.argmax(v >= hi))
    c10 = int(np.flatnonzero(v[:c90] < lo)[-1]) + 1
    return c90 - c10 + 1


def steps(img):
    cols = 1.0 + (np.arange(img.shape[1]) + 0.5) * st.hop_s
    out = {}
    for name, (f_b, _) in TONES_B.items():
        v = np.nanmax(img[rows_between(st, f_b - 15, f_b + 15)], axis=0)
        out[name] = {"onset": edge_width(v, cols, 2.0), "offset": edge_width(v, cols, 3.5)}
    return out


w_raw, w_cln = steps(picture(st, RAW, 1.0, 4.5)), steps(picture(st, CLEAN, 1.0, 4.5))
facts["b_10_90_columns"] = {"raw": w_raw, "clean": w_cln}
ok["b"] = all(w_cln[k][e] <= w_raw[k][e] + 1 for k in w_raw for e in ("onset", "offset"))

# ---- (c) fast sweep ------------------------------------------------------------------------------------
x = noise(3.0, 3)
t = np.arange(len(x)) / FS
on = (t >= 1.0) & (t < 2.0)
ph = 2 * np.pi * (2000 * (t - 1.0) + 3000 * (t - 1.0) ** 2)          # 2 kHz -> 8 kHz in 1 s
x += np.where(on, 0.05 * np.sin(ph), 0).astype(np.float32)
_, st = S.analyse_recording(x, FS, VIEW)


def ridge(img, t0):
    cols = t0 + (np.arange(img.shape[1]) + 0.5) * st.hop_s
    use = np.flatnonzero((cols > 1.15) & (cols < 1.85))
    band = rows_between(st, 1500, 9000)
    widths, peaks = [], []
    for c in use:
        v = img[band, c]
        p = int(np.nanargmax(v))
        peaks.append(v[p])
        above = v >= v[p] - 10.0                                      # the ridge: within 10 dB of its peak
        a = p
        while a > 0 and above[a - 1]:
            a -= 1
        b = p
        while b < len(v) - 1 and above[b + 1]:
            b += 1
        widths.append(b - a + 1)
    return float(np.median(widths)), float(np.median(peaks))


w_raw, p_raw = ridge(picture(st, RAW, 0.5, 2.5), 0.5)
w_cln, p_cln = ridge(picture(st, CLEAN, 0.5, 2.5), 0.5)
facts["c_sweep"] = {"width_rows_raw": w_raw, "width_rows_clean": w_cln, "peak_db_raw": round(p_raw, 2),
                    "peak_db_clean": round(p_cln, 2)}
ok["c"] = w_cln <= w_raw + 1 and abs(p_cln - p_raw) <= 2.0

# ---- (d) hide insignificant ----------------------------------------------------------------------------
x = noise(6.0, 4)
f_weak = 512 * BIN_HZ                                                 # 6 kHz, 10 dB above the noise's mean power
x += tone_amp(10.0) * np.sin(2 * np.pi * f_weak * np.arange(len(x)) / FS).astype(np.float32)
_, st = S.analyse_recording(x, FS, VIEW)
raw = picture(st, RAW, 1.0, 5.0)
noise_rows = np.concatenate((rows_between(st, 1000, 4500), rows_between(st, 8000, 16000)))
floor = float(np.nanmedian(raw[noise_rows]))
tone_rows = rows_between(st, f_weak - BIN_HZ, f_weak + BIN_HZ)        # the tone's ridge: within a bin of it
tone_excess = float(np.nanmedian(np.nanmax(raw[tone_rows], axis=0)) - floor)


def hidden(display):
    """Fraction of noise-only pixels faded, and of pixel columns whose tone ridge is faded."""
    img = picture(st, display, 1.0, 5.0)
    faded = img < floor - 15.0
    return float(faded[noise_rows].mean()), float(faded[tone_rows].all(axis=0).mean())


nf_cln, tf_cln = hidden(Display(clean=True, hide_insignificant=True))
nf_raw, tf_raw = hidden(Display(hide_insignificant=True))
facts["d_hide"] = {"tone_ridge_above_noise_median_db": round(tone_excess, 1),
                   "clean": {"noise_faded": round(nf_cln, 3), "tone_columns_faded": round(tf_cln, 3)},
                   "raw": {"noise_faded": round(nf_raw, 3), "tone_columns_faded": round(tf_raw, 3)}}
ok["d"] = nf_cln >= 0.9 and tf_cln <= 0.02

# ---- (e) both off: the raw picture ---------------------------------------------------------------------
st.set_baseline((1.0, 2.0))
same, changed = True, True
for mode in (ABSOLUTE, TONES, CHANGES):
    g = st.grid
    plain = S.render(st, 0.0, 6.0, 900, HEIGHT, g.y0, g.y1, mode)
    off = S.render(st, 0.0, 6.0, 900, HEIGHT, g.y0, g.y1, mode, Display(clean=False, hide_insignificant=False))
    on = S.render(st, 0.0, 6.0, 900, HEIGHT, g.y0, g.y1, mode, CLEAN)
    same &= bool(np.array_equal(plain, off))
    changed &= not np.array_equal(plain, on)
facts["e_off_identical"], facts["e_clean_differs"] = same, changed
ok["e"] = same and changed

# ---- (g) Hide insignificant in Changes: faded noise is "no change" -------------------------------------
x = noise(6.0, 8)
_, st = S.analyse_recording(x, FS, VIEW)
st.set_baseline((1.0, 5.0))
lut = color_table(CHANGES, *DEFAULT_RANGES[CHANGES])[:, :3]
neutral = lut[int(S.quantize(np.zeros(1, np.float32), CHANGES)[0])]
facts["g_changes_hide"] = {}
ok["g"] = True
for name, d in (("frozen", Display(hide_insignificant=True)),
                ("frozen_clean", Display(clean=True, hide_insignificant=True)),
                ("rolling", Display(hide_insignificant=True, changes_rolling=True))):
    idx = S.render(st, 1.0, 5.0, 400, 300, st.grid.y0, st.grid.y1, CHANGES, d)
    colours, counts = np.unique(lut[idx].reshape(-1, 3), axis=0, return_counts=True)
    common = colours[np.argmax(counts)]
    quieter = float(np.mean(picture(st, d, 1.0, 5.0, 400, CHANGES) <= -20.0))
    facts["g_changes_hide"][name] = {"most_common_rgb": common.tolist(), "share_at_or_below_-20dB": round(quieter, 3)}
    ok["g"] &= bool(np.array_equal(common, neutral)) and quieter < 0.05
facts["g_changes_hide"]["neutral_rgb"] = neutral.tolist()
# a level step (x10 louder 10-16 s): the rolling reference jumps from one 0.5 s step to the next, and a
# pixel column across a step boundary must still show faded noise as no change
x = noise(30.0, 9)
x[10 * FS:16 * FS] *= 10
_, st = S.analyse_recording(x, FS, VIEW)
for rs in (2.0, 5.0):
    img = picture(st, Display(hide_insignificant=True, changes_rolling=True, rolling_s=rs), 5.0, 25.0, 1600, CHANGES)
    off = int((np.nanmedian(np.abs(img), axis=0) > 3.0).sum())
    facts["g_changes_hide"][f"level_step_rolling_{rs:g}s_columns_off_3dB"] = off
    ok["g"] &= off == 0

# digital silence with both on is still drawn (darkest), not shown as "nothing recorded"
_, ss = S.analyse_recording(np.zeros(2 * FS, np.float32), FS, VIEW)
quiet = S.render(ss, 0.2, 1.8, 300, HEIGHT, ss.grid.y0, ss.grid.y1, ABSOLUTE,
                 Display(clean=True, hide_insignificant=True))
facts["silence_drawn"] = bool((quiet > 0).all())
ok["silence"] = facts["silence_drawn"]

# ---- Detail analysis (1024 rows) and a pooled store ----------------------------------------------------
x = noise(4.0, 5)
x += tone_amp(40.0) * np.sin(2 * np.pi * f_tone * np.arange(len(x)) / FS).astype(np.float32)
dview = ViewSettings(analysis=DETAIL)
_, sd_ = S.analyse_recording(x, FS, dview)
raw, cln = picture(sd_, RAW, 0.5, 3.5), picture(sd_, CLEAN, 0.5, 3.5)
bgr = rows_between(sd_, 3000, 8000)
tr = rows_between(sd_, f_tone - 30, f_tone + 30)
facts["detail"] = {"rows": sd_.rows, "noise_std_raw": round(float(np.nanstd(raw[bgr])), 2),
                   "noise_std_clean": round(float(np.nanstd(cln[bgr])), 2),
                   "tone_raw": round(float(np.median(np.nanmax(raw[tr], axis=0))), 2),
                   "tone_clean": round(float(np.median(np.nanmax(cln[tr], axis=0))), 2)}
ok["detail"] = (facts["detail"]["noise_std_raw"] >= 1.5 * facts["detail"]["noise_std_clean"]
                and abs(facts["detail"]["tone_raw"] - facts["detail"]["tone_clean"]) <= 1.0)

an = SpectrogramAnalyzer(FS, VIEW)
sp = S.ColumnStore(an, seconds=len(x) / FS + 2, base=1)                 # pooled in twos, as long recordings are
sp.write(*an.process(x))
sp.write(*an.flush())
sp.finish()
raw, cln = picture(sp, RAW, 0.5, 3.5), picture(sp, CLEAN, 0.5, 3.5)
bgr = rows_between(sp, 3000, 8000)
facts["pooled"] = {"pool": sp.pool, "noise_std_raw": round(float(np.nanstd(raw[bgr])), 2),
                   "noise_std_clean": round(float(np.nanstd(cln[bgr])), 2)}
ok["pooled"] = facts["pooled"]["noise_std_raw"] >= 1.5 * facts["pooled"]["noise_std_clean"]

# ---- the live newest edge: columns drawn as they arrive use only what exists ---------------------------
an = SpectrogramAnalyzer(FS, VIEW)
live = S.ColumnStore(an, seconds=10.0)
g = live.grid
ras_raw = S.Raster(live, HEIGHT, g.y0, g.y1, live.hop_s, ABSOLUTE, RAW)
ras_cln = S.Raster(live, HEIGHT, g.y0, g.y1, live.hop_s, ABSOLUTE, CLEAN)
x = noise(4.0, 6)
edge, t_raw, t_cln = [], [], []
for a in range(0, len(x), 1024):
    live.write(*an.process(x[a:a + 1024]))
    if live.newest_s < 0.5:
        continue
    t = live.newest_s - live.hop_s / 2                                     # the newest pixel column
    s0 = time.perf_counter()
    ras_raw.columns(t, 1)
    s1 = time.perf_counter()
    col = ras_cln.columns(t, 1)
    s2 = time.perf_counter()
    t_raw.append(s1 - s0)
    t_cln.append(s2 - s1)
    edge.append(col)
edge = np.concatenate(edge)
bgr = rows_between(live, 3000, 8000)
facts["live_edge"] = {"columns": len(edge), "finite": bool(np.isfinite(edge).all()),
                      "noise_std_newest": round(float(np.std(edge[:, bgr])), 2)}
ok["live_edge"] = bool(np.isfinite(edge).all())

# ---- (f) timings ---------------------------------------------------------------------------------------
x = noise(60.0, 7)
_, st = S.analyse_recording(x, FS, VIEW)
g = st.grid
displays = (("raw", RAW), ("clean", CLEAN), ("clean_hide", Display(clean=True, hide_insignificant=True)))
renders = {}
for span in (20.0, 60.0):                                              # the live span; a whole minute
    best = {name: [] for name, _ in displays}
    for _ in range(5):                                                 # interleaved: other load hits all alike
        for name, disp in displays:
            s0 = time.perf_counter()
            S.render(st, 0.0, span, 2560, HEIGHT, g.y0, g.y1, ABSOLUTE, disp)
            best[name].append(time.perf_counter() - s0)
    renders[f"{span:g}s"] = {name: round(min(v) * 1000, 1) for name, v in best.items()}
    renders[f"{span:g}s"]["clean_vs_raw"] = round(min(best["clean"]) / min(best["raw"]), 2)
facts["f_timings_ms"] = {
    "live_new_column_1400_rows": {"raw": round(H.median(t_raw) * 1000, 3), "clean": round(H.median(t_cln) * 1000, 3)},
    "full_render_2560x1400": renders,
    "store_rows": st.rows,
}
facts["runtime_s"] = round(time.perf_counter() - t_start, 1)
facts["ok"] = ok
H.report("clean_view", all(ok.values()), **facts)
