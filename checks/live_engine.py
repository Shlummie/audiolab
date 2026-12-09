"""The live analysis step and picture (live_engine.py, live_picture.py) driven by hand, without a window:
(a) after an analysis change with 200 s of history the whole visible picture is drawn again within 2 s
    (the engine's cadence, 1600 px for 20 s), re-analysis off screen costs the picture nothing (each
    update computes only the new columns), and the picture matches one drawn from scratch; also with
    Clean, and in rolling Changes;
(b) while scrolling, the newest columns never show at the left edge (pixels and position change together);
(c) a sink whose write fails is dropped and listed in `failed_sinks`: the analysis, the published frame
    and the other sinks carry on;
(d) an input with no timeline (the view can't be analysed at its rate) is still drained.
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import numpy as np

from audiolab.display import Display
from audiolab.dsp import ABSOLUTE, CHANGES, ViewSettings
from audiolab.live_engine import BACKFILL_EVERY_S, PICTURE_EVERY_S, LiveEngine
from audiolab.live_picture import Geometry, LivePicture
from audiolab.live_window import Timeline

FS = 48000
WIDTH, HEIGHT, SPAN = 1600, 300, 20.0
LUT = np.arange(256, dtype=np.uint32)
WHOLE_WITHIN_S = 2.0
rng = np.random.default_rng(0)
failures, facts = [], {}
t_start = time.perf_counter()


def noise(seconds, level=0.01):
    return (rng.standard_normal(int(round(seconds * FS))) * level).astype(np.float32)


def history(seconds, level=0.01):
    tl = Timeline(FS, ViewSettings())
    for _ in range(int(seconds)):
        tl.feed(noise(1.0, level))
    return tl


def geometry(tl, mode, display):
    g = tl.analyzer.grid
    return Geometry(WIDTH, HEIGHT, g.y0, g.y1, SPAN, mode, display)


def from_scratch(store, geom, now):
    pic = LivePicture()
    pic.update(store, geom, LUT, ("k",), now)
    while not pic.complete:
        pic.update(store, geom, LUT, ("k",), now)
    return pic


def scratch_diff(pic, tl, geom, newest_cut):
    """How the picture's columns older than `newest_cut` differ from a picture drawn from scratch now."""
    fresh = from_scratch(tl.store, geom, pic.now)
    q = np.arange(pic.q_end - WIDTH, newest_cut) % pic.cols
    d = np.abs(pic.idx[:, q].astype(int) - fresh.idx[:, q].astype(int))
    return {"max_index_diff": int(d.max()), "share_differing": float((d > 0).mean())}


def matches(diff, exact):
    """Raw pictures are deterministic: identical. Clean's sums round a little differently with where its
    chunks of columns start (~1 ulp: one colour index on a rare pixel); stale pixels differ over whole
    rows or columns."""
    if diff is None:
        return False
    if exact:
        return diff["max_index_diff"] == 0
    return diff["max_index_diff"] <= 1 and diff["share_differing"] < 1e-4


# ---- (a) re-analysed history ---------------------------------------------------------------------------
def reanalyse(seconds, mode, display, run_s):
    """200 s (or `seconds`) of noise, a new analysis (fmax 15 kHz), then the engine's cadence: the picture
    every PICTURE_EVERY_S, a backfill chunk per BACKFILL_EVERY_S. Returns facts."""
    tl = history(seconds)
    tl.set_view(replace(tl.view, fmax=15000.0))
    pic = LivePicture()
    work = [0]                                  # columns computed by the current update
    write = pic._write

    def counted(a, b, *rest):
        work[0] += b - a
        write(a, b, *rest)

    pic._write = counted
    far = SPAN + 1.0 + (display.rolling_s + 0.5 if mode == CHANGES and display.changes_rolling else 0.0)
    t, last_bf, whole_at, q_set, offscreen, same_whole = 0.0, -1.0, None, None, [], None
    while t < run_s:
        tl.feed(noise(PICTURE_EVERY_S))
        away = tl.filling and tl.filled_from_s < tl.store.newest_s - far      # this chunk lands off screen
        if tl.filling:
            shown = tl.filled_from_s > tl.store.newest_s - SPAN
            if t - last_bf >= BACKFILL_EVERY_S[0 if shown else 1] - 1e-9:
                tl.backfill()
                last_bf = t
        geom = geometry(tl, mode, display)
        work[0] = 0
        pic.update(tl.store, geom, LUT, ("k",), tl.store.newest_s)
        q_set = pic.q_end if q_set is None else q_set
        if away:
            offscreen.append(work[0])
        if whole_at is None and pic.complete and (pic.idx.max(axis=0) > 0).all():
            whole_at = t
            same_whole = scratch_diff(pic, tl, geom, q_set - 6)
        t += PICTURE_EVERY_S
    return {"whole_picture_at_s": None if whole_at is None else round(whole_at, 2),
            "scratch_diff_then": same_whole,
            "scratch_diff_at_end": scratch_diff(pic, tl, geom, q_set - 6),
            "still_filling_at_end": tl.filling,
            "columns_per_update_offscreen_max": max(offscreen) if offscreen else None,
            "updates_offscreen": len(offscreen)}


cases = {"raw_200s": (200, ABSOLUTE, Display(), 4.0),
         "clean_60s": (60, ABSOLUTE, Display(clean=True), 5.0),
         "rolling_changes_60s": (60, CHANGES, Display(changes_rolling=True), 5.0)}
for name, (seconds, mode, display, run_s) in cases.items():
    f = facts[f"a_{name}"] = reanalyse(seconds, mode, display, run_s)
    if f["whole_picture_at_s"] is None or f["whole_picture_at_s"] > WHOLE_WITHIN_S:
        failures.append(f"{name}: whole picture drawn at {f['whole_picture_at_s']} s (want <= {WHOLE_WITHIN_S})")
    exact = not display.clean
    if not (matches(f["scratch_diff_then"], exact) and matches(f["scratch_diff_at_end"], exact)):
        failures.append(f"{name}: picture differs from one drawn from scratch")
    if f["updates_offscreen"] and f["columns_per_update_offscreen_max"] > 3:
        failures.append(f"{name}: off-screen re-analysis recomputed "
                        f"{f['columns_per_update_offscreen_max']} columns in one update")
if not facts["a_raw_200s"]["updates_offscreen"]:
    failures.append("raw_200s: never saw re-analysis off screen")


# ---- (b) the newest columns never show at the left edge -------------------------------------------------
class WatchedLock:
    """The picture's lock: at each release, what a paint could see at the left edge (slot q_end % width)."""

    def __init__(self, pic):
        self.pic, self.lock, self.left = pic, pic.lock, []

    def __enter__(self):
        self.lock.acquire()

    def __exit__(self, *exc):
        p = self.pic
        if p.idx is not None:
            self.left.append(int(p.idx[:, p.q_end % p.cols].max()))
        self.lock.release()


tl = history(25, level=0.0)                     # 25 s of digital silence (darkest index), then loud noise
geom = geometry(tl, ABSOLUTE, Display())
pic = from_scratch(tl.store, geom, tl.store.newest_s)
quiet = int(pic.idx.max())
watch = WatchedLock(pic)
pic.lock = watch
for _ in range(60):
    tl.feed(noise(PICTURE_EVERY_S, 0.1))
    pic.update(tl.store, geom, LUT, ("k",), tl.store.newest_s)
loud_left = sum(v > quiet for v in watch.left)
facts["b_left_edge"] = {"silence_index": quiet, "releases": len(watch.left), "loud_at_left_edge": loud_left,
                        "newest_index": int(pic.idx[:, (pic.q_end - 1) % pic.cols].max())}
if loud_left:
    failures.append(f"newest columns showed at the left edge {loud_left} times")


# ---- (c) a failing sink ---------------------------------------------------------------------------------
class Mic:
    """Stands in for LiveInput: `blocks` blocks of 20 ms queued."""

    def __init__(self, blocks):
        self.blocks = blocks

    def read(self):
        if not self.blocks:
            return np.zeros(0, np.float32)
        self.blocks -= 1
        return noise(0.02)


class Good:
    n = 0

    def write(self, x):
        self.n += len(x)


class Broken:
    def write(self, x):
        raise OSError("Error writing file: disk full")


eng = LiveEngine()                              # its thread is not started: steps run by hand
eng.input, eng.timeline = Mic(20), Timeline(FS, ViewSettings())
broken, before, after = Broken(), Good(), Good()
eng.sinks[:] = [before, broken, after]
raised = 0
for _ in range(20):
    try:
        eng._step()
    except Exception:
        raised += 1
    eng._last = dict.fromkeys(eng._last, -1e9)  # every step may publish
failed = getattr(eng, "failed_sinks", [])
facts["c_failing_sink"] = {"steps_raising": raised, "frame_published": eng.frame is not None,
                           "samples_before": before.n, "samples_after": after.n,
                           "sinks_left": len(eng.sinks), "failed": [m for _, m in failed]}
if raised or eng.frame is None:
    failures.append(f"failing sink: {raised} steps raised, frame published {eng.frame is not None}")
if before.n != 20 * 960 or after.n != 20 * 960:
    failures.append(f"failing sink: other sinks got {before.n} and {after.n} samples of {20 * 960}")
if eng.sinks != [before, after] or [s for s, _ in failed] != [broken] or "disk full" not in failed[0][1]:
    failures.append("failing sink: not dropped and listed with its error")


# ---- (d) no timeline: the input is still drained ----------------------------------------------------------
eng = LiveEngine()
eng.input = mic = Mic(100)
for _ in range(200):
    eng._step()
facts["d_no_timeline_blocks_left"] = mic.blocks
if mic.blocks:
    failures.append(f"no timeline: {mic.blocks} of 100 blocks left unread")

facts["runtime_s"] = round(time.perf_counter() - t_start, 1)
H.report("live_engine", not failures, failures=failures, **facts)
