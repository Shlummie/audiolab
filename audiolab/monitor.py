"""Room monitor: an always-on listener that learns what the room normally sounds like and logs what stands out.

Engine module (numpy, no Qt), shared by the app, the CLI and the MCP server. It keeps no audio by default: only
features (64 Mel bands once a second, FEATURE_RECORD), an event log and a small picture per event, all under
`folder()` (`paths.RECORDINGS / "monitor"`, resolved at call time).

Units: levels are dB/Hz re a full-scale sine (dsp's PSD scaling: power = |X|^2 * 4 / (rate * sum(w^2))); times
are Unix seconds (the `time.time()` clock), hours and days local time; frequencies Hz.

The background is the BACKGROUND_PCT percentile of the last BACKGROUND_S one-second means on ROWS_HZ (1/24
octave, 40 Hz-20 kHz). An event stands EVENT_DB above it across a band (BAND_EDGES_HZ) for EVENT_MIN_S; shorter
gaps than EVENT_GAP_S merge. A steady source is a line LINE_DB above the median within +-1/3 octave for most of
10 minutes; its rows are left out of event detection. Groups gather events by Mel shape and duration. The
hourly normal is the background learned for each hour of the day, across days.
"""


from __future__ import annotations

import datetime as dt
import json
import math
import os
import queue
import struct
import threading
import time
import zlib
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import paths
from .dsp import RowAverage

# ---- fixed analysis grid -------------------------------------------------------------------------

FRAME_S = 0.025                         # analysis hop: one spectrum every 25 ms
WINDOW_S = 0.085                        # analysis window (rounded to a power of two at the mic rate)
LINE_WINDOW_S = 0.34                    # the line finder's longer window (Welch over each second)
ROWS_PER_OCTAVE = 24
ROWS_HZ = 40.0 * 2.0 ** (np.arange(int(ROWS_PER_OCTAVE * math.log2(20000.0 / 40.0)) + 1) / ROWS_PER_OCTAVE)
ROW_EDGES_HZ = np.concatenate(([ROWS_HZ[0] * 2 ** (-0.5 / ROWS_PER_OCTAVE)], ROWS_HZ * 2 ** (0.5 / ROWS_PER_OCTAVE)))
NROWS = len(ROWS_HZ)
FLOOR_DB = -200.0                       # "no sound" (and rows above the input's Nyquist)

BACKGROUND_S = 120                      # the background: ...
BACKGROUND_PCT = 20                     # ...this percentile of the last BACKGROUND_S one-second means
BACKGROUND_MIN_S = 10                   # seconds heard before there is a background
EVENT_DB = 10.0                         # an event stands this far above the background...
EVENT_MIN_S = 0.05                      # ...in a band for at least this long
EVENT_GAP_S = 0.5                       # shorter gaps are merged
EVENT_MAX_FRAMES = 2400                 # frames kept per event for its picture and features (60 s)
PRE_FRAMES = 10                         # frames before an event in its picture
LINE_DB = 10.0                          # a line stands this far above the median of the pitches around it
LINE_SPAN_OCT = 1 / 3                   # ...within +-1/3 octave
LINE_WINDOW_MIN = 600                   # "most of the last 10 minutes"...
LINE_CONFIRM = 300                      # ...= present this many of those seconds
LINE_RUN_GAP_S = 10                     # a gap this long starts a new run (first_seen)
LINE_CANDIDATE_GAP_S = 20               # an unconfirmed line is forgotten after this long away
LINE_GONE_S = 30                        # a confirmed line has disappeared after this long away
LINE_STEADY_S = 10                      # a line heard this long (80% of seconds) no longer counts toward events
NORMAL_MEMORY_MIN = 600                 # hourly normals: an average over about this many minutes (10 days)
NORMAL_MIN_MINUTES = 5                  # an hour needs this many minutes before it counts as learned
GROUP_DIST_DB = 8.0                     # events closer than this (Mel shape RMS dB + duration) are one group
MAX_GROUPS = 300
SPEECH_LABELS = ("Speech", "Conversation", "Narration, monologue", "Male speech, man speaking",
                 "Female speech, woman speaking", "Child speech, kid speaking", "Babbling", "Whispering")
FEATURE_DB0, FEATURE_STEP = -170.0, 0.6         # features: uint8 = (dB/Hz - FEATURE_DB0) / FEATURE_STEP
FEATURE_RECORD = np.dtype([("t", "<u4"), ("mel", "u1", 64)])    # one per second: Unix second + 64 Mel bands
PICTURE_BANDS, PICTURE_COLUMNS, PICTURE_MAX_BYTES = 32, 64, 2048
CLIP_PAD_S, CLIP_MAX_S, AUDIO_RING_S = 0.25, 30.0, 40.0
NAME_QUEUE = 50                         # events waiting to be named; more are logged unnamed
DRAIN_S = 0.25                          # the monitor's thread analyses what the sink queued this often
RHYTHM_BANDS = 16                       # rhythm view: 16 groups of 4 Mel bands...
RHYTHM_FRAMES = 2400                    # ...analysed every minute (60 s of frame loudness)
RHYTHM_SEGMENT = 400                    # Welch segments of 10 s (0.1 Hz resolution)


def _mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)


def _unmel(m):
    return 700.0 * (10.0 ** (np.asarray(m, float) / 2595.0) - 1.0)


_MEL_POINTS = _unmel(np.linspace(_mel(ROWS_HZ[0]), _mel(ROWS_HZ[-1]), 66))
MEL_HZ = _MEL_POINTS[1:-1]


def _band_edges() -> np.ndarray:
    top = float(ROW_EDGES_HZ[-1])
    e = [float(ROW_EDGES_HZ[0])]
    while e[-1] < top:
        e.append(min(max(e[-1] * 2 ** (1 / 3), e[-1] + 100.0), top))
    if len(e) > 2 and e[-1] / e[-2] < 2 ** (1 / 6):         # a sliver at the top joins the band below
        e.pop(-2)
    return np.array(e)


BAND_EDGES_HZ = _band_edges()
_ROW_WIDTH = np.diff(ROW_EDGES_HZ)


def _weights(lo: float, hi: float) -> np.ndarray:
    """(NROWS,) weights averaging power per Hz over the rows whose centres lie in [lo, hi)."""
    w = np.where((ROWS_HZ >= lo) & (ROWS_HZ < hi), _ROW_WIDTH, 0.0)
    return (w / max(w.sum(), 1e-12)).astype(np.float32)


_W_BANDS = np.stack([_weights(a, b) for a, b in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:])], axis=1)
_W_MEL = np.zeros((NROWS, 64), np.float32)
for _k in range(64):
    _a, _c, _b = _MEL_POINTS[_k:_k + 3]
    _tri = np.clip(np.minimum((ROWS_HZ - _a) / (_c - _a), (_b - ROWS_HZ) / (_b - _c)), 0.0, None) * _ROW_WIDTH
    _W_MEL[:, _k] = _tri / max(_tri.sum(), 1e-12)
_W_SPEECH = _weights(300.0, 3400.0)
_W_WIDE = _weights(100.0, 8000.0)
_VOICED = np.flatnonzero((ROWS_HZ >= 200.0) & (ROWS_HZ < 2000.0))
_LINE_HALF = round(LINE_SPAN_OCT * ROWS_PER_OCTAVE)
_LINE_NEIGHBOURS = np.r_[0:_LINE_HALF - 1, _LINE_HALF + 2:2 * _LINE_HALF + 1]   # +-1/3 octave without the line's skirt
_MOD_EDGES = np.geomspace(0.1, 20.0, 49)
MOD_HZ = np.sqrt(_MOD_EDGES[:-1] * _MOD_EDGES[1:])          # rhythm view: loudness-change rates (Hz)
_MOD_MAP = RowAverage(np.fft.rfftfreq(RHYTHM_SEGMENT, FRAME_S), _MOD_EDGES)
_RHYTHM_EDGES_HZ = np.array([[_MEL_POINTS[4 * k], _MEL_POINTS[4 * k + 5]] for k in range(RHYTHM_BANDS)])


def _db(p):
    return 10.0 * np.log10(np.maximum(p, 1e-20))


def _pw(db):
    return 10.0 ** (np.asarray(db, np.float32) / np.float32(10.0))


def _without_rows(p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Power frames (n, NROWS) with the masked rows replaced by the mean of the nearest unmasked rows below and
    above (so a steady line drops out but a broadband sound over it stays)."""
    keep, gone = np.flatnonzero(~mask), np.flatnonzero(mask)
    pos = np.searchsorted(keep, gone)
    left, right = keep[np.clip(pos - 1, 0, len(keep) - 1)], keep[np.clip(pos, 0, len(keep) - 1)]
    out = p.copy()
    out[:, gone] = 0.5 * (p[:, left] + p[:, right])
    return out


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t).isoformat(timespec="milliseconds")


def _day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


def _nan_unheard(level: np.ndarray) -> np.ndarray:
    out = np.asarray(level, np.float32).copy()
    out[~(out > FLOOR_DB + 1.0)] = np.nan
    return out


def folder() -> Path:
    """Where the monitor keeps everything (resolved at call time, so paths.RECORDINGS can be redirected)."""
    return paths.RECORDINGS / "monitor"


# ---- public records -------------------------------------------------------------------------------

@dataclass
class Event:
    id: str
    start: float
    end: float
    f_lo_hz: float
    f_hi_hz: float
    peak_hz: float
    peak_db: float                      # loudest band level during the event (dB/Hz)
    above_db: float                     # how far that stood above the background (dB)
    speech: bool = False
    names: list | None = None           # [(label, probability)] from the sound model, None = not named
    group: int | None = None
    group_name: str = ""
    picture: str | None = None          # relative to folder()
    clip: str | None = None
    profile: list = field(default_factory=list, repr=False)   # 64 Mel bands, dB re the loudest (the embedding)

    @property
    def duration_s(self) -> float:
        return self.end - self.start

    def to_dict(self, profile: bool = False) -> dict:
        d = asdict(self)
        if not profile:
            d.pop("profile")
        d["names"] = None if self.names is None else [[n, round(float(p), 2)] for n, p in self.names]
        for k in ("start", "end"):
            d[k] = round(d[k], 3)
        for k in ("f_lo_hz", "f_hi_hz", "peak_hz", "peak_db", "above_db"):
            d[k] = round(float(d[k]), 1)
        d.update(duration_s=round(self.duration_s, 3), start_iso=_iso(self.start), end_iso=_iso(self.end))
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Event:
        names = d.get("names")
        return cls(d["id"], float(d["start"]), float(d["end"]), float(d["f_lo_hz"]), float(d["f_hi_hz"]),
                   float(d["peak_hz"]), float(d["peak_db"]), float(d["above_db"]), bool(d.get("speech")),
                   None if names is None else [(str(n), float(p)) for n, p in names], d.get("group"),
                   d.get("group_name", ""), d.get("picture"), d.get("clip"), list(d.get("profile") or []))


@dataclass
class SteadySource:
    freq_hz: float
    level_db: float                     # dB/Hz of the line's peak
    first_seen: float
    last_seen: float
    present: bool = True

    def to_dict(self) -> dict:
        return {"freq_hz": round(self.freq_hz, 1), "level_db": round(self.level_db, 1),
                "first_seen": round(self.first_seen, 1), "last_seen": round(self.last_seen, 1),
                "first_seen_iso": _iso(self.first_seen), "last_seen_iso": _iso(self.last_seen),
                "present": self.present}


@dataclass
class LineChange:
    kind: str                           # "appeared" | "disappeared"
    time: float                         # first_seen / last_seen
    freq_hz: float
    level_db: float

    def to_dict(self) -> dict:
        return {"kind": self.kind, "time": round(self.time, 1), "time_iso": _iso(self.time),
                "freq_hz": round(self.freq_hz, 1), "level_db": round(self.level_db, 1)}


@dataclass
class Group:
    """Events that look alike; `text` reads like 'unknown click ×37, about every 4 min'."""

    id: int
    name: str
    count: int
    typical_interval_s: float | None
    text: str
    f_lo_hz: float
    f_hi_hz: float
    mean_duration_s: float
    last: float

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("f_lo_hz", "f_hi_hz"):
            d[k] = round(d[k], 1)
        d["mean_duration_s"] = round(d["mean_duration_s"], 3)
        d["last"] = round(d["last"], 1)
        if d["typical_interval_s"] is not None:
            d["typical_interval_s"] = round(d["typical_interval_s"], 1)
        return d


def _every(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 90 * 60:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


class _Grouper:
    """Online grouping of events by their Mel shape (dB re the loudest band) and log duration. Speech
    events form one group of their own. Deterministic: the same events in the same order give the same
    groups (the summary regroups the log with it)."""

    def __init__(self):
        self.prof = np.zeros((MAX_GROUPS, 64), np.float32)
        self.dur = np.zeros(MAX_GROUPS, np.float32)
        self.info: list[dict] = []

    def _new(self, name_kind: str, speech: bool) -> int:
        self.info.append({"kind": name_kind, "speech": speech, "count": 0, "starts": deque(maxlen=64),
                          "names": Counter(), "lo": 0.0, "hi": 0.0, "dur": 0.0, "last": 0.0})
        return len(self.info) - 1

    def add(self, ev: Event) -> int:
        d = math.log2(max(ev.duration_s, FRAME_S))
        if ev.speech:
            gid = next((i for i, g in enumerate(self.info) if g["speech"]), None)
            if gid is None:
                gid = self._new("speech", True)
        else:
            p = np.asarray(ev.profile, np.float32) if len(ev.profile) == 64 else np.zeros(64, np.float32)
            n = len(self.info)
            gid = None
            if n:
                dist = np.sqrt(np.mean((self.prof[:n] - p) ** 2, axis=1)) + 4.0 * np.abs(self.dur[:n] - d)
                dist[[g["speech"] for g in self.info]] = np.inf
                best = int(np.argmin(dist))
                if dist[best] < GROUP_DIST_DB or (n >= MAX_GROUPS and np.isfinite(dist[best])):
                    gid = best
            if gid is None and len(self.info) < MAX_GROUPS:
                gid = self._new("", False)
                self.prof[gid], self.dur[gid] = p, d
            elif gid is None:
                gid = 0
            w = 1.0 / min(self.info[gid]["count"] + 1, 50)
            self.prof[gid] += w * (p - self.prof[gid])
            self.dur[gid] += w * (d - self.dur[gid])
        g = self.info[gid]
        g["count"] += 1
        w = 1.0 / g["count"]
        g["lo"] += w * (math.log2(max(ev.f_lo_hz, 1.0)) - g["lo"])
        g["hi"] += w * (math.log2(max(ev.f_hi_hz, 1.0)) - g["hi"])
        g["dur"] += w * (ev.duration_s - g["dur"])
        g["starts"].append(ev.start)
        g["last"] = max(g["last"], ev.end)
        if ev.names:
            g["names"][ev.names[0][0]] += 1
        ev.group, ev.group_name = gid, self.name(gid)
        return gid

    def name(self, gid: int) -> str:
        g = self.info[gid]
        if g["speech"]:
            return "speech"
        if g["names"]:
            return g["names"].most_common(1)[0][0]
        lo, hi = 2 ** g["lo"], 2 ** g["hi"]
        if hi / max(lo, 1.0) < 1.3:
            kind = "beep" if g["dur"] < 1.0 else "tone"
        else:
            short = "thump" if hi < 500.0 else "click"
            kind = short if g["dur"] < 0.3 else ("sound" if g["dur"] < 3.0 else "long sound")
        return f"unknown {kind}"

    def groups(self) -> list[Group]:
        out = []
        for gid, g in enumerate(self.info):
            starts = sorted(g["starts"])
            interval = float(np.median(np.diff(starts))) if len(starts) >= 3 else None
            name = self.name(gid)
            text = f"{name} \u00d7{g['count']}" + (f", about every {_every(interval)}" if interval else "")
            out.append(Group(gid, name, g["count"], interval, text, 2 ** g["lo"], 2 ** g["hi"], g["dur"], g["last"]))
        out.sort(key=lambda gr: -gr.count)
        return out


# ---- the line finder ------------------------------------------------------------------------------

class _Track:
    __slots__ = ("row", "freq", "level", "first", "run_start", "run_n", "last", "seen", "absent", "confirmed",
                 "present")

    def __init__(self, row: float, freq: float, level: float, t: float, n: int):
        self.row, self.freq, self.level = row, freq, level
        self.first = self.run_start = self.last = t
        self.run_n = n                                       # processed-second number the current run began
        self.seen: deque = deque([n], maxlen=LINE_WINDOW_MIN)    # processed-second numbers it was present in
        self.absent = 0
        self.confirmed = False
        self.present = True


def line_rows(peaks_db: np.ndarray) -> list[tuple[int, float, float]]:
    """Lines in one second's spectrum: (row, refined row position, level dB/Hz) for every local peak
    standing LINE_DB above the median of the rows within +-1/3 octave (its own skirt left out). Only the rows
    the input can reach count (above 0.45 x rate they read FLOOR_DB, which would make the top rows look like
    lines)."""
    p = np.asarray(peaks_db, np.float32)
    heard = np.flatnonzero(p > FLOOR_DB + 1.0)
    if not len(heard):
        return []
    p = p[:heard[-1] + 1]
    win = sliding_window_view(np.pad(p, _LINE_HALF, mode="edge"), 2 * _LINE_HALF + 1)
    contrast = p - np.median(win[:, _LINE_NEIGHBOURS], axis=1)
    left, right = np.r_[np.inf, p[:-1]], np.r_[p[1:], -np.inf]
    rows = np.flatnonzero((contrast >= LINE_DB) & (p >= left) & (p > right) & (p > FLOOR_DB + 20.0))
    out = []
    for r in rows:
        if 0 < r < len(p) - 1:
            a, b, c = float(p[r - 1]), float(p[r]), float(p[r + 1])
            den = a - 2 * b + c
            d = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0
        else:
            d = 0.0
        out.append((int(r), r + d, float(p[r])))
    return out


class _Lines:
    def __init__(self):
        self.tracks: list[_Track] = []
        self.gone: deque = deque(maxlen=200)          # SteadySource of lines that disappeared
        self.n = 0
        self.mask: np.ndarray | None = None           # rows of steady lines (left out of event detection)

    def step(self, t: float, peaks_db: np.ndarray) -> list[LineChange]:
        self.n += 1
        found = line_rows(peaks_db)
        free = list(found)
        changes: list[LineChange] = []
        for tr in sorted(self.tracks, key=lambda x: (not x.confirmed, -len(x.seen))):
            match = min((f for f in free if abs(f[0] - tr.row) <= 1.0), key=lambda f: abs(f[1] - tr.row), default=None)
            if match is None:
                tr.absent += 1
                tr.present = False
                continue
            free.remove(match)
            if tr.absent > LINE_RUN_GAP_S:
                tr.run_start, tr.run_n = t, self.n
            tr.absent, tr.present, tr.last = 0, True, t
            tr.seen.append(self.n)
            tr.row += 0.2 * (match[1] - tr.row)
            tr.level += 0.1 * (match[2] - tr.level)
        for r, pos, level in free:
            self.tracks.append(_Track(float(pos), 0.0, level, t, self.n))
        keep = []
        for tr in self.tracks:
            tr.freq = float(40.0 * 2 ** (tr.row / ROWS_PER_OCTAVE))
            if not tr.confirmed:
                if tr.absent > LINE_CANDIDATE_GAP_S:
                    continue
                if len(tr.seen) - bisect_right(tr.seen, self.n - LINE_WINDOW_MIN) >= LINE_CONFIRM:   # seen ascends
                    tr.confirmed, tr.first = True, tr.run_start
                    changes.append(LineChange("appeared", tr.first, tr.freq, tr.level))
            elif tr.absent >= LINE_GONE_S:
                changes.append(LineChange("disappeared", tr.last, tr.freq, tr.level))
                self.gone.append(SteadySource(tr.freq, tr.level, tr.first, tr.last, False))
                continue
            keep.append(tr)
        if len(keep) > 400:                            # bounded: drop the weakest unconfirmed candidates
            keep.sort(key=lambda x: (not x.confirmed, -len(x.seen)))
            keep = keep[:400]
        self.tracks = keep
        steady = [int(round(tr.row)) for tr in keep if tr.absent <= 2 and self.n - tr.run_n >= LINE_STEADY_S
                  and len(tr.seen) - bisect_left(tr.seen, tr.run_n) >= 0.8 * (self.n - tr.run_n + 1)]
        if steady:
            mask = np.zeros(NROWS, bool)
            for r in steady:
                mask[max(0, r - 1):r + 2] = True
            self.mask = mask if not mask.all() else None
        else:
            self.mask = None
        return changes

    def sources(self) -> list[SteadySource]:
        return [SteadySource(tr.freq, tr.level, tr.first, tr.last, tr.absent == 0) for tr in self.tracks
                if tr.confirmed]


# ---- small files ---------------------------------------------------------------------------------

def _png_gray(img: np.ndarray) -> bytes:
    """A grayscale PNG (row 0 at the top), written with zlib only."""
    img = np.ascontiguousarray(img, np.uint8)
    h, w = img.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + row.tobytes() for row in img)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _picture(mel_db: np.ndarray, bg_mel_db: np.ndarray) -> bytes:
    """A coarse picture of an event: time across, 32 Mel bands up (high pitches at the top), black = the
    background, white = 50 dB above it. At most ~2 KB."""
    m = np.asarray(mel_db, np.float32) - np.asarray(bg_mel_db, np.float32)[None, :]
    m = m.reshape(len(m), PICTURE_BANDS, 64 // PICTURE_BANDS).max(axis=2)
    width = PICTURE_COLUMNS
    while True:
        cols = min(len(m), width)
        edges = np.linspace(0, len(m), cols + 1).astype(int)
        pooled = np.maximum.reduceat(m, edges[:-1], axis=0) if len(m) else np.zeros((1, PICTURE_BANDS))
        img = np.clip(pooled.T[::-1] * (255.0 / 50.0), 0, 255).astype(np.uint8)
        data = _png_gray(img)
        if len(data) <= PICTURE_MAX_BYTES or width <= 8:
            return data
        width //= 2


class _AudioRing:
    """The last few seconds of raw audio by absolute sample number (only while naming or clips need it)."""

    def __init__(self, capacity: int):
        self.buf = np.zeros(capacity, np.float32)
        self.end = 0                                   # absolute number of the next sample

    def write(self, x: np.ndarray) -> None:
        cap = len(self.buf)
        x = x[-cap:]
        i = self.end % cap
        k = min(len(x), cap - i)
        self.buf[i:i + k] = x[:k]
        self.buf[:len(x) - k] = x[k:]
        self.end += len(x)

    def get(self, n0: int, n1: int) -> np.ndarray:
        cap = len(self.buf)
        n0, n1 = max(n0, self.end - cap, 0), min(n1, self.end)
        if n1 <= n0:
            return np.zeros(0, np.float32)
        idx = np.arange(n0, n1) % cap
        return self.buf[idx].copy()


# ---- raw audio -> frames ---------------------------------------------------------------------------

class _Frames:
    """Raw mono audio at `rate` -> frame levels on ROWS_HZ every FRAME_S (dB/Hz, mean power per row) and,
    once per whole second, the line finder's spectrum (Welch over that second with a longer window, the
    highest bin in each row)."""

    def __init__(self, rate: int):
        self.rate = int(rate)
        self.nfft = 2 ** round(math.log2(WINDOW_S * rate))
        self.hop = max(1, round(FRAME_S * rate))
        self.window = np.hanning(self.nfft).astype(np.float32)
        self.scale = 4.0 / (rate * float(np.sum(self.window.astype(np.float64) ** 2)))
        freqs = np.fft.rfftfreq(self.nfft, 1.0 / rate)
        self.to_rows = RowAverage(freqs, ROW_EDGES_HZ)
        self.reach = ROWS_HZ <= 0.45 * rate
        self.lnfft = 2 ** round(math.log2(LINE_WINDOW_S * rate))
        self.lwindow = np.hanning(self.lnfft).astype(np.float32)
        self.lscale = 4.0 / (rate * float(np.sum(self.lwindow.astype(np.float64) ** 2)))
        lf = np.fft.rfftfreq(self.lnfft, 1.0 / rate)
        self.l_rows = RowAverage(lf, ROW_EDGES_HZ)
        row_of = np.searchsorted(ROW_EDGES_HZ, lf, side="right") - 1
        inside = np.flatnonzero((row_of >= 0) & (row_of < NROWS))
        self.l_bins = inside
        self.l_has, self.l_starts = np.unique(row_of[inside], return_index=True)
        self.hist = np.zeros(rate + self.lnfft + rate // 2, np.float32)   # the last ~1.8 s for the line finder
        self.hist_end = 0
        self.reset(0.0)

    def reset(self, t0: float) -> None:
        """Start a new stretch: sample 0 of what comes next is at Unix time t0."""
        self.t0, self.n = float(t0), 0                 # samples taken in this stretch
        self.buf = np.zeros(0, np.float32)
        self.buf_start = 0                             # stretch sample number of buf[0]
        self.hist[:] = 0.0
        self.hist_end = 0
        self.next_second = math.ceil(t0)               # the next whole second to make a line spectrum for

    def _rows(self, power_bins: np.ndarray, to_rows: RowAverage) -> np.ndarray:
        rows = _db(to_rows(power_bins))
        rows[..., ~self.reach] = FLOOR_DB
        return rows.astype(np.float32)

    def feed(self, x: np.ndarray) -> tuple[float, np.ndarray, dict]:
        """-> (time of the first new frame, frames (n, NROWS) dB/Hz, {second: line spectrum})."""
        x = np.asarray(x, np.float32).ravel()
        self.n += len(x)
        h = len(self.hist)
        if len(x) >= h:
            self.hist[:] = x[-h:]
        else:
            self.hist[:-len(x) or None] = self.hist[len(x):]
            self.hist[h - len(x):] = x
        self.hist_end = self.n
        self.buf = np.concatenate((self.buf, x))
        k = (len(self.buf) - self.nfft) // self.hop + 1 if len(self.buf) >= self.nfft else 0
        t_first = self.t0 + (self.buf_start + self.nfft / 2) / self.rate
        if k > 0:
            frames = sliding_window_view(self.buf, self.nfft)[::self.hop][:k] * self.window
            power = np.abs(np.fft.rfft(frames, axis=1)) ** 2 * self.scale
            rows = self._rows(power, self.to_rows)
            self.buf = self.buf[k * self.hop:]
            self.buf_start += k * self.hop
        else:
            rows = np.zeros((0, NROWS), np.float32)
        peaks = {}
        while self.t0 + self.n / self.rate >= self.next_second + 1:
            s = self.next_second
            a = round((s - self.t0) * self.rate)
            b = round((s + 1 - self.t0) * self.rate)
            lo = self.hist_end - len(self.hist)
            seg = self.hist[max(a, lo) - lo:b - lo] if b > lo else np.zeros(0, np.float32)
            if len(seg) >= self.lnfft:
                step = self.lnfft // 2
                segs = sliding_window_view(seg, self.lnfft)[::step] * self.lwindow
                p = np.mean(np.abs(np.fft.rfft(segs, axis=1)) ** 2, axis=0) * self.lscale
                rows_l = self.l_rows(p)
                binmax = np.maximum.reduceat(p[self.l_bins], self.l_starts)
                rows_l[self.l_has] = np.maximum(rows_l[self.l_has], binmax)
                peak = _db(rows_l).astype(np.float32)
                peak[~self.reach] = FLOOR_DB
                peaks[s] = peak
            self.next_second += 1
        return t_first, rows, peaks


# ---- the monitor ----------------------------------------------------------------------------------

class MonitorSink:
    """What the live engine writes to: raw mono float32 at `rate`. `write` only appends (cheap, and doesn't wake
    the monitor's thread: it drains what arrived every DRAIN_S, in one go)."""

    def __init__(self, monitor: Monitor, rate: int):
        self.monitor, self.rate = monitor, int(rate)

    def write(self, x) -> None:
        m = self.monitor
        if m._paused or m._closed:
            return
        x = np.asarray(x, np.float32)
        if x.ndim > 1:
            x = x[:, 0]
        if len(m._inbox) > 4000:                      # the analysis fell far behind: drop the oldest
            m._inbox.popleft()
        m._inbox.append((self.rate, time.time(), x.copy()))


class _Open:
    """An event being heard."""

    def __init__(self, t: float, pre_mel: list):
        self.start = self.last_active = t
        self.frames: list[np.ndarray] = []             # rows dB per frame from the start
        self.times: list[float] = []
        self.active: list[bool] = []
        self.pre_mel = pre_mel
        self.peak_db = FLOOR_DB
        self.above_db = 0.0
        self.n_active_at_last = 0
        self.extra = 0                                 # frames after EVENT_MAX_FRAMES (not kept)


class Monitor:
    """The always-on room monitor, fed through `sink` (the live engine) or `feed_audio` / `feed_frames`.

    keep_clips: save a clip of each event (not speech while dont_save_speech) until the clip folders reach
    clip_cap_mb; nothing is ever deleted automatically. dont_save_speech: speech events get no picture or clip
    (the monitor only, never Record). name_sounds: name events with the sound model (sounds.py) on a background
    thread when the model is available."""

    def __init__(self, rate: int = 48000, *, keep_clips: bool = False, dont_save_speech: bool = True,
                 name_sounds: bool = True, clip_cap_mb: float = 500.0, folder: Path | None = None):
        self.keep_clips = bool(keep_clips)
        self.dont_save_speech = bool(dont_save_speech)
        self.name_sounds = bool(name_sounds)
        self.clip_cap_mb = float(clip_cap_mb)
        self.root = Path(folder) if folder is not None else globals()["folder"]()
        self._lock = threading.RLock()                 # analysis state
        self._io = threading.RLock()                   # files
        self._inbox: deque = deque()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._paused = False
        self._closed = False
        self._thread: threading.Thread | None = None
        self._namer: threading.Thread | None = None
        self._names: queue.Queue = queue.Queue(maxsize=NAME_QUEUE)
        self.error = ""
        self._sink = MonitorSink(self, rate)
        self._frames: _Frames | None = None
        self._ring: _AudioRing | None = None
        self._clock_n = 0                              # samples fed in the raw path (for the audio ring)
        # detection state
        self._sec: int | None = None                   # the second whose frames are being gathered
        self._sec_frames: list[np.ndarray] = []
        self._sec_times: list[float] = []
        self._pending_peaks: dict[int, np.ndarray] = {}
        self._ring_rows = np.zeros((BACKGROUND_S, NROWS), np.float32)
        self._ring_bands = np.zeros((BACKGROUND_S, len(BAND_EDGES_HZ) - 1), np.float32)
        self._ring_i = self._ring_n = 0
        self._bg_rows: np.ndarray | None = None
        self._bg_bands: np.ndarray | None = None
        self._bg_mel: np.ndarray | None = None
        self._relearn = False                          # pause()/relearn(): the next stretch learns the room afresh
        self._open: _Open | None = None
        self._pre: deque = deque(maxlen=PRE_FRAMES)
        self._lines = _Lines()
        self._grouper = _Grouper()
        self._events: deque = deque(maxlen=500)
        self._new: deque = deque(maxlen=2000)
        self._ids: Counter = Counter()
        self._minute: int | None = None
        self._minute_seconds = 0
        self._last_save = None
        self._rhythm_env = np.zeros((RHYTHM_FRAMES, RHYTHM_BANDS), np.float32)
        self._rhythm_n = 0
        self._rhythm: dict = {}                        # day -> {"sum": (24, B, M), "count": (24,)}
        self._normals = _load_normals(self.root)
        self._feat_file = None
        self._feat_day = ""
        today = _day(time.time())
        sizes, pictures = _day_sizes(self.root / today)
        self._stats = Counter({(today, k): v for k, v in sizes.items()})   # bytes per day/kind (today's from disk)
        self._stats[(today, "picture_count")] = pictures
        self._counts = _day_counts(self.root, today)   # events and speech per day (today's from its log)
        self._clip_bytes: int | None = None            # all clip folders; counted when Keep clips first needs it
        self._old_steady = _load_steady(self.root)     # earlier sessions' steady sources (kept in steady.json)
        self._clips_full = False
        self._named_ok: bool | None = None

    # ---- control ----------------------------------------------------------------------------------
    @property
    def sink(self) -> MonitorSink:
        return self._sink

    def sink_for(self, rate: int) -> MonitorSink:
        """The sink for a (new) input rate; the old sink stops being read."""
        if int(rate) != self._sink.rate:
            self._sink = MonitorSink(self, rate)
        return self._sink

    @property
    def paused(self) -> bool:
        return self._paused

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="audiolab room monitor", daemon=True)
            self._thread.start()

    def pause(self) -> None:
        """Stop listening; on resume the background is learned afresh (~BACKGROUND_MIN_S)."""
        self._paused = True
        self._relearn = True                           # the room or the gain may change before resume()
        self._inbox.clear()
        self._wake.set()

    def resume(self) -> None:
        self._paused = False

    def relearn(self) -> None:
        """The input changed (another mic or channel): learn the room's background afresh from the next audio."""
        self._relearn = True

    def close(self) -> None:
        """Stop listening, finish what is open and save everything."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(10.0)
        with self._lock:
            self._drain()
            self._finish()
        if self._namer is not None:
            self._names.put(None)
            self._namer.join(60.0)
        self.flush()
        with self._io:
            if self._feat_file is not None:
                self._feat_file.close()
                self._feat_file = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(DRAIN_S)                   # pause() and close() wake it early
            self._wake.clear()
            try:
                with self._lock:
                    if self._paused:
                        self._inbox.clear()
                        self._finish()
                    else:
                        self._drain()
            except Exception as e:                      # keep listening; the status shows the problem
                self.error = f"{type(e).__name__}: {e}"
                time.sleep(0.5)

    def _drain(self) -> None:
        """Analyse the queued blocks: each run of blocks that continue the stretch is fed in one go (the frames and
        line spectra don't depend on how the sound is cut up)."""
        blocks = []
        while True:
            try:
                blocks.append(self._inbox.popleft())
            except IndexError:
                break
        i = 0
        while i < len(blocks):
            rate, arrived, x = blocks[i]
            t_first = arrived - len(x) / rate
            fr = self._frames
            if fr is None or fr.rate != rate or self._relearn or abs(fr.t0 + fr.n / rate - t_first) > 1.0:
                self._start_stretch(rate, t_first)
                fr = self._frames
            j, n = i + 1, fr.n + len(x)
            while (j < len(blocks) and blocks[j][0] == rate and not self._relearn
                   and abs(fr.t0 + n / rate - (blocks[j][1] - len(blocks[j][2]) / rate)) <= 1.0):
                n += len(blocks[j][2])
                j += 1
            self._feed_raw(x if j == i + 1 else np.concatenate([b[2] for b in blocks[i:j]]))
            i = j

    def _start_stretch(self, rate: int, t0: float) -> None:
        self._finish()
        relearn, self._relearn = self._relearn, False
        if self._frames is None or self._frames.rate != rate:
            self._frames = _Frames(rate)
            relearn = True
        if relearn:                                    # another rate, mic or gain: the old background is wrong
            self._ring_i = self._ring_n = 0
            self._bg_rows = self._bg_bands = self._bg_mel = None
        self._frames.reset(t0)
        self._clock_n = 0
        self._ring = None

    def _wants_audio(self) -> bool:
        return self.keep_clips or (self.name_sounds and self._model_ok())

    def _model_ok(self) -> bool:
        if self._named_ok is None:
            try:
                from . import sounds
                self._named_ok = sounds.MODEL_FILE.exists()
            except Exception:
                self._named_ok = False
        return self._named_ok

    def _feed_raw(self, x: np.ndarray) -> None:
        fr = self._frames
        step = max(1, fr.rate // 4)                    # a quarter second at a time keeps every buffer small
        for a in range(0, len(x), step):
            part = x[a:a + step]
            if self._wants_audio():
                if self._ring is None or self._clock_n != self._ring.end:
                    self._ring = _AudioRing(int(AUDIO_RING_S * fr.rate))
                    self._ring.end = self._clock_n
                self._ring.write(part)
            else:
                self._ring = None
            self._clock_n += len(part)
            t_first, rows, peaks = fr.feed(part)
            self._pending_peaks.update(peaks)
            if len(rows):
                self._ingest(t_first, rows)

    def feed_audio(self, x, t0: float | None = None) -> None:
        """Analyse raw mono audio at the sink's rate on this thread (the same code the sink's thread runs).
        t0: Unix time of x[0]; None continues the previous stretch (or starts now)."""
        rate = self._sink.rate
        x = np.asarray(x, np.float32).ravel()
        with self._lock:
            fr = self._frames
            if t0 is None:
                t0 = (fr.t0 + fr.n / fr.rate) if (fr is not None and fr.rate == rate) else time.time() - len(x) / rate
            if fr is None or fr.rate != rate or self._relearn or abs(fr.t0 + fr.n / rate - t0) > 1e-3:
                self._start_stretch(rate, t0)
            self._feed_raw(x)

    def feed_frames(self, t0: float, frames_db, peaks_db=None) -> None:
        """Simulation path: frame levels (n, NROWS) in dB/Hz every FRAME_S from Unix time t0, optional line spectra
        (one row per whole second from ceil(t0); default: the per-second mean). Runs the same detection, storage
        and learning code as raw audio."""
        frames = np.asarray(frames_db, np.float32)
        with self._lock:
            if peaks_db is not None:
                s0 = math.ceil(t0 - 1e-9)
                for i, row in enumerate(np.asarray(peaks_db, np.float32)):
                    self._pending_peaks[s0 + i] = row
            self._ingest(float(t0), frames)

    def flush(self) -> None:
        """Write pending features, the steady-source snapshot, normals and the rhythm view to disk."""
        with self._io:
            if self._feat_file is not None:
                self._feat_file.flush()
        with self._lock:
            self._save_state()

    # ---- frames -> seconds -------------------------------------------------------------------------
    def _ingest(self, t0: float, frames: np.ndarray) -> None:
        n = len(frames)
        if not n:
            return
        times = t0 + FRAME_S * np.arange(n)
        secs = np.floor(times).astype(np.int64)
        i = 0
        while i < n:
            s = int(secs[i])
            j = i + int(np.searchsorted(secs[i:], s, side="right"))
            if self._sec is not None and s < self._sec:     # time went backwards: drop
                i = j
                continue
            if self._sec is not None and s != self._sec:
                self._second()
            self._sec = s
            self._sec_frames.append(frames[i:j])
            self._sec_times.append(times[i:j])
            i = j

    def _finish(self) -> None:
        """The input stopped (pause, gap, close): process the partial second and end any open event."""
        if self._sec is not None and self._sec_frames:
            self._second()
        self._sec = None
        if self._open is not None:
            self._close_event(self._open)
            self._open = None
        self._pre.clear()

    def _second(self) -> None:
        s = self._sec
        rows = np.concatenate(self._sec_frames)
        times = np.concatenate(self._sec_times)
        self._sec_frames, self._sec_times = [], []
        p = _pw(rows)
        # events: steady lines are left out (their rows read the mean of the nearest other rows), so a line that
        # appears opens an event only until it has been heard LINE_STEADY_S, and sounds during it still count
        p_ev = p if self._lines.mask is None else _without_rows(p, self._lines.mask)
        bands_p = p_ev @ _W_BANDS
        mel_p = p @ _W_MEL
        if p_ev is p:
            self._events_in(rows, p, bands_p, mel_p, times)
        else:
            self._events_in(_db(p_ev).astype(np.float32), p_ev, bands_p, p_ev @ _W_MEL, times)
        # the background: a percentile of one-second means
        mean_rows = _db(p.mean(axis=0)).astype(np.float32)
        self._ring_rows[self._ring_i] = mean_rows
        self._ring_bands[self._ring_i] = _db(bands_p.mean(axis=0))
        self._ring_i = (self._ring_i + 1) % BACKGROUND_S
        self._ring_n = min(self._ring_n + 1, BACKGROUND_S)
        if self._ring_n >= BACKGROUND_MIN_S:
            k = self._ring_n
            self._bg_rows = np.percentile(self._ring_rows[:k], BACKGROUND_PCT, axis=0).astype(np.float32)
            self._bg_bands = np.percentile(self._ring_bands[:k], BACKGROUND_PCT, axis=0).astype(np.float32)
            self._bg_mel = _db(_pw(self._bg_rows) @ _W_MEL).astype(np.float32)
        lt = time.localtime(s)
        day = time.strftime("%Y-%m-%d", lt)
        self._write_features(s, day, _db(mel_p.mean(axis=0)))
        # lines
        peaks = self._pending_peaks.pop(s, None)
        if self._pending_peaks:
            for old in [k for k in self._pending_peaks if k < s]:
                del self._pending_peaks[old]
        for ch in self._lines.step(float(s), mean_rows if peaks is None else peaks):
            self._new.append(ch)
            self._log(_day(ch.time), {**ch.to_dict(), "kind": "line", "change": ch.kind})
        # rhythm view: loudness of 16 band groups per frame
        env = _db(mel_p.reshape(len(mel_p), RHYTHM_BANDS, 4).mean(axis=2))
        self._rhythm_add(env, day, lt.tm_hour)
        # minutes: learn the hourly normal; every 10 minutes save
        minute = s // 60
        if self._minute is None:
            self._minute = minute
        if minute != self._minute:
            if self._bg_rows is not None and self._minute_seconds >= 30:
                self._learn(time.localtime(self._minute * 60).tm_hour)
            self._minute, self._minute_seconds = minute, 0
            if self._last_save is None:
                self._last_save = minute
            if minute - self._last_save >= 10:
                self._save_state()
                self._last_save = minute
            else:
                with self._io:
                    if self._feat_file is not None:
                        self._feat_file.flush()
        self._minute_seconds += 1

    # ---- events ------------------------------------------------------------------------------------
    def _events_in(self, rows, p, bands_p, mel_p, times) -> None:
        if self._bg_bands is None:
            return
        band_db = _db(bands_p)
        above = band_db - self._bg_bands
        active = (above >= EVENT_DB).any(axis=1)
        if not active.any() and self._open is None:
            mel_db = _db(mel_p[-PRE_FRAMES:])
            self._pre.extend(mel_db)
            return
        top = above.max(axis=1)
        loud = band_db.max(axis=1)
        for i in range(len(rows)):
            t = float(times[i])
            ev = self._open
            if ev is None:
                if not active[i]:
                    self._pre.append(_db(mel_p[i]))
                    continue
                ev = self._open = _Open(t, list(self._pre))
                self._pre.clear()
            if len(ev.frames) < EVENT_MAX_FRAMES:
                ev.frames.append(rows[i])
                ev.times.append(t)
                ev.active.append(bool(active[i]))
            else:
                ev.extra += 1
            if active[i]:
                ev.last_active = t
                ev.n_active_at_last = len(ev.frames)
                ev.peak_db = max(ev.peak_db, float(loud[i]))
                ev.above_db = max(ev.above_db, float(top[i]))
            elif t - ev.last_active >= EVENT_GAP_S:
                self._close_event(ev)
                self._open = None
                self._pre.append(_db(mel_p[i]))

    def _close_event(self, ev: _Open) -> None:
        end = ev.last_active + FRAME_S
        if end - ev.start < EVENT_MIN_S - 1e-6 or self._bg_rows is None:
            return
        k = max(1, ev.n_active_at_last)
        rows = np.asarray(ev.frames[:k], np.float32)
        p = _pw(rows)
        mean_p = p.mean(axis=0)
        bg_p = _pw(self._bg_rows)
        above_rows = _db(mean_p) - self._bg_rows
        hit = np.flatnonzero(above_rows >= EVENT_DB)
        if not len(hit):
            hit = np.flatnonzero(above_rows >= above_rows.max() - 6.0)
        f_lo, f_hi = float(ROW_EDGES_HZ[hit[0]]), float(ROW_EDGES_HZ[hit[-1] + 1])
        peak_hz = float(ROWS_HZ[int(np.argmax(above_rows))])
        mel_ev = mean_p @ _W_MEL
        mel_bg = bg_p @ _W_MEL
        excess = _db(np.maximum(mel_ev / np.maximum(mel_bg, 1e-30) - 1.0, 1e-2))
        profile = [int(v) for v in np.round(np.clip(excess - excess.max(), -40.0, 0.0))]
        speech = _is_speech(rows, p, np.asarray(ev.active[:k], bool), end - ev.start)
        t = ev.start
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f"-{int((t % 1) * 1000):03d}"
        self._ids[stamp] += 1
        eid = stamp if self._ids[stamp] == 1 else f"{stamp}-{self._ids[stamp]}"
        if len(self._ids) > 1000:
            self._ids.clear()
        event = Event(eid, ev.start, end, f_lo, f_hi, peak_hz, ev.peak_db, ev.above_db, speech, None,
                      profile=profile)
        post = ev.frames[k:k + PRE_FRAMES]
        mel_pic = np.concatenate([np.asarray(ev.pre_mel, np.float32).reshape(-1, 64),
                                  _db(_pw(np.asarray(ev.frames[:k] + post, np.float32)) @ _W_MEL)])
        job = {"event": event, "mel": mel_pic, "bg_mel": self._bg_mel.copy(), "audio": None, "rate": None}
        if self._ring is not None and self._frames is not None:
            fr = self._frames
            n0 = round((ev.start - CLIP_PAD_S - fr.t0) * fr.rate)
            n1 = round((min(end, ev.start + CLIP_MAX_S) + CLIP_PAD_S - fr.t0) * fr.rate)
            job["audio"], job["rate"] = self._ring.get(n0, n1), fr.rate
        named = self.name_sounds and job["audio"] is not None and len(job["audio"]) and self._model_ok()
        if named:
            if self._namer is None:
                self._namer = threading.Thread(target=self._name_loop, name="audiolab monitor naming", daemon=True)
                self._namer.start()
            try:
                self._names.put_nowait(job)
                return
            except queue.Full:
                pass
        self._finalize(job)

    def _name_loop(self) -> None:
        while True:
            job = self._names.get()
            if job is None:
                return
            try:
                from . import sounds
                model = sounds.recognizer(threads=1)
                y = sounds.resample(job["audio"], job["rate"])[:int(sounds.PIECE_S * sounds.RATE)]
                names = model.top(model.probabilities(y), 3, 0.2)
                job["event"].names = names
                if any(n in SPEECH_LABELS and p >= 0.5 for n, p in names):
                    job["event"].speech = True
            except Exception as e:
                self.error = f"Naming sounds: {type(e).__name__}: {e}"
            try:
                self._finalize(job)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"

    def _finalize(self, job: dict) -> None:
        ev: Event = job["event"]
        with self._lock:
            self._grouper.add(ev)
        private = ev.speech and self.dont_save_speech
        day = _day(ev.start)
        with self._io:
            if not private:
                data = _picture(job["mel"], job["bg_mel"])
                rel = f"{day}/pictures/{ev.id}.png"
                path = self.root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                ev.picture = rel
                self._stats[(day, "pictures")] += len(data)
                self._stats[(day, "picture_count")] += 1
            if self.keep_clips and not private and job["audio"] is not None and len(job["audio"]):
                self._save_clip(ev, job["audio"], job["rate"], day)
            self._log(day, {"kind": "event", **ev.to_dict(profile=True)})
        with self._lock:
            self._events.append(ev)
            self._new.append(ev)
            self._counts[(day, "events")] += 1
            self._counts[(day, "speech")] += bool(ev.speech)

    def _clips_used(self) -> int:
        """Bytes in every day's clips folder: counted from disk the first time Keep clips needs it."""
        if self._clip_bytes is None:
            self._clip_bytes = _clips_size(self.root)
        return self._clip_bytes

    def _save_clip(self, ev: Event, audio: np.ndarray, rate: int, day: str) -> None:
        if self._clips_used() >= self.clip_cap_mb * 1e6:
            self._clips_full = True
            return
        import soundfile as sf
        rel = f"{day}/clips/{ev.id}.flac"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), np.clip(audio, -1.0, 1.0), int(rate), format="FLAC", subtype="PCM_16")
        size = path.stat().st_size
        self._clip_bytes += size
        self._stats[(day, "clips")] += size
        ev.clip = rel

    # ---- storage ------------------------------------------------------------------------------------
    def _log(self, day: str, record: dict) -> None:
        with self._io:
            path = self.root / day / "events.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
            self._stats[(day, "log")] += len(line.encode("utf-8"))

    def _write_features(self, s: int, day: str, mel_db: np.ndarray) -> None:
        q = np.clip(np.round((mel_db - FEATURE_DB0) / FEATURE_STEP), 0, 255).astype(np.uint8)
        with self._io:
            if day != self._feat_day or self._feat_file is None:
                if self._feat_file is not None:
                    self._feat_file.close()
                path = self.root / day / "features.bin"
                path.parent.mkdir(parents=True, exist_ok=True)
                self._feat_file = open(path, "ab")
                self._feat_day = day
            self._feat_file.write(struct.pack("<I", s & 0xFFFFFFFF) + q.tobytes())
            self._stats[(day, "features")] += FEATURE_RECORD.itemsize

    def _learn(self, hour: int) -> None:
        bg = self._bg_rows
        ok = bg > FLOOR_DB + 1.0
        level, count = self._normals["level"][hour], self._normals["count"][hour]
        fresh = ok & ~np.isfinite(level)
        level[fresh] = bg[fresh]
        w = 1.0 / np.minimum(count + 1, NORMAL_MEMORY_MIN)
        upd = ok & ~fresh
        level[upd] += w[upd] * (bg[upd] - level[upd])
        count[ok] += 1

    def _rhythm_add(self, env: np.ndarray, day: str, hour: int) -> None:
        m = min(len(env), RHYTHM_FRAMES - self._rhythm_n)
        self._rhythm_env[self._rhythm_n:self._rhythm_n + m] = env[:m]
        self._rhythm_n += m
        if self._rhythm_n < RHYTHM_FRAMES:
            return
        e = self._rhythm_env
        segs = sliding_window_view(e, RHYTHM_SEGMENT, axis=0)[::RHYTHM_SEGMENT // 2]   # (k, B, L)
        segs = segs - segs.mean(axis=2, keepdims=True)
        w = np.hanning(RHYTHM_SEGMENT).astype(np.float32)
        spec = np.mean(np.abs(np.fft.rfft(segs * w, axis=2)) ** 2, axis=0) * (2 * FRAME_S / float(np.sum(w ** 2)))
        mod = _MOD_MAP(spec, axis=1)                    # (B, M) dB^2 per Hz
        acc = self._rhythm.get(day)
        if acc is None:
            if len(self._rhythm) >= 2:                  # keep today and yesterday only (the rest is on disk)
                self._save_rhythm()
                self._rhythm.pop(min(self._rhythm))
            acc = self._rhythm[day] = _load_rhythm(self.root, day)
        acc["sum"][hour] += mod
        acc["count"][hour] += 1
        self._rhythm_n = 0
        rest = env[m:]
        if len(rest):
            self._rhythm_add(rest, day, hour)

    def _save_rhythm(self) -> None:
        for day, acc in self._rhythm.items():
            path = self.root / day / "rhythm.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name("rhythm.tmp.npz")
            np.savez(tmp, sum=acc["sum"], count=acc["count"], mod_hz=MOD_HZ, bands_hz=_RHYTHM_EDGES_HZ)
            os.replace(tmp, path)

    def _save_state(self) -> None:
        with self._io:
            self.root.mkdir(parents=True, exist_ok=True)
            _save_normals(self.root, self._normals)
            self._save_rhythm()
            now = []
            for c in self.steady_sources():           # one entry per pitch: heard again, it keeps its first sighting
                first = min([c.first_seen] + [s.first_seen for s in self._old_steady
                                              if abs(c.freq_hz - s.freq_hz) / s.freq_hz < 0.03])
                now.append(SteadySource(c.freq_hz, c.level_db, first, c.last_seen, c.present))
            old = [s for s in self._old_steady                 # earlier sessions' sources not heard this time
                   if not any(abs(c.freq_hz - s.freq_hz) / s.freq_hz < 0.03 for c in now)]
            snap = {"saved": time.time(), "sources": [s.to_dict() for s in now + old]}
            tmp = self.root / "steady.tmp.json"
            tmp.write_text(json.dumps(snap), encoding="utf-8")
            os.replace(tmp, self.root / "steady.json")

    # ---- reading -------------------------------------------------------------------------------------
    def background(self):
        """(ROWS_HZ, level dB/Hz) of the current background, NaN above the input's Nyquist; None until
        BACKGROUND_MIN_S have been heard."""
        with self._lock:
            if self._bg_rows is None:
                return None
            return ROWS_HZ.copy(), _nan_unheard(self._bg_rows)

    def normal_for(self, when: dt.datetime):
        """Like module `normal_for`, including learning not yet saved."""
        with self._lock:
            return _pick_normal(self._normals, when)

    def steady_sources(self) -> list[SteadySource]:
        """Confirmed lines, present or gone within the hour before the newest sighting."""
        with self._lock:
            out = self._lines.sources()
            if out or self._lines.gone:
                newest = max([s.last_seen for s in out] + [s.last_seen for s in self._lines.gone])
                out += [s for s in self._lines.gone if s.last_seen >= newest - 3600]
            return out

    def events(self, since: float | None = None) -> list[Event]:
        """Recent events held in memory (newest last)."""
        with self._lock:
            return [e for e in self._events if since is None or e.start >= since]

    def groups(self) -> list[Group]:
        with self._lock:
            return self._grouper.groups()

    def take_new(self) -> list:
        """Events and LineChanges since the last call (for timeline marks)."""
        with self._lock:
            out = list(self._new)
            self._new.clear()
            return out

    def summary(self, since, until=None) -> dict:
        self.flush()
        return summary(since, until, root=self.root)

    def status_text(self) -> str:
        if self.error:
            return f"Room monitor problem: {self.error}"
        if self._closed:
            return "Room monitor: stopped"
        if self._paused:
            return "Room monitor: paused (not listening)"
        with self._lock:
            if self._bg_rows is None:
                return f"Room monitor: learning the room ({self._ring_n} of {BACKGROUND_MIN_S} s)"
            today = _day(time.time())
            n, speech = self._counts[(today, "events")], self._counts[(today, "speech")]
            steady = sum(s.present for s in self._lines.sources())
            hours = int(np.sum(self._normals["count"].max(axis=1) >= NORMAL_MIN_MINUTES))
        text = f"Listening: {n} event{'s' if n != 1 else ''} today"
        if speech:
            text += f" ({speech} speech, not saved)" if self.dont_save_speech else f" ({speech} speech)"
        return text + f", {steady} steady sound{'s' if steady != 1 else ''} now; normal learned for {hours} of 24 hours"

    def storage_text(self) -> str:
        day = _day(time.time())
        s = self._stats
        total = sum(v for (d, k), v in s.items() if d == day and k != "picture_count")
        text = (f"Today {total / 1e6:.1f} MB (features {s[(day, 'features')] / 1e6:.1f} MB, "
                f"{s[(day, 'picture_count')]} pictures)")
        if self._clips_full:
            return text + f"; clip limit reached ({self.clip_cap_mb:g} MB): no more clips are saved"
        if not self.keep_clips:
            return text + "; clips off"
        used = self._clips_used() / 1e6
        return text + f"; clips {used:.0f} of {self.clip_cap_mb:g} MB"


def _is_speech(rows: np.ndarray, p: np.ndarray, active: np.ndarray, duration: float) -> bool:
    """Deterministic speech detector: long enough, voiced (several harmonic peaks 200-2000 Hz in many
    frames), mostly in the speech band (300-3400 Hz) and its loudness rising and falling at syllable
    rate (2-8 Hz)."""
    if duration < 0.6 or len(rows) < 24:
        return False
    sub = rows[:, _VOICED[0] - 4:_VOICED[-1] + 5]
    win = sliding_window_view(sub, 9, axis=1)                       # (n, m, 9)
    med = np.median(win[:, :, [0, 1, 2, 3, 5, 6, 7, 8]], axis=2)
    centre = win[:, :, 4]
    peak = (centre - med >= 10.0) & (centre >= win[:, :, 3]) & (centre > win[:, :, 5])
    voiced = peak.sum(axis=1) >= 3
    if not active.any() or voiced[active].mean() < 0.25:
        return False
    sp = p @ _W_SPEECH
    if float(np.sum(sp)) * 3100.0 < 0.4 * 7900.0 * float(np.sum(p @ _W_WIDE)):     # band power = mean PSD x width
        return False
    env = _db(sp)
    env = env - env.mean()
    if env.std() < 3.0:
        return False
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
    f = np.fft.rfftfreq(len(env), FRAME_S)
    syll = spec[(f >= 2.0) & (f <= 8.0)].sum()
    allm = spec[(f >= 0.5) & (f <= 15.0)].sum()
    return bool(allm > 0 and syll / allm >= 0.4)


# ---- saved normals and rhythm -----------------------------------------------------------------------

def _empty_normals() -> dict:
    return {"level": np.full((24, NROWS), np.nan), "count": np.zeros((24, NROWS), np.int64)}


def _load_normals(root: Path) -> dict:
    out = _empty_normals()
    path = root / "normals.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    src = np.asarray(data.get("freqs_hz", []), float)
    for h, rec in (data.get("hours") or {}).items():
        lv = np.array([np.nan if v is None else v for v in rec.get("level_db", [])], float)
        ct = np.asarray(rec.get("count", []), float)
        if len(lv) != len(src) or not len(src):
            continue
        if len(src) == NROWS and np.allclose(src, ROWS_HZ, rtol=1e-4):
            out["level"][int(h)], out["count"][int(h)] = lv, ct.astype(np.int64) if len(ct) == NROWS else 0
        else:
            out["level"][int(h)] = np.interp(ROWS_HZ, src, lv, left=np.nan, right=np.nan)
            out["count"][int(h)] = np.where(np.isfinite(out["level"][int(h)]), int(rec.get("minutes", 0)), 0)
    return out


def _save_normals(root: Path, normals: dict) -> None:
    hours = {}
    for h in range(24):
        if normals["count"][h].max() > 0:
            hours[str(h)] = {"minutes": int(normals["count"][h].max()),
                             "level_db": [None if not np.isfinite(v) else round(float(v), 2) for v in normals["level"][h]],
                             "count": [int(c) for c in normals["count"][h]]}
    data = {"version": 1, "note": "Room monitor: the learned normal level (dB/Hz re a full-scale sine) for each "
                                  "hour of the day, per row", "freqs_hz": [round(float(f), 3) for f in ROWS_HZ],
            "hours": hours}
    tmp = root / "normals.tmp.json"
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, root / "normals.json")


def _pick_normal(normals: dict, when: dt.datetime):
    learned = normals["count"].max(axis=1) >= NORMAL_MIN_MINUTES
    if not learned.any():
        return None
    h = when.hour
    order = sorted(range(24), key=lambda k: (min((k - h) % 24, (h - k) % 24), k))
    best = next(k for k in order if learned[k])
    level = normals["level"][best].astype(np.float32)
    return ROWS_HZ.copy(), _nan_unheard(np.where(np.isfinite(level), level, FLOOR_DB))


def normal_for(when: dt.datetime):
    """The saved normal (freqs_hz, level_db) for that hour of the day, or the nearest learned hour; None
    if nothing has been learned. NaN where the monitor has never heard (above the input's Nyquist)."""
    return _pick_normal(_load_normals(folder()), when)


def _load_rhythm(root: Path, day: str) -> dict:
    try:
        with np.load(root / day / "rhythm.npz") as z:
            if z["sum"].shape == (24, RHYTHM_BANDS, len(MOD_HZ)):
                return {"sum": z["sum"].copy(), "count": z["count"].copy()}
    except (OSError, KeyError, ValueError):
        pass
    return {"sum": np.zeros((24, RHYTHM_BANDS, len(MOD_HZ))), "count": np.zeros(24, np.int64)}


def _load_steady(root: Path) -> list[SteadySource]:
    """The steady sources in the saved snapshot (from earlier sessions: not present now)."""
    try:
        snap = json.loads((root / "steady.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for s in snap.get("sources", []):
        try:
            out.append(SteadySource(float(s["freq_hz"]), float(s["level_db"]), float(s["first_seen"]),
                                    float(s["last_seen"]), False))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _day_counts(root: Path, day: str) -> Counter:
    """Events and speech events in one day's log: {(day, "events"): n, (day, "speech"): n}."""
    out = Counter()
    try:
        with open(root / day / "events.jsonl", encoding="utf-8") as f:
            for raw in f:
                try:
                    rec = json.loads(raw)
                except ValueError:
                    continue
                if rec.get("kind") == "event":
                    out[(day, "events")] += 1
                    out[(day, "speech")] += bool(rec.get("speech"))
    except OSError:
        pass
    return out


# ---- reading saved data (CLI) -----------------------------------------------------------------------

def parse_since(text: str, now: dt.datetime | None = None) -> dt.datetime:
    """'2h', '30m', '90s', '3d', 'today', 'yesterday', 'now' or an ISO time (local unless it says)."""
    now = now or dt.datetime.now()
    t = str(text).strip().lower()
    if t == "now":
        return now
    if t == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if t == "yesterday":
        return now.replace(hour=0, minute=0, second=0, microsecond=0) - dt.timedelta(days=1)
    units = {"s": 1, "m": 60, "min": 60, "h": 3600, "d": 86400}
    for u in sorted(units, key=len, reverse=True):
        if t.endswith(u):
            try:
                return now - dt.timedelta(seconds=float(t[:-len(u)]) * units[u])
            except ValueError:
                break
    try:
        when = dt.datetime.fromisoformat(str(text).strip())
    except ValueError as e:
        raise ValueError(f"Can't read the time {text!r}: use an ISO time (2026-11-04T09:00), '90s', '30m', '2h', "
                         "'3d', 'today', 'yesterday' or 'now'") from e
    return when.astimezone().replace(tzinfo=None) if when.tzinfo else when


def _ts(when) -> float:
    if isinstance(when, dt.datetime):
        return when.timestamp()
    if isinstance(when, str):
        return parse_since(when).timestamp()
    return float(when)


def _days(t0: float, t1: float) -> list[str]:
    d0, d1 = dt.date.fromtimestamp(t0), dt.date.fromtimestamp(t1)
    return [(d0 + dt.timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)]


def _read_log(root: Path, t0: float, t1: float) -> tuple[list[Event], list[dict]]:
    events, lines = [], []
    for day in _days(t0 - 3600, t1):
        path = root / day / "events.jsonl"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for raw in f:
                try:
                    rec = json.loads(raw)
                except ValueError:
                    continue
                if rec.get("kind") == "event" and t0 <= rec["start"] < t1:
                    events.append(Event.from_dict(rec))
                elif rec.get("kind") == "line" and t0 <= rec["time"] < t1:
                    lines.append(rec)
    events.sort(key=lambda e: e.start)
    lines.sort(key=lambda r: r["time"])
    return events, lines


def storage(root: Path | None = None) -> dict:
    """Bytes kept by the monitor, per day and in total (features, log, pictures, clips). Other folders (e.g. the
    hum and system logs) are listed under `other_folders`."""
    root = root or folder()
    days, other = {}, {}
    for d in sorted(p for p in root.glob("*") if p.is_dir()):
        try:
            dt.date.fromisoformat(d.name)
        except ValueError:
            other[d.name] = {"total_mb": round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6, 3)}
            continue
        sizes, pictures = _day_sizes(d)
        days[d.name] = {"total_mb": round(sum(sizes.values()) / 1e6, 3),
                        **{f"{k}_mb": round(v / 1e6, 3) for k, v in sorted(sizes.items())},
                        "pictures": pictures,
                        "clips": sum(1 for _ in (d / "clips").glob("*")) if (d / "clips").exists() else 0}
    total = sum(v["total_mb"] for v in days.values()) + sum(v["total_mb"] for v in other.values())
    return {"folder": str(root), "total_mb": round(total, 3), "days": days, "other_folders": other,
            "note": "Features (64 Mel bands once a second), the event log and a small picture per event; audio clips "
                    "only when 'Keep clips' is on. Nothing is deleted automatically."}


def _day_sizes(d: Path) -> tuple[Counter, int]:
    """Bytes in one day's folder by kind (features, log, pictures, clips, other) and the number of pictures. One
    os.scandir pass: on Windows its entries carry the type and size without another system call per file."""
    sizes, pictures = Counter(), 0
    top, pics = str(d), os.path.join(str(d), "pictures")
    todo = [top]
    while todo:
        here = todo.pop()
        try:
            entries = os.scandir(here)
        except OSError:
            continue
        with entries:
            for e in entries:
                if e.is_dir():
                    todo.append(e.path)
                elif e.is_file():
                    kind = os.path.basename(here) if here != top else {"features.bin": "features",
                                                                       "events.jsonl": "log"}.get(e.name, "other")
                    sizes[kind] += e.stat().st_size
                    pictures += here == pics and e.name.lower().endswith(".png")
    return sizes, pictures


def _clips_size(root: Path) -> int:
    """Bytes in every <day>/clips folder (os.scandir: no system call per file on Windows)."""
    total = 0
    try:
        with os.scandir(root) as entries:
            days = [e.path for e in entries if e.is_dir()]
    except OSError:
        return 0
    for day in days:
        try:
            with os.scandir(os.path.join(day, "clips")) as entries:
                total += sum(e.stat().st_size for e in entries if e.is_file())
        except OSError:
            continue
    return total


def summary(since, until=None, root: Path | None = None) -> dict:
    """What the monitor logged between `since` and `until` (datetimes, Unix seconds or parse_since text):
    events, groups ('unknown click ×37, about every 4 min'), steady sources, line changes, correlations with
    the PC's CPU/GPU/fans (when sysstats is available) and storage."""
    root = root or folder()
    t0 = _ts(since)
    t1 = time.time() if until is None else _ts(until)
    events, lines = _read_log(root, t0, t1)
    grouper = _Grouper()
    for e in events:
        grouper.add(e)
    steady: dict = {}
    try:
        snap = json.loads((root / "steady.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        snap = {"sources": []}
    for s in snap.get("sources", []):
        if s["last_seen"] >= t0 and s["first_seen"] < t1:
            steady[round(s["freq_hz"])] = s
    for rec in lines:                                          # lines that came and went in the window
        if rec["change"] == "appeared" and not any(abs(f - rec["freq_hz"]) / max(f, 1) < 0.03 for f in steady):
            off = next((r for r in lines if r["change"] == "disappeared" and r["time"] >= rec["time"]
                        and abs(r["freq_hz"] - rec["freq_hz"]) / rec["freq_hz"] < 0.03), None)
            steady[round(rec["freq_hz"])] = {
                "freq_hz": rec["freq_hz"], "level_db": rec["level_db"], "first_seen": rec["time"],
                "first_seen_iso": rec["time_iso"], "last_seen": off["time"] if off else None,
                "last_seen_iso": off["time_iso"] if off else None, "present": off is None}
    ev_dicts = [e.to_dict() for e in events]
    out = {
        "since": _iso(t0), "until": _iso(t1), "folder": str(root),
        "events": {"count": len(events), "speech": sum(e.speech for e in events),
                   "named": sum(e.names is not None for e in events),
                   "list": ev_dicts[-100:], "listed": min(len(events), 100)},
        "groups": [g.to_dict() for g in grouper.groups()],
        "steady_sources": sorted(steady.values(), key=lambda s: s["freq_hz"]),
        "line_changes": [{**r, "kind": r["change"]} for r in lines],
        "storage": storage(root),
        "note": ("Events: sound at least 10 dB above the room's background (the quietest 20% of the last 2 minutes) "
                 "across a band for at least 50 ms. Steady sources: pitches standing 10 dB above the pitches around "
                 "them for most of 10 minutes; first_seen..last_seen spans every session that heard one, so it may "
                 "have stopped in between (line_changes has what was heard). Speech is logged without pictures or "
                 "clips while 'Don't save speech' is on. Times are local; *_db are dB/Hz re a full-scale sine."),
    }
    try:
        from . import sysstats
    except ImportError:
        out["correlations"] = {"available": False, "note": "CPU/GPU/fan logging (sysstats) isn't available."}
    else:
        try:
            out["correlations"] = sysstats.window_correlations(t0, t1, root=root)
        except Exception as e:
            out["correlations"] = {"available": False, "error": f"{type(e).__name__}: {e}"}
    try:
        from . import humlog
    except ImportError:
        pass
    else:
        if hasattr(humlog, "summary"):
            try:
                out["hum"] = humlog.summary(t0, t1, root / "hum")
            except Exception as e:
                out["hum"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def _features(root: Path, day: str) -> np.ndarray:
    path = root / day / "features.bin"
    if not path.exists():
        return np.zeros(0, FEATURE_RECORD)
    data = path.read_bytes()
    return np.frombuffer(data[:len(data) // FEATURE_RECORD.itemsize * FEATURE_RECORD.itemsize], FEATURE_RECORD)


def _local_hours(t: np.ndarray) -> np.ndarray:
    """time.localtime(t).tm_hour of Unix seconds, asking the clock once per quarter hour: local hours change only
    on UTC quarter hours, and a quarter hour whose start and end hours differ (a clock change) is asked per second."""
    t = np.asarray(t, np.int64)
    quarters, inverse = np.unique(t // 900, return_inverse=True)
    first = np.array([time.localtime(int(q) * 900).tm_hour for q in quarters], np.int64)
    last = np.array([time.localtime(int(q) * 900 + 899).tm_hour for q in quarters], np.int64)
    out = first[inverse]
    for k in np.flatnonzero(first != last):
        sel = np.flatnonzero(inverse == k)
        out[sel] = [time.localtime(int(s)).tm_hour for s in t[sel]]
    return out


def _hz_part(freq: float) -> str:
    return f"{freq / 1000:.1f}".rstrip("0").rstrip(".") if freq >= 999.5 else f"{freq:.0f}"


def hz_short(freq: float) -> str:
    """A pitch in Hz below 1 kHz, kHz from it: '40 Hz', '1.4 kHz', '20 kHz'."""
    return _hz_part(freq) + (" kHz" if freq >= 999.5 else " Hz")


def hz_range(lo: float, hi: float) -> str:
    """A pitch range in one unit where both ends share it, kHz from 1 kHz: '40–200 Hz', '40 Hz–20.2 kHz',
    '1.4–20 kHz'."""
    if lo >= 999.5:
        return f"{_hz_part(lo)}–{_hz_part(hi)} kHz"
    if hi < 999.5:
        return f"{_hz_part(lo)}–{_hz_part(hi)} Hz"
    return f"{_hz_part(lo)} Hz–{_hz_part(hi)} kHz"


def _rhythm_text(lo: float, hi: float, rate: float) -> str:
    return (f"{hz_range(lo, hi)} rises and falls about "
            + (f"{rate:.1f} times a second" if rate >= 1 else f"every {1 / rate:.0f} s"))


def _rhythm_lines(peaks: list[dict]) -> list[dict]:
    """The rhythm peaks with neighbouring bands that share a rate merged into one line ('1.4–20 kHz rises and
    falls about every 2 s' instead of one line per band), strongest first."""
    lines: list[dict] = []
    for rate in sorted({p["rate_hz"] for p in peaks}):
        bands = sorted((p for p in peaks if p["rate_hz"] == rate), key=lambda p: p["band_hz"][0])
        run = None
        for p in bands:
            lo, hi = p["band_hz"]
            if run is not None and lo <= run["band_hz"][1]:
                run["band_hz"][1] = max(run["band_hz"][1], hi)
                run["above_db"] = max(run["above_db"], p["above_db"])
                continue
            run = {"band_hz": [lo, hi], "rate_hz": rate, "above_db": p["above_db"]}
            lines.append(run)
    for line in lines:
        line["text"] = _rhythm_text(*line["band_hz"], line["rate_hz"])
    return sorted(lines, key=lambda x: -x["above_db"])


def discovery(day: dt.date | str | None = None, root: Path | None = None) -> dict:
    """Discovery data for one day: per hour, the quietest (5th percentile), typical (median) and loudest
    (95th percentile) level of each Mel band from the stored features; and the rhythm view: for 16 band
    groups, how strongly their loudness rises and falls at each rate from 0.1 to 20 Hz (things that tick,
    beat or flutter), with the rhythms that stand out."""
    root = root or folder()
    day = (day.isoformat() if isinstance(day, dt.date) else str(day)) if day else dt.date.today().isoformat()
    rec = _features(root, day)
    hours = {}
    if len(rec):
        db = FEATURE_DB0 + FEATURE_STEP * rec["mel"].astype(np.float32)
        hr = _local_hours(rec["t"])
        for h in range(24):
            sel = db[hr == h]
            if len(sel) >= 10:
                q = np.percentile(sel, [5, 50, 95], axis=0)
                hours[str(h)] = {"seconds": int(len(sel)), "quietest_db": np.round(q[0], 1).tolist(),
                                 "typical_db": np.round(q[1], 1).tolist(), "loudest_db": np.round(q[2], 1).tolist()}
    rh = _load_rhythm(root, day)
    rhythm, peaks = {}, []
    cnt = rh["count"]
    if cnt.sum():
        day_mean = rh["sum"].sum(axis=0) / cnt.sum()
        level = 10 * np.log10(np.maximum(day_mean, 1e-12))                 # (B, M)
        for h in np.flatnonzero(cnt):
            rhythm[str(int(h))] = np.round(10 * np.log10(np.maximum(rh["sum"][h] / cnt[h], 1e-12)), 1).tolist()
        for b in range(RHYTHM_BANDS):
            lv = level[b]
            base = np.median(lv)
            for m in range(1, len(lv) - 1):
                if lv[m] - base >= 6.0 and lv[m] >= lv[m - 1] and lv[m] > lv[m + 1]:
                    lo, hi = _RHYTHM_EDGES_HZ[b]
                    rate = float(MOD_HZ[m])
                    peaks.append({"band_hz": [round(float(lo)), round(float(hi))], "rate_hz": round(rate, 2),
                                  "above_db": round(float(lv[m] - base), 1), "text": _rhythm_text(lo, hi, rate)})
        peaks.sort(key=lambda p: -p["above_db"])
    return {"day": day, "mel_hz": np.round(MEL_HZ, 1).tolist(), "hours": hours,
            "rhythm": {"rate_hz": np.round(MOD_HZ, 3).tolist(),
                       "bands_hz": np.round(_RHYTHM_EDGES_HZ).tolist(), "by_hour_db": rhythm, "peaks": peaks[:20],
                       "lines": _rhythm_lines(peaks)[:20]},
            "note": "hours: per Mel band, quietest/typical/loudest = 5th/50th/95th percentile of the one-second levels "
                    "(dB/Hz). rhythm: how much each band's loudness changes at each rate (dB re 1 dB^2/Hz); peaks are "
                    "rates standing 6 dB above that band's median; lines are the peaks with neighbouring bands that "
                    "share a rate merged."}
