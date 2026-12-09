"""Headless Audio Lab for the command line and the MCP server.

Find devices, capture from the mic (optionally while playing a tone or loading the CPU), analyse a
capture or a file, render the same picture the app shows, and run the screen-leak experiment.
Results are plain JSON-ready dicts.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio_io
from .audio_io import API_SHORT, Device, LiveInput, Marker, TonePlayer
from .cpuload import CpuLoad
from .dsp import (CLEAR_TONE_DB, FOUND_DB, SpectrogramAnalyzer, Tone, ToneAnalyzer, ViewSettings, format_hz,
                  note_name)
from .experiments import ToneSetup
from .paths import PICTURES, RECORDINGS

MAX_SECONDS = 600
MAX_TIMELINE = 2000
SETTLE_S = 0.3            # discarded at the start of every capture while the mic and any tone settle
SWITCH_MARGIN_S = 0.25    # ignored after each busy/idle switch when comparing the two


class LabError(Exception):
    """A problem to report to the caller as a plain message."""


@dataclass
class Capture:
    samples: np.ndarray                     # mono float32
    fs: int
    source: str
    markers: list[Marker] = field(default_factory=list)
    channel: int = 1
    tone_dropouts: int | None = None        # speaker dropouts while a tone played during the capture
    offset_s: float = 0.0                   # files: where the samples start in the file (start=)
    file_duration_s: float | None = None    # files: the whole file's length
    non_finite: int = 0                     # files: samples that weren't numbers (NaN/inf), read as 0

    @property
    def duration(self) -> float:
        return len(self.samples) / self.fs


# ---- helpers -------------------------------------------------------------------------------------

def _db(amplitude: float) -> float | None:
    return round(20 * math.log10(amplitude), 1) if amplitude > 0 else None


def tone_dict(t: Tone | None) -> dict | None:
    if t is None:
        return None
    return {"freq_hz": round(t.freq, 1), "note": note_name(t.freq), "level_db": round(t.level_db, 1),
            "prominence_db": round(t.prominence_db, 1)}


def marker_dict(m: Marker) -> dict:
    d = {"start_s": round(m.start, 3), "label": m.label}
    if m.end is not None:
        d["end_s"] = round(m.end, 3)
    return d


_unthemed = False          # qt_app made the QApplication without the app's look (themed=False) so far


def qt_app(offscreen: bool, themed: bool = True):
    """The QApplication, created on first use. Offscreen apps never show anything on screen. themed=False (only
    asking Qt about the screens) leaves out the app's look and so pyqtgraph's slow import; the first themed call
    adds the look before anything is drawn."""
    global _unthemed
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        args = ["audiolab"]
        if offscreen and not os.environ.get("QT_QPA_PLATFORM"):
            args += ["-platform", "offscreen"]
        if offscreen or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            # the offscreen platform only finds fonts through this folder
            os.environ.setdefault("QT_QPA_FONTDIR", str(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"))
        app = QApplication(args)
        _unthemed = True
    if themed and _unthemed:
        from . import theme
        theme.apply(app)
        _unthemed = False
    return app


def tone_label(tone: ToneSetup) -> str:
    if tone.sweep:
        return f"sweep {format_hz(tone.sweep_from)} to {format_hz(tone.sweep_to)} every {tone.sweep_s:g} s"
    return f"tone {format_hz(tone.freq)}"


def _player(tone: ToneSetup) -> TonePlayer:
    if tone.level_db > -6:
        raise LabError("Tone level must be -6 dB or quieter (relative to full scale).")
    if not tone.sweep and not tone.freq > 0:
        raise LabError("Tone frequency must be above 0 Hz.")
    p = TonePlayer()
    p.sweep, p.freq, p.level_db = tone.sweep, tone.freq, tone.level_db
    p.sweep_from, p.sweep_to, p.sweep_s = tone.sweep_from, tone.sweep_to, tone.sweep_s
    p.large_buffer = tone.large_buffer
    return p


# ---- devices -------------------------------------------------------------------------------------

def find_input(spec: str | None) -> Device:
    """Default Windows mic, an index from `devices`, or part of a device name."""
    preferred = audio_io.input_devices()
    if not spec:
        dev = audio_io.default_input(preferred)
        if dev is None:
            raise LabError("No microphone found.")
        return dev
    everything = audio_io.input_devices(every_driver=True)
    if spec.strip().isdigit():
        match = next((d for d in everything if d.index == int(spec)), None)
    else:
        s = spec.lower()
        match = next((d for d in preferred if s in d.name.lower()), None) or \
            next((d for d in everything if s in d.name.lower()), None)
    if match is None:
        raise LabError(f'No input device matches "{spec}". Run `audiolab devices` to list them.')
    return match


def pick_rate(dev: Device, rate: int | None) -> int:
    rates = audio_io.supported_rates(dev)
    if rate is None:
        return rates[-1]
    if rate not in rates:
        raise LabError(f"{dev.name} records at {', '.join(f'{r:,}' for r in rates)} Hz, not {rate:,} Hz.")
    return rate


def screens() -> list[dict]:
    """Monitors with the stripe tones the zebra experiment expects on each (uses no window)."""
    qt_app(offscreen=False, themed=False)
    from PySide6.QtGui import QGuiApplication

    from .zebra import PERIODS, ScreenInfo
    primary = QGuiApplication.primaryScreen()
    out = []
    for i, s in enumerate(QGuiApplication.screens()):
        info, geo, dpr = ScreenInfo.of(s), s.geometry(), s.devicePixelRatio()
        out.append({"number": i + 1, "name": f"{s.manufacturer()} {s.model()}".strip() or s.name(),
                    "width": round(geo.width() * dpr), "height": round(geo.height() * dpr),
                    "refresh_hz": round(s.refreshRate(), 2), "primary": s == primary,
                    "stripe_tones_hz": {f"{p}px": round(info.expected(p)[0]) for p in PERIODS[1:]}})
    return out


def devices_report(every_driver: bool = False, with_screens: bool = True) -> dict:
    preferred = audio_io.input_devices()
    default = audio_io.default_input(preferred)
    inputs = []
    for d in audio_io.input_devices(every_driver=every_driver):
        inputs.append({"index": d.index, "name": d.name, "driver": API_SHORT.get(d.api, d.api),
                       "channels": d.channels, "rates_hz": audio_io.supported_rates(d),
                       "default": default is not None and d.index == default.index})
    out = audio_io.output_device()
    report = {"inputs": inputs,
              "output": {"name": out[1], "rate_hz": out[2]} if out else None,
              "note": "Pick a mic by index or part of its name (--device; MCP: device). The highest frequency you "
                      "can see is half the sample rate."}
    if with_screens:
        report["screens"] = screens()
    return report


# ---- capture -------------------------------------------------------------------------------------

def capture(seconds: float, device: str | None = None, channel: int = 1, rate: int | None = None,
            tone: ToneSetup | None = None, load: str | None = None, load_period_s: float = 3.0,
            priority: str = "below_normal") -> Capture:
    """Record from the mic. Optionally play a tone/sweep meanwhile, and/or keep the CPU busy:
    load="steady" (busy throughout) or "pulse" (busy, idle, busy… every `load_period_s`). `priority`: the
    CPU load helper's, "below_normal" (default, the PC stays smooth) or "normal" (loads harder)."""
    if not 0 < seconds <= MAX_SECONDS:
        raise LabError(f"seconds must be between 0 and {MAX_SECONDS}.")
    if load not in (None, "steady", "pulse"):
        raise LabError('load must be "steady" or "pulse".')
    if load == "pulse" and not load_period_s > 0:
        raise LabError("load_period_s must be above 0.")
    if priority not in ("below_normal", "normal"):
        raise LabError('priority must be "below_normal" or "normal".')
    dev = find_input(device)
    rate = pick_rate(dev, rate)
    if not 1 <= channel <= dev.channels:
        raise LabError(f"{dev.name} has {dev.channels} channel(s); channel {channel} doesn't exist.")
    player = _player(tone) if tone is not None else None
    cpu = CpuLoad(priority) if load else None
    markers: list[Marker] = []
    chunks: list[np.ndarray] = []
    target = int(round(seconds * rate))
    try:
        if cpu is not None:
            cpu.prepare()
        try:
            inp = LiveInput(dev, rate, channel - 1)
        except Exception as e:
            raise LabError(f"Couldn't open {dev.name}: {e}") from e
        try:
            if player is not None:
                player.start()
            time.sleep(SETTLE_S)
            inp.read()
            got, busy_since = 0, None
            period = max(1, int(round(load_period_s * rate)))
            next_toggle = period if load == "pulse" else None
            if cpu is not None:
                cpu.set_busy(True)
                busy_since = 0
            if tone is not None:
                markers.append(Marker(0.0, tone_label(tone)))
                if tone.sweep:                  # the player sweeps for at least 0.5 s (TonePlayer)
                    span, k = max(0.5, tone.sweep_s), 1
                    while (t := k * span - SETTLE_S) < seconds:
                        if t >= 0:
                            markers.append(Marker(t, "sweep restarts"))
                        k += 1
            started = time.monotonic()
            while got < target:
                time.sleep(0.01)
                x = inp.read()
                if len(x):
                    chunks.append(x)
                    got += len(x)
                if next_toggle is not None and got >= next_toggle and got < target:
                    if cpu.busy:
                        markers.append(Marker(busy_since / rate, "CPU busy", got / rate))
                        busy_since = None
                    else:
                        busy_since = got
                    cpu.set_busy(not cpu.busy)
                    next_toggle += period
                if time.monotonic() - started > seconds + 10:
                    raise LabError("The microphone stopped sending sound.")
            if busy_since is not None:
                markers.append(Marker(busy_since / rate, "CPU busy", target / rate))
        finally:
            inp.close()
    finally:
        if player is not None:
            player.stop()
            time.sleep(0.08)
            player.close()
        if cpu is not None:
            cpu.shutdown()
    x = np.concatenate(chunks)[:target] if chunks else np.zeros(0, np.float32)
    return Capture(x, rate, f"microphone: {dev.name}", sorted(markers, key=lambda m: m.start), channel,
                   player.underflows if player is not None else None)


def load_file(path: str, channel: int = 1, start: float | None = None, end: float | None = None) -> Capture:
    p = Path(path)
    if not p.is_file():
        raise LabError(f"No such file: {path}")
    from .video import VideoError
    try:
        data, fs = audio_io.read_audio(p)
    except VideoError as e:                     # already a plain sentence naming the file
        raise LabError(str(e)) from e
    except Exception as e:
        raise LabError(f"Couldn't read {p.name}: {e}") from e
    if not 1 <= channel <= data.shape[1]:
        raise LabError(f"{p.name} has {data.shape[1]} channel(s); channel {channel} doesn't exist.")
    t0 = max(0.0, start or 0.0)
    t1 = min(len(data) / fs, end) if end is not None else len(data) / fs
    if t1 <= t0:
        raise LabError("Nothing between start and end.")
    markers = []
    for m in audio_io.read_markers(p):
        if m.end is None and t0 <= m.start <= t1:
            markers.append(Marker(m.start - t0, m.label))
        elif m.end is not None and m.end >= t0 and m.start <= t1:
            markers.append(Marker(max(m.start, t0) - t0, m.label, min(m.end, t1) - t0))
    x = data[int(t0 * fs):int(t1 * fs), channel - 1].copy()
    bad = ~np.isfinite(x)                       # broken or odd float files: NaN/inf would poison every number
    non_finite = int(np.count_nonzero(bad))
    if non_finite:
        x[bad] = 0.0
    return Capture(x, fs, f"file: {p.resolve()}", markers, channel, offset_s=t0, file_duration_s=len(data) / fs,
                   non_finite=non_finite)


def wav_path(path: str) -> Path:
    """Where to save a recording the caller named: .wav added when there's no extension. Checked before recording
    or analysing, so a name that can't hold 32-bit float sound (e.g. .mp3, .flac) doesn't lose the result."""
    import soundfile as sf
    out = Path(path)
    if not out.suffix:
        out = out.with_name(out.name + ".wav")
    fmt = out.suffix[1:].upper()
    if fmt == "RAW" or fmt not in sf.available_formats() or not sf.check_format(fmt, "FLOAT"):
        raise LabError(f"Can't save 32-bit float sound as {out.suffix}: pick a .wav name ({out.name}).")
    return out


def save_capture(cap: Capture, tag: str, path: str | None = None) -> Path:
    out = wav_path(path) if path else audio_io.capture_path(RECORDINGS, tag, ".wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    with audio_io.removed_on_error(out, remove=not path):
        audio_io.write_wav(out, cap.samples, cap.fs)
        audio_io.write_markers(out, cap.markers)
    return out.resolve()


def list_recordings() -> dict:
    """Audio files in the recordings folder, newest first."""
    import soundfile as sf
    exts = (".wav", ".flac", ".ogg", ".opus", ".mp3", ".aif", ".aiff", ".m4a")
    files = sorted((p for p in RECORDINGS.glob("*") if p.suffix.lower() in exts),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    items = []
    for p in files:
        try:
            if p.suffix.lower() == ".m4a":              # e.g. a spoof saved as M4A: FFmpeg reads it
                from . import video
                v = video.probe(p)
                seconds, rate, channels = v.duration_s, v.audio_rate, v.audio_channels
            else:
                info = sf.info(str(p))
                seconds, rate, channels = info.duration, info.samplerate, info.channels
        except Exception:
            continue
        items.append({"path": str(p.resolve()), "seconds": round(seconds, 2), "rate_hz": rate,
                      "channels": channels, "has_markers": audio_io.markers_path(p).exists()})
    return {"folder": str(RECORDINGS), "recordings": items}


def play(tone: ToneSetup, seconds: float) -> dict:
    if not 0 < seconds <= 120:
        raise LabError("seconds must be between 0 and 120.")
    p = _player(tone)
    p.start()
    try:
        time.sleep(seconds)
    finally:
        p.stop()
        time.sleep(0.08)
        p.close()
    return {"played": tone_label(tone), "seconds": seconds, "level_db": tone.level_db, "speakers": p.device_name,
            "dropouts": p.underflows}


# ---- analysis ------------------------------------------------------------------------------------

def _spectrogram(cap: Capture, view: ViewSettings) -> SpectrogramAnalyzer:
    """The picture's analyser for these settings (checks they work for this sound)."""
    try:
        return SpectrogramAnalyzer(cap.fs, view)
    except ValueError as e:
        raise LabError(str(e)) from e


def _mean_power(ta: ToneAnalyzer, segments: list[np.ndarray]) -> np.ndarray | None:
    """Average tone-finder power over several stretches, weighted by their length."""
    total, weight = None, 0
    for seg in segments:
        p = ta.mean_power(seg)
        if p is None:
            continue
        total = p * len(seg) if total is None else total + p * len(seg)
        weight += len(seg)
    return None if total is None else total / weight


def non_finite_fields(cap: Capture) -> dict:
    """For a result from a file whose samples weren't all numbers (NaN/inf, read as silence): how many, and why
    the numbers may be off. Empty when every sample was fine."""
    if not cap.non_finite:
        return {}
    return {"non_finite_samples": cap.non_finite,
            "non_finite_note": f"{cap.non_finite} sample(s) weren't numbers (NaN or infinite) and were read as "
                               "silence. The file may be damaged."}


def analyze(cap: Capture, view: ViewSettings, peaks: int = 8, min_prominence_db: float = CLEAR_TONE_DB,
            timeline_step_s: float | None = None) -> dict:
    """Levels, the strongest tone, distinct tones, and optionally a timeline and a busy/idle comparison.
    Tones are searched between the view's lowest and highest frequency (never below 40 Hz) and ranked by
    prominence: dB above the median level within ±1/3 octave, their own bins left out."""
    an = _spectrogram(cap, view)
    ta = ToneAnalyzer(cap.fs)
    x = cap.samples
    power = ta.mean_power(x)
    if power is None:
        raise LabError(f"The sound is shorter than one {ta.n / cap.fs * 1000:.0f} ms analysis slice.")
    lo, hi = an.grid.lo, an.grid.hi
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    result = {
        "source": cap.source, "channel": cap.channel, "sample_rate_hz": cap.fs,
        "duration_s": round(cap.duration, 3),
        "analysis": {"band_hz": [round(lo, 1), round(hi, 1)], "picture": an.describe(),
                     "tone_slice_s": round(ta.n / cap.fs, 4), "tone_detail_hz": round(cap.fs / ta.n, 2),
                     "highest_visible_hz": cap.fs / 2},
        "level": {"peak_dbfs": _db(peak), "rms_dbfs": _db(rms), "clipped": peak >= 0.999, "silent": peak == 0.0},
        "noise_floor_db_per_hz": round(ta.noise_floor(power, lo, hi), 1),
        "strongest": tone_dict(ta.strongest(power, lo, hi)),
        "tones": [tone_dict(t) for t in ta.tones(power, peaks, min_prominence_db, lo, hi)],
    }
    if timeline_step_s:
        result["timeline"] = _timeline(ta, x, cap.fs, timeline_step_s, lo, hi)
    spans = [m for m in cap.markers if m.end is not None and m.label == "CPU busy"]
    if spans:
        result["busy_vs_idle"] = _busy_vs_idle(ta, x, cap.fs, spans, peaks, min_prominence_db, lo, hi)
    if cap.markers:
        result["markers"] = [marker_dict(m) for m in cap.markers]
    result.update(non_finite_fields(cap))
    return result


def _timeline(ta: ToneAnalyzer, x: np.ndarray, fs: int, step_s: float, lo: float, hi: float) -> dict:
    step = max(int(step_s * fs), ta.n, math.ceil(len(x) / MAX_TIMELINE))
    points = []
    for a in range(0, max(1, len(x) - ta.n + 1), step):
        power = ta.mean_power(x[a:a + step])
        if power is not None:
            points.append({"t_s": round(a / fs, 3), **(tone_dict(ta.strongest(power, lo, hi)) or {})})
    return {"step_s": round(step / fs, 4), "strongest_per_step": points}


def _busy_vs_idle(ta: ToneAnalyzer, x: np.ndarray, fs: int, spans: list[Marker], count: int,
                  min_prominence_db: float, lo: float, hi: float) -> dict:
    busy = np.zeros(len(x), bool)
    for m in spans:
        busy[int(m.start * fs):int(m.end * fs)] = True
    bounds = [0, *(np.flatnonzero(np.diff(busy.astype(np.int8))) + 1), len(x)]
    margin = int(SWITCH_MARGIN_S * fs)
    segments: dict[bool, list[np.ndarray]] = {True: [], False: []}
    seconds = {True: 0.0, False: 0.0}
    for a, b in zip(bounds[:-1], bounds[1:]):
        state = bool(busy[a])
        segments[state].append(x[a + (margin if a else 0):b])
        seconds[state] += (b - a) / fs
    p_busy, p_idle = _mean_power(ta, segments[True]), _mean_power(ta, segments[False])
    if p_busy is None or p_idle is None:
        return {"busy_s": round(seconds[True], 2), "idle_s": round(seconds[False], 2),
                "note": "Needs both busy and idle stretches to compare: pulse the CPU load."}
    changes, used = [], []
    apart = 3 * fs / ta.n                                   # three tone-finder bins
    for t in (ta.tones(p_busy, count * 2, min_prominence_db, lo, hi)
              + ta.tones(p_idle, count * 2, min_prominence_db, lo, hi)):
        if any(abs(t.freq - u) <= apart for u in used):
            continue
        used.append(t.freq)
        b, i = ta.level_at(p_busy, t.freq), ta.level_at(p_idle, t.freq)
        if abs(b - i) >= 6:
            changes.append({"freq_hz": round(t.freq, 1), "note": note_name(t.freq), "busy_db": round(b, 1),
                            "idle_db": round(i, 1), "change_db": round(b - i, 1),
                            "louder_when": "busy" if b > i else "idle"})
    changes.sort(key=lambda c: -abs(c["change_db"]))
    return {"busy_s": round(seconds[True], 2), "idle_s": round(seconds[False], 2), "changed_tones": changes[:count],
            "note": "Tones at least 6 dB louder or quieter while the CPU was busy. Coil whine shows up here."}


def recognize_sounds(cap: Capture) -> dict:
    """Which everyday sounds a machine-learning model hears in the capture, and when (see sounds.py)."""
    from . import sounds
    try:
        return sounds.recognize(cap.samples, cap.fs)
    except sounds.ModelError as e:
        raise LabError(str(e)) from e


# ---- pictures ------------------------------------------------------------------------------------

def picture_note(cap: Capture) -> str:
    """How a saved picture names its sound: a file by its name alone (no folders, so shared pictures don't show
    the user's) plus the seconds read when that wasn't all of it ("car pass.wav, 2.00–6.00 s"); a recording made
    now by its microphone."""
    if not cap.source.startswith("file: "):
        return cap.source
    name = Path(cap.source[len("file: "):]).name
    whole = cap.file_duration_s
    if cap.offset_s > 0 or (whole is not None and cap.duration < whole - 0.5 / cap.fs):
        return f"{name}, {cap.offset_s:.2f}–{cap.offset_s + cap.duration:.2f} s"
    return name


def render_png(cap: Capture, view: ViewSettings, colours: dict, path: str | None, tag: str,
               note: str = "", recognized: dict | None = None) -> Path:
    """The same picture the app shows for a recording, saved as PNG (rendered offscreen). `colours`:
    {"mode": ABSOLUTE/TONES/CHANGES/UNUSUAL, "range": (lo, hi), "fit" or "auto" (optional; default: the mode's
    standard range), "baseline": (t0, t1) seconds (Changes; default: the recording's "baseline" marker),
    "normal": (freqs_hz, level_db) (Unusual; default: the recording's own 20th percentile per pitch), "display": a
    display.Display or its dict (palette, units, A-weighting, …; default: Display())}.
    `recognized` (a recognize_sounds result) adds the lanes of recognised sounds along the top. `note` (default:
    picture_note) names the sound in the strip under the tone."""
    app = qt_app(offscreen=True)
    from PySide6.QtCore import Qt

    from .recording_window import RecordingCanvas
    canvas = RecordingCanvas(interactive=False)
    canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    canvas.resize(1400, 760)
    canvas.note = note or picture_note(cap)
    canvas.colours = dict(colours)
    canvas.set_audio(cap.samples, cap.fs, cap.markers)
    canvas.show()
    app.processEvents()
    try:
        canvas.set_view(view)
    except ValueError as e:
        raise LabError(str(e)) from e
    app.processEvents()
    canvas.set_colors(canvas.colours)
    canvas.set_sounds(recognized)
    for _ in range(2):          # the axes re-lay out after the last changes (labels, widths), then the picture
        app.processEvents()
    out = Path(path) if path else audio_io.capture_path(PICTURES, tag, ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with audio_io.removed_on_error(out, remove=not path):   # never leave an empty claimed file behind
            audio_io.save_image(canvas.grab(), out)
    except OSError as e:
        raise LabError(str(e)) from e
    finally:
        canvas.close()
    return out.resolve()


# ---- the screen-leak experiment ------------------------------------------------------------------

def pick_screen(screen: int | None):
    """(index, QScreen) of monitor number `screen` (1 = first); by default the first that isn't the main one."""
    qt_app(offscreen=False)
    from PySide6.QtGui import QGuiApplication
    monitors = QGuiApplication.screens()
    if screen is None:
        index = next((i for i, s in enumerate(monitors) if s != QGuiApplication.primaryScreen()), 0)
    elif 1 <= screen <= len(monitors):
        index = screen - 1
    else:
        raise LabError(f"There are {len(monitors)} screens; pick 1 to {len(monitors)}.")
    return index, monitors[index]


def zebra(screen: int | None = None, hold_s: float = 4.0, cycles: int = 1, device: str | None = None,
          channel: int = 1, rate: int | None = None, settle_s: float = 0.5) -> tuple[Capture, dict]:
    """Show stripe patterns full screen on one monitor while recording, then check each pattern for a
    tone where the screen's row rate predicts one. Opens a full-screen window on that monitor."""
    app = qt_app(offscreen=False)
    from PySide6.QtCore import QEventLoop, QTimer

    from .zebra import PERIODS, ScreenInfo, ZebraScreen, screen_label
    index, target = pick_screen(screen)
    if not 1 <= cycles <= 5 or not 1 <= hold_s <= 30:
        raise LabError("cycles must be 1-5 and hold 1-30 seconds.")
    info = ScreenInfo.of(target)
    dev = find_input(device)
    rate = pick_rate(dev, rate)
    if not 1 <= channel <= dev.channels:
        raise LabError(f"{dev.name} has {dev.channels} channel(s); channel {channel} doesn't exist.")
    try:
        inp = LiveInput(dev, rate, channel - 1)
    except Exception as e:
        raise LabError(f"Couldn't open {dev.name}: {e}") from e
    total = len(PERIODS) * cycles
    chunks: list[np.ndarray] = []
    got = 0
    boundaries: list[tuple[int, object]] = []
    win = ZebraScreen(target, hold_s, rate / 2)
    loop = QEventLoop()

    def drain() -> None:
        nonlocal got
        x = inp.read()
        if len(x):
            chunks.append(x)
            got += len(x)

    def on_pattern(pattern) -> None:
        drain()
        boundaries.append((got, pattern))
        if len(boundaries) > total:
            win.close()

    win.patternChanged.connect(on_pattern)
    win.closed.connect(loop.quit)
    pump = QTimer()
    pump.setInterval(20)
    pump.timeout.connect(drain)
    pump.start()
    QTimer.singleShot(int((total * hold_s + 15) * 1000), win.close)
    try:
        win.start()
        loop.exec()
    finally:
        pump.stop()
        drain()
        inp.close()
    app.processEvents()

    x = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    shown = boundaries[:total]
    cap = Capture(x, rate, f"microphone: {dev.name}", [Marker(s / rate, p.label) for s, p in shown], channel)
    ta = ToneAnalyzer(rate)
    segments: dict[int, list[np.ndarray]] = {}
    seconds: dict[int, float] = {}
    for i, (start, pattern) in enumerate(shown):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else got
        segments.setdefault(pattern.period, []).append(x[start + int(settle_s * rate):end])
        seconds[pattern.period] = seconds.get(pattern.period, 0.0) + (end - start) / rate
    white_power = _mean_power(ta, segments.get(0, []))
    results = []
    for period in PERIODS[1:]:
        lo, hi = info.expected(period)
        entry: dict = {"stripes_px": period, "expected_hz": [round(lo), round(hi)]}
        power = _mean_power(ta, segments.get(period, []))
        if lo > rate / 2:
            entry["status"] = f"above what the mic can record ({rate / 2:,.0f} Hz max)"
        elif power is None:
            entry["status"] = "not shown (the stripes were closed early)"
        else:
            found = ta.best_in(power, lo * 0.995, hi * 1.005)
            entry["seconds"] = round(seconds[period], 1)
            entry["strongest_in_band"] = tone_dict(found)
            vs_white = None
            if white_power is not None and found is not None:
                vs_white = round(found.level_db - ta.level_at(white_power, found.freq), 1)
            entry["vs_plain_white_db"] = vs_white
            entry["leak_detected"] = bool(found is not None and found.prominence_db >= FOUND_DB
                                          and (vs_white is None or vs_white >= 6))
        results.append(entry)
    leaking = [r["stripes_px"] for r in results if r.get("leak_detected")]
    report = {
        "screen": {"number": index + 1, "label": screen_label(index, target), "rows": info.rows,
                   "refresh_hz": round(info.refresh, 2)},
        "completed": len(boundaries) > total, "hold_s": hold_s, "cycles": cycles,
        "patterns": results, "leaking_stripes_px": leaking,
        "verdict": (f"Leak found for stripes of {', '.join(map(str, leaking))} px: the monitor's electronics "
                    "hum at the predicted frequency." if leaking else
                    "No leak found: no tone stood out in the predicted bands. Move the mic closer to the "
                    "monitor's back or power supply, lower the brightness, or try another monitor."),
    }
    return cap, report
