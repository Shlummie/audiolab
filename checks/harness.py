"""Check harness: Audio Lab offscreen and silent, fed by synthetic sound, with its data folders in a temp folder.

Import it FIRST in every check, before anything from audiolab: it switches Qt offscreen and makes sure nothing
reaches the speakers, the mic or user files.
- Speakers: every sounddevice stream is a `FakeStream`; while started, a thread calls its callback in real time (or
  `SPEED[0]` times faster), keeps what it plays in `stream.played` and feeds it input from `INPUT[0](n0, frames,
  channels)` (silence by default). `sd.play`, `sd.rec` and `sd.playrec` raise; `audio_io.output_device()` is fake
  speakers.
- Microphone: `audio_io.LiveInput` (and every module's imported copy) is a `FakeInput` delivering `SIGNAL[0](n0, n)`
  in real time; the input device list is one synthetic mic.
- Files: `paths.RECORDINGS`, `PICTURES`, `SPOOFS` and `SETTINGS_FILE` (and imported copies) point into `TMP`, so
  code must build data folders from `paths.RECORDINGS` at call time.

Run a check from the repo root: `.venv\\Scripts\\python.exe checks\\<name>.py`; it prints one JSON object
(`report`) and exits 0 when it passed, 1 when it failed.
"""

from __future__ import annotations

import atexit
import importlib
import json
import os
import pkgutil
import queue
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("AUDIOLAB_UNDER_TEST", HERE.parent)).resolve()    # the folder whose code is tested
sys.path.insert(0, str(REPO))
os.environ["PYTHONPATH"] = str(REPO)        # child processes (the CPU load helper) import the same code
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
TMP = Path(tempfile.mkdtemp(prefix="audiolab-check-"))
if not os.environ.get("AUDIOLAB_KEEP_TMP"):          # registered first, so it runs last at exit
    atexit.register(shutil.rmtree, TMP, ignore_errors=True)

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402

FS = 48000
BLOCK = 480
SPEED = [1.0]                                # FakeStream callbacks run this many times faster than real time
INPUT = [lambda n0, frames, channels: np.zeros((frames, channels), np.float32)]   # what fake streams record
STREAMS: list[FakeStream] = []               # every fake stream opened so far


class _TimeInfo:
    def __init__(self, now: float, latency: float):
        self.currentTime = now
        self.inputBufferAdcTime = now - latency
        self.outputBufferDacTime = now + latency


class FakeStream:
    """Stands in for sounddevice's streams without touching any device (see the module docstring)."""

    kind = "output"

    def __init__(self, samplerate=None, blocksize=None, device=None, channels=None, dtype=None, latency=None,
                 extra_settings=None, callback=None, finished_callback=None, **_ignored):
        self.samplerate = float(samplerate or FS)
        self.blocksize = int(blocksize or 0)
        self.device = device
        if isinstance(channels, (tuple, list)):
            self.in_channels, self.out_channels = int(channels[0]), int(channels[1])
        else:
            n = int(channels or (1 if self.kind == "input" else 2))
            self.in_channels = n if self.kind in ("input", "duplex") else 0
            self.out_channels = n if self.kind in ("output", "duplex") else 0
        self.channels = channels if channels is not None else (self.out_channels or self.in_channels)
        self.dtype = dtype or "float32"
        self.latency = 0.01 if latency is None or isinstance(latency, str) else float(latency)
        self.callback, self.finished_callback = callback, finished_callback
        self.frames_done = 0
        self.played: list[np.ndarray] = []
        self.active = self.stopped = self.closed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = time.perf_counter()
        STREAMS.append(self)

    # -- sounddevice's stream API --------------------------------------------------------------------
    def start(self) -> None:
        if self.active:
            return
        self._stop.clear()
        self.active, self.stopped = True, False
        self._t0 = time.perf_counter() - self.frames_done / (self.samplerate * SPEED[0])
        self._thread = threading.Thread(target=self._run, daemon=True, name="fake audio stream")
        self._thread.start()

    def stop(self, ignore_errors: bool = True) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self.active, self.stopped = False, True

    abort = stop

    def close(self, ignore_errors: bool = True) -> None:
        self.stop()
        self.closed = True

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def time(self) -> float:
        return time.perf_counter()

    cpu_load = 0.0

    # -- the fake device ----------------------------------------------------------------------------
    def _run(self) -> None:
        frames = self.blocksize or BLOCK
        finished = False
        while not self._stop.is_set():
            due = self._t0 + (self.frames_done + frames) / (self.samplerate * SPEED[0])
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            if self._stop.is_set():
                break
            status = sd.CallbackFlags()
            info = _TimeInfo(time.perf_counter(), self.latency)
            outdata = np.zeros((frames, self.out_channels), np.float32) if self.out_channels else None
            indata = None
            if self.in_channels:
                indata = np.asarray(INPUT[0](self.frames_done, frames, self.in_channels), np.float32)
                indata = indata.reshape(frames, self.in_channels)
            try:
                if self.kind == "output":
                    self.callback(outdata, frames, info, status)
                elif self.kind == "input":
                    self.callback(indata, frames, info, status)
                else:
                    self.callback(indata, outdata, frames, info, status)
            except sd.CallbackStop:
                finished = True
            except sd.CallbackAbort:
                outdata, finished = None, True
            if outdata is not None:
                self.played.append(outdata.copy())
            self.frames_done += frames
            if finished:
                break
        self.active = False
        if finished and self.finished_callback is not None:
            self.finished_callback()


class FakeOutputStream(FakeStream):
    kind = "output"


class FakeInputStream(FakeStream):
    kind = "input"


class FakeDuplexStream(FakeStream):
    kind = "duplex"


def _blocked(*_args, **_kwargs):
    raise RuntimeError("checks/harness.py: playing or recording through sounddevice directly is blocked")


sd.OutputStream = sd.RawOutputStream = FakeOutputStream
sd.InputStream = sd.RawInputStream = FakeInputStream
sd.Stream = sd.RawStream = FakeDuplexStream
sd.play = sd.rec = sd.playrec = _blocked

import audiolab  # noqa: E402

assert Path(audiolab.__file__).resolve().is_relative_to(REPO), audiolab.__file__

from audiolab import audio_io, paths  # noqa: E402
from audiolab.audio_io import Device  # noqa: E402


class FakeInput:
    """Stands in for LiveInput: a thread delivers `signal(n0, n)` blocks in real time, like PortAudio's
    callback. `audio_now()` is the sound's clock (seconds of sound produced by now)."""

    def __init__(self, device=None, rate=FS, channel=1, signal=None):
        self.device, self.rate, self.channel = device, rate, channel
        self.overflows = 0
        self.signal = signal or SIGNAL[0]
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        self.t0 = time.perf_counter()
        self.sent = 0
        self.late: list[float] = []         # how late each block was delivered (s)
        self._thread = threading.Thread(target=self._run, daemon=True, name="fake mic")
        self._thread.start()

    def audio_now(self) -> float:
        return time.perf_counter() - self.t0

    def _run(self) -> None:
        while not self._stop.is_set():
            due = self.t0 + (self.sent + BLOCK) / (self.rate * SPEED[0])
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            self.late.append(time.perf_counter() - due)
            self._queue.put(np.asarray(self.signal(self.sent, BLOCK), np.float32))
            self.sent += BLOCK

    def read(self) -> np.ndarray:
        chunks = []
        while True:
            try:
                chunks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    def close(self) -> None:
        self._stop.set()


_rng = np.random.default_rng(1)


def room(n0: int, n: int) -> np.ndarray:
    """Quiet room noise plus a few steady tones."""
    t = (n0 + np.arange(n)) / FS
    x = 0.002 * _rng.standard_normal(n)
    for f, a in ((120.0, 0.004), (1000.0, 0.002), (3100.0, 0.001), (9000.0, 0.0005)):
        x += a * np.sin(2 * np.pi * f * t)
    return x


SIGNAL = [room]
DEVICE = Device(0, "Synthetic mic", audio_io.WASAPI, 1, FS)
_FOLDERS = {"RECORDINGS": TMP / "recordings", "PICTURES": TMP / "pictures", "SPOOFS": TMP / "spoofs",
            "SETTINGS_FILE": TMP / "settings.ini"}


IMPORT_ERRORS: dict[str, str] = {}          # audiolab modules that failed to import (reported, not fatal)


def _import_all() -> list:
    """Every audiolab module (so imported copies of paths and LiveInput can be redirected too). A module
    that fails to import is listed in IMPORT_ERRORS and on stderr; the check carries on without it."""
    mods = []
    for info in pkgutil.iter_modules(audiolab.__path__):
        if info.name in ("__main__", "mcp_server"):
            continue
        try:
            mods.append(importlib.import_module(f"audiolab.{info.name}"))
        except Exception as e:
            if info.name not in IMPORT_ERRORS:
                IMPORT_ERRORS[info.name] = f"{type(e).__name__}: {e}"
                print(f"checks/harness.py: audiolab.{info.name} failed to import: {e}", file=sys.stderr)
    return mods


def patch() -> None:
    """Redirect data folders, fake the mic and the speakers. Safe to call more than once."""
    for mod in [paths, *_import_all()]:
        for name, value in _FOLDERS.items():
            if hasattr(mod, name):
                setattr(mod, name, value)
        if getattr(mod, "LiveInput", None) is not None:
            mod.LiveInput = lambda d=None, r=FS, c=1: FakeInput(d, r, c, SIGNAL[0])
    for folder in ("RECORDINGS", "PICTURES", "SPOOFS"):
        _FOLDERS[folder].mkdir(parents=True, exist_ok=True)
    audio_io.input_devices = lambda every_driver=False: [DEVICE]
    audio_io.default_input = lambda devices: devices[0] if devices else None
    audio_io.supported_rates = lambda device: [FS]
    audio_io.output_device = lambda: (999, "Fake speakers (checks)", FS, 2)
    audio_io._output_extra = lambda index: None          # the fake speakers need no WASAPI settings


def app():
    from audiolab.lab import qt_app
    return qt_app(offscreen=True)


def make_window(signal=room, size=(2560, 1400)):
    """The live window, offscreen, fed by `signal`, with settings in a fresh temp file."""
    SIGNAL[0] = signal
    patch()
    from audiolab import live_window
    a = app()
    win = live_window.LiveWindow(TMP / f"settings-{time.perf_counter_ns()}.ini")
    win.resize(*size)
    win.show()
    a.processEvents()
    return win


def run_for(seconds: float, during=None, every_ms: int = 16) -> None:
    """Spin the Qt event loop for `seconds`; `during(t)` is called every `every_ms` meanwhile."""
    from PySide6.QtCore import QEventLoop, QTimer
    loop = QEventLoop()
    t0 = time.perf_counter()
    poke = None
    if during is not None:
        poke = QTimer()
        poke.setInterval(every_ms)
        poke.timeout.connect(lambda: during(time.perf_counter() - t0))
        poke.start()
    QTimer.singleShot(int(seconds * 1000), loop.quit)
    loop.exec()
    if poke is not None:
        poke.stop()


class GilWatch:
    """A thread that wants to run every 2 ms; long gaps mean something held the interpreter (the audio
    callback would have waited as long)."""

    def __init__(self):
        self.gaps: list[float] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        last = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(0.002)
            now = time.perf_counter()
            self.gaps.append(now - last)
            last = now

    def stop(self) -> np.ndarray:
        self._stop.set()
        return np.array(self.gaps)


def median(xs) -> float:
    return float(np.median(xs)) if len(xs) else float("nan")


def pct(xs, q) -> float:
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def room_response(fs: int, rt60_s: float, distance_m: float, gain_db: float = -10.0, volume_m3: float = 50.0,
                  directivity: float = 2.0, seed: int = 0) -> np.ndarray:
    """A simple room impulse response: the direct sound (gain_db at 1 m, falling 6 dB per doubling of distance)
    and a diffuse tail decaying 60 dB in rt60_s, as strong as the direct sound at the critical distance
    0.057 sqrt(directivity x volume / rt60)."""
    rng = np.random.default_rng(seed)
    g = 10 ** (gain_db / 20)
    delay = round(distance_m / 343.0 * fs)
    n = delay + int(1.2 * rt60_s * fs)
    h = np.zeros(n)
    h[delay] = g / distance_m
    rc = 0.057 * np.sqrt(directivity * volume_m3 / rt60_s)
    t = np.arange(n - delay - 1) / fs
    tail = rng.standard_normal(len(t)) * np.exp(-6.91 * t / rt60_s) * (1 - np.exp(-t / 0.003))
    tail *= (g / rc) / np.sqrt(float(np.sum(tail * tail)))
    h[delay + 1:] += tail
    return h


def pink_noise(n: int, fs: int, dbfs: float, seed: int = 0) -> np.ndarray:
    """n samples of pink-ish room noise (pink above 50 Hz) at dbfs RMS (20 log10 RMS)."""
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec /= np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / fs), 50.0))
    noise = np.fft.irfft(spec, n)
    return noise * (10 ** (dbfs / 20) / np.sqrt(float(np.mean(noise * noise))))


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def report(check: str, passed: bool, **facts) -> None:
    """Print the result as one JSON object, close any windows, remove this run's temp folder (kept when
    AUDIOLAB_KEEP_TMP is set) and exit (0 = passed, 1 = failed)."""
    print(json.dumps({"check": check, "passed": bool(passed), **facts}, indent=1, default=_jsonable))
    sys.stdout.flush()
    from PySide6.QtWidgets import QApplication
    qapp = QApplication.instance()
    if qapp is not None:            # leaving windows open makes Qt crash on the way out
        for w in qapp.topLevelWidgets():
            w.close()
        qapp.processEvents()
    raise SystemExit(0 if passed else 1)


patch()
