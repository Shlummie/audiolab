"""The live analysis thread: everything the live window computes, off the GUI thread.

It drains the microphone, feeds the timeline and any sinks (a recording, a running experiment), re-analyses
history after a settings change, keeps the live picture coloured (live_picture.py) and publishes a `Frame`.
The GUI takes the newest frame each redraw; frames it never took are dropped. A sink whose `write` fails moves
from `sinks` to `failed_sinks` for the GUI to close and report. With no timeline the mic is still drained.
`last_audio` is when the mic last delivered sound, so the GUI can tell a mic that stopped (unplugged) from silence.
The GUI holds `lock` whenever it touches the timeline, the input or the sinks; it never waits for more than
one analysis step."""

from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass

import numpy as np

from .dsp import Tone
from .live_picture import Geometry, LivePicture
from .spectrum_panel import latest_column

STEP_IDLE_S = 0.003             # nothing new from the mic: look again this soon
PICTURE_EVERY_S = 1 / 60        # the picture's newest columns, at most this often
SPECTRUM_EVERY_S = 1 / 30       # the spectrum and readout
TONE_EVERY_S = 0.1              # the strongest-tone search
BACKFILL_EVERY_S = (1 / 30, 0.1)   # a chunk of re-analysed history: while it shows, once it is off screen


@dataclass(frozen=True)
class Frame:
    seq: int
    newest: float                       # the newest column's time (column clock)
    now: float                          # the newest sample's time
    spectrum: np.ndarray | None         # absolute level on the grid rows, averaged over smooth_s
    power: np.ndarray | None            # the tone finder's last ~0.5 s
    strongest: Tone | None
    filling: bool                       # older history is still being re-analysed
    filled_from: float
    latest: np.ndarray | None = None    # the newest analysis column (dB/Hz on the grid rows): the panel's default


class LiveEngine:
    def __init__(self):
        self.lock = threading.RLock()
        self.picture = LivePicture()
        self.input = None                   # LiveInput: read() and close()
        self.timeline = None                # live_window.Timeline
        self.sinks: list = []               # objects with write(samples): a recording, an experiment
        self.failed_sinks: list[tuple[object, str]] = []    # (sink, error) taken out of `sinks`: for the GUI
        self.request: tuple[Geometry, np.ndarray, tuple] | None = None   # what the GUI wants drawn
        self.paused_now: float | None = None    # paused: the frozen picture's right edge
        self.span = 20.0                    # seconds on screen (backfill hurries while it shows)
        self.frame: Frame | None = None
        self.error = ""
        self.timings: dict[str, deque] = {k: deque(maxlen=4000) for k in ("feed", "picture", "spectrum")}
        self._peak: float | None = None
        self.last_audio = time.monotonic()  # when the input last delivered samples (the GUI resets it on a new input)
        self._seq = 0
        self._last = {"picture": 0.0, "spectrum": 0.0, "tone": 0.0, "backfill": 0.0}
        self._strongest: Tone | None = None
        self._power: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="audiolab analysis", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(2.0)

    def take_peak(self) -> float | None:
        """The loudest sample since the last call (0 = silence; None = no sound arrived)."""
        peak, self._peak = self._peak, None
        return peak

    def forget(self) -> None:
        """A new timeline or settings: drop what was published for the old one."""
        with self.lock:
            self.frame = None
            self._strongest, self._power = None, None
            self._last = dict.fromkeys(self._last, 0.0)

    # ---- the thread ------------------------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                worked = self._step()
            except Exception:
                self.error = traceback.format_exc(limit=4)
                worked = False
                time.sleep(0.1)
            if not worked:
                time.sleep(STEP_IDLE_S)

    def _step(self) -> bool:
        with self.lock:
            inp, tl = self.input, self.timeline
            if inp is None:
                return False
            if tl is None:                      # nothing analyses this input (yet): don't let its sound pile up
                if len(inp.read()):
                    self.last_audio = time.monotonic()
                    return True
                return False
            t = time.perf_counter()
            x = inp.read()
            worked = bool(len(x))
            if worked:
                self.last_audio = time.monotonic()
                tl.feed(x)
                for sink in list(self.sinks):
                    try:
                        sink.write(x)
                    except Exception as e:      # a failing sink (a full disk) is dropped; the rest carry on
                        self.sinks.remove(sink)
                        self.failed_sinks.append((sink, traceback.format_exception_only(e)[-1].strip()))
                self._peak = max(self._peak or 0.0, float(np.max(np.abs(x))))
                self.timings["feed"].append(time.perf_counter() - t)
            if tl.filling:
                shown = tl.filled_from_s > tl.store.newest_s - self.span
                if t - self._last["backfill"] >= BACKFILL_EVERY_S[0 if shown else 1]:
                    tl.backfill()
                    self._last["backfill"] = t
                    worked = True
            if self.request is not None and t - self._last["picture"] >= PICTURE_EVERY_S:
                geom, lut, lut_key = self.request
                now = self.paused_now if tl.paused and self.paused_now is not None else tl.store.newest_s
                t1 = time.perf_counter()
                if self.picture.update(tl.store, geom, lut, lut_key, now):
                    self.timings["picture"].append(time.perf_counter() - t1)
                    worked = True
                self._last["picture"] = t
            if t - self._last["spectrum"] >= SPECTRUM_EVERY_S and not tl.paused:
                t1 = time.perf_counter()
                self._publish(tl, t)
                self.timings["spectrum"].append(time.perf_counter() - t1)
                self._last["spectrum"] = t
            return worked

    def _publish(self, tl, t: float) -> None:
        spectrum, power = tl.analyzer.spectrum("fast"), tl.tones.power()
        if t - self._last["tone"] >= TONE_EVERY_S:
            self._strongest = tl.tones.strongest(power, tl.view.fmin, tl.view.fmax)
            self._last["tone"] = t
        self._seq += 1
        self.frame = Frame(self._seq, tl.store.newest_s, tl.now, spectrum, power, self._strongest, tl.filling,
                           tl.filled_from_s, latest_column(tl.store))
