"""Room map sound: the speakers and the mic for one room-map session, meeting roommap's capture alignment contract.

Speakers on the G-Track's headphone jack: one duplex stream on the G-Track, so mic and speakers share a clock
("duplex"; its direct monitoring must be off). Anything else: an output and an input stream, both open all session,
each counting its frames ("separate"; the start and end calibrations let the engine follow the drift).
The mic records continuously into a ring. `RoomAudio.play` queues a stereo program (column 0 = left speaker) that
starts at the next output block; its `Take.capture` is the mic frames from the same frame index once recorded.
Audio callbacks only copy samples and update counters.
"""

from __future__ import annotations

import collections
import threading

import numpy as np
import sounddevice as sd

from . import audio_io
from .audio_io import WASAPI, Device

GTRACK = "G-Track"
GTRACK_WARNING = "Turn the G-Track's direct monitoring off, or the mic hears its own feed."
DUPLEX, SEPARATE = "duplex", "separate"         # same values as roommap.DUPLEX / roommap.SEPARATE
LATENCY_S = 0.1                                 # buffer asked of each stream (the engine allows 0.35 s in total)
RING_S = 40.0                                   # mic seconds kept (longer than any program)


class RoomAudioError(RuntimeError):
    """A plain-English reason the speakers or the mic couldn't be used."""


def output_devices(every_driver: bool = False) -> list[Device]:
    """Speakers and headphones (`Device.channels` = output channels). Like `audio_io.input_devices`: one entry
    per device through WASAPI unless `every_driver`."""
    apis = sd.query_hostapis()
    found = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] <= 0 or d["name"].startswith(("Microsoft Sound Mapper", "Primary Sound Driver")):
            continue
        found.append(Device(i, d["name"], apis[d["hostapi"]]["name"], int(d["max_output_channels"]),
                            int(d["default_samplerate"])))
    if not every_driver:
        return [d for d in found if d.api == WASAPI] or [d for d in found if d.api == "MME"] or found
    rank = {api: i for i, api in enumerate(audio_io.API_ORDER)}
    return sorted(found, key=lambda d: (rank.get(d.api, len(rank)), d.name.lower()))


def default_output(devices: list[Device] | None = None) -> Device | None:
    """The Windows default speakers (`audio_io.output_device()`), as a Device (from `devices` when listed)."""
    out = audio_io.output_device()
    if out is None:
        return None
    index, name, rate, channels = out
    for d in devices or []:
        if d.index == index:
            return d
    return Device(index, name, WASAPI, channels, rate)


def is_gtrack(device: Device | None) -> bool:
    return device is not None and GTRACK.lower() in device.name.lower()


def clock_for(output: Device | None) -> str:
    """"duplex" when the speakers hang off the G-Track's headphone jack, else "separate"."""
    return DUPLEX if is_gtrack(output) else SEPARATE


def gtrack_input(output: Device, mic: Device | None) -> Device | None:
    """The G-Track's own mic input for a duplex stream (same driver as `output` preferred), else `mic`."""
    found = [d for d in audio_io.input_devices(every_driver=True) if is_gtrack(d)]
    found.sort(key=lambda d: d.api != output.api)
    if mic is not None and is_gtrack(mic) and mic.api == output.api:
        return mic
    return found[0] if found else mic


def clock_text(clock: str) -> str:
    if clock == DUPLEX:
        return ("Shared clock: the speakers play through the G-Track's headphone jack, so they and the mic run on "
                "one clock.")
    return ("Separate clocks: the speakers and the mic are different devices, so their clocks drift a little. "
            "The start and end calibrations measure that.")


class Take:
    """One program played and recorded. `done` is set once `capture` (float32 (n,), the mic frames from the
    frame aligned with program sample 0) is ready, or `error` says why it never will be."""

    def __init__(self, program: np.ndarray, frames: int, fs: int):
        self.program = program
        self.frames = int(frames)
        self.fs = int(fs)
        self.start: int | None = None           # output frame index where program sample 0 was played
        self.capture: np.ndarray | None = None
        self.error = ""
        self.glitches = 0                       # dropped or late blocks (input overflows / output underflows)
        self._glitch0 = 0
        self.recorded = 0                       # mic frames recorded so far
        self.done = threading.Event()

    @property
    def start_s(self) -> float:
        """When program frame 0 was played, on the playback clock (s since the session's streams opened)."""
        return 0.0 if self.start is None else self.start / self.fs

    @property
    def progress(self) -> float:
        return min(1.0, self.recorded / max(self.frames, 1))


class RoomAudio:
    """The streams of one room-map session: open() at the session's start, close() at its end."""

    def __init__(self, output: Device, mic: Device, mic_channel: int = 0, fs: int | None = None):
        self.output = output
        self.clock = clock_for(output)
        self.mic = gtrack_input(output, mic) if self.clock == DUPLEX else mic
        if self.mic is None:
            raise RoomAudioError("No microphone found.")
        self.channel = min(max(int(mic_channel), 0), max(self.mic.channels - 1, 0)) if self.mic is mic else 0
        self.fs = int(fs or output.default_rate)
        self.warning = GTRACK_WARNING if self.clock == DUPLEX else ""
        self.ring = np.zeros(int(RING_S * self.fs), np.float32)
        self.in_n = 0                   # mic frames recorded since the input (or duplex) stream opened
        self.out_n = 0                  # frames played since the output (or duplex) stream opened
        self.overflows = 0
        self.underflows = 0
        self._pending: collections.deque[Take] = collections.deque()
        self._playing: Take | None = None
        self._waiting: list[Take] = []  # started, capture not complete yet (added and removed under _lock)
        self._lock = threading.Lock()
        self._streams: list = []

    # ---- streams ---------------------------------------------------------------------------------------
    @property
    def is_open(self) -> bool:
        return bool(self._streams)

    @property
    def alive(self) -> bool:
        return self.is_open and all(s.active for s in self._streams)

    def open(self) -> None:
        if self._streams:
            return
        if self.output.channels < 2:
            raise RoomAudioError(f"{self.output.name} has one channel: the room map needs two speakers (stereo).")
        extra_in, extra_out = audio_io._output_extra(self.mic.index), audio_io._output_extra(self.output.index)
        try:
            if self.clock == DUPLEX:
                extra = None if extra_in is None and extra_out is None else (extra_in, extra_out)
                s = sd.Stream(device=(self.mic.index, self.output.index), channels=(self.mic.channels, 2),
                              samplerate=self.fs, dtype="float32", latency=LATENCY_S, callback=self._duplex,
                              extra_settings=extra)
                self._streams = [s]
                s.start()
            else:
                mic = sd.InputStream(device=self.mic.index, channels=self.mic.channels, samplerate=self.fs,
                                     dtype="float32", latency=LATENCY_S, callback=self._input,
                                     extra_settings=extra_in)
                out = sd.OutputStream(device=self.output.index, channels=2, samplerate=self.fs, dtype="float32",
                                      latency=LATENCY_S, callback=self._output, extra_settings=extra_out)
                self._streams = [mic, out]
                mic.start()             # the mic first: its frame P is then never later than the speakers' P
                out.start()
        except Exception as e:
            self.close()
            raise RoomAudioError(f"Couldn't open the speakers and the mic: {e}") from e

    def close(self) -> None:
        streams, self._streams = self._streams, []
        for s in streams:
            try:
                s.abort()
            finally:
                s.close()
        with self._lock:
            takes = list(self._pending) + ([self._playing] if self._playing else []) + self._waiting
            self._pending.clear()
            self._playing = None
            self._waiting = []
        for t in takes:
            if not t.done.is_set():
                t.error = "The session's sound stopped before the recording finished."
                t.done.set()

    # ---- playing -----------------------------------------------------------------------------------------
    def play(self, program: np.ndarray, frames: int | None = None) -> Take:
        """Queue a stereo program (n, 2); record `frames` (default n) mic frames from its first frame."""
        program = np.ascontiguousarray(program, np.float32)
        if program.ndim != 2 or program.shape[1] != 2:
            raise RoomAudioError("Room map programs are stereo (left, right).")
        take = Take(program, len(program) if frames is None else frames, self.fs)
        if take.frames > len(self.ring) - 5 * self.fs:
            raise RoomAudioError("That program is too long to record in one go.")
        if not self.alive:
            raise RoomAudioError("The speakers and the mic aren't open (start the session first).")
        with self._lock:
            self._pending.append(take)
        return take

    @property
    def busy(self) -> bool:
        return bool(self._pending) or self._playing is not None or bool(self._waiting)

    # ---- callbacks (PortAudio's thread) ------------------------------------------------------------------
    def _write_out(self, outdata: np.ndarray, frames: int) -> None:
        outdata.fill(0)
        n = self.out_n
        if self._playing is None and self._pending:
            with self._lock:
                if self._pending:
                    t = self._pending.popleft()
                    t.start = n
                    t._glitch0 = self.overflows + self.underflows
                    self._playing = t
                    self._waiting.append(t)
        t = self._playing
        if t is not None:
            k = n - t.start
            seg = t.program[k:k + frames]
            outdata[:len(seg), :2] = seg
            if k + frames >= len(t.program):
                self._playing = None
        self.out_n = n + frames

    def _record(self, indata: np.ndarray, frames: int) -> None:
        x = indata[:, self.channel]
        n, size = self.in_n, len(self.ring)
        i = n % size
        first = min(frames, size - i)
        self.ring[i:i + first] = x[:first]
        if first < frames:
            self.ring[:frames - first] = x[first:]
        self.in_n = n = n + frames
        if not self._waiting:
            return
        for t in list(self._waiting):
            if t.start is None:
                continue
            t.recorded = max(0, n - t.start)
            if n >= t.start + t.frames:
                idx = (t.start + np.arange(t.frames)) % size
                t.capture = self.ring[idx].copy()
                t.glitches = self.overflows + self.underflows - t._glitch0
                with self._lock:
                    self._waiting.remove(t)
                t.done.set()

    def _status(self, status) -> None:
        if status:
            if status.input_overflow:
                self.overflows += 1
            if status.output_underflow:
                self.underflows += 1

    def _duplex(self, indata, outdata, frames, time_info, status) -> None:
        self._status(status)
        self._write_out(outdata, frames)        # program frame 0 goes out in this block …
        self._record(indata, frames)            # … and this block's mic frames are its capture[0:]

    def _output(self, outdata, frames, time_info, status) -> None:
        self._status(status)
        self._write_out(outdata, frames)

    def _input(self, indata, frames, time_info, status) -> None:
        self._status(status)
        self._record(indata, frames)
