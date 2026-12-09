"""Guided experiment runs without the app: record the mic while switching the stimulus on and off on the
protocol's schedule, analyse the rhythm (rhythm.py), and keep the audio, its markers, the result and the
picture together in recordings/.

The phases use the actual switch times (counted in recorded samples), not the planned ones. Everything is
switched off at the end, on an error and on Ctrl+C: tone off, CPU idle, stripes closed.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np

from . import audio_io, lab, rhythm, spoof, transmitter
from .audio_io import ClipPlayer, LiveInput, Marker
from .display import Display
from .experiments import BY_KEY, LOAD, PERSON, SPOOF, STRIPES, TONE, Experiment, Protocol, ToneSetup
from .lab import LabError
from .paths import RECORDINGS

MAX_ROUNDS = 20
MAX_PHASE_S = 300.0
MAX_BASELINE_S = 120.0
POLL_S = 0.01


# ---- stimuli -------------------------------------------------------------------------------------

class Stimulus:
    """What switches on and off during a run. This one does nothing (a person follows the phase tasks);
    tests can pass their own."""

    stopped = False             # the user ended it early (closed the stripes)

    def prepare(self) -> None:
        """Get ready before recording starts (the CPU helper, a window, a sound)."""

    def set_on(self, on: bool) -> None:
        """Switch on or off."""

    def poll(self) -> None:
        """Called about every 10 ms while recording."""

    def close(self) -> None:
        """Switch everything off for good."""


class LoadStimulus(Stimulus):
    def __init__(self, priority: str = "below_normal"):
        from .cpuload import CpuLoad
        try:
            self.cpu = CpuLoad(priority)
        except ValueError as e:
            raise LabError(str(e)) from e

    def prepare(self) -> None:
        try:
            self.cpu.prepare()
        except RuntimeError as e:
            raise LabError(str(e)) from e

    def set_on(self, on: bool) -> None:
        self.cpu.set_busy(on)

    def close(self) -> None:
        try:
            self.cpu.set_busy(False)
        finally:
            self.cpu.shutdown()


class ToneStimulus(Stimulus):
    """A tone or sweep: while on, or throughout (`always`, the sonar's tone)."""

    def __init__(self, tone: ToneSetup, always: bool):
        self.player = lab._player(tone)
        self.always = always

    def _start(self) -> None:
        try:
            self.player.start()
        except RuntimeError as e:
            raise LabError(str(e)) from e

    def prepare(self) -> None:
        if self.always:
            self._start()

    def set_on(self, on: bool) -> None:
        if self.always:
            return
        if on:
            self._start()
        else:
            self.player.stop()

    def poll(self) -> None:
        if not self.player.playing:
            self.player.poll()

    def close(self) -> None:
        self.player.stop()
        time.sleep(0.08)
        self.player.close()


class SpoofStimulus(Stimulus):
    """A spoof clip (default settings, -30 dB) played from the start during each on phase."""

    def __init__(self, shape: spoof.Shape):
        self.clip = spoof.generate(shape, None, -30.0)
        self.player = ClipPlayer()

    def set_on(self, on: bool) -> None:
        if on:
            try:
                self.player.play(self.clip, spoof.RATE)
            except RuntimeError as e:
                raise LabError(str(e)) from e
        else:
            self.player.stop()

    def close(self) -> None:
        self.player.stop()


class StripesStimulus(Stimulus):
    """Full-screen stripes while on and plain white otherwise; closing them (Esc) ends the run early."""

    def __init__(self, screen: int | None, stripes_px: int, nyquist: float):
        from .zebra import PERIODS
        if stripes_px not in PERIODS[1:]:
            raise LabError(f"Stripes come in {', '.join(map(str, PERIODS[1:]))} px.")
        self.screen, self.stripes_px, self.nyquist = screen, stripes_px, nyquist
        self.app = None
        self.win = None

    def prepare(self) -> None:
        from .zebra import ZebraScreen
        self.app = lab.qt_app(offscreen=False)
        _, target = lab.pick_screen(self.screen)
        self.win = ZebraScreen(target, math.inf, self.nyquist)
        self.win.closed.connect(self._closed)
        self.win.start()
        self.win.show_period(0)
        self.app.processEvents()

    def _closed(self) -> None:
        self.stopped = True

    def set_on(self, on: bool) -> None:
        if self.win is not None and not self.stopped:
            self.win.show_period(self.stripes_px if on else 0)
            self.app.processEvents()

    def poll(self) -> None:
        if self.app is not None:
            self.app.processEvents()

    def close(self) -> None:
        if self.win is not None and not self.stopped:
            self.win.close()
        if self.app is not None:
            self.app.processEvents()


def make_stimulus(p: Protocol, fs: int, screen: int | None = None, stripes_px: int = 16,
                  spoof_shape: str | None = None, priority: str = "below_normal") -> Stimulus:
    """The stimulus a protocol switches. `priority`: the CPU load helper's ("below_normal" or "normal")."""
    if p.stimulus == LOAD:
        return LoadStimulus(priority)
    if p.stimulus == STRIPES:
        return StripesStimulus(screen, stripes_px, fs / 2)
    if p.stimulus == SPOOF:
        return SpoofStimulus(_shape(spoof_shape))
    if p.tone is not None and p.stimulus in (TONE, PERSON):
        return ToneStimulus(p.tone, always=p.stimulus == PERSON)
    return Stimulus()


def _shape(key: str | None) -> spoof.Shape:
    """A shape that plays from its defaults: picture and learned shapes need a file, so only the app plays them."""
    if key is None:
        return spoof.READY[0]
    match = next((s for s in spoof.READY if s.key == key), None)
    if match is None:
        raise LabError(f"No spoof shape called \"{key}\": pick {' or '.join(s.key for s in spoof.READY)} "
                       "(picture and learned need a file, so only the app plays them).")
    return match


# ---- saving --------------------------------------------------------------------------------------

def write_result(result: dict) -> None:
    """(Re)write the result next to its recording (result["result_json"])."""
    Path(result["result_json"]).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def save_together(x: np.ndarray, fs: int, markers: list[Marker], result: dict, tag: str,
                  picture: bool = True) -> Path:
    """recordings/<stamp> <tag>.wav with its markers and <same stem>.result.json; returns the WAV path. The
    caller saves the picture as <same stem>.png (its path is already in the result, unless `picture` is off)."""
    wav = audio_io.capture_path(RECORDINGS, tag, ".wav")
    with audio_io.removed_on_error(wav):
        audio_io.write_wav(wav, x, fs)
        audio_io.write_markers(wav, markers)
    wav = wav.resolve()
    result["wav"] = str(wav)
    if picture:
        result["png"] = str(wav.with_name(wav.stem + ".png"))
    result["result_json"] = str(wav.with_name(wav.stem + ".result.json"))
    write_result(result)
    return wav


# ---- running -------------------------------------------------------------------------------------

def experiment_for_run(key: str, rounds: int | None = None, on_s: float | None = None, off_s: float | None = None,
                       baseline_s: float | None = None) -> Experiment:
    """The experiment with its protocol adjusted (checked against sensible limits)."""
    exp = BY_KEY.get(key)
    if exp is None:
        raise LabError(f"No experiment called \"{key}\": pick one of {', '.join(BY_KEY)}.")
    if exp.protocol is None:
        raise LabError(f"{exp.title} is free play; there is nothing to run.")
    if rounds is not None and not rhythm.MIN_ROUNDS <= rounds <= MAX_ROUNDS:   # fewer can't be analysed
        raise LabError(f"rounds must be {rhythm.MIN_ROUNDS} to {MAX_ROUNDS}.")
    for name, value in (("on", on_s), ("off", off_s)):
        if value is not None and not 1 <= value <= MAX_PHASE_S:
            raise LabError(f"{name} must be 1 to {MAX_PHASE_S:.0f} seconds.")
    if baseline_s is not None and not 0 <= baseline_s <= MAX_BASELINE_S:
        raise LabError(f"baseline must be 0 to {MAX_BASELINE_S:.0f} seconds.")
    changes = {k: v for k, v in (("rounds", rounds), ("on_s", on_s), ("off_s", off_s), ("baseline_s", baseline_s))
               if v is not None}
    return dataclasses.replace(exp, protocol=dataclasses.replace(exp.protocol, **changes)) if changes else exp


def run_experiment(key: str, rounds: int | None = None, on_s: float | None = None, off_s: float | None = None,
                   baseline_s: float | None = None, device: str | None = None, channel: int = 1,
                   rate: int | None = None, screen: int | None = None, stripes_px: int = 16,
                   spoof_shape: str | None = None, save: bool = True, picture: bool = True,
                   source=None, stimulus: Stimulus | None = None, display: Display | None = None,
                   priority: str = "below_normal", text: str | None = None, bit_s: float | None = None) -> dict:
    """Run a guided experiment with the mic: the baseline, then the stimulus on and off for each round, and
    the rhythm analysis (plus "wav", "png" and "result_json" paths). `source` (read()/close() and a `rate`)
    stands in for the mic and `stimulus` for the real one, e.g. in tests. `display`: the picture's display
    options (default Display()). `priority`: the CPU load helper's, "below_normal" (default) or "normal".
    `text`, `bit_s`: the transmitter's message (default "HI") and seconds a bit (default 1)."""
    exp = experiment_for_run(key, rounds, on_s, off_s, baseline_s)
    try:                                            # the transmitter's message sets the slot pattern
        exp = transmitter.with_message(exp, text, bit_s)
    except ValueError as e:
        raise LabError(str(e)) from e
    p = exp.protocol
    plan = rhythm.schedule(p)
    if source is None:
        dev = lab.find_input(device)
        fs = lab.pick_rate(dev, rate)
        if not 1 <= channel <= dev.channels:
            raise LabError(f"{dev.name} has {dev.channels} channel(s); channel {channel} doesn't exist.")
        name = f"microphone: {dev.name}"
    else:
        dev, fs, name = None, int(source.rate), getattr(source, "name", "test source")
    if p.stimulus == SPOOF:
        _shape(spoof_shape)                         # a bad name fails before anything starts
    stim = stimulus if stimulus is not None else make_stimulus(p, fs, screen, stripes_px, spoof_shape, priority)
    chunks: list[np.ndarray] = []
    starts: list[int] = []                          # recorded samples when each phase began
    got = 0
    try:
        stim.prepare()
        if source is None:
            try:
                source = LiveInput(dev, fs, channel - 1)
            except Exception as e:
                raise LabError(f"Couldn't open {dev.name}: {e}") from e
        try:
            time.sleep(lab.SETTLE_S)
            source.read()
            started = time.monotonic()
            for ph in plan:
                stim.set_on(ph.kind == rhythm.ON)
                starts.append(got)
                end = int(round(ph.end * fs))
                while got < end and not stim.stopped:
                    time.sleep(POLL_S)
                    stim.poll()
                    x = source.read()
                    if len(x):
                        chunks.append(x)
                        got += len(x)
                    if time.monotonic() - started > p.seconds + 10:
                        raise LabError("The microphone stopped sending sound.")
                if stim.stopped:
                    break
        finally:
            source.close()
    finally:
        stim.close()

    x = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    if len(starts) == len(plan) and not stim.stopped:
        x = x[:int(round(plan[-1].end * fs))]
    bounds = [*starts, len(x)]
    phases = [rhythm.Phase(ph.kind, ph.round, a / fs, min(b, len(x)) / fs)
              for ph, a, b in zip(plan, bounds[:-1], bounds[1:]) if min(b, len(x)) > a]
    result = rhythm.analyse(x, fs, phases, exp)
    if p.stimulus == LOAD:
        result["load_priority"] = priority
    markers = rhythm.phase_markers(phases, p, p.rounds)
    tag = exp.short
    png = None
    if save:
        wav = save_together(x, fs, markers, result, tag, picture=picture and len(x) > 0)
        png = wav.with_name(wav.stem + ".png")
    if picture and len(x):
        cap = lab.Capture(x, fs, name, markers, channel)
        display = display or Display()
        colours: dict = {"mode": exp.colors, "display": display}
        baseline = next((ph for ph in phases if ph.kind == rhythm.BASELINE), None)
        if baseline is not None:
            colours["baseline"] = (baseline.start, baseline.end)
        result["png"] = str(lab.render_png(cap, exp.view, colours, str(png) if png else None, tag,
                                           f"{exp.title}: {result['verdict']}"))
        result["picture_display"] = display.to_dict()
    if save:                                        # the saved result as returned (with the picture's)
        write_result(result)
    return result
