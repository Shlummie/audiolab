"""Running a guided experiment in the live window.

Start applies the experiment's view (a banner names what changed, with Undo), records the baseline phase (it
becomes the Changes baseline), then switches the stimulus on and off on the protocol's rhythm, marking every
phase. The rhythm runs on the sound's own clock (samples recorded), so a busy PC can't stretch a phase. At the
end, or on Stop, everything goes back (with "Use the experiment's view"); the analysis (rhythm.py, as
`audiolab run`) runs off the GUI thread, then the recording, picture and result are saved side by side."""

from __future__ import annotations

import html
import math
from concurrent.futures import Future
from pathlib import Path

import numpy as np
from PySide6.QtGui import QGuiApplication

from . import rhythm, runs, settings_ux, spoof
from .audio_io import Marker
from .experiments import LOAD, PERSON, SPOOF, STRIPES, TONE, Experiment, ToneSetup
from .rhythm import Phase
from .zebra import ZebraScreen


class RunSink:
    """The run's samples, written by the analysis thread as they arrive."""

    def __init__(self):
        self.chunks: list[np.ndarray] = []
        self.count = 0

    def write(self, x: np.ndarray) -> None:
        self.chunks.append(x)
        self.count += len(x)

    def samples(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)


class ExperimentRun:
    def __init__(self, win, exp: Experiment):
        self.win, self.exp, self.p = win, exp, exp.protocol
        self.fs = win.timeline.fs
        self.plan = rhythm.schedule(self.p)
        self.phases: list[Phase] = []           # as they actually ran (seconds into the run)
        self.index = 0
        self.phase_start = 0.0
        self.sink = RunSink()
        self.t0 = 0.0                           # the run's first sample on the timeline clock
        self.running = False
        self.on_since: float | None = None      # timeline clock: the "on" phase being shaded
        self.previous: tuple | None = None      # the view before Start (None once undone)
        self.exp_state: tuple | None = None
        self.stripes: ZebraScreen | None = None
        self.spoof_job: Future | None = None
        self.analysis: Future | None = None
        self.picture = None
        self.note = ""

    @property
    def elapsed(self) -> float:
        """Seconds of sound recorded since Start."""
        return self.sink.count / self.fs

    # ---- start ---------------------------------------------------------------------------------
    def start(self) -> None:
        win = self.win
        self.previous = win.view_state()
        self.exp_state = win.experiment_view(self.exp)
        win.apply_view(self.exp_state)
        win.show_run_banner(settings_ux.view_banner(self.exp.short, self.exp_state), "Undo", self.undo_view)
        self._prepare()
        with win.engine.lock:
            self.t0 = win.timeline.now
            win.engine.sinks.append(self.sink)
        self.running = True
        self._enter(0)

    def _prepare(self) -> None:
        """What has to exist before the baseline: the manual tools off (like the Gain finder's Start), the
        stripes window, the spoof's sound, the sonar tone."""
        win, p = self.win, self.p
        if p.stimulus == STRIPES:                   # what can stop the run comes before anything is turned off
            screens = QGuiApplication.screens()
            i = win.screen_combo.currentIndex()
            if not 0 <= i < len(screens):
                raise RuntimeError("Pick a monitor in Tools → Stripes on a screen first.")
        stopped = win.stop_manual_tools()
        if stopped:
            win.statusBar().showMessage(f"Turned off {' and '.join(stopped)} so "
                                        f"{'they' if len(stopped) > 1 else 'it'} can't spoil the experiment.", 10000)
        if p.stimulus == STRIPES:
            if win.zebra is not None:
                win.zebra.close()
            nyquist = win.input.rate / 2
            z = ZebraScreen(screens[i], math.inf, nyquist)
            z.patternChanged.connect(win._zebra_pattern)
            z.closed.connect(win._zebra_closed)
            z.closed.connect(self._stripes_closed)
            win.zebra, self.stripes = z, z
            win.show_zebra_state()
            z.start()                           # plain white first: the baseline
        elif p.stimulus == SPOOF:
            shape = win._spoof_selected()
            self.spoof_job = win.spoof_pool.submit(spoof.generate, shape, win.spoof_values(shape),
                                                   float(win.spoof_level.value()))
        elif p.stimulus == LOAD:
            win.load.warm()                     # ready (idle) by the end of the baseline
        if p.stimulus == PERSON and p.tone is not None:
            self._tone(p.tone)                  # sonar: the tone plays throughout

    # ---- phases ----------------------------------------------------------------------------------
    def _enter(self, i: int) -> None:
        self.index = i
        self.phase_start = self.elapsed
        ph = self.plan[i]
        if ph.kind != "baseline":
            self._stimulus(ph.kind == "on")
        label = ("baseline" if ph.kind == "baseline" else
                 f"{self.p.on_label if ph.kind == 'on' else self.p.off_label} {ph.round}/{self.p.rounds}")
        self.win.marks.append(Marker(self.t0 + self.phase_start, label))
        self._show()

    def _close_phase(self) -> None:
        ph = self.plan[self.index]
        done = Phase(ph.kind, ph.round, self.phase_start, self.elapsed)
        self.phases.append(done)
        if ph.kind == "baseline":               # the Changes colours compare with this from now on
            self.win.set_baseline((self.t0 + done.start, self.t0 + done.end))

    def tick(self) -> None:
        """Called every frame: advance the phases on the sound's clock, or collect the result."""
        if self.analysis is not None:
            self._poll_analysis()
            return
        if not self.running:
            return
        ph = self.plan[self.index]
        if self.elapsed - self.phase_start >= ph.end - ph.start:
            self._close_phase()
            if self.index + 1 < len(self.plan):
                self._enter(self.index + 1)
            else:
                self.finish()
                return
        self._show()

    def _show(self) -> None:
        win, ph = self.win, self.plan[self.index]
        left = max(0.0, (ph.end - ph.start) - (self.elapsed - self.phase_start))
        win.exp_progress.setValue(int(1000 * min(1.0, self.elapsed / self.p.seconds)))
        win.exp_phase.setText(f"{rhythm.phase_label(self.p, ph, self.p.rounds)}  ·  {left:.0f} s left")
        task = self.p.tasks[{"baseline": 0, "on": 1, "off": 2}[ph.kind]]
        win.exp_task.setText(task)
        win.exp_task.setVisible(bool(task))

    def chip(self) -> str:
        if self.analysis is not None:
            return f"{self.exp.short}: working out the result…"
        return f"{self.exp.short}: {rhythm.phase_label(self.p, self.plan[self.index], self.p.rounds)}"

    # ---- the stimulus -----------------------------------------------------------------------------
    def _stimulus(self, on: bool) -> None:
        win, p = self.win, self.p
        if p.stimulus == LOAD:
            win._set_busy(on)                   # shades the busy stretches itself
        elif p.stimulus == TONE:
            self._tone(p.tone if on else None)
        elif p.stimulus == STRIPES and self.stripes is not None:
            self.stripes.show_period(int(win.zebra_period.currentData()) if on else 0)
        elif p.stimulus == SPOOF:
            self._spoof(on)
        if p.stimulus != LOAD:
            now = self.t0 + self.elapsed
            if on:
                self.on_since = now
            elif self.on_since is not None:
                win.marks.append(Marker(self.on_since, p.on_label, now))
                self.on_since = None

    def _tone(self, setup: ToneSetup | None) -> None:
        t = self.win.tone
        if setup is None:
            t.stop()
            return
        t.poll()                                # a finished fade-out closes, so a sweep starts from the bottom
        t.sweep, t.freq, t.level_db = setup.sweep, setup.freq, setup.level_db
        t.sweep_from, t.sweep_to, t.sweep_s = setup.sweep_from, setup.sweep_to, setup.sweep_s
        try:
            t.start()
        except Exception as e:
            self.note = f"Couldn't play the tone: {e}"
            self.win.statusBar().showMessage(self.note, 10000)

    def _spoof(self, on: bool) -> None:
        player = self.win.spoof_player
        if not on:
            player.stop()
            return
        if self.spoof_job is None or not self.spoof_job.done():
            self.note = "The spoof sound wasn't ready in time for a round."
            return
        try:
            player.play(self.spoof_job.result(), spoof.RATE)
        except Exception as e:
            self.note = f"Couldn't play the spoof: {e}"
            self.win.statusBar().showMessage(self.note, 10000)

    def _stripes_closed(self) -> None:
        self.stripes = None
        if self.running:
            self.finish()

    def _all_off(self) -> None:
        win, p = self.win, self.p
        if p.stimulus == LOAD or win.load.busy and win.load_mode.index() == 0:
            win._set_busy(False)
        if p.tone is not None:
            win.tone.stop()
        if p.stimulus == SPOOF:
            win.spoof_player.stop()
        if self.stripes is not None:
            z, self.stripes = self.stripes, None
            z.close()
        if self.on_since is not None:
            win.marks.append(Marker(self.on_since, p.on_label, self.t0 + self.elapsed))
            self.on_since = None

    # ---- the end ----------------------------------------------------------------------------------
    def stop(self) -> None:
        """Stop early: put everything back and analyse the rounds that completed."""
        if self.running:
            self.finish()

    def finish(self) -> None:
        win = self.win
        self.running = False
        self.picture = win.center.grab()        # the experiment's view, before anything is put back
        ph = self.plan[self.index]
        if not self.phases or self.phases[-1].kind != ph.kind or self.phases[-1].round != ph.round:
            if self.elapsed > self.phase_start:  # the phase it stopped in, as far as it got
                self.phases.append(Phase(ph.kind, ph.round, self.phase_start, self.elapsed))
        self._all_off()
        with win.engine.lock:
            if self.sink in win.engine.sinks:
                win.engine.sinks.remove(self.sink)
        x = self.sink.samples()
        if self.previous is not None:
            win.apply_view(self.previous)
            win.show_run_banner("Experiment over: your previous view is back.", "Use the experiment's view",
                                self.keep_view)
        else:
            win.show_run_banner("Experiment over.", "OK", win.run_banner.hide)
        markers = rhythm.phase_markers(self.phases, self.p, self.p.rounds)
        phases, fs, exp = list(self.phases), self.fs, self.exp

        def work():
            result = rhythm.analyse(x, fs, phases, exp)
            return result, runs.save_together(x, fs, markers, result, exp.title)
        self.analysis = win.spoof_pool.submit(work)
        win.show_result("Working out the result…", [])
        win._show_run_state()

    def _poll_analysis(self, wait: bool = False) -> None:
        if not wait and not self.analysis.done():
            return
        win, job = self.win, self.analysis
        self.analysis = None
        try:
            result, wav = job.result()
        except Exception as e:
            win.show_result("Couldn't work out the result.", [str(e)])
        else:
            png = Path(wav).with_suffix(".png")
            self.picture.save(str(png))
            title, lines = rhythm.result_text(result)
            if self.note:
                lines = [*lines, self.note]
            win.show_result(title, [*lines, f"Saved as {Path(wav).stem} (.wav, .png, .result.json)."], wav)
        win.run = None
        win._show_run_state()

    def close(self) -> None:
        """The window is closing: stop, and wait for the result so the recording is saved."""
        self.stop()
        if self.analysis is not None:
            self._poll_analysis(wait=True)

    def undo_view(self) -> None:
        if self.previous is not None:
            self.win.apply_view(self.previous)
            self.previous = None
        self.win.run_banner.hide()

    def keep_view(self) -> None:
        self.win.apply_view(self.exp_state)
        self.win.run_banner.hide()


def result_html(lines: list[str]) -> str:
    return "<br>".join(f"• {html.escape(line)}" for line in lines)
