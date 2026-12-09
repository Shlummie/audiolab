"""Small app settings: the redraw limit, the CPU load's priority and the experiment card's "Apply view".

- Redraw limit (View page, `display/fps`): 30 (default), 60 or 120 fps, plus the screen's own rate when above 60
  and not listed.
  `set_fps` paces the frame timer (`Pacer`), graph repaints (`plots.FRAME_S`) and spectrum publishing
  (`live_engine.SPECTRUM_EVERY_S`, at most SPECTRUM_MAX_PER_S a second). A saved rate the window's screen doesn't
  offer runs at the fastest offered rate below it and stays saved for a faster screen.
- Priority (`cpu/priority`): the CPU load helper runs below normal (default) or normal.
- Apply view: the experiment's view without a run, with Start's banner and Undo. "Apply view when picking"
  (`experiments/apply_on_pick`, off by default) applies it on every pick.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QCheckBox, QLabel, QVBoxLayout, QWidget

from . import live_engine, plots
from .dsp import MEANINGS, format_span
from .widgets import Segmented

FPS_CHOICES = (30, 60, 120)     # always offered; the screen's own rate is added when above 60 and not listed
DEFAULT_FPS = 30
SPECTRUM_MAX_PER_S = 60         # above 60 fps the analysis thread still publishes a spectrum at most this often
_TIPS = {
    30: "Redraw the graph up to 30 times a second (default): smooth and light on the CPU.",
    60: "Redraw up to 60 times a second: smoother scrolling and pointer readings on a 60 Hz or faster screen, for "
        "about twice the drawing work.",
    120: "Redraw up to 120 times a second: smoother still on a 120 Hz or faster screen, for about four times the "
         "drawing work. The spectrum still updates at most 60 times a second.",
}

PRIORITIES = ("below_normal", "normal")
DEFAULT_PRIORITY = "below_normal"

FPS_KEY, PRIORITY_KEY, APPLY_ON_PICK_KEY = "display/fps", "cpu/priority", "experiments/apply_on_pick"


def offered(screen_hz: float) -> tuple[int, ...]:
    """The redraw limits offered on a screen refreshing `screen_hz` times a second."""
    hz = round(screen_hz)
    return tuple(sorted(FPS_CHOICES + ((hz,) if hz > 60 and hz not in FPS_CHOICES else ())))


def fallback(fps: int, rates: tuple[int, ...]) -> int:
    """The rate to run at when `fps` is wanted: itself if offered, else the fastest offered rate below it
    (the default if none is)."""
    if fps in rates:
        return fps
    below = [r for r in rates if r < fps]
    return max(below) if below else DEFAULT_FPS


def set_fps(fps: int) -> float:
    """Pace repaints and spectrum updates for `fps`; returns the frame period in seconds."""
    plots.FRAME_S = round(0.9 / fps, 6)         # 30 fps: 0.03 s, 60 fps: 0.015 s (repaints wait for the frame)
    live_engine.SPECTRUM_EVERY_S = 1 / min(fps, SPECTRUM_MAX_PER_S)
    return 1 / fps


def apply_fps(win) -> None:
    """Apply the View page's redraw limit: the module pacing and the frame timer's Pacer (made on the first call
    once the window has its timer)."""
    period = set_fps(win.redraw_row.fps())
    timer = getattr(win, "timer", None)
    if timer is not None:
        pacer = timer.findChild(Pacer) or Pacer(timer, win)
        pacer.set_period(period)


class Pacer(QObject):
    """Runs the frame timer at the redraw limit on average: single-shot, restarted every frame for the time
    left until the next is due. Qt timers count whole milliseconds, so 180 fps (5.56 ms) alternates 5 and 6 ms
    waits; a late frame shortens the next wait, and one more than a whole frame late restarts the schedule (no
    burst to catch up). It also lets the redraw limit follow the window's screen (RedrawRow.follow_screen)."""

    def __init__(self, timer: QTimer, win: QWidget):
        super().__init__(timer)
        self.timer, self.win = timer, win
        self.period = 1 / DEFAULT_FPS
        self._due: float | None = None
        timer.setSingleShot(True)
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.timeout.connect(self._next)
        win.installEventFilter(self)            # until the window is first shown (its screen is known then)

    def set_period(self, period: float) -> None:
        self.period, self._due = period, None
        self.timer.setInterval(max(1, round(period * 1000)))       # the first frame, when the timer starts

    def _next(self) -> None:
        now = time.perf_counter()
        due = (now if self._due is None else self._due) + self.period
        if due < now:
            due = now + self.period
        self._due = due
        self.timer.start(max(1, round((due - now) * 1000)))

    def eventFilter(self, obj, ev) -> bool:
        if obj is self.win and ev.type() == QEvent.Type.Show:
            self.win.removeEventFilter(self)
            handle = self.win.windowHandle()
            if handle is not None:
                handle.screenChanged.connect(self._screen)
                self._screen(handle.screen())
        return False

    def _screen(self, screen) -> None:
        self.win.redraw_row.follow_screen(screen.refreshRate() if screen is not None else 0.0)


class RedrawRow(QWidget):
    """'[30 fps] [60 fps] [120 fps] [180 fps (screen)]': the View page's Redraw limit."""

    changed = Signal(int)                       # fps

    def __init__(self, parent=None):
        super().__init__(parent)
        screen = QGuiApplication.primaryScreen()
        self.screen_hz = round(screen.refreshRate()) if screen is not None else 0
        self.rates: tuple[int, ...] = ()
        self.wanted = DEFAULT_FPS               # the rate picked (saved), even while this screen can't offer it
        self.choice = Segmented(["30 fps"])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.choice)
        self._show(offered(self.screen_hz), DEFAULT_FPS)

    def _show(self, rates: tuple[int, ...], fps: int) -> None:
        """Buttons for `rates`, `fps` checked (no signal)."""
        if rates != self.rates:
            labels, tips = [], []
            for r in rates:
                if r in _TIPS:
                    labels.append(f"{r} fps")
                    tips.append(_TIPS[r])
                elif r == self.screen_hz:
                    labels.append(f"{r} fps (screen)")
                    tips.append(f"Redraw as often as this screen refreshes, {r} times a second: the smoothest "
                                "scrolling, for the most drawing work. The spectrum still updates at most 60 times "
                                "a second.")
                else:
                    labels.append(f"{r} fps")
                    tips.append(f"Redraw up to {r} times a second.")
            choice = Segmented(labels, tips)
            choice.changed.connect(self._picked)
            self.layout().replaceWidget(self.choice, choice)
            self.choice.deleteLater()
            self.choice, self.rates = choice, rates
        self.choice.set_index(self.rates.index(fps))

    def _picked(self, i: int) -> None:
        self.wanted = self.rates[i]
        self.changed.emit(self.wanted)

    def fps(self) -> int:
        """The rate in effect."""
        return self.rates[max(0, self.choice.index())]

    def set_fps(self, fps: int) -> None:
        """Use `fps` exactly (no signal), offered or not (an extra button if this screen doesn't offer it)."""
        self.wanted = fps
        self._show(self.rates if fps in self.rates else tuple(sorted({*self.rates, fps})), fps)

    def restore_fps(self, fps: int) -> None:
        """A saved rate (no signal): itself if this screen offers it, else the fastest offered rate below it."""
        self.wanted = fps
        self._show(self.rates, fallback(fps, self.rates))

    def follow_screen(self, hz: float) -> None:
        """The window is on a screen refreshing `hz` times a second: offer its rate; the rate picked comes back
        if offered, else the fastest one below it (signals when the rate in effect changes)."""
        self.screen_hz = round(hz)
        rates = offered(hz)
        before = self.fps()
        self._show(rates, fallback(self.wanted, rates))
        if self.fps() != before:
            self.changed.emit(self.fps())


class PriorityRow(QWidget):
    """'Priority' over '[Below normal (default)] [Normal]' (the Keep the CPU busy page)."""

    changed = Signal(str)                       # "below_normal" | "normal"

    def __init__(self, parent=None):
        super().__init__(parent)
        tip = ("Below normal (default) keeps the app and the rest of the PC smooth: everything else goes "
               "first. Normal loads the CPU harder (more power, louder whine and fans), but the app and other "
               "programs may stutter while it is busy.")
        self.choice = Segmented(["Below normal (default)", "Normal"], [tip, tip])
        self.choice.changed.connect(lambda i: self.changed.emit(PRIORITIES[i]))
        label = QLabel("Priority")
        label.setToolTip(tip)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(label)
        lay.addWidget(self.choice)

    def priority(self) -> str:
        return PRIORITIES[max(0, self.choice.index())]

    def set_priority(self, priority: str) -> None:
        """Show `priority` (no signal)."""
        self.choice.set_index(PRIORITIES.index(priority) if priority in PRIORITIES else 0)


def apply_on_pick_box() -> QCheckBox:
    box = QCheckBox("Apply view when picking")
    box.setToolTip("On: picking an experiment also switches the graph to its view. Off (default): only Start or "
                   "Apply view does.")
    return box


def range_hz(lo: float, hi: float) -> str:
    """'50–5,000 Hz': a frequency range in whole hertz, as the View page's fields show it."""
    return f"{lo:,.0f}–{hi:,.0f} Hz"


def view_banner(short: str, state) -> str:
    """The banner line naming an experiment's view (a live_window.ViewState) once it's applied."""
    return (f"{short} view: {range_hz(state.view.fmin, state.view.fmax)}, last {format_span(state.span)}, "
            f"colour = {MEANINGS[state.mode]}")


def apply_experiment_view(win) -> None:
    """Switch to the picked experiment's view without running it: a banner names what changed, with Undo
    (which puts back the view and display options exactly as they were)."""
    exp = win.experiment
    previous, previous_display = win.view_state(), win.controls.display_options()
    state = win.experiment_view(exp)
    win.apply_view(state)

    def undo() -> None:
        win.apply_view(previous)
        win.controls.set_display_options(previous_display)
        win.run_banner.hide()

    win.show_run_banner(view_banner(exp.short, state), "Undo", undo)


def restore(win, settings) -> None:
    """Restore the redraw limit, the CPU load's priority and apply-on-pick."""
    win.redraw_row.restore_fps(settings.value(FPS_KEY, DEFAULT_FPS, type=int))
    apply_fps(win)
    priority = settings.value(PRIORITY_KEY, DEFAULT_PRIORITY, type=str)
    win.priority_row.set_priority(priority if priority in PRIORITIES else DEFAULT_PRIORITY)
    win.load.set_priority(win.priority_row.priority())
    win.apply_on_pick.setChecked(settings.value(APPLY_ON_PICK_KEY, False, type=bool))


def save(win, settings) -> None:
    """Save what `restore` reads."""
    settings.setValue(FPS_KEY, win.redraw_row.wanted)
    settings.setValue(PRIORITY_KEY, win.priority_row.priority())
    settings.setValue(APPLY_ON_PICK_KEY, win.apply_on_pick.isChecked())
