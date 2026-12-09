"""Sound recognition in the app (the model itself is in sounds.py): model runs off the GUI thread, the
recording window's Sounds page, the lanes its picture draws, and the live window's "Hearing" chip."""

from __future__ import annotations

import html
import threading
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QLabel, QVBoxLayout, QWidget

from . import sounds, theme
from .inspector import info_tip, primary_button
from .widgets import hbox

APP_THREADS = 2                 # stretches the model hears at once in the app; drawing and the mic keep the rest
LANES = 3                       # lanes of recognised sounds along the top of a recording's picture
LIVE_EVERY_MS = 1000            # live: the model listens this often…
LIVE_S = 2.0                    # …to this many newest seconds


def _failure(e: Exception) -> str:
    return str(e) if isinstance(e, sounds.ModelError) else f"Couldn't recognise sounds: {type(e).__name__}: {e}"


def lanes(result: dict) -> list[tuple[str, list[tuple[float, float]]]]:
    """Up to LANES (label, stretches) lanes for the picture: the most likely sounds that were placed in time.
    Sounds heard over exactly the same stretches share a lane ("Typing 80% · Computer keyboard 79%")."""
    grouped: dict[tuple, list[str]] = {}
    for h in result["heard"]:
        if h["when_s"]:
            spans = tuple((a, b) for a, b in h["when_s"])
            grouped.setdefault(spans, []).append(f"{h['sound']} {h['probability']:.0%}")
    return [(" · ".join(names), list(spans)) for spans, names in list(grouped.items())[:LANES]]


class Background(QObject):
    """Runs model work in a background thread; `done` brings the result (or an error message, a str) back
    to the GUI thread. Only the newest job's answer is delivered."""

    done = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._job = 0

    def run(self, work: Callable[[], object]) -> None:
        self._job += 1
        job = self._job

        def target() -> None:
            try:
                result = work()
            except Exception as e:      # reported in the window rather than lost with this thread
                result = _failure(e)
            if job == self._job:
                try:
                    self.done.emit(result)
                except RuntimeError:    # the window closed meanwhile
                    pass

        threading.Thread(target=target, daemon=True).start()

    def cancel(self) -> None:
        """Drop the running job's answer (its thread finishes, but `done` never brings it)."""
        self._job += 1


class SoundsCard(QWidget):
    """Recording window's Sounds page: the sounds the model recognises in the recording, and when. Without the
    model it offers its one-time download (`downloadRequested` when the user asks)."""

    downloadRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.on_picture = QCheckBox("Show on the picture")
        self.on_picture.setToolTip("Mark the likeliest sounds along the top of the picture")
        self.on_picture.setChecked(True)
        lay.addLayout(hbox(self.on_picture, None, info_tip(
            "Named by a machine-learning model (CED-Mini) trained on 527 kinds of sound from YouTube clips "
            "(AudioSet). 50% or more is a confident call, and related names often come together. It hears up to "
            "8 kHz; very quiet sound reads as Silence.")))
        self.list = QLabel()
        self.list.setTextFormat(Qt.TextFormat.RichText)
        self.list.setWordWrap(True)
        self.list.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.list)
        self.download = primary_button("Download and name sounds")
        self.download.setToolTip(f"Download the sound model ({sounds.MODEL_MB} MB, once) from Hugging Face, then "
                                 "name the sounds in this recording")
        self.download.clicked.connect(lambda: self.downloadRequested.emit())
        self.download.hide()
        lay.addWidget(self.download)

    def _show(self, html_text: str, tip: str = "", button: str = "") -> None:
        self.list.setText(html_text)
        self.list.setToolTip(tip)
        self.download.setText(button or self.download.text())
        self.download.setVisible(bool(button))

    def show_busy(self) -> None:
        self._show(f"<span style='color: {theme.MUTED}'>Listening for sounds it knows…</span>")

    def show_offer(self) -> None:
        """The model isn't here: nothing downloads until the user asks."""
        self._show(f"<span style='color: {theme.MUTED}'>Sound names need a one-time {sounds.MODEL_MB} MB "
                   f"download.</span>", button="Download and name sounds")

    def show_downloading(self) -> None:
        self._show(f"<span style='color: {theme.MUTED}'>Downloading the sound model ({sounds.MODEL_MB} MB)…</span>")

    def show_download_failed(self, detail: str) -> None:
        """`detail`: what went wrong (its tooltip)."""
        self._show(f"<span style='color: {theme.WARN}'>Couldn't download the sound model. Check the internet "
                   f"connection.</span>", tip=detail, button="Try again")

    def show_result(self, result: dict | str) -> None:
        if isinstance(result, str):
            self._show(f"<span style='color: {theme.WARN}'>{html.escape(result)}</span>")
            return
        rows = []
        for h in result["heard"]:
            when = ", ".join(f"{a:.1f}–{b:.1f} s" for a, b in h["when_s"]) or "too spread out to place"
            rows.append(f"<b>{html.escape(h['sound'])}</b>&nbsp; {h['probability']:.0%}"
                        f"<br><span style='color: {theme.MUTED}'>{when}</span>")
        self._show("<br>".join(rows) or f"<span style='color: {theme.MUTED}'>Nothing it knows stands out "
                                        f"(no sound reaches {sounds.LISTED_P:.0%}).</span>")


class LiveHearing(QObject):
    """Live window: every second the model names what the newest LIVE_S seconds sound like, averaged with
    its previous answer so the name doesn't flicker. `chip()` is the readout chip ("" while off)."""

    _answer = Signal(object)            # probabilities, or an error message

    def __init__(self, source: Callable[[float], tuple[np.ndarray, int] | None], parent=None):
        super().__init__(parent)
        self.source = source            # seconds → (that many newest samples, sample rate), or None without a mic
        self._text, self._colour = "", theme.GOOD
        self._busy = False
        self._last: np.ndarray | None = None
        self._answer.connect(self._show)
        self.timer = QTimer(self)
        self.timer.setInterval(LIVE_EVERY_MS)
        self.timer.timeout.connect(self._listen)

    def set_on(self, on: bool) -> None:
        if on:
            self.timer.start()
        else:
            self.timer.stop()
            self._text, self._last = "", None

    def chip(self) -> str:
        return f"<span style='color: {self._colour}'>{html.escape(self._text)}</span>" if self._text else ""

    def _listen(self) -> None:
        if self._busy:
            return
        got = self.source(LIVE_S)
        if got is None:                 # no mic: nothing is being heard, and the next mic starts afresh
            self._text, self._last = "", None
            return
        x, fs = got
        if len(x) * sounds.RATE < sounds.SHORTEST * fs:
            return
        self._busy = True

        def work() -> None:
            try:
                answer = sounds.recognizer(APP_THREADS).probabilities(sounds.resample(x, fs))
            except Exception as e:
                answer = _failure(e)
            try:
                self._answer.emit(answer)
            except RuntimeError:        # the window closed meanwhile
                pass

        threading.Thread(target=work, daemon=True).start()

    def _show(self, answer: np.ndarray | str) -> None:
        self._busy = False
        if not self.timer.isActive():   # switched off while the model was listening
            return
        if isinstance(answer, str):
            self.timer.stop()
            self._text, self._colour = answer, theme.WARN
            return
        p = answer if self._last is None else (answer + self._last) / 2
        self._last = answer
        top = sounds.recognizer(APP_THREADS).top(p, 1, sounds.LISTED_P)
        self._text = f"Hearing: {top[0][0]} {top[0][1]:.0%}" if top else "Hearing: nothing it knows"
        self._colour = theme.GOOD
