"""The transmitter experiment's Message box and bit time on the live window's experiment card. Encoding and
decoding are in transmitter.py."""

from __future__ import annotations

from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QLabel, QLineEdit, QVBoxLayout, QWidget

from . import theme, transmitter
from .dsp import format_span
from .experiments import Experiment
from .widgets import hbox, muted_label


class ByteLimit(QValidator):
    """Refuses typing or pasting that would make the text longer than MAX_TEXT_BYTES in UTF-8, the limit
    `transmitter.check_text` enforces (setText isn't validated, so Start still checks)."""

    def validate(self, text: str, pos: int):
        fits = len(text.encode("utf-8", "surrogatepass")) <= transmitter.MAX_TEXT_BYTES
        return (QValidator.State.Acceptable if fits else QValidator.State.Invalid), text, pos


def run_length(seconds: float) -> str:
    """A run's length: '29 s', '1:30', and whole minutes past 10 minutes ('22 min'), which can't be mistaken
    for a clock time."""
    return format_span(seconds) if seconds < 600 else f"{round(seconds / 60)} min"


class MessageRow(QWidget):
    """'Message [HI] [1.0 s a bit]' with the run's length (or why it can't start) under it: shown on the card of
    an experiment that sends a message."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.text = QLineEdit(transmitter.DEFAULT_TEXT)
        self.text.setMaxLength(transmitter.MAX_TEXT_BYTES)                # long pastes are cut to this many letters…
        self.text.setValidator(ByteLimit(self.text))                     # …and refused if still too many bytes
        self.text.setAccessibleName("Message")
        self.text.setToolTip("The text to send through the CPU load: 8 busy/idle bits a byte, so keep it short "
                             f"(up to {transmitter.MAX_TEXT_BYTES} bytes; an accented letter takes 2 or more).")
        self.bit_s = QDoubleSpinBox()
        self.bit_s.setRange(transmitter.MIN_BIT_S, transmitter.MAX_BIT_S)
        self.bit_s.setSingleStep(0.5)
        self.bit_s.setDecimals(1)
        self.bit_s.setValue(transmitter.BIT_S)
        self.bit_s.setSuffix(" s a bit")
        self.bit_s.setAccessibleName("Bit time")
        self.bit_s.setToolTip("Seconds a bit. Shorter sends faster; longer is easier to hear through noise.")
        label = QLabel("Message")
        label.setBuddy(self.text)
        top = hbox(label, self.text, self.bit_s)
        top.setStretch(1, 1)
        lay.addLayout(top)
        self.length = muted_label(wrap=True)        # 'About 29 s', or why Start is off
        lay.addWidget(self.length)
        self.text.textChanged.connect(self._changed)
        self.bit_s.valueChanged.connect(self._changed)
        self.hide()

    def _changed(self, *_args) -> None:
        show_for(self.win, self.win.experiment)

    def show_length(self, text: str, problem: bool = False) -> None:
        self.length.setText(text)
        self.length.setStyleSheet(f"color: {theme.WARN};" if problem else "")


def _planned(win, exp: Experiment):
    """(the protocol with the Message box's text and bit time, None) or (None, why it can't be sent)."""
    row: MessageRow = win.tx_row
    try:
        return transmitter.protocol_for(exp.protocol, row.text.text(), row.bit_s.value()), None
    except ValueError as e:
        return None, str(e)


def _sends(exp: Experiment) -> bool:
    p = exp.protocol
    return p is not None and p.pattern is not None


def can_start(win) -> bool:
    """False only while the chosen experiment sends a message that can't be sent (an empty Message box, a bad
    bit time): the live window keeps Start off then."""
    exp = win.experiment
    return not _sends(exp) or _planned(win, exp)[0] is not None


def show_for(win, exp: Experiment) -> None:
    """Show the Message row for a message-sending experiment, with the run's length under it (or why it can't
    start, with Start off) and the details in Start's tooltip."""
    sends = _sends(exp)
    row: MessageRow = win.tx_row
    row.setVisible(sends)
    if not sends:
        return
    q, problem = _planned(win, exp)
    if getattr(win, "run", None) is None:                      # Start (not Stop) is showing
        win.exp_start.setEnabled(q is not None)
    if q is None:
        win.exp_start.setToolTip(problem)
        row.show_length(problem, problem=True)
        return
    bits = len(q.pattern) // 2
    tip = (f"About {run_length(q.seconds)}: a {q.baseline_s:g} s baseline, then {bits} bits "
           f"({len(transmitter.PREAMBLE)} start bits and 8 a byte) at {2 * q.slot_s:g} s a bit, "
           f"each {q.on_label} then {q.off_label} (1) or the other way round (0).")
    win.exp_start.setToolTip(tip)
    row.show_length(f"About {run_length(q.seconds)}")
    row.length.setToolTip(tip)


def with_message(win, exp: Experiment) -> Experiment | None:
    """The experiment sending the Message box's text at its bit time; None when the message can't be sent (the
    reason shows under the Message box). Other experiments come back unchanged."""
    if not _sends(exp):
        return exp
    row: MessageRow = win.tx_row
    try:
        return transmitter.with_message(exp, row.text.text(), row.bit_s.value())
    except ValueError as e:
        row.show_length(str(e), problem=True)
        return None
