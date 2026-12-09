"""Secret chat in the live window (the modem itself is chat.py): the Chat segment page (settings, message log,
composer), the receiver fed by the live mic off the GUI thread, sending on the speakers, the readout chip and
the settings.

The live engine writes each mic block to `Listener.write` (an engine sink: it only queues). The listener's own
thread feeds one `chat.Receiver` per lane count (2, 4 and 8: a friend on another count still shows up) and brings
decoded messages to the GUI thread with a Qt signal. A message of mine is "Heard back" when the mic decodes the
same lane count, lane and text within HEARD_BACK_S of the speakers finishing it (or, late, within LATE_ECHO_S).
While a message comes in, the log shows a placeholder bubble with its progress (`Receiver.progress`).
"""

from __future__ import annotations

import html
import json
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QAbstractTextDocumentLayout, QAccessible, QAccessibleAnnouncementEvent, QColor,
                           QGuiApplication, QIcon, QKeySequence, QPainter, QPalette, QTextDocument, QTextOption)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFrame, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QMenu, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
                               QVBoxLayout, QWidget)

from . import audio_io, chat, gainfinder_window, theme
from .audio_io import ClipPlayer, Marker
from .inspector import info_tip, primary_button
from .widgets import Collapsible, Segmented, divider, field_row, hbox, muted_label

LANES_KEY = "chat/lanes"
LANE_KEY = "chat/lane"
MODE_KEY = "chat/mode"
LEVEL_KEY = "chat/level_db"
LISTEN_KEY = "chat/listen"
NAMES_KEY = "chat/names"                # JSON {"<lanes>/<lane>": "name"}: names stay on this PC
SETTINGS_OPEN_KEY = "chat/settings_open"
DEFAULT_MODE = "far"                    # new settings: Far reaches about 9 dB further, so a first message gets through
LEVEL_RANGE = (-60, -10)                # the Level slider (dB peak)
HEARD_BACK_S = 4.0                      # after the speakers finish a message, the mic has this long to decode it
LATE_ECHO_S = 30.0                      # a "Not heard back" message decoded this long after still turns "Heard back late"
NEAR_LIMIT = 8                          # the byte counter turns amber this close to chat.MAX_BYTES
NAME_MAX = 24                           # characters in a lane's name
LOG_MAX = 200                           # messages kept in the log
INBOX_MAX = 2000                        # mic blocks waiting for the receiver (~20 s); more drop the oldest
POLL_MS = 200                           # the page's clock while a message is on air or awaiting its echo
TICK_MS = 250                           # the incoming placeholders' and the receiver's health clock
STALL_S = 1.0                           # no mic blocks for this long: nothing counts as coming in
ARRIVING_S = 0.5                        # a frame start must last this long before "A message is arriving…" shows
GONE_S = 1.5                            # a placeholder whose frame ended waits this long for its message
WEAK_DB = 10.0                          # others' messages say how close they came only below this much to spare
FAST_TOO_DB = 12.0                      # a Far message heard back with this much to spare would have made it in Fast
CLASH_S = 600.0                         # "Someone else is sending on your lane" lasts this long after they were heard
JUST_DB = 3.0                           # a Fast message heard back with less than this: Far is safer here
BUBBLE_SHARE = 0.86                     # a bubble's widest, as a share of the log's width
NBSP = "\u00a0"
INTRO = (f"Short messages sent as sound between 18,000 and 20,000{NBSP}Hz, which most adults can't hear. Everyone "
         "in the room picks the same number of lanes and a lane of their own; the app reads every lane it hears, "
         "at any number of lanes.")
_NAME_KEY = re.compile(r"^(\d+)/(\d+)$")


# ---- the receiver, off the GUI thread -------------------------------------------------------------

class Listener(QObject):
    """An engine sink: `write` queues mic blocks (the analysis thread), a thread of its own feeds the receivers and
    `heard` brings (generation, messages) to the GUI thread. `set_receivers` swaps them ([]: no decoding); blocks
    and messages from older receivers are dropped by generation. A receiver error stops decoding and stays in
    `error` until the next `set_receivers`."""

    heard = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()           # the receivers (not thread-safe) and their generation
        self._rxs: list[chat.Receiver] = []
        self.gen = 0
        self._inbox: deque = deque(maxlen=INBOX_MAX)   # full: the oldest block drops (atomically)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._progress: dict[tuple[int, int], tuple[float, float | None]] = {}
        self._last_block = 0.0                  # time.monotonic() of the newest mic block
        self.error = ""

    @property
    def on(self) -> bool:
        return bool(self._rxs)

    def set_receivers(self, rxs: list[chat.Receiver]) -> None:
        with self._lock:
            self._rxs = list(rxs)
            self.gen += 1
            self._inbox.clear()
            self._progress = {}
            self.error = ""
        if rxs and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="audiolab chat receiver", daemon=True)
            self._thread.start()

    def write(self, x) -> None:
        """The analysis thread: queue the block (cheap; the receivers run on this listener's thread)."""
        if not self._rxs:
            return
        self._inbox.append((self.gen, np.array(x, np.float32, copy=True).reshape(-1)))
        self._last_block = time.monotonic()
        self._wake.set()

    def progress(self) -> dict[tuple[int, int], tuple[float, float | None]]:
        """(lanes, lane) -> (seconds heard, the whole frame's seconds or None before its header checks) for frames
        coming in; nothing once the mic has sent no sound for STALL_S (unplugged, stopped)."""
        if time.monotonic() - self._last_block > STALL_S:
            return {}
        return self._progress

    def receiving(self) -> dict[tuple[int, int], float]:
        """(lanes, lane) -> seconds heard, for frames whose header has checked (so the lane is certain)."""
        return {key: heard for key, (heard, total) in self.progress().items() if total is not None}

    def close(self) -> None:
        self.set_receivers([])
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.25)
            self._wake.clear()
            blocks = []
            while True:
                try:
                    blocks.append(self._inbox.popleft())
                except IndexError:
                    break
            messages: list[chat.Message] = []
            with self._lock:
                rxs, gen = self._rxs, self.gen
                xs = [x for g, x in blocks if g == gen]
                if not rxs or not xs:
                    continue
                try:
                    x = np.concatenate(xs)
                    for rx in rxs:
                        messages += rx.feed(x)
                    self._progress = chat.progress_across(rxs)      # one plan's message rings in the others
                except Exception as e:          # shown on the page rather than lost with this thread
                    self.error = f"{type(e).__name__}: {e}"
                    self._rxs, self._progress, messages = [], {}, []
            if messages:
                try:
                    self.heard.emit((gen, sorted(messages, key=lambda m: m.start_s)))
                except RuntimeError:            # the window closed meanwhile
                    return


# ---- the message log ------------------------------------------------------------------------------

class _Body(QWidget):
    """A message's text: wraps at spaces, and anywhere inside a word too long for the bubble."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self.text = text
        self.setAccessibleName(text)
        self._doc = QTextDocument(self)
        self._doc.setDocumentMargin(0)
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self._doc.setDefaultTextOption(opt)
        self._doc.setDefaultFont(self.font())
        self._doc.setPlainText(text)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.FontChange:
            self._doc.setDefaultFont(self.font())
            self.updateGeometry()
        super().changeEvent(event)

    def _height(self, width: int) -> int:
        self._doc.setTextWidth(max(1, width))
        return math.ceil(self._doc.size().height())

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._height(width)

    def sizeHint(self) -> QSize:
        self._doc.setTextWidth(-1)
        width = math.ceil(self._doc.idealWidth()) + 1
        return QSize(width, self._height(width))

    def minimumSizeHint(self) -> QSize:
        return QSize(24, self.fontMetrics().height())

    def paintEvent(self, event) -> None:
        self._doc.setTextWidth(self.width())
        p = QPainter(self)
        ctx = QAbstractTextDocumentLayout.PaintContext()
        ctx.palette.setColor(QPalette.ColorRole.Text, QColor(theme.TEXT))
        self._doc.documentLayout().draw(p, ctx)
        p.end()


class _Bubble(QFrame):
    """A message's frame. The log is one Tab stop (the newest message, or the one last visited); Up/Down,
    Page Up/Down, Home and End move between messages, Ctrl+C copies, the menu key opens Copy / Copy all / Clear."""

    def __init__(self, gui: ChatGui, mine: bool):
        super().__init__()
        self.gui = gui
        self.entry: Entry | None = None
        self.setObjectName("chatMine" if mine else "chatOther")
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda pos: gui._menu(self.mapToGlobal(pos), self.entry))

    def keyPressEvent(self, event) -> None:
        moves = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1, Qt.Key.Key_PageUp: -5, Qt.Key.Key_PageDown: 5,
                 Qt.Key.Key_Home: -LOG_MAX, Qt.Key.Key_End: LOG_MAX}
        if event.matches(QKeySequence.StandardKey.Copy) and self.entry is not None:
            QGuiApplication.clipboard().setText(self.entry.text)
        elif event.key() in moves and not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            self.gui._step_focus(self, moves[event.key()])
        else:
            super().keyPressEvent(event)

    def focusInEvent(self, event) -> None:
        self.gui._set_tab_stop(self)
        super().focusInEvent(event)


class _NameLabel(QLabel):
    """A bubble's sender name: double-click renames the lane."""

    doubleClicked = Signal()

    def mouseDoubleClickEvent(self, event) -> None:
        self.doubleClicked.emit()


class _LaneCombo(QComboBox):
    """My lane: the lanes, then "Name lanes…". The arrow keys and the wheel stop at the last lane, so the naming
    item opens only when picked from the list."""

    def __init__(self):
        super().__init__()
        self.lanes = 2

    def _step(self, delta: int) -> None:
        self.setCurrentIndex(min(max(self.currentIndex() + delta, 0), self.lanes - 1))

    def keyPressEvent(self, event) -> None:
        steps = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1, Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1,
                 Qt.Key.Key_PageUp: -8, Qt.Key.Key_PageDown: 8, Qt.Key.Key_Home: -8, Qt.Key.Key_End: 8}
        if event.key() in steps and not event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self._step(steps[event.key()])
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:
        dy = event.angleDelta().y()
        if dy:
            self._step(-1 if dy > 0 else 1)
        event.accept()


@dataclass
class Entry:
    """One message in the log. Mine: `state` is sending / sent / heard / lost / stopped."""
    mine: bool
    text: str
    lanes: int
    lane: int
    mode: str
    at: float                                   # time.time() it arrived or was sent
    bubble: _Bubble
    note: QLabel
    head: QLabel | None = None                  # others: the sender's name and time
    action: QLabel | None = None                # mine: a link under the note (Send again in Far, mode advice)
    holder: QWidget | None = None               # the log row holding the bubble
    spare_db: float | None = None
    capped: bool = False                        # the SNR hit the engine's cap: spare_db is "at least"
    late: bool = False                          # mine: heard back after it had turned "Not heard back"
    state: str = ""
    seconds: float = 0.0                        # mine: on-air time
    ends: float | None = None                   # mine: time.monotonic() the speakers finished
    can_hear: bool = False                      # mine: the mic was listening when it was sent
    retried: bool = False                       # mine: "Send again" was used


@dataclass
class _Incoming:
    """A placeholder bubble for a message still coming in."""
    holder: QWidget
    bubble: QFrame
    head: QLabel
    bar: QProgressBar
    note: QLabel
    gone: float | None = None                   # time.monotonic() its frame left the receiver's progress


def _clock(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M")


def _spare(spare_db: float | None, at_least: bool = False) -> str:
    """'12 dB to spare', '30+ dB to spare' (at the engine's cap), 'Only just heard'."""
    if spare_db is None:
        return ""
    if spare_db < 0.5:
        return "Only just heard"
    return f"{spare_db:.0f}{'+' if at_least else ''}{NBSP}dB to spare"


def _letters(bits_per_s: float) -> str:
    per_s = bits_per_s / 8
    return f"about {per_s:.0f} letters a second" if per_s >= 1.5 else \
        f"about one letter every {1 / per_s:.0f}{NBSP}s" if per_s > 0 else "very slowly"


def _duration(seconds: float) -> str:
    """'4.2 s', or '2 min 05 s' for long ones."""
    if seconds < 60:
        return f"{seconds:.1f}{NBSP}s" if seconds < 10 else f"{seconds:.0f}{NBSP}s"
    m, s = divmod(round(seconds), 60)
    return f"{m}{NBSP}min {s:02d}{NBSP}s"


def _left(seconds: float) -> str:
    """A countdown in whole seconds: '3 s', '2:05'."""
    n = math.ceil(max(0.0, seconds))
    return f"{n}{NBSP}s" if n < 60 else f"{n // 60}:{n % 60:02d}"


def _link(href: str, text: str) -> str:
    return f"<a href='{href}' style='color: {theme.ACCENT}; text-decoration: none'>{html.escape(text)}</a>"


def _link_label(align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft) -> QLabel:
    label = QLabel()
    label.setObjectName("chatNote")
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setAlignment(align)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                  | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
    return label


# ---- the page ------------------------------------------------------------------------------------

class ChatGui(QObject):
    """The Chat page and everything behind it (as `win.chat_gui`)."""

    _encoded = Signal(object)                   # (job, samples or the error): encoding runs off the GUI thread

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.names: dict[str, str] = {}
        self.entries: list[Entry] = []
        self.unread = 0
        self.player = ClipPlayer()
        self.sending: Entry | None = None
        self.preparing: tuple | None = None    # (text, lanes, lane, mode, fs) being encoded
        self.listener = Listener(self)
        self.listener.heard.connect(self._heard)
        self._encoded.connect(self._play)
        self._rx_problem = ""                   # why the mic can't hear (no mic, a slow rate), as rich text
        self._shown_error = ""
        self._clash: tuple[int, int, float] | None = None  # someone else decoded on (lanes, lane), when (monotonic)
        self._incoming: dict[tuple[int, int] | None, _Incoming] = {}   # None: a frame not yet tied to a lane
        self._arriving_since: float | None = None
        self._new = 0                           # messages that came in while the log was scrolled up
        self._tab_bubble: _Bubble | None = None
        self._folded_once = False
        self.timer = QTimer(self)
        self.timer.setInterval(POLL_MS)
        self.timer.timeout.connect(self._poll)
        self.page = self._build()
        self.rx_timer = QTimer(self)
        self.rx_timer.setInterval(TICK_MS)
        self.rx_timer.timeout.connect(self._tick)
        self.rx_timer.start()
        win.inspector.pageChanged.connect(self._page_changed)

    # ---- layout ----------------------------------------------------------------------------------
    def _build(self) -> QWidget:
        page = QWidget()
        page.setObjectName("chatPage")
        page.setStyleSheet(
            f"QFrame#chatOther {{ background: {theme.BUTTON}; border: 1px solid {theme.BORDER}; border-radius: 8px; }}"
            f"QFrame#chatMine {{ background: {theme.SELECT_BG}; border: 1px solid {theme.SELECT_BORDER};"
            f" border-radius: 8px; }}"
            f"QFrame#chatOther:focus, QFrame#chatMine:focus {{ border-color: {theme.ACCENT}; }}"
            "QFrame#chatOther QLabel, QFrame#chatMine QLabel { background: transparent; }"
            "QLabel#chatHead { font-size: 9pt; font-weight: 600; }"
            "QLabel#chatNote { font-size: 9pt; }"
            f"QPushButton#chatNew {{ background: {theme.SELECT_BG}; border: 1px solid {theme.SELECT_BORDER};"
            f" color: {theme.ACCENT}; border-radius: 12px; padding: 3px 12px; font-weight: 600; }}"
            f"QPushButton#chatNew:hover {{ border-color: {theme.ACCENT}; }}"
            f"QPushButton#chatNew:focus {{ border-color: {theme.ACCENT}; }}")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(theme.PAGE_MARGIN, 4, theme.PAGE_MARGIN, theme.PAGE_MARGIN)
        lay.setSpacing(theme.ROW_GAP)

        # settings, in a folding section
        self.lanes_seg = Segmented([str(n) for n in chat.LANE_COUNTS])
        self.lanes_seg.changed.connect(lambda _: self._plan_changed())
        self.lane_combo = _LaneCombo()
        self.lane_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.lane_combo.setMinimumContentsLength(10)
        self.lane_combo.setToolTip("The lane you send on: one each, so several people can send at once.\n"
                                   "Name lanes… (at the end of the list) puts names on them: they stay on this PC "
                                   "and cost no air time.")
        self.lane_combo.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.lane_combo.customContextMenuRequested.connect(
            lambda pos: self._lane_menu(self.lane_combo.mapToGlobal(pos)))
        self.lane_combo.currentIndexChanged.connect(self._lane_picked)
        self._lane_i = 0
        self.mode_seg = Segmented(["Fast", "Far"])
        self.mode_seg.set_index(chat.MODES.index(DEFAULT_MODE))
        self.mode_seg.changed.connect(lambda _: self._settings_changed())
        self.level = QSlider(Qt.Orientation.Horizontal)
        self.level.setRange(*LEVEL_RANGE)
        self.level.setValue(int(chat.DEFAULT_LEVEL_DB))
        level_tip = ("How loud you send, in dB below full scale. Louder reaches further; quiet keeps it inaudible "
                     "and spares pets. Start low.")
        self.level.setToolTip(level_tip)
        self.level.setAccessibleName("Level")
        self.level_text = QLabel()
        self.level_text.setMinimumWidth(self.level_text.fontMetrics().horizontalAdvance("-60 dB") + 2)
        self.level_text.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.level.valueChanged.connect(lambda _: self._settings_changed())
        self.listen = QCheckBox("Listen for messages")
        self.listen.setChecked(True)
        self.listen.setToolTip("Decode the messages the mic hears, on every lane. Off: nothing is decoded.")
        self.listen.toggled.connect(lambda _: self._listen_changed())
        lanes_label = QLabel("Lanes")
        lanes_label.setToolTip("Everyone in the room picks the same number, so messages don't overlap.")
        body = QWidget()
        form = QVBoxLayout(body)
        form.setContentsMargins(0, 0, 0, 4)
        form.setSpacing(theme.ROW_GAP)
        form.addLayout(hbox(lanes_label, info_tip(INTRO), None, self.lanes_seg, spacing=8))
        form.addLayout(field_row("My lane", self.lane_combo, "The lane you send on."))
        form.addLayout(field_row("Mode", self.mode_seg, "Fast or Far: receivers hear both."))
        level_label = QLabel("Level")
        level_label.setToolTip(level_tip)
        level_row = hbox(level_label, spacing=8)
        level_row.addSpacing(16)
        level_row.addWidget(self.level, 1)
        level_row.addWidget(self.level_text)
        form.addLayout(level_row)
        form.addWidget(self.listen)
        self.settings_box = Collapsible("Settings", body, expanded=True)
        self.settings_box.button.toggled.connect(lambda _: self._show_summary())
        lay.addWidget(self.settings_box)
        lay.addWidget(divider())

        # what stops messages showing (no mic, a slow sample rate, a receiver error, Listen off, a lane clash)
        self.problem = _link_label()
        self.problem.setObjectName("")
        self.problem.setWordWrap(True)
        self.problem.setStyleSheet(f"color: {theme.WARN};")
        self.problem.linkActivated.connect(self._problem_link)
        self.problem.hide()
        lay.addWidget(self.problem)

        # the log: newest at the bottom, then any messages still coming in
        self.log_area = QScrollArea()
        self.log_area.setFrameShape(QFrame.Shape.NoFrame)
        self.log_area.setWidgetResizable(True)
        self.log_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.log_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.log_box = QWidget()
        self.log_box.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.log_box.customContextMenuRequested.connect(lambda pos: self._menu(self.log_box.mapToGlobal(pos)))
        self.log_lay = QVBoxLayout(self.log_box)
        self.log_lay.setContentsMargins(0, 0, 10, 0)    # clear of the scroll bar
        self.log_lay.setSpacing(8)
        self.log_lay.addStretch(1)
        self.incoming_box = QWidget()
        self.incoming_lay = QVBoxLayout(self.incoming_box)
        self.incoming_lay.setContentsMargins(0, 0, 0, 0)
        self.incoming_lay.setSpacing(8)
        self.incoming_box.hide()
        self.log_lay.addWidget(self.incoming_box)
        self.log_area.setWidget(self.log_box)
        bar = self.log_area.verticalScrollBar()
        self._stick = True                      # follow the newest message while scrolled to the bottom
        bar.valueChanged.connect(self._scrolled)
        bar.rangeChanged.connect(
            lambda _lo, hi: self.log_area.verticalScrollBar().setValue(hi) if self._stick else None)
        self.new_btn = QPushButton(self.log_area)
        self.new_btn.setObjectName("chatNew")
        self.new_btn.setToolTip("Go to the newest message")
        self.new_btn.clicked.connect(self._to_bottom)
        self.new_btn.hide()
        self.empty = QWidget()
        empty_lay = QVBoxLayout(self.empty)
        empty_lay.setContentsMargins(0, 0, 0, 0)
        empty_lay.addStretch(1)
        for line in (f"Messages sent above 18,000{NBSP}Hz show up here",
                     "Others need Audio Lab and a lane of their own"):
            label = muted_label(line)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_lay.addWidget(label)
        empty_lay.addStretch(1)
        self.empty.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        lay.addWidget(self.log_area, 1)
        lay.addWidget(self.empty, 1)
        self.log_area.hide()

        # the composer
        self.text = QLineEdit()
        self.text.setPlaceholderText("Message")
        self.text.setAccessibleName("Message")
        self.text.textChanged.connect(lambda _: self._show_send_state())
        self.text.returnPressed.connect(self.send)
        self.text.installEventFilter(self)      # Esc stops a message on air
        self._viewport.installEventFilter(self)  # bubbles follow the log's width
        self.counter = QLabel()
        self.counter.setObjectName("chatCount")
        self.airtime = muted_label(wrap=False)
        self.airtime.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.send_btn = primary_button("Send")
        self.send_btn.clicked.connect(self._send_clicked)
        lay.addWidget(self.text)
        lay.addLayout(hbox(self.counter, None, self.airtime, spacing=8))
        lay.addWidget(self.send_btn)
        self._fill_lanes()
        self._settings_changed()
        self._show_problems()
        return page

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if obj is self._viewport and kind == QEvent.Type.Resize:
            width = int(event.size().width() * BUBBLE_SHARE)
            for e in self.entries:
                e.bubble.setMaximumWidth(width)
            for inc in self._incoming.values():
                inc.bubble.setMaximumWidth(width)
            self._place_new()
        elif obj is self.text and kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) \
                and event.key() == Qt.Key.Key_Escape and self._busy():
            event.accept()                      # the box takes Esc (no window shortcut), and Esc stops the message
            if kind == QEvent.Type.KeyPress:
                self.stop_send()
            return True
        return False

    @property
    def _viewport(self) -> QWidget:
        """The log's viewport, looked up each time (a kept Python wrapper of it can go stale)."""
        return self.log_area.viewport()

    # ---- settings --------------------------------------------------------------------------------
    @property
    def lanes(self) -> int:
        return chat.LANE_COUNTS[max(0, self.lanes_seg.index())]

    @property
    def lane(self) -> int:
        return self._lane_i + 1

    @property
    def mode(self) -> str:
        return chat.MODES[max(0, self.mode_seg.index())]

    def plan(self) -> chat.Plan:
        return chat.Plan(self.lanes)

    def lane_label(self, lanes: int, lane: int) -> str:
        """A lane's local name, else 'Lane 2'."""
        return self.names.get(f"{lanes}/{lane}") or f"Lane {lane}"

    def _who(self, lanes: int, lane: int) -> str:
        """A sender: the lane's name, 'Lane 2', or 'Lane 3 of 4' on another number of lanes than mine."""
        name = self.names.get(f"{lanes}/{lane}")
        return name or (f"Lane {lane}" if lanes == self.lanes else f"Lane {lane} of {lanes}")

    def rename_lane(self, lane: int, name: str, lanes: int | None = None) -> None:
        """Name a lane of a plan (default: the current one) on this PC; an empty name clears it."""
        lanes = self.lanes if lanes is None else lanes
        name = " ".join(name.split())[:NAME_MAX]
        key = f"{lanes}/{lane}"
        if name:
            self.names[key] = name
        else:
            self.names.pop(key, None)
        self._fill_lanes()
        self._show_heads()

    def _ask_name(self, lane: int, lanes: int | None = None) -> None:
        lanes = self.lanes if lanes is None else lanes
        name, ok = QInputDialog.getText(self.win, f"Name lane {lane}",
                                        "Name (only on this PC; empty for none):",
                                        text=self.names.get(f"{lanes}/{lane}", ""))
        if ok:
            self.rename_lane(lane, name, lanes)

    def _lane_menu(self, at) -> None:
        menu = QMenu(self.lane_combo)
        for lane in range(1, self.lanes + 1):
            name = self.names.get(f"{self.lanes}/{lane}")
            menu.addAction(f"Name lane {lane}…" + (f" ({name})" if name else ""),
                           lambda _=False, n=lane: self._ask_name(n))
        menu.exec(at)

    def _fill_lanes(self) -> None:
        """The lane list for the current lane count, with each lane's name, then "Name lanes…"; the pick kept where
        it can be."""
        combo = self.lane_combo
        combo.blockSignals(True)
        combo.clear()
        for lane in range(1, self.lanes + 1):
            name = self.names.get(f"{self.lanes}/{lane}")
            combo.addItem(f"Lane {lane} · {name}" if name else f"Lane {lane}")
        combo.insertSeparator(self.lanes)
        combo.addItem("Name lanes…")
        combo.setItemData(self.lanes + 1, "Put names on the lanes (only on this PC)", Qt.ItemDataRole.ToolTipRole)
        combo.lanes = self.lanes
        self._lane_i = min(max(self._lane_i, 0), self.lanes - 1)
        combo.setCurrentIndex(self._lane_i)
        combo.blockSignals(False)

    def _lane_picked(self, i: int) -> None:
        if 0 <= i < self.lanes:
            self._lane_i = i
            self._settings_changed()
            return
        self.lane_combo.blockSignals(True)      # "Name lanes…": keep the lane, offer the names
        self.lane_combo.setCurrentIndex(self._lane_i)
        self.lane_combo.blockSignals(False)
        QTimer.singleShot(0, lambda: self._lane_menu(
            self.lane_combo.mapToGlobal(self.lane_combo.rect().bottomLeft())))

    def _plan_changed(self) -> None:
        self._fill_lanes()
        self._settings_changed()
        self._show_heads()

    def _listen_changed(self) -> None:
        self._rebuild()
        self._show_summary()

    def _settings_changed(self) -> None:
        if self._clash is not None and self._clash[:2] != (self.lanes, self.lane):
            self._clash = None                  # moved off that lane: the warning is answered
        plan = self.plan()
        self.level_text.setText(f"{self.level.value()} dB")
        fast, far = (plan.threshold_db(m) for m in ("fast", "far"))
        tips = [f"Fast: {_letters(plan.bit_rate('fast'))}; needs a clearer signal.",
                f"Far: {_letters(plan.bit_rate('far'))}; still decodes a signal {fast - far:.0f}{NBSP}dB weaker, so "
                "it reaches further."]
        for i, tip in enumerate(tips):
            self.mode_seg.group.button(i).setToolTip(tip + " Receivers hear both modes.")
        for i, n in enumerate(chat.LANE_COUNTS):
            self.lanes_seg.group.button(i).setToolTip(
                f"{n} lanes: up to {n} people send at once. Pick the same number as everyone else (messages on "
                "another number still show).")
        self._show_summary()
        self._show_send_state()
        self._show_problems()
        last = self._last_mine()
        if last is not None:
            self._show_mine(last)               # its mode advice depends on the Mode now set

    def _show_summary(self) -> None:
        """The folded Settings header says what is set."""
        b = self.settings_box.button
        b.setText("Settings" if b.isChecked() else
                  f"Settings · Lane {self.lane} of {self.lanes} · {self.mode.capitalize()}"
                  + ("" if self.listen.isChecked() else " · Not listening"))

    def _show_heads(self) -> None:
        for e in self.entries:
            if e.head is not None:
                e.head.setText(self._head_text(e))
                self._describe(e)
        for key, inc in self._incoming.items():
            if key is not None:
                inc.head.setText(f"{self._who(*key)} is sending…")

    # ---- receiving -------------------------------------------------------------------------------
    def attach(self) -> None:
        """The input (re)opened: fresh receivers at its rate, and the sink in the engine."""
        eng = self.win.engine
        with eng.lock:
            if self.listener not in eng.sinks:
                eng.sinks.append(self.listener)
        self._rebuild()

    def detach(self) -> None:
        """No input: no receivers (nothing half-heard stays on the chip)."""
        self._rebuild()

    def _rebuild(self) -> None:
        inp = self.win.input
        problem, rxs = "", []
        if self.listen.isChecked():
            if inp is None:
                problem = f"No mic, so messages can't be heard: pick one on the {_link('mic', 'Mic page')}."
            else:
                rate = int(inp.rate)
                try:
                    rxs = [chat.Receiver(chat.Plan(n), rate) for n in chat.LANE_COUNTS]
                except chat.ChatError:
                    problem = (f"The mic's sample rate ({rate:,}&nbsp;Hz) can't hear 18,000&nbsp;Hz and up: pick "
                               f"44,100&nbsp;Hz or more on the {_link('mic', 'Mic page')}.")
        self.listener.set_receivers(rxs)
        for e in self.entries:                  # the receivers that would have heard these are gone
            if e.mine and e.state in ("sending", "sent"):
                e.can_hear = False
        self._rx_problem = problem
        self._shown_error = ""
        self._show_problems()
        self._show_incoming()

    def _show_problems(self) -> None:
        if self._rx_problem:
            text = self._rx_problem
        elif self.listener.error:
            text = (f"The receiver stopped ({html.escape(self.listener.error)}): "
                    f"{_link('restart', 'start it again')}")
        elif not self.listen.isChecked():
            text = f"Not listening, so no messages show: {_link('listen', 'turn Listen on')}"
        elif (self._clash is not None and self._clash[:2] == (self.lanes, self.lane)
              and time.monotonic() - self._clash[2] < CLASH_S):
            text = f"Someone else is sending on your lane: {_link('lane', 'pick another')}"
        else:
            text = ""
        if self.problem.text() != text:
            self.problem.setText(text)
        self.problem.setVisible(bool(text))

    def _problem_link(self, href: str) -> None:
        if href == "mic":
            self.win.inspector.show_page("mic")
        elif href == "listen":
            self.listen.setChecked(True)
        elif href == "restart":
            self._rebuild()
        elif href == "lane":
            self.lane_combo.setFocus()
            self.lane_combo.showPopup()

    def _tick(self) -> None:
        """TICK_MS: the placeholders follow the receivers; a receiver error shows at once."""
        if self.listener.error != self._shown_error:
            self._shown_error = self.listener.error
            self._show_problems()
        self._show_incoming()

    def _echo_keys(self) -> set[tuple[int, int]]:
        """(lanes, lane) of my messages on air or awaiting their echo (the mic hearing them isn't news)."""
        return {(e.lanes, e.lane) for e in self.entries
                if e.mine and (e is self.sending or (e.state == "sent" and e.can_hear))}

    def _show_incoming(self) -> None:
        """A placeholder per lane with a frame coming in (once its header has checked: who and how long), or one
        lane-less "A message is arriving…" before that; none for my own messages' echoes."""
        now = time.monotonic()
        prog = self.listener.progress() if self.listener.on else {}
        echo = self._echo_keys()
        named = {k: v for k, v in prog.items() if v[1] is not None and k not in echo}
        if not echo and not named and any(v[1] is None for v in prog.values()):
            self._arriving_since = self._arriving_since or now
        else:
            self._arriving_since = None         # (my own message makes neighbouring lanes ring: no guessing then)
        for key, (heard, total) in named.items():
            inc = self._incoming.get(key) or self._add_incoming(key)
            inc.gone = None
            inc.bar.setValue(min(1000, round(1000 * heard / total)) if total > 0 else 1000)
            left = total - heard
            inc.note.setText(f"about {_left(left)} left" if left >= 1 else "almost there")
        for key, inc in list(self._incoming.items()):
            if key is not None and key not in named:
                inc.gone = inc.gone or now
                if now - inc.gone > GONE_S:
                    self._drop_incoming(key)
        arriving = self._arriving_since is not None and now - self._arriving_since >= ARRIVING_S
        if arriving and None not in self._incoming:
            self._add_incoming(None)
        elif not arriving and None in self._incoming:
            self._drop_incoming(None)
        self._show_log()

    def _add_incoming(self, key: tuple[int, int] | None) -> _Incoming:
        bubble = QFrame()
        bubble.setObjectName("chatOther")
        bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        bubble.setMaximumWidth(max(120, int(self._viewport.width() * BUBBLE_SHARE)))
        lay = QVBoxLayout(bubble)
        lay.setContentsMargins(10, 6, 10, 8)
        lay.setSpacing(4)
        head = QLabel(f"{self._who(*key)} is sending…" if key is not None else "A message is arriving…")
        head.setObjectName("chatHead")
        bar = QProgressBar()
        bar.setTextVisible(False)
        bar.setFixedHeight(4)
        bar.setMinimumWidth(160)
        bar.setRange(0, 1000 if key is not None else 0)     # (0, 0): busy, the length isn't known yet
        note = QLabel()
        note.setObjectName("chatNote")
        note.setStyleSheet(f"color: {theme.MUTED};")
        note.setVisible(key is not None)
        if key is not None:
            bubble.setToolTip(f"Lane {key[1]} of {key[0]}: the message shows here once all of it is in.")
        else:
            bubble.setToolTip("Something between 18,000 and 20,000 Hz looks like the start of a message; who sends "
                              "it shows once its first part checks out.")
        bubble.setAccessibleName(head.text())
        for w in (head, bar, note):
            lay.addWidget(w)
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(bubble)
        row.addStretch(1)
        self.incoming_lay.addWidget(holder)
        inc = _Incoming(holder, bubble, head, bar, note)
        self._incoming[key] = inc
        self.incoming_box.show()
        return inc

    def _drop_incoming(self, key: tuple[int, int] | None) -> None:
        inc = self._incoming.pop(key, None)
        if inc is not None:
            inc.holder.deleteLater()
        self.incoming_box.setVisible(bool(self._incoming))

    def _heard(self, payload) -> None:
        gen, messages = payload
        if gen != self.listener.gen:
            return
        for m in messages:
            self._drop_incoming((m.lanes, m.lane))
            mine = self._my_echo(m)
            if mine is not None:
                mine.late = mine.state == "lost"
                mine.state, mine.spare_db, mine.capped = "heard", m.spare_db, m.snr_capped
                self._show_mine(mine)
                if not self._folded_once and self.settings_box.button.isChecked():
                    self._folded_once = True    # it works: give the log the room
                    self.settings_box.set_expanded(False)
                continue
            if (m.lanes, m.lane) == (self.lanes, self.lane):
                self._clash = (m.lanes, m.lane, time.monotonic())
                self._show_problems()
                QTimer.singleShot(round(CLASH_S * 1000) + 100, self, self._show_problems)   # then it goes
            self._add_other(m)
        self._poll()

    def _my_echo(self, m: chat.Message) -> Entry | None:
        """My message that `m` is the mic hearing: the newest one with that lane count, lane and text that is on air
        (and played to its end), awaiting its echo, or turned "Not heard back" less than LATE_ECHO_S ago."""
        now = time.monotonic()
        for e in reversed(self.entries):
            if not (e.mine and e.can_hear and (e.lanes, e.lane, e.text) == (m.lanes, m.lane, m.text)):
                continue
            if e is self.sending and self.player.position_s >= e.seconds - 0.5:
                return e
            if e.state == "sent" or (e.state == "lost" and e.ends is not None and now - e.ends <= LATE_ECHO_S):
                return e
        return None

    def _add_other(self, m: chat.Message) -> None:
        bubble, lay = self._bubble(mine=False)
        head = _NameLabel()
        head.setObjectName("chatHead")
        head.setToolTip(f"Lane {m.lane} of {m.lanes}. Double-click to name it (only on this PC).")
        note = QLabel()
        note.setObjectName("chatNote")
        note.setTextFormat(Qt.TextFormat.RichText)
        entry = Entry(False, m.text, m.lanes, m.lane, m.mode, time.time(), bubble, note, head=head,
                      spare_db=m.spare_db, capped=m.snr_capped)
        head.setText(self._head_text(entry))
        head.doubleClicked.connect(lambda lane=m.lane, lanes=m.lanes: self._ask_name(lane, lanes))
        detail = [f"{m.mode.capitalize()} mode"]
        if m.snr_db is not None:
            detail.append(f"{'at least ' if m.snr_capped else ''}{m.snr_db:.0f} dB above the noise in its lane")
        detail.append(f"clocks {m.freq_offset_hz:+.0f} Hz apart")
        weak = m.spare_db is not None and m.spare_db < WEAK_DB
        spare = _spare(m.spare_db, m.snr_capped)
        if weak and m.spare_db >= 0.5:
            spare = f"Weak · {spare}"
        note.setText(f"<span style='color: {theme.WARN if weak else theme.MUTED}'>{html.escape(spare)}</span>")
        note.setToolTip((f"{'At least ' if m.snr_capped else ''}{m.spare_db:.0f} dB to spare: how much quieter it "
                         "could have been and still come through. " if m.spare_db is not None else "")
                        + "; ".join(detail) + ".")
        note.setVisible(weak)
        lay.addWidget(head)
        lay.addWidget(_Body(m.text))
        lay.addWidget(note)
        self._append(entry)
        self._describe(entry)
        who = self._who(m.lanes, m.lane)
        QAccessible.updateAccessibility(QAccessibleAnnouncementEvent(bubble, f"{who}: {m.text}"))
        if self.win.inspector.current() != "chat":
            self.unread += 1
            self._show_unread()
        if not self.win.isActiveWindow():
            QApplication.alert(self.win)        # the taskbar button flashes; no window opens

    def _head_text(self, e: Entry) -> str:
        return f"{self._who(e.lanes, e.lane)} · {_clock(e.at)}"

    def _describe(self, e: Entry) -> None:
        """What a screen reader says for the bubble: who, when, the text; then how it went."""
        who = "You" if e.mine else self._who(e.lanes, e.lane)
        e.bubble.setAccessibleName(f"{who}, {_clock(e.at)}: {e.text}")
        e.bubble.setAccessibleDescription(re.sub("<[^>]+>", "", e.note.text()).replace(NBSP, " ")
                                          if e.mine or e.note.isVisibleTo(e.bubble) else "")

    # ---- sending ---------------------------------------------------------------------------------
    def _bytes(self) -> int:
        return len(self.text.text().encode("utf-8"))

    def _busy(self) -> bool:
        return self.sending is not None or self.preparing is not None

    def _show_send_state(self) -> None:
        n = self._bytes()
        over = n > chat.MAX_BYTES
        near = n >= chat.MAX_BYTES - NEAR_LIMIT
        colour = theme.WARN if near else theme.MUTED
        self.counter.setText(f"<span style='color: {colour}; font-weight: {600 if over else 400}'>"
                             f"{n}/{chat.MAX_BYTES}</span>")
        self.counter.setToolTip(f"Too long: {chat.MAX_BYTES} bytes at most. Accented letters take 2, emoji 4."
                                if over else f"Bytes of text, up to {chat.MAX_BYTES}. Accented letters take 2, "
                                             "emoji 4.")
        text = self.text.text()
        seconds = None
        if text.strip() and not over:
            try:
                seconds = self.plan().seconds(text, self.mode)
            except chat.ChatError:
                seconds = None
        if over:
            extra = n - chat.MAX_BYTES
            self.airtime.setText(f"<span style='color: {theme.WARN}'>{extra} byte{'' if extra == 1 else 's'} "
                                 "too many</span>")
        else:
            self.airtime.setText(f"{_duration(seconds)} on air" if seconds is not None else "")
        self.airtime.setToolTip("How long the message plays. One message is on air at a time.")
        locked = _locked_by(self.win)
        b = self.send_btn
        if self.sending is not None:
            label = f"Stop · {_left(self.sending.seconds - self.player.position_s)}"
            tip = "Stop the message on the speakers now (Esc in the message box too)."
        elif self.preparing is not None:
            label, tip = "Stop", "The message is being made: Stop drops it (Esc in the message box too)."
        else:
            label = "Send"
            tip = locked or "Plays the message on the speakers (Enter sends too). Start with a low speaker volume."
        busy = self._busy()
        b.setEnabled(busy or (not locked and bool(text.strip()) and not over))
        if b.text() != label:
            b.setText(label)
        b.setToolTip(tip)
        kind = "danger" if busy else "primary"
        if b.objectName() != kind:
            b.setObjectName(kind)
            b.setIcon(theme.glyph("stop") if busy else QIcon())
            b.setIconSize(QSize(18, 18))
            b.style().unpolish(b)
            b.style().polish(b)

    def _send_clicked(self) -> None:
        if self._busy():
            self.stop_send()
        else:
            self.send()

    def send(self) -> None:
        """Send the typed message (Enter or Send); one message is on air at a time."""
        text = self.text.text()
        if self._busy():
            if text.strip():
                self.win.statusBar().showMessage("One message at a time: send this when the current one ends.",
                                                 5000)
            return
        if _locked_by(self.win) or not text.strip() or self._bytes() > chat.MAX_BYTES:
            return
        self._start(text, self.lanes, self.lane, self.mode, from_box=True)

    def _start(self, text: str, lanes: int, lane: int, mode: str, from_box: bool = False) -> bool:
        """Encode a message off the GUI thread; `_play` puts it on the speakers."""
        try:
            out = audio_io.output_device()
            if out is None:
                raise RuntimeError("no speakers or headphones found.")
            fs = int(out[2])
            chat.Plan(lanes).check_rate(fs)
        except Exception as e:
            self.win.statusBar().showMessage(f"Couldn't send: {e}", 15000)
            return False
        job = (text, lanes, lane, mode, fs)
        level = float(self.level.value())
        self.preparing = job
        if from_box:
            self.text.clear()
        self._show_send_state()

        def work() -> None:
            try:
                result = chat.encode(text, chat.Plan(lanes), lane, fs, mode=mode, level_db=level)
            except Exception as e:              # reported on the GUI thread
                result = e
            try:
                self._encoded.emit((job, result))
            except RuntimeError:                # the window closed meanwhile
                pass

        threading.Thread(target=work, name="audiolab chat encode", daemon=True).start()
        return True

    def _resend(self, e: Entry) -> None:
        """"Send again (in Far)" under a message that wasn't heard back."""
        locked = _locked_by(self.win)
        if self._busy() or locked:
            self.win.statusBar().showMessage(locked or "One message at a time: try again when this one ends.",
                                             5000)
            return
        if self._start(e.text, e.lanes, e.lane, "far"):
            e.retried = True
            self._show_mine(e)

    def _play(self, payload) -> None:
        job, x = payload
        if job is not self.preparing:           # stopped (or the window closing) while it was being made
            return
        self.preparing = None
        text, lanes, lane, mode, fs = job
        try:
            if isinstance(x, Exception):
                raise x
            self.player.play(x, fs)
        except Exception as e:
            self.win.statusBar().showMessage(f"Couldn't send: {e}", 15000)
            if not self.text.text():
                self.text.setText(text)
            self._show_send_state()
            return
        bubble, lay = self._bubble(mine=True)
        note = QLabel()
        note.setObjectName("chatNote")
        note.setTextFormat(Qt.TextFormat.RichText)
        note.setAlignment(Qt.AlignmentFlag.AlignRight)
        action = _link_label(Qt.AlignmentFlag.AlignRight)
        entry = Entry(True, text, lanes, lane, mode, time.time(), bubble, note, action=action, state="sending",
                      seconds=len(x) / fs, can_hear=self.listener.on)
        action.linkActivated.connect(lambda href, e=entry: self._action(e, href))
        action.hide()
        lay.addWidget(_Body(text))
        lay.addWidget(note)
        lay.addWidget(action)
        previous = self._last_mine()
        self.sending = entry
        self._append(entry)
        if previous is not None:
            self._show_mine(previous)           # its mode advice moves to the newest message
        tl = self.win.timeline
        if tl is not None:
            self.win.marks.append(Marker(tl.now, f"chat: {self.lane_label(lanes, lane)}"))
        self._show_mine(entry)
        self._show_send_state()
        self.timer.start()

    def stop_send(self) -> bool:
        """Stop a message on air or being made (Stop, Esc, an experiment or the Gain finder starts, the devices are
        rescanned); whether there was one."""
        if self.preparing is not None:
            text = self.preparing[0]
            self.preparing = None
            if not self.text.text():
                self.text.setText(text)
            self._show_send_state()
            return True
        e = self.sending
        if e is None:
            return False
        self.player.stop()
        self.player.release()
        self.sending = None
        e.state = "stopped"
        if e in self.entries:
            self._show_mine(e)
        self._show_send_state()
        return True

    def _poll(self) -> None:
        now = time.monotonic()
        e = self.sending
        if e is not None and not self.player.playing:
            self.sending = None
            self.player.release()               # the stream and the clip (tens of MB for a long one) go
            e.ends = now
            if e.state == "sending":            # (heard back already when the mic decoded it before the end)
                e.state = "sent"
        waiting = False
        for m in self.entries:
            if m.mine and m.state == "sent" and m.can_hear:
                if m.ends is not None and now - m.ends > HEARD_BACK_S:
                    m.state = "lost"
                else:
                    waiting = True
            if m.mine and m.state in ("sending", "sent", "lost", "heard", "stopped"):
                self._show_mine(m)
        self._show_send_state()
        if self.sending is None and not waiting:
            self.timer.stop()

    def _last_mine(self) -> Entry | None:
        return next((e for e in reversed(self.entries) if e.mine), None)

    def _advice(self, e: Entry) -> tuple[str, str, str] | None:
        """(href, link text, tooltip) of the mode advice under my newest message, heard back here; else None."""
        if e.state != "heard" or e.spare_db is None or e is not self._last_mine():
            return None
        gap = chat.Plan(e.lanes).threshold_db("fast") - chat.Plan(e.lanes).threshold_db("far")
        if e.mode == "far" and e.spare_db >= FAST_TOO_DB and self.mode == "far":
            return ("fast", "Fast would work here too",
                    f"Far reached this mic with {e.spare_db:.0f} dB to spare; Fast needs about {gap:.0f} dB more but "
                    "is several times quicker. Click to set Mode to Fast.")
        if e.mode == "fast" and e.spare_db < JUST_DB and self.mode == "fast":
            return ("far", "Far is safer here",
                    f"Only just heard. Far decodes a signal about {gap:.0f} dB weaker, so it reaches further. Click to "
                    "set Mode to Far.")
        return None

    def _show_mine(self, e: Entry) -> None:
        if e.state == "sending":
            left = e.seconds - (self.player.position_s if e is self.sending else e.seconds)
            state, colour = f"Sending… {_left(left)}", theme.ACCENT
        elif e.state == "heard":
            spare = _spare(e.spare_db, e.capped)
            spare = spare[:1].lower() + spare[1:]
            state = "Heard back late" if e.late else "Heard back" + (f" · {spare}" if spare else "")
            colour = theme.GOOD
        elif e.state == "lost":
            state, colour = "Not heard back", theme.WARN
        elif e.state == "stopped":
            state, colour = "Stopped", theme.MUTED
        else:
            state, colour = "Sent", theme.MUTED
        text = (f"<span style='color: {theme.MUTED}'>{_clock(e.at)} · </span>"
                f"<span style='color: {colour}'>{html.escape(state)}</span>")
        if e.note.text() != text:
            e.note.setText(text)
        gap = chat.Plan(e.lanes).threshold_db("fast") - chat.Plan(e.lanes).threshold_db("far")
        tips = {"heard": "This PC's mic decoded it: the room carried it. 'To spare' is how much quieter it could "
                         "have been" + (" (at least: it measured at the top of the scale)." if e.capped else ".")
                         + (" It came in after the usual few seconds." if e.late else ""),
                "lost": "This PC's mic didn't decode it. Far reaches further; louder or closer speakers help too.",
                "sent": "Played to the end." + ("" if e.can_hear else " Listening was off, so it wasn't checked."),
                "stopped": "Stopped before the end."}
        e.note.setToolTip(f"{self.lane_label(e.lanes, e.lane)} of {e.lanes}, {e.mode.capitalize()}, "
                          f"{e.seconds:.1f} s on air. " + tips.get(e.state, ""))
        link = None
        if e.state == "lost" and not e.retried:
            link = ("again", "Send again in Far" if e.mode == "fast" else "Send again",
                    f"Plays it again in Far: slower, but it decodes a signal about {gap:.0f} dB weaker. Your Mode "
                    "setting stays as it is." if e.mode == "fast" else "Plays it again, in Far.")
        elif (advice := self._advice(e)) is not None:
            link = advice
        if e.action is not None:
            html_link = _link(link[0], link[1]) if link else ""
            if e.action.text() != html_link:
                e.action.setText(html_link)
            e.action.setToolTip(link[2] if link else "")
            e.action.setVisible(link is not None)
        self._describe(e)

    def _action(self, e: Entry, href: str) -> None:
        if href == "again":
            self._resend(e)
        elif href in chat.MODES:
            self.mode_seg.set_index(chat.MODES.index(href))
            self._settings_changed()

    # ---- log -------------------------------------------------------------------------------------
    def _bubble(self, mine: bool) -> tuple[_Bubble, QVBoxLayout]:
        bubble = _Bubble(self, mine)
        bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        bubble.setMaximumWidth(max(120, int(self._viewport.width() * BUBBLE_SHARE)))
        lay = QVBoxLayout(bubble)
        lay.setContentsMargins(10, 6, 10, 7)
        lay.setSpacing(2)
        return bubble, lay

    def _active(self, e: Entry) -> bool:
        """On air or awaiting its echo: kept when the log trims or clears."""
        return e is self.sending or (e.mine and e.state == "sent" and e.can_hear)

    def _append(self, entry: Entry) -> None:
        entry.bubble.entry = entry
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        if entry.mine:
            row.addStretch(1)
        row.addWidget(entry.bubble)
        if not entry.mine:
            row.addStretch(1)
        entry.holder = holder
        self.log_lay.insertWidget(self.log_lay.count() - 1, holder)     # above the messages still coming in
        self.entries.append(entry)
        while len(self.entries) > LOG_MAX:
            old = next((e for e in self.entries if not self._active(e)), None)
            if old is None:
                break
            self._remove(old)
        if entry.mine:
            self._stick = True                  # my own message: follow it
        elif not self._stick:
            self._new += 1                      # reading back: don't jump, say there is more below
            self._show_new()
        focus = QApplication.focusWidget()
        if not (isinstance(focus, _Bubble) and focus.gui is self):
            self._set_tab_stop(entry.bubble)    # the log's Tab stop is the newest message
        self._show_log()

    def _remove(self, e: Entry) -> None:
        self.entries.remove(e)
        if self._tab_bubble is e.bubble:
            self._tab_bubble = None
        e.holder.deleteLater()

    def _show_log(self) -> None:
        shown = bool(self.entries or self._incoming)
        if self.log_area.isHidden() == shown:
            self.log_area.setVisible(shown)
            self.empty.setVisible(not shown)

    def _scrolled(self, value: int) -> None:
        self._stick = value >= self.log_area.verticalScrollBar().maximum() - 4
        if self._stick and self._new:
            self._new = 0
            self._show_new()

    def _to_bottom(self) -> None:
        bar = self.log_area.verticalScrollBar()
        self._stick = True
        bar.setValue(bar.maximum())
        self._new = 0
        self._show_new()

    def _show_new(self) -> None:
        if self._new:
            text = "1 new message" if self._new == 1 else f"{self._new} new messages"
            self.new_btn.setText(text)
            self.new_btn.setAccessibleName(text)
            self.new_btn.adjustSize()
            self._place_new()
        self.new_btn.setVisible(bool(self._new))
        if self._new:
            self.new_btn.raise_()

    def _place_new(self) -> None:
        b = self.new_btn
        b.move(max(0, (self._viewport.width() - b.width()) // 2), max(0, self.log_area.height() - b.height() - 8))

    def _set_tab_stop(self, bubble: _Bubble) -> None:
        """One Tab stop for the whole log: `bubble` (others take focus by click or the arrow keys)."""
        old = self._tab_bubble
        if old is bubble:
            return
        if old is not None:
            try:
                old.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            except RuntimeError:                # deleted with its row
                pass
        bubble.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._tab_bubble = bubble
        QWidget.setTabOrder(self.listen, bubble)
        QWidget.setTabOrder(bubble, self.text)

    def _step_focus(self, bubble: _Bubble, delta: int) -> None:
        bubbles = [e.bubble for e in self.entries]
        if bubble not in bubbles:
            return
        target = bubbles[min(max(bubbles.index(bubble) + delta, 0), len(bubbles) - 1)]
        self._set_tab_stop(target)
        target.setFocus(Qt.FocusReason.OtherFocusReason)
        self.log_area.ensureWidgetVisible(target, 0, 8)

    def _menu(self, at, entry: Entry | None = None) -> None:
        menu = QMenu(self.page)
        if entry is not None:
            menu.addAction("Copy", lambda: QGuiApplication.clipboard().setText(entry.text))
        menu.addAction("Copy all", self.copy_all).setEnabled(bool(self.entries))
        menu.addSeparator()
        menu.addAction("Clear", self.clear_log).setEnabled(any(not self._active(e) for e in self.entries))
        menu.exec(at)

    def log_text(self) -> str:
        """The log as text, a line a message: '18:04 Anna: hello'."""
        return "\n".join(f"{_clock(e.at)} {'Me' if e.mine else self._who(e.lanes, e.lane)}: {e.text}"
                         for e in self.entries)

    def copy_all(self) -> None:
        QGuiApplication.clipboard().setText(self.log_text())

    def clear_log(self) -> None:
        """Empty the log (a message still on air or awaiting its echo stays). Nothing is saved anyway."""
        for e in [e for e in self.entries if not self._active(e)]:
            self._remove(e)
        self._new = 0
        self._show_new()
        self.clear_unread()
        self._show_log()

    def clear_unread(self) -> None:
        self.unread = 0
        self._show_unread()

    def _show_unread(self) -> None:
        self.win.inspector.set_page_badge("chat", min(self.unread, 99))

    def _page_changed(self, key: str) -> None:
        if key == "chat":
            self.clear_unread()
            QTimer.singleShot(0, self._to_bottom)

    # ---- the window's hooks ----------------------------------------------------------------------
    def chip(self) -> str:
        """'Sending' while on air; 'Receiving Anna' while a message comes in (plain words)."""
        chips = []
        if self.sending is not None:
            chips.append(f"<span style='color: {theme.ACCENT}'>Sending</span>")
        echo = self._echo_keys()
        who = [html.escape(self._who(*key)) for key in sorted(self.listener.receiving()) if key not in echo]
        if who:
            what = who[0] if len(who) == 1 else ", ".join(who[:-1]) + f" and {who[-1]}"
            chips.append(f"<span style='color: {theme.GOOD}'>Receiving {what}</span>")
        return "&nbsp;&nbsp;&nbsp;".join(chips)

    def close(self) -> None:
        self.timer.stop()
        self.rx_timer.stop()
        self.player.stop()
        self.player.release()
        self.sending = self.preparing = None
        with self.win.engine.lock:
            if self.listener in self.win.engine.sinks:
                self.win.engine.sinks.remove(self.listener)
        self._viewport.removeEventFilter(self)
        self.text.removeEventFilter(self)
        self.listener.close()

    # ---- settings (restored safely from bad values) ----------------------------------------------
    def restore(self, s) -> None:
        lanes = _as_int(s.value(LANES_KEY), 2)
        self.lanes_seg.set_index(chat.LANE_COUNTS.index(lanes) if lanes in chat.LANE_COUNTS else 0)
        self.names = _as_names(s.value(NAMES_KEY))
        lane = _as_int(s.value(LANE_KEY), 1)
        self._lane_i = lane - 1 if 1 <= lane <= self.lanes else 0
        self._fill_lanes()
        mode = s.value(MODE_KEY)
        self.mode_seg.set_index(chat.MODES.index(mode if mode in chat.MODES else DEFAULT_MODE))
        level = _as_float(s.value(LEVEL_KEY), chat.DEFAULT_LEVEL_DB)
        self.level.setValue(int(round(min(max(level, LEVEL_RANGE[0]), LEVEL_RANGE[1]))))
        self.listen.blockSignals(True)
        self.listen.setChecked(_as_bool(s.value(LISTEN_KEY), True))
        self.listen.blockSignals(False)
        self.settings_box.set_expanded(_as_bool(s.value(SETTINGS_OPEN_KEY), True))
        self._settings_changed()
        self._rebuild()

    def save(self, s) -> None:
        s.setValue(LANES_KEY, self.lanes)
        s.setValue(LANE_KEY, self.lane)
        s.setValue(MODE_KEY, self.mode)
        s.setValue(LEVEL_KEY, self.level.value())
        s.setValue(LISTEN_KEY, self.listen.isChecked())
        s.setValue(NAMES_KEY, json.dumps(self.names, ensure_ascii=False, sort_keys=True))
        s.setValue(SETTINGS_OPEN_KEY, self.settings_box.button.isChecked())


def _as_int(v, default: int) -> int:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return int(f) if math.isfinite(f) and f == int(f) else default


def _as_float(v, default: float) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _as_bool(v, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    text = str(v).strip().lower() if v is not None else ""
    return True if text in ("true", "1", "yes") else False if text in ("false", "0", "no") else default


def _as_names(v) -> dict[str, str]:
    """Saved lane names: only '<lanes>/<lane>' keys of real lanes with non-empty text."""
    try:
        data = json.loads(v) if isinstance(v, str) else {}
    except ValueError:
        return {}
    out: dict[str, str] = {}
    if not isinstance(data, dict):
        return out
    for key, name in data.items():
        m = _NAME_KEY.match(str(key))
        if m is None or not isinstance(name, str):
            continue
        lanes, lane = int(m.group(1)), int(m.group(2))
        name = " ".join(name.split())[:NAME_MAX]
        if lanes in chat.LANE_COUNTS and 1 <= lane <= lanes and name:
            out[f"{lanes}/{lane}"] = name
    return out


# ---- LiveWindow hooks ---------------------------------------------------------------------------------

def install(win) -> None:
    """_build_ui, after the Mic page: the Chat segment page (`win.chat_gui`)."""
    win.chat_gui = ChatGui(win)
    win.inspector.add_page("chat", "Chat", win.chat_gui.page, segment=True, scroll=False)


def restore(win, s) -> None:
    """_restore_settings, before the mic opens: chat/lanes (2), chat/lane (1), chat/mode (far), chat/level_db
    (-30), chat/listen (on), chat/names ({}), chat/settings_open (on)."""
    win.chat_gui.restore(s)


def save(win, s) -> None:
    win.chat_gui.save(s)


def attach(win) -> None:
    win.chat_gui.attach()


def detach(win) -> None:
    win.chat_gui.detach()


def stop_send(win) -> bool:
    return win.chat_gui.stop_send()


def refresh_send_state(win) -> None:
    """Send locks while an experiment runs or the Gain finder is busy: their callers refresh it on every change."""
    g = getattr(win, "chat_gui", None)
    if g is not None:
        g._show_send_state()


def _locked_by(win) -> str:
    """Why Send waits ('' when it needn't): a running experiment or a busy Gain finder share the room's sound."""
    run = getattr(win, "run", None)
    if run is not None and run.running:
        return "An experiment is running: send after it."
    gw = getattr(win, "gain_window", None)
    if gw is not None and (gw.busy or gw.step in gainfinder_window.RUN_STEPS):
        return "The Gain finder is running: send after it."
    return ""


def chip(win) -> str:
    g = getattr(win, "chat_gui", None)
    return g.chip() if g is not None else ""


def close(win) -> None:
    win.chat_gui.close()
