"""Reusable widgets: level meter, tone plate, collapsible sections, cards, segmented buttons, form rows, view
controls."""

from __future__ import annotations

import re
import time
from dataclasses import replace
from html import escape

from PySide6.QtCore import QEvent, QObject, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QTextDocumentFragment
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractSlider, QAbstractSpinBox, QApplication,
                               QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel,
                               QLayout, QPushButton, QSizePolicy, QSlider, QSpinBox, QTabBar, QToolButton,
                               QVBoxLayout, QWidget)

from . import theme
from .display import FRITURE, FRITURE_DB, PALETTE_NAMES, PALETTES, Display
from .display import UNITS as LEVEL_UNITS
from .dsp import (ABSOLUTE, ANALYSES, BASELINE_S, CHANGES, CUSTOM, DEFAULT_FLOOR, DEFAULT_RANGES, EVEN, FLOORS, MEL,
                  MODE_KEYS, SCALES, SPAN_MAX_S, SPAN_MIN_S, Tone, ViewSettings, format_hz, note_name)
from .colour_modes import ROLLING_MAX_S, ROLLING_MIN_S
from .plots import RANGE_LIMITS_DB, level_unit
from .spectrum_panel import AVERAGE, LATEST
from .spectrum_panel import MODES as SPECTRUM_MODES


def section_label(text: str) -> QLabel:
    """A plain group label: muted, semibold, as written."""
    label = QLabel(text)
    label.setObjectName("section")
    return label


def muted_label(text: str = "", wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setObjectName("muted")
    label.setWordWrap(wrap)
    return label


def hbox(*items, spacing: int = 6) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for item in items:
        if item is None:
            lay.addStretch(1)
        elif isinstance(item, QWidget):
            lay.addWidget(item)
        else:
            lay.addLayout(item)
    return lay


def field_row(label: str, widget: QWidget | QLayout, tip: str = "") -> QHBoxLayout:
    """A form row: the label on the left (its tooltip `tip`), the control on the right. The label names the
    control for screen readers: it is the control's buddy (a layout's first widget), and a Segmented row takes
    it as its name."""
    text = QLabel(label)
    if tip:
        text.setToolTip(tip)
    control = widget if isinstance(widget, QWidget) else _first_widget(widget)
    if isinstance(control, Segmented):
        control.set_name(label)
    elif control is not None:
        text.setBuddy(control)
    return hbox(text, None, widget, spacing=8)


def _first_widget(layout: QLayout) -> QWidget | None:
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item.widget() is not None:
            return item.widget()
        if item.layout() is not None and (found := _first_widget(item.layout())) is not None:
            return found
    return None


_PRESS_KEYS = (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter)
_PRESSABLE = (QAbstractButton, QComboBox, QAbstractItemView, QTabBar, QAbstractSlider)
_TYPE_AHEAD = (QComboBox, QAbstractItemView)
_CHORD = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier


class _KeysToFocus(QObject):
    """install_keys_to_focus's filter. It watches only the focused widget of its window (moving as the focus
    moves), so it costs nothing elsewhere."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self._window = window
        self._watched: QWidget | None = None
        app = QApplication.instance()
        app.focusChanged.connect(self._focus_changed)
        self._focus_changed(None, app.focusWidget())

    def _focus_changed(self, _old, new) -> None:
        if self._watched is not None:
            try:
                self._watched.removeEventFilter(self)
            except RuntimeError:                # the widget is gone
                pass
            self._watched = None
        if new is not None and new.window() is self._window:
            new.installEventFilter(self)
            self._watched = new

    def eventFilter(self, obj, ev) -> bool:
        kind = ev.type()
        if kind not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            return False
        mods = ev.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        press = ev.key() in _PRESS_KEYS and mods == Qt.KeyboardModifier.NoModifier
        if kind == QEvent.Type.ShortcutOverride:
            text = ev.text()
            if ((press and isinstance(obj, _PRESSABLE)) or (isinstance(obj, _TYPE_AHEAD) and not mods & _CHORD
                                                             and text.isprintable() and text.strip())):
                ev.accept()                     # the focused control gets the key; the shortcut gives way
                return True
            return False
        if (press and ev.key() != Qt.Key.Key_Space and isinstance(obj, QAbstractButton) and obj.isEnabled()
                and not ev.isAutoRepeat()):
            obj.click()                         # Return/Enter presses a focused button, as Space does
            return True
        return False


SCREEN_SHARE = 0.9          # a new window takes at most this share of the screen (its frame and the taskbar fit)


def fit_screen(win: QWidget, width: int, height: int) -> None:
    """Resize a new top-level window to width × height, or less on a smaller screen."""
    avail = win.screen().availableGeometry()
    win.resize(min(width, int(avail.width() * SCREEN_SHARE)), min(height, int(avail.height() * SCREEN_SHARE)))


def install_keys_to_focus(window: QWidget) -> None:
    """Give the focused control first claim on the keys it uses, ahead of the window's single-key shortcuts:
    Space, Return and Enter on a button, combo box, list, tab bar or slider (Return/Enter click a button), and
    any printable key on a combo box or list (type-ahead). With the focus on the picture, a label or nothing,
    the shortcuts work as before."""
    window._keys_to_focus = _KeysToFocus(window)


def divider() -> QFrame:
    """A 1 px hairline between groups."""
    line = QFrame()
    line.setObjectName("divider")
    line.setFixedHeight(1)
    return line



class Card(QFrame):
    """Rounded panel with a vertical layout."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(12, 10, 12, 12)
        self.layout_.setSpacing(6)


class Collapsible(QWidget):
    """A titled section that folds open and shut."""

    def __init__(self, title: str, content: QWidget, expanded: bool = False, parent=None):
        super().__init__(parent)
        self.content = content
        self.button = QToolButton()
        self.button.setObjectName("collapse")
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setIconSize(QSize(16, 16))
        self.button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.button.toggled.connect(self._toggled)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.button)
        lay.addWidget(content)
        self.set_expanded(expanded)

    def set_expanded(self, on: bool) -> None:
        self.button.setChecked(on)
        self._toggled(on)

    def _toggled(self, on: bool) -> None:
        self.button.setIcon(theme.glyph("chevron-down" if on else "chevron", theme.MUTED))
        self.content.setVisible(on)


class Segmented(QWidget):
    """A row of mutually exclusive buttons."""

    changed = Signal(int)

    def __init__(self, labels: list[str], tips: list[str] | None = None, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        last = len(labels) - 1
        for i, text in enumerate(labels):
            b = QPushButton(text)
            b.setObjectName("segment")
            b.setCheckable(True)
            radius = []
            if i == 0:
                radius.append("border-top-left-radius: 6px; border-bottom-left-radius: 6px;")
            if i == last:
                radius.append("border-top-right-radius: 6px; border-bottom-right-radius: 6px;")
            b.setStyleSheet("".join(radius))
            if tips:
                b.setToolTip(tips[i])
            self.group.addButton(b, i)
            lay.addWidget(b)
        self.group.button(0).setChecked(True)
        self.group.idClicked.connect(self.changed)

    def index(self) -> int:
        return self.group.checkedId()

    def set_index(self, i: int) -> None:
        """Check button i; -1 leaves none checked."""
        if i >= 0:
            self.group.button(i).setChecked(True)
            return
        checked = self.group.checkedButton()
        if checked is not None:
            self.group.setExclusive(False)
            checked.setChecked(False)
            self.group.setExclusive(True)

    def set_name(self, name: str) -> None:
        """Name the row for screen readers: each button reads as its own text, described by `name`."""
        self.setAccessibleName(name)
        for b in self.group.buttons():
            b.setAccessibleDescription(name)


_METER_BORDER = QPen(QColor(theme.BORDER), 1)       # LevelMeter's pens and colours (made once)
_METER_FIELD = QColor(theme.FIELD)
_METER_HOLD = QPen(QColor(theme.TEXT), 1.5)
_METER_CLIP = QColor(theme.BAD)
_METER_TEXT = QColor(theme.TEXT)


class LevelMeter(QWidget):
    """Input level bar from -60 to 0 dBFS with a peak-hold tick and a CLIP warning. `set_peak` takes every
    reading; `refresh` repaints only when what the bar shows has changed."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(150, 20)
        self.setMaximumHeight(22)
        self._level = -120.0
        self._hold = -120.0
        self._hold_at = 0.0
        self._clip_until = 0.0
        self._shown: tuple | None = None        # what the last paint drew (_look)
        self._gradient: tuple[QRectF, QLinearGradient] | None = None    # the bar's colours for its rectangle
        self.setToolTip("Microphone level: speech should bounce around the middle.\n"
                        "Stuck at the far left: the mic is muted or too quiet.\n"
                        "CLIP: too loud, so the sound is cut off; turn the mic gain down.")
        self.setAccessibleName("Microphone level")
        self._described = ("", 0.0)               # the reading in the accessible description, and when

    def reset(self) -> None:
        """Back to silent: no bar, no hold tick, no CLIP (no microphone)."""
        self._level = self._hold = -120.0
        self._hold_at = self._clip_until = 0.0
        self.refresh()

    def set_peak(self, peak_db: float) -> None:
        now = time.monotonic()
        self._level = max(peak_db, self._level - 1.5)
        if peak_db >= self._hold or now - self._hold_at > 1.5:
            self._hold, self._hold_at = peak_db, now
        if peak_db >= -0.3:
            self._clip_until = now + 2.0

    def refresh(self) -> None:
        """Repaint if the bar, the hold tick, CLIP or the reading would look different now. Screen readers get
        the reading as the description, at most once a second."""
        look = self._look()
        if look != self._shown:
            self.update()
        now = time.monotonic()
        if look[3] != self._described[0] and now - self._described[1] >= 1.0:
            self._described = (look[3], now)
            self.setAccessibleDescription(look[3])

    def _look(self) -> tuple[float, float, bool, str]:
        """What a paint draws now: the bar's and the hold tick's share of the scale, CLIP, the reading."""
        clipping = time.monotonic() < self._clip_until
        text = "CLIP" if clipping else ("silent" if self._level < -110 else f"{self._level:.0f} dB")
        return (min(1.0, max(0.0, (self._level + 60) / 60)), min(1.0, max(0.0, (self._hold + 60) / 60)),
                clipping, text)

    def paintEvent(self, event) -> None:
        frac, hold, clipping, text = self._shown = self._look()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(_METER_BORDER)
        p.setBrush(_METER_FIELD)
        p.drawRoundedRect(r, 5, 5)
        text_area = r.adjusted(r.width() - 48, 2, -4, -2)
        inner = r.adjusted(2, 2, -50, -2)                  # the bar; the dB reading sits to its right
        if frac > 0:
            if self._gradient is None or self._gradient[0] != inner:
                grad = QLinearGradient(inner.left(), 0, inner.right(), 0)
                grad.setColorAt(0.0, QColor(theme.GOOD))
                grad.setColorAt(0.75, QColor(theme.GOOD))
                grad.setColorAt(0.85, QColor(theme.WARN))
                grad.setColorAt(1.0, QColor(theme.BAD))
                self._gradient = (inner, grad)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self._gradient[1])
            p.drawRoundedRect(QRectF(inner.left(), inner.top(), inner.width() * frac, inner.height()), 3, 3)
        if hold > 0:
            x = inner.left() + inner.width() * hold
            p.setPen(_METER_HOLD)
            p.drawLine(int(x), int(inner.top()), int(x), int(inner.bottom()))
        f = QFont(self.font())
        f.setPointSizeF(9)
        f.setBold(clipping)
        f.setFeature(QFont.Tag("tnum"), 1)              # the reading keeps its width as it changes
        p.setFont(f)
        p.setPen(_METER_CLIP if clipping else _METER_TEXT)
        p.drawText(text_area, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)
        p.end()


class DisplayOptionsBox(QWidget):
    """The Display section's options (display.py): palette, A-weighting, level units, Clean and
    Hide insignificant. They change only what is drawn, never the analysis or recordings."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.palette = QComboBox()
        for key in PALETTES:
            self.palette.addItem(PALETTE_NAMES[key] + (" (default)" if key == FRITURE else ""), key)
        self.palette.setToolTip("Colours for Absolute, Tones and Unusual; Changes keeps its blue/red. Friture-like is "
                                "Friture's own map (black → purple → red → yellow → white); Inferno and Viridis "
                                "brighten in even steps, easy to read in black and white and with colour blindness.")
        self.palette.currentIndexChanged.connect(lambda _: self.changed.emit())
        lay.addLayout(field_row("Palette", self.palette))
        self.units = Segmented(["dB per Hz", "Friture PSD (dB)"], [
            "Loudness in dB per hertz, where a full-scale sine reads 0 dB in total (default).",
            "Loudness in Friture's units, “PSD (dB)”, so readings match Friture's spectrogram and spectrum "
            "(about 0.4 dB higher at the Standard analysis)."])
        self.units.changed.connect(lambda _: self.changed.emit())
        lay.addLayout(field_row("Level units", self.units))
        self.a_weight = QCheckBox("A-weighting (match what ears hear)")
        self.a_weight.setToolTip("Like a sound-level meter's dB(A): deep rumble and the very highest pitches read "
                                 "quieter. Display only: the picture, colour bar, spectrum and readings change; "
                                 "analysis and recordings don't.")
        self.clean = QCheckBox("Clean")
        self.clean.setToolTip("Smooth the grain in steady parts of the picture, keeping starts, stops and sweeps "
                              "sharp. Untick for the raw view.")
        self.hide = QCheckBox("Hide insignificant")
        self.hide.setToolTip("Fade pixels that aren't clearly above the background's random spread, so only sounds "
                             "that stand out keep their colour.")
        for box in (self.a_weight, self.clean, self.hide):
            box.toggled.connect(lambda _: self.changed.emit())
        lay.addWidget(self.a_weight)
        lay.addLayout(hbox(self.clean, self.hide, None))

    def apply(self, d: Display) -> Display:
        """`d` with the options shown here (its other fields kept)."""
        return replace(d, palette=self.palette.currentData(), units=LEVEL_UNITS[max(0, self.units.index())],
                       a_weight=self.a_weight.isChecked(), clean=self.clean.isChecked(),
                       hide_insignificant=self.hide.isChecked())

    def show_options(self, d: Display) -> None:
        """Show `d`'s options without emitting `changed`."""
        widgets = (self.palette, self.units, self.a_weight, self.clean, self.hide)
        for w in widgets:
            w.blockSignals(True)
        self.palette.setCurrentIndex(max(0, self.palette.findData(d.palette)))
        self.units.set_index(LEVEL_UNITS.index(d.units) if d.units in LEVEL_UNITS else 0)
        self.a_weight.setChecked(bool(d.a_weight))
        self.clean.setChecked(bool(d.clean))
        self.hide.setChecked(bool(d.hide_insignificant))
        for w in widgets:
            w.blockSignals(False)


class ViewControls(QWidget):
    """The view settings as folding sections, listed in `anchors`: colours, frequency range, analysis, display
    (live also: time span and averaging, the spectrum panel)."""

    analysisChanged = Signal()       # needs a new analysis: range, scale, slices, averaging
    displayChanged = Signal()        # only the picture changes: colour mode or range, peak hold
    spanChanged = Signal(float)      # live: seconds shown
    holdReset = Signal()
    fitRequested = Signal()          # Fit colours: set the range once from what's on screen
    baselineRequested = Signal()     # Set baseline: freeze the Changes reference
    autoTurnedOff = Signal(int)      # a manual range edit turned a mode's Auto range off

    DETAILS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
    PRESETS = ("Voice", "Music", "Everything", "High")    # frequency ranges; the combo adds Custom after them
    MODE_LINE = (                    # mode_text: one line per colouring; MODE_TEXT is its tooltip
        "Loudness of each pitch, in dB per hertz.",
        "How far each pitch stands above nearby pitches.",
        "Louder (red) or quieter (blue) than a baseline.",
        "How far each pitch sits above its normal level.")
    MODE_TEXT = (
        "Colour = loudness: how loud each pitch is (dB per hertz). The range stays where you set it, so the "
        "same loudness is always the same colour.",
        "Colour = how far each pitch stands above nearby pitches (±1/3 octave). Hiss and rumble go flat; "
        "thin steady tones light up.",
        "Colour = louder (red) or quieter (blue) than a frozen baseline. Set baseline records the last "
        f"{BASELINE_S:g} s as the reference; experiments record their own before they start.",
        "Colour = how far each pitch sits above its normal level, learnt by the Room monitor. Normal or "
        "quieter stays black, so only what's unusual lights up.")
    UNITS = ("dB/Hz", "dB", "dB", "dB")

    def __init__(self, live: bool, parent=None):
        super().__init__(parent)
        self.live = live
        self.nyquist = 24000.0
        self.top_wanted = 20000.0       # the top asked for (set_view, typed, a look's); shown up to the mic's limit
        self.anchors: dict[str, Collapsible] = {}
        self._display = Display()       # display options; fields without a control here are kept as set
        self.dc_block = True            # ViewSettings.dc_block: no control here (set by looks)

        # ---- Colours ----
        lay = self._section("colours", "Colours", True)
        self.colors = Segmented(["Absolute", "Tones", "Changes", "Unusual"], [
            "Colour = loudness of every pitch (dB per hertz). Best for everyday sounds and music.",
            "Colour = how far each pitch sticks out above nearby pitches. Best for faint steady tones.",
            "Colour = louder (red) or quieter (blue) than a baseline. Best for things that switch on and off.",
            "Colour = how far each pitch sits above what the Room monitor has learnt is normal for this room at "
            "this hour; normal or quieter stays black. Best for spotting a new sound."])
        self.colors.changed.connect(self._mode_changed)
        lay.addWidget(self.colors)
        self.mode_text = muted_label()
        lay.addWidget(self.mode_text)

        bar = ("Or use the colour bar beside the picture: drag to slide the range, drag an end or scroll to "
               "stretch or squeeze it, double-click to reset. Each colouring keeps its own range.")
        self.ranges: dict[int, tuple[float, float]] = dict(DEFAULT_RANGES)
        self.lo, self.hi = self._db_spin(f"Bottom of the colour range.\n{bar}"), \
            self._db_spin(f"Top of the colour range.\n{bar}")
        for s in (self.lo, self.hi):
            s.valueChanged.connect(self._range_typed)
        self.unit = QLabel()
        fit = QPushButton("Fit colours")
        fit.setToolTip("Set the range once from the last 10 seconds (a recording: the picture shown), about the 1st "
                       "to 99.9th percentile rounded out to 10 dB. It then holds until you change it.")
        fit.clicked.connect(self.fitRequested)
        reset = QPushButton("Reset")
        reset.setToolTip("Back to this colouring's standard range.")
        reset.clicked.connect(lambda: self.set_range(self.color_mode, *DEFAULT_RANGES[self.color_mode]))
        lay.addLayout(field_row("Range", hbox(self.lo, QLabel("to"), self.hi, self.unit), bar))
        lay.addLayout(hbox(fit, reset, None))
        self.auto: dict[int, bool] = {m: False for m in range(len(MODE_KEYS))}    # Auto range per mode
        self._auto_shown: dict[int, tuple[float, float]] = {}    # …the auto range on screen, per mode
        self.auto_box = QCheckBox("Auto range (follows the recent peak)")
        self.auto_box.setToolTip("The top sits 5 dB above the loudest moment of the last 10 seconds (a recording: the "
                                 "picture shown); Absolute spans 100 dB, other colourings keep their width. Off by "
                                 "default and set per colouring; dragging, scrolling or double-clicking the colour "
                                 "bar, Fit, Reset or typing a range turns it off.")
        self.auto_box.toggled.connect(self._auto_toggled)
        lay.addWidget(self.auto_box)

        self.changes_box = QWidget()
        cb = QVBoxLayout(self.changes_box)
        cb.setContentsMargins(0, 4, 0, 0)
        cb.setSpacing(8)
        self.set_base = QPushButton(f"Set baseline (last {BASELINE_S:g} s)" if live else "Use the selection as "
                                    "baseline")
        self.set_base.setToolTip(f"Freeze the last {BASELINE_S:g} seconds as the reference: everything after is "
                                 "coloured louder or quieter than it. Do it before you switch something on."
                                 if live else "Freeze the selected stretch as the reference for the colours.")
        self.set_base.clicked.connect(self.baselineRequested)
        self.base_text = muted_label()          # shown once there is a baseline (set_baseline_text)
        self.base_text.hide()
        cb.addLayout(hbox(self.set_base, None))
        cb.addWidget(self.base_text)
        # what Changes compares with (Display.changes_rolling / rolling_s)
        shadow = "Rolling: loud moments leave a fake quieter shadow afterwards."
        self.compare = Segmented(["Frozen baseline", "Last N s (rolling)"], [
            "Compare with the baseline you set (default): a sound that stays on stays red.",
            "Compare each moment with the seconds just before it: sounds show up as they switch on or off, with "
            f"no baseline to set.\n{shadow}"])
        self.compare.changed.connect(lambda _: self._compare_edited())
        self.rolling_s = QSpinBox()
        self.rolling_s.setRange(int(ROLLING_MIN_S), int(ROLLING_MAX_S))
        self.rolling_s.setSuffix(" s")
        self.rolling_s.setValue(int(Display().rolling_s))
        self.rolling_s.setKeyboardTracking(False)
        self.rolling_s.setToolTip(f"Rolling: how many seconds before each moment it is compared with.\n{shadow}")
        self.rolling_s.valueChanged.connect(lambda _: self._compare_edited())
        cb.addWidget(QLabel("Compare with"))
        cb.addWidget(self.compare)
        cb.addLayout(hbox(QLabel("N ="), self.rolling_s, None))
        lay.addWidget(self.changes_box)

        # ---- Frequency range ----
        lay = self._section("frequency", "Frequency range", True)
        ruler = ("Or drag the frequency ruler beside the picture: the frequency you grab follows the pointer, so "
                 "you can stretch or squeeze the view. Double-click it to reset.")
        self.preset = QComboBox()
        for name, tip in (
                ("Voice", "Up to 5,000 Hz: speech, singing, whistling."),
                ("Music", "Up to 20,000 Hz: what people can hear."),
                ("Everything", "Up to the highest frequency your mic can record."),
                ("High", "15,000 Hz up to your mic's limit, even spacing: whines and ultrasound."),
                ("Custom", "Your own From and To.")):
            self.preset.addItem(name)
            self.preset.setItemData(self.preset.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.preset.model().item(len(self.PRESETS)).setEnabled(False)     # Custom is shown, never picked
        self.preset.setToolTip("Voice, Music and Everything keep a From of 20, 50 or 100 Hz; otherwise they "
                               "start at 50 Hz.")
        self.preset.activated.connect(self._preset_chosen)
        lay.addLayout(field_row("Preset", self.preset))
        self.fmin = self._hz_spin("Lowest frequency shown. 20 Hz: the bottom of hearing; 50 Hz: where the Samson mic "
                                  f"is rated from (default); 100 Hz: skips rumble and mains hum.\n{ruler}")
        self.fmax = self._hz_spin(f"Highest frequency shown.\n{ruler}")
        self.fmax.valueChanged.connect(self._top_typed)
        lay.addLayout(field_row("From", hbox(self.fmin, QLabel("to"), self.fmax), ruler))
        self.scale = Segmented(["Log", "Mel", "Even"], [
            "Log (musical) spacing: every octave gets the same room, like a piano keyboard.",
            "Mel spacing, close to how the ear hears pitch: the lowest octaves get less room, so rumble and hum "
            "stay small and voices and music fill the picture (default).",
            "Even (linear) spacing: every Hz gets the same room. Best for hunting high, steady tones."])
        self.scale.changed.connect(lambda _: self.analysisChanged.emit())
        lay.addLayout(field_row("Spacing", self.scale))

        if live:
            # ---- Time ----
            lay = self._section("time", "Time", True)
            self.span = QDoubleSpinBox()
            self.span.setRange(SPAN_MIN_S, SPAN_MAX_S)
            self.span.setDecimals(1)
            self.span.setSuffix(" s")
            self.span.setKeyboardTracking(False)
            time_ruler = ("Or drag the time ruler under the picture: towards “now” shows more seconds. Ctrl+scroll "
                          "and the + / − keys work too; double-click the ruler to go back to the look's seconds.")
            self.span.setToolTip(f"How many seconds the picture shows (2 s to 5 minutes).\n{time_ruler}")
            self.span.valueChanged.connect(lambda v: self.spanChanged.emit(float(v)))
            lay.addLayout(field_row("Show the last", self.span, time_ruler))

        # ---- Analysis ----
        lay = self._section("analysis", "Analysis", False)
        self.analysis = Segmented(["Standard", "Detail", "Custom"], [
            "One 85 ms slice length everywhere, like most sound analysers (default): tells apart pitches 12 Hz "
            "apart and sounds 85 ms apart, with an even, clean texture.",
            "Long slices for low pitches, short ones for high: 300 ms at 50 Hz shrinking smoothly to 20 ms at "
            "20,000 Hz, one band per octave blended into the next. Low notes get fine pitch detail and clicks stay "
            "sharp at the top.",
            "One slice length everywhere; pick it with the slider."])
        self.analysis.changed.connect(self._analysis_mode)
        lay.addWidget(self.analysis)
        self.custom_box = QWidget()
        custom = QVBoxLayout(self.custom_box)
        custom.setContentsMargins(0, 0, 0, 0)
        custom.setSpacing(4)
        self.slice_len = QSlider(Qt.Orientation.Horizontal)
        self.slice_len.setRange(0, len(self.DETAILS) - 1)
        self.slice_len.setPageStep(1)
        self.slice_len.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slice_len.setToolTip("Slice length.\nShort: sharp timing, blurry pitch.\n"
                                  "Long: sharp pitch, blurry timing.")
        self.slice_len.valueChanged.connect(self._slice_changed)
        self.slice_len.sliderReleased.connect(self.analysisChanged)
        custom.addWidget(self.slice_len)
        custom.addLayout(hbox(muted_label("Sharper timing", wrap=False), None,
                              muted_label("Sharper pitch", wrap=False)))
        self.slice_text = muted_label()
        custom.addWidget(self.slice_text)
        lay.addWidget(self.custom_box)

        # ---- Display ----
        lay = self._section("display", "Display", False)
        self.display_box = DisplayOptionsBox()
        self.display_box.changed.connect(self._display_edited)
        lay.addWidget(self.display_box)
        self.hover_popup = QCheckBox("Hover popup")     # hover_popup.py
        self.hover_popup.setChecked(True)
        self.hover_popup.setToolTip("A small box beside the pointer showing the time, pitch and level under it (on by "
                                    "default). The line under the graphs shows them either way.")
        lay.addWidget(self.hover_popup)

        if live:
            # ---- Spectrum panel ----
            lay = self._section("spectrum", "Spectrum panel", False)
            self.spectrum_mode = Segmented(["Latest slice", "Average"], [
                "Show the newest slice, like the picture's right edge: a sound that stops is gone at once "
                "(default).",
                "Average the seconds set below: steadier, but a sound that stops fades out slowly."])
            self.spectrum_mode.changed.connect(lambda _: (self.holdReset.emit(), self.displayChanged.emit()))
            self.spectrum_mode.changed.connect(lambda _: self._show_average())
            lay.addWidget(self.spectrum_mode)
            self.smooth = QDoubleSpinBox()
            self.smooth.setRange(0.1, 10.0)
            self.smooth.setSingleStep(0.5)
            self.smooth.setDecimals(1)
            self.smooth.setSuffix(" s")
            self.smooth.setKeyboardTracking(False)
            self.smooth.setToolTip("How many seconds “Average” averages (used only then).\n"
                                   "Longer = steadier, slower to react.")
            self.smooth.valueChanged.connect(lambda _: self.analysisChanged.emit())
            self.smooth.valueChanged.connect(lambda _: self._show_average())
            lay.addLayout(field_row("Average over", self.smooth))
            self.hold = QCheckBox("Peak hold")
            self.hold.setToolTip("Draw a dashed line at the highest level each frequency has reached.")
            self.hold.toggled.connect(lambda _: self.displayChanged.emit())
            reset = QPushButton("Reset")
            reset.setToolTip("Clear the peak-hold line")
            reset.clicked.connect(self.holdReset)
            self.auto_scale = QCheckBox("Auto-scale")
            self.auto_scale.setToolTip("Let the spectrum's level axis follow the curve: it widens at once and "
                                       "narrows only after a quieter range has held for 3 s.\nOff (default): the "
                                       "axis is the Absolute colour range.")
            self.auto_scale.toggled.connect(lambda _: self.displayChanged.emit())
            lay.addLayout(hbox(self.hold, reset, None))
            lay.addWidget(self.auto_scale)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        for i, section in enumerate(self.anchors.values()):
            if i:
                outer.addWidget(divider())
            outer.addWidget(section)
        self.set_view(ViewSettings())
        self.set_display(ABSOLUTE)

    def _section(self, key: str, title: str, expanded: bool) -> QVBoxLayout:
        """A folding section, listed in `anchors` under `key`; returns the layout for its rows."""
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 2, 0, 12)
        lay.setSpacing(8)
        self.anchors[key] = Collapsible(title, body, expanded)
        return lay

    def _hz_spin(self, tip: str) -> QSpinBox:
        s = QSpinBox()
        s.setRange(1, 192000)
        s.setSuffix(" Hz")
        s.setGroupSeparatorShown(True)
        s.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        s.setKeyboardTracking(False)
        s.setToolTip(tip)
        s.setMinimumWidth(100)
        s.valueChanged.connect(lambda _: self._range_edited())
        return s

    def _db_spin(self, tip: str) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(*RANGE_LIMITS_DB)
        s.setDecimals(0)
        s.setKeyboardTracking(False)
        s.setToolTip(tip)
        s.setMinimumWidth(70)
        return s

    # ---- values ---------------------------------------------------------------------------------
    @property
    def window_s(self) -> float:
        return self.DETAILS[self.slice_len.value()]

    @property
    def color_mode(self) -> int:
        return self.colors.index()

    @property
    def levels(self) -> tuple[float, float]:
        """The colour range of the current colouring."""
        return self.ranges[self.color_mode]

    @property
    def abs_levels(self) -> tuple[float, float]:
        """The Absolute range: the spectrum's axis."""
        return self.ranges[ABSOLUTE]

    @property
    def hold_on(self) -> bool:
        return self.live and self.hold.isChecked()

    @property
    def spectrum_shows(self) -> str:
        """What the live spectrum panel shows: LATEST (the newest slice) or AVERAGE (over smooth_s)."""
        return SPECTRUM_MODES[self.spectrum_mode.index()] if self.live else LATEST

    def set_spectrum_shows(self, mode: str) -> None:
        if self.live:
            self.spectrum_mode.set_index(SPECTRUM_MODES.index(mode) if mode in SPECTRUM_MODES else 0)
            self._show_average()

    @property
    def auto_scale_on(self) -> bool:
        """The spectrum's opt-in Auto-scale axis (off: the Absolute colour range)."""
        return self.live and self.auto_scale.isChecked()

    def _show_average(self) -> None:
        self.spectrum_mode.group.button(SPECTRUM_MODES.index(AVERAGE)).setText(
            f"Average over {self.smooth.value():g} s")
        self.smooth.setEnabled(self.spectrum_shows == AVERAGE)      # the seconds matter only for Average

    def view_settings(self) -> ViewSettings:
        return ViewSettings(
            fmin=float(self.fmin.value()), fmax=float(self.fmax.value()), scale=SCALES[self.scale.index()],
            analysis=ANALYSES[self.analysis.index()], window_s=self.window_s,
            smooth_s=float(self.smooth.value()) if self.live else 1.0, dc_block=self.dc_block)

    def set_view(self, v: ViewSettings) -> None:
        self.dc_block = bool(v.dc_block)
        self.top_wanted = float(v.fmax)
        widgets = [self.fmin, self.fmax, self.slice_len, self.scale, self.analysis]
        if self.live:
            widgets.append(self.smooth)
        for w in widgets:
            w.blockSignals(True)
        self.fmin.setValue(round(v.fmin))
        self.fmax.setValue(round(min(v.fmax, self.nyquist)))
        self.slice_len.setValue(min(range(len(self.DETAILS)), key=lambda i: abs(self.DETAILS[i] - v.window_s)))
        self.scale.set_index(SCALES.index(v.scale))
        self.analysis.set_index(ANALYSES.index(v.analysis))
        if self.live:
            self.smooth.setValue(v.smooth_s)
        for w in widgets:
            w.blockSignals(False)
        self._show_preset()
        self._slice_changed(self.slice_len.value(), emit=False)
        self._analysis_mode(self.analysis.index(), emit=False)
        if self.live:
            self._show_average()

    def set_span(self, seconds: float) -> None:
        if self.live and abs(self.span.value() - seconds) > 0.05:
            self.span.blockSignals(True)
            self.span.setValue(seconds)
            self.span.blockSignals(False)

    def set_display(self, mode: int) -> None:
        self.colors.set_index(mode)
        self._mode_changed(mode, emit=False)

    def colour_state(self) -> dict:
        """{"mode": ABSOLUTE/TONES/CHANGES/UNUSUAL, "ranges": {mode: (lo, hi)}, "display": Display,
        "auto": {mode: Auto range on}}."""
        return {"mode": self.color_mode, "ranges": dict(self.ranges), "display": self.display_options(),
                "auto": dict(self.auto)}

    def set_colour_state(self, state: dict) -> None:
        for mode, (lo, hi) in state.get("ranges", {}).items():
            if hi > lo:
                self.ranges[int(mode)] = (float(lo), float(hi))
        if state.get("display") is not None:
            d = state["display"]
            self.set_display_options(d if isinstance(d, Display) else Display.from_dict(d), emit=False)
        for mode, on in state.get("auto", {}).items():
            self.auto[int(mode)] = bool(on)
        self.set_display(int(state.get("mode", ABSOLUTE)))

    def display_options(self) -> Display:
        """The display options (display.py) as shown."""
        return self.display_box.apply(self._display)

    def set_display_options(self, d: Display, emit: bool = True) -> None:
        """Show display options `d` (every field, including those without a control here)."""
        self._display = d
        self.display_box.show_options(d)
        self._show_compare(d)                   # Changes' "Compare with" shows Display fields too
        self._show_range()
        if emit:
            self.displayChanged.emit()

    def _display_edited(self) -> None:
        self._display = self.display_options()
        self._show_range()
        self.displayChanged.emit()

    def set_range(self, mode: int, lo: float, hi: float) -> None:
        """A new range for one colouring (from the colour bar, Fit, Reset or typed). A manual range turns
        that colouring's Auto range off (`autoTurnedOff`)."""
        auto_off = self.auto.get(mode, False)
        if auto_off:
            self.auto[mode] = False
            self._show_auto()
        if hi <= lo or self.ranges.get(mode) == (lo, hi):
            if auto_off:
                self._show_range()
                self.displayChanged.emit()
                self.autoTurnedOff.emit(mode)
            return
        self.ranges[mode] = (float(lo), float(hi))
        if mode == self.color_mode:
            self._show_range()
        self.displayChanged.emit()
        if auto_off:
            self.autoTurnedOff.emit(mode)

    # ---- Auto range per mode, Changes' "Compare with" ----------------------------------------------
    @property
    def auto_on(self) -> bool:
        """Whether the current colouring's range follows the recent peak."""
        return self.auto.get(self.color_mode, False)

    def show_auto_range(self, lo: float, hi: float) -> None:
        """The auto range now on screen (the range boxes show it while Auto is on)."""
        self._auto_shown[self.color_mode] = (float(lo), float(hi))
        if self.auto_on:
            self._show_range()

    def _auto_toggled(self, on: bool) -> None:
        self.auto[self.color_mode] = bool(on)
        self._auto_shown.pop(self.color_mode, None)
        self._show_range()
        self.displayChanged.emit()

    def _show_auto(self) -> None:
        self.auto_box.blockSignals(True)
        self.auto_box.setChecked(self.auto_on)
        self.auto_box.blockSignals(False)

    def _compare_edited(self) -> None:
        self.set_display_options(replace(self.display_options(), changes_rolling=self.compare.index() == 1,
                                         rolling_s=float(self.rolling_s.value())))

    def _show_compare(self, d: Display) -> None:
        for w in (self.compare, self.rolling_s):
            w.blockSignals(True)
        self.compare.set_index(1 if d.changes_rolling else 0)
        self.rolling_s.setValue(int(round(d.rolling_s)))
        self.rolling_s.setEnabled(bool(d.changes_rolling))
        for w in (self.compare, self.rolling_s):
            w.blockSignals(False)

    def set_baseline_text(self, text: str) -> None:
        self.base_text.setText(text)
        self.base_text.setVisible(bool(text))

    def _show_range(self) -> None:
        lo, hi = self._auto_shown.get(self.color_mode, self.levels) if self.auto_on else self.levels
        for s, v in ((self.lo, lo), (self.hi, hi)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        self.unit.setText(level_unit(self._display) if self.color_mode == ABSOLUTE else self.UNITS[self.color_mode])
        self._show_meaning()

    def _show_meaning(self) -> None:
        """mode_text: the colouring's one-line meaning, the full one as its tooltip."""
        i = self.color_mode
        line, tip = self.MODE_LINE[i], self.MODE_TEXT[i]
        if i == ABSOLUTE and self._display.units == FRITURE_DB:     # name the display's level units
            line = line.replace("dB per hertz", "PSD (dB)")
            tip = tip.replace(" (dB per hertz)", ", in PSD (dB) as Friture shows it")
        self.mode_text.setText(line)
        self.mode_text.setToolTip(tip)

    def _range_typed(self) -> None:
        lo, hi = float(self.lo.value()), float(self.hi.value())
        if hi > lo:
            self.set_range(self.color_mode, lo, hi)
        else:
            self._show_range()

    def set_nyquist(self, nyquist: float) -> None:
        """The mic's half sample rate: the top shown is the one asked for, up to it (a restored view's top
        above 24 kHz comes back once a faster mic opens)."""
        self.nyquist = nyquist
        self.fmax.blockSignals(True)
        self.fmax.setMaximum(int(nyquist))
        self.fmax.setValue(round(min(self.top_wanted, nyquist)))
        self.fmax.blockSignals(False)
        self.fmin.setMaximum(int(nyquist) - 1)
        self.preset.model().item(self.PRESETS.index("High")).setEnabled(nyquist > 16000)
        self._show_preset()

    # ---- reactions ------------------------------------------------------------------------------
    def _floor(self) -> float:
        """The low end Voice, Music and Everything keep: From if it is one of FLOORS, else the default."""
        v = self.fmin.value()
        return float(v) if v in FLOORS else DEFAULT_FLOOR

    def _ranges(self) -> dict[str, tuple[float, float]]:
        floor = self._floor()
        return {"Voice": (floor, 5000), "Music": (floor, 20000), "Everything": (floor, self.nyquist),
                "High": (15000, self.nyquist)}

    def _show_preset(self) -> None:
        """Select the enabled preset that From and To match, else Custom (listed only then)."""
        lo, hi = self.fmin.value(), self.fmax.value()
        model = self.preset.model()
        custom = len(self.PRESETS)
        i = next((i for i, (a, b) in enumerate(self._ranges().values()) if model.item(i).isEnabled()
                  and lo == round(a) and hi == round(min(b, self.nyquist))), custom)
        self.preset.view().setRowHidden(custom, i != custom)
        self.preset.setCurrentIndex(i)

    def _preset_chosen(self, i: int) -> None:
        if i < len(self.PRESETS):
            self._quick(self.PRESETS[i])

    def _range_edited(self) -> None:
        self._show_preset()
        self.analysisChanged.emit()

    def _top_typed(self, value: int) -> None:
        self.top_wanted = float(value)

    def _quick(self, name: str) -> None:
        current = self.view_settings()
        lo, hi = self._ranges()[name]
        scale = EVEN if name == "High" else current.scale if current.scale != EVEN else MEL
        self.set_view(replace(current, fmin=lo, fmax=hi, scale=scale))
        self.analysisChanged.emit()

    def _analysis_mode(self, i: int, emit: bool = True) -> None:
        self.custom_box.setVisible(ANALYSES[i] == CUSTOM)
        if emit:
            self.analysisChanged.emit()

    def _slice_changed(self, i: int, emit: bool = True) -> None:
        w = self.DETAILS[i]
        ms = f"{w * 1000:g} ms" if w < 1 else f"{w:g} s"
        self.slice_text.setText(f"{ms} slices: tells apart pitches {1 / w:g} Hz apart "
                                f"and sounds {ms} apart.")
        if emit and not self.slice_len.isSliderDown():
            self.analysisChanged.emit()

    def _mode_changed(self, i: int, emit: bool = True) -> None:
        self.changes_box.setVisible(i == CHANGES)
        self._show_auto()
        self._show_range()
        if emit:
            self.displayChanged.emit()


class PlateLine(QLabel):
    """One line of the readout plate: muted text, or rich text in one outer colour span. Without word wrap it
    elides with "…" when the plate is narrower than the text (`elided`); `plain` is the full text. A `whole`
    line (the tone's short detail line) asks for its full width as its minimum, so the plate keeps it uncut."""

    _SPAN = re.compile(r"^<span style='color: ?([^']+)'>(.*)</span>$", re.DOTALL)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("muted")
        self.setTextFormat(Qt.TextFormat.RichText)
        font = self.font()
        font.setFeature(QFont.Tag("tnum"), 1)           # live numbers keep their width
        self.setFont(font)
        self._plain = ""
        self._colour: QColor | None = None
        self._whole = False

    def set_line(self, html: str, whole: bool = False) -> None:
        if whole != self._whole:
            self._whole = whole
            self.updateGeometry()
        if html == self.text():
            return
        self.setText(html)
        m = self._SPAN.match(html)
        self._colour = QColor(m.group(1)) if m else None
        inner = m.group(2) if m else html
        self._plain = QTextDocumentFragment.fromHtml(inner).toPlainText() if "<" in inner or "&" in inner else inner

    def plain(self) -> str:
        return self._plain

    def elided(self) -> bool:
        return (not self.wordWrap() and not self.isHidden()
                and self.fontMetrics().horizontalAdvance(self._plain) > self.contentsRect().width())

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return hint if self.wordWrap() or self._whole else QSize(min(hint.width(), 60), hint.height())

    def paintEvent(self, event) -> None:
        if not self.elided():
            super().paintEvent(event)
            return
        p = QPainter(self)
        r = self.contentsRect()
        p.setPen(self._colour if self._colour is not None else self.palette().color(self.foregroundRole()))
        p.drawText(r, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   self.fontMetrics().elidedText(self._plain, Qt.TextElideMode.ElideRight, r.width()))
        p.end()


class Readout(QFrame):
    """The tone plate over the picture's top-left corner: the strongest tone in big type, a detail line, a
    context line and status chips (the last two hide while empty). Lines too long for the plate end in "…" with
    the full text in the plate's tooltip; chips wrap. Compact (`set_compact`): one line ("3,000 Hz · F#7 · 58 dB
    above") and the chips, for a small picture."""

    WHERE = {"live": "right now", "selection": "in the selection"}     # show_tone's context

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("plate")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 10, 16, 12)
        lay.setSpacing(2)
        self.big = QLabel("—")
        self.big.setObjectName("big")
        self.big.setMinimumWidth(200)
        font = self.big.font()
        font.setFeature(QFont.Tag("tnum"), 1)           # digits keep their width as the tone changes
        self.big.setFont(font)
        self.line1 = PlateLine()
        self.line2 = PlateLine()
        self.chips = QLabel()
        self.chips.setTextFormat(Qt.TextFormat.RichText)
        self.chips.setWordWrap(True)                    # many chips take a second line, not more width
        for w in (self.big, self.line1, self.line2, self.chips):
            lay.addWidget(w)
        self.line2.hide()
        self.chips.hide()
        self._compact = False
        self._shown: tuple = ()                 # (big, its colour, line 1, the compact line, line 1 kept whole)

    def _set(self, big: str, big_color: str, line1: str, compact: str, whole: bool = False) -> None:
        if self._shown != (big, big_color, line1, compact, whole):
            recolour = self._shown[1:2] != (big_color,)     # a new style sheet re-polishes the label: only on change
            self._shown = (big, big_color, line1, compact, whole)
            self.big.setText(big)
            if recolour:
                self.big.setStyleSheet(f"color: {big_color};")
            self.line1.set_line(compact if self._compact else line1, whole)
            self._show_tip()

    def show_tone(self, tone: Tone | None, waiting: bool = False, context: str = "live") -> None:
        """The most prominent tone (one at least 10 dB above its surroundings), or "No clear tone". `context`
        says where it was looked for: "live" (right now) or "selection" (a recording's selection). The tone's
        detail line is never cut short; longer lines end in "…"."""
        if waiting:
            self._set("—", theme.MUTED, "Listening…", "Listening…")
        elif tone is None:
            self._set("No clear tone", theme.MUTED,
                      f"Nothing stands 10 dB above its surroundings {self.WHERE[context]}.", "No clear tone")
        else:
            hz, note = format_hz(tone.freq), note_name(tone.freq)
            self._set(hz, theme.TEXT, f"{note} · {tone.level_db:.0f} dBFS · {tone.prominence_db:.0f} dB above its "
                      "surroundings",
                      f"<span style='color: {theme.TEXT}'>{hz} · {note} · {tone.prominence_db:.0f} dB above</span>",
                      whole=True)

    def show_message(self, text: str, color: str = theme.WARN) -> None:
        line = f"<span style='color: {color}'>{escape(text, quote=False)}</span>"
        self._set("—", theme.MUTED, line, line)

    def set_line2(self, html: str) -> None:
        if self.line2.text() != html:
            self.line2.set_line(html)
            self.line2.setVisible(bool(html) and not self._compact)
            self._show_tip()

    def set_chips(self, html: str) -> None:
        if self.chips.text() != html:
            self.chips.setText(html)
            self.chips.setVisible(bool(html))

    def set_compact(self, on: bool) -> None:
        """One line for a small picture: the tone, its note and prominence (or the message), then the chips. The
        context line hides (its text joins the plate's tooltip)."""
        if on == self._compact:
            return
        self._compact = on
        self.big.setVisible(not on)
        self.line2.setVisible(bool(self.line2.text()) and not on)
        if self._shown:
            self.line1.set_line(self._shown[3] if on else self._shown[2], self._shown[4])
        self._show_tip()

    def compact(self) -> bool:
        return self._compact

    def _show_tip(self) -> None:
        """The plate's tooltip: the full text of every line cut short (and, compact, the hidden context line)."""
        lines = [w.plain() for w in (self.line1, self.line2)
                 if w.elided() or (w is self.line2 and self._compact and w.plain())]
        tip = "\n".join(lines)
        if tip != self.toolTip():
            self.setToolTip(tip)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._show_tip()
