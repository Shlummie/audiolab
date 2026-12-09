"""The View page's Look row: [Friture look] [Lab look] (looks.py), neither lit ("Custom") once the settings
match neither; and how the live window applies, shows, restores, migrates and remembers looks. The functions
take the LiveWindow (`win`) and only use its controls, picture and `apply_view`."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from . import looks
from .dsp import ABSOLUTE, SPAN_DEFAULT_S
from .widgets import Segmented, muted_label

KEYS = tuple(looks.LOOKS)
OLD_VERSION = 3                 # settings saved before looks: the view is restored, the old Explore setup migrated
CUSTOM = "custom"               # `view/look` when the settings match no look


class LookRow(QWidget):
    """[Friture look] [Lab look], and 'Custom settings' under them while neither shows."""

    chosen = Signal(str)        # a look's key: the user clicked it

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.buttons = Segmented([looks.LOOKS[k].name for k in KEYS], [looks.LOOKS[k].description for k in KEYS])
        self.buttons.changed.connect(lambda i: self.chosen.emit(KEYS[i]))
        lay.addWidget(self.buttons)
        self.text = muted_label()
        lay.addWidget(self.text)
        self.key: str | None = None
        self.show_look(None)

    def show_look(self, key: str | None) -> None:
        """Light `key`'s button (None: none lit, "Custom settings"); each button's tooltip describes its look."""
        self.key = key
        self.buttons.set_index(KEYS.index(key) if key in KEYS else -1)
        self.text.setText("Custom settings" if key is None else looks.LOOKS[key].name)
        self.text.setToolTip(looks.describe(key))
        self.text.setVisible(key is None)


def current(win) -> str | None:
    """The look the window's settings show, or None (custom). The top asked for (`controls.top_wanted`) has to
    be the look's own top or that top cut to this mic's: 40 kHz asked for on a 96 kHz mic, then shown as 24 kHz
    on a 48 kHz one, is Custom (saved so, a faster mic shows the 40 kHz again), not the Friture look."""
    c = win.controls
    key = looks.match_look(c.view_settings(), win.view.span, c.display_options(), nyquist=c.nyquist,
                           mode=c.color_mode, absolute_range=c.ranges[ABSOLUTE], auto=c.auto.get(ABSOLUTE, False))
    if key is None:
        return None
    top, wanted = looks.LOOKS[key].view.fmax, c.top_wanted
    own = wanted >= top if top >= looks.TOP else abs(wanted - top) <= 1.0
    return key if own or abs(wanted - min(top, c.nyquist)) <= 1.0 else None


def home_span(win) -> float:
    """Where a double-click on the time ruler returns: the seconds of the look the view shows (whatever the
    seconds and colours now are), else the current experiment's when its view shows, else SPAN_DEFAULT_S."""
    c = win.controls
    key = looks.match_look(c.view_settings(), None, c.display_options(), nyquist=c.nyquist)
    if key is not None:
        return looks.LOOKS[key].span_s
    if win.experiment_view(win.experiment).view == c.view_settings():
        return win.experiment.span_s
    return SPAN_DEFAULT_S


def show(win, *_args) -> None:
    """Refresh the Look row from the settings (slot for any view, colour or span change)."""
    win.look_row.show_look(current(win))


def apply(win, key: str) -> None:
    """Show look `key`: its view (up to the mic's top), seconds, colouring, Absolute range (Auto off) and
    level units and palette. The spectrum's averaging and the other display options stay the user's. The
    look's own top stays the one asked for, so a faster mic later shows more of it."""
    look, c = looks.LOOKS[key], win.controls
    c.set_colour_state({"mode": look.mode, "ranges": {ABSOLUTE: look.absolute_range},
                        "display": looks.display_for(key, c.display_options()), "auto": {ABSOLUTE: False}})
    # the view as shown (cut to the mic's top), so re-applying the look showing doesn't restart the analysis;
    # the look's own top is the one asked for
    from .live_window import ViewState                          # (live_window imports this module)
    win.apply_view(ViewState(looks.view_for(key, c.nyquist, c.view_settings().smooth_s), look.mode, look.span_s,
                             look.view.fmax))
    show(win)


def experiment_display(win, state) -> None:
    """Before `apply_view(state)`: when `state` is the current experiment's own view and that experiment
    has a look, show the look's level units and palette too (the view itself comes from `state`)."""
    exp = win.experiment
    if exp.look in looks.LOOKS and state == win.experiment_view(exp):
        c = win.controls
        c.set_display_options(looks.display_for(exp.look, c.display_options()), emit=False)


def restore(win, settings, version: int, saved_view: bool, exp) -> None:
    """After `_restore_settings` put the saved view and colours back. `saved_view` False (first start, or
    settings older than version 3): the experiment's view was applied, so its look's units and palette are
    too. Version 3 settings holding Explore's old setup (50 Hz-20 kHz, Mel, Standard, 20 s, Absolute) move to
    the default (Friture) look; the saved colour ranges stay. A remembered look (`view/look`) gets its own top
    back, whatever top the last mic clipped it to (the mic opens later and `follow_top` clips it again)."""
    c = win.controls
    if not saved_view:
        if exp.look in looks.LOOKS:
            c.set_display_options(looks.display_for(exp.look, c.display_options()), emit=False)
    elif version == OLD_VERSION:
        if looks.is_old_explore(c.view_settings(), win.view.span, c.color_mode):
            key = looks.DEFAULT_LOOK
            look = looks.LOOKS[key]
            c.set_view(looks.view_for(key, None, c.view_settings().smooth_s))     # set_view cuts the top shown
            win.view.set_span(look.span_s)
            c.set_display(look.mode)
            c.set_display_options(looks.display_for(key, c.display_options()), emit=False)
    else:
        key = settings.value("view/look", "", type=str)
        if key in looks.LOOKS and looks.match_look(
                c.view_settings(), win.view.span, c.display_options(), nyquist=c.view_settings().fmax,
                mode=c.color_mode, absolute_range=c.ranges[ABSOLUTE], auto=c.auto.get(ABSOLUTE, False)) == key:
            c.set_view(looks.view_for(key, None, c.view_settings().smooth_s))
    show(win)


def save(win, settings) -> None:
    """`view/look`: the look showing, or "custom"."""
    settings.setValue("view/look", current(win) or CUSTOM)


def follow_top(win, key: str | None) -> None:
    """After the mic's rate changed (`controls.set_nyquist`): if look `key` was showing before, its top
    follows the new half sample rate (a look reaching the top goes up to it, a fixed top is cut to it)."""
    c = win.controls
    if key in looks.LOOKS:
        c.set_view(replace(c.view_settings(), fmax=looks.LOOKS[key].view.fmax))  # set_view cuts the top shown
    show(win)
