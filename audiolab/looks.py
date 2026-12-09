"""Looks: whole presets for the picture (analysis, frequency range, seconds shown, colouring, colour range,
level units and palette), chosen in one click on the View page or with `--look` on the command line.

- Friture look (the default; Explore sounds uses it): Friture's 2D spectrogram defaults, one 4096-point Hann
  FFT (85 ms at 48 kHz) every quarter slice. Lab look: Explore's earlier setup, with the ~10 Hz DC blocker.
- A-weighting, Clean, Hide insignificant and the spectrum's averaging are not part of a look.

Plain module (no Qt): the app, the CLI and the MCP server share it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .display import DB_PER_HZ, FRITURE, FRITURE_DB, Display
from .dsp import ABSOLUTE, MEL, STANDARD, ViewSettings

TOP = 1e9                       # "as high as the mic goes" (as experiments.TOP): clipped to half the sample rate
FRITURE_LOOK, LAB_LOOK = "friture", "lab"


@dataclass(frozen=True)
class Look:
    key: str
    name: str                           # button text
    view: ViewSettings                  # fmax TOP = half the sample rate
    mode: int                           # colouring (ABSOLUTE)
    span_s: float                       # seconds on screen
    display: Display                    # only its units and palette belong to the look
    absolute_range: tuple[float, float]  # the Absolute colour range (dB)
    description: str = ""               # tooltip


LOOKS: dict[str, Look] = {
    FRITURE_LOOK: Look(
        FRITURE_LOOK, "Friture look",
        ViewSettings(fmin=20.0, fmax=TOP, scale=MEL, analysis=STANDARD, dc_block=False),
        ABSOLUTE, 10.0, Display(palette=FRITURE, units=FRITURE_DB), (-140.0, 0.0),
        "Like Friture's spectrogram: 20 Hz to your mic's top, Mel spacing, 85 ms slices (4096 samples) every quarter "
        "slice, the last 10 s, Friture's PSD (dB) from -140 to 0 on its colours, no rumble filter.\nFriture always "
        "records at 48 kHz (top 24 kHz); Audio Lab uses your mic's highest rate, so the slices stay 85 ms but the "
        "picture reaches half your rate (48 kHz at 96 kHz)."),
    LAB_LOOK: Look(
        LAB_LOOK, "Lab look",
        ViewSettings(fmin=50.0, fmax=20000.0, scale=MEL, analysis=STANDARD, dc_block=True),
        ABSOLUTE, 20.0, Display(palette=FRITURE, units=DB_PER_HZ), (-140.0, 0.0),
        "Audio Lab's own setup: 50 Hz (where the mic is rated from) to 20 kHz, Mel spacing, 85 ms slices, the last "
        "20 s, dB per Hz from -140 to 0, and a 10 Hz filter that removes DC and slow rumble."),
}
DEFAULT_LOOK = FRITURE_LOOK
# Explore's old view and span: version-3 settings holding them move to the Friture look (is_old_explore)
OLD_EXPLORE = ViewSettings(fmin=50.0, fmax=20000.0, scale=MEL, analysis=STANDARD)
OLD_EXPLORE_SPAN_S = 20.0


def view_for(key: str, nyquist: float | None = None, smooth_s: float | None = None) -> ViewSettings:
    """The look's analysis settings, its top clipped to `nyquist` (if given), with `smooth_s` (if given:
    the spectrum's averaging is the user's, not part of a look)."""
    v = LOOKS[key].view
    if nyquist is not None:
        v = replace(v, fmax=min(v.fmax, float(nyquist)))
    return v if smooth_s is None else replace(v, smooth_s=float(smooth_s))


def display_for(key: str, display: Display | None = None) -> Display:
    """`display` (default Display()) with the look's level units and palette; its other options kept."""
    d, look = display or Display(), LOOKS[key].display
    return replace(d, units=look.units, palette=look.palette)


def _close(a: float, b: float, tol: float) -> bool:
    return abs(float(a) - float(b)) <= tol


def _top_matches(look_top: float, fmax: float, nyquist: float | None) -> bool:
    if look_top < TOP:                                      # a fixed top, clipped to the mic's like `view_for`
        return _close(look_top if nyquist is None else min(look_top, nyquist), fmax, 1.0)
    return nyquist is None or _close(fmax, nyquist, 1.0)    # "up to the top": any top when nyquist is unknown


def match_look(view: ViewSettings, span: float | None, display: Display, *, nyquist: float | None = None,
               mode: int | None = None, absolute_range: tuple[float, float] | None = None,
               auto: bool = False) -> str | None:
    """The key of the look these settings show, or None (custom). `nyquist`: half the sample rate (a look's
    top is clipped to it, as in `view_for`; None: a look reaching the top matches any top). `span`, `mode` and
    `absolute_range` are compared when given; `auto` (the Absolute range follows the peak) never matches a
    look's fixed range. The spectrum's averaging, the slice slider (Standard ignores it) and display options
    other than units and palette are not part of a look."""
    if auto:
        return None
    for key, look in LOOKS.items():
        v = look.view
        if (_close(view.fmin, v.fmin, 0.5) and _top_matches(v.fmax, view.fmax, nyquist)
                and view.scale == v.scale and view.analysis == v.analysis and view.dc_block == v.dc_block
                and (v.analysis == STANDARD or _close(view.window_s, v.window_s, 1e-6))
                and (span is None or _close(span, look.span_s, 0.05))
                and display.units == look.display.units and display.palette == look.display.palette
                and (mode is None or mode == look.mode)
                and (absolute_range is None or (_close(absolute_range[0], look.absolute_range[0], 0.05)
                                                and _close(absolute_range[1], look.absolute_range[1], 0.05)))):
            return key
    return None


def is_old_explore(view: ViewSettings, span: float, mode: int) -> bool:
    """Explore's setup before the Friture look (settings version 3): 50 Hz-20 kHz, Mel, Standard, 20 s,
    Absolute. Such saved settings move to the Friture look; anything else was the user's choice and stays."""
    v = OLD_EXPLORE
    return (_close(view.fmin, v.fmin, 0.5) and _close(view.fmax, v.fmax, 0.5) and view.scale == v.scale
            and view.analysis == v.analysis and _close(span, OLD_EXPLORE_SPAN_S, 0.05) and mode == ABSOLUTE)


def describe(key: str | None) -> str:
    """One line for the View page: which look is showing."""
    if key is None:
        return "Custom: your own settings. Pick a look to go back to one."
    look = LOOKS[key]
    return f"{look.name}: " + look.description.split(":", 1)[1].split("\n", 1)[0].strip()
