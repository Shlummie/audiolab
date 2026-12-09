"""Display options: how the spectrogram's stored levels become picture values and colours.

They change only what is drawn (the picture, the colour bar, the spectrum panel and hover readings), never
the analysis or the stored columns. Every picture (live, recording, saved PNG, CLI/MCP) takes them as one
`Display`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

FRITURE, INFERNO, VIRIDIS = "friture", "inferno", "viridis"
PALETTES = (FRITURE, INFERNO, VIRIDIS)
PALETTE_NAMES = {FRITURE: "Friture-like", INFERNO: "Inferno", VIRIDIS: "Viridis"}
DB_PER_HZ, FRITURE_DB = "dbhz", "friture"     # level units: dB per Hz re a full-scale sine, or Friture's "PSD (dB)"
UNITS = (DB_PER_HZ, FRITURE_DB)
ROLLING_S = 10.0                              # Changes "vs the last N seconds" (rolling): N


@dataclass(frozen=True)
class Display:
    palette: str = FRITURE              # one of PALETTES
    units: str = DB_PER_HZ              # one of UNITS (Absolute levels, the spectrum panel, hover)
    a_weight: bool = False              # add the A-weighting curve to absolute levels (display only)
    clean: bool = False                 # edge-preserving smoothing (clean.py)
    hide_insignificant: bool = False    # fade pixels not clearly above the background's random spread
    changes_rolling: bool = False       # Changes: vs the last `rolling_s` seconds instead of the frozen baseline
    rolling_s: float = ROLLING_S

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> Display:
        """From a dict (settings, JSON); unknown keys are ignored, missing ones take the defaults."""
        if not d:
            return cls()
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def a_weighting_db(freqs) -> np.ndarray:
    """IEC 61672 A-weighting in dB at `freqs` Hz (0 dB at 1 kHz)."""
    f2 = np.square(np.maximum(np.asarray(freqs, float), 1e-3))
    ra = (12194.0 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
                                     * (f2 + 12194.0 ** 2))
    return 20 * np.log10(ra) + 2.0


def friture_offset_db(n: int, rate: float, window: np.ndarray | None = None) -> float:
    """dB to add to Audio Lab's dB/Hz (re a full-scale sine) to read Friture's "PSD (dB)" for an
    `n`-sample slice at `rate` Hz with `window` (default Hann): Friture scales |X|^2 by 1/n^2, Audio Lab
    by 4/(rate * sum(w^2)). +0.41 dB for 4096 samples at 48 kHz."""
    w = np.hanning(n) if window is None else np.asarray(window, np.float64)
    return 10 * math.log10(rate * float(np.sum(w.astype(np.float64) ** 2)) / (4.0 * n * n))


def friture_offset_for(analyzer) -> float:
    """The offset for a SpectrogramAnalyzer: its one FFT's slice (Standard, Custom); Detail, which has
    several, uses Friture's own 4096-sample slice at 48 kHz."""
    bands = getattr(analyzer, "bands", [])
    if len(bands) == 1:
        b = bands[0]
        return friture_offset_db(b.n, b.rate, b.window)
    return friture_offset_db(4096, 48000.0)


def level_offsets(display: Display, freqs, friture_offset: float) -> np.ndarray:
    """dB to add to absolute levels (dB/Hz) at `freqs` Hz for `display`: Friture's units (the store's
    `friture_offset_db`) and/or A-weighting. Zeros when neither is on."""
    out = np.zeros(np.shape(freqs), np.float32)
    if display.units == FRITURE_DB:
        out += np.float32(friture_offset)
    if display.a_weight:
        out += a_weighting_db(freqs).astype(np.float32)
    return out


def read_settings(settings, group: str = "display") -> Display:
    """Display options saved under `group/<field>` in a QSettings-like `settings` (anything with
    `value(key, default)`): every field, the default where one is missing or unreadable."""
    base, out = Display(), {}
    for f in fields(Display):
        default = getattr(base, f.name)
        raw = settings.value(f"{group}/{f.name}", None)
        if raw is None:
            continue
        try:
            if isinstance(default, bool):
                value = raw if isinstance(raw, bool) else {"true": True, "false": False}[str(raw).strip().lower()]
            elif isinstance(default, (int, float)):
                value = type(default)(float(raw))
                if not math.isfinite(value) or (f.name == "rolling_s" and value <= 0):
                    continue
            else:
                value = str(raw)
        except (KeyError, OverflowError, TypeError, ValueError):
            continue
        if (f.name == "palette" and value not in PALETTES) or (f.name == "units" and value not in UNITS):
            continue
        out[f.name] = value
    return Display(**out)


def write_settings(settings, display: Display, group: str = "display") -> None:
    """Save every field of `display` under `group/<field>` (`settings.setValue`)."""
    for name, value in display.to_dict().items():
        settings.setValue(f"{group}/{name}", value)
