"""Spectrogram spoofs: made-up sounds whose pictures look like something else happened.

A `Shape` turns a few settings into mono samples, played on the speakers or saved as a WAV. To add one, write a
synth `(fs, values, rng) -> samples` and list it in `SHAPES`; the app builds its controls from `params` and lists
its `presets`. Shapes: key presses, an airplane fly-over, a picture or text painted into the spectrogram, and
sounds learned from your room (`learn`). Settings are in US units; the physics inside is metric.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dsp import EVEN, LOG, MEL, FreqGrid

RATE = 48000                    # spoofs are made at this rate; Windows converts it for the speakers
SOUND_SPEED = 343.0             # m/s in air at 68 °F
FT, MPH = 0.3048, 0.44704       # metres in a foot; metres per second in a mile per hour
LOUDEST_S = 0.1                 # volume = how loud the loudest stretch this long is…
PEAK_LIMIT = 10 ** (-1 / 20)    # …but peaks stay 1 dB below full scale
NUMBER, CHOICE, TEXT, FILE = "number", "choice", "text", "file"     # kinds of setting


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    lo: float = 0.0
    hi: float = 0.0
    default: float | str = 0.0
    unit: str = ""              # shown after the number
    decimals: int = 0
    tip: str = ""
    kind: str = NUMBER          # NUMBER (lo…hi), CHOICE (one of `options`), TEXT, or FILE (a path; `options`
    options: tuple[str, ...] = ()    # then holds the file dialog's filter)


@dataclass(frozen=True)
class Preset:
    name: str                                   # e.g. "Cessna 172 Skyhawk"
    note: str                                   # the situation, and where the numbers come from
    values: tuple[tuple[str, float], ...]       # (setting, value) pairs


@dataclass(frozen=True)
class Shape:
    key: str
    title: str
    summary: str                # what it imitates and what the picture shows
    params: tuple[Param, ...]
    synth: Callable[[int, dict, np.random.Generator], np.ndarray]
    presets: tuple[Preset, ...] = ()

    @property
    def needs_file(self) -> bool:
        """It can't make a sound from its defaults alone: a picture or a learned bank has to be picked."""
        return any(p.kind == FILE for p in self.params)

    def values(self, given: dict | None = None) -> dict:
        """Every setting: `given` where present (numbers kept inside their range, choices among their
        options), else the default."""
        given = given or {}
        out: dict = {}
        for p in self.params:
            v = given.get(p.key, p.default)
            if p.kind == NUMBER:
                out[p.key] = min(p.hi, max(p.lo, float(v)))
            elif p.kind == CHOICE:
                out[p.key] = v if v in p.options else p.default
            else:
                out[p.key] = str(v)
        return out


def generate(shape: Shape, values: dict[str, float] | None = None, level_db: float = -30.0,
             fs: int = RATE, seed: int | None = None) -> np.ndarray:
    """Mono float32 samples of `shape`. Its loudest 100 ms is as loud as a steady tone at `level_db` dBFS
    (the tone player's volume), so clicks and rumbles at the same setting sound about equally loud."""
    x = shape.synth(fs, shape.values(values), np.random.default_rng(seed))
    n = min(len(x), int(LOUDEST_S * fs))
    if n:
        energy = np.concatenate(([0.0], np.cumsum(x * x)))
        loudest = math.sqrt(2 * max(0.0, float(np.max(energy[n:] - energy[:-n]))) / n)     # as a sine's peak
        if loudest > 0:
            x *= min(10 ** (level_db / 20) / loudest, PEAK_LIMIT / float(np.max(np.abs(x))))
    return x.astype(np.float32)


def _noise(n: int, fs: int, rng: np.random.Generator, gain: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """`n` samples of noise whose spectrum follows `gain(Hz)`, RMS 1."""
    size = 1 << max(0, n - 1).bit_length()         # a power of two transforms much faster
    spec = np.fft.rfft(rng.standard_normal(size)) * gain(np.fft.rfftfreq(size, 1 / fs))
    x = np.fft.irfft(spec, size)[:n]
    rms = math.sqrt(float(np.mean(x * x)))
    return x / rms if rms > 0 else x


def _add(out: np.ndarray, at: int, x: np.ndarray) -> None:
    """Mix `x` into `out` from sample `at` on (whatever fits)."""
    x = x[:max(0, len(out) - at)]
    out[at:at + len(x)] += x


# ---- key presses ---------------------------------------------------------------------------------

LETTERS = 30                    # letter keys; each rings at its own pitches, the same every time
SPACE, ENTER = LETTERS, LETTERS + 1
CLICK_S = 0.1                   # room for a click and its ringing


@dataclass(frozen=True)
class _Key:
    gain: float
    centre_hz: float                                # middle of the click's spectrum
    modes: tuple[tuple[float, float, float], ...]   # resonances: (Hz, amplitude, decay s)


def _key(index: int) -> _Key:
    """How one key sounds. Fixed per key (seeded by its index), so a key always looks alike: on a real
    keyboard that's what lets a listener tell the keys apart."""
    r = np.random.default_rng(7919 + index)
    big = index >= SPACE                            # space bar and Enter: bigger, lower, louder
    modes = [(r.uniform(1200, 9000), r.uniform(0.1, 0.35), r.uniform(0.002, 0.006)) for _ in range(4)]
    modes.append((r.uniform(150, 300) if big else r.uniform(300, 700), r.uniform(0.2, 0.4), 0.007))
    return _Key(float(r.uniform(0.7, 1.0) * (1.5 if big else 1.0)),
                float(r.uniform(1500, 2500) if big else r.uniform(2500, 4500)),
                tuple((float(f), float(a), float(d)) for f, a, d in modes))


def _click(fs: int, rng: np.random.Generator, centre_hz: float, decay_s: float, key: _Key | None,
           ring: float) -> np.ndarray:
    """A burst of noise dying away within a few ms, its spectrum a bell around `centre_hz` (±1.3
    octaves), plus the key's resonances ringing at `ring` times their amplitude."""
    n = int(CLICK_S * fs)
    t = np.arange(n) / fs
    x = _noise(n, fs, rng, lambda f: np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / centre_hz) / 1.3) ** 2))
    x *= np.exp(-t / decay_s)
    x /= np.max(np.abs(x))
    if key is not None:
        for hz, amp, decay in key.modes:
            x += ring * amp * np.sin(2 * np.pi * hz * t) * np.exp(-t / decay)
    return x


def _press(fs: int, rng: np.random.Generator, key: _Key) -> np.ndarray:
    """A key going down: the fingertip tapping the cap, then the key hitting bottom a few ms later."""
    out = np.zeros(int((CLICK_S + 0.01) * fs))
    _add(out, 0, 0.3 * _click(fs, rng, 6000.0, 0.0005, None, 0.0))
    _add(out, int(rng.uniform(0.003, 0.008) * fs), _click(fs, rng, key.centre_hz, 0.0015, key, 1.0))
    return out


def _release(fs: int, rng: np.random.Generator, key: _Key) -> np.ndarray:
    """The key springing back up: a fainter, brighter click."""
    return 0.45 * _click(fs, rng, key.centre_hz * 1.4, 0.001, key, 0.5)


def _typing(fs: int, v: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    seconds, rate = v["seconds"], v["keys_per_s"]
    out = np.zeros(int(seconds * fs))
    keys = [_key(i) for i in range(ENTER + 1)]
    t, word = rng.uniform(0.2, 0.5), int(rng.integers(1, 8))
    while t < seconds - 0.3:
        if word:
            index, word = int(rng.integers(LETTERS)), word - 1
        else:
            index, word = (ENTER if rng.random() < 0.1 else SPACE), int(rng.integers(1, 9))
        key = keys[index]
        gain = key.gain * 10 ** (rng.normal(0, 2) / 20)
        _add(out, int(t * fs), gain * _press(fs, rng, key))
        _add(out, int((t + rng.uniform(0.07, 0.13)) * fs), gain * _release(fs, rng, key))
        t += rng.lognormal(math.log(1 / rate) - 0.06, 0.35)     # averages 1/rate, unevenly like a person
        if index >= SPACE and rng.random() < 0.15:
            t += rng.uniform(0.4, 1.2)                          # a pause to think between words
    return out


# ---- airplane fly-over ---------------------------------------------------------------------------

MIC_HEIGHT_M = 1.5
GROUND_ECHO = 0.6               # share of the sound the ground reflects (hard ground ~0.9, grass less)
TABLE = 4096                    # one engine cycle, looked up by phase


def _air_loss_db_per_m(freq: np.ndarray) -> np.ndarray:
    """Air soaks up high pitches over distance (roughly ISO 9613-1 at 68 °F and 70 % humidity): about
    4 dB per km (0.6 mile) at 1 kHz, 37 at 4 kHz, 110 at 8 kHz."""
    return 0.004 * (freq / 1000.0) ** 1.6


def _engine(fs: int, count: int, first: int, f0: float, squeeze: float, rng: np.random.Generator) -> np.ndarray:
    """The plane's sound as it leaves the plane, samples `first`… on the plane's clock: the engine's
    harmonics (a propeller's blade rate and its multiples, each fainter) over a broad rumble."""
    top = min(3000.0, 0.4 * fs / squeeze)           # highest harmonic, even after the Doppler squeeze
    h = np.arange(1, max(1, int(top / f0)) + 1)[:, None]
    amps = 10 ** (rng.normal(0, 3, h.shape) / 20) / h
    u = np.arange(TABLE + 1) / TABLE
    table = (amps * np.sin(2 * np.pi * (h * u + rng.random(h.shape)))).sum(axis=0)
    pos = ((np.arange(count) + first) * (f0 / fs)) % 1.0 * TABLE
    i = pos.astype(np.int64)
    tones = table[i] + (table[i + 1] - table[i]) * (pos - i)
    tones /= math.sqrt(float(np.mean(tones * tones)))
    rumble = _noise(count, fs, rng, lambda f: f / (f + 40.0) / np.sqrt(1.0 + (f / 700.0) ** 2))
    return tones + 0.3 * rumble


def _air_loss(y: np.ndarray, fs: int, dist: np.ndarray) -> np.ndarray:
    """`y` filtered frame by frame (43 ms frames, 75 % overlap) with the air's loss over `dist` metres."""
    size, hop = 2048, 512
    win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size))     # periodic √Hann, twice
    pad = np.concatenate([np.zeros(size), y, np.zeros(size)])
    frames = (len(pad) - size) // hop + 1
    loss = _air_loss_db_per_m(np.fft.rfftfreq(size, 1 / fs))
    out = np.zeros(len(pad))
    for start in range(0, frames, 256):             # in batches, to keep memory small
        idx = (np.arange(start, min(frames, start + 256)) * hop)[:, None] + np.arange(size)
        d = dist[np.clip(idx[:, size // 2] - size, 0, len(dist) - 1)]
        spec = np.fft.rfft(pad[idx] * win, axis=1) * 10 ** (-np.outer(d, loss) / 20)
        parts = np.fft.irfft(spec, size, axis=1) * win
        for j in range(size // hop):                # every 4th frame: these don't overlap each other
            out[idx[j::size // hop]] += parts[j::size // hop]
    return out[size:size + len(y)] / 2.0            # √Hann² at 75 % overlap sums to 2


def _flyover(fs: int, v: dict, rng: np.random.Generator) -> np.ndarray:
    """A plane flying straight over the microphone, overhead in the middle of the clip. What's heard at
    time t left the plane earlier, when it was somewhere else: while it comes closer the engine's cycles
    arrive squeezed together (higher), as it leaves stretched apart (lower). The same sound also arrives
    bounced off the ground a little later, which cancels some pitches (the arcs), and the air takes away
    more of the high pitches the farther the sound travels."""
    c, speed, f0 = SOUND_SPEED, v["speed_mph"] * MPH, v["engine_hz"]
    height = v["height_ft"] * FT
    n = int(v["seconds"] * fs)
    above = height - MIC_HEIGHT_M
    t = (np.arange(n) - n / 2) / fs + above / c         # hearing time, with overhead mid-clip
    k = c * c - speed * speed
    paths = []
    for d, gain in ((above, 1.0), (height + MIC_HEIGHT_M, GROUND_ECHO)):     # direct, ground echo
        left = (c * c * t - np.sqrt((c * speed * t) ** 2 + k * d * d)) / k        # when the plane sent it
        paths.append((left, c * (t - left), gain))
    first = math.floor(min(p[0][0] for p in paths) * fs) - 1
    count = math.ceil(max(p[0][-1] for p in paths) * fs) + 2 - first
    sound = _engine(fs, count, first, f0, c / (c - speed), rng)
    y = np.zeros(n)
    for left, dist, gain in paths:
        pos = left * fs - first
        i = pos.astype(np.int64)
        y += gain / dist * (sound[i] + (sound[i + 1] - sound[i]) * (pos - i))
    y = _air_loss(y, fs, paths[0][1])
    return _fade(y, fs, min(1.5, v["seconds"] / 6))


def _fade(y: np.ndarray, fs: int, seconds: float) -> np.ndarray:
    """`y` faded in and out over `seconds` at each end."""
    fade = min(len(y) // 2, int(seconds * fs))
    if fade:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        y[:fade] *= ramp
        y[len(y) - fade:] *= ramp[::-1]
    return y


# ---- a picture or text painted into the spectrogram ----------------------------------------------

PAINT_SIZE = 4096               # each column of the picture becomes one slice of tones this long…
PAINT_HOP = PAINT_SIZE // 4     # …and slices start this often (21 ms at 48 kHz)
SILENT = 0.03                   # pixels darker than this stay silent
SPACINGS = ("Mel", "Log", "Even")   # how pitches are spread up the picture: match the View page's axis
PICTURES = "Pictures (*.png *.jpg *.jpeg *.bmp *.gif *.webp)"
TEXT_ROWS = 96                  # text is drawn this many pixels tall, then stretched over the pitches


def paint(img: np.ndarray, fs: int, lo: float, hi: float, seconds: float, spacing: str, contrast_db: float,
          rng: np.random.Generator) -> np.ndarray:
    """A sound whose spectrogram shows `img` (rows top to bottom, brightness 0…1) between `lo` and `hi` Hz
    over `seconds`: every FFT bin in the band is a steady tone whose loudness follows the picture's pixel at
    that pitch and time, `contrast_db` quieter at black than at white. Pitches climb the picture on a mel,
    log or even axis (`spacing`); on the same axis on the View page the picture comes out undistorted."""
    hi = min(hi, 0.45 * fs)
    if hi <= lo:
        raise ValueError(f"The highest pitch ({hi:.0f} Hz) has to be above the lowest ({lo:.0f} Hz).")
    n = int(seconds * fs)
    frames = (n + PAINT_SIZE) // PAINT_HOP + 1
    bins = np.arange(math.ceil(lo * PAINT_SIZE / fs), math.floor(hi * PAINT_SIZE / fs) + 1)
    if not len(bins):                                   # no FFT bin between the two pitches
        raise ValueError(f"The band between the two pitches is too narrow: make it at least "
                         f"{math.ceil(fs / PAINT_SIZE)} Hz wide.")
    grid = FreqGrid(lo, hi, {"Mel": MEL, "Log": LOG, "Even": EVEN}[spacing], rows=1)
    up = (grid.to_y(bins * fs / PAINT_SIZE) - grid.y0) / (grid.y1 - grid.y0)        # 0 at lo, 1 at hi
    h, w = img.shape
    row = np.clip((1.0 - up) * (h - 1), 0, h - 1)
    r0 = np.minimum(row.astype(np.int64), h - 2) if h > 1 else np.zeros(len(row), np.int64)
    fr = (row - r0)[:, None]
    rows = img[r0] * (1 - fr) + img[np.minimum(r0 + 1, h - 1)] * fr                 # (bins, width)
    centre = np.arange(frames) * PAINT_HOP / max(1, n)  # each slice's time, 0…1 (slice j is centred on sample j × hop)
    col = np.clip(centre, 0.0, 1.0) * (w - 1)
    c0 = np.minimum(col.astype(np.int64), max(0, w - 2))
    fc = col - c0
    bright = rows[:, c0] * (1 - fc) + rows[:, np.minimum(c0 + 1, w - 1)] * fc     # (bins, frames)
    amp = np.where(bright < SILENT, 0.0, 10 ** ((bright - 1.0) * contrast_db / 20))
    phase0 = rng.random(len(bins)) * 2 * np.pi
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(PAINT_SIZE) / PAINT_SIZE)
    out = np.zeros(frames * PAINT_HOP + PAINT_SIZE)
    for start in range(0, frames, 256):                 # in batches, to keep memory small
        j = np.arange(start, min(frames, start + 256))
        spec = np.zeros((len(j), PAINT_SIZE // 2 + 1), complex)
        # a bin's phase moves on by the same step every slice, so its tone runs on unbroken across slices
        spec[:, bins] = amp[:, j].T * np.exp(1j * (phase0 + np.outer(j, bins) * (2 * np.pi * PAINT_HOP / PAINT_SIZE)))
        parts = np.fft.irfft(spec, PAINT_SIZE, axis=1) * win
        for i, frame in zip(j, parts):
            out[i * PAINT_HOP:i * PAINT_HOP + PAINT_SIZE] += frame
    return _fade(out[PAINT_SIZE // 2:PAINT_SIZE // 2 + n], fs, 0.02)


def _ensure_qt() -> None:
    """Qt draws text and reads pictures only once an application exists; the app has one, the command line
    makes an offscreen one."""
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None:
        from .lab import qt_app
        qt_app(offscreen=True)


def _gray(image, limit: tuple[int, int]) -> np.ndarray:
    """A QImage as brightness 0…1 (transparent parts black), shrunk smoothly to at most `limit` pixels
    (width, height) so the sound doesn't sample it unevenly."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter
    w, h = min(image.width(), limit[0]), min(image.height(), limit[1])
    if (w, h) != (image.width(), image.height()):
        image = image.scaled(max(1, w), max(1, h), Qt.AspectRatioMode.IgnoreAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
    flat = QImage(image.size(), QImage.Format.Format_RGB32)
    flat.fill(Qt.GlobalColor.black)
    p = QPainter(flat)
    p.drawImage(0, 0, image)
    p.end()
    gray = flat.convertToFormat(QImage.Format.Format_Grayscale8)
    stride = gray.bytesPerLine()
    data = np.frombuffer(gray.constBits(), np.uint8, count=stride * gray.height())
    return data.reshape(gray.height(), stride)[:, :gray.width()] / 255.0


def _limit(fs: int, v: dict) -> tuple[int, int]:
    """The most picture pixels worth sampling: one column per slice, one row per FFT bin in the band."""
    return (int(v["seconds"] * fs) // PAINT_HOP + 1,
            max(2, int((min(v["high_hz"], 0.45 * fs) - v["low_hz"]) * PAINT_SIZE / fs) + 1))


def _picture(fs: int, v: dict, rng: np.random.Generator) -> np.ndarray:
    if not v["file"]:
        raise ValueError("Pick a picture first.")
    _ensure_qt()
    from PySide6.QtGui import QImage
    image = QImage(v["file"])
    if image.isNull():
        raise ValueError(f"Couldn't read {Path(v['file']).name} as a picture.")
    img = _gray(image, _limit(fs, v))
    if v["loud"] == "Dark":
        img = 1.0 - img
    return paint(img, fs, v["low_hz"], v["high_hz"], v["seconds"], v["spacing"], v["contrast_db"], rng)


def _text(fs: int, v: dict, rng: np.random.Generator) -> np.ndarray:
    text = " ".join(v["text"].split())
    if not text:
        raise ValueError("Type some text first.")
    _ensure_qt()
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont, QFontMetrics, QImage, QPainter
    font = QFont("Segoe UI")
    font.setPixelSize(TEXT_ROWS * 3 // 4)
    font.setWeight(QFont.Weight.Bold)
    metrics = QFontMetrics(font)
    pad = TEXT_ROWS // 8
    image = QImage(metrics.horizontalAdvance(text) + 2 * pad, TEXT_ROWS, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.black)
    p = QPainter(image)
    p.setFont(font)
    p.setPen(Qt.GlobalColor.white)
    p.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, text)
    p.end()
    ink = _gray(image, (image.width(), image.height())) >= SILENT        # the letters fill the band exactly
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if len(rows) == 0:
        raise ValueError("That text has nothing to draw.")
    image = image.copy(int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))
    img = _gray(image, _limit(fs, v))
    return paint(img, fs, v["low_hz"], v["high_hz"], v["seconds"], v["spacing"], 40.0, rng)


# ---- sounds learned from your room ----------------------------------------------------------------

BANKS = "Learned room sounds (*.npz)"
STEP_S = 0.01                   # loudness is followed in 10 ms steps
ABOVE_DB = 10.0                 # a sound is anything this much louder than the room's quiet
JOIN_S, SHORTEST_S, LONGEST_S = 0.08, 0.02, 3.0     # gaps < JOIN_S join; sounds < SHORTEST_S drop, > LONGEST_S are cut
BEFORE_S, AFTER_S = 0.01, 0.06  # a sound is kept with a little lead-in and its tail
MOST_SOUNDS = 200               # the loudest this many are kept
ROOM_SIZE = 4096                # the room's quiet is kept as a spectrum this fine


def learn(x: np.ndarray, fs: int, above_db: float = ABOVE_DB) -> dict:
    """Learns a room from a recording (mono samples): cuts out its separate sounds (whatever stands
    `above_db` above the quiet between them: clicks, knocks, steps, a voice) and measures the quiet itself
    (its spectrum and loudness). Save the result with `save_bank`; the "learned" shape replays it."""
    x = np.asarray(x, np.float64)
    step = max(1, int(STEP_S * fs))
    count = len(x) // step
    if count < 50:
        raise ValueError("That's too short to learn from: record at least a few seconds of the room.")
    level = 10 * np.log10(np.mean(x[:count * step].reshape(count, step) ** 2, axis=1) + 1e-20)
    quiet_db = float(np.percentile(level, 20))
    loud = level > quiet_db + above_db
    runs: list[list[int]] = []                       # [first step, last step + 1] of each loud stretch
    for i in np.flatnonzero(loud):
        if runs and i - runs[-1][1] <= JOIN_S / STEP_S:
            runs[-1][1] = i + 1
        else:
            runs.append([int(i), int(i) + 1])
    runs = [r for r in runs if (r[1] - r[0]) * STEP_S >= SHORTEST_S]
    runs.sort(key=lambda r: -float(np.max(level[r[0]:r[1]])))
    sounds = []
    for a, b in sorted(runs[:MOST_SOUNDS]):
        b = min(b, a + int(LONGEST_S / STEP_S))
        s = x[max(0, a * step - int(BEFORE_S * fs)):min(len(x), b * step + int(AFTER_S * fs))].copy()
        sounds.append(_fade(s, fs, 0.005))
    quiet = np.repeat(~loud, step)[:len(x)]
    room = x[:len(quiet)][quiet]
    if len(room) < ROOM_SIZE:
        room = x
    frames = max(1, (len(room) - ROOM_SIZE) // (ROOM_SIZE // 2) + 1)
    idx = (np.arange(frames) * (ROOM_SIZE // 2))[:, None] + np.arange(ROOM_SIZE)
    win = np.hanning(ROOM_SIZE)
    power = np.median(np.abs(np.fft.rfft(room[np.minimum(idx, len(room) - 1)] * win, axis=1)) ** 2, axis=0)
    return {"fs": fs, "sounds": sounds, "room_power": power, "room_rms": float(np.sqrt(np.mean(room ** 2))),
            "per_minute": 60.0 * len(sounds) / (len(x) / fs)}


def save_bank(bank: dict, path: Path) -> Path:
    """Writes a learned room as .npz; a failed write leaves no file (callers claim the name with capture_path)."""
    from .audio_io import removed_on_error
    sounds = bank["sounds"] or [np.zeros(1)]
    with removed_on_error(Path(path)):
        np.savez_compressed(path, fs=bank["fs"], samples=np.concatenate(sounds).astype(np.float32),
                            lengths=np.array([len(s) for s in sounds]), room_power=bank["room_power"],
                            room_rms=bank["room_rms"], per_minute=bank["per_minute"])
    return path


def load_bank(path: str | Path) -> dict:
    with np.load(path) as f:
        cuts = np.cumsum(f["lengths"])[:-1]
        sounds = [s.astype(np.float64) for s in np.split(f["samples"], cuts) if len(s) > 1]
        return {"fs": int(f["fs"]), "sounds": sounds, "room_power": f["room_power"].astype(np.float64),
                "room_rms": float(f["room_rms"]), "per_minute": float(f["per_minute"])}


def _learned(fs: int, v: dict, rng: np.random.Generator) -> np.ndarray:
    """The room's quiet (noise with its spectrum) with its sounds scattered over it at random times, each
    a little higher or lower and louder or quieter than when it was recorded."""
    if not v["file"]:
        raise ValueError("Learn a room first, or pick a learned file.")
    bank = load_bank(v["file"])
    n = int(v["seconds"] * fs)
    out = np.zeros(n)
    if v["background_db"] > -60:
        freqs = np.fft.rfftfreq(ROOM_SIZE, 1 / bank["fs"])
        shape = np.sqrt(bank["room_power"])
        out += bank["room_rms"] * 10 ** (v["background_db"] / 20) * _noise(
            n, fs, rng, lambda f: np.interp(f, freqs, shape, right=0.0))
    sounds, t = bank["sounds"], 0.0
    while sounds and v["per_minute"] > 0:
        t += max(0.1, rng.exponential(60.0 / v["per_minute"]))
        if t >= v["seconds"]:
            break
        s = sounds[int(rng.integers(len(sounds)))]
        rate = bank["fs"] / fs * 2 ** (rng.uniform(-1, 1) * v["vary_st"] / 12)     # resample and shift pitch
        if rate > 1:                                    # what lands above the new Nyquist would fold back: drop it
            spec = np.fft.rfft(s)
            spec[np.fft.rfftfreq(len(s)) > 0.5 / rate] = 0
            s = np.fft.irfft(spec, len(s))
        pos = np.arange(0.0, len(s) - 1, rate)
        _add(out, int(t * fs), np.interp(pos, np.arange(len(s)), s) * 10 ** (rng.uniform(-3, 3) / 20))
    return out


def _plane(name: str, note: str, speed_mph: float, height_ft: float, engine_hz: float) -> Preset:
    return Preset(name, note, (("speed_mph", speed_mph), ("height_ft", height_ft), ("engine_hz", engine_hz)))


# Real airplanes. Engine pitch = blade rate: propeller rpm × blades / 60, or for jets fan rpm × fan blades / 60.
# Sources: FAA/EASA type certificate data sheets, the FAA Aircraft Characteristics Database (approach speeds),
# the AIM (pattern height, 3° glide path), NTSB reports (fan blade counts) and the P-51D pilot's manual.
AIRPLANES = (
    _plane("Piper J-3 Cub", "Low cruise over open country at the legal 500 ft minimum. Two-blade wooden "
           "propeller at about 2,150 rpm (speed and rpm estimated).", 70, 500, 72),
    _plane("Cessna 172S Skyhawk", "Downwind in the traffic pattern, 1,000 ft up. Two-blade propeller at about "
           "2,200 rpm (speed and rpm estimated).", 105, 1000, 73),
    _plane("De Havilland Dash 8 Q400", "Final approach, 2 nautical miles out. Six-blade propellers at "
           "1,020 rpm; FAA approach speed.", 145, 650, 102),
    _plane("North American P-51D Mustang", "Air-show fly-by 500 ft from the crowd at maximum continuous power: "
           "four-blade propeller at 1,293 rpm (2,700 engine rpm × 0.479 gearing).", 310, 500, 86),
    _plane("Boeing 737-800", "Final approach about 3,500 ft from the runway. 24 fan blades at about 60 % fan "
           "speed (estimated); FAA approach speed.", 165, 200, 1242),
    _plane("Airbus A320 (CFM56-5B)", "Final approach 1 nautical mile out. 36 fan blades at about 60 % fan "
           "speed (estimated); FAA approach speed.", 155, 350, 1800),
    _plane("Boeing 777-300ER", "Final approach 3 nautical miles out. GE90 with 22 fan blades at about 60 % fan "
           "speed (estimated); FAA approach speed.", 170, 950, 518),
)


SHAPES: tuple[Shape, ...] = (
    Shape("keys", "Key presses",
          "Someone typing: a thin vertical streak for every key press and a fainter one when the key comes "
          "back up. Each key rings at its own pitches, as on a real keyboard.",
          (Param("keys_per_s", "Speed", 1, 12, 5, "keys/s", 1,
                 "Keys per second while typing; 5 is about 60 words a minute."),
           Param("seconds", "Length", 2, 120, 20, "s", 0, "How long the typing lasts.")),
          _typing),
    Shape("airplane", "Airplane fly-over (Doppler)",
          "A plane passing overhead. Its engine's lines start high, swoop down as it passes and stay low as "
          "it flies away (the Doppler effect). The rumble swells and brightens overhead, with faint arcs where "
          "the echo off the ground cancels the direct sound.",
          (Param("speed_mph", "Speed", 30, 600, 185, "mph", 0,
                 "Faster planes swoop further: at 185 mph the pitch falls by about 40 %."),
           Param("height_ft", "Height", 60, 10000, 650, "ft", 0,
                 "How high it passes over the microphone. Lower planes swoop more suddenly."),
           Param("engine_hz", "Engine pitch", 30, 3000, 100, "Hz", 0,
                 "The engine's basic hum: a propeller's blade rate (2 blades at 3,000 rpm = 100 Hz) or a jet's "
                 "fan blade rate. Its multiples make the stack of lines."),
           Param("seconds", "Length", 10, 120, 30, "s", 0, "How long the clip lasts; overhead is in the middle.")),
          _flyover, AIRPLANES),
    Shape("picture", "Picture",
          "Paints a picture into the spectrogram: bright parts become loud pitches, dark parts quiet ones, "
          "left to right over the length. Set the View page's frequency axis to the same spacing to see it "
          "undistorted.",
          (Param("file", "Picture", kind=FILE, default="", options=(PICTURES,),
                 tip="Any PNG, JPEG, BMP, GIF or WebP. Simple, high-contrast pictures show up best."),
           Param("low_hz", "Lowest pitch", 20, 20000, 1000, "Hz", 0, "The picture's bottom edge."),
           Param("high_hz", "Highest pitch", 20, 21000, 8000, "Hz", 0, "The picture's top edge."),
           Param("seconds", "Length", 1, 120, 8, "s", 1, "How long the picture takes to go by."),
           Param("spacing", "Spacing", kind=CHOICE, default="Mel", options=SPACINGS,
                 tip="How pitches are spread up the picture; match the View page's frequency axis."),
           Param("contrast_db", "Contrast", 10, 80, 40, "dB", 0,
                 "How much quieter black is than white. More shows more shades but needs a quiet room."),
           Param("loud", "Loud parts", kind=CHOICE, default="Bright", options=("Bright", "Dark"),
                 tip="Dark: for dark drawings on a white background.")),
          _picture),
    Shape("text", "Text",
          "Writes text into the spectrogram between the two pitches, left to right over the length.",
          (Param("text", "Text", kind=TEXT, default="HELLO", tip="Anything; short words in capitals read best."),
           Param("low_hz", "Lowest pitch", 20, 20000, 2000, "Hz", 0, "The bottom of the letters."),
           Param("high_hz", "Highest pitch", 20, 21000, 8000, "Hz", 0, "The top of the letters."),
           Param("seconds", "Length", 1, 120, 6, "s", 1, "How long the text takes to go by; longer = wider."),
           Param("spacing", "Spacing", kind=CHOICE, default="Mel", options=SPACINGS,
                 tip="How pitches are spread up the letters; match the View page's frequency axis.")),
          _text),
    Shape("learned", "Learned room sounds",
          "Sounds learned from your room: its quiet background, with the separate sounds it heard (clicks, "
          "knocks, steps, voices) replayed at random times, each slightly changed. Learn from the last "
          "stretch of the microphone or from a recording.",
          (Param("file", "Learned", kind=FILE, default="", options=(BANKS,),
                 tip="A room learned with the buttons below (kept in the spoofs folder)."),
           Param("per_minute", "Sounds", 0, 300, 20, "per min", 0,
                 "How often its sounds happen; 0 plays only the background."),
           Param("vary_st", "Pitch change", 0, 6, 1, "semitones", 1,
                 "Each sound is played up to this much higher or lower (and faster or slower) than recorded."),
           Param("background_db", "Background", -60, 10, 0, "dB", 0,
                 "The room's quiet, compared with how loud it was recorded; -60 turns it off."),
           Param("seconds", "Length", 2, 300, 30, "s", 0, "How long the clip lasts.")),
          _learned),
)
READY = tuple(s for s in SHAPES if not s.needs_file)   # shapes that work from their defaults (command line, MCP)
