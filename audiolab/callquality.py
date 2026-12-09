"""Call-quality compare: how a recording would sound squeezed through a call or a music file.

Encodes the sound as Opus at 64, 32 and 16 kbps (the codec of most voice and video calls) and as a 128 kbps
MP3, decodes each again and measures what survived: the bitrate actually reached, the size, the effective
bandwidth (the highest pitch that still comes through) and the signal-to-error ratio against the original
(time-aligned). Everything runs in memory with libsndfile (through soundfile); nothing is written next to the
recording. No Qt here except inside `render_png`, which draws offscreen.
"""

from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf

from . import paths
from .lab import LabError

TARGETS: tuple[tuple[str, float], ...] = (("opus", 64.0), ("opus", 32.0), ("opus", 16.0), ("mp3", 128.0))
OPUS_RATE = 48000                       # Opus only codes 48 kHz (libsndfile resamples nothing itself)
MP3_RATES = (32000, 44100, 48000)       # MPEG-1 Layer III rates; anything else is resampled to 48 kHz
MP3_LEVEL = 0.65                        # libsndfile's CBR level for about 128 kbps (verified per encode)
TOLERANCE = 0.10                        # the bitrate search stops within 10 % of the target
SEARCH_STEPS = 12
PROBE_S = 30.0                          # longer sounds: the bitrate search listens to pieces this long in total
PROBE_PIECES = 6
MAX_SECONDS = 600
MIN_SECONDS = 0.5
CONTENT_BELOW_PEAK_DB = 70.0            # "real content": within this many dB of the original's loudest pitch…
CARRIED_SNR_DB = 2.0                    # …and (decoded) the error this far below the original: the wave is carried
CARRIED_BAND_HZ = 250.0                 # …averaged over this many Hz
MAX_LAG_S = 0.1                         # the decoded sound is searched this far either way to line it up

NAMES = {"opus": "Opus", "mp3": "MP3"}


# ---- encoders ------------------------------------------------------------------------------------

def _need(codec: str) -> None:
    """Raise LabError when this libsndfile can't write the codec (nothing is installed automatically)."""
    if codec == "opus":
        ok = "OPUS" in sf.available_subtypes("OGG")
        what = "Opus (libsndfile 1.0.29 or newer with Opus, e.g. from soundfile 0.11+)"
    elif codec == "mp3":
        ok = "MP3" in sf.available_formats() and "MPEG_LAYER_III" in sf.available_subtypes("MP3")
        what = "MP3 (libsndfile 1.1.0 or newer with LAME/mpg123, e.g. from soundfile 0.12+)"
    else:
        raise LabError(f"Unknown codec {codec!r}: use opus or mp3.")
    if not ok:
        raise LabError(f"This PC's sound-file library (libsndfile {sf.__libsndfile_version__}) can't encode "
                       f"{what}. Installing a newer one needs your approval; nothing was installed.")


def _encode_at(x: np.ndarray, fs: int, codec: str, level: float) -> bytes:
    buf = io.BytesIO()
    if codec == "opus":     # Opus is variable-bitrate only in libsndfile: bitrate_mode must stay unset
        sf.write(buf, x, fs, format="OGG", subtype="OPUS", compression_level=level)
    else:
        sf.write(buf, x, fs, format="MP3", subtype="MPEG_LAYER_III", compression_level=level,
                 bitrate_mode="CONSTANT")
    return buf.getvalue()


def kbps_of(data: bytes, seconds: float) -> float:
    """Average bitrate of an encoded file (container included) in kbit/s."""
    return len(data) * 8 / max(seconds, 1e-9) / 1000


def _first_level(codec: str, kbps: float) -> float:
    if codec == "mp3":
        return MP3_LEVEL if kbps == 128 else min(1.0, max(0.0, 1.0 - (kbps - 32) / 288))
    return min(1.0, max(0.0, 1.0 - (kbps - 6.0) / 250.0))       # libsndfile Opus: kbps ≈ 6 + (1 - level)·250


def _probe(x: np.ndarray, fs: int) -> np.ndarray:
    """The sound itself, or for long sounds evenly spread pieces of PROBE_S seconds in total."""
    if len(x) <= PROBE_S * fs:
        return x
    piece = int(PROBE_S / PROBE_PIECES * fs)
    starts = np.linspace(0, len(x) - piece, PROBE_PIECES).astype(int)
    return np.concatenate([x[s:s + piece] for s in starts])


def _search(x: np.ndarray, fs: int, codec: str, kbps: float, lo: float = 0.0, hi: float = 1.0,
            first: float | None = None) -> tuple[float, bytes, float]:
    """Bisect libsndfile's compression level (higher level = fewer bits) until the bitrate is within
    TOLERANCE of `kbps`; returns the closest (level, encoded bytes, achieved kbps) tried."""
    seconds = len(x) / fs
    level = _first_level(codec, kbps) if first is None else first
    best: tuple[float, bytes, float] | None = None
    for _ in range(SEARCH_STEPS):
        data = _encode_at(x, fs, codec, level)
        got = kbps_of(data, seconds)
        if best is None or abs(got - kbps) < abs(best[2] - kbps):
            best = (level, data, got)
        if abs(got - kbps) <= TOLERANCE * kbps * 0.5:
            break
        if got > kbps:
            lo = level
        else:
            hi = level
        if hi - lo < 1e-4:
            break
        level = (lo + hi) / 2
    return best


def encode(x: np.ndarray, fs: int, codec: str, kbps: float) -> tuple[bytes, float, float]:
    """Encode mono float32 `x` (at `fs`, already a rate the codec takes) near `kbps`.
    Returns (file bytes, libsndfile compression level used, achieved kbps over the whole sound)."""
    _need(codec)
    seconds = len(x) / fs
    probe = _probe(x, fs)
    level, data, got = _search(probe, fs, codec, kbps)
    if probe is not x:
        data = _encode_at(x, fs, codec, level)
        got = kbps_of(data, seconds)
        if abs(got - kbps) > TOLERANCE * kbps:              # the pieces misjudged the whole: refine on all of it
            level, data, got = _search(x, fs, codec, kbps, max(0.0, level - 0.15), min(1.0, level + 0.15), level)
    return data, level, got


def decode(data: bytes) -> tuple[np.ndarray, int]:
    """Decode an encoded file held in memory: (mono float32, rate)."""
    y, fs = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return y[:, 0].copy(), int(fs)


# ---- resampling ----------------------------------------------------------------------------------

def resample(x: np.ndarray, fs_from: int, fs_to: int, half_taps: int = 24) -> np.ndarray:
    """Any rate to any rate: windowed-sinc (Kaiser) polyphase interpolation, low-passed just below the lower
    Nyquist. Output length round(len·fs_to/fs_from)."""
    x = np.asarray(x, np.float32)
    if fs_from == fs_to or not len(x):
        return x.copy()
    ratio = fs_to / fs_from
    n_out = int(round(len(x) * ratio))
    cut = min(1.0, ratio) * 0.96                            # cutoff as a fraction of the input Nyquist
    width = int(math.ceil(half_taps / cut))                 # taps either side of each output position
    g = math.gcd(int(fs_from), int(fs_to))
    phases = min(int(fs_to) // g, 4096)                     # exact for ordinary rate pairs
    d = (np.arange(phases + 1)[:, None] / phases) + (width - 1 - np.arange(2 * width))[None, :]
    beta = 8.6
    w = np.i0(beta * np.sqrt(np.clip(1 - (d / width) ** 2, 0, None))) / np.i0(beta)
    table = (cut * np.sinc(cut * d) * w).astype(np.float32)        # (phases + 1, 2·width)
    pad = np.concatenate([np.zeros(width, np.float32), x, np.zeros(width + 1, np.float32)])
    out = np.empty(n_out, np.float32)
    step = 1 << 18
    for a in range(0, n_out, step):
        n = np.arange(a, min(n_out, a + step))
        t = n / ratio
        base = np.floor(t).astype(np.int64)
        ph = np.rint((t - base) * phases).astype(np.int64)
        acc = np.zeros(len(n), np.float32)
        for j in range(2 * width):
            acc += table[ph, j] * pad[base + j + 1]           # input sample base - (width - 1) + j
        out[a:a + len(n)] = acc
    return out


# ---- measurements --------------------------------------------------------------------------------

def spectrum_db(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Long-term average spectrum (Welch, Hann, dB per Hz re a full-scale sine): (freqs_hz, level_db)."""
    n = 4096 if fs >= 32000 else 2048
    x = np.asarray(x, np.float64)
    if len(x) < n:
        x = np.concatenate([x, np.zeros(n - len(x))])
    starts = np.arange(0, len(x) - n + 1, n // 2)
    if len(starts) > 400:
        starts = starts[np.linspace(0, len(starts) - 1, 400).astype(int)]
    w = np.hanning(n)
    power = np.zeros(n // 2 + 1)
    for s in starts:
        power += np.abs(np.fft.rfft(x[s:s + n] * w)) ** 2
    power *= 4 / (fs * np.sum(w ** 2)) / len(starts)
    return np.fft.rfftfreq(n, 1 / fs), 10 * np.log10(power + 1e-30)


def _smooth(db: np.ndarray, bins: int = 9) -> np.ndarray:
    """Running median over `bins`, so a lone stray bin is neither content nor a gap."""
    half = bins // 2
    padded = np.pad(db, half, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, bins), axis=1)


def _error_spectra(ref: np.ndarray, y: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frequency, summed over (at most 2000 evenly spread) Hann slices: the original's power and the
    power of the error `y − ref` (same scale). Returns (freqs_hz, ref_power, error_power). Only the slices
    are made double precision, a few at a time (not whole copies of both sounds)."""
    n = 2048
    m = min(len(ref), len(y))
    a, b = np.asarray(ref)[:m], np.asarray(y)[:m]
    if m < n:                                   # shorter than a slice: zero-padded to one
        a, b = (np.concatenate([v, np.zeros(n - m, v.dtype)]) for v in (a, b))
    starts = np.arange(0, len(a) - n + 1, n // 2)
    if len(starts) > 2000:
        starts = starts[np.linspace(0, len(starts) - 1, 2000).astype(int)]
    w = np.hanning(n)
    sx = np.zeros(n // 2 + 1)
    se = np.zeros(n // 2 + 1)
    slices_a = np.lib.stride_tricks.sliding_window_view(a, n)
    slices_b = np.lib.stride_tricks.sliding_window_view(b, n)
    for i in range(0, len(starts), 16):
        some = starts[i:i + 16]
        fa = np.fft.rfft(slices_a[some] * w)
        fb = np.fft.rfft(slices_b[some] * w)
        for pa, pe in zip(np.abs(fa) ** 2, np.abs(fb - fa) ** 2):     # summed slice by slice, in order
            sx += pa
            se += pe
    return np.fft.rfftfreq(n, 1 / fs), sx, se


def bandwidth_hz(y: np.ndarray, fs: int, reference: np.ndarray | None = None) -> float:
    """Effective bandwidth: the highest frequency with real content.
    Without `reference` (the original itself): the highest frequency within CONTENT_BELOW_PEAK_DB of its
    loudest pitch. With the original as `reference` (a decoded, lined-up version): the highest frequency
    where the original has content AND the decoded wave still follows it, i.e. the error is at least
    CARRIED_SNR_DB below the original there (averaged over CARRIED_BAND_HZ). Codecs keep the loudness of
    bands they can't afford by filling them with look-alike noise; that noise doesn't follow the original
    (about -3 dB), so it doesn't count."""
    if reference is None:
        freqs, level = spectrum_db(y, fs)
        level = _smooth(level)
        audible = freqs >= 20
        content = audible & (level > float(np.max(level[audible])) - CONTENT_BELOW_PEAK_DB)
    else:
        freqs, sx, se = _error_spectra(reference, y, fs)
        k = max(1, int(round(CARRIED_BAND_HZ / (freqs[1] - freqs[0]))))
        kernel = np.ones(k)
        sx, se = np.convolve(sx, kernel, "same"), np.convolve(se, kernel, "same")
        audible = freqs >= 20
        ref_db = 10 * np.log10(sx + 1e-30)
        snr = 10 * np.log10((sx + 1e-30) / (se + 1e-30))
        content = audible & (ref_db > float(np.max(ref_db[audible])) - CONTENT_BELOW_PEAK_DB) & (snr >= CARRIED_SNR_DB)
    found = np.flatnonzero(content)
    return float(freqs[found[-1]]) if len(found) else 0.0


def align(ref: np.ndarray, y: np.ndarray, fs: int) -> int:
    """Samples `y` lags `ref` (positive: y is late), from cross-correlation within ±MAX_LAG_S."""
    max_lag = int(MAX_LAG_S * fs)
    n = min(len(ref), len(y), 10 * fs)
    a0 = max(0, (min(len(ref), len(y)) - n) // 2)
    a = np.asarray(ref[a0:a0 + n], np.float64)
    b = np.asarray(y[a0:a0 + n], np.float64)
    size = 1 << int(math.ceil(math.log2(2 * n + 1)))
    xc = np.fft.irfft(np.conj(np.fft.rfft(a, size)) * np.fft.rfft(b, size), size)
    lags = np.concatenate([xc[:max_lag + 1], xc[-max_lag:]]) if max_lag else xc[:1]
    best = int(np.argmax(lags))
    return best if best <= max_lag else best - (2 * max_lag + 1)


def snr_db(ref: np.ndarray, y: np.ndarray, lag: int) -> float | None:
    """Signal-to-error ratio of `y` against `ref` after shifting `y` back by `lag` samples (dB)."""
    if lag >= 0:
        y = y[lag:]
    else:
        ref = ref[-lag:]
    n = min(len(ref), len(y))
    if n <= 0:
        return None
    r = np.asarray(ref[:n], np.float64)
    err = r - np.asarray(y[:n], np.float64)
    s, e = float(np.sum(r * r)), float(np.sum(err * err))
    if s <= 0:
        return None
    return round(10 * math.log10(s / e), 1) if e > 0 else None       # None: no error at all (or no signal)


# ---- the comparison ------------------------------------------------------------------------------

def _encoded_rate(codec: str, fs: int) -> int:
    return OPUS_RATE if codec == "opus" else fs if fs in MP3_RATES else 48000


def _coded(src: np.ndarray, rate: int, fs: int, codec: str, kbps: float) -> tuple:
    """`src` (the sound at `rate`, a rate the codec takes) encoded near `kbps` and decoded again (libsndfile and
    numpy let other threads run meanwhile): (rate, file bytes, compression level, achieved kbps, the decoded
    sound at fs)."""
    data, level, got = encode(src, rate, codec, kbps)
    y, dec_fs = decode(data)
    if dec_fs != fs:
        y = resample(y, dec_fs, fs)
    return rate, data, level, got, y


def _version(x: np.ndarray, fs: int, codec: str, kbps: float, coded: tuple) -> dict:
    rate, data, level, got, y = coded
    lag = align(x, y, fs)
    aligned = y[lag:] if lag >= 0 else np.concatenate([np.zeros(-lag, np.float32), y])
    aligned = np.concatenate([aligned, np.zeros(max(0, len(x) - len(aligned)), np.float32)])[:len(x)]
    return {"label": f"{NAMES[codec]} {kbps:g} kbps", "codec": codec, "target_kbps": kbps,
            "achieved_kbps": round(got, 1), "bytes": len(data), "encoded_rate_hz": rate,
            "compression_level": round(level, 4), "bandwidth_hz": round(bandwidth_hz(aligned, fs, x), 0),
            "snr_db": snr_db(x, y, lag), "delay_ms": round(lag / fs * 1000, 2), "audio": aligned}


def compare(x: np.ndarray, fs: int, targets: tuple[tuple[str, float], ...] = TARGETS) -> dict:
    """Encode mono `x` at each (codec, kbps) target, decode and measure. Returns {"rate_hz", "seconds",
    "original": {"label", "bandwidth_hz", "bytes" (as 16-bit WAV), "kbps", "audio"}, "versions": [{"label",
    "codec", "target_kbps", "achieved_kbps", "bytes", "encoded_rate_hz", "compression_level", "bandwidth_hz",
    "snr_db", "delay_ms", "audio" (decoded, lined up with the original, at `fs`)}]}. `public()` drops the audio."""
    x = np.asarray(x, np.float32).ravel()
    fs = int(fs)
    seconds = len(x) / fs if fs > 0 else 0.0
    if seconds < MIN_SECONDS:
        raise LabError(f"Pick at least {MIN_SECONDS:g} s of sound to compare.")
    if seconds > MAX_SECONDS:
        raise LabError(f"At most {MAX_SECONDS} s at a time: pick a shorter stretch.")
    if not np.any(x):
        raise LabError("The stretch is silent: nothing to compare.")
    for codec in {c for c, _ in targets}:
        _need(codec)
    rates = [_encoded_rate(codec, fs) for codec, _ in targets]
    sources = {rate: resample(x, fs, rate) if rate != fs else x for rate in set(rates)}     # each rate once
    versions: list = [None] * len(targets)
    with ThreadPoolExecutor(len(targets)) as pool:     # the encoders run side by side, one thread each, and each
        jobs = {pool.submit(_coded, sources[rate], rate, fs, codec, float(kbps)): i
                for i, ((codec, kbps), rate) in enumerate(zip(targets, rates))}
        for job in as_completed(jobs):                  # version is measured (here, one at a time) once decoded
            codec, kbps = targets[jobs[job]]
            versions[jobs[job]] = _version(x, fs, codec, float(kbps), job.result())
    pcm = len(x) * 2
    return {"rate_hz": fs, "seconds": round(seconds, 3),
            "original": {"label": "Original", "bandwidth_hz": round(bandwidth_hz(x, fs), 0), "bytes": pcm,
                         "kbps": round(fs * 16 / 1000, 1), "audio": x},
            "versions": versions}


def public(result: dict) -> dict:
    """The result without the audio arrays (JSON-ready)."""
    return {**{k: v for k, v in result.items() if k not in ("original", "versions")},
            "original": {k: v for k, v in result["original"].items() if k != "audio"},
            "versions": [{k: v for k, v in v.items() if k != "audio"} for v in result["versions"]]}


def render_png(result: dict, view, colours: dict, path: str | None = None, tag: str = "call quality",
               note: str = "") -> Path:
    """The comparison as the app shows it (original + each version side by side with the app's spectrogram,
    one view and one colouring), drawn offscreen and saved as PNG (default: a new file in pictures/)."""
    from . import audio_io
    from .lab import qt_app
    app = qt_app(offscreen=True)
    from PySide6.QtCore import Qt

    from .callquality_window import ComparePanel
    panel = ComparePanel()
    panel.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    panel.resize(2400, 1200)
    panel.show()
    app.processEvents()
    try:
        panel.show_result(result, view, colours, note)
    except ValueError as e:
        panel.close()
        raise LabError(str(e)) from e
    app.processEvents()
    panel.share_colours()
    app.processEvents()
    out = Path(path) if path else audio_io.capture_path(paths.PICTURES, tag, ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with audio_io.removed_on_error(out, remove=not path):   # never leave an empty claimed file behind
            audio_io.save_image(panel.grab(), out)
    except OSError as e:
        raise LabError(str(e)) from e
    finally:
        panel.close()
    return out.resolve()
