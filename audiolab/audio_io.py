"""Sound in and out: microphones, the live input stream, tone/sweep and clip players, audio files.

Audio callbacks run on PortAudio's thread. They only copy samples into a queue (input) or read a few
plain attributes (output); everything else happens on the GUI thread.
"""

from __future__ import annotations

import contextlib
import csv
import datetime as dt
import queue
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import sounddevice as sd

# sounddevice and soundfile are imported where they are used (each use looks the module up at call time): sounddevice
# starts PortAudio, which asks every driver for its devices, and many command-line calls need neither.

WASAPI = "Windows WASAPI"
API_ORDER = (WASAPI, "MME", "Windows DirectSound", "Windows WDM-KS")
API_SHORT = {WASAPI: "WASAPI", "MME": "MME", "Windows DirectSound": "DirectSound", "Windows WDM-KS": "WDM-KS"}
CANDIDATE_RATES = (44100, 48000, 88200, 96000, 176400, 192000)
VIRTUAL_INPUTS = ("Microsoft Sound Mapper", "Primary Sound Capture Driver")
AUDIO_FILTER = ("Audio and video files (*.wav *.flac *.ogg *.opus *.mp3 *.aif *.aiff *.m4a *.mp4 *.m4v *.mov *.mkv "
                "*.webm *.avi *.wmv *.mpg *.mpeg);;All files (*)")


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    api: str
    channels: int
    default_rate: int

    @property
    def label(self) -> str:
        return self.name if self.api == WASAPI else f"{self.name}  ·  {API_SHORT.get(self.api, self.api)}"


def _api_index(name: str) -> int | None:
    import sounddevice as sd
    for i, api in enumerate(sd.query_hostapis()):
        if api["name"] == name:
            return i
    return None


def input_devices(every_driver: bool = False) -> list[Device]:
    """Microphones and other inputs. By default one entry per device through WASAPI, the modern
    Windows driver; `every_driver` also lists the MME, DirectSound and WDM-KS routes."""
    import sounddevice as sd
    apis = sd.query_hostapis()
    found = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] <= 0 or d["name"].startswith(VIRTUAL_INPUTS):
            continue
        found.append(Device(i, d["name"], apis[d["hostapi"]]["name"], int(d["max_input_channels"]),
                            int(d["default_samplerate"])))
    if not every_driver:
        return [d for d in found if d.api == WASAPI] or [d for d in found if d.api == "MME"] or found
    rank = {api: i for i, api in enumerate(API_ORDER)}
    return sorted(found, key=lambda d: (rank.get(d.api, len(rank)), d.name.lower()))


def default_input(devices: list[Device]) -> Device | None:
    """The Windows default recording device, if it is in `devices`."""
    if not devices:
        return None
    import sounddevice as sd
    api = _api_index(devices[0].api)
    wanted = sd.query_hostapis(api)["default_input_device"] if api is not None else -1
    return next((d for d in devices if d.index == wanted), devices[0])


def supported_rates(device: Device) -> list[int]:
    """Sample rates the device records at natively (WASAPI: only the rate set in Windows)."""
    import sounddevice as sd
    rates = []
    for rate in sorted(set(CANDIDATE_RATES) | {device.default_rate}):
        try:
            sd.check_input_settings(device=device.index, samplerate=rate, channels=device.channels,
                                    dtype="float32")
            rates.append(rate)
        except Exception:
            pass
    return rates or [device.default_rate]


def output_device() -> tuple[int, str, int, int] | None:
    """Default speakers through WASAPI: (index, name, sample rate, channels)."""
    import sounddevice as sd
    api = _api_index(WASAPI)
    index = sd.query_hostapis(api)["default_output_device"] if api is not None else sd.default.device[1]
    if index is None or index < 0:
        return None
    d = sd.query_devices(index)
    return index, d["name"], int(d["default_samplerate"]), max(1, min(2, int(d["max_output_channels"])))


def _output_extra(index: int):
    import sounddevice as sd
    api = sd.query_hostapis(sd.query_devices(index)["hostapi"])["name"]
    return sd.WasapiSettings(auto_convert=True) if api == WASAPI else None


def rescan_devices() -> None:
    """Ask the drivers for their devices again: PortAudio lists them once, when it starts, so a mic plugged in
    later only shows up after a restart. Close every stream first; restarting PortAudio ends any still open."""
    import sounddevice as sd
    while sd._initialized > 0:                  # PortAudio counts its starts: end them all for a real restart
        sd._terminate()
    sd._initialize()


class LiveInput:
    """Microphone stream for one channel. The audio thread queues blocks; `read()` drains them."""

    def __init__(self, device: Device, rate: int, channel: int):
        self.device, self.rate, self.channel = device, rate, channel
        self.overflows = 0
        self._queue: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        import sounddevice as sd
        self._stream = sd.InputStream(device=device.index, channels=device.channels, samplerate=rate,
                                      dtype="float32", blocksize=max(256, rate // 100),
                                      callback=self._callback)
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        if status.input_overflow:
            self.overflows += 1
        self._queue.put(indata[:, self.channel].copy())

    def read(self) -> np.ndarray:
        chunks = []
        while True:
            try:
                chunks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    def close(self) -> None:
        try:
            self._stream.stop()
        finally:
            self._stream.close()


class TonePlayer:
    """Plays a steady sine or a repeating rising sweep on the default speakers.

    Starting and stopping fade over a few milliseconds, so there are no clicks. Settings can be changed
    while playing; the callback picks them up on its next block.
    """

    FADE_S = 0.03
    # Output buffer (s) asked for when `large_buffer` is on: rides out a busy GUI holding Python's lock, but
    # sound starts and stops this much later. Off (default): sounddevice's own default ("high", ~10 ms on WASAPI)
    LATENCY_S = 0.2

    def __init__(self):
        self.sweep = False
        self.freq = 1000.0
        self.sweep_from, self.sweep_to, self.sweep_s = 40.0, 20000.0, 10.0
        self.level_db = -30.0
        self.rate = 48000
        self.device_name = ""
        self._stream: sd.OutputStream | None = None
        self._gain = 0.0
        self._target = 0.0
        self._phase = 0.0
        self._t = 0.0
        self.large_buffer = False   # True: ask for a LATENCY_S output buffer (fewer dropouts, 0.2 s later)
        self.underflows = 0         # dropouts: blocks the speakers needed before the callback had made them

    @property
    def playing(self) -> bool:
        return self._stream is not None and self._target > 0

    def start(self) -> None:
        self.poll()
        if self._stream is not None and self._target == 0.0 and self._gain == 0.0:
            # faded out and ending (it may still be draining its buffer): a fresh stream, never a silent one
            self._stream.abort()
            self._stream.close()
            self._stream = None
        self._target = 1.0          # also fades a stream that is still fading out back in
        if self._stream is None:
            out = output_device()
            if out is None:
                self._target = 0.0
                raise RuntimeError("No speakers or headphones found.")
            index, self.device_name, self.rate, channels = out
            self._gain, self._phase, self._t = 0.0, 0.0, 0.0
            self.underflows = 0
            latency = {"latency": self.LATENCY_S} if self.large_buffer else {}
            import sounddevice as sd
            self._stream = sd.OutputStream(device=index, samplerate=self.rate, channels=channels,
                                           dtype="float32", callback=self._callback,
                                           extra_settings=_output_extra(index), **latency)
            self._stream.start()

    def stop(self) -> None:
        """Fade out; the stream ends itself and `poll()` closes it."""
        self._target = 0.0

    def poll(self) -> None:
        """Close the stream once a fade-out has finished."""
        if self._stream is not None and not self._stream.active:
            self._stream.close()
            self._stream = None

    def close(self) -> None:
        if self._stream is not None:
            if self._target == 0.0 and self.large_buffer:  # stopped: let the fade and the buffer play out (no click)
                deadline = time.monotonic() + self.FADE_S + float(self._stream.latency) + 0.1
                while self._stream.active and time.monotonic() < deadline:
                    time.sleep(0.01)
            self._stream.abort()
            self._stream.close()
            self._stream = None
        self._target = 0.0

    def current_freq(self) -> float:
        if not self.sweep:
            return self.freq
        return self.sweep_from * (self.sweep_to / self.sweep_from) ** (self._t / self.sweep_s)

    def _callback(self, outdata, frames, time_info, status) -> None:
        fs = self.rate
        if status is not None and status.output_underflow:
            self.underflows += 1
        step = frames / max(1.0, self.FADE_S * fs)
        end_gain = self._gain + max(-step, min(step, self._target - self._gain))
        gains = self._gain + (end_gain - self._gain) * (np.arange(1, frames + 1) / frames)
        self._gain = end_gain
        if self.sweep:
            lo, hi, span = max(1.0, self.sweep_from), max(1.0, self.sweep_to), max(0.5, self.sweep_s)
            t = (self._t + np.arange(frames) / fs) % span
            freqs = lo * (hi / lo) ** (t / span)
            self._t = (self._t + frames / fs) % span
        else:
            freqs = np.full(frames, self.freq)
        np.minimum(freqs, 0.49 * fs, out=freqs)
        phase = self._phase + np.cumsum(2 * np.pi * freqs / fs)
        self._phase = float(phase[-1] % (2 * np.pi))
        outdata[:] = (10 ** (self.level_db / 20) * gains * np.sin(phase)).astype(np.float32)[:, None]
        if self._target == 0.0 and self._gain == 0.0:
            import sounddevice as sd            # once, as the stream ends
            raise sd.CallbackStop


class ClipPlayer:
    """Plays a clip (a stretch of a recording, a spoof) and reports how far it has got."""

    def __init__(self):
        self._stream: sd.OutputStream | None = None
        self._data = np.zeros(0, np.float32)
        self.fs = 48000
        self.pos = 0
        self.device_name = ""

    @property
    def playing(self) -> bool:
        return self._stream is not None and self._stream.active

    @property
    def position_s(self) -> float:
        """Seconds into the clip that are coming out of the speakers now."""
        latency = self._stream.latency if self._stream is not None else 0.0
        return max(0.0, self.pos / self.fs - latency)

    def play(self, data: np.ndarray, fs: int) -> None:
        self.stop()
        out = output_device()
        if out is None:
            raise RuntimeError("No speakers or headphones found.")
        index, self.device_name, _, channels = out
        # NaN/inf would reach the speakers as full-scale clicks, and float files may hold samples past ±1
        clean = finite(np.asarray(data, np.float32))[0]
        self._data, self.fs, self.pos = np.clip(clean, -1.0, 1.0), int(fs), 0
        import sounddevice as sd
        self._stream = sd.OutputStream(device=index, samplerate=self.fs, channels=channels, dtype="float32",
                                       callback=self._callback, extra_settings=_output_extra(index))
        self._stream.start()

    def _callback(self, outdata, frames, time_info, status) -> None:
        chunk = self._data[self.pos:self.pos + frames]
        outdata[:len(chunk)] = chunk[:, None]
        outdata[len(chunk):] = 0
        self.pos += len(chunk)
        if len(chunk) < frames:
            import sounddevice as sd            # once, as the clip ends
            raise sd.CallbackStop

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.abort()
            self._stream.close()
            self._stream = None

    def release(self) -> None:
        """Once a clip has ended by itself: close its stream and let the clip go (a long chat message holds tens
        of MB). Does nothing while it still plays."""
        if self.playing:
            return
        self.stop()
        self._data = np.zeros(0, np.float32)


def finite(data: np.ndarray) -> tuple[np.ndarray, int]:
    """`data` with NaN and infinite samples set to 0 (they read as silence everywhere), and how many there were.
    A clean array comes back as it is; otherwise a cleaned copy (the caller's array is left alone)."""
    x = np.asarray(data)
    if not np.issubdtype(x.dtype, np.inexact):
        return x, 0
    bad = ~np.isfinite(x)
    n = int(np.count_nonzero(bad))
    if n:
        x = np.where(bad, x.dtype.type(0), x)
    return x, n


# ---- files ---------------------------------------------------------------------------------------

def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """(frames, channels) float32 samples and the sample rate. Videos give their sound track (video.py, on the
    video's clock); files libsndfile can't read (e.g. .m4a) go through FFmpeg too. A file neither can read raises
    video.VideoError with a plain sentence naming the file (libsndfile's reason in brackets, without its path)."""
    from . import video
    path = Path(path)
    if video.is_video_path(path):
        return video.read_audio(path)
    import soundfile as sf
    try:
        data, fs = sf.read(str(path), dtype="float32", always_2d=True)
    except RuntimeError as e:                   # libsndfile doesn't know the format: try FFmpeg
        try:
            return video.read_audio(path)
        except video.VideoError as ve:
            if not ve.unreadable:
                raise
            # FFmpeg can't make sense of it either: libsndfile's reason, without "Error opening '<full path>': "
            reason = re.sub(r"^Error opening .*?: ", "", str(e).strip()).rstrip(".")
            raise video.VideoError(f"{path.name} isn't a sound or video file this app can read ({reason}).",
                                   unreadable=True) from None
    return data, int(fs)


def capture_path(folder: Path, tag: str, suffix: str) -> Path:
    """A new file name like recordings/2026-11-03 13-05-12 Screen leak.wav (never an existing one). The name is
    claimed with an empty file, so a save running at the same time can't pick it too; the writer replaces it
    (inside `removed_on_error`, so a failed write doesn't leave the empty file behind)."""
    folder.mkdir(parents=True, exist_ok=True)
    clean = re.sub(r"[^\w\- ]+", "", tag).strip()
    stem = dt.datetime.now().strftime("%Y-%m-%d %H-%M-%S") + (f" {clean}" if clean else "")
    path, n = folder / f"{stem}{suffix}", 2
    while True:
        try:
            path.open("xb").close()
            return path
        except FileExistsError:
            path, n = folder / f"{stem} ({n}){suffix}", n + 1


@contextlib.contextmanager
def removed_on_error(path: Path, remove: bool = True):
    """Around writing `path`: if the writing fails or is interrupted, `path` is deleted (when `remove`; pass False
    for a name the user picked, which may hold an older file the failed write never touched)."""
    try:
        yield path
    except BaseException:
        if remove:
            path.unlink(missing_ok=True)
        raise


# Qt's PNG "quality" sets zlib's effort: 60 (level 3) writes the same pixels about twice as fast as the default
# (level 6) at about the same size. Other formats keep Qt's default.
PNG_QUALITY = 60


def save_image(image, path: Path) -> None:
    """Save a QPixmap/QImage as `path`. Qt only returns False when it can't, so this raises OSError instead."""
    quality = PNG_QUALITY if Path(path).suffix.lower() == ".png" else -1
    if not image.save(str(path), None, quality):
        raise OSError(f"Couldn't save the picture as {path}.")


def write_wav(path: Path, samples: np.ndarray, fs: int) -> None:
    import soundfile as sf
    sf.write(str(path), samples, fs, subtype="FLOAT")


# What a made sound can be saved as (Spoof → Save as): (name, extension), each written by write_audio
SOUND_FORMATS: tuple[tuple[str, str], ...] = (
    ("WAV", ".wav"), ("MP3", ".mp3"), ("FLAC", ".flac"), ("M4A (AAC)", ".m4a"), ("Ogg Vorbis", ".ogg"),
    ("Opus", ".opus"), ("AIFF", ".aiff"))
_SF_WRITE = {                                   # extension -> soundfile.write settings (.wav: write_wav, .m4a: FFmpeg)
    ".mp3": {"format": "MP3", "subtype": "MPEG_LAYER_III", "compression_level": 0.44,
             "bitrate_mode": "CONSTANT"},       # 192 kbit/s
    ".flac": {"subtype": "PCM_24"},
    ".ogg": {"format": "OGG", "subtype": "VORBIS", "compression_level": 0.25},     # high-quality variable bitrate
    ".opus": {"format": "OGG", "subtype": "OPUS", "compression_level": 0.5},       # about 130 kbit/s
    ".aiff": {"subtype": "PCM_24"},
}
M4A_BIT_RATE = 192_000


def write_audio(path: Path, samples: np.ndarray, fs: int) -> None:
    """Write `samples` in the format `path`'s extension names (SOUND_FORMATS): WAV as 32-bit float like the
    recordings, FLAC and AIFF as 24-bit, MP3 at 192 kbit/s, Ogg Vorbis and Opus at high quality (Opus only at
    8, 12, 16, 24 or 48 kHz), M4A as 192 kbit/s AAC through FFmpeg. All but WAV are cut off at full scale."""
    ext = path.suffix.lower()
    if ext == ".wav":
        write_wav(path, samples, fs)
        return
    if ext != ".m4a" and ext not in _SF_WRITE:
        raise ValueError(f"Can't save a sound as {ext or 'a name without an extension'}: use one of "
                         f"{', '.join(e for _, e in SOUND_FORMATS)}.")
    x = np.clip(samples, -1.0, 1.0)
    if ext == ".m4a":
        from . import video
        video.write_aac(path, x, fs, M4A_BIT_RATE)
    else:
        import soundfile as sf
        sf.write(str(path), x, fs, **_SF_WRITE[ext])


class Recorder:
    """Writes the live input to a 32-bit float WAV file as it arrives."""

    def __init__(self, path: Path, fs: int):
        self.path, self.fs = path, fs
        self.frames = 0
        import soundfile as sf
        self._file = sf.SoundFile(str(path), "w", samplerate=fs, channels=1, subtype="FLOAT")

    @property
    def seconds(self) -> float:
        return self.frames / self.fs

    def write(self, x: np.ndarray) -> None:
        self._file.write(x)
        self.frames += len(x)

    def close(self) -> None:
        self._file.close()


@dataclass(frozen=True)
class Marker:
    start: float               # seconds from the start of the recording
    label: str
    end: float | None = None   # shaded spans (e.g. "CPU busy") have an end


def markers_path(audio: Path) -> Path:
    return audio.with_name(audio.stem + ".markers.csv")


def write_markers(audio: Path, markers: list[Marker]) -> None:
    if not markers:                             # no markers: an older file's markers mustn't stick to this sound
        markers_path(audio).unlink(missing_ok=True)
        return
    with markers_path(audio).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("start_s", "end_s", "label"))
        for m in markers:
            w.writerow((f"{m.start:.3f}", "" if m.end is None else f"{m.end:.3f}", m.label))


def read_markers(audio: Path) -> list[Marker]:
    path = markers_path(audio)
    if not path.exists():
        return []
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                end = row.get("end_s") or ""
                out.append(Marker(float(row["start_s"]), row.get("label", ""), float(end) if end else None))
            except (KeyError, ValueError):
                continue
    return out
