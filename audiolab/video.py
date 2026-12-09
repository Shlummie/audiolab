"""Videos through PyAV (FFmpeg's libraries inside this process: no ffmpeg.exe, no console windows): the sound
track for the spectrogram and the pictures for the recording window.

One clock for both: time 0 is the first video frame's time (the sound track's first sample when there is no
picture). The sound track is placed on it by its timestamps, so sample i of `read_audio` sits at i/fs: later
sound is padded with silence, sound before the first frame is dropped, and FFmpeg skips encoder priming.

No Qt here: the recording window paints `Frame.rgb` itself. Every problem is a VideoError with a plain message.
"""

from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

VIDEO_EXTS = (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".wmv", ".mpg", ".mpeg", ".ts", ".3gp")
MAX_DECODED_BYTES = 2 * 1024 ** 3       # the sound track as float32; longer files have to be trimmed first
SEQUENTIAL_S = 1.0                      # decode forward instead of seeking when t is at most this far ahead
DECODE_THREADS = 4                      # FFmpeg's threads per video decoder: plenty for 4K; more only add waste
                                        # (every seek throws away the frames they decoded ahead)
SCALE_THREADS = 2                       # FFmpeg's threads scaling a frame to the panel (its default: one per CPU)
_EPS = 1e-4                             # a frame starting this little after t still counts as on screen at t
_GAP_S = 0.03                           # sound timestamps further than this from the running sample count jump


def _ffmpeg_errors() -> tuple:
    """FFmpeg's errors (imported on first use: plain sound files never need FFmpeg)."""
    import av
    return (av.FFmpegError, OSError)


class VideoError(ValueError):
    """A problem to report as a plain message (lab turns it into LabError). `unreadable` is True when FFmpeg
    couldn't make sense of the file at all (audio_io then prefers its sound-file library's own message)."""

    def __init__(self, message: str, unreadable: bool = False):
        super().__init__(message)
        self.unreadable = unreadable


def is_video_path(path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


@dataclass(frozen=True)
class VideoInfo:
    path: str
    duration_s: float                   # on the module's clock (time 0 = the first video frame)
    has_video: bool
    width: int                          # as displayed (after rotation and non-square pixels); 0 without video
    height: int
    fps: float | None                   # average frame rate
    frames: int | None                  # the container's frame count, else estimated from duration x fps
    rotation: int                       # 0/90/180/270: clockwise degrees applied to show it upright
    video_codec: str | None
    has_audio: bool
    audio_rate: int | None
    audio_channels: int | None
    audio_codec: str | None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration_s"] = round(self.duration_s, 3)
        d["fps"] = round(self.fps, 3) if self.fps is not None else None
        return d


@dataclass(frozen=True)
class Frame:
    t: float                            # this frame's start time on the clock (s)
    index: int                          # 0-based frame number (round(t * fps))
    rgb: np.ndarray                     # (h, w, 3) uint8 C-contiguous, upright
    end: float                          # when the next frame starts (t + 1/fps when unknown, e.g. the last frame):
                                        # this frame is on screen for t <= time < end (variable frame rates too)


# ---- opening and probing --------------------------------------------------------------------------------------

def _reason(e: Exception) -> str:
    return getattr(e, "strerror", None) or str(e) or type(e).__name__


def _open(p: Path):
    import av
    if not p.is_file():
        raise VideoError(f"No such file: {p}")
    try:
        return av.open(str(p))
    except _ffmpeg_errors() as e:
        raise VideoError(f"{p.name} isn't a video or sound file this app can read (FFmpeg says: {_reason(e)}).",
                         unreadable=True) from None


def _streams(c) -> tuple:
    """(video, audio): FFmpeg's default streams; cover art (an attached picture) doesn't count as video."""
    import av
    pictures = [s for s in c.streams.video if not s.disposition & av.stream.Disposition.attached_pic]
    video = None
    if pictures:
        best = c.streams.best("video")
        video = best if any(best is s for s in pictures) else pictures[0]
    audio = c.streams.best("audio", related=video) if c.streams.audio else None
    return video, audio


def _decoded(c, stream):
    """Frames of one stream; a damaged packet is skipped rather than ending the file."""
    import av
    for packet in c.demux(stream):
        try:
            frames = packet.decode()
        except av.FFmpegError:
            continue
        yield from frames


def _rate(stream) -> float | None:
    for r in (stream.average_rate, stream.guessed_rate, stream.base_rate):
        if r:
            return float(r)
    return None


def _last_time(c) -> float | None:
    """When the newest packet ends, by reading every packet (no decoding): for files that don't say how long they
    are (WebM recorded live, e.g. by a browser's MediaRecorder: no duration, no index)."""
    last = None
    try:
        for packet in c.demux():
            if packet.pts is not None and packet.time_base:
                end = float((packet.pts + (packet.duration or 0)) * packet.time_base)
                last = end if last is None else max(last, end)
    except _ffmpeg_errors():                    # a damaged tail: what was read so far
        pass
    return last


def _clockwise(ccw: float) -> int:
    """FFmpeg's display-matrix angle (counter-clockwise; phones' portrait videos say -90) -> the clockwise quarter
    turns that show the picture upright (what players apply)."""
    return int(round(-ccw / 90.0)) % 4 * 90


def _probe(c, p: Path) -> tuple[VideoInfo, float]:
    """What the open file holds, and the clock's zero in seconds of the file's own timeline."""
    vs, aus = _streams(c)
    if vs is None and aus is None:
        raise VideoError(f"{p.name} holds neither pictures nor sound.")
    width = height = rotation = 0
    fps = codec = None
    if vs is not None:
        vs.thread_type = "AUTO"
        vs.codec_context.thread_count = DECODE_THREADS
        try:
            first = next(_decoded(c, vs), None)
        except _ffmpeg_errors() as e:
            raise VideoError(f"Couldn't read {p.name}: {_reason(e)}.") from None
        if first is None:
            raise VideoError(f"{p.name} has a video stream but none of its pictures can be decoded.")
        t0 = first.time if first.time is not None else 0.0
        rotation = _clockwise(first.rotation)
        w, h = first.width, first.height
        sar = vs.sample_aspect_ratio
        if sar and sar > 0 and sar != 1:                # non-square pixels: stretch to the shape it's shown in
            w = max(1, round(w * float(sar)))
        width, height = (h, w) if rotation in (90, 270) else (w, h)
        fps = _rate(vs)
        codec = vs.codec_context.name
    elif aus.start_time is not None:
        t0 = float(aus.start_time * aus.time_base)
    else:
        t0 = (c.start_time or 0) / 1e6
    if c.duration is not None:
        end = ((c.start_time or 0) + c.duration) / 1e6
    else:
        ends = [float(((s.start_time or 0) + s.duration) * s.time_base)
                for s in (vs, aus) if s is not None and s.duration is not None and s.time_base]
        end = max(ends) if ends else _last_time(c)
    if end is None:
        end = t0
    duration = max(0.0, end - t0)
    frames = None
    if vs is not None:
        frames = vs.frames or (round(duration * fps) if fps and duration else None)
    ac = aus.codec_context if aus is not None else None
    info = VideoInfo(
        path=str(p.resolve()), duration_s=float(duration), has_video=vs is not None, width=int(width),
        height=int(height), fps=fps, frames=frames, rotation=rotation, video_codec=codec, has_audio=aus is not None,
        audio_rate=int(ac.sample_rate) if ac is not None else None,
        audio_channels=int(ac.channels) if ac is not None else None,
        audio_codec=ac.name if ac is not None else None)
    return info, float(t0)


def probe(path) -> VideoInfo:
    p = Path(path)
    c = _open(p)
    try:
        return _probe(c, p)[0]
    finally:
        c.close()


# ---- the sound track --------------------------------------------------------------------------------------------

def _too_long(name: str, seconds: float, channels: int) -> VideoError:
    minutes = f"{seconds / 60:.0f}" if seconds >= 600 else f"{seconds / 60:.1f}"
    return VideoError(f"{name} is too long to open in one piece ({minutes} min of {channels}-channel sound); "
                      "trim it first.")


_SCALE = {"u8": 1 / 128, "s16": 1 / 32768, "s32": 1 / 2 ** 31, "s64": 1 / 2 ** 63}    # integer samples -> +-1
_DTYPES = {"u8": np.uint8, "s16": np.int16, "s32": np.int32, "s64": np.int64, "flt": np.float32, "dbl": np.float64}


def read_audio(path, probed: tuple[VideoInfo, float] | None = None) -> tuple[np.ndarray, int]:
    """The default sound track as (frames, channels) float32 at its own rate, sample i at i/fs on the clock.
    `probed`: this file's FrameReader.probed, when one is open (it saves probing the file again)."""
    p = Path(path)
    if probed is None:
        c = _open(p)
        try:
            probed = _probe(c, p)
        finally:
            c.close()
    info, t0 = probed
    if not info.has_audio:
        raise VideoError(f"{p.name} has no sound track, so there's no spectrogram to show.")
    fs, ch = info.audio_rate, info.audio_channels
    if not fs or not ch:
        raise VideoError(f"Couldn't read {p.name}: its sound track doesn't say its sample rate or channels.")
    if info.duration_s * fs * ch * 4 > MAX_DECODED_BYTES:
        raise _too_long(p.name, info.duration_s, ch)
    c = _open(p)                        # afresh: the probe decoded a picture, and FFmpeg skips encoder priming
    try:                                # only when the sound is read from the start of the file
        return _decode_audio(c, _streams(c)[1], p.name, t0, fs, ch, info.duration_s)
    except _ffmpeg_errors() as e:
        raise VideoError(f"Couldn't read the sound in {p.name}: {_reason(e)}.") from None
    finally:
        c.close()


def _decode_audio(c, aus, name: str, t0: float, fs: int, ch: int, duration: float) -> tuple[np.ndarray, int]:
    out = np.zeros((int(math.ceil(duration * fs)) + fs // 10 + 1, ch), np.float32)
    cursor, end = None, 0                       # where the next sample goes; samples written so far (max index)
    gap = int(_GAP_S * fs)
    most = MAX_DECODED_BYTES // (4 * ch)        # the size guard in samples, also when the container misjudged
    for f in _decoded(c, aus):
        n = f.samples
        if n <= 0:
            continue
        pos = round((f.time - t0) * fs) if f.time is not None else (cursor or 0)
        if cursor is not None and abs(pos - cursor) <= gap:
            pos = cursor                        # timestamps round to the container's ticks: keep samples contiguous
        cursor = pos + n
        skip = max(0, -pos)                     # sound before the first picture is dropped
        if skip >= n:
            continue
        lo, hi = pos + skip, pos + n
        if hi > len(out):                       # longer than the container said: grow (rarely)
            if hi > most:
                raise _too_long(name, hi / fs, ch)
            grown = np.zeros((min(max(hi, int(len(out) * 1.25)), most), ch), np.float32)
            grown[:end] = out[:end]
            out = grown
        fmt = f.format.name.rstrip("p")
        dtype = _DTYPES[fmt]
        if f.format.is_planar:                  # a buffer per channel: each straight into its column
            planes = f.planes[:ch]
            dst = out[lo:hi, :len(planes)]
            for k, plane in enumerate(planes):
                dst[:, k] = np.frombuffer(plane, dtype, n)[skip:]
        else:                                   # one buffer, the channels interleaved
            a = np.frombuffer(f.planes[0], dtype, n * f.layout.nb_channels).reshape(n, -1)[skip:, :ch]
            dst = out[lo:hi, :a.shape[1]]
            dst[...] = a
        if fmt == "u8":
            dst -= 128
        if fmt in _SCALE:
            dst *= _SCALE[fmt]
        end = max(end, hi)
    if end == 0:
        raise VideoError(f"The sound track of {name} holds no sound that can be decoded.")
    if len(out) - end > fs:                     # grown past the end (or the container said longer): give it back
        return out[:end].copy(), fs
    return out[:end], fs


def write_aac(path, samples: np.ndarray, fs: int, bit_rate: int) -> None:
    """`samples` (mono, or (frames, channels) float32) as AAC at `bit_rate` bit/s in an .m4a file."""
    import av
    x = np.asarray(samples, np.float32)
    x = x[:, None] if x.ndim == 1 else x
    ch, fs = x.shape[1], int(fs)
    with av.open(str(path), "w") as c:
        s = c.add_stream("aac", rate=fs, layout="mono" if ch == 1 else "stereo" if ch == 2 else f"{ch}c")
        s.bit_rate = int(bit_rate)
        for i in range(0, len(x), 4096):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(x[i:i + 4096].T), format="fltp", layout=s.layout)
            f.sample_rate, f.pts, f.time_base = fs, i, Fraction(1, fs)
            for packet in s.encode(f):
                c.mux(packet)
        for packet in s.encode(None):
            c.mux(packet)


# ---- pictures ---------------------------------------------------------------------------------------------------

def _fit(w: int, h: int, size) -> tuple[int, int]:
    """(w, h) scaled down to fit inside size=(w, h) keeping its shape; never scaled up."""
    if size is None:
        return w, h
    s = min(size[0] / w, size[1] / h, 1.0)
    return max(1, round(w * s)), max(1, round(h * s))


class FrameReader:
    """The picture on screen at any time, from one thread only (FrameServer runs one on its own thread)."""

    def __init__(self, path):
        import av
        p = Path(path)
        self._c = _open(p)
        try:
            self.probed = _probe(self._c, p)    # (info, clock zero): read_audio takes it instead of probing again
            self.info, self._t0 = self.probed
            if not self.info.has_video:
                raise VideoError(f"{p.name} has no pictures to show.")
            self._vs, _ = _streams(self._c)
        except BaseException:
            self._c.close()
            raise
        self._scaler = av.video.reformatter.VideoReformatter()     # kept: its scaler is set up once per size
        self._dt = 1.0 / self.info.fps if self.info.fps else 1 / 30
        self._frames = None                     # decoding generator after the newest seek
        self._cur = self._next = None           # last frame starting at or before the target, and the one after it
        self._cur_t = self._next_t = 0.0
        self._last_t = -self._dt                # newest decoded frame's time (for frames without timestamps)
        self._eof = False
        self._cache = None                      # ((frame time, out size), Frame)
        self.closed = False

    def _time(self, f) -> float:
        t = f.time - self._t0 if f.time is not None else self._last_t + self._dt
        self._last_t = t
        return t

    def _seek(self, t: float) -> None:
        """To the keyframe before t, as the demuxer finds it (MPEG-TS/PS land on the NEXT keyframe instead: see
        frame_at). t <= 0 seeks before the stream's start, which every demuxer takes as the file's beginning."""
        ts = min(self._vs.start_time or 0, 0) if t <= 0 else int(math.floor((t + self._t0) / self._vs.time_base))
        self._c.seek(ts, stream=self._vs, backward=True)
        self._frames = _decoded(self._c, self._vs)
        self._cur = self._next = None
        self._eof = False

    def _advance(self, t: float) -> None:
        """Decode forward until the frame after t is in hand (or the file ends)."""
        while True:
            if self._next is not None:
                f, ft, self._next = self._next, self._next_t, None
            elif self._eof:
                return
            else:
                f = next(self._frames, None)
                if f is None:
                    self._eof = True
                    return
                ft = self._time(f)
            if ft <= t + _EPS:
                self._cur, self._cur_t = f, ft
            else:
                self._next, self._next_t = f, ft
                return

    def _on_screen(self, t: float) -> bool:
        return self._cur is not None and self._cur_t <= t + _EPS and (
            (self._next is not None and t + _EPS < self._next_t) or (self._next is None and self._eof))

    def frame_at(self, t: float, size: tuple[int, int] | None = None) -> Frame:
        if self.closed:
            raise VideoError("This video has been closed.")
        t = max(0.0, float(t)) if math.isfinite(t) else 0.0
        if not self._on_screen(t):
            if self._cur is not None and self._cur_t <= t < self._cur_t + SEQUENTIAL_S:
                self._advance(t)                # a little ahead: decode on from where we are
            else:
                back = 0.0                      # seek, and step back further while the seek lands after t
                while True:                     # (MPEG-TS/PS seek to the next keyframe; sparse indexes)
                    self._seek(t - back)
                    self._advance(t)
                    if self._cur is not None or t - back <= 0:
                        break
                    back = max(1.0, 2 * back)
            if self._cur is None:               # t is before the first picture: show the first one
                if self._next is None:
                    raise VideoError("No picture could be decoded there.")
                self._cur, self._cur_t, self._next = self._next, self._next_t, None
                self._advance(self._cur_t)
        return self._convert(size)

    def _convert(self, size) -> Frame:
        info = self.info
        out_w, out_h = _fit(info.width, info.height, size)
        key = (self._cur_t, out_w, out_h)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        turned = info.rotation in (90, 270)
        w, h = (out_h, out_w) if turned else (out_w, out_h)     # scale before turning: the stored picture's shape
        rgb = self._scaler.reformat(self._cur, w, h, "rgb24", threads=SCALE_THREADS).to_ndarray()
        if info.rotation:
            rgb = np.rot90(rgb, -info.rotation // 90)           # rot90 turns counter-clockwise
        end = self._next_t if self._next is not None else self._cur_t + self._dt
        frame = Frame(self._cur_t, int(round(self._cur_t / self._dt)), np.ascontiguousarray(rgb), end)
        self._cache = (key, frame)
        return frame

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._frames = self._cur = self._next = self._cache = self._scaler = None
            self._c.close()


class FrameServer:
    """A FrameReader on its own daemon thread, so decoding never runs on the GUI thread. request() is non-blocking
    and the newest request wins; latest() is the frame for the newest request handled so far."""

    def __init__(self, path):
        self._reader = FrameReader(path)        # VideoError here, synchronously
        self.info, self.probed = self._reader.info, self._reader.probed
        self.error: str | None = None           # the newest request's failure (None once a frame decodes again)
        self._latest: Frame | None = None
        self._cond = threading.Condition()
        self._want: tuple[float, tuple[int, int]] | None = None
        self._asked = self._handled = 0         # request counters: pending while they differ
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="audiolab-video-frames", daemon=True)
        self._thread.start()

    def request(self, t: float, size: tuple[int, int]) -> None:
        with self._cond:
            if self._stop:
                return
            self._want = (float(t), (max(1, int(size[0])), max(1, int(size[1]))))
            self._asked += 1
            self._cond.notify()

    @property
    def pending(self) -> bool:
        """True from request() until the newest request is handled (its frame in latest(), or `error` set)."""
        with self._cond:
            return self._asked != self._handled

    def latest(self) -> Frame | None:
        return self._latest

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._stop and self._asked == self._handled:
                        self._cond.wait()
                    if self._stop:
                        return
                    (t, size), asked = self._want, self._asked
                try:
                    frame, error = self._reader.frame_at(t, size), None
                except Exception as e:          # kept for the window to show (it adds the time); the thread goes on
                    frame, error = None, _reason(e)
                with self._cond:
                    if frame is not None:
                        self._latest = frame
                    self.error = error
                    self._handled = asked
        finally:
            try:
                self._reader.close()
            except Exception as e:
                self.error = f"Couldn't close the video: {_reason(e)}"

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(1.0)


# ---- synthetic videos for the checks ---------------------------------------------------------------------------

_COLS, _ROWS, _BITS = 4, 3, 10          # cells 0-9: the frame number's bits (high first), 10 white, 11 black
_PATTERN_H = 0.8                        # the cells fill the top 80 %; a moving texture fills the rest


def _cells(w: int, h: int):
    """(x0, x1, y0, y1) of each cell in a w x h picture."""
    ph = h * _PATTERN_H
    return [(c * w / _COLS, (c + 1) * w / _COLS, r * ph / _ROWS, (r + 1) * ph / _ROWS)
            for r in range(_ROWS) for c in range(_COLS)]


def _pattern(i: int, w: int, h: int, texture: np.ndarray) -> np.ndarray:
    img = np.full((h, w, 3), 128, np.uint8)
    for k, (x0, x1, y0, y1) in enumerate(_cells(w, h)):
        mx, my = (x1 - x0) * 0.08, (y1 - y0) * 0.08
        on = (i >> (_BITS - 1 - k)) & 1 if k < _BITS else k == _BITS
        img[round(y0 + my):round(y1 - my), round(x0 + mx):round(x1 - mx)] = 255 if on else 0
    band = h - round(h * _PATTERN_H)
    if band > 0:
        shift = (i * 7) % (texture.shape[1] - w)
        img[h - band:] = texture[:band, shift:shift + w]
    return img


def frame_number(rgb: np.ndarray) -> int:
    """The frame number make_test_video drew on this picture (at any scale). ValueError if it isn't one."""
    h, w = rgb.shape[:2]
    grey = rgb.astype(np.float32).mean(axis=2) if rgb.ndim == 3 else rgb.astype(np.float32)
    levels = []
    for x0, x1, y0, y1 in _cells(w, h):
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 0.2, (y1 - y0) * 0.2
        box = grey[int(cy - ry):max(int(cy + ry), int(cy - ry) + 1), int(cx - rx):max(int(cx + rx), int(cx - rx) + 1)]
        levels.append(float(box.mean()))
    white, black = levels[_BITS], levels[_BITS + 1]
    if white - black < 64:
        raise ValueError("This picture doesn't show a test-video frame number.")
    mid = (white + black) / 2
    return sum(1 << (_BITS - 1 - k) for k in range(_BITS) if levels[k] > mid)


def _display_matrix(clockwise: int) -> list[int]:
    """The display matrix a phone writes for a picture to be turned `clockwise` degrees (QuickTime's a b c d)."""
    r = math.radians(clockwise)
    a, b = round(math.cos(r) * 65536), round(math.sin(r) * 65536)
    return [a, b, 0, -b, a, 0, 0, 0, 1 << 30]


def make_test_video(path, seconds=4.0, fps=25.0, size=(320, 240), fs=48000, channels=2,
                    tones=((0.0, 2.0, 1000.0), (2.0, 4.0, 3000.0)), level_dbfs=-20.0,
                    audio_delay_s=0.0, audio=True, vcodec="libx264", acodec="aac", *,
                    video=True, rotation=0) -> Path:
    """A video for the checks: every frame shows its own number (frame_number reads it back) above a moving
    texture; the sound track holds `tones`, (start_s, end_s, hz) sine bursts at level_dbfs (peak) on every
    channel, timed on the frame clock, and starts audio_delay_s after the first frame. audio=False: no sound
    track; video=False: sound only (e.g. an .m4a); rotation: stored turned, with the display matrix a phone
    writes, so players (and FrameReader) turn it `rotation` degrees clockwise to show it upright."""
    import av
    path = Path(path)
    w, h = size
    turned = rotation % 180 == 90
    rate = Fraction(fps).limit_denominator(1001)
    n_frames = int(round(seconds * fps))
    with av.open(str(path), "w") as c:
        vs = aus = None
        if video:
            options = {"preset": "veryfast"} if vcodec == "libx264" else \
                {"deadline": "realtime", "cpu-used": "8"} if vcodec.startswith("libvpx") else {}
            vs = c.add_stream(vcodec, rate=rate, options=options)
            vs.width, vs.height = (h, w) if turned else (w, h)
            vs.pix_fmt = "yuv420p"
            vs.codec_context.gop_size = max(1, round(2 * fps))      # a keyframe every 2 s, like cameras
            if rotation % 360:
                vs.set_display_matrix(_display_matrix(rotation % 360))
        if audio:
            aus = c.add_stream(acodec, rate=fs, layout="stereo" if channels == 2 else "mono" if channels == 1
                               else f"{channels}c")
        amp = 10 ** (level_dbfs / 20)
        a_start = int(round(audio_delay_s * fs))
        a_end = int(round(seconds * fs))
        a_pos = a_start
        block = 1024
        stripes = (np.sin(np.arange(w + 512) / 9.0) * 90 + 128).astype(np.uint8)
        texture = np.stack([np.tile(stripes, (h, 1))] * 3, axis=2)
        texture[..., 1] = texture[..., 1][:, ::-1]

        def audio_until(t_end: float) -> None:
            nonlocal a_pos
            stop = min(a_end, int(round(t_end * fs)))
            while a_pos < stop:
                n = min(block, a_end - a_pos)
                tt = (a_pos + np.arange(n)) / fs
                x = np.zeros(n, np.float64)
                for t_a, t_b, hz in tones:
                    on = (tt >= t_a) & (tt < t_b)
                    x[on] += amp * np.sin(2 * np.pi * hz * tt[on])
                af = av.AudioFrame.from_ndarray(np.repeat(x[None, :].astype(np.float32), channels, axis=0),
                                                format="fltp", layout=aus.layout)
                af.sample_rate, af.pts, af.time_base = fs, a_pos, Fraction(1, fs)
                for packet in aus.encode(af):
                    c.mux(packet)
                a_pos += n

        for i in range(n_frames if video else 0):
            img = _pattern(i, w, h, texture)
            if rotation % 360:
                img = np.ascontiguousarray(np.rot90(img, (rotation % 360) // 90))   # stored turned back
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts, vf.time_base = i, 1 / rate
            for packet in vs.encode(vf):
                c.mux(packet)
            if aus is not None:
                audio_until((i + 1) / float(rate))
        if aus is not None:
            audio_until(seconds)
        for s in (vs, aus):
            if s is not None:
                for packet in s.encode(None):
                    c.mux(packet)
    return path
