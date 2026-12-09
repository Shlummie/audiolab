"""Video engine (video.py) on synthetic videos whose frames show their own frame number: probe, the sound track
on the frame clock (levels, tones, A/V sync with and without a late-starting sound track), frames at any time
(in order, seeking, past either end, scaled, turned upright), decode speed and seek latency at 720p, the
FrameServer thread (newest request wins, clean close, how long it holds the interpreter), plain errors, audio_io's
routing (.mp4, .m4a fallback, WAV unchanged) and `audiolab analyze` on a video in-process."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import io
import json
import math
import threading
import time
from fractions import Fraction

import av
import numpy as np
import soundfile as sf

from audiolab import audio_io, cli
from audiolab import video as V

T0 = time.perf_counter()
THREAD = "audiolab-video-frames"
failures: list[str] = []


def expect(ok: bool, what: str) -> None:
    if not ok:
        failures.append(what)


def ideal(n: int, fs: int, delay_s: float = 0.0, tones=((0.0, 2.0, 1000.0), (2.0, 4.0, 3000.0)),
          level_dbfs: float = -20.0) -> np.ndarray:
    """The sound make_test_video encodes, on the frame clock."""
    t = np.arange(n) / fs
    x = np.zeros(n)
    for a, b, hz in tones:
        on = (t >= max(a, delay_s)) & (t < b)
        x[on] += 10 ** (level_dbfs / 20) * np.sin(2 * np.pi * hz * t[on])
    return x


def lag_ms(x: np.ndarray, ref: np.ndarray, fs: int, a: float, b: float, search_ms: float = 60.0) -> float:
    """Where x sits relative to ref (ms, + = late), from the correlation peak over a..b s."""
    i0, i1, m = int(a * fs), int(b * fs), int(search_ms / 1000 * fs)
    seg = ref[i0:i1]
    lags = np.arange(-m, m + 1)
    corr = [float(np.dot(x[i0 + k:i1 + k], seg)) for k in lags]
    return float(lags[int(np.argmax(corr))] / fs * 1000)


def tone_power(x: np.ndarray, fs: int, hz: float) -> float:
    t = np.arange(len(x)) / fs
    return abs(np.dot(x, np.exp(-2j * np.pi * hz * t))) ** 2


def switch_time(x: np.ndarray, fs: int, around: float = 2.0, span: float = 0.1, win_ms: float = 4.0) -> float:
    """First window centre (1 ms steps) where 3 kHz outweighs 1 kHz."""
    w = int(win_ms / 1000 * fs)
    for c in np.arange(around - span, around + span, 0.001):
        seg = x[int(c * fs) - w // 2:int(c * fs) + w // 2]
        if tone_power(seg, fs, 3000) > tone_power(seg, fs, 1000):
            return float(c)
    return float("nan")


def onset_time(x: np.ndarray, fs: int, level: float = 0.1) -> float:
    """First 1 ms step where the 2 ms RMS reaches half the tone's RMS."""
    w = int(0.002 * fs)
    env = np.sqrt(np.convolve(x * x, np.ones(w) / w, "valid"))
    hit = np.flatnonzero(env >= level / math.sqrt(2) / 2)
    return float((hit[0] + w / 2) / fs) if len(hit) else float("nan")


def dominant(x: np.ndarray, fs: int) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / fs)[int(np.argmax(spec))])


# ---------------------------------------------------------------------------------------------- (a) probe
mp4 = V.make_test_video(H.TMP / "test.mp4")
info = V.probe(mp4)
expect(info.has_video and info.has_audio, f"probe: streams {info}")
expect((info.width, info.height) == (320, 240) and info.rotation == 0, f"probe: size {info.width}x{info.height}")
expect(abs((info.fps or 0) - 25.0) < 1e-6 and info.frames == 100, f"probe: fps {info.fps} frames {info.frames}")
expect(abs(info.duration_s - 4.0) <= 0.05, f"probe: duration {info.duration_s}")
expect(info.video_codec == "h264" and info.audio_codec == "aac", f"probe: codecs {info.video_codec}/{info.audio_codec}")
expect(info.audio_rate == 48000 and info.audio_channels == 2, f"probe: sound {info.audio_rate} Hz x {info.audio_channels}")
try:
    probe_json = json.loads(json.dumps(info.to_dict()))
except (TypeError, ValueError) as e:
    probe_json = None
    failures.append(f"probe: to_dict isn't JSON-serialisable: {e}")

# ---------------------------------------------------------------------------------------------- (b) sound track
x, fs = V.read_audio(mp4)
expect(fs == 48000 and x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == 2 and x.flags.c_contiguous,
       f"read_audio: {x.shape} {x.dtype} {fs}")
expect(abs(len(x) - 4 * fs) <= 0.05 * fs, f"read_audio: {len(x)} frames, expected about {4 * fs}")
dom = {}
for a, b, hz in ((0.1, 1.9, 1000.0), (2.1, 3.9, 3000.0)):
    seg = x[int(a * fs):int(b * fs)]
    dom[hz] = [round(dominant(seg[:, c], fs), 1) for c in range(2)]
    expect(all(abs(f - hz) < 5 for f in dom[hz]), f"read_audio: {a}-{b} s dominated by {dom[hz]} Hz, not {hz}")
level_db = round(20 * math.log10(float(np.sqrt(np.mean(x[int(0.5 * fs):int(1.5 * fs), 0] ** 2))) * math.sqrt(2)), 2)
expect(abs(level_db + 20) <= 1, f"read_audio: tone level {level_db} dBFS, expected -20")

# ---------------------------------------------------------------------------------------------- (c) sync
sync = {}
for name, delay in (("default", 0.0), ("audio_0.5s_late", 0.5)):
    path = mp4 if delay == 0 else V.make_test_video(H.TMP / "late.mp4", audio_delay_s=delay)
    y, yfs = V.read_audio(path)
    y = y[:, 0].astype(np.float64)
    ref = ideal(len(y), yfs, delay)
    s = {"onset_s": round(onset_time(y, yfs), 4), "switch_s": round(switch_time(y, yfs), 4),
         "lag_ms": round(lag_ms(y, ref, yfs, delay + 0.2, 3.8), 3)}
    sync[name] = s
    expect(abs(s["onset_s"] - delay) <= 0.04, f"sync {name}: sound starts at {s['onset_s']} s, not {delay}")
    expect(abs(s["switch_s"] - 2.0) <= 0.025, f"sync {name}: 1->3 kHz switch at {s['switch_s']} s, not 2.0")
    expect(abs(s["lag_ms"]) <= 1.0, f"sync {name}: sound {s['lag_ms']} ms off the frame clock")

# ---------------------------------------------------------------------------------------------- (d) frames
TIMES = (0.0, 0.02, 0.04, 1.0, 2.5, 3.96, 7.0, -1.0)            # 7 s: past the end; -1 s: before the start


def expected_index(t: float) -> int:
    return min(99, max(0, int(math.floor(t * 25 + 1e-6))))


def check_frame(fr: V.Frame, t: float, what: str) -> None:
    want = expected_index(t)
    try:
        shown = V.frame_number(fr.rgb)
    except ValueError:
        shown = None
    ends_ok = abs(fr.end - (want + 1) / 25) < 1e-6                 # the next frame's start, also for the last one
    expect(fr.index == want and shown == want and abs(fr.t - want / 25) < 1e-6 and ends_ok,
           f"{what}: t={t} gave index {fr.index}, picture {shown}, t {fr.t}-{fr.end}; expected {want}")


reader = V.FrameReader(mp4)
for t in TIMES:                                                 # in the order above: seeks back and forth
    check_frame(reader.frame_at(t, (320, 240)), t, "frame_at listed order")
rng = np.random.default_rng(3)
for t in rng.permutation(np.array(TIMES * 3)):
    check_frame(reader.frame_at(float(t), (160, 160)), float(t), "frame_at random order")
for i in range(100):                                            # in order: sequential decoding
    t = i / 25 + 0.013
    check_frame(reader.frame_at(t, (320, 240)), t, "frame_at in order")
again = reader.frame_at(1.0, (160, 120))
expect(reader.frame_at(1.01, (160, 120)) is again, "frame_at: the same frame and size isn't served from the cache")
sizes = {}
for box in ((160, 160), (1000, 1000), (100, 30), (321, 240), (64, 300), (7, 7)):
    h, w = reader.frame_at(2.0, box).rgb.shape[:2]
    sizes[f"{box[0]}x{box[1]}"] = f"{w}x{h}"
    fits = w <= box[0] and h <= box[1] and w <= 320 and h <= 240
    aspect = abs(w - h * 320 / 240) <= 1 or abs(h - w * 240 / 320) <= 1
    touches = w >= min(box[0], 320) - 1 or h >= min(box[1], 240) - 1
    expect(fits and aspect and touches, f"frame_at size for box {box}: {w}x{h}")
frame_full = reader.frame_at(2.0)
expect(frame_full.rgb.shape == (240, 320, 3) and frame_full.rgb.dtype == np.uint8 and frame_full.rgb.flags.c_contiguous,
       f"frame_at without size: {frame_full.rgb.shape}")
reader.close()
reader.close()

rotation = {}
for turn in (90, 180, 270):
    rp = V.make_test_video(H.TMP / f"turned{turn}.mp4", seconds=1.0, size=(320, 240), audio=False, rotation=turn)
    ri = V.probe(rp)
    rr = V.FrameReader(rp)
    fr = rr.frame_at(0.5, (160, 160))
    rr.close()
    try:
        shown = V.frame_number(fr.rgb)
    except ValueError:
        shown = None
    rotation[turn] = {"probe": [ri.rotation, ri.width, ri.height], "frame": list(fr.rgb.shape[:2]), "number": shown}
    expect(ri.rotation == turn and (ri.width, ri.height) == (320, 240) and fr.rgb.shape[:2] == (120, 160)
           and shown == 12, f"rotation {turn}: {rotation[turn]}")


# MPEG-TS/PS: a backward seek lands on the NEXT keyframe (frame 50 with 2 s between keyframes), so the reader steps
# back further; the first picture, the middle of the first GOP and after scrubbing back must all be right
mpeg = {}
for suffix, vcodec, acodec in ((".ts", "libx264", "aac"), (".mpg", "mpeg2video", "mp2")):
    mp = V.make_test_video(H.TMP / f"stream{suffix}", seconds=4.0, vcodec=vcodec, acodec=acodec)
    mr = V.FrameReader(mp)
    got, slowest = [], 0.0
    for t in (0.0, 0.5, 1.99, 3.5, 0.5, 1.99, 0.0, 2.5, 1.0):      # then back again from 3.5 s and 2.5 s
        t_call = time.perf_counter()
        fr = mr.frame_at(t, (160, 160))
        slowest = max(slowest, time.perf_counter() - t_call)
        got.append(fr.index)
        check_frame(fr, t, f"{suffix} frame_at")
    mr.close()
    mpeg[suffix] = {"frames": got, "slowest_ms": round(slowest * 1000, 1)}

# variable frame rate: frames last 20 ms and 60 ms in turn; Frame.end is when the next one starts
vfr = H.TMP / "vfr.mkv"
starts = np.concatenate([[0.0], np.cumsum([0.02 if i % 2 == 0 else 0.06 for i in range(59)])])
with av.open(str(vfr), "w") as vc:
    vst = vc.add_stream("libx264", rate=50, options={"preset": "veryfast"})
    vst.width, vst.height, vst.pix_fmt = 64, 48, "yuv420p"
    for i, s in enumerate(starts):
        vf = av.VideoFrame.from_ndarray(np.full((48, 64, 3), (i * 4) % 256, np.uint8), format="rgb24")
        vf.pts, vf.time_base = int(round(s * 50)), Fraction(1, 50)
        for packet in vst.encode(vf):
            vc.mux(packet)
    for packet in vst.encode(None):
        vc.mux(packet)
vr = V.FrameReader(vfr)
vfr_bad = []
for i in (0, 1, 2, 3, 30, 31, 57, 5, 4):
    for t in (starts[i], (starts[i] + (starts[i + 1] if i + 1 < len(starts) else starts[i] + 0.02)) / 2):
        fr = vr.frame_at(float(t))
        want_end = starts[i + 1] if i + 1 < len(starts) else None
        if abs(fr.t - starts[i]) > 1e-3 or (want_end is not None and abs(fr.end - want_end) > 1e-3) \
                or not fr.t <= t < fr.end:
            vfr_bad.append((round(float(t), 3), fr.t, fr.end))
vr.close()
expect(not vfr_bad, f"variable frame rate: frame start/end wrong at {vfr_bad}")

# a WebM recorded live (a browser's MediaRecorder): no duration and no index anywhere in the file
src = V.make_test_video(H.TMP / "src.webm", seconds=10.0, vcodec="libvpx-vp9", acodec="libopus")
live = H.TMP / "live.webm"
with av.open(str(src)) as i_c, av.open(str(live), "w", format="webm", options={"live": "1"}) as o_c:
    out_streams = {s.index: o_c.add_stream_from_template(s) for s in i_c.streams}
    for packet in i_c.demux():
        if packet.dts is not None:
            packet.stream = out_streams[packet.stream.index]
            o_c.mux(packet)
with av.open(str(live)) as lc:
    live_says = [lc.duration] + [s.duration for s in lc.streams]
live_info = V.probe(live)
live_x, live_fs = V.read_audio(live)
lr = V.FrameReader(live)
live_frame = lr.frame_at(8.0, (160, 160))
lr.close()
slack = 0 if live_x.base is None else len(live_x.base) - len(live_x)
webm_live = {"container_says": live_says, "duration_s": live_info.duration_s, "frames": live_info.frames,
             "sound_s": round(len(live_x) / live_fs, 3), "slack_samples": slack, "frame_at_8s": live_frame.index}
expect(all(v is None for v in live_says), f"live WebM isn't duration-less as meant: {live_says}")
expect(abs(live_info.duration_s - 10.0) <= 0.05 and live_info.frames == 250, f"live WebM probe: {webm_live}")
expect(abs(len(live_x) / live_fs - 10.0) <= 0.05 and slack <= live_fs, f"live WebM sound: {webm_live}")
expect(live_frame.index == 200 and V.frame_number(live_frame.rgb) == 200, f"live WebM frame: {webm_live}")
real_max = V.MAX_DECODED_BYTES
V.MAX_DECODED_BYTES = 1000
try:
    V.read_audio(live)
    live_guard = None
except V.VideoError as e:
    live_guard = str(e)
V.MAX_DECODED_BYTES = real_max
expect("too long" in (live_guard or ""), f"live WebM: the size guard didn't apply ({live_guard})")

big = V.make_test_video(H.TMP / "big.mp4", seconds=10.0, fps=30.0, size=(1280, 720))
reader = V.FrameReader(big)
reader.frame_at(0.0, (960, 540))
t_seq = time.perf_counter()
wrong = 0
for i in range(1, 300):
    wrong += reader.frame_at(i / 30 + 0.001, (960, 540)).index != i
seq_fps = 299 / (time.perf_counter() - t_seq)
expect(wrong == 0, f"720p sequential: {wrong} wrong frames")
expect(seq_fps >= 90, f"720p sequential decode {seq_fps:.0f} fps at 960x540, need 90")
seeks, wrong = [], 0
for t in rng.uniform(0, 10, 40):
    t0 = time.perf_counter()
    fr = reader.frame_at(float(t), (960, 540))
    seeks.append(time.perf_counter() - t0)
    want = min(299, int(math.floor(t * 30 + 1e-6)))
    wrong += fr.index != want or V.frame_number(fr.rgb) != want
reader.close()
seek_ms = H.median(seeks) * 1000
expect(wrong == 0, f"720p random seeks: {wrong} wrong frames")
expect(seek_ms < 150, f"720p random seek median {seek_ms:.0f} ms, need < 150")

# ---------------------------------------------------------------------------------------------- (e) FrameServer
server = V.FrameServer(big)
for i in range(50):
    server.request(i * 0.19, (480, 270))
t_wait = time.perf_counter()
while server.pending and time.perf_counter() - t_wait < 5:
    time.sleep(0.001)
settle_ms = (time.perf_counter() - t_wait) * 1000
last = server.latest()
expect(not server.pending and last is not None and last.index == int(49 * 0.19 * 30 + 1e-6)
       and last.rgb.shape == (270, 480, 3) and server.error is None,
       f"FrameServer: after 50 requests latest is {last and last.index} (pending {server.pending}, {server.error})")


def ticker(seconds: float, play: V.FrameServer | None = None) -> tuple[np.ndarray, set]:
    """A 1 ms loop on this thread (the GUI thread's stand-in), asking for the frame at the playhead each tick."""
    gaps, shown = [], set()
    start = prev = time.perf_counter()
    while (now := time.perf_counter()) - start < seconds:
        if play is not None:
            play.request(now - start, (960, 540))
            f = play.latest()
            if f is not None:
                shown.add(f.index)
        time.sleep(0.001)
        after = time.perf_counter()
        gaps.append(after - prev)
        prev = after
    return np.array(gaps) * 1000, shown


idle_gaps, _ = ticker(1.0)
play_gaps, shown = ticker(5.0, server)
gil = {"idle_max_ms": round(float(idle_gaps.max()), 2), "idle_p99_ms": round(H.pct(idle_gaps, 99), 2),
       "playing_max_ms": round(float(play_gaps.max()), 2), "playing_p99_ms": round(H.pct(play_gaps, 99), 2),
       "playing_median_ms": round(H.median(play_gaps), 2), "frames_shown_of_150": len(shown)}
expect(gil["playing_p99_ms"] < 10, f"FrameServer holds the interpreter: ticker p99 gap {gil['playing_p99_ms']} ms")
expect(len(shown) >= 135, f"FrameServer: only {len(shown)} of 150 frames shown in 5 s of real-time playing")
t_close = time.perf_counter()
server.close()
close_ms = (time.perf_counter() - t_close) * 1000
server.close()
server.request(1.0, (100, 100))                                 # after close: ignored, no error
expect(close_ms < 1000 and not any(t.name == THREAD for t in threading.enumerate()),
       f"FrameServer.close: {close_ms:.0f} ms, threads {[t.name for t in threading.enumerate()]}")

broken_server = V.FrameServer(mp4)                              # a decode failure: the error is just the reason
broken_server._reader.frame_at = lambda t, size: (_ for _ in ()).throw(OSError(5, "Input/output error"))
broken_server.request(1.0, (100, 100))
t_wait = time.perf_counter()
while broken_server.pending and time.perf_counter() - t_wait < 5:
    time.sleep(0.001)
server_error = broken_server.error
broken_server.close()
expect(server_error == "Input/output error", f"FrameServer.error: {server_error!r}")

# ---------------------------------------------------------------------------------------------- (f) errors
errors = {}


def error_of(fn, *args) -> str | None:
    try:
        fn(*args)
    except V.VideoError as e:
        return str(e)
    except Exception as e:                                      # anything else is a failure: report it
        return f"NOT A VideoError: {type(e).__name__}: {e}"
    return None


wav = H.TMP / "tone.wav"
sf.write(str(wav), ideal(48000, 48000).astype(np.float32), 48000, subtype="FLOAT")
junk = H.TMP / "junk.mp4"
junk.write_bytes(np.random.default_rng(5).integers(0, 256, 50000, dtype=np.uint8).tobytes())
silent = V.make_test_video(H.TMP / "silent.mp4", seconds=1.0, audio=False)
errors["wav_frames"] = error_of(V.FrameReader, wav)
errors["wav_server"] = error_of(V.FrameServer, wav)
errors["junk_probe"] = error_of(V.probe, junk)
errors["junk_read_audio"] = error_of(V.read_audio, junk)
errors["silent_read_audio"] = error_of(V.read_audio, silent)
for k, msg in errors.items():
    expect(msg is not None and not msg.startswith("NOT") and "Traceback" not in msg, f"errors {k}: {msg}")
expect("sound track" in (errors["silent_read_audio"] or ""), f"no-sound message: {errors['silent_read_audio']}")
decoded = []
real_decode, real_max = V._decode_audio, V.MAX_DECODED_BYTES
V._decode_audio = lambda *a, **k: decoded.append(1) or real_decode(*a, **k)
V.MAX_DECODED_BYTES = 1000
errors["too_long"] = error_of(V.read_audio, mp4)
V._decode_audio, V.MAX_DECODED_BYTES = real_decode, real_max
expect("too long" in (errors["too_long"] or "") and not decoded, f"size guard: {errors['too_long']} (decoded {decoded})")

# ---------------------------------------------------------------------------------------------- (g) audio_io
via_io, io_fs = audio_io.read_audio(mp4)
expect(io_fs == fs and np.array_equal(via_io, x), "audio_io.read_audio(.mp4) differs from video.read_audio")
m4a = V.make_test_video(H.TMP / "sound.m4a", video=False)
m4a_info = V.probe(m4a)
try:
    sf.read(str(m4a))
    sf_reads_m4a = True
except RuntimeError:
    sf_reads_m4a = False
m4a_x, m4a_fs = audio_io.read_audio(m4a)
expect(not m4a_info.has_video and m4a_fs == 48000 and m4a_x.shape[1] == 2
       and abs(dominant(m4a_x[int(0.1 * m4a_fs):int(1.9 * m4a_fs), 0], m4a_fs) - 1000) < 5
       and abs(lag_ms(m4a_x[:, 0].astype(np.float64), ideal(len(m4a_x), m4a_fs), m4a_fs, 0.2, 3.8)) <= 1.0,
       f"audio_io .m4a fallback: {m4a_x.shape} at {m4a_fs}")
wav_x, wav_fs = audio_io.read_audio(wav)
sf_x, sf_fs = sf.read(str(wav), dtype="float32", always_2d=True)
expect(wav_fs == sf_fs and np.array_equal(wav_x, sf_x), "audio_io.read_audio(.wav) changed")
expect("*.mp4" in audio_io.AUDIO_FILTER and "*.wav" in audio_io.AUDIO_FILTER and "*.m4a" in audio_io.AUDIO_FILTER,
       f"AUDIO_FILTER: {audio_io.AUDIO_FILTER}")


# ---------------------------------------------------------------------------------------------- (h) CLI
def run_cli(argv: list) -> tuple[int, dict]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(argv)
    return code, json.loads(out.getvalue())


cli_out = {}
for a, b, hz in (("0.2", "1.8", 1000.0), ("2.2", "3.8", 3000.0)):
    code, res = run_cli(["analyze", str(mp4), "--start", a, "--end", b])
    got = (res.get("strongest") or {}).get("freq_hz")
    vid = res.get("video") or {}
    cli_out[f"{a}-{b}"] = got
    expect(code == 0 and got is not None and abs(got - hz) < 0.02 * hz, f"cli analyze {a}-{b}: strongest {got}")
    expect(vid.get("width") == 320 and vid.get("height") == 240 and vid.get("fps") == 25.0,
           f"cli analyze: video {vid}")
code, res = run_cli(["analyze", str(H.TMP / "late.mp4"), "--start", "0.2", "--end", "0.45"])
expect(code == 0, f"cli analyze of the silent start of a late sound track failed: {res}")
code, broken = run_cli(["analyze", str(junk)])
expect(code == 1 and isinstance(broken.get("error"), str) and "junk.mp4" in broken["error"],
       f"cli analyze broken .mp4: {code} {broken}")
code, wav_res = run_cli(["analyze", str(wav)])
expect(code == 0 and "video" not in wav_res, "cli analyze of a WAV grew a video key")

H.report("video_engine", not failures, failures=failures, probe=probe_json,
         sound={"shape": list(x.shape), "dominant_hz": dom, "tone_level_dbfs": level_db}, sync=sync,
         frames={"sizes_for_boxes": sizes, "rotation": rotation, "mpeg_ts_ps": mpeg, "variable_rate_bad": vfr_bad,
                 "webm_live": webm_live, "pyav": av.__version__},
         server_error=server_error,
         speed_720p={"sequential_fps_at_960x540": round(seq_fps, 1), "random_seek_median_ms": round(seek_ms, 1),
                     "random_seek_max_ms": round(max(seeks) * 1000, 1)},
         server={"settle_after_50_requests_ms": round(settle_ms, 1), "close_ms": round(close_ms, 1), "gil_ticker": gil},
         errors=errors, m4a={"soundfile_reads_it": sf_reads_m4a, "codec": m4a_info.audio_codec},
         cli=cli_out, broken_cli=broken, runtime_s=round(time.perf_counter() - T0, 1))
