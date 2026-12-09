"""Videos in the recording window (audiolab/video_panel.py, recording_window.py) through an offscreen live window.

Test videos come from video.make_test_video in the temp folder: every frame shows its own number as a pattern
that `video.frame_number` reads back from what the panel shows, and the sound track holds 1 kHz for 0-3 s,
then 3 kHz. Everything opens through the live window's Open recording path (`open_recording`).
1. Opening: a VideoPanel above the spectrogram, both sound channels, the Video line, frame 0 shown; the file is
   opened no more often than reading its sound plus starting its decoder do.
2. Stopped: dragging a selection edge shows that edge's frame (and follows it mid-drag); the readout still
   describes the selection's sound.
3. Playing on the fake speakers: each tick shows the frame asked for at the previous tick, the picture stays
   within a loose bound of the sound, frames never go backwards; Stop goes back to the selection start.
4. Cost: the panel's GUI-thread work per play tick (set_time + polls + paint) on a 1280x720 30 fps clip.
5. Closing mid-playback stops the sound and the decoder thread without asking for another frame or errors.
6. A WAV opens as before; a silent video and a corrupt .mp4 give a plain message and no window; a window that
   fails while being built (MemoryError analysing) leaves no decoder thread and the file unlocked.
7. A variable-frame-rate clip: the panel shows the frame whose span holds the time, not one average frame long.
8. Nothing is written into the repo's recordings/, pictures/ or settings.ini.
9. The selection and keys: a file with NaN/inf samples reads them as silence (the tone is found, the Tools page
   counts them); the selection can't go past the end (what's drawn is what's selected); a drag across the picture
   selects that stretch; the From/To boxes set it; Space on a focused checkbox ticks it and plays nothing, while
   Space on the picture plays.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import math
import threading
import time
import traceback

from fractions import Fraction

import av
import numpy as np
import soundfile as sf
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QMessageBox

from audiolab import recording_window as rw
from audiolab import video
from audiolab import video_panel as vp

T_START = time.perf_counter()
FPS = 25.0
THREAD = "audiolab-video-frames"            # FrameServer's decoder thread

failures: list[str] = []
facts: dict = {}


def need(ok, what: str) -> None:
    if not ok:
        failures.append(what)


def wait(cond, limit_s: float = 20.0) -> bool:
    t0 = time.perf_counter()
    while not cond() and time.perf_counter() - t0 < limit_s:
        H.run_for(0.02)
    return bool(cond())


repo = Path(__file__).resolve().parent.parent


def repo_files() -> dict:
    out = {}
    for name in ("recordings", "pictures"):
        d = repo / name
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    out[str(p)] = p.stat().st_mtime_ns
    ini = repo / "settings.ini"
    if ini.exists():
        out[str(ini)] = ini.stat().st_mtime_ns
    return out


# ---- what the user would see: errors, message boxes, and the panel's GUI-thread time -------------------------------
errors: list[str] = []
sys.excepthook = lambda *exc: errors.append("".join(traceback.format_exception(*exc)))
threading.excepthook = lambda a: errors.append(f"{a.thread.name if a.thread else '?'}: {a.exc_type.__name__}: "
                                               f"{a.exc_value}")
boxes: list[str] = []
QMessageBox.warning = lambda parent, title, text, *a, **k: boxes.append(text) or QMessageBox.StandardButton.Ok

BUCKETS: list[dict] = []        # per play tick: seconds the panel spent in set_time, polling and painting
TICK: list = [None]
# SYNC: per play tick, before it asks for the next frame: (playhead s, the time asked for at the previous tick or
# None, the Frame shown); recorded while KEEP_SYNC[0] is True
SYNC: list[tuple] = []
KEEP_SYNC = [False]
PREV: list = [None]
REQUESTS = [0]                  # FrameServer.request calls so far
OPENS = [0]                     # av.open calls so far (each opens the file)


def timed(name: str, fn):
    def wrapper(self, *args):
        t0 = time.perf_counter()
        try:
            return fn(self, *args)
        finally:
            if TICK[0] is not None:
                TICK[0][name] += time.perf_counter() - t0
    return wrapper


for _name, _attr in (("set_time", "set_time"), ("poll", "_poll"), ("paint", "paintEvent")):
    setattr(vp.VideoPanel, _attr, timed(_name, getattr(vp.VideoPanel, _attr)))
_play_tick = rw.RecordingWindow._play_tick
_request = video.FrameServer.request
_av_open = av.open


def play_tick(self) -> None:
    if self.video is not None:
        if TICK[0] is not None:
            BUCKETS.append(TICK[0])
        TICK[0] = {"set_time": 0.0, "poll": 0.0, "paint": 0.0}
        if KEEP_SYNC[0] and self.player.playing and self.video.frame is not None:
            SYNC.append((self.play_from + self.player.position_s, PREV[0], self.video.frame))
    _play_tick(self)
    if self.video is not None:
        PREV[0] = self.video.time if self.player.playing else None


def request(self, *args, **kwargs):
    REQUESTS[0] += 1
    return _request(self, *args, **kwargs)


def av_open(*args, **kwargs):
    OPENS[0] += 1
    return _av_open(*args, **kwargs)


rw.RecordingWindow._play_tick = play_tick
video.FrameServer.request = request
av.open = av_open


def settled(panel) -> bool:
    return panel.frame is not None and not panel.timer.isActive()


def shown(panel) -> int:
    """The frame number the panel's picture shows (read from the picture itself)."""
    wait(lambda: settled(panel), 10.0)
    H.run_for(0.03)
    return video.frame_number(panel.frame.rgb)


def video_threads() -> list:
    return [t for t in threading.enumerate() if t.name == THREAD and t.is_alive()]


def open_file(path: Path):
    n, boxes_before = len(win.recording_windows), len(boxes)
    win.open_recording(str(path))
    H.app().processEvents()
    return (win.recording_windows[-1] if len(win.recording_windows) > n else None), boxes[boxes_before:]


def make_vfr(path: Path, times) -> Path:
    """A silent variable-frame-rate H.264 clip: one flat grey frame starting at each of `times` (s)."""
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = 160, 96, "yuv420p"
        s.codec_context.time_base = Fraction(1, 1000)
        for i, t in enumerate(times):
            f = av.VideoFrame.from_ndarray(np.full((96, 160, 3), 40 * i, np.uint8), format="rgb24")
            f.pts, f.time_base = int(round(t * 1000)), Fraction(1, 1000)
            for packet in s.encode(f):
                c.mux(packet)
        for packet in s.encode(None):
            c.mux(packet)
    return path


before = repo_files()
clip = video.make_test_video(H.TMP / "clip.mp4", seconds=6.0, fps=FPS, size=(640, 360), channels=2,
                             tones=((0.0, 3.0, 1000.0), (3.0, 6.0, 3000.0)))
win = H.make_window()

# ---- 1. opening a video ----------------------------------------------------------------------------------------------
OPENS[0] = 0
video.read_audio(clip)
sound_opens = OPENS[0]
OPENS[0] = 0
video.FrameServer(clip).close()
decoder_opens = OPENS[0]
OPENS[0] = 0
rec, said = open_file(clip)
if rec is None or rec.video is None:
    H.report("video_gui", False, failures=[f"the video didn't open with a video panel (message: {said})"],
             errors=errors)
panel = rec.video
first = shown(panel)
window_opens = OPENS[0]
labels = [label.text() for label in rec.findChildren(QLabel)]
video_line = next((t for t in labels if t.startswith("Video:")), None)
facts["open"] = {"window": [rec.width(), rec.height()], "panel": [panel.width(), panel.height()],
                 "frame_px": list(panel.frame.rgb.shape[:2]), "channels": rec.channel.count(),
                 "video_line": video_line, "caption": panel.caption.text(), "first_frame": first,
                 "file_opens": {"window": window_opens, "read_audio": sound_opens, "decoder": decoder_opens}}
need(isinstance(panel, vp.VideoPanel) and panel.isVisible() and panel.height() > 150, "a video panel is shown")
need(rec.channel.count() == 2, "both sound channels are in the channel picker")
need(video_line is not None and video_line.startswith("Video: 640×360, 25 fps"), "the Tools page has the Video line")
need(first == 0, "frame 0 shows when the video opens")
need(panel.caption.text().startswith("0.00 s · frame 1 of"), "the caption names the frame on screen")
need(window_opens <= sound_opens + decoder_opens, "opening the window opens the file no more often than reading its "
     f"sound plus starting its decoder ({window_opens} > {sound_opens} + {decoder_opens})")

# ---- 2. stopped: the selection edge moved last -------------------------------------------------------------------
region = rec.canvas.view.region
scrub = []


def drag(line: int, t: float, finish: bool = True) -> int:
    region.lines[line].setValue(t)
    if finish:
        region.lineMoveFinished()
    got = shown(panel)
    scrub.append({"edge": ("start", "end")[line], "t": t, "finished": finish, "frame": got})
    return got


for t in (2.5, 5.9, 0.0):
    need(abs(drag(0, t) - round(t * FPS)) <= 1, f"moving the selection start to {t} s shows frame {round(t * FPS)}")
for t in (4.0, 1.0):
    need(abs(drag(1, t) - round(t * FPS)) <= 1, f"moving the selection end to {t} s shows frame {round(t * FPS)}")
mid = [drag(0, t, finish=False) for t in (0.3, 0.6, 0.9)]
region.lineMoveFinished()
need(all(abs(f - round(t * FPS)) <= 1 for f, t in zip(mid, (0.3, 0.6, 0.9))), "the video follows an edge mid-drag")
facts["scrub"] = scrub

tones = {}
for (a, b), hz in (((0.5, 2.5), 1000.0), ((3.5, 5.5), 3000.0)):
    region.setRegion((a, b))
    frame = shown(panel)
    big = rec.canvas.readout.big.text()
    try:
        found = float(big.replace(",", "").split()[0])
    except (IndexError, ValueError):
        found = float("nan")
    tones[f"{a}-{b}"] = {"readout": big, "frame": frame, "selected": list(rec.canvas.sel)}
    need(abs(found - hz) <= 0.03 * hz, f"the readout finds {hz:g} Hz in {a}-{b} s (it says {big})")
    need(abs(frame - round(a * FPS)) <= 1, f"selecting {a}-{b} s shows the start's frame")
facts["selection_readout"] = tones

# ---- 3. playing ------------------------------------------------------------------------------------------------------
region.setRegion((0.5, 5.5))
start_frame = shown(panel)
SYNC.clear()
PREV[0] = None
KEEP_SYNC[0] = True
rec.toggle_play()
need(rec.player.playing, "Play selection plays")
H.run_for(4.0)
playing_before_stop = rec.player.playing
rec.toggle_play()                                   # Stop
KEEP_SYNC[0] = False
TICK[0] = None
after_stop = shown(panel)
interval = rec.timer.interval() / 1000
numbers, match, errs, seen = [], [], [], {}
for playhead, prev, frame in SYNC:
    if id(frame) not in seen:
        seen[id(frame)] = video.frame_number(frame.rgb)
    n = seen[id(frame)]
    numbers.append(n)
    if prev is not None:                            # the frame asked for at the previous tick is up
        match.append(abs(n - math.floor(prev * FPS + 1e-9)) <= 1)
    errs.append(playhead - n / FPS)                 # the sound now minus the shown frame's start
errs = np.array(errs)
matched = float(np.mean(match)) if match else 0.0
ahead, loose = interval / 2, 1 / FPS + interval + 0.02     # the window asks half a tick ahead of the playhead
backwards = sum(1 for x, y in zip(numbers, numbers[1:]) if y < x)
facts["play"] = {"ticks": len(numbers), "frames_shown": len(set(numbers)),
                 "previous_request_shown": round(matched, 3),
                 "playhead_minus_frame_ms": {"min": round(float(errs.min()) * 1000, 1) if len(errs) else None,
                                             "median": round(H.median(errs) * 1000, 1),
                                             "p95": round(H.pct(errs, 95) * 1000, 1),
                                             "max": round(float(errs.max()) * 1000, 1) if len(errs) else None,
                                             "bound": [round(-ahead * 1000, 1), round(loose * 1000, 1)]},
                 "backwards_steps": backwards, "start_frame": start_frame, "after_stop": after_stop}
need(playing_before_stop and len(numbers) > 60, "it played for 4 s with a frame at every tick")
need(matched >= 0.95, f"each tick shows the frame asked for at the previous tick (+-1) at >= 95 % of ticks "
     f"({matched:.0%})")
need(len(errs) and errs.min() >= -ahead - 1e-9 and errs.max() <= loose + 1e-9,
     f"the picture is at most half a tick ahead of the sound and at most {loose * 1000:.0f} ms behind it")
need(backwards == 0, "frame numbers never go backwards while playing")
need(not rec.player.playing and abs(after_stop - round(0.5 * FPS)) <= 1, "Stop goes back to the selection start")

# ---- 5. closing mid-playback ------------------------------------------------------------------------------------
rec.toggle_play()
H.run_for(0.5)
stream = H.STREAMS[-1]
threads_open = len(video_threads())
playing = rec.player.playing and stream.active
n_errors = len(errors)
asked = REQUESTS[0]
t0 = time.perf_counter()
rec.close()
close_ms = (time.perf_counter() - t0) * 1000
H.run_for(0.5)
facts["close_mid_play"] = {"was_playing": playing, "video_threads_before": threads_open,
                           "video_threads_after": len(video_threads()), "stream_active": stream.active,
                           "frames_asked_while_closing": REQUESTS[0] - asked, "close_ms": round(close_ms, 1)}
need(playing and threads_open == 1, "playing, with one video decoder thread")
need(not stream.active, "closing the window stops the sound")
need(not video_threads(), "closing the window ends the video decoder thread")
need(REQUESTS[0] == asked, "closing asks the decoder for no more frames (no seek before the thread stops)")
need(len(errors) == n_errors, "closing mid-playback raises no error")
need(not win.recording_windows, "the closed window is gone")

# ---- 4. cost on a 1280x720 30 fps clip -------------------------------------------------------------------------------
hd = video.make_test_video(H.TMP / "hd.mp4", seconds=5.0, fps=30.0, size=(1280, 720), channels=2,
                           tones=((0.0, 5.0, 1000.0),))
rec, said = open_file(hd)
need(rec is not None and rec.video is not None, f"the 1280x720 clip opens ({said})")
if rec is not None and rec.video is not None:
    shown(rec.video)
    H.run_for(1.0)
    BUCKETS.clear()
    rec.toggle_play()
    H.run_for(4.0)
    rec.toggle_play()
    TICK[0] = None
    ticks = BUCKETS[1:]
    total = np.array([sum(b.values()) for b in ticks]) * 1000
    parts = {k: np.array([b[k] for b in ticks]) * 1000 for k in ("set_time", "poll", "paint")}
    facts["cost_720p_ms_per_tick"] = {
        "ticks": len(ticks), "median": round(H.median(total), 3), "p95": round(H.pct(total, 95), 3),
        "max": round(float(total.max()), 3) if len(total) else None,
        **{f"{k}_median": round(H.median(v), 3) for k, v in parts.items()},
        **{f"{k}_p95": round(H.pct(v, 95), 3) for k, v in parts.items()},
        "panel": [rec.video.width(), rec.video.height()], "frame_px": list(rec.video.frame.rgb.shape[:2])}
    need(len(ticks) > 60, "the 720p clip played with a tick every ~30 ms")
    need(H.median(total) < 1.5 and H.pct(total, 95) < 3.0,
         "the panel costs < 1.5 ms (median) and < 3 ms (p95) per tick")
    rec.close()
    H.run_for(0.3)

# ---- 6. a WAV as before; a silent video and a corrupt file refused ------------------------------------------------
t = np.arange(int(3.0 * H.FS)) / H.FS
wav = H.TMP / "tone.wav"
sf.write(str(wav), (0.1 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32), H.FS)
rec, said = open_file(wav)
labels = [label.text() for label in rec.findChildren(QLabel)] if rec is not None else []
facts["wav"] = {"opened": rec is not None, "window": [rec.width(), rec.height()] if rec else None,
                "message": said}
need(rec is not None and rec.video is None and not rec.findChildren(vp.VideoPanel), "a WAV opens without a video panel")
avail = rec.screen().availableGeometry() if rec is not None else None
want = (min(1320, int(0.9 * avail.width())), min(820, int(0.9 * avail.height()))) if avail is not None else None
facts["wav"]["screen"] = [avail.width(), avail.height()] if avail is not None else None
need(rec is not None and rec.centralWidget().widget(0) is rec.canvas and rec.centralWidget().widget(1) is rec.inspector
     and rec.height() == max(want[1], rec.minimumSizeHint().height())
     and rec.width() == max(want[0], rec.minimumSizeHint().width())
     and not any(x.startswith("Video:") for x in labels),
     "a WAV's window looks as before (1320x820, at most 90 % of the screen, or its minimum size; the spectrogram "
     "left of the inspector)")
if rec is not None:
    rec.close()
    H.run_for(0.2)

silent = video.make_test_video(H.TMP / "silent.mp4", seconds=2.0, audio=False)
corrupt = H.TMP / "corrupt.mp4"
corrupt.write_bytes(clip.read_bytes()[:3000])
refused = {}
for path, want in ((silent, "has no sound track"), (corrupt, "isn't a video or sound file")):
    rec, said = open_file(path)
    refused[path.name] = {"window": rec is not None, "message": said}
    need(rec is None and len(said) == 1 and said[0].startswith(path.name) and said[0].count(path.name) == 1
         and want in said[0] and len(said[0]) > len(path.name) + 5 and "Traceback" not in said[0],
         f"{path.name}: a plain message, naming the file once, and no window")
    if rec is not None:
        rec.close()
facts["refused"] = refused
H.run_for(0.3)

# a window failing while it's built (here: no memory to analyse a long sound track) must not leave the video's
# decoder running with the file locked
failing = H.TMP / "fails.mp4"
failing.write_bytes(clip.read_bytes())
_analyse = rw.analyse_recording


def no_memory(*args, **kwargs):
    raise MemoryError("not enough memory to analyse this sound track")


rw.analyse_recording = no_memory
try:
    rec, said = open_file(failing)
finally:
    rw.analyse_recording = _analyse
H.run_for(0.3)
try:
    failing.rename(failing.with_name("renamed.mp4"))
    renamed = True
except OSError as e:
    renamed = str(e)
facts["failed_build"] = {"window": rec is not None, "message": said, "video_threads": len(video_threads()),
                         "renamed": renamed}
lingering = [w for w in H.app().topLevelWidgets() if isinstance(w, rw.RecordingWindow)]
need(rec is None and len(said) == 1 and not lingering,
     "a window that fails while being built shows a message, and no window (not even a hidden half-built one)")
need(not video_threads(), "a window that fails while being built leaves no video decoder thread")
need(renamed is True, "a window that fails while being built leaves the file unlocked (it can be renamed)")

# ---- 7. a variable-frame-rate clip ------------------------------------------------------------------------------
vfr = make_vfr(H.TMP / "vfr.mp4", (0.0, 0.05, 0.6, 0.65, 1.2))
lone = vp.VideoPanel(vfr)
lone.resize(400, 300)
lone.show()
spans = []
for t, start in ((0.0, 0.0), (0.1, 0.05), (0.62, 0.6), (0.7, 0.65), (1.0, 0.65)):
    lone.set_time(t)
    wait(lambda: settled(lone), 10.0)
    H.run_for(0.03)
    spans.append({"t": t, "want": start, "shown": round(lone.frame.t, 3) if lone.frame is not None else None})
lone.close()
facts["vfr"] = {"avg_fps": lone.info.fps, "shown": spans}
need(all(s["shown"] is not None and abs(s["shown"] - s["want"]) < 1e-3 for s in spans),
     "a variable-frame-rate clip shows the frame whose span holds the time")

# ---- 9. the selection and keys -------------------------------------------------------------------------------
y = (0.1 * np.sin(2 * np.pi * 1000 * np.arange(5 * H.FS) / H.FS)).astype(np.float32)
y[H.FS:H.FS + 4800] = np.nan
y[3 * H.FS:3 * H.FS + 100] = np.inf
nans = H.TMP / "with nans.wav"
sf.write(str(nans), y, H.FS, subtype="FLOAT")
rec, said = open_file(nans)
labels = [label.text() for label in rec.findChildren(QLabel)] if rec is not None else []
facts["non_finite"] = {"message": said, "readout": rec.canvas.readout.big.text() if rec else None,
                       "line": next((t for t in labels if "weren't numbers" in t), None)}
need(rec is not None and bool(np.isfinite(rec.canvas.x).all()) and rec.canvas.readout.big.text() == "1,000 Hz"
     and facts["non_finite"]["line"] == "4,900 samples weren't numbers and are read as silence",
     "NaN/inf samples read as silence: the tone is found and the Tools page counts them")
if rec is not None:
    rec.close()
    H.run_for(0.2)


def at(rec, t: float):
    """The picture's viewport point at t seconds, half-way up."""
    vb = rec.canvas.view.gram.vb
    (_x0, _x1), (y0, y1) = vb.viewRange()
    return rec.canvas.view.mapFromScene(vb.mapViewToScene(QPointF(t, (y0 + y1) / 2)))


def drag_across(rec, t0: float, t1: float) -> None:
    vp = rec.canvas.view.viewport()
    a, b = at(rec, t0), at(rec, t1)
    QTest.mouseMove(vp, a)
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
    for k in range(1, 11):
        QTest.mouseMove(vp, a + (b - a) * (k / 10))
        H.run_for(0.02)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b)
    H.run_for(0.3)


def close(a, b, tol: float = 1e-6) -> bool:
    return all(abs(p - q) <= tol for p, q in zip(a, b))


rec, said = open_file(clip)
keys = {}
if rec is not None:
    rec.resize(1280, 720)
    rec.show()
    shown(rec.video)
    region = rec.canvas.view.region
    region.setRegion((1.5, 9.0))                    # past the end of the 6 s clip
    H.run_for(0.2)
    keys["past_end"] = {"sel": list(rec.canvas.sel), "drawn": list(region.getRegion())}
    need(close(rec.canvas.sel, (1.5, 6.0)) and close(region.getRegion(), rec.canvas.sel),
         "a selection dragged past the end stops at the end, and what's drawn is what's selected")
    rec.select_all()
    drag_across(rec, 1.0, 3.0)
    keys["drag"] = list(rec.canvas.sel)
    need(close(rec.canvas.sel, (1.0, 3.0), 0.1), "a drag across the picture from 1 s to 3 s selects 1-3 s")
    rec.sel_from.setValue(2.0)
    rec.sel_to.setValue(4.5)
    keys["boxes"] = {"sel": list(rec.canvas.sel), "drawn": list(region.getRegion())}
    need(close(rec.canvas.sel, (2.0, 4.5)) and close(region.getRegion(), (2.0, 4.5)),
         "the From/To boxes set the selection (and what's drawn)")
    rec.activateWindow()
    QTest.qWaitForWindowActive(rec, 2000)
    rec.inspector.show_page("sounds")
    H.run_for(0.2)
    box = rec.sounds_card.on_picture
    ticked = box.isChecked()
    box.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(box, Qt.Key.Key_Space)
    H.run_for(0.3)
    keys["space_on_checkbox"] = {"active": rec.isActiveWindow(), "toggled": box.isChecked() != ticked,
                                 "playing": rec.player.playing}
    need(box.isChecked() != ticked and not rec.player.playing,
         "Space on a focused checkbox ticks it and plays nothing")
    if rec.player.playing:
        rec.toggle_play()
    rec.canvas.view.setFocus(Qt.FocusReason.MouseFocusReason)
    QTest.keyClick(rec.canvas.view, Qt.Key.Key_Space)
    H.run_for(0.3)
    keys["space_on_picture"] = rec.player.playing
    need(rec.player.playing, "Space on the picture plays the selection")
    if rec.player.playing:
        rec.toggle_play()
    rec.close()
    H.run_for(0.3)
facts["selection_and_keys"] = keys

# ---- 8. nothing written into the repo ---------------------------------------------------------------------------
need(repo_files() == before, "nothing written to the repo's recordings/, pictures/ or settings.ini")
need(not errors, "no errors")
facts["errors"] = errors
facts["runtime_s"] = round(time.perf_counter() - T_START, 1)
H.report("video_gui", not failures, failures=failures, **facts)
