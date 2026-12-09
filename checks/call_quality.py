"""Call-quality compare (callquality.py, callquality_window.py, `audiolab compare`).

A 10 s speech-like synthetic sound (a harmonic stack with a wandering pitch and three moving formants,
syllable-like loudness, plus a little noise) goes through Opus 64/32/16 kbps and MP3 128 kbps. Asserts:
each achieved bitrate is within ±15 % of its target; the effective bandwidth grows with the Opus bitrate
(16 < 32 ≤ 64 kbps); a 44.1 kHz source (resampled for Opus) works too; a missing encoder is a plain error
asking for approval; the window builds offscreen with five canvases sharing one view and colour range (also
when opened from a recording window's selection); a too-long stretch's message, centred in the window, names no
command-line flags; a recording too short (or too long) to compare turns Compare off with the reason and opens no
window; a saved picture is named after the recording and its stretch in whole seconds;
a closed Call quality window frees its decoded audio; closing the recording window closes its Call quality
and steadied (Doppler) windows and stops the steadied one playing; a baseline set from the selection survives
a display change and a channel switch; the CLI `compare --png` run in-process returns JSON and writes the PNG
in the temp folder.
"""

import contextlib
import gc
import io
import json
import sys
import tempfile
import time
import types
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import numpy as np
import shiboken6

from audiolab import audio_io, callquality, cli
from audiolab.dsp import ABSOLUTE, ViewSettings
from audiolab.lab import LabError


def speechlike(seconds: float = 10.0, fs: int = 48000, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.31 * t) + 12 * np.sin(2 * np.pi * 2.3 * t)
    phi = 2 * np.pi * np.cumsum(f0) / fs
    formants = [(550 + 250 * np.sin(2 * np.pi * 0.7 * t), 90.0),
                (1500 + 600 * np.sin(2 * np.pi * 0.45 * t + 1), 120.0),
                (2700 + 300 * np.sin(2 * np.pi * 0.3 * t + 2), 180.0)]
    top = 0.46 * fs
    x = np.zeros_like(t)
    for k in range(1, int(top / 110) + 1):
        fk = k * f0
        gain = 0.05 + sum(1.0 / (1 + ((fk - fc) / bw) ** 2) for fc, bw in formants)
        x += gain / k * (fk < top) * np.sin(k * phi)
    x *= 0.25 + 0.75 * np.clip(1.5 * np.sin(2 * np.pi * 3.7 * t), 0, 1)       # syllables
    x = x / np.max(np.abs(x)) * 0.5 + 0.002 * rng.standard_normal(len(t))
    return x.astype(np.float32)


def wait_for(win, seconds: float = 120.0) -> None:
    end = time.monotonic() + seconds
    while win.busy and time.monotonic() < end:
        H.run_for(0.2)
    H.run_for(0.3)                          # the shared colour range follows on the next turn of the loop


t_start = time.perf_counter()
fails: list[str] = []
facts: dict = {}

# ---- engine ------------------------------------------------------------------------------------------
x = speechlike()
fs = 48000
result = callquality.compare(x, fs)
by = {v["label"]: v for v in result["versions"]}
facts["versions"] = {k: {f: v[f] for f in ("achieved_kbps", "bytes", "bandwidth_hz", "snr_db", "delay_ms")}
                     for k, v in by.items()}
facts["original_bandwidth_hz"] = result["original"]["bandwidth_hz"]
for v in result["versions"]:
    if abs(v["achieved_kbps"] - v["target_kbps"]) > 0.15 * v["target_kbps"]:
        fails.append(f"{v['label']}: achieved {v['achieved_kbps']} kbps")
    if len(v["audio"]) != len(x):
        fails.append(f"{v['label']}: decoded length {len(v['audio'])} != {len(x)}")
bw = {k: by[f"Opus {k} kbps"]["bandwidth_hz"] for k in (64, 32, 16)}
if not bw[16] < bw[32] <= bw[64]:
    fails.append(f"Opus bandwidths not 16 < 32 <= 64: {bw}")
if not all(v["snr_db"] is not None and v["snr_db"] > 0 for v in result["versions"]):
    fails.append("a version's sound-vs-error is not above 0 dB (not lined up?)")
json.dumps(callquality.public(result))      # JSON-ready without the audio

# a 44.1 kHz source: Opus needs 48 kHz (resampled there and back), MP3 takes 44.1 kHz as it is
x44 = speechlike(3.0, 44100, seed=3)
r44 = callquality.compare(x44, 44100)
facts["at_44k"] = {v["label"]: [v["achieved_kbps"], v["encoded_rate_hz"], v["bandwidth_hz"]] for v in r44["versions"]}
for v in r44["versions"]:
    if abs(v["achieved_kbps"] - v["target_kbps"]) > 0.15 * v["target_kbps"] or len(v["audio"]) != len(x44):
        fails.append(f"44.1 kHz {v['label']}: {v['achieved_kbps']} kbps, {len(v['audio'])} samples")

# a missing encoder: a plain error that asks for approval to install, nothing installed
real = callquality.sf.available_subtypes
callquality.sf.available_subtypes = lambda fmt=None: {} if fmt == "OGG" else real(fmt)
try:
    callquality.compare(x[:fs], fs)
    fails.append("missing Opus encoder did not raise")
except LabError as e:
    facts["missing_encoder_error"] = str(e)
    if "Opus" not in str(e) or "approval" not in str(e):
        fails.append(f"missing-encoder message unclear: {e}")
finally:
    callquality.sf.available_subtypes = real

# ---- window -------------------------------------------------------------------------------------------
H.patch()                                   # fake speakers (the steadied window plays below)
H.app()
from audiolab.callquality_window import CallQualityWindow  # noqa: E402

view = ViewSettings()
win = CallQualityWindow(x, fs, view, {"mode": ABSOLUTE, "range": "fit"}, "synthetic speech")
win.show()
wait_for(win)
canvases = win.panel.canvases
levels = [tuple(c.view.shown_levels) for c in canvases]
facts["window"] = {"canvases": len(canvases), "error": win.error, "levels": levels[:2],
                   "table_rows": win.panel.table.rowCount()}
if win.result is None or len(canvases) != 5 or any(c.store is None for c in canvases):
    fails.append(f"window did not draw five canvases (error: {win.error})")
if len(set(levels)) != 1 or any(c.analysis != view for c in canvases):
    fails.append(f"canvases don't share one view/colour range: {levels}")
if win.panel.table.rowCount() != 5:
    fails.append("results table doesn't have five rows")

# over 600 s: the window says what to do in its own terms (no command-line flags), centred where the pictures go
long = CallQualityWindow(np.full(601 * 1000, 0.1, np.float32), 1000, view, {"mode": ABSOLUTE}, "long")
wait_for(long, 10.0)
facts["too_long_message"] = long.state_text.text()
if (long.error is None or "600 s" not in long.state_text.text() or "--" in long.state_text.text()
        or long.pages.currentWidget() is long.panel or not long.close_btn.isVisibleTo(long)):
    fails.append(f"too-long message in the window: {long.state_text.text()!r}")
long.close()

# from a recording window: its selection (here 2-7 s) is what gets compared
wav = H.TMP / "speech.wav"
audio_io.write_wav(wav, x, fs)
from audiolab.recording_window import RecordingWindow  # noqa: E402

rec = RecordingWindow(wav, view, {"mode": ABSOLUTE})
rec.canvas.select(2.0, 7.0)
rec.call_quality()
sub = rec.call_quality_windows[-1]
wait_for(sub)
facts["from_recording"] = {"title": sub.windowTitle(), "seconds": None if sub.result is None else sub.result["seconds"]}
if sub.result is None or abs(sub.result["seconds"] - 5.0) > 0.01 or len(sub.panel.canvases) != 5:
    fails.append(f"recording window's selection compare failed: {facts['from_recording']} {sub.error}")
sub.save_picture()
saved = sorted(Path(H.paths.PICTURES).glob("*call quality.png"))
facts["saved_picture"] = [p.name for p in saved]
if len(saved) != 1 or not saved[0].name.endswith(" speech 2-7 s call quality.png"):
    fails.append(f"the saved picture isn't named after the recording and its stretch: {facts['saved_picture']}")

# too short or too long to compare: Compare is off, the page says why, and no window opens
refused = {}
for name, seconds, sr in (("short.wav", 0.3, fs), ("long.wav", 601.0, 1000)):
    path = H.TMP / name
    audio_io.write_wav(path, (0.1 * np.sin(2 * np.pi * 300 * np.arange(int(seconds * sr)) / sr)).astype(np.float32),
                       sr)
    other = RecordingWindow(path, view, {"mode": ABSOLUTE})
    opened_before = len(other.call_quality_windows)
    other.call_quality()
    refused[name] = {"compare_enabled": other.compare_btn.isEnabled(), "says": other.cq_span.text(),
                     "opened": len(other.call_quality_windows) > opened_before}
    other.close()
facts["refused"] = refused
if (any(r["compare_enabled"] or r["opened"] for r in refused.values())
        or "needs at least 0.5 s" not in refused["short.wav"]["says"]
        or "select 600 s or less" not in refused["long.wav"]["says"]):
    fails.append(f"a stretch Call quality can't compare still offers Compare: {refused}")

# a closed Call quality window lets go of its audio (about 0.5 GB for a 600 s comparison)
decoded = weakref.ref(sub.result["versions"][0]["audio"]) if sub.result is not None else lambda: None
sub.close()
del sub
H.run_for(0.3)
gc.collect()
facts["closed_window_audio_freed"] = decoded() is None
if decoded() is not None:
    fails.append("a closed Call quality window still holds its decoded audio")

# closing the recording window closes what was opened from it; the steadied window stops playing
rec.call_quality()
cq = rec.call_quality_windows[-1]
tempfile.tempdir = str(H.TMP)               # Open steadied writes its WAV to the temp folder
rec.doppler_card.dd = types.SimpleNamespace(audio=x, fs=fs)     # stands in for a De-Doppler result
steadied = rec.doppler_card.open_steadied()
steadied.toggle_play()
H.run_for(0.2)
was_playing = steadied.player.playing
rec.close()
H.run_for(0.5)
left = {"call_quality": shiboken6.isValid(cq) and cq.isVisible(),
        "steadied": shiboken6.isValid(steadied) and steadied.isVisible(),
        "steadied_playing": shiboken6.isValid(steadied) and steadied.player.playing}
facts["after_recording_closed"] = {"steadied_was_playing": was_playing, **left}
if not was_playing or any(left.values()):
    fails.append(f"windows opened from a closed recording window: {facts['after_recording_closed']}")
for w in (cq, steadied):
    if shiboken6.isValid(w):
        w.close()

# a baseline set from the selection holds over a display change and a channel switch
stereo = H.TMP / "speech stereo.wav"
audio_io.write_wav(stereo, np.stack([x, 0.5 * x], axis=1), fs)
two = RecordingWindow(stereo, view, {"mode": ABSOLUTE})
two.canvas.select(1.0, 3.0)
two.controls.baselineRequested.emit()
two.controls.set_range(ABSOLUTE, -110.0, -20.0)     # a display change (as dragging the colour bar)
two.channel.setCurrentIndex(1)
facts["baseline_after_channel_switch"] = [two.canvas.baseline, two.controls.base_text.text()]
if two.canvas.baseline != (1.0, 3.0) or "1.00" not in two.controls.base_text.text():
    fails.append(f"baseline lost on channel switch: {facts['baseline_after_channel_switch']}")
two.close()
H.run_for(0.2)

# ---- command line, in-process --------------------------------------------------------------------------
png = H.TMP / "call quality.png"
out = io.StringIO()
with contextlib.redirect_stdout(out):
    code = cli.main(["compare", str(wav), "--png", str(png)])
try:
    data = json.loads(out.getvalue())
except json.JSONDecodeError:
    data = {}
facts["cli"] = {"exit": code, "png": data.get("png"), "labels": [v["label"] for v in data.get("versions", [])],
                "error": data.get("error")}
if code != 0 or len(data.get("versions", [])) != 4 or not png.is_file() or Path(data["png"]) != png.resolve():
    fails.append(f"CLI compare failed: {facts['cli']}")
elif not Path(data["png"]).resolve().is_relative_to(H.TMP.resolve()):
    fails.append("CLI picture outside the temp folder")
facts["png_bytes"] = png.stat().st_size if png.is_file() else 0

facts["runtime_s"] = round(time.perf_counter() - t_start, 1)
H.report("call_quality", not fails, fails=fails, **facts)
