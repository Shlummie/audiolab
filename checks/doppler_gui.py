"""The recording window's Doppler card, offscreen, on a synthetic pass (440 Hz with harmonics, 55 km/h, 30 m):
Auto-detect + Fit shows a result and draws the tracked points and fitted curves on the picture; a box dragged
on the picture is followed; De-Doppler makes the line steady (its pitch spread drops), saves a new WAV without
overwriting (a folder that can't be made is said so, no exception) and opens the steadied sound in a new
recording window, whose temporary WAV goes when it closes. Auto-detect looks only in the selection; the closest
moment is drawn (dashed) and named; Fit turns into Stop while working, and Stop drops the work.
On a two-channel recording, switching channel while the card works drops that work's answer (the card shows
nothing for the new channel); a steadied line that can't be followed is said so, not 'nan Hz'. Plain noise
gives "No clear pass found" (no speed, no curves, never red). Without the sound model, the Sounds page offers
the download and nothing downloads until it's pressed; a failed download says so plainly with Try again."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import time
import urllib.error
import urllib.request

import numpy as np
from PySide6.QtCore import QPointF, Qt

from audiolab import audio_io, doppler, sounds, theme
from audiolab.dsp import ABSOLUTE, ViewSettings
from audiolab.recording_window import RecordingWindow

FS = 16000
KMH, DIST = 55.0, 30.0


def wait_for(card, timeout: float = 60.0) -> float:
    start = time.perf_counter()
    H.run_for(0.05)
    while card.busy and time.perf_counter() - start < timeout:
        H.run_for(0.1)
    return time.perf_counter() - start


class FakeDrag:
    """A finished left-button drag on the picker, in the view box's own coordinates."""

    def __init__(self, a: QPointF, b: QPointF):
        self.a, self.b = a, b

    def button(self):
        return Qt.MouseButton.LeftButton

    def accept(self):
        pass

    def ignore(self):
        pass

    def buttonDownPos(self):
        return self.a

    def pos(self):
        return self.b

    def isFinish(self):
        return True


start = time.perf_counter()
app = H.app()
v = KMH / 3.6
seconds = 24.0
closest = seconds / 2 - DIST / doppler.SPEED_OF_SOUND
x = doppler.simulate_pass(FS, seconds, 440.0, v, DIST, closest, harmonics=(1.0, 0.6, 0.4, 0.25), noise=0.01, seed=7)
wav = H.TMP / "car pass.wav"
audio_io.write_wav(wav, x, FS)

win = RecordingWindow(wav, ViewSettings(50, 8000), {"mode": ABSOLUTE})
win.resize(1600, 900)
win.show()
H.run_for(0.3)
card = win.doppler_card
facts: dict = {}

# Auto-detect, then Fit
card.auto_detect()
facts["auto_s"] = round(wait_for(card), 2)
facts["auto_points"] = int(len(card.points.data))
facts["auto_harmonics"] = card.track.harmonics if card.track is not None else None
card.fit_pass()
facts["fit_s"] = round(wait_for(card), 2)
fit = card.fit
text = card.result_text()
facts["result_has_mph"] = "mph" in text and "ft" in text
facts["speed_km_h"] = round(fit.speed_m_s * 3.6, 2) if fit else None
facts["distance_m"] = round(fit.distance_m, 2) if fit else None
facts["quality"] = fit.quality if fit else None
curves = [c for c in card.curves if c.getData()[0] is not None and len(c.getData()[0])]
facts["curves"] = len(curves)
on_picture = all(c.scene() is win.canvas.view.scene() for c in [card.points, *curves])
grid = win.canvas.view.grid
y_ok = bool(curves) and np.allclose(curves[0].getData()[1], grid.to_y(fit.curve(curves[0].getData()[0], 1)),
                                    equal_nan=True)
fit_ok = (fit is not None and abs(fit.speed_m_s / v - 1) <= 0.10 and abs(fit.distance_m / DIST - 1) <= 0.25
          and facts["auto_points"] > 100 and len(curves) >= 1 and on_picture and y_ok and facts["result_has_mph"])

# a new analysis (another frequency axis) keeps the overlay on the line
win.controls.scale.set_index((win.controls.scale.index() + 1) % 3)
win.controls.analysisChanged.emit()
H.run_for(0.2)
grid2 = win.canvas.view.grid
redrawn = bool(card.curves) and np.allclose(card.curves[0].getData()[1],
                                            grid2.to_y(fit.curve(card.curves[0].getData()[0], 1)), equal_nan=True)

# Select curve: drag a box around the 2nd harmonic (880 Hz ± the Doppler slide)
card.select_btn.setChecked(True)
picker = card.picker
vb = win.canvas.view.gram.vb
a = vb.mapFromView(QPointF(2.0, float(grid2.to_y(800.0))))
b = vb.mapFromView(QPointF(22.0, float(grid2.to_y(960.0))))
picker.mouseDragEvent(FakeDrag(a, b))
H.run_for(0.1)
facts["box"] = [round(float(q), 1) for q in card.box] if card.box else None
facts["box_s"] = round(wait_for(card), 2)
box_ok = (card.box is not None and abs(card.box[0] - 2.0) < 0.2 and abs(card.box[3] - 960.0) < 10
          and card.track is not None and 800 <= card.track.ridge_f.min() and card.track.ridge_f.max() <= 960
          and card.picker is None and not card.select_btn.isChecked())

# De-Doppler: steady lines, a saved WAV (never overwriting) and a new window
card.de_doppler()
facts["dedoppler_s"] = round(wait_for(card), 2)
dd = card.dd
facts["spread_before_hz"] = round(dd.spread_before_hz, 2) if dd else None
facts["spread_after_hz"] = round(dd.spread_after_hz, 2) if dd else None
facts["lines_hz"] = [line["hz"] for line in dd.lines] if dd else None
steady = (dd is not None and dd.spread_after_hz < 0.3 * dd.spread_before_hz
          and any(abs(line["hz"] - 880.0) < 3 for line in dd.lines) and "wander" in card.result_text())
saved = [card.save_wav(), card.save_wav()]
save_ok = (all(p is not None and p.exists() for p in saved) and saved[0] != saved[1]
           and all(p.parent.resolve() == Path(H.paths.RECORDINGS).resolve() for p in saved))
# Save WAV where the recordings folder can't be made (a file stands in its way): said in the toolbar, no exception
blocker = H.TMP / "not a folder"
blocker.write_text("x")
good_folder = H.paths.RECORDINGS
H.paths.RECORDINGS = blocker / "recordings"
try:
    failed_save = card.save_wav()
    save_fail_said = win.status.text()
except OSError as e:
    failed_save, save_fail_said = e, f"raised {e!r}"
finally:
    H.paths.RECORDINGS = good_folder
save_fail_ok = failed_save is None and save_fail_said.startswith("Couldn't save the steadied sound")
facts["save_fail"] = save_fail_said
other = card.open_steadied()
H.run_for(0.3)
opened = other is not None and abs(other.canvas.duration - len(dd.audio) / dd.fs) < 0.01
facts.update(redrawn=redrawn, box_ok=box_ok, steady=steady, save_ok=save_ok, opened=opened, fit_ok=fit_ok,
             save_fail_ok=save_fail_ok)

# Auto-detect in the selection (4-18 s), then Fit: the closest moment (about 12 s) is named and drawn dashed
win.canvas.select(4.0, 18.0)
auto_label = card.auto_btn.text()
card.auto_detect()
wait_for(card)
in_selection = card.track is not None and card.track.t.min() >= 3.9 and card.track.t.max() <= 18.1
card.fit_pass()
wait_for(card)
closest_ok = (card.fit is not None and card.closest.isVisible()
              and abs(card.closest.value() - card.fit.closest_heard_s) < 1e-6
              and abs(card.fit.closest_heard_s - seconds / 2) < 0.5
              and f"at {card.fit.closest_heard_s:.1f} s" in card.result_text())
# Fit is Stop while working; Stop drops the work and its answer
before_stop = card.track
card.auto_detect()
H.run_for(0.02)
stop_shown = card.busy and card.fit_btn.text() == "Stop" and card.fit_btn.isEnabled()
card.fit_btn.click()
stopped_now = not card.busy and card.fit_btn.text() == "Fit" and card.auto_btn.isEnabled()
H.run_for(max(1.0, 2 * facts["auto_s"]))
stop_ok = stop_shown and stopped_now and card.track is before_stop and not card.busy
facts.update(auto_label=auto_label, in_selection=in_selection, closest_ok=closest_ok, stop_ok=stop_ok)
win.canvas.select(0.0, seconds)
temp_wav = other.path if other is not None else None
if other is not None:
    other.close()
win.close()
H.run_for(0.2)
temp_gone = temp_wav is not None and not temp_wav.exists()
facts["temp_wav_gone"] = temp_gone

# Two channels: the pass above in channel 1, a noisy pass in channel 2 whose steadied line can't be followed
noisy = doppler.simulate_pass(FS, seconds, 440.0, 15.0, 30.0, 12.0, harmonics=(1.0, 0.5), noise=0.1, seed=2)
wav2 = H.TMP / "two channels.wav"
audio_io.write_wav(wav2, np.column_stack([x, noisy]), FS)
win2 = RecordingWindow(wav2, ViewSettings(50, 8000), {"mode": ABSOLUTE})
win2.resize(1600, 900)
win2.show()
H.run_for(0.3)
card2 = win2.doppler_card
card2.auto_detect()                     # still following channel 1's line when…
win2.channel.setCurrentIndex(1)         # …the channel changes
H.run_for(max(2.0, 3 * facts["auto_s"]))    # long enough for channel 1's job to finish
text2 = card2.result_text()
switch_ok = (card2.track is None and "No line yet" in text2 and not card2.busy and card2.auto_btn.isEnabled()
             and card2.fit_btn.isEnabled())
facts.update(switch_ok=switch_ok, after_switch=text2[:120])
card2.de_doppler()
wait_for(card2)
text2 = card2.result_text()
lost_ok = (card2.dd is not None and card2.dd.spread_after_hz is None and "nan" not in text2.lower()
           and "couldn't be followed" in text2)
facts.update(lost_line_ok=lost_ok, lost_line_spread_after=card2.dd.spread_after_hz if card2.dd else "no result")
win2.close()
H.run_for(0.2)

# Plain noise: Fit finds no pass, so no speed in bold (and never in red), no curves, "No clear pass" on Tools
noise = H.TMP / "just noise.wav"
audio_io.write_wav(noise, (0.01 * np.random.default_rng(3).standard_normal(FS * 12)).astype(np.float32), FS)
win3 = RecordingWindow(noise, ViewSettings(50, 8000), {"mode": ABSOLUTE})
win3.resize(1280, 720)
win3.show()
H.run_for(0.3)
card3 = win3.doppler_card
summaries: list[str] = []
card3.summaryChanged.connect(summaries.append)
card3.fit_pass()
wait_for(card3)
text3 = card3.result_text()
no_pass_ok = (card3.fit is not None and "No clear pass found" in text3 and "mph" not in text3
              and theme.BAD not in text3 and not card3.curves and not card3.closest.isVisible()
              and "best guess" in card3.result.toolTip() and summaries[-1:] == ["No clear pass"])
facts.update(no_pass_ok=no_pass_ok, noise_text=text3, noise_summary=summaries[-1:])
win3.close()
H.run_for(0.2)

# Without the sound model: the Sounds page offers the download; nothing downloads until it's pressed; a failed
# download (faked: no network is touched) says so plainly, the details in its tooltip, with Try again
calls: list[str] = []


def no_network(url, timeout=None):
    calls.append(url)
    raise urllib.error.URLError("[Errno 11001] getaddrinfo failed")


real_urlopen, real_file, real_loaded = urllib.request.urlopen, sounds.MODEL_FILE, sounds._loaded
real_shared = dict(sounds._shared)
urllib.request.urlopen, sounds.MODEL_FILE, sounds._loaded = no_network, H.TMP / "models" / "ced-mini.onnx", None
sounds._shared.clear()
try:
    win4 = RecordingWindow(wav, ViewSettings(50, 8000), {"mode": ABSOLUTE})
    win4.show()
    H.run_for(1.0)
    sc = win4.sounds_card
    offered = "one-time 11 MB download" in sc.list.text() and sc.download.isVisibleTo(sc) and not calls
    sc.download.click()
    end = time.perf_counter() + 30
    while "Couldn't download" not in sc.list.text() and time.perf_counter() < end:
        H.run_for(0.1)
    failed_ok = ("Check the internet connection" in sc.list.text() and "getaddrinfo" in sc.list.toolTip()
                 and "huggingface" not in sc.list.text() and sc.download.text() == "Try again"
                 and sc.download.isVisibleTo(sc) and len(calls) == 1)
    win4.close()
    H.run_for(0.2)
finally:
    urllib.request.urlopen, sounds.MODEL_FILE, sounds._loaded = real_urlopen, real_file, real_loaded
    sounds._shared.update(real_shared)
facts.update(model_offered=offered, model_failed_ok=failed_ok, downloads_tried=len(calls))
facts["seconds"] = round(time.perf_counter() - start, 1)
H.report("doppler_gui", fit_ok and redrawn and box_ok and steady and save_ok and opened and temp_gone
         and switch_ok and lost_ok and save_fail_ok and in_selection and closest_ok and stop_ok and no_pass_ok
         and offered and failed_ok, **facts)
