"""Spoofs and sound recognition: sounds are placed up to the very end, the Hearing chip clears without a mic,
learned rooms don't fold ultrasound into the audible band, pictures land where they should, and a too-narrow
pitch band says so.

Synthetic audio only; the sound model is never loaded (a fake recognizer whose first class follows loudness):
1. recognize(): a sound only in the last 0.7-0.85 s of a 2.9 s, 12.95 s or 30.9 s recording is placed in time,
   right up to the end; and for sounds up to 10 hours the windows leave no gaps between them.
2. LiveHearing (offscreen): the chip names a sound while the mic delivers, and clears once the mic is gone.
3. A room learned at 96 kHz whose sounds are a 1 kHz tone plus a 30 kHz one replays at 48 kHz with no 14-22
   kHz alias of the 30 kHz tone.
4. paint(): a picture's middle column sounds at the middle of the clip (1 s and 8 s), and a picture lit at its
   right edge is as loud as one lit at its left edge.
5. A Text spoof between 1000 and 1005 Hz is refused with a message (not a silent clip).
6. Save as (the Spoof generator page, offscreen): every format it offers lands in recordings/ as a file
   read_audio reads back as long as the spoof and as loud (lossy formats within 1 dB), and the status link names it.
Also: generate() puts the loudest 100 ms at the set level (-30 dB) for keys, airplane, text and learned.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import math
import time

import numpy as np

from audiolab import audio_io, paths, sounds, sounds_gui, spoof


class FakeModel(sounds.Recognizer):
    """Class L0 follows loudness (0.9 for anything above -40 dBFS RMS), L1 is never heard."""

    def __init__(self):
        self.labels, self.workers = ["L0", "L1"], 1

    def probabilities(self, y: np.ndarray) -> np.ndarray:
        rms = math.sqrt(float(np.mean(np.asarray(y, np.float64) ** 2))) if len(y) else 0.0
        return np.array([0.9 if rms > 0.01 else 0.0, 0.0])


def shape(key: str) -> spoof.Shape:
    return next(s for s in spoof.SHAPES if s.key == key)


def loudest_db(x: np.ndarray, fs: int) -> float:
    """generate()'s measure: the loudest 100 ms as a sine's peak, in dBFS."""
    n = int(spoof.LOUDEST_S * fs)
    energy = np.concatenate(([0.0], np.cumsum(np.asarray(x, np.float64) ** 2)))
    return 20 * math.log10(math.sqrt(2 * float(np.max(energy[n:] - energy[:-n])) / n))


def band_share(x: np.ndarray, fs: int, lo: float, hi: float) -> float:
    power = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return float(power[(f >= lo) & (f <= hi)].sum() / max(power.sum(), 1e-300))


def check_end_of_recording(failures: list[str], found: dict) -> None:
    model = FakeModel()
    for total, start in ((2.9, 2.2), (12.95, 12.1), (30.9, 30.1)):
        x = np.zeros(int(total * sounds.RATE), np.float32)
        a = int(start * sounds.RATE)
        x[a:] = 0.3 * np.sin(2 * np.pi * 440 * np.arange(len(x) - a) / sounds.RATE)
        heard = sounds.recognize(x, sounds.RATE, model)["heard"]
        when = heard[0]["when_s"] if heard else None
        found[f"{total} s, sound from {start} s"] = when
        if not when or when[-1][1] < total - 0.01 or when[-1][0] > start:
            failures.append(f"{total} s recording, sound at {start}-{total} s: placed at {when}")
    for minutes in (20, 200, 250, 600):
        win, step = sounds.windows(int(minutes * 60 * sounds.RATE))
        found[f"windows for {minutes} min (s)"] = [win / sounds.RATE, step / sounds.RATE]
        if step > win:
            failures.append(f"{minutes} min sound: a {win / sounds.RATE:g} s window every "
                            f"{step / sounds.RATE:g} s leaves gaps")


def check_hearing_chip(failures: list[str], found: dict) -> None:
    H.app()
    model = FakeModel()
    real = sounds.recognizer
    sounds.recognizer = lambda threads=0: model
    try:
        mic = [True]
        tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(int(sounds_gui.LIVE_S * H.FS)) / H.FS)
        hearing = sounds_gui.LiveHearing(lambda s: (tone, H.FS) if mic[0] else None)
        hearing.set_on(True)
        H.run_for(1.6)
        with_mic = hearing.chip()
        mic[0] = False
        H.run_for(2.2)
        without = hearing.chip()
        hearing.set_on(False)
    finally:
        sounds.recognizer = real
    found["chip with mic"], found["chip after the mic is gone"] = with_mic, without
    if "Hearing: L0" not in with_mic:
        failures.append(f"Hearing chip with a mic: {with_mic!r}")
    if without:
        failures.append(f"Hearing chip 2 s after the mic went away still shows {without!r}")


def check_learned_aliasing(failures: list[str], found: dict, levels: dict) -> None:
    fs_bank = 96000
    t = np.arange(int(0.2 * fs_bank)) / fs_bank
    burst = (0.1 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 30000 * t)) * np.hanning(len(t))
    bank = {"fs": fs_bank, "sounds": [burst.copy() for _ in range(4)],
            "room_power": np.zeros(spoof.ROOM_SIZE // 2 + 1), "room_rms": 0.0, "per_minute": 60.0}
    path = spoof.save_bank(bank, H.TMP / "ultrasound.npz")
    for vary in (0.0, 1.0):
        x = spoof.generate(shape("learned"), {"file": str(path), "per_minute": 120, "vary_st": vary,
                                              "background_db": -60, "seconds": 10}, fs=spoof.RATE, seed=3)
        alias = band_share(x, spoof.RATE, 14000, 22000)
        found[f"learned 96 kHz room, vary {vary}: share at 14-22 kHz"] = round(alias, 6)
        if alias > 1e-3:
            failures.append(f"learned 96 kHz room (1 kHz + 30 kHz sounds), vary {vary} st: "
                            f"{alias:.1%} of the clip is a 14-22 kHz alias")
        levels[f"learned vary {vary}"] = round(loudest_db(x, spoof.RATE), 3)


def check_paint(failures: list[str], found: dict) -> None:
    fs, lo, hi = spoof.RATE, 1000.0, 8000.0
    for seconds in (1.0, 8.0):
        w = int(seconds * fs) // spoof.PAINT_HOP + 1         # one column per slice, like _limit
        if w % 2 == 0:
            w += 1
        img = np.zeros((16, w))
        img[:, w // 2] = 1.0
        x = spoof.paint(img, fs, lo, hi, seconds, "Even", 40.0, np.random.default_rng(1))
        e = x.astype(np.float64) ** 2
        at = float(np.sum(np.arange(len(x)) * e) / np.sum(e)) / fs
        found[f"{seconds} s picture, middle column heard at (s)"] = round(at, 4)
        if abs(at - seconds / 2) > 0.5 * spoof.PAINT_HOP / fs:
            failures.append(f"{seconds} s picture: its middle column is heard at {at:.3f} s, not {seconds / 2:g} s")
        edges = {}
        for side, cols in (("left", [0, 1]), ("right", [w - 2, w - 1])):
            img = np.zeros((16, w))
            img[:, cols] = 1.0
            edges[side] = float(np.sum(spoof.paint(img, fs, lo, hi, seconds, "Even", 40.0,
                                                   np.random.default_rng(1)) ** 2))
        ratio = 10 * math.log10(max(edges["right"], 1e-300) / edges["left"])
        found[f"{seconds} s picture, right edge vs left edge (dB)"] = round(ratio, 2)
        if abs(ratio) > 1.5:
            failures.append(f"{seconds} s picture: lit right edge is {ratio:.1f} dB from a lit left edge")


def check_narrow_band(failures: list[str], found: dict) -> None:
    try:
        x = spoof.generate(shape("text"), {"low_hz": 1000, "high_hz": 1005}, seed=1)
        found["text at 1000-1005 Hz"] = f"made a clip, peak {float(np.max(np.abs(x))):g}"
        failures.append(f"text between 1000 and 1005 Hz gave a clip (peak {float(np.max(np.abs(x))):g}), "
                        f"no message")
    except ValueError as e:
        found["text at 1000-1005 Hz"] = str(e)
        if "too narrow" not in str(e):
            failures.append(f"text between 1000 and 1005 Hz: unexpected message {e}")
    try:                                    # the smallest width the message asks for always works
        spoof.generate(shape("text"), {"low_hz": 1000, "high_hz": 1012, "seconds": 1}, seed=1)
    except ValueError as e:
        failures.append(f"text between 1000 and 1012 Hz refused: {e}")


def check_levels(failures: list[str], levels: dict) -> None:
    for key in ("keys", "airplane", "text"):
        x = spoof.generate(shape(key), {"seconds": 10}, level_db=-30.0, seed=2)
        levels[key] = round(loudest_db(x, spoof.RATE), 3)
    for name, db in levels.items():
        if abs(db + 30.0) > 0.05:
            failures.append(f"{name}: loudest 100 ms at {db:.2f} dB, not -30 dB")


def check_save_formats(failures: list[str], found: dict) -> None:
    win = H.make_window()
    try:
        win.spoof_shape.setCurrentIndex(win.spoof_shape.findData("keys"))
        win.spoof_inputs["keys"]["seconds"].setValue(3.0)
        for name, ext in audio_io.SOUND_FORMATS:
            win.spoof_format.setCurrentIndex(win.spoof_format.findData(ext))
            before = set(paths.RECORDINGS.glob("*"))
            win.spoof_save_btn.click()
            t0 = time.time()
            while win.spoof_job is not None and time.time() - t0 < 30:
                H.run_for(0.05)
            new = sorted(p for p in set(paths.RECORDINGS.glob("*")) - before if p.is_file())   # (the monitor's folder)
            if len(new) != 1 or new[0].suffix != ext:
                failures.append(f"Save as {name}: new files in recordings/ are {[p.name for p in new]}")
                continue
            x, fs = audio_io.read_audio(new[0])
            seconds, level = len(x) / fs, loudest_db(x[:, 0], fs)
            found[f"saved as {name}"] = {"file": new[0].name, "kb": round(new[0].stat().st_size / 1024, 1),
                                         "seconds": round(seconds, 4), "loudest_db": round(level, 2)}
            lossless = ext in (".wav", ".flac", ".aiff")
            if abs(seconds - 3.0) > (0.001 if lossless else 0.1):
                failures.append(f"Save as {name}: {seconds:.3f} s long, not 3 s")
            if abs(level + 30.0) > (0.05 if lossless else 1.0):
                failures.append(f"Save as {name}: loudest 100 ms at {level:.2f} dB, not -30 dB")
            if new[0].name not in win.status_link.text():
                failures.append(f"Save as {name}: the status link doesn't name {new[0].name}")
    finally:
        win.close()


def main() -> None:
    t_start = time.time()
    failures: list[str] = []
    found: dict[str, object] = {}
    levels: dict[str, float] = {}
    check_end_of_recording(failures, found)
    check_hearing_chip(failures, found)
    check_learned_aliasing(failures, found, levels)
    check_paint(failures, found)
    check_narrow_band(failures, found)
    check_levels(failures, levels)
    check_save_formats(failures, found)
    H.report("spoof_sounds", not failures, failures=failures, found=found, levels_db=levels,
             runtime_s=round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
