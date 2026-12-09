"""Tone finder: a clear tone is found at its pitch from 40 Hz up, mains hum included.

Synthetic audio only (2 s, 0.1-amplitude sines over 1e-4 white noise, at 44.1 and 48 kHz):
1. One sine at 40 Hz ... 15 kHz: ToneAnalyzer.strongest() is that sine (+-1 Hz) about 42 dB above its
   surroundings, and tones() finds it alone (no Hann side lobe ~44 Hz above it standing in for it).
2. Hum at 60 + 120 + 180 Hz: tones() finds all three.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import time

import numpy as np

from audiolab.dsp import ToneAnalyzer

RATES = (44100, 48000)
PITCHES = (40, 42, 45, 50, 55, 60, 80, 85, 90, 100, 440, 1000, 15000)
HUM = (60, 120, 180)


def signal(fs: int, freqs, seed: int) -> np.ndarray:
    t = np.arange(2 * fs) / fs
    rng = np.random.default_rng(seed)
    x = sum(0.1 * np.sin(2 * np.pi * f * t) for f in freqs) + 1e-4 * rng.standard_normal(len(t))
    return x.astype(np.float32)


def main() -> None:
    t_start = time.time()
    failures: list[str] = []
    found: dict[str, object] = {}
    for fs in RATES:
        ta = ToneAnalyzer(fs)
        for f0 in PITCHES:
            power = ta.mean_power(signal(fs, (f0,), seed=f0))
            s = ta.strongest(power)
            tones = ta.tones(power)
            found[f"{fs}/{f0}"] = None if s is None else [round(s.freq, 2), round(s.prominence_db, 1)]
            if s is None or abs(s.freq - f0) > 1 or s.prominence_db < 30:
                failures.append(f"{fs} Hz rate, {f0} Hz sine: strongest() gave "
                                f"{None if s is None else (round(s.freq, 1), round(s.prominence_db, 1))}")
            if [round(t.freq) for t in tones] != [f0]:
                failures.append(f"{fs} Hz rate, {f0} Hz sine: tones() gave {[round(t.freq, 1) for t in tones]}")
        tones = ta.tones(ta.mean_power(signal(fs, HUM, seed=1)))
        found[f"{fs}/hum"] = [round(t.freq, 1) for t in tones]
        missing = [f for f in HUM if not any(abs(t.freq - f) <= 1 for t in tones)]
        if missing:
            failures.append(f"{fs} Hz rate, hum {HUM}: tones() missed {missing} (gave {found[f'{fs}/hum']})")

    H.report("tone_finder", not failures, failures=failures, found=found,
             runtime_s=round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
