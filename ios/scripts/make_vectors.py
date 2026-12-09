"""Test vectors for AudioLabCore, computed by the desktop engine (audiolab/chat.py, dsp.py, theme.py, audio_io.py).

Run from the worktree root with the desktop's Python (numpy, soundfile not needed):
    PYTHONPATH=. <venv>/python.exe ios/scripts/make_vectors.py

Writes (all small; about 2 MB in total):
- ios/Packages/AudioLabCore/Tests/ChatCoreTests/Vectors/manifest.json + *.wav (16-bit mono):
  encode references (strided samples, the start and a stretch in the middle, float32 base64) and Python-made
  recordings (clean, noise at threshold + 6 dB, a clock offset, two lanes at once, far mode) with what Python's
  chat.decode finds in them.
- ios/Packages/AudioLabCore/Tests/DSPCoreTests/Vectors/dsp.json: spectrum columns (dB/Hz), strongest tones, note
  names, frequency-axis positions, the colour map and the tone player's samples.
- ios/Packages/AudioLabCore/Sources/DSPCore/ColourMap.swift (generated from theme.cmrmap(256)).
Deterministic: fixed seeds, so re-running gives the same files.
"""

from __future__ import annotations

import base64
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from audiolab import chat as C  # noqa: E402
from audiolab import dsp, theme  # noqa: E402
from audiolab.audio_io import TonePlayer  # noqa: E402

PKG = ROOT / "ios" / "Packages" / "AudioLabCore"
CHAT_DIR = PKG / "Tests" / "ChatCoreTests" / "Vectors"
DSP_DIR = PKG / "Tests" / "DSPCoreTests" / "Vectors"

# the encode cases Swift must match sample by sample (crosscheck.py compares every sample)
ENCODE_CASES = [
    {"text": "hello", "lanes": 2, "lane": 1, "mode": "fast", "fs": 48000, "level_db": -30.0},
    {"text": "Hi there! \U0001F44B", "lanes": 4, "lane": 3, "mode": "fast", "fs": 44100, "level_db": -20.0},
    {"text": "hi", "lanes": 2, "lane": 2, "mode": "far", "fs": 48000, "level_db": -30.0},
    {"text": "ok", "lanes": 8, "lane": 8, "mode": "fast", "fs": 48000, "level_db": -40.0},
    {"text": "x" * 64, "lanes": 4, "lane": 4, "mode": "fast", "fs": 48000, "level_db": -10.0},
    {"text": "\u00e9", "lanes": 4, "lane": 2, "mode": "far", "fs": 96000, "level_db": -30.0},
]


def b64(x) -> str:
    return base64.b64encode(np.asarray(x, "<f4").tobytes()).decode("ascii")


# ------------------------------------------------------- helpers copied from checks/chat.py (in-lane SNR, clock)

def lane_power(x, fs, band, seconds):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    sel = (f >= band[0]) & (f <= band[1])
    return 2 * float(np.sum(np.abs(spec[sel]) ** 2)) / len(x) / (seconds * fs)


def with_noise(sig, fs, plan, lane, seconds, snr_db, rng, lead=0.4, tail=0.4):
    """sig placed after `lead` s, white noise giving that in-lane SNR."""
    p = lane_power(sig, fs, plan.lane_band(lane), seconds)
    sigma = math.sqrt(p / 10 ** (snr_db / 10) * (fs / 2) / plan.chirp_hz)
    x = np.zeros(int(lead * fs) + len(sig) + int(tail * fs))
    x[int(lead * fs):int(lead * fs) + len(sig)] = sig
    return x + sigma * rng.standard_normal(len(x))


def time_scale(x, fs, eps, f0=19_000.0):
    """y(t) = x((1 + eps) t) for a signal near f0 (clock offset, constant Doppler)."""
    n = len(x)
    spec = np.fft.fft(x)
    spec[n // 2 + 1:] = 0
    spec[1:n // 2] *= 2
    z = np.fft.ifft(spec) * np.exp(-2j * np.pi * f0 * np.arange(n) / fs)
    p = np.arange(int(n / (1 + eps)) - 3) * (1 + eps)
    i = np.floor(p).astype(np.int64)
    mu = p - i
    zb = (z[np.clip(i - 1, 0, n - 1)] * (-mu * (mu - 1) * (mu - 2) / 6) + z[i] * ((mu + 1) * (mu - 1) * (mu - 2) / 2)
          + z[np.clip(i + 1, 0, n - 1)] * (-(mu + 1) * mu * (mu - 2) / 2)
          + z[np.clip(i + 2, 0, n - 1)] * ((mu + 1) * mu * (mu - 1) / 6))
    return np.real(zb * np.exp(2j * np.pi * f0 * p / fs))


def pad(x, fs, lead=0.1, tail=0.1):
    return np.concatenate([np.zeros(int(lead * fs)), np.asarray(x, float), np.zeros(int(tail * fs))])


def write_wav(path: Path, x: np.ndarray, fs: int) -> np.ndarray:
    """16-bit mono; returns the samples as read back (what both sides decode)."""
    q = np.clip(np.round(np.asarray(x) * 32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(q.tobytes())
    return q.astype(np.float64) / 32768


def msg_json(m: C.Message) -> dict:
    return {"text": m.text, "lanes": m.lanes, "lane": m.lane, "mode": m.mode, "start_s": m.start_s,
            "end_s": m.end_s, "snr_db": m.snr_db, "spare_db": m.spare_db, "freq_offset_hz": m.freq_offset_hz}


# ------------------------------------------------------------------------------------------------ chat vectors

def encode_refs() -> list[dict]:
    out = []
    for case in ENCODE_CASES:
        plan = C.Plan(case["lanes"])
        x = C.encode(case["text"], plan, case["lane"], case["fs"], mode=case["mode"], level_db=case["level_db"])
        stride = max(1, len(x) // 1500)
        mid = len(x) // 2
        out.append({**case, "count": len(x), "stride": stride, "strided": b64(x[::stride]),
                    "head": b64(x[:1500]), "mid_start": mid, "mid": b64(x[mid:mid + 800])})
    return out


def decode_vectors() -> list[dict]:
    rng = np.random.default_rng(20261105)
    out = []

    def add(name, x, fs, plan, note, texts):
        y = write_wav(CHAT_DIR / name, x, fs)
        got = C.decode(y, fs, plan)
        assert sorted(m.text for m in got) == sorted(texts), (name, [m.to_json() for m in got])
        out.append({"file": name, "fs": fs, "lanes": plan.lanes, "note": note,
                    "expect": [msg_json(m) for m in got]})

    plan2 = C.Plan(2)
    sig = C.encode("hello", plan2, 1, 48000)
    add("clean_2lanes_fast.wav", pad(sig, 48000), 48000, plan2, "clean, 2 lanes, lane 1, fast", ["hello"])

    snr = plan2.threshold_db("fast") + 6
    sig = C.encode("noisy", plan2, 2, 48000).astype(np.float64)
    x = with_noise(sig, 48000, plan2, 2, plan2.seconds("noisy", "fast"), snr, rng, lead=0.1, tail=0.1)
    add("noise_thr6_2lanes_fast.wav", x, 48000, plan2, f"white noise at {snr:.1f} dB in-lane SNR (threshold + 6)",
        ["noisy"])

    eps = 250e-6
    sig = C.encode("clock", plan2, 2, 48000).astype(np.float64)
    x = time_scale(pad(sig, 48000), 48000, eps)
    x = x + 1e-4 * rng.standard_normal(len(x))
    add("clock_250ppm_2lanes_fast.wav", x, 48000, plan2, "sender's clock 250 ppm slow (x((1+eps)t)), light noise",
        ["clock"])

    plan4 = C.Plan(4)
    a = C.encode("one", plan4, 1, 48000)
    b = C.encode("3", plan4, 3, 48000, level_db=-36.0)
    mix = np.zeros(max(len(a), len(b) + 9600))
    mix[:len(a)] += a
    mix[9600:9600 + len(b)] += b
    x = with_noise(mix, 48000, plan4, 3, len(b) / 48000, 10.0, rng, lead=0.1, tail=0.1)
    add("two_lanes_4lanes_fast.wav", x, 48000, plan4, "4 lanes: lane 1 and lane 3 (6 dB quieter) overlapping",
        ["one", "3"])

    snr = plan2.threshold_db("far") + 6
    sig = C.encode("hi", plan2, 1, 44100, mode="far").astype(np.float64)
    x = with_noise(sig, 44100, plan2, 1, plan2.seconds("hi", "far"), snr, rng, lead=0.1, tail=0.1)
    add("noise_thr6_2lanes_far_44k.wav", x, 44100, plan2,
        f"far mode at 44.1 kHz, white noise at {snr:.1f} dB in-lane SNR (threshold + 6)", ["hi"])
    return out


# ------------------------------------------------------------------------------------------------- DSP vectors

def tone_signals() -> list[dict]:
    """Test signals, quantised to 16 bits (stored that way; both sides analyse the same samples)."""
    fs = 48000
    n = int(0.15 * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(7)

    def sine(f, db, ph=0.3):
        return 10 ** (db / 20) * np.sin(2 * np.pi * f * t + ph)

    def noise(db_rms):
        return 10 ** (db_rms / 20) * rng.standard_normal(n)

    sigs = [
        {"name": "a440", "x": sine(440, -20) + noise(-70)},
        {"name": "low_b1_and_3k", "x": sine(61.7, -30) + sine(3000, -50) + noise(-80)},
        {"name": "hum_and_18k_dc", "x": 0.01 + sine(18000, -40) + sine(50, -45) + sine(100, -50) + noise(-75)},
        {"name": "noise_only", "x": noise(-60)},
        {"name": "between_bins", "x": sine(1234.5, -10) + sine(9876.5, -25) + noise(-90)},
    ]
    for s in sigs:
        s["q"] = np.clip(np.round(s["x"] * 32768), -32768, 32767).astype("<i2")
        s["x"] = (s["q"].astype(np.float64) / 32768).astype(np.float32)
    return sigs


def tone_json(t) -> dict | None:
    return None if t is None else {"freq": t.freq, "level_db": t.level_db, "prominence_db": t.prominence_db}


def dsp_vectors() -> dict:
    out: dict = {}
    sigs = tone_signals()

    # spectrum: the desktop's Standard analysis (4096 Hann, hop 1024, DC blocker on), bins 1..2048
    view = dsp.ViewSettings(fmin=1.0, fmax=24000.0, scale=dsp.EVEN, analysis=dsp.STANDARD, dc_block=True)
    spectra = []
    for s in sigs:
        if s["name"] != "hum_and_18k_dc":
            continue
        an = dsp.SpectrogramAnalyzer(48000.0, view)
        first, cols = an.process(s["x"])
        assert first == 0 and abs(an.grid.freqs[0] - 48000 / 4096) < 1e-9 and len(an.grid.freqs) == 2048
        spectra.append({"signal": s["name"], "first_bin": 1, "columns": len(cols), "bins": cols.shape[1],
                        "values": b64(cols.reshape(-1))})
    out["spectra"] = spectra

    # tones, the whole pipeline: the desktop's own tone analyser (100 ms slices, zero-padded 4x)
    pipeline = []
    for s in sigs:
        ta = dsp.ToneAnalyzer(48000.0)
        pipeline.append({"signal": s["name"], "tone": tone_json(ta.strongest(ta.mean_power(s["x"]), 50.0, 20000.0))})
    out["tones_pipeline"] = pipeline

    # tones, the finder alone: the desktop analyser on unpadded 4096-sample Hann slices (what a SpectrumAnalyzer
    # column holds), its mean power as dB/Hz, and the strongest tone it finds there
    saved = dsp.ZERO_PAD
    dsp.ZERO_PAD = 1
    try:
        finder = []
        for s in sigs:
            for lo, hi in ((50.0, 20000.0), (100.0, 5000.0)):
                ta = dsp.ToneAnalyzer(48000.0, window_s=4096 / 48000)
                assert ta.n == 4096 and ta.nfft == 4096 and ta.bins == 2049
                p = ta.mean_power(s["x"])
                col = 10 * np.log10(np.maximum(p, 1e-30)) + 10 * math.log10(ta.to_psd)
                finder.append({"signal": s["name"], "fmin": lo, "fmax": hi, "bin_hz": ta.df,
                               "column": b64(col), "tone": tone_json(ta.strongest(p, lo, hi))})
    finally:
        dsp.ZERO_PAD = saved
    out["tones_column"] = finder
    out["signals"] = [{"name": s["name"], "fs": 48000, "pcm16": base64.b64encode(s["q"].tobytes()).decode("ascii")}
                      for s in sigs]

    # note names
    freqs = list(np.geomspace(16.0, 20000.0, 157)) + [440.0, 123.47 * 2 ** (-49 / 1200), 27.5, 4186.01, 8.0,
                                                      440 * 2 ** (0.5 / 12), 440 * 2 ** (-0.005 / 12)]
    out["notes"] = [{"hz": float(f), "name": dsp.note_name(float(f))} for f in freqs]

    # the picture's frequency axis
    axis = []
    for scale, name in ((dsp.MEL, "mel"), (dsp.LOG, "log"), (dsp.EVEN, "linear")):
        for lo, hi in ((50.0, 20000.0), (20.0, 24000.0), (1000.0, 2000.0)):
            g = dsp.FreqGrid(lo, hi, scale, rows=16)
            fs_ = np.geomspace(lo, hi, 9)
            pos = (g.to_y(fs_) - g.y0) / (g.y1 - g.y0)
            axis.append({"scale": name, "lo": lo, "hi": hi, "hz": list(map(float, fs_)), "pos": list(map(float, pos)),
                         "row_hz": list(map(float, g.freqs)), "row_pos": list(map(float, (g.row_y - g.y0) / (g.y1 - g.y0)))})
    out["axis"] = axis

    # the tone player (audio_io.TonePlayer's callback with the fades fully open)
    synth = []
    for sweep, blocks in ((False, (100, 333, 1000, 1567)), (True, (1000, 4096, 3000))):
        tp = TonePlayer()
        tp.rate = 16000
        tp.sweep = sweep
        tp.freq = 1234.5
        tp.sweep_from, tp.sweep_to, tp.sweep_s = 100.0, 7000.0, 0.5
        tp.level_db = -12.0
        tp._gain = tp._target = 1.0
        parts = []
        for b in blocks:
            buf = np.zeros((b, 1), np.float32)
            tp._callback(buf, b, None, None)
            parts.append(buf[:, 0].copy())
        synth.append({"sweep": sweep, "rate": 16000, "hz": 1234.5, "from": 100.0, "to": 7000.0, "seconds": 0.5,
                      "level_db": -12.0, "blocks": list(blocks), "x": b64(np.concatenate(parts))})
    out["synth"] = synth

    cm = (theme.cmrmap(256) * 255).astype(np.ubyte)
    out["colour_map"] = [int(r) << 24 | int(g) << 16 | int(b) << 8 | 0xFF for r, g, b in cm]
    return out


def write_colour_map(packed: list[int]) -> None:
    vals = [f"0x{v:08X}" for v in packed]
    lines = ["// Generated by ios/scripts/make_vectors.py from the desktop's theme.cmrmap(256) - do not edit.",
             "// Friture's CMRmap (black -> purple -> red -> yellow -> white) as the desktop draws it: (colour * 255) cut to",
             "// 8 bits, packed 0xRRGGBBAA (alpha 255).", "",
             "public enum ColourMap {",
             "    /// 256 colours for 0 (quietest, -140 dB/Hz by default) ... 255 (loudest, 0 dB/Hz).",
             "    public static let friture: [UInt32] = ["]
    for i in range(0, 256, 8):
        lines.append("        " + ", ".join(vals[i:i + 8]) + ",")
    lines += ["    ]", "",
              "    /// The colour for `value` on a linear scale from `lo` (index 0) to `hi` (index 255), clamped.",
              "    public static func colour(_ value: Double, lo: Double, hi: Double) -> UInt32 {",
              "        guard hi > lo, value.isFinite else { return friture[0] }",
              "        let x = (value - lo) / (hi - lo)",
              "        let i = Int((min(max(x, 0), 1) * 255).rounded(.down))",
              "        return friture[i]", "    }", "}", ""]
    (PKG / "Sources" / "DSPCore" / "ColourMap.swift").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    CHAT_DIR.mkdir(parents=True, exist_ok=True)
    DSP_DIR.mkdir(parents=True, exist_ok=True)
    for old in CHAT_DIR.glob("*.wav"):
        old.unlink()
    chat = {"encode": encode_refs(), "decode": decode_vectors()}
    (CHAT_DIR / "manifest.json").write_text(json.dumps(chat, indent=1, ensure_ascii=False), encoding="utf-8")
    d = dsp_vectors()
    (DSP_DIR / "dsp.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    write_colour_map(d["colour_map"])
    total = sum(p.stat().st_size for p in list(CHAT_DIR.iterdir()) + list(DSP_DIR.iterdir()))
    print(f"vectors: {total / 1e6:.2f} MB")
    for v in chat["decode"]:
        print(v["file"], [(m["text"], m["lane"], m["mode"], round(m["start_s"], 4), m["snr_db"] and round(m["snr_db"], 2))
                          for m in v["expect"]])


if __name__ == "__main__":
    main()
