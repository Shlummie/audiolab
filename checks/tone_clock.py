"""Tone purity and the clock check.

(a) The tone generator's 19 kHz sine, driven block by block with many block-size patterns, has nothing within
    ±1 kHz (20 Hz or more away) above -80 dB re the tone; speaker underruns are counted.
(b) `clockcheck.measure_tone` on 5 s of a 19 kHz tone resampled as if the speaker clock ran +50 / -20 ppm off
    (plus noise and hum) is within ±0.1 Hz and ±5 ppm.
(c) Offscreen live window: the tone tool plays 19 kHz on the fake speakers while the fake mic hears it at
    -20 ppm; the tool shows the clock difference within 15 s. The speakers open with sounddevice's default
    latency (no latency argument) by default and ask for 0.2 s with 'Larger tone buffer (0.2 s)' on. Stop and
    Play again at once (while the ended stream still drains its buffer) plays sound again, with either buffer.
(d) The live analysis of a pure 19 kHz tone, compared row by row with what an ideal Hann-windowed analysis of
    the same tone gives (the analyser's own slices, bands and row mapping on the exact analytic window
    response): no halo above that leakage from 200 Hz to 1 kHz away (Standard and Detail).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import re
import time

import numpy as np
import sounddevice as sd

from audiolab import clockcheck
from audiolab.audio_io import TonePlayer
from audiolab.dsp import ABSOLUTE, DETAIL, STANDARD, ViewSettings
from audiolab.live_window import ViewState

FS = H.FS
F0 = 19000.0
LEVEL_DB = -20.0
facts: dict = {}
ok = True


def render(blocks, seconds: float, fs: int = FS, freq: float = F0, seed: int = 7) -> np.ndarray:
    """What TonePlayer's callback makes, driven directly (no stream), already faded in."""
    p = TonePlayer()
    p.rate, p.freq, p.level_db, p._target, p._gain = fs, freq, LEVEL_DB, 1.0, 1.0
    rng = np.random.default_rng(seed)
    out, total = [], 0
    while total < seconds * fs:
        n = blocks if isinstance(blocks, int) else int(rng.integers(50, 2001))
        buf = np.zeros((n, 2), np.float32)
        p._callback(buf, n, None, sd.CallbackFlags())
        out.append(buf[:, 0].copy())
        total += n
    return np.concatenate(out)


def worst_sideband_db(x: np.ndarray, fs: int = FS, f0: float = F0) -> float:
    """Loudest thing 20 Hz…1 kHz from f0, in dB re the tone (4-term Blackman-Harris, 4x zero-padded)."""
    n = len(x)
    spec = np.abs(np.fft.rfft(x.astype(np.float64) * clockcheck.blackman_harris(n), 4 * n)) ** 2
    f = np.fft.rfftfreq(4 * n, 1 / fs)
    d = np.abs(f - f0)
    return float(10 * np.log10(spec[(d >= 20) & (d <= 1000)].max() / spec[d < 5].max()))


# ---- (a) purity -----------------------------------------------------------------------------------
t0 = time.perf_counter()
side = {}
for pattern in (64, 441, 480, 1024, "random 50-2000"):
    x = render(pattern if isinstance(pattern, int) else None, 3.0)
    side[str(pattern)] = round(worst_sideband_db(x[-(1 << 17):]), 1)       # the last 2.7 s: steady state
facts["a_worst_sideband_db_re_tone"] = side
ok_a = all(v < -80 for v in side.values())
x = render(480, 3.0)[-(1 << 17):].copy()
for s in range(0, len(x), 1600):          # what dropouts would do: 10 ms of silence every 33 ms (a GUI frame)
    x[s:s + 480] = 0
facts["a_for_comparison_dropouts_every_33ms_db"] = round(worst_sideband_db(x), 1)
p = TonePlayer()
p.rate, p._target, p._gain = FS, 1.0, 1.0
for flags in (sd.CallbackFlags(), sd.CallbackFlags(0x4), sd.CallbackFlags(), sd.CallbackFlags(0x4)):  # 0x4: underflow
    p._callback(np.zeros((480, 2), np.float32), 480, None, flags)
facts["a_underflows_counted"] = p.underflows
ok_a &= p.underflows == 2
facts["a_passed"] = ok_a
ok &= ok_a


# ---- (b) measuring a tone heard through a mismatched clock ----------------------------------------
def resample(s: np.ndarray, ratio: float, n_out: int, taps: int = 64) -> np.ndarray:
    """s read at positions taps + n * ratio (band-limited: Kaiser-windowed sinc, cut-off 0.9 x Nyquist)."""
    pos = taps + np.arange(n_out) * ratio
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    k = np.arange(-taps + 1, taps + 1)
    out = np.empty(n_out)
    for a in range(0, n_out, 8192):
        sl = slice(a, min(n_out, a + 8192))
        d = frac[sl, None] - k[None, :]
        h = 0.9 * np.sinc(0.9 * d) * np.i0(8.0 * np.sqrt(np.clip(1 - (d / taps) ** 2, 0, 1))) / np.i0(8.0)
        out[sl] = np.sum(s[i0[sl, None] + k[None, :]] * h, axis=1)
    return out


rng = np.random.default_rng(3)
n_out = 5 * FS
results = {}
ok_b = True
for ppm in (50.0, -20.0):
    ratio = 1 + ppm * 1e-6
    s = render(None, n_out * ratio / FS + 0.01, seed=11).astype(np.float64)
    heard = resample(s, ratio, n_out)
    t = np.arange(n_out) / FS
    heard += 0.003 * rng.standard_normal(n_out) + 0.01 * np.sin(2 * np.pi * 120 * t)
    m = clockcheck.check_clock(heard, FS, F0)
    want = F0 * ratio
    err_hz = m["freq_hz"] - want if m else float("nan")
    err_ppm = m["clock_ppm"] - ppm if m else float("nan")
    results[f"{ppm:+g} ppm"] = {"measured_hz": round(m["freq_hz"], 4) if m else None, "expected_hz": round(want, 4),
                                "error_hz": round(err_hz, 4), "clock_ppm": round(m["clock_ppm"], 2) if m else None,
                                "uncertainty_hz": round(m["uncertainty_hz"], 6) if m else None,
                                "level_db": round(m["level_db"], 2) if m else None,
                                "snr_db": round(m["snr_db"], 1) if m else None}
    ok_b &= m is not None and abs(err_hz) <= 0.1 and abs(err_ppm) <= 5
missing = clockcheck.listen_fields(0.003 * rng.standard_normal(n_out), FS, F0)
facts["b_measured"] = results
facts["b_no_tone_gives"] = missing
ok_b &= missing["tone_measured_hz"] is None and missing["clock_ppm"] is None
facts["b_passed"] = ok_b
ok &= ok_b
facts["a_b_seconds"] = round(time.perf_counter() - t0, 1)

# ---- (c) the tone tool in the offscreen live window -----------------------------------------------
OPENED: list[dict] = []


class RecordingOutputStream(H.FakeOutputStream):
    """The harness's fake speakers, remembering how they were asked to open, and (like PortAudio) still
    `active` while their buffer drains (`latency` s) after the callback ended the stream."""

    def __init__(self, *args, **kwargs):
        OPENED.append(dict(kwargs))
        self._drain_until = 0.0
        super().__init__(*args, **kwargs)

    @property
    def active(self) -> bool:
        return self._active or time.perf_counter() < self._drain_until

    @active.setter
    def active(self, on: bool) -> None:
        if not on and getattr(self, "_active", False) and not self._stop.is_set():   # ended itself: drains
            self._drain_until = time.perf_counter() + self.latency
        elif not on:                                                                # stopped/aborted: at once
            self._drain_until = 0.0
        self._active = on


sd.OutputStream = RecordingOutputStream
HEARD_PPM = -20.0
F_HEARD = F0 * (1 + HEARD_PPM * 1e-6)
AMP = 10 ** (LEVEL_DB / 20)


def mic(n0: int, n: int) -> np.ndarray:
    """The fake mic: the tone exactly as a mic whose clock is 20 ppm fast hears it (nothing else)."""
    cycles = np.mod(F_HEARD * (n0 + np.arange(n, dtype=np.float64)) / FS, 1.0)
    return (AMP * np.sin(2 * np.pi * cycles)).astype(np.float32)


t1 = time.perf_counter()
win = H.make_window(mic)
H.run_for(1.0)
win.tone_mode.set_index(0)
win.tone_freq.setValue(int(F0))
win.tone_level.setValue(int(LEVEL_DB))
started = time.perf_counter()
win.toggle_tone()
shown: dict = {}


def watch(_t):
    text = win.tone_clock_out.text()
    if "clocks differ" in text and "s" not in shown:
        shown["s"] = time.perf_counter() - started
        shown["text"] = text


deadline = started + 15.0
while "s" not in shown and time.perf_counter() < deadline:
    H.run_for(0.5, watch)
text = shown.get("text", win.tone_clock_out.text())
match = re.search(r"Measured ([\d,]+\.\d+) Hz · clocks differ by ([−+±])(\d+) ppm", text)
shown_ppm = None
if match:
    shown_ppm = (-1 if match.group(2) == "−" else 1) * int(match.group(3))
facts["c_tone_tool_text"] = text
facts["c_shown_after_s"] = round(shown["s"], 1) if "s" in shown else None
facts["c_shown_ppm"] = shown_ppm
default_kwargs = OPENED[0] if OPENED else {}
facts["c_default_open_latency"] = default_kwargs.get("latency", "not given (sounddevice default)")
ok_c = (shown_ppm is not None and abs(shown_ppm - HEARD_PPM) <= 3 and "Dropouts: 0" in text
        and bool(OPENED) and "latency" not in default_kwargs)

# ---- (d) the live analysis of the pure tone: any halo beyond the window's own leakage? -----------------


def theory_rows(an, f0: float, amp: float) -> np.ndarray:
    """dB/Hz rows an ideal analysis would give: each band's exact Hann response to the sine, then the
    analyser's own row mapping and band weights (bands decimated below the tone never see it)."""
    col = np.zeros(an.grid.rows)
    for b in (b for b in an.bands if f0 < b.rate / 2):
        m = np.arange(b.n)
        resp = np.fft.fft(b.window.astype(np.float64) * np.exp(2j * np.pi * f0 * m / b.rate), b.nfft)[b.k0:b.k1]
        col[b.rows] += b.weights * b.on_rows((amp / 2) ** 2 * np.abs(resp) ** 2 * b.scale)
    return 10 * np.log10(col + 1e-30)


halo = {}
ok_d = True
for name, analysis in (("standard", STANDARD), ("detail", DETAIL)):
    win.apply_view(ViewState(ViewSettings(fmin=50.0, fmax=20000.0, analysis=analysis), ABSOLUTE, 10.0, 20000.0))
    H.run_for(2.5)
    with win.engine.lock:
        store, an = win.timeline.store, win.timeline.analyzer
        live = np.median(store.take(np.arange(store.done - 40, store.done)).astype(np.float64), axis=0)
        freqs = store.grid.freqs.copy()
    ideal = theory_rows(an, F_HEARD, AMP)
    peak_row = int(np.argmax(np.where(np.abs(freqs - F_HEARD) < 100, ideal, -np.inf)))
    d = np.abs(freqs - F_HEARD)
    rows = (d >= 200) & (d <= 1000) & (ideal > ideal[peak_row] - 110)
    excess = live[rows] - ideal[rows]
    near = {}
    for side_name, f in (("-200", F_HEARD - 200), ("+200", F_HEARD + 200)):
        r = int(np.argmin(np.abs(freqs - f)))
        near[side_name] = {"row_hz": round(float(freqs[r]), 1), "live_db_re_peak": round(live[r] - live[peak_row], 1),
                           "hann_db_re_peak": round(ideal[r] - ideal[peak_row], 1)}
    halo[name] = {"peak_db_per_hz": round(float(live[peak_row]), 1), "at_200_hz": near,
                  "rows_compared": int(rows.sum()), "max_excess_db_200_to_1000_hz": round(float(excess.max()), 2),
                  "slice_ms_at_tone": [round(b.window_s * 1000, 1) for b in an.bands
                                       if b.rows.start <= peak_row < b.rows.stop
                                       and b.weights[peak_row - b.rows.start] > 0.01]}
    ok_d &= rows.sum() > 0 and float(excess.max()) <= 1.5
facts["d_live_halo_vs_hann"] = halo
ok &= ok_d

# ---- (c, continued) the restart race, the larger buffer as an option, and its setting ----------------------


def restart_plays() -> bool:
    """Stop, then Play again before the GUI has polled the ended stream: sound must come out again (counting
    only what the fake speakers got after the restart, at least 0.2 s of it, not silent)."""
    win.toggle_tone()                   # stop: the stream fades out and ends itself…
    time.sleep(0.08)                    # …(no Qt events meanwhile, so nothing closes it) and drains its buffer
    before = {id(s): len(s.played) for s in H.STREAMS}
    win.toggle_tone()                   # play again at once
    H.run_for(0.4)
    after = [b for s in H.STREAMS if s.out_channels for b in s.played[before.get(id(s), 0):]]
    got = np.concatenate(after) if after else np.zeros((0, 2), np.float32)
    return bool(win.tone.playing and len(got) >= 0.2 * FS and np.abs(got).max() > 0)


race_default = restart_plays()
win.toggle_tone()                       # stop
H.run_for(0.5)
win.tone_bigbuf.setChecked(True)
win.toggle_tone()                       # play with the larger buffer
H.run_for(0.3)
large_kwargs = OPENED[-1]
facts["c_large_buffer_open_latency"] = large_kwargs.get("latency", "not given")
race_large = restart_plays()
facts["c_restart_plays_sound"] = {"default_buffer": race_default, "large_buffer": race_large}
win.toggle_tone()
H.run_for(0.3)
win._save_settings()
saved = win.settings.value("tone/large_buffer", False, type=bool)
facts["c_setting_saved"] = saved
ok_c &= large_kwargs.get("latency") == TonePlayer.LATENCY_S and race_default and race_large and saved

# ---- (c, CLI) listen --tone plays while recording and reports the clock check; tone reports dropouts -----
from audiolab import cli  # noqa: E402

parser = cli.build_parser()
args = parser.parse_args(["listen", "--seconds", "4", "--tone", "19000", "--level", "-20"])
res = args.run(args)
facts["c_cli_listen"] = {k: res.get(k) for k in ("tone_measured_hz", "tone_uncertainty_hz", "clock_ppm",
                                                   "tone_dropouts")}
cli_latency = OPENED[-1].get("latency", "not given")
args = parser.parse_args(["tone", "--freq", "1000", "--seconds", "0.5", "--large-buffer"])
tone_res = args.run(args)
facts["c_cli_tone_dropouts"] = tone_res.get("dropouts")
facts["c_cli_open_latency_default_then_large_buffer"] = [cli_latency, OPENED[-1].get("latency", "not given")]
ok_c &= (res.get("clock_ppm") is not None and abs(res["clock_ppm"] - HEARD_PPM) <= 3
         and abs(res["tone_measured_hz"] - F_HEARD) <= 0.1 and res.get("tone_dropouts") == 0
         and tone_res.get("dropouts") == 0 and cli_latency == "not given"
         and OPENED[-1].get("latency") == TonePlayer.LATENCY_S)
facts["c_passed"] = ok_c
facts["d_passed"] = ok_d
ok &= ok_c
facts["c_d_seconds"] = round(time.perf_counter() - t1, 1)
H.report("tone_clock", ok, **facts)
