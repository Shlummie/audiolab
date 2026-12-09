"""Control tones: a game pad played as sound. The controller app holds a tone per held button; the game listens.

Spec for a controller app (version 1)
- 8 buttons, each one pure sine tone while the button is held, several at once allowed:
      forward 450 Hz, back 550 Hz, turn left 650 Hz, turn right 750 Hz,
      strafe left 850 Hz, strafe right 950 Hz, fire 1050 Hz, next weapon 1150 Hz.
- Every tone at the same level, steady while held: no vibrato, no frequency change, nothing else mixed in.
  Recommended: -30 dBFS per tone (a full-scale sine = 0 dB) on the sending device, about as loud as the game's
  picture sound. What counts is the level at the game's microphone: each tone at least 10 dB above the room's
  floor at that pitch (the receiver's `state()` shows both; 20 dB or more is comfortable). Keep the speaker clean
  (its distortion more than 25 dB under the tones) and the controller near the microphone, not across the room.
- Press: fade the tone in over 5 ms; release: fade it out over 5 ms (raised cosine, so there are no clicks). Keep
  each tone's phase running smoothly while it is held. A tap must last at least 60 ms.
- Frequency tolerance: +-15 Hz on every tone (a speaker clock off by up to 1.3 %, or phone resampling).
- The game's picture sound leaves 70-1400 Hz empty; don't put anything else in that band.
- Rejected (never a press): speech and singing, humming (gliding or steady, even with a harmonic exactly on a
  button pitch), claps, knocks and other broadband noise, tones more than 18 Hz off a button, a button's tone
  more than 25 dB under the loudest one (a speaker's distortion), and the room's echo of a released tone. A pure
  whistle held steady on a button pitch is a tone and does press.

Receiver (`ControlReceiver`)
- Calibrate first (`start_calibration`, 0.5 s, all buttons up, the game's picture playing): the room's floor at
  each button's pitch and between the buttons.
- Latency (simulated room, controller near the mic): a press shows about 50 ms after the tone starts (95 % within
  60 ms), a release about 35 ms after it stops (95 % within 75 ms; more in a very echoey room). Presses are counted
  as rising edges (`presses()`), so a short tap is never lost between two reads.
- A button goes down when, in 4 of the last 5 analysis frames (5 ms apart, the newest included) with its pitch
  within 8 Hz over them: its tone is within +-18 Hz of the button's pitch, a narrow peak (6 dB over the bins 47 Hz
  either side), 15 dB over its surroundings (the median of +-211 Hz, other clear tones left out: broadband sound
  is rejected), 10 dB over the button's calibrated floor, no more than 25 dB under the loudest button tone, and
  not 6 dB under its own level of the last 50 ms (an echo tail). Voices are rejected: a hum or a voice is a
  harmonic series, and one with a harmonic on a button pitch always has another off the buttons (the buttons sit
  50 Hz past a multiple of 100) or at half or a third of that pitch. A candidate is blocked by any peak within
  20 dB of it, 15 dB over the room's calibrated floor there, that is narrow and more than 35 Hz from every button
  (from 120 Hz up) or at half or a third of its pitch (within 1.2 %). Such a sound lasting 25 ms also holds
  presses off for 0.3 s afterwards (its echo): all buttons if it is loud, else the button it touched; a clear tone
  18-35 Hz off a button for 50 ms holds that button off for 0.3 s.
- A button goes up when its tone falls 10 dB under its level while held, or 6 dB under the press threshold, or,
  once held 80 ms, 6 dB under its level while its pitch moves more than 4 Hz (the room's echo once the tone has
  stopped). For 0.2 s after a release, a new press needs the tone back within 3 dB of the held level. Voices block
  new presses but don't release held buttons.

Analysis: 2048-sample (42.7 ms at 48 kHz) Blackman windows every 5 ms, 23.4 Hz bins, a tone's level from its
peak bin and its two neighbours (a button 100 Hz away leaks 55 dB under), its pitch from Gaussian
interpolation of the peak. About 1.5 % of one core.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FREQS = (450.0, 550.0, 650.0, 750.0, 850.0, 950.0, 1050.0, 1150.0)
NAMES = ("forward", "back", "turn left", "turn right", "strafe left", "strafe right", "fire", "next weapon")
LEVEL_DB = -30.0                # recommended level of each tone on the sending device
FADE_S = 0.005                  # raised-cosine fade in and out
TOLERANCE_HZ = 15.0             # guaranteed; tones within ACCEPT_HZ are taken
ACCEPT_HZ = 18.0
CALIBRATION_S = 0.5
PRESS_DB = 10.0                 # over the button's calibrated floor
PROMINENCE_DB = 15.0            # a clear tone: over the background bands (and an off-button one over the floor)
LOCAL_DB = 15.0                 # a candidate's peak over its surroundings (+-211 Hz, other tones' lobes left out)
LOUDEST_DB = 25.0               # at most this far under the loudest button tone
HARMONIC_TOL = 0.012            # a tone within 1.2 % of half or a third of a candidate's pitch (no two buttons are)
VETO_DB = 20.0                  # an off-button narrow peak this close to a candidate blocks it
NEAR_HZ = 35.0                  # peaks this close to a button pitch count as that button (a starting tone wobbles)
VETO_FROM_HZ = 120.0            # off-button peaks counted from here (room rumble below)
NARROW = 4.0                    # an off-button peak over the bins 2 away (6 dB)
STEADY_HZ = 8.0                 # pitch spread over the confirming frames (a tone settles as it fills the window)
CONFIRM_FRAMES = 4              # a candidate in 4 of the last 5 frames (20 ms), the newest included
FADING_DB = 6.0                 # a candidate may not be this far under its own level of the last 50 ms (echo tails)
FADING_FRAMES = 10
VOICE_FRAMES = 5                # a voice-like sound: loud tones off the buttons for this many frames in a row ...
DETUNED_FRAMES = 10             # a clear tone 18-35 Hz off a button for this long: that button waits VOICE_HOLD_S
VOICE_HOLD_S = 0.3              # ... then no new press for this long after it (its echo)
RELEASE_DB = 10.0               # under the held level
SLIP_DB, SLIP_HZ = 6.0, 4.0     # or 6 dB under it and 4 Hz off its pitch (the room's echo after the tone stopped),
SETTLE_S = 0.08                 # once held this long (the room's response to a starting tone wobbles)
RELOCK_S = 0.2                  # for this long after a release, a new press needs the level back within ...
REPRESS_DB = 3.0                # ... this of the held level (the room's echo stays under it)
RELEASE_FLOOR_DB = 6.0          # under the press threshold
BACKGROUND_HZ = ((70.0, 380.0), (1220.0, 1400.0))

_WIN_S = 2048 / 48000
_HOP_S = 0.005
_LOCAL = 9                      # a button's surroundings: +-9 bins (+-211 Hz)
_LOBE = 1                       # a tone's level: its peak bin +-1 (0.2 dB scalloping, a neighbour -55 dB)
_REF_RATE = 0.05                # held level follows the tone (per frame)


class ControlSender:
    """The reference transmitter: `set_buttons` then `render(n)` samples (float32), tones faded in/out over 5 ms
    with continuous phase. `freqs` exists for testing a shifted transmitter."""

    def __init__(self, fs: float, level_db: float = LEVEL_DB, freqs=FREQS):
        self.fs = float(fs)
        self.amp = 10 ** (level_db / 20)
        self.freqs = np.asarray(freqs, dtype=np.float64)
        self._phase = np.zeros(len(FREQS))
        self._gain = np.zeros(len(FREQS))             # 0..1 position along the fade
        self._target = np.zeros(len(FREQS))
        self._step = 1.0 / max(1, int(round(FADE_S * self.fs)))

    def set_buttons(self, buttons) -> None:
        self._target = np.array([1.0 if b else 0.0 for b in buttons], dtype=np.float64)

    def render(self, n: int) -> np.ndarray:
        out = np.zeros(n)
        steps = np.arange(1, n + 1)
        for b in range(len(FREQS)):
            g0, tgt = self._gain[b], self._target[b]
            if g0 == 0.0 and tgt == 0.0:
                continue
            g = np.clip(g0 + np.sign(tgt - g0) * self._step * steps, min(g0, tgt), max(g0, tgt))
            w = 2 * np.pi * self.freqs[b] / self.fs
            ph = self._phase[b] + w * steps
            out += (0.5 - 0.5 * np.cos(np.pi * g)) * np.sin(ph - w)
            self._phase[b] = ph[-1] % (2 * np.pi)
            self._gain[b] = g[-1]
        return (self.amp * out).astype(np.float32)


class ControlReceiver:
    def __init__(self, fs: float):
        self.fs = float(fs)
        self._n = int(round(_WIN_S * self.fs))
        self._hop = max(1, int(round(_HOP_S * self.fs)))
        self._df = self.fs / self._n
        self._win = np.blackman(self._n)
        k0 = 20                                         # a full-scale sine on a bin: 0 dB
        tone = np.fft.rfft(np.cos(2 * np.pi * k0 * np.arange(self._n) / self._n) * self._win)
        self._level_k = 1 / float(np.sum(np.abs(tone[k0 - _LOBE:k0 + _LOBE + 1]) ** 2))
        f = np.arange(self._n // 2 + 1) * self._df
        self._kmax = int(np.ceil(1400.0 / self._df)) + _LOBE + 2
        f = f[:self._kmax]
        self._centre = np.array([int(round(fb / self._df)) for fb in FREQS])
        self._search = self._centre[:, None] + np.arange(-1, 2)[None, :]  # (8, 3) bins around each button
        self._buttons = np.arange(len(FREQS))
        self._local = self._centre[:, None] + np.arange(-_LOCAL, _LOCAL + 1)[None, :]   # its surroundings
        self._bg = np.flatnonzero(np.any([(f >= a) & (f <= b) for a, b in BACKGROUND_HZ], axis=0))
        self._off = np.flatnonzero((f >= VETO_FROM_HZ) & (f <= 1400))   # where other tones are looked for
        self._raw = np.zeros(self._n - 1)
        self._next = 0                                  # next frame starts here in _raw
        nb = len(FREQS)
        self._hist_cand = np.zeros((CONFIRM_FRAMES, nb), dtype=bool)
        self._hist_freq = np.zeros((CONFIRM_FRAMES - 1, nb))
        self._hist_level = np.full((FADING_FRAMES - 1, nb), -300.0)
        self._holds: dict = {}                          # hold-off histories (see _hold_off)
        self._hold_n = int(round(VOICE_HOLD_S / _HOP_S))
        self._phase = "uncalibrated"
        self._cal: list = []
        self._cal_off: list = []
        self._floor = None                              # per-button floor, dB
        self._floor_off = None                          # the room's floor in the off-button bins (power)
        self._held = [False] * nb
        self._ref = [0.0] * nb                          # held level and pitch, followed while held
        self._ref_f = [0.0] * nb
        self._lock = [0] * nb                           # frames a released button stays locked (its echo) ...
        self._lock_db = [0.0] * nb                      # ... unless it falls under this first
        self._lock_frames = int(round(RELOCK_S / _HOP_S))
        self._age = [0] * nb                            # frames held
        self._settle = int(round(SETTLE_S / _HOP_S))
        self._presses = [False] * nb
        self._level = np.full(nb, -200.0)
        self._freq = np.array(FREQS)
        self._fed = 0

    # ------------------------------------------------------------------------------------------------ API

    def start_calibration(self) -> None:
        """Measure the room's floor at each button pitch for 0.5 s (all buttons up, the picture playing)."""
        self._phase = "calibrating"
        self._cal, self._cal_off = [], []
        self._held = [False] * len(FREQS)
        self._presses = [False] * len(FREQS)

    def feed(self, samples) -> None:
        """Mic samples: 1-D, or (frames, channels) mixed to mono; NaN/inf read as silence."""
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim == 2:
            x = x.mean(axis=1)
        x = x.ravel()
        if not x.size:
            return
        if not np.isfinite(x).all():
            x = np.where(np.isfinite(x), x, 0.0)
        self._fed += x.size
        for i in range(0, x.size, 16 * self._hop):     # bounded temporaries for long blocks
            buf = np.concatenate((self._raw, x[i:i + 16 * self._hop]))
            last = buf.size - self._n
            if last < self._next:
                self._raw = buf
                continue
            frames = sliding_window_view(buf, self._n)[self._next:last + 1:self._hop]
            nxt = self._next + frames.shape[0] * self._hop
            self._analyse(frames)
            self._raw = buf[nxt:]
            self._next = 0

    def buttons(self) -> tuple:
        """The 8 buttons held now (forward, back, turn left, turn right, strafe left, strafe right, fire, next)."""
        return tuple(self._held)

    def presses(self) -> tuple:
        """The buttons pressed (rising edges) since the last call."""
        p, self._presses = tuple(self._presses), [False] * len(FREQS)
        return p

    def state(self) -> dict:
        """Phase and per-button numbers (strict JSON)."""
        floor = None if self._floor is None else [round(float(v), 1) for v in self._floor]
        prog = None
        if self._phase == "calibrating":
            prog = round(min(1.0, len(self._cal) * _HOP_S / CALIBRATION_S), 3)
        prompts = {"uncalibrated": "Not calibrated yet.",
                   "calibrating": "Measuring the room: keep every button up.",
                   "ready": "Listening for the controller."}
        return {
            "phase": self._phase,
            "progress": prog,
            "prompt": prompts[self._phase],
            "time_s": round(self._fed / self.fs, 3),
            "buttons": list(NAMES),
            "floor_db": floor,
            "level_db": [round(float(max(v, -200.0)), 1) for v in self._level],
            "freq_hz": [round(float(v), 1) for v in self._freq],
            "held": list(self._held),
        }

    # ------------------------------------------------------------------------------------------- internals

    def _hold_off(self, key: str, flags: np.ndarray, frames: int = VOICE_FRAMES) -> np.ndarray:
        """Per frame (axis 0): whether `flags` was up for `frames` frames in a row within the last VOICE_HOLD_S."""
        run, left = self._holds.get(key, (np.zeros(flags.shape[1:], int), np.zeros(flags.shape[1:], int)))
        out = np.empty(flags.shape, dtype=bool)
        for i, f in enumerate(flags):
            run = np.where(f, run + 1, 0)
            left = np.where(run >= frames, self._hold_n, np.maximum(left - 1, 0))
            out[i] = left > 0
        self._holds[key] = (run, left)
        return out

    def _analyse(self, frames: np.ndarray) -> None:
        spec = np.fft.rfft(frames * self._win, axis=1)[:, :self._kmax]
        p = spec.real ** 2 + spec.imag ** 2 + 1e-30
        nf = p.shape[0]
        rows = np.arange(nf)[:, None]
        # each button's peak among its 3 bins, its pitch and its main-lobe level
        pk = self._search[self._buttons, np.argmax(p[:, self._search], axis=2)]
        lp = np.log(p)
        a, b, c = lp[rows, pk - 1], lp[rows, pk], lp[rows, pk + 1]
        den = a - 2 * b + c
        delta = np.where(den < 0, 0.5 * (a - c) / np.where(den < 0, den, -1.0), 0.0)
        freq = (pk + np.clip(delta, -0.5, 0.5)) * self._df
        cs = np.concatenate((np.zeros((nf, 1)), np.cumsum(p, axis=1)), axis=1)
        level = 10 * np.log10((cs[rows, pk + _LOBE + 1] - cs[rows, pk - _LOBE]) * self._level_k)
        mid = self._bg.size // 2                        # the background: the median of its bands
        bg = 10 * np.log10(np.partition(p[:, self._bg], mid, axis=1)[:, mid] * self._level_k)[:, None]
        peak_db = 10 * np.log10(p[rows, pk] * self._level_k)
        is_peak = (p[rows, pk] >= p[rows, pk - 1]) & (p[rows, pk] >= p[rows, pk + 1])        # narrow, like the
        is_peak &= p[rows, pk] > NARROW * np.maximum(p[rows, pk - 2], p[rows, pk + 2])     # voice test below
        self._level, self._freq = level[-1], freq[-1]
        if self._phase == "calibrating":
            self._cal.extend(level)
            self._cal_off.extend(p[:, self._off])
            if len(self._cal) * _HOP_S >= CALIBRATION_S:
                floor = np.median(np.array(self._cal), axis=0)
                self._floor = np.minimum(floor, np.median(floor) + 10.0)    # a button held meanwhile
                self._floor_off = np.median(np.array(self._cal_off), axis=0)
                self._phase = "ready"
            return
        if self._phase != "ready":
            return
        # tones off the buttons (a voice's other harmonics): local peaks well over the room's floor there, judged by
        # the peak's interpolated pitch
        po = p[:, self._off]
        lm = (po > p[:, self._off - 1]) & (po >= p[:, self._off + 1])
        lm &= po > self._floor_off * 10 ** (PROMINENCE_DB / 10)
        loc = lm & (po > NARROW * np.maximum(p[:, self._off - 2], p[:, self._off + 2]))     # narrow ones
        po_db = 10 * np.log10(po * self._level_k)
        sub = np.zeros(level.shape, dtype=bool)         # a button candidate with a tone at half or a third of its
        if lm.any():                                    # pitch: a voice's harmonic (narrow or not: a hum's low
            r, j = np.nonzero(lm)                       # harmonics are still wide while the window fills)
            kk = self._off[j]
            a, b, c = lp[r, kk - 1], lp[r, kk], lp[r, kk + 1]
            fk = (kk + np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-9), -0.5, 0.5)) * self._df
            rel = fk[:, None] / freq[r]                                         # (peaks, 8)
            hit = (np.abs(rel * 2 - 1) < HARMONIC_TOL) | (np.abs(rel * 3 - 1) < HARMONIC_TOL)
            hit &= po_db[r, j][:, None] >= peak_db[r] - VETO_DB
            pr, pb = np.nonzero(hit)
            sub[r[pr], pb] = True
            near = np.min(np.abs(fk[:, None] - np.array(FREQS)[None, :]), axis=1) <= NEAR_HZ
            loc[r[near], j[near]] = False               # a button's tone (its pitch may wobble as it starts)
        hl = np.concatenate((self._hist_level, level))
        off_lv = np.where(loc, po_db, -300.0)
        off_db = off_lv.max(axis=1)[:, None]
        prominent = peak_db > bg + PROMINENCE_DB
        # each button's peak over its surroundings, leaving out the main lobe (+-3 bins) of every clear tone there
        lobes = np.zeros(p.shape, dtype=bool)
        r, j = np.nonzero(prominent)
        lobes[r[:, None], pk[r, j][:, None] + np.arange(-3, 4)] = True
        out = lobes[:, self._local]
        srt = np.sort(np.where(out, np.inf, p[:, self._local]), axis=2)
        valid = (~out).sum(axis=2)
        med = srt[rows, self._buttons, (np.maximum(valid, 1) - 1) // 2]
        local_db = 10 * np.log10(np.where(valid > 0, med, 1e-30) * self._level_k)
        loudest = np.where(prominent, level, -300.0).max(axis=1)[:, None]
        thr = self._floor[None, :] + PRESS_DB
        # a voice-like sound: tones off the buttons that last 25 ms. Far off (> 35 Hz) and loud: no new press for
        # 0.3 s; within 20 dB of a clear peak on a button: no press of that button for 0.3 s (its echo after the
        # voice stops).
        loud_off = off_db[:, 0] >= np.maximum(thr.min(), loudest[:, 0] - VETO_DB)
        vetoed = (off_db >= peak_db - VETO_DB) | sub
        held_off = self._hold_off("far", loud_off)[:, None] | self._hold_off("near", prominent & vetoed)
        detuned = prominent & (np.abs(freq - np.array(FREQS)) > ACCEPT_HZ)      # a voice's harmonic just off a
        held_off |= self._hold_off("detuned", detuned, DETUNED_FRAMES)           # button (its echo drifts onto it)
        recent_max = sliding_window_view(hl, FADING_FRAMES, axis=0).max(axis=2)
        cand = ((peak_db > local_db + LOCAL_DB) & is_peak & (level >= thr)
                & (np.abs(freq - np.array(FREQS)) <= ACCEPT_HZ) & (level >= loudest - LOUDEST_DB)
                & ~vetoed & ~held_off & (level >= recent_max - FADING_DB))
        k = CONFIRM_FRAMES
        # confirm: a candidate now and in CONFIRM_FRAMES of the last CONFIRM_FRAMES + 1 frames, pitch steady
        hc = np.concatenate((self._hist_cand, cand))
        hf = np.concatenate((self._hist_freq, freq))
        conf = cand & (sliding_window_view(hc, k + 1, axis=0).sum(axis=2) >= k)
        fw = sliding_window_view(hf, k, axis=0)
        press = conf & (fw.max(axis=2) - fw.min(axis=2) <= STEADY_HZ)
        self._hist_cand, self._hist_freq, self._hist_level = hc[-k:], hf[-(k - 1):], hl[-(FADING_FRAMES - 1):]
        held, ref, ref_f, lock, lock_db, age = (self._held, self._ref, self._ref_f, self._lock, self._lock_db,
                                                self._age)
        any_press = press.any(axis=1)
        drop = level < (thr - RELEASE_FLOOR_DB)
        for i in range(nf):
            if not (any_press[i] or True in held or any(lock)):
                continue
            for bt in range(len(FREQS)):
                lv = level[i, bt]
                if held[bt]:
                    fq = freq[i, bt]
                    age[bt] += 1
                    if (lv < ref[bt] - RELEASE_DB or drop[i, bt]
                            or (age[bt] > self._settle and lv < ref[bt] - SLIP_DB and abs(fq - ref_f[bt]) > SLIP_HZ)):
                        held[bt] = False
                        lock[bt], lock_db[bt] = self._lock_frames, ref[bt] - REPRESS_DB
                    else:
                        ref[bt] += _REF_RATE * (lv - ref[bt])
                        ref_f[bt] += _REF_RATE * (fq - ref_f[bt])
                    continue
                if lock[bt]:                                # just released: its echo may not press it again,
                    lock[bt] -= 1                           # a tone back near the held level may
                    if lv < lock_db[bt]:
                        continue
                if press[i, bt]:
                    held[bt], age[bt], lock[bt] = True, 0, 0
                    ref[bt], ref_f[bt] = lv, freq[i, bt]
                    self._presses[bt] = True
