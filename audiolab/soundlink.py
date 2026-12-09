"""Sound link: a data modem for speaker -> room -> microphone (numpy only, no Qt).

Signal. 66 subcarriers 200 Hz apart, 1600 ... 14600 Hz (each one's main lobe stays inside 1.5-14.7 kHz; nothing
under 1.4 kHz, where the controller's button tones live, nor at or above 15 kHz). Every SLOT_S (10 ms) each
subcarrier sends one complex symbol (QAM, Gray-coded, unit mean energy) shaped by a Hann pulse two slots long
(overlapping pulses add to a constant envelope), so a subcarrier's spectrum is +-100 Hz wide and its neighbours
hardly overlap it. Carrier phases count from the transmitter's sample 0 (f x SLOT_S is a whole number, so every
slot starts in phase). Total RMS level_db (20 log10 RMS, full scale 1.0; -30 by default).

The room. A 10 ms symbol is far shorter than the room's echo (RT60 0.3-0.5 s): every subcarrier hears its own
earlier symbols for half a second. That echo is not noise: the receiver measures the room's impulse response once
(the sounding), turns it into each subcarrier's echo taps (one per slot, 0.6 s), and subtracts the echo of the
symbols it has already decided before deciding the next (a decision-feedback equalizer per subcarrier). Where the
receive window (also a Hann pulse) starts is chosen from the measured echo, so the next symbol barely reaches into it.

Start-up (one-way: the PC that plays also listens, so the transmitter learns the plan from its own receiver).
1. Sounding: a multitone over 1.4-14.8 kHz (one tone every fs / 32768 Hz, 100 Hz raised-cosine band edges),
   periodic with P = 32768 samples, played for four periods, the last one sign-flipped (the marker; 50 ms
   crossfades and fades, so no clicks and no spread out of the band). The receiver
   finds it by its periodicity, measures the speaker clock against the mic's from the period length and the
   phase drift between periods (to well under 1 ppm), the room's impulse response from two steady periods, and
   the noise from their difference.
2. Training: right after the sounding the transmitter sends known slots (pseudo-random QPSK, the "idle" pattern)
   until it has a plan. The receiver equalizes them, measures each subcarrier's signal to noise-and-echo ratio,
   and makes the `LinkPlan`: bits per subcarrier (0, 1, 2, 4 or 6 = off, BPSK, QPSK, 16-QAM, 64-QAM) for a
   symbol error rate around 1e-4 with a margin, and 8 pilot subcarriers (known symbols, every eighth).
3. The game hands `receiver.plan` to `transmitter.set_plan`; data starts with the next slot.

Packets. Each packet starts at a slot boundary (a small packet never waits for anything to fill): a 12-byte header
(0xA5, length, sequence, CRC-16 of those; Reed-Solomon RS(12, 6) over GF(256), corrects 3 bytes), then the payload
and its CRC-32 in Reed-Solomon codewords of up to 255 bytes with about 1/8 parity (corrects a sixteenth of the
bytes). The bits fill the slots' data subcarriers in frequency order (a wrong symbol touches at most two bytes),
scrambled by a per-slot pseudo-random pattern; the last slot's unused bits are random. A slot with nothing to send
is an idle slot (the known pattern), which the receiver also uses to keep refining its echo taps. A packet is
delivered only when every codeword decodes and its CRC-32 matches; otherwise it is dropped and counted.

Tracking. The receiver resamples the mic to the transmitter's clock as the sounding measured it (32-tap windowed
sinc), follows what is left of the drift with a slow first-order timing loop on the phase slope across frequency,
and adapts each subcarrier's taps from known and decided symbols (normalised LMS, after the first 0.6 s of data).
"""

from __future__ import annotations

import math
import zlib
from collections import deque
from dataclasses import dataclass, field

import numpy as np

SLOT_S = 0.01                   # one symbol per subcarrier per slot
BIN_HZ = 50.0                   # analysis bins: fs / (2 x slot)
SUB_STEP = 4                    # bins between subcarriers (200 Hz)
SUB_BINS = np.arange(32, 293, SUB_STEP)                 # 1600 ... 14600 Hz
SUB_HZ = SUB_BINS * BIN_HZ
N_SUB = len(SUB_BINS)                                   # 66
PILOTS = np.arange(4, N_SUB, 8)                         # 8 pilot subcarriers
BAND_HZ = (1400.0, 14800.0)       # the sounding (and nothing of the link outside it)
EDGE_HZ = 100.0                    # the sounding's raised-cosine edges
SOUND_N = 32768                 # sounding period (samples)
SOUND_PERIODS = 4               # warm-up, two measured, the sign-flipped marker
FADE_S = 0.05                  # the sounding's fades and sign flip: slow enough to keep its spectrum in band
TAPS_S = 0.6                    # echo kept per subcarrier
BITS = (0, 1, 2, 4, 6)          # loadings: off, BPSK, QPSK, 16-QAM, 64-QAM
NEED_DB = {1: 9.6, 2: 12.6, 4: 19.8, 6: 26.0}           # SINR for a symbol error rate ~1e-4
MARGIN_DB = 3.0
TRAIN_SLOTS = 40
DEFAULT_LEVEL_DB = -30.0
MAX_PAYLOAD = 4096
MIN_FS = 44100


class LinkError(ValueError):
    """A setting or input the link can't use (the message is for the user)."""


def _rate(fs) -> int:
    if not isinstance(fs, (int, np.integer)) or fs < MIN_FS or fs % 100:
        raise LinkError(f"The sound link needs a sample rate of {MIN_FS} Hz or more (a multiple of 100), not {fs!r}.")
    return int(fs)


# ------------------------------------------------------------------------------------------------- GF(256), RS

_EXP = np.zeros(512, np.int64)
_LOG = np.zeros(256, np.int64)
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
_EXP[255:510] = _EXP[:255]


def _gmul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else int(_EXP[_LOG[a] + _LOG[b]])


def _gdiv(a: int, b: int) -> int:
    return 0 if a == 0 else int(_EXP[(_LOG[a] - _LOG[b]) % 255])


def _poly_eval(p: list, x: int) -> int:
    """p low order first."""
    y = 0
    for c in reversed(p):
        y = _gmul(y, x) ^ c
    return y


_GEN: dict[int, np.ndarray] = {}


def _generator(nsym: int) -> np.ndarray:
    if nsym not in _GEN:
        g = [1]
        for i in range(nsym):                        # (x - a^i), high order first
            g = [c ^ _gmul(d, int(_EXP[i])) for c, d in zip(g + [0], [0] + g)]
        _GEN[nsym] = np.array(g, np.int64)
    return _GEN[nsym]


def rs_encode(msg: bytes, nsym: int) -> bytes:
    """Systematic Reed-Solomon over GF(256) (0x11d, first root a^0): msg + nsym parity bytes."""
    gen = _generator(nsym)
    g_log = np.where(gen[1:] > 0, _LOG[gen[1:]], -1)
    rem = np.zeros(nsym, np.int64)
    for byte in msg:
        fb = byte ^ int(rem[0])
        rem[:-1] = rem[1:]
        rem[-1] = 0
        if fb:
            rem ^= np.where(g_log >= 0, _EXP[(g_log + _LOG[fb]) % 255], 0)
    return bytes(msg) + bytes(rem.astype(np.uint8))


def rs_decode(code: bytes, nsym: int) -> bytes | None:
    """The message, corrected (up to nsym / 2 byte errors), or None when it can't be corrected."""
    r = np.frombuffer(bytes(code), np.uint8).astype(np.int64)
    n = len(r)
    nz = np.nonzero(r)[0]
    if len(nz):
        logs = (_LOG[r[nz]][None, :] + np.arange(nsym)[:, None] * (n - 1 - nz)[None, :]) % 255
        synd = np.bitwise_xor.reduce(_EXP[logs], axis=1)
    else:
        synd = np.zeros(nsym, np.int64)
    if not synd.any():
        return bytes(code[:n - nsym])
    s = [int(v) for v in synd]
    c, b, ell, m, bb = [1], [1], 0, 1, 1                # Berlekamp-Massey, low order first
    for k in range(nsym):
        d = s[k]
        for i in range(1, ell + 1):
            if i < len(c):
                d ^= _gmul(c[i], s[k - i])
        if d == 0:
            m += 1
            continue
        coef = _gdiv(d, bb)
        t = c[:]
        shifted = [0] * m + [_gmul(coef, v) for v in b]
        c = [(c[i] if i < len(c) else 0) ^ (shifted[i] if i < len(shifted) else 0)
             for i in range(max(len(c), len(shifted)))]
        if 2 * ell <= k:
            ell, b, bb, m = k + 1 - ell, t, d, 1
        else:
            m += 1
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    if len(c) - 1 != ell or 2 * ell > nsym:
        return None
    # Chien search: position j has locator X = a^(n-1-j); a root of c at X^-1
    cl = np.array(c, np.int64)
    pw = (n - 1 - np.arange(n))
    terms = np.where(cl[None, :] > 0,
                     _EXP[(_LOG[np.maximum(cl, 1)][None, :] - (pw[:, None] * np.arange(len(c))[None, :])) % 255], 0)
    pos = np.nonzero(np.bitwise_xor.reduce(terms, axis=1) == 0)[0]
    if len(pos) != ell:
        return None
    omega = [0] * nsym                                  # S(x) c(x) mod x^nsym
    for i, si in enumerate(s):
        for jj, cj in enumerate(c):
            if i + jj < nsym:
                omega[i + jj] ^= _gmul(si, cj)
    dc = [c[i] if i % 2 == 1 else 0 for i in range(1, len(c))]   # formal derivative
    out = r.copy()
    for j in pos:
        x = int(_EXP[(n - 1 - j) % 255])
        xi = _gdiv(1, x)
        den = _poly_eval(dc, xi)
        if den == 0:
            return None
        out[j] ^= _gmul(x, _gdiv(_poly_eval(omega, xi), den))
    fixed = bytes(out.astype(np.uint8))
    nz = np.nonzero(out)[0]
    logs = (_LOG[out[nz]][None, :] + np.arange(nsym)[:, None] * (n - 1 - nz)[None, :]) % 255
    if np.bitwise_xor.reduce(_EXP[logs], axis=1).any():
        return None
    return fixed[:n - nsym]


# ------------------------------------------------------------------------------------------------- packets

HEADER_INFO, HEADER_NSYM = 6, 6
HEADER_BITS = 8 * (HEADER_INFO + HEADER_NSYM)


def _parity(k: int) -> int:
    return max(8, 2 * math.ceil(k / 16))


def _chunks(total: int) -> list[int]:
    """Message bytes per Reed-Solomon codeword for a body of `total` bytes (each with _parity of it)."""
    n = 1
    while True:
        k = math.ceil(total / n)
        if k + _parity(k) <= 255:
            break
        n += 1
    sizes = [total // n + (1 if i < total % n else 0) for i in range(n)]
    return sizes


def body_bytes(length: int) -> int:
    return sum(k + _parity(k) for k in _chunks(length + 4))


def packet_bits(length: int) -> int:
    return HEADER_BITS + 8 * body_bytes(length)


def frame_packet(payload: bytes, seq: int) -> np.ndarray:
    """The packet as bits (uint8 0/1): header codeword, then the body codewords."""
    n = len(payload)
    head = bytes([0xA5, n & 0xFF, n >> 8, seq & 0xFF])
    head += (zlib.crc32(head) & 0xFFFF).to_bytes(2, "little")
    out = [rs_encode(head, HEADER_NSYM)]
    data = bytes(payload) + zlib.crc32(payload).to_bytes(4, "little")
    at = 0
    for k in _chunks(len(data)):
        out.append(rs_encode(data[at:at + k], _parity(k)))
        at += k
    return np.unpackbits(np.frombuffer(b"".join(out), np.uint8))


def parse_header(bits: np.ndarray) -> tuple[int, int] | None:
    """(length, seq) from a header's bits, or None."""
    head = rs_decode(np.packbits(bits[:HEADER_BITS]).tobytes(), HEADER_NSYM)
    if head is None or head[0] != 0xA5 or (zlib.crc32(head[:4]) & 0xFFFF) != int.from_bytes(head[4:6], "little"):
        return None
    n = head[1] | head[2] << 8
    return (n, head[3]) if n <= MAX_PAYLOAD else None


def parse_body(bits: np.ndarray, length: int) -> bytes | None:
    raw = np.packbits(bits[:8 * body_bytes(length)]).tobytes()
    data, at = b"", 0
    for k in _chunks(length + 4):
        part = rs_decode(raw[at:at + k + _parity(k)], _parity(k))
        if part is None:
            return None
        data += part
        at += k + _parity(k)
    payload, crc = data[:length], data[length:length + 4]
    return payload if zlib.crc32(payload).to_bytes(4, "little") == crc else None


# ------------------------------------------------------------------------------------------------- QAM

def _gray(i):
    return i ^ (i >> 1)


def _axis(m: int):
    """Levels (index -> value) and Gray labels for one axis with m bits."""
    n = 1 << m
    idx = np.arange(n)
    inv = np.zeros(n, np.int64)                         # label -> index
    inv[_gray(idx)] = idx
    return 2 * idx - (n - 1), inv


_AXES = {m: _axis(m) for m in (1, 2, 3)}
_QAM_SCALE = {1: 1.0, 2: 1 / math.sqrt(2), 4: 1 / math.sqrt(10), 6: 1 / math.sqrt(42)}


def qam_map(bits: np.ndarray, b: int) -> np.ndarray:
    """bits (count, b) -> unit-energy symbols."""
    if b == 1:
        return np.where(bits[:, 0] == 1, 1.0, -1.0).astype(complex)
    m = b // 2
    w = 1 << np.arange(m - 1, -1, -1)
    levels, inv = _AXES[m]
    re = levels[inv[bits[:, :m] @ w]]
    im = levels[inv[bits[:, m:] @ w]]
    return (re + 1j * im) * _QAM_SCALE[b]


def qam_decide(z: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Nearest points and their bits (count, b)."""
    if b == 1:
        bit = (z.real > 0).astype(np.uint8)
        return np.where(bit == 1, 1.0, -1.0).astype(complex), bit[:, None]
    m = b // 2
    n = 1 << m
    s = _QAM_SCALE[b]
    ir = np.clip(np.rint((z.real / s + n - 1) / 2), 0, n - 1).astype(np.int64)
    ii = np.clip(np.rint((z.imag / s + n - 1) / 2), 0, n - 1).astype(np.int64)
    points = ((2 * ir - (n - 1)) + 1j * (2 * ii - (n - 1))) * s
    shifts = np.arange(m - 1, -1, -1)
    bits = np.concatenate([(_gray(ir)[:, None] >> shifts) & 1, (_gray(ii)[:, None] >> shifts) & 1], axis=1)
    return points, bits.astype(np.uint8)


_PN = np.random.default_rng(20261203)
PN_QPSK = (_PN.integers(0, 2, (1024, N_SUB)) * 2 - 1 + 1j * (_PN.integers(0, 2, (1024, N_SUB)) * 2 - 1)) \
    / math.sqrt(2)                                      # the idle / pilot pattern, per slot mod 1024
PN_BITS = _PN.integers(0, 2, (1024, 6 * N_SUB)).astype(np.uint8)  # scrambler, per slot mod 1024


# ------------------------------------------------------------------------------------------------- plan

@dataclass(frozen=True)
class LinkPlan:
    """What the transmitter needs from the receiver's sounding: bits per subcarrier (0 = off; pilots carry known
    symbols and count 0), the sample rate, and for the record the measured SINR per subcarrier and clock."""
    fs: int
    bits: tuple
    snr_db: tuple = ()
    clock_ppm: float = 0.0

    @property
    def id(self) -> int:
        return zlib.crc32(bytes(self.bits) + self.fs.to_bytes(4, "little")) & 0xFFFF

    @property
    def active(self) -> np.ndarray:
        a = np.array(self.bits) > 0
        a[PILOTS] = True
        return a

    @property
    def slot_bits(self) -> int:
        return int(sum(self.bits))

    @property
    def raw_kbps(self) -> float:
        return self.slot_bits / SLOT_S / 1000

    def to_dict(self) -> dict:
        return {"fs": self.fs, "bits": list(self.bits), "slot_bits": self.slot_bits,
                "raw_kbps": round(self.raw_kbps, 2), "snr_db": [round(v, 1) for v in self.snr_db],
                "clock_ppm": round(self.clock_ppm, 1), "id": self.id}


@dataclass
class _Layout:
    """Where each data subcarrier's bits sit in a slot's bit string, grouped by loading."""
    groups: list = field(default_factory=list)         # (b, subcarrier indexes, bit offsets (count, b))

    @classmethod
    def of(cls, plan: LinkPlan) -> _Layout:
        bits = np.array(plan.bits)
        starts = np.concatenate([[0], np.cumsum(bits)[:-1]])
        out = cls()
        for b in BITS[1:]:
            ks = np.nonzero(bits == b)[0]
            if len(ks):
                out.groups.append((b, ks, starts[ks][:, None] + np.arange(b)[None, :]))
        return out


# ------------------------------------------------------------------------------------------------- shared pieces

class _Grid:
    def __init__(self, fs: int):
        self.fs = _rate(fs)
        self.T = round(fs * SLOT_S)
        self.N = 2 * self.T
        n = np.arange(self.N)
        self.win = 0.5 - 0.5 * np.cos(2 * math.pi * n / self.N)       # sums to 1 at hop T
        self.P = SOUND_N
        self.fade = round(FADE_S * fs)
        f = np.fft.rfftfreq(self.P, 1 / fs)
        self.sound_bins = np.nonzero((f > BAND_HZ[0]) & (f < BAND_HZ[1]))[0]
        fb = f[self.sound_bins]
        self.edge = 0.5 - 0.5 * np.cos(math.pi * np.clip(np.minimum(fb - BAND_HZ[0], BAND_HZ[1] - fb) / EDGE_HZ, 0, 1))
        k = np.arange(len(self.sound_bins))
        spec = np.zeros(self.P // 2 + 1, complex)
        spec[self.sound_bins] = self.edge * np.exp(1j * math.pi * k * k / len(k))  # Newman phases: low crest
        s = np.fft.irfft(spec, self.P)
        self.sound = s / math.sqrt(float(np.mean(s * s)))               # unit RMS, one period

    def sounding(self, rms: float) -> np.ndarray:
        """The whole sounding: four periods, faded in, the last one sign-flipped, faded out."""
        x = np.tile(self.sound, SOUND_PERIODS) * rms
        r = 0.5 - 0.5 * np.cos(math.pi * (np.arange(self.fade) + 0.5) / self.fade)
        x[:self.fade] *= r
        at = (SOUND_PERIODS - 1) * self.P
        x[at:at + self.fade] *= 1 - 2 * r
        x[at + self.fade:] *= -1
        x[-self.fade:] *= r[::-1]
        return x

    @property
    def origin(self) -> int:
        """Transmitter sample where slot 0 starts (after the sounding)."""
        return SOUND_PERIODS * self.P


def _amplitude(rms: float, n_active: int) -> float:
    """Per-subcarrier peak amplitude for unit-energy symbols with this total RMS (Hann pulses at half overlap
    have a mean squared envelope sum of 0.75)."""
    return rms / math.sqrt(0.375 * n_active)


# ------------------------------------------------------------------------------------------------- transmitter

class Transmitter:
    """Payloads -> sound. Starts with the sounding, then idle slots; `set_plan` (from the receiver) starts data.
    `send(payload)` queues a packet (sent back to back, each from the next slot boundary); `render(n)` gives n
    float32 samples for the audio callback; `sound()` plays the sounding again (the link must be planned again)."""

    def __init__(self, fs: int = 48000, level_db: float = DEFAULT_LEVEL_DB):
        self.g = _Grid(fs)
        if not isinstance(level_db, (int, float, np.floating)) or not -90 <= level_db <= -6:
            raise LinkError(f"The link's level must be -90 to -6 dB, not {level_db!r}.")
        self.rms = 10 ** (level_db / 20)
        self.plan: LinkPlan | None = None
        self._layout: _Layout | None = None
        self._queue: deque = deque()
        self._seq = 0
        self._n = 0                                     # samples rendered
        self._pend = np.zeros(0)                        # samples from self._n on, already summed
        self._start(0)
        self.sent: list = []                            # (seq, length, first slot, slots) per packet started

    def _start(self, at: int) -> None:
        self._t0 = at                                   # sounding start
        self._slot = 0                                  # next slot to make
        self._add(at, self.g.sounding(self.rms))
        self.plan, self._layout = None, None
        self._amp = _amplitude(self.rms, N_SUB)
        self._bits, self._pos = None, 0

    def _add(self, at: int, x: np.ndarray) -> None:
        off = at - self._n
        need = off + len(x)
        if need > len(self._pend):
            self._pend = np.concatenate([self._pend, np.zeros(need - len(self._pend))])
        self._pend[off:off + len(x)] += x

    def set_plan(self, plan: LinkPlan) -> None:
        if plan.fs != self.g.fs:
            raise LinkError(f"The plan is for {plan.fs} Hz, the speakers run at {self.g.fs} Hz.")
        self.plan, self._layout = plan, _Layout.of(plan)

    def sound(self) -> None:
        """Play the sounding again from the next slot boundary."""
        self._start(self._t0 + self.g.origin + self._slot * self.g.T)
        self._queue.clear()

    def send(self, payload: bytes) -> int:
        """Queue a packet; returns its sequence number (0-255)."""
        payload = bytes(payload)
        if not 1 <= len(payload) <= MAX_PAYLOAD:
            raise LinkError(f"A packet carries 1-{MAX_PAYLOAD} bytes, not {len(payload)}.")
        seq = self._seq
        self._seq = (self._seq + 1) & 0xFF
        self._queue.append((payload, seq))
        return seq

    @property
    def queued(self) -> int:
        return len(self._queue) + (self._bits is not None)

    def render(self, n: int) -> np.ndarray:
        g = self.g
        while self._t0 + g.origin + self._slot * g.T < self._n + n:
            self._make_slot()
        out = self._pend[:n]
        if len(out) < n:
            out = np.concatenate([out, np.zeros(n - len(out))])
        self._pend = self._pend[n:]
        self._n += n
        return out.astype(np.float32)

    def _make_slot(self) -> None:
        g, s = self.g, self._slot
        x = PN_QPSK[s % 1024].copy()                    # idle pattern (and the pilots)
        if self.plan is not None:
            x[~self.plan.active] = 0
            if self._bits is None and self._queue:
                payload, seq = self._queue.popleft()
                self._bits, self._pos = frame_packet(payload, seq), 0
                self.sent.append((seq, len(payload), s, math.ceil(len(self._bits) / self.plan.slot_bits)))
            if self._bits is not None:
                nb = self.plan.slot_bits
                chunk = self._bits[self._pos:self._pos + nb]
                if len(chunk) < nb:
                    chunk = np.concatenate([chunk, np.random.randint(0, 2, nb - len(chunk)).astype(np.uint8)])
                self._pos += nb
                if self._pos >= len(self._bits):
                    self._bits = None
                chunk = chunk ^ PN_BITS[s % 1024, :nb]
                for b, ks, offs in self._layout.groups:
                    x[ks] = qam_map(chunk[offs], b)
        spec = np.zeros(g.N // 2 + 1, complex)
        spec[SUB_BINS] = x * (self._amp * g.N / 2)
        self._add(self._t0 + g.origin + s * g.T, np.fft.irfft(spec, g.N) * g.win)
        self._slot += 1


# ------------------------------------------------------------------------------------------------- receiver

_RS_TAPS = 32
_RS_PHASES = 512


def _kernel() -> np.ndarray:
    """Windowed-sinc interpolation taps (cut-off 0.42 fs, Kaiser beta 8), one row per fractional position."""
    t = np.arange(-_RS_TAPS // 2 + 1, _RS_TAPS // 2 + 1)[None, :] - np.arange(_RS_PHASES + 1)[:, None] / _RS_PHASES
    w = np.i0(8.0 * np.sqrt(np.clip(1 - (t / (_RS_TAPS / 2)) ** 2, 0, 1))) / np.i0(8.0)
    k = np.sinc(0.84 * t) * w
    return k / k.sum(axis=1, keepdims=True)


_K = _kernel()


def _resample(x: np.ndarray, x0: int, pos: np.ndarray) -> np.ndarray:
    """x (whose first sample is index x0) at fractional indexes pos (windowed sinc)."""
    i = np.floor(pos).astype(np.int64)
    ph = np.rint((pos - i) * _RS_PHASES).astype(np.int64)
    idx = (i - x0)[:, None] + np.arange(-_RS_TAPS // 2 + 1, _RS_TAPS // 2 + 1)[None, :]
    return np.einsum("ij,ij->i", x[idx], _K[ph])


@dataclass
class Packet:
    payload: bytes
    time: float          # seconds from the first sample fed to the end of the packet's last slot
    snr_db: float        # mean signal to noise-and-echo ratio over its slots
    seq: int


class Receiver:
    """Mic samples -> `Packet`s. Finds the sounding by itself (any time, also again later), trains on the idle
    slots after it and then offers `plan` (give it to the transmitter). `feed(samples)` returns the packets
    decoded; `stats()` the link's state."""

    MU = (0.1, 0.05)                # tap adaptation step: idle (known) slots, data slots
    PLL = (0.005, 0.0)              # timing loop gains

    def __init__(self, fs: int = 48000):
        self.g = _Grid(fs)
        self.fs = self.g.fs
        self._raw = np.zeros(0)
        self._raw0 = 0                                  # absolute index of _raw[0]
        self._fed = 0
        self._next_detect = 2 * self.g.P + 64
        self._seen_periodic = False
        self.state = "searching"
        self.plan: LinkPlan | None = None
        self._layout = None
        self.packets_ok = self.packets_bad = 0
        self.bytes_ok = 0
        self._t_lock = None
        self.clock_ppm = 0.0
        self._sinr = np.full(N_SUB, np.nan)

    # -------------------------------------------------------------------------------- input

    def feed(self, samples) -> list[Packet]:
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim == 2:
            x = x.mean(axis=1)
        x = np.where(np.isfinite(x), x, 0.0)
        self._raw = np.concatenate([self._raw, x])
        self._fed += len(x)
        out: list[Packet] = []
        while self._fed >= self._next_detect:
            self._detect(self._next_detect)
            self._next_detect += self.g.P // 2
        if self.state in ("training", "ready"):
            out += self._run()
        keep = self._fed - 4 * self.g.P                 # the sounding's measured periods lie up to ~3.3 P back
        if self.state in ("training", "ready"):
            keep = min(keep, int(self._need_from) - 64)
        if keep > self._raw0:
            self._raw = self._raw[keep - self._raw0:]
            self._raw0 = keep
        return out

    def _seg(self, a: int, b: int) -> np.ndarray:
        return self._raw[a - self._raw0:b - self._raw0]

    # -------------------------------------------------------------------------------- the sounding

    @staticmethod
    def _xcorr(a: np.ndarray, b: np.ndarray, m: int) -> tuple[float, int, np.ndarray]:
        """Normalised correlation of a against b (len(a) + 2m) at lags 0 .. 2m: (peak, its lag, all)."""
        n = 1 << int(math.ceil(math.log2(len(b) + len(a))))
        c = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)[:2 * m + 1]
        e = math.sqrt(float(np.dot(a, a)) * float(np.dot(b[m:m + len(a)], b[m:m + len(a)]))) + 1e-30
        i = int(np.argmax(np.abs(c)))
        return float(c[i]) / e, i, c

    def _detect(self, end: int) -> None:
        """Periodicity of the P samples before `end` against the P before them (+-0.1 %): first at a quarter
        rate (sums of four samples keep a periodic signal periodic, at a sixteenth of the cost), then exactly."""
        g, m, q = self.g, 48, 4
        if end - 2 * g.P - m < self._raw0:
            return
        a = self._seg(end - g.P, end)
        b = self._seg(end - 2 * g.P - m, end - g.P + m)
        rho, _, _ = self._xcorr(a.reshape(-1, q).sum(axis=1), b.reshape(-1, q).sum(axis=1), m // q)
        if abs(rho) < 0.3:
            return
        rho, i, c = self._xcorr(a, b, m)
        if rho > 0.6:
            self._seen_periodic = True
        elif rho < -0.6 and self._seen_periodic:
            self._seen_periodic = False
            self._sounding(end, i, c)

    def _sounding(self, end: int, i: int, c: np.ndarray) -> None:
        g, m = self.g, 48
        # coarse rx samples per tx sample, from the lag of the periods
        if 0 < i < len(c) - 1:
            d = 0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1])
        else:
            d = 0.0
        p_rx = g.P + m - (i + d)
        rho = p_rx / g.P
        # where the flip happened: + to - in y[n] y[n - P] (smoothed)
        lo = end - 2 * g.P
        y = self._seg(lo - round(p_rx), end)
        k = round(p_rx)
        prod = y[k:] * y[:-k]
        sm = np.convolve(prod, np.ones(g.T) / g.T, mode="same")
        cs = np.cumsum(sm)
        flip = lo + int(np.argmax(cs))                  # the sum peaks where the product turns negative
        # tx sample u -> rx position flip + (u - 3P) rho; measure in tx samples [P - D, 3P - D)
        dmar = round(0.09 * self.fs)
        for _ in range(2):
            u = np.arange(g.P - dmar, 3 * g.P - dmar)
            pos = flip + (u - 3 * g.P) * rho
            if pos[0] - 20 < self._raw0 or pos[-1] + 20 >= self._fed:
                return
            seg = _resample(self._raw, self._raw0, pos)
            y2, y3 = np.fft.rfft(seg[:g.P]), np.fft.rfft(seg[g.P:])
            bins = g.sound_bins
            ph = np.angle(y3[bins] * np.conj(y2[bins]))
            wgt = np.abs(y2[bins]) * np.abs(y3[bins])
            f = bins / g.P                                # cycles per sample
            slope = float(np.sum(wgt * f * ph) / np.sum(wgt * f * f))   # y3 = y2 e^{j 2 pi f s}: advanced by s
            rho *= 1 - slope / (2 * math.pi * g.P)
        ref = np.fft.rfft(np.roll(g.sound, -(g.P - dmar)))
        h_spec = np.zeros_like(y2)
        # its spectrum is tapered at the band's edges; tapering h again keeps noise and ringing down there
        h_spec[bins] = (y2[bins] + y3[bins]) / 2 / ref[bins] * g.edge ** 2
        h = np.fft.irfft(h_spec, g.P)
        # put the arrival (first strong part before the peak) at PRE samples
        pk = int(np.argmax(np.abs(h)))
        env = np.abs(h)
        back = np.arange(pk - round(0.02 * self.fs), pk + 1) % g.P
        first = back[np.argmax(env[back] > 0.2 * env[pk])]
        pre = round(0.002 * self.fs)
        shift = (first - pre) % g.P
        if shift > g.P // 2:
            shift -= g.P
        h = np.roll(h, -shift)
        self._u2rx = (flip + shift * rho, rho)           # rx position of tx sample 3P (sounding's flip), ratio
        self.clock_ppm = (1 / rho - 1) * 1e6
        noise = seg[g.P:] - seg[:g.P]
        self._setup(h[:round(TAPS_S * self.fs) + g.N], noise)

    # -------------------------------------------------------------------------------- equalizer set-up

    def _taps(self, h: np.ndarray, off: int) -> np.ndarray:
        """Echo taps c[k, d, j]: what a unit symbol on subcarrier k + d (d = -1, 0, 1) in slot 0 gives subcarrier
        k's receive window of slot j (j = -2 .. J; index j + 2). Three probes, every third subcarrier each, so a
        neighbour's output is its crosstalk from one subcarrier only."""
        g = self.g
        jn = round(TAPS_S / SLOT_S)
        c = np.zeros((N_SUB, 3, jn + 3), complex)
        span = (jn + 4) * g.T + g.N
        n = 1 << int(math.ceil(math.log2(span + len(h) + g.N)))
        hs = np.fft.rfft(h, n)
        for r in range(3):
            spec = np.zeros(g.N // 2 + 1, complex)
            ks = np.arange(r, N_SUB, 3)
            spec[SUB_BINS[ks]] = _amplitude(1.0, N_SUB) * g.N / 2   # the sounding's level is in h
            pulse = np.fft.irfft(spec, g.N) * g.win
            y = np.concatenate([np.zeros(2 * g.T), np.fft.irfft(np.fft.rfft(pulse, n) * hs, n)])  # 2T = slot 0
            starts = 2 * g.T + np.arange(-2, jn + 1) * g.T + off
            frames = np.lib.stride_tricks.sliding_window_view(y, g.N)[np.maximum(starts, 0)]
            out = np.fft.rfft(frames * g.win, axis=1)[:, SUB_BINS].T * (4 / g.N)    # (k, j)
            for d in (-1, 0, 1):
                src = ks[(ks + d >= 0) & (ks + d < N_SUB)]
                c[src + d, 1 - d] = out[src + d]          # subcarrier src + d hears src: offset -d
        return c

    def _demod(self, frame: np.ndarray) -> np.ndarray:
        """Each subcarrier's complex amplitude in one receive window (a steady unit tone reads 1)."""
        return np.fft.rfft(frame * self.g.win)[SUB_BINS] * (4 / self.g.N)

    def _setup(self, h: np.ndarray, noise: np.ndarray) -> None:
        g = self.g
        # noise per subcarrier output: windows over the period difference (it holds twice the noise)
        frames = np.lib.stride_tricks.sliding_window_view(noise, g.N)[::g.T]
        nv = np.mean(np.abs(np.fft.rfft(frames * g.win, axis=1)[:, SUB_BINS] * (4 / g.N)) ** 2, axis=0) / 2
        best = None
        for off in range(-g.T // 2, g.T // 4 + 1, g.T // 8):
            c = self._taps(h, off)
            pre = np.sum(np.abs(c[:, :, :2]) ** 2, axis=(1, 2))        # what comes from the next slots
            q = np.median(np.abs(c[:, 1, 2]) ** 2 / (pre + nv + 1e-30))
            if best is None or q > best[0]:
                best = (q, off, c)
        _, self._off, c = best
        self._c = c[:, :, 2:]                           # j = 0 .. J (what's still to come is dropped)
        self._noise = nv
        self._hist = np.zeros((N_SUB + 2, self._c.shape[2] - 1), complex)   # decided symbols, padded, newest first
        self._slot = 0
        self._train = []
        self._sinr = np.full(N_SUB, np.nan)
        self.state, self.plan, self._layout = "training", None, None
        self._pll = 0.0                                 # timing correction (tx samples)
        self._rate = 0.0                                # its drift per slot
        self._need_from = self._pos_of(g.origin + self._off) - 64
        self._pkt = None
        self._t_lock = None

    def _pos_of(self, u) -> np.ndarray:
        """rx position of transmitter sample u (relative to the sounding's start)."""
        at, rho = self._u2rx
        return at + (np.asarray(u, dtype=np.float64) + self._pll - 3 * self.g.P) * rho

    # -------------------------------------------------------------------------------- slots

    def _run(self) -> list[Packet]:
        g = self.g
        out = []
        while True:
            u0 = g.origin + self._slot * g.T + self._off
            pos = self._pos_of(np.arange(u0, u0 + g.N))
            if pos[-1] + _RS_TAPS >= self._fed:
                break
            self._need_from = pos[0] - _RS_TAPS
            frame = _resample(self._raw, self._raw0, pos)
            out += self._one(self._demod(frame), (pos[-1] + 1) / self.fs)
            self._slot += 1
        return out

    def _one(self, y: np.ndarray, t: float) -> list[Packet]:
        s = self._slot
        c, hist = self._c, self._hist
        k = np.arange(N_SUB)
        past = np.stack([hist[k], hist[k + 1], hist[k + 2]], axis=1)  # subcarrier k-1, k, k+1 (padded)
        fb = np.einsum("kdj,kdj->k", c[:, :, 1:], past)
        c0 = c[:, 1, 0]
        act = self.plan.active if self.plan is not None else np.ones(N_SUB, bool)
        xk = np.where(act, PN_QPSK[s % 1024], 0)

        def now(z):
            """This slot's symbols: the known pattern if it is an idle slot, else the decisions."""
            dec, bits = self._decide(z, s)
            if self.plan is None or float(np.mean(np.abs(z - xk)[act] ** 2)) <= \
                    1.5 * float(np.mean(np.abs(z - dec)[act] ** 2)) + 1e-3:
                return xk, None, True
            return dec, bits, False

        x, bits, idle = now((y - fb) / c0)
        pad = np.concatenate([[0], x, [0]])
        cross = c[:, 0, 0] * pad[k] + c[:, 2, 0] * pad[k + 2]       # this slot's neighbours
        z = (y - fb - cross) / c0
        x, bits, idle = now(z)
        # adapt the taps (normalised LMS) with what was sent
        pad = np.concatenate([[0], x, [0]])
        reg = np.concatenate([np.stack([pad[k], pad[k + 1], pad[k + 2]], axis=1)[:, :, None], past], axis=2)
        e = y - np.einsum("kdj,kdj->k", c, reg)
        mu = (self.MU[0] if idle else self.MU[1]) if s >= round(TAPS_S / SLOT_S) else 0.0
        self._c = c + mu * e[:, None, None] * np.conj(reg) / (np.sum(np.abs(reg) ** 2, axis=(1, 2))[:, None, None]
                                                              + 1e-9)
        # timing from the phase slope over the known subcarriers
        kn = act                                        # known or decided symbols on every active subcarrier
        ph = np.angle(z[kn] * np.conj(x[kn]))
        f = SUB_HZ[kn] / self.fs
        w = np.abs(x[kn]) ** 2
        fm = np.average(f, weights=w)
        tau = float(np.sum(w * (f - fm) * ph) / (2 * math.pi * np.sum(w * (f - fm) ** 2) + 1e-30))
        tau = float(np.clip(tau, -2, 2))                # the window is late by tau samples
        self._rate -= self.PLL[1] * tau
        self._pll += self._rate - self.PLL[0] * tau
        self._hist = np.concatenate([pad[:, None], hist[:, :-1]], axis=1)
        err = np.abs(z - x) ** 2
        self._sinr = np.where(np.isnan(self._sinr), err, 0.9 * self._sinr + 0.1 * err)
        if self.state == "training":
            if s >= round(TAPS_S / SLOT_S):             # the sounding's own echo (not cancelled) has died away
                self._train.append(err)
            if len(self._train) >= TRAIN_SLOTS:
                self._make_plan()
            return []
        if idle or bits is None:
            return []
        snr = -10 * math.log10(float(np.mean(err[act])) + 1e-12)
        return self._parse(s, bits ^ PN_BITS[s % 1024, :len(bits)], t, snr)

    def _decide(self, z: np.ndarray, s: int):
        x = PN_QPSK[s % 1024].copy()
        if self.plan is None:
            return x, None
        x[~self.plan.active] = 0
        bits = np.zeros(self.plan.slot_bits, np.uint8)
        for b, ks, offs in self._layout.groups:
            pts, bb = qam_decide(z[ks], b)
            x[ks] = pts
            bits[offs] = bb
        return x, bits

    def _make_plan(self) -> None:
        err = np.mean(np.array(self._train[-TRAIN_SLOTS // 2:]), axis=0)
        sinr = -10 * np.log10(err + 1e-12)
        bits = np.zeros(N_SUB, np.int64)
        for b in BITS[1:]:
            bits[sinr - MARGIN_DB >= NEED_DB[b]] = b
        bits[PILOTS] = 0
        self.plan = LinkPlan(self.fs, tuple(int(v) for v in bits), tuple(float(v) for v in sinr), self.clock_ppm)
        self._layout = _Layout.of(self.plan)
        self.state = "ready" if self.plan.slot_bits >= HEADER_BITS else "poor"
        self._t_lock = self._fed / self.fs

    # -------------------------------------------------------------------------------- packets

    def _parse(self, s: int, bits: np.ndarray, t: float, snr: float) -> list[Packet]:
        nb = self.plan.slot_bits
        if self._pkt is None:
            head = parse_header(bits)
            if head is None:
                return []
            length, seq = head
            need = packet_bits(length)
            self._pkt = {"len": length, "seq": seq, "need": need, "bits": [bits], "snr": [snr], "slots": 1}
        else:
            self._pkt["bits"].append(bits)
            self._pkt["snr"].append(snr)
            self._pkt["slots"] += 1
        p = self._pkt
        if p["slots"] * nb < p["need"]:
            return []
        self._pkt = None
        allbits = np.concatenate(p["bits"])
        payload = parse_body(allbits[HEADER_BITS:], p["len"])
        if payload is None:
            self.packets_bad += 1
            return []
        self.packets_ok += 1
        self.bytes_ok += len(payload)
        return [Packet(payload, t, round(float(np.mean(p["snr"])), 1), p["seq"])]

    # -------------------------------------------------------------------------------- state

    def stats(self) -> dict:
        now = self._fed / self.fs
        up = now - self._t_lock if self._t_lock is not None else 0.0
        sinr = -10 * np.log10(self._sinr + 1e-12)
        return {"state": self.state, "lock": self.state == "ready",
                "goodput_kbps": round(self.bytes_ok * 8 / up / 1000, 2) if up > 0 else 0.0,
                "packets_ok": self.packets_ok, "packets_dropped": self.packets_bad,
                "loss": round(self.packets_bad / max(1, self.packets_ok + self.packets_bad), 4),
                "clock_ppm": round(self.clock_ppm, 1),
                "sinr_db": [None if np.isnan(v) else round(float(v), 1) for v in sinr],
                "bits": list(self.plan.bits) if self.plan else None,
                "raw_kbps": round(self.plan.raw_kbps, 2) if self.plan else 0.0}
