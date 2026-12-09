"""Secret chat: short text messages as near-ultrasonic sound (18-20 kHz), one lane per sender.

Porting spec, protocol v1 (LoRa-style chirp spread spectrum). A sender must match "Lanes" to "Coding" exactly;
"Receiver" describes this engine (any receiver that decodes these frames will do).

Lanes. 18000-20000 Hz splits into L = 2, 4 or 8 equal lanes of W = 2000 / L Hz; lane k (1-based) is centred
at fc = 18000 + (k - 0.5) W. Chirps sweep B = 0.8 W (800, 400, 200 Hz), leaving a 0.2 W guard between
neighbouring lanes' bands (a neighbour 30 dB louder still decodes). Chip rate = B chips/s.

Symbols. Spreading factor SF: fast 5, far 8. N = 2^SF chips, T = N / B s. Baseband instantaneous frequency,
t in [0, T):  upchirp of value s (0 <= s < N): f(t) = B frac(s/N + t/T) - B/2;  downchirp: f(t) = B/2 - B t/T.
Sent x(t) = A env(t) cos(phi(t)), phi = 2 pi * integral of (fc + f), never reset (continuous phase, constant
envelope). The sender smooths f with three centred moving averages of 2/3 chip each (removes the jumps'
splatter; receivers must not rely on it). A = 10^(level_db / 20). env: 20 ms raised-cosine fade in and out;
the sound starts 20 ms before the first preamble symbol and ends 20 ms after the last, continuing as upchirp
s = 0 there. Sampled at B chips/s an upchirp s is exp(j pi ((n+s)^2/N - (n+s))): multiplying by
exp(-j pi (n^2/N - n)) and an N-point FFT peaks at bin s; a downchirp, multiplied by the upchirp, at bin 0.

Frame. 8 upchirps s = 0 (preamble); sync word s1, s2 (upchirps); 2 downchirps; header block (8 symbols);
payload blocks. id = {2: 0, 4: 2, 8: 6}[L] + k - 1; s1 = N/8 (1 + id mod 7); s2 = N/8 (2 + 3 floor(id / 7)).

Bits. text = UTF-8, n = 1..64 bytes. body = text + CRC-16 of text (CCITT-FALSE: poly 0x1021, init 0xFFFF, no
reflection, no final XOR; high byte first), XORed byte by byte with w: w[0] = 0xFF, w[i+1] = (w[i] << 1 |
parity(w[i] & 0xB8)) & 0xFF. Each body byte gives its low nibble, then its high nibble. Header word (12 bits)
H = (n - 1) | c << 6, c = low 6 bits of CRC-8 (poly 0x07, init 0) over the bytes [n - 1, ctx], ctx = Lcode << 4 |
(k - 1) << 1 | mode (Lcode 0, 1, 2 for 2, 4, 8 lanes; mode 0 fast, 1 far); its nibbles H & 15, H >> 4 & 15, H >> 8.

Coding. Nibble d (d0 = least significant) -> codeword [d0, d1, d2, d3, d0^d1^d3, d0^d2^d3, d1^d2^d3] plus, for
(8,4), the XOR of those seven. Interleaver: K codewords of C bits -> C symbol values of K bits, value j's bit i
(i = 0 least significant) = bit j of codeword (i + j) mod K. Gray: value v is sent as shift s = gray^-1(v)
(gray(s) = s ^ s >> 1). Header block: K = SF - 2, C = 8 (Hamming (8,4)), codewords = the 3 header nibbles then
the first SF - 5 body nibbles, shift = 4 gray^-1(v) (reduced rate: only multiples of 4). Payload blocks: K = SF,
C = 7 fast (Hamming (7,4)) or 8 far, the remaining body nibbles in order, zero-padded to a multiple of SF.
On air: (8 + 4 + 8 + C ceil((2n + 4 - (SF - 5)) / SF)) T + 0.04 s.

Receiver (this engine). Per lane, an overlap-save FFT filter bank mixes to fc, low-passes (pass B/2 + 0.02 W,
stop W - B/2, ~70 dB Kaiser) and decimates to >= 2.4 W; chips are cubic-interpolated from that. Detect: back-to-
back N-chip dechirped windows, each normalised by its median power; sum of 4 has a peak > 5x the mean. Sync:
shift the grid so the preamble peaks at bin 0 and fit the peak's drift; find the two downchirps and the sync word
(+-2 bins). A path delayed by tau peaks in up windows at frequency + timing - tau B and in down windows at
frequency - timing + tau B, so the up power profile convolved with the down one peaks at 2 x frequency for every
room path; timing follows the strongest path. The frequency is known modulo N/2 bins, so each alias within
+-B/2 Hz (the CSS limit: about 3.5 and 1.7 m/s of movement for 4 and 8 lanes; 2 lanes stop at the 1.2 % search,
about 4 m/s) and +-1 symbol is scored by how well preamble, sync word and downchirps collect the preamble's echo
profile, each of the six windows on a log scale (log(1 + x): two clean preamble windows must not outvote the
rest). Clock offsets and movement scale time and frequency alike: eps = offset Hz / fc sets the symbol length
and chirp rate; refine on that grid until both offsets vanish, then take the fine frequency from the phase step
between identical preamble windows. Symbols are decided on power weighted by the echo profile (non-coherent
rake), the timing drift is fitted over the frame from each symbol's peak offset (Jacobsen), bits get max-log
LLRs and each codeword is decoded by soft maximum likelihood. A message is delivered only if the header's CRC-6,
the CRC-16 and UTF-8 all check. snr_db is the in-lane SNR (scaled from the filter's noise bandwidth, the
sender's own leakage removed; SNR_CAP_DB (30) means "at least that").
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


class ChatError(ValueError):
    """A message or setting the chat can't use; the text says why in plain English."""


BAND_HZ = (18_000.0, 20_000.0)
LANE_COUNTS = (2, 4, 8)
MODES = ("fast", "far")
MAX_BYTES = 64
DEFAULT_LEVEL_DB = -30.0

FILL = {2: 0.8, 4: 0.8, 8: 0.8}        # chirp bandwidth / lane width (the rest is guard band)
SF = {"fast": 5, "far": 8}             # spreading factor: 2**SF chips a symbol
CODEWORD = {"fast": 7, "far": 8}       # payload Hamming codeword bits (7,4) or (8,4); the header is always (8,4)
PREAMBLE = {"fast": 8, "far": 8}       # preamble upchirps
SMOOTH_CHIPS = 2.0                     # frequency jumps smoothed over this many chips (three moving averages)
FADE_S = 0.02                          # raised-cosine fade in and out
HEADER_SYMBOLS = 8
_THRESHOLD_DB = {("fast", 2): -3.3, ("fast", 4): -3.3, ("fast", 8): -3.2,      # in-lane SNR for 90 % of messages
                 ("far", 2): -12.1, ("far", 4): -12.2, ("far", 8): -12.2}     # (white noise; scratch/chat_bench.py)
_MAX_SHIFT = 0.012                     # largest time/frequency scaling searched (clock offset + ~4 m/s movement)
_SELF_SNR_DB = {"fast": 15.0, "far": 24.0}   # in-lane SNR a clean signal measures at (the smoothing's leakage)
SNR_CAP_DB = 30.0                     # Message.snr_db never exceeds this; reaching it means "at least this"

_DETECT_WINDOWS = 4                    # detection sums this many symbol windows
_DETECT_RATIO = 5.0                    # peak / mean bin power to call a preamble
_DOWN_RATIO = 6.0
_SYNC_RATIO = 3.0
_HZ_MARGIN = 0.02                      # filter passband margin beyond the chirp (fraction of the lane width)
DECODE_BLOCK_S = 10.0                  # decode() feeds a recording this many seconds at a time (bounded memory)
_GHOST_DB = 10.0                       # progress_across(): a frame this much weaker than one nearby is a ghost


# ---------------------------------------------------------------------------------------------------- the plan

@dataclass(frozen=True)
class Plan:
    """How the band is shared: `lanes` equal lanes (2, 4 or 8)."""

    lanes: int = 2

    def __post_init__(self):
        if self.lanes not in LANE_COUNTS:
            raise ChatError(f"The band splits into 2, 4 or 8 lanes, not {self.lanes!r}.")

    @property
    def lane_width_hz(self) -> float:
        return (BAND_HZ[1] - BAND_HZ[0]) / self.lanes

    @property
    def chirp_hz(self) -> float:
        """Bandwidth each lane's chirps sweep (also the chip rate, chips per second)."""
        return FILL[self.lanes] * self.lane_width_hz

    def check_lane(self, lane) -> int:
        if isinstance(lane, bool) or not isinstance(lane, (int, np.integer)) or not 1 <= lane <= self.lanes:
            raise ChatError(f"Lane must be 1 to {self.lanes}, not {lane!r}.")
        return int(lane)

    def centre_hz(self, lane: int) -> float:
        lane = self.check_lane(lane)
        return BAND_HZ[0] + (lane - 0.5) * self.lane_width_hz

    def lane_band(self, lane: int) -> tuple[float, float]:
        c = self.centre_hz(lane)
        return (c - self.chirp_hz / 2, c + self.chirp_hz / 2)

    def symbol_s(self, mode: str) -> float:
        return 2 ** SF[_check_mode(mode)] / self.chirp_hz

    def bit_rate(self, mode: str) -> float:
        mode = _check_mode(mode)
        return 4 * SF[mode] / CODEWORD[mode] / self.symbol_s(mode)

    def symbols(self, nbytes: int, mode: str) -> int:
        """Symbols on air for a message of `nbytes` UTF-8 bytes."""
        mode = _check_mode(mode)
        sf = SF[mode]
        rest = 2 * (nbytes + 2) - (sf - 5)
        blocks = max(0, -(-rest // sf))
        return PREAMBLE[mode] + 4 + HEADER_SYMBOLS + blocks * CODEWORD[mode]

    def seconds(self, text: str, mode: str) -> float:
        return self.symbols(len(_text_bytes(text)), mode) * self.symbol_s(mode) + 2 * FADE_S

    def threshold_db(self, mode: str) -> float:
        return _THRESHOLD_DB[(_check_mode(mode), self.lanes)]

    def check_rate(self, fs) -> None:
        _decimation(self, fs)


def _check_mode(mode) -> str:
    if mode not in MODES:
        raise ChatError(f"Mode must be 'fast' or 'far', not {mode!r}.")
    return mode


def _text_bytes(text) -> bytes:
    if not isinstance(text, str) or not text:
        raise ChatError("Type a message first: it is empty.")
    data = text.encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ChatError(f"The message is too long: {len(data)} bytes; at most {MAX_BYTES} (UTF-8).")
    return data


def _decimation(plan: Plan, fs) -> int:
    """Receiver decimation for this plan and rate (raises ChatError if the rate can't carry the band)."""
    if isinstance(fs, bool) or not isinstance(fs, (int, np.integer, float)) or not math.isfinite(fs) \
            or fs != int(fs):
        raise ChatError(f"Sample rate must be a whole number of hertz, not {fs!r}.")
    fs = int(fs)
    if fs < 44_100:
        raise ChatError(f"Secret chat needs a sample rate of at least 44100 Hz to carry 18-20 kHz; got {fs} Hz.")
    w = plan.lane_width_hz
    top = BAND_HZ[1] - w / 2
    d = 1
    while fs / d > 8 * w:
        d *= 2
    while top + fs / (2 * d) > fs / 2 - 50:
        d *= 2
    if fs / d < 2.4 * w:
        raise ChatError(f"Sample rate {fs} Hz can't carry the {plan.lanes}-lane chat.")
    return d


# ---------------------------------------------------------------------------------------------------- bits

def _crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE: polynomial 0x1021, initial 0xFFFF, no reflection, no final XOR."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _crc8(data: bytes) -> int:
    """CRC-8: polynomial 0x07, initial 0x00."""
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def _whitening(n: int) -> np.ndarray:
    """LFSR x^8+x^6+x^5+x^4+1 from 0xFF, one shift per byte: w[i+1] = (w[i] << 1 | parity(w[i] & 0xB8)) & 0xFF."""
    out = np.empty(n, np.uint8)
    w = 0xFF
    for i in range(n):
        out[i] = w
        w = ((w << 1) | (bin(w & 0xB8).count("1") & 1)) & 0xFF
    return out


def _hamming(c: int) -> np.ndarray:
    """(16, c) codewords: d0..d3, p0=d0^d1^d3, p1=d0^d2^d3, p2=d1^d2^d3 (and p3 = parity of all seven)."""
    d = (np.arange(16)[:, None] >> np.arange(4)) & 1
    d0, d1, d2, d3 = d.T
    cols = [d0, d1, d2, d3, d0 ^ d1 ^ d3, d0 ^ d2 ^ d3, d1 ^ d2 ^ d3]
    if c == 8:
        cols.append(d0 ^ d1 ^ d2 ^ d3 ^ cols[4] ^ cols[5] ^ cols[6])
    return np.stack(cols, axis=1).astype(np.int64)


_HAM = {7: _hamming(7), 8: _hamming(8)}
_HAM_SIGN = {c: (1 - 2 * h).T.astype(float) for c, h in _HAM.items()}      # (c, 16)


def _gray(v):
    return v ^ (v >> 1)


def _gray_inv(v):
    v = np.asarray(v, np.int64)
    s = v.copy()
    shift = v >> 1
    while np.any(shift):
        s ^= shift
        shift >>= 1
    return s


def _block(nibbles, k: int, c: int) -> np.ndarray:
    """k nibbles -> c symbol values of k bits: symbol j's bit i = bit j of codeword (i + j) mod k."""
    cw = _HAM[c][np.asarray(nibbles, np.int64)]            # (k, c)
    j = np.arange(c)[:, None]
    i = np.arange(k)[None, :]
    bits = cw[(i + j) % k, j]                              # (c, k)
    return (bits << i).sum(axis=1)


def _unblock(llr: np.ndarray) -> np.ndarray:
    """(c, k) bit LLRs (positive = 0) -> k nibbles, soft maximum-likelihood Hamming decoding."""
    c, k = llr.shape
    j = np.arange(c)[:, None]
    i = np.arange(k)[None, :]
    cw = np.empty((k, c))
    cw[(i + j) % k, j] = llr
    return np.argmax(cw @ _HAM_SIGN[c], axis=1)


def _context(plan: Plan, lane: int, mode: str) -> int:
    return LANE_COUNTS.index(plan.lanes) << 4 | (lane - 1) << 1 | MODES.index(mode)


def _sync_values(plan: Plan, lane: int, n: int) -> tuple[int, int]:
    ident = {2: 0, 4: 2, 8: 6}[plan.lanes] + lane - 1
    return n // 8 * (1 + ident % 7), n // 8 * (2 + 3 * (ident // 7))


def _header_word(nbytes: int, plan: Plan, lane: int, mode: str) -> int:
    check = _crc8(bytes([nbytes - 1, _context(plan, lane, mode)])) & 0x3F
    return (nbytes - 1) | check << 6


def _payload_nibbles(data: bytes) -> np.ndarray:
    body = np.frombuffer(data + _crc16(data).to_bytes(2, "big"), np.uint8) ^ _whitening(len(data) + 2)
    return np.stack([body & 15, body >> 4], axis=1).reshape(-1).astype(np.int64)


def _frame(data: bytes, plan: Plan, lane: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """(kinds, values): kind +1 upchirp with cyclic shift `value`, -1 downchirp."""
    sf = SF[mode]
    n = 2 ** sf
    c = CODEWORD[mode]
    s1, s2 = _sync_values(plan, lane, n)
    word = _header_word(len(data), plan, lane, mode)
    pay = _payload_nibbles(data)
    head = np.concatenate([[word & 15, word >> 4 & 15, word >> 8 & 15], pay[:sf - 5]])
    rest = pay[sf - 5:]
    blocks = -(-len(rest) // sf)
    rest = np.concatenate([rest, np.zeros(blocks * sf - len(rest), np.int64)])
    values = [np.zeros(PREAMBLE[mode], np.int64), [s1, s2, 0, 0], 4 * _gray_inv(_block(head, sf - 2, 8))]
    values += [_gray_inv(_block(rest[b * sf:(b + 1) * sf], sf, c)) for b in range(blocks)]
    values = np.concatenate(values).astype(np.int64)
    kinds = np.ones(len(values), np.int64)
    kinds[PREAMBLE[mode] + 2:PREAMBLE[mode] + 4] = -1
    return kinds, values


# ---------------------------------------------------------------------------------------------------- sending

def _box(x: np.ndarray, m: int) -> np.ndarray:
    """Centred moving average over m (odd) samples, ends held."""
    if m < 2:
        return x
    h = m // 2
    xp = np.concatenate([np.full(h, x[0]), x, np.full(h, x[-1])])
    cs = np.concatenate([[0.0], np.cumsum(xp)])
    return (cs[m:] - cs[:-m]) / m


def encode(text: str, plan: Plan, lane: int, fs: int, *, mode: str = "fast",
           level_db: float = DEFAULT_LEVEL_DB) -> np.ndarray:
    """The message as sound: float32 mono, peak `level_db` dBFS, faded in and out."""
    if not isinstance(plan, Plan):
        raise ChatError("plan must be a chat Plan.")
    data = _text_bytes(text)
    lane = plan.check_lane(lane)
    mode = _check_mode(mode)
    plan.check_rate(fs)
    fs = int(fs)
    if not isinstance(level_db, (int, float, np.floating)) or not math.isfinite(level_db) or level_db > 0:
        raise ChatError(f"Level must be 0 dBFS or quieter, not {level_db!r}.")
    kinds, values = _frame(data, plan, lane, mode)
    bw = plan.chirp_hz
    n = 2 ** SF[mode]
    sym = n / bw
    total = len(values) * sym + 2 * FADE_S
    t = np.arange(int(round(total * fs))) / fs - FADE_S          # seconds from the first preamble symbol
    q = np.floor(t / sym).astype(np.int64)
    u = t / sym - q
    inside = (q >= 0) & (q < len(values))
    qi = np.clip(q, 0, len(values) - 1)
    kind = np.where(inside, kinds[qi], 1)
    val = np.where(inside, values[qi], 0)
    f = np.where(kind > 0, bw * np.mod(val / n + u, 1.0) - bw / 2, bw / 2 - bw * u)
    m = max(1, int(round(SMOOTH_CHIPS / bw * fs / 3))) | 1
    for _ in range(3):
        f = _box(f, m)
    f += plan.centre_hz(lane)
    phase = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) * (np.pi / fs))])
    env = np.ones(len(t))
    nf = int(round(FADE_S * fs))
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(nf) + 0.5) / nf)
    env[:nf] = ramp
    env[-nf:] = ramp[::-1]
    return (10 ** (level_db / 20) * env * np.cos(phase)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- receiving

@dataclass
class Message:
    text: str
    lanes: int
    lane: int
    mode: str
    start_s: float
    end_s: float
    snr_db: float | None
    spare_db: float | None
    freq_offset_hz: float

    @property
    def snr_capped(self) -> bool:
        """snr_db reached SNR_CAP_DB: the real SNR, and so spare_db, is at least that."""
        return self.snr_db is not None and self.snr_db >= SNR_CAP_DB - 0.05

    def to_json(self) -> dict:
        def num(v, nd):
            return None if v is None or not math.isfinite(v) else round(float(v), nd)
        return {"text": self.text, "lanes": self.lanes, "lane": self.lane, "mode": self.mode,
                "start_s": num(self.start_s, 3), "end_s": num(self.end_s, 3), "snr_db": num(self.snr_db, 1),
                "spare_db": num(self.spare_db, 1), "snr_at_least": self.snr_capped,
                "freq_offset_hz": num(self.freq_offset_hz, 2) or 0.0}


class _FrontEnd:
    """Every lane's complex baseband (mixed down to the lane centre, low-passed, decimated), by overlap-save."""

    def __init__(self, plan: Plan, fs: int, centres: list[float]):
        self.fs = fs
        self.d = d = _decimation(plan, fs)
        w, bw = plan.lane_width_hz, plan.chirp_hz
        f_pass = bw / 2 + _HZ_MARGIN * w
        f_stop = w - bw / 2
        taps = 4.32 * fs / (f_stop - f_pass)                  # Kaiser, about 70 dB
        self.m1 = m1 = int(math.ceil(taps / d)) * d           # filter length - 1
        size = 16384
        while size < 3 * m1:
            size *= 2
        self.size = size
        self.k = k = size // d
        self.hop = size - m1
        n = np.arange(m1 + 1) - m1 / 2
        cut = (f_pass + f_stop) / 2 / fs
        h = 2 * cut * np.sinc(2 * cut * n) * np.kaiser(m1 + 1, 6.76)
        h /= h.sum()
        self.noise_hz = float(np.sum(h ** 2)) * fs           # the filter's noise bandwidth (a little over B)
        hf = np.fft.fft(h, size)
        self.hsel = np.concatenate([hf[:k // 2], hf[-k // 2:]]) * (k / size)
        self.kc = [int(round(c * size / fs)) for c in centres]
        self.fo = [c - kc * fs / size for c, kc in zip(centres, self.kc)]
        self.delay = m1 / 2                                   # input samples
        self.buf = np.zeros(m1)
        self.seg = 0                                          # padded index of the next segment
        self.bb = np.zeros((len(centres), 0), complex)
        self.j0 = 0                                           # global decimated index of bb[:, 0]

    def push(self, x: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf, x])
        outs = []
        while len(self.buf) >= self.size:
            spec = np.fft.rfft(self.buf[:self.size])
            q0 = self.seg                                       # output (unpadded) index of the first kept sample
            rows = []
            for kc, fo in zip(self.kc, self.fo):
                z = np.concatenate([spec[kc:kc + self.k // 2], spec[kc - self.k // 2:kc]]) * self.hsel
                z = np.fft.ifft(z)[self.m1 // self.d:]
                rot = (kc * (self.seg - self.m1)) % self.size
                q = q0 + self.d * np.arange(len(z))
                z *= np.exp(-2j * np.pi * (rot / self.size + np.mod(fo * q / self.fs, 1.0)))
                rows.append(z)
            outs.append(np.array(rows))
            self.buf = self.buf[self.hop:]
            self.seg += self.hop
        if outs:
            self.bb = np.concatenate([self.bb] + outs, axis=1)

    def t_avail(self) -> float:
        """Latest time (s) that can be interpolated."""
        return ((self.j0 + self.bb.shape[1] - 3) * self.d - self.delay) / self.fs

    def trim(self, t: float) -> None:
        j = int(math.floor((t * self.fs + self.delay) / self.d)) - 4 - self.j0
        if j > 4096:
            self.bb = self.bb[:, j:]
            self.j0 += j

    def sample(self, li: int, t: np.ndarray) -> np.ndarray:
        """Cubic Lagrange interpolation of lane li's baseband at times t (s); zero outside what is held."""
        p = (t * self.fs + self.delay) / self.d - self.j0
        i = np.floor(p).astype(np.int64)
        mu = p - i
        b = self.bb[li]
        n = len(b)
        out = np.zeros(t.shape, complex)
        wts = (-mu * (mu - 1) * (mu - 2) / 6, (mu + 1) * (mu - 1) * (mu - 2) / 2,
               -(mu + 1) * mu * (mu - 2) / 2, (mu + 1) * mu * (mu - 1) / 6)
        for o, wt in zip((-1, 0, 1, 2), wts):
            idx = i + o
            ok = (idx >= 0) & (idx < n)
            out += np.where(ok, b[np.clip(idx, 0, max(n - 1, 0))] if n else 0, 0) * wt
        return out


def _peak_frac(mag: np.ndarray, k: int) -> float:
    """Fractional peak position near bin k (parabola through magnitudes, circular)."""
    n = len(mag)
    a, b, c = mag[(k - 1) % n], mag[k], mag[(k + 1) % n]
    den = a - 2 * b + c
    off = 0.0 if den >= 0 else 0.5 * (a - c) / den
    return k + float(np.clip(off, -0.5, 0.5))


def _normalise(p: np.ndarray) -> np.ndarray:
    """Each window's bin powers in units of its own noise (median / ln 2), so loud bursts weigh no more than
    quiet stretches; silent windows become zeros."""
    floor = np.median(p, axis=-1, keepdims=True) / math.log(2)
    return np.where(floor > 1e-30, p / np.maximum(floor, 1e-30), 0.0)


def _jacobsen(y: np.ndarray, k) -> np.ndarray:
    """Fractional offset (bins, -0.5..0.5) of each row's peak near bin k (scalar or per row), from the complex
    spectrum: Re[(Y[k-1] - Y[k+1]) / (2 Y[k] - Y[k-1] - Y[k+1])]."""
    n = y.shape[-1]
    k = np.broadcast_to(np.asarray(k), y.shape[:-1])
    rows = np.arange(y.shape[0])
    a, b, c = y[rows, (k - 1) % n], y[rows, k], y[rows, (k + 1) % n]
    den = 2 * b - a - c
    return np.clip(np.real((a - c) / np.where(np.abs(den) > 0, den, 1)), -0.5, 0.5)


def _wrap(x: float, n: int) -> float:
    return (x + n / 2) % n - n / 2


class _Track:
    """One lane in one mode: preamble search, sync, header, payload."""

    def __init__(self, rx: Receiver, li: int, lane: int, mode: str):
        self.rx, self.li, self.lane, self.mode = rx, li, lane, mode
        self.sf = SF[mode]
        self.n = n = 2 ** self.sf
        self.bw = rx.plan.chirp_hz
        self.sym = n / self.bw
        self.fc = rx.plan.centre_hz(lane)
        k = np.arange(n)
        self.upc = np.exp(-1j * np.pi * (k * k / n - k))          # conjugate base upchirp
        self.sync = _sync_values(rx.plan, lane, n)
        self.state = "search"
        self.t_next = 0.0
        self.hist = np.zeros((0, n))
        self.frame: dict = {}
        self.last: tuple[float, float, float] | None = None    # the last frame read to its end: start, end, level

    # windows of chips ---------------------------------------------------------------------------------------
    def chips(self, starts: np.ndarray, eps: float = 0.0, dfo: float = 0.0, t_ref: float = 0.0) -> np.ndarray:
        t = starts[:, None] + np.arange(self.n)[None, :] / (self.bw * (1 + eps))
        z = self.rx.fe.sample(self.li, t)
        if dfo:
            z = z * np.exp(-2j * np.pi * dfo * (t - t_ref))
        return z

    def spectra(self, z: np.ndarray, down: bool = False) -> np.ndarray:
        return np.fft.fft(z * (np.conj(self.upc) if down else self.upc), axis=-1)

    # state machine ------------------------------------------------------------------------------------------
    def keep_from(self) -> float:
        if self.state == "search":
            return self.t_next - (_DETECT_WINDOWS + 2) * self.sym
        if self.state == "sync":
            return self.frame["t_trig"] - (_DETECT_WINDOWS + 2) * self.sym
        return self.frame["t_h"] - 2 * self.sym

    def progress(self, t_now: float) -> tuple[float, float | None] | None:
        """While a frame comes in: (seconds of it heard, its whole length, or None until its header has checked)."""
        fr = self.frame
        if self.state == "header":
            return max(0.0, t_now - fr["t_start"]), None
        if self.state == "payload":
            return max(0.0, t_now - fr["t_start"]), fr["t_h"] + fr["total"] * fr["sym"] - fr["t_start"]
        return None

    def step(self, t_avail: float) -> list[Message]:
        out: list[Message] = []
        while True:
            if self.state == "search":
                if not self._search(t_avail):
                    return out
            elif self.state == "sync":
                if t_avail < self.frame["need"]:
                    return out
                self._sync()
            elif self.state == "header":
                if t_avail < self.frame["need"]:
                    return out
                self._header()
            else:
                if t_avail < self.frame["need"]:
                    return out
                msg = self._payload()
                if msg is not None:
                    out.append(msg)

    def _restart(self, t: float) -> None:
        self.state = "search"
        self.t_next = t
        self.hist = np.zeros((0, self.n))
        self.frame = {}

    def _search(self, t_avail: float) -> bool:
        count = int((t_avail - self.t_next) / self.sym)
        if count <= 0:
            return False
        count = min(count, 256)
        starts = self.t_next + self.sym * np.arange(count)
        p = _normalise(np.abs(self.spectra(self.chips(starts))) ** 2)
        allp = np.concatenate([self.hist, p])
        r = _DETECT_WINDOWS
        if len(allp) >= r:
            cs = np.concatenate([np.zeros((1, self.n)), np.cumsum(allp, axis=0)])
            s = cs[r:] - cs[:-r]
            k = np.argmax(s, axis=1)
            rows = np.arange(len(s))
            peak = s[rows, k]
            near = peak + s[rows, (k - 1) % self.n] + s[rows, (k + 1) % self.n]
            noise = (s.sum(axis=1) - near) / (self.n - 3)
            hit = np.nonzero(peak > _DETECT_RATIO * noise)[0]
            if len(hit):
                w = int(hit[0])
                last = w + r - 1 - len(self.hist)               # index in this batch of the run's last window
                k_up = _wrap(_peak_frac(np.sqrt(s[w]), int(k[w])), self.n)
                t0 = starts[last] - k_up / self.bw              # realigned grid: preamble peaks at bin 0
                run = np.abs(self.spectra(self.chips(t0 + self.sym * np.arange(-r, 0)))) ** 2   # held already
                self.state = "sync"
                self.frame = {"t_trig": float(starts[last]), "t0": t0,
                              "need": t0 + (PREAMBLE[self.mode] + 6) * self.sym,
                              "level": float(run.max()) / self.n ** 2}    # until _sync measures the preamble
                return True
        self.hist = allp[-(r - 1):]
        self.t_next += count * self.sym
        return True

    def _sync(self) -> None:
        fr = self.frame
        n, sym, bw, pre = self.n, self.sym, self.bw, PREAMBLE[self.mode]
        r = _DETECT_WINDOWS
        a = np.arange(-r - 1, pre + 5)
        starts = fr["t0"] + a * sym
        z = self.chips(starts)
        pu = _normalise(np.abs(self.spectra(z)) ** 2)
        pd = _normalise(np.abs(self.spectra(z, down=True)) ** 2)
        # movement and clock offsets make the preamble peak drift window by window: fit a line through the strong
        # windows near the trigger whose peaks stay near bin 0 (sync and downchirps fall outside)
        run = pu[1:r + 4]
        aa = a[1:r + 4]
        pk = np.argmax(run, axis=1)
        pos = np.array([_wrap(_peak_frac(np.sqrt(row), int(k)), n) for row, k in zip(run, pk)])
        strong = (run[np.arange(len(run)), pk] > 12) & (np.abs(pos) <= np.abs(aa) * _MAX_SHIFT * n + 2)
        drift, at0 = 0.0, None
        if strong.sum() >= 3:
            fit = np.polyfit(aa[strong], pos[strong], 1)
            if np.max(np.abs(np.polyval(fit, aa[strong]) - pos[strong])) < 0.5 and abs(fit[0]) * pre >= 1:
                drift, at0 = float(np.clip(fit[0], -_MAX_SHIFT * n, _MAX_SHIFT * n)), float(fit[1])
        s1, s2 = self.sync
        near = np.arange(-2, 3)
        best = None
        for j in range(3, len(a) - 1):
            dsum = pd[j] + pd[j + 1]
            kd = int(np.argmax(dsum))
            e1 = int(round(s1 + drift * a[j - 2])) + near
            e2 = int(round(s2 + drift * a[j - 1])) + near
            sync_e = pu[j - 2][e1 % n].sum() + pu[j - 1][e2 % n].sum() - 2 * len(near)    # above the noise
            score = dsum[kd] + sync_e
            if best is None or score > best[0]:
                best = (score, j, kd, dsum, sync_e)
        _, j, kd, dsum, sync_e = best
        if dsum[kd] < _DOWN_RATIO * 2 or sync_e < _SYNC_RATIO * 2:
            self._restart(fr["t_trig"] + sym)
            return
        # coarse: the up peak (extrapolated to the downchirps) is timing + frequency, the down peak frequency -
        # timing (with no drift, from the up profile convolved with the down profile, which every room path agrees
        # on); the frequency is known only modulo N/2 bins, so try each offset within +-B/2 (a dechirped symbol
        # can't tell offsets B apart) and keep the one whose preamble, sync word and downchirps line up
        if at0 is None:
            pre_rows = [i for i in range(max(0, j - pre - 1), j - 2)]
            up = pu[pre_rows].sum(axis=0)
            u0 = _wrap(_peak_frac(np.sqrt(up), int(np.argmax(up))), n)
            both = np.maximum(np.real(np.fft.ifft(np.fft.fft(up) * np.fft.fft(dsum))), 0)
            d0 = _wrap(_peak_frac(np.sqrt(both), int(np.argmax(both))), n) - u0
        else:
            u0 = float(at0 + drift * (a[j] + 0.5))
            d0 = _wrap(_peak_frac(np.sqrt(dsum), kd), n)
        npre = pre - 1
        b = np.arange(-npre - 2, 2)
        best = None
        d_idx = np.arange(n)
        for m in range(-4, 5):
            cfo = (u0 + d0 + m * n) / 2
            if abs(cfo * bw / n) > min(_MAX_SHIFT * self.fc, 0.5 * bw):
                continue
            t_c = starts[j] - (u0 - d0 - m * n) / 2 / bw
            eps = cfo * bw / n / self.fc
            z2 = self.chips(t_c + np.arange(-5, 3) * sym / (1 + eps), eps, cfo * bw / n, t_c)   # windows -5..2
            pu2 = _normalise(np.abs(self.spectra(z2)) ** 2)
            pd2 = _normalise(np.abs(self.spectra(z2, down=True)) ** 2)
            # the echo profile from two windows that are preamble whatever the shift; each window is then scored
            # by how well its expected symbol collects that profile (a path at +d up shows at -d down)
            w = np.clip(pu2[0] + pu2[1] - 2, 0, None)
            w = w / w.sum() if w.sum() > 0 else (d_idx == 0).astype(float)
            for sh in (-1, 0, 1):                    # the downchirps may start a whole symbol earlier or later
                i = 5 + sh                           # row of the first downchirp (rows are windows -5..2)
                # each window's match counts on a log scale, so the shift whose six windows all agree wins: summed
                # as they are, two strong windows outvote the rest, and preamble windows (a chirp running on into an
                # identical one) read far cleaner than the sync and down windows, whose edges meet another symbol
                score = float(np.log1p([w @ pu2[i - 4], w @ pu2[i - 3], w @ pu2[i - 2, (s1 + d_idx) % n],
                                        w @ pu2[i - 1, (s2 + d_idx) % n], w @ pd2[i, -d_idx % n],
                                        w @ pd2[i + 1, -d_idx % n]]).sum())
                if best is None or score > best[0]:
                    best = (score, t_c + sh * sym / (1 + eps), cfo)
        if best is None:
            self._restart(fr["t_trig"] + sym)
            return
        _, t_j, cfo = best
        dfo = cfo * bw / n
        eps = dfo / self.fc
        # refine on the time-scaled, derotated grid until offsets vanish. A room path delayed by tau shows in the up
        # windows at (frequency + timing - tau B) and in the down windows at (frequency - timing + tau B): every path
        # sums to 2 x frequency, so the peak of the up profile convolved with the down profile gives the frequency;
        # the timing then follows the strongest path (Jacobsen). Finally the fine frequency from the phase step
        # between identical windows (exact modulo one bin).
        for it in range(4):
            sym2 = sym / (1 + eps)
            z2 = self.chips(t_j + b * sym2, eps, dfo, t_j)
            yu = self.spectra(z2[:npre])
            yd = self.spectra(z2[-2:], down=True)
            pu2 = (np.abs(yu) ** 2).sum(axis=0)
            pd2 = (np.abs(yd) ** 2).sum(axis=0)
            both = np.maximum(np.real(np.fft.ifft(np.fft.fft(pu2) * np.fft.fft(pd2))), 0)
            freq = _wrap(_peak_frac(np.sqrt(both), int(np.argmax(both))), n) / 2
            ku = int(np.argmax(pu2))
            kd = int(np.argmax(pd2))
            late = _wrap(ku + float(np.mean(_jacobsen(yu, ku))) - freq, n)
            settled = abs(freq) < 0.5 and abs(late) < 0.5
            if abs(freq) > n / 8 or abs(late) > n / 8 or (it == 3 and not settled):
                self._restart(fr["t_trig"] + sym)
                return
            if settled:
                step = np.sum(yu[1:, ku] * np.conj(yu[:-1, ku])) + yd[1, kd] * np.conj(yd[0, kd])
                fine = freq + _wrap(float(np.angle(step)) / (2 * np.pi) - freq, 1)  # bins, modulo 1
                late += freq - fine
                freq = fine
            dfo += freq * bw / n
            t_j -= late / (bw * (1 + eps))
            eps = dfo / self.fc
            if settled:
                break
        sym2 = sym / (1 + eps)
        t_h = t_j + 2 * sym2
        # echo profile: each room path shows as its own peak at a fixed offset from the main one; weighting each
        # offset by its power relative to the main path collects every path (non-coherent rake)
        pw = np.abs(yu) ** 2
        s2 = self._sigma2(pw)
        a = np.clip(np.roll(pw.mean(axis=0), -ku) / s2 - 1 - 3 / math.sqrt(npre), 0, None)
        prof = a / max(a[0], a.max(), 1e-30)
        prof[0] = 1.0
        self.state = "header"
        self.frame = {"t_h": t_h, "eps": eps, "dfo": dfo, "sym": sym2, "prof": np.conj(np.fft.fft(prof)),
                      "t_start": t_j - (pre + 2) * sym2, "t_trig": fr["t_trig"],
                      "need": t_h + (HEADER_SYMBOLS + 1) * sym2,
                      "level": float(pw.mean(axis=0)[ku]) / n ** 2}    # the preamble's power as received (any plan
                                                                       # or mode: the lane's baseband |amplitude|²)

    def _spectra(self, q: np.ndarray, corr: np.ndarray | None = None) -> np.ndarray:
        fr = self.frame
        starts = fr["t_h"] + q * fr["sym"] + (0 if corr is None else corr)
        return self.spectra(self.chips(starts, self.sym / fr["sym"] - 1, fr["dfo"], fr["t_h"]))

    def _metric(self, y: np.ndarray) -> np.ndarray:
        """Per shift s: sum over echo offsets d of profile[d] * |Y[s + d]|^2."""
        return np.real(np.fft.ifft(np.fft.fft(np.abs(y) ** 2, axis=1) * self.frame["prof"], axis=1))

    def _reduced(self, met: np.ndarray) -> np.ndarray:
        """Header metric per value u (shift 4u, +-1 bin)."""
        n = self.n
        idx = np.arange(0, n, 4)
        return np.maximum(np.maximum(met[:, idx], met[:, idx - 1]), met[:, (idx + 1) % n])

    def _decide(self, met: np.ndarray, reduced: np.ndarray) -> np.ndarray:
        k = np.argmax(met, axis=1)
        if reduced.any():
            m = met[reduced]
            best = 4 * np.argmax(self._reduced(m), axis=1)
            cand = np.stack([(best - 1) % self.n, best, (best + 1) % self.n], axis=1)
            k[reduced] = cand[np.arange(len(m)), np.argmax(np.take_along_axis(m, cand, axis=1), axis=1)]
        return k

    def _demod(self, count: int) -> np.ndarray:
        """Spectra of symbols 0..count-1 from the header start, after fitting the timing drift (two passes):
        each symbol's peak offset (Jacobsen) weighted by its strength -> a line over the frame, then for long
        frames a local moving average of what is left."""
        fr = self.frame
        q = np.arange(count)
        reduced = q < HEADER_SYMBOLS
        corr = np.zeros(count)
        rows = np.arange(count)
        for _ in range(2):
            y = self._spectra(q, corr)
            p = np.abs(y) ** 2
            s2 = self._sigma2(p)
            k = self._decide(self._metric(y), reduced)
            off = _jacobsen(y, k)
            wgt = np.clip(p[rows, k] / s2 - 4.0, 0, 60)
            if wgt.sum() < 1e-9:
                break
            if count >= 12:
                design = np.stack([np.ones(count), q], axis=1)
                coef = np.linalg.lstsq(design * wgt[:, None], off * wgt, rcond=None)[0]
            else:
                coef = np.array([np.sum(off * wgt) / wgt.sum(), 0.0])
            fit = coef[0] + coef[1] * q
            if count >= 96:
                kern = np.hanning(33)
                num = np.convolve((off - fit) * wgt, kern, "same")
                den_w = np.convolve(wgt, kern, "same")
                fit = fit + np.where(den_w > 1e-9, num / np.maximum(den_w, 1e-9), 0) * np.minimum(1, den_w / 8)
            corr -= fit * fr["sym"] / self.n                    # a peak late by x bins = x chips late
        return self._spectra(q, corr)

    def _sigma2(self, p: np.ndarray) -> float:
        return max(float(np.median(p)) / math.log(2), 1e-30)

    def _head_nibbles(self, y: np.ndarray) -> np.ndarray:
        met = self._reduced(self._metric(y)) / self._sigma2(np.abs(y) ** 2)
        return _unblock(_llr(met, self.sf - 2))

    def _header(self) -> None:
        fr = self.frame
        nib = self._head_nibbles(self._demod(HEADER_SYMBOLS))
        word = int(nib[0]) | int(nib[1]) << 4 | int(nib[2]) << 8
        nbytes = (word & 0x3F) + 1
        if _header_word(nbytes, self.rx.plan, self.lane, self.mode) != word:
            self._restart(fr["t_h"])
            return
        total = self.rx.plan.symbols(nbytes, self.mode) - PREAMBLE[self.mode] - 4
        fr.update(nbytes=nbytes, word=word, head_nib=nib, total=total,
                  need=fr["t_h"] + (total + 1) * fr["sym"])
        self.state = "payload"

    def _payload(self) -> Message | None:
        fr = self.frame
        sf, c, n = self.sf, CODEWORD[self.mode], self.n
        y = self._demod(fr["total"])
        head = self._head_nibbles(y[:HEADER_SYMBOLS])
        if int(head[0]) | int(head[1]) << 4 | int(head[2]) << 8 != fr["word"]:
            head = fr["head_nib"]
        p = np.abs(y[HEADER_SYMBOLS:]) ** 2
        met = self._metric(y[HEADER_SYMBOLS:]) / self._sigma2(p)
        nibs = [head[3:]]
        for b in range(len(p) // c):
            nibs.append(_unblock(_llr(met[b * c:(b + 1) * c], sf)))
        nib = np.concatenate(nibs)[:2 * (fr["nbytes"] + 2)].astype(np.uint8)
        body = (nib[0::2] | nib[1::2] << 4).astype(np.uint8) ^ _whitening(fr["nbytes"] + 2)
        data, crc = bytes(body[:-2]), int(body[-2]) << 8 | int(body[-1])
        t_end = fr["t_h"] + fr["total"] * fr["sym"]
        self._restart(t_end)
        if _crc16(data) != crc:
            return None
        self.last = (fr["t_start"], t_end, fr["level"])
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return None
        # SNR from the known symbols: power within +-1 bin of each one vs the bins further away
        _, values = _frame(data, self.rx.plan, self.lane, self.mode)
        known = values[PREAMBLE[self.mode] + 4:]
        allp = np.abs(y) ** 2
        rows = np.arange(len(known))[:, None]
        near = (known[:, None] + np.arange(-1, 2)[None, :]) % n
        sig = allp[rows, near].sum(axis=1)
        mask = np.ones_like(allp, bool)
        mask[rows, (known[:, None] + np.arange(-2, 3)[None, :]) % n] = False
        noise_bin = float(allp[mask].mean())
        # the chips carry the noise of the filter's whole bandwidth: scale to the lane band, then remove this
        # receiver's own floor (the sender's smoothed frequency jumps)
        snr = (float(sig.mean()) - 3 * noise_bin) / (n * noise_bin) if noise_bin > 0 else float("inf")
        snr *= self.rx.fe.noise_hz / self.bw
        cap = 10 ** (-SNR_CAP_DB / 10)
        snr = 1 / max(1 / snr - 10 ** (-_SELF_SNR_DB[self.mode] / 10), cap) if snr > 0 else snr
        snr_db = 10 * math.log10(snr) if snr > 0 and math.isfinite(snr) else None
        thr = self.rx.plan.threshold_db(self.mode)
        off = self.rx.t_offset
        return Message(text=text, lanes=self.rx.plan.lanes, lane=self.lane, mode=self.mode,
                       start_s=float(fr["t_start"] - FADE_S + off), end_s=float(t_end + FADE_S + off),
                       snr_db=None if snr_db is None else float(snr_db),
                       spare_db=None if snr_db is None else float(snr_db - thr), freq_offset_hz=float(fr["dfo"]))


def _llr(metric: np.ndarray, k: int) -> np.ndarray:
    """(c, 2**k) metrics over shifts u (value bits = gray(u)) -> (c, k) max-log bit LLRs (positive = 0)."""
    v = _gray(np.arange(2 ** k))
    out = np.empty((len(metric), k))
    for i in range(k):
        one = (v >> i) & 1 == 1
        out[:, i] = metric[:, ~one].max(axis=1) - metric[:, one].max(axis=1)
    return out


class Receiver:
    """Streaming decoder for one plan; listens for both modes on every chosen lane. Not thread-safe."""

    def __init__(self, plan: Plan, fs: int, *, lanes: Iterable[int] | None = None):
        if not isinstance(plan, Plan):
            raise ChatError("plan must be a chat Plan.")
        plan.check_rate(fs)
        self.plan, self.fs = plan, int(fs)
        chosen = range(1, plan.lanes + 1) if lanes is None else lanes
        self.lanes = sorted({plan.check_lane(x) for x in chosen})
        if not self.lanes:
            raise ChatError("Choose at least one lane to listen to.")
        self.t_offset = 0.0
        self._fed = 0
        self._reset()

    def _reset(self) -> None:
        self.fe = _FrontEnd(self.plan, self.fs, [self.plan.centre_hz(x) for x in self.lanes])
        self.tracks = [_Track(self, li, lane, mode) for li, lane in enumerate(self.lanes) for mode in MODES]
        self._pushed = 0

    def feed(self, block: np.ndarray) -> list[Message]:
        x = np.asarray(block, np.float64).reshape(-1)
        if not np.all(np.isfinite(x)):
            x = np.where(np.isfinite(x), x, 0.0)
        self._fed += len(x)
        self._pushed += len(x)
        self.fe.push(x)
        return self._run()

    def _run(self) -> list[Message]:
        t = self.fe.t_avail()
        out: list[Message] = []
        for tr in self.tracks:
            out += tr.step(t)
        self.fe.trim(min(tr.keep_from() for tr in self.tracks))
        return sorted(out, key=lambda m: m.start_s)

    def flush(self) -> list[Message]:
        """Decode what is still buffered (padding with silence); listening then carries on afresh."""
        out: list[Message] = []
        pad = self.fe.size + self.fe.m1
        x = np.zeros(4096)
        done = 0
        limit = pad + int(max((self.plan.symbols(MAX_BYTES, m) + 2) * self.plan.symbol_s(m) for m in MODES)
                          * self.fs)
        while done < limit:
            self.fe.push(x)
            done += len(x)
            out += self._run()
            now = (self._pushed + done) / self.fs
            busy = any(tr.state != "search" for tr in self.tracks)
            if not busy and done >= pad and self.fe.t_avail() >= now - (pad + 4096) / self.fs:
                break
        self.t_offset = self._fed / self.fs
        self._reset()
        return sorted(out, key=lambda m: m.start_s)

    def receiving(self) -> dict[int, float]:
        """Lane -> seconds heard of a frame in progress whose header has checked (so its lane is certain)."""
        return {lane: heard for lane, (heard, total) in self.progress().items() if total is not None}

    def progress(self) -> dict[int, tuple[float, float | None]]:
        """Lane -> (seconds heard, the frame's whole length in seconds) for frames in progress; the length is None
        while the header is still coming in. Ghosts of a loud neighbour are left out (progress_across)."""
        return {lane: p for (_, lane), p in progress_across([self]).items()}


def _near(a: Plan, lane_a: int, b: Plan, lane_b: int) -> bool:
    """Two lanes (of one plan or two) whose bands overlap or lie within half the wider lane's width."""
    (lo_a, hi_a), (lo_b, hi_b) = a.lane_band(lane_a), b.lane_band(lane_b)
    return max(lo_a - hi_b, lo_b - hi_a) <= max(a.lane_width_hz, b.lane_width_hz) / 2


def progress_across(receivers: Iterable[Receiver]) -> dict[tuple[int, int], tuple[float, float | None]]:
    """(lanes, lane) -> (seconds heard, the frame's whole length in seconds, None while its header is still coming
    in) for frames in progress, over receivers fed the same sound (one per plan, say). A loud message makes nearby
    bands ring: its own plan's neighbouring lanes and the other plans' lanes over or beside it. A frame whose
    preamble came in _GHOST_DB weaker than one in a nearby band (any plan or mode), at the same time (still
    syncing, as a slow plan's long preamble may be) or within that frame's span, is left out: its header checksum
    can pass by chance (its CRC-16 still decides whether a message comes of it). Levels are the preambles'
    received power, so they compare across plans and modes."""
    tracks = [(rx, tr) for rx in receivers for tr in rx.tracks]
    now = {id(rx): rx.fe.t_avail() for rx, _ in tracks}
    ghost = 10 ** (_GHOST_DB / 10)
    out: dict[tuple[int, int], tuple[float, float | None]] = {}
    for rx, tr in tracks:
        p = tr.progress(now[id(rx)])
        if p is None:
            continue
        start, weak = tr.frame["t_start"], ghost * tr.frame["level"]
        near = [o for orx, o in tracks if o is not tr and _near(rx.plan, tr.lane, orx.plan, o.lane)]
        if any(o.state != "search" and o.frame["level"] > weak for o in near) or any(
                o.last is not None and o.last[0] - 1 <= start <= o.last[1] and o.last[2] > weak for o in near):
            continue
        key = (rx.plan.lanes, tr.lane)
        old = out.get(key)
        if old is None or (old[1] is None and (p[1] is not None or p[0] > old[0])):
            out[key] = p
    return {key: (float(h), None if total is None else float(total)) for key, (h, total) in out.items()}


def decode(samples: np.ndarray, fs: int, plan: Plan | None = None) -> list[Message]:
    """Every message in a whole recording (mono). plan None tries 2, 4 and 8 lanes."""
    x = np.asarray(samples).reshape(-1)
    step = max(1, int(DECODE_BLOCK_S * fs))
    out: list[Message] = []
    for p in ([plan] if plan is not None else [Plan(n) for n in LANE_COUNTS]):
        rx = Receiver(p, fs)
        for i in range(0, len(x), step):
            out += rx.feed(x[i:i + step])
        out += rx.flush()
    return sorted(out, key=lambda m: m.start_s)
