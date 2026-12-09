"""Sound recognition: a machine-learning model names the everyday sounds in a recording, and when.

The model is CED-Mini (Dinkel et al., "CED: Consistent ensemble distillation for audio tagging", ICASSP 2024;
Apache 2.0, https://huggingface.co/mispeech/ced-mini), run on the CPU by onnxruntime: it hears 16 kHz sound
(0-8 kHz) and gives a probability for each of AudioSet's 527 classes (names: the AudioSet ontology, Google,
CC BY 4.0). It knows loudness: sound below about -60 dBFS reads as "Silence". The file (11 MB) downloads
once into models/ and is checked against a fixed SHA-256. A sound's overall probability is its highest in
any 10 s piece; "when" uses 2 s windows every 1 s (longer past 20 minutes, at most MAX_WINDOWS).
"""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path

import numpy as np

from .paths import MODELS

RATE = 16000                    # the model's sample rate
MODEL = "CED-Mini (AudioSet, 527 sound classes, hears 0-8 kHz)"
MODEL_URL = ("https://huggingface.co/mispeech/ced-mini/resolve/26c3ebcae85d4330f4fc26763f029539a3afcda0/"
             "model.onnx")
MODEL_SHA256 = "2a86374dbe1fa03e96b0acf6a02618ac71852d12aa3d72a030b062ff1e5c5434"
MODEL_FILE = MODELS / "ced-mini.onnx"
MODEL_MB = 11                   # its download
LABELS_FILE = Path(__file__).with_name("assets") / "audioset_labels.txt"   # in the model's output order
SHORTEST = 2400                 # samples the model needs (16 slices, 0.15 s); shorter sound is padded with silence
PIECE_S = 10.0                  # the longest input (the model's position table ends at about 10.2 s)
WINDOW_S, STEP_S = 2.0, 1.0     # "when" windows
MAX_WINDOWS = 1200
LISTED_P = 0.2                  # a sound is listed from this probability up…
LISTED = 8                      # …at most this many
LOCATE_P = 0.1                  # a window this sure (and half the sound's best) counts as hearing it
BLOCK_S, OVERLAP_S = 10.0, 0.25     # resampling blocks and how far they reach into their neighbours


class ModelError(Exception):
    """The model couldn't be downloaded; the message says why in plain words."""


# ---- the model -----------------------------------------------------------------------------------

def have_model() -> bool:
    """Whether the model is downloaded already (the app asks before downloading it)."""
    return MODEL_FILE.exists()


def model_file() -> Path:
    """The model, downloaded on first use."""
    if not MODEL_FILE.exists():
        import hashlib
        import http.client                  # only the download needs these (http.client is slow to import)
        import urllib.request
        MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        part = MODEL_FILE.with_name(f"{MODEL_FILE.name}.{os.getpid()}.part")
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response, open(part, "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != MODEL_SHA256:
                raise ModelError(f"The sound model downloaded from {MODEL_URL} is damaged (wrong checksum). "
                                 "Try again.")
            os.replace(part, MODEL_FILE)
        except (OSError, http.client.HTTPException) as e:
            raise ModelError(f"Couldn't download the sound model ({MODEL_MB} MB, needed once) from {MODEL_URL}: "
                             f"{e}") from e
        finally:
            part.unlink(missing_ok=True)
    return MODEL_FILE


_loaded = None                 # the model's onnxruntime session, once loaded
_load_lock = threading.Lock()


def _session():
    """The model's onnxruntime session: loaded (and downloaded) once per process, one caller at a time, and
    shared by every Recognizer. Each run uses one CPU thread (Recognizer.many runs several at once).
    "disable_quant_qdq" computes the 8-bit-stored model in float32 as written (also faster here, and the same
    answer at any thread count); without the memory arena each run gives its memory back."""
    global _loaded
    with _load_lock:
        if _loaded is None:
            import onnxruntime as ort       # only sound recognition needs it, and it takes a moment to load
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            options.add_session_config_entry("session.disable_quant_qdq", "1")
            options.log_severity_level = 3  # errors only
            _loaded = ort.InferenceSession(str(model_file()), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        return _loaded


class Recognizer:
    """The model, ready for inference. `threads`: how many stretches many() runs at once (0 = one per CPU)."""

    def __init__(self, threads: int = 0):
        self.session = _session()
        self.labels = LABELS_FILE.read_text(encoding="utf-8").splitlines()
        self.workers = threads or os.cpu_count() or 1

    def probabilities(self, y: np.ndarray) -> np.ndarray:
        """Probability of each class for one stretch of 16 kHz sound, at most PIECE_S long. One stretch
        per run: batching saves little here and would let a stretch's companions nudge its answer."""
        y = np.asarray(y, np.float32)
        if len(y) < SHORTEST:
            y = np.pad(y, (0, SHORTEST - len(y)))
        return self.session.run(None, {"waveform": y[None, :]})[0][0]

    def many(self, stretches: list[np.ndarray]) -> np.ndarray:
        """probabilities() of each stretch (one row each), `workers` runs at a time; each answer is the same as
        on its own. At most `workers` runs are handed out at once: Python waits for the pool's threads at exit,
        so a queue of runs would hold a closing app open (the next hand-out fails instead)."""
        if self.workers < 2 or len(stretches) < 2:
            return np.array([self.probabilities(y) for y in stretches])
        from concurrent.futures import ThreadPoolExecutor  # only needed here, and slow to import
        n = min(self.workers, len(stretches))
        out: list = [None] * len(stretches)
        with ThreadPoolExecutor(n) as pool:
            running: list = []
            for i, y in enumerate(stretches):
                if len(running) == n:               # wait for the oldest run before handing out another
                    j, done = running.pop(0)
                    out[j] = done.result()
                running.append((i, pool.submit(self.probabilities, y)))
            for j, done in running:
                out[j] = done.result()
        return np.array(out)

    def top(self, p: np.ndarray, count: int, least: float = 0.0) -> list[tuple[str, float]]:
        """The `count` most likely classes at or above `least`, most likely first."""
        return [(self.labels[i], float(p[i])) for i in np.argsort(p)[::-1][:count] if p[i] >= least]


_shared: dict[int, Recognizer] = {}
_lock = threading.Lock()


def recognizer(threads: int = 0) -> Recognizer:
    """One shared Recognizer per process and thread count; they all share one loaded model."""
    with _lock:
        if threads not in _shared:
            _shared[threads] = Recognizer(threads)
        return _shared[threads]


# ---- sound in, answers out -----------------------------------------------------------------------

def resample(x: np.ndarray, fs: int) -> np.ndarray:
    """`x` at RATE: FFT resampling in BLOCK_S blocks that reach OVERLAP_S into their neighbours, so the
    block edges leave no trace. Blocks start on whole periods of the rate ratio, so every block's
    output lands exactly on the output grid."""
    x = np.asarray(x, np.float32)
    fs = int(fs)
    if fs == RATE:
        return x
    g = math.gcd(fs, RATE)
    p, q = fs // g, RATE // g                       # p input samples become q output samples
    block = p * max(1, round(BLOCK_S * fs / p))
    pad = p * max(1, math.ceil(OVERLAP_S * fs / p))
    n_out = len(x) * q // p
    out = np.empty(n_out, np.float32)
    for a in range(0, len(x), block):
        lo, hi = max(0, a - pad), min(len(x), a + block + pad)
        n_in = p * math.ceil((hi - lo) / p)          # the end of the sound is padded with silence
        n = n_in * q // p
        spec = np.fft.rfft(x[lo:hi], n_in)
        y = np.fft.irfft(spec[:n // 2 + 1], n) * (n / n_in)
        ja, jb = a * q // p, min(n_out, (a + block) * q // p)
        skip = (a - lo) * q // p
        out[ja:jb] = y[skip:skip + jb - ja]
    return out


def windows(n: int) -> tuple[int, int]:
    """(window, step) in samples for a sound of `n` samples at RATE."""
    step_s = min(max(STEP_S, n / RATE / MAX_WINDOWS), PIECE_S)       # never longer than a window: no gaps
    return int(min(WINDOW_S / STEP_S * step_s, PIECE_S) * RATE), int(step_s * RATE)


def recognize(x: np.ndarray, fs: int, model: Recognizer | None = None) -> dict:
    """What the model hears in a sound (JSON-ready): the listed sounds, most likely first, each with its
    probability and the stretches it was heard in."""
    model = model or recognizer()
    y = resample(x, fs)
    duration = len(x) / fs
    overall = model.many(np.array_split(y, max(1, math.ceil(len(y) / (PIECE_S * RATE))))).max(axis=0)
    win, step = windows(len(y))
    starts = list(range(0, max(1, len(y) - win + 1), step))
    if starts[-1] + win < len(y):                   # the last window ends where the sound does
        starts.append(len(y) - win)
    per_window = model.many([y[a:a + win] for a in starts])
    # each window speaks for its middle step; the first and last reach the ends of the sound
    edges = [(a + (win - step) / 2) / RATE for a in starts[1:]]
    owned = list(zip([0.0] + edges, edges + [duration]))
    heard = []
    for i in np.argsort(overall)[::-1][:LISTED]:
        if overall[i] < LISTED_P:
            break
        p = per_window[:, i]
        spans: list[list[float]] = []
        for (a, b), hit in zip(owned, p >= max(LOCATE_P, 0.5 * float(p.max()))):
            if hit and spans and abs(spans[-1][1] - a) < 1e-9:
                spans[-1][1] = b
            elif hit:
                spans.append([a, b])
        heard.append({"sound": model.labels[i], "probability": round(float(overall[i]), 2),
                      "when_s": [[round(a, 2), round(b, 2)] for a, b in spans]})
    return {"model": MODEL, "heard": heard, "window_s": round(win / RATE, 2), "step_s": round(step / RATE, 2),
            "note": f"Sounds a machine-learning model (trained on AudioSet's YouTube clips) recognises with "
                    f"probability {LISTED_P:g} or more; 0.5 or more is a confident call. Related labels often come "
                    f"together (Typing, Computer keyboard). when_s: where each was heard, to about {step / RATE:g} s."}
