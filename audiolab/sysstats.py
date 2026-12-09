"""PC load log: CPU load, GPU load and (when Windows exposes them) fan speeds once a second, and which sound
bands rise or fall with them (coil whine, fans, power supplies).

Engine module (numpy + ctypes, no Qt, nothing to install). The log is one `YYYY-MM-DD.bin` per local day (RECORD,
12 bytes a second) plus `YYYY-MM-DD.fans.jsonl` when fan speeds are exposed, under `folder()` (resolved at call
time). Signals are {name: (times, values)} with names "cpu", "gpu" and "fan:<name>"; loads in %, fans in rpm,
times in Unix seconds. External tools (nvidia-smi, PowerShell) run hidden (CREATE_NO_WINDOW).
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import paths

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RECORD = np.dtype([("t", "<u4"), ("cpu", "<f4"), ("gpu", "<f4")])
MAX_LAG_S = 5
MIN_R = 0.3
ALPHA = 0.01
DETREND_S = 120                     # slow drifts (longer than this) are removed before correlating
MAX_GAP_S = 2.5                     # samples further apart than this leave a gap
MAX_SECONDS = 3 * 86400             # window_correlations looks at most at the last 3 days
SAVE_EVERY_S = 30.0
FAN_EVERY_S = 30.0
LIST_MAX = 30
GPU_COUNTER = "\\GPU Engine(*)\\Utilization Percentage"


def folder() -> Path:
    return paths.RECORDINGS / "monitor" / "system"


# ---- CPU ------------------------------------------------------------------------------------------

def _system_times() -> tuple[int, int, int] | None:
    if sys.platform != "win32":
        return None
    idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    return idle.value, kernel.value, user.value


class CpuMeter:
    """Whole-PC CPU load between calls (kernel time includes idle time)."""

    def __init__(self):
        self._last = _system_times()

    def sample(self) -> float | None:
        now = _system_times()
        last, self._last = self._last, now
        if now is None or last is None:
            return None
        di, dk, du = (a - b for a, b in zip(now, last))
        total = dk + du
        if total <= 0:
            return None
        return float(min(max(100.0 * (1.0 - di / total), 0.0), 100.0))


def cpu_sample(interval_s: float = 0.5) -> float | None:
    """Whole-PC CPU load in % over `interval_s` (blocks that long); None off Windows."""
    meter = CpuMeter()
    time.sleep(interval_s)
    return meter.sample()


# ---- GPU ------------------------------------------------------------------------------------------

class _FmtValue(ctypes.Structure):
    _fields_ = [("CStatus", ctypes.c_ulong), ("doubleValue", ctypes.c_double)]


class _FmtItem(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _FmtValue)]


_PDH_MORE_DATA = 0x800007D2
_PDH_FMT_DOUBLE = 0x00000200


class _Pdh:
    """'\\GPU Engine(*)\\Utilization Percentage' through pdh.dll; total = the busiest engine (summed over
    processes), as Task Manager shows it."""

    def __init__(self):
        self.dll = ctypes.WinDLL("pdh")
        self.query, self.counter = ctypes.c_void_p(), ctypes.c_void_p()
        if self.dll.PdhOpenQueryW(None, None, ctypes.byref(self.query)) & 0xFFFFFFFF:
            raise OSError("PdhOpenQuery failed")
        if self.dll.PdhAddEnglishCounterW(self.query, ctypes.c_wchar_p(GPU_COUNTER), None,
                                          ctypes.byref(self.counter)) & 0xFFFFFFFF:
            self.close()
            raise OSError("no GPU Engine counters")
        self.dll.PdhCollectQueryData(self.query)

    def sample(self) -> float | None:
        if self.dll.PdhCollectQueryData(self.query) & 0xFFFFFFFF:
            return None
        size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
        rc = self.dll.PdhGetFormattedCounterArrayW(self.counter, _PDH_FMT_DOUBLE, ctypes.byref(size),
                                                   ctypes.byref(count), None) & 0xFFFFFFFF
        if rc != _PDH_MORE_DATA or not size.value:
            return None
        buf = ctypes.create_string_buffer(size.value)
        items = ctypes.cast(buf, ctypes.POINTER(_FmtItem))
        if self.dll.PdhGetFormattedCounterArrayW(self.counter, _PDH_FMT_DOUBLE, ctypes.byref(size),
                                                 ctypes.byref(count), items) & 0xFFFFFFFF:
            return None
        engines: dict[str, float] = {}
        for i in range(count.value):
            it = items[i]
            if it.FmtValue.CStatus > 1:                   # PDH_CSTATUS_VALID_DATA (0) / NEW_DATA (1)
                continue
            name = it.szName or ""
            key = name.split("_luid_", 1)[1] if "_luid_" in name else name
            engines[key] = engines.get(key, 0.0) + it.FmtValue.doubleValue
        if not engines:
            return 0.0
        return float(min(max(engines.values()), 100.0))

    def close(self) -> None:
        if self.query:
            self.dll.PdhCloseQuery(self.query)
            self.query = ctypes.c_void_p()


class _NvidiaSmi:
    """`nvidia-smi -lms 1000` run hidden (CREATE_NO_WINDOW), read on a daemon thread."""

    def __init__(self, exe: str):
        self.value: float | None = None
        self.proc = subprocess.Popen(
            [exe, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "1000"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=NO_WINDOW)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            vals = [float(v) for v in line.replace(",", " ").split() if v.replace(".", "", 1).isdigit()]
            if vals:
                self.value = max(vals)

    def sample(self) -> float | None:
        return self.value if self.proc.poll() is None else None

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.wait(timeout=2)                           # reap it (no lingering process handle)
        except subprocess.TimeoutExpired:
            return
        self._reader.join(timeout=2)                            # the reader stops at the pipe's end...
        if not self._reader.is_alive():
            self.proc.stdout.close()                            # ...then the pipe can be closed under it


class GpuMeter:
    """GPU load in % (the busiest engine, as Task Manager shows it) from the PDH counters, else `nvidia-smi`;
    `sample()` is None when neither works. `source` is "pdh", "nvidia-smi" or None."""

    def __init__(self):
        self.source: str | None = None
        self.note = "GPU load isn't available on this PC."
        self._impl = None
        if sys.platform == "win32":
            try:
                self._impl = _Pdh()
                self.source, self.note = "pdh", "GPU load from Windows' GPU Engine counters (like Task Manager)."
            except OSError:
                self._impl = None
        if self._impl is None:
            exe = shutil.which("nvidia-smi")
            if exe:
                try:
                    self._impl = _NvidiaSmi(exe)
                    self.source, self.note = "nvidia-smi", "GPU load from nvidia-smi."
                except OSError:
                    self._impl = None

    def sample(self) -> float | None:
        if self._impl is None:
            return None
        try:
            return self._impl.sample()
        except OSError:
            return None

    def close(self) -> None:
        if self._impl is not None:
            self._impl.close()


# ---- fans -----------------------------------------------------------------------------------------

def fans(timeout_s: float = 20.0) -> dict:
    """Fan speeds if Windows exposes them (Win32_Fan.DesiredSpeed, RPM); one hidden PowerShell query."""
    if sys.platform != "win32":
        return {"exposed": False, "fans": [], "note": "not exposed (not Windows)"}
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "Get-CimInstance Win32_Fan | Select-Object Name,DeviceID,DesiredSpeed | ConvertTo-Json -Compress"]
    try:
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s,
                             creationflags=NO_WINDOW)
        data = json.loads(res.stdout) if res.stdout.strip() else []
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"exposed": False, "fans": [], "note": "not exposed (Windows didn't answer the fan query)"}
    if isinstance(data, dict):
        data = [data]
    listed = [d for d in data if isinstance(d, dict)]
    out = [{"name": str(d.get("Name") or d.get("DeviceID") or f"Fan {i + 1}"), "rpm": float(d["DesiredSpeed"])}
           for i, d in enumerate(listed) if isinstance(d.get("DesiredSpeed"), (int, float)) and d["DesiredSpeed"] > 0]
    if out:
        return {"exposed": True, "fans": out, "note": f"{len(out)} fan speed(s) exposed by Windows (Win32_Fan)."}
    if listed:
        return {"exposed": False, "fans": [], "note": f"not exposed (Windows lists {len(listed)} fan(s) without speeds)"}
    return {"exposed": False, "fans": [], "note": "not exposed"}


# ---- the logger -----------------------------------------------------------------------------------

class SystemLogger:
    """Samples CPU/GPU load (and exposed fan speeds) once a second, at whole seconds, on a daemon thread; logs
    by day. start() and close() are idempotent."""

    def __init__(self, interval_s: float = 1.0, folder: Path | None = None, save: bool = True, keep_s: int = 3600,
                 gpu: bool = True, check_fans: bool = True):
        self.interval_s = float(interval_s)
        self._folder = folder
        self.save = save
        self.gpu, self.check_fans = gpu, check_fans
        self._recent: deque = deque(maxlen=int(keep_s))
        self._fan_recent: deque = deque(maxlen=max(1, int(keep_s / FAN_EVERY_S) + 1))
        self._unsaved: list = []
        self._fan_unsaved: list = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._avail = {"cpu": "starting", "gpu": "starting", "fans": "checking"}

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="system-stats", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=5)
        self._thread = None
        self.flush()

    def _run(self) -> None:
        cpu = CpuMeter()
        gpu = GpuMeter() if self.gpu else None
        self._avail["cpu"] = "available" if sys.platform == "win32" else "not available (not Windows)"
        self._avail["gpu"] = (gpu.note if gpu else "off")
        fan_state = {"exposed": False}
        next_fan = time.time() + 2.0 if self.check_fans else math.inf
        if not self.check_fans:
            self._avail["fans"] = "off"
        last_save = time.time()
        try:
            while not self._stop.is_set():
                now = time.time()
                self._stop.wait(max(0.0, (math.floor(now / self.interval_s) + 1) * self.interval_s - now))
                if self._stop.is_set():
                    break
                t = round(time.time())
                c = cpu.sample()
                g = gpu.sample() if gpu else None
                rec = (t, math.nan if c is None else c, math.nan if g is None else g)
                with self._lock:
                    self._recent.append(rec)
                    if self.save:
                        self._unsaved.append(rec)
                if time.time() >= next_fan:
                    fan_state = fans()
                    self._avail["fans"] = fan_state["note"]
                    next_fan = time.time() + FAN_EVERY_S if fan_state["exposed"] else math.inf
                    if fan_state["exposed"]:
                        frec = {"t": t, "fans": {f["name"]: f["rpm"] for f in fan_state["fans"]}}
                        with self._lock:
                            self._fan_recent.append(frec)
                            if self.save:
                                self._fan_unsaved.append(frec)
                if self.save and time.time() - last_save >= SAVE_EVERY_S:
                    self.flush()
                    last_save = time.time()
        finally:
            if gpu:
                gpu.close()

    def latest(self) -> dict | None:
        with self._lock:
            if not self._recent:
                return None
            t, c, g = self._recent[-1]
            fan = self._fan_recent[-1]["fans"] if self._fan_recent else {}
        return {"time": t, "cpu_pct": None if math.isnan(c) else round(c, 1),
                "gpu_pct": None if math.isnan(g) else round(g, 1), "fans": dict(fan)}

    def recent(self, seconds: float = 600) -> dict:
        with self._lock:
            recs = list(self._recent)
            frecs = list(self._fan_recent)
        if not recs:
            return {}
        cut = recs[-1][0] - seconds
        arr = np.array([r for r in recs if r[0] > cut], float)
        out = {"cpu": (arr[:, 0], arr[:, 1])}
        if np.isfinite(arr[:, 2]).any():
            out["gpu"] = (arr[:, 0], arr[:, 2])
        out.update(_fan_series([f for f in frecs if f["t"] > cut]))
        return out

    def availability(self) -> dict:
        return dict(self._avail)

    def status_text(self) -> str:
        last = self.latest()
        if last is None:
            return "Starting the CPU/GPU log…"
        parts = [f"CPU {last['cpu_pct']:.0f}%" if last["cpu_pct"] is not None else "CPU load not available"]
        parts.append(f"GPU {last['gpu_pct']:.0f}%" if last["gpu_pct"] is not None else "GPU load not available")
        fan_note = self._avail["fans"]
        if last["fans"]:
            fan_text = ", ".join(f"{k} {v:.0f} rpm" for k, v in last["fans"].items())
        elif fan_note.startswith("not exposed"):
            fan_text = "fan speeds not exposed by Windows"
        else:
            fan_text = f"fans: {fan_note}"
        return f"{', '.join(parts)}; {fan_text}"

    def flush(self) -> None:
        with self._lock:
            recs, self._unsaved = self._unsaved, []
            frecs, self._fan_unsaved = self._fan_unsaved, []
        root = self._folder or folder()
        if recs:
            arr = np.array(recs, float)
            save_log(arr[:, 0], arr[:, 1], arr[:, 2], root)
        if frecs:
            root.mkdir(parents=True, exist_ok=True)
            for rec in frecs:
                day = dt.date.fromtimestamp(rec["t"]).isoformat()
                with open(root / f"{day}.fans.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")


# ---- the saved log --------------------------------------------------------------------------------

def save_log(times, cpu, gpu=None, root: Path | None = None) -> None:
    """Append samples (Unix seconds, CPU %, GPU % or NaN) to the day files."""
    root = root or folder()
    times = np.asarray(times, float)
    arr = np.zeros(len(times), RECORD)
    arr["t"] = np.round(times).astype(np.uint32)
    arr["cpu"] = cpu
    arr["gpu"] = np.nan if gpu is None else gpu
    root.mkdir(parents=True, exist_ok=True)
    days = np.array([dt.date.fromtimestamp(int(t)).isoformat() for t in arr["t"]])
    for day in dict.fromkeys(days):
        with open(root / f"{day}.bin", "ab") as fh:
            extra = fh.seek(0, 2) % RECORD.itemsize              # a torn record (crash mid-write): drop it
            if extra:
                fh.truncate(fh.tell() - extra)
            fh.write(arr[days == day].tobytes())


def _fan_series(frecs: list[dict]) -> dict:
    names = sorted({n for f in frecs for n in f["fans"]})
    out = {}
    for n in names:
        pts = [(f["t"], f["fans"][n]) for f in frecs if n in f["fans"]]
        out[f"fan:{n}"] = (np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float))
    return out


def _ts(when) -> float | None:
    if when is None:
        return None
    if isinstance(when, dt.datetime):
        return when.timestamp()
    return float(when)


def read_log(since=None, until=None, root: Path | None = None) -> dict:
    """The saved samples as {"cpu": (times, values), "gpu": ..., "fan:<name>": ...} (missing signals left out)."""
    root = root or folder()
    t0, t1 = _ts(since), _ts(until)
    parts, frecs = [], []
    for path in sorted(root.glob("*.bin")) if root.exists() else []:
        try:
            day = dt.date.fromisoformat(path.stem)
        except ValueError:
            continue
        start = dt.datetime.combine(day, dt.time()).timestamp()
        if (t1 is not None and start > t1) or (t0 is not None and start + 90000 < t0):
            continue
        data = path.read_bytes()
        parts.append(np.frombuffer(data[:len(data) // RECORD.itemsize * RECORD.itemsize], RECORD))
        fan_path = root / f"{path.stem}.fans.jsonl"
        if fan_path.exists():
            for line in fan_path.read_text(encoding="utf-8").splitlines():
                try:
                    frecs.append(json.loads(line))
                except ValueError:
                    pass
    if not parts:
        return {}
    rec = np.concatenate(parts)
    t = rec["t"].astype(float)
    sel = np.ones(len(t), bool)
    if t0 is not None:
        sel &= t >= t0
    if t1 is not None:
        sel &= t < t1
    order = np.argsort(t[sel], kind="stable")
    t, rec = t[sel][order], rec[sel][order]
    out = {}
    if len(t):
        out["cpu"] = (t, rec["cpu"].astype(float))
        if np.isfinite(rec["gpu"]).any():
            out["gpu"] = (t, rec["gpu"].astype(float))
    frecs = [f for f in frecs if (t0 is None or f["t"] >= t0) and (t1 is None or f["t"] < t1)]
    out.update(_fan_series(sorted(frecs, key=lambda f: f["t"])))
    return out


# ---- correlations ---------------------------------------------------------------------------------

def _on_grid(st, sv, g0: int, G: int) -> np.ndarray:
    st, sv = np.asarray(st, float), np.asarray(sv, float)
    ok = np.isfinite(st) & np.isfinite(sv)
    st, sv = st[ok], sv[ok]
    if len(st) < 2:
        return np.full(G, np.nan)
    order = np.argsort(st, kind="stable")
    st, sv = st[order], sv[order]
    g = g0 + np.arange(G, dtype=float)
    x = np.interp(g, st, sv)
    i = np.clip(np.searchsorted(st, g), 1, len(st) - 1)
    near = np.minimum(np.abs(g - st[i - 1]), np.abs(st[i] - g))
    x[(near > MAX_GAP_S) | (g < st[0] - MAX_GAP_S) | (g > st[-1] + MAX_GAP_S)] = np.nan
    return x


def _detrend(a: np.ndarray, span: int = DETREND_S) -> np.ndarray:
    """Subtract a centred moving mean (NaN-aware) along axis 0; a constant stretch comes out exactly 0."""
    m = np.isfinite(a)
    z = np.where(m, a, 0.0)
    pad = np.zeros((1,) + a.shape[1:])
    cs = np.concatenate((pad, np.cumsum(z, axis=0)))
    cn = np.concatenate((pad, np.cumsum(m, axis=0)))
    n = len(a)
    h = span // 2
    lo = np.clip(np.arange(n) - h, 0, n)
    hi = np.clip(np.arange(n) + h + 1, 0, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (cs[hi] - cs[lo]) / (cn[hi] - cn[lo])
        res = a - mean
        res[np.abs(res) <= 1e-9 * (1 + np.abs(a))] = 0.0       # the running sums' rounding noise, not a signal
    return np.where(m, res, np.nan)


def _pearson(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Masked Pearson r of xs (n,) against every column of ys (n, B); also the counts."""
    m = np.isfinite(xs)[:, None] & np.isfinite(ys)
    n = m.sum(axis=0).astype(float)
    x = np.where(m, xs[:, None], 0.0)
    y = np.where(m, ys, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sx, sy = x.sum(0), y.sum(0)
        cov = (x * y).sum(0) - sx * sy / n
        vx = (x * x).sum(0) - sx ** 2 / n
        vy = (y * y).sum(0) - sy ** 2 / n
        r = np.where((n >= 10) & (vx > 0) & (vy > 0), cov / np.sqrt(np.abs(vx * vy)), np.nan)
    return r, n


class _Columns:
    """_pearson(xs, ys[rows]) for many row slices of one big ys (n, B), with identical results (the same sums in
    the same order): ys's mask and ys with gaps as 0 are made once, and each call reuses buffers."""

    def __init__(self, ys: np.ndarray):
        self.fy = np.isfinite(ys)
        self.yz = np.where(self.fy, ys, 0.0)
        self.xb = np.empty_like(self.yz)
        self.pb = np.empty_like(self.yz)
        self.yb: np.ndarray | None = None
        self.mb: np.ndarray | None = None

    def pearson(self, xs: np.ndarray, rows: slice) -> tuple[np.ndarray, np.ndarray]:
        k = len(xs)
        fx = np.isfinite(xs)
        if fx.all():                                    # the mask is ys's; y (gaps as 0) is a slice of yz
            m, y = self.fy[rows], self.yz[rows]
        else:
            if self.yb is None:
                self.yb, self.mb = np.empty_like(self.yz), np.empty_like(self.fy)
            m = np.logical_and(fx[:, None], self.fy[rows], out=self.mb[:k])
            y = self.yb[:k]
            y[...] = 0.0
            np.copyto(y, self.yz[rows], where=m)
        x, p = self.xb[:k], self.pb[:k]
        x[...] = 0.0
        np.copyto(x, xs[:, None], where=m)
        n = m.sum(axis=0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            sx, sy = x.sum(0), y.sum(0)
            cov = np.multiply(x, y, out=p).sum(0) - sx * sy / n
            vx = np.multiply(x, x, out=p).sum(0) - sx ** 2 / n
            vy = np.multiply(y, y, out=p).sum(0) - sy ** 2 / n
            r = np.where((n >= 10) & (vx > 0) & (vy > 0), cov / np.sqrt(np.abs(vx * vy)), np.nan)
        return r, n


def _z_for(p: float) -> float:
    """z with an upper normal tail of p."""
    lo, hi = 0.0, 40.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid / math.sqrt(2)) > p:
            lo = mid
        else:
            hi = mid
    return hi


def _hz_text(f: float) -> str:
    return f"{f / 1000:.1f} kHz" if f >= 1000 else f"{f:.0f} Hz"


def _signal_text(name: str) -> str:
    if name.startswith("fan:"):
        return f"the {name[4:]} fan speed"
    return {"cpu": "the CPU load", "gpu": "the GPU load"}.get(name, name)


def _sentence(band_hz: float, name: str, r: float, lag: float) -> str:
    when = ("at the same time as" if abs(lag) < 0.5 else
            f"about {lag:.1f} s after" if lag > 0 else f"about {-lag:.1f} s before")
    up, down = ("louder", "quieter") if r > 0 else ("quieter", "louder")
    return (f"Sound around {_hz_text(band_hz)} gets {up} {when} {_signal_text(name)} rises, and {down} when it "
            f"falls (r = {r:.2f}).")


def correlations(band_times, band_levels, stats: dict, band_hz=None, max_lag_s: int = MAX_LAG_S,
                 min_r: float = MIN_R, alpha: float = ALPHA) -> list[dict]:
    """Which sound bands rise or fall with each PC signal: [{band_hz, signal, r, lag_s, direction, sentence, n_s,
    z}], strongest first.

    band_times (n,) Unix seconds; band_levels (n, B) dB (band_hz defaults to monitor.MEL_HZ when B = 64); stats
    {name: (times, values)}. Both go on a 1 s grid with slow drifts (DETREND_S moving mean) removed, and each band
    is compared with each signal at lags -max_lag_s..+max_lag_s (positive lag_s: the band changes after the
    signal). Kept when |r| >= min_r and significant at `alpha`, allowing for the number of tests and for how
    smooth both series are. direction "rises": louder when the signal rises; "falls": quieter."""
    t = np.asarray(band_times, float)
    lv = np.asarray(band_levels, float)
    if lv.ndim == 1:
        lv = lv[:, None]
    if not len(t) or not stats:
        return []
    B = lv.shape[1]
    if band_hz is None:
        if B == 64:
            from .monitor import MEL_HZ
            band_hz = MEL_HZ
        else:
            band_hz = np.arange(B, dtype=float)
    band_hz = np.asarray(band_hz, float)
    g0 = int(math.floor(t.min()))
    G = int(math.floor(t.max())) - g0 + 1
    Y = np.full((G, B), np.nan)
    Y[np.clip(np.round(t - g0).astype(np.int64), 0, G - 1)] = lv
    Y = _detrend(Y)
    lags = np.arange(-int(max_lag_s), int(max_lag_s) + 1)
    z_crit = _z_for(0.5 * alpha / (B * len(lags) * len(stats)))
    out = []
    cols, ay = None, None
    for name, (st, sv) in stats.items():
        X = _detrend(_on_grid(st, sv, g0, G)[:, None])[:, 0]
        if np.isfinite(X).sum() < 60:
            continue
        if cols is None:                                # the sound side is the same for every signal
            cols = _Columns(Y)
            ay = np.array([_pearson(Y[:-1, b], Y[1:, b:b + 1])[0][0] for b in range(B)])
        R = np.full((len(lags), B), np.nan)
        N = np.zeros((len(lags), B))
        for i, lag in enumerate(lags):
            if lag >= 0:
                R[i], N[i] = cols.pearson(X[:G - lag], slice(lag, None))
            else:
                R[i], N[i] = cols.pearson(X[-lag:], slice(None, G + lag))
        ax = float(_pearson(X[:-1], X[1:, None])[0][0])
        A = np.abs(R)
        for b in range(B):
            col = A[:, b]
            if not np.isfinite(col).any():
                continue
            i = int(np.nanargmax(col))
            r = float(R[i, b])
            if abs(r) < min_r:
                continue
            lag = float(lags[i])
            if 0 < i < len(lags) - 1 and np.isfinite(col[i - 1]) and np.isfinite(col[i + 1]):
                den = col[i - 1] - 2 * col[i] + col[i + 1]
                if den < 0:
                    lag += float(min(max(0.5 * (col[i - 1] - col[i + 1]) / den, -0.5), 0.5))
            rho = ax * ay[b] if np.isfinite(ax) and np.isfinite(ay[b]) else 0.0
            rho = min(max(rho, -0.99), 0.99)
            neff = N[i, b] * (1 - rho) / (1 + rho)
            if neff <= 4:
                continue
            z = math.atanh(min(abs(r), 0.999999)) * math.sqrt(neff - 3)
            if z < z_crit:
                continue
            f = float(band_hz[b])
            out.append({"band_hz": round(f, 1), "signal": name, "r": round(r, 3), "lag_s": round(lag, 2),
                        "direction": "rises" if r > 0 else "falls", "sentence": _sentence(f, name, r, lag),
                        "n_s": int(N[i, b]), "z": round(z, 1)})
    out.sort(key=lambda d: -abs(d["r"]))
    return out


def window_correlations(t0: float, t1: float, root: Path | None = None) -> dict:
    """The monitor's saved Mel features vs the CPU/GPU/fan log between t0 and t1 (Unix seconds; at most the last
    MAX_SECONDS). root is the monitor folder. Returns {available, signals, seconds, count, list, note}."""
    from . import monitor
    root = root or monitor.folder()
    t0 = max(float(t0), float(t1) - MAX_SECONDS)
    stats = read_log(t0, t1, root / "system")
    note = ("Sound bands (the monitor's 64 Mel bands, once a second) that rise or fall with the PC's CPU/GPU load "
            "or fan speeds within 5 s, after removing slow drifts; r is the correlation (1 = always together), "
            "lag_s how long after the signal the sound changes.")
    if not stats:
        return {"available": False, "signals": [], "seconds": 0, "count": 0, "list": [],
                "note": "No CPU/GPU log for this time: the app logs it while the Room monitor runs."}
    d0, d1 = dt.date.fromtimestamp(t0), dt.date.fromtimestamp(t1)
    recs = [monitor._features(root, (d0 + dt.timedelta(days=k)).isoformat()) for k in range((d1 - d0).days + 1)]
    rec = np.concatenate(recs) if recs else np.zeros(0, monitor.FEATURE_RECORD)
    ft = rec["t"].astype(float)
    rec = rec[(ft >= t0) & (ft < t1)]
    if len(rec) < 60:
        return {"available": False, "signals": sorted(stats), "seconds": int(len(rec)), "count": 0, "list": [],
                "note": "Not enough monitor features (sound levels) for this time to compare with the CPU/GPU log."}
    levels = monitor.FEATURE_DB0 + monitor.FEATURE_STEP * rec["mel"].astype(np.float32)
    found = correlations(rec["t"].astype(float), levels, stats, monitor.MEL_HZ)
    return {"available": True, "signals": sorted(stats), "seconds": int(len(rec)), "count": len(found),
            "list": found[:LIST_MAX], "note": note}
