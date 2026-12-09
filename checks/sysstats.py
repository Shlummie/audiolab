"""PC load log and sound-band correlations.

1. Synthetic series (30 minutes, the monitor's 64 Mel bands once a second): a band that gets louder 2 s after
   the CPU load rises is found (lag 2 +- 0.5 s, "rises"), a band that gets quieter with it is found ("falls"),
   and a band following an unrelated on/off process isn't, nor is anything reported for an unrelated GPU signal.
   The same data saved as monitor features + system log comes through `monitor.summary`'s correlations.
   Constant bands against a constant CPU load give no correlations, and a torn record at the end of a day file
   (a crash mid-write) doesn't garble the samples appended after it.
2. Live, briefly: one CPU sample on this PC is 0-100 %; the logger writes and reads back a few samples; GPU and
   fan availability are reported (absent is not a failure).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import datetime as dt
import time

import numpy as np

from audiolab import monitor, sysstats

T0 = 1793000000          # a Unix time (2026-10-26) for the synthetic data
SECONDS = 1800


def on_off(seconds: int, seed: int) -> np.ndarray:
    """A load that jumps between random levels (5-95 %) every 10-60 s, plus a little jitter."""
    rng = np.random.default_rng(seed)
    out = np.empty(seconds)
    i = 0
    while i < seconds:
        d = int(rng.integers(10, 61))
        out[i:i + d] = rng.uniform(5, 95)
        i += d
    return out + 2.0 * rng.standard_normal(seconds)


def main() -> None:
    t_start = time.time()
    facts, fails = {}, []

    # 1. synthetic
    rng = np.random.default_rng(1)
    times = T0 + np.arange(SECONDS, dtype=float)
    cpu, gpu, other = on_off(SECONDS, 2), on_off(SECONDS, 3), on_off(SECONDS, 4)
    levels = -90.0 + rng.standard_normal((SECONDS, 64))
    lagged = np.concatenate((np.full(2, cpu[0]), cpu[:-2]))         # cpu(t - 2 s)
    levels[:, 20] += 0.1 * lagged
    levels[:, 30] -= 0.08 * cpu
    levels[:, 45] += 0.1 * other
    found = sysstats.correlations(times, levels, {"cpu": (times, cpu), "gpu": (times, gpu)}, monitor.MEL_HZ)
    by = {(d["signal"], d["band_hz"]): d for d in found}
    hz = [round(float(monitor.MEL_HZ[b]), 1) for b in (20, 30, 45)]
    b20, b30 = by.get(("cpu", hz[0])), by.get(("cpu", hz[1]))
    facts.update(found=[{k: d[k] for k in ("band_hz", "signal", "r", "lag_s", "direction")} for d in found],
                 follower=b20 and b20["sentence"], inverse=b30 and b30["sentence"])
    if not (b20 and abs(b20["lag_s"] - 2.0) <= 0.5 and b20["direction"] == "rises"):
        fails.append("lagged follower not found")
    if not (b30 and abs(b30["lag_s"]) <= 0.5 and b30["direction"] == "falls"):
        fails.append("inverse follower not found")
    if any(d["band_hz"] == hz[2] for d in found) or any(d["signal"] == "gpu" for d in found):
        fails.append("unrelated band/signal reported")
    if len(found) != 2:
        fails.append("extra bands reported")

    # the same data through the monitor's saved features and the system log (monitor summary)
    root = monitor.folder()
    day = dt.date.fromtimestamp(T0).isoformat()
    rec = np.zeros(SECONDS, monitor.FEATURE_RECORD)
    rec["t"] = times.astype(np.uint32)
    rec["mel"] = np.clip(np.round((levels - monitor.FEATURE_DB0) / monitor.FEATURE_STEP), 0, 255)
    (root / day).mkdir(parents=True, exist_ok=True)
    (root / day / "features.bin").write_bytes(rec.tobytes())
    sysstats.save_log(times, cpu, gpu)
    summ = monitor.summary(float(T0), float(T0 + SECONDS)).get("correlations", {})
    listed = summ.get("list", []) if isinstance(summ, dict) else []
    facts.update(summary_available=summ.get("available") if isinstance(summ, dict) else None,
                 summary_found=[(d["signal"], d["band_hz"], d["lag_s"]) for d in listed])
    if not any(d["signal"] == "cpu" and d["band_hz"] == hz[0] and abs(d["lag_s"] - 2) <= 0.5 for d in listed):
        fails.append("monitor summary correlations")

    # constant series (a band stuck at the floor, the CPU pinned): nothing to correlate
    flat = np.full((SECONDS, 64), -170.0) + np.linspace(0, 60, 64)
    spurious = {}
    for c in (0.5, 3.7, 12.3, 37.0, 63.21, 99.9, 100.0):
        got = sysstats.correlations(times, flat, {"cpu": (times, np.full(SECONDS, c))}, monitor.MEL_HZ)
        if got:
            spurious[c] = [(d["band_hz"], d["r"]) for d in got[:3]]
    facts["constant_correlations"] = spurious
    if spurious:
        fails.append("constant series correlated")

    # a torn record (crash mid-write) at the end of a day file
    torn = H.TMP / "torn-system"
    sysstats.save_log(T0 + np.arange(100, dtype=float), np.full(100, 40.0), None, torn)
    day_file = next(torn.glob("*.bin"))
    day_file.write_bytes(day_file.read_bytes()[:-5])
    sysstats.save_log(T0 + 200 + np.arange(100, dtype=float), np.full(100, 40.0), None, torn)
    tb, cb = sysstats.read_log(root=torn).get("cpu", (np.zeros(0), np.zeros(0)))
    facts.update(torn_samples=int(len(tb)), torn_t_max=float(tb.max()) if len(tb) else None)
    if not (len(tb) == 199 and tb.max() == T0 + 299 and np.all(cb == 40.0)):
        fails.append("torn record garbles the log")

    # 2. live, briefly
    c = sysstats.cpu_sample(0.5)
    facts["cpu_sample_pct"] = None if c is None else round(c, 1)
    if c is None or not 0.0 <= c <= 100.0:
        fails.append("live CPU sample")
    logger = sysstats.SystemLogger()
    logger.start()
    time.sleep(3.5)
    status = logger.status_text()
    logger.close()
    back = sysstats.read_log(time.time() - 60, None)
    cpu_back = back.get("cpu", (np.zeros(0), np.zeros(0)))[1]
    facts.update(logger_samples=int(len(cpu_back)), logger_status=status,
                 logger_cpu=[round(float(v), 1) for v in cpu_back],
                 availability=logger.availability())
    if len(cpu_back) < 2 or not np.all((cpu_back >= 0) & (cpu_back <= 100)):
        fails.append("logger")
    gpu_meter = sysstats.GpuMeter()
    time.sleep(1.0)
    g = gpu_meter.sample()
    gpu_meter.close()
    facts.update(gpu_source=gpu_meter.source, gpu_pct=None if g is None else round(g, 1), gpu_note=gpu_meter.note)
    if g is not None and not 0.0 <= g <= 100.0:
        fails.append("GPU sample out of range")
    facts["fans"] = sysstats.fans()

    facts["fails"] = fails
    facts["runtime_s"] = round(time.time() - t_start, 1)
    H.report("sysstats", not fails, **facts)


if __name__ == "__main__":
    main()
