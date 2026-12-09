"""Command line and MCP server robustness (cli.py, lab.py, audio_io.py, mcp_server.py) with fakes only: no mic,
speakers, CPU load, stripes window or running MCP server. Bad --sweep/--load/--channel values are refused before
anything starts; --save/--dedoppler-out paths are checked before recording (and --dedoppler-out again right before
writing); no stale markers file; samples that aren't numbers give strict JSON and are reported by analyze, compare,
doppler and hum; parallel saves get their own names and a failed write leaves no empty file; MCP values and paths
starting with '-' stay values; cancelling an MCP call stops its child; --start doesn't shift the Unusual picture's
hour; compare uses the baseline marker; map is read-only; run_experiment's rounds start at 2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import datetime as dt
import io
import json
import os
import threading
import time
import types

import anyio
import numpy as np
import soundfile as sf

from audiolab import (audio_io, callquality, cli, colour_modes, doppler, doppler_gui, humlog, lab,
                      roommap, runs, spoof)
from audiolab.callquality_window import CallQualityWindow, ComparePanel
from audiolab import mcp_server as M
from audiolab.audio_io import Marker
from audiolab.experiments import ToneSetup
from audiolab.recording_window import RecordingCanvas

T0 = time.perf_counter()
failures: list[str] = []
facts: dict = {}


def expect(ok: bool, what: str) -> None:
    if not ok:
        failures.append(what)


@contextlib.contextmanager
def patched(obj, name: str, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _not_json(word: str):
    raise ValueError(f"not strict JSON: {word}")


def run_cli(argv: list) -> tuple[int, dict]:
    """`audiolab ARGS` in-process: (exit code, its JSON, parsed strictly: NaN/Infinity are refused)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            code = cli.main([str(a) for a in argv])
        except SystemExit as e:                 # argparse usage errors
            code = e.code
    text = out.getvalue()
    try:
        return code, json.loads(text, parse_constant=_not_json)
    except ValueError as e:
        return code, {"_bad_output": f"{e}: {text[:300]}"}


def wav(name: str, x: np.ndarray, fs: int, markers: list[Marker] | None = None) -> Path:
    path = H.TMP / name
    sf.write(str(path), np.asarray(x, np.float32), fs, subtype="FLOAT")
    if markers:
        audio_io.write_markers(path, markers)
    return path


def sine(seconds: float, fs: int, hz: float = 1000.0, amp: float = 0.5) -> np.ndarray:
    return (amp * np.sin(2 * np.pi * hz * np.arange(int(seconds * fs)) / fs)).astype(np.float32)


class Recorded:
    """Stands in for a function: records each call's arguments and returns `result` (or raises it)."""

    def __init__(self, result=None):
        self.calls: list[tuple] = []
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def fake_capture(seconds: float = 2.0, markers: list[Marker] | None = None) -> lab.Capture:
    fs = 8000
    rng = np.random.default_rng(2)
    x = (sine(seconds, fs, 1000.0, 0.1) + 0.001 * rng.standard_normal(int(seconds * fs))).astype(np.float32)
    return lab.Capture(x, fs, "microphone: fake", list(markers or []), 1)


# ---------------------------------------------------------------------------------------------- F-1 sweep length
sweep_errors = {}
for argv in (["listen", "--seconds", "1", "--sweep", "40:20000:0"], ["listen", "--seconds", "1", "--sweep", "40:20000:-5"],
             ["listen", "--seconds", "1", "--sweep", "40:20000:0.2"], ["tone", "--seconds", "1", "--sweep", "40:20000:0"]):
    started = Recorded(lab.LabError("fake: recording/playing started"))
    with patched(lab, "capture", started), patched(lab, "play", started):
        code, res = run_cli(argv)
    sweep_errors[argv[-1] + " " + argv[0]] = res.get("error")
    expect(code == 1 and "0.5" in (res.get("error") or "") and not started.calls,
           f"F-1: {argv} wasn't refused before starting: {code} {res}, started {len(started.calls)}x")
code, res = run_cli(["tone", "--seconds", "1", "--sweep", "40:20000:0.5", "--level", "-60"])
expect(code == 0 and res.get("dropouts") is not None, f"F-1: a 0.5 s sweep (the shortest) no longer plays: {code} {res}")
cap = lab.capture(1.0, tone=ToneSetup(sweep=True, sweep_s=0.2, level_db=-60))       # fake mic and speakers
restarts = [round(m.start, 3) for m in cap.markers if m.label == "sweep restarts"]
facts["sweep_0.2s_restart_markers"] = restarts
expect(restarts == [0.2, 0.7], f"F-1: sweep restart markers {restarts}, expected [0.2, 0.7] (played every 0.5 s)")

# ---------------------------------------------------------------------------------------------- F-9 --load pulse:N
load_errors = {}
for value in ("pulse:0", "pulse:-2", "pulse:abc"):
    started = Recorded(lab.LabError("fake: recording started"))
    with patched(lab, "capture", started):
        code, res = run_cli(["listen", "--seconds", "1", "--load", value])
    load_errors[value] = res.get("error")
    expect(code == 1 and "SECONDS > 0" in (res.get("error") or "") and not started.calls,
           f"F-9: --load {value}: {code} {res}, recording started {len(started.calls)}x")
started = Recorded(fake_capture())
with patched(lab, "capture", started):
    code, res = run_cli(["listen", "--seconds", "1", "--load", "pulse:1.5"])
expect(code == 0 and started.calls and started.calls[0][0][6] == 1.5, f"F-9: --load pulse:1.5 broke: {code} {res}")


class FakeCpuLoad:
    """Stands in for the CPU load helper (no process, no load)."""

    def __init__(self, priority="below_normal"):
        self.busy = False

    def prepare(self):
        pass

    def set_busy(self, on):
        self.busy = on

    def shutdown(self):
        pass


with patched(lab, "CpuLoad", FakeCpuLoad):
    try:
        lab.capture(0.5, load="pulse", load_period_s=0)
        failures.append("F-9: lab.capture accepted load_period_s=0")
    except lab.LabError as e:
        load_errors["lab.capture period 0"] = str(e)

# ---------------------------------------------------------------------------------------------- F-2 zebra channel
H.app()
zebra_errors = {}
for channel in (2, 0):
    opened = Recorded(RuntimeError("fake: the mic was opened"))
    with patched(lab, "LiveInput", opened):
        try:
            lab.zebra(screen=1, hold_s=1, channel=channel)
            zebra_errors[channel] = None
        except lab.LabError as e:
            zebra_errors[channel] = str(e)
    expect(not opened.calls and "channel" in (zebra_errors[channel] or ""),
           f"F-2: zebra channel {channel} on a 1-channel mic: {zebra_errors[channel]!r}, mic opened {len(opened.calls)}x")

# ---------------------------------------------------------------------------------------------- F-3 --save paths
saved = H.TMP / "saves"
saved.mkdir()
lab.save_capture(fake_capture(1.0, [Marker(0.2, "CPU busy", 0.6)]), "t", str(saved / "t.wav"))
lab.save_capture(fake_capture(1.0), "t", str(saved / "t.wav"))
stale = audio_io.read_markers(saved / "t.wav")
expect(stale == [], f"F-3: saving without markers kept the old markers file: {stale}")
started = Recorded(fake_capture())
with patched(lab, "capture", started):
    code, res = run_cli(["listen", "--seconds", "2", "--save", saved / "myrec"])
expect(code == 0 and res.get("wav") == str((saved / "myrec.wav").resolve()) and (saved / "myrec.wav").is_file(),
       f"F-3: --save without an extension: {code} {res.get('wav') or res}")
save_errors = {}
for bad in ("x.mp3", "x.flac"):
    started = Recorded(fake_capture())
    with patched(lab, "capture", started):
        code, res = run_cli(["listen", "--seconds", "2", "--save", saved / bad])
    save_errors[bad] = res.get("error")
    expect(code == 1 and Path(bad).suffix in (res.get("error") or "") and not started.calls,
           f"F-3: --save {bad}: {code} {res}, recorded first {len(started.calls)}x")
shown = Recorded((fake_capture(), {}))
with patched(lab, "zebra", shown):
    code, res = run_cli(["zebra", "--save", saved / "z.mp3"])
expect(code == 1 and not shown.calls, f"F-3: zebra --save z.mp3 showed the stripes first: {code} {res}")
src = wav("pass.wav", sine(3.0, 8000), 8000)
steadied = types.SimpleNamespace(audio=sine(1.0, 8000), fs=8000)
analysed = Recorded(({"dedoppler": {}}, steadied))
with patched(doppler, "analyse", analysed):
    code, res = run_cli(["doppler", src, "--dedoppler-out", saved / "steady.mp3"])
    expect(code == 1 and not analysed.calls, f"F-3: --dedoppler-out steady.mp3 analysed first: {code} {res}")
    code, res = run_cli(["doppler", src, "--dedoppler-out", saved / "steady"])
    expect(code == 0 and (saved / "steady.wav").is_file(), f"F-3: --dedoppler-out without an extension: {code} {res}")
    code, res = run_cli(["doppler", src, "--dedoppler-out"])
    out = (res.get("dedoppler") or {}).get("wav")
    expect(code == 0 and out and sf.info(out).frames == 8000, f"F-3: --dedoppler-out to recordings/: {code} {res}")
taken = saved / "taken.wav"


def other_run_takes_it(*args, **kwargs):
    """Analysing takes a while: meanwhile another run writes the same --dedoppler-out name."""
    taken.write_bytes(b"the other run's sound")
    return {"dedoppler": {}}, steadied


with patched(doppler, "analyse", other_run_takes_it):
    code, res = run_cli(["doppler", src, "--dedoppler-out", taken])
expect(code == 1 and "already exists" in (res.get("error") or "") and taken.read_bytes() == b"the other run's sound",
       f"F-3: --dedoppler-out overwrote a file made while analysing: {code} {res}")

# ---------------------------------------------------------------------------------------------- F-6 broken samples
x = sine(2.0, 8000)
x[100], x[200] = np.nan, np.inf
broken = wav("broken.wav", x, 8000)
code, res = run_cli(["analyze", broken])
facts["non_finite_analyze"] = {k: res.get(k) for k in ("non_finite_samples", "level", "_bad_output", "error")}
expect(code == 0 and res.get("non_finite_samples") == 2 and res.get("level", {}).get("clipped") is False
       and abs((res.get("level", {}).get("peak_dbfs") or 0) + 6.0) < 0.2,
       f"F-6: analyze of a file with a NaN and an Inf sample: {code} {facts['non_finite_analyze']}")
with patched(lab, "analyze", lambda *a, **k: {"value": float("nan")}):
    code, res = run_cli(["analyze", wav("fine.wav", sine(1.0, 8000), 8000)])
expect(code == 1 and isinstance(res.get("error"), str), f"F-6: a NaN in a result printed non-strict JSON: {code} {res}")
reported = {}
with patched(callquality, "compare", lambda x, fs: {}), patched(callquality, "public", lambda found: {}), \
        patched(doppler, "analyse", lambda *a, **k: ({}, None)), \
        patched(humlog, "follows_grid", lambda *a, **k: {}):
    for argv in (["compare", broken], ["doppler", broken], ["hum", "line", broken, "--hz", "120"]):
        code, res = run_cli(argv)
        reported[argv[0]] = res.get("non_finite_samples")
        expect(code == 0 and res.get("non_finite_samples") == 2 and res.get("non_finite_note"),
               f"F-6: {argv[0]} on a file with a NaN and an Inf sample didn't say so: {code} {res}")
facts["non_finite_reported"] = reported

# ---------------------------------------------------------------------------------------------- F-7 unique names
same_second = types.SimpleNamespace(datetime=types.SimpleNamespace(now=lambda: dt.datetime(2027, 1, 15, 1, 0, 0)))
names: list[Path] = []
with patched(audio_io, "dt", same_second):
    threads = [threading.Thread(target=lambda: names.append(audio_io.capture_path(H.TMP / "names", "x", ".wav")))
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
facts["parallel_names"] = sorted(p.name for p in names)
expect(len(set(names)) == 8, f"F-7: 8 saves in the same second got {len(set(names))} names: {facts['parallel_names']}")

# ---------------------------------------------------------------------------------------------- failed writes
FOLDERS = (H.TMP / "recordings", H.TMP / "pictures", H.TMP / "spoofs")


def all_files() -> set:
    return {p for folder in FOLDERS for p in folder.rglob("*")}


def broken_writer(path, *args, **kwargs):
    Path(str(path)).write_bytes(b"half")            # some bytes made it, then the disk was full
    raise OSError("fake: disk full")


class NoPixmap:
    """A grab() whose save() fails, as QPixmap.save does (it only returns False)."""

    def save(self, *args):
        return False


def leaves_nothing(what: str, fn) -> None:
    before = all_files()
    try:
        fn()
    except (OSError, lab.LabError):
        pass
    left = sorted(p.name for p in all_files() - before)
    expect(not left, f"failed write ({what}) left {left}")


card = types.SimpleNamespace(rec=types.SimpleNamespace(path=Path("pass.wav")), dd=steadied)
bank = {"fs": 48000, "sounds": [np.zeros(10)], "room_power": np.ones(4), "room_rms": 0.1, "per_minute": 1.0}
status = Recorded()
cq_window = types.SimpleNamespace(name="x", tag="x", picture=NoPixmap, panel=types.SimpleNamespace(grab=NoPixmap),
                                  status=types.SimpleNamespace(setText=status))
with patched(audio_io, "write_wav", broken_writer):
    leaves_nothing("lab.save_capture", lambda: lab.save_capture(fake_capture(), "failing"))
    leaves_nothing("runs.save_together", lambda: runs.save_together(sine(1.0, 8000), 8000, [], {}, "failing"))
    leaves_nothing("DopplerCard._write", lambda: doppler_gui.DopplerCard._write(card, H.TMP / "recordings"))
    with patched(doppler, "analyse", lambda *a, **k: ({"dedoppler": {}}, steadied)):
        leaves_nothing("doppler --dedoppler-out", lambda: run_cli(["doppler", src, "--dedoppler-out"]))
with patched(np, "savez_compressed", broken_writer):
    leaves_nothing("spoof.save_bank", lambda: spoof.save_bank(bank, audio_io.capture_path(H.TMP / "spoofs", "r", ".npz")))
with patched(RecordingCanvas, "grab", lambda self: NoPixmap()):
    leaves_nothing("analyze --png", lambda: expect(run_cli(["analyze", src, "--png"])[0] == 1,
                                                   "analyze --png succeeded although the picture wasn't saved"))
with patched(ComparePanel, "grab", lambda self: NoPixmap()):
    cq_wav = wav("speech-ish.wav", sine(1.0, 48000, 440.0, 0.2) + sine(1.0, 48000, 3000.0, 0.05), 48000)
    leaves_nothing("compare --png", lambda: expect(run_cli(["compare", cq_wav, "--png"])[0] == 1,
                                                   "compare --png succeeded although the picture wasn't saved"))
leaves_nothing("call quality window: Save picture", lambda: CallQualityWindow.save_picture(cq_window))
expect(status.calls and "Couldn't save" in status.calls[-1][0][0], f"call quality window said {status.calls}")

# ---------------------------------------------------------------------------------------------- F-5 unusual hour
fs = 8000
long_wav = wav("two hours.wav", sine(20.0, fs, 120.0, 0.05), fs)
end_time = dt.datetime(2027, 1, 15, 1, 0, 0)
os.utime(long_wav, (end_time.timestamp(), end_time.timestamp()))
asked = Recorded(None)
with patched(colour_modes, "monitor_normal", asked), patched(lab, "render_png", lambda *a, **k: H.TMP / "p.png"):
    code, res = run_cli(["analyze", long_wav, "--start", "10", "--end", "15", "--png", "--colors", "unusual"])
got = asked.calls[0][0][0] if asked.calls else None
facts["unusual_hour_for_10_to_15_s"] = got.isoformat() if got else None
expect(code == 0 and got is not None and abs((got - (end_time - dt.timedelta(seconds=10))).total_seconds()) < 0.5,
       f"F-5: the 10-15 s stretch's start is {got}, expected {end_time - dt.timedelta(seconds=10)}: {code} {res}")

# ---------------------------------------------------------------------------------------------- L-8, L-9 compare
code, res = run_cli(["compare", wav("long.wav", sine(601.0, 1000, 100.0), 1000)])
expect(code == 1 and "--start/--end" in (res.get("error") or ""), f"L-8: compare of 601 s: {code} {res}")
drawn = Recorded(H.TMP / "cq.png")
with patched(callquality, "compare", lambda x, fs: {}), patched(callquality, "public", lambda found: {}), \
        patched(callquality, "render_png", drawn):
    code, res = run_cli(["compare", wav("run.wav", sine(10.0, 8000), 8000, [Marker(2.0, "baseline", 4.0)]),
                         "--png", "--colors", "changes"])
    used = drawn.calls[-1][0][2].get("baseline") if drawn.calls else None
    expect(code == 0 and used == (2.0, 4.0) and res.get("picture_baseline_s") == [2.0, 4.0],
           f"L-9: compare --colors changes used baseline {used} ({res.get('picture_baseline_s')}), expected 2-4 s")
    code, res = run_cli(["compare", wav("plain.wav", sine(10.0, 8000), 8000), "--png", "--colors", "changes"])
    used = drawn.calls[-1][0][2].get("baseline") if drawn.calls else None
    expect(code == 0 and used == (0.0, 5.0), f"L-9: without a baseline marker compare used {used}, expected 0-5 s")
    code, res = run_cli(["compare", wav("named.wav", sine(2.0, 8000), 8000), f"--png={H.TMP / 'cq pic'}"])
    called = drawn.calls[-1][0] if drawn.calls else ()
    facts["compare_png_path_note"] = [str(a) for a in called[3:6]]
    expect(code == 0 and str(called[3]).endswith("cq pic.png") and called[5].startswith("named.wav")
           and str(H.TMP) not in called[5], f"REC-26/REC-21: compare --png PATH without .png: {code} {res}, "
                                             f"drawn with {facts['compare_png_path_note']}")
rendered = Recorded(H.TMP / "p.png")
with patched(lab, "render_png", rendered):
    code, res = run_cli(["analyze", src, f"--png={H.TMP / 'pic'}"])
    expect(code == 0 and rendered.calls and str(rendered.calls[-1][0][3]).endswith("pic.png"),
           f"REC-26: analyze --png PATH without an extension didn't add .png: {code} {res}")
    n_calls = len(rendered.calls)
    code, res = run_cli(["analyze", src, f"--png={H.TMP / 'pic.jpg'}"])
    expect(code == 1 and "PNG" in (res.get("error") or "") and len(rendered.calls) == n_calls,
           f"REC-26: analyze --png pic.jpg wasn't refused up front: {code} {res}")

# ---------------------------------------------------------------------------------------------- I-6 map read-only
analyses = Recorded(types.SimpleNamespace(to_dict=lambda curves=False: {}))
fake_session = types.SimpleNamespace(folder=H.TMP / "maps" / "s", analyse=analyses)
with patched(roommap.Session, "load", staticmethod(lambda name: fake_session)):
    for extra in ([], ["--no-drift-correction"]):
        code, res = run_cli(["map", "latest", *extra])
facts["map_save_flags"] = [kw.get("save") for _, kw in analyses.calls]
expect(len(analyses.calls) == 2 and all(kw.get("save") is False for _, kw in analyses.calls),
       f"I-6: map rewrote session.json: analyse(save=...) {facts['map_save_flags']}")


# ---------------------------------------------------------------------------------------------- F-8, G-3 MCP args
async def mcp_args(tool, **kwargs) -> list[str]:
    sent = []

    async def fake_cli(args, timeout):
        sent.append([str(a) for a in args])
        return {}

    with patched(M, "_cli", fake_cli):
        await tool(**kwargs)
    return sent[0]


dash = {}
for tool, kwargs, field, want in (
        (M.run_experiment, {"experiment": "transmitter", "text": "-HI-"}, "text", "-HI-"),
        (M.run_experiment, {"experiment": "whine", "device": "-USB-"}, "device", "-USB-"),
        (M.listen, {"device": "-USB-", "sweep": "-1:20:1"}, "sweep", "-1:20:1"),
        (M.listen, {"device": "-USB-"}, "device", "-USB-"),
        (M.play_tone, {"sweep": "-1:20:1"}, "sweep", "-1:20:1"),
        (M.run_zebra_experiment, {"device": "-USB-"}, "device", "-USB-"),
        (M.monitor_summary, {"since": "-2h", "until": "-1h"}, "until", "-1h"),
        (M.hum_match, {"path": "x.wav", "since": "-3d", "until": "-1d"}, "since", "-3d"),
        (M.doppler_pass, {"path": "x.wav", "dedoppler_out": "-steady.wav"}, "dedoppler_out", "-steady.wav"),
        (M.doppler_pass, {"path": "-x.wav", "dedoppler_out": ""}, "file", "-x.wav"),
        (M.doppler_pass, {"path": "-x.wav", "dedoppler_out": ""}, "dedoppler_out", ""),
        (M.analyze_recording, {"path": "-x.wav"}, "file", "-x.wav"),
        (M.analyze_recording, {"path": "-x.wav"}, "png", ""),
        (M.hum_match, {"path": "-x.wav"}, "file", "-x.wav"),
        (M.hum_line, {"path": "-x.wav", "line_hz": 120}, "file", "-x.wav"),
        (M.call_quality, {"path": "-x.wav"}, "file", "-x.wav"),
        (M.room_map, {"session": "-04 09"}, "session", "-04 09"),
        (M.room_map, {"session": "-04 09"}, "png", True),
        (M.gain_finder, {"session": "-s"}, "session", "-s")):
    argv = anyio.run(lambda: mcp_args(tool, **kwargs))
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            got = getattr(cli.build_parser().parse_args(argv), field)
        except SystemExit:
            got = "usage error"
    dash[f"{tool.__name__}.{field}"] = got
    expect(got == want, f"F-8: MCP {tool.__name__}({field}={want!r}) reached the CLI as {got!r} ({argv})")


async def run_experiment_rounds(rounds: int) -> tuple[str | None, list]:
    """(the refusal's text or None, the CLI args sent) for MCP run_experiment(whine, rounds=N)."""
    sent = []

    async def fake_cli(args, timeout):
        sent.append([str(a) for a in args])
        return {}

    with patched(M, "_cli", fake_cli):
        try:
            r = await M.server.call_tool("run_experiment", {"experiment": "whine", "rounds": rounds})
            refusal = " ".join(getattr(c, "text", "") for c in r.content) if getattr(r, "is_error", False) else None
        except Exception as e:
            refusal = str(e)
    return refusal, sent


refusal, sent = anyio.run(run_experiment_rounds, 1)
expect(refusal is not None and "rounds" in refusal and not sent,
       f"G-3: MCP run_experiment(rounds=1): refusal {refusal!r}, ran {sent}")
refusal, sent = anyio.run(run_experiment_rounds, 2)
expect(refusal is None and sent and "--rounds=2" in sent[0], f"G-3: MCP run_experiment(rounds=2): {refusal!r} {sent}")

# ---------------------------------------------------------------------------------------------- F-4 MCP cancel
fake_project = H.TMP / "fake project"
(fake_project / "audiolab").mkdir(parents=True)
(fake_project / "audiolab" / "__init__.py").write_text("")
(fake_project / "audiolab" / "__main__.py").write_text(
    "import json, os, sys, time\n"
    "mode = sys.argv[1]\n"
    "if mode == 'echo':\n"
    "    print(json.dumps({'fake': True, 'pid': os.getpid()}))\n"
    "elif mode == 'big':\n"
    "    sys.stderr.write('e' * 300000)\n"
    "    print(json.dumps({'big': 'y' * 300000}))\n"
    "else:                                   # beat FILE: a heartbeat every 50 ms for 15 s\n"
    "    end = time.time() + 15\n"
    "    while time.time() < end:\n"
    "        with open(sys.argv[2], 'a') as f:\n"
    "            f.write('.')\n"
    "        time.sleep(0.05)\n"
    "    print('{}')\n", encoding="utf-8")


def still_beating(path: Path) -> bool:
    time.sleep(0.5)                               # the kill reaches the child
    before = path.stat().st_size if path.exists() else 0
    time.sleep(0.6)
    return (path.stat().st_size if path.exists() else 0) != before


async def cancel_once_beating(beat: Path, after_s: float = 1.0) -> dict:
    """Start an MCP call, wait for its child's first heartbeat (up to 10 s), let it run `after_s` more, cancel it;
    how long the call took to return after the cancel."""
    out = {}
    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg:
            tg.start_soon(M._cli, ["beat", beat], 60)
            for _ in range(500):
                if beat.exists():
                    break
                await anyio.sleep(0.02)
            out["first_beat"] = beat.exists()
            await anyio.sleep(after_s)
            cancelled = time.perf_counter()
            scope.cancel()
    out["returned_after_s"] = round(time.perf_counter() - cancelled, 2)
    return out


mcp_facts = {}
with patched(M, "PROJECT", fake_project):
    echo = anyio.run(M._cli, ["echo"], 30)
    expect(echo.get("fake") is True, f"F-4: the stand-in command didn't run: {echo}")
    big = anyio.run(M._cli, ["big"], 30)
    expect(len(big.get("big", "")) == 300000, f"F-4: large output got lost: {str(big)[:200]}")
    beat = H.TMP / "beat1.txt"
    mcp_facts["cancel"] = anyio.run(cancel_once_beating, beat)
    mcp_facts["child_after_cancel"] = "running" if still_beating(beat) else "gone"
    expect(mcp_facts["cancel"]["first_beat"] and mcp_facts["cancel"]["returned_after_s"] < 3
           and mcp_facts["child_after_cancel"] == "gone", f"F-4: cancelling the MCP call: {mcp_facts}")
    beat = H.TMP / "beat2.txt"
    timed_out = anyio.run(M._cli, ["beat", beat], 1)
    mcp_facts["timeout_result"] = timed_out
    mcp_facts["child_after_timeout"] = "running" if still_beating(beat) else "gone"
    expect(timed_out == {"error": "Timed out after 1 s."} and mcp_facts["child_after_timeout"] == "gone",
           f"F-4: MCP timeout: {mcp_facts}")

H.report("cli_robustness", not failures, failures=failures, sweep_errors=sweep_errors, load_errors=load_errors,
         zebra_errors=zebra_errors, save_errors=save_errors, mcp_dash_values=dash, mcp=mcp_facts, **facts,
         runtime_s=round(time.perf_counter() - T0, 1))
