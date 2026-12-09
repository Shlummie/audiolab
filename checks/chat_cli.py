"""Secret chat's command line and MCP tools (cli.py `chat`, mcp_server.py chat_*) with fakes only: no mic,
speakers or running MCP server. In hidden child processes: `chat decode` finds two messages on two lanes in a
synthesized stereo WAV (channels mixed) and none in plain noise; bad input (empty or too long text, a lane out of
range, a level above -6 dB, a bad lane count, no file, a file too slow for 18-20 kHz) exits 1 with {"error": ...};
`--help` lists send, listen and decode. In this process, through the harness's fake streams: `chat send` plays
exactly the encoded message; `--listen` hears it back over a fake loopback (and not when the speakers are unheard);
`chat listen` decodes two senders; refusals open no stream. The MCP server lists chat_send, chat_listen and
chat_decode, and their texts and paths starting with "-" reach the command line as values."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import contextlib
import io
import json
import os
import subprocess
import time

import anyio
import numpy as np
import soundfile as sf

from audiolab import chat, cli, lab
from audiolab import mcp_server as M

T0 = time.perf_counter()
FS = 48000
failures: list[str] = []
facts: dict = {}
rng = np.random.default_rng(7)


def expect(ok: bool, what: str) -> None:
    if not ok:
        failures.append(what)


def _not_json(word: str):
    raise ValueError(f"not strict JSON: {word}")


def strict(text: str) -> dict:
    try:
        return json.loads(text, parse_constant=_not_json)
    except ValueError as e:
        return {"_bad_output": f"{e}: {text[:300]}"}


def run_cli(argv: list) -> tuple[int, dict]:
    """`audiolab ARGS` in this process (the harness's fake mic and speakers): (exit code, its strict JSON)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            code = cli.main([str(a) for a in argv])
        except SystemExit as e:
            code = e.code
    return code, strict(out.getvalue())


def start_child(argv: list) -> subprocess.Popen:
    """`audiolab ARGS` in a hidden child process, as the MCP server runs it (only commands that touch no device)."""
    env = {**os.environ, "PYTHONPATH": str(H.REPO), "PYTHONIOENCODING": "utf-8"}
    return subprocess.Popen([sys.executable, "-m", "audiolab", *(str(a) for a in argv)], cwd=H.REPO, env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def finish(proc: subprocess.Popen, parse: bool = True) -> tuple[int, dict | str]:
    try:
        stdout, stderr = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        return -1, {"_bad_output": "timed out"}
    return proc.returncode, strict(stdout) if parse else stdout


def noise(n: int, amp: float = 1e-3) -> np.ndarray:
    return (amp * rng.standard_normal(n)).astype(np.float32)


def write_wav(name: str, x: np.ndarray, fs: int) -> Path:
    path = H.TMP / name
    sf.write(str(path), x, fs, subtype="FLOAT")
    return path


def texts(res: dict) -> list:
    return sorted((m.get("lane"), m.get("text")) for m in res.get("messages") or [])


PLAN = chat.Plan(2)
SENT = {1: "hello from lane 1", 2: "lane 2, far"}


def two_senders(lead_s: float, tail_s: float = 1.0) -> np.ndarray:
    """Two people sending at the same time, lane 1 fast and lane 2 far, after `lead_s` of room noise."""
    a = chat.encode(SENT[1], PLAN, 1, FS, mode="fast")
    b = chat.encode(SENT[2], PLAN, 2, FS, mode="far")
    lead, late = int(lead_s * FS), int((lead_s + 0.3) * FS)       # the second starts 0.3 s later
    x = noise(late + max(len(a), len(b)) + int(tail_s * FS))
    x[lead:lead + len(a)] += a
    x[late:late + len(b)] += b
    return x


# ---------------------------------------------------------------------------------------------- child processes
mono = two_senders(0.5)
stereo = np.stack([mono, 0.7 * mono + noise(len(mono))], axis=1)       # channel 2 quieter, its own noise
two_wav = write_wav("two senders.wav", stereo, FS)
quiet_wav = write_wav("room only.wav", noise(4 * FS), FS)
slow_wav = write_wav("slow.wav", noise(16000), 16000)
too_long = "x" * (chat.MAX_BYTES + 1)
children = {
    "decode": start_child(["chat", "decode", two_wav]),
    "decode_lanes_2": start_child(["chat", "decode", "--lanes", "2", two_wav]),
    "decode_lanes_4": start_child(["chat", "decode", "--lanes", "4", two_wav]),
    "decode_none": start_child(["chat", "decode", quiet_wav]),
    "err_no_file": start_child(["chat", "decode", H.TMP / "missing.wav"]),
    "err_decode_lanes": start_child(["chat", "decode", "--lanes", "3", two_wav]),
    "err_slow_file": start_child(["chat", "decode", slow_wav]),
    "err_empty": start_child(["chat", "send", ""]),
    "err_too_long": start_child(["chat", "send", too_long]),
    "err_lane": start_child(["chat", "send", "hi", "--lanes", "2", "--lane", "3"]),
    "err_lane_0": start_child(["chat", "send", "hi", "--lane", "0"]),
    "err_level": start_child(["chat", "send", "hi", "--level", "-3"]),
    "err_level_low": start_child(["chat", "send", "hi", "--level=-200"]),
    "err_level_nan": start_child(["chat", "send", "hi", "--level", "nan"]),
    "err_send_lanes": start_child(["chat", "send", "hi", "--lanes", "5"]),
    "err_listen_seconds": start_child(["chat", "listen", "--seconds", "0"]),
    "err_listen_lanes": start_child(["chat", "listen", "--lanes", "3"]),
}
helps = {"top": start_child(["--help"]), "chat": start_child(["chat", "--help"]),
         "send": start_child(["chat", "send", "--help"])}
got = {k: finish(p) for k, p in children.items()}
help_text = {k: finish(p, parse=False) for k, p in helps.items()}

code, res = got["decode"]
facts["decode"] = res
expect(code == 0 and texts(res) == [(1, SENT[1]), (2, SENT[2])] and all(m.get("lanes") == 2 for m in res["messages"])
       and all(isinstance(m.get("snr_at_least"), bool) for m in res["messages"]),
       f"decode of two senders (every lane count tried, snr_at_least on each): {code} {res}")
expect(code == 0 and res.get("lanes") is None and res.get("rate_hz") == FS and res.get("seconds", 0) > 1,
       f"decode's lanes/rate_hz/seconds: {res}")
code, res = got["decode_lanes_2"]
expect(code == 0 and texts(res) == [(1, SENT[1]), (2, SENT[2])] and res.get("lanes") == 2,
       f"decode --lanes 2: {code} {res}")
code, res = got["decode_lanes_4"]
expect(code == 0 and res.get("messages") == [], f"decode --lanes 4 of a 2-lane chat found messages: {code} {res}")
code, res = got["decode_none"]
expect(code == 0 and res.get("messages") == [], f"decode of room noise: {code} {res}")
errors = {}
for key, (code, res) in got.items():
    if key.startswith("err_"):
        errors[key] = res.get("error")
        expect(code == 1 and isinstance(res.get("error"), str) and set(res) == {"error"},
               f"{key}: expected exit 1 with only an error, got {code} {res}")
expect("No such file" in (errors.get("err_no_file") or ""), f"missing file said {errors.get('err_no_file')!r}")
expect("-6 dB" in (errors.get("err_level") or ""), f"--level -3 said {errors.get('err_level')!r}")
for key in ("err_level_low", "err_level_nan"):
    expect("-90" in (errors.get(key) or ""), f"{key} said {errors.get(key)!r} (the range is -90 to -6 dB)")
for key, (code, out) in help_text.items():
    expect(code == 0 and all(word in out for word in ("send", "listen", "decode")) if key == "chat"
           else code == 0 and out.count("(with --listen)") == 3 if key == "send"
           else code == 0 and "chat" in out, f"--help ({key}) didn't list the chat commands, or send's mic options "
                                             f"don't say they need --listen: {code} {out[:300]}")
facts["errors"] = errors

# ---------------------------------------------------------------------------------------------- send (fake speakers)
H.SPEED[0] = 8.0                              # fake streams run 8x real time


def outputs() -> list:
    return [s for s in H.STREAMS if s.kind == "output"]


before = len(outputs())
code, res = run_cli(["chat", "send", "hello", "--lane", "2", "--mode", "far", "--level", "-36"])
sound = chat.encode("hello", PLAN, 2, FS, mode="far", level_db=-36.0)
new = outputs()[before:]
played = np.concatenate(new[0].played)[:, 0] if new and new[0].played else np.zeros(0, np.float32)
facts["send"] = res
expect(code == 0 and len(new) == 1 and len(played) >= len(sound) and np.allclose(played[:len(sound)], sound, atol=1e-6)
       and not np.any(played[len(sound):]), f"send didn't play exactly the encoded message: {code} {res}, "
       f"{len(new)} stream(s), {len(played)} of {len(sound)} samples")
expect(res.get("bytes") == 5 and res.get("lanes") == 2 and res.get("lane") == 2 and res.get("mode") == "far"
       and res.get("level_db") == -36.0 and abs(res.get("seconds", 0) - len(sound) / FS) < 1e-3
       and res.get("band_hz") == [round(v, 1) for v in PLAN.lane_band(2)] and "heard_back" not in res,
       f"send's fields: {res}")
for argv in (["chat", "send", "hi", "--level", "-5.9"], ["chat", "send", "hi", "--lane", "3"],
             ["chat", "send", "", "--listen"], ["chat", "listen", "--seconds", "0"], ["chat", "listen", "--lanes", "6"]):
    before_streams = len(H.STREAMS)
    opened = []
    real = lab.LiveInput
    lab.LiveInput = lambda *a, **k: opened.append(a) or real(*a, **k)
    try:
        code, res = run_cli(argv)
    finally:
        lab.LiveInput = real
    expect(code == 1 and "error" in res and len(H.STREAMS) == before_streams and not opened,
           f"{argv}: refused only after opening a stream or the mic: {code} {res}")


class Loopback:
    """The fake mic hears `sound`, `gain` times as loud, from the moment the next fake output stream starts (in one
    piece: the fake streams' threads don't keep exact step, so copying their blocks would leave gaps)."""

    def __init__(self, sound: np.ndarray, gain: float):
        self.sound, self.first, self.at = gain * sound, len(outputs()), None

    def __call__(self, n0: int, n: int) -> np.ndarray:
        x = noise(n)
        if self.at is None and outputs()[self.first:]:
            self.at = n0
        if self.at is not None:
            part = self.sound[n0 - self.at:n0 - self.at + n]
            x[:len(part)] += part
        return x


range_test = {}
for gain in (0.5, 0.0):
    H.SIGNAL[0] = Loopback(chat.encode("range test", PLAN, 1, FS), gain)
    code, res = run_cli(["chat", "send", "range test", "--listen"])
    range_test[gain] = res
    if gain:
        expect(code == 0 and res.get("heard_back") is True and isinstance(res.get("snr_db"), (int, float))
               and isinstance(res.get("spare_db"), (int, float)) and isinstance(res.get("snr_at_least"), bool)
               and res.get("microphone"), f"send --listen over a loopback didn't hear it back: {code} {res}")
    else:
        expect(code == 0 and res.get("heard_back") is False and res.get("snr_db") is None
               and res.get("spare_db") is None, f"send --listen with the speakers unheard: {code} {res}")
facts["send_listen"] = range_test

# ---------------------------------------------------------------------------------------------- listen (fake mic)
lead_s = lab.SETTLE_S * H.SPEED[0] + 1.0      # the settle time is thrown away, at 8x real time
heard = two_senders(lead_s, tail_s=2.0)
H.SIGNAL[0] = lambda n0, n: heard[n0:n0 + n] if n0 + n <= len(heard) else noise(n)
seconds = round(len(heard) / FS - lead_s, 1)
code, res = run_cli(["chat", "listen", "--seconds", seconds, "--lanes", "2"])
facts["listen"] = res
expect(code == 0 and texts(res) == [(1, SENT[1]), (2, SENT[2])] and res.get("seconds") == seconds
       and res.get("lanes") == 2 and res.get("rate_hz") == FS, f"listen didn't decode both senders: {code} {res}")
expect(all(0 <= m.get("start_s", -1) < m.get("end_s", -1) <= seconds + 0.5 for m in res.get("messages") or []),
       f"listen's message times: {res.get('messages')}")


# ---------------------------------------------------------------------------------------------- MCP
async def tool_names() -> list:
    return sorted(t.name for t in await M.server.list_tools())


names = anyio.run(tool_names)
facts["mcp_chat_tools"] = [n for n in names if n.startswith("chat")]
expect({"chat_send", "chat_listen", "chat_decode"} <= set(names), f"MCP tools: {names}")
expect("chat_send" in M.INSTRUCTIONS and "18-20 kHz" in M.INSTRUCTIONS, "the MCP instructions don't mention chat")


async def mcp_args(tool, **kwargs) -> list[str]:
    sent = []

    async def fake_cli(args, timeout):
        sent.append([str(a) for a in args])
        return {}

    real, M._cli = M._cli, fake_cli
    try:
        await tool(**kwargs)
    finally:
        M._cli = real
    return sent[0]


mcp_parsed = {}
for tool, kwargs, want in (
        (M.chat_send, {"text": "-hi there-", "lanes": 4, "lane": 3, "mode": "far", "level_db": -40, "listen": True},
         {"action": "send", "text": "-hi there-", "lanes": 4, "lane": 3, "mode": "far", "level": -40.0, "listen": True}),
        (M.chat_send, {"text": "--lanes"}, {"text": "--lanes", "lanes": 2, "lane": 1, "listen": False}),
        (M.chat_listen, {"seconds": 3, "lanes": 8}, {"action": "listen", "seconds": 3.0, "lanes": 8}),
        (M.chat_decode, {"path": "-x.wav"}, {"action": "decode", "file": "-x.wav", "lanes": None}),
        (M.chat_decode, {"path": "x.wav", "lanes": 2}, {"file": "x.wav", "lanes": 2})):
    argv = anyio.run(lambda: mcp_args(tool, **kwargs))
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            ns = vars(cli.build_parser().parse_args(argv))
            parsed = {k: ns.get(k) for k in want}
        except SystemExit:
            parsed = "usage error"
    mcp_parsed[f"{tool.__name__}{kwargs}"] = parsed
    expect(parsed == want, f"MCP {tool.__name__}({kwargs}) reached the CLI as {parsed} ({argv})")

H.report("chat_cli", not failures, failures=failures, **facts, mcp_parsed=mcp_parsed,
         runtime_s=round(time.perf_counter() - T0, 1))
