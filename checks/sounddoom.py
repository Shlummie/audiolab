"""Doom through sound, end to end and offscreen: the modem's sound goes from the fake speakers through a simulated
room (RT60 0.3 s at 1 m, a speaker that dulls the highs, quiet pink noise) into the fake mic, together with a
controller playing button tones (`controltones.ControlSender`). Checks the link start-up, the world and state
reaching the client, moving / turning / firing through the button tones, that the client's picture matches the
server's game, the window, closing and the CLI's refusals."""

from __future__ import annotations

import harness  # noqa: I001  (first: offscreen, fake audio)

import io
import json
import math
from contextlib import redirect_stdout

import numpy as np

from audiolab import cli, sounddoom
from audiolab.controltones import ControlSender
from audiolab.doom import render, sim, sync
from audiolab.sounddoom_window import SoundDoomWindow

FS = harness.FS
DELAY = int(0.05 * FS)             # the speakers' buffer plus 1.4 m of air (the fake speakers render ahead of the mic)
PAD_GAIN = 10 ** (-10 / 20)        # the controller at the mic (close to it)
TILE = sim.TILE << sim.FRACBITS
FORWARD, BACK, LEFT, RIGHT, STRAFE_L, STRAFE_R, FIRE, NEXT = range(8)
B = harness.BLOCK
pad = ControlSender(FS)
IR = np.convolve(harness.room_response(FS, 0.3, 1.0, seed=4), [0.5, 0.3, 0.2])   # the room and a dull speaker
NFFT = 1 << int(math.ceil(math.log2(B + len(IR))))
IR_F = np.fft.rfft(IR, NFFT)
NOISE = harness.pink_noise(120 * FS, FS, -75.0, seed=5)
room = {"x": np.zeros(120 * FS), "n": 0, "blocks": 0, "tail": np.zeros(NFFT)}
game: sounddoom.SoundDoom | None = None


def played(n0: int, n: int) -> np.ndarray:
    """What the speakers played, samples n0 .. n0 + n (zeros before / after)."""
    out = np.zeros(n)
    if game is None or game._out is None:
        return out
    blocks = game._out.played
    while room["blocks"] < len(blocks):
        b = blocks[room["blocks"]][:, 0]
        room["x"][room["n"]:room["n"] + len(b)] = b
        room["n"] += len(b)
        room["blocks"] += 1
    lo, hi = max(n0, 0), min(n0 + n, room["n"])
    if hi > lo:
        out[lo - n0:hi - n0] = room["x"][lo:hi]
    return out


def mic(n0: int, n: int) -> np.ndarray:
    """Overlap-add of the speakers through the room, plus noise and the controller."""
    y = np.fft.irfft(np.fft.rfft(played(n0 - DELAY, n), NFFT) * IR_F, NFFT)
    y[:NFFT - n] += room["tail"][n:]
    room["tail"] = y
    out = y[:n] + NOISE[n0:n0 + n]                        # the session runs well under the 120 s of noise
    return (out + PAD_GAIN * pad.render(n)).astype(np.float32)


def hold(*buttons: int) -> None:
    pad.set_buttons(tuple(i in buttons for i in range(8)))


def wait_for(cond, timeout: float) -> bool:
    waited = 0.0
    while waited < timeout:
        harness.run_for(0.05)
        waited += 0.05
        if cond():
            return True
    return False


def player():
    return game.session.game.player


def degrees(a_from: int, a_to: int) -> float:
    return ((a_to - a_from) / sim.ANGLES * 360 + 180) % 360 - 180


facts: dict = {}
ok = True


def need(name: str, value: bool, **detail) -> None:
    global ok
    facts[name] = {"ok": bool(value), **detail}
    ok = ok and bool(value)


# ---- the CLI refuses a bad level before anything opens
buf = io.StringIO()
with redirect_stdout(buf):
    code = cli.main(["doom", "--level", "-10"])
need("cli_refuses_level", code == 1 and "level" in buf.getvalue().lower(), output=buf.getvalue().strip())

# ---- the session, through the simulated room
harness.SIGNAL[0] = mic
harness.patch()
app = harness.app()
game = sounddoom.SoundDoom(harness.DEVICE, FS, 0, map_name="arena", seed=5, monsters=2)
win = SoundDoomWindow(game)
win.resize(1280, 960)
game.start()
win.show()

need("link_planned", wait_for(lambda: game.phase != "link", 12.0), phase=game.phase, error=game.error,
     link_kbps=game.rx.stats()["raw_kbps"])
need("playing", wait_for(lambda: game.phase == "playing", 4.0), phase=game.phase)
need("client_has_world_and_view", wait_for(lambda: game.client is not None and game.client.view is not None, 4.0),
     world_ok=game.client is not None
     and game.client.world_hash == sim.fnv32(sync.world_bytes(game.session.game)[:-4]))
if game.client is None or game.client.view is None:
    facts["link"] = game.rx.stats()
    facts["phase"], facts["error"] = game.phase, game.error
    win.close()
    harness.report("sounddoom", False, **facts)

# which way the game's angle goes for a right turn
probe = sim.Game(seed=5, game_map=game.session.game.map, monsters=0)
pa = probe.player.angle
probe.step(sim.Input(turn=10))
right = math.copysign(1.0, degrees(pa, probe.player.angle))

x0, y0 = player().x, player().y
hold(FORWARD)
harness.run_for(1.0)
hold()
moved = math.hypot(player().x - x0, player().y - y0) / TILE
need("forward_moves", moved > 0.5, tiles=round(moved, 2))
harness.run_for(0.4)
a1 = player().angle
hold(RIGHT)
harness.run_for(0.4)
hold()
d = degrees(a1, player().angle) * right
need("turn_right", d > 45, degrees_right=round(d, 1))
harness.run_for(0.4)
bullets = player().bullets
for _ in range(3):                                         # three short taps
    hold(FIRE)
    harness.run_for(0.08)
    hold()
    harness.run_for(0.4)
need("fire_taps_shoot", bullets - player().bullets >= 3, shots=bullets - player().bullets,
     presses=game.presses[FIRE])
harness.run_for(1.0)                                       # nothing held: the client catches up

# ---- the client's view matches the server's game
v = game.client.view
p = player()
err = math.hypot(v.player.x - p.x, v.player.y - p.y) / TILE
aerr = abs(degrees(p.angle, int(v.player.angle)))
need("client_player_matches", err < 0.1 and aerr < 3, tiles_off=round(err, 3), degrees_off=round(aerr, 2))
server_frame = render.Renderer(game.session.game.map, game.client.tex_seed).frame(game.session.game)
client_frame = game.picture()
differs = float(np.mean(np.abs(server_frame.astype(int) - client_frame.astype(int)).max(axis=2) > 40))
need("client_picture_matches", differs < 0.05, pixels_differing=round(differs, 4))
link = game.rx.stats()
need("link_clean", link["packets_ok"] > 50 and link["loss"] < 0.05, packets_ok=link["packets_ok"],
     dropped=link["packets_dropped"], raw_kbps=link["raw_kbps"], goodput_kbps=link["goodput_kbps"])
need("window_draws", game.frames > 60 and win.view._image is not None, frames=game.frames)
shot = harness.TMP / "sounddoom.png"
win.grab().save(str(shot))
facts["picture"] = str(shot)

# ---- closing stops the sound and the mic, and the summary is strict JSON
win.close()
summary = game.summary()
need("closed", game._out is None and game._inp is None and not game._thread.is_alive())
try:
    json.dumps(summary, allow_nan=False)
    strict = True
except ValueError:
    strict = False
need("summary_strict_json", strict and summary["result"] == "quit", summary=summary)
harness.report("sounddoom", ok, **facts)
