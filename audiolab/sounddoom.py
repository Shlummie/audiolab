"""Doom through sound: the game runs on one side, and everything the screen shows reaches it only as sound
(no Qt here; `sounddoom_window` is the window).

Server: the game (`doom.session`), driven by the controller's button tones (`controltones`) heard on the mic. It
sends the world once (and again every WORLD_EVERY_S, so a lost copy recovers) and 20 state packets a second
(`doom.sync.Snapshotter`) through the sound modem (`soundlink.Transmitter`) on the default speakers.
Client: the modem's receiver on the same mic decodes the packets; `doom.sync.ClientGame` rebuilds the game from the
world and the packets, interpolates the monsters, predicts the player from the button tones it hears itself, and
draws the first-person view. The two halves share nothing but the sound: run on one PC, the speakers' sound reaches
the mic through the room.

Packets: one type byte, then the body: b"W" + `sync.world_bytes`, b"S" + a snapshot.
Phases: "link" (the modem's start-up sound, then training, until the receiver has a plan), "floor" (the room's
level at the button pitches with the modem playing), "playing", "won" / "lost" (fire starts a new game), "error"
(the message says why). One worker thread does the mic, the controls, the server's game and the client's packets;
the speakers' callback only renders the modem; the window calls `picture()` for each frame.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from . import audio_io
from . import soundlink as sl
from .audio_io import Device, LiveInput
from .controltones import ControlReceiver
from .doom import session as doom_session
from .doom import sim, sync

LOOP_S = 0.01                # the worker's period
SNAPSHOT_TICS = 2            # a state packet every 2 tics (20 a second)
WORLD_EVERY_S = 3.0          # the world again this often (a client that missed it, or joins late, catches up)
LINK_TIMEOUT_S = 12.0        # the start-up sound must be heard and planned within this
LINK_LATENCY_S = 0.08        # the link's shortest delay (packet sent -> heard), for the client's prediction
LEVEL_DB = (-90.0, -20.0)    # the modem's loudness (total RMS); -30 is the default and the AGENTS.md norm
FIRE, NEXT_WEAPON = 6, 7     # button indexes (controltones order)
BUTTON_NAMES = ("forward", "back", "turn_left", "turn_right", "strafe_left", "strafe_right", "fire", "next_weapon")
WORLD, SNAPSHOT = b"W", b"S"

PROMPTS = {
    "link": ["Tuning the sound link", "Quiet please, about five seconds"],
    "floor": ["Listening to the room", "Keep the controller quiet for a moment"],
    "won": ["All monsters down!", "Fire to play again"],
    "lost": ["You died", "Fire to play again"],
}
WAITING = ["Receiving the world"]


class SoundDoom:
    """One session: `start()` opens the speakers and the mic and starts the worker; the window calls `picture()`
    (the client's frame, or None) and `overlay()` (prompt lines); `close()` stops; `summary()` the result."""

    def __init__(self, mic: Device, mic_rate: int, channel: int = 0, *, level_db: float = sl.DEFAULT_LEVEL_DB,
                 map_name: str = "arena", seed: int | None = None, monsters: int | None = None):
        if not LEVEL_DB[0] <= level_db <= LEVEL_DB[1]:
            raise sl.LinkError(f"The link's level must be {LEVEL_DB[0]:g} to {LEVEL_DB[1]:g} dB, not {level_db:g}.")
        out = audio_io.output_device()
        if out is None:
            raise sl.LinkError("No speakers or headphones found.")
        self.out_index, self.speakers, self.out_rate, self.out_channels = out
        self.mic, self.mic_rate, self.channel = mic, mic_rate, channel
        self.level_db = float(level_db)
        # server half
        self.tx = sl.Transmitter(self.out_rate, level_db)          # refuses rates under 44.1 kHz
        self.server_controls = ControlReceiver(mic_rate)
        self.session = doom_session.Session(map_name, seed, monsters)
        self.snapper = sync.Snapshotter(self.session.game)
        # client half
        self.rx = sl.Receiver(mic_rate)
        self.client_controls = ControlReceiver(mic_rate)
        self.client: sync.ClientGame | None = None
        self.client_buttons = (False,) * 8
        self.client_lock = threading.Lock()                       # apply (worker) vs predict / frame (window)
        self.frames = 0
        # session
        self.phase = "link"
        self.error: str | None = None
        self.games = 1
        self.results: list[str] = []
        self.presses = [0] * 8
        self.underflows = 0
        self._tx_lock = threading.Lock()                          # render (audio callback) vs send / set_plan
        self._tic_t0 = 0.0
        self._tics = 0
        self._world_at = -1e9
        self._t0 = 0.0
        self._stop = threading.Event()
        self._fire = self._next = False                 # taps waiting for a tic
        self._thread: threading.Thread | None = None
        self._out = None
        self._inp = None

    # ---------------------------------------------------------------- running

    def start(self) -> None:
        import sounddevice as sd
        self._inp = LiveInput(self.mic, self.mic_rate, self.channel)
        try:
            self._out = sd.OutputStream(device=self.out_index, samplerate=self.out_rate,
                                        channels=self.out_channels, dtype="float32", callback=self._callback,
                                        extra_settings=audio_io._output_extra(self.out_index))
            self._out.start()
        except Exception:
            self._inp.close()
            raise
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="sound doom", daemon=True)
        self._thread.start()

    def _callback(self, outdata, frames, time_info, status) -> None:
        if status is not None and status.output_underflow:
            self.underflows += 1
        with self._tx_lock:
            outdata[:] = self.tx.render(frames)[:, None]

    def _run(self) -> None:
        while not self._stop.wait(LOOP_S):
            try:
                self._tick(time.monotonic())
            except Exception as e:                      # shown in the window and returned by summary()
                self._fail(f"{type(e).__name__}: {e}")

    def _fail(self, message: str) -> None:
        self.error, self.phase = message, "error"
        self._stop.set()

    def _send(self, payload: bytes) -> None:
        with self._tx_lock:
            self.tx.send(payload)

    def _tick(self, now: float) -> None:
        x = self._inp.read()
        if len(x):
            self.server_controls.feed(x)
            self.client_controls.feed(x)
            self.client_buttons = self.client_controls.buttons()
            for p in self.rx.feed(x):
                self._client_packet(p.payload, now)
        if self.phase == "link":
            if self.rx.plan is not None:
                with self._tx_lock:
                    self.tx.set_plan(self.rx.plan)
                self.phase = "floor"
                self.server_controls.start_calibration()
                self.client_controls.start_calibration()
            elif self.rx.state == "poor":
                self._fail("The sound link is too poor here: the room is too noisy, or the mic barely hears the "
                           "speakers. Turn the speakers up a little or move the mic closer.")
            elif now - self._t0 > LINK_TIMEOUT_S:
                self._fail("The mic didn't hear the speakers' start-up sound: check the speakers are on and the mic "
                           "hears them.")
        elif self.phase == "floor":
            if self.server_controls.state()["phase"] == "ready":
                self.server_controls.presses()          # nothing pressed before the game counts
                self._begin(now)
        elif self.phase == "playing":
            self._serve(now)
        elif self.phase in ("won", "lost"):
            if self.server_controls.presses()[FIRE]:
                self.session.restart()
                self.snapper = sync.Snapshotter(self.session.game)
                self.games += 1
                self._begin(now)
        if self.phase in ("playing", "won", "lost") and now - self._world_at >= WORLD_EVERY_S:
            self._send(WORLD + sync.world_bytes(self.session.game))
            self._world_at = now

    # ---------------------------------------------------------------- server

    def _begin(self, now: float) -> None:
        self.phase = "playing"
        self._tic_t0, self._tics = now, 0
        self._world_at = -1e9                           # the (new) world goes out first

    def _serve(self, now: float) -> None:
        held = self.server_controls.buttons()
        pressed = self.server_controls.presses()
        for i, p in enumerate(pressed):
            self.presses[i] += int(p)
        self._fire = self._fire or pressed[FIRE]        # a tap counts even if no tic runs meanwhile
        self._next = self._next or pressed[NEXT_WEAPON]
        c = doom_session.Controls.from_buttons(held)
        due = int((now - self._tic_t0) * sim.TICRATE)
        if due > self._tics + 4:                        # a late worker catches up at most 4 tics
            self._tic_t0 += (due - self._tics - 4) / sim.TICRATE
            due = self._tics + 4
        while self._tics < due:
            self.session.step(doom_session.Controls(c.forward, c.strafe, c.turn, c.fire or self._fire,
                                                     c.next_weapon or self._next))
            self._fire = self._next = False
            self.snapper.observe()
            self._tics += 1
            if self._tics % SNAPSHOT_TICS == 0:
                self._send(SNAPSHOT + self.snapper.snapshot())
            if self.session.state != "playing":
                self.phase = self.session.state
                self.results.append(self.phase)
                break

    # ---------------------------------------------------------------- client

    def _client_packet(self, payload: bytes, now: float) -> None:
        kind, body = payload[:1], payload[1:]
        with self.client_lock:
            if kind == WORLD:
                try:
                    world = sync.client_from_world(body, LINK_LATENCY_S)
                except ValueError:
                    return
                if self.client is None or self.client.world_hash != world.world_hash:
                    self.client = world                 # a new game (or the first world heard)
            elif kind == SNAPSHOT and self.client is not None:
                self.client.apply(body, now)

    def picture(self) -> np.ndarray | None:
        """The client's (200, 320, 3) frame for this moment, or None before it has a world and a keyframe."""
        with self.client_lock:
            if self.client is None:
                return None
            c = doom_session.Controls.from_buttons(self.client_buttons)
            if self.client.predict(c, time.monotonic()) is None:
                return None
            self.frames += 1
            return self.client.frame()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._out is not None:
            self._out.abort()
            self._out.close()
            self._out = None
        if self._inp is not None:
            self._inp.close()
            self._inp = None

    # ---------------------------------------------------------------- for the window

    def overlay(self) -> list[str]:
        if self.phase == "error":
            return ["Can't play", self.error or ""]
        if self.phase in PROMPTS:
            return PROMPTS[self.phase]
        return WAITING if self.client is None or self.client.view is None else []

    def summary(self) -> dict:
        g = self.session.game
        link = self.rx.stats()
        return {
            "result": self.phase if self.phase in ("won", "lost", "error") else "quit",
            "error": self.error,
            "seconds": round(time.monotonic() - self._t0, 1) if self._t0 else 0.0,
            "games": self.games,
            "results": self.results,
            "kills": sum(1 for m in g.monsters if m.dead),
            "monsters_left": sum(1 for m in g.monsters if not m.dead),
            "map": self.session.map_name,
            "seed": self.session.seed,
            "button_presses": dict(zip(BUTTON_NAMES, self.presses)),
            "link": {k: link[k] for k in ("state", "raw_kbps", "goodput_kbps", "packets_ok", "packets_dropped",
                                          "loss", "clock_ppm")},
            "frames_drawn": self.frames,
            "microphone": self.mic.name,
            "speakers": self.speakers,
            "mic_rate_hz": self.mic_rate,
            "speaker_rate_hz": self.out_rate,
            "level_db": self.level_db,
            "speaker_dropouts": self.underflows,
        }
