"""Single player driven by 8 buttons (sent as sound by a controller app): `Controls` in, the game in real time
(the server side of `sync`).

`Controls(forward, strafe, turn, fire, next_weapon)`: forward -1 (back) / 0 / 1, strafe -1 (left) / 0 / 1 (right),
turn -1..1 (+ = right; |turn| = 1 is a full turn in about 1.5 s, keyboard-like), fire and next weapon held or not.
`Controls.from_buttons(b)` maps the 8 buttons in the order forward, back, turn left, turn right, strafe left, strafe
right, fire, next weapon (both buttons of a pair held = neither). `Session` holds a `sim.Game` on the arena map or a
generated one, runs it at 40 tics a second (`update(now, controls)`, at most 4 tics of catch-up a call) or a tic at
a time (`step`) and restarts it (`restart`); `state` is "playing", "won" (every monster dead) or "lost" (the player
died). Floats live here, outside the integer-only game.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from . import sim

TURN_FULL_S = 1.5                                          # seconds for a full turn at |turn| = 1
TURN_UNITS = sim.ANGLES / (TURN_FULL_S * sim.TICRATE) / (1 << sim.TURN_SHIFT)   # Input turn units per tic at 1
MAX_CATCHUP = 4.0


@dataclass(frozen=True)
class Controls:
    forward: int = 0                                       # -1 back, 0, 1 forward
    strafe: int = 0                                        # -1 left, 0, 1 right
    turn: float = 0.0                                      # -1 (left) .. 1 (right)
    fire: bool = False
    next_weapon: bool = False

    @classmethod
    def from_buttons(cls, b: Sequence[bool]) -> "Controls":
        """From 8 buttons: forward, back, turn left, turn right, strafe left, strafe right, fire, next weapon."""
        fwd, back, left, right, sleft, sright, fire, nxt = (bool(x) for x in b)
        return cls(int(fwd) - int(back), int(sright) - int(sleft), float(int(right) - int(left)), fire, nxt)

    def to_input(self) -> sim.Input:
        t = max(-1.0, min(1.0, float(self.turn)))
        return sim.Input(forward=max(-1, min(1, int(self.forward))), strafe=max(-1, min(1, int(self.strafe))),
                         turn=int(round(t * TURN_UNITS)), fire=1 if self.fire else 0,
                         weapon=3 if self.next_weapon else 0)


class Session:
    """`map_name` "arena" or "random" (a `sim.generate_map` from the seed); `seed` None = a random one."""

    def __init__(self, map_name: str = "arena", seed: int | None = None, monsters: int | None = None):
        self.map_name, self.monsters = map_name, monsters
        self.restart(seed)

    def restart(self, seed: int | None = None) -> None:
        self.seed = random.randrange(1 << 16) if seed is None else seed
        game_map = sim.generate_map(self.seed) if self.map_name == "random" else sim.Map.named(self.map_name)
        self.game = sim.Game(seed=self.seed, game_map=game_map, monsters=self.monsters)
        self.last: float | None = None
        self.budget = 0.0
        self.events: list = []
        self.weapon_held = False

    @property
    def state(self) -> str:
        return sim.STATE_NAMES[self.game.state]

    def step(self, controls: Controls) -> None:
        """One tic. Holding next weapon switches once per press."""
        cmd = controls.to_input()
        if controls.next_weapon and self.weapon_held:
            cmd = cmd._replace(weapon=0)
        self.weapon_held = controls.next_weapon
        self.game.step(cmd)
        if self.game.events:
            self.events.extend(self.game.events)
            del self.events[:-1000]

    def update(self, now: float, controls: Controls) -> int:
        """Run the tics due by `now` (seconds) with these controls; returns how many ran."""
        if self.last is None:
            self.last = now
        self.budget = min(self.budget + (now - self.last) * sim.TICRATE, MAX_CATCHUP)
        self.last = now
        ran = 0
        while self.budget >= 1.0:
            self.step(controls)
            self.budget -= 1.0
            ran += 1
        return ran

    def take_events(self) -> list:
        out, self.events = self.events, []
        return out
