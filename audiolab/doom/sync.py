"""State sync for Doom through sound: the game runs on the server; the client hears packets and draws the view.

The link is one-way (no acks), packets may be lost or arrive late / out of order but are never corrupted. So:
- `world_bytes(game)` is everything the client needs once (rules version, texture seed, game seed, monster count,
  the map with its item spawns via `Map.to_bytes`, then a 32-bit FNV-1a of all of it); `client_from_world(data)`
  checks it and returns a `ClientGame`. All monsters are of one kind, so the count is all the client needs.
- `Snapshotter(game)`: call `observe()` after every `game.step` (it keeps the tic's events) and `snapshot()` 20 times
  a second. A KEYFRAME (every `KEYFRAME_TICS` = 0.5 s) holds the whole changing state; the packets in between are
  DELTAS against the last keyframe (not the previous packet), so a lost delta costs nothing beyond itself. The
  player is absolute in every packet (prediction never waits for a keyframe), and a delta's changed monsters carry
  absolute values, so a client that missed the keyframe still uses them (the rest of the state is held until the
  next keyframe). Recent events ride along: shots, kills, damage taken, pickups and the end of the game repeat in
  every packet for `EVENT_TICS` tics (a 20 % loss then misses one with odds ~1e-3); blood, puffs and the like go
  once.
- `ClientGame.apply(packet, now)` takes a packet heard at `now` (seconds, the client's clock); old, out-of-order and
  pre-keyframe packets don't move the state (their events still count). `predict(controls, now)` builds `view`:
  the player PREDICTED from the latest snapshot by replaying the controls the client heard itself (the same tones
  the server hears) through the game's own movement code, the error from each new snapshot fading out over
  `SMOOTH_S`; monsters, corpses and items INTERPOLATED between the two snapshots around `INTERP_TICS` (100 ms)
  behind the freshest snapshot timeline. `frame()` draws `view` with `render.Renderer` (status bar and messages
  included).

Packet layout (bits, most significant first): keyframe 1 | tick & 0xFFFF 16 | [delta: tics since its keyframe 6] |
game state 2 | player: x/256 unit 20, y 20, momx/256 15 (signed), momy 15, angle 16, flash 3, hurt 5, bonus 3,
cooldown 6, dead 1 | stats (delta: 1 flag first): health 7, bullets 8, shells 6, has shotgun 1, weapon 1, kills 7 |
monsters: keyframe: per monster dead 1, x unit 12, y 12, [alive: angle/4096 4, awake 1, windup 5, flash 3, hurt 4,
health 5]; delta: a changed-since-keyframe bit per monster, then per changed one a position flag [x, y, angle] and a
status flag [dead, awake, windup, flash, hurt, health] | items present mask (delta: 1 flag first) | events: count 5,
each code 4, age in tics 4, payload | zero bits to a byte.
"""

from __future__ import annotations

import math
import threading
from collections import deque

from . import render, sim

RULES_VERSION = 1
TEX_SEED = 7
SNAPSHOT_HZ = 20
KEYFRAME_TICS = 20                    # a keyframe every 0.5 s
EVENT_TICS = 10                       # important events repeat this long (5 packets at 20 Hz)
INTERP_TICS = 4                       # monsters drawn 100 ms behind the freshest snapshot timeline
SMOOTH_S = 0.1                        # a new snapshot's prediction error fades with this time constant
SNAP_ERROR = 1 << sim.TILE_SHIFT      # errors bigger than a tile jump at once
MAX_REPLAY = 40                       # tics of prediction at most (1 s)
OFFSET_WINDOW_S = 2.0                 # clock offset from the least delayed packet of the last 2 s

_P_BITS = (20, 20, -15, -15, 16, 3, 5, 3, 6, 1)        # x8 y8 momx8 momy8 angle flash hurt bonus cooldown dead
_S_BITS = (7, 8, 6, 1, 1, 7)                           # health bullets shells shotgun weapon kills
_M_STATUS_BITS = (1, 5, 3, 4, 5)                       # awake windup flash hurt health (dead goes first)
# event name -> (code, repeats for EVENT_TICS, payload widths of the tuple's fields 1..)
_EVENTS = {"shot": (0, True, (1,)), "kill": (1, True, (7,)), "hurt": (2, True, (4,)), "pickup": (3, True, (2, 6)),
           "won": (4, True, ()), "lost": (5, True, ()), "hit": (6, False, (7, 4)), "puff": (7, False, (10, 10)),
           "monster_shot": (8, False, (7,)), "windup": (9, False, (7,)), "wake": (10, False, (7,)),
           "item_back": (11, False, (6, 2)), "click": (12, False, ())}
_NAMES = {code: name for name, (code, _, _) in _EVENTS.items()}
_PUFF_SHIFT = sim.FRACBITS + 2                         # puff positions in 4-unit steps


class Snap:
    """One decoded game state (quantized as sent): `player` (x8, y8, momx8, momy8, angle, flash, hurt, bonus,
    cooldown, dead), `stats` (health, bullets, shells, has shotgun, weapon, kills), `monsters` [(x, y, angle4,
    dead, awake, windup, flash, hurt, health)] in whole units, `items` a present bitmask; `exact` False when it was
    decoded against a state other than its keyframe."""

    __slots__ = ("tick", "state", "player", "stats", "monsters", "items", "exact")

    def __init__(self, tick, state, player, stats, monsters, items, exact=True):
        self.tick, self.state, self.player, self.stats = tick, state, player, stats
        self.monsters, self.items, self.exact = monsters, items, exact


def capture(game: sim.Game) -> Snap:
    """The game's state as a snapshot carries it."""
    p = game.player
    player = (p.x >> 8, p.y >> 8, p.momx >> 8, p.momy >> 8, p.angle, p.flash, p.hurt, p.bonus, p.cooldown, p.dead)
    stats = (p.health, p.bullets, p.shells, p.weapons >> sim.SHOTGUN & 1, p.weapon, p.kills)
    monsters = []
    for m in game.monsters:
        x, y = m.x >> sim.FRACBITS, m.y >> sim.FRACBITS
        monsters.append((x, y, 0, 1, 0, 0, 0, 0, 0) if m.dead else
                        (x, y, m.angle >> 12, 0, m.awake, m.windup, m.flash, m.hurt, m.health))
    items = sum(1 << i for i, it in enumerate(game.items) if not it.timer)
    return Snap(game.tic, game.state, player, stats, monsters, items)


# --- bits ---------------------------------------------------------------------------------------------------
def _put(b: sim._Bits, values, widths) -> None:
    for v, w in zip(values, widths):
        b.put(v, abs(w))


def _get(b: sim._Bits, widths) -> tuple:
    out = []
    for w in widths:
        v = b.get(abs(w))
        if w < 0 and v >= 1 << (-w - 1):
            v -= 1 << -w
        out.append(v)
    return tuple(out)


def _put_monster_status(b, m) -> None:
    b.put(m[3], 1)
    if not m[3]:
        _put(b, m[4:], _M_STATUS_BITS)


def _get_monster_status(b) -> tuple:
    return (1, 0, 0, 0, 0, 0) if b.get(1) else (0, *_get(b, _M_STATUS_BITS))


def _put_events(b, events, tick) -> None:
    b.put(len(events), 5)
    for t, e in events:
        code, _, widths = _EVENTS[e[0]]
        b.put(code, 4)
        b.put(tick - t, 4)
        if e[0] == "puff":
            _put(b, (e[1] >> _PUFF_SHIFT, e[2] >> _PUFF_SHIFT), widths)
        else:
            _put(b, e[1:1 + len(widths)], widths)


def _get_events(b, tick) -> list:
    out = []
    for _ in range(b.get(5)):
        name = _NAMES[b.get(4)]
        t = tick - b.get(4)
        fields = _get(b, _EVENTS[name][2])
        if name == "puff":
            half = 1 << (_PUFF_SHIFT - 1)
            fields = ((fields[0] << _PUFF_SHIFT) + half, (fields[1] << _PUFF_SHIFT) + half)
        out.append((t, (name, *fields)))
    return out


# --- the world, once ----------------------------------------------------------------------------------------
def world_bytes(game: sim.Game) -> bytes:
    """Rules version 1 B, texture seed 1 B, game seed 2 B, monster count 1 B, the map (`Map.to_bytes`, with its own
    hash; item spawns included), then FNV-1a 32 of everything before it (4 B, big-endian)."""
    if len(game.monsters) > 127:
        raise ValueError("at most 127 monsters")
    body = bytes((RULES_VERSION, TEX_SEED)) + (game.rnd & 0xFFFF).to_bytes(2, "big") + bytes((len(game.monsters),))
    body += game.map.to_bytes()
    return body + sim.fnv32(body).to_bytes(4, "big")


def client_from_world(data: bytes, latency_s: float = 0.1) -> "ClientGame":
    """A ClientGame from `world_bytes` output; ValueError for another rules version or a bad hash."""
    data = bytes(data)
    if len(data) < 9 or int.from_bytes(data[-4:], "big") != sim.fnv32(data[:-4]):
        raise ValueError("world hash doesn't match")
    if data[0] != RULES_VERSION:
        raise ValueError(f"rules version {data[0]}, expected {RULES_VERSION}")
    game_map, n = sim.Map.parse(data[5:-4])
    if 5 + n != len(data) - 4:
        raise ValueError("world data has extra bytes")
    return ClientGame(game_map, int.from_bytes(data[2:4], "big"), data[4], data[1],
                      int.from_bytes(data[-4:], "big"), latency_s)


# --- the server side -----------------------------------------------------------------------------------------
class Snapshotter:
    """Packets of one game for the one-way link. Call `observe()` after every `game.step()` and `snapshot()` each
    1/20 s; `last_kind` says what the last packet was ("keyframe" / "delta")."""

    def __init__(self, game: sim.Game):
        self.game = game
        self.log: list = []                    # [tick, event, times sent]
        self.key: Snap | None = None
        self.last_kind = ""

    def observe(self) -> None:
        t = self.game.tic
        for e in self.game.events:
            if e[0] in _EVENTS:
                self.log.append([t, e, 0])

    def _events(self, t: int) -> list:
        self.log = [r for r in self.log if t - r[0] < 16 and (_EVENTS[r[1][0]][1] and t - r[0] < EVENT_TICS
                                                              or not r[2])]
        out = sorted(self.log, key=lambda r: (not _EVENTS[r[1][0]][1], -r[0]))[:31]
        for r in out:
            r[2] += 1
        return sorted(((r[0], r[1]) for r in out), key=lambda te: te[0])

    def snapshot(self) -> bytes:
        s = capture(self.game)
        t = s.tick
        b = sim._Bits()
        key = self.key
        if key is None or not 0 <= t - key.tick < min(KEYFRAME_TICS, 64):
            self.key, self.last_kind = s, "keyframe"
            b.put(1, 1)
            b.put(t & 0xFFFF, 16)
            b.put(s.state, 2)
            _put(b, s.player, _P_BITS)
            _put(b, s.stats, _S_BITS)
            for m in s.monsters:
                b.put(m[3], 1)
                _put(b, m[:2], (12, 12))
                if not m[3]:
                    b.put(m[2], 4)
                    _put(b, m[4:], _M_STATUS_BITS)
            b.put(s.items, len(self.game.items))
        else:
            self.last_kind = "delta"
            b.put(0, 1)
            b.put(t & 0xFFFF, 16)
            b.put(t - key.tick, 6)
            b.put(s.state, 2)
            _put(b, s.player, _P_BITS)
            b.put(s.stats != key.stats, 1)
            if s.stats != key.stats:
                _put(b, s.stats, _S_BITS)
            changed = [m != k for m, k in zip(s.monsters, key.monsters)]
            for c in changed:
                b.put(c, 1)
            for m, k, c in zip(s.monsters, key.monsters, changed):
                if not c:
                    continue
                moved = m[:3] != k[:3]
                b.put(moved, 1)
                if moved:
                    _put(b, m[:3], (12, 12, 4))
                status = m[3:] != k[3:]
                b.put(status, 1)
                if status:
                    _put_monster_status(b, m)
            b.put(s.items != key.items, 1)
            if s.items != key.items:
                b.put(s.items, len(self.game.items))
        _put_events(b, self._events(t), t)
        return b.payload()


# --- the client side -----------------------------------------------------------------------------------------
class View:
    """What the renderer draws: `player` (a sim.Player with float x / y / angle), `monsters` (sim.Monster), `items`
    (sim.Item, timer 0 = present), `tic`, `state`; quacks like a sim.Game for `render.Renderer.frame`."""

    __slots__ = ("player", "monsters", "items", "tic", "state")

    def __init__(self, player, monsters, items, tic, state):
        self.player, self.monsters, self.items, self.tic, self.state = player, monsters, items, tic, state

    def monsters_left(self) -> int:
        return sum(1 for m in self.monsters if not m.dead)


def _wrap_angle(a: float) -> float:
    return (a + sim.ANG180) % sim.ANGLES - sim.ANG180


class ClientGame:
    """The client's copy of a server game, built from the world (`client_from_world`) and fed packets. `latency_s`
    is the link's shortest delay (packet sent -> heard); with it the client knows which server tic its controls
    land on. See the module docstring for `apply`, `predict`, `view`, `frame`; `events` lists every (tick, event)
    received (each once), `take_events()` the ones since the last call; `world_hash` is the world's FNV-1a.

    Thread-safe: `apply` may run on one thread (an audio worker) while `predict` / `frame` / `take_events` run on
    another; an internal lock covers the state and `frame` draws outside it."""

    def __init__(self, game_map: sim.Map, seed: int, monsters: int, tex_seed: int = TEX_SEED, world_hash: int = 0,
                 latency_s: float = 0.1):
        self.map, self.seed, self.n_monsters, self.tex_seed = game_map, seed, monsters, tex_seed
        self.world_hash, self.latency_s = world_hash, latency_s
        self.n_items = len(game_map.items)
        self._local = sim.Game(seed=seed, game_map=game_map, monsters=0)
        self.renderer: render.Renderer | None = None
        self.key: Snap | None = None           # the latest keyframe
        self.latest: Snap | None = None        # the newest state (prediction base)
        self.snaps: deque = deque(maxlen=32)   # exact states by tick, for interpolation
        self._offs: deque = deque()            # (heard at, tick - TICRATE * heard at)
        self._ref: int | None = None
        self.events: list = []
        self._seen: set = set()
        self._new: list = []
        self._pending: list = []               # events not yet given to the renderer
        self._ctl: dict = {}                   # server tic -> sim.Input heard for it
        self._ctl_tick: int | None = None
        self._base: Snap | None = None
        self._err = [0.0, 0.0, 0.0]
        self._last_now: float | None = None
        self._colliders: tuple = (None, [])
        self.view: View | None = None          # replaced (never changed in place) by each predict()
        self._lock = threading.Lock()          # the state: apply / predict / take_events / frame's event hand-off
        self._draw_lock = threading.Lock()     # the renderer
        self.server_tic = 0.0                  # the client's estimate of the server's tic at the last predict()
        self.render_tic = 0.0                  # where the monsters were drawn

    # --- packets ---
    def _unwrap(self, t16: int) -> int:
        if self._ref is None:
            return t16
        return self._ref + ((t16 - self._ref + 32768) & 0xFFFF) - 32768

    def apply(self, packet: bytes, now: float) -> bool:
        """Take a packet heard at `now`; True when it became the newest state."""
        with self._lock:
            return self._apply(packet, now)

    def _apply(self, packet: bytes, now: float) -> bool:
        b = sim._Bits(packet)
        is_key = b.get(1)
        tick = self._unwrap(b.get(16))
        self._ref = tick if self._ref is None else max(self._ref, tick)
        self._offs.append((now, tick - now * sim.TICRATE))
        while self._offs and self._offs[0][0] < now - OFFSET_WINDOW_S:
            self._offs.popleft()
        if is_key:
            snap = self._decode_key(b, tick)
            if self.key is None or tick > self.key.tick:
                self.key = snap
        else:
            age = b.get(6)
            base = self.key if self.key is not None and self.key.tick == tick - age else self.latest
            if base is None:
                return False                   # needs a keyframe first
            snap = self._decode_delta(b, tick, base, exact=base is self.key)
        self._add_events(_get_events(b, tick))
        if snap.exact and tick not in {s.tick for s in self.snaps}:
            self.snaps.append(snap)
            if len(self.snaps) > 1 and self.snaps[-2].tick > tick:
                ordered = sorted(self.snaps, key=lambda s: s.tick)
                self.snaps.clear()
                self.snaps.extend(ordered)
        if self.latest is not None and tick <= self.latest.tick:
            return False
        self.latest = snap
        return True

    def _decode_key(self, b, tick) -> Snap:
        state = b.get(2)
        player, stats = _get(b, _P_BITS), _get(b, _S_BITS)
        monsters = []
        for _ in range(self.n_monsters):
            dead = b.get(1)
            x, y = b.get(12), b.get(12)
            monsters.append((x, y, 0, 1, 0, 0, 0, 0, 0) if dead else (x, y, b.get(4), 0, *_get(b, _M_STATUS_BITS)))
        return Snap(tick, state, player, stats, monsters, b.get(self.n_items) if self.n_items else 0)

    def _decode_delta(self, b, tick, base: Snap, exact: bool) -> Snap:
        state = b.get(2)
        player = _get(b, _P_BITS)
        stats = _get(b, _S_BITS) if b.get(1) else base.stats
        changed = [b.get(1) for _ in range(self.n_monsters)]
        monsters = list(base.monsters)
        for i, c in enumerate(changed):
            if not c:
                continue
            m = monsters[i]
            if b.get(1):
                m = (*_get(b, (12, 12, 4)), *m[3:])
            if b.get(1):
                m = (*m[:3], *_get_monster_status(b))
            monsters[i] = m
        items = (b.get(self.n_items) if self.n_items else 0) if b.get(1) else base.items
        return Snap(tick, state, player, stats, monsters, items, exact)

    def _add_events(self, events) -> None:
        count: dict = {}
        for t, e in events:
            k = (t, e)
            count[k] = count.get(k, 0) + 1
            key = (t, e, count[k])
            if key in self._seen:
                continue
            self._seen.add(key)
            self.events.append((t, e))
            self._new.append((t, e))
            self._pending.append((t, e))
        if len(self._seen) > 4096:
            newest = max(t for t, _, _ in self._seen)
            self._seen = {k for k in self._seen if newest - k[0] < 64}

    def take_events(self) -> list:
        with self._lock:
            out, self._new = self._new, []
        return out

    # --- prediction and interpolation ---
    def _snap_timeline(self, now: float) -> float:
        """The tick of the freshest snapshot that could have been heard by `now` (least-delay estimate)."""
        return now * sim.TICRATE + max(v for _, v in self._offs)

    def _record(self, controls, m: int) -> None:
        """The controls held now go to server tic m (the next one the server runs: it reads its controls at that
        moment), overwritten until the clock passes it; tics skipped between calls keep the previous controls."""
        inp = controls.to_input() if hasattr(controls, "to_input") else controls
        if self._ctl_tick is None:
            self._ctl_tick = m
        if m < self._ctl_tick:
            return
        held = self._ctl.get(self._ctl_tick, inp)
        for k in range(self._ctl_tick + 1, m):
            self._ctl[k] = held
        self._ctl[m] = inp
        self._ctl_tick = m
        for k in [k for k in self._ctl if k < m - 2 * MAX_REPLAY]:
            del self._ctl[k]

    def _replay(self, base: Snap, s: float) -> sim.Player:
        """The player at fractional server tic `s`: `base` replayed with the heard controls to tic floor(s) + 1,
        position and angle taken between that tic and the one before."""
        x8, y8, mx8, my8, angle, flash, hurt, bonus, cooldown, dead = base.player
        health, bullets, shells, shotgun, weapon, kills = base.stats
        p = sim.Player(x8 << 8, y8 << 8, angle)
        p.momx, p.momy = mx8 << 8, my8 << 8
        p.flash, p.hurt, p.bonus, p.cooldown, p.dead = flash, hurt, bonus, cooldown, dead
        p.health, p.bullets, p.shells, p.weapon, p.kills = health, bullets, shells, weapon, kills
        p.weapons = 1 << sim.PISTOL | shotgun << sim.SHOTGUN
        if base.state != sim.PLAYING or dead:
            return p
        g = self._local
        if self._colliders[0] is not base:
            bodies = []
            for x, y, a4, mdead, *_ in base.monsters:
                if not mdead:
                    m = sim.Monster((x << sim.FRACBITS) + sim.FRACUNIT // 2, (y << sim.FRACBITS) + sim.FRACUNIT // 2,
                                    a4 << 12)
                    m.health = 1 << 30                 # shots in the prediction never kill
                    bodies.append(m)
            self._colliders = (base, bodies)
        g.player, g.monsters, g.items, g.state = p, self._colliders[1], [], sim.PLAYING
        n = math.floor(s)
        end = min(n + 1, base.tick + MAX_REPLAY)
        last = sim.NEUTRAL
        prev = (p.x, p.y, p.angle)
        for m in range(base.tick + 1, end + 1):
            prev = (p.x, p.y, p.angle)
            last = self._ctl.get(m, last)
            cmd = last
            if cmd.weapon and self._ctl.get(m - 1, sim.NEUTRAL).weapon:
                cmd = cmd._replace(weapon=0)               # next weapon switches once per press, as Session.step
            g.events = []
            g._player_think(cmd)
        if end == n + 1 and end > base.tick:
            f = s - n
            p.x, p.y = prev[0] + (p.x - prev[0]) * f, prev[1] + (p.y - prev[1]) * f
            p.angle = (prev[2] + _wrap_angle(p.angle - prev[2]) * f) % sim.ANGLES
        return p

    def predict(self, controls, now: float) -> View | None:
        """Record the controls heard at `now` and build `view` for that moment (None before the first state)."""
        with self._lock:
            return self._predict(controls, now)

    def _predict(self, controls, now: float) -> View | None:
        if self.latest is None:
            return None
        snap_now = self._snap_timeline(now)
        self.server_tic = snap_now + self.latency_s * sim.TICRATE
        self._record(controls, math.ceil(self.server_tic - 1e-9))
        base = self.latest
        p = self._replay(base, self.server_tic)
        if self._base is not None and base is not self._base:
            old = self._replay(self._base, self.server_tic)
            self._err[0] += old.x - p.x
            self._err[1] += old.y - p.y
            self._err[2] = _wrap_angle(self._err[2] + old.angle - p.angle)
        self._base = base
        if self._last_now is not None:
            k = math.exp(-max(0.0, now - self._last_now) / SMOOTH_S)
            self._err = [e * k for e in self._err]
        self._last_now = now
        if math.hypot(self._err[0], self._err[1]) > SNAP_ERROR:
            self._err = [0.0, 0.0, 0.0]
        p.x += self._err[0]
        p.y += self._err[1]
        p.angle = (p.angle + self._err[2]) % sim.ANGLES
        self.render_tic = snap_now - INTERP_TICS
        monsters, items = self._interpolate(self.render_tic)
        self.view = View(p, monsters, items, max(0, int(self.render_tic)), base.state)
        return self.view

    def _interpolate(self, r: float):
        snaps = list(self.snaps)
        if not snaps or self.latest.tick > snaps[-1].tick:
            snaps.append(self.latest)           # newer than every exact state (decoded without its keyframe)
        s0 = next((s for s in reversed(snaps) if s.tick <= r), snaps[0])
        s1 = next((s for s in snaps if s.tick > r), None) if s0.tick <= r else None
        f = 0.0 if s1 is None else (r - s0.tick) / (s1.tick - s0.tick)
        half = sim.FRACUNIT // 2
        monsters = []
        for i, m0 in enumerate(s0.monsters):
            m1 = s1.monsters[i] if s1 is not None else m0
            x, y = m0[0], m0[1]
            if m0[3] == m1[3]:
                x, y = x + (m1[0] - x) * f, y + (m1[1] - y) * f
            pick = m1 if f >= 0.5 else m0
            m = sim.Monster(0, 0, pick[2] << 12)
            m.x, m.y = x * sim.FRACUNIT + half, y * sim.FRACUNIT + half
            m.dead, m.awake, m.windup, m.flash, m.hurt, m.health = pick[3:]
            monsters.append(m)
        items = []
        for i, (x, y, kind) in enumerate(self.map.items):
            it = sim.Item(x, y, kind)
            it.timer = 0 if s0.items >> i & 1 else 1
            items.append(it)
        return monsters, items

    # --- the picture ---
    def frame(self):
        """(200, 320, 3) uint8: the first-person view of `view` (call `predict` first), status bar included. Drawn
        outside the state lock, so `apply` never waits for a frame."""
        with self._lock:
            v = self.view
            if v is None:
                raise RuntimeError("no view yet: apply a keyframe and call predict()")
            due = [te for te in self._pending if te[0] <= v.tic]
            self._pending = [te for te in self._pending if te[0] > v.tic]
        with self._draw_lock:
            if self.renderer is None:
                self.renderer = render.Renderer(self.map, self.tex_seed)
            for t, e in sorted(due, key=lambda te: te[0]):
                if e[0] == "hit" and e[1] < len(v.monsters):
                    m = v.monsters[e[1]]
                    e = ("hit", e[1], e[2], m.x, m.y)
                elif e[0] != "puff":
                    continue
                self.renderer.add_events([e], t)
            return self.renderer.frame(v)
