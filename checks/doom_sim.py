"""Doom-style single-player simulation (audiolab.doom.sim, session): deterministic, integer-only, and playable.

- Integer only: sim.py's source has no float literal, true division, float()/round()/pow() call or math/numpy/random
  import; the sine table (built with integer maths) equals round(sin * 65536) everywhere; point_to_angle is within
  0.1 degree of atan2; every value in the game state is an int after every tic of a played game.
- Determinism: a played game's Inputs replayed into a fresh game (through the 2-byte form) give the same
  state_hash after every tic; one changed Input changes the hash from that tic on.
- Input: every valid 16-bit word survives word -> Input -> pack -> unpack -> word; invalid move fields are refused.
- Controls: Controls.from_buttons maps the 8 buttons (forward, back, turn left/right, strafe left/right, fire, next
  weapon; both of a pair held = neither); |turn| = 1 makes a full turn in about 1.5 s; forward / back / strafe
  move the right way; fire shoots; holding next weapon switches once per press.
- Movement: forward moves along the facing, a wall stops the player at its radius, a diagonal run into a wall
  slides along it, turning adds turn * 32 per tic.
- Combat: a shot aimed 6 degrees off a monster still hits it (auto-aim) and does 5-15 damage for a bullet, one
  aimed 15 degrees off misses; a monster behind a wall isn't hit; a monster that sees the player glows (winds up)
  for MONSTER_WINDUP tics before it shoots; 30 damage kills a monster; killing the last one wins and freezes the
  game; a player standing among awake monsters dies (lost); a health item heals 25 and comes back after 30 s; the
  shotgun item gives the shotgun.
- Playable: on the arena and on generated maps, a simple autopilot that only turns, walks and fires (the voice
  controls) kills every monster and wins within 2 minutes.
- Maps: the arena and 200 generated maps survive to_bytes/from_bytes, are reachable, have 4+ spawns and border
  walls; the same seed gives the same map; a flipped bit fails the hash.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import ast
import math
import time

from audiolab.doom import session, sim

FIX = sim.FRACUNIT
TILE = 1 << sim.TILE_SHIFT
HALF = TILE // 2


def centre(tx: int, ty: int) -> tuple:
    return (tx << sim.TILE_SHIFT) + HALF, (ty << sim.TILE_SHIFT) + HALF


def bare_game(monsters=()) -> sim.Game:
    """An arena game with only the given monsters (tile x, tile y) and the player at tile (9, 8) facing east."""
    g = sim.Game(seed=0, monsters=0)
    g.player.x, g.player.y = centre(9, 8)
    g.player.angle = 0
    g.monsters = [sim.Monster(*centre(tx, ty), sim.ANG180) for tx, ty in monsters]
    return g


class Pilot:
    """Plays with the voice controls only: turn toward the nearest visible monster and fire once roughly on it,
    else walk the shortest tile path toward the nearest monster."""

    def __init__(self):
        self.field, self.age = None, 0

    @staticmethod
    def _field(m: sim.Map, tx: int, ty: int) -> dict:
        f, front = {(tx, ty): 0}, [(tx, ty)]
        while front:
            nxt = []
            for x, y in front:
                for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if (a, b) not in f and not m.solid[b][a]:
                        f[(a, b)] = f[(x, y)] + 1
                        nxt.append((a, b))
            front = nxt
        return f

    @staticmethod
    def _turn(p, x, y) -> int:
        return ((sim.point_to_angle(x - p.x, y - p.y) - p.angle + sim.ANG180) & sim.ANGLE_MASK) - sim.ANG180

    def __call__(self, g: sim.Game) -> session.Controls:
        p = g.player
        live = [m for m in g.monsters if not m.dead]
        if not live:
            return session.Controls()
        seen = [m for m in live if g.sight(p.x, p.y, m.x, m.y) and max(abs(m.x - p.x), abs(m.y - p.y)) < (900 << 16)]
        if seen:
            m = min(seen, key=lambda m: abs(m.x - p.x) + abs(m.y - p.y))
            diff = self._turn(p, m.x, m.y)
            return session.Controls(turn=max(-1.0, min(1.0, diff / 2500)), fire=abs(diff) < sim.AUTOAIM)
        if self.field is None or self.age <= 0:
            m = min(live, key=lambda m: abs(m.x - p.x) + abs(m.y - p.y))
            self.field, self.age = self._field(g.map, m.x >> sim.TILE_SHIFT, m.y >> sim.TILE_SHIFT), 40
        self.age -= 1
        x, y, goal = p.x >> sim.TILE_SHIFT, p.y >> sim.TILE_SHIFT, None
        for _ in range(4):
            nb = [(x + a, y + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (x + a, y + b) in self.field]
            if not nb:
                break
            n = min(nb, key=lambda t: self.field[t])
            if self.field[n] >= self.field.get((x, y), 1 << 30):
                break
            x, y = n
            gx, gy = centre(x, y)
            if not g.sight(p.x, p.y, gx, gy):
                break
            goal = (gx, gy)
        if goal is None:
            return session.Controls(forward=1, turn=0.5)
        diff = self._turn(p, *goal)
        return session.Controls(forward=int(abs(diff) < 6000), turn=max(-1.0, min(1.0, diff / 2500)))


def source_facts() -> dict:
    tree = ast.parse(Path(sim.__file__).read_text(encoding="utf-8"))
    nodes = list(ast.walk(tree))
    imports = {a.name for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    imports |= {n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module}
    return {
        "float_literals": [n.lineno for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, float)],
        "true_divisions": [n.lineno for n in nodes if isinstance(n, (ast.BinOp, ast.AugAssign))
                           and isinstance(n.op, ast.Div)],
        "float_calls": [n.lineno for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                        and n.func.id in ("float", "round", "pow")],
        "bad_imports": sorted(m for m in imports if m in ("math", "cmath", "numpy", "random", "decimal", "fractions")),
    }


def non_ints(obj, path="game", out=None) -> list:
    out = [] if out is None else out
    if obj is None or isinstance(obj, (bool, int, str)):
        return out
    if isinstance(obj, float):
        out.append(path)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            non_ints(v, f"{path}[{i}]", out)
    elif isinstance(obj, (sim.Player, sim.Monster, sim.Item)):
        for name in obj.__slots__:
            non_ints(getattr(obj, name), f"{path}.{name}", out)
    elif isinstance(obj, (sim.Game, sim.Map)):
        for k, v in vars(obj).items():
            non_ints(v, f"{path}.{k}", out)
    else:
        out.append(f"{path}:{type(obj).__name__}")
    return out


def determinism(failures: list) -> dict:
    s = session.Session("random", seed=21)
    pilot = Pilot()
    inputs, hashes, floats = [], [], []
    for _ in range(2000):
        cmd = pilot(s.game).to_input()
        inputs.append(cmd)
        s.game.step(cmd)
        hashes.append(s.game.state_hash())
        if not floats:
            non_ints(s.game, out=floats)
    replay = sim.Game(seed=21, game_map=sim.generate_map(21))
    same = True
    for t, cmd in enumerate(inputs):
        replay.step(sim.Input.unpack(cmd.pack()))
        same = same and replay.state_hash() == hashes[t]
    changed = sim.Game(seed=21, game_map=sim.generate_map(21))
    first_diff = None
    for t, cmd in enumerate(inputs):
        changed.step(cmd._replace(turn=cmd.turn + 1) if t == 300 else cmd)
        if first_diff is None and changed.state_hash() != hashes[t]:
            first_diff = t
    if floats:
        failures.append(f"non-int game state: {floats[:5]}")
    if not same:
        failures.append("replayed inputs gave a different state hash")
    if first_diff != 300:
        failures.append(f"a changed input at tic 300 first changed the hash at tic {first_diff}")
    return {"tics": len(inputs), "state_after": s.state, "kills": s.game.player.kills,
            "same_hash_every_tic": same, "changed_input_diverges_at": first_diff, "non_int_state": floats[:5]}


def inputs_roundtrip(failures: list) -> dict:
    valid = 0
    for w in range(65536):
        try:
            i = sim.Input.from_word(w)
        except ValueError:
            continue
        valid += 1
        if sim.Input.unpack(i.pack()).word() != w or i.word() != w:
            failures.append(f"input word {w:#06x} doesn't round-trip")
            break
    if valid != 255 * 144:                                    # turn -127..127 x every button combination
        failures.append(f"{valid} valid input words, expected {255 * 144}")
    return {"valid_words": valid, "bytes": len(sim.NEUTRAL.pack())}


def controls(failures: list) -> dict:
    facts = {}
    names = ("forward", "back", "turn left", "turn right", "strafe left", "strafe right", "fire", "next weapon")
    expect = {(): (0, 0, 0.0, False, False), ("forward",): (1, 0, 0.0, False, False),
              ("back",): (-1, 0, 0.0, False, False), ("forward", "back"): (0, 0, 0.0, False, False),
              ("turn left",): (0, 0, -1.0, False, False), ("turn right",): (0, 0, 1.0, False, False),
              ("turn left", "turn right"): (0, 0, 0.0, False, False), ("strafe left",): (0, -1, 0.0, False, False),
              ("strafe right",): (0, 1, 0.0, False, False), ("strafe left", "strafe right"): (0, 0, 0.0, False, False),
              ("fire",): (0, 0, 0.0, True, False), ("next weapon",): (0, 0, 0.0, False, True),
              ("forward", "turn right", "strafe left", "fire"): (1, -1, 1.0, True, False)}
    wrong = []
    for held, want in expect.items():
        c = session.Controls.from_buttons([n in held for n in names])
        if (c.forward, c.strafe, c.turn, c.fire, c.next_weapon) != want:
            wrong.append(held)
    facts["from_buttons_wrong"] = wrong
    g = bare_game()
    tics = turned = 0
    while turned < sim.ANGLES:
        before = g.player.angle
        g.step(session.Controls(turn=1.0).to_input())
        turned += (g.player.angle - before) & sim.ANGLE_MASK
        tics += 1
    facts["full_turn_s"] = tics / sim.TICRATE
    facts["turn_units_at_1"] = session.Controls(turn=1.0).to_input().turn
    moves = {}
    for name, c in (("forward", session.Controls(forward=1)), ("back", session.Controls(forward=-1)),
                    ("strafe_right", session.Controls(strafe=1)), ("strafe_left", session.Controls(strafe=-1))):
        g = bare_game()
        g.player.x, g.player.y = centre(12, 11)               # open floor all round, facing east
        x0, y0 = g.player.x, g.player.y
        for _ in range(20):
            g.step(c.to_input())
        moves[name] = [round((g.player.x - x0) / FIX, 1), round((g.player.y - y0) / FIX, 1)]
    facts["moved_20_tics_xy"] = moves
    fired = bare_game()
    fired.step(session.Controls(fire=True).to_input())
    s = session.Session("arena", seed=0, monsters=0)
    p = s.game.player
    p.weapons |= 1 << sim.SHOTGUN
    p.shells = 8
    weapons = []
    for held in [True] * 12 + [False] * 4 + [True] * 12:   # two presses, each held for 12 tics
        s.step(session.Controls(next_weapon=held))
        weapons.append(p.weapon)
    facts["next_weapon_sequence"] = sorted(set(weapons[:12])), weapons[15], weapons[-1]
    ok = (not wrong and 1.4 <= facts["full_turn_s"] <= 1.6 and moves["forward"][0] > 50 and moves["back"][0] < -50
          and moves["strafe_right"][1] > 40 and moves["strafe_left"][1] < -40
          and abs(moves["forward"][1]) < 0.01 and abs(moves["strafe_right"][0]) < 0.01
          and fired.player.bullets == sim.START_BULLETS - 1
          and weapons[11] == sim.SHOTGUN and set(weapons[:12]) == {sim.SHOTGUN} and weapons[-1] == sim.PISTOL)
    if not ok:
        failures.append(f"controls misbehave: {facts}")
    facts["ok"] = ok
    return facts


def movement(failures: list) -> dict:
    g = bare_game()
    p = g.player
    p.x, p.y = centre(9, 12)                                  # arena row 12: open east to the wall at x=24
    x0, y0 = p.x, p.y
    for _ in range(40):
        g.step(sim.Input(forward=1))
    moved = (p.x - x0) / FIX
    wall_x = next(tx for tx in range(9, g.map.width) if g.map.solid[12][tx]) << sim.TILE_SHIFT
    for _ in range(400):
        g.step(sim.Input(forward=1))
    gap = (wall_x - (p.x + sim.PLAYER_RADIUS)) / FIX
    drift = (p.y - y0) / FIX
    p.angle = sim.ANG45                                       # run south-east into that east wall
    ys = p.y
    for _ in range(20):
        g.step(sim.Input(forward=1))
    slid = (p.y - ys) / FIX
    pressed = (wall_x - (p.x + sim.PLAYER_RADIUS)) / FIX
    a0 = p.angle
    g.step(sim.Input(turn=10))
    turned = (p.angle - a0) & sim.ANGLE_MASK
    ok = (150 < moved < 300 and abs(drift) < 0.01 and 0 <= gap <= 1.0 and slid > 30 and 0 <= pressed <= 1.0
          and turned == 10 << sim.TURN_SHIFT)
    if not ok:
        failures.append("movement/collision misbehaves")
    return {"forward_1s_units": round(moved, 1), "stopped_short_of_wall_units": round(gap, 2),
            "sideways_drift": round(drift, 3), "slid_along_wall_units": round(slid, 1), "turn_10_angle": turned,
            "ok": ok}


def combat(failures: list) -> dict:
    facts = {}
    deg = sim.ANGLES / 360
    g = bare_game([(14, 8)])                                  # 5 tiles east, in the open
    m = g.monsters[0]
    g.player.angle = int(6 * deg)
    g.step(sim.Input(fire=1))
    facts["auto_aim_6deg_damage"] = sim.MONSTER_HEALTH - m.health
    ok = 5 <= sim.MONSTER_HEALTH - m.health <= 15 and g.player.bullets == sim.START_BULLETS - 1
    g = bare_game([(14, 8)])
    g.player.angle = int(15 * deg)
    g.step(sim.Input(fire=1))
    facts["off_15deg_damage"] = sim.MONSTER_HEALTH - g.monsters[0].health
    ok = ok and g.monsters[0].health == sim.MONSTER_HEALTH
    g = bare_game([(5, 5)])                                   # north-west room, behind row 7's wall
    g.player.x, g.player.y = centre(5, 9)
    g.player.angle = 3 * sim.ANG90
    g.step(sim.Input(fire=1))
    facts["behind_wall_damage"] = sim.MONSTER_HEALTH - g.monsters[0].health
    ok = ok and g.monsters[0].health == sim.MONSTER_HEALTH and any(e[0] == "puff" for e in g.events)
    # a monster that sees the player winds up, then shoots
    g = bare_game([(13, 8)])
    m = g.monsters[0]
    events = []
    for t in range(sim.MONSTER_REACTION + sim.MONSTER_WINDUP + 10):
        g.step(sim.NEUTRAL)
        events += [(t, e[0]) for e in g.events]
    wake = next((t for t, e in events if e == "wake"), None)
    windup = next((t for t, e in events if e == "windup"), None)
    shot = next((t for t, e in events if e == "monster_shot"), None)
    facts["monster_wake_windup_shot_tics"] = [wake, windup, shot]
    ok = ok and None not in (wake, windup, shot) and shot - windup == sim.MONSTER_WINDUP and wake < 4
    # kill the last monster: won and frozen
    g = bare_game([(12, 8)])
    for _ in range(200):
        g.step(sim.Input(fire=1))
        if g.state != sim.PLAYING:
            break
    frozen = (g.player.x, g.player.angle)
    for _ in range(10):
        g.step(sim.Input(forward=1, turn=20))
    facts["kill_last"] = {"state": sim.STATE_NAMES[g.state], "kills": g.player.kills,
                          "frozen": (g.player.x, g.player.angle) == frozen}
    ok = ok and g.state == sim.WON and g.player.kills == 1 and facts["kill_last"]["frozen"]
    # standing among awake monsters: lost
    g = bare_game([(12, 8), (11, 9), (12, 9)])
    for t in range(sim.TICRATE * 300):
        g.step(sim.NEUTRAL)
        if g.state != sim.PLAYING:
            break
    facts["idle_among_3_monsters"] = {"state": sim.STATE_NAMES[g.state], "seconds": round(g.tic / sim.TICRATE, 1)}
    ok = ok and g.state == sim.LOST and g.player.dead
    # health item, shotgun item
    g = sim.Game(seed=0, monsters=0)
    p = g.player
    it = next(it for it in g.items if it.kind == sim.HEALTH)
    p.health, p.x, p.y = 50, it.x, it.y
    g.step(sim.NEUTRAL)
    healed = p.health
    taken = it.timer == sim.ITEM_RESPAWN
    for _ in range(sim.ITEM_RESPAWN):
        g.step(sim.NEUTRAL)
    gun = next(it for it in g.items if it.kind == sim.SHOTGUN_ITEM)
    p.x, p.y = gun.x, gun.y
    g.step(sim.NEUTRAL)
    facts["items"] = {"health_after": healed, "back_after_30s": it.timer == 0, "shotgun": p.weapon == sim.SHOTGUN}
    ok = ok and healed == 75 and taken and it.timer == 0 and p.weapon == sim.SHOTGUN and p.shells == 8
    if not ok:
        failures.append(f"combat misbehaves: {facts}")
    facts["ok"] = ok
    return facts


def playable(failures: list) -> dict:
    out = []
    for map_name, seed in (("arena", 1), ("arena", 2), ("random", 3), ("random", 4), ("random", 5)):
        s = session.Session(map_name, seed=seed)
        pilot = Pilot()
        while s.game.tic < sim.TICRATE * 120 and s.state == "playing":
            s.step(pilot(s.game))
        out.append({"map": map_name, "seed": seed, "state": s.state, "seconds": round(s.game.tic / sim.TICRATE, 1),
                    "kills": s.game.player.kills, "monsters": len(s.game.monsters), "health": s.game.player.health})
        if s.state != "won":
            failures.append(f"autopilot didn't win {map_name} seed {seed}: {out[-1]}")
    s.restart(99)
    if s.state != "playing" or s.game.tic != 0:
        failures.append("restart didn't start a new game")
    return {"games": out}


def maps(failures: list) -> dict:
    arena = sim.Map.named("arena")
    ab = arena.to_bytes()
    sizes, bad = [], []
    for seed in range(200):
        m = sim.generate_map(seed)
        b = m.to_bytes()
        sizes.append(len(b))
        if (sim.Map.from_bytes(b) != m or not m.reachable() or len(m.spawn_tiles) < 4 or not all(m.solid[0])
                or not all(m.solid[-1]) or m.to_rows() != sim.generate_map(seed).to_rows()):
            bad.append(seed)
    corrupt = bytearray(ab)
    corrupt[20] ^= 0x04
    try:
        sim.Map.from_bytes(bytes(corrupt))
        caught = False
    except ValueError:
        caught = True
    distinct = len({sim.generate_map(s).to_bytes() for s in range(20)})
    ok = sim.Map.from_bytes(ab) == arena and not bad and caught and distinct == 20
    if not ok:
        failures.append(f"maps: bad seeds {bad[:5]}, corrupt caught {caught}, distinct {distinct}")
    return {"arena_bytes": len(ab), "generated_bytes_min_mean_max": [min(sizes), round(sum(sizes) / len(sizes)),
                                                                   max(sizes)],
            "generated_ok": 200 - len(bad), "corrupt_refused": caught, "distinct_of_20": distinct}


def main() -> None:
    t0 = time.perf_counter()
    failures: list = []
    facts = {"source": source_facts()}
    src = facts["source"]
    if any(src.values()):
        failures.append(f"sim.py uses floats: {src}")
    facts["sine_table_max_error"] = max(
        abs(sim.FINESINE[i] - round(math.sin(2 * math.pi * i / sim.FINEANGLES) * sim.FRACUNIT))
        for i in range(sim.FINEANGLES))
    worst = 0.0
    for k in range(3600):
        a = k / 3600 * 2 * math.pi
        got = sim.point_to_angle(int(math.cos(a) * 1e6), int(math.sin(a) * 1e6)) * 2 * math.pi / sim.ANGLES
        worst = max(worst, abs((got - a + math.pi) % (2 * math.pi) - math.pi))
    facts["point_to_angle_max_error_deg"] = round(math.degrees(worst), 3)
    if facts["sine_table_max_error"] or worst > math.radians(0.1):
        failures.append("trig tables are off")
    facts["determinism"] = determinism(failures)
    facts["inputs"] = inputs_roundtrip(failures)
    facts["controls"] = controls(failures)
    facts["movement"] = movement(failures)
    facts["combat"] = combat(failures)
    facts["playable"] = playable(failures)
    facts["maps"] = maps(failures)
    facts["seconds"] = round(time.perf_counter() - t0, 1)
    H.report("doom_sim", not failures, failures=failures, **facts)


if __name__ == "__main__":
    main()
