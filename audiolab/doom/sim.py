"""Deterministic single-player Doom-style simulation: integers only, so every PC computes the same game bit for bit.

The player (`Game.player`) fights slow monsters on a grid map; killing them all wins, dying loses. Everything here
is a Python int (arbitrary precision, the same everywhere), so a recorded run replays exactly on any machine:
- positions and speeds are 16.16 fixed point (`FRACUNIT` = 1 map unit; a tile is 64 units, a body's radius 16);
- angles are 16-bit binary angles (65536 = a full turn; 0 = east (+x), 16384 = south (+y, down the map rows); a
  positive turn is clockwise seen from above = to the player's right);
- sine/cosine come from `FINESINE` (4096 entries scaled by 65536), built at import with integer-only maths (Machin's
  formula for pi and a Taylor series in 64-bit-fraction fixed point), so no platform's float library is involved;
  `point_to_angle` inverts it through `TANTOANGLE` (built from the sine table by integer search);
- randomness comes from `RNDTABLE` (256 bytes, a fixed integer shuffle) read through one index that is part of the
  game state, like Doom's P_Random.

`Game.step(cmd)` advances one tic (1/40 s) with the player's `Input`. Player shots aim themselves sideways at the
nearest visible monster within +-8 degrees (`AUTOAIM`), so coarse steering is enough. Monsters wake when they see
the player (or are shot), walk toward it at half its speed, and attack with a telegraphed hitscan: they glow for
`MONSTER_WINDUP` tics, then fire. `Game.state` is PLAYING, WON or LOST; the game freezes once it isn't PLAYING.
`Game.state_hash()` is a 32-bit FNV-1a of every value in the game state. `Game.events` lists what happened in the
last tic (shots, hits, deaths, pickups...) for effects; it is not part of the state.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

# --- fixed point, map units, time ---------------------------------------------------------------------------
FRACBITS = 16
FRACUNIT = 1 << FRACBITS
TILE_BITS = 6
TILE = 1 << TILE_BITS                 # map units per tile
TILE_SHIFT = FRACBITS + TILE_BITS     # fixed-point coordinate >> TILE_SHIFT = tile index
TICRATE = 40                          # tics per second
MIN_SPAWNS = 2                        # a map needs the player's start and at least one monster spot

# --- angles ---------------------------------------------------------------------------------------------------
ANGLE_BITS = 16
ANGLES = 1 << ANGLE_BITS
ANGLE_MASK = ANGLES - 1
ANG90 = ANGLES >> 2
ANG180 = ANGLES >> 1
ANG45 = ANGLES >> 3
FINE_BITS = 12
FINEANGLES = 1 << FINE_BITS
FINE_MASK = FINEANGLES - 1
ANGLE_TO_FINE = ANGLE_BITS - FINE_BITS


def _build_sine() -> tuple:
    """round(sin(2 pi i / FINEANGLES) * FRACUNIT) for every i, with integer arithmetic only."""
    one = 1 << 64                                  # working precision: 64 fraction bits

    def atan_inv(x: int) -> int:                   # atan(1/x) * one
        total, term, n, sign = 0, one // x, 1, 1
        while term:
            total += sign * (term // n)
            term //= x * x
            n += 2
            sign = -sign
        return total

    pi = 16 * atan_inv(5) - 4 * atan_inv(239)      # Machin
    quarter = FINEANGLES >> 2
    first = []
    for i in range(quarter + 1):
        x = pi * i // (2 * quarter)                # angle in radians * one
        s, term, n, sign = 0, x, 1, 1
        while term:
            s += sign * term
            term = term * x // one * x // one // ((n + 1) * (n + 2))
            n += 2
            sign = -sign
        first.append((s * FRACUNIT + (one >> 1)) // one)
    table = [0] * FINEANGLES
    for i in range(quarter + 1):
        table[i] = first[i]
        table[2 * quarter - i] = first[i]
    for i in range(2 * quarter):
        table[2 * quarter + i] = -table[i]
    return tuple(table)


FINESINE = _build_sine()


def fine_sin(angle: int) -> int:
    return FINESINE[(angle & ANGLE_MASK) >> ANGLE_TO_FINE]


def fine_cos(angle: int) -> int:
    return FINESINE[(((angle & ANGLE_MASK) >> ANGLE_TO_FINE) + (FINEANGLES >> 2)) & FINE_MASK]


def fmul(a: int, b: int) -> int:
    """16.16 fixed-point product, rounded toward zero (symmetric for negative values)."""
    r = a * b
    return r >> FRACBITS if r >= 0 else -((-r) >> FRACBITS)


def _build_tantoangle() -> tuple:
    """TANTOANGLE[i] = the angle (16-bit) whose tangent is i/1024, i = 0..1024, from the sine table (integers)."""
    out, a = [], 0
    quarter = FINEANGLES >> 2
    for i in range(1025):
        while a < FINEANGLES >> 3 and FINESINE[a] * 1024 < i * FINESINE[a + quarter]:
            a += 1
        out.append(a << ANGLE_TO_FINE)
    return tuple(out)


TANTOANGLE = _build_tantoangle()


def point_to_angle(dx: int, dy: int) -> int:
    """The 16-bit angle of the direction (dx, dy) (to about 0.1 degree), like Doom's R_PointToAngle."""
    if not dx and not dy:
        return 0
    ax, ay = abs(dx), abs(dy)
    a = TANTOANGLE[ay * 1024 // ax] if ax >= ay else ANG90 - TANTOANGLE[ax * 1024 // ay]
    if dx >= 0:
        return a if dy >= 0 else (ANGLES - a) & ANGLE_MASK
    return ANG180 - a if dy >= 0 else ANG180 + a


def _build_rndtable() -> tuple:
    """256 bytes, a permutation of 0-255 shuffled by a fixed xorshift32: the game's dice."""
    vals = list(range(256))
    s = 0x2545F491
    for i in range(255, 0, -1):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        j = s % (i + 1)
        vals[i], vals[j] = vals[j], vals[i]
    return tuple(vals)


RNDTABLE = _build_rndtable()


# --- input ----------------------------------------------------------------------------------------------------
_MOVE_CODE = {0: 0, 1: 1, -1: 2}
_MOVE_VALUE = (0, 1, -1)


class Input(NamedTuple):
    """One player's controls for one tic, packed in 2 bytes (`pack`) or a 16-bit word (`word`).

    byte 0: turn as int8 (-127..127, + = clockwise/right; each tic turns turn * 32 / 65536 of a circle).
    byte 1: bits 0-1 forward (0 none, 1 forward, 2 back), bits 2-3 strafe (0 none, 1 right, 2 left), bit 4 fire,
    bit 5 use, bits 6-7 weapon (0 keep, 1 pistol, 2 shotgun, 3 next). A move field of 3 or a turn byte of 0x80
    (-128) is invalid.
    """
    forward: int = 0      # -1 back, 0, 1 forward
    strafe: int = 0       # -1 left, 0, 1 right
    turn: int = 0         # -127..127
    fire: int = 0         # 0/1
    use: int = 0          # 0/1 (respawn when dead)
    weapon: int = 0       # 0 keep, 1 pistol, 2 shotgun, 3 next

    def word(self) -> int:
        turn = max(-127, min(127, int(self.turn)))
        b1 = (_MOVE_CODE[self.forward] | _MOVE_CODE[self.strafe] << 2 | (1 if self.fire else 0) << 4
              | (1 if self.use else 0) << 5 | (self.weapon & 3) << 6)
        return (turn & 0xFF) | b1 << 8

    def pack(self) -> bytes:
        return self.word().to_bytes(2, "little")

    @classmethod
    def from_word(cls, w: int) -> "Input":
        turn = w & 0xFF
        b1 = (w >> 8) & 0xFF
        f, s = b1 & 3, (b1 >> 2) & 3
        if f == 3 or s == 3 or turn == 0x80:
            raise ValueError(f"invalid input word {w:#06x}")
        return cls(_MOVE_VALUE[f], _MOVE_VALUE[s], turn - 256 if turn > 127 else turn, (b1 >> 4) & 1,
                   (b1 >> 5) & 1, (b1 >> 6) & 3)

    @classmethod
    def unpack(cls, data: bytes) -> "Input":
        return cls.from_word(int.from_bytes(data[:2], "little"))


NEUTRAL = Input()


# --- tuning (single player against slow monsters, for coarse voice control) ----------------------------------
PLAYER_RADIUS = 16 << FRACBITS
FORWARD_THRUST = 0xA000               # per tic at full forward: top speed about 6 units a tic (240 units/s)
SIDE_THRUST = 0x8000
FRICTION = 0xE800
STOPSPEED = 0x1000
MAXMOVE = 30 << FRACBITS
TURN_SHIFT = 5                        # angle += turn << TURN_SHIFT per tic
KNOCKBACK = 0x1000                    # momentum per point of damage along the shot
MAX_HEALTH = 100
START_BULLETS = 80
MAX_BULLETS = 200
MAX_SHELLS = 50
PISTOL, SHOTGUN = 0, 1
WEAPON_NAMES = ("pistol", "shotgun")
REFIRE_TICS = (14, 36)                # pistol, shotgun
SHOTGUN_PELLETS = 7
SPREAD_SHIFT = 1                      # player: (rnd - rnd) << 1, up to +-2.8 degrees
AUTOAIM = 1456                        # a shot goes to the nearest visible monster within +-8 degrees of the aim
MISSILE_RANGE = 2048 << FRACBITS
TRACE_STEP = 4 << FRACBITS
HIT_RADIUS = PLAYER_RADIUS
FLASH_TICS = 4
ITEM_RADIUS = 20 << FRACBITS
ITEM_RESPAWN = 30 * TICRATE
HEALTH, BULLETS, SHELLS, SHOTGUN_ITEM = 0, 1, 2, 3
ITEM_NAMES = ("health", "bullets", "shells", "shotgun")
ITEM_CHARS = {"h": HEALTH, "b": BULLETS, "s": SHELLS, "G": SHOTGUN_ITEM}
SPAWN_CHARS = {">": 0, "v": ANG90, "<": ANG180, "^": 3 * ANG90}
WALL_CHARS = "#1234"                  # wall textures 0-4
# monsters: slow, telegraphed hitscan shooters
MONSTER_HEALTH = 30
MONSTER_SPEED = 3 << FRACBITS         # units a tic (120 units/s, half the player's)
MONSTER_REACTION = 40                 # tics from waking to the first attack
MONSTER_WINDUP = 20                   # tics a monster glows before it shoots (time to dodge or shoot first)
MONSTER_COOLDOWN = 80                 # tics between attacks (plus up to 40 more)
MONSTER_RANGE = 1024 << FRACBITS
MONSTER_SPREAD_SHIFT = 2              # (rnd - rnd) << 2: up to +-5.6 degrees
MONSTER_CLOSE = 96 << FRACBITS        # stops walking this close
PLAYING, WON, LOST = 0, 1, 2
STATE_NAMES = ("playing", "won", "lost")

# --- maps -----------------------------------------------------------------------------------------------------
MAPS = {
    "arena": (
        "11111111111111122222222222222222",
        "1>...b.1.....h.2.............sv2",
        "1......1.......................2",
        "1.........1....2....22...22....2",
        "1...........1..2....22...22....2",
        "1.h....1.......................2",
        "1......1.......2...............2",
        "444..443333..33333.33333222..222",
        "4v.....3..............s.2......2",
        "4......3.......................2",
        "4......3...3........3...2.b....2",
        "4..............G........2......2",
        "4.......................2....h.2",
        "4......3...3........3...2......2",
        "4......3.b.....................2",
        "4......3..............<.2.....^2",
        "444.44444441111..11122.22222.222",
        "4..........1........2..........2",
        "4........G.1...................2",
        "4..............22...2..........2",
        "4.................b.2..........2",
        "4.h........1..h..............s.2",
        "4>.........1........2.........<2",
        "44444444444111111111222222222222",
    ),
}


def fnv32(data: bytes) -> int:
    """32-bit FNV-1a of some bytes."""
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


class _Bits:
    """Bit writer/reader, most significant bit first (integers only)."""

    def __init__(self, data: bytes = b""):
        self.value = int.from_bytes(data, "big")
        self.size = len(data) * 8
        self.pos = 0

    def put(self, value: int, bits: int) -> None:
        self.value = (self.value << bits) | (value & ((1 << bits) - 1))
        self.size += bits

    def get(self, bits: int) -> int:
        if self.pos + bits > self.size:
            raise ValueError("map data ends early")
        self.pos += bits
        return (self.value >> (self.size - self.pos)) & ((1 << bits) - 1)

    def payload(self) -> bytes:
        pad = -self.size % 8
        return (self.value << pad).to_bytes((self.size + pad) // 8, "big")


MAP_VERSION = 1
MAX_MAP_SIDE = 64
_DIRS = (0, ANG90, ANG180, 3 * ANG90)          # spawn facing: east, south, west, north


class Map:
    """A grid map: `walls[ty][tx]` = -1 floor or a wall texture 0-4, `item_tiles` (tx, ty, kind), `spawn_tiles`
    (tx, ty, dir 0-3 = east/south/west/north). The border must be walls, items and spawns stand on floor, and a
    map needs a spawn per player. `spawns` / `items` give the same in fixed-point map units (tile centres).

    As data (`to_bytes` / `parse` / `from_bytes`; bit-packed, most significant bit first):
    version:8 | width-1:6 | height-1:6 | cells | items:6 | items * (x:6 y:6 kind:2) | spawns:4 |
    spawns * (x:6 y:6 dir:2) | zero bits to a byte | FNV-1a 32 of everything before it (4 bytes, big-endian).
    cells: row by row, runs of one kind (3 bits: 0 floor, 1-5 wall texture 0-4) then the run length:
    `0` + 3 bits (1-8) or `1` + 7 bits (9-136).
    As text (`from_rows` / `to_rows`): walls `#1234` (texture 0-4), floor `.`, spawns `> v < ^`, items `h` health,
    `b` bullets, `s` shells, `G` shotgun.
    """

    def __init__(self, walls, item_tiles, spawn_tiles):
        self.walls = tuple(tuple(int(t) for t in row) for row in walls)
        self.height = len(self.walls)
        self.width = len(self.walls[0]) if self.walls else 0
        if not (3 <= self.width <= MAX_MAP_SIDE and 3 <= self.height <= MAX_MAP_SIDE):
            raise ValueError(f"a map is 3-{MAX_MAP_SIDE} tiles a side")
        if any(len(r) != self.width for r in self.walls) or any(not -1 <= t <= 4 for r in self.walls for t in r):
            raise ValueError("map rows differ in length or hold an unknown cell")
        self.solid = tuple(tuple(t >= 0 for t in r) for r in self.walls)
        if not all(self.solid[0]) or not all(self.solid[-1]) or not all(r[0] and r[-1] for r in self.solid):
            raise ValueError("map border must be walls")
        self.item_tiles = tuple((int(x), int(y), int(k)) for x, y, k in item_tiles)
        self.spawn_tiles = tuple((int(x), int(y), int(d)) for x, y, d in spawn_tiles)
        for x, y, v in self.item_tiles + self.spawn_tiles:
            if not (0 <= x < self.width and 0 <= y < self.height) or self.solid[y][x] or not 0 <= v <= 3:
                raise ValueError("an item or spawn is off the floor")
        if not MIN_SPAWNS <= len(self.spawn_tiles) <= 15 or len(self.item_tiles) > 63:
            raise ValueError(f"a map needs {MIN_SPAWNS}-15 spawns and at most 63 items")
        half = (TILE >> 1) << FRACBITS
        self.spawns = tuple(((x << TILE_SHIFT) + half, (y << TILE_SHIFT) + half, _DIRS[d])
                            for x, y, d in self.spawn_tiles)
        self.items = tuple(((x << TILE_SHIFT) + half, (y << TILE_SHIFT) + half, k) for x, y, k in self.item_tiles)

    def __eq__(self, other) -> bool:
        return (isinstance(other, Map) and self.walls == other.walls and self.item_tiles == other.item_tiles
                and self.spawn_tiles == other.spawn_tiles)

    __hash__ = None

    # --- text ---
    @classmethod
    def from_rows(cls, rows: Sequence[str]) -> "Map":
        walls, items, spawns = [], [], []
        dirs = {c: _DIRS.index(a) for c, a in SPAWN_CHARS.items()}
        for ty, r in enumerate(rows):
            walls.append([WALL_CHARS.index(c) if c in WALL_CHARS else -1 for c in r])
            for tx, c in enumerate(r):
                if c in SPAWN_CHARS:
                    spawns.append((tx, ty, dirs[c]))
                elif c in ITEM_CHARS:
                    items.append((tx, ty, ITEM_CHARS[c]))
                elif c not in WALL_CHARS and c != ".":
                    raise ValueError(f"unknown map character {c!r}")
        return cls(walls, items, spawns)

    @classmethod
    def named(cls, name: str) -> "Map":
        return cls.from_rows(MAPS[name])

    def to_rows(self) -> list[str]:
        rows = [[WALL_CHARS[t] if t >= 0 else "." for t in r] for r in self.walls]
        spawn_chars = {_DIRS.index(a): c for c, a in SPAWN_CHARS.items()}
        item_chars = {k: c for c, k in ITEM_CHARS.items()}
        for x, y, k in self.item_tiles:
            rows[y][x] = item_chars[k]
        for x, y, d in self.spawn_tiles:
            rows[y][x] = spawn_chars[d]
        return ["".join(r) for r in rows]

    # --- bytes ---
    def to_bytes(self) -> bytes:
        b = _Bits()
        b.put(MAP_VERSION, 8)
        b.put(self.width - 1, 6)
        b.put(self.height - 1, 6)
        cells = [t + 1 for r in self.walls for t in r]
        i = 0
        while i < len(cells):
            j = i
            while j < len(cells) and cells[j] == cells[i] and j - i < 136:
                j += 1
            n = j - i
            b.put(cells[i], 3)
            if n <= 8:
                b.put(n - 1, 4)
            else:
                b.put(1, 1)
                b.put(n - 9, 7)
            i = j
        b.put(len(self.item_tiles), 6)
        for x, y, k in self.item_tiles:
            b.put(x, 6)
            b.put(y, 6)
            b.put(k, 2)
        b.put(len(self.spawn_tiles), 4)
        for x, y, d in self.spawn_tiles:
            b.put(x, 6)
            b.put(y, 6)
            b.put(d, 2)
        body = b.payload()
        return body + fnv32(body).to_bytes(4, "big")

    @classmethod
    def parse(cls, data: bytes) -> tuple["Map", int]:
        """The map at the start of `data` and how many bytes it took (anything after it is ignored). Raises
        ValueError for a wrong version, a bad hash or an invalid map."""
        b = _Bits(bytes(data))
        if b.get(8) != MAP_VERSION:
            raise ValueError("unknown map version")
        w, h = b.get(6) + 1, b.get(6) + 1
        cells: list[int] = []
        while len(cells) < w * h:
            kind = b.get(3)
            n = b.get(7) + 9 if b.get(1) else b.get(3) + 1
            if kind > 5 or len(cells) + n > w * h:
                raise ValueError("bad map cells")
            cells.extend([kind - 1] * n)
        items = [(b.get(6), b.get(6), b.get(2)) for _ in range(b.get(6))]
        spawns = [(b.get(6), b.get(6), b.get(2)) for _ in range(b.get(4))]
        n = (b.pos + 7) // 8
        if len(data) < n + 4 or int.from_bytes(data[n:n + 4], "big") != fnv32(bytes(data[:n])):
            raise ValueError("map hash doesn't match")
        return cls([cells[y * w:(y + 1) * w] for y in range(h)], items, spawns), n + 4

    @classmethod
    def from_bytes(cls, data: bytes) -> "Map":
        return cls.parse(data)[0]

    def hash32(self) -> int:
        return int.from_bytes(self.to_bytes()[-4:], "big")

    def reachable(self) -> bool:
        """True when every floor tile can be walked to from every other."""
        floor = [(x, y) for y in range(self.height) for x in range(self.width) if not self.solid[y][x]]
        if not floor:
            return False
        seen = {floor[0]}
        todo = [floor[0]]
        while todo:
            x, y = todo.pop()
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n not in seen and not self.solid[n[1]][n[0]]:
                    seen.add(n)
                    todo.append(n)
        return len(seen) == len(floor)


def generate_map(seed: int, width: int = 32, height: int = 24) -> Map:
    """A deathmatch map built from `seed` with integer maths only (every PC builds the same one): 4-8 rooms with
    their own wall texture, joined by L-shaped corridors (plus a couple of extra loops), pillars in big rooms, a
    spawn per room (facing a random way), an item per room and two shotguns; border walls; every floor reachable."""
    if not (16 <= width <= MAX_MAP_SIDE and 16 <= height <= MAX_MAP_SIDE):
        raise ValueError(f"generated maps are 16-{MAX_MAP_SIDE} tiles a side")
    state = [((seed * 2654435761) ^ 0x9E3779B9) & 0xFFFFFFFF or 1]

    def rnd(n: int) -> int:
        s = state[0]
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        state[0] = s
        return s % n

    for _ in range(64):
        rooms = []                                         # x0, y0, x1, y1 (floor, inclusive), texture
        for _ in range(300):
            if len(rooms) == 8:
                break
            w, h = 4 + rnd(6), 4 + rnd(5)
            x0, y0 = 1 + rnd(width - w - 1), 1 + rnd(height - h - 1)
            x1, y1 = x0 + w - 1, y0 + h - 1
            if all(x1 + 2 < r[0] or r[2] + 2 < x0 or y1 + 2 < r[1] or r[3] + 2 < y0 for r in rooms):
                rooms.append((x0, y0, x1, y1, rnd(5)))
        if len(rooms) < 4:
            continue
        room_of = [[-1] * width for _ in range(height)]
        floor = [[False] * width for _ in range(height)]
        for i, (x0, y0, x1, y1, _) in enumerate(rooms):
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    floor[y][x] = True
                    room_of[y][x] = i

        def centre(r):
            return (r[0] + r[2]) // 2, (r[1] + r[3]) // 2

        links = []
        for i in range(1, len(rooms)):
            ci = centre(rooms[i])
            j = min(range(i), key=lambda j: abs(centre(rooms[j])[0] - ci[0]) + abs(centre(rooms[j])[1] - ci[1]))
            links.append((i, j))
        for _ in range(2):
            a, b2 = rnd(len(rooms)), rnd(len(rooms))
            if a != b2:
                links.append((a, b2))
        for a, b2 in links:
            (ax, ay), (bx, by) = centre(rooms[a]), centre(rooms[b2])
            if rnd(2):
                cells = [(x, ay) for x in range(min(ax, bx), max(ax, bx) + 1)]
                cells += [(bx, y) for y in range(min(ay, by), max(ay, by) + 1)]
            else:
                cells = [(ax, y) for y in range(min(ay, by), max(ay, by) + 1)]
                cells += [(x, by) for x in range(min(ax, bx), max(ax, bx) + 1)]
            for x, y in cells:
                floor[y][x] = True
        free = [[floor[y][x] for x in range(width)] for y in range(height)]
        for x0, y0, x1, y1, _ in rooms:                    # pillars, never next to a room edge
            if x1 - x0 >= 5 and y1 - y0 >= 5:
                for _ in range(1 + rnd(2)):
                    px, py = x0 + 2 + rnd(x1 - x0 - 3), y0 + 2 + rnd(y1 - y0 - 3)
                    floor[py][px] = free[py][px] = False
        walls = []
        for y in range(height):
            row = []
            for x in range(width):
                if floor[y][x]:
                    row.append(-1)
                    continue
                tex = 0
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < width and 0 <= ny < height and room_of[ny][nx] >= 0:
                            tex = rooms[room_of[ny][nx]][4]
                            break
                    else:
                        continue
                    break
                if room_of[y][x] >= 0:                     # a pillar keeps its room's texture
                    tex = rooms[room_of[y][x]][4]
                row.append(tex)
            walls.append(row)
        taken = set()

        def spot(r):
            for _ in range(50):
                x, y = r[0] + rnd(r[2] - r[0] + 1), r[1] + rnd(r[3] - r[1] + 1)
                if free[y][x] and (x, y) not in taken:
                    taken.add((x, y))
                    return x, y
            return None

        spawns, items = [], []
        for r in rooms:
            s = spot(r)
            if s:
                spawns.append((s[0], s[1], rnd(4)))
            it = spot(r)
            if it:
                items.append((it[0], it[1], (HEALTH, BULLETS, HEALTH, SHELLS)[rnd(4)]))
        for _ in range(2):
            it = spot(rooms[rnd(len(rooms))])
            if it:
                items.append((it[0], it[1], SHOTGUN_ITEM))
        if len(spawns) < 4:
            continue
        m = Map(walls, items, spawns)
        if m.reachable():
            return m
    raise ValueError(f"no map found for seed {seed}")


class Player:
    __slots__ = ("x", "y", "angle", "momx", "momy", "health", "bullets", "shells", "weapons", "weapon", "cooldown",
                 "refire", "dead", "flash", "hurt", "bonus", "kills")

    def __init__(self, x: int = 0, y: int = 0, angle: int = 0):
        self.x, self.y, self.angle = x, y, angle
        self.momx = self.momy = 0
        self.health = MAX_HEALTH
        self.bullets = START_BULLETS
        self.shells = 0
        self.weapons = 1 << PISTOL
        self.weapon = PISTOL
        self.cooldown = self.refire = 0
        self.dead = 0
        self.flash = self.hurt = self.bonus = 0
        self.kills = 0

    def words(self) -> tuple:
        return tuple(getattr(self, n) for n in self.__slots__)


class Monster:
    __slots__ = ("x", "y", "angle", "health", "awake", "cooldown", "windup", "flash", "hurt", "dead", "movedir",
                 "movecount")

    def __init__(self, x: int, y: int, angle: int):
        self.x, self.y, self.angle = x, y, angle & ANGLE_MASK
        self.health = MONSTER_HEALTH
        self.awake = self.cooldown = self.windup = 0
        self.flash = self.hurt = self.dead = 0
        self.movedir = (angle & ANGLE_MASK) >> 13
        self.movecount = 0

    def words(self) -> tuple:
        return tuple(getattr(self, n) for n in self.__slots__)


class Item:
    __slots__ = ("x", "y", "kind", "timer")

    def __init__(self, x: int, y: int, kind: int):
        self.x, self.y, self.kind, self.timer = x, y, kind, 0      # timer 0 = present

    def words(self) -> tuple:
        return (self.x, self.y, self.kind, self.timer)


class Game:
    """The whole game state. `seed` any int (where the dice start, hence the player's start and the monsters'
    places), `game_map` a `Map` (the "arena" map by default), `monsters` how many (default: one on every spawn
    point but the player's; more stand on floor out of the player's sight)."""

    def __init__(self, seed: int = 0, game_map: Map | None = None, monsters: int | None = None):
        self.map = game_map if game_map is not None else Map.named("arena")
        self.solid = self.map.solid
        self.tic = 0
        self.rnd = seed & 0xFF
        self.state = PLAYING
        self.events: list = []
        spawns = self.map.spawns
        first = self.random() % len(spawns)
        self.player = Player(*spawns[first])
        count = len(spawns) - 1 if monsters is None else monsters
        self.monsters: list[Monster] = []
        for k in range(1, len(spawns)):
            if len(self.monsters) >= count:
                break
            self.monsters.append(Monster(*spawns[(first + k) % len(spawns)]))
        floor = [(tx, ty) for ty, row in enumerate(self.solid) for tx, s in enumerate(row) if not s]
        half = (TILE >> 1) << FRACBITS
        p = self.player
        for _ in range(2000):
            if len(self.monsters) >= count:
                break
            tx, ty = floor[((self.random() << 8) | self.random()) % len(floor)]
            x, y = (tx << TILE_SHIFT) + half, (ty << TILE_SHIFT) + half
            if (max(abs(x - p.x), abs(y - p.y)) < (6 << TILE_SHIFT) or self.sight(p.x, p.y, x, y)
                    or any(abs(m.x - x) < (48 << FRACBITS) and abs(m.y - y) < (48 << FRACBITS)
                           for m in self.monsters)):
                continue
            self.monsters.append(Monster(x, y, self.random() << 8))
        self.items = [Item(x, y, k) for x, y, k in self.map.items]

    # --- dice ---
    def random(self) -> int:
        self.rnd = (self.rnd + 1) & 0xFF
        return RNDTABLE[self.rnd]

    # --- queries ---
    def state_hash(self) -> int:
        h = 2166136261
        words = [self.tic, self.rnd, self.state, len(self.monsters), *self.player.words()]
        for m in self.monsters:
            words.extend(m.words())
        for it in self.items:
            words.extend(it.words())
        for v in words:
            h = ((h ^ (v & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
        return h

    def monsters_left(self) -> int:
        return sum(1 for m in self.monsters if not m.dead)

    # --- geometry ---
    def solid_at(self, x: int, y: int) -> bool:
        tx, ty = x >> TILE_SHIFT, y >> TILE_SHIFT
        if 0 <= ty < self.map.height and 0 <= tx < self.map.width:
            return self.solid[ty][tx]
        return True

    def _box_clear(self, x: int, y: int) -> bool:
        solid = self.solid
        r = PLAYER_RADIUS
        tx0, tx1 = (x - r) >> TILE_SHIFT, (x + r - 1) >> TILE_SHIFT
        ty0, ty1 = (y - r) >> TILE_SHIFT, (y + r - 1) >> TILE_SHIFT
        if tx0 < 0 or ty0 < 0 or tx1 >= self.map.width or ty1 >= self.map.height:
            return False
        for ty in range(ty0, ty1 + 1):
            row = solid[ty]
            for tx in range(tx0, tx1 + 1):
                if row[tx]:
                    return False
        return True

    def _try_move(self, body, x: int, y: int) -> bool:
        """Move the player or a monster to (x, y) unless a wall or another live body is in the way."""
        if not self._box_clear(x, y):
            return False
        both = 2 * PLAYER_RADIUS
        for q in [self.player, *self.monsters]:
            if q is body or q.dead:
                continue
            if abs(q.x - x) < both and abs(q.y - y) < both:                       # overlaps after the move...
                if not (abs(q.x - body.x) < both and abs(q.y - body.y) < both):   # ...but didn't before
                    return False
        body.x, body.y = x, y
        return True

    def trace_wall(self, x: int, y: int, angle: int, limit: int = MISSILE_RANGE) -> int:
        """Distance (fixed point) along `angle` from (x, y) to the first wall, in TRACE_STEP steps, at most limit."""
        dx, dy = fmul(fine_cos(angle), TRACE_STEP), fmul(fine_sin(angle), TRACE_STEP)
        solid, w, h = self.solid, self.map.width, self.map.height
        d = 0
        while d < limit:
            x += dx
            y += dy
            d += TRACE_STEP
            tx, ty = x >> TILE_SHIFT, y >> TILE_SHIFT
            if tx < 0 or ty < 0 or tx >= w or ty >= h or solid[ty][tx]:
                return d
        return limit

    def sight(self, x0: int, y0: int, x1: int, y1: int) -> bool:
        """True when no wall lies on the straight line between two points (checked every 8 units)."""
        dx, dy = x1 - x0, y1 - y0
        n = max(abs(dx), abs(dy)) // (8 << FRACBITS) + 1
        for i in range(1, n):
            if self.solid_at(x0 + dx * i // n, y0 + dy * i // n):
                return False
        return True

    def _hitscan(self, x: int, y: int, angle: int, targets) -> tuple:
        """The first of `targets` a shot from (x, y) along `angle` hits before a wall: (target, hit x, hit y), or
        (None, x, y) of the wall puff."""
        cos, sin = fine_cos(angle), fine_sin(angle)
        best_along = self.trace_wall(x, y, angle)
        target = None
        for q in targets:
            dx, dy = q.x - x, q.y - y
            along = fmul(dx, cos) + fmul(dy, sin)
            if along <= 0 or along >= best_along:
                continue
            if abs(fmul(dx, sin) - fmul(dy, cos)) < HIT_RADIUS:
                target, best_along = q, along
        if target is None:
            back = best_along - TRACE_STEP
            return None, x + fmul(cos, back), y + fmul(sin, back)
        return target, x + fmul(cos, best_along), y + fmul(sin, best_along)

    # --- the tic ---
    def step(self, cmd: Input) -> None:
        """Advance one tic with the player's Input (frozen, but still counting tics, once won or lost)."""
        self.events = []
        if self.state == PLAYING:
            self._player_think(cmd)
            for i, m in enumerate(self.monsters):
                self._monster_think(i, m)
            self._items_think()
        self.tic += 1

    def _player_think(self, cmd: Input) -> None:
        p = self.player
        if p.flash:
            p.flash -= 1
        if p.hurt:
            p.hurt -= 1
        if p.bonus:
            p.bonus -= 1
        p.angle = (p.angle + (cmd.turn << TURN_SHIFT)) & ANGLE_MASK
        if cmd.forward:
            p.momx += fmul(fine_cos(p.angle), FORWARD_THRUST) * cmd.forward
            p.momy += fmul(fine_sin(p.angle), FORWARD_THRUST) * cmd.forward
        if cmd.strafe:
            side = p.angle + ANG90
            p.momx += fmul(fine_cos(side), SIDE_THRUST) * cmd.strafe
            p.momy += fmul(fine_sin(side), SIDE_THRUST) * cmd.strafe
        self._move(p, cmd)
        if cmd.weapon:
            self._select(p, cmd.weapon)
        if p.cooldown:
            p.cooldown -= 1
        if cmd.fire:
            if not p.cooldown:
                self._fire(p)
            p.refire += 1
        else:
            p.refire = 0

    def _move(self, p: Player, cmd: Input) -> None:
        p.momx = max(-MAXMOVE, min(MAXMOVE, p.momx))
        p.momy = max(-MAXMOVE, min(MAXMOVE, p.momy))
        if p.momx or p.momy:
            nx, ny = p.x + p.momx, p.y + p.momy
            if not self._try_move(p, nx, ny):
                if self._try_move(p, nx, p.y):
                    p.momy = 0
                elif self._try_move(p, p.x, ny):
                    p.momx = 0
                else:
                    p.momx = p.momy = 0
        if not cmd.forward and not cmd.strafe and abs(p.momx) < STOPSPEED and abs(p.momy) < STOPSPEED:
            p.momx = p.momy = 0
        else:
            p.momx = fmul(p.momx, FRICTION)
            p.momy = fmul(p.momy, FRICTION)

    def _select(self, p: Player, choice: int) -> None:
        want = (p.weapon + 1) % len(WEAPON_NAMES) if choice == 3 else choice - 1
        if want != p.weapon and p.weapons >> want & 1:
            p.weapon = want
            p.cooldown = max(p.cooldown, 8)

    def autoaim(self, p: Player) -> int:
        """The angle a shot takes: toward the nearest visible live monster within +-AUTOAIM of the facing, or the
        facing itself."""
        best, best_d = None, 0
        for m in self.monsters:
            if m.dead:
                continue
            dx, dy = m.x - p.x, m.y - p.y
            diff = ((point_to_angle(dx, dy) - p.angle + ANG180) & ANGLE_MASK) - ANG180
            d = max(abs(dx), abs(dy))
            if abs(diff) <= AUTOAIM and (best is None or d < best_d) and self.sight(p.x, p.y, m.x, m.y):
                best, best_d = m, d
        return p.angle if best is None else point_to_angle(best.x - p.x, best.y - p.y)

    def _fire(self, p: Player) -> None:
        if p.weapon == SHOTGUN and p.shells <= 0:
            p.weapon = PISTOL
        if p.weapon == PISTOL and p.bullets <= 0:
            if p.weapons >> SHOTGUN & 1 and p.shells > 0:
                p.weapon = SHOTGUN
            else:
                self.events.append(("click",))
                p.cooldown = REFIRE_TICS[PISTOL]
                return
        p.cooldown = REFIRE_TICS[p.weapon]
        p.flash = FLASH_TICS
        self.events.append(("shot", p.weapon))
        aim = self.autoaim(p)
        targets = [m for m in self.monsters if not m.dead]
        if p.weapon == PISTOL:
            p.bullets -= 1
            damage = 5 * (self.random() % 3 + 1)
            angle = aim
            if p.refire:                                   # held trigger: the pistol wanders a little
                angle += (self.random() - self.random()) << SPREAD_SHIFT
            self._player_shot(angle & ANGLE_MASK, damage, targets)
        else:
            p.shells -= 1
            for _ in range(SHOTGUN_PELLETS):
                damage = 5 * (self.random() % 3 + 1)
                angle = aim + ((self.random() - self.random()) << 2)
                self._player_shot(angle & ANGLE_MASK, damage, targets)

    def _player_shot(self, angle: int, damage: int, targets) -> None:
        p = self.player
        m, hx, hy = self._hitscan(p.x, p.y, angle, targets)
        if m is None:
            self.events.append(("puff", hx, hy))
            return
        if m.dead:                                         # an earlier pellet of this blast killed it
            return
        i = self.monsters.index(m)
        m.health -= damage
        m.hurt = 8
        if not m.awake:
            m.awake = 1
            m.cooldown = MONSTER_REACTION
        self.events.append(("hit", i, damage, hx, hy))
        if m.health <= 0:
            m.health = 0
            m.dead = 1
            m.windup = 0
            p.kills += 1
            self.events.append(("kill", i))
            if not self.monsters_left():
                self.state = WON
                self.events.append(("won",))

    def _monster_think(self, i: int, m: Monster) -> None:
        if m.dead:
            return
        if m.flash:
            m.flash -= 1
        if m.hurt:
            m.hurt -= 1
        p = self.player
        if p.dead:
            return
        dx, dy = p.x - m.x, p.y - m.y
        if not m.awake:
            if (self.tic + i) % 4 == 0 and self.sight(m.x, m.y, p.x, p.y):
                m.awake = 1
                m.cooldown = MONSTER_REACTION
                m.angle = point_to_angle(dx, dy)
                self.events.append(("wake", i))
            return
        if m.windup:
            m.windup -= 1
            m.angle = point_to_angle(dx, dy)
            if not m.windup:
                m.flash = FLASH_TICS
                m.cooldown = MONSTER_COOLDOWN + self.random() % 40
                self.events.append(("monster_shot", i))
                angle = (m.angle + ((self.random() - self.random()) << MONSTER_SPREAD_SHIFT)) & ANGLE_MASK
                damage = 3 * (self.random() % 3 + 1)
                target, hx, hy = self._hitscan(m.x, m.y, angle, [p])
                if target is None:
                    self.events.append(("puff", hx, hy))
                else:
                    self._hurt_player(damage, angle, hx, hy)
            return
        if m.cooldown:
            m.cooldown -= 1
        dist = max(abs(dx), abs(dy))
        if not m.cooldown and dist < MONSTER_RANGE and self.sight(m.x, m.y, p.x, p.y):
            m.windup = MONSTER_WINDUP
            m.angle = point_to_angle(dx, dy)
            self.events.append(("windup", i))
            return
        if dist <= MONSTER_CLOSE:
            m.angle = point_to_angle(dx, dy)
            return
        if m.movecount > 0 and self._monster_step(m):
            m.movecount -= 1
            return
        want = ((point_to_angle(dx, dy) + (ANG45 >> 1)) & ANGLE_MASK) >> 13
        for off in (0, 1, -1, 2, -2, 3, -3, 4):
            m.movedir = (want + off) & 7
            if self._monster_step(m):
                m.movecount = 8 + self.random() % 16
                return
        m.movecount = 0

    def _monster_step(self, m: Monster) -> bool:
        a = m.movedir << 13
        if self._try_move(m, m.x + fmul(fine_cos(a), MONSTER_SPEED), m.y + fmul(fine_sin(a), MONSTER_SPEED)):
            m.angle = a
            return True
        return False

    def _hurt_player(self, damage: int, angle: int, hx: int, hy: int) -> None:
        p = self.player
        p.health -= damage
        p.hurt = min(p.hurt + (damage >> 1) + 6, 30)
        p.momx += fmul(fine_cos(angle), damage * KNOCKBACK)
        p.momy += fmul(fine_sin(angle), damage * KNOCKBACK)
        self.events.append(("hurt", damage, hx, hy))
        if p.health <= 0:
            p.health = 0
            p.dead = 1
            p.momx = p.momy = 0
            self.state = LOST
            self.events.append(("lost",))

    def _items_think(self) -> None:
        p = self.player
        reach = ITEM_RADIUS + PLAYER_RADIUS
        for i, it in enumerate(self.items):
            if it.timer:
                it.timer -= 1
                if not it.timer:
                    self.events.append(("item_back", i, it.kind))
                continue
            if abs(p.x - it.x) < reach and abs(p.y - it.y) < reach and self._give(p, it.kind):
                it.timer = ITEM_RESPAWN
                p.bonus = 6
                self.events.append(("pickup", it.kind, i))

    def _give(self, p: Player, kind: int) -> bool:
        if kind == HEALTH:
            if p.health >= MAX_HEALTH:
                return False
            p.health = min(MAX_HEALTH, p.health + 25)
        elif kind == BULLETS:
            if p.bullets >= MAX_BULLETS:
                return False
            p.bullets = min(MAX_BULLETS, p.bullets + 20)
        elif kind == SHELLS:
            if p.shells >= MAX_SHELLS:
                return False
            p.shells = min(MAX_SHELLS, p.shells + 8)
        else:
            had = p.weapons >> SHOTGUN & 1
            if had and p.shells >= MAX_SHELLS:
                return False
            p.weapons |= 1 << SHOTGUN
            p.shells = min(MAX_SHELLS, p.shells + 8)
            if not had:
                p.weapon = SHOTGUN
        return True
