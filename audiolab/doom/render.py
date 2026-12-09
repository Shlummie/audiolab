"""Doom-style 320x200 RGB frames of the single-player game (the server's view, and the client's from `sync.View`).

`Renderer(game_map, tex_seed).frame(game)` draws the player's view as a numpy raycaster in the Doom
/ Wolfenstein look with original procedural art: textured walls (5 procedural textures, lit by distance, the far
side of a corner darker), textured floor and ceiling fading with distance, monsters as billboard sprites drawn from
8 directions (glowing while winding up an attack, red when hurt, a body when dead), items, blood and bullet puffs
(feed it the game's events with `add_events`), the player's weapon with its flash, screen tints when hurt or
picking something up, a status bar (ammo, health, weapons, kills, monsters left, time, state) and a win / death
message. Pixels are 1.2 times taller than wide, as on a 4:3 screen showing 320x200. Numpy only; no Qt. Floats are
fine here; the game itself is integer-only.
"""

from __future__ import annotations

import math

import numpy as np

from . import sim

W, H = 320, 200
VIEW_H = 168                                   # rows above the status bar
BAR_H = H - VIEW_H
CY = VIEW_H // 2                               # horizon row (eye at half wall height)
FOCAL_X = W / 2                                # 90 degree field of view
FOCAL_Y = FOCAL_X / 1.2                        # rows per tile at distance 1 (pixels 1.2x taller than wide)
LEVELS = 32                                    # light levels (Doom-style colour maps)
TEX = 64
FADE = 2.0                                     # light levels lost per tile of distance
MONSTER_COLOUR = (150, 84, 58)

# --- 3x5 font -------------------------------------------------------------------------------------------------
_FONT_ROWS = {
    "0": "###|#.#|#.#|#.#|###", "1": ".#.|##.|.#.|.#.|###", "2": "###|..#|###|#..|###", "3": "###|..#|.##|..#|###",
    "4": "#.#|#.#|###|..#|..#", "5": "###|#..|###|..#|###", "6": "###|#..|###|#.#|###", "7": "###|..#|..#|.#.|.#.",
    "8": "###|#.#|###|#.#|###", "9": "###|#.#|###|..#|###", "A": ".#.|#.#|###|#.#|#.#", "B": "##.|#.#|##.|#.#|##.",
    "C": ".##|#..|#..|#..|.##", "D": "##.|#.#|#.#|#.#|##.", "E": "###|#..|##.|#..|###", "F": "###|#..|##.|#..|#..",
    "G": ".##|#..|#.#|#.#|.##", "H": "#.#|#.#|###|#.#|#.#", "I": "###|.#.|.#.|.#.|###", "J": "..#|..#|..#|#.#|.#.",
    "K": "#.#|#.#|##.|#.#|#.#", "L": "#..|#..|#..|#..|###", "M": "#.#|###|###|#.#|#.#", "N": "##.|#.#|#.#|#.#|#.#",
    "O": ".#.|#.#|#.#|#.#|.#.", "P": "##.|#.#|##.|#..|#..", "Q": ".#.|#.#|#.#|##.|.##", "R": "##.|#.#|##.|#.#|#.#",
    "S": ".##|#..|.#.|..#|##.", "T": "###|.#.|.#.|.#.|.#.", "U": "#.#|#.#|#.#|#.#|###", "V": "#.#|#.#|#.#|#.#|.#.",
    "W": "#.#|#.#|###|###|#.#", "X": "#.#|#.#|.#.|#.#|#.#", "Y": "#.#|#.#|.#.|.#.|.#.", "Z": "###|..#|.#.|#..|###",
    " ": "...|...|...|...|...", "%": "#.#|..#|.#.|#..|#.#", ":": "...|.#.|...|.#.|...", "-": "...|...|###|...|...",
    ".": "...|...|...|...|.#.", "/": "..#|..#|.#.|#..|#..", "!": ".#.|.#.|.#.|...|.#.", "?": "##.|..#|.#.|...|.#.",
    "+": "...|.#.|###|.#.|...", "=": "...|###|...|###|...", "(": ".#.|#..|#..|#..|.#.", ")": ".#.|..#|..#|..#|.#.",
    ">": "#..|.#.|..#|.#.|#..", "<": "..#|.#.|#..|.#.|..#", ",": "...|...|...|.#.|#..", "'": ".#.|.#.|...|...|...",
}
FONT = {c: np.array([[ch == "#" for ch in row] for row in g.split("|")], bool) for c, g in _FONT_ROWS.items()}


def text_width(s: str, scale: int = 1) -> int:
    return max(0, len(s) * 4 * scale - scale)


def draw_text(img: np.ndarray, x: int, y: int, s: str, color, scale: int = 1, shadow=(0, 0, 0)) -> None:
    """Draw `s` (upper-cased) with its top-left at (x, y), clipped to the image."""
    color = np.array(color, np.uint8)
    for layer, (dx, c) in enumerate((((scale, scale), shadow), ((0, 0), color))):
        if c is None:
            continue
        cx = x + dx[0]
        for ch in s.upper():
            g = FONT.get(ch, FONT["?"])
            if scale > 1:
                g = np.kron(g, np.ones((scale, scale), bool))
            y0, x0 = y + dx[1], cx
            ys, xs = slice(max(0, y0), min(img.shape[0], y0 + g.shape[0])), slice(max(0, x0), min(img.shape[1], x0 + g.shape[1]))
            sub = g[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
            if sub.size:
                img[ys, xs][sub] = c
            cx += 4 * scale


# --- procedural textures --------------------------------------------------------------------------------------
def _noise(rng, cells: int, size: int = TEX) -> np.ndarray:
    """Tileable smooth noise in 0..1 (bilinear over a cells x cells random grid)."""
    g = rng.random((cells, cells))
    t = np.arange(size) * cells / size
    i0 = np.floor(t).astype(int)
    f = t - i0
    f = f * f * (3 - 2 * f)
    i1 = (i0 + 1) % cells
    a = g[i0][:, i0] * (1 - f)[None, :] + g[i0][:, i1] * f[None, :]
    b = g[i1][:, i0] * (1 - f)[None, :] + g[i1][:, i1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def _rgb(base, shade: np.ndarray) -> np.ndarray:
    return np.clip(np.array(base, float)[None, None, :] * shade[..., None], 0, 255)


def make_textures(seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(walls (5, 64 v, 64 u, 3), floor (64, 64, 3), ceiling (64, 64, 3)), uint8."""
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:TEX, 0:TEX]
    fine = rng.random((TEX, TEX))
    walls = []
    # 0: grey stone blocks
    row = v // 16
    col = (u + (row % 2) * 8) // 16
    block = rng.random((8, 8))[row % 8, col % 8]
    mortar = ((v % 16) == 0) | (((u + (row % 2) * 8) % 16) == 0)
    shade = 0.75 + 0.25 * block + 0.15 * (_noise(rng, 8) - 0.5) + 0.12 * (fine - 0.5)
    shade = np.where(mortar, 0.45, shade)
    walls.append(_rgb((128, 126, 120), shade))
    # 1: brown brick
    row = v // 8
    off = (row % 2) * 8
    brick = rng.random((8, 4))[row % 8, ((u + off) // 16) % 4]
    mortar = ((v % 8) == 7) | (((u + off) % 16) == 15)
    shade = 0.8 + 0.3 * brick + 0.15 * (fine - 0.5)
    col = _rgb((150, 72, 44), shade)
    col[mortar] = (96, 90, 82)
    walls.append(col)
    # 2: tech panel
    edge = np.minimum(np.minimum(u % 32, 31 - u % 32), np.minimum(v % 32, 31 - v % 32))
    shade = 0.8 + 0.1 * (_noise(rng, 4) - 0.5) + 0.06 * (fine - 0.5)
    shade = np.where(edge == 0, 1.25, np.where(edge == 1, 0.55, shade))
    col = _rgb((92, 104, 124), shade)
    rivet = ((u % 32 - 4) ** 2 + (v % 32 - 4) ** 2) <= 2
    col[rivet] = (170, 176, 186)
    strip = (v >= 44) & (v <= 46) & (u % 32 > 5) & (u % 32 < 27)
    col[strip] = (90, 230, 230)
    walls.append(col)
    # 3: green marble
    n = _noise(rng, 6) + 0.5 * _noise(rng, 12)
    vein = np.abs(np.sin((u * 0.09 + v * 0.05 + 6 * n) * math.pi))
    shade = 0.55 + 0.45 * vein ** 0.4 + 0.08 * (fine - 0.5)
    walls.append(_rgb((70, 132, 88), shade))
    # 4: wood planks
    plank = rng.random(8)[(u // 8) % 8]
    grain = 0.5 + 0.5 * np.sin((v * 0.35 + 4 * _noise(rng, 8) + plank * 9) * 2)
    shade = 0.7 + 0.18 * grain + 0.2 * plank + 0.08 * (fine - 0.5)
    shade = np.where(u % 8 == 0, 0.35, shade)
    walls.append(_rgb((140, 98, 58), shade))
    walls = np.stack(walls).astype(np.uint8)
    # floor: dark flagstones
    stone = rng.random((2, 2))[(v // 32) % 2, (u // 32) % 2]
    shade = 0.7 + 0.2 * stone + 0.2 * (_noise(rng, 8) - 0.5) + 0.1 * (fine - 0.5)
    shade = np.where((u % 32 == 0) | (v % 32 == 0), 0.35, shade)
    floor = _rgb((92, 84, 74), shade).astype(np.uint8)
    # ceiling: panels with a light in the middle of each tile
    shade = 0.6 + 0.1 * (_noise(rng, 4) - 0.5) + 0.05 * (fine - 0.5)
    shade = np.where((u % 16 == 0) | (v % 16 == 0), 0.4, shade)
    ceil = _rgb((84, 84, 90), shade)
    lamp = (np.abs(u - 32) < 6) & (np.abs(v - 32) < 6)
    ceil[lamp] = (235, 230, 200)
    return walls, floor, ceil.astype(np.uint8)


def _lit(tex: np.ndarray) -> np.ndarray:
    """Copies of `tex` at every light level (axis 0), level LEVELS-1 = full light."""
    f = (np.arange(LEVELS, dtype=np.float32) / (LEVELS - 1)).reshape((LEVELS,) + (1,) * tex.ndim)
    return (tex[None].astype(np.float32) * f).astype(np.uint8)


# --- procedural sprites (RGBA) --------------------------------------------------------------------------------
def _ellipse(img, cx, cy, rx, ry, color) -> None:
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    m = ((xx + 0.5 - cx) / max(rx, 0.5)) ** 2 + ((yy + 0.5 - cy) / max(ry, 0.5)) ** 2 <= 1
    img[m] = color


def _rect(img, x0, y0, x1, y1, color) -> None:
    x0, x1 = sorted((int(round(x0)), int(round(x1))))
    y0, y1 = sorted((int(round(y0)), int(round(y1))))
    img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = color


def _monster_sprite(rot: int, firing: bool) -> np.ndarray:
    """A 40x56 RGBA horned gunner seen from direction `rot` (0 = facing the viewer, 2 = turned to the viewer's
    right); `firing` = glowing eyes and gun (winding up an attack, or shooting)."""
    img = np.zeros((56, 40, 4), np.uint8)
    phi = rot * math.pi / 4
    c, s = math.cos(phi), math.sin(phi)
    body = np.array(MONSTER_COLOUR, float)
    dark = tuple(int(x) for x in body * 0.45) + (255,)
    mid = tuple(int(x) for x in body * 0.8) + (255,)
    light = tuple(int(min(255, x * 1.15)) for x in body) + (255,)
    sep = 3 + 4 * abs(c)
    _rect(img, 20 - sep - 3, 34, 20 - sep + 3, 55, dark)            # legs
    _rect(img, 20 + sep - 3, 34, 20 + sep + 3, 55, dark)
    _rect(img, 20 - sep - 4, 52, 20 - sep + 4, 56, (40, 34, 30, 255))
    _rect(img, 20 + sep - 4, 52, 20 + sep + 4, 56, (40, 34, 30, 255))
    rx = 8 + 4 * abs(c)
    _ellipse(img, 20, 27, rx, 11, mid)                              # torso
    _ellipse(img, 20 - rx * 0.3, 25, rx * 0.55, 8, light)
    _rect(img, 20 - rx, 33, 20 + rx, 36, (60, 50, 40, 255))        # belt
    if c < 0.35:                                                    # spines seen from behind / side
        for k in range(3):
            _rect(img, 19 - 4 * s, 18 + 5 * k, 22 - 4 * s, 21 + 5 * k, (200, 190, 160, 255))
    _ellipse(img, 20 + 2 * s, 11, 7, 8, light)                      # head
    for side in (-1, 1):                                            # horns
        hx = 20 + 2 * s + side * 6
        _rect(img, hx - 1, 0, hx + 2, 6, (225, 215, 185, 255))
    if c > -0.25:                                                   # eyes
        eye = (255, 240, 120, 255) if firing else (230, 40, 20, 255)
        w = max(c, 0.3)
        _rect(img, 20 + 4 * s - 4 * w, 9, 20 + 4 * s - 1 * w, 12, eye)
        _rect(img, 20 + 4 * s + 1 * w, 9, 20 + 4 * s + 4 * w, 12, eye)
    if abs(s) > 0.3:                                                # gun held to the side it faces
        tip = 20 + s * 19
        _rect(img, 20, 24, tip, 28, (58, 58, 62, 255))
        _rect(img, 20 + s * 4, 26, 20 + s * 8, 32, (40, 40, 44, 255))
        gx, gy = tip, 26
    elif c > 0:                                                     # pointing at the viewer
        _rect(img, 16, 23, 24, 31, (58, 58, 62, 255))
        _ellipse(img, 20, 27, 2.5, 2.5, (20, 20, 20, 255))
        gx, gy = 20, 27
    else:
        gx, gy = None, None
    if firing and gx is not None:
        _ellipse(img, gx, gy, 6, 5, (255, 200, 60, 255))
        _ellipse(img, gx, gy, 3, 2.5, (255, 255, 220, 255))
    return img


def _corpse(colour) -> np.ndarray:
    img = np.zeros((14, 44, 4), np.uint8)
    _ellipse(img, 22, 9, 21, 5, (130, 10, 10, 255))
    colour = np.array(colour, float)
    _ellipse(img, 20, 8, 14, 4, tuple(int(x) for x in colour * 0.6) + (255,))
    _ellipse(img, 34, 7, 5, 4, tuple(int(x) for x in colour * 0.9) + (255,))
    return img


def _items() -> dict:
    out = {}
    img = np.zeros((16, 22, 4), np.uint8)                           # health: white box, red cross
    _rect(img, 0, 2, 22, 16, (225, 225, 215, 255))
    _rect(img, 0, 2, 22, 4, (180, 180, 170, 255))
    _rect(img, 8, 5, 14, 15, (200, 20, 20, 255))
    _rect(img, 4, 8, 18, 12, (200, 20, 20, 255))
    out[sim.HEALTH] = img
    img = np.zeros((12, 18, 4), np.uint8)                           # bullets: olive box, brass tips
    _rect(img, 0, 3, 18, 12, (96, 92, 50, 255))
    for x in range(2, 17, 4):
        _rect(img, x, 0, x + 2, 4, (220, 180, 70, 255))
    out[sim.BULLETS] = img
    img = np.zeros((12, 20, 4), np.uint8)                           # shells: red shells in a row
    for x in range(1, 19, 4):
        _rect(img, x, 0, x + 3, 9, (190, 30, 30, 255))
        _rect(img, x, 8, x + 3, 12, (210, 170, 60, 255))
    out[sim.SHELLS] = img
    img = np.zeros((10, 44, 4), np.uint8)                           # shotgun lying down
    _rect(img, 0, 3, 30, 6, (70, 70, 76, 255))
    _rect(img, 26, 2, 44, 8, (120, 74, 38, 255))
    _rect(img, 12, 6, 20, 9, (120, 74, 38, 255))
    out[sim.SHOTGUN_ITEM] = img
    return out


def _effect(color, size: int, rng) -> np.ndarray:
    img = np.zeros((size, size, 4), np.uint8)
    for _ in range(6):
        _ellipse(img, rng.uniform(size * 0.3, size * 0.7), rng.uniform(size * 0.3, size * 0.7),
                 rng.uniform(size * 0.15, size * 0.3), rng.uniform(size * 0.15, size * 0.3),
                 tuple(int(min(255, c * rng.uniform(0.7, 1.15))) for c in color) + (255,))
    return img


def _weapon_views() -> dict:
    """First-person weapons: (image, muzzle x, muzzle y) for the pistol and shotgun, and the flash image."""
    pistol = np.zeros((44, 40, 4), np.uint8)
    _rect(pistol, 14, 0, 26, 26, (70, 72, 78, 255))                 # slide seen from behind
    _rect(pistol, 16, 2, 24, 6, (110, 112, 120, 255))
    _rect(pistol, 12, 20, 28, 44, (52, 50, 54, 255))                # grip
    _ellipse(pistol, 9, 38, 10, 9, (214, 160, 120, 255))            # hand
    _ellipse(pistol, 31, 38, 10, 9, (200, 148, 110, 255))
    shotgun = np.zeros((52, 64, 4), np.uint8)
    _rect(shotgun, 24, 0, 31, 34, (62, 62, 68, 255))                # two barrels
    _rect(shotgun, 33, 0, 40, 34, (62, 62, 68, 255))
    _rect(shotgun, 26, 1, 29, 3, (20, 20, 20, 255))
    _rect(shotgun, 35, 1, 38, 3, (20, 20, 20, 255))
    _rect(shotgun, 20, 22, 44, 52, (124, 78, 40, 255))              # wooden fore-end and stock
    _rect(shotgun, 22, 24, 42, 27, (150, 98, 54, 255))
    _ellipse(shotgun, 14, 44, 12, 9, (214, 160, 120, 255))
    _ellipse(shotgun, 50, 46, 12, 9, (200, 148, 110, 255))
    flash = np.zeros((26, 30, 4), np.uint8)
    _ellipse(flash, 15, 13, 14, 12, (255, 150, 40, 255))
    _ellipse(flash, 15, 13, 9, 8, (255, 220, 90, 255))
    _ellipse(flash, 15, 13, 4, 4, (255, 255, 230, 255))
    return {sim.PISTOL: (pistol, 20, 0), sim.SHOTGUN: (shotgun, 32, 0), "flash": flash}


def _bar_background() -> np.ndarray:
    rng = np.random.default_rng(3)
    n = _noise(rng, 16, 64)
    tile = np.tile(n, (1, W // 64 + 1))[:BAR_H, :W]
    bar = _rgb((92, 86, 78), 0.6 + 0.3 * tile + 0.08 * (rng.random((BAR_H, W)) - 0.5))
    bar[0] = (150, 142, 130)
    bar[1] = (120, 112, 100)
    bar[-1] = (30, 28, 26)
    return bar.astype(np.uint8)


def _blit(img: np.ndarray, sprite: np.ndarray, x: int, y: int) -> None:
    """Paste an RGBA sprite unscaled with its top-left at (x, y), clipped."""
    h, w = sprite.shape[:2]
    y0, x0 = max(0, y), max(0, x)
    y1, x1 = min(img.shape[0], y + h), min(img.shape[1], x + w)
    if y1 <= y0 or x1 <= x0:
        return
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    np.copyto(img[y0:y1, x0:x1], s[..., :3], where=(s[..., 3:] > 0))


# --- ray casting --------------------------------------------------------------------------------------------
def cast(grid: np.ndarray, px: float, py: float, rdx: np.ndarray, rdy: np.ndarray):
    """DDA through the tile grid for every ray: (perpendicular distance, side 0 = an east/west face / 1 = a
    north/south face, wall texture, texture column u)."""
    n = rdx.shape[0]
    mapx = np.full(n, int(math.floor(px)), np.intp)
    mapy = np.full(n, int(math.floor(py)), np.intp)
    with np.errstate(divide="ignore"):
        ddx = np.where(rdx == 0, 1e30, np.abs(1 / np.where(rdx == 0, 1, rdx)))
        ddy = np.where(rdy == 0, 1e30, np.abs(1 / np.where(rdy == 0, 1, rdy)))
    stepx = np.where(rdx < 0, -1, 1)
    stepy = np.where(rdy < 0, -1, 1)
    sidex = np.where(rdx < 0, (px - mapx) * ddx, (mapx + 1 - px) * ddx)
    sidey = np.where(rdy < 0, (py - mapy) * ddy, (mapy + 1 - py) * ddy)
    side = np.zeros(n, np.intp)
    hit = np.zeros(n, bool)
    hmax, wmax = grid.shape[0] - 1, grid.shape[1] - 1
    for _ in range(grid.shape[0] + grid.shape[1] + 2):
        act = ~hit
        if not act.any():
            break
        mx = act & (sidex < sidey)
        my = act & ~mx
        mapx = np.where(mx, mapx + stepx, mapx)
        sidex = np.where(mx, sidex + ddx, sidex)
        mapy = np.where(my, mapy + stepy, mapy)
        sidey = np.where(my, sidey + ddy, sidey)
        side = np.where(mx, 0, np.where(my, 1, side))
        np.clip(mapx, 0, wmax, out=mapx)
        np.clip(mapy, 0, hmax, out=mapy)
        hit |= grid[mapy, mapx] >= 0
    perp = np.maximum(np.where(side == 0, sidex - ddx, sidey - ddy), 1e-3)
    tex = grid[mapy, mapx]
    wallx = np.where(side == 0, py + perp * rdy, px + perp * rdx)
    wallx -= np.floor(wallx)
    u = np.minimum((wallx * TEX).astype(np.intp), TEX - 1)
    u = np.where(((side == 0) & (rdx > 0)) | ((side == 1) & (rdy < 0)), TEX - 1 - u, u)
    return perp, side, tex, u


def _camera(body) -> tuple[float, float, float]:
    unit = float(1 << sim.TILE_SHIFT)
    return body.x / unit, body.y / unit, body.angle * 2 * math.pi / sim.ANGLES


def _to_view(px, py, dx, dy, plx, ply, sx, sy) -> tuple[float, float]:
    """(sideways offset in view-plane units, depth) of a point; screen position = (1 + offset / depth) / 2."""
    rx, ry = sx - px, sy - py
    inv = 1.0 / (plx * dy - dx * ply)
    return inv * (dy * rx - dx * ry), inv * (-ply * rx + plx * ry)


MONSTER_WIDTH, MONSTER_HEIGHT = 0.6, 0.85        # frame sprites, tiles
ITEM_WIDTH = 0.3


# --- the 320x200 frame -------------------------------------------------------------------------------------------
class Renderer:
    """Draws a game (or anything shaped like one: `player`, `monsters`, `items`, `tic`, `state`, `monsters_left()`,
    such as `sync.View`) on `game_map`; `tex_seed` picks the procedural textures."""

    def __init__(self, game_map: sim.Map, tex_seed: int = 7):
        self.map = game_map
        self.grid = np.array(game_map.walls, np.int16)
        walls, floor, ceil = make_textures(tex_seed)
        self.walls_lit = _lit(walls)               # (LEVELS, 5, 64, 64, 3)
        self.floor_lit = _lit(floor)               # (LEVELS, 64, 64, 3)
        self.ceil_lit = _lit(ceil)
        self.monster_sprites = {(r, f): _monster_sprite(r, f) for r in range(8) for f in (False, True)}
        self.corpse = _corpse(MONSTER_COLOUR)
        self.item_sprites = _items()
        rng = np.random.default_rng(5)
        self.blood = _effect((170, 10, 10), 16, rng)
        self.puff = _effect((150, 150, 140), 14, rng)
        self.weapons = _weapon_views()
        self.bar = _bar_background()
        self.effects: list = []                    # (kind, x, y, tic)
        self.camx = 2 * (np.arange(W) + 0.5) / W - 1
        ys = np.arange(VIEW_H - CY) + 0.5
        self.row_dist = (0.5 * FOCAL_Y) / ys       # floor rows below the horizon: distance (tiles)
        self.row_level = np.clip(LEVELS - 1 - self.row_dist * FADE, 2, LEVELS - 1).astype(np.intp)
        self.rows = np.arange(VIEW_H)[:, None] + 0.5

    def add_events(self, events, tic: int) -> None:
        """Remember hits (blood) and missed shots (puffs) from `game.events` for a few tics."""
        for e in events:
            if e[0] == "hit":
                self.effects.append(("blood", e[3], e[4], tic))
            elif e[0] == "puff":
                self.effects.append(("puff", e[1], e[2], tic))
        self.effects = [f for f in self.effects if tic - f[3] < 10][-64:]

    # --- 3D view ---
    def _view(self, px: float, py: float, ang: float, boost: int) -> tuple[np.ndarray, np.ndarray, tuple]:
        dx, dy = math.cos(ang), math.sin(ang)
        plx, ply = -dy, dx                         # the view plane points to the player's right (90 degrees)
        rdx = dx + plx * self.camx
        rdy = dy + ply * self.camx
        perp, side, tex, u = cast(self.grid, px, py, rdx, rdy)
        line = FOCAL_Y / perp
        top = CY - line / 2
        level = np.clip(LEVELS - 1 - perp * FADE - side * 3 + boost, 1, LEVELS - 1).astype(np.intp)
        v = ((self.rows - top[None, :]) / line[None, :] * TEX).astype(np.intp)
        inside = (v >= 0) & (v < TEX)
        np.clip(v, 0, TEX - 1, out=v)
        wall = self.walls_lit[level[None, :], tex[None, :], v, u[None, :]]
        # floor and ceiling share the world points (eye at half height)
        fx = px + self.row_dist[:, None] * rdx[None, :]
        fy = py + self.row_dist[:, None] * rdy[None, :]
        tu = (fx * TEX).astype(np.intp) & (TEX - 1)
        tv = (fy * TEX).astype(np.intp) & (TEX - 1)
        lv = np.clip(self.row_level + boost, 1, LEVELS - 1)[:, None]
        floor = self.floor_lit[lv, tv, tu]
        ceil = self.ceil_lit[lv, tv, tu][::-1]
        img = np.concatenate([ceil, floor], axis=0)
        np.copyto(img, wall, where=inside[..., None])
        return img, perp, (dx, dy, plx, ply)

    def _sprite(self, img, zbuf, cam, px, py, sx, sy, sprite, width_t, height_t, z_t=0.0, tint=None, boost=0):
        off, ty = _to_view(px, py, *cam, sx, sy)
        if ty < 0.15:
            return
        sxp = FOCAL_X * (1 + off / ty)
        wpx = FOCAL_X * width_t / ty
        hpx = FOCAL_Y * height_t / ty
        bottom = CY + FOCAL_Y * (0.5 - z_t) / ty
        top = bottom - hpx
        x0, x1 = int(math.floor(sxp - wpx / 2)), int(math.ceil(sxp + wpx / 2))
        y0, y1 = int(math.floor(top)), int(math.ceil(bottom))
        cx0, cx1, cy0, cy1 = max(0, x0), min(W, x1), max(0, y0), min(VIEW_H, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        cols = np.arange(cx0, cx1)
        vis = ty < zbuf[cols]
        if not vis.any():
            return
        sh, sw = sprite.shape[:2]
        u = np.clip(((cols + 0.5 - (sxp - wpx / 2)) / wpx * sw).astype(np.intp), 0, sw - 1)
        v = np.clip(((np.arange(cy0, cy1) + 0.5 - top) / hpx * sh).astype(np.intp), 0, sh - 1)
        patch = sprite[v][:, u]
        mask = (patch[..., 3] > 0) & vis[None, :]
        level = min(LEVELS - 1, max(2, LEVELS - 1 - ty * FADE + boost)) / (LEVELS - 1)
        rgb = patch[..., :3].astype(np.float32) * level
        if tint is not None:
            rgb = rgb * (1 - tint[1]) + np.array(tint[0], np.float32) * tint[1] * level
        np.copyto(img[cy0:cy1, cx0:cx1], rgb.astype(np.uint8), where=mask[..., None])

    # --- the frame ---
    def frame(self, game: sim.Game) -> np.ndarray:
        """An (200, 320, 3) uint8 frame of what the player sees (90 degree view), with the status bar."""
        me = game.player
        unit = float(1 << sim.TILE_SHIFT)
        px, py, ang = _camera(me)
        boost = 4 if me.flash else 0
        view, zbuf, cam = self._view(px, py, ang, boost)
        sprites = []
        for it in game.items:
            if not it.timer:
                spr = self.item_sprites[it.kind]
                wt = 0.5 if it.kind == sim.SHOTGUN_ITEM else ITEM_WIDTH
                sprites.append((it.x / unit, it.y / unit, spr, wt, wt * spr.shape[0] / spr.shape[1] * 1.2, 0.0,
                                None))
        for m in game.monsters:
            mx, my = m.x / unit, m.y / unit
            if m.dead:
                sprites.append((mx, my, self.corpse, 0.75, 0.2, 0.0, None))
                continue
            facing = m.angle * 2 * math.pi / sim.ANGLES
            to_me = math.atan2(py - my, px - mx)
            rot = int(round(((to_me - facing) % (2 * math.pi)) / (math.pi / 4))) % 8
            spr = self.monster_sprites[(rot, bool(m.windup or m.flash))]
            tint = ((255, 0, 0), min(0.6, m.hurt / 10)) if m.hurt else None
            sprites.append((mx, my, spr, MONSTER_WIDTH, MONSTER_HEIGHT, 0.0, tint))
        for kind, x, y, born in self.effects:
            age = game.tic - born
            if age < 0 or age >= 10:
                continue
            size = (0.18 + 0.03 * age) if kind == "blood" else (0.12 + 0.04 * age)
            sprites.append((x / unit, y / unit, self.blood if kind == "blood" else self.puff, size, size * 1.2,
                            0.42 + (0.02 * age if kind == "puff" else -0.03 * age), None))
        sprites.sort(key=lambda s: -((s[0] - px) ** 2 + (s[1] - py) ** 2))
        for sx, sy, spr, wt, ht, z, tint in sprites:
            self._sprite(view, zbuf, cam, px, py, sx, sy, spr, wt, ht, z, tint, boost)
        if not me.dead:
            self._weapon(view, game, me)
            view[CY, W // 2 - 3:W // 2 - 1] = (255, 255, 255)
            view[CY, W // 2 + 2:W // 2 + 4] = (255, 255, 255)
            view[CY - 3:CY - 1, W // 2] = (255, 255, 255)
            view[CY + 2:CY + 4, W // 2] = (255, 255, 255)
        if me.hurt or me.dead:
            a = 0.55 if me.dead else min(0.55, me.hurt / 40)
            view[:] = (view * (1 - a) + np.array((200, 0, 0)) * a).astype(np.uint8)
        elif me.bonus:
            view[:] = (view * 0.8 + np.array((255, 220, 80)) * 0.2).astype(np.uint8)
        out = np.empty((H, W, 3), np.uint8)
        out[:VIEW_H] = view
        out[VIEW_H:] = self.bar
        self._messages(out, game)
        self._status_bar(out, game, me)
        return out

    def _weapon(self, view, game, me) -> None:
        img, mx, my = self.weapons[me.weapon]
        speed = math.hypot(me.momx, me.momy) / sim.FRACUNIT
        k = min(1.0, speed / 6)
        bx = int(round(math.sin(game.tic * 0.18) * 6 * k))
        by = int(round(abs(math.cos(game.tic * 0.18)) * 4 * k))
        recoil = 4 if me.flash else 0
        x = W // 2 - img.shape[1] // 2 + bx
        y = VIEW_H - img.shape[0] + 2 + by + recoil
        if me.flash:
            fl = self.weapons["flash"]
            _blit(view, fl, x + mx - fl.shape[1] // 2, y + my - fl.shape[0] + 6)
        _blit(view, img, x, y)

    def _messages(self, out, game) -> None:
        lines = {sim.WON: ["YOU WIN!", "ALL MONSTERS DEAD"], sim.LOST: ["YOU DIED"]}.get(game.state, [])
        y = 40
        for s in lines:
            draw_text(out, (W - text_width(s, 2)) // 2, y, s, (255, 230, 120), 2)
            y += 14

    def _status_bar(self, out, game, me) -> None:
        y = VIEW_H + 4
        red = (220, 40, 30)
        grey = (190, 182, 168)
        ammo = me.bullets if me.weapon == sim.PISTOL else me.shells
        draw_text(out, 4, y + 18, "AMMO", grey)
        draw_text(out, 4, y, f"{ammo:3d}", red, 3)
        draw_text(out, 50, y + 18, "HEALTH", grey)
        draw_text(out, 46, y, f"{me.health:3d}%", red, 3)
        draw_text(out, 100, y + 2, "ARMS", grey)
        for i, name in enumerate(("1", "2")):
            have = me.weapons >> i & 1
            col = (255, 230, 120) if me.weapon == i else ((200, 200, 200) if have else (90, 86, 80))
            draw_text(out, 100 + i * 8, y + 10, name, col, 1)
        draw_text(out, 100, y + 18, sim.WEAPON_NAMES[me.weapon].upper()[:7], grey)
        draw_text(out, 140, y + 18, "KILLS", grey)
        draw_text(out, 136, y, f"{me.kills}/{len(game.monsters)}", red, 3)
        secs = game.tic // sim.TICRATE
        draw_text(out, 230, y, f"LEFT {game.monsters_left()}", grey)
        draw_text(out, 230, y + 8, f"TIME {secs // 60}:{secs % 60:02d}", grey)
        draw_text(out, 230, y + 16, sim.STATE_NAMES[game.state].upper(), grey)
