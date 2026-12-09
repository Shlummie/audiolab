"""Doom-style pictures (audiolab.doom.render): the 320x200 frame.

- Frame: (200, 320, 3) uint8; a monster ahead puts its colour in the middle of the view and none when it is behind a
  wall; one to the right is drawn in the right half; the status bar is drawn; a won game shows its message.
- Speed: frames while an autopilot plays (frame fps must be 35 or more on this core).
- Pictures: a few frames saved as PNGs in the check's temp folder (kept with AUDIOLAB_KEEP_TMP=1; `pictures` lists
  the paths).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import time

import numpy as np
from PySide6.QtGui import QImage

from audiolab.doom import render, session, sim
from doom_sim import Pilot, bare_game, centre


def monster_columns(r: render.Renderer, game: sim.Game) -> np.ndarray:
    """Per frame column, how many view pixels the game's monsters change (frame with them vs without)."""
    with_them = r.frame(game)[:render.VIEW_H]
    kept, game.monsters = game.monsters, []
    without = r.frame(game)[:render.VIEW_H]
    game.monsters = kept
    return (with_them != without).any(axis=2).sum(axis=0)


def save_png(img: np.ndarray, path: Path, scale: int = 3) -> str:
    big = np.ascontiguousarray(np.repeat(np.repeat(img, scale, 0), scale, 1))
    q = QImage(big.data, big.shape[1], big.shape[0], big.shape[1] * 3, QImage.Format_RGB888)
    if not q.save(str(path)):
        raise OSError(f"couldn't save {path}")
    return str(path)


def frame_facts(failures: list, pictures: list) -> dict:
    facts = {}
    ahead = bare_game([(13, 8)])
    r = render.Renderer(ahead.map)
    f = r.frame(ahead)
    cols = monster_columns(r, ahead)
    facts["shape"], facts["dtype"] = list(f.shape), str(f.dtype)
    facts["monster_pixels_middle_vs_rest"] = [int(cols[130:190].sum()), int(cols.sum() - cols[130:190].sum())]
    right = bare_game([(13, 9)])
    rc = monster_columns(r, right)
    facts["monster_pixels_right_half_vs_left"] = [int(rc[160:].sum()), int(rc[:160].sum())]
    hidden = bare_game([(5, 5)])
    hidden.player.x, hidden.player.y = centre(5, 9)
    hidden.player.angle = 3 * sim.ANG90
    facts["hidden_monster_pixels"] = int(monster_columns(r, hidden).sum())
    bar_rows = f[render.VIEW_H:]
    ok = (f.shape == (200, 320, 3) and f.dtype == np.uint8 and facts["monster_pixels_middle_vs_rest"][0] > 150
          and facts["monster_pixels_middle_vs_rest"][1] == 0
          and facts["monster_pixels_right_half_vs_left"][0] > 100 and facts["monster_pixels_right_half_vs_left"][1] == 0
          and facts["hidden_monster_pixels"] == 0 and bar_rows.std() > 10)
    folder = H.TMP / "doom-pictures"
    folder.mkdir(parents=True, exist_ok=True)
    # pictures: monster ahead winding up, a corridor view, a fight in progress, the won screen
    ahead.monsters[0].windup = 6
    shots = [("monster_ahead", ahead)]
    corridor = bare_game()
    corridor.player.x, corridor.player.y = centre(3, 9)
    corridor.player.angle = sim.ANG90
    shots.append(("corridor_south", corridor))
    s = session.Session("random", seed=4)
    pilot = Pilot()
    rr = render.Renderer(s.game.map)
    fight = None
    while s.game.tic < 40 * 90 and s.state == "playing":
        s.step(pilot(s.game))
        rr.add_events(s.game.events, s.game.tic)
        if fight is None and any(e[0] == "hit" for e in s.game.events):
            fight = s.game.tic
        if fight is not None and s.game.tic == fight + 3:
            pictures.append(save_png(rr.frame(s.game), folder / "fight_random_map.png"))
    facts["won_after_s"] = round(s.game.tic / sim.TICRATE, 1)
    shots.append(("won", s.game))
    for name, game in shots:
        rend = rr if game is s.game else r
        pictures.append(save_png(rend.frame(game), folder / f"{name}.png"))
    won_text = s.state == "won" and (rr.frame(s.game)[40:56, 100:220] == (255, 230, 120)).all(axis=2).any()
    facts["won_message_drawn"] = bool(won_text)
    ok = ok and won_text
    if not ok:
        failures.append(f"frame misbehaves: {facts}")
    facts["ok"] = ok
    return facts


def speed(failures: list) -> dict:
    s = session.Session("arena", seed=7)
    pilot = Pilot()
    r = render.Renderer(s.game.map)
    times_f = []
    for i in range(300):
        s.step(pilot(s.game))
        r.add_events(s.game.events, s.game.tic)
        t = time.perf_counter()
        r.frame(s.game)
        times_f.append(time.perf_counter() - t)
    fps = 1 / float(np.median(times_f))
    facts = {"frame_fps_median": round(fps, 1), "frame_ms_p95": round(1000 * float(np.percentile(times_f, 95)), 2)}
    if fps < 35:
        failures.append(f"frames at {fps:.0f} fps (< 35)")
    return facts


def main() -> None:
    t0 = time.perf_counter()
    H.app()
    failures: list = []
    pictures: list = []
    facts = {"frame": frame_facts(failures, pictures), "speed": speed(failures)}
    facts["pictures"] = pictures
    facts["seconds"] = round(time.perf_counter() - t0, 1)
    H.report("doom_render", not failures, failures=failures, **facts)


if __name__ == "__main__":
    main()
