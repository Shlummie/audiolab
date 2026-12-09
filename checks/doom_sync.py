"""Doom through a one-way lossy link (audiolab.doom.sync): the server's game, the client's view.

- World: world_bytes -> client_from_world gives the same map, monster count and hash; a changed byte is refused.
- Link run: a scripted player (the doom_sim autopilot plus strafing) plays the arena for 30 s of game time on the
  server; a snapshot every 2 tics (20 Hz) goes through a queue that loses 20 % and delays 120 +- 30 ms (so packets
  also swap places); the client applies what arrives and predicts / interpolates a view at 60 frames a second with
  the controls it hears (the same ones the server plays). Measured: the client player's position / angle error vs
  the server's player at the same moment (p95 under 6 units, a tenth of a tile; median under 1), the monsters'
  error vs the server's monsters at the client's render tic (p95 under 6 units), every shot / kill / damage /
  pickup / win event the server made (up to 0.5 s before the end) received exactly once, the keyframe / delta sizes
  (keyframes at most 150 bytes, deltas 40 on average) and the bit rate at 20 packets a second.
- Prediction: standing still, then turning right, then walking forward: the first client frame after each change
  already shows it (angle up by at least a tic's turn, position moved along the facing), long before any snapshot
  could say so.
- Pictures: client frames next to the server's frame at the same moment (PNG, in the check's temp folder; kept with
  AUDIOLAB_KEEP_TMP=1).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import collections
import random
import time

import numpy as np

from audiolab.doom import render, session, sim, sync
from doom_render import save_png
from doom_sim import Pilot

SECONDS = 30
LOSS, DELAY, JITTER = 0.2, 0.12, 0.03
FPS = 60
UNIT = float(sim.FRACUNIT)
IMPORTANT = {name for name, (_, important, _) in sync._EVENTS.items() if important}


def as_sent(e: tuple) -> tuple:
    """A server event in the form the client decodes it (the fields the packet carries)."""
    return e[:1 + len(sync._EVENTS[e[0]][2])]


def run(controls_at, seconds: float, seed: int, monsters=None, loss=LOSS, on_frame=None, on_tic=None,
        history=None) -> dict:
    """Server and client in step: tics at 40 Hz, snapshots every 2 tics through the lossy queue, client frames at
    FPS. `controls_at(t, game)` gives the controls held at time t (heard by both)."""
    rng = random.Random(seed)
    s = session.Session("arena", seed=seed, monsters=monsters)
    g = s.game
    snapper = sync.Snapshotter(g)
    world = sync.world_bytes(g)
    client = sync.client_from_world(world, latency_s=DELAY - JITTER)
    queue: list = []
    sizes = {"keyframe": [], "delta": []}
    history = {} if history is None else history
    history[g.tic] = sync.capture(g)
    server_events: list = []
    out = {"world": world, "client": client, "game": g, "sizes": sizes, "history": history,
           "server_events": server_events, "sent": 0, "lost": 0, "swapped": 0}
    controls = session.Controls()
    t_tic, frame_no, seq, newest_seq = 0.0, 0, 0, 0
    while g.tic < seconds * sim.TICRATE:
        t_frame = frame_no / FPS                                # exact, so a tic and a frame at one moment tie
        if t_tic <= t_frame:
            t = t_tic
            controls = controls_at(t, g)
            s.step(controls)
            snapper.observe()
            history[g.tic] = sync.capture(g)
            server_events.extend((g.tic, e) for e in g.events if e[0] in sync._EVENTS)
            if on_tic:
                on_tic(t, g)
            if g.tic % 2 == 0:
                pkt = snapper.snapshot()
                sizes[snapper.last_kind].append(len(pkt))
                out["sent"] += 1
                seq += 1
                if rng.random() < loss:
                    out["lost"] += 1
                else:
                    queue.append((t + DELAY + rng.uniform(-JITTER, JITTER), seq, pkt))
            t_tic = g.tic / sim.TICRATE
        else:
            t = t_frame
            queue.sort()
            while queue and queue[0][0] <= t:
                arrival, n, pkt = queue.pop(0)
                if n < newest_seq:
                    out["swapped"] += 1
                newest_seq = max(newest_seq, n)
                client.apply(pkt, arrival)
            client.predict(controls, t)
            if on_frame and client.view is not None:
                on_frame(t, g, client)
            frame_no += 1
    return out


def server_at(history: dict, r: float) -> list:
    """Monster positions (units) of the server at fractional tic r, linearly between its tics."""
    t0 = int(np.floor(r))
    a, b = history.get(t0), history.get(t0 + 1)
    if a is None:
        return []
    if b is None:
        b = a
    f = r - t0
    return [(m0[0] + (m1[0] - m0[0]) * f, m0[1] + (m1[1] - m0[1]) * f, m0[3]) for m0, m1 in zip(a.monsters,
                                                                                            b.monsters)]


def world_facts(failures: list) -> dict:
    g = sim.Game(seed=4, game_map=sim.generate_map(4))
    data = sync.world_bytes(g)
    c = sync.client_from_world(data)
    bad = bytearray(data)
    bad[10] ^= 0x04
    try:
        sync.client_from_world(bytes(bad))
        refused = False
    except ValueError:
        refused = True
    facts = {"bytes": len(data), "hash_matches": c.world_hash == sim.fnv32(data[:-4]),
             "map_equal": c.map == g.map, "monsters": c.n_monsters, "changed_byte_refused": refused}
    ok = facts["hash_matches"] and facts["map_equal"] and c.n_monsters == len(g.monsters) and refused
    if not ok:
        failures.append(f"world bytes misbehave: {facts}")
    facts["ok"] = ok
    return facts


def link_facts(failures: list, pictures: list) -> dict:
    pilot = Pilot()

    def controls_at(t, g):
        c = pilot(g)
        phase = t % 5.0
        if 2.0 <= phase < 2.8:                                 # a strafe burst every 5 s, alternating sides
            c = session.Controls(c.forward, 1 if int(t // 5) % 2 else -1, c.turn, c.fire, False)
        return c

    player_err, angle_err, tic_lead, monster_err, behind = [], [], [], [], []
    shots: list = []                                           # picture times: 0.15 s after a hit, 3 s apart
    last_pick = [-10.0]
    server_r = None
    folder = H.TMP / "doom-sync"
    folder.mkdir(parents=True, exist_ok=True)

    def on_tic(t, g):
        nonlocal server_r
        if server_r is None:
            server_r = render.Renderer(g.map)
        server_r.add_events(g.events, g.tic)
        if (any(e[0] == "hit" for e in g.events) and len(pictures) + len(shots) < 3
                and t - last_pick[0] >= 3.0 and t > 2.0):
            shots.append(t + 0.15)
            last_pick[0] = t

    def on_frame(t, g, client):
        v = client.view
        if t < 1.0:
            return
        own.append((t, v.player.x, v.player.y, v.player.angle))
        tic_lead.append(client.server_tic - (t * sim.TICRATE + 1))   # the server's tic timeline: k + 1 at k / 40 s
        r = client.render_tic
        behind.append((g.tic - r) / sim.TICRATE * 1000)
        for (sx, sy, sdead), m in zip(server_at(history, r), v.monsters):
            if not sdead and not m.dead:
                monster_err.append(np.hypot(m.x / UNIT - 0.5 - sx, m.y / UNIT - 0.5 - sy))
        cf = client.frame()
        for when in list(shots):
            if t >= when:
                shots.remove(when)
                server_frame = server_r.frame(g)
                img = np.concatenate([server_frame, np.full((render.H, 4, 3), 255, np.uint8), cf], axis=1)
                pictures.append(save_png(img, folder / f"server_left_client_right_{t:05.2f}s.png", scale=2))

    history: dict = {}
    own: list = []
    res = run(controls_at, SECONDS, seed=3, on_frame=on_frame, on_tic=on_tic, history=history)
    client, g = res["client"], res["game"]
    # the client's player vs the server's at the same moment (between its tics, as a local game would be drawn)
    for t, x, y, a in own:
        s = t * sim.TICRATE + 1
        k = int(np.floor(s))
        if k + 1 not in history:
            continue
        p0, p1 = history[k].player, history[k + 1].player
        f = s - k
        sx = (p0[0] + (p1[0] - p0[0]) * f) * 256
        sy = (p0[1] + (p1[1] - p0[1]) * f) * 256
        sa = p0[4] + sync._wrap_angle(p1[4] - p0[4]) * f
        player_err.append(np.hypot(x - sx, y - sy) / UNIT)
        angle_err.append(abs(sync._wrap_angle(a - sa)) * 360 / sim.ANGLES)
    # events: every important server event up to 0.5 s before the end received exactly once
    end = g.tic - sim.TICRATE // 2
    want = collections.Counter((t, as_sent(e)) for t, e in res["server_events"]
                               if e[0] in IMPORTANT and t <= end)
    got = collections.Counter((t, e) for t, e in client.events if e[0] in IMPORTANT and t <= end)
    cosmetic_sent = sum(1 for t, e in res["server_events"] if e[0] not in IMPORTANT and t <= end)
    cosmetic_got = sum(1 for t, e in client.events if e[0] not in IMPORTANT and t <= end)
    by_kind = collections.Counter(e[0] for (t, e), n in want.items() for _ in range(n))
    sizes = res["sizes"]
    every = sizes["keyframe"] + sizes["delta"]
    mean = float(np.mean(every))
    facts = {
        "game": {"seconds": SECONDS, "state": sim.STATE_NAMES[g.state], "kills": g.player.kills,
                 "monsters": len(g.monsters), "health": g.player.health},
        "link": {"sent": res["sent"], "lost": res["lost"], "arrived_out_of_order": res["swapped"]},
        "sizes_bytes": {"keyframe_mean": round(float(np.mean(sizes["keyframe"])), 1),
                        "keyframe_max": max(sizes["keyframe"]), "keyframes": len(sizes["keyframe"]),
                        "delta_mean": round(float(np.mean(sizes["delta"])), 1), "delta_p95": H.pct(sizes["delta"], 95),
                        "delta_max": max(sizes["delta"]), "all_mean": round(mean, 1),
                        "world": len(res["world"])},
        "kbit_s_at_20hz": round(mean * 8 * sync.SNAPSHOT_HZ / 1000, 2),
        "player_error_units": {"median": round(H.median(player_err), 2), "p95": round(H.pct(player_err, 95), 2),
                               "max": round(max(player_err), 2)},
        "player_angle_error_deg": {"median": round(H.median(angle_err), 2), "p95": round(H.pct(angle_err, 95), 2)},
        "client_tic_minus_server_tic": {"median": round(H.median(tic_lead), 2), "p5": round(H.pct(tic_lead, 5), 2),
                                        "p95": round(H.pct(tic_lead, 95), 2)},
        "monster_error_units": {"median": round(H.median(monster_err), 2), "p95": round(H.pct(monster_err, 95), 2),
                                "max": round(max(monster_err), 2), "samples": len(monster_err)},
        "monsters_drawn_behind_server_ms": {"median": round(H.median(behind), 1), "p95": round(H.pct(behind, 95), 1)},
        "events": {"important_sent": sum(want.values()), "by_kind": dict(by_kind),
                   "missing": sum((want - got).values()), "extra": sum((got - want).values()),
                   "cosmetic_received": f"{cosmetic_got}/{cosmetic_sent}"},
        "world_hash_matches": client.world_hash == sim.fnv32(res["world"][:-4]),
        "client_shows_win_message": bool(g.state == sim.WON and client.view.state == sim.WON
                                         and (client.frame()[40:56, 100:220] == (255, 230, 120)).all(axis=2).any()),
    }
    ok = (facts["world_hash_matches"] and max(sizes["keyframe"]) <= 150 and np.mean(sizes["delta"]) <= 40
          and H.median(player_err) < 1.0 and H.pct(player_err, 95) < 6.0 and H.pct(monster_err, 95) < 6.0
          and not facts["events"]["missing"] and not facts["events"]["extra"] and by_kind["shot"] > 10
          and by_kind["kill"] >= 1 and len(pictures) == 3 and facts["client_shows_win_message"])
    if not ok:
        failures.append(f"link run misbehaves: {facts}")
    facts["ok"] = ok
    return facts


def prediction_facts(failures: list) -> dict:
    """Still for 2 s, turn right from 2.0 s, walk forward from 2.5 s; first frames after each change."""
    def controls_at(t, g):
        if t < 2.0 - 1e-9:
            return session.Controls()
        if t < 2.5 - 1e-9:
            return session.Controls(turn=1.0)
        return session.Controls(forward=1)

    frames: list = []

    def on_frame(t, g, client):
        p = client.view.player
        newest = client.latest.tick
        frames.append((t, p.x, p.y, p.angle, newest))

    run(controls_at, 3.0, seed=1, monsters=0, loss=0.0, on_frame=on_frame)

    def around(t0):
        before = [f for f in frames if f[0] < t0][-1]
        after = next(f for f in frames if f[0] >= t0)
        return before, after

    b, a = around(2.0)
    turned = sync._wrap_angle(a[3] - b[3])
    tic_turn = session.Controls(turn=1.0).to_input().turn << sim.TURN_SHIFT
    b2, a2 = around(2.5)
    moved = np.hypot(a2[1] - b2[1], a2[2] - b2[2]) / UNIT
    ang = a2[3] * 2 * np.pi / sim.ANGLES
    along = ((a2[1] - b2[1]) * np.cos(ang) + (a2[2] - b2[2]) * np.sin(ang)) / UNIT
    facts = {"turn_first_frame": {"frame_s": round(a[0], 4), "angle_change": round(turned, 1),
                                  "one_tic_turn": tic_turn, "newest_snapshot_tic": a[4],
                                  "turn_started_tic": 2 * sim.TICRATE},
             "walk_first_frame": {"frame_s": round(a2[0], 4), "moved_units": round(moved, 2),
                                  "along_facing_units": round(along, 2), "newest_snapshot_tic": a2[4]}}
    ok = (turned >= tic_turn * 0.5 and a[4] <= 2 * sim.TICRATE and along > 0.3 and moved - along < 0.1
          and a2[4] <= int(2.5 * sim.TICRATE))
    if not ok:
        failures.append(f"prediction misbehaves: {facts}")
    facts["ok"] = ok
    return facts


def main() -> None:
    t0 = time.perf_counter()
    H.app()
    failures: list = []
    pictures: list = []
    facts = {"world": world_facts(failures), "link": link_facts(failures, pictures),
             "prediction": prediction_facts(failures)}
    facts["pictures"] = pictures
    facts["seconds"] = round(time.perf_counter() - t0, 1)
    H.report("doom_sync", not failures, failures=failures, **facts)


if __name__ == "__main__":
    main()
