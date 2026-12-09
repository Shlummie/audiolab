"""A single-player Doom-style game for the sound screen: you against slow monsters, steered by 8 buttons.

- `sim`: the deterministic game (integer / fixed-point only, 40 tics a second): monsters, auto-aim, win / lose, the
  2-byte `Input`, maps as text or bytes (`Map.to_bytes` / `Map.from_bytes`) and `generate_map(seed)`.
- `session`: `Controls(forward, strafe, turn, fire, next_weapon)` (with `Controls.from_buttons` for the 8 buttons a
  controller app sends as sound) and `Session` (runs and restarts the game).
- `render`: the 320x200 numpy raycaster frame (with its status bar) of a game or of the client's `sync.View`.
- `sync`: the game over a one-way lossy link: `world_bytes` / `client_from_world` once, `Snapshotter` packets
  (keyframes and deltas) 20 times a second, and `ClientGame` (applies packets, predicts the player from the heard
  controls, interpolates the monsters, draws the frame).

The game makes no sound (the speakers carry the link). Original procedural art only; no id Software assets.
No Qt here.
"""
