# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

(The tool only knows web/ios/android. The app is a Windows desktop app in Qt/PySide6 + pyqtgraph with its own
dark design language, closest to `web`; there is no browser or HTML. The same engine also ships as a command
line and an MCP server for AI agents; this record covers the desktop app's interface.)

One person on their own Windows PC, new to audio, curious about what their room, voice and PC sound like.
Confirmed main jobs (2026-11-04): **watching live sound** (point the mic at something, read the spectrogram and
the strongest tone) and **using the tools** (play a tone, sweep, CPU load, spoof generator, gain finder, room
map). Guided experiments, opened recordings and the room monitor are used less; the user suggested experiments
"should probably be hidden".

## Product Purpose

See sound: a live spectrogram and spectrum of the microphone, with tools that make sound (tones, sweeps, CPU
load, spoofed shapes) so the user can see cause and effect. Success: the user understands what they are
looking at and gets to a tool in one or two clicks without reading paragraphs.

## Positioning

A hobbyist's sound lab, not a pro analyser: Friture-grade picture (same FFT, palette, PSD units) plus
plain-English readouts, side-channel experiments (screen leak, coil whine, power-supply transmitter) and an
always-on room monitor, all from one window on one PC.

## Operating Context

- Runs full-time on the user's desktop while they do other things; three monitors; the mic is a Samson G-Track
  Pro at 48 kHz. Sessions are long and casual: glance, point the mic, try a tool, glance again.
- Sound is audible: tools play through the speakers; keep levels low.
- Data stays on the PC (`recordings\`, `pictures\`, `settings.ini`).

## Capabilities and Constraints

- Features and defaults are listed in FEATURES.md and must keep working; settings keys, saved files, keyboard
  shortcuts and CLI/MCP behaviour are stable contracts.
- The picture's analysis, colours and ranges are fixed by the engine; the interface may change how they are
  reached, not what they mean.
- Checks in `checks\` drive the window offscreen and read some UI text and widgets; a redesign updates them.

## Brand Commitments

- Keep the existing look: dark theme (`audiolab/theme.py`), Friture's spectrogram colours, the app icon.
  Confirmed 2026-11-04: "restructure, keep the look".
- British spelling, plain English, no jargon without a hover explanation.

## Product Principles

1. The picture is the product: everything else is smaller, quieter and out of its way.
2. One obvious main action per area; rare actions live one click away, not on screen.
3. Controls explain themselves; text is a tooltip or a short label, never a paragraph.
4. Tools first, guided experiments second.
