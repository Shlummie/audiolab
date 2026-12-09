---
version: 1
slug: "audiolab-live-window-py"
primary_target: "audiolab/live_window.py"
related_targets: ["audiolab/recording_window.py","audiolab/widgets.py","audiolab/theme.py"]
---

## Scope
Audio Lab's live window (`audiolab/live_window.py` and the components it builds), Operate mode, desktop (Qt). The recording window inherits the same shell. User: new to audio; main jobs are watching live sound and using the tools; guided experiments, recordings and the room monitor are occasional.

## Direction contract
THESIS: The picture is the instrument and one right-hand inspector is the only control surface; it becomes whatever you are working on. Refuses the category default of a toolbar full of equal buttons plus a tab stack of settings paragraphs.
OWN-WORLD: The incumbent dark Fusion world unchanged: #1b1d22 ground, #23262d panels, #16181c fields, #363a44 hairlines, #e7e8ea text, #9aa1ab muted, one blue accent #4fa3ff/#2f6fd6 for primary and selection, red only for Record, green/amber/red for state; Friture CMRmap picture; Segoe UI 10 pt; 6-8 px radii; painted glyph icons.
STORY: The user sees sound at once, reads the strongest tone without hunting, opens a tool in one click from the inspector's list, sees it running in the readout, and finds settings by clicking the part of the picture they want to change. Nothing on screen needs a paragraph to be understood.
FIRST VIEWPORT: Toolbar of three actions (Pause, Record, Save last N s) plus a More menu; mic name and level meter at the right. Left about three quarters: spectrogram, colour bar and spectrum, with the tone readout on a translucent plate in the picture's top-left corner and status chips beside it. Right 340 px inspector: segmented Tools / View / Mic; Tools shows the tool list (Play a tone, Sweep, CPU load, Spoof generator, Stripes, Gain finder, Room map) and, at the bottom, Guided experiments. Picking a tool replaces the list with that tool, under a back breadcrumb; its primary button is full width.
FORM: Inspector, position 5 on the ordered list of seven structures, dealt by the roll; seed:cb4eb54fc0bfdca9. Signature move: clicking the colour bar or the frequency ruler opens the inspector at those settings.
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance

## Constraints
Every feature, shortcut, settings key and saved file keeps working; checks in `checks\` are updated where they reach moved widgets. No paragraphs: one-line labels, details in tooltips. Window must fit 1280 x 720.

## Unresolved
Room monitor moves to its own window (tables need width); Learn lives as an inspector page opened by Help (F1).
