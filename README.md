# Audio Lab

See sound. Audio Lab listens to your microphone and draws it live: a **spectrogram** (every pitch over time)
and a **spectrum** (how loud each pitch is right now). Guided experiments cover whistling, hum, speaker range,
a screen side-channel ("zebra stripes"), PC coil whine, fan speed, Doppler sonar and spoofing (made-up sounds
that look like typing, a plane flying over, a picture, text or your own room). It is a native Windows app
(Qt); the same engine is available to AI agents as a command line and an MCP server.

## Start

Double-click **Audio Lab** in this folder (the same shortcut is in `files\60_tools\launchers`). It starts
listening to the Windows default microphone at once. Open **Guided experiments** at the bottom of the Tools page
on the right, pick an experiment, read its card and press **Start**.

| Where | What it does |
| --- | --- |
| Toolbar | **Pause** (Space) freezes the picture · **Record** (R; reads **Stop recording** while it records) · **Save last 20 s** (Ctrl+S) keeps the seconds on screen · **More** |
| More menu | **Marker** (M) · **Set baseline** (B) freezes the last 5 s for the *Changes* colours · **Name sounds** (N; **Stop naming sounds** while on) · **Pause monitor** · **Room monitor…** · **Open recording…** (Ctrl+O) opens a recording or a video · **Save picture** (P) · **Learn** (F1) |
| Top right | Microphone name (click it for the Mic page), level meter (CLIP = too loud) and the headroom readout when it is on (see Gain finder) |
| Right, *Tools* | **Play a tone**, **Play a sweep**, **Keep the CPU busy** (below normal or normal priority), **Spoof generator**, **Stripes on a screen**, **Gain finder…** and **Room map…** (open their windows); a tool that is running lights up. **Guided experiments** (at the bottom): pick one and read its card. **Start** runs it; **Apply view** only switches to its view (with Undo); *Apply view when picking* (off) switches as soon as you pick |
| Right, *View* | **Look** (*Friture look*, the default, or *Lab look*), then folding sections: *Colours* (Absolute, Tones, Changes or Unusual, each with its own remembered range, **Fit colours**, Reset, *Auto range*, and *Set baseline* / *Compare with* for Changes), *Frequency range* (Preset Voice / Music / Everything / High, from/to, Log / Mel / Even spacing), *Time* (seconds shown), *Analysis* (Standard / Detail / Custom), *Display* (palette, level units, A-weighting, *Clean*, *Hide insignificant*, *Hover popup*), *Spectrum panel* (latest slice or average, *Average over* N s, peak hold, *Auto-scale*) and *Redraw limit* (30, 60 or 120 fps, plus the screen's own rate when it is above 60 Hz, e.g. 144 or 180 fps). Clicking the colour bar, the frequency ruler or the time ruler opens its section |
| Right, *Mic* | Microphone with **Rescan** (look for microphones again, e.g. after plugging one in), channel, sample rate, shortcuts to the Windows sound settings, the speakers in use, and the Gain section (**Gain finder…**, the last result, *Show headroom readout*) |
| Right, *Chat* | **Secret chat** with people in the same room: messages sent as quiet sound above 18,000 Hz, decoded as they arrive (see below). The segment shows a small blue count when messages came in while another page showed |
| Room monitor window | More → **Room monitor…**: steady sounds, grouped events, quiet and loud hours, rhythms, PC load vs sound, the mains hum log and its tools, *Keep clips* and *Don't save speech* |
| Learn page | More → **Learn** (F1): plain-language notes on the picture, shapes, Hz and dB, the detail trade-off, the four colourings, experiments, sound names, secret chat, keys and mouse |
| Big picture | Spectrogram: time runs left → right with *now* at the right edge; higher pitches sit higher. The title says what the colour means; the colour bar beside it is the scale |
| Narrow graph | Spectrum: the newest slice (bright line) on the same frequency axis, plus the baseline as a faint grey line once one is set. *Average over N s* shows a smoothed average instead. Its level axis is the Absolute colour range and moves on its own only with *Auto-scale* |

**Pointing and zooming**
- Point at anything to read its time, pitch, note and level, in the *hover popup* beside the pointer (like
  Friture's) and in the line under the picture (both say the same thing in the same order).
- **Frequency ruler** (left of the picture): drag to stretch or squeeze the frequency view; the frequency you
  grab follows the pointer and the bottom edge stays put. Scroll on the graphs to zoom, drag the picture to
  move it (right-drag in a recording window), double-click to reset.
- **Time ruler** (under the picture): drag (towards "now" shows more), scroll on it, Ctrl+scroll on the
  picture or press + / − to show 2 s to 5 minutes; double-click it to go back to the look's seconds (10 s
  Friture, 20 s Lab; an experiment's own view: its seconds).
- In a recording's window, drag across the picture to select a stretch (drag a blue edge to adjust it);
  double-click, Esc (after clicking the picture) or Ctrl+A selects the whole recording. Space plays or stops
  the selection, P saves a picture, Ctrl+Shift+O shows the file in its folder. In the Call quality window, P
  saves a picture and Ctrl+Shift+O opens the pictures folder.
- Keys go to the control in focus first: Space or Enter presses a focused button or ticks a checkbox, and a
  focused list or drop-down takes typed letters; the single-key shortcuts (Space, R, M, B, N, P) work when
  the focus is on the picture or nowhere. Tab moves between controls.
- Drop an audio or video file on the window to open it.
- The top frequency you set is kept: a mic with a lower sample rate shows up to its own limit, and a faster
  mic (or the next start) shows your top again. A view that doesn't fit the mic at all (Hand sonar's 19 kHz
  on a 16 kHz headset) switches to the experiment's or Explore's view, and the status bar says so.

**Colours** mean one thing and don't move: each colouring has a fixed range that changes only when you change
it, and is remembered between sessions.

| Colouring | Colour = | Range |
| --- | --- | --- |
| *Absolute* | loudness: the true level of every pitch, in Friture's colours (black, purple, red, orange, yellow, white) | −140 to 0 dB |
| *Tones* | how far above nearby pitches: hiss and rumble go dark, thin steady tones light up | +6 to +40 dB |
| *Changes* | louder (red) or quieter (blue) than a frozen baseline | −20 to +20 dB |
| *Unusual* | how far above the Room monitor's normal for this time of day; at or below normal is black | 0 to 30 dB |

- *Changes*: press **Set baseline** (B) to freeze the last 5 s; until then the picture says "Set a baseline
  first". Experiments record their own baseline. *Compare with: Last N s (rolling)* compares with the last N
  seconds instead, but a loud moment leaves a fake "quieter" shadow after it.
- The colour bar is a ruler: drag it to slide the range, scroll or drag an end to stretch or squeeze it (only
  that end moves), double-click to reset. Ranges stay within −250 to +100 dB, like the range boxes.
- **Fit colours** sets the range once from the last 10 s (about the 1st to 99.9th percentile, rounded out to
  10 dB), then holds it. *Auto range (follows the recent peak)*, off by default and set per colouring, keeps
  the top 5 dB above the loudest moment of the last 10 s; moving the range by hand turns it off.
- *Palette*: Friture-like (default), Inferno or Viridis; saved and command-line pictures use the same one.
- *A-weighting* shows levels roughly as ears hear them (quiet lows), for display only.
- *Clean* smooths the grain where the picture is steady and keeps starts, stops and sweeps sharp. *Hide
  insignificant* fades what isn't clearly above the background's random speckle (in *Changes* it shows as "no
  change", the neutral colour). Untick both for the raw picture.

**Picture**
- **Friture look** (default): drawn the way [Friture](https://friture.org) draws its spectrogram: 20 Hz up to
  half the sample rate on a Mel scale, 4096-sample Hann slices (85 ms at 48 kHz) every quarter slice, each FFT
  bin one row, the last 10 s, Friture's units ("PSD (dB)", −140 to 0) and no DC blocker.
- **Lab look**: 50 Hz–20 kHz, the last 20 s, dB per hertz, with a 10 Hz DC blocker.
- *Spacing*: *Mel* gives the lowest octaves less room, like hearing; *Log* gives every octave the same room;
  *Even* every hertz.
- *Analysis*: *Standard* is Friture's slicing; *Detail* gives every octave its own slice length, from ~300 ms at
  50 Hz down to ~20 ms at 20 kHz, blended so there are no visible edges; *Custom* is Standard with one slice
  length you pick.
- Each pixel is interpolated in a straight line, in dB, between the two nearest rows and slices, with no
  averaging or blur (unless *Clean* is on), so noise keeps its natural grain as in Friture. Recordings too
  long to keep every slice pool neighbouring slices (keeping the loudest) before drawing.
- Audio Lab's code is its own, written to match Friture's picture (Friture is GPL-3.0). The Friture-like
  colour table comes from Friture's own CMRmap control points (BSD), which differ slightly from matplotlib's.

**Strongest tone** is the pitch that stands out most above its surroundings (at least 10 dB, otherwise "No
clear tone"), searched from the lowest frequency shown (never below 40 Hz) up to 20 kHz.

**Sound names (machine learning).** A small neural network (CED-Mini, trained on AudioSet's 2 million YouTube
clips) names what it recognises among 527 kinds of sound (speech, typing, whistling, a fan, mains hum, a sine
wave…) with how sure it is: 50% or more is a confident call, and related names such as *Typing* and *Computer
keyboard* often come together. **Name sounds** (N, in More; off at first, remembered) shows what it hears in the
newest 2 s, every second, at the right of the readout. An opened recording lists everything it recognises and
when on its Sounds page, and marks the likeliest along the top of its picture (untick *Show on the picture* to
hide them). It hears 0–8 kHz only, so it can't name coil whine or stripe tones above that, and sound below about
−60 dBFS reads as *Silence*. The model (11 MB) downloads once from Hugging Face into `models\`, then runs on this
PC. It downloads only when you ask: **Name sounds**, **Download and name sounds** on a recording's Sounds page,
or `--sounds` on the command line; opening a recording never starts it.

**Secret chat** (Inspector → **Chat**). Type a message (up to 64 bytes) and press **Send** (Enter): it plays as
quiet chirps between 18,000 and 20,000 Hz, which most adults can't hear (pets and young people can, so keep the
*Level* low; −30 dB is the default). Everyone in the room running Audio Lab sees it in their chat log, decoded
from their mic. The band is split into *Lanes* (2, 4 or 8) so several people can send at once, each on *My
lane*; everyone picks the same number of lanes so messages don't overlap, but messages on any number of lanes
are decoded. Name lanes from **Name lanes…** at the end of the *My lane* list (or double-click a sender's
name). *Mode* **Far** (the default) is slower but is still decoded when the sound arrives much quieter;
**Fast** sends quicker. While a message is on air, **Send** becomes **Stop** (Esc stops it too). Your own
messages say "Heard back" with how many dB there were to spare when your mic decoded them, a handy range test;
one not heard back offers **Send again in Far**. Others' messages note only when they were weak. *Listen for
messages* (on) decodes every lane while the app listens. It needs a mic and speakers at 44,100 Hz or more. The
command line and AI agents can send, listen and decode too (`chat` below).

**Doom through sound** (`audiolab doom`). A small first-person shooter split in two halves that share nothing
but sound. One half runs the game; it sends the level once and then 20 small updates a second (where you are,
where every monster is, shots, health, ammo) through a sound modem on your speakers, a quiet hiss between 1,400
and 14,800 Hz. The other half listens with the mic, rebuilds the game from what it hears and draws it in the
window as a normal first-person view. No colours or pictures travel: the level says which of five wall textures
each wall uses, and the screen side paints the textures, monsters and status bar itself, as Doom does from its
files on disk. You play it with sound too: a controller app plays one steady tone per held button, forward 450 Hz,
back 550, turn left 650, turn right 750, strafe left 850, strafe right 950, fire 1050 and next weapon 1150
(several at once are fine; `audiolab\controltones.py` has the full spec for writing one). Your own moves show at
once (the screen side hears your controller too); monsters glide a tenth of a second or two behind. It starts by
tuning the link to your speakers, mic and room (stay quiet for about five seconds). A quiet room and the mic near
the speakers help most. Esc quits.

## Experiments

| Experiment | You need | You'll see |
| --- | --- | --- |
| Explore sounds | Your voice, claps, music | Lines for tones, ladders for voices, streaks for clicks |
| Whistle and sing | Your voice | Note names, harmonics, vowels changing which harmonics are loud |
| Speaker and mic range | Speakers (low volume) | A sweep climbing to 20 kHz and where it fades |
| Electrical hum | A charger or power strip | Lines at 60, 120, 180 Hz from the power grid |
| Screen leak (zebra stripes) | Mic behind a monitor | A tone that jumps with each stripe pattern (Genkin et al., *Synesthesia*, IEEE S&P 2019) |
| PC coil whine | Mic near the PC | Tones that switch on and off with the CPU load |
| Fan speed | Mic near a fan | Hum lines climbing when the CPU gets busy |
| Power-supply transmitter | Mic near the PC | A short message sent by switching the CPU busy and idle, read back from the tone that follows it best, with the bit rate and bit errors |
| Hand sonar (Doppler) | Speakers + mic | A 19 kHz line growing "wings" as your hand moves |
| Spoof a spectrogram | Speakers + mic | Made-up key presses (thin streaks), a plane flying over (lines swooping down as it passes), a picture or text painted into the picture, or your room's own sounds replayed |
| Room map | Speakers + mic you can move | Walls, ceiling and other echoes mapped from sweeps played at 8+ spots (see below) |

**Running an experiment**
- Picking one only shows its card (unless *Apply view when picking* is ticked). **Start** switches the graph to
  its view, with a one-line banner naming it (e.g. "Fan view: 20–1,000 Hz, last 2 min, colour = how far above
  nearby pitches") and **Undo**.
- The run records a short baseline (it becomes the Changes baseline), then switches its stimulus (stripes, a
  quiet tone, CPU load) on and off in a fixed rhythm for several rounds, and stops. A progress bar shows the
  phase ("CPU busy, round 3 of 8"), each phase change is marked on the picture, and experiments that need you
  (singing, holding the mic near a device, waving) say what to do in each phase.
- **Start** first turns off the tone player, the CPU load, the spoof and a chat message on air if they are on
  (the status bar says which) and locks them (and the Chat page's **Send**) until the run ends. It is refused
  while the Gain finder is measuring.
- When the run ends, or you press **Stop**, everything goes back: stripes closed, tone off, CPU idle and your
  previous view restored, with **Use the experiment's view** if you liked it.
- A result card then says which pitches followed the on/off rhythm, e.g. "3,150 Hz rose 10 dB every time the
  CPU was busy (8 of 8 rounds, no delay): likely coil whine". Reacting within about 0.2 s points to something
  electrical (coil whine, a screen leak); a ramp over seconds points to fans or heat. *Fan speed* also reports
  hum lines that climb in pitch with the load.
- The recording, picture and result are saved together in `recordings\`. If the recording fails partway (a
  full disk, say), the run stops as if you pressed Stop and the result card adds "It stopped early:" and the
  reason. A failed **Record** likewise stops with "Recording stopped:" and the reason.

The stripes window shows its own instructions: Esc or a double-click closes it, Space pauses, ← → switch
patterns, H hides the info box, F11 leaves or re-enters full screen. During an experiment the stripes run
themselves: only H (hide the box) and Esc (stop) work. With one monitor the stripes cover the app; press Esc to
come back.

**Tone player and clock check** (Tools → **Play a tone** or **Play a sweep**; page "Tone and sweep"). The tone
has no clicks at block boundaries (its side bands are more than 120 dB down). While a steady tone plays, the page
shows the pitch the mic actually hears (to 0.01 Hz), how far the speaker's and the mic's clocks differ in parts
per million (ppm), and how many dropouts the speakers had ("Dropouts: N"). During an experiment the page is
locked and says what the experiment plays.

**Room map**
1. Open **Tools → Room map** (or pick the *Room map* experiment and press **Open Room map**). Use the mic's
   omni pattern and keep the room still.
2. On the *Setup* page enter the mic height (and the speaker spacing, or let it be measured) and press **Start
   session**. On the *Measure* page check the level (it starts quiet), then hold the mic at the front of the
   left speaker and press **Calibrate**. The next step's button is always the blue one.
3. At each spot press **Capture spot**: after a 3 s countdown (step back; the number and "Keep still" show over
   the plots, and the button becomes a red **Stop**), sweeps play from the left speaker, then the right, three
   times each. Each spot shows its echo profile (echo strength against extra path in feet, the strongest echoes
   labelled) and, on the *Spots* page, its quality (signal to noise, how well the repeats agree, how well the
   position fits); a spot with problems shows in amber and **Redo this spot** measures it again at the mic
   height it was captured at; the *Mic height* box is for new spots, and clicking a spot doesn't change it.
4. Capture at least 8 spots, ideally 15–25 (the *Coverage* view shows them), then press **Calibrate again** (the
   end calibration, mic back at the left speaker) and **Map**: walls and ceiling found by mirror-image search,
   and a heat map of everything else that echoes (spots at desk height can't tell above from below).

The window uses the mic and channel picked on the Mic page, and feet and inches throughout. If the mic hears
nothing, or one speaker stays silent, it says so in plain words; if the speakers or the mic stop mid-session,
the spots so far are kept and **Map** still works. With the speakers on the G-Track's headphone jack, one
stream shares the mic's clock (turn the G-Track's direct monitoring off); with other speakers both streams stay
open for the session and the clocks' drift is measured and corrected. Sessions are saved in
`recordings\maps\`; opening one rebuilds the map without playing anything (a folder without a `session.json`
says "That folder isn't a room-map session (no session.json).").

**Gain finder** finds the best place for the G-Track's gain knob: enough gain to lift quiet sounds clear of
the electronic hiss, and no more, so loud sounds still have room before they clip.
1. Press **Gain finder…** on the Mic page (or **Tools → Gain finder**). Make the room quiet and leave the mic,
   the speakers and their volume alone until the end.
2. At each of five knob marks (MIN, 1/4, 1/2, 3/4, MAX) press **Record**: the speakers play a quiet 1 kHz tone
   (−40 dBFS, set on the first page) and the app records 10 s of the room. If the tone isn't heard at MIN, the
   run stays there and asks you to turn the speakers up or raise *Test tone*. After MIN it asks for 5 s of
   your normal loud sounds (typing, talking), or **Skip**. **Redo** records a mark again. Secret chat's **Send**
   is locked while it runs.
3. For each mark it measures the noise floor (the median level in each 1/3-octave band, so a cough doesn't
   count), how far the tone stands above it, and the loudest peak. The result plots tone-above-floor against
   the knob and recommends the lowest mark where it stops improving (no higher mark adds 1 dB or more), or a
   lower mark if your loud sounds would peak above −6 dBFS there. The result card gives the verdict (its ⓘ tip
   has the reasoning), the recommended mark's numbers and at most one warning.

If you stop before MAX, the result says which marks are missing; when the tone was still improving at the
last mark, it says higher marks weren't measured ("at least" that mark when headroom wasn't checked). Runs are
saved in `recordings\gain\`. **Done** shows **Headroom N dB** next to the level meter: how far the loudest
peak of the last minute stayed below 0 dBFS (where the mic clips), amber under 6 dB, red only after a clip
("Headroom 0 dB (clipped)"), or "Headroom — (silent)" while the mic sends pure silence. Turn it on or off on
the Mic page (*Show headroom readout*), which also shows the last result ("Last: knob at 3/4 · 5 Nov 00:31").

**Room monitor** (More → **Room monitor…** opens its window). While the app listens, the Room monitor:
- learns the room's normal background for every pitch (the quiet level of the last ~2 minutes, and a normal
  for each hour of the day); after a pause or a change of mic it learns the room afresh for about 10 s;
- lists steady sounds, with when they appeared and stopped (also marked on the picture, and kept from earlier
  sessions);
- logs events (at least 10 dB above normal across a band for at least 50 ms), names and groups them ("unknown
  click ×37, about every 4 min");
- keeps a mains hum log (60/120/180 Hz once a second) and a CPU/GPU load log.

It keeps no audio: about 6–7 MB a day of features, the event log and a small picture per event in
`recordings\monitor\`, and it never deletes anything. *Keep clips* (off) saves event clips up to a size limit;
*Don't save speech* (on) logs speech without a picture or clip (Record and Save last 20 s are never affected).
The chip says **Monitoring**; click it (or **Pause monitor**, with an ear icon) to pause. The Room monitor
window also shows the quietest/typical/loudest level of every pitch per hour, rhythms (things that tick, beat
or flutter), pitches that rise and fall with the PC's load, and two hum tools: *When was this recording made?*
and *Does this line follow the grid?* (any line below 0.45 × the recording's sample rate, e.g. below
21,600 Hz at 48 kHz).

**Doppler and call quality (recording window).** The *Doppler* page (Tools → **Doppler**) fits a car, train or
siren passing in a straight line at a steady speed: **Select line** (drag a box round its line) or
**Auto-detect** it (only within the selection when a stretch is selected), then **Fit** for the speed, the
closest distance and when it was closest, and the true pitch (error bars in the result's tooltip). A pass that
isn't clearly audible or fits poorly reads "No clear pass found", with the best guess only in the tooltip.
*Siren mode* uses the top of each wail as the reference; **De-Doppler** straightens the source's lines. On the
*Call quality* page (Tools → **Call quality**), **Compare** shows the selection (the whole recording when less
than 0.5 s is selected; at most 600 s) next to Opus at 64, 32 and 16 kbps and MP3 at 128 kbps, with each
version's bitrate, size and bandwidth.

**Videos.** **Open recording…** (Ctrl+O) also opens videos (MP4, M4V, MOV, MKV, WebM, AVI, WMV, MPG/MPEG, and
TS or 3GP under *All files*); you can also drop one on the window. The picture plays above the spectrogram of
its sound track, in step with the sound (Space plays the selection); when stopped, dragging a selection edge
scrubs through the video, which shows the edge you moved last. Phone videos are turned upright, and a WebM
recorded in a browser that doesn't store its length gets it worked out when opened. Everything else in the
window (spectrum, sound names, Doppler, Call quality) works on the sound track. A video without sound doesn't
open ("…has no sound track, so there's no spectrogram to show."), nor does one whose sound would take more
than 2 GiB decoded (about 93 minutes of 48 kHz stereo: "…is too long to open in one piece…; trim it first.").
Videos are decoded inside the app by FFmpeg's libraries (PyAV, installed by `uv sync`), so there is nothing
else to install, and nothing is saved next to the video.

**Spoof generator** (Tools → **Spoof generator**; pick the *Sound*) plays made-up sounds whose pictures look like
something else happened. Settings use US units (mph, feet); pitches stay in Hz.
- *Key presses*: typing at the speed you set; each press is a thin streak and its release a fainter one, and
  every key rings at its own pitches like on a real keyboard.
- *Airplane fly-over (Doppler)*: a plane passing overhead at the speed, height and engine pitch you set, or a
  real airplane picked under *Preset* (it fills in the settings and says where they come from). The engine's
  lines start high, swoop down as it passes and stay low as it flies away; the rumble brightens overhead, and
  the sound bouncing off the ground draws faint arcs.
- *Picture*: bright parts of any picture become loud pitches between the lowest and highest pitch you set, left
  to right over the length (*Contrast* = how much quieter black is than white; *Loud parts: Dark* for dark
  drawings on white). *Text* writes what you type between the two pitches. For both, set *Spacing* to the
  View page's spacing so the picture comes out undistorted.
- *Learned room sounds*: **Learn from the microphone** takes the sound on screen, **Learn from a recording…** a
  file; either cuts out its separate sounds (anything 10 dB above the quiet between them: knocks, clicks,
  steps, a voice) and measures the room's quiet. Playing gives the room's quiet with those sounds at random
  times, each up to *Pitch change* higher or lower; *Sounds* sets how often and *Background* how loud the
  quiet is. Learned rooms are kept in `spoofs\`.
- *Level* uses the tone's scale (the loudest 100 ms is as loud as a tone at that level).
- **Save to recordings** puts the sound in `recordings\` instead of playing it, in the format picked next to it
  (remembered): WAV (32-bit float, like recordings), MP3 (192 kbit/s), FLAC or AIFF (lossless 24-bit), M4A
  (AAC, 192 kbit/s), Ogg Vorbis or Opus. The link in the status bar opens its exact picture. A spoof that can't
  be made, played or saved says why under the buttons.

## Where things go

| Path | Contents |
| --- | --- |
| `recordings\` | WAV recordings (32-bit float), each with a `.markers.csv` of markers, stripe patterns, CPU-busy spans and experiment phases; an experiment run's picture (`.png`) and result (`.result.json`) beside it; spoofs saved by the spoof generator; `maps\` Room map sessions; `gain\` Gain finder runs; `monitor\` the Room monitor's features, event log, hum and load logs |
| `pictures\` | PNG pictures of the graphs |
| `spoofs\` | Rooms the spoof generator has learned (`.npz`: the separate sounds and the room's quiet) |
| `settings.ini` | The app's remembered settings |
| `models\` | The sound-recognition model, downloaded the first time it is needed |
| `audiolab\` | Source code |
| `checks\` | Silent, offscreen checks (`.venv\Scripts\python.exe checks\NAME.py`) |

## For AI agents

Everything the app measures is also available headless: `.venv\Scripts\audiolab.exe <command>` (run from this
folder) prints one JSON object, or `{"error": ...}` with exit code 1 on failure. For example:

```
.venv\Scripts\audiolab.exe devices                        mics (with rates), speakers, monitors + their stripe tones
.venv\Scripts\audiolab.exe listen --seconds 5 --png       record, report tones, save a spectrogram picture
.venv\Scripts\audiolab.exe analyze recordings\FILE.wav --sounds --png
                                                          tones, a picture and the sounds heard (machine learning)
.venv\Scripts\audiolab.exe run whine                      a guided experiment (CPU load on and off for 8 rounds)
.venv\Scripts\audiolab.exe monitor summary --since 2h     the Room monitor's events, steady sounds, correlations
```

The other commands are `recordings`, `tone`, `zebra`, `doppler`, `compare`, `map`, `gain`, `hum`, `chat`, `doom`
and `setup` (`chat send "hi"` plays a secret chat message, `chat listen` decodes what the mic hears, `chat decode
FILE` what a recording holds; `doom` opens Doom through sound).
Every command that reads a file also takes videos (their sound track) and other sound files FFmpeg can read
(e.g. `.m4a`). `--help` on any command lists every option. `AGENTS.md` has the ground rules and what the JSON
fields mean; `FEATURES.md` lists every feature, where it lives and its default.

**MCP.** `.omp\mcp.json` (OMP) and `.mcp.json` (Claude Code and other clients) register a stdio server named
`audiolab` (`.venv\Scripts\python.exe -m audiolab mcp`), so agents started in this folder get the same
features as tools (listed in `AGENTS.md`). Cancelling a tool call stops the command it started.

**After moving this folder**, refresh the shortcuts and MCP configs (they hold absolute paths):

```
.venv\Scripts\audiolab.exe setup --launchers ..\..\60_tools\launchers
```

## Troubleshooting

- **The picture stays dark and the meter says "silent":** Windows may be blocking the mic. The banner
  offers *Microphone privacy…*; turn on "Let desktop apps access your microphone".
- **"No microphone found" or "The mic stopped sending sound":** plug the mic in (or back in), then press
  **Rescan** on the Mic page; it lists the microphones again without restarting the app.
- **Faint steady tones vanish:** turn off noise suppression or other "enhancements" for the mic
  (Mic page → *Windows recording settings…* → Properties).
- **Nothing above 24,000 Hz:** you can only see up to half the sample rate. The G-Track Pro records at
  48 kHz here; the rate is set in Windows (Properties → Advanced).
- **No zebra tone:** not every monitor leaks. Put the mic right against the back or the power supply,
  try lower brightness, and try each monitor.

## Rebuilding the environment

The Python environment lives in `.venv` (it includes PyAV, which reads videos). To recreate it, run `uv sync`
in this folder, then `.venv\Scripts\audiolab.exe setup --launchers ..\..\60_tools\launchers`.
