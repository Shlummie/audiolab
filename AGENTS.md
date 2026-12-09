# Audio Lab: notes for AI agents

Audio Lab is a microphone spectrum/spectrogram lab: a Qt desktop app, a command line and an MCP server sharing
one engine. The user is new to audio; explain results in plain words.

## Use the lab's tools
- MCP server `audiolab` (registered in `.omp/mcp.json` and `.mcp.json`): `list_devices`, `listen`,
  `analyze_recording`, `list_recordings`, `play_tone`, `run_zebra_experiment`, `run_experiment`,
  `doppler_pass`, `room_map`, `monitor_summary`, `hum_match`, `hum_line`, `call_quality`, `gain_finder`,
  `chat_send`, `chat_listen`, `chat_decode`.
- CLI, one JSON object on stdout: `.venv\Scripts\audiolab.exe <command>` (`devices`, `listen`, `analyze`,
  `recordings`, `tone`, `zebra`, `run`, `doppler`, `map`, `monitor`, `hum`, `compare`, `gain`, `chat`
  (`send`, `listen`, `decode`), `doom`, `setup`). `--help` lists every option; `FEATURES.md` gives every feature,
  where it lives and its default.

## Ground rules on this PC
- Don't open windows unless asked. Only the app (`audiolab` with no command, `gui`, or `audiolab FILE` with an
  existing file), the zebra experiment (`zebra` / `run_zebra_experiment`: full-screen stripes) and `doom` are
  visible; pictures render offscreen.
- `doom` (CLI only, no MCP tool): only when the user asks. It opens a maximised window and plays the sound
  modem's hiss from 1.4 to 14.8 kHz (`--level`, total, -90 to -20 dB; default -30) the whole time the window is
  open, and listens to the mic for a controller app's button tones (450-1150 Hz; spec in `controltones.py`).
- Sound is audible: keep tones at -30 dB or quieter and short; 15 kHz and up bothers pets. Ask before anything
  loud or long.
- Secret chat (`chat send` / `chat_send`) plays 18-20 kHz sound: most adults can't hear it, but pets and young
  people can. Keep it at -30 dB or quieter and short (`--level` outside -90 to -6 dB is refused); ask before
  sending.
- `--load` / `cpu_load` keeps every CPU core busy during the capture (fine for short runs), at below-normal
  priority by default (`--priority normal` / `cpu_priority` loads harder), opted out of power throttling.
- `run <experiment>` / `run_experiment`: only when the user asks; it lasts its protocol (about 1-3 min).
  `zebra` shows stripes; `whine`, `fan`, `transmitter` load every CPU core; `sweep`, `sonar`, `spoof` play quiet
  sound; `pitch`, `hum`, `sonar` need the user to do each phase's task. `--rounds` / `rounds`: 2 to 20.
  `roommap` and `explore` are free play (nothing to run).
- Room map and Gain finder measure only in the app (Room map: Tools → Room map, sweeps on the speakers; Gain
  finder: Mic page → Gain finder…, the user turns the gain knob).
  `map` / `room_map` only rebuild a saved session (never rewriting its `session.json`); `gain` / `gain_finder`
  only re-analyse a saved run in `recordings\gain\`.
- Cancelling an MCP tool call (or its timeout) kills its CLI process.
- While the app is open, the Room monitor logs features (audio only with *Keep clips*), events, hum and CPU/GPU
  load under `recordings\monitor\` (the app shows it in More → Room monitor…). Read it with `monitor summary` /
  `monitor_summary`; never delete it.
- The mic is a Samson G-Track Pro at 48 kHz (top visible frequency 24 kHz). `devices` lists the three monitors
  with the stripe tones each should produce.
- Recordings go to `recordings\` (WAV + `.markers.csv`), pictures to `pictures\`. Experiment runs save the
  recording, `.png` and `.result.json` (the JSON `run` returns) together in `recordings\`. Never delete the
  user's recordings.
- New file names never collide (a second save in the same second gets " (2)"); a failed save (CLI, MCP or app)
  reports an error and leaves no empty file. `--save PATH` (`listen`, `zebra`) and `doppler --dedoppler-out
  PATH` add `.wav` when there is no extension and refuse up front a format that can't hold 32-bit float (e.g.
  `.mp3`, `.flac`); `--dedoppler-out` never overwrites.
- Checked before anything plays or records: `--sweep FROM:TO:SECONDS` needs SECONDS ≥ 0.5, `--load
  pulse:SECONDS` needs SECONDS > 0, `--png PATH` must end in `.png` (added when there's no extension; any
  other extension, or a folder such as `.`, is refused: "Pictures are saved as PNG: pick a .png name (x.jpg).").
- `--sounds` / `identify_sounds` downloads the sound model once (11 MB from Hugging Face, checked against a fixed
  SHA-256) into `models\`; then it runs offline. The app downloads it only when the user asks (Name sounds, or
  **Download and name sounds** on a recording's Sounds page).

## Reading results
- Strict JSON, never NaN or Infinity. Unmeasurable values are null (De-Doppler `spread_before_hz` /
  `spread_after_hz`, Room map numbers, a hum trace's line `freq_hz`/`level_db`, Call quality `snr_db`, the Gain
  finder's per-mark values such as `tone_above_floor_db`). A command that fails, including one with a value JSON
  can't hold, prints `{"error": ...}` and exits with code 1 (Ctrl+C: `{"error": "interrupted"}`, exit code 130).
- File inputs (`analyze`, `doppler`, `hum`, `compare`, `chat decode` and their MCP tools): WAV, FLAC, OGG, MP3,
  AIFF, other sound files FFmpeg reads (e.g. `.m4a`), and videos (`.mp4 .m4v .mov .mkv .webm .avi .wmv .mpg
  .mpeg .ts .3gp`: the sound track, time 0 = the first frame). MCP paths, session names and chat texts may
  start with "-". A file neither reader can open gives `error` "NAME isn't a sound or video file this app can
  read (<reason>)." (`NAME` without folders).
- Pictures (`--png`): the strip under the picture names the file without folders, plus the seconds read when
  only part was read ("car pass.wav, 2.00–6.00 s"); `compare --png` likewise.
- For a video with a picture, `analyze` adds `video`: `duration_s`, `width`/`height` (as displayed), `fps`,
  `frames`, `rotation`, `video_codec`, `has_audio`, `audio_rate`, `audio_channels`, `audio_codec`, `path`,
  `has_video`. No sound track, or sound over 2 GiB as 32-bit float (about 93 min of 48 kHz stereo), gives a
  plain `error` ("…has no sound track…", "…is too long to open in one piece…; trim it first.").
- Non-number samples (NaN/inf) read as silence; `analyze`, `compare`, `doppler`, `hum` and `chat decode` then
  add `non_finite_samples` (count) and `non_finite_note`.
- Levels are dBFS (0 = the most the mic can record; a full-scale sine = 0 dBFS). `prominence_db`: dB above the
  median within ±1/3 octave, the tone's own bins left out; 10 dB or more is a clear tone (else `strongest` is
  null and the app shows "No clear tone"). `--min-prominence` / `min_prominence_db` sets the bar for `tones`.
- Tones: ~100 ms slices averaged, DC removed, from `--fmin` (default 50 Hz, never below 40 Hz) to `--fmax`
  (default 20 kHz). `noise_floor_db_per_hz`: the band's median level per hertz. `analysis.picture`: how the
  picture was analysed.
- Pictures are drawn like Friture's spectrogram; default Mel spacing and Standard analysis (85 ms Hann slices
  every 21 ms, each FFT bin one row). `--scale log|even` / `spacing`; `--analysis detail` / `analysis`: a slice
  length per octave (~300 ms at 50 Hz to ~20 ms at 20 kHz); `--window S` / `slice_s`: one slice length (pitch
  detail 1/S Hz). Pixels interpolate linearly in dB between rows and slices (no averaging), so where Mel or Log
  packs several bins into a pixel a thin tone can read a few dB below the tone list.
- Colours (`--colors` / `colors`; the result's `picture_colors` and `picture_range_db` say which), fixed ranges:
  - `absolute`: true level, -140 to 0 dB/Hz (Friture's range and colours);
  - `tones`: dB above the ±1/3-octave surroundings, +6 to +40 (finds faint steady tones);
  - `changes`: dB louder (red) or quieter (blue) than a frozen baseline, -20 to +20: the `baseline` marker
    (experiment runs), else the first 5 s (`picture_baseline_s`); `--changes-rolling N` uses the last N s
    instead (loud moments leave a fake quieter shadow);
  - `unusual`: dB above the Room monitor's normal for that hour, 0 to 30 (`picture_normal`: the monitor's
    normal or the recording's own 20th percentile).

  `--range=LO:HI` sets a range; `--range fit` sets it once from the picture (about the 1st-99.9th percentile,
  rounded out to 10 dB); `--range auto` follows the peak. Default: `changes` with a baseline marker, `tones`
  for zebra and CPU-load captures, else `absolute` (`compare`: `absolute` unless `--colors` is given).
- Display options (`picture_display`): `--palette friture|inferno|viridis`, `--units dbhz|friture` (Friture's
  "PSD (dB)", +0.41 dB at 4096 samples / 48 kHz), `--a-weight`, `--clean`, `--hide-insignificant`; `--look
  friture|lab` sets the Friture or Lab view in one go.
- `listen --tone HZ`: `tone_measured_hz` (to ~0.01 Hz), `clock_ppm` (positive = the speaker's clock runs fast
  relative to the mic's), `tone_dropouts` (speaker underruns).
- `--load pulse`: `busy_vs_idle.changed_tones` = tones ≥ 6 dB louder or quieter while busy (coil-whine
  candidates).
- Zebra: a pattern leaks when a tone in the predicted band (rows ÷ stripe px × refresh, up to 6 % higher) is
  ≥ 8 dB above its surroundings and ≥ 6 dB above the plain-white baseline.
- `run` / `run_experiment` record a baseline, then compare every frequency row with the stimulus' on/off rounds.
  `followers`: pitches that followed it, with `change_db`, `rounds_followed` of `rounds`, `delay_s`, `rise_s`
  and `cause` (`electrical`: reacts within ~0.2 s, e.g. coil whine or a screen leak; `fans or heat`: a ramp
  over seconds). `pitch_shifts` (fan): hum lines whose pitch moved with the load (`from_hz`, `shift_hz`).
  `verdict` and `lines`: the plain-English result card; `phases`: each phase's start/end and the user's task.
- `run transmitter --text T`: `decoded_text`, `bit_errors`, `bit_rate_bps`, the carrying tone. It ends with 1 s
  idle ("CPU idle, listening for the last bit") to catch a late last bit; stopped before the first letter was
  sent in full, the verdict is "Too short to decode".
- `doppler FILE`: `speed_mph`, `distance_ft` (closest), `closest_time_s` and true pitch with ± errors for a
  source passing in a straight line; trust it per `clearly_audible` and `fit_quality`. `--dedoppler-out`:
  `dedoppler.spread_before_hz` / `spread_after_hz` (the main line's wander before/after steadying), null when
  that line couldn't be followed.
- `compare FILE`: Opus 64/32/16 kbps and MP3 128 kbps with achieved kbps, size, `bandwidth_hz` (where the decoded
  wave still follows the original; Opus fills higher bands with look-alike noise) and SNR; at most 600 s per
  call.
- `hum match FILE`: when the recording was made, from its mains hum vs the monitor's hum log (also past either
  end of the log). `hum line FILE --hz N`: does a line follow the grid (mains) or not (a motor or fan); any line
  below 0.45 × the sample rate, at about a hum line's speed, searched within ±1 Hz, or ±(0.05 × N ÷ mains) Hz
  for higher lines.
- `monitor summary`: `steady_sources` keeps earlier sessions' sources (`present` false); `first_seen` to
  `last_seen` spans every session that heard one, so it may have stopped in between (see `line_changes` and
  the `note`). `monitor discover --day`: `hours` (quietest/typical/loudest per Mel band) and `rhythm`;
  `rhythm.peaks` (one per band and rate) and `rhythm.lines` (neighbouring bands sharing a rate merged: `band_hz`,
  `rate_hz`, `above_db`, `text`; read these).
- `map latest` / `room_map` with no session: the newest calibrated session.
- `gain [SESSION|latest]` / `gain_finder`:
  - `verdict`; `recommended` (min, 1/4, 1/2, 3/4, max); `best` (where `tone_above_floor_db` stops improving by
    1 dB or more; higher marks only cost headroom); `headroom_checked`; `headroom_cost_db` (given up below
    `best` so loud sounds stay at or under -6 dBFS); per mark `gain_db` (from the test tone) and
    `predicted_loud_peak_dbfs`; `lines` (why; "higher marks add nothing" when extra gain adds no tone above the
    floor); `notes` (warnings);
  - `positions`: per mark `floor_db` per 1/3-octave band (`floor_hz`; dB/Hz re a full-scale sine, median over
    time), `tone_above_floor_db`, `peak_dbfs`, `clipped`;
  - partial runs: `notes` include "Only N of 5 marks were measured (missing: …)"; if the tone still improved at
    the highest mark measured, the verdict says higher marks weren't measured and gives the margin under
    -6 dBFS there, or "at least X" (a lower bound) when headroom wasn't checked. An unreadable mark WAV uses its
    saved numbers, with a note naming the file.
- Sound names (`--sounds` / `identify_sounds`): `sounds.heard` = what CED-Mini (AudioSet's 527 classes)
  recognises, likeliest first. `probability` 0-1 (listed from 0.2; 0.5+ is confident; related labels such as
  Animal / Cat or Typing / Computer keyboard come together); `when_s`: stretches heard (2 s windows every 1 s,
  so ~1 s precision; empty when unplaceable). Hears 0-8 kHz only; below about -60 dBFS reads as Silence. The
  picture marks the likeliest in up to three lanes along its top.
- Secret chat: text messages (up to 64 bytes of UTF-8) as quiet chirps in 18-20 kHz, the band split into
  `lanes` (2, 4 or 8; a sender and the people listening should use the same count so messages don't overlap; the
  app decodes every count, the CLI `listen` the count given) with one sender per `lane` (1-based);
  `mode` `fast` or `far` (about 6× slower, decodes about 9 dB quieter sound: it needs an in-lane SNR of about
  -12 dB against fast's -3 dB); a listener decodes both modes on every lane. 21 characters take 3.6 s fast /
  21.8 s far on 2 lanes, twice that on 4 and four times on 8.
  - `chat send TEXT` (`--level` -90 to -6 dB): `text`, `bytes`, `lanes`, `lane`, `mode`, `level_db`, `seconds`
    (on air), `band_hz` (the lane's slice), `speakers`; `--listen` also records the mic until 1 s after it ends
    and adds `microphone`, `heard_back`, `snr_db`, `spare_db` (null when not heard back) and `snr_at_least`
    (true when `snr_db` reached its 30 dB cap; `snr_db` and `spare_db` are then lower bounds): a range test.
  - `chat listen --seconds N` (`microphone`, `rate_hz`) and `chat decode FILE` (`file`, `seconds`, `rate_hz`;
    channels mixed, read 10 s at a time; without `--lanes` every lane count is tried and `lanes` is null) return
    `messages`, each `text`, `lanes`, `lane`, `mode`, `start_s`/`end_s` (seconds from the start of the listening
    or the file), `snr_db` (estimated in-lane signal-to-noise, capped at 30), `snr_at_least` (true at the cap:
    `snr_db` and `spare_db` are then lower bounds), `spare_db` (`snr_db` minus what the mode needs: how many dB
    quieter it could have been and still decode) and `freq_offset_hz` (the speaker/mic clock difference or
    movement). Only messages whose checksums pass are listed; none is `[]`. The mic, speakers or file need a
    sample rate of 44.1 kHz or more, else a plain `error`.
- `doom` (returns when its window closes): `result` (`won`, `lost` or `quit`: the last game's outcome), `games`,
  `results` (each finished game), `kills`, `monsters_left`, `map`, `seed`, `seconds`, `button_presses` (per
  button, while playing), `link` (`state`, `raw_kbps` (what the plan carries), `goodput_kbps` (what arrived),
  `packets_ok`, `packets_dropped`, `loss`, `clock_ppm`), `frames_drawn`, `microphone`, `speakers`,
  `mic_rate_hz`, `speaker_rate_hz`, `level_db`, `speaker_dropouts`. A start-up sound the mic didn't hear within
  12 s, or a link too poor to plan, gives `error`.

## Code map (`audiolab\`)
Engine modules import no Qt.
- Core: `dsp.py` analysis · `audio_io.py` devices, streams, files (`finite` zeroes NaN/inf samples and counts
  them; `rescan_devices` restarts PortAudio so a newly plugged mic shows up; close every stream first) ·
  `lab.py` headless engine · `cli.py` · `mcp_server.py` (runs the CLI in hidden subprocesses) ·
  `integration.py` shortcuts and MCP configs (`audiolab setup`).
- GUI: `live_window.py`, `recording_window.py`, `plots.py`, `widgets.py`, `theme.py` · `inspector.py` the
  right-hand Inspector column (segment pages, other pages with a breadcrumb back, anchors the picture opens;
  `add_page(..., scroll_focus=True)` for a reading page scrolled by keys, `set_page_badge(key, count)` the
  unread badge) and what its pages are built from (`NavRow` (`opens_window=True`: a window glyph),
  `primary_button`, `info_tip`, `page_box`, plus `widgets.field_row`) · `widgets.install_keys_to_focus(window)`
  gives the focused control first claim on Space, Return/Enter and typed letters ahead of single-key shortcuts ·
  `widgets.Readout` the plate (`show_tone(..., context="live"|"selection")`, `set_compact`) · `live_engine.py`
  the analysis thread (the GUI only draws) · `live_picture.py` the live picture (each column coloured once into
  a scrolling ring, shown ~40 ms behind the newest by a display clock).
- Picture options: `display.py` (shared by every picture) · `colour_modes.py` auto range, rolling Changes,
  Unusual normals · `clean.py` Clean / Hide insignificant · `looks.py` + `look_row.py` · `spectrum_panel.py` ·
  `hover_popup.py` · `settings_ux.py` redraw limit (30 fps default; 60, 120 or the screen's rate), CPU
  priority row, Apply view.
- Experiments: `experiments.py` texts, views, protocols · `live_experiment.py` the app's runs · `rhythm.py`
  what followed an on/off rhythm (app, `run`, `run_experiment`) · `runs.py` headless runs and saving them ·
  `zebra.py` · `cpuload.py` · `clockcheck.py` tone pitch and clock ppm · `transmitter.py` +
  `transmitter_gui.py`.
- `spoof.py` spoof sounds (a new shape = a synth function plus a `SHAPES` entry; the Spoof generator page builds
  its controls from the shape's params); `run spoof` / `run_experiment` offer only `spoof.READY` (keys, airplane,
  text); learned rooms live in `spoofs\`.
- `sounds.py` sound recognition (model download, 16 kHz resampling, whole-sound and windowed answers;
  `have_model()` / `MODEL_MB`: the app asks before downloading) · `sounds_gui.py` its recording-window Sounds
  page (with **Download and name sounds**), picture lanes and live "Hearing" chip.
- `chat.py` secret chat engine (numpy only: chirp modem, `Plan` lanes, `encode`, streaming `Receiver` with
  `progress()` (lane → seconds heard, the frame's length once its header checks), `progress_across(receivers)`
  (the same over several lane counts on one input, leaving out a loud message's ringing in nearby lanes of any
  lane count), `decode`; its module docstring is the protocol spec for porting) · `chat_gui.py` the Inspector's
  Chat page (log, composer, settings, the live receiver on its own thread decoding 2, 4 and 8 lanes at once,
  "Sending" / "Receiving <lane name>" chips); the CLI's `chat` commands play and record in `cli.py`.
- Windows and tools: `roommap.py` (maths, sessions, simulation) + `roommap_audio.py` + `roommap_window.py` ·
  `monitor.py` + `monitor_gui.py` (the Room monitor window, the Pause monitor / Resume monitor action and the
  chip) · `humlog.py` · `sysstats.py` CPU/GPU/fan log and correlations · `doppler.py` + `doppler_gui.py`
  ("Select line", "Auto-detect in the selection", "good fit"; a poor or inaudible fit reads "No clear pass
  found" in WARN, never BAD/red) · `callquality.py` + `callquality_window.py` (Save picture names
  `<date time> <stem> <a>-<b> s call quality.png`, whole seconds) · `gainfinder.py` (maths, sessions,
  simulation, headroom meter) + `gainfinder_window.py` (window, headroom readout, the Mic page's Gain section).
- `video.py` videos via PyAV (FFmpeg in-process; `av` from `uv sync`; no Qt): `probe` / `VideoInfo`,
  `read_audio` (sound track on the first frame's clock), `FrameReader.frame_at`, `FrameServer` (decodes on its
  own thread) · `video_panel.py` (the GUI thread only requests a time and draws the frame).
- Doom through sound: `doom\` the game (`sim.py` integer-only rules, `generate_map`, `Map.to_bytes`; `session.py`
  `Controls` (`from_buttons`) and real-time `Session`; `sync.py` the world once plus 20 state packets a second
  (`world_bytes`, `Snapshotter`: keyframes and deltas) and `ClientGame` (rebuilds the game from packets,
  interpolates monsters, predicts the player, draws the frame; thread-safe); `render.py` the 320×200 first-person
  `Renderer`: every colour and texture is made here (procedural textures from the world's 1-byte seed; nothing
  visual crosses the link)) · `soundlink.py` the sound modem (its docstring is the spec: subcarriers, sounding,
  bit loading, echo cancelling, packets) · `controltones.py` the controller's button tones (its docstring is the
  spec a controller app follows; `ControlReceiver`, reference `ControlSender`) · `sounddoom.py` the session
  (server and client halves sharing only the sound) + `sounddoom_window.py`.

## Developing
- The package is installed editable: code changes apply on the next command or MCP call.
- Check GUI changes offscreen (`QT_QPA_PLATFORM=offscreen`, `QT_QPA_FONTDIR=C:\Windows\Fonts`): save
  `widget.grab()` to PNG and look at it.
- Every window with single-key shortcuts calls `widgets.install_keys_to_focus` (the live, recording and Call
  quality windows do), so typing in a combo box or pressing Space on a button never fires a shortcut.
- Checks: `.venv\Scripts\python.exe checks\<name>.py`, each alone; one JSON result, exit 0 = passed. They import
  `checks\harness.py` first: Qt offscreen, sounddevice streams faked (nothing reaches speakers or mic),
  synthetic audio, data in a temp folder removed afterwards (`AUDIOLAB_KEEP_TMP=1` keeps it). Build data
  folders from `paths.RECORDINGS` / `paths.PICTURES` at call time so the harness can redirect them.
- After moving this folder: `.venv\Scripts\audiolab.exe setup --launchers ..\..\60_tools\launchers`.
