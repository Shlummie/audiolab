"""MCP server (stdio) that lets AI agents use Audio Lab.

Each tool runs the `audiolab` command line in its own hidden process and returns its JSON, plus the
spectrogram picture when one was made. Separate processes keep Qt on a main thread and keep long
recordings from blocking the server.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal

import anyio
from mcp.server.mcpserver import Image, MCPServer
from pydantic import Field

from . import chat, transmitter
from .experiments import BY_KEY, EXPERIMENTS
from .paths import PROJECT
from .spoof import READY

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

INSTRUCTIONS = """\
Audio Lab measures sound on this Windows PC with its microphone: spectrum, spectrogram and tones.
- listen: record the mic for a few seconds (optionally while playing a tone or sweep, or loading the CPU) and
  get levels, the strongest tone, distinct tones, an optional timeline and a spectrogram picture.
- analyze_recording: the same for an audio file or a video's sound track (videos also get "video": picture
  size, frame rate, codecs). list_recordings shows the lab's saved recordings. Every tool that takes a file
  path accepts videos (MP4, MOV, MKV, WebM...) and uses their sound track.
- list_devices: microphones (with sample rates), speakers, and monitors with the tones the screen-leak
  experiment expects on each.
- play_tone: a tone or sweep on the speakers. Keep levels low (-30 dB is plenty); tones above 15 kHz can
  bother pets. dropouts counts speaker underruns (gaps in the sound; 0 is right). If there are any,
  large_buffer=True uses a 0.2 s tone buffer (fewer dropouts; sound starts and stops 0.2 s later).
- Clock check: listen with tone_hz plays a steady tone while recording and adds tone_measured_hz (the pitch
  the mic heard, to about 0.01 Hz), tone_uncertainty_hz, tone_dropouts and clock_ppm ((measured/set - 1) * 1e6;
  positive = the mic hears it higher = the speaker's sample clock runs fast compared with the mic's; null if
  the tone wasn't heard).
- run_zebra_experiment: screen side-channel test. It SHOWS FULL-SCREEN STRIPES on one monitor for about
  half a minute; run it only when the user asks.
- run_experiment: a guided experiment (a baseline, then a stimulus switched on and off for several rounds)
  with a plain-English verdict on what followed that rhythm, and a picture. zebra SHOWS FULL-SCREEN STRIPES;
  whine, fan and transmitter load every CPU core; sweep, sonar and spoof play quiet sound; pitch, hum and
  sonar need the user to follow each phase's task. It lasts the protocol's length (about 1-3 minutes); run it
  only when the user asks.
- cpu_priority (listen with cpu_load; run_experiment whine, fan, transmitter): the CPU load helper runs at
  "below_normal" priority (default; the PC stays smooth) or "normal" (loads harder; the PC may stutter).
- run_experiment transmitter: sends a short text (text, default "HI", up to 32 bytes) through the PC's power
  supply by switching the CPU load busy/idle (bit_s seconds a bit, 0.5-5, default 1; a 7-bit start pattern,
  then 8 bits a byte; each bit is busy-then-idle = 1 or idle-then-busy = 0), and decodes it from the mic
  via the tone that follows the load best: decoded_text, bit_errors, bit_error_rate, bit_rate_bps, tone_hz,
  louder_when, delay_s, margin_db, preamble_match (below 0.5 = nothing clearly followed). HI takes about 30 s.
- identify_sounds (listen, analyze_recording): a machine-learning model (CED-Mini, AudioSet's 527 classes)
  names the everyday sounds it hears (speech, typing, whistling, a fan, mains hum, a sine wave…), each with a
  probability (0.5 or more = confident) and when (to about 1 s); the picture labels them along its top. It
  hears 0-8 kHz only, and very quiet sound (below about -60 dBFS) reads as Silence.
- doppler_pass: how fast something passing the mic went (car, train, siren…) and how close it came, from the
  drop in its pitch: true pitch, speed (m/s, km/h, mph), closest distance (m, ft) and when, each with a
  1-sigma error, plus clearly_audible, fit_quality (good/rough/poor) and a plain-English sentence. Use
  siren=true for a wailing siren. Assumes a steady speed on a straight line and sound at 343 m/s.
- monitor_summary: what the app's always-on Room monitor logged since a time ("2h", "30m", "today", ISO...):
  events (10 dB above the room's background across a band for 50 ms or more, with pitch range, peak, speech
  flag and sound names when the model ran), groups of look-alike events ("unknown click ×37, about every
  4 min"), steady sources (lines 10 dB above nearby pitches for most of 10 minutes, with first/last seen),
  line appear/disappear times, correlations with CPU/GPU/fans when logged, and storage. Read-only: it records
  nothing (the monitor runs inside the app). Speech is logged without pictures or clips by default.
- room_map: rebuild a saved room map from its captures without playing sound. Maps are made in the app's Room
  map experiment (sweeps from both speakers at 8 or more spots, ideally 15-25). Returns each spot's mic
  position (metres; x along the speakers, origin on the floor between them, y into the room, z up), quality
  and labelled echoes, the walls (distance and angle), ceiling height, room size, and a heatmap picture of
  other echoes. session "" lists the saved sessions. It can't measure; capturing needs the app.
- call_quality: how an audio file (or start_s-end_s of it, at most 600 s) would come through a call or as a
  music file. It encodes it as Opus at 64, 32 and 16 kbps (the voice/video-call codec) and as a 128 kbps MP3,
  decodes each and reports per version target_kbps, achieved_kbps, bytes, bandwidth_hz (the highest frequency
  where the decoded wave still follows the original; above it the codec drops the sound or fills in
  look-alike noise) and snr_db (original vs error after lining up in time; perceptual codecs score low even
  when they sound fine), plus all five spectrograms side by side with one view and colouring. It uses only
  the installed libsndfile; if that lacks a codec, the error says so (installing needs the user's approval).
- hum_match: when an audio file was made, from its mains hum. The grid frequency (60 Hz, wandering by a few
  hundredths of a hertz, the same everywhere on the grid) is traced once a second from the 60/120/180 Hz hum
  and matched against the Room monitor's hum log (logged while the app listens). Returns candidate start
  times (best first) with r (1 = identical wander), rms_mhz, offset_mhz (the recorder's clock), a confidence
  (high/medium/low) and a sentence. Needs 30+ s of clear hum in the file and a log covering that time.
- hum_line: whether a line (e.g. 120 Hz) moves with the mains grid in proportion to its harmonic number
  (mains-locked: transformers, power supplies, wiring) or not (a motor or fan with its own speed): follows,
  correlation, ratio (Hz the line moves per Hz of grid), sentence. Needs about a minute of audio.
- gain_finder: re-analyse a saved Gain finder run. The app recorded 10 s of the quiet room with a fixed 1 kHz
  test tone at each gain-knob mark (MIN, 1/4, 1/2, 3/4, MAX), plus one loud-sounds sample at MIN. Returns
  verdict (one sentence), recommended (the mark to use), best (where tone_above_floor_db stops improving by
  1 dB or more; higher marks only cost headroom), headroom_checked, headroom_cost_db (what stepping down for
  headroom costs), per mark gain_db (from the test tone, relative to the reference: the lowest mark where the
  tone was found) and predicted_loud_peak_dbfs (loud sounds must stay at or below -6 dBFS), lines/notes in
  plain English, and per-mark numbers (floor per 1/3 octave in dB/Hz, floor_at_tone_db, tone_above_floor_db,
  peak_dbfs, clipped). session "" lists the saved runs. Read-only: it can't record (the user turns the knob in
  the app).
- chat_send, chat_listen, chat_decode: secret chat, short texts (up to 64 bytes) sent as quiet 18-20 kHz sound
  (inaudible to most adults, but pets and young people can hear it: keep it at -30 dB or quieter and short).
  The band is split into lanes (2, 4 or 8; everyone must use the same count), one sender per lane; mode "fast"
  or "far" (slower, decodes from much quieter sound). chat_send plays one message (listen=True also records the
  mic: heard_back, snr_db, spare_db = how many dB quieter it could have been and still decode, a range test);
  chat_listen records the mic and returns the messages decoded; chat_decode reads them from a file. Each
  message: text, lanes, lane, mode, start_s, end_s, snr_db, spare_db, snr_at_least, freq_offset_hz. snr_db stops
  at 30: snr_at_least true means the real SNR (and so spare_db) is that much or more.
Levels are dBFS (0 = the loudest the mic can record). prominence_db is how far a tone stands above the
median level within ±1/3 octave around it (its own bins left out); 10 dB or more is a clear tone.
noise_floor_db_per_hz is the band's median level per hertz. The highest visible frequency is half the
sample rate.
Pictures are drawn like Friture's spectrogram. colors: "absolute" (loudness, -140 to 0 dB/Hz), "tones" (dB
above nearby pitches, 6 to +40; finds faint steady tones), "changes" (red louder / blue quieter than a frozen
baseline, -20 to +20: an experiment run's baseline phase, else the recording's first 5 s) or "unusual" (dB
above normal, 0 to +30; at or below normal is black; normal = the Room monitor's learnt normal for that hour,
else the recording's own 20th percentile per pitch, and the result's picture_normal says "monitor" or
"recording"). Ranges are fixed unless color_range is given ("auto": the top 5 dB above the picture's loudest
value).
Picture display options change only what is drawn: palette "friture" (default), "inferno" or "viridis"
(changes keeps its blue/red); level_units "dbhz" (dB per Hz, default) or "friture" (Friture's "PSD (dB)",
+0.41 dB at the standard analysis); a_weighting (dB(A), like a sound-level meter); clean (smooths steady
parts, keeps starts/stops/sweeps sharp); hide_insignificant (fades pixels not clearly above the background's
random spread); changes_rolling_s (changes compares with the last N seconds instead of a frozen baseline).
The result's picture_display lists the options used.
look (listen, analyze_recording): a preset that overrides the frequency range, spacing, analysis and the
picture's level_units/palette: "friture" (Friture's spectrogram: 20 Hz to half the sample rate, mel,
4096-sample slices at 48 kHz, no DC blocker, PSD (dB) units) or "lab" (50-20000 Hz, mel, standard, with the
10 Hz DC blocker, dB/Hz). Default: no look.
"""

server = MCPServer(name="audiolab", title="Audio Lab", instructions=INSTRUCTIONS)


async def _cli(args: list, timeout: float) -> dict:
    """Run `audiolab ARGS` hidden and return its JSON. A timeout or a cancelled tool call kills the child, so a
    CPU load, the stripes or a tone don't carry on after the agent has given up on them."""
    cmd = [sys.executable, "-m", "audiolab", *(str(a) for a in args)]
    proc = subprocess.Popen(cmd, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    try:
        with anyio.fail_after(timeout):         # communicate drains both pipes; the wait itself can be cancelled
            stdout, stderr = await anyio.to_thread.run_sync(proc.communicate, abandon_on_cancel=True)
    except TimeoutError:
        return {"error": f"Timed out after {timeout:.0f} s."}
    finally:
        if proc.poll() is None:                 # timed out or cancelled (anyio's cancel is a BaseException)
            proc.kill()
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        detail = (stderr or stdout or "").strip()[-2000:]
        return {"error": f"audiolab exited with code {proc.returncode}", "detail": detail}


def _with_picture(data: dict) -> list:
    png = data.get("png")
    return [data, Image(path=png)] if png and Path(png).is_file() and Path(png).stat().st_size else [data]


def _then(args: list, *positional: str) -> list:
    """`args` (options first), then "--" and the free-text positional(s) (paths, session names), so a value
    starting with "-" can't read as an option and no nargs="?" option (--png) swallows it."""
    return [*args, "--", *positional]


def _analysis_args(fmin_hz, fmax_hz, spacing, analysis, slice_s, peaks, min_prominence_db, timeline_step_s,
                   identify_sounds, picture, colors, color_range) -> list:
    args = ["--fmin", fmin_hz, "--fmax", fmax_hz, "--scale", spacing, "--analysis", analysis, "--peaks", peaks,
            "--min-prominence", min_prominence_db]
    if identify_sounds:
        args.append("--sounds")
    if slice_s:
        args += ["--window", slice_s]
    if timeline_step_s:
        args += ["--timeline", timeline_step_s]
    if picture:
        args.append("--png")
        if colors:
            args += ["--colors", colors]
        if color_range:
            args.append(f"--range={color_range}")
    return args


def _display_flags(palette, level_units, a_weighting, clean, hide_insignificant, changes_rolling_s) -> list:
    """CLI flags for the picture's display options (display.py)."""
    args = ["--palette", palette, "--units", level_units]
    for flag, on in (("--a-weight", a_weighting), ("--clean", clean), ("--hide-insignificant", hide_insignificant)):
        if on:
            args.append(flag)
    if changes_rolling_s:
        args += ["--changes-rolling", changes_rolling_s]
    return args


Hz = Annotated[float, Field(ge=0, le=192000)]
Colors = Annotated[Literal["absolute", "tones", "changes", "unusual"] | None, Field(
    description="Picture colouring (unusual: dB above the normal level); default changes if the recording has a "
                "baseline marker (experiment runs), tones with cpu_load or CPU-busy markers, otherwise absolute")]
ColorRange = Annotated[str | None, Field(description=(
    "Colour range: LO:HI in dB (defaults: absolute -140:0, tones 6:40, changes -20:20, unusual 0:30), 'fit' (set "
    "once from the picture: about the 1st-99.9th percentile, rounded out to 10 dB) or 'auto' (the top 5 dB above "
    "the picture's loudest value; absolute 100 dB deep, the others keep their width)"))]
Spacing = Annotated[Literal["mel", "log", "even"], Field(
    description="Frequency spacing in the picture: mel (like hearing), log (every octave the same room) or "
                "even (linear)")]
Analysis = Annotated[Literal["standard", "detail"], Field(description=(
    "standard: 85 ms slices everywhere; detail: one band per octave, ~300 ms slices at 50 Hz shrinking smoothly "
    "to ~20 ms at 20 kHz"))]
SliceS = Annotated[float | None, Field(gt=0, le=4, description=(
    "One slice length in seconds for the whole picture, instead of analysis (longer = finer pitch detail: "
    "1/slice_s Hz)"))]
MinProminence = Annotated[float, Field(ge=0, description=(
    "How far in dB a tone must stand above the median within ±1/3 octave to be listed"))]
IdentifySounds = Annotated[bool, Field(description=(
    "Also name the everyday sounds heard and when (speech, typing, whistling, fan, hum…) with a machine-learning "
    "model (CED-Mini, AudioSet's 527 classes; hears 0-8 kHz)"))]
Palette = Annotated[Literal["friture", "inferno", "viridis"], Field(
    description="Picture colours for absolute, tones and unusual: friture (Friture's CMRmap), inferno or viridis")]
LevelUnits = Annotated[Literal["dbhz", "friture"], Field(
    description="Absolute level units: dbhz (dB per Hz re a full-scale sine) or friture (Friture's 'PSD (dB)')")]
AWeighting = Annotated[bool, Field(description="A-weight absolute levels in the picture, like dB(A) (display only)")]
Clean = Annotated[bool, Field(description="Smooth steady parts of the picture, keeping starts/stops/sweeps sharp")]
HideInsignificant = Annotated[bool, Field(
    description="Fade picture pixels not clearly above the background's random spread")]
ChangesRollingS = Annotated[float | None, Field(gt=0, le=300, description=(
    "Changes colours: compare with the last N seconds instead of a frozen baseline"))]
Look = Annotated[Literal["friture", "lab"] | None, Field(description=(
    "A preset that overrides fmin_hz/fmax_hz/spacing/analysis/slice_s and level_units/palette: friture (Friture's "
    "spectrogram: 20 Hz to half the sample rate, PSD (dB)) or lab (50-20000 Hz, dB/Hz, DC blocker)"))]
CpuPriority = Annotated[Literal["below_normal", "normal"], Field(description=(
    "CPU load priority: below_normal (default) keeps the PC smooth; normal loads it harder"))]


@server.tool(structured_output=False)
async def list_devices(every_driver: Annotated[bool, Field(description="Also list MME, DirectSound and WDM-KS routes")] = False) -> dict:
    """Microphones with their sample rates (the default one marked), the default speakers, and the monitors
    with the stripe tones the screen-leak experiment expects on each."""
    return await _cli(["devices", *(["--all"] if every_driver else [])], timeout=60)


@server.tool(structured_output=False)
async def listen(
    seconds: Annotated[float, Field(gt=0, le=600, description="How long to record")] = 5.0,
    device: Annotated[str | None, Field(description="Microphone: index or part of its name (default: Windows default mic)")] = None,
    channel: Annotated[int, Field(ge=1, description="Input channel, 1 = first")] = 1,
    fmin_hz: Hz = 50.0,
    fmax_hz: Annotated[float, Field(ge=1, le=192000, description="Clipped to half the sample rate")] = 20000.0,
    spacing: Spacing = "mel",
    analysis: Analysis = "standard",
    slice_s: SliceS = None,
    tone_hz: Annotated[float | None, Field(gt=0, le=96000, description="Play this steady tone on the speakers while recording")] = None,
    sweep: Annotated[str | None, Field(description="Play a repeating rising sweep FROM:TO[:SECONDS], e.g. 40:20000:10")] = None,
    tone_level_db: Annotated[float, Field(ge=-90, le=-6, description="Tone/sweep loudness, dB below full scale")] = -30.0,
    cpu_load: Annotated[Literal["steady", "pulse"] | None, Field(description="Keep the CPU busy: steady, or pulse busy/idle")] = None,
    load_period_s: Annotated[float, Field(gt=0, le=120, description="Pulse: seconds busy, then as long idle")] = 3.0,
    cpu_priority: CpuPriority = "below_normal",
    peaks: Annotated[int, Field(ge=1, le=50)] = 8,
    min_prominence_db: MinProminence = 10.0,
    timeline_step_s: Annotated[float | None, Field(gt=0, description="Also list the strongest tone every N seconds")] = None,
    identify_sounds: IdentifySounds = False,
    save_audio: Annotated[bool, Field(description="Keep the recording as WAV in recordings/")] = False,
    picture: Annotated[bool, Field(description="Return a spectrogram picture")] = True,
    colors: Colors = None,
    color_range: ColorRange = None,
    palette: Palette = "friture",
    level_units: LevelUnits = "dbhz",
    a_weighting: AWeighting = False,
    clean: Clean = False,
    hide_insignificant: HideInsignificant = False,
    changes_rolling_s: ChangesRollingS = None,
    look: Look = None,
) -> list:
    """Record the microphone and report levels, the strongest tone, distinct tones (note names, prominence_db) and
    a spectrogram picture. cpu_load="pulse" compares busy and idle moments (coil whine shows there); tone_hz or
    sweep plays sound while recording and reports tone_dropouts (tone_hz adds the clock check: tone_measured_hz,
    tone_uncertainty_hz, clock_ppm); identify_sounds names the sounds heard and when."""
    args = ["listen", "--seconds", seconds, "--channel", channel, "--level", tone_level_db]
    if device:
        args.append(f"--device={device}")       # "=": values starting with "-" mustn't read as options
    if tone_hz is not None:
        args += ["--tone", tone_hz]
    if sweep:
        args.append(f"--sweep={sweep}")
    if cpu_load:
        args += ["--load", f"{cpu_load}:{load_period_s}"]
        if cpu_priority != "below_normal":
            args += ["--priority", cpu_priority]
    if save_audio:
        args.append("--save")
    args += _analysis_args(fmin_hz, fmax_hz, spacing, analysis, slice_s, peaks, min_prominence_db, timeline_step_s,
                           identify_sounds, picture, colors, color_range)
    if picture:
        args += _display_flags(palette, level_units, a_weighting, clean, hide_insignificant, changes_rolling_s)
    if look:
        args += ["--look", look]
    return _with_picture(await _cli(args, timeout=seconds + 120))


@server.tool(structured_output=False)
async def analyze_recording(
    path: Annotated[str, Field(description="Audio file (WAV, FLAC, MP3, OGG, M4A) or video (MP4, MOV, MKV, WebM)")],
    start_s: Annotated[float | None, Field(ge=0, description="Start this many seconds in")] = None,
    end_s: Annotated[float | None, Field(gt=0, description="Stop this many seconds in")] = None,
    channel: Annotated[int, Field(ge=1)] = 1,
    fmin_hz: Hz = 50.0,
    fmax_hz: Annotated[float, Field(ge=1, le=192000)] = 20000.0,
    spacing: Spacing = "mel",
    analysis: Analysis = "standard",
    slice_s: SliceS = None,
    peaks: Annotated[int, Field(ge=1, le=50)] = 8,
    min_prominence_db: MinProminence = 10.0,
    timeline_step_s: Annotated[float | None, Field(gt=0)] = None,
    identify_sounds: IdentifySounds = False,
    picture: bool = True,
    colors: Colors = None,
    color_range: ColorRange = None,
    palette: Palette = "friture",
    level_units: LevelUnits = "dbhz",
    a_weighting: AWeighting = False,
    clean: Clean = False,
    hide_insignificant: HideInsignificant = False,
    changes_rolling_s: ChangesRollingS = None,
    look: Look = None,
) -> list:
    """Analyse an audio file or a video's sound track like listen: levels, tones, optional timeline, busy/idle
    comparison when it has CPU-busy markers, sound names (identify_sounds) and a spectrogram picture. Videos also
    get "video" (picture size, frame rate, codecs)."""
    args = ["analyze", "--channel", channel]
    if start_s is not None:
        args += ["--start", start_s]
    if end_s is not None:
        args += ["--end", end_s]
    args += _analysis_args(fmin_hz, fmax_hz, spacing, analysis, slice_s, peaks, min_prominence_db, timeline_step_s,
                           identify_sounds, picture, colors, color_range)
    if picture:
        args += _display_flags(palette, level_units, a_weighting, clean, hide_insignificant, changes_rolling_s)
    if look:
        args += ["--look", look]
    return _with_picture(await _cli(_then(args, path), timeout=300))


@server.tool(structured_output=False)
async def list_recordings() -> dict:
    """The lab's saved recordings (newest first), with length, sample rate and whether markers exist."""
    return await _cli(["recordings"], timeout=60)


@server.tool(structured_output=False)
async def monitor_summary(
    since: Annotated[str, Field(description="Start: ISO time (2026-11-04T09:00), '90s', '30m', '2h', '3d', 'today', "
                                            "'yesterday' or 'now'")] = "today",
    until: Annotated[str | None, Field(description="End (same forms; default now)")] = None,
) -> dict:
    """What the Room monitor logged between since and until: events, groups, steady sources, line changes,
    CPU/GPU/fan correlations (when logged) and storage."""
    args = ["monitor", "summary", f"--since={since}"]
    if until:
        args.append(f"--until={until}")
    return await _cli(args, timeout=120)


@server.tool(structured_output=False)
async def room_map(
    session: Annotated[str, Field(description="Session name or folder from recordings/maps, part of the name, "
                                              "'latest', or '' to list the sessions")] = "latest",
    picture: Annotated[bool, Field(description="Draw the heatmap picture")] = True,
    drift_correction: Annotated[bool, Field(description="Correct the drift between separate input and output clocks "
                                                        "(rate and latency); turn off only to compare")] = True,
) -> list:
    """Rebuild a saved room map without playing sound: mic positions, quality, echoes, walls, ceiling, heatmap."""
    args = ["map"]
    if session and picture:
        args.append("--png")
    if not drift_correction:
        args.append("--no-drift-correction")
    return _with_picture(await _cli(_then(args, session) if session else args, timeout=600))


@server.tool(structured_output=False)
async def gain_finder(
    session: Annotated[str, Field(description="Session name or folder from recordings/gain, part of the name, "
                                              "'latest', or '' to list the saved runs")] = "latest",
) -> dict:
    """Re-analyse a saved Gain finder run: the recommended gain-knob mark, why, and each mark's numbers."""
    return await _cli(_then(["gain"], session) if session else ["gain"], timeout=120)


@server.tool(structured_output=False)
async def doppler_pass(
    path: Annotated[str, Field(description="Audio file (WAV, FLAC, MP3, OGG, M4A) or video (MP4, MOV, MKV, WebM) "
                                           "with something passing by")],
    start_s: Annotated[float | None, Field(ge=0, description="Look from this many seconds in")] = None,
    end_s: Annotated[float | None, Field(gt=0, description="Look up to this many seconds in")] = None,
    fmin_hz: Annotated[float, Field(ge=20, le=96000, description="Lowest pitch of the line to follow")] = 80.0,
    fmax_hz: Annotated[float, Field(ge=20, le=96000, description="Highest pitch of the line to follow")] = 4000.0,
    siren: Annotated[bool, Field(description="The source wails (a siren): the top of each wail cycle is the "
                                             "reference pitch, so the wail itself isn't counted as Doppler")] = False,
    harmonics: Annotated[bool, Field(description="Follow the line's harmonics too and fit them jointly")] = True,
    channel: Annotated[int, Field(ge=1)] = 1,
    dedoppler_out: Annotated[str | None, Field(description=(
        "Also write the stretch steadied (as if the source stood still) as a WAV here; '' = a new file in the "
        "lab's recordings folder. Never overwrites."))] = None,
) -> dict:
    """Speed and closest distance of a source passing the microphone (car, train, siren…), from the drop in its
    pitch. It follows the strongest continuous line within start_s-end_s and fmin_hz-fmax_hz and fits a
    steady-speed, straight-line pass, allowing for the sound's travel time (true pitch, speed, closest distance
    and when)."""
    args = ["doppler", "--channel", channel, "--fmin", fmin_hz, "--fmax", fmax_hz,
            "--harmonics" if harmonics else "--no-harmonics"]
    if start_s is not None:
        args += ["--start", start_s]
    if end_s is not None:
        args += ["--end", end_s]
    if siren:
        args.append("--siren")
    if dedoppler_out is not None:
        args.append(f"--dedoppler-out={dedoppler_out}" if dedoppler_out else "--dedoppler-out")
    return await _cli(_then(args, path), timeout=300)


@server.tool(structured_output=False)
async def hum_match(
    path: Annotated[str, Field(description="Audio file (WAV, FLAC, MP3, OGG, M4A) or video (MP4, MOV, MKV, WebM) "
                                           "with audible mains hum")],
    channel: Annotated[int, Field(ge=1, description="Input channel, 1 = first")] = 1,
    mains_hz: Annotated[float, Field(description="Mains frequency: 60 (Americas) or 50")] = 60.0,
    since: Annotated[str | None, Field(description=(
        "Search the hum log from: ISO time, '90s', '30m', '2h', '3d', 'today', 'yesterday' or 'now' "
        "(default: the whole log)"))] = None,
    until: Annotated[str | None, Field(description="Search the hum log up to (same forms; default now)")] = None,
) -> dict:
    """When a recording was made: its mains-hum frequency trace matched against the Room monitor's hum log."""
    args = ["hum", "match", "--channel", channel, "--mains", mains_hz]
    if since:
        args.append(f"--since={since}")
    if until:
        args.append(f"--until={until}")
    return await _cli(_then(args, path), timeout=600)


@server.tool(structured_output=False)
async def hum_line(
    path: Annotated[str, Field(description="Audio file (WAV, FLAC, MP3, OGG, M4A) or video (MP4, MOV, MKV, WebM), "
                                           "about a minute or more")],
    line_hz: Annotated[float, Field(gt=0, description="The line's frequency in Hz (e.g. 120)")],
    channel: Annotated[int, Field(ge=1, description="Input channel, 1 = first")] = 1,
    mains_hz: Annotated[float, Field(description="Mains frequency: 60 (Americas) or 50")] = 60.0,
) -> dict:
    """Whether a line moves with the mains grid (mains-locked) or not (a motor or fan)."""
    return await _cli(_then(["hum", "line", "--hz", line_hz, "--channel", channel, "--mains", mains_hz], path),
                      timeout=300)


@server.tool(structured_output=False)
async def call_quality(
    path: Annotated[str, Field(description="Audio file (WAV, FLAC, MP3, OGG, M4A) or video (MP4, MOV, MKV, WebM)")],
    start_s: Annotated[float | None, Field(ge=0, description="Start this many seconds in")] = None,
    end_s: Annotated[float | None, Field(gt=0, description="Stop this many seconds in (at most 600 s per comparison)")] = None,
    channel: Annotated[int, Field(ge=1)] = 1,
    picture: Annotated[bool, Field(description="Draw the five spectrograms side by side")] = True,
    fmin_hz: Hz = 50.0,
    fmax_hz: Annotated[float, Field(ge=1, le=192000)] = 20000.0,
    spacing: Spacing = "mel",
    colors: Annotated[Literal["absolute", "tones", "changes", "unusual"], Field(
        description="Picture colouring (default absolute: loudness)")] = "absolute",
    color_range: ColorRange = None,
    palette: Palette = "friture",
) -> list:
    """Compare a recording with how it comes through Opus 64/32/16 kbps (calls) and MP3 128 kbps: achieved
    bitrate, size, effective bandwidth and signal-to-error per version, and the spectrograms side by side."""
    args = ["compare", "--channel", channel]
    if start_s is not None:
        args += ["--start", start_s]
    if end_s is not None:
        args += ["--end", end_s]
    if picture:
        args += ["--png", "--fmin", fmin_hz, "--fmax", fmax_hz, "--scale", spacing, "--colors", colors,
                 "--palette", palette]
        if color_range:
            args.append(f"--range={color_range}")
    return _with_picture(await _cli(_then(args, path), timeout=600))


@server.tool(structured_output=False)
async def play_tone(
    freq_hz: Annotated[float, Field(gt=0, le=96000)] = 1000.0,
    seconds: Annotated[float, Field(gt=0, le=120)] = 2.0,
    level_db: Annotated[float, Field(ge=-90, le=-6, description="dB below full scale; keep it low")] = -30.0,
    sweep: Annotated[str | None, Field(description="FROM:TO[:SECONDS] to play a rising sweep instead")] = None,
    large_buffer: Annotated[bool, Field(description="Larger tone buffer (0.2 s): fewer dropouts when the PC is busy, "
                                                    "but sound starts and stops 0.2 s later")] = False,
) -> dict:
    """Play a steady tone (or a rising sweep) on the default speakers. The result's dropouts counts speaker
    underruns while it played (0 is right)."""
    args = ["tone", "--freq", freq_hz, "--seconds", seconds, "--level", level_db]
    if sweep:
        args.append(f"--sweep={sweep}")
    if large_buffer:
        args += ["--large-buffer"]
    return await _cli(args, timeout=seconds + 60)


ChatLanes = Annotated[Literal[tuple(chat.LANE_COUNTS)], Field(description=(
    "How many lanes the 18-20 kHz band is split into; everyone in the chat must use the same"))]


@server.tool(structured_output=False)
async def chat_send(
    text: Annotated[str, Field(min_length=1, description=f"The message, up to {chat.MAX_BYTES} bytes as UTF-8")],
    lanes: ChatLanes = 2,
    lane: Annotated[int, Field(ge=1, le=max(chat.LANE_COUNTS), description="Your lane, 1 = first")] = 1,
    mode: Annotated[Literal[chat.MODES], Field(description=(
        "fast, or far: slower, but decodes from much quieter sound"))] = "fast",
    level_db: Annotated[float, Field(ge=-90, le=-6, description="dB below full scale; keep it low")] = -30.0,
    listen: Annotated[bool, Field(description=(
        "Also record the mic while sending (and 1 s after) and report heard_back, snr_db, spare_db and "
        "snr_at_least"))] = False,
) -> dict:
    """Secret chat: play a short text message on the default speakers as 18-20 kHz sound (inaudible to most
    adults, but it can bother pets; keep it quiet and short). Returns the on-air seconds and the lane's band;
    listen=True is a range test: whether the mic decoded it back and with how much to spare."""
    try:
        seconds = chat.Plan(lanes).seconds(text, mode)
    except chat.ChatError:
        seconds = 0.0                           # the command line reports what's wrong before playing
    args = ["chat", "send", "--lanes", lanes, "--lane", lane, "--mode", mode, "--level", level_db]
    if listen:
        args.append("--listen")
    return await _cli(_then(args, text), timeout=seconds + 60)


@server.tool(structured_output=False)
async def chat_listen(
    seconds: Annotated[float, Field(gt=0, le=600, description="How long to listen")] = 10.0,
    lanes: ChatLanes = 2,
) -> dict:
    """Secret chat: record the microphone and return the text messages decoded from 18-20 kHz sound on every
    lane (each with its lane, mode, start/end time, snr_db and spare_db)."""
    return await _cli(["chat", "listen", "--seconds", seconds, "--lanes", lanes], timeout=seconds + 60)


@server.tool(structured_output=False)
async def chat_decode(
    path: Annotated[str, Field(description="Audio file (WAV, FLAC, MP3, OGG, M4A) or video (MP4, MOV, MKV, WebM)")],
    lanes: Annotated[Literal[tuple(chat.LANE_COUNTS)] | None, Field(description=(
        "The chat's lane count; default: try each"))] = None,
) -> dict:
    """Secret chat: the text messages in a recording's 18-20 kHz sound (channels mixed), each with its lane,
    mode, start/end time, snr_db and spare_db."""
    args = ["chat", "decode"]
    if lanes is not None:
        args += ["--lanes", lanes]
    return await _cli(_then(args, path), timeout=600)


@server.tool(structured_output=False)
async def run_zebra_experiment(
    screen: Annotated[int | None, Field(ge=1, description="Monitor number from list_devices; default = first non-main")] = None,
    hold_s: Annotated[float, Field(ge=1, le=30, description="Seconds per stripe pattern")] = 4.0,
    cycles: Annotated[int, Field(ge=1, le=5, description="Times through all 6 patterns")] = 1,
    device: str | None = None,
    channel: Annotated[int, Field(ge=1)] = 1,
    save_audio: bool = True,
    picture: bool = True,
    palette: Palette = "friture",
    level_units: LevelUnits = "dbhz",
    a_weighting: AWeighting = False,
    clean: Clean = False,
    hide_insignificant: HideInsignificant = False,
) -> list:
    """Screen side-channel ('zebra') experiment after Genkin et al., "Synesthesia" (IEEE S&P 2019): it SHOWS
    FULL-SCREEN BLACK/WHITE STRIPES on the chosen monitor for 6 × hold_s × cycles seconds while recording, then
    reports for each stripe size whether a tone appeared where the monitor's row rate predicts (rows ÷ stripe
    period × refresh rate) and how it compares with a plain white screen. Run it only when the user asks; Esc
    stops it early."""
    args = ["zebra", "--hold", hold_s, "--cycles", cycles, "--channel", channel]
    if screen:
        args += ["--screen", screen]
    if device:
        args.append(f"--device={device}")
    if save_audio:
        args.append("--save")
    if picture:
        args.append("--png")
        args += _display_flags(palette, level_units, a_weighting, clean, hide_insignificant, None)
    return _with_picture(await _cli(args, timeout=6 * hold_s * cycles + 120))


RunnableExperiment = Literal[tuple(e.key for e in EXPERIMENTS if e.protocol is not None)]
SpoofShape = Literal[tuple(s.key for s in READY)]


@server.tool(structured_output=False)
async def run_experiment(
    experiment: Annotated[RunnableExperiment, Field(description=(
        "pitch: sing/quiet; sweep: a quiet rising tone; hum: mic near/away from a device; zebra: full-screen "
        "stripes; whine and fan: CPU busy/idle; sonar: a 19 kHz tone while the user waves; spoof: a fake sound; "
        "transmitter: sends text through the CPU load and decodes it"))],
    rounds: Annotated[int | None, Field(ge=2, le=20, description="On/off rounds; default the experiment's")] = None,
    on_s: Annotated[float | None, Field(ge=1, le=300, description="Seconds on per round")] = None,
    off_s: Annotated[float | None, Field(ge=1, le=300, description="Seconds off per round")] = None,
    baseline_s: Annotated[float | None, Field(ge=0, le=120, description="Seconds of baseline first")] = None,
    device: Annotated[str | None, Field(description="Microphone: index or part of its name (default: Windows default mic)")] = None,
    channel: Annotated[int, Field(ge=1)] = 1,
    screen: Annotated[int | None, Field(ge=1, description="zebra: monitor number from list_devices")] = None,
    stripes_px: Annotated[Literal[8, 16, 24, 32, 40], Field(description="zebra: stripe period in pixels")] = 16,
    spoof_shape: Annotated[SpoofShape | None, Field(description=(
        "spoof: what to play with default settings (default keys; text writes HELLO into the spectrogram)"))] = None,
    picture: Annotated[bool, Field(description="Return a spectrogram picture")] = True,
    save: Annotated[bool, Field(description="Keep the recording, markers and result in recordings/")] = True,
    cpu_priority: CpuPriority = "below_normal",
    palette: Palette = "friture",
    level_units: LevelUnits = "dbhz",
    a_weighting: AWeighting = False,
    clean: Clean = False,
    hide_insignificant: HideInsignificant = False,
    changes_rolling_s: ChangesRollingS = None,
    text: Annotated[str | None, Field(max_length=32, description=(
        "transmitter: the message to send (default HI; up to 32 bytes)"))] = None,
    bit_s: Annotated[float | None, Field(ge=0.5, le=5, description="transmitter: seconds a bit (default 1)")] = None,
) -> list:
    """Run a guided experiment (a baseline, then the stimulus switched on and off for several rounds while
    recording) and return the pitches that followed that rhythm (dB change, rounds followed, delay and ramp after
    each switch, likely cause), hum lines whose pitch moved (fans), a plain-English verdict, each phase's
    start/end and task, and a picture. Person experiments (pitch, hum, sonar) need the user to do each phase's
    task; run it only when the user asks."""
    p = BY_KEY[experiment].protocol
    if p.pattern is not None and (text is not None or bit_s is not None):   # the message sets the run's length
        try:
            p = transmitter.protocol_for(p, text, bit_s)
        except ValueError:
            pass                                # the command line reports a bad message
    changes = {k: v for k, v in (("rounds", rounds), ("on_s", on_s), ("off_s", off_s), ("baseline_s", baseline_s))
               if v is not None}
    seconds = dataclasses.replace(p, **changes).seconds
    args = ["run", experiment, "--channel", channel, "--stripes", stripes_px]
    for flag, value in (("--rounds", rounds), ("--on", on_s), ("--off", off_s), ("--baseline", baseline_s),
                        ("--device", device), ("--screen", screen), ("--shape", spoof_shape), ("--text", text),
                        ("--bit-s", bit_s)):
        if value is not None:
            args.append(f"{flag}={value}")      # "=": values starting with "-" (text, device) stay values
    if not save:
        args.append("--no-save")
    if cpu_priority != "below_normal":
        args += ["--priority", cpu_priority]
    if not picture:
        args.append("--no-png")
    else:
        args += _display_flags(palette, level_units, a_weighting, clean, hide_insignificant, changes_rolling_s)
    return _with_picture(await _cli(args, timeout=seconds + 120))


def main() -> int:
    server.run("stdio")
    return 0
