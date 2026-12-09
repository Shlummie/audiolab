"""Audio Lab's command line, for people and AI agents. Every command prints one JSON object on stdout;
on failure it prints {"error": "..."} and exits with code 1.

  audiolab                          open the app (also: audiolab gui [recording …], audiolab FILE)
  audiolab devices                  microphones, speakers and monitors
  audiolab listen --seconds 5       record the mic and report its tones (--png saves a picture, --sounds names
                                    the sounds with a machine-learning model)
  audiolab analyze FILE             the same report for a recording or a video's sound track (every FILE
                                    command takes videos; analyze adds the video's picture size and frame rate)
  audiolab recordings               the lab's saved recordings
  audiolab tone --freq 1000         play a tone or a sweep on the speakers
  audiolab zebra --screen 2         screen-leak experiment: full-screen stripes on that monitor
  audiolab run whine                a guided experiment: a baseline, then the stimulus on and off for several
                                    rounds, and what followed that rhythm, in plain English
  audiolab doppler FILE             how fast a passing source went and how close it came, from its pitch drop
                                    (--siren for a wailing siren; --dedoppler-out writes the sound steadied)
  audiolab monitor --since 2h       what the Room monitor logged: events, groups, steady sounds, storage
                                    (monitor discover --day YYYY-MM-DD: hourly levels and rhythms)
  audiolab map latest --png         rebuild a saved room map (mic spots, walls, ceiling, heatmap) without sound
                                    (map with no session lists them; capturing happens in the app)
  audiolab compare FILE --png       call quality: the sound through Opus 64/32/16 kbps and MP3 128 kbps, with
                                    bitrate, size, bandwidth and signal-to-error of each, pictures side by side
  audiolab hum match FILE           when a recording was made, from its mains hum and the Room monitor's hum log
                                    (hum line FILE --hz 120: does that line follow the mains grid?)
  audiolab gain latest              re-analyse a saved Gain finder run: which gain-knob mark to use and why
                                    (gain with no session lists them; recording happens in the app)
  audiolab chat send "hello"        secret chat: the text as quiet 18-20 kHz sound on the speakers (--listen also
                                    records the mic to check it came back); chat listen --seconds 10 decodes the
                                    messages the mic hears; chat decode FILE the messages in a recording
                                    (snr_at_least true: snr_db hit its 30 dB cap, so it and spare_db are lower bounds)
  audiolab doom                     Doom through sound: the game's world and state reach the screen only through a
                                    sound modem, controls come back as button tones from a controller app (a window)
  audiolab setup                    (re)create shortcuts and the agent MCP config for this folder
  audiolab mcp                      run the MCP server on stdio
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

COMMANDS = ("gui", "devices", "listen", "analyze", "recordings", "tone", "zebra", "run", "setup", "mcp", "doppler",
            "monitor", "map", "compare", "hum", "gain", "chat", "doom")
CHAT_TAIL_S = 1.0         # chat send --listen keeps recording this long after the message ends
CHAT_LEVEL_DB = (-90.0, -6.0)   # chat send --level, as the MCP tool (the app's slider stops at -10, quieter is enough)
FILE_HELP = "a sound file (WAV, FLAC, MP3, OGG, M4A...) or a video (MP4, MOV, MKV, WebM...: its sound track)"


def _view_args(p: argparse.ArgumentParser, fmin: float = 50.0, fmax: float = 20000.0) -> None:
    g = p.add_argument_group("analysis")
    g.add_argument("--fmin", type=float, default=fmin,
                   help=f"lowest frequency in Hz (default {fmin:g}; the app offers 20, 50 or 100)")
    g.add_argument("--fmax", type=float, default=fmax,
                   help=f"highest frequency in Hz, clipped to half the sample rate (default {fmax:g})")
    g.add_argument("--scale", choices=("mel", "log", "even"), default="mel",
                   help="frequency spacing in the picture: mel (like hearing, default), log (every octave the same "
                        "room) or even (every Hz the same room)")
    g.add_argument("--analysis", choices=("standard", "detail"), default="standard",
                   help="standard: 85 ms slices everywhere (default); detail: one band per octave, ~300 ms slices at "
                        "50 Hz shrinking smoothly to ~20 ms at 20 kHz")
    g.add_argument("--window", type=float,
                   help="one slice length in seconds for the whole picture, instead of --analysis "
                        "(pitch detail 1/WINDOW Hz)")
    g.add_argument("--peaks", type=int, default=8, help="how many distinct tones to list (default 8)")
    g.add_argument("--min-prominence", type=float, default=10.0, metavar="DB",
                   help="how far in dB a tone must stand above the median within ±1/3 octave to be listed "
                        "(default 10)")
    g.add_argument("--timeline", type=float, metavar="STEP_S", help="also list the strongest tone every STEP_S seconds")
    g.add_argument("--sounds", action="store_true",
                   help="also name the sounds heard and when, with a machine-learning model (CED-Mini, AudioSet's "
                        "527 classes; hears 0-8 kHz; downloads 11 MB once)")
    g.add_argument("--look", choices=("friture", "lab"),
                   help="a preset that overrides --fmin/--fmax/--scale/--analysis/--window, --units and --palette: "
                        "friture (Friture's spectrogram: 20 Hz to half the sample rate, mel, 4096-sample slices at "
                        "48 kHz, no DC blocker, PSD (dB)) or lab (50-20000 Hz, mel, standard, 10 Hz DC blocker, "
                        "dB/Hz). Default: no look")
    _picture_args(p)


def _picture_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("picture")
    g.add_argument("--png", nargs="?", const="", metavar="PATH",
                   help="save the spectrogram picture (default folder: pictures/)")
    g.add_argument("--colors", choices=("absolute", "tones", "changes", "unusual"),
                   help="absolute: loudness (dB/Hz); tones: dB above nearby pitches (±1/3 octave); changes: dB "
                        "louder (red) or quieter (blue) than a frozen baseline, the recording's 'baseline' marker or "
                        "else its first 5 s; unusual: dB above normal (the Room monitor's learnt normal for the hour "
                        "the recording began, else the recording's own 20th percentile per pitch; at or below normal "
                        "is black). Default: changes if the recording has a baseline marker, tones for zebra and "
                        "CPU-load captures, otherwise absolute (compare: absolute)")
    g.add_argument("--range", metavar="LO:HI|fit|auto",
                   help="colour range: LO:HI in dB, 'fit' (set once from the picture: about the 1st to 99.9th "
                        "percentile, rounded out to 10 dB) or 'auto' (the top 5 dB above the picture's loudest value; "
                        "absolute 100 dB deep, the others keep their standard width). "
                        "Defaults: absolute -140:0, tones 6:40, changes -20:20, unusual 0:30")
    _display_args(g)


def _display_args(g) -> None:
    """Display options for pictures (display.py): what is drawn, never the analysis."""
    g.add_argument("--palette", choices=("friture", "inferno", "viridis"), default="friture",
                   help="colours for absolute, tones and unusual: friture (Friture's CMRmap, default), inferno or "
                        "viridis (even brightness steps); changes keeps its blue/red")
    g.add_argument("--units", choices=("dbhz", "friture"), default="dbhz",
                   help="absolute level units: dbhz (dB per Hz re a full-scale sine, default) or friture (Friture's "
                        "'PSD (dB)', +0.41 dB at the standard analysis and 48 kHz)")
    g.add_argument("--a-weight", action="store_true",
                   help="A-weight absolute levels, like a sound-level meter's dB(A) (display only)")
    g.add_argument("--clean", action="store_true",
                   help="smooth steady parts of the picture, keeping starts, stops and sweeps sharp")
    g.add_argument("--hide-insignificant", action="store_true",
                   help="fade pixels not clearly above the background's random spread")
    g.add_argument("--changes-rolling", nargs="?", type=float, const=10.0, metavar="SECONDS",
                   help="changes colours: compare with the last SECONDS (default 10) instead of a frozen baseline")


def _display(args):
    from .display import Display
    from .lab import LabError
    rolling = getattr(args, "changes_rolling", None)
    if rolling is not None and not rolling > 0:
        raise LabError("--changes-rolling needs a number of seconds above 0")
    d = Display(palette=args.palette, units=args.units, a_weight=args.a_weight, clean=args.clean,
                hide_insignificant=args.hide_insignificant, changes_rolling=rolling is not None,
                rolling_s=float(rolling) if rolling is not None else 10.0)
    if getattr(args, "look", None):                                 # the look's units and palette
        from .looks import display_for
        return display_for(args.look, d)
    return d


def _save_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--save", nargs="?", const="", metavar="PATH",
                   help="save the recording as WAV plus a markers file (default folder: recordings/)")


def _input_args(p: argparse.ArgumentParser, when: str = "") -> None:
    """--device, --channel, --rate; `when` notes in their help when they apply (e.g. " (with --listen)")."""
    p.add_argument("--device", help=f"microphone{when}: index or part of its name (default: Windows default mic)")
    p.add_argument("--channel", type=int, default=1, help=f"input channel{when}, 1 = first (default 1)")
    p.add_argument("--rate", type=int, help=f"sample rate in Hz{when} (default: the highest the device supports)")


def _tone_args(p: argparse.ArgumentParser, freq_flag: str) -> None:
    p.add_argument(freq_flag, type=float, metavar="HZ", dest="freq",
                   **({"default": 1000.0} if freq_flag == "--freq" else {}),
                   help="steady tone frequency in Hz" + (" (default 1000)" if freq_flag == "--freq" else ""))
    p.add_argument("--sweep", metavar="FROM:TO[:SECONDS]",
                   help="a repeating rising sweep instead (e.g. 40:20000:10)")
    p.add_argument("--level", type=float, default=-30.0,
                   help="loudness in dB below full scale, -6 at most (default -30). Keep speakers low.")
    p.add_argument("--large-buffer", action="store_true",
                   help="larger tone buffer (0.2 s): fewer dropouts when the PC is busy, but sound starts and stops "
                        "0.2 s later")


def _view(args):
    from .dsp import CUSTOM, ViewSettings
    if getattr(args, "look", None):                                 # the look's analysis settings
        from .looks import view_for
        return view_for(args.look)
    return ViewSettings(fmin=args.fmin, fmax=args.fmax, scale=args.scale,
                        analysis=CUSTOM if args.window else args.analysis, window_s=args.window or 0.05)


def _tone(args):
    from .experiments import ToneSetup
    from .lab import LabError
    if args.sweep:
        try:
            parts = [float(v) for v in args.sweep.split(":")]
            lo, hi = parts[0], parts[1]
            span = parts[2] if len(parts) > 2 else 10.0
        except (ValueError, IndexError) as e:
            raise LabError("--sweep needs FROM:TO or FROM:TO:SECONDS, e.g. 40:20000:10") from e
        if not span >= 0.5:                     # the player's shortest sweep
            raise LabError("--sweep: SECONDS must be at least 0.5")
        return ToneSetup(sweep=True, sweep_from=lo, sweep_to=hi, sweep_s=span, level_db=args.level,
                         large_buffer=args.large_buffer)
    if args.freq is not None:
        return ToneSetup(sweep=False, freq=args.freq, level_db=args.level, large_buffer=args.large_buffer)
    return None


def _marked_baseline(cap) -> tuple[float, float] | None:
    """The recording's "baseline" marker span (experiment runs), if it has one."""
    return next(((m.start, m.end) for m in cap.markers if m.label == "baseline" and m.end is not None), None)


def _picture(args, cap, view, result: dict, tag: str, default: str, note: str = "") -> None:
    if args.png is None:
        return
    from datetime import datetime, timedelta

    from . import lab
    from .colour_modes import monitor_normal, recording_start
    from .dsp import BASELINE_S, CHANGES, DEFAULT_RANGES, MODE_KEYS, UNUSUAL
    from .lab import LabError
    marked = _marked_baseline(cap)
    mode = MODE_KEYS.index(args.colors or ("changes" if marked else default))
    colours: dict = {"mode": mode, "display": _display(args)}
    if args.range and args.range.strip().lower() in ("fit", "auto"):
        colours["range"] = args.range.strip().lower()
    elif args.range:
        try:
            lo, hi = (float(v) for v in args.range.split(":"))
        except ValueError as e:
            raise LabError("--range needs LO:HI in dB (e.g. -140:0), 'fit' or 'auto'") from e
        if hi <= lo:
            raise LabError("--range: HI has to be above LO")
        colours["range"] = (lo, hi)
    if mode == CHANGES:
        colours["baseline"] = marked or (0.0, min(BASELINE_S, cap.duration))
        result["picture_baseline_s"] = [round(v, 3) for v in colours["baseline"]]
    if mode == UNUSUAL:                         # the Room monitor's normal, else the recording's own
        if cap.source.startswith("file: "):     # the whole file's start, then --start's offset into it
            began = recording_start(cap.source[len("file: "):], cap.file_duration_s or cap.duration)
            start = began + timedelta(seconds=cap.offset_s) if began is not None else None
        else:
            start = datetime.now() - timedelta(seconds=cap.duration)
        found = monitor_normal(start) if start is not None else None
        if found is not None:
            colours["normal"] = found
            result["picture_normal_for"] = start.isoformat(timespec="seconds")
        result["picture_normal"] = "monitor" if found is not None else "recording"
    result["png"] = str(lab.render_png(cap, view, colours, args.png or None, tag, note, result.get("sounds")))
    result["picture_colors"] = MODE_KEYS[mode]
    result["picture_range_db"] = list(colours["range"]) if isinstance(colours.get("range"), tuple) else \
        list(DEFAULT_RANGES[mode]) if "range" not in colours else colours["range"]
    result["picture_display"] = colours["display"].to_dict()


def _check_save(args) -> None:
    """An explicit --save PATH, checked (and .wav added) before recording, so a bad name can't lose the recording."""
    from . import lab
    if getattr(args, "save", None):
        args.save = str(lab.wav_path(args.save))


def _check_png(args) -> None:
    """An explicit --png PATH, checked (and .png added) before any work: pictures are saved as PNG."""
    from .lab import LabError
    path = getattr(args, "png", None)
    if not isinstance(path, str) or not path:
        return
    out = Path(path)
    if not out.name or out.name in (".", ".."):          # ".", "..", "C:\\": a folder, no file name
        raise LabError(f"Pictures are saved as PNG: pick a .png file name, not a folder ({path}).")
    if not out.suffix:
        out = out.with_name(out.name + ".png")
    if out.suffix.lower() != ".png":
        raise LabError(f"Pictures are saved as PNG: pick a .png name ({out.name}).")
    args.png = str(out)


def _save(args, cap, result: dict, tag: str) -> None:
    from . import lab
    if getattr(args, "save", None) is not None:
        result["wav"] = str(lab.save_capture(cap, tag, args.save or None))


# ---- commands ------------------------------------------------------------------------------------

def cmd_devices(args) -> dict:
    from . import lab
    return lab.devices_report(every_driver=args.all, with_screens=not args.no_screens)


def cmd_listen(args) -> dict:
    from . import lab
    from .lab import LabError
    load, period = None, 3.0
    if args.load:
        kind, _, value = args.load.partition(":")
        try:
            period = float(value) if value else 3.0
        except ValueError:
            period = 0.0
        if kind not in ("steady", "pulse") or not period > 0:
            raise LabError("--load is steady or pulse[:SECONDS] with SECONDS > 0")
        load = kind
    tone = _tone(args)
    _check_save(args)
    cap = lab.capture(args.seconds, args.device, args.channel, args.rate, tone, load, period, args.priority)
    view = _view(args)
    result = lab.analyze(cap, view, args.peaks, args.min_prominence, args.timeline)
    if load:
        result["load_priority"] = args.priority
    if tone is not None:                    # clock check: the played tone as the mic heard it, and dropouts
        from .clockcheck import listen_fields
        result["tone_dropouts"] = cap.tone_dropouts
        if not tone.sweep:
            result.update(listen_fields(cap.samples, cap.fs, tone.freq))
    if args.sounds:
        result["sounds"] = lab.recognize_sounds(cap)
    _save(args, cap, result, "listen")
    _picture(args, cap, view, result, "listen", "tones" if load else "absolute")
    return result


def cmd_analyze(args) -> dict:
    from . import lab, video
    from .lab import LabError
    cap = lab.load_file(args.file, args.channel, args.start, args.end)
    view = _view(args)
    result = lab.analyze(cap, view, args.peaks, args.min_prominence, args.timeline)
    if video.is_video_path(args.file):
        try:
            info = video.probe(args.file)
        except video.VideoError as e:
            raise LabError(str(e)) from e
        if info.has_video:
            result["video"] = info.to_dict()
    if args.sounds:
        result["sounds"] = lab.recognize_sounds(cap)
    busy = any(m.label == "CPU busy" and m.end is not None for m in cap.markers)
    _picture(args, cap, view, result, Path(args.file).stem, "tones" if busy else "absolute")
    return result


def cmd_recordings(args) -> dict:
    from . import lab
    return lab.list_recordings()


def cmd_tone(args) -> dict:
    from . import lab
    return lab.play(_tone(args), args.seconds)


def cmd_zebra(args) -> dict:
    from . import lab
    from .dsp import DETAIL, EVEN, ViewSettings
    _check_save(args)
    cap, report = lab.zebra(args.screen, args.hold, args.cycles, args.device, args.channel, args.rate)
    _save(args, cap, report, "screen zebra")
    _picture(args, cap, ViewSettings(1000, cap.fs / 2, scale=EVEN, analysis=DETAIL), report, "screen zebra",
             "tones", f"Stripes on screen {report['screen']['number']}")
    return report


def cmd_run(args) -> dict:
    from . import runs
    return runs.run_experiment(args.experiment, args.rounds, args.on, args.off, args.baseline, args.device,
                               args.channel, args.rate, args.screen, args.stripes, args.shape,
                               save=not args.no_save, picture=not args.no_png, display=_display(args),
                               priority=args.priority, text=args.text, bit_s=args.bit_s)


def cmd_setup(args) -> dict:
    from . import integration
    out: dict = {}
    if not args.no_shortcuts:
        folders = [integration.PROJECT] + [Path(p) for p in args.launchers]
        out["shortcuts"] = integration.make_shortcuts(folders)
    if not args.no_mcp:
        out["mcp_configs"] = integration.write_mcp_configs()
        out["mcp_server"] = integration.mcp_entry()
    return out


def cmd_doppler(args) -> dict:
    from . import audio_io, doppler, lab, paths
    from .lab import LabError
    cap = lab.load_file(args.file, args.channel)
    named = lab.wav_path(args.dedoppler_out) if args.dedoppler_out else None   # checked before the slow part
    if named is not None and named.exists():
        raise LabError(f"{named} already exists; pick a new name (nothing is overwritten).")
    try:
        result, dd = doppler.analyse(cap.samples, cap.fs, start=args.start, end=args.end, fmin=args.fmin,
                                     fmax=args.fmax, siren=args.siren, harmonics=args.harmonics,
                                     dedoppler_audio=args.dedoppler_out is not None)
    except doppler.DopplerError as e:
        raise LabError(str(e)) from e
    result["file"] = str(Path(args.file).resolve())
    result.update(lab.non_finite_fields(cap))
    if dd is not None:
        if named is not None:                   # again, now: another run may have taken the name meanwhile
            named.parent.mkdir(parents=True, exist_ok=True)
            try:
                named.open("xb").close()
            except FileExistsError:
                raise LabError(f"{named} already exists; pick a new name (nothing is overwritten).") from None
        out = named or audio_io.capture_path(paths.RECORDINGS, f"{Path(args.file).stem} de-Doppler", ".wav")
        with audio_io.removed_on_error(out):   # claimed above: a failed write leaves no empty file
            audio_io.write_wav(out, dd.audio, dd.fs)
        result["dedoppler"]["wav"] = str(out.resolve())
    return result


def cmd_monitor(args) -> dict:
    from . import monitor
    from .lab import LabError
    try:
        if args.action == "discover":
            return monitor.discovery(args.day)
        return monitor.summary(monitor.parse_since(args.since), monitor.parse_since(args.until) if args.until else None)
    except ValueError as e:
        raise LabError(str(e)) from e


def cmd_map(args) -> dict:
    from . import roommap
    from .lab import LabError
    try:
        if not args.session:
            return {"sessions": roommap.sessions()}
        session = roommap.Session.load(args.session)
        result = session.analyse(drift_correction=not args.no_drift_correction, png=args.png,
                                 save=False)     # read-only: the app may be adding spots to session.json
    except roommap.RoomMapError as e:
        raise LabError(str(e)) from e
    return {"session": str(session.folder), **result.to_dict(curves=args.curves)}


def cmd_hum(args) -> dict:
    from . import humlog, lab
    from .lab import LabError
    try:
        if args.action == "summary":
            from . import monitor
            return humlog.summary(monitor.parse_since(args.since or "today"),
                                  monitor.parse_since(args.until) if args.until else None)
        if not args.file:
            raise LabError(f"hum {args.action} needs a sound or video file.")
        cap = lab.load_file(args.file, args.channel)
        out = {"file": str(Path(args.file).resolve()), **lab.non_finite_fields(cap)}
        if args.action == "line":
            if args.hz is None:
                raise LabError("hum line needs --hz (the line's frequency, e.g. 120).")
            return {**out, **humlog.follows_grid(cap.samples, cap.fs, args.hz, args.mains)}
        since = until = None
        if args.since or args.until:
            from . import monitor
            since = monitor.parse_since(args.since) if args.since else None
            until = monitor.parse_since(args.until) if args.until else None
        trace = humlog.hum_trace(cap.samples, cap.fs, args.mains)
        return {**out, **humlog.match_recording(trace, humlog.read_log(since, until), top=args.top)}
    except (humlog.HumError, ValueError) as e:
        raise LabError(str(e)) from e


def cmd_compare(args) -> dict:
    from . import callquality, lab
    from .dsp import BASELINE_S, CHANGES, DEFAULT_RANGES, MODE_KEYS
    from .lab import LabError
    cap = lab.load_file(args.file, args.channel, args.start, args.end)
    if cap.duration > callquality.MAX_SECONDS:
        raise LabError(f"At most {callquality.MAX_SECONDS} s at a time: pick a shorter stretch (--start/--end).")
    found = callquality.compare(cap.samples, cap.fs)
    result = {"file": str(Path(args.file).resolve()), "start_s": round(args.start or 0.0, 3), **callquality.public(found),
              **lab.non_finite_fields(cap)}
    if args.png is None:
        return result
    mode = MODE_KEYS.index(args.colors or "absolute")
    colours: dict = {"mode": mode, "display": _display(args)}
    if args.range and args.range.strip().lower() in ("fit", "auto"):
        colours["range"] = args.range.strip().lower()
    elif args.range:
        try:
            lo, hi = (float(v) for v in args.range.split(":"))
        except ValueError as e:
            raise LabError("--range needs LO:HI in dB (e.g. -140:0), 'fit' or 'auto'") from e
        if hi <= lo:
            raise LabError("--range: HI has to be above LO")
        colours["range"] = (lo, hi)
    if mode == CHANGES:                         # the recording's baseline marker, like analyze, else the first 5 s
        colours["baseline"] = _marked_baseline(cap) or (0.0, min(BASELINE_S, cap.duration))
        result["picture_baseline_s"] = [round(v, 3) for v in colours["baseline"]]
    view = _view(args)
    result["png"] = str(callquality.render_png(found, view, colours, args.png or None,
                                               f"{Path(args.file).stem} call quality", lab.picture_note(cap)))
    result["picture_colors"] = MODE_KEYS[mode]
    result["picture_range_db"] = list(colours["range"]) if isinstance(colours.get("range"), tuple) else \
        list(DEFAULT_RANGES[mode]) if "range" not in colours else colours["range"]
    result["picture_display"] = colours["display"].to_dict()
    return result


def cmd_gain(args) -> dict:
    from . import gainfinder
    from .lab import LabError
    try:
        if not args.session:
            return {"sessions": [gainfinder.describe(p) for p in gainfinder.sessions()]}
        session = gainfinder.Session.load(args.session)
        result = session.analyse()
    except gainfinder.GainError as e:
        raise LabError(str(e)) from e
    return {"session": str(session.path), "created": session.created, "device": session.device, "fs": session.fs,
            "tone_db": session.tone_db, **result.to_dict()}


def _chat_mic(args, plan):
    """The mic for chat, opened: (LiveInput, sample rate, name). Its rate is checked before opening (18-20 kHz needs
    44.1 kHz or more)."""
    from . import lab
    from .lab import LabError
    dev = lab.find_input(args.device)
    rate = lab.pick_rate(dev, args.rate)
    if not 1 <= args.channel <= dev.channels:
        raise LabError(f"{dev.name} has {dev.channels} channel(s); channel {args.channel} doesn't exist.")
    plan.check_rate(rate)
    try:
        return lab.LiveInput(dev, rate, args.channel - 1), rate, dev.name
    except Exception as e:
        raise LabError(f"Couldn't open {dev.name}: {e}") from e


def _chat_hear(inp, receiver, target: int, busy=lambda: False) -> list:
    """Feed the mic to `receiver` until `target` samples have arrived and `busy()` is false; the messages decoded."""
    import time

    from .lab import LabError
    messages, got, last = [], 0, time.monotonic()
    while got < target or busy():
        time.sleep(0.01)
        x = inp.read()[:max(0, target - got)]
        if len(x):
            messages += receiver.feed(x)
            got += len(x)
            last = time.monotonic()
        elif got < target and time.monotonic() - last > 10:
            raise LabError("The microphone stopped sending sound.")
        elif got >= target and time.monotonic() - last > 30:
            raise LabError("The speakers didn't finish playing the message.")
    return messages + receiver.flush()


def _chat_send(args) -> dict:
    import math
    import time

    from . import audio_io, chat, lab
    from .lab import LabError
    lo, hi = CHAT_LEVEL_DB
    if not (math.isfinite(args.level) and lo <= args.level <= hi):
        raise LabError(f"Chat level must be between {lo:g} and {hi:g} dB (relative to full scale), not "
                       f"{args.level:g}.")
    plan = chat.Plan(args.lanes)
    fs = 48000                              # checks the text, lane and mode before any device is touched
    sound = chat.encode(args.text, plan, args.lane, fs, mode=args.mode, level_db=args.level)
    out = audio_io.output_device()
    if out is None:
        raise LabError("No speakers or headphones found.")
    if out[2] != fs:                        # made at the speakers' own rate: no resampling near 20 kHz
        plan.check_rate(out[2])
        fs = out[2]
        sound = chat.encode(args.text, plan, args.lane, fs, mode=args.mode, level_db=args.level)
    result = {"text": args.text, "bytes": len(args.text.encode("utf-8")), "lanes": args.lanes, "lane": args.lane,
              "mode": args.mode, "level_db": args.level, "seconds": round(len(sound) / fs, 3),
              "band_hz": [round(v, 1) for v in plan.lane_band(args.lane)], "speakers": out[1]}
    inp = None
    if args.listen:
        inp, rate, result["microphone"] = _chat_mic(args, plan)
    player = audio_io.ClipPlayer()
    try:
        if inp is not None:
            time.sleep(lab.SETTLE_S)        # the mic settles, as in every capture
            inp.read()
        try:
            player.play(sound, fs)
        except Exception as e:
            raise LabError(f"Couldn't play on {out[1]}: {e}") from e
        if inp is None:
            deadline = time.monotonic() + len(sound) / fs + 30
            while player.playing:
                if time.monotonic() > deadline:
                    raise LabError("The speakers didn't finish playing the message.")
                time.sleep(0.02)
        else:
            heard = _chat_hear(inp, chat.Receiver(plan, rate, lanes=[args.lane]),
                               int(round((len(sound) / fs + CHAT_TAIL_S) * rate)), lambda: player.playing)
    finally:
        player.stop()
        if inp is not None:
            inp.close()
    if inp is not None:
        back = next((m.to_json() for m in heard if m.lane == args.lane and m.text == args.text), None)
        result.update(heard_back=back is not None, snr_db=back["snr_db"] if back else None,
                      spare_db=back["spare_db"] if back else None,
                      snr_at_least=back["snr_at_least"] if back else None)
    return result


def _chat_listen(args) -> dict:
    import time

    from . import chat, lab
    from .lab import LabError
    if not 0 < args.seconds <= lab.MAX_SECONDS:
        raise LabError(f"seconds must be between 0 and {lab.MAX_SECONDS}.")
    plan = chat.Plan(args.lanes)
    inp, rate, mic = _chat_mic(args, plan)
    try:
        time.sleep(lab.SETTLE_S)
        inp.read()
        messages = _chat_hear(inp, chat.Receiver(plan, rate), int(round(args.seconds * rate)))
    finally:
        inp.close()
    return {"seconds": args.seconds, "lanes": args.lanes, "microphone": mic, "rate_hz": rate,
            "messages": [m.to_json() for m in messages]}


def _chat_decode(args) -> dict:
    import numpy as np

    from . import audio_io, chat, lab
    from .lab import LabError
    from .video import VideoError
    plan = chat.Plan(args.lanes) if args.lanes is not None else None
    p = Path(args.file)
    if not p.is_file():
        raise LabError(f"No such file: {args.file}")
    try:
        data, fs = audio_io.read_audio(p)
    except VideoError as e:                     # already a plain sentence naming the file
        raise LabError(str(e)) from e
    except Exception as e:
        raise LabError(f"Couldn't read {p.name}: {e}") from e
    (plan or chat.Plan()).check_rate(fs)
    bad = ~np.isfinite(data)                    # NaN/inf read as silence, as everywhere else
    if bad.any():
        data[bad] = 0.0
    cap = lab.Capture(data.mean(axis=1, dtype=np.float32), fs, f"file: {p.resolve()}", non_finite=int(bad.sum()))
    messages = chat.decode(cap.samples, fs, plan)
    return {"file": str(p.resolve()), "seconds": round(cap.duration, 3), "rate_hz": fs, "lanes": args.lanes,
            "messages": [m.to_json() for m in messages], **lab.non_finite_fields(cap)}


def cmd_chat(args) -> dict:
    from . import chat
    from .lab import LabError
    try:
        return {"send": _chat_send, "listen": _chat_listen, "decode": _chat_decode}[args.action](args)
    except chat.ChatError as e:
        raise LabError(str(e)) from e


def cmd_doom(args) -> dict:
    from . import lab, soundlink
    from .lab import LabError
    dev = lab.find_input(args.device)
    rate = lab.pick_rate(dev, args.rate)
    if not 1 <= args.channel <= dev.channels:
        raise LabError(f"{dev.name} has {dev.channels} channel(s); channel {args.channel} doesn't exist.")
    from .sounddoom import SoundDoom
    try:
        game = SoundDoom(dev, rate, args.channel - 1, level_db=args.level, map_name=args.map, seed=args.seed,
                         monsters=args.monsters)
        from .sounddoom_window import play
        result = play(game)
    except soundlink.LinkError as e:
        raise LabError(str(e)) from e
    if result["error"]:
        raise LabError(result["error"])
    del result["error"]
    return result


def build_parser() -> argparse.ArgumentParser:
    from . import spoof
    from .experiments import EXPERIMENTS
    intro, commands = __doc__.split("\n\n", 1)
    parser = argparse.ArgumentParser(prog="audiolab", description=intro,
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=commands)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("devices", help="microphones, speakers and monitors")
    p.add_argument("--all", action="store_true", help="also list MME, DirectSound and WDM-KS routes")
    p.add_argument("--no-screens", action="store_true", help="skip the monitor list")
    p.set_defaults(run=cmd_devices)

    p = sub.add_parser("listen", help="record the mic and report its tones")
    p.add_argument("--seconds", type=float, default=5.0, help="how long to record (default 5)")
    _input_args(p)
    _tone_args(p, "--tone")
    p.add_argument("--load", metavar="steady|pulse[:SECONDS]",
                   help="keep the CPU busy while recording; pulse switches between busy and idle every SECONDS "
                        "(default 3)")
    p.add_argument("--priority", choices=("below_normal", "normal"), default="below_normal",
                   help="CPU load priority: below_normal (default) keeps the PC smooth; normal loads it harder")
    _save_arg(p)
    _view_args(p)
    p.set_defaults(run=cmd_listen)

    p = sub.add_parser("analyze", help="report the tones in a recording or a video's sound track")
    p.add_argument("file", help=FILE_HELP)
    p.add_argument("--channel", type=int, default=1)
    p.add_argument("--start", type=float, help="seconds into the file to start at")
    p.add_argument("--end", type=float, help="seconds into the file to stop at")
    _view_args(p)
    p.set_defaults(run=cmd_analyze)

    p = sub.add_parser("recordings", help="list saved recordings")
    p.set_defaults(run=cmd_recordings)

    p = sub.add_parser("tone", help="play a tone or sweep on the default speakers")
    _tone_args(p, "--freq")
    p.add_argument("--seconds", type=float, default=3.0, help="how long to play (default 3)")
    p.set_defaults(run=cmd_tone)

    p = sub.add_parser("zebra", help="screen-leak experiment (shows full-screen stripes on one monitor)")
    p.add_argument("--screen", type=int, help="monitor number from `devices` (default: first non-main)")
    p.add_argument("--hold", type=float, default=4.0, help="seconds per stripe pattern (default 4)")
    p.add_argument("--cycles", type=int, default=1, help="times through all 6 patterns (default 1)")
    _input_args(p)
    _save_arg(p)
    _picture_args(p)
    p.set_defaults(run=cmd_zebra)

    p = sub.add_parser("run", help="run a guided experiment and report what followed its on/off rhythm")
    p.add_argument("experiment", choices=[e.key for e in EXPERIMENTS if e.protocol is not None],
                   help="which experiment: zebra shows full-screen stripes; whine, fan and transmitter load every "
                        "CPU core; sweep, sonar and spoof play quiet sound; pitch, hum and sonar need you to follow "
                        "each phase's task")
    p.add_argument("--rounds", type=int, help="on/off rounds (default: the experiment's)")
    p.add_argument("--on", type=float, metavar="SECONDS", help="seconds on per round (default: the experiment's)")
    p.add_argument("--off", type=float, metavar="SECONDS", help="seconds off per round (default: the experiment's)")
    p.add_argument("--baseline", type=float, metavar="SECONDS",
                   help="seconds of baseline first (default: the experiment's)")
    p.add_argument("--screen", type=int, help="zebra: monitor number from `devices` (default: first non-main)")
    p.add_argument("--stripes", type=int, default=16, metavar="PX", help="zebra: stripe period in pixels (default 16)")
    p.add_argument("--shape", choices=[s.key for s in spoof.READY],
                   help="spoof: the sound to play (default keys; picture and learned need a file, so only the app "
                        "plays them)")
    p.add_argument("--no-save", action="store_true", help="don't keep the recording, markers and result")
    p.add_argument("--no-png", action="store_true", help="don't make the picture")
    p.add_argument("--priority", choices=("below_normal", "normal"), default="below_normal",
                   help="CPU load priority for whine, fan and transmitter: below_normal (default) keeps the PC "
                        "smooth; normal loads it harder")
    p.add_argument("--text", help="transmitter: the message to send through the CPU load (default HI; up to 32 bytes)")
    p.add_argument("--bit-s", type=float, metavar="SECONDS",
                   help="transmitter: seconds a bit, 0.5 to 5 (default 1)")
    _display_args(p.add_argument_group("picture"))
    _input_args(p)
    p.set_defaults(run=cmd_run)

    p = sub.add_parser("setup", help="create shortcuts and the MCP config that lets agents use the lab")
    p.add_argument("--launchers", nargs="*", default=[], metavar="DIR", help="extra folders for a shortcut")
    p.add_argument("--no-shortcuts", action="store_true")
    p.add_argument("--no-mcp", action="store_true")
    p.set_defaults(run=cmd_setup)

    from . import doppler
    p = sub.add_parser("doppler", help="how fast a passing source went and how close it came, from its pitch drop")
    p.add_argument("file", help=FILE_HELP)
    p.add_argument("--channel", type=int, default=1)
    p.add_argument("--start", type=float, help="seconds into the file to look from (default: the start)")
    p.add_argument("--end", type=float, help="seconds into the file to look to (default: the end)")
    p.add_argument("--fmin", type=float, default=doppler.DEFAULT_FMIN,
                   help=f"lowest pitch of the line in Hz (default {doppler.DEFAULT_FMIN:g})")
    p.add_argument("--fmax", type=float, default=doppler.DEFAULT_FMAX,
                   help=f"highest pitch of the line in Hz (default {doppler.DEFAULT_FMAX:g})")
    p.add_argument("--siren", action="store_true",
                   help="the source wails (a siren): the top of each wail cycle is its reference pitch")
    p.add_argument("--harmonics", action=argparse.BooleanOptionalAction, default=True,
                   help="follow the line's harmonics too and fit them jointly (default on)")
    p.add_argument("--dedoppler-out", nargs="?", const="", metavar="PATH",
                   help="also write the stretch steadied (as if the source stood still) as a WAV; without PATH, a "
                        "new file in recordings/. Never overwrites")
    p.set_defaults(run=cmd_doppler)

    p = sub.add_parser("monitor", help="what the Room monitor logged: events, steady sounds, groups, storage")
    p.add_argument("action", nargs="?", choices=["summary", "discover"], default="summary",
                   help="summary (default) or discover (hourly levels and rhythms of one day)")
    p.add_argument("--since", default="today",
                   help="start: ISO time, '90s', '30m', '2h', '3d', 'today', 'yesterday' or 'now' (default today)")
    p.add_argument("--until", help="end (same forms; default now)")
    p.add_argument("--day", help="discover: the day, YYYY-MM-DD (default today)")
    p.set_defaults(run=cmd_monitor)

    p = sub.add_parser("map", help="rebuild a saved room map (spots, walls, ceiling, heatmap) without playing sound")
    p.add_argument("session", nargs="?",
                   help="session folder, its name under recordings/maps, part of the name, or 'latest' "
                        "(none: list the sessions)")
    p.add_argument("--png", action="store_true", help="also draw the heatmap picture (map.png in the session folder)")
    p.add_argument("--curves", action="store_true", help="include each spot's echo profile curves (1 cm steps)")
    p.add_argument("--no-drift-correction", action="store_true",
                   help="don't correct the drift between separate input and output clocks (rate and latency), "
                        "to compare")
    p.set_defaults(run=cmd_map)

    p = sub.add_parser("hum", help="mains hum: when a recording was made (from its hum), or whether a line follows "
                                   "the mains grid")
    p.add_argument("action", choices=["match", "line", "summary"],
                   help="match: find when FILE was made in the Room monitor's hum log; line: does the line at --hz "
                        "move with the grid (mains-locked) or not (a motor/fan); summary: what the hum log holds")
    p.add_argument("file", nargs="?", help=FILE_HELP)
    p.add_argument("--channel", type=int, default=1)
    p.add_argument("--hz", type=float, help="line: the line's frequency in Hz (e.g. 120)")
    p.add_argument("--mains", type=float, default=60.0, help="mains frequency: 60 (Americas, default) or 50")
    p.add_argument("--since", help="start of the window: ISO time, '90s', '30m', '2h', '3d', 'today', 'yesterday' or "
                                   "'now' (match: default the whole log; summary: default today)")
    p.add_argument("--until", help="end (same forms; default now)")
    p.add_argument("--top", type=int, default=3, help="match: how many candidate times to list (default 3)")
    p.set_defaults(run=cmd_hum)

    p = sub.add_parser("compare", help="call quality: the sound through Opus 64/32/16 kbps and MP3 128 kbps")
    p.add_argument("file", help=FILE_HELP)
    p.add_argument("--channel", type=int, default=1)
    p.add_argument("--start", type=float, help="seconds into the file to start at")
    p.add_argument("--end", type=float, help="seconds into the file to stop at (at most 600 s per comparison)")
    g = p.add_argument_group("analysis (the pictures)")
    g.add_argument("--fmin", type=float, default=50.0, help="lowest frequency in Hz (default 50)")
    g.add_argument("--fmax", type=float, default=20000.0,
                   help="highest frequency in Hz, clipped to half the sample rate (default 20000)")
    g.add_argument("--scale", choices=("mel", "log", "even"), default="mel",
                   help="frequency spacing: mel (default), log or even")
    g.add_argument("--analysis", choices=("standard", "detail"), default="standard",
                   help="standard: 85 ms slices (default); detail: one band per octave")
    g.add_argument("--window", type=float,
                   help="one slice length in seconds for the whole picture, instead of --analysis")
    _picture_args(p)
    p.set_defaults(run=cmd_compare)

    p = sub.add_parser("gain", help="re-analyse a saved Gain finder run: the recommended gain-knob mark and why")
    p.add_argument("session", nargs="?",
                   help="session folder, its name under recordings/gain, part of the name, or 'latest' "
                        "(none: list the sessions)")
    p.set_defaults(run=cmd_gain)

    from . import chat
    p = sub.add_parser("chat", help="secret chat: short texts as quiet 18-20 kHz sound, each sender on a lane")
    chat_sub = p.add_subparsers(dest="action", required=True)
    c = chat_sub.add_parser("send", help="play a message on the default speakers")
    c.add_argument("text", help=f"the message (up to {chat.MAX_BYTES} bytes as UTF-8)")
    c.add_argument("--lanes", type=int, default=2,
                   help=f"how many lanes the 18-20 kHz band is split into: {', '.join(map(str, chat.LANE_COUNTS))} "
                        "(default 2; everyone in the chat must use the same)")
    c.add_argument("--lane", type=int, default=1, help="your lane, 1 = first (default 1)")
    c.add_argument("--mode", choices=chat.MODES, default="fast",
                   help="fast (default) or far: slower, but decodes from much quieter sound")
    c.add_argument("--level", type=float, default=chat.DEFAULT_LEVEL_DB,
                   help=f"loudness in dB below full scale, {CHAT_LEVEL_DB[0]:g} to {CHAT_LEVEL_DB[1]:g} (default "
                        f"{chat.DEFAULT_LEVEL_DB:g}). 18-20 kHz can bother pets and young people: keep it quiet")
    c.add_argument("--listen", action="store_true",
                   help=f"also record the mic while sending (and {CHAT_TAIL_S:g} s after) and report whether the "
                        "message came back (heard_back, snr_db, spare_db): a range test")
    _input_args(c, " (with --listen)")
    c.set_defaults(run=cmd_chat)
    c = chat_sub.add_parser("listen", help="record the mic and decode the messages it hears")
    c.add_argument("--seconds", type=float, default=10.0, help="how long to listen (default 10)")
    c.add_argument("--lanes", type=int, default=2,
                   help=f"the chat's lane count: {', '.join(map(str, chat.LANE_COUNTS))} (default 2)")
    _input_args(c)
    c.set_defaults(run=cmd_chat)
    c = chat_sub.add_parser("decode", help="the messages in a recording or a video's sound track")
    c.add_argument("file", help=FILE_HELP + "; channels are mixed")
    c.add_argument("--lanes", type=int,
                   help=f"the chat's lane count: {', '.join(map(str, chat.LANE_COUNTS))} (default: try each)")
    c.set_defaults(run=cmd_chat)

    p = sub.add_parser("doom", help="Doom through sound: the game reaches the screen only through a sound modem, "
                                    "controlled by button tones (opens a window)")
    p.add_argument("--level", type=float, default=-30.0,
                   help="the modem's loudness, total dB below full scale, -90 to -20 (default -30)")
    p.add_argument("--map", choices=("arena", "random"), default="arena",
                   help="arena (default) or a map generated from --seed")
    p.add_argument("--seed", type=int, help="the game's seed (default: random)")
    p.add_argument("--monsters", type=int, help="how many monsters (default: one per spare spawn point)")
    _input_args(p)
    p.set_defaults(run=cmd_doom)

    sub.add_parser("gui", help="open the app")
    sub.add_parser("mcp", help="run the MCP server on stdio (for AI agents)")
    return parser


def _emit(obj: dict) -> None:
    """Strict JSON: a NaN or infinity raises (ValueError) instead of printing something parsers refuse."""
    sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0] not in COMMANDS and not argv[0].startswith("-") and Path(argv[0]).is_file()):
        from .app import main as gui
        return gui(argv)
    if argv[0] == "gui":
        from .app import main as gui
        return gui(argv[1:])
    if argv[0] == "mcp":
        from .mcp_server import main as serve
        return serve()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for i in range(len(argv) - 1):                 # "--range -120:-40": negative values read like options
        if argv[i] == "--range":
            argv[i:i + 2] = [f"--range={argv[i + 1]}"]
            break
    args = build_parser().parse_args(argv)
    from .lab import LabError
    try:
        _check_png(args)
        result = args.run(args)
        _emit(result)
    except LabError as e:
        _emit({"error": str(e)})
        return 1
    except KeyboardInterrupt:
        _emit({"error": "interrupted"})
        return 130
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        _emit({"error": f"{type(e).__name__}: {e}"})
        return 1
    return 0
