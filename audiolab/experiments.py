"""Guided experiments: the question each one answers, what to do, how to read its view, and its protocol:
a baseline, then a stimulus switched on and off in a fixed rhythm for several rounds (see rhythm.py)."""

from __future__ import annotations

from dataclasses import dataclass

from . import transmitter
from .dsp import ABSOLUTE, CHANGES, CUSTOM, DEFAULT_FLOOR, DETAIL, EVEN, LOG, MEL, STANDARD, TONES, ViewSettings

TOP = 1e9                       # "as high as the mic goes": clipped to half the sample rate

LOAD, TONE, STRIPES, SPOOF, PERSON = "load", "tone", "stripes", "spoof", "person"   # what switches on and off


@dataclass(frozen=True)
class ToneSetup:
    sweep: bool
    freq: float = 1000.0
    sweep_from: float = 40.0
    sweep_to: float = 20000.0
    sweep_s: float = 10.0
    level_db: float = -30.0
    large_buffer: bool = False          # a 0.2 s speaker buffer (TonePlayer.large_buffer)


@dataclass(frozen=True)
class Protocol:
    """A run: `baseline_s` of quiet reference (it becomes the Changes baseline), then `rounds` of the
    stimulus on for `on_s` and off for `off_s`."""
    stimulus: str                       # LOAD, TONE, STRIPES, SPOOF or PERSON
    on_label: str                       # the phases in progress text and markers: "CPU busy"…
    off_label: str                      # …and "CPU idle"
    when: str                           # results: "rose 8 dB every time <when>", e.g. "the CPU was busy"
    on_s: float = 5.0
    off_s: float = 5.0
    rounds: int = 6
    baseline_s: float = 5.0
    tasks: tuple[str, str, str] = ("", "", "")   # what the person does in the baseline, on and off phases
    causes: tuple[str, str] = ("", "")  # results: a quick follower's likely cause, and a slow ramp's
    tone: ToneSetup | None = None       # TONE: plays while on; PERSON: plays throughout (sonar)
    track_pitch: bool = False           # also report hum lines whose pitch moves with the stimulus (fans)
    pattern: tuple[int, ...] | None = None   # busy (1) / idle (0) per slot after the baseline, in place of rounds
    slot_s: float = 0.5                 # seconds a slot (see transmitter.py)

    @property
    def seconds(self) -> float:
        if self.pattern is not None:                    # the slot pattern, then the idle tail (a late last bit)
            return self.baseline_s + len(self.pattern) * self.slot_s + transmitter.TAIL_S
        return self.baseline_s + self.rounds * (self.on_s + self.off_s)


@dataclass(frozen=True)
class Experiment:
    key: str
    title: str
    short: str                            # the view's name in the Start banner: "Fan view: …"
    question: str                         # the one question it answers
    summary: str
    steps: tuple[str, ...]
    look_for: str
    how_to_read: str                      # one line on reading its view's colours
    view: ViewSettings
    colors: int                           # ABSOLUTE, TONES or CHANGES
    span_s: float                         # seconds the live picture shows
    tools: tuple[str, ...] = ()           # "zebra", "tone", "load", "spoof": the Tools pages its card links to
    protocol: Protocol | None = None      # None: free play, no Start
    look: str | None = None               # a looks.LOOKS key; applying the view applies its units/palette
    opens: str | None = None              # a window this entry opens instead of a run ("roommap")


ELECTRICAL_LOAD = ("likely coil whine", "likely a fan or heat")
ELECTRICAL_SCREEN = ("likely the screen's electronics leaking", "likely a fan or heat")

EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment(
        "explore", "Explore sounds", "Explore",
        "What do everyday sounds look like?",
        "Make sounds and watch their shapes.",
        ("Talk, whistle, clap, jingle keys or play music near the mic.",
         "Time runs left to right; higher pitches sit higher.",
         "Hover to read pitch (Hz) and loudness; Space freezes the picture."),
        "Whistle: one thin bright line. Voice: a ladder of lines (its harmonics). Claps and clicks: thin vertical "
        "streaks. Hiss, wind, running water: a fuzzy cloud.",
        "Brighter = louder, on a fixed scale.",
        ViewSettings(20.0, TOP, scale=MEL, analysis=STANDARD, dc_block=False), ABSOLUTE, 10,   # the Friture look
        look="friture"),
    Experiment(
        "pitch", "Whistle and sing", "Voice",
        "Which note am I singing, and which harmonics make it a voice?",
        "Sing in turns with silence to see your note and its harmonics.",
        ("Press Start and stay quiet for the first few seconds (the baseline).",
         "When the card says Sing, whistle or sing one steady note; at Quiet, stop.",
         "Try a new vowel each round: 'ooo', 'eee', 'aaa'."),
        "A sung note is a stack of lines at 1×, 2×, 3×, 4×… its pitch. A new vowel changes which are bright: "
        "that is how ears tell vowels apart.",
        "Brighter = louder; your note is the lowest bright line.",
        ViewSettings(DEFAULT_FLOOR, 5000, scale=LOG, analysis=DETAIL), ABSOLUTE, 20,
        protocol=Protocol(PERSON, "Sing", "Quiet", "you sang", on_s=5, off_s=5, rounds=4,
                          tasks=("Stay quiet.", "Whistle or sing one steady note.", "Stop and stay quiet."))),
    Experiment(
        "sweep", "Speaker and mic range", "Range",
        "How low and how high do my speakers and mic go?",
        "A rising tone shows where your speakers, mic and ears give up.",
        ("Turn the speaker volume low, then press Start.",
         "Each round a quiet tone climbs from 40 to 20,000 Hz. Note where it fades and where you stop hearing it."),
        "Where the line fades, the speakers or mic give out; fainter copies above it are speaker distortion. Most "
        "adults stop hearing it at 14,000–18,000 Hz.",
        "Brighter = louder; the climbing line is the sweep.",
        ViewSettings(20, TOP, scale=LOG, analysis=DETAIL), ABSOLUTE, 20, tools=("tone",),
        protocol=Protocol(TONE, "Sweep", "Silence", "the sweep played", on_s=10, off_s=4, rounds=3,
                          causes=("the speakers' sound reaching the mic", ""),
                          tone=ToneSetup(sweep=True, sweep_from=40, sweep_to=20000, sweep_s=10, level_db=-30))),
    Experiment(
        "hum", "Electrical hum", "Hum",
        "Is there mains hum near this device?",
        "Find the power grid's steady buzz (60 Hz in North America).",
        ("Press Start with the mic about 3 feet from the device (the baseline).",
         "When the card says Near, hold the mic close to the charger, lamp or power strip without touching; at "
         "Away, move it back."),
        "Lines at exact multiples of 60 Hz that brighten near the device. Transformers often hum loudest at "
        "120 Hz: they vibrate twice per mains cycle.",
        "Brightness = how far a pitch stands above its neighbours.",
        ViewSettings(20, 1000, scale=EVEN, analysis=CUSTOM, window_s=1.0), TONES, 30,
        protocol=Protocol(PERSON, "Near", "Away", "the mic was near the device", on_s=8, off_s=8, rounds=4,
                          tasks=("Keep the mic about 3 feet away.", "Hold the mic close to the device.",
                                 "Move the mic away again."))),
    Experiment(
        "zebra", "Screen leak (zebra stripes)", "Screen leak",
        "Does my monitor leak sound?",
        "Black and white stripes can make a monitor 'sing'.",
        ("Put the mic right behind a monitor, near its back panel or power supply.",
         "Pick that monitor and a stripe size under Tools → Stripes on a screen, then press Start.",
         "The screen switches between stripes and plain white. Stop (or Esc on the stripes) ends early."),
        "A thin line in the green band that comes with the stripes and goes on white (screens redraw row by row, "
        "so stripes pulse their electronics). Not every monitor leaks; try each, and lower the brightness.",
        "Brightness = how far a pitch stands above its neighbours; the green band is where a leak's tone is predicted.",
        ViewSettings(1000, TOP, scale=EVEN, analysis=DETAIL), TONES, 40, tools=("zebra",),
        protocol=Protocol(STRIPES, "Stripes", "Plain white", "the stripes were showing", on_s=5, off_s=5,
                          rounds=6, causes=ELECTRICAL_SCREEN)),
    Experiment(
        "whine", "PC coil whine", "Coil whine",
        "Does my PC whine when it works hard?",
        "Watch your PC's electronics change their tune under load.",
        ("Put the mic near the PC case: by the graphics card, power supply or back vents.",
         "Press Start: a baseline, then the CPU switches between busy and idle.",
         "Watch for lines that turn red in step with the busy (shaded) stretches."),
        "Tones that switch with the load are coil whine: tiny coils vibrating with the current. Graphics cards "
        "whine too: try a game menu at a very high frame rate.",
        "Red = louder than the baseline (before the CPU got busy), blue = quieter.",
        ViewSettings(1000, TOP, scale=EVEN, analysis=DETAIL), CHANGES, 30, tools=("load",),
        protocol=Protocol(LOAD, "CPU busy", "CPU idle", "the CPU was busy", on_s=5, off_s=5, rounds=8,
                          causes=ELECTRICAL_LOAD)),
    Experiment(
        "fan", "Fan speed", "Fan",
        "Do my fans speed up when the PC is busy?",
        "Load the CPU and watch the fans' hum lines move.",
        ("Put the mic near a case fan or the CPU cooler.",
         "Press Start: the CPU is busy 30 s, then idle 30 s, three times.",
         "Watch the steady hum lines (usually 50–400 Hz) climb and sink."),
        "Hum lines that climb after the load starts and sink after it stops. Pitch = blades × turns per second: "
        "7 blades at 1,200 rpm hum at 140 Hz.",
        "Brightness = how far a pitch stands above its neighbours, so moving fan lines stay bright.",
        ViewSettings(20, 1000, scale=EVEN, analysis=CUSTOM, window_s=0.5), TONES, 120, tools=("load",),
        protocol=Protocol(LOAD, "CPU busy", "CPU idle", "the CPU was busy", on_s=30, off_s=30, rounds=3,
                          baseline_s=10, causes=ELECTRICAL_LOAD, track_pitch=True)),
    Experiment(                           # the slot pattern comes from the Message box (default HI)
        "transmitter", "Power-supply transmitter", "Transmitter",
        "Can my PC send a message through the whine of its power supply?",
        "Send a short text as a slow CPU load pattern and read it back through the mic.",
        ("Put the mic near the PC case: by the power supply, graphics card or back vents.",
         "Type a message in the Message box (default HI) and press Start. After a baseline the CPU sends it one "
         "bit at a time (the bit time is beside Message): busy-then-idle is 1, idle-then-busy 0.",
         "The result card shows the text read back, the bit rate and the bit errors."),
        "A line flickering in step with the busy (shaded) stretches. The decoder picks the pitch that best "
        "follows the start pattern, then compares each bit's two halves, so a drifting level still decodes.",
        "Red = louder than the baseline (before the CPU got busy), blue = quieter.",
        ViewSettings(1000, TOP, scale=EVEN, analysis=DETAIL), CHANGES, 30, tools=("load",),
        protocol=transmitter.protocol_for(Protocol(LOAD, "CPU busy", "CPU idle", "the CPU was busy",
                                                   causes=ELECTRICAL_LOAD))),
    Experiment(
        "sonar", "Hand sonar (Doppler)", "Sonar",
        "Can a 19,000 Hz tone see my hand move?",
        "Echolocate like a bat: a moving hand shifts the tone's echo.",
        ("Turn the speaker volume low, put the mic next to a speaker and press Start. A 19,000 Hz tone plays "
         "throughout; most adults can't hear it but pets can, so keep sessions short.",
         "When the card says Wave, wave a hand 4 to 20 inches from the speaker and mic; at Still, keep still."),
        "The 19,000 Hz line grows 'wings': a hand moving towards the mic shifts its echo up, away shifts it down "
        "(the Doppler effect). 3 feet per second (2 mph) shifts it about 100 Hz.",
        "Brightness = how far a pitch stands above its neighbours.",
        ViewSettings(18000, 20000, scale=EVEN, analysis=CUSTOM, window_s=0.1), TONES, 20, tools=("tone",),
        protocol=Protocol(PERSON, "Wave", "Still", "you waved", on_s=5, off_s=5, rounds=4,
                          tasks=("Keep still.", "Wave a hand 4 to 20 inches from the speaker and mic.",
                                 "Keep still."),
                          tone=ToneSetup(sweep=False, freq=19000, level_db=-26))),
    Experiment(
        "spoof", "Spoof a spectrogram", "Spoof",
        "Can made-up sounds fake a spectrogram?",
        "Fake the picture of something else: typing, a plane flying over.",
        ("Turn the speaker volume low and put the mic near a speaker.",
         "Pick a shape under Tools → Spoof generator and press Start: it alternates with silence.",
         "Compare with the real thing: type near the mic, or record a passing plane."),
        "Key presses: thin vertical streaks, each with a fainter one as the key comes up. Airplane: a stack of "
        "lines that starts high, swoops down overhead and stays low as it flies away (the Doppler effect), over a "
        "rumble that swells and brightens overhead.",
        "Brighter = louder, on a fixed scale: compare the spoof's shapes with the real sound's.",
        ViewSettings(DEFAULT_FLOOR, 20000, scale=LOG, analysis=STANDARD), ABSOLUTE, 30, tools=("spoof",),
        protocol=Protocol(SPOOF, "Spoof", "Silence", "the spoof played", on_s=10, off_s=5, rounds=3,
                          causes=("the speakers' sound reaching the mic", ""))),
    Experiment(                           # no protocol; its card opens the Room map window
        "roommap", "Room map", "Room map",
        "Where are the walls and the ceiling, and what else do sounds bounce off?",
        "Map the echoes of sweeps from both speakers at spots around the room.",
        ("Press Open Room map. Set the mic to its omni pattern and keep the room still.",
         "Check the level, then calibrate with the mic at the left speaker's grille.",
         "Capture 8 or more spots (15 to 25 is best), calibrate again, then press Map."),
        "Each spot's echo profile peaks for every surface, at the extra distance the echo travelled. The map puts "
        "walls where all spots' peaks agree.",
        "The live picture keeps running: each sweep is a line climbing in pitch.",
        ViewSettings(DEFAULT_FLOOR, TOP, scale=LOG, analysis=STANDARD), ABSOLUTE, 20, opens="roommap"),
)

BY_KEY = {e.key: e for e in EXPERIMENTS}
