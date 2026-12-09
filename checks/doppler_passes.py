"""Doppler engine on synthetic passes with proper propagation (retarded time, 1/r loudness, pink + white noise):
a steady 440 Hz tone with harmonics and a wailing siren (600-1400 Hz, 4 s cycles, with harmonics), at 30/55/80
km/h and 10/50/200 m closest. Every case that comes out 'clearly audible' must give the speed within 10 % and
the distance within 25 %; faint extra passes must not be called clearly audible. A few stray points (the ridge
hopping to the 2nd harmonic where the line is faint) must not wreck a clearly audible fit, and a de-Doppler whose
steadied line can't be followed reports no spread (null), never NaN. Also: the `doppler` command's JSON, its
de-Doppler WAV, and that it never overwrites a file."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # before any audiolab import: offscreen Qt and the fakes

import json
import time

from audiolab import audio_io, cli, doppler
from audiolab.lab import LabError

FS = 16000
NOISE = 0.01
FAINT_NOISE = 0.05
STEADY = dict(f0=440.0, harmonics=(1.0, 0.6, 0.4, 0.25))
SIREN = dict(f0=1000.0, harmonics=(1.0, 0.5, 0.3), siren=(600.0, 1400.0, 4.0))


def make(kind: str, kmh: float, d: float, noise: float, seed: int):
    v = kmh / 3.6
    seconds = float(min(120.0, max(24.0, 2 * (4 * d / v + 4))))     # the pass well inside the recording
    closest = seconds / 2 - d / doppler.SPEED_OF_SOUND              # heard closest in the middle
    spec = STEADY if kind == "steady" else SIREN
    x = doppler.simulate_pass(FS, seconds, spec["f0"], v, d, closest, harmonics=spec["harmonics"],
                              siren=spec.get("siren"), noise=noise, seed=seed)
    return x, v, closest, seconds


def run_case(kind: str, kmh: float, d: float, noise: float, seed: int, harmonics: bool = True) -> dict:
    x, v, closest, seconds = make(kind, kmh, d, noise, seed)
    case = {"kind": kind, "km_h": kmh, "distance_m": d, "noise": noise, "seconds": seconds, "harmonics": harmonics}
    try:
        out, _ = doppler.analyse(x, FS, siren=kind == "siren", harmonics=harmonics)
    except doppler.DopplerError as e:
        case.update(clearly_audible=False, error=str(e))
        return case
    case.update(clearly_audible=out["clearly_audible"], fit_quality=out["fit_quality"], snr_db=out["snr_db"],
                speed_km_h=out["speed_km_h"], speed_err=round(out["speed_m_s"] / v - 1, 4),
                found_distance_m=out["distance_m"], distance_err=round(out["distance_m"] / d - 1, 4),
                closest_err_s=round(out["closest_time_s"] - closest, 3), true_pitch_hz=out["true_pitch_hz"],
                harmonics_used=out["harmonics_used"])
    case["accurate"] = abs(case["speed_err"]) <= 0.10 and abs(case["distance_err"]) <= 0.25
    return case


start = time.perf_counter()
cases = []
seed = 0
for kind in ("steady", "siren"):
    for kmh in (30, 55, 80):
        for d in (10, 50, 200):
            seed += 1
            cases.append(run_case(kind, kmh, d, NOISE, seed))
faint = [run_case(kind, kmh, 200, FAINT_NOISE, 100 + i) for i, (kind, kmh) in
         enumerate([("steady", 30), ("steady", 80), ("siren", 55)])]
single_line = run_case("steady", 55, 50, NOISE, 200, harmonics=False)     # the "Use harmonics" option off

audible = [c for c in cases if c["clearly_audible"]]
inaccurate = [c for c in audible + [single_line] if not c.get("accurate")]
near = [c for c in cases if c["distance_m"] <= 50]
faint_called_audible = [c for c in faint if c["clearly_audible"]]
siren_pitch_ok = all(abs(c["true_pitch_hz"] - 1400.0) < 14 for c in audible if c["kind"] == "siren")
steady_pitch_ok = all(abs(c["true_pitch_hz"] - 440.0) < 4.4 for c in audible if c["kind"] == "steady")

# stray points: the same 72 km/h, 50 m pass under 12 noises (seed 11 hops to the 2nd harmonic in its faint ends)
stray = []
for s in range(12):
    x = doppler.simulate_pass(FS, 30, 440.0, 20.0, 50.0, 15.0, harmonics=(1.0, 0.6, 0.4), noise=0.02, seed=s)
    out, _ = doppler.analyse(x, FS)
    stray.append({"seed": s, "speed_m_s": out["speed_m_s"], "distance_m": out["distance_m"],
                  "true_pitch_hz": out["true_pitch_hz"], "clearly_audible": out["clearly_audible"]})
s11 = stray[11]
stray_ok = (abs(s11["speed_m_s"] / 20.0 - 1) <= 0.01 and abs(s11["distance_m"] / 50.0 - 1) <= 0.01
            and abs(s11["true_pitch_hz"] / 440.0 - 1) <= 0.01)
stray_speed_spread = round(max(c["speed_m_s"] for c in stray) - min(c["speed_m_s"] for c in stray), 2)

# a noisy pass whose steadied line can't be followed: the spread is null and the JSON valid (no NaN)
x = doppler.simulate_pass(FS, 24, 440.0, 15.0, 30.0, 12.0, harmonics=(1.0, 0.5), noise=0.1, seed=2)
out, _ = doppler.analyse(x, FS, dedoppler_audio=True)
try:
    json.dumps(out, allow_nan=False)
    lost_line_json_ok = True
except ValueError:
    lost_line_json_ok = False
lost_line_spread = out["dedoppler"]["spread_after_hz"]
lost_line_failures = ([] if lost_line_json_ok else ["the report holds NaN (not valid JSON)"]) + (
    [] if lost_line_spread is None else
    [f"spread_after_hz is {lost_line_spread!r}, not null (a number means the steadied line was followed, so "
     f"the can't-follow path wasn't exercised)"])

# the command line: JSON, the de-Doppler WAV, never overwriting
x, v, closest, seconds = make("steady", 55, 50, NOISE, 300)
wav = H.TMP / "pass.wav"
audio_io.write_wav(wav, x, FS)
out_wav = H.TMP / "steadied.wav"
args = cli.build_parser().parse_args(["doppler", str(wav), "--dedoppler-out", str(out_wav)])
result = args.run(args)
json.dumps(result)
cli_ok = (abs(result["speed_m_s"] / v - 1) <= 0.10 and out_wav.exists() and "sentence" in result
          and "mph" in result["sentence"] and result["dedoppler"]["wav"] == str(out_wav.resolve())
          and result["dedoppler"]["spread_after_hz"] < 0.3 * result["dedoppler"]["spread_before_hz"])
try:
    args.run(args)
    no_overwrite = False
except LabError:
    no_overwrite = True
args = cli.build_parser().parse_args(["doppler", str(wav), "--dedoppler-out"])
default_out = Path(args.run(args)["dedoppler"]["wav"])
default_in_recordings = default_out.parent == Path(H.paths.RECORDINGS).resolve() and default_out.exists()
listed = "doppler" in cli.COMMANDS

passed = (not inaccurate and all(c["clearly_audible"] for c in near) and not faint_called_audible
          and siren_pitch_ok and steady_pitch_ok and cli_ok and no_overwrite and default_in_recordings and listed
          and stray_ok and stray_speed_spread < 1.0 and not lost_line_failures)
H.report("doppler_passes", passed,
         audible=len(audible), of=len(cases),
         not_clearly_audible=[f"{c['kind']} {c['km_h']} km/h {c['distance_m']} m" for c in cases
                              if not c["clearly_audible"]],
         inaccurate=inaccurate, faint_called_audible=faint_called_audible,
         worst_speed_err=max(abs(c["speed_err"]) for c in audible),
         worst_distance_err=max(abs(c["distance_err"]) for c in audible),
         siren_pitch_ok=siren_pitch_ok, steady_pitch_ok=steady_pitch_ok,
         cli_ok=cli_ok, no_overwrite=no_overwrite, default_in_recordings=default_in_recordings,
         in_commands=listed, stray_seed11=s11, stray_ok=stray_ok, stray_speed_spread_m_s=stray_speed_spread,
         lost_line_json_ok=lost_line_json_ok, lost_line_spread_after_hz=lost_line_spread,
         lost_line_failures=lost_line_failures,
         single_line=single_line, faint=faint, cases=cases,
         seconds=round(time.perf_counter() - start, 1))
