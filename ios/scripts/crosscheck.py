"""Cross-check the Swift chat (AudioLabCore/ChatCore) against the desktop engine (audiolab/chat.py), both ways.

1. Runs the Swift test ChatInteropTests.testExportForCrosscheck with AUDIOLAB_EXPORT_DIR set, which writes
   Swift-made audio (float32 little-endian, mono) and export.json: every encode case from the vectors' manifest
   plus mixes (two and three lanes at once, far mode at 44.1 kHz, a 64-byte message, noise at threshold + 6 dB).
2. Compares every Swift encode output with Python's chat.encode, sample by sample (max abs error <= 1e-4).
3. Decodes every Swift mix with Python's chat.decode and checks text, lane and mode.

Run from the worktree root with the desktop's Python:
    PYTHONPATH=. <venv>/python.exe ios/scripts/crosscheck.py            (builds and runs the Swift export)
    PYTHONPATH=. <venv>/python.exe ios/scripts/crosscheck.py --dir D    (use files already exported to D)
On Windows the Swift side runs through scripts/swift-test-windows.sh with Git Bash; elsewhere `swift test`.
Exit status 0 = everything matched.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from audiolab import chat as C  # noqa: E402

IOS = ROOT / "ios"
GIT_BASH = Path("C:/Program Files/Git/bin/bash.exe")


def run_swift_export(out: Path) -> None:
    env = dict(os.environ, AUDIOLAB_EXPORT_DIR=str(out))
    args = ["--filter", "ChatInteropTests.testExportForCrosscheck"]
    if os.name == "nt":
        env.setdefault("SWIFT_SCRATCH", str(Path(os.environ["LOCALAPPDATA"]) / "audiolab-ios-build" / "crosscheck"))
        cmd = [str(GIT_BASH), str(IOS / "scripts" / "swift-test-windows.sh"), *args]
        flags = subprocess.CREATE_NO_WINDOW
    else:
        cmd = ["swift", "test", "--package-path", str(IOS / "Packages" / "AudioLabCore"), *args]
        flags = 0
    res = subprocess.run(cmd, env=env, cwd=IOS, capture_output=True, text=True, creationflags=flags)
    if res.returncode != 0 or not (out / "export.json").exists():
        sys.stdout.write(res.stdout[-4000:] + res.stderr[-4000:])
        raise SystemExit("The Swift export failed (see above).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, help="use Swift files already exported here")
    opts = ap.parse_args()
    if opts.dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="audiolab-crosscheck-")
        out = Path(tmp.name)
        run_swift_export(out)
    else:
        out = opts.dir
    entries = json.loads((out / "export.json").read_text(encoding="utf-8"))
    failures: list[str] = []

    worst = 0.0
    samples = 0
    for e in (e for e in entries if e["kind"] == "encode"):
        swift = np.fromfile(out / e["file"], "<f4")
        ref = C.encode(e["text"], C.Plan(e["lanes"]), e["lane"], int(e["fs"]), mode=e["mode"], level_db=e["level_db"])
        if len(swift) != len(ref):
            failures.append(f"encode {e['text']!r}: {len(swift)} samples from Swift, {len(ref)} from Python")
            continue
        err = float(np.max(np.abs(swift.astype(np.float64) - ref.astype(np.float64))))
        worst, samples = max(worst, err), samples + len(ref)
        print(f"encode {e['lanes']} lanes lane {e['lane']} {e['mode']:4} {int(e['fs'])} Hz {len(ref):7} samples: "
              f"max abs error {err:.3g}  {e['text']!r}")
        if err > 1e-4:
            failures.append(f"encode {e['text']!r}: max abs error {err}")

    found = expected = 0
    for e in (e for e in entries if e["kind"] == "decode"):
        x = np.fromfile(out / e["file"], "<f4").astype(np.float64)
        plan = C.Plan(e["lanes"]) if "lanes" in e else None
        got = C.decode(x, int(e["fs"]), plan)
        have = sorted((m.text, m.lane, m.mode) for m in got)
        want = sorted((w["text"], w["lane"], w["mode"]) for w in e["expect"])
        expected += len(want)
        found += len(set(have) & set(want))
        print(f"decode {e['file']}: Python found {[m.to_json() for m in got]}")
        if have != want:
            failures.append(f"decode {e['file']}: Python found {have}, expected {want}")

    print(f"\nSwift encode vs Python encode: max abs error {worst:.3g} over {samples} samples")
    print(f"Python decoded {found} of {expected} Swift-made messages")
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("crosscheck passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
