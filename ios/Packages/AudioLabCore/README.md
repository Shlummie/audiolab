# AudioLabCore

Platform-neutral Swift for Audio Lab on iPhone. It uses Foundation only, so it builds and tests on macOS, iOS, Linux
and the Windows Swift toolchain. The app links two products:

| Product | What it is |
|---|---|
| `ChatCore` | Secret chat, an exact port of protocol v1 in `audiolab/chat.py` (that module's docstring is the spec). It has `ChatPlan`, `ChatMode`, `ChatError`, `chatEncode`, the streaming `ChatReceiver` (with `receiving()` and `progress()` for messages still coming in), `chatProgressAcross` (the same over one receiver per lane count), `ChatProgress`, `ChatLaneKey`, `chatDecode` and `ChatMessage` (with `snrCapped`). |
| `DSPCore` | The desktop's live picture maths: `FFTSetupReal`, `SpectrumAnalyzer`, `ToneFinder`/`Tone`, `FrequencyScale`, `ColourMap`, `LevelMeter` and `ToneSynth`. |

Both products depend on `AudioLabFFT`, an internal target with a pure-Swift radix-2 complex FFT and real FFT in
double precision. Set `AUDIOLABCORE_ONLY=ChatCore` (or `DSPCore`) to build and test one library alone.

## Running the tests

- **macOS or Linux:** run `swift test` in this folder. For the speed check, run
  `swift test -c release --filter ChatPerformanceTests`.
- **Windows:** use Git Bash; plain `bash` may be WSL. Run
  `"C:/Program Files/Git/bin/bash.exe" ios/scripts/swift-test-windows.sh [swift test args]`. The script exports
  the MSVC and Windows SDK variables. It builds in `%LOCALAPPDATA%/audiolab-ios-build/default`, outside OneDrive;
  set `SWIFT_SCRATCH` to change that.
- **Desktop cross-check:** `ios/scripts/crosscheck.py` runs both directions. Run it from the worktree root:
  `PYTHONPATH=. <desktop venv>/python.exe ios/scripts/crosscheck.py`.
  1. Swift exports its encodes and mixes through the test `ChatInteropTests.testExportForCrosscheck` with
     `AUDIOLAB_EXPORT_DIR`.
  2. Python compares every encoded sample with `chat.encode`.
  3. Python decodes Swift's mixes with `chat.decode`.
- **Vectors:** `ios/scripts/make_vectors.py` regenerates `Tests/*/Vectors` and `Sources/DSPCore/ColourMap.swift`
  from the desktop code (`PYTHONPATH=. <venv>/python.exe ios/scripts/make_vectors.py`). The files total about
  2.1 MB, and the script is deterministic.

## Measured results (Windows, Swift 6.3.3, 2026-11-05)

- **Test count:** 45 XCTest tests pass. ChatCore has 29 and DSPCore has 16.
- **Encode against Python:** the maximum absolute error is **0** over 3,549,516 samples in 6 cases
  (`crosscheck.py`). The outputs are bit-identical float32. The cases cover 2, 4 and 8 lanes, fast and far
  modes, 44.1, 48 and 96 kHz, levels from -40 to -10 dB, 1 to 64 bytes and emoji. The in-bundle test also
  measures 0.
- **Swift decoding Python recordings:** 6 of 6 messages in 5 recordings decode. The recordings are 16-bit WAV:
  - clean;
  - white noise at the fast threshold + 6 dB;
  - a 250 ppm clock offset;
  - 4 lanes, with lanes 1 and 3 at the same time;
  - far mode at 44.1 kHz at the threshold + 6 dB.

  Start and end times, SNR and frequency offset match Python's to about 1e-10. The same recordings fed in
  random 64-4800 sample blocks give the same texts.
- **Python decoding Swift audio:** 7 of 7 messages in 5 mixes decode. The mixes are:
  - 2 lanes;
  - 8 lanes, with lanes 1, 4 and 8 at the same time;
  - far mode on 4 lanes at 44.1 kHz;
  - a 64-byte message;
  - white noise at the threshold + 6 dB.

  On 2026-11-05 the same Swift exports also passed against the desktop's newer `chat.py`: 0 encode error and 7
  of 7 decoded. That `chat.py` has `progress_across`, the level metric and the `log1p` sync score. The check ran
  `crosscheck.py --dir` in a temp copy whose `audiolab/chat.py` was the desktop's; desktop code is never
  committed here.
- **Receiver speed:** the test uses 2 lanes × 2 modes, 0.1 s blocks, and 30 s of noise holding one message.
  - **Release build:** about **700× real time**. The test requires at least 20× and runs only in release.
  - **Debug build:** about 77× real time. The debug run only reports the number.
- **Messages still coming in (`ChatProgressTests`, the ideas of the desktop's checks/chat.py):**
  - Mid-message, `receiving()` names only the sending lane with the seconds heard, and `progress()` gives the
    frame's whole length to within 0.05 s. While the header is still coming in, `progress()` has the lane with no
    length and `receiving()` leaves it out.
  - Loud messages (2, 4 and 8 lanes, −30 to −12 dB, 7 cases) never show their neighbouring lanes in `receiving()`
    or `progress()`, although the neighbours' tracks do pick them up. With the first, same-plan version of the
    filter turned off, the same test showed the neighbours in all 7 cases.
  - Across lane counts (`chatProgressAcross` over 2-, 4- and 8-lane receivers, 0.1 s blocks): 8-lane messages
    on lane 7 (Far), lane 3 (Fast) and lane 1 (Far) name only (8, lane), and each decodes once. The 2- and 4-lane
    receivers' own `progress()` did report ghosts in the same run.
  - Two real neighbours at once, one 6 dB quieter, both show and both decode.
  - `chatDecode` reads 24 s in 10 s blocks: a message across the 10 s boundary decodes, and the result matches
    one receiver fed everything at once.
- **Sync shift choice (2026-11-05):** a seed search ran 400 clean Far messages: 2, 4 and 8 lanes, five texts,
  0.1-1.1 s lead and noise of 0.0003 RMS.
  - With the old linear sum of the six window scores, 8 were lost (2 %).
  - With `log1p` per window, none were.
  - Three of the lost seeds (52, 95 and 117) are in `testCleanFarMessagesSyncOnTheRightSymbol`.
  - Seed 95 (4 lanes, lane 1, "hello there") was also exported as Swift audio and checked in Python. The
    branch's old `chat.py` loses it; the desktop's new one decodes it.
- **DSP against the desktop:**
  - **Spectrum columns:** within 1.5e-5 dB of `SpectrogramAnalyzer` in the Standard analysis.
  - **`ToneFinder`:** given the desktop analyser's own unpadded column, it matches `ToneAnalyzer.strongest` to
    1e-3. Run end to end on `SpectrumAnalyzer` columns, its results are within 0.2 Hz, 0.3 dB and 10 dB of
    prominence of the desktop readout.
  - **Exact matches:** note names and cents, the frequency axis positions, the colour map and the tone player's
    samples all match exactly.

## Decisions and deliberate differences

- **Receiver arithmetic:** `ChatReceiver` follows `chat.py` step by step:
  - the same constants, thresholds and state machine;
  - Python's rounding (half to even), floor division and modulo;
  - numpy's `median`, `argmax` (first maximum), `polyfit`, `lstsq` (minimum-norm when rank-deficient) and
    `convolve(..., "same")`.

  The FFT library differs, so results agree to rounding error (about 1e-10), not bit for bit.
- **`ChatError.badLane(Int)`:** it carries only the lane, so its text cannot name the lane count as the desktop
  text does. The other `ChatError` texts are the desktop's wording.
- **`ChatReceiver.init`:** it does not throw, as the contract requires.
  - It leaves out lanes that don't exist; an empty choice listens to every lane.
  - It hears nothing at a sample rate the chat can't use, so call `plan.checkRate` first.
  - It is `@unchecked Sendable` so it can move to the audio queue. Callers must still serialise their calls.
- **`receiving()`, `progress()` and `chatProgressAcross`:** they follow `chat.py`'s `Receiver.receiving`,
  `Receiver.progress` and `progress_across` (2026-11-05, second round).
  - `progress()` maps each lane with a frame under way to `ChatProgress`: the seconds heard and, once the
    header's checksum has passed, the frame's length without the fades (`totalS`; nil before that). It is
    `chatProgressAcross([self])` keyed by lane.
  - `receiving()` keeps only lanes whose header has checked, so the lane is certain.
  - A frame is left out when its preamble came in 10 dB weaker than a frame on a near lane. A near lane is in any
    receiver and any mode, not the frame's own track, and its band overlaps this one or lies within half the
    wider lane's width. The other frame counts when it is under way in any state but search (still
    synchronising included), or when it ended with a good CRC and this frame started within it (or up to 1 s
    before it).
  - Why: a loud message makes nearby bands ring, both its own plan's neighbouring lanes and the other plans'
    lanes over or beside it. A ghost's header checksum can pass by chance; its CRC-16 still decides whether a
    message comes of it. The app runs one receiver per lane count and merges them with `chatProgressAcross`.
    Merging each receiver's own `progress()` would miss ghosts on other lane counts.
  - The level is the preamble's received power: the mean dechirped peak power over the preamble / n², the
    lane's baseband |amplitude|². It compares across plans and modes. At trigger time a provisional level comes
    from the strongest bin of the trigger windows; synchronisation replaces it. (The first version used the peak
    over the lane's own noise. Leakage into a quiet lane could outscore the real frame.)
- **Sync shift choice:** each of the six windows' matches (two preamble, two sync, two down) counts as
  `log1p(x)`, as in `chat.py`. Summed as they were, two clean preamble windows outvoted the four that
  discriminate. About 1-2 % of clean Far messages then locked one symbol early and were lost. Encoding is
  unchanged.
- **`chatDecode`:** it feeds a recording 10 s at a time, as `chat.decode` does, so memory stays bounded.
- **`ChatMessage.snrCapped`:** it is true when `snrDB` reached the 30 dB cap (within 0.05 dB). `snrDB` and
  `spareDB` are then lower bounds. It matches `Message.snr_capped` (the CLI's `snr_at_least`).
- **`ToneFinder` input:** it runs the desktop's tone algorithm on a `SpectrumAnalyzer` column, an unpadded 4096-point
  Hann window. The steps are the same: local maxima, a coarse neighbourhood median, the ring of bins low down,
  prominence against the median within ±1/3 octave excluding the main lobe, and parabolic refinement. The desktop's
  separate 100 ms tone analyser is zero-padded 4×. Here prominence comes out lower: for a clean tone, the side lobes
  of the coarser window fall inside the ±1/3 octave. Frequency and level agree closely.
- **`Tone.levelDB`:** it is in dBFS (a full-scale sine reads 0 dB), like the desktop readout. It is converted from
  the column's dB/Hz with the Hann window's exact sums.
- **`SpectrumAnalyzer`:**
  - It uses the desktop's Standard analysis and, by default, its DC blocker (`dcBlock: true`).
  - The FFT size must be a power of two. At 44.1 kHz the desktop uses 3764-sample slices and this uses 4096.
    At 48 kHz the two are identical.
  - Column c is centred on sample c × hop. The first two columns therefore include silence from before the start.
- **`FFTSetupReal`:** it uses vDSP (`vDSP_fft_zrip`, float) wherever `Accelerate` can be imported, and the pure-Swift
  path elsewhere. `testAccelerateAgreesWithPureSwift` compares the two on Apple platforms. That comparison has not
  run here, because Windows has no Accelerate.
- **`LevelMeter`:** the desktop drops the bar by 1.5 dB per redraw (about 30 frames a second). Here it falls
  50 dB/s of audio, so it doesn't depend on the frame rate. The hold time is 1.5 s and CLIP shows for 2 s from
  -0.3 dBFS, as on the desktop. Silence reads -120 dBFS.
- **`ToneSynth`:** it reproduces `TonePlayer`'s steady sine and repeating exponential sweep sample for sample. The
  player's 30 ms fades are left to the app's audio code.
- **`ColourMap.friture`:** it is generated from `theme.cmrmap(256)` and cut to 8 bits as the desktop does, packed as
  0xRRGGBBAA. `ColourMap.colour(_:lo:hi:)` is a plain linear lookup, not the desktop's two-stage quantiser.
