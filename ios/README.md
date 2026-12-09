# Audio Lab for iPhone

A native SwiftUI port of the parts of Audio Lab that make sense on a phone. It lives on the `ios` branch next to
the desktop Python app, which it doesn't change. It's a rough draft: it builds and passes its tests on the iOS
simulator in CI. It hasn't run on a real iPhone yet; see [CONTINUE_ON_MAC.md](CONTINUE_ON_MAC.md).

## What it does

| Tab | What you get |
|---|---|
| **Live** | A scrolling spectrogram of the last 10 seconds with the desktop's look: Friture colours over −140 to 0 dB/Hz, Mel rows from 50 Hz to 20 kHz, and the 4096-point FFT with 75 % overlap. The readout plate over its corner shows the strongest tone ("440 Hz", "A4 · −32 dBFS · 25 dB above its surroundings") with status chips. A level meter with peak hold and CLIP sits underneath. Pause freezes it all. |
| **Chat** | The secret chat: short messages sent as sound between 18 and 20 kHz, using the desktop's protocol v1 bit for bit, so the phone and the PC can talk. It has the desktop's settings (lanes 2/4/8, my lane, Fast/Far with Far the default for new installs, level −60 to −10 dB, listen, lane names) and its message log: others on the left, mine on the right. The phone decodes every lane count at once, so a sender on another number of lanes shows as "Lane 3 of 4". While a message comes in, a placeholder bubble at the bottom of the log says who is sending, with a progress bar and "about 12 s left" (before its first part checks out: "A message is arriving…"). My messages go Preparing → Sending (with a progress bar and Cancel) → Sent → Heard back · N dB to spare, or Not heard back with a "Send again in Far" button. If someone else's message arrives on my lane, a banner says so and offers to pick another lane. It has the n/64 byte counter, time on air, an unread badge on the tab and the "Receiving Lane 2" chip on Live. |
| **Tone** | A steady tone (20 Hz to 23 kHz) or a rising sweep on the speaker, from −60 to −6 dB, as on the desktop. While a steady tone plays, the tab says how far above its surroundings the mic hears it. |
| **Settings** | The input (microphone or demo sound), the picture's pitch spacing (Mel, Log, Even) and range, and the version. |

**Demo sound.** Demo sound makes the input up on the phone: 60 Hz mains hum, an A4, quiet noise and, every
25 s, a chat message from "another lane" (the first of its three texts in Fast, the others in Far so their
placeholders stay up for a while). Everything the app plays is mixed back in, so "Heard back" works too.
Nothing reaches the speaker. Demo sound turns on in four cases:
- in Settings;
- with the launch argument `-AudioLabSynthetic YES` (the UI tests use it);
- when the app hosts unit tests;
- when the microphone won't start. The app then says why.

## Layout

```
ios/
  project.yml                  XcodeGen: AudioLab app, AudioLabTests, AudioLabUITests (iOS 17, Swift 6 strict)
  App/
    AudioLabApp.swift, AudioRootView.swift, AudioAppModel.swift, AudioAppLaunch.swift
    Audio/                     AudioEngine (the one sound service), AudioAnalysis (background queue),
                               AudioMicBackend (AVAudioEngine), AudioDemoBackend (demo sound), AudioPreferences
    Live/ Chat/ Tone/ Settings/  a view model (Foundation only, unit tested) plus SwiftUI views per tab
    Design/AudioTheme.swift    DESIGN.md tokens for a dark-only iPhone app
  AppTests/                    view-model and engine tests on fake backends
  AppUITests/                  a tour of every tab on demo sound, with a screenshot of each screen
  Packages/AudioLabCore/       ChatCore + DSPCore, Foundation only (see its README)
  scripts/                     swift-test-windows.sh, make_vectors.py, crosscheck.py
```

**How sound flows.** The flow has three parts:
- **Input:** `AudioMicBackend` sets up the session as `.playAndRecord` in `.measurement` mode. It uses no voice
  processing, because that would filter out 18-20 kHz. It uses `.defaultToSpeaker` and asks for 48 kHz. It
  installs an input tap that copies each block.
- **Analysis:** `AudioAnalysis` runs on one background queue. It feeds each block to `SpectrumAnalyzer`,
  `ToneFinder`, `LevelMeter` and one `ChatReceiver` per lane count (2, 4 and 8). It sends each result to the
  main actor, where the view models pick what they need.
- **Output:** chat messages are encoded off the main thread and played through an `AVAudioPlayerNode`. Tones
  are made in 0.1 s chunks by `ToneSynth` and fade in and out over 30 ms.

The engine handles interruptions such as calls, route changes such as headphones, and engine configuration
changes by restarting.

## Build and test

On a Mac:

```sh
cd ios
brew install xcodegen && xcodegen generate
swift test --package-path Packages/AudioLabCore
xcodebuild test -project AudioLab.xcodeproj -scheme AudioLab \
  -destination 'platform=iOS Simulator,name=iPhone 17 Pro' CODE_SIGNING_ALLOWED=NO
```

On the Windows PC, only the package runs: `"C:/Program Files/Git/bin/bash.exe" ios/scripts/swift-test-windows.sh`.
CI (`.github/workflows/ios.yml`) runs on every push to `ios` that touches `ios/**`. It has two jobs:
1. **Linux:** `swift test` on the package.
2. **macOS 26:** the package tests, then the app's unit and UI tests on the newest iPhone simulator.

The run's `ui-screenshots` artifact holds the tour's screenshots.

## AudioLabCore in brief

[Packages/AudioLabCore/README.md](Packages/AudioLabCore/README.md) has the details, measurements and deliberate
differences. In short:
- **Encoding:** `chatEncode` matches the desktop's `chat.encode` sample for sample, with a maximum error of 0.
- **Decoding:** Swift decodes recordings made by Python, and Python's `chat.decode` decodes audio made by Swift.
  `scripts/crosscheck.py` checks both directions.
- **Picture maths:** the spectrum columns, note names, colour map and tone player match the desktop.
- **Tone prominence:** it reads lower than the desktop's. The desktop pads its separate tone analyser 4×; the
  phone runs the tone finder on the unpadded picture column.
