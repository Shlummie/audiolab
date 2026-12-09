# Continue Audio Lab for iPhone on the Mac

This is the handoff from the Windows PC session of 2026-11-05. The state below is the `ios` branch at commit
`be62479`, and CI passed on it. When a session ends, update "Where things stand" so the next session, on either
machine, can pick up from there.

## Prompt to paste

Start the coding agent on the MacBook in this repo folder and paste:

```text
You are picking up Audio Lab for iPhone, a native SwiftUI port of my desktop Audio Lab, on my MacBook. It lives
in ios/ on the `ios` branch of Shlummie/audiolab. All work so far happened on my Windows PC, which has no Xcode, so
the app has only run in the iOS simulator on GitHub Actions. First read ios/CONTINUE_ON_MAC.md in full, then
ios/README.md, ios/Packages/AudioLabCore/README.md, and DESIGN.md and PRODUCT.md at the repo root.

Then, in order:
1. Check this Mac's setup (Xcode 26, XcodeGen, gh) and run the tests: the AudioLabCore package with
   `swift test`, then the app tests on an iPhone simulator. Report the results briefly.
2. Get the app onto my iPhone. Ask me for my Apple team when you need it, and put it in ios/project.yml so
   `xcodegen generate` keeps it.
3. Go through the real-device checklist in ios/CONTINUE_ON_MAC.md with me, one tab at a time. The chat test
   between the iPhone and the desktop app on my PC matters most. Fix what breaks with small changes, run the
   affected tests, then commit and push to `ios`. CI on `ios` must stay green.
4. Before we stop, update "Where things stand" in ios/CONTINUE_ON_MAC.md.

Never merge into master or force-push without asking me. Keep test tones quiet (-30 dB is plenty); 18-20 kHz can
bother pets. Talk to me in plain, short English.
```

## Where things stand

Audio Lab for iPhone is one SwiftUI app with four tabs: Live, Chat, Tone and Settings. The tested logic sits in
Foundation-only view models and the `AudioLabCore` package. ios/README.md describes the app in full.

| Part | State |
|---|---|
| Live | Done for a draft. It has the scrolling spectrogram with the desktop's analysis (4096-point FFT, hop 1024), Friture colours over −140 to 0 dB/Hz, and Mel, Log or Even rows. The readout plate shows the strongest tone, note, dBFS and prominence, with chips. Under it are the level meter with peak hold and CLIP, and Pause. |
| Chat | Done for a draft, at parity with the desktop Chat page as of 2026-11-05. It has lanes 2/4/8, my lane, Fast/Far (Far for new installs), a level slider, Listen and lane names. The phone decodes every lane count at once: a sender on another number of lanes shows as "Lane 3 of 4". In the log, others sit on the left and mine on the right. While a message comes in, a placeholder bubble at the bottom says "Lane 2 is sending…" (or the lane's name) with a progress bar and "about N s left". My messages go Preparing → Sending (progress, Cancel) → Sent → Heard back · N dB to spare or Not heard back, which offers "Send again in Far". A banner warns when someone else sends on my lane. There are the byte counter, time on air, the unread badge and the "Receiving Lane 2" chip on Live. |
| Tone | Done for a draft: steady or sweep, frequency typed or on a log slider, and a level slider. While a steady tone plays, it says whether the mic hears it. |
| Settings | It has the demo sound switch, the input and its sample rate, the picture's spacing and range, and the version. |
| AudioLabCore | Done. The chat port matches the desktop's encoder sample for sample. The two directions decode each other (`scripts/crosscheck.py`), also against the desktop's newer `chat.py`. The receiver has `progress()`, and `chatProgressAcross` filters ghosts across lane counts using the desktop's preamble level. The sync step scores its six windows on a log scale. `chatDecode` reads 10 s at a time. See its README. |

**First round (2026-11-05, commits `c4a86cd` and `81bd904`):** the chat's receiver side now matches the desktop's
fixes of the same day.
- **ChatCore:** `receiving()` names a lane only once its header checksum has passed. The new `progress()` gives
  seconds heard and the frame's length, and drops a frame ≥ 10 dB weaker than one in the same mode on an
  adjacent lane. `chatDecode` reads in 10 s chunks. `ChatMessage.snrCapped` is new.
- **App:**
  - The app decodes every lane count, with the "Lane 3 of 4" wording.
  - The incoming placeholder bubble is new.
  - New installs default to Far.
  - "Send again in Far" shows under "Not heard back".
  - The "Someone else is sending on your lane" banner is new.
  - "Heard back" goes to the newest message with the same text.
  - The demo's later messages are in Far.

**Second round (commit `be62479`):** two more receiver-side fixes from the desktop's `chat.py`. The protocol is
unchanged.
- **Ghosts across lane counts:** an 8-lane message used to light "Lane 3 of 4 is sending…" on the 4-lane
  receiver.
  - Frames now carry a `level`, the preamble's received power, which compares across plans and modes.
  - `chatProgressAcross` drops a frame 10 dB weaker than one on a near band in any receiver or mode.
  - The app merges its three receivers through it.
- **Sync shift choice:** the six window scores are summed as `log1p`.
  - Before, about 2 % of clean Far messages locked one symbol early and were lost (8 of 400 in a Swift seed
    search, 0 after).

**Verified** in CI run 42003741951 (Xcode 26.6, iPhone 17 Pro simulator, iOS 26.5). Runs 41997259744 and
41998562942, for the first round, were green too.
- **All tests pass:**
  - AudioLabCore: 45 tests on Linux (Swift 6.2) and on macOS.
  - The app: 51 tests, which are 49 unit tests and 2 UI tests.
- **The tour UI test:**
  - It tours every tab on demo sound.
  - It waits for the pretend sender's message to be decoded.
  - It sends "Hello from the iPhone" (Far by default) with the Send button and waits for "Heard back".
  - It waits for an incoming placeholder showing "is sending" and "s left", and keeps a screenshot of it
    (`04b-chat-incoming`). Then it checks that the message replaces it.
  - It plays a tone and sees it on Live.
- **The large-text UI test:** it screenshots every tab at the accessibility text size AccessibilityL.
- **Screenshots:** the run's `ui-screenshots` artifact was reviewed. `04b-chat-incoming` shows "Lane 2 is
  sending…", a progress bar and "about 17 s left" under the earlier messages. Live shows only the demo and
  tone chips.
- **On Windows:**
  - The package passes 45 tests.
  - All 49 app unit tests pass in a harness; see Loose ends.
  - `swiftc -parse` passes on all 49 Swift files.
  - `crosscheck.py` passes against both the branch's `chat.py` and the desktop's newer one.

**Not verified yet** (needs this Mac and the iPhone):
- Signing and installing on a real iPhone.
- The microphone path:
  - the permission prompt and the denied state;
  - `.measurement` mode keeping 18-20 kHz;
  - the real input sample rate;
  - interruptions (a call or Siri) and route changes (headphones, Bluetooth).
- The speaker path: chat messages and tones on the real speaker, and how loud 18-20 kHz comes out.
- Chat between the iPhone and the desktop app over the air.
- VoiceOver on a device. The labels exist and are untested. That includes the placeholder ("Lane 2 is sending…,
  about 12 s left", updates frequently), the "Send again in Far" button and the lane-clash banner.
- "Send again in Far" and the lane-clash banner are covered by unit tests only. No screenshot shows them,
  because demo sound always hears my messages back and avoids my lane.
- Decoding three lane counts at once costs CPU (the desktop measured about 3.6 % of one PC core). It hasn't been
  measured on an iPhone.

## Decisions made while the owner was away

- **Scope:** four tabs, in this priority: Chat, Live, Tone, Settings. Experiments, recordings, the room monitor,
  room maps and other desktop tools are not ported.
- **Look:** dark only, with the DESIGN.md tokens on native iOS controls. The app uses a TabView, Forms,
  segmented pickers, sliders, a sheet for chat settings and SF Symbols. Signal Blue is the tint and Action Blue the
  main buttons. Green, amber and red mark state only.
- **Audio session:**
  - It is `.playAndRecord` in `.measurement` mode, so the phone does no voice processing that would remove
    18-20 kHz.
  - `.defaultToSpeaker` plays through the loudspeaker rather than the earpiece.
  - It asks for 48 kHz; the input's actual rate is used.
  - Sound stops when the app goes to the background. There is no background audio mode.
- **Microphone:** the app asks for it only when the user taps "Allow microphone" on Live; it doesn't prompt at
  launch. Demo sound is offered too.
- **Demo sound:**
  - It runs in the simulator, the UI tests and the unit-test host, when chosen in Settings, and when the mic
    won't start. When the mic won't start, a banner says why.
  - It never plays on the speaker. Its pretend sender uses a lane other than "my lane", so both directions work.
- **Chat:**
  - Wording, limits, the level range (−60 to −10 dB), the 4 s heard-back window and lane names keyed
    "lanes/lane" all follow `audiolab/chat_gui.py`.
  - Lane names stay on the phone (UserDefaults).
  - The log holds 200 messages and is not saved.
  - The receiver side follows the desktop's 2026-11-05 fixes (its audit C2, C3, C4, C5, C11 and C12):
    - New installs send in Far. On the user's PC, Fast at −30 dB wasn't heard back and Far had 5 dB to spare.
    - Every lane count is decoded at once (three receivers).
    - "Receiving" and the placeholder name a lane only once its header checksum has passed. A loud message's
      ghosts on nearby bands are filtered out, its own lane count's neighbours and the other lane counts' lanes
      over or beside it. The filter is `chatProgressAcross` over the three receivers.
    - Before a header checks, a lane-less "A message is arriving…" shows after 0.5 s. It doesn't show while my
      own message is on air or awaiting its echo.
    - A placeholder whose frame ends without a message goes after 1.5 s. Everything coming in clears 1 s after
      the input stops.
    - "Heard back" goes to the newest of my messages with that text.
    - Changing lanes, my lane, mode or level no longer restarts the receivers. Only Listen does.
  - Not ported from the desktop's chat fixes: Send becoming Stop, the mode advice, "Heard back late", the
    unread pill, Copy all and Clear, and "Weak · N dB to spare".
- **Tone:** ranges follow the desktop (20 Hz to 23 kHz, −60 to −6 dB, a climb of 1 to 60 s). The desktop's
  "larger buffer" checkbox and clock check are not ported. The tone fades in and out over 30 ms.
- **Units:** numbers use the desktop's formats ("440 Hz", "15,240 Hz", "A4 +3¢", a true minus sign), whatever
  the phone's locale.
- **Bundle and signing:** the bundle id is `com.shlummie.audiolab`, for iPhone only, with portrait and landscape
  and iOS 17 or later. There is no team in project.yml, and the app needs no restricted capabilities.

## 1. Set up the Mac

```sh
xcode-select -p                      # Xcode 26; CI uses Xcode 26.6
brew install xcodegen gh
gh auth login                        # the repo is private
gh repo clone Shlummie/audiolab && cd audiolab && git switch ios
cd ios && xcodegen generate          # writes AudioLab.xcodeproj and App/Resources/Info.plist (both gitignored)
```

## 2. Run the tests

```sh
swift test --package-path Packages/AudioLabCore
xcrun simctl list devices available | grep iPhone      # choose a simulator name
xcodebuild test -project AudioLab.xcodeproj -scheme AudioLab \
  -destination 'platform=iOS Simulator,name=iPhone 17 Pro' CODE_SIGNING_ALLOWED=NO
```

- **Speed check:** run `swift test -c release --filter ChatPerformanceTests` in Packages/AudioLabCore.
- **Desktop cross-check:** run `PYTHONPATH=. python ios/scripts/crosscheck.py` from the repo root. It needs the
  desktop's Python environment (numpy, soundfile).

## 3. First install on the iPhone

1. **Team:** add `DEVELOPMENT_TEAM: <TEAM_ID>` under the top-level `settings: base:` in `ios/project.yml` (the
   commented line), then run `xcodegen generate`. A team ID is not a secret. A team picked in Xcode is lost on the
   next generate. CI is not affected, because it builds with `CODE_SIGNING_ALLOWED=NO`.
2. **iPhone:** turn on Settings > Privacy & Security > Developer Mode. Connect by cable the first time.
3. **Run:** run the `AudioLab` scheme on the phone from Xcode, or use
   `xcodebuild ... -destination 'platform=iOS,id=<udid>' -allowProvisioningUpdates`.
4. **Signing:** no special entitlements are needed. A free Apple account works, but the app expires after 7
   days.

## 4. Real-device checklist

Live
- [ ] First open: Live asks to allow the microphone. Tap Allow microphone, then allow. The picture starts.
- [ ] Deny it once (reset with Settings > Audio Lab > Microphone). Live shows "Microphone is off" with Open
  Settings and Use demo sound.
- [ ] Settings shows the sample rate. Note it: 48,000 Hz is expected on the built-in mic.
- [ ] Whistle or hum a note. The readout shows the pitch and note, and the meter moves. Clap near the mic: CLIP
  shows in red for 2 s.
- [ ] Turn on Pause, then turn it off. Rotate to landscape; it should restructure, not stretch.
- [ ] During a call or Siri, then after it ends, sound comes back. Plug in headphones and unplug them: the
  input restarts.

Tone
- [ ] Play 1,000 Hz at −30 dB with a low volume. "The mic hears it N dB above its surroundings" shows. The tone
  shows on Live.
- [ ] Change the frequency while it plays (the slider, and typing a number). Try a sweep. Stop: there's no
  loud click.

Chat (the main point)
- [ ] **Phone to phone:** with Listen on, send "test" at −30 dB (Far, the default). It goes Sending → Heard back
  · N dB to spare. If it says Not heard back, tap "Send again in Far" (on a Fast message) or raise the level to
  −20 dB.
- [ ] **PC to iPhone:** on the PC, open Audio Lab, go to the inspector's Chat page and pick Lanes 2, My lane 1.
  On the phone, pick Lanes 2, My lane 2. Send "hello phone" from the PC. While it comes in, the phone's log
  shows a placeholder, "Lane 1 is sending…", with a progress bar and "about N s left". Then the message shows on
  the left as Lane 1 with "N dB to spare". The Chat tab gets a badge when it arrives while another tab is open.
  Live's readout shows "Receiving Lane 1" while it comes in, and never a neighbouring lane.
- [ ] **Another lane count:** set the PC to Lanes 4, My lane 3, and leave the phone on 2. The phone still
  decodes it, headed "Lane 3 of 4".
- [ ] **Lane clash:** set both to Lanes 2, My lane 1, and send from the PC. The phone shows "Someone else is
  sending on your lane." with Pick another lane.
- [ ] **iPhone to PC:** send "hello PC" from the phone. The PC's chat log shows it from Lane 2.
- [ ] **CLI instead of the app:** in the desktop app's folder on the PC, run
  `.venv\Scripts\audiolab.exe chat send "hello phone" --lanes 2 --lane 1` to send, and
  `.venv\Scripts\audiolab.exe chat listen --seconds 20 --lanes 2` to decode.
- [ ] Repeat at 1 m and 3 m, in Fast and Far mode, and with 4 and 8 lanes. Record the "dB to spare" and whether
  it works.
- [ ] Name lane 1 "PC" (long-press a bubble > Name lane, or Chat settings > Lane names). Bubbles, the
  placeholder and the "Receiving" chip use the name.
- [ ] Connect Bluetooth headphones. The session doesn't allow Bluetooth: a Bluetooth headset's mic runs at
  16 kHz, too low for 18 kHz. The app should keep using the phone's own mic and speaker. If iOS routes to the
  headset anyway, the Chat tab should show a banner saying the sample rate is too low.
- [ ] Check the frequency response: run a Tone sweep from 15 kHz to 21 kHz on the phone with the PC's Live
  window open. This shows how much the iPhone speaker puts out up there.

Settings and access
- [ ] Turn demo sound on and off: the input switches, and a pretend message arrives on demo sound.
- [ ] VoiceOver: every control reads sensibly. The readout reads the tone, and bubbles read sender, text and
  state.
- [ ] At the largest text sizes nothing overlaps; CI has a screenshot at AccessibilityL.

## Rules for this branch

- **Scope:** work only in `ios/` and `.github/workflows/ios.yml`. The desktop app (`audiolab/`, `checks/`) is on
  master and must not change here.
- **Shared logic:** it stays Foundation-only in `Packages/AudioLabCore` or in the view models, so it also builds
  on the Windows PC. Chat changes must stay bit-compatible with `audiolab/chat.py`: rerun `scripts/crosscheck.py`.
- **Swift:** Swift 6 language mode with complete concurrency checking, iOS 17 minimum, no third-party packages.
  Every Swift file name must be unique within a target; prefix files with the tab (`Live*`, `Chat*`, `Tone*`,
  `Settings*`, `Audio*`).
- **UI tests:** they launch with `-AudioLabSynthetic YES -AudioLabReset YES` and find elements by accessibility
  ID (`live.readout`, `chat.field`, `chat.send`, `chat.bubble.mine`, `tone.play`, `settings.demo`, …).
- **CI:**
  - `.github/workflows/ios.yml` runs on pushes to `ios` that touch `ios/**`. One run is about 10 minutes and is
    billed at the macOS rate.
  - Add `[skip ci]` to the message of commits that only change docs.
  - "The job was not acquired by Runner" means GitHub ran out of capacity; run `gh run rerun <id>`.
  - To get a run's screenshots, run `gh run download <id> --name ui-screenshots`.

## Loose ends

- **Tone prominence:** it reads lower than on the desktop, because the phone's tone finder uses the unpadded
  picture column (AudioLabCore README). Frequency and level agree.
- **Demo sound:** the pretend sender uses −30 dB and three fixed texts every 25 s, always on the current lane
  count. The first is Fast and the other two are Far, so the UI test can catch a placeholder with time left.
- **Windows checks:** besides the package, the Foundation-only view models and engine (all of `AppTests`) build
  and pass on the Windows toolchain in a throwaway SwiftPM harness outside the repo. It needs one trick:
  Windows XCTest can't call `@MainActor` test classes, so each test class is renamed and wrapped by a
  non-isolated `XCTestCase` whose async tests await the original. The SwiftUI views get only `swiftc -parse`
  there.
- **Not ported:** the desktop's colourings (Tones, Changes, Unusual), palettes, the spectrum panel, hover
  readings, recording, sound names (ML), experiments and the room monitor.
- **iPad:** the app is iPhone-only (`TARGETED_DEVICE_FAMILY: 1`).
- **Chat history:** it isn't saved between launches. The desktop doesn't save it either.
