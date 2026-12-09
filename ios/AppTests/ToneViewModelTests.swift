@testable import AudioLab
import DSPCore
import XCTest

@MainActor
final class ToneViewModelTests: XCTestCase {
    private func makeTone() async -> (ToneViewModel, AudioEngine, FakeBackend, AudioPreferences) {
        let preferences = makePreferences()
        let mic = FakeBackend()
        let engine = makeEngine(preferences: preferences, mic: mic)
        let tone = ToneViewModel(engine: engine, preferences: preferences)
        await engine.start()
        return (tone, engine, mic, preferences)
    }

    func testDefaultsMatchTheDesktop() async {
        let (tone, _, _, _) = await makeTone()
        XCTAssertEqual(tone.mode, .steady)
        XCTAssertEqual(tone.frequency, 1_000)
        XCTAssertEqual(tone.fromHz, 40)
        XCTAssertEqual(tone.toHz, 20_000)
        XCTAssertEqual(tone.seconds, 10)
        XCTAssertEqual(tone.levelDB, -30)
        XCTAssertFalse(tone.isPlaying)
    }

    func testPlayStopAndLiveChanges() async {
        let (tone, engine, mic, _) = await makeTone()
        tone.play()
        XCTAssertTrue(tone.isPlaying)
        XCTAssertEqual(engine.tone, .steady(hz: 1_000, levelDB: -30))
        XCTAssertEqual(tone.statusText, "Playing 1,000 Hz at −30 dB")
        tone.frequency = 440
        XCTAssertEqual(mic.tones.last, .steady(hz: 440, levelDB: -30))
        tone.mode = .sweep
        XCTAssertEqual(mic.tones.last, .sweep(fromHz: 40, toHz: 20_000, seconds: 10, levelDB: -30))
        XCTAssertEqual(tone.statusText, "Sweeping 40 Hz to 20,000 Hz every 10 s at −30 dB")
        tone.toggle()
        XCTAssertFalse(tone.isPlaying)
        XCTAssertNil(engine.tone)
        XCTAssertEqual(mic.tones.last, .some(nil))
        XCTAssertNil(tone.statusText)
    }

    func testValuesAreClampedAndSaved() async {
        let (tone, engine, _, preferences) = await makeTone()
        tone.frequency = 50_000
        XCTAssertEqual(tone.frequency, 23_000)
        tone.levelDB = 0
        XCTAssertEqual(tone.levelDB, -6)
        tone.seconds = 0
        XCTAssertEqual(tone.seconds, 1)
        XCTAssertTrue(tone.showsPetWarning)
        let again = ToneViewModel(engine: engine, preferences: preferences)
        XCTAssertEqual(again.frequency, 23_000)
        XCTAssertEqual(again.levelDB, -6)
    }

    func testTheMicHearingTheTone() async {
        let (tone, engine, _, _) = await makeTone()
        tone.play()
        XCTAssertEqual(tone.heardText, "The mic can't hear it yet. Turn the volume up a little or move closer.")
        var update = AnalysisUpdate()
        update.toneUpdated = true
        update.tone = Tone(freqHz: 1_003, levelDB: -40, prominenceDB: 31)
        engine.receive(update)
        XCTAssertEqual(tone.heardText, "The mic hears it 31 dB above its surroundings.")
        update.tone = Tone(freqHz: 60, levelDB: -40, prominenceDB: 31)
        engine.receive(update)
        XCTAssertNil(tone.heard)
    }

    func testLogSliderRoundTrips() {
        XCTAssertEqual(ToneViewModel.sliderPosition(20), 0, accuracy: 1e-12)
        XCTAssertEqual(ToneViewModel.sliderPosition(23_000), 1, accuracy: 1e-12)
        XCTAssertEqual(ToneViewModel.frequency(atSlider: 0), 20)
        XCTAssertEqual(ToneViewModel.frequency(atSlider: 1), 23_000)
        for hz in [20.0, 57, 440, 1_000, 15_200] {
            XCTAssertEqual(ToneViewModel.frequency(atSlider: ToneViewModel.sliderPosition(hz)), hz)
        }
    }

    func testPlayNeedsRunningSound() async {
        let preferences = makePreferences()
        let engine = makeEngine(permission: FakePermission(.undetermined), preferences: preferences)
        let tone = ToneViewModel(engine: engine, preferences: preferences)
        await engine.start()
        XCTAssertFalse(tone.canPlay)
        tone.play()
        XCTAssertFalse(tone.isPlaying)
    }
}
