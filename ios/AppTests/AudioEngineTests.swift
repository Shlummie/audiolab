@testable import AudioLab
import ChatCore
import XCTest

@MainActor
final class AudioEngineTests: XCTestCase {
    func testAsksBeforeUsingTheMicrophone() async {
        let permission = FakePermission(.undetermined)
        let mic = FakeBackend()
        let engine = makeEngine(permission: permission, mic: mic)
        await engine.start()
        XCTAssertEqual(engine.status, .needsPermission)
        XCTAssertNil(mic.deliver, "no mic before the user agrees")
        await engine.requestMicrophone()
        XCTAssertEqual(permission.requests, 1)
        XCTAssertEqual(engine.status, .running)
        XCTAssertEqual(engine.input, .microphone)
        XCTAssertEqual(engine.rates, AudioRates(input: 48_000, output: 48_000))
    }

    func testDeniedStaysDenied() async {
        let engine = makeEngine(permission: FakePermission(.undetermined, answer: false))
        await engine.requestMicrophone()
        XCTAssertEqual(engine.status, .denied)
        let denied = makeEngine(permission: FakePermission(.denied))
        await denied.start()
        XCTAssertEqual(denied.status, .denied)
    }

    func testFallsBackToDemoSoundWhenTheMicWontStart() async {
        let mic = FakeBackend()
        mic.startError = AudioFailure("no microphone is available")
        let engine = makeEngine(mic: mic)
        await engine.start()
        XCTAssertEqual(engine.status, .running)
        XCTAssertEqual(engine.input, .demo)
        XCTAssertNotNil(engine.fallbackReason)
        XCTAssertTrue(engine.fallbackReason?.contains("no microphone is available") ?? false)
    }

    func testForcedDemoSoundNeedsNoPermission() async {
        let permission = FakePermission(.undetermined)
        let demo = FakeBackend(input: .demo)
        let engine = makeEngine(permission: permission, forceDemo: true, demo: demo)
        await engine.start()
        XCTAssertEqual(engine.status, .running)
        XCTAssertEqual(engine.input, .demo)
        XCTAssertEqual(permission.requests, 0)
        XCTAssertTrue(engine.demoChosen)
    }

    func testDemoSoundSettingSwitchesInput() async {
        let preferences = makePreferences()
        let mic = FakeBackend()
        let demo = FakeBackend(input: .demo)
        let engine = makeEngine(preferences: preferences, mic: mic, demo: demo)
        await engine.start()
        XCTAssertEqual(engine.input, .microphone)
        await engine.setDemoSound(true)
        XCTAssertEqual(engine.input, .demo)
        XCTAssertEqual(mic.stopCount, 1)
        XCTAssertTrue(preferences.demoSound)
        await engine.setDemoSound(false)
        XCTAssertEqual(engine.input, .microphone)
    }

    func testChatPlanReachesTheDemoSender() async throws {
        let demo = FakeBackend(input: .demo)
        let engine = makeEngine(forceDemo: true, demo: demo)
        await engine.start()
        engine.configureChat(plan: try ChatPlan(lanes: 4), myLane: 3, listen: true)
        XCTAssertEqual(demo.demoChats.last?.lanes, 4)
        XCTAssertEqual(demo.demoChats.last?.avoiding, 3)
        XCTAssertTrue(engine.isListening)
        let generation = engine.chatGeneration
        engine.configureChat(plan: try ChatPlan(lanes: 8), myLane: 1, listen: true)
        XCTAssertEqual(engine.chatGeneration, generation, "every lane count is decoded: no new receivers")
        XCTAssertEqual(demo.demoChats.last?.lanes, 8)
        engine.configureChat(plan: try ChatPlan(lanes: 8), myLane: 1, listen: false)
        XCTAssertFalse(engine.isListening)
        XCTAssertGreaterThan(engine.chatGeneration, generation)
    }

    func testAnEightLaneMessageNamesNoOtherLaneCount() async throws {
        let mic = FakeBackend()
        mic.loopback = false
        let engine = makeEngine(mic: mic)
        var seen = Set<ChatLaneKey>()
        var messages: [ChatMessage] = []
        engine.observe { update in
            seen.formUnion(update.chatProgress.keys)
            messages += update.messages
        }
        await engine.start()
        engine.configureChat(plan: try ChatPlan(lanes: 2), myLane: 1, listen: true)
        let samples = try chatEncode("hi", plan: ChatPlan(lanes: 8), lane: 7, sampleRate: 48_000, mode: .far)
        mic.feed(FakeBackend.quiet(seconds: 0.5) + samples + FakeBackend.quiet(seconds: 2))
        let heard = await waitUntil(timeout: 60) { !messages.isEmpty }
        XCTAssertTrue(heard)
        XCTAssertEqual(messages.map(\.text), ["hi"])
        XCTAssertEqual(seen, [ChatLaneKey(lanes: 8, lane: 7)], "the 2- and 4-lane bands over lane 7 rang")
    }

    func testClipsNeedRunningSoundAndFinish() async throws {
        let engine = makeEngine(permission: FakePermission(.undetermined))
        XCTAssertThrowsError(try engine.playClip([0, 0, 0]))
        let mic = FakeBackend()
        mic.loopback = false
        let running = makeEngine(mic: mic)
        await running.start()
        try running.playClip([Float](repeating: 0, count: 48_000))
        XCTAssertEqual(running.clip?.seconds, 1)
        mic.finishClip()
        XCTAssertNil(running.clip)
    }

    func testAnalysisReachesObservers() async {
        let mic = FakeBackend()
        let engine = makeEngine(mic: mic)
        var updates: [AnalysisUpdate] = []
        engine.observe { updates.append($0) }
        await engine.start()
        let tone = (0..<48_000).map { Float(0.1 * sin(2 * Double.pi * 1_000 * Double($0) / 48_000)) }
        mic.feed(tone)
        let got = await waitUntil { updates.contains { $0.tone != nil } }
        XCTAssertTrue(got)
        let found = updates.last { $0.tone != nil }?.tone
        XCTAssertEqual(found?.freqHz ?? 0, 1_000, accuracy: 5)
        XCTAssertGreaterThan(updates.last?.peakDBFS ?? -120, -25)
        XCTAssertFalse(updates.flatMap(\.columns).isEmpty)
    }

    func testDemoSoundMakesAPictureAndAMessage() async throws {
        let backend = AudioDemoBackend(firstMessageAfter: 0.2, messageEvery: 60)
        let engine = AudioEngine(preferences: makePreferences(), permission: FakePermission(), forceDemo: true,
                                 makeMicrophone: { FakeBackend() }, makeDemo: { backend })
        var messages: [ChatMessage] = []
        var tones = 0
        engine.observe { update in
            messages += update.messages
            if update.tone != nil {
                tones += 1
            }
        }
        await engine.start()
        engine.configureChat(plan: try ChatPlan(lanes: 2), myLane: 1, listen: true)
        let heard = await waitUntil(timeout: 30) { !messages.isEmpty }
        XCTAssertTrue(heard, "the demo's pretend sender should be decoded")
        XCTAssertEqual(messages.first?.text, AudioDemoGenerator.texts[0])
        XCTAssertEqual(messages.first?.lane, 2)
        XCTAssertGreaterThan(tones, 0)
        engine.stop()
    }
}
