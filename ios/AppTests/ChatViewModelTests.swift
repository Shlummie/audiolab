@testable import AudioLab
import ChatCore
import XCTest

@MainActor
final class ChatViewModelTests: XCTestCase {
    private func makeChat(loopback: Bool = true) async -> (ChatViewModel, AudioEngine, FakeBackend, AudioPreferences) {
        let preferences = makePreferences()
        let mic = FakeBackend()
        mic.loopback = loopback
        let engine = makeEngine(preferences: preferences, mic: mic)
        let chat = ChatViewModel(engine: engine, preferences: preferences)
        await engine.start()
        return (chat, engine, mic, preferences)
    }

    func testDefaultsMatchTheDesktop() async {
        let (chat, _, _, _) = await makeChat()
        XCTAssertEqual(chat.lanes, 2)
        XCTAssertEqual(chat.myLane, 1)
        XCTAssertEqual(chat.mode, .far, "new installs send in Far (desktop C2)")
        XCTAssertEqual(chat.levelDB, -30)
        XCTAssertTrue(chat.listen)
        XCTAssertEqual(chat.summary, "Lane 1 of 2 · Far · −30 dB")
    }

    func testByteCounterCountsUTF8AndWarnsNearTheLimit() async {
        let (chat, _, _, _) = await makeChat()
        chat.draft = "héllo"
        XCTAssertEqual(chat.byteCount, 6)
        XCTAssertEqual(chat.counterText, "6/64")
        XCTAssertFalse(chat.isNearLimit)
        chat.draft = String(repeating: "a", count: 56)
        XCTAssertTrue(chat.isNearLimit)
        XCTAssertFalse(chat.isTooLong)
        XCTAssertTrue(chat.canSend)
        chat.draft = String(repeating: "a", count: 65)
        XCTAssertTrue(chat.isTooLong)
        XCTAssertFalse(chat.canSend)
        XCTAssertNil(chat.airtimeText)
    }

    func testAirtimeUsesThePlan() async throws {
        let (chat, _, _, _) = await makeChat()
        chat.draft = "Hello"
        let seconds = try ChatPlan(lanes: 2).seconds("Hello", mode: .far)
        XCTAssertEqual(chat.airtimeText, "\(ChatFormat.duration(seconds)) on air")
        chat.draft = "   "
        XCTAssertNil(chat.airtimeText)
        XCTAssertFalse(chat.canSend)
    }

    func testSettingsAreSavedAndMyLaneFollowsTheLaneCount() async {
        let (chat, engine, _, preferences) = await makeChat()
        let before = engine.chatGeneration
        chat.lanes = 8
        chat.myLane = 7
        chat.mode = .fast
        chat.levelDB = -45.4
        XCTAssertEqual(chat.levelDB, -45)
        XCTAssertEqual(engine.chatGeneration, before, "settings other than Listen keep the receivers")
        chat.listen = false
        XCTAssertGreaterThan(engine.chatGeneration, before)
        chat.listen = true
        chat.lanes = 4
        XCTAssertEqual(chat.myLane, 4)

        let again = ChatViewModel(engine: engine, preferences: preferences)
        XCTAssertEqual(again.lanes, 4)
        XCTAssertEqual(again.myLane, 4)
        XCTAssertEqual(again.mode, .fast)
        XCTAssertEqual(again.levelDB, -45)
    }

    func testLevelIsKeptInRange() async {
        let (chat, _, _, _) = await makeChat()
        chat.levelDB = -80
        XCTAssertEqual(chat.levelDB, -60)
        chat.levelDB = 0
        XCTAssertEqual(chat.levelDB, -10)
    }

    func testLaneNamesAreTrimmedCutAndSaved() async {
        let (chat, engine, _, preferences) = await makeChat()
        chat.rename(lanes: 2, lane: 2, to: "  Desk PC  ")
        XCTAssertEqual(chat.laneLabel(lanes: 2, lane: 2), "Desk PC")
        XCTAssertEqual(chat.lanePickerLabel(2), "Lane 2 · Desk PC")
        XCTAssertEqual(chat.laneLabel(lanes: 4, lane: 2), "Lane 2")
        chat.rename(lanes: 2, lane: 1, to: String(repeating: "x", count: 40))
        XCTAssertEqual(chat.laneLabel(lanes: 2, lane: 1).count, ChatLaneNames.maxLength)
        chat.rename(lanes: 2, lane: 9, to: "nope")
        XCTAssertNil(chat.names.name(lanes: 2, lane: 9))

        let again = ChatViewModel(engine: engine, preferences: preferences)
        XCTAssertEqual(again.laneLabel(lanes: 2, lane: 2), "Desk PC")
        chat.rename(lanes: 2, lane: 2, to: "")
        XCTAssertEqual(chat.laneLabel(lanes: 2, lane: 2), "Lane 2")
    }

    func testModeHelpFollowsTheDesktopWording() async {
        let (chat, _, _, _) = await makeChat()
        XCTAssertTrue(chat.modeHelp(.fast).hasPrefix("Fast: about "))
        XCTAssertTrue(chat.modeHelp(.far).contains("dB weaker, so it reaches further."))
    }

    func testMyMessageIsHeardBackThroughTheRoom() async {
        let (chat, _, mic, _) = await makeChat()
        chat.draft = "Hi there"
        chat.send()
        XCTAssertEqual(chat.phase, .preparing)
        XCTAssertEqual(chat.draft, "")
        XCTAssertEqual(chat.sendLabel, "Preparing…")
        let heard = await waitUntil { chat.entries.first?.state == .heardBack }
        XCTAssertTrue(heard, "state: \(String(describing: chat.entries.first?.state))")
        XCTAssertEqual(mic.played.count, 1)
        let entry = try? XCTUnwrap(chat.entries.first)
        XCTAssertEqual(entry?.mine, true)
        XCTAssertEqual(entry?.text, "Hi there")
        XCTAssertEqual(entry?.lane, 1)
        XCTAssertTrue(chat.stateText(entry!).hasPrefix("Heard back"))
        XCTAssertEqual(chat.entries.filter { !$0.mine }.count, 0, "my own message must not show as someone else's")
        mic.finishClip()
        chat.tick()
        XCTAssertEqual(chat.phase, .idle)
        XCTAssertEqual(chat.entries.first?.state, .heardBack)
    }

    func testMyMessageIsNotHeardBackWhenTheMicMissesIt() async {
        let (chat, _, mic, _) = await makeChat(loopback: false)
        chat.heardBackSeconds = 0.2
        chat.draft = "Anyone?"
        chat.send()
        let sending = await waitUntil { chat.entries.first?.state == .sending }
        XCTAssertTrue(sending)
        XCTAssertTrue(chat.sendLabel.hasPrefix("Sending… "))
        XCTAssertTrue(chat.entries[0].canHear)
        mic.finishClip()
        chat.tick()
        XCTAssertEqual(chat.entries[0].state, .sent)
        XCTAssertTrue(chat.isWaiting)
        let lost = await waitUntil(timeout: 3) {
            chat.tick()
            return chat.entries[0].state == .notHeardBack
        }
        XCTAssertTrue(lost)
        XCTAssertEqual(chat.stateText(chat.entries[0]), "Not heard back")
        XCTAssertFalse(chat.isWaiting)
    }

    func testCancelStopsTheMessageOnAir() async {
        let (chat, engine, _, _) = await makeChat(loopback: false)
        chat.draft = "Stop me"
        chat.send()
        _ = await waitUntil { chat.entries.first?.state == .sending }
        chat.cancelSend()
        XCTAssertEqual(chat.phase, .idle)
        XCTAssertEqual(chat.entries[0].state, .stopped)
        XCTAssertNil(engine.clip)
        XCTAssertEqual(chat.stateText(chat.entries[0]), "Stopped")
    }

    func testListeningOffMeansNotChecked() async {
        let (chat, _, mic, _) = await makeChat(loopback: false)
        chat.listen = false
        chat.draft = "Quiet"
        chat.send()
        _ = await waitUntil { chat.entries.first?.state == .sending }
        XCTAssertFalse(chat.entries[0].canHear)
        mic.finishClip()
        chat.tick()
        XCTAssertEqual(chat.entries[0].state, .sent)
        XCTAssertFalse(chat.isWaiting)
        XCTAssertTrue(chat.detail(of: chat.entries[0]).contains("Listening was off"))
    }

    func testSomeoneElsesMessageArrivesAndCountsAsUnread() async throws {
        let (chat, _, mic, _) = await makeChat()
        chat.isVisible = false
        let samples = try chatEncode("From the PC", plan: ChatPlan(lanes: 2), lane: 2, sampleRate: 48_000)
        mic.feed(FakeBackend.quiet(seconds: 0.2) + samples + FakeBackend.quiet(seconds: 2))
        let arrived = await waitUntil { !chat.entries.isEmpty }
        XCTAssertTrue(arrived)
        let entry = try XCTUnwrap(chat.entries.first)
        XCTAssertFalse(entry.mine)
        XCTAssertEqual(entry.text, "From the PC")
        XCTAssertEqual(entry.lane, 2)
        XCTAssertNotNil(ChatFormat.spare(entry.spareDB, atLeast: entry.capped))
        XCTAssertEqual(chat.unread, 1)
        chat.isVisible = true
        XCTAssertEqual(chat.unread, 0)
    }

    func testMessagesFromBeforeListeningRestartedAreDropped() async throws {
        let (chat, engine, _, _) = await makeChat()
        let old = engine.chatGeneration
        chat.listen = false
        chat.listen = true
        XCTAssertGreaterThan(engine.chatGeneration, old)
        let message = ChatMessage(text: "old", lanes: 2, lane: 2, mode: .fast, startS: 0, endS: 1, snrDB: 20,
                                  spareDB: 23, freqOffsetHz: 0)
        var update = AnalysisUpdate()
        update.messages = [message]
        update.chatGeneration = old
        chat.apply(update)
        XCTAssertTrue(chat.entries.isEmpty)
        update.chatGeneration = engine.chatGeneration
        chat.apply(update)
        XCTAssertEqual(chat.entries.count, 1)
    }

    func testReceivingChipWording() async {
        let (chat, engine, _, _) = await makeChat()
        var update = AnalysisUpdate()
        update.chatGeneration = engine.chatGeneration
        update.chatProgress = [ChatLaneKey(lanes: 2, lane: 2): ChatProgress(heardS: 0.5, totalS: 3)]
        chat.apply(update)
        XCTAssertEqual(chat.receivingText, "Receiving Lane 2")
        chat.rename(lanes: 2, lane: 2, to: "Sam")
        XCTAssertEqual(chat.receivingText, "Receiving Sam")
        update.chatProgress = [ChatLaneKey(lanes: 2, lane: 1): ChatProgress(heardS: 0.2, totalS: 3),
                               ChatLaneKey(lanes: 4, lane: 3): ChatProgress(heardS: 0.1, totalS: 6),
                               ChatLaneKey(lanes: 2, lane: 2): ChatProgress(heardS: 0.3, totalS: 3),
                               ChatLaneKey(lanes: 8, lane: 6): ChatProgress(heardS: 0.3, totalS: nil)]
        chat.apply(update)
        XCTAssertEqual(chat.receivingText, "Receiving Lane 1, Sam and Lane 3 of 4",
                       "only frames whose header has checked; another lane count says so")
    }

    /// A clock the test moves by hand.
    private final class Clock {
        var t = Date(timeIntervalSinceReferenceDate: 1_000)
    }

    private func makeTimedChat() async -> (ChatViewModel, AudioEngine, Clock) {
        let preferences = makePreferences()
        let engine = makeEngine(preferences: preferences)
        let clock = Clock()
        let chat = ChatViewModel(engine: engine, preferences: preferences, now: { clock.t })
        await engine.start()
        return (chat, engine, clock)
    }

    private func progress(_ chat: ChatViewModel, _ engine: AudioEngine,
                          _ frames: [ChatLaneKey: ChatProgress], messages: [ChatMessage] = []) {
        var update = AnalysisUpdate()
        update.chatGeneration = engine.chatGeneration
        update.chatProgress = frames
        update.messages = messages
        chat.apply(update)
    }

    func testIncomingPlaceholderFollowsTheReceivers() async {
        let (chat, engine, clock) = await makeTimedChat()
        let lane2 = ChatLaneKey(lanes: 2, lane: 2)
        // a frame start (no header yet): nothing at first, "A message is arriving…" after half a second
        progress(chat, engine, [lane2: ChatProgress(heardS: 0.2, totalS: nil)])
        XCTAssertTrue(chat.incoming.isEmpty)
        XCTAssertNil(chat.receivingText)
        clock.t += 0.6
        progress(chat, engine, [lane2: ChatProgress(heardS: 0.8, totalS: nil)])
        XCTAssertEqual(chat.incoming.map(\.key), [nil])
        XCTAssertEqual(chat.incomingTitle(chat.incoming[0]), "A message is arriving…")
        XCTAssertNil(chat.incomingNote(chat.incoming[0]))
        // the header checks: who and how far
        clock.t += 0.5
        progress(chat, engine, [lane2: ChatProgress(heardS: 1.3, totalS: 13.3)])
        XCTAssertEqual(chat.incoming.map(\.key), [lane2])
        XCTAssertEqual(chat.incomingTitle(chat.incoming[0]), "Lane 2 is sending…")
        XCTAssertEqual(chat.incomingNote(chat.incoming[0]), "about 12 s left")
        XCTAssertEqual(chat.incoming[0].fraction, 1.3 / 13.3, accuracy: 1e-9)
        chat.rename(lanes: 2, lane: 2, to: "Anna")
        XCTAssertEqual(chat.incomingTitle(chat.incoming[0]), "Anna is sending…")
        progress(chat, engine, [lane2: ChatProgress(heardS: 12.6, totalS: 13.3)])
        XCTAssertEqual(chat.incomingNote(chat.incoming[0]), "almost there")
        // its message replaces it at once
        let message = ChatMessage(text: "hello", lanes: 2, lane: 2, mode: .far, startS: 0, endS: 13.3, snrDB: 20,
                                  spareDB: 32, freqOffsetHz: 0)
        progress(chat, engine, [:], messages: [message])
        XCTAssertTrue(chat.incoming.isEmpty)
        XCTAssertEqual(chat.entries.map(\.text), ["hello"])
        XCTAssertEqual(chat.entries.first?.mode, .far)
    }

    func testPlaceholderWithoutAMessageGoesAfterAMoment() async {
        let (chat, engine, clock) = await makeTimedChat()
        let key = ChatLaneKey(lanes: 4, lane: 3)
        progress(chat, engine, [key: ChatProgress(heardS: 2, totalS: 6)])
        XCTAssertEqual(chat.incomingTitle(chat.incoming[0]), "Lane 3 of 4 is sending…")
        progress(chat, engine, [:])                      // the frame ended without a message (CRC failed)
        XCTAssertEqual(chat.incoming.count, 1, "it waits a moment for its message")
        clock.t += 1.0
        chat.tick()
        XCTAssertEqual(chat.incoming.count, 1)
        clock.t += 1.0
        chat.tick()
        XCTAssertTrue(chat.incoming.isEmpty)
        // the input stops sending blocks: what was coming in clears too
        progress(chat, engine, [key: ChatProgress(heardS: 2, totalS: 6)])
        XCTAssertEqual(chat.receivingText, "Receiving Lane 3 of 4")
        clock.t += 1.2
        chat.tick()
        XCTAssertNil(chat.receivingText)
        clock.t += 1.6
        chat.tick()
        XCTAssertTrue(chat.incoming.isEmpty)
        XCTAssertFalse(chat.isWaiting)
    }

    func testNoPlaceholderForMyOwnEcho() async throws {
        let (chat, engine, mic, _) = await makeChat(loopback: false)
        chat.draft = "Me"
        chat.send()
        _ = await waitUntil { chat.entries.first?.state == .sending }
        let mine = ChatLaneKey(lanes: 2, lane: 1)
        progress(chat, engine, [mine: ChatProgress(heardS: 1, totalS: 9)])
        XCTAssertTrue(chat.incoming.isEmpty)
        XCTAssertNil(chat.receivingText)
        progress(chat, engine, [ChatLaneKey(lanes: 2, lane: 2): ChatProgress(heardS: 1, totalS: nil)])
        XCTAssertTrue(chat.incoming.isEmpty, "no guessing while my own message makes the lanes ring")
        mic.finishClip()
    }

    func testAMessageOnAnotherLaneCountDecodesAndSaysSo() async throws {
        let (chat, _, mic, _) = await makeChat()
        let text = "Four lanes over here, lane three"
        let samples = try chatEncode(text, plan: ChatPlan(lanes: 4), lane: 3, sampleRate: 48_000, mode: .fast)
        // the first part: the placeholder names the sender once the header has checked
        let cut = samples.count * 7 / 10
        mic.feed(FakeBackend.quiet(seconds: 0.2) + Array(samples[..<cut]))
        let placeholder = await waitUntil { chat.incoming.contains { $0.key == ChatLaneKey(lanes: 4, lane: 3) } }
        XCTAssertTrue(placeholder, "incoming: \(chat.incoming)")
        if let item = chat.incoming.first(where: { $0.key != nil }) {
            XCTAssertEqual(chat.incomingTitle(item), "Lane 3 of 4 is sending…")
            XCTAssertNotNil(chat.incomingNote(item))
        }
        XCTAssertEqual(chat.receivingText, "Receiving Lane 3 of 4")
        mic.feed(Array(samples[cut...]) + FakeBackend.quiet(seconds: 2))
        let arrived = await waitUntil { !chat.entries.isEmpty }
        XCTAssertTrue(arrived)
        let entry = try XCTUnwrap(chat.entries.first)
        XCTAssertEqual(entry.text, text)
        XCTAssertEqual(entry.lanes, 4)
        XCTAssertEqual(entry.lane, 3)
        XCTAssertEqual(chat.sender(lanes: entry.lanes, lane: entry.lane), "Lane 3 of 4")
        XCTAssertTrue(chat.incoming.isEmpty)
        XCTAssertFalse(chat.laneClash)
    }

    func testSomeoneElseOnMyLaneIsFlagged() async {
        let (chat, engine, _, _) = await makeChat()
        let message = ChatMessage(text: "me too", lanes: 2, lane: 1, mode: .fast, startS: 0, endS: 1, snrDB: 20,
                                  spareDB: 23, freqOffsetHz: 0)
        progress(chat, engine, [:], messages: [message])
        XCTAssertTrue(chat.laneClash)
        XCTAssertFalse(chat.entries[0].mine)
        chat.myLane = 2
        XCTAssertFalse(chat.laneClash)
    }

    func testNotHeardBackOffersSendAgainInFar() async {
        let (chat, _, mic, _) = await makeChat(loopback: false)
        chat.heardBackSeconds = 0.2
        chat.mode = .fast
        chat.draft = "Anyone?"
        chat.send()
        _ = await waitUntil { chat.entries.first?.state == .sending }
        XCTAssertNil(chat.sendAgainLabel(chat.entries[0]))
        mic.finishClip()
        let lost = await waitUntil(timeout: 3) {
            chat.tick()
            return chat.entries[0].state == .notHeardBack
        }
        XCTAssertTrue(lost)
        XCTAssertEqual(chat.sendAgainLabel(chat.entries[0]), "Send again in Far")
        XCTAssertTrue(chat.sendAgainHint(chat.entries[0]).contains("dB weaker"))
        chat.sendAgain(chat.entries[0])
        let again = await waitUntil { chat.entries.count == 2 && chat.entries[1].state == .sending }
        XCTAssertTrue(again)
        XCTAssertEqual(chat.entries[1].text, "Anyone?")
        XCTAssertEqual(chat.entries[1].mode, .far)
        XCTAssertEqual(chat.mode, .fast, "the Mode setting stays as it is")
        XCTAssertTrue(chat.entries[0].retried)
        XCTAssertNil(chat.sendAgainLabel(chat.entries[0]))
        XCTAssertEqual(mic.played.count, 2)
        XCTAssertGreaterThan(mic.played[1].count, mic.played[0].count, "Far is slower")
        // a Far message that wasn't heard back offers plain "Send again"
        mic.finishClip()
        let lostAgain = await waitUntil(timeout: 3) {
            chat.tick()
            return chat.entries[1].state == .notHeardBack
        }
        XCTAssertTrue(lostAgain)
        XCTAssertEqual(chat.sendAgainLabel(chat.entries[1]), "Send again")
    }

    func testHeardBackGoesToTheNewestOfTwoSameTexts() async {
        let (chat, engine, mic, _) = await makeChat(loopback: false)
        chat.mode = .fast
        for count in 1...2 {
            chat.draft = "hi"
            chat.send()
            _ = await waitUntil { chat.entries.count == count && chat.entries.last?.state == .sending }
            mic.finishClip()
            chat.tick()
        }
        XCTAssertEqual(chat.entries.map(\.state), [.sent, .sent])
        let echo = ChatMessage(text: "hi", lanes: 2, lane: 1, mode: .fast, startS: 0, endS: 1, snrDB: 20,
                               spareDB: 23, freqOffsetHz: 0)
        progress(chat, engine, [:], messages: [echo])
        XCTAssertEqual(chat.entries.map(\.state), [.sent, .heardBack])
        XCTAssertFalse(chat.laneClash, "my own echo isn't someone else")
    }

    func testProblemsAreExplained() async {
        let preferences = makePreferences()
        let engine = makeEngine(permission: FakePermission(.denied), preferences: preferences)
        let chat = ChatViewModel(engine: engine, preferences: preferences)
        await engine.start()
        XCTAssertEqual(engine.status, .denied)
        XCTAssertNotNil(chat.problem)
        XCTAssertFalse(chat.canSend)
    }

    func testSpareWording() {
        XCTAssertEqual(ChatFormat.spare(12.4), "12 dB to spare")
        XCTAssertEqual(ChatFormat.spare(20, atLeast: true), "At least 20 dB to spare")
        XCTAssertEqual(ChatFormat.spare(0.2), "Only just heard")
        XCTAssertNil(ChatFormat.spare(nil))
        XCTAssertEqual(ChatFormat.duration(4.23), "4.2 s")
        XCTAssertEqual(ChatFormat.duration(12.4), "12 s")
        XCTAssertEqual(ChatFormat.duration(125), "2 min 05 s")
        XCTAssertEqual(ChatFormat.left(2.1), "3 s")
        XCTAssertEqual(ChatFormat.left(125), "2:05")
        XCTAssertEqual(ChatFormat.letters(bitsPerSecond: 40), "about 5 letters a second")
        XCTAssertEqual(ChatFormat.letters(bitsPerSecond: 4), "about one letter every 2 s")
    }
}
