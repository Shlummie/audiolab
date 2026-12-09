import XCTest
@testable import ChatCore

/// The receiver's view of messages still coming in (chat.py `Receiver.progress` / `receiving`), long-recording
/// decoding and `snrCapped`; the ideas of the desktop's checks/chat.py on the Swift side.
final class ChatProgressTests: XCTestCase {
    private static let text = "meet at the cafe at 6"

    /// White noise of standard deviation `sigma` added to `x` (deterministic).
    private func noisy(_ x: [Float], sigma: Double, seed: UInt64) -> [Float] {
        var rng = SplitMix(seed: seed)
        return x.map { v in
            let u1 = (Double(rng.next() >> 11) + 1) / 9_007_199_254_740_992
            let u2 = Double(rng.next() >> 11) / 9_007_199_254_740_992
            return v + Float(sigma * (-2 * log(u1)).squareRoot() * cos(2 * Double.pi * u2))
        }
    }

    private func zeros(_ n: Int) -> [Float] { [Float](repeating: 0, count: n) }

    /// Mid-message: the lane and seconds heard, the frame's whole length once its header has checked, and no
    /// lane at all while the header is still coming in.
    func testProgressWhileAMessageComesIn() throws {
        let plan = try ChatPlan(lanes: 2)
        let msg = try chatEncode(Self.text, plan: plan, lane: 2, sampleRate: 48_000)
        let x = noisy(zeros(19_200) + msg + zeros(48_000), sigma: 0.001, seed: 1)
        let seconds = plan.seconds(Self.text, mode: .fast)

        let rx = ChatReceiver(plan: plan, sampleRate: 48_000, lanes: [2])
        let half = 19_200 + msg.count * 6 / 10
        XCTAssertTrue(rx.feed(Array(x[0..<half])).isEmpty)
        let receiving = rx.receiving()
        XCTAssertEqual(Set(receiving.keys), [2])
        let heard = try XCTUnwrap(receiving[2])
        XCTAssertGreaterThan(heard, 0.5)
        XCTAssertLessThan(heard, seconds)
        let full = rx.progress()
        XCTAssertEqual(Set(full.keys), [2])
        XCTAssertEqual(full[2]?.heardS ?? -1, heard, accuracy: 1e-9)
        XCTAssertEqual(full[2]?.totalS ?? 0, seconds - 2 * Proto.fadeS, accuracy: 0.05)

        // in small blocks: first a frame without a length (header coming in) and no lane in receiving(), then
        // the lane with the length; receiving() never names a lane whose length isn't known
        let stream = ChatReceiver(plan: plan, sampleRate: 48_000)
        var sawHeader = false, sawPayload = false
        var got: [ChatMessage] = []
        for i in stride(from: 0, to: x.count, by: 1600) {
            got += stream.feed(Array(x[i..<min(x.count, i + 1600)]))
            let p = stream.progress(), r = stream.receiving()
            XCTAssertTrue(Set(p.keys).isSubset(of: [2]), "progress named \(p.keys.sorted())")
            if let q = p[2] {
                if q.totalS == nil {
                    sawHeader = true
                    XCTAssertNil(r[2])
                } else {
                    sawPayload = true
                    XCTAssertEqual(r[2] ?? -1, q.heardS, accuracy: 1e-12)
                }
            }
        }
        XCTAssertTrue(sawHeader)
        XCTAssertTrue(sawPayload)
        XCTAssertEqual(got.map(\.text), [Self.text])
        XCTAssertTrue(stream.progress().isEmpty)
    }

    /// A loud message makes its neighbouring lanes ring (their tracks synchronise and can even pass a header
    /// checksum); progress() and receiving() name only the lane that sends.
    func testOnlyTheSendingLaneShowsNotItsNeighbours() throws {
        let cases: [(text: String, lanes: Int, lane: Int, level: Double, seed: UInt64)] = [
            ("hi from five", 8, 5, -30, 5), ("hi from five", 4, 2, -30, 5), ("hi from five", 2, 1, -30, 5),
            ("on my way, ten minutes", 8, 5, -30, 2), ("on my way, ten minutes", 4, 2, -24, 1),
            ("on my way, ten minutes", 8, 4, -20, 3), ("loud and close", 4, 3, -12, 4),
        ]
        var rawGhosts = 0
        for c in cases {
            let plan = try ChatPlan(lanes: c.lanes)
            let msg = try chatEncode(c.text, plan: plan, lane: c.lane, sampleRate: 48_000, levelDB: c.level)
            let x = noisy(zeros(24_000) + msg + zeros(48_000), sigma: 0.001, seed: c.seed)
            let rx = ChatReceiver(plan: plan, sampleRate: 48_000)
            var seen = Set<Int>(), seenProgress = Set<Int>()
            var got: [ChatMessage] = []
            for i in stride(from: 0, to: x.count, by: 1600) {
                got += rx.feed(Array(x[i..<min(x.count, i + 1600)]))
                seen.formUnion(rx.receiving().keys)
                seenProgress.formUnion(rx.progress().keys)
                rawGhosts += rx.unfilteredFrames.filter { $0.lane != c.lane }.count
            }
            let key = "\(c.lanes)/\(c.lane) \(c.text) \(c.level) dB"
            XCTAssertEqual(seen, [c.lane], key)
            XCTAssertEqual(seenProgress, [c.lane], key)
            XCTAssertEqual(got.map(\.lane), [c.lane], key)
        }
        // the filter had something to do: neighbouring tracks did pick the loud messages up
        XCTAssertGreaterThan(rawGhosts, 0)
    }

    /// Two real neighbours at once (one 6 dB quieter) are both reported, and both decode.
    func testTwoNeighboursSendingAtOnceAreBothShown() throws {
        let plan = try ChatPlan(lanes: 8)
        let n4 = try chatEncode("lane four here", plan: plan, lane: 4, sampleRate: 48_000, levelDB: -30)
        let n5 = try chatEncode("lane five too", plan: plan, lane: 5, sampleRate: 48_000, levelDB: -36)
        var pair = zeros(48_000 * 12)
        for (j, v) in n4.enumerated() { pair[12_000 + j] += v }
        for (j, v) in n5.enumerated() { pair[30_000 + j] += v }
        pair = noisy(pair, sigma: 0.001, seed: 9)
        let rx = ChatReceiver(plan: plan, sampleRate: 48_000)
        var bothSeen = false
        var got: [ChatMessage] = []
        for i in stride(from: 0, to: pair.count, by: 1600) {
            got += rx.feed(Array(pair[i..<min(pair.count, i + 1600)]))
            bothSeen = bothSeen || Set(rx.receiving().keys) == [4, 5]
        }
        XCTAssertTrue(bothSeen)
        XCTAssertEqual(got.map(\.lane).sorted(), [4, 5])
    }

    /// One receiver per lane count fed the same sound (as the app runs them): a message on 8 lanes makes the
    /// 2- and 4-lane plans' bands over it ring, and their own receivers' filters can't see the 8-lane frame.
    /// chatProgressAcross names only the lane that sends (the desktop's progress_across).
    func testOnlyTheSenderShowsAcrossLaneCounts() throws {
        let cases: [(lane: Int, mode: ChatMode, text: String, seed: UInt64)] = [
            (7, .far, "far on seven", 11), (3, .fast, "fast on three", 12), (1, .far, "hi", 13),
        ]
        var perReceiverGhosts = 0
        for c in cases {
            let msg = try chatEncode(c.text, plan: ChatPlan(lanes: 8), lane: c.lane, sampleRate: 48_000, mode: c.mode)
            let x = noisy(zeros(24_000) + msg + zeros(48_000), sigma: 0.001, seed: c.seed)
            let rxs = try ChatPlan.laneCounts.map { ChatReceiver(plan: try ChatPlan(lanes: $0), sampleRate: 48_000) }
            var seen = Set<ChatLaneKey>()
            var got: [ChatMessage] = []
            for i in stride(from: 0, to: x.count, by: 4800) {
                let block = Array(x[i..<min(x.count, i + 4800)])
                for rx in rxs { got += rx.feed(block) }
                seen.formUnion(chatProgressAcross(rxs).keys)
                for rx in rxs where rx.plan.lanes != 8 { perReceiverGhosts += rx.progress().count }
            }
            for rx in rxs { got += rx.flush() }
            let key = "8/\(c.lane) \(c.mode)"
            XCTAssertEqual(seen, [ChatLaneKey(lanes: 8, lane: c.lane)], key)
            XCTAssertEqual(got.map { ChatLaneKey(lanes: $0.lanes, lane: $0.lane) }, [ChatLaneKey(lanes: 8, lane: c.lane)],
                           key)
            XCTAssertEqual(got.map(\.text), [c.text], key)
        }
        XCTAssertGreaterThan(perReceiverGhosts, 0, "the other lane counts' own filters let ghosts through")
    }

    /// Clean Far messages that the old sync step lost: it summed the six windows' matches as they were, so two
    /// clean preamble windows outvoted the sync and down windows and it locked one symbol early. The windows now
    /// count on a log scale (chat.py, 2026-11-05). These seeds were lost before (2 % of 400 clean Far messages).
    func testCleanFarMessagesSyncOnTheRightSymbol() throws {
        let texts = ["hello there", "see you", "on my way", "ok", "meet at the cafe at 6"]
        for seed: UInt64 in [52, 95, 117] {
            var rng = SplitMix(seed: seed &* 7919)
            let lanes = [2, 4, 8][Int(rng.next() % 3)]
            let lane = 1 + Int(rng.next() % UInt64(lanes))
            let text = texts[Int(rng.next() % UInt64(texts.count))]
            let lead = 0.1 + Double(rng.next() % 1000) / 1000
            let plan = try ChatPlan(lanes: lanes)
            let msg = try chatEncode(text, plan: plan, lane: lane, sampleRate: 48_000, mode: .far)
            let x = noisy(zeros(Int(lead * 48_000)) + msg + zeros(24_000), sigma: 0.0003, seed: seed)
            let rx = ChatReceiver(plan: plan, sampleRate: 48_000, lanes: [lane])
            let got = rx.feed(x) + rx.flush()
            XCTAssertEqual(got.map(\.text), [text], "seed \(seed): \(lanes)/\(lane) \(text)")
        }
    }

    /// chatDecode reads a long recording 10 s at a time: a message across a block boundary still decodes, and
    /// the result matches one receiver fed everything at once.
    func testDecodeReadsLongRecordingsInBlocks() throws {
        XCTAssertEqual(Proto.decodeBlockS, 10)
        let plan = try ChatPlan(lanes: 2)
        var x = zeros(48_000 * 24)
        let parts: [(at: Double, text: String, lane: Int)] = [(1, "first", 1), (9.6, "across ten seconds", 2),
                                                              (20, "last one", 1)]
        for p in parts {
            let m = try chatEncode(p.text, plan: plan, lane: p.lane, sampleRate: 48_000)
            let at = Int(p.at * 48_000)
            for (j, v) in m.enumerated() { x[at + j] += v }
        }
        x = noisy(x, sigma: 0.001, seed: 3)
        let got = chatDecode(x, sampleRate: 48_000, plan: plan)
        XCTAssertEqual(got.map(\.text), parts.map(\.text))
        let whole = ChatReceiver(plan: plan, sampleRate: 48_000)
        let ref = whole.feed(x) + whole.flush()
        XCTAssertEqual(got.map(\.text), ref.map(\.text))
        for (a, b) in zip(got, ref) {
            XCTAssertEqual(a.startS, b.startS, accuracy: 1e-6)
            XCTAssertEqual(a.endS, b.endS, accuracy: 1e-6)
        }
        XCTAssertEqual(got[1].startS, 9.6, accuracy: 0.01)
    }

    func testSnrCapped() {
        func message(_ snr: Double?) -> ChatMessage {
            ChatMessage(text: "x", lanes: 2, lane: 1, mode: .fast, startS: 0, endS: 1, snrDB: snr,
                        spareDB: snr.map { $0 + 3.3 }, freqOffsetHz: 0)
        }
        XCTAssertTrue(message(30).snrCapped)
        XCTAssertTrue(message(29.96).snrCapped)
        XCTAssertFalse(message(29.9).snrCapped)
        XCTAssertFalse(message(nil).snrCapped)
    }
}
