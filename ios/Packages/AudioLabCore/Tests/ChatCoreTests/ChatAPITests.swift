import XCTest
import ChatCore

/// The public API the app codes against (docs/contract), with the desktop's numbers.
final class ChatAPITests: XCTestCase {
    func testPlanNumbers() throws {
        XCTAssertEqual(ChatPlan.band, 18_000...20_000)
        XCTAssertEqual(ChatPlan.laneCounts, [2, 4, 8])
        XCTAssertEqual(ChatPlan.maxBytes, 64)
        XCTAssertEqual(ChatPlan.defaultLevelDB, -30)
        XCTAssertEqual(ChatMode.allCases, [.fast, .far])
        let p2 = try ChatPlan(lanes: 2)
        XCTAssertEqual(p2.laneBand(1).lowerBound, 18_100, accuracy: 1e-9)
        XCTAssertEqual(p2.laneBand(1).upperBound, 18_900, accuracy: 1e-9)
        XCTAssertEqual(p2.laneBand(2).lowerBound, 19_100, accuracy: 1e-9)
        // 4 SF / C bits per symbol of 2^SF / B s
        XCTAssertEqual(p2.bitRate(.fast), 4.0 * 5 / 7 / (32.0 / 800), accuracy: 1e-9)
        XCTAssertEqual(p2.bitRate(.far), 4.0 * 8 / 8 / (256.0 / 800), accuracy: 1e-9)
        // on air: (8 + 4 + 8 + C ceil((2n + 4 - (SF - 5)) / SF)) T + 0.04 s
        XCTAssertEqual(p2.seconds("hello", mode: .fast), Double(20 + 7 * 3) * 0.04 + 0.04, accuracy: 1e-9)
        XCTAssertEqual(p2.seconds("hi", mode: .far), Double(20 + 8 * 1) * 0.32 + 0.04, accuracy: 1e-9)
        XCTAssertEqual(p2.thresholdDB(.fast), -3.3)
        XCTAssertEqual(p2.thresholdDB(.far), -12.1)
        XCTAssertEqual(try ChatPlan(lanes: 8).thresholdDB(.fast), -3.2)
        XCTAssertEqual(try ChatPlan(lanes: 4).thresholdDB(.far), -12.2)
        XCTAssertEqual(try ChatPlan(lanes: 8).thresholdDB(.far), -12.2)
    }

    func testErrors() throws {
        XCTAssertThrowsError(try ChatPlan(lanes: 3)) { XCTAssertEqual($0 as? ChatError, .badLaneCount(3)) }
        let plan = try ChatPlan(lanes: 4)
        XCTAssertThrowsError(try chatEncode("", plan: plan, lane: 1, sampleRate: 48_000)) {
            XCTAssertEqual($0 as? ChatError, .emptyText)
        }
        XCTAssertThrowsError(try chatEncode(String(repeating: "é", count: 33), plan: plan, lane: 1,
                                            sampleRate: 48_000)) {
            XCTAssertEqual($0 as? ChatError, .tooLong(bytes: 66))
        }
        XCTAssertThrowsError(try chatEncode("x", plan: plan, lane: 5, sampleRate: 48_000)) {
            XCTAssertEqual($0 as? ChatError, .badLane(5))
        }
        XCTAssertThrowsError(try chatEncode("x", plan: plan, lane: 1, sampleRate: 22_050)) {
            XCTAssertEqual($0 as? ChatError, .sampleRateTooLow(22_050))
        }
        XCTAssertThrowsError(try plan.checkRate(48_000.5))
        XCTAssertNoThrow(try plan.checkRate(44_100))
        XCTAssertThrowsError(try chatEncode("x", plan: plan, lane: 1, sampleRate: 48_000, levelDB: 1)) {
            XCTAssertEqual($0 as? ChatError, .badLevel(1))
        }
        XCTAssertThrowsError(try chatEncode("x", plan: plan, lane: 1, sampleRate: 48_000, levelDB: .nan))
        XCTAssertEqual(ChatError.emptyText.description, "Type a message first: it is empty.")
        XCTAssertEqual(ChatError.tooLong(bytes: 70).description,
                       "The message is too long: 70 bytes; at most 64 (UTF-8).")
        XCTAssertEqual(ChatError.sampleRateTooLow(22_050).description,
                       "Secret chat needs a sample rate of at least 44100 Hz to carry 18-20 kHz; got 22050 Hz.")
        XCTAssertEqual(ChatError.badLaneCount(3).description, "The band splits into 2, 4 or 8 lanes, not 3.")
    }

    func testCodable() throws {
        let plan = try ChatPlan(lanes: 8)
        let data = try JSONEncoder().encode(plan)
        XCTAssertEqual(try JSONDecoder().decode(ChatPlan.self, from: data), plan)
        XCTAssertThrowsError(try JSONDecoder().decode(ChatPlan.self, from: Data(#"{"lanes":5}"#.utf8)))
        let msg = ChatMessage(text: "hi", lanes: 2, lane: 1, mode: .far, startS: 0.1, endS: 9.4, snrDB: nil,
                              spareDB: nil, freqOffsetHz: 0.5)
        XCTAssertEqual(try JSONDecoder().decode(ChatMessage.self, from: JSONEncoder().encode(msg)), msg)
    }

    func testEncodeShape() throws {
        let plan = try ChatPlan(lanes: 2)
        let x = try chatEncode("hello", plan: plan, lane: 1, sampleRate: 48_000)
        XCTAssertEqual(x.count, Int((plan.seconds("hello", mode: .fast) * 48_000).rounded()))
        let peak = x.map { abs($0) }.max()!
        XCTAssertEqual(Double(peak), pow(10, -30.0 / 20), accuracy: 1e-4)
        XCTAssertLessThan(abs(x[0]), 1e-4)                // faded in
        XCTAssertLessThan(abs(x[x.count - 1]), 1e-4)      // faded out
    }

    func testRoundTripEveryPlanAndMode() throws {
        for lanes in ChatPlan.laneCounts {
            let plan = try ChatPlan(lanes: lanes)
            for mode in ChatMode.allCases {
                let lane = mode == .fast ? 1 : lanes
                let text = mode == .fast ? "round trip ✓" : "ok"
                let x = try chatEncode(text, plan: plan, lane: lane, sampleRate: 48_000, mode: mode)
                let padded = [Float](repeating: 0, count: 4800) + x + [Float](repeating: 0, count: 4800)
                let got = chatDecode(padded, sampleRate: 48_000, plan: plan)
                XCTAssertEqual(got.map(\.text), [text], "\(lanes) lanes \(mode)")
                if let m = got.first {
                    XCTAssertEqual(m.lane, lane)
                    XCTAssertEqual(m.mode, mode)
                    XCTAssertEqual(m.lanes, lanes)
                    XCTAssertEqual(m.startS, 0.1, accuracy: 0.002)
                    XCTAssertEqual(m.endS, 0.1 + plan.seconds(text, mode: mode), accuracy: 0.002)
                    XCTAssertEqual(m.snrDB ?? 0, 30, accuracy: 0.5)          // clean: at the cap
                    XCTAssertEqual(m.spareDB ?? 0, (m.snrDB ?? 0) - plan.thresholdDB(mode), accuracy: 1e-9)
                }
            }
        }
    }

    func testStreamingMatchesWhole() throws {
        let plan = try ChatPlan(lanes: 2)
        let x = [Float](repeating: 0, count: 3000)
            + (try chatEncode("blocks of any size", plan: plan, lane: 2, sampleRate: 44_100))
            + [Float](repeating: 0, count: 3000)
        let whole = ChatReceiver(plan: plan, sampleRate: 44_100)
        let ref = whole.feed(x) + whole.flush()
        XCTAssertEqual(ref.map(\.text), ["blocks of any size"])
        let rx = ChatReceiver(plan: plan, sampleRate: 44_100, lanes: [2])
        var got: [ChatMessage] = []
        var rng = SplitMix(seed: 7)
        var i = 0
        var sawReceiving = false
        while i < x.count {
            let n = Int(rng.next() % 4737) + 64
            got += rx.feed(Array(x[i..<min(x.count, i + n)]))
            if rx.receiving()[2] != nil { sawReceiving = true }
            i += n
        }
        got += rx.flush()
        XCTAssertTrue(sawReceiving)
        XCTAssertEqual(got.map(\.text), ref.map(\.text))
        XCTAssertEqual(got.first?.startS ?? 0, ref.first?.startS ?? 1, accuracy: 1e-6)
        XCTAssertTrue(rx.receiving().isEmpty)
    }

    func testNonFiniteInputIsSilence() throws {
        let plan = try ChatPlan(lanes: 4)
        var x = try chatEncode("nan", plan: plan, lane: 3, sampleRate: 48_000)
        x = [Float](repeating: .nan, count: 2000) + x + [Float](repeating: .infinity, count: 2000)
        XCTAssertEqual(chatDecode(x, sampleRate: 48_000, plan: plan).map(\.text), ["nan"])
    }

    func testOtherLanesAndPlansIgnoreIt() throws {
        let plan = try ChatPlan(lanes: 2)
        let x = [Float](repeating: 0, count: 2400) + (try chatEncode("mine", plan: plan, lane: 1, sampleRate: 48_000))
        let other = ChatReceiver(plan: plan, sampleRate: 48_000, lanes: [2])
        XCTAssertTrue((other.feed(x) + other.flush()).isEmpty)
        for lanes in [4, 8] {
            let rx = ChatReceiver(plan: try ChatPlan(lanes: lanes), sampleRate: 48_000)
            XCTAssertTrue((rx.feed(x) + rx.flush()).isEmpty, "\(lanes) lanes")
        }
        // plan nil tries every plan
        XCTAssertEqual(chatDecode(x, sampleRate: 48_000).map(\.lanes), [2])
    }

    func testUnusableRateHearsNothing() throws {
        let rx = ChatReceiver(plan: try ChatPlan(lanes: 2), sampleRate: 16_000)
        XCTAssertTrue(rx.feed([Float](repeating: 0.1, count: 16_000)).isEmpty)
        XCTAssertTrue(rx.flush().isEmpty)
        XCTAssertTrue(rx.receiving().isEmpty)
    }
}

/// Small deterministic generator for block sizes and noise in tests.
struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
