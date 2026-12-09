import XCTest
@testable import ChatCore

/// The protocol's bit layer (chat.py "Bits" / "Coding") and the receiver's bookkeeping.
final class ChatBitsTests: XCTestCase {
    func testChecksums() {
        let check = Array("123456789".utf8)
        XCTAssertEqual(crc16(check), 0x29B1)              // CRC-16/CCITT-FALSE check value
        XCTAssertEqual(crc8(check), 0xF4)                 // CRC-8 (poly 0x07, init 0) check value
        XCTAssertEqual(crc16([]), 0xFFFF)
    }

    func testWhitening() {
        let w = whitening(5)
        XCTAssertEqual(w[0], 0xFF)
        // w[i+1] = (w[i] << 1 | parity(w[i] & 0xB8)) & 0xFF
        for i in 0..<4 {
            let next = ((Int(w[i]) << 1) | ((Int(w[i]) & 0xB8).nonzeroBitCount & 1)) & 0xFF
            XCTAssertEqual(Int(w[i + 1]), next)
        }
        XCTAssertEqual(w[1], 0xFE)
    }

    func testHammingCorrectsOneBitAndGray() {
        for c in [7, 8] {
            let ham = c == 7 ? hamming7 : hamming8
            for nib in 0..<16 {
                for flip in 0..<c {
                    // LLRs for one codeword in a k = 1 block: +1 = bit 0, -1 = bit 1, one bit wrong
                    var llrs = ham[nib].map { $0 == 0 ? 1.0 : -1.0 }
                    llrs[flip] = -llrs[flip]
                    XCTAssertEqual(unblock(llrs, c: c, k: 1), [nib], "c \(c) nibble \(nib) flip \(flip)")
                }
            }
        }
        for v in 0..<256 { XCTAssertEqual(gray(grayInverse(v)), v) }
    }

    func testInterleaverRoundTrip() {
        for (k, c) in [(3, 8), (5, 7), (6, 8), (8, 8)] {
            let nibbles = (0..<k).map { ($0 * 7 + 3) % 16 }
            let symbols = block(nibbles, k: k, c: c)
            // symbol j's bit i -> hard LLR of row j, column i
            var llrs = [Double](repeating: 0, count: c * k)
            for j in 0..<c { for i in 0..<k { llrs[j * k + i] = (symbols[j] >> i) & 1 == 0 ? 1 : -1 } }
            XCTAssertEqual(unblock(llrs, c: c, k: k), nibbles, "k \(k) c \(c)")
        }
    }

    func testFrameLayout() throws {
        let plan = try ChatPlan(lanes: 4)
        let (kinds, values) = frame(Array("hey".utf8), plan, lane: 3, mode: .fast)
        XCTAssertEqual(values.count, plan.symbols(3, .fast))
        XCTAssertEqual(Array(values[0..<8]), [Int](repeating: 0, count: 8))
        // id = 2 + 3 - 1 = 4: s1 = N/8 (1 + 4), s2 = N/8 * 2
        XCTAssertEqual(values[8], 4 * 5)
        XCTAssertEqual(values[9], 4 * 2)
        XCTAssertEqual(Array(kinds[10..<12]), [-1, -1])
        XCTAssertTrue(values[12..<20].allSatisfy { $0 % 4 == 0 })      // header: reduced rate
        let word = headerWord(3, plan, lane: 3, mode: .fast)
        XCTAssertEqual(word & 0x3F, 2)
        XCTAssertEqual(word >> 6, crc8([2, UInt8(1 << 4 | 2 << 1 | 0)]) & 0x3F)
    }

    func testPythonHelpers() {
        XCTAssertEqual(pyMod(-1, 32), 31)
        XCTAssertEqual(floorDiv(-7, 2), -4)
        XCTAssertEqual(ceilDiv(-7, 5), -1)
        XCTAssertEqual(ceilDiv(7, 5), 2)
        XCTAssertEqual(pyFMod(-0.25, 1), 0.75)
        XCTAssertEqual(wrapTo(31.5, 32), -0.5)
        XCTAssertEqual(pyRound(2.5), 2)
        XCTAssertEqual(pyRound(3.5), 4)
        XCTAssertEqual(median([3, 1, 2, 10]), 2.5)
        XCTAssertEqual(convolveSame([1, 2, 3, 4], [1, 1, 1]), [3, 6, 9, 7])
        let (c0, c1) = weightedLineFit([0, 1, 2, 3], [1, 3, 5, 7], [1, 1, 1, 1])
        XCTAssertEqual(c0, 1, accuracy: 1e-12)
        XCTAssertEqual(c1, 2, accuracy: 1e-12)
        // only one row carries weight: numpy's minimum-norm solution
        let (m0, m1) = weightedLineFit([0, 2, 3], [9, 4, 9], [0, 1, 0])
        XCTAssertEqual(m0, 4 / 5, accuracy: 1e-12)
        XCTAssertEqual(m1, 8 / 5, accuracy: 1e-12)
        XCTAssertEqual(besselI0(0), 1)
        XCTAssertEqual(besselI0(6.76), 135.05673378976218, accuracy: 1e-9)       // numpy.i0(6.76)
    }

    func testReceiverForgetsOldBaseband() throws {
        let plan = try ChatPlan(lanes: 2)
        let rx = ChatReceiver(plan: plan, sampleRate: 48_000)
        var rng = SplitMix(seed: 1)
        var most = 0
        for _ in 0..<600 {                                   // 60 s of quiet noise in 0.1 s blocks
            let block = (0..<4800).map { _ in Float(Double(Int64(bitPattern: rng.next()) >> 11) / 9e15 * 0.001) }
            _ = rx.feed(block)
            most = max(most, rx.heldBaseband)
        }
        // it keeps a few symbols of history, not the whole stream (60 s = 360000 decimated samples)
        XCTAssertLessThan(most, 20_000)
    }

    func testThreeLanesAtOnce() throws {
        let plan = try ChatPlan(lanes: 8)
        let a = try chatEncode("eight one", plan: plan, lane: 1, sampleRate: 48_000)
        let b = try chatEncode("four", plan: plan, lane: 4, sampleRate: 48_000, levelDB: -34)
        let c = try chatEncode("8 ✓", plan: plan, lane: 8, sampleRate: 48_000, levelDB: -26)
        var x = [Float](repeating: 0, count: max(a.count + 4800, b.count + 9600, c.count + 14_400) + 4800)
        for (at, s) in [(4800, a), (9600, b), (14_400, c)] { for (i, v) in s.enumerated() { x[at + i] += v } }
        let got = chatDecode(x, sampleRate: 48_000, plan: plan)
        XCTAssertEqual(got.map(\.text), ["eight one", "four", "8 ✓"])
        XCTAssertEqual(got.map(\.lane), [1, 4, 8])
    }
}
