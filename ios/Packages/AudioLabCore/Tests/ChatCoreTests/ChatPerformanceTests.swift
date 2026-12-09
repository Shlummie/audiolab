import Foundation
import XCTest
import ChatCore

/// The receiver must keep up with live input many times over: 2 lanes x 2 modes, 0.1 s blocks of noise with a
/// message in it, at least 20x real time in an optimised build (`swift test -c release`). Debug builds are
/// several times slower; there the speed is only reported.
final class ChatPerformanceTests: XCTestCase {
    func testReceiverSpeed() throws {
        let fs = 48_000.0
        let seconds = 30.0
        let plan = try ChatPlan(lanes: 2)
        var rng = SplitMix(seed: 6)
        var x = (0..<Int(seconds * fs)).map { _ in Float(Double(Int64(bitPattern: rng.next()) >> 11) / 9e15 * 0.01) }
        let msg = try chatEncode("speed test", plan: plan, lane: 2, sampleRate: fs)
        for (i, v) in msg.enumerated() { x[Int(10 * fs) + i] += v }
        let rx = ChatReceiver(plan: plan, sampleRate: fs)
        var got: [ChatMessage] = []
        let block = Int(0.1 * fs)
        let start = Date()
        var i = 0
        while i < x.count {
            got += rx.feed(Array(x[i..<min(x.count, i + block)]))
            i += block
        }
        let elapsed = Date().timeIntervalSince(start)
        got += rx.flush()
        XCTAssertEqual(got.map(\.text), ["speed test"])
        let speed = seconds / elapsed
        #if DEBUG
        print("ChatPerformance: receiver (2 lanes x 2 modes) runs \(String(format: "%.1f", speed))x real time (debug build)")
        #else
        print("ChatPerformance: receiver (2 lanes x 2 modes) runs \(String(format: "%.1f", speed))x real time (release build)")
        XCTAssertGreaterThanOrEqual(speed, 20)
        #endif
    }
}
