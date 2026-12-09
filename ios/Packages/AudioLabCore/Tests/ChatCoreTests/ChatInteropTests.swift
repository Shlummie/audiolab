import Foundation
import XCTest
@testable import ChatCore

/// Interoperability with the desktop (audiolab/chat.py): vectors made by ios/scripts/make_vectors.py.
final class ChatInteropTests: XCTestCase {
    struct EncodeCase: Decodable {
        let text: String
        let lanes: Int
        let lane: Int
        let mode: String
        let fs: Double
        let level_db: Double
        let count: Int
        let stride: Int
        let strided: String
        let head: String
        let mid_start: Int
        let mid: String
    }

    struct Expected: Decodable {
        let text: String
        let lanes: Int
        let lane: Int
        let mode: String
        let start_s: Double
        let end_s: Double
        let snr_db: Double?
        let spare_db: Double?
        let freq_offset_hz: Double
    }

    struct DecodeVector: Decodable {
        let file: String
        let fs: Double
        let lanes: Int
        let note: String
        let expect: [Expected]
    }

    struct Manifest: Decodable {
        let encode: [EncodeCase]
        let decode: [DecodeVector]
    }

    static func vectors() throws -> URL {
        try XCTUnwrap(Bundle.module.url(forResource: "Vectors", withExtension: nil))
    }

    static func manifest() throws -> Manifest {
        let data = try Data(contentsOf: vectors().appendingPathComponent("manifest.json"))
        return try JSONDecoder().decode(Manifest.self, from: data)
    }

    static func floats(_ b64: String) throws -> [Float] {
        let data = try XCTUnwrap(Data(base64Encoded: b64))
        return data.withUnsafeBytes { raw in
            (0..<(data.count / 4)).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
        }
    }

    func testEncodeMatchesPythonSampleBySample() throws {
        var worst = 0.0
        for c in try Self.manifest().encode {
            let plan = try ChatPlan(lanes: c.lanes)
            let mode = try XCTUnwrap(ChatMode(rawValue: c.mode))
            let x = try chatEncode(c.text, plan: plan, lane: c.lane, sampleRate: c.fs, mode: mode, levelDB: c.level_db)
            XCTAssertEqual(x.count, c.count, c.text)
            guard x.count == c.count else { continue }
            var err = 0.0
            for (i, v) in try Self.floats(c.strided).enumerated() { err = max(err, abs(Double(x[i * c.stride] - v))) }
            for (i, v) in try Self.floats(c.head).enumerated() { err = max(err, abs(Double(x[i] - v))) }
            for (i, v) in try Self.floats(c.mid).enumerated() { err = max(err, abs(Double(x[c.mid_start + i] - v))) }
            XCTAssertLessThanOrEqual(err, 1e-4, "\(c.text) \(c.lanes) lanes \(c.mode) \(c.fs) Hz")
            worst = max(worst, err)
        }
        print("ChatInterop: encode vs Python max abs error \(worst) (full scale 1)")
    }

    func testDecodesPythonRecordings() throws {
        var decoded = 0, expected = 0
        for v in try Self.manifest().decode {
            let (x, fs) = try readWAV(Self.vectors().appendingPathComponent(v.file))
            XCTAssertEqual(fs, v.fs)
            let plan = try ChatPlan(lanes: v.lanes)
            let got = chatDecode(x, sampleRate: fs, plan: plan)
            expected += v.expect.count
            XCTAssertEqual(got.map(\.text), v.expect.map(\.text), v.note)
            guard got.count == v.expect.count else { continue }
            for (m, e) in zip(got, v.expect) {
                decoded += 1
                XCTAssertEqual(m.lane, e.lane, v.note)
                XCTAssertEqual(m.lanes, e.lanes, v.note)
                XCTAssertEqual(m.mode.rawValue, e.mode, v.note)
                XCTAssertEqual(m.startS, e.start_s, accuracy: 1e-4, v.note)
                XCTAssertEqual(m.endS, e.end_s, accuracy: 1e-4, v.note)
                XCTAssertEqual(m.freqOffsetHz, e.freq_offset_hz, accuracy: 0.01, v.note)
                XCTAssertEqual(m.snrDB == nil, e.snr_db == nil, v.note)
                if let s = m.snrDB, let es = e.snr_db { XCTAssertEqual(s, es, accuracy: 0.05, v.note) }
                if let s = m.spareDB, let es = e.spare_db { XCTAssertEqual(s, es, accuracy: 0.05, v.note) }
                print("ChatInterop: \(v.file): \"\(m.text)\" lane \(m.lane) \(m.mode) start \(m.startS) s "
                      + "(Python \(e.start_s)), SNR \(m.snrDB.map { String($0) } ?? "-") dB (Python "
                      + "\(e.snr_db.map { String($0) } ?? "-")), offset \(m.freqOffsetHz) Hz (Python \(e.freq_offset_hz))")
            }
        }
        print("ChatInterop: Swift decoded \(decoded) of \(expected) messages in the Python recordings")
    }

    func testDecodesPythonRecordingsStreamed() throws {
        var rng = SplitMix(seed: 42)
        for v in try Self.manifest().decode {
            let (x, fs) = try readWAV(Self.vectors().appendingPathComponent(v.file))
            let rx = ChatReceiver(plan: try ChatPlan(lanes: v.lanes), sampleRate: fs)
            var got: [ChatMessage] = []
            var i = 0
            while i < x.count {
                let n = Int(rng.next() % 4737) + 64
                got += rx.feed(Array(x[i..<min(x.count, i + n)]))
                i += n
            }
            got += rx.flush()
            XCTAssertEqual(got.map(\.text).sorted(), v.expect.map(\.text).sorted(), v.note)
        }
    }

    /// Writes Swift-made audio for scripts/crosscheck.py when AUDIOLAB_EXPORT_DIR is set (otherwise does nothing).
    func testExportForCrosscheck() throws {
        guard let dir = ProcessInfo.processInfo.environment["AUDIOLAB_EXPORT_DIR"], !dir.isEmpty else { return }
        let out = URL(fileURLWithPath: dir, isDirectory: true)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var entries: [[String: Any]] = []
        for (i, c) in try Self.manifest().encode.enumerated() {
            let plan = try ChatPlan(lanes: c.lanes)
            let x = try chatEncode(c.text, plan: plan, lane: c.lane, sampleRate: c.fs,
                                   mode: ChatMode(rawValue: c.mode)!, levelDB: c.level_db)
            let name = "encode_\(i).f32"
            try writeF32(x, out.appendingPathComponent(name))
            entries.append(["kind": "encode", "file": name, "text": c.text, "lanes": c.lanes, "lane": c.lane,
                            "mode": c.mode, "fs": c.fs, "level_db": c.level_db])
        }
        var rng = SplitMix(seed: 2026)
        func silence(_ s: Double, _ fs: Double) -> [Float] { [Float](repeating: 0, count: Int(s * fs)) }
        func mix(_ parts: [(at: Int, x: [Float])], extra: Int) -> [Float] {
            let n = parts.map { $0.at + $0.x.count }.max()! + extra
            var y = [Float](repeating: 0, count: n)
            for p in parts { for (j, v) in p.x.enumerated() { y[p.at + j] += v } }
            return y
        }
        func gaussian() -> Double {
            let u1 = (Double(rng.next() >> 11) + 1) / 9_007_199_254_740_992      // (0, 1]
            let u2 = Double(rng.next() >> 11) / 9_007_199_254_740_992
            return (-2 * log(u1)).squareRoot() * cos(2 * Double.pi * u2)
        }
        var mixes: [(String, Double, Int?, [Float], [(String, Int, String)])] = []
        let p2 = try ChatPlan(lanes: 2), p4 = try ChatPlan(lanes: 4), p8 = try ChatPlan(lanes: 8)
        mixes.append(("swift_2lanes_fast.f32", 48_000, 2,
                      silence(0.1, 48_000) + (try chatEncode("from swift", plan: p2, lane: 2, sampleRate: 48_000))
                      + silence(0.1, 48_000), [("from swift", 2, "fast")]))
        let e1 = try chatEncode("eight one", plan: p8, lane: 1, sampleRate: 48_000)
        let e4 = try chatEncode("four", plan: p8, lane: 4, sampleRate: 48_000, levelDB: -34)
        let e8 = try chatEncode("8 ✓", plan: p8, lane: 8, sampleRate: 48_000, levelDB: -26)
        mixes.append(("swift_8lanes_three_at_once.f32", 48_000, nil,
                      mix([(4800, e1), (9600, e4), (14_400, e8)], extra: 4800),
                      [("eight one", 1, "fast"), ("four", 4, "fast"), ("8 ✓", 8, "fast")]))
        mixes.append(("swift_4lanes_far_44k.f32", 44_100, 4,
                      silence(0.1, 44_100) + (try chatEncode("far ✓", plan: p4, lane: 3, sampleRate: 44_100, mode: .far))
                      + silence(0.1, 44_100), [("far ✓", 3, "far")]))
        let long = String(repeating: "0123456789", count: 6) + "abcd"
        mixes.append(("swift_4lanes_64_bytes.f32", 48_000, 4,
                      silence(0.1, 48_000) + (try chatEncode(long, plan: p4, lane: 4, sampleRate: 48_000))
                      + silence(0.1, 48_000), [(long, 4, "fast")]))
        // white noise at the fast threshold + 6 dB in-lane SNR: signal power A²/2 against σ² 2B/fs in the lane
        let amp = pow(10, -30.0 / 20)
        let snr = pow(10, (p2.thresholdDB(.fast) + 6) / 10)
        let sigma = (amp * amp / 2 / snr * 48_000 / 2 / (0.8 * 1000)).squareRoot()
        var noisy = silence(0.2, 48_000) + (try chatEncode("noise", plan: p2, lane: 1, sampleRate: 48_000))
            + silence(0.2, 48_000)
        for j in 0..<noisy.count { noisy[j] += Float(sigma * gaussian()) }
        mixes.append(("swift_2lanes_noise_thr6.f32", 48_000, 2, noisy, [("noise", 1, "fast")]))
        for (name, fs, lanes, x, expect) in mixes {
            try writeF32(x, out.appendingPathComponent(name))
            var e: [String: Any] = ["kind": "decode", "file": name, "fs": fs,
                                    "expect": expect.map { ["text": $0.0, "lane": $0.1, "mode": $0.2] }]
            if let lanes { e["lanes"] = lanes }
            entries.append(e)
        }
        let json = try JSONSerialization.data(withJSONObject: entries, options: [.prettyPrinted, .sortedKeys])
        try json.write(to: out.appendingPathComponent("export.json"))
        print("ChatInterop: exported \(entries.count) files to \(dir)")
    }
}

func writeF32(_ x: [Float], _ url: URL) throws {
    var data = Data(capacity: x.count * 4)
    for v in x { withUnsafeBytes(of: v.bitPattern.littleEndian) { data.append(contentsOf: $0) } }
    try data.write(to: url)
}

/// A 16-bit PCM mono WAV file: samples (-1...1) and the sample rate.
func readWAV(_ url: URL) throws -> ([Float], Double) {
    let d = try Data(contentsOf: url)
    func u32(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 | Int(d[o + 2]) << 16 | Int(d[o + 3]) << 24 }
    func u16(_ o: Int) -> Int { Int(d[o]) | Int(d[o + 1]) << 8 }
    guard d.count > 12, String(decoding: d[0..<4], as: UTF8.self) == "RIFF",
          String(decoding: d[8..<12], as: UTF8.self) == "WAVE" else { throw CocoaError(.fileReadCorruptFile) }
    var o = 12
    var rate = 0.0, bits = 0, channels = 0
    while o + 8 <= d.count {
        let id = String(decoding: d[o..<(o + 4)], as: UTF8.self)
        let size = u32(o + 4)
        let body = o + 8
        if id == "fmt " {
            channels = u16(body + 2)
            rate = Double(u32(body + 4))
            bits = u16(body + 14)
        } else if id == "data" {
            guard bits == 16, channels == 1 else { throw CocoaError(.fileReadCorruptFile) }
            let n = min(size, d.count - body) / 2
            let x = (0..<n).map { i -> Float in Float(Int16(bitPattern: UInt16(u16(body + 2 * i)))) / 32768 }
            return (x, rate)
        }
        o = body + size + (size & 1)
    }
    throw CocoaError(.fileReadCorruptFile)
}
