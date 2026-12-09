import Foundation
import XCTest
@testable import DSPCore

/// DSPCore against numbers computed by the desktop code (ios/scripts/make_vectors.py).
final class DSPVectorTests: XCTestCase {
    struct ToneRef: Decodable { let freq: Double; let level_db: Double; let prominence_db: Double }
    struct Spectrum: Decodable { let signal: String; let first_bin: Int; let columns: Int; let bins: Int; let values: String }
    struct Pipeline: Decodable { let signal: String; let tone: ToneRef? }
    struct ColumnTone: Decodable {
        let signal: String; let fmin: Double; let fmax: Double; let bin_hz: Double; let column: String; let tone: ToneRef?
    }
    struct Signal: Decodable { let name: String; let fs: Double; let pcm16: String }
    struct Note: Decodable { let hz: Double; let name: String }
    struct Axis: Decodable {
        let scale: String; let lo: Double; let hi: Double; let hz: [Double]; let pos: [Double]
        let row_hz: [Double]; let row_pos: [Double]
    }
    struct Synth: Decodable {
        let sweep: Bool; let rate: Double; let hz: Double; let from: Double; let to: Double; let seconds: Double
        let level_db: Double; let blocks: [Int]; let x: String
    }
    struct Vectors: Decodable {
        let spectra: [Spectrum]
        let tones_pipeline: [Pipeline]
        let tones_column: [ColumnTone]
        let signals: [Signal]
        let notes: [Note]
        let axis: [Axis]
        let synth: [Synth]
        let colour_map: [UInt32]
    }

    static let vectors: Vectors = {
        let url = Bundle.module.url(forResource: "Vectors", withExtension: nil)!.appendingPathComponent("dsp.json")
        return try! JSONDecoder().decode(Vectors.self, from: Data(contentsOf: url))
    }()

    static func floats(_ b64: String) -> [Float] {
        let data = Data(base64Encoded: b64)!
        return data.withUnsafeBytes { raw in
            (0..<(data.count / 4)).map {
                Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
            }
        }
    }

    static func signal(_ name: String) -> [Float] {
        let s = vectors.signals.first { $0.name == name }!
        let data = Data(base64Encoded: s.pcm16)!
        return data.withUnsafeBytes { raw in
            (0..<(data.count / 2)).map {
                Float(Int16(bitPattern: UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)))) / 32768
            }
        }
    }

    func testSpectrumMatchesDesktop() {
        var worst = 0.0
        for s in Self.vectors.spectra {
            var an = SpectrumAnalyzer(sampleRate: 48_000)
            let cols = an.push(Self.signal(s.signal))
            XCTAssertEqual(cols.count, s.columns)
            let ref = Self.floats(s.values)
            for c in 0..<min(cols.count, s.columns) {
                for b in 0..<s.bins {
                    let want = Double(ref[c * s.bins + b])
                    let have = Double(cols[c][s.first_bin + b])
                    // levels far below the signal carry float32 rounding noise from the FFT (both sides)
                    if want > -150 { worst = max(worst, abs(have - want)) }
                }
            }
        }
        print("DSPVectors: spectrum vs desktop max |dB| difference \(worst) (levels above -150 dB/Hz)")
        XCTAssertLessThan(worst, 0.01)
    }

    func testSpectrumBlockSizeDoesNotMatter() {
        let x = Self.signal("a440")
        var whole = SpectrumAnalyzer(sampleRate: 48_000)
        let a = whole.push(x)
        var parts = SpectrumAnalyzer(sampleRate: 48_000)
        var b: [[Float]] = []
        var i = 0, n = 1
        while i < x.count {
            b += parts.push(Array(x[i..<min(x.count, i + n)]))
            i += n
            n = n * 3 % 2111 + 1
        }
        XCTAssertEqual(a, b)
    }

    func testToneFinderMatchesDesktopOnTheSameColumn() {
        for v in Self.vectors.tones_column {
            let col = Self.floats(v.column)
            let t = ToneFinder.strongest(col, binHz: v.bin_hz, fmin: v.fmin, fmax: v.fmax)
            XCTAssertEqual(t == nil, v.tone == nil, "\(v.signal) \(v.fmin)-\(v.fmax)")
            guard let t, let r = v.tone else { continue }
            XCTAssertEqual(t.freqHz, r.freq, accuracy: 1e-3, v.signal)
            XCTAssertEqual(t.levelDB, r.level_db, accuracy: 1e-3, v.signal)
            XCTAssertEqual(t.prominenceDB, r.prominence_db, accuracy: 1e-3, v.signal)
        }
    }

    func testToneFinderOnLiveColumnsAgreesWithDesktopToneReadout() {
        for v in Self.vectors.tones_pipeline {
            var an = SpectrumAnalyzer(sampleRate: 48_000)
            // columns whose slices lie wholly inside the signal (the first two start with silence: a click)
            let cols = Array(an.push(Self.signal(v.signal)).dropFirst(2))
            // average the columns in power, as a readout over the last moments would
            var mean = [Double](repeating: 0, count: cols[0].count)
            for c in cols { for k in 0..<c.count { mean[k] += pow(10, Double(c[k]) / 10) / Double(cols.count) } }
            let column = mean.map { Float(10 * log10($0 + 1e-30)) }
            let t = ToneFinder.strongest(column, binHz: an.binHz)
            print("DSPVectors: \(v.signal): Swift \(t.map { "\($0.freqHz) Hz \($0.levelDB) dB +\($0.prominenceDB)" } ?? "none"), "
                  + "desktop \(v.tone.map { "\($0.freq) Hz \($0.level_db) dB +\($0.prominence_db)" } ?? "none")")
            XCTAssertEqual(t == nil, v.tone == nil, v.signal)
            guard let t, let r = v.tone else { continue }
            // different slices (85 ms unpadded vs 100 ms zero-padded 4x) and a DC blocker settling: close, not equal
            XCTAssertEqual(t.freqHz, r.freq, accuracy: 0.5, v.signal)
            XCTAssertEqual(t.levelDB, r.level_db, accuracy: 1.0, v.signal)
            XCTAssertEqual(t.prominenceDB, r.prominence_db, accuracy: 15, v.signal)
            XCTAssertEqual(t.note, Tone.note(for: r.freq).note, v.signal)
        }
    }

    func testNoteNamesMatchDesktop() {
        for n in Self.vectors.notes {
            let (note, cents) = Tone.note(for: n.hz)
            let t = Tone(freqHz: n.hz, levelDB: 0, prominenceDB: 0)
            XCTAssertEqual(t.note, note)
            XCTAssertEqual(t.cents, cents)
            XCTAssertEqual(t.noteLabel, n.name, "\(n.hz) Hz")
        }
    }

    func testFrequencyAxisMatchesDesktop() {
        for a in Self.vectors.axis {
            let scale = FrequencyScale(rawValue: a.scale)!
            for (hz, p) in zip(a.hz, a.pos) {
                XCTAssertEqual(scale.position(hz, lo: a.lo, hi: a.hi), p, accuracy: 1e-9, "\(a.scale) \(hz)")
            }
            for (hz, p) in zip(a.row_hz, a.row_pos) {
                XCTAssertEqual(scale.frequency(atPosition: p, lo: a.lo, hi: a.hi), hz, accuracy: 1e-6 * hz, a.scale)
            }
        }
    }

    func testColourMapIsTheDesktops() {
        XCTAssertEqual(ColourMap.friture, Self.vectors.colour_map)
    }

    func testToneSynthMatchesDesktopPlayer() {
        var worst: Float = 0
        for v in Self.vectors.synth {
            var s = ToneSynth(sampleRate: v.rate)
            var x: [Float] = []
            for b in v.blocks {
                x += v.sweep ? s.sweep(from: v.from, to: v.to, seconds: v.seconds, levelDB: v.level_db, frames: b)
                    : s.steady(hz: v.hz, levelDB: v.level_db, frames: b)
            }
            let ref = Self.floats(v.x)
            XCTAssertEqual(x.count, ref.count)
            for (a, b) in zip(x, ref) { worst = max(worst, abs(a - b)) }
        }
        print("DSPVectors: tone synth vs desktop player max abs error \(worst)")
        XCTAssertLessThan(worst, 1e-5)
    }
}
