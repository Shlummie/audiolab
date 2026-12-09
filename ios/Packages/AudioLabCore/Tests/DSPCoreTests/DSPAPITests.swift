import XCTest
import DSPCore

final class DSPAPITests: XCTestCase {
    func testFFTPowerOfACosine() {
        let n = 1024
        let fft = FFTSetupReal(size: n, pureSwift: true)
        let frame = (0..<n).map { Float(cos(2 * Double.pi * 37 * Double($0) / Double(n))) }
        let p = fft.powerSpectrum(frame)
        XCTAssertEqual(p.count, n / 2 + 1)
        XCTAssertEqual(Double(p[37]), Double(n / 2) * Double(n / 2), accuracy: 1)
        XCTAssertLessThan(Double(p[36] + p[38] + p[0] + p[n / 2]), 1e-3)
        // DC and Nyquist bins
        let dc = fft.powerSpectrum([Float](repeating: 0.5, count: n))
        XCTAssertEqual(Double(dc[0]), Double(n * n) / 4, accuracy: 1e-3)
        let alt = fft.powerSpectrum((0..<n).map { $0 % 2 == 0 ? 1 : -1 })
        XCTAssertEqual(Double(alt[n / 2]), Double(n * n), accuracy: 1)
    }

    func testAccelerateAgreesWithPureSwift() throws {
        let fast = FFTSetupReal(size: 4096)
        #if canImport(Accelerate)
        XCTAssertTrue(fast.usesAccelerate)
        #else
        XCTAssertFalse(fast.usesAccelerate)
        #endif
        let slow = FFTSetupReal(size: 4096, pureSwift: true)
        var rng: UInt64 = 12345
        let frame = (0..<4096).map { _ -> Float in
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: rng >> 11) % 2000) / 2000 - 0.5
        }
        let a = fast.powerSpectrum(frame), b = slow.powerSpectrum(frame)
        let top = Double(b.max()!)
        for k in 0..<a.count {
            XCTAssertEqual(Double(a[k]), Double(b[k]), accuracy: top * 1e-5, "bin \(k)")
        }
    }

    func testNotes() {
        XCTAssertEqual(Tone.note(for: 440).note, "A4")
        XCTAssertEqual(Tone.note(for: 440).cents, 0)
        let t = Tone(freqHz: 123.47 * pow(2, -49.0 / 1200), levelDB: -10, prominenceDB: 20)
        XCTAssertEqual(t.note, "B2")
        XCTAssertEqual(t.cents, -49)
        XCTAssertEqual(t.noteLabel, "B2 -49¢")
        XCTAssertEqual(Tone.note(for: 0).note, "")
    }

    func testFrequencyScale() {
        XCTAssertEqual(FrequencyScale.linear.position(1000, lo: 0, hi: 2000), 0.5, accuracy: 1e-12)
        XCTAssertEqual(FrequencyScale.log.position(1000, lo: 100, hi: 10_000), 0.5, accuracy: 1e-12)
        for s in FrequencyScale.allCases {
            XCTAssertEqual(s.position(50, lo: 50, hi: 20_000), 0, accuracy: 1e-12)
            XCTAssertEqual(s.position(20_000, lo: 50, hi: 20_000), 1, accuracy: 1e-12)
            XCTAssertEqual(s.frequency(atPosition: s.position(3210, lo: 50, hi: 20_000), lo: 50, hi: 20_000), 3210,
                           accuracy: 1e-6)
        }
    }

    func testLevelMeter() {
        var m = LevelMeter()
        XCTAssertEqual(m.peakDBFS, -120)
        XCTAssertEqual(m.holdDBFS, -120)
        m.push([Float](repeating: 0, count: 480))
        XCTAssertEqual(m.peakDBFS, -120)
        m.push([0.5, -0.1])
        XCTAssertEqual(m.peakDBFS, 20 * log10(0.5), accuracy: 1e-6)
        XCTAssertEqual(m.holdDBFS, 20 * log10(0.5), accuracy: 1e-6)
        XCTAssertFalse(m.clipping)
        // 0.1 s of quiet: the bar falls 5 dB, the hold stays
        m.push([Float](repeating: 0.001, count: 4800))
        XCTAssertEqual(m.peakDBFS, 20 * log10(0.5) - 5, accuracy: 1e-6)
        XCTAssertEqual(m.holdDBFS, 20 * log10(0.5), accuracy: 1e-6)
        // after 1.5 s the hold follows the newest block
        for _ in 0..<16 { m.push([Float](repeating: 0.001, count: 4800)) }
        XCTAssertEqual(m.holdDBFS, -60, accuracy: 1e-4)
        XCTAssertEqual(m.peakDBFS, -60, accuracy: 1e-4)
        m.push([1, .nan, .infinity])
        XCTAssertTrue(m.clipping)
        XCTAssertEqual(m.peakDBFS, 0, accuracy: 1e-9)
        for _ in 0..<21 { m.push([Float](repeating: 0, count: 4800)) }
        XCTAssertFalse(m.clipping)
        XCTAssertGreaterThanOrEqual(m.peakDBFS, -120)
    }

    func testSynthIsPhaseContinuous() {
        var s = ToneSynth(sampleRate: 48_000)
        let a = s.steady(hz: 1000, levelDB: -6, frames: 333) + s.steady(hz: 1000, levelDB: -6, frames: 667)
        var one = ToneSynth(sampleRate: 48_000)
        let b = one.steady(hz: 1000, levelDB: -6, frames: 1000)
        for i in 0..<1000 { XCTAssertEqual(a[i], b[i], accuracy: 1e-5) }
        XCTAssertEqual(Double(a.map { abs($0) }.max()!), pow(10, -6.0 / 20), accuracy: 1e-3)
        var sw = ToneSynth(sampleRate: 48_000)
        _ = sw.sweep(from: 100, to: 1000, seconds: 1, levelDB: -20, frames: 24_000)
        XCTAssertEqual(sw.sweepFrequency(from: 100, to: 1000, seconds: 1), 100 * pow(10, 0.5), accuracy: 1e-6)
        XCTAssertTrue(sw.steady(hz: 0, levelDB: -20, frames: 0).isEmpty)
    }

    func testColourMap() {
        XCTAssertEqual(ColourMap.friture.count, 256)
        XCTAssertEqual(ColourMap.friture[0], 0x0000_00FF)
        XCTAssertEqual(ColourMap.colour(-200, lo: -140, hi: 0), ColourMap.friture[0])
        XCTAssertEqual(ColourMap.colour(10, lo: -140, hi: 0), ColourMap.friture[255])
    }

    func testSpectrumAnalyzerTiming() {
        var a = SpectrumAnalyzer(sampleRate: 48_000)
        XCTAssertEqual(a.binHz, 48_000.0 / 4096, accuracy: 1e-12)
        // column c is centred on sample c * 1024 and needs samples up to c * 1024 + 2048
        XCTAssertEqual(a.push([Float](repeating: 0, count: 2047)).count, 0)
        let cols = a.push([0])
        XCTAssertEqual(cols.count, 1)
        XCTAssertEqual(cols[0].count, 2049)
        XCTAssertEqual(cols[0][100], SpectrumAnalyzer.floorDB)
        XCTAssertEqual(a.push([Float](repeating: 0, count: 10 * 1024)).count, 10)
    }
}
