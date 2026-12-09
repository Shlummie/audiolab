@testable import AudioLab
import DSPCore
import XCTest

@MainActor
final class LiveViewModelTests: XCTestCase {
    func testRasterColoursSpanTheDesktopRange() {
        let raster = LiveSpectrogramRaster(width: 4, height: 8)
        XCTAssertEqual(raster.colour(-140), ColourMap.friture[0])
        XCTAssertEqual(raster.colour(-200), ColourMap.friture[0])
        XCTAssertEqual(raster.colour(0), ColourMap.friture[255])
        XCTAssertEqual(raster.colour(10), ColourMap.friture[255])
        XCTAssertEqual(raster.colour(.nan), ColourMap.friture[0])
        XCTAssertEqual(raster.colour(-70), ColourMap.friture[128])
    }

    func testPaletteIsBlackToNearWhiteRGBA() {
        // 0xRRGGBBAA: CMRmap runs from black to (nearly) white, opaque.
        XCTAssertEqual(ColourMap.friture[0] & 0xFFFF_FF00, 0)
        XCTAssertEqual(ColourMap.friture[0] & 0xFF, 0xFF)
        for shift: UInt32 in [8, 16, 24] {
            XCTAssertGreaterThan((ColourMap.friture[255] >> shift) & 0xFF, 0xF0)
        }
    }

    func testNewColumnsScrollInFromTheRight() {
        let raster = LiveSpectrogramRaster(width: 3, height: 16, spacing: .even, lowHz: 0, highHz: 24_000)
        let bins = 2_049
        let binHz = 48_000.0 / 4_096
        let loud = [Float](repeating: 0, count: bins)
        let quiet = [Float](repeating: -140, count: bins)
        raster.push(loud, binHz: binHz)
        XCTAssertEqual(raster.pixels[2], ColourMap.friture[255], "newest column at the right edge")
        XCTAssertEqual(raster.pixels[1], ColourMap.friture[0])
        raster.push(quiet, binHz: binHz)
        XCTAssertEqual(raster.pixels[1], ColourMap.friture[255], "older column moved left")
        XCTAssertEqual(raster.pixels[2], ColourMap.friture[0])
        XCTAssertEqual(raster.columnCount, 2)
        for _ in 0..<5 {
            raster.push(quiet, binHz: binHz)
        }
        XCTAssertEqual(raster.columnCount, 3)
    }

    func testRowsFollowTheScale() {
        let raster = LiveSpectrogramRaster(width: 2, height: 100, spacing: .mel, lowHz: 50, highHz: 20_000)
        XCTAssertEqual(raster.rowFrequency(0), 20_000, accuracy: 600, "top row is the highest pitch")
        XCTAssertEqual(raster.rowFrequency(99), 50, accuracy: 20, "bottom row is the lowest pitch")
        XCTAssertGreaterThan(raster.rowFrequency(50), 1_000, "Mel gives the low end less room than Log")
        XCTAssertEqual(raster.position(50), 0, accuracy: 1e-9)
        XCTAssertEqual(raster.position(20_000), 1, accuracy: 1e-9)

        // A tone lights the row that holds it.
        let binHz = 48_000.0 / 4_096
        var column = [Float](repeating: -140, count: 2_049)
        let k = Int((1_000 / binHz).rounded())
        column[k] = 0
        raster.push(column, binHz: binHz)
        let row = (0..<100).first { raster.pixels[$0 * 2 + 1] == ColourMap.friture[255] }
        XCTAssertNotNil(row)
        if let row {
            XCTAssertEqual(raster.rowFrequency(row), 1_000, accuracy: 120)
        }
    }

    func testChangingTheScaleRedrawsKeptColumns() {
        let raster = LiveSpectrogramRaster(width: 4, height: 32, spacing: .mel, lowHz: 50, highHz: 20_000)
        let binHz = 48_000.0 / 4_096
        var column = [Float](repeating: -140, count: 2_049)
        column[Int((5_000 / binHz).rounded())] = 0
        raster.push(column, binHz: binHz)
        let before = raster.pixels
        raster.configure(spacing: .log, lowHz: 50, highHz: 20_000)
        XCTAssertEqual(raster.columnCount, 1)
        XCTAssertNotEqual(raster.pixels, before)
        XCTAssertTrue(raster.pixels.contains(ColourMap.friture[255]))
    }

    func testReadoutWording() {
        let live = LiveViewModel(engine: nil, preferences: makePreferences())
        XCTAssertEqual(live.toneTitle, "—")
        XCTAssertEqual(live.toneDetail, "Listening…")
        var update = AnalysisUpdate()
        update.toneUpdated = true
        live.apply(update)
        XCTAssertEqual(live.toneTitle, "No clear tone")
        update.tone = Tone(freqHz: 440.2, levelDB: -32.4, prominenceDB: 25.2)
        live.apply(update)
        XCTAssertEqual(live.toneTitle, "440 Hz")
        XCTAssertEqual(live.toneDetail, "A4 +1¢ · −32 dBFS · 25 dB above its surroundings")
        live.paused = true
        update.tone = Tone(freqHz: 1_000, levelDB: -20, prominenceDB: 30)
        live.apply(update)
        XCTAssertEqual(live.toneTitle, "440 Hz", "paused keeps the last reading")
    }

    func testMeter() {
        XCTAssertEqual(LiveViewModel.meterFraction(-60), 0)
        XCTAssertEqual(LiveViewModel.meterFraction(-30), 0.5, accuracy: 1e-9)
        XCTAssertEqual(LiveViewModel.meterFraction(3), 1)
        XCTAssertEqual(LiveViewModel.meterFraction(-.infinity), 0)
        let live = LiveViewModel(engine: nil, preferences: makePreferences())
        var update = AnalysisUpdate()
        update.peakDBFS = -23.4
        update.holdDBFS = -20
        live.apply(update)
        XCTAssertEqual(live.meterText, "−23 dBFS")
        XCTAssertFalse(live.clipping)
        update.clipping = true
        live.apply(update)
        XCTAssertTrue(live.clipping)
    }

    func testPictureSettingsAreSavedAndKeptSensible() {
        let preferences = makePreferences()
        let live = LiveViewModel(engine: nil, preferences: preferences)
        XCTAssertEqual(live.spacing, .mel)
        XCTAssertEqual(live.lowHz, 50)
        XCTAssertEqual(live.highHz, 20_000)
        live.spacing = .log
        live.highHz = 5_000
        live.lowHz = 200
        let again = LiveViewModel(engine: nil, preferences: preferences)
        XCTAssertEqual(again.spacing, .log)
        XCTAssertEqual(again.lowHz, 200)
        XCTAssertEqual(again.highHz, 5_000)
        live.highHz = 200
        XCTAssertGreaterThan(live.highHz, live.lowHz * 2, "the top stays above the bottom")
        XCTAssertEqual(live.axisTicks.first?.label, "200")
    }

    func testFormatsMatchTheDesktop() {
        XCTAssertEqual(LiveFormat.hz(62.5), "62.5 Hz")
        XCTAssertEqual(LiveFormat.hz(62.96), "63.0 Hz")
        XCTAssertEqual(LiveFormat.hz(50), "50 Hz")
        XCTAssertEqual(LiveFormat.hz(440), "440 Hz")
        XCTAssertEqual(LiveFormat.hz(15_240), "15,240 Hz")
        XCTAssertEqual(LiveFormat.note(hz: 440), "A4")
        XCTAssertEqual(LiveFormat.note(hz: 120), "B2 −49¢")
        XCTAssertEqual(LiveFormat.axisHz(1_000), "1k")
        XCTAssertEqual(LiveFormat.axisHz(500), "500")
        XCTAssertEqual(LiveFormat.db(-0.4), "0")
        XCTAssertEqual(LiveFormat.db(-12.6), "−13")
    }

    func testToneAveragingIsInPower() {
        let avg = AudioAnalysis.average([[0, -10], [-10, -10]])
        XCTAssertEqual(Double(avg[0]), 10 * log10((1 + 0.1) / 2), accuracy: 1e-4)
        XCTAssertEqual(Double(avg[1]), -10, accuracy: 1e-4)
    }
}
