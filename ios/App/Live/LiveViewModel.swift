import DSPCore
import Foundation
import Observation

/// The Live screen: the scrolling picture, the strongest-tone readout and the level meter.
@MainActor
@Observable
final class LiveViewModel {
    static let meterFloorDBFS = -60.0
    static let lowChoices: [Double] = [20, 50, 100, 200]
    static let highChoices: [Double] = [2_000, 5_000, 10_000, 16_000, 20_000]

    let raster: LiveSpectrogramRaster
    /// Bumped whenever the picture changes.
    private(set) var frame = 0
    private(set) var tone: Tone?
    /// A tone reading has arrived since the input started.
    private(set) var listening = false
    private(set) var peakDBFS = -120.0
    private(set) var holdDBFS = -120.0
    /// The input reached full scale within the last two seconds (CLIP on the meter).
    private(set) var clipping = false
    var paused = false

    var spacing: LiveSpacing {
        didSet { pictureSettingsChanged() }
    }
    var lowHz: Double {
        didSet { pictureSettingsChanged() }
    }
    var highHz: Double {
        didSet { pictureSettingsChanged() }
    }

    private let preferences: AudioPreferences

    init(engine: AudioEngine?, preferences: AudioPreferences) {
        self.preferences = preferences
        let spacing = LiveSpacing(rawValue: preferences.string(AudioPreferences.Key.liveSpacing) ?? "") ?? .mel
        let low = preferences.double(AudioPreferences.Key.liveLowHz, default: 50, in: 10...1_000)
        let high = preferences.double(AudioPreferences.Key.liveHighHz, default: 20_000, in: 1_000...24_000)
        self.spacing = spacing
        lowHz = low
        highHz = high
        raster = LiveSpectrogramRaster(spacing: spacing, lowHz: low, highHz: high)
        engine?.observe { [weak self] update in self?.apply(update) }
    }

    func apply(_ update: AnalysisUpdate) {
        guard !paused else { return }
        if !update.columns.isEmpty {
            for column in update.columns {
                raster.push(column, binHz: update.binHz)
            }
            frame &+= 1
        }
        if update.toneUpdated {
            tone = update.tone
            listening = true
        }
        peakDBFS = update.peakDBFS
        holdDBFS = update.holdDBFS
        clipping = update.clipping
    }

    /// The input stopped or changed: forget the last reading.
    func inputRestarted() {
        tone = nil
        listening = false
        peakDBFS = -120
        holdDBFS = -120
        clipping = false
    }

    private func pictureSettingsChanged() {
        if highHz <= lowHz * 2 {
            highHz = Self.highChoices.first { $0 > lowHz * 2 } ?? 20_000
            return
        }
        preferences.set(spacing.rawValue, for: AudioPreferences.Key.liveSpacing)
        preferences.set(lowHz, for: AudioPreferences.Key.liveLowHz)
        preferences.set(highHz, for: AudioPreferences.Key.liveHighHz)
        raster.configure(spacing: spacing, lowHz: lowHz, highHz: highHz)
        frame &+= 1
    }

    // MARK: Readout

    /// The big line: "—" while listening, "No clear tone", or "440 Hz".
    var toneTitle: String {
        guard listening else { return "—" }
        guard let tone else { return "No clear tone" }
        return LiveFormat.hz(tone.freqHz)
    }

    /// The muted line under it.
    var toneDetail: String {
        guard listening else { return paused ? "Paused" : "Listening…" }
        guard let tone else { return "Nothing stands 10 dB above its surroundings right now." }
        return "\(LiveFormat.note(tone)) · \(LiveFormat.db(tone.levelDB)) dBFS · "
            + "\(LiveFormat.db(tone.prominenceDB)) dB above its surroundings"
    }

    var toneAccessibilityLabel: String {
        guard listening, let tone else { return "Strongest tone: \(toneTitle). \(toneDetail)" }
        return "Strongest tone \(LiveFormat.hz(tone.freqHz)), \(LiveFormat.note(tone)), "
            + "\(LiveFormat.db(tone.prominenceDB)) dB above its surroundings"
    }

    // MARK: Meter

    /// 0...1 along the meter for a level in dBFS.
    static func meterFraction(_ dbfs: Double) -> Double {
        guard dbfs.isFinite else { return 0 }
        return min(max((dbfs - meterFloorDBFS) / -meterFloorDBFS, 0), 1)
    }

    var meterText: String {
        peakDBFS <= Self.meterFloorDBFS ? "Below \(LiveFormat.db(Self.meterFloorDBFS)) dBFS"
            : "\(LiveFormat.db(peakDBFS)) dBFS"
    }

    // MARK: Axis

    /// Labelled pitches on the picture's edge and where they sit (0 = bottom, 1 = top).
    var axisTicks: [(label: String, position: Double)] {
        let candidates: [Double] = [20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000]
        return candidates.filter { $0 >= lowHz && $0 <= highHz }.map { hz in
            (LiveFormat.axisHz(hz), raster.position(hz))
        }
    }
}

/// Number formats shared with the desktop ("440 Hz", "15,240 Hz", "A4 +3¢", "−32").
enum LiveFormat {
    static let noteNames = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    /// "62.5 Hz", "440 Hz", "15,240 Hz" (the desktop's `format_hz`); a whole number set by the user stays whole
    /// ("50 Hz", not "50.0 Hz").
    static func hz(_ hz: Double) -> String {
        if hz < 100 {
            return hz == hz.rounded() ? "\(Int(hz)) Hz" : String(format: "%.1f Hz", hz)
        }
        return "\(grouped(Int(hz.rounded()))) Hz"
    }

    /// "1,000" style grouping, independent of the phone's locale (the desktop's format).
    static func grouped(_ n: Int) -> String {
        let digits = String(abs(n))
        var out = ""
        for (i, ch) in digits.enumerated() {
            if i > 0, (digits.count - i) % 3 == 0 {
                out.append(",")
            }
            out.append(ch)
        }
        return n < 0 ? "−" + out : out
    }

    /// "−32", "+3", "12": whole dB with a true minus sign.
    static func db(_ value: Double) -> String {
        let n = Int(value.rounded())
        return n < 0 ? "−\(-n)" : "\(n)"
    }

    static func signed(_ value: Int) -> String {
        value < 0 ? "−\(-value)" : "+\(value)"
    }

    /// "A4" or "B2 −49¢".
    static func note(_ tone: Tone) -> String {
        tone.cents == 0 ? tone.note : "\(tone.note) \(signed(tone.cents))¢"
    }

    /// Note name for a frequency, like the desktop's `note_name`.
    static func note(hz: Double) -> String {
        guard hz > 0 else { return "" }
        let midi = 69 + 12 * log2(hz / 440)
        let nearest = Int(midi.rounded())
        let cents = Int(((midi - Double(nearest)) * 100).rounded())
        let name = "\(noteNames[((nearest % 12) + 12) % 12])\(Int(floor(Double(nearest) / 12)) - 1)"
        return cents == 0 ? name : "\(name) \(signed(cents))¢"
    }

    /// Compact axis label: "50", "500", "1k", "20k".
    static func axisHz(_ hz: Double) -> String {
        if hz >= 1_000 {
            let k = hz / 1_000
            return k == k.rounded() ? "\(Int(k))k" : String(format: "%.1fk", k)
        }
        return "\(Int(hz.rounded()))"
    }
}
