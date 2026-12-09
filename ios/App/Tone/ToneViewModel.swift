import DSPCore
import Foundation
import Observation

/// The Tone screen: a steady tone or a rising sweep on the speakers, like the desktop's Tone tool.
@MainActor
@Observable
final class ToneViewModel {
    enum Mode: String, CaseIterable, Identifiable {
        case steady, sweep
        var id: String { rawValue }
        var title: String { self == .steady ? "Steady" : "Sweep" }
    }

    static let hzRange: ClosedRange<Double> = 20...23_000
    static let secondsRange: ClosedRange<Double> = 1...60
    static let levelRange: ClosedRange<Double> = -60 ... -6
    /// Above this, tones can bother pets even when people can't hear them.
    static let petWarningHz = 15_000.0
    /// The mic "hears" the tone when the strongest tone is this close (fraction of the frequency).
    static let heardTolerance = 0.02

    var mode: Mode { didSet { changed() } }
    var frequency: Double { didSet { changed() } }
    var fromHz: Double { didSet { changed() } }
    var toHz: Double { didSet { changed() } }
    var seconds: Double { didSet { changed() } }
    var levelDB: Double { didSet { changed() } }
    private(set) var isPlaying = false
    /// The strongest tone the mic hears while a steady tone plays.
    private(set) var heard: Tone?

    private let engine: AudioEngine
    private let preferences: AudioPreferences

    init(engine: AudioEngine, preferences: AudioPreferences) {
        self.engine = engine
        self.preferences = preferences
        typealias Key = AudioPreferences.Key
        mode = Mode(rawValue: preferences.string(Key.toneMode) ?? "") ?? .steady
        frequency = preferences.double(Key.toneHz, default: 1_000, in: Self.hzRange)
        fromHz = preferences.double(Key.toneFromHz, default: 40, in: Self.hzRange)
        toHz = preferences.double(Key.toneToHz, default: 20_000, in: Self.hzRange)
        seconds = preferences.double(Key.toneSeconds, default: 10, in: Self.secondsRange)
        levelDB = preferences.double(Key.toneLevel, default: -30, in: Self.levelRange)
        engine.observe { [weak self] update in self?.apply(update) }
    }

    var spec: ToneSpec {
        switch mode {
        case .steady: .steady(hz: frequency, levelDB: levelDB)
        case .sweep: .sweep(fromHz: fromHz, toHz: toHz, seconds: seconds, levelDB: levelDB)
        }
    }

    var canPlay: Bool { engine.status == .running }

    func toggle() {
        if isPlaying {
            stop()
        } else {
            play()
        }
    }

    func play() {
        guard canPlay else { return }
        isPlaying = true
        heard = nil
        engine.setTone(spec)
    }

    func stop() {
        isPlaying = false
        heard = nil
        engine.setTone(nil)
    }

    private func changed() {
        let clamp = { (x: Double, r: ClosedRange<Double>) in min(max(x, r.lowerBound), r.upperBound) }
        if !Self.hzRange.contains(frequency) { frequency = clamp(frequency, Self.hzRange); return }
        if !Self.hzRange.contains(fromHz) { fromHz = clamp(fromHz, Self.hzRange); return }
        if !Self.hzRange.contains(toHz) { toHz = clamp(toHz, Self.hzRange); return }
        if !Self.secondsRange.contains(seconds) { seconds = clamp(seconds, Self.secondsRange); return }
        if !Self.levelRange.contains(levelDB) { levelDB = clamp(levelDB, Self.levelRange); return }
        if levelDB != levelDB.rounded() { levelDB = levelDB.rounded(); return }
        typealias Key = AudioPreferences.Key
        preferences.set(mode.rawValue, for: Key.toneMode)
        preferences.set(frequency, for: Key.toneHz)
        preferences.set(fromHz, for: Key.toneFromHz)
        preferences.set(toHz, for: Key.toneToHz)
        preferences.set(seconds, for: Key.toneSeconds)
        preferences.set(levelDB, for: Key.toneLevel)
        if isPlaying {
            heard = nil
            engine.setTone(spec)
        }
    }

    private func apply(_ update: AnalysisUpdate) {
        guard isPlaying, mode == .steady, update.toneUpdated else { return }
        if let tone = update.tone, abs(tone.freqHz - frequency) <= frequency * Self.heardTolerance {
            heard = tone
        } else {
            heard = nil
        }
    }

    // MARK: Words

    /// "Playing 1,000 Hz at −30 dB" / "Sweeping 40 Hz to 20,000 Hz every 10 s at −30 dB" / nil.
    var statusText: String? {
        guard isPlaying else { return nil }
        switch mode {
        case .steady:
            return "Playing \(LiveFormat.hz(frequency)) at \(LiveFormat.db(levelDB)) dB"
        case .sweep:
            return "Sweeping \(LiveFormat.hz(fromHz)) to \(LiveFormat.hz(toHz)) every \(Int(seconds.rounded())) s "
                + "at \(LiveFormat.db(levelDB)) dB"
        }
    }

    /// What the mic makes of a steady tone, like the desktop's line under the Play button.
    var heardText: String? {
        guard isPlaying, mode == .steady else { return nil }
        guard let heard else {
            return "The mic can't hear it yet. Turn the volume up a little or move closer."
        }
        return "The mic hears it \(LiveFormat.db(heard.prominenceDB)) dB above its surroundings."
    }

    var showsPetWarning: Bool {
        switch mode {
        case .steady: frequency > Self.petWarningHz
        case .sweep: max(fromHz, toHz) > Self.petWarningHz
        }
    }

    // MARK: The frequency slider (log scale)

    static func sliderPosition(_ hz: Double) -> Double {
        log(min(max(hz, hzRange.lowerBound), hzRange.upperBound) / hzRange.lowerBound)
            / log(hzRange.upperBound / hzRange.lowerBound)
    }

    /// Hz for a slider position, rounded to a tidy step (1 Hz below 100, 10 Hz below 1 kHz, then 100 Hz).
    static func frequency(atSlider position: Double) -> Double {
        let raw = hzRange.lowerBound * pow(hzRange.upperBound / hzRange.lowerBound, min(max(position, 0), 1))
        let step: Double = raw < 100 ? 1 : raw < 1_000 ? 10 : 100
        return min(max((raw / step).rounded() * step, hzRange.lowerBound), hzRange.upperBound)
    }
}
