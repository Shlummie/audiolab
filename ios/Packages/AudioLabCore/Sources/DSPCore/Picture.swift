import Foundation

/// The spectrogram picture's frequency axis, as on the desktop: Mel (like hearing, the default), log (musical)
/// or linear ("even"). Plot coordinates are 2595 log10(1 + f/700) mel, log10(Hz) or Hz.
public enum FrequencyScale: String, CaseIterable, Sendable, Codable {
    case mel, log, linear

    /// The plot coordinate of `hz`.
    public func coordinate(_ hz: Double) -> Double {
        switch self {
        case .mel: return 2595 * log10(1 + hz / 700)
        case .log: return log10(hz)
        case .linear: return hz
        }
    }

    /// The frequency at plot coordinate `y`.
    public func frequency(coordinate y: Double) -> Double {
        switch self {
        case .mel: return 700 * (pow(10, y / 2595) - 1)
        case .log: return pow(10, y)
        case .linear: return y
        }
    }

    /// Where `hz` sits between `lo` (0) and `hi` (1) on this axis (outside 0...1 beyond them).
    public func position(_ hz: Double, lo: Double, hi: Double) -> Double {
        let y0 = coordinate(lo), y1 = coordinate(hi)
        return (coordinate(hz) - y0) / (y1 - y0)
    }

    /// The frequency at `position` (0 = lo, 1 = hi): the inverse of `position`.
    public func frequency(atPosition p: Double, lo: Double, hi: Double) -> Double {
        let y0 = coordinate(lo), y1 = coordinate(hi)
        return frequency(coordinate: y0 + p * (y1 - y0))
    }
}

/// The desktop's input level meter: the bar shows the block peak in dBFS and falls at most 50 dB/s (the desktop
/// drops 1.5 dB per ~30 ms frame); the hold tick keeps the highest peak for 1.5 s; CLIP lights for 2 s after a
/// peak of -0.3 dBFS or more. Silence reads -120 dBFS (never -infinity).
public struct LevelMeter: Sendable {
    public static let silentDBFS = -120.0
    public static let fallDBPerS = 50.0
    public static let holdS = 1.5
    public static let clipDBFS = -0.3
    public static let clipShowS = 2.0

    public let sampleRate: Double
    public private(set) var peakDBFS: Double = LevelMeter.silentDBFS
    public private(set) var holdDBFS: Double = LevelMeter.silentDBFS
    /// True for 2 s after a peak at or above -0.3 dBFS.
    public var clipping: Bool { now < clipUntil }

    private var now = 0.0                // seconds of audio pushed
    private var holdAt = -Double.infinity
    private var clipUntil = -Double.infinity

    public init(sampleRate: Double = 48_000) {
        self.sampleRate = sampleRate
    }

    /// The next block of input (any size; NaN and infinity are ignored).
    public mutating func push(_ block: [Float]) {
        guard !block.isEmpty else { return }
        now += Double(block.count) / sampleRate
        var peak: Float = 0
        for x in block where x.isFinite { peak = max(peak, abs(x)) }
        let db = peak > 0 ? max(20 * log10(Double(peak)), LevelMeter.silentDBFS) : LevelMeter.silentDBFS
        let fall = LevelMeter.fallDBPerS * Double(block.count) / sampleRate
        peakDBFS = max(db, max(peakDBFS - fall, LevelMeter.silentDBFS))
        if db >= holdDBFS || now - holdAt > LevelMeter.holdS {
            holdDBFS = db
            holdAt = now
        }
        if db >= LevelMeter.clipDBFS { clipUntil = now + LevelMeter.clipShowS }
    }

    public mutating func reset() {
        self = LevelMeter(sampleRate: sampleRate)
    }
}

/// The desktop's tone player maths (audio_io.TonePlayer): a phase-continuous steady sine or a repeating
/// exponential sweep, peak `levelDB` dBFS. Frequencies are kept below 0.49 x the sample rate. Fades in and out
/// are the player's job (the desktop fades over 30 ms).
public struct ToneSynth: Sendable {
    public let sampleRate: Double
    private var phase = 0.0
    private var t = 0.0                    // seconds into the current sweep

    public init(sampleRate: Double) {
        self.sampleRate = sampleRate
    }

    /// The frequency the sweep is at now.
    public func sweepFrequency(from: Double, to: Double, seconds: Double) -> Double {
        let lo = max(1, from), hi = max(1, to), span = max(0.5, seconds)
        return lo * pow(hi / lo, t / span)
    }

    public mutating func steady(hz: Double, levelDB: Double, frames: Int) -> [Float] {
        render(levelDB: levelDB, freqs: [Double](repeating: hz, count: max(0, frames)))
    }

    /// A rising (or falling) exponential sweep from `from` to `to` Hz over `seconds` (at least 0.5), repeating.
    public mutating func sweep(from: Double, to: Double, seconds: Double, levelDB: Double, frames: Int) -> [Float] {
        let frames = max(0, frames)
        let lo = max(1, from), hi = max(1, to), span = max(0.5, seconds)
        let freqs = (0..<frames).map { i -> Double in
            let tt = pyFMod(t + Double(i) / sampleRate, span)
            return lo * pow(hi / lo, tt / span)
        }
        t = pyFMod(t + Double(frames) / sampleRate, span)
        return render(levelDB: levelDB, freqs: freqs)
    }

    private mutating func render(levelDB: Double, freqs: [Double]) -> [Float] {
        guard !freqs.isEmpty else { return [] }
        let amp = pow(10, levelDB / 20)
        let top = 0.49 * sampleRate
        var out = [Float](repeating: 0, count: freqs.count)
        var acc = 0.0                         // np.cumsum, then the start phase added (the desktop's order)
        var last = phase
        for (i, f) in freqs.enumerated() {
            acc += 2 * Double.pi * min(f, top) / sampleRate
            last = phase + acc
            out[i] = Float(amp * sin(last))
        }
        phase = pyFMod(last, 2 * Double.pi)
        return out
    }
}

/// Python's float a % b.
func pyFMod(_ a: Double, _ b: Double) -> Double {
    var r = fmod(a, b)
    if r != 0, (r < 0) != (b < 0) { r += b }
    return r
}
