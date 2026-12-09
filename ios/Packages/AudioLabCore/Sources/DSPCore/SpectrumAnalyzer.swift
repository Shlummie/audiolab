import Foundation

/// The desktop's live spectrogram ("Standard" analysis, Friture's FFT): Hann-windowed slices of `fftSize`
/// samples every `hop` samples (4096 / 1024 = 75 % overlap at 48 kHz), not zero-padded, scaled as power spectral
/// density in dB per hertz relative to a full-scale sine (the desktop's absolute units; -140...0 dB/Hz is
/// Friture's colour range). Column c is centred on input sample c * hop; everything before the first sample
/// counts as silence. A first-order ~10 Hz DC blocker runs first, as on the desktop (its default).
public struct SpectrumAnalyzer: Sendable {
    public let sampleRate: Double
    public let fftSize: Int
    public let hop: Int
    public let dcBlock: Bool
    /// Columns hold levels for bins 0...fftSize/2, bin k at k * binHz.
    public var binHz: Double { sampleRate / Double(fftSize) }

    /// Quietest value a column holds (digital silence), as on the desktop.
    public static let floorDB: Float = -190

    private let fft: FFTSetupReal
    private let window: [Float]
    private let scale: Float
    private var dc: DCBlocker
    private var pending: [Float]
    private var pendingStart: Int        // absolute sample index of pending[0]
    private var nextColumn = 0
    private var fed = 0

    /// `fftSize`: a power of two; `hop`: 1...fftSize.
    public init(sampleRate: Double, fftSize: Int = 4096, hop: Int = 1024, dcBlock: Bool = true) {
        precondition(sampleRate > 0, "sample rate must be positive")
        precondition(hop >= 1 && hop <= fftSize, "hop must be 1...fftSize")
        self.sampleRate = sampleRate
        self.fftSize = fftSize
        self.hop = hop
        self.dcBlock = dcBlock
        fft = FFTSetupReal(size: fftSize)
        let n = fftSize
        // np.hanning (symmetric), float32 like the desktop
        window = (0..<n).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(n - 1))) }
        let sumSquares = window.reduce(0.0) { $0 + Double($1) * Double($1) }
        scale = Float(2.0 / (sampleRate * sumSquares * 0.5))
        dc = DCBlocker(sampleRate: sampleRate)
        pending = [Float](repeating: 0, count: n / 2)
        pendingStart = -n / 2
    }

    /// Feed samples (following the previous ones); returns every column completed, oldest first.
    public mutating func push(_ samples: [Float]) -> [[Float]] {
        let clean = samples.map { $0.isFinite ? $0 : 0 }
        pending += dcBlock ? dc.process(clean) : clean
        fed += samples.count
        let n = fftSize
        var columns: [[Float]] = []
        // column c needs samples up to c * hop + n/2
        while nextColumn * hop + n / 2 <= fed {
            let a = nextColumn * hop - n / 2 - pendingStart
            var frame = [Float](repeating: 0, count: n)
            for i in 0..<n { frame[i] = pending[a + i] * window[i] }
            let p = fft.powerSpectrum(frame)
            columns.append(p.map { max(10 * log10($0 * scale + 1e-30), SpectrumAnalyzer.floorDB) })
            nextColumn += 1
        }
        let keepFrom = nextColumn * hop - n / 2
        let drop = keepFrom - pendingStart
        if drop > 0 && drop >= pending.count / 2 {               // trim now and then, not every call
            pending.removeFirst(drop)
            pendingStart = keepFrom
        }
        return columns
    }
}

/// First-order high-pass (about 10 Hz) that removes DC and slow rumble: y[i] = r y[i-1] + x[i] - x[i-1].
struct DCBlocker: Sendable {
    let r: Double
    private var xPrev = 0.0
    private var yPrev = 0.0

    init(sampleRate: Double, cutoff: Double = 10) {
        r = exp(-2 * Double.pi * cutoff / sampleRate)
    }

    mutating func process(_ x: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            let v = Double(x[i])
            let y = r * yPrev + v - xPrev
            xPrev = v
            yPrev = y
            out[i] = Float(y)
        }
        return out
    }
}
