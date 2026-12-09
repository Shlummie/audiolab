import Foundation

/// A steady tone: frequency, level in dBFS (a full-scale sine reads 0 dB, like the desktop's tone readout),
/// prominence (dB above the median within ±1/3 octave, its own bins left out) and the nearest note.
public struct Tone: Sendable, Equatable {
    public var freqHz: Double
    public var levelDB: Double
    public var prominenceDB: Double
    /// Nearest note, e.g. "B2" ("" for 0 Hz or less).
    public var note: String
    /// Offset from that note in cents (-50...50).
    public var cents: Int

    public init(freqHz: Double, levelDB: Double, prominenceDB: Double) {
        self.freqHz = freqHz
        self.levelDB = levelDB
        self.prominenceDB = prominenceDB
        (note, cents) = Tone.note(for: freqHz)
    }

    static let noteNames = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    /// The nearest musical note and the offset in cents (the desktop's `note_name`, Python's rounding).
    public static func note(for hz: Double) -> (note: String, cents: Int) {
        guard hz > 0, hz.isFinite else { return ("", 0) }
        let midi = 69 + 12 * log2(hz / 440)
        let nearest = Int(midi.rounded(.toNearestOrEven))
        let cents = Int(((midi - Double(nearest)) * 100).rounded(.toNearestOrEven))
        let octave = Int((Double(nearest) / 12).rounded(.down)) - 1
        let index = ((nearest % 12) + 12) % 12
        return (noteNames[index] + String(octave), cents)
    }

    /// The desktop's label: "A4", "B2 -49¢", "C#5 +3¢".
    public var noteLabel: String {
        if note.isEmpty || cents == 0 { return note }
        return "\(note) \(cents > 0 ? "+" : "")\(cents)¢"
    }
}

/// The strongest tone in a spectrum column (the desktop's ToneAnalyzer, applied to one SpectrumAnalyzer column):
/// local maxima between fmin and fmax are ranked by prominence, the peak refined by a parabola through the
/// neighbouring bins' dB values.
public enum ToneFinder {
    static let neighbourhood = pow(2.0, 1.0 / 3)          // ±1/3 octave
    static let toneMinHz = 40.0
    static let toneMaxHz = 20_000.0
    static let own = 2                                     // the Hann main lobe: ±2 bins (not zero-padded)

    /// `column`: levels in dB/Hz for bins 0...N/2 from `SpectrumAnalyzer` (a Hann window of N = 2 (count - 1)
    /// samples); `binHz`: its bin spacing. Returns the most prominent tone at least `minProminence` dB above its
    /// surroundings, or nil.
    public static func strongest(_ column: [Float], binHz: Double, fmin: Double = 50, fmax: Double = 20000,
                                 minProminence: Double = 10) -> Tone? {
        let bins = column.count
        guard bins >= 8, binHz > 0 else { return nil }
        let n = 2 * (bins - 1)
        let fs = binHz * Double(n)
        // dB/Hz -> the desktop's tone units (a sine of amplitude A reads 20 log10 A): subtract 10 log10(to_psd),
        // to_psd = (Σw)^2 / (fs Σw^2) for the symmetric Hann window: Σw = (N-1)/2, Σw^2 = 3(N-1)/8
        let sumW = Double(n - 1) / 2, sumW2 = 3 * Double(n - 1) / 8
        let toPSD = 10 * log10(sumW * sumW / (fs * sumW2))
        let db = column.map { Double($0) - toPSD }
        let freqs = (0..<bins).map { Double($0) * binHz }
        // the searched bins (desktop `_range`)
        let lo = max(fmin, toneMinHz)
        let hi = min(fmax, toneMaxHz, 0.98 * fs / 2)
        let ka = max(1, Int((lo / binHz).rounded(.up)))
        let kb = min(bins - 2, Int((hi / binHz).rounded(.down)))
        guard kb >= ka else { return nil }
        // candidates: local maxima
        var cand: [Int] = []
        for k in ka...kb where db[k] > db[k - 1] && db[k] >= db[k + 1] { cand.append(k) }
        guard !cand.isEmpty else { return nil }
        // rough prominence against a coarse neighbourhood median (desktop NeighbourhoodMedian, 96 anchors)
        let coarseFrom = Int(max(binHz * Double(2 * own + 2), toneMinHz / neighbourhood) / binHz)
        let coarse = NeighbourhoodMedian(freqs: Array(freqs[coarseFrom...]), anchors: 96, samples: 48)
        let anchorValues = coarse.atAnchors(Array(db[coarseFrom...]))
        var rough = cand.map { k -> Double in
            let (j, f) = coarse.weights(freqs[k])
            return db[k] - NeighbourhoodMedian.interpolate(anchorValues, j, f)
        }
        // low down ±1/3 octave fits inside a tone's own main lobe: use the ring of bins either side instead
        let ringBelow = Int((Double(2 * own) / (neighbourhood - 1)).rounded(.up))
        let ring = [-2 * own, -2 * own + 1, own + 1, own + 2]
        for (i, k) in cand.enumerated() where k < ringBelow {
            let r = ring.map { db[max(k + $0, 1)] }.sorted()
            rough[i] = db[k] - (r[own - 1] + r[own]) / 2
        }
        var kept = zip(cand, rough).filter { $0.1 >= minProminence - 4 }
        if kept.count > 64 {
            kept = Array(kept.enumerated().sorted { a, b in
                a.element.1 != b.element.1 ? a.element.1 > b.element.1 : a.offset > b.offset
            }.prefix(64).map(\.element))
        }
        var best: Tone? = nil
        for (k, _) in kept {
            let t = tone(db, freqs: freqs, k: k, binHz: binHz)
            if t.prominenceDB >= minProminence, best == nil || t.prominenceDB > best!.prominenceDB { best = t }
        }
        return best
    }

    /// The peak at bin k, refined between bins by a parabola through its neighbours.
    static func tone(_ db: [Double], freqs: [Double], k: Int, binHz: Double) -> Tone {
        var freq = freqs[k], level = db[k]
        let left = db[k - 1], mid = db[k], right = db[k + 1]
        let den = left - 2 * mid + right
        if den < 0 {
            let shift = min(0.5, max(-0.5, 0.5 * (left - right) / den))
            freq += shift * binHz
            level -= 0.25 * (left - right) * shift
        }
        return Tone(freqHz: freq, levelDB: level, prominenceDB: level - surroundings(db, freqs: freqs, k: k))
    }

    /// Median level within ±1/3 octave of bin k, leaving out its own main lobe.
    static func surroundings(_ db: [Double], freqs: [Double], k: Int) -> Double {
        let f = freqs[k]
        var a = lowerBound(freqs, f / neighbourhood)
        var b = upperBound(freqs, f * neighbourhood)
        a = max(1, min(a, k - 2 * own))
        b = min(db.count, max(b, k + 2 * own + 1))
        var around: [Double] = []
        if a < max(a, k - own) { around += db[a..<max(a, k - own)] }
        if min(b, k + own + 1) < b { around += db[min(b, k + own + 1)..<b] }
        if around.count > 512 {
            let m = around.count
            around = (0..<512).map { around[Int((Double($0) * Double(m - 1) / 511).rounded(.toNearestOrEven))] }
        }
        return around.isEmpty ? db[k] : median(around)
    }
}

/// Median of a spectrum within ±1/3 octave, evaluated at anchors spread evenly in octaves and interpolated in
/// between (desktop `NeighbourhoodMedian`).
struct NeighbourhoodMedian {
    let index: [[Int]]
    let logAnchor: [Double]

    init(freqs: [Double], anchors: Int, samples: Int) {
        let n = freqs.count
        let f0 = freqs[0], f1 = freqs[n - 1]
        var ia: [Int] = []
        for i in 0..<anchors {
            // np.geomspace
            let w = anchors == 1 ? f0 : f0 * pow(f1 / f0, Double(i) / Double(anchors - 1))
            let wanted = i == 0 ? f0 : (i == anchors - 1 ? f1 : w)
            ia.append(min(max(lowerBound(freqs, wanted), 0), n - 1))
        }
        ia = Array(Set(ia)).sorted()
        let anchorFreqs = ia.map { freqs[$0] }
        var index: [[Int]] = []
        for af in anchorFreqs {
            let a = lowerBound(freqs, af / ToneFinder.neighbourhood)
            var b = upperBound(freqs, af * ToneFinder.neighbourhood)
            b = max(b, min(a + 1, n))
            let span = Double(b - a - 1)
            index.append((0..<samples).map { s in
                let step = samples == 1 ? 0 : Double(s) / Double(samples - 1) * span
                return min(max(a + Int(step.rounded(.toNearestOrEven)), 0), n - 1)
            })
        }
        self.index = index
        logAnchor = anchorFreqs.map { log2($0) }
    }

    func atAnchors(_ values: [Double]) -> [Double] {
        index.map { idx in median(idx.map { Double(Float(values[$0])) }) }
    }

    func weights(_ freq: Double) -> (Int, Double) {
        let x = log2(max(freq, 1e-9))
        let m = logAnchor.count
        let j = min(max(upperBound(logAnchor, x) - 1, 0), max(m - 2, 0))
        let j1 = min(j + 1, m - 1)
        let gap = logAnchor[j1] - logAnchor[j]
        let f = gap > 0 ? (x - logAnchor[j]) / gap : 0
        return (j, Double(Float(min(max(f, 0), 1))))
    }

    static func interpolate(_ values: [Double], _ j: Int, _ f: Double) -> Double {
        let lo = values[j], hi = values[min(j + 1, values.count - 1)]
        return lo + (hi - lo) * f
    }
}

/// np.searchsorted(a, x, side="left").
func lowerBound(_ a: [Double], _ x: Double) -> Int {
    var lo = 0, hi = a.count
    while lo < hi {
        let mid = (lo + hi) / 2
        if a[mid] < x { lo = mid + 1 } else { hi = mid }
    }
    return lo
}

/// np.searchsorted(a, x, side="right").
func upperBound(_ a: [Double], _ x: Double) -> Int {
    var lo = 0, hi = a.count
    while lo < hi {
        let mid = (lo + hi) / 2
        if a[mid] <= x { lo = mid + 1 } else { hi = mid }
    }
    return lo
}

/// np.median.
func median(_ x: [Double]) -> Double {
    if x.isEmpty { return .nan }
    let s = x.sorted()
    let h = s.count / 2
    return s.count % 2 == 1 ? s[h] : (s[h - 1] + s[h]) / 2
}
