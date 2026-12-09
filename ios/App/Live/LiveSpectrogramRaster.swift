import DSPCore
import Foundation

/// How rows of the picture are spaced in pitch.
enum LiveSpacing: String, CaseIterable, Identifiable, Sendable {
    case mel, log, even

    var id: String { rawValue }

    var title: String {
        switch self {
        case .mel: "Mel"
        case .log: "Log"
        case .even: "Even"
        }
    }

    var scale: FrequencyScale {
        switch self {
        case .mel: .mel
        case .log: .log
        case .even: .linear
        }
    }
}

/// The scrolling spectrogram's pixels: time runs left to right (newest at the right edge), pitch bottom to top,
/// colours from the desktop's Friture palette over -140...0 dB/Hz. Keeps the raw columns, so a change of spacing
/// or range redraws the whole picture.
final class LiveSpectrogramRaster {
    static let floorDB: Float = -140
    static let ceilingDB: Float = 0

    let width: Int
    let height: Int
    /// Row-major, top row (highest pitch) first; each pixel 0xRRGGBBAA in a native (little-endian) 32-bit word.
    private(set) var pixels: [UInt32]
    private(set) var spacing: LiveSpacing
    private(set) var lowHz: Double
    private(set) var highHz: Double

    private let palette: [UInt32]
    private var columns: [[Float]] = []
    private var oldest = 0
    private var binHz: Double = 0
    private var rows: [LiveRowSource] = []

    init(width: Int = 470, height: Int = 256, spacing: LiveSpacing = .mel, lowHz: Double = 50,
         highHz: Double = 20_000, palette: [UInt32] = ColourMap.friture) {
        self.width = width
        self.height = height
        self.spacing = spacing
        self.lowHz = lowHz
        self.highHz = highHz
        self.palette = palette.count == 256 ? palette : (0..<256).map { UInt32($0) << 24 | UInt32($0) << 16 | UInt32($0) << 8 | 0xFF }
        pixels = [UInt32](repeating: self.palette[0], count: width * height)
    }

    /// Columns kept (at most `width`).
    var columnCount: Int { columns.count }

    func configure(spacing: LiveSpacing, lowHz: Double, highHz: Double) {
        guard spacing != self.spacing || lowHz != self.lowHz || highHz != self.highHz else { return }
        self.spacing = spacing
        self.lowHz = lowHz
        self.highHz = highHz
        rows = []
        redraw()
    }

    /// Adds one column (dB/Hz for bins 0...N/2, `binHz` apart) at the right edge.
    func push(_ column: [Float], binHz: Double) {
        guard !column.isEmpty, binHz > 0 else { return }
        if binHz != self.binHz || rows.isEmpty || (columns.last.map { $0.count != column.count } ?? false) {
            self.binHz = binHz
            columns = []
            oldest = 0
            rows = Self.rowSources(height: height, bins: column.count, binHz: binHz, spacing: spacing,
                                   lowHz: lowHz, highHz: highHz)
            pixels = [UInt32](repeating: palette[0], count: width * height)
        }
        if columns.count < width {
            columns.append(column)
        } else {
            columns[oldest] = column
            oldest = (oldest + 1) % width
        }
        pixels.withUnsafeMutableBufferPointer { p in
            for r in 0..<height {
                let base = r * width
                for x in 0..<(width - 1) {
                    p[base + x] = p[base + x + 1]
                }
                p[base + width - 1] = colour(rows[r].level(in: column))
            }
        }
    }

    /// The colour for a level in dB/Hz.
    func colour(_ db: Float) -> UInt32 {
        guard db.isFinite else { return palette[0] }
        let t = (db - Self.floorDB) / (Self.ceilingDB - Self.floorDB)
        let i = Int((min(max(t, 0), 1) * 255).rounded())
        return palette[i]
    }

    /// The pitch at the middle of picture row `row` (0 = top).
    func rowFrequency(_ row: Int) -> Double {
        Self.frequency(at: 1 - (Double(row) + 0.5) / Double(height), spacing: spacing, lowHz: lowHz, highHz: highHz)
    }

    /// Where `hz` sits from the bottom (0) to the top (1).
    func position(_ hz: Double) -> Double {
        spacing.scale.position(hz, lo: lowHz, hi: highHz)
    }

    private func redraw() {
        let kept = orderedColumns()
        columns = []
        oldest = 0
        pixels = [UInt32](repeating: palette[0], count: width * height)
        let rate = binHz
        binHz = 0
        for column in kept {
            push(column, binHz: rate)
        }
    }

    private func orderedColumns() -> [[Float]] {
        guard columns.count == width else { return columns }
        return Array(columns[oldest...] + columns[..<oldest])
    }

    /// The frequency at `position` (0 = bottom, 1 = top) on the picture.
    static func frequency(at position: Double, spacing: LiveSpacing, lowHz: Double, highHz: Double) -> Double {
        spacing.scale.frequency(atPosition: min(max(position, 0), 1), lo: lowHz, hi: highHz)
    }

    static func rowSources(height: Int, bins: Int, binHz: Double, spacing: LiveSpacing, lowHz: Double,
                           highHz: Double) -> [LiveRowSource] {
        (0..<height).map { row in
            let top = frequency(at: 1 - Double(row) / Double(height), spacing: spacing, lowHz: lowHz, highHz: highHz)
            let bottom = frequency(at: 1 - Double(row + 1) / Double(height), spacing: spacing, lowHz: lowHz,
                                   highHz: highHz)
            let first = Int((bottom / binHz).rounded(.up))
            let last = min(Int((top / binHz).rounded(.down)), bins - 1)
            if first <= last {
                return .bins(max(first, 0)...last)
            }
            let k = min(max((bottom + top) / 2 / binHz, 0), Double(bins - 1))
            let k0 = min(Int(k), bins - 2)
            return .between(max(k0, 0), Float(k - Double(k0)))
        }
    }
}

/// Where a picture row takes its level from: the loudest of several bins, or between two bins.
enum LiveRowSource: Equatable {
    case bins(ClosedRange<Int>)
    case between(Int, Float)

    func level(in column: [Float]) -> Float {
        switch self {
        case let .bins(range):
            guard range.upperBound < column.count else { return LiveSpectrogramRaster.floorDB }
            var best = -Float.infinity
            for k in range where column[k] > best {
                best = column[k]
            }
            return best
        case let .between(k, frac):
            guard k + 1 < column.count else { return column.last ?? LiveSpectrogramRaster.floorDB }
            return column[k] + (column[k + 1] - column[k]) * frac
        }
    }
}
