import Foundation

/// The chat's two speeds: fast (spreading factor 5, Hamming (7,4)) and far (spreading factor 8, Hamming (8,4)),
/// which still decodes a signal about 9 dB weaker.
public enum ChatMode: String, CaseIterable, Sendable, Codable {
    case fast, far

    var sf: Int { self == .fast ? 5 : 8 }                      // SF: 2^SF chips a symbol
    var codeword: Int { self == .fast ? 7 : 8 }                // payload codeword bits
    var preamble: Int { 8 }                                    // preamble upchirps
    var index: Int { self == .fast ? 0 : 1 }                   // MODES.index(mode)
    var selfSNRDB: Double { self == .fast ? 15.0 : 24.0 }      // _SELF_SNR_DB
}

/// A message or setting the chat can't use; `description` says why in plain English (the desktop's wording).
public enum ChatError: Error, Equatable, Sendable, CustomStringConvertible {
    case emptyText
    case tooLong(bytes: Int)
    case badLane(Int)
    case badLaneCount(Int)
    case sampleRateTooLow(Double)
    case badLevel(Double)

    public var description: String {
        switch self {
        case .emptyText:
            return "Type a message first: it is empty."
        case .tooLong(let bytes):
            return "The message is too long: \(bytes) bytes; at most \(ChatPlan.maxBytes) (UTF-8)."
        case .badLane(let lane):
            return "There is no lane \(lane): lanes are numbered from 1 to the number of lanes."
        case .badLaneCount(let n):
            return "The band splits into 2, 4 or 8 lanes, not \(n)."
        case .sampleRateTooLow(let fs):
            if !fs.isFinite || fs != fs.rounded() {
                return "Sample rate must be a whole number of hertz, not \(fs)."
            }
            if fs < 44_100 {
                return "Secret chat needs a sample rate of at least 44100 Hz to carry 18-20 kHz; got \(Int(fs)) Hz."
            }
            return "Sample rate \(Int(fs)) Hz can't carry the chat."
        case .badLevel(let level):
            return "Level must be 0 dBFS or quieter, not \(level)."
        }
    }
}

// Protocol constants (chat.py); the names follow the Python ones.
enum Proto {
    static let fill = 0.8                 // chirp bandwidth / lane width
    static let smoothChips = 2.0          // frequency jumps smoothed over this many chips (three moving averages)
    static let fadeS = 0.02               // raised-cosine fade in and out
    static let headerSymbols = 8
    static let maxShift = 0.012           // largest time/frequency scaling searched
    static let snrCapDB = 30.0
    static let detectWindows = 4
    static let detectRatio = 5.0
    static let downRatio = 6.0
    static let syncRatio = 3.0
    static let hzMargin = 0.02
    static let decodeBlockS = 10.0        // chatDecode feeds a recording this many seconds at a time (bounded memory)
    static let ghostDB = 10.0             // chatProgressAcross(): a frame this much weaker than one nearby is a ghost
}

/// How the band is shared: `lanes` equal lanes (2, 4 or 8) of 18-20 kHz.
public struct ChatPlan: Sendable, Equatable, Hashable, Codable {
    public static let band: ClosedRange<Double> = 18_000...20_000
    public static let laneCounts: [Int] = [2, 4, 8]
    public static let maxBytes: Int = 64
    public static let defaultLevelDB: Double = -30

    public let lanes: Int

    public init(lanes: Int) throws {
        guard ChatPlan.laneCounts.contains(lanes) else { throw ChatError.badLaneCount(lanes) }
        self.lanes = lanes
    }

    private enum CodingKeys: String, CodingKey { case lanes }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(lanes: c.decode(Int.self, forKey: .lanes))
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(lanes, forKey: .lanes)
    }

    var laneWidthHz: Double { (ChatPlan.band.upperBound - ChatPlan.band.lowerBound) / Double(lanes) }

    /// Bandwidth each lane's chirps sweep (also the chip rate, chips per second).
    var chirpHz: Double { Proto.fill * laneWidthHz }

    func checkLane(_ lane: Int) throws -> Int {
        guard (1...lanes).contains(lane) else { throw ChatError.badLane(lane) }
        return lane
    }

    func centreHz(_ lane: Int) -> Double {
        ChatPlan.band.lowerBound + (Double(lane) - 0.5) * laneWidthHz
    }

    /// The band lane `lane` (1-based) sweeps: its centre ± half the chirp bandwidth.
    public func laneBand(_ lane: Int) -> ClosedRange<Double> {
        let c = centreHz(lane)
        return (c - chirpHz / 2)...(c + chirpHz / 2)
    }

    func symbolS(_ mode: ChatMode) -> Double {
        Double(1 << mode.sf) / chirpHz
    }

    /// Payload bits per second.
    public func bitRate(_ mode: ChatMode) -> Double {
        4.0 * Double(mode.sf) / Double(mode.codeword) / symbolS(mode)
    }

    /// Symbols on air for a message of `nbytes` UTF-8 bytes.
    func symbols(_ nbytes: Int, _ mode: ChatMode) -> Int {
        let sf = mode.sf
        let rest = 2 * (nbytes + 2) - (sf - 5)
        let blocks = max(0, ceilDiv(rest, sf))
        return mode.preamble + 4 + Proto.headerSymbols + blocks * mode.codeword
    }

    /// How long `text` takes on air, fades included.
    public func seconds(_ text: String, mode: ChatMode) -> Double {
        Double(symbols(text.utf8.count, mode)) * symbolS(mode) + 2 * Proto.fadeS
    }

    /// In-lane SNR (dB) at which 90 % of messages decode (white noise).
    public func thresholdDB(_ mode: ChatMode) -> Double {
        switch (mode, lanes) {
        case (.fast, 8): return -3.2
        case (.fast, _): return -3.3
        case (.far, 2): return -12.1
        default: return -12.2
        }
    }

    /// Throws `ChatError.sampleRateTooLow` if the rate can't carry the band (or isn't a whole number of hertz).
    public func checkRate(_ sampleRate: Double) throws {
        _ = try decimation(sampleRate)
    }

    /// Receiver decimation for this plan and rate.
    func decimation(_ sampleRate: Double) throws -> Int {
        guard sampleRate.isFinite, sampleRate == sampleRate.rounded(), sampleRate >= 44_100 else {
            throw ChatError.sampleRateTooLow(sampleRate)
        }
        let fs = sampleRate
        let w = laneWidthHz
        let top = ChatPlan.band.upperBound - w / 2
        var d = 1
        while fs / Double(d) > 8 * w { d *= 2 }
        while top + fs / Double(2 * d) > fs / 2 - 50 { d *= 2 }
        if fs / Double(d) < 2.4 * w { throw ChatError.sampleRateTooLow(sampleRate) }
        return d
    }

    var laneCode: Int { ChatPlan.laneCounts.firstIndex(of: lanes)! }
}

/// -(-a // b) for b > 0 (Python's ceiling division, negative a included).
@inline(__always) func ceilDiv(_ a: Int, _ b: Int) -> Int {
    -floorDiv(-a, b)
}

/// Python's a // b (floor division).
@inline(__always) func floorDiv(_ a: Int, _ b: Int) -> Int {
    let q = a / b
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q
}

/// Python's a % b for ints (result has b's sign).
@inline(__always) func pyMod(_ a: Int, _ b: Int) -> Int {
    let r = a % b
    return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r
}

/// Python's float a % b.
@inline(__always) func pyFMod(_ a: Double, _ b: Double) -> Double {
    var r = fmod(a, b)
    if r != 0, (r < 0) != (b < 0) { r += b } else if r == 0 { r = copysign(0, b) }
    return r
}

/// Python's round() (half to even), as a Double.
@inline(__always) func pyRound(_ x: Double) -> Double {
    x.rounded(.toNearestOrEven)
}

/// _wrap(x, n): x into [-n/2, n/2).
@inline(__always) func wrapTo(_ x: Double, _ n: Double) -> Double {
    pyFMod(x + n / 2, n) - n / 2
}
