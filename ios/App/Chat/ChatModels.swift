import ChatCore
import Foundation

/// One message in the log: someone else's (decoded) or mine (sent).
struct ChatEntry: Identifiable, Equatable {
    enum State: Equatable {
        /// Others' messages.
        case received
        case sending
        /// Played to the end; waiting for the mic to hear it (when it was listening).
        case sent
        case heardBack
        case notHeardBack
        case stopped
    }

    let id = UUID()
    var mine: Bool
    var text: String
    var lanes: Int
    var lane: Int
    var at: Date
    var mode: ChatMode = .fast
    var state: State
    /// How much quieter it could have been and still come through (dB), when known.
    var spareDB: Double?
    /// The SNR hit the engine's cap, so `spareDB` means "at least".
    var capped = false
    /// Mine: seconds on air.
    var seconds: Double = 0
    /// Mine: when the speakers finished it.
    var ended: Date?
    /// Mine: the mic was listening when it was sent, so it can be heard back.
    var canHear = false
    /// Mine: "Send again" was used on it.
    var retried = false
    /// Others: what the receiver decoded.
    var message: ChatMessage?

    var key: ChatLaneKey { ChatLaneKey(lanes: lanes, lane: lane) }
}

/// A message still coming in, shown as a placeholder bubble at the bottom of the log: once its header has checked,
/// who sends it and how far it is; before that (`key` nil) only that something is arriving.
struct ChatIncoming: Identifiable, Equatable {
    var key: ChatLaneKey?
    var heardS: Double = 0
    var totalS: Double = 0
    /// When its frame stopped showing in the receivers (it waits a moment for its message).
    var gone: Date?

    var id: String { key.map { "\($0.lanes)/\($0.lane)" } ?? "arriving" }
    /// 0...1 of the frame heard.
    var fraction: Double { totalS > 0 ? min(max(heardS / totalS, 0), 1) : 1 }
}

/// Names for lanes, kept on this phone only (they cost no air time). Keys "<lanes>/<lane>", like the desktop.
struct ChatLaneNames: Equatable, Codable {
    static let maxLength = 24

    private(set) var names: [String: String] = [:]

    init(names: [String: String] = [:]) {
        for (key, value) in names {
            guard let (lanes, lane) = Self.parse(key) else { continue }
            set(value, lanes: lanes, lane: lane)
        }
    }

    func name(lanes: Int, lane: Int) -> String? {
        names["\(lanes)/\(lane)"]
    }

    /// "Lane 2" or the name given to it.
    func label(lanes: Int, lane: Int) -> String {
        name(lanes: lanes, lane: lane) ?? "Lane \(lane)"
    }

    /// Names a lane; an empty name clears it. Names are trimmed and cut to `maxLength` characters.
    mutating func set(_ name: String, lanes: Int, lane: Int) {
        guard ChatPlan.laneCounts.contains(lanes), (1...lanes).contains(lane) else { return }
        let trimmed = String(name.trimmingCharacters(in: .whitespacesAndNewlines).prefix(Self.maxLength))
        names["\(lanes)/\(lane)"] = trimmed.isEmpty ? nil : trimmed
    }

    private static func parse(_ key: String) -> (Int, Int)? {
        let parts = key.split(separator: "/")
        guard parts.count == 2, let lanes = Int(parts[0]), let lane = Int(parts[1]) else { return nil }
        return (lanes, lane)
    }

    init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode([String: String].self)
        self.init(names: raw)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(names)
    }
}

/// The desktop Chat page's wording.
enum ChatFormat {
    /// "12 dB to spare", "At least 20 dB to spare", "Only just heard".
    static func spare(_ spareDB: Double?, atLeast: Bool = false) -> String? {
        guard let spareDB else { return nil }
        if spareDB < 0.5 {
            return "Only just heard"
        }
        return "\(atLeast ? "At least " : "")\(Int(spareDB.rounded())) dB to spare"
    }

    /// "about 3 letters a second" or "about one letter every 2 s".
    static func letters(bitsPerSecond: Double) -> String {
        let perSecond = bitsPerSecond / 8
        if perSecond >= 1.5 {
            return "about \(Int(perSecond.rounded())) letters a second"
        }
        if perSecond > 0 {
            return "about one letter every \(Int((1 / perSecond).rounded())) s"
        }
        return "very slowly"
    }

    /// "4.2 s", "12 s" or "2 min 05 s".
    static func duration(_ seconds: Double) -> String {
        if seconds < 60 {
            return seconds < 10 ? String(format: "%.1f s", seconds) : "\(Int(seconds.rounded())) s"
        }
        let total = Int(seconds.rounded())
        return String(format: "%d min %02d s", total / 60, total % 60)
    }

    /// A countdown in whole seconds: "3 s", "2:05".
    static func left(_ seconds: Double) -> String {
        let n = Int(max(0, seconds).rounded(.up))
        return n < 60 ? "\(n) s" : String(format: "%d:%02d", n / 60, n % 60)
    }

    /// "14:05" in the phone's 24-hour or 12-hour style.
    static func clock(_ date: Date) -> String {
        date.formatted(date: .omitted, time: .shortened)
    }
}
