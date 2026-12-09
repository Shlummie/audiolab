import Foundation

/// The app's saved settings (UserDefaults). Tests pass their own suite.
@MainActor
final class AudioPreferences {
    enum Key {
        static let demoSound = "audio.demoSound"
        static let chatLanes = "chat.lanes"
        static let chatLane = "chat.lane"
        static let chatMode = "chat.mode"
        static let chatLevel = "chat.levelDB"
        static let chatListen = "chat.listen"
        static let chatNames = "chat.names"
        static let liveSpacing = "live.spacing"
        static let liveLowHz = "live.lowHz"
        static let liveHighHz = "live.highHz"
        static let toneMode = "tone.mode"
        static let toneHz = "tone.hz"
        static let toneFromHz = "tone.fromHz"
        static let toneToHz = "tone.toHz"
        static let toneSeconds = "tone.seconds"
        static let toneLevel = "tone.levelDB"
    }

    let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    var demoSound: Bool {
        get { defaults.bool(forKey: Key.demoSound) }
        set { defaults.set(newValue, forKey: Key.demoSound) }
    }

    func double(_ key: String, default value: Double, in range: ClosedRange<Double>? = nil) -> Double {
        guard let raw = defaults.object(forKey: key) as? NSNumber else { return value }
        let x = raw.doubleValue
        guard x.isFinite else { return value }
        if let range, !range.contains(x) { return value }
        return x
    }

    func int(_ key: String, default value: Int, allowed: [Int]? = nil) -> Int {
        guard let raw = defaults.object(forKey: key) as? NSNumber else { return value }
        let x = raw.intValue
        if let allowed, !allowed.contains(x) { return value }
        return x
    }

    func bool(_ key: String, default value: Bool) -> Bool {
        (defaults.object(forKey: key) as? NSNumber)?.boolValue ?? value
    }

    func string(_ key: String) -> String? {
        defaults.string(forKey: key)
    }

    func set(_ value: Any?, for key: String) {
        defaults.set(value, forKey: key)
    }
}
