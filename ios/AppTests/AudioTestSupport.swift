@testable import AudioLab
import ChatCore
import Foundation
import XCTest

/// A backend driven by the test: it hands input blocks to the engine when told, and (when `loopback`) hears back
/// what it plays, like a phone whose mic hears its own speaker.
@MainActor
final class FakeBackend: AudioBackend {
    let input: AudioInput
    var onEvent: (@MainActor (AudioBackendEvent) -> Void)?
    var rates = AudioRates(input: 48_000, output: 48_000)
    var startError: Error?
    var loopback = true
    private(set) var deliver: (@Sendable ([Float]) -> Void)?
    private(set) var played: [[Float]] = []
    private(set) var tones: [ToneSpec?] = []
    private(set) var demoChats: [(lanes: Int, avoiding: Int)] = []
    private(set) var stopCount = 0
    private var finish: (@MainActor @Sendable () -> Void)?

    init(input: AudioInput = .microphone) {
        self.input = input
    }

    func start(deliver: @escaping @Sendable ([Float]) -> Void) async throws -> AudioRates {
        if let startError {
            throw startError
        }
        self.deliver = deliver
        return rates
    }

    func stop() {
        stopCount += 1
        deliver = nil
    }

    func play(clip: [Float], finished: @escaping @MainActor @Sendable () -> Void) throws {
        played.append(clip)
        finish = finished
        if loopback {
            feed(FakeBackend.quiet(seconds: 0.3) + clip.map { $0 * 0.5 } + FakeBackend.quiet(seconds: 2))
        }
    }

    /// The speakers reach the end of the clip.
    func finishClip() {
        let done = finish
        finish = nil
        done?()
    }

    func stopClip() {
        finish = nil
    }

    func setTone(_ tone: ToneSpec?) {
        tones.append(tone)
    }

    func setDemoChat(plan: ChatPlan, avoidingLane: Int) {
        demoChats.append((plan.lanes, avoidingLane))
    }

    /// Hands `samples` to the engine as mic blocks of 0.1 s.
    func feed(_ samples: [Float], block: Int = 4_800) {
        guard let deliver else { return }
        var start = 0
        while start < samples.count {
            let end = min(start + block, samples.count)
            deliver(Array(samples[start..<end]))
            start = end
        }
    }

    /// Very quiet noise (not exact zeros, which no real mic gives).
    static func quiet(seconds: Double, rate: Double = 48_000) -> [Float] {
        var state: UInt32 = 12_345
        return (0..<Int(seconds * rate)).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return (Float(state >> 8) / Float(1 << 24) - 0.5) * 2e-4
        }
    }
}

@MainActor
final class FakePermission: MicPermissionProviding {
    var current: MicPermission
    var answer: Bool
    private(set) var requests = 0

    init(_ current: MicPermission = .granted, answer: Bool = true) {
        self.current = current
        self.answer = answer
    }

    func request() async -> Bool {
        requests += 1
        current = answer ? .granted : .denied
        return answer
    }
}

/// A fresh UserDefaults suite per test.
@MainActor
func makePreferences(_ name: String = UUID().uuidString) -> AudioPreferences {
    let suite = "audiolab.tests.\(name)"
    let defaults = UserDefaults(suiteName: suite) ?? .standard
    defaults.removePersistentDomain(forName: suite)
    return AudioPreferences(defaults: defaults)
}

/// An engine on fake backends (the microphone one is returned for driving).
@MainActor
func makeEngine(permission: FakePermission = FakePermission(), preferences: AudioPreferences = makePreferences(),
                forceDemo: Bool = false, mic: FakeBackend = FakeBackend(),
                demo: FakeBackend = FakeBackend(input: .demo)) -> AudioEngine {
    AudioEngine(preferences: preferences, permission: permission, forceDemo: forceDemo,
                makeMicrophone: { mic }, makeDemo: { demo })
}

/// Waits (letting the main actor run) until `condition` holds or `timeout` passes.
@MainActor
func waitUntil(timeout: TimeInterval = 20, _ condition: () -> Bool) async -> Bool {
    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        if condition() {
            return true
        }
        try? await Task.sleep(for: .milliseconds(50))
    }
    return condition()
}
