import ChatCore
import DSPCore
import Foundation

/// Where the app stands with sound.
enum AudioStatus: Equatable, Sendable {
    /// Not started (or stopped while the app is in the background).
    case idle
    /// The microphone hasn't been asked for yet.
    case needsPermission
    /// The user said no; only iOS Settings can change that.
    case denied
    case running
    /// A call or another app took the audio; it comes back when they finish.
    case interrupted
}

/// What the app listens to.
enum AudioInput: String, Sendable {
    case microphone
    /// Made-up sound (hum, a tone, noise and chat messages) with the app's own output mixed back in.
    case demo
}

struct AudioRates: Equatable, Sendable {
    var input: Double
    var output: Double
}

/// A steady tone or a rising sweep on the speakers.
enum ToneSpec: Equatable, Sendable {
    case steady(hz: Double, levelDB: Double)
    case sweep(fromHz: Double, toHz: Double, seconds: Double, levelDB: Double)
}

/// What the analysis made of one block of input.
struct AnalysisUpdate: Sendable {
    /// New spectrogram columns (dB/Hz re a full-scale sine, bins 0...N/2), oldest first.
    var columns: [[Float]] = []
    var binHz: Double = 0
    /// Whether `tone` is a new reading (new columns arrived).
    var toneUpdated = false
    var tone: Tone?
    var peakDBFS: Double = -120
    var holdDBFS: Double = -120
    /// The input reached full scale within the last two seconds.
    var clipping = false
    /// Chat messages decoded in this block (any lane count).
    var messages: [ChatMessage] = []
    /// Frames coming in on (lane count, lane): seconds heard and, once the header has checked, the whole length.
    var chatProgress: [ChatLaneKey: ChatProgress] = [:]
    /// Which chat configuration the messages belong to; older ones are dropped.
    var chatGeneration = 0
    /// Why the chat receiver can't run (the input's sample rate is too low), if it can't.
    var chatProblem: String?
}

enum MicPermission: Sendable {
    case undetermined, denied, granted
}

@MainActor
protocol MicPermissionProviding: AnyObject {
    var current: MicPermission { get }
    func request() async -> Bool
}

/// Something that happened to the audio route; the engine restarts or pauses on it.
enum AudioBackendEvent: Sendable, Equatable {
    case interruptionBegan
    case interruptionEnded
    case routeChanged
}

/// A failure with a plain-English reason.
struct AudioFailure: Error, CustomStringConvertible, LocalizedError {
    var description: String
    init(_ description: String) { self.description = description }
    var errorDescription: String? { description }
}

/// One way of getting input and making output: the microphone and speakers, or demo sound.
@MainActor
protocol AudioBackend: AnyObject {
    var input: AudioInput { get }
    var onEvent: (@MainActor (AudioBackendEvent) -> Void)? { get set }
    /// Starts input and output; input blocks go to `deliver` on any thread. Returns the sample rates.
    func start(deliver: @escaping @Sendable ([Float]) -> Void) async throws -> AudioRates
    func stop()
    /// Plays `clip` (mono, at the output rate) once; `finished` runs when it has played (not when stopped).
    func play(clip: [Float], finished: @escaping @MainActor @Sendable () -> Void) throws
    func stopClip()
    func setTone(_ tone: ToneSpec?)
    /// Demo sound only: the plan its pretend sender uses, on a lane other than `avoidingLane`.
    func setDemoChat(plan: ChatPlan, avoidingLane: Int)
}
