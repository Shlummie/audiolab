import ChatCore
import DSPCore
import Foundation
import Observation

/// The app's one sound service: starts the microphone (or demo sound), runs the analysis off the main thread
/// and hands each result to the screens, and plays chat messages and tones.
@MainActor
@Observable
final class AudioEngine {
    /// The chat message on the speakers.
    struct Clip: Equatable {
        var id: UUID
        var started: Date
        var seconds: Double
    }

    private(set) var status: AudioStatus = .idle
    private(set) var input: AudioInput = .microphone
    private(set) var rates: AudioRates?
    /// Why demo sound is on although the microphone was wanted (it didn't start), shown to the user.
    private(set) var fallbackReason: String?
    private(set) var tone: ToneSpec?
    private(set) var clip: Clip?
    /// Demo sound was chosen (Settings), or forced by the launch (UI tests, the unit-test host).
    private(set) var demoChosen: Bool

    private let preferences: AudioPreferences
    private let permission: MicPermissionProviding
    private let makeMicrophone: @MainActor () -> AudioBackend
    private let makeDemo: @MainActor () -> AudioBackend
    private let forceDemo: Bool
    private let now: @MainActor () -> Date
    @ObservationIgnored private var backend: AudioBackend?
    @ObservationIgnored private var analysis: AudioAnalysis?
    @ObservationIgnored private var observers: [UUID: @MainActor (AnalysisUpdate) -> Void] = [:]
    @ObservationIgnored private var chat: (plan: ChatPlan, myLane: Int, listen: Bool)?
    @ObservationIgnored private(set) var chatGeneration = 0
    @ObservationIgnored private var starting = false

    init(preferences: AudioPreferences,
         permission: MicPermissionProviding,
         forceDemo: Bool = false,
         makeMicrophone: @escaping @MainActor () -> AudioBackend,
         makeDemo: @escaping @MainActor () -> AudioBackend,
         now: @escaping @MainActor () -> Date = { Date() }) {
        self.preferences = preferences
        self.permission = permission
        self.forceDemo = forceDemo
        self.makeMicrophone = makeMicrophone
        self.makeDemo = makeDemo
        self.now = now
        demoChosen = forceDemo || preferences.demoSound
        analysis = AudioAnalysis(deliver: { [weak self] update in self?.receive(update) })
    }

    // MARK: Starting and stopping

    /// Starts sound if it isn't running: demo sound when chosen, else the microphone once allowed.
    func start() async {
        guard backend == nil, !starting else { return }
        starting = true
        defer { starting = false }
        if demoChosen {
            try? await run(makeDemo())
            return
        }
        switch permission.current {
        case .undetermined:
            status = .needsPermission
        case .denied:
            status = .denied
        case .granted:
            await startMicrophone()
        }
    }

    /// Asks for the microphone (the system prompt), then starts it unless demo sound is chosen.
    func requestMicrophone() async {
        let allowed = await permission.request()
        guard allowed else {
            if !demoChosen {
                status = .denied
            }
            return
        }
        guard !demoChosen, backend == nil, !starting else { return }
        starting = true
        defer { starting = false }
        await startMicrophone()
    }

    /// Stops input and output (the app went to the background).
    func stop() {
        backend?.stop()
        backend = nil
        analysis?.clear()
        rates = nil
        clip = nil
        if status == .running || status == .interrupted {
            status = .idle
        }
    }

    /// Demo sound on or off (Settings); restarts the input.
    func setDemoSound(_ on: Bool) async {
        preferences.demoSound = on
        let wanted = forceDemo || on
        guard wanted != demoChosen || backend == nil else { return }
        demoChosen = wanted
        fallbackReason = nil
        stop()
        status = .idle
        await start()
    }

    private func startMicrophone() async {
        do {
            try await run(makeMicrophone())
            fallbackReason = nil
        } catch {
            fallbackReason = "The microphone didn't start (\(error.localizedDescription)), so this is demo sound."
            try? await run(makeDemo())
        }
    }

    private func run(_ backend: AudioBackend) async throws {
        guard let analysis else { return }
        backend.onEvent = { [weak self] event in self?.handle(event) }
        let rates = try await backend.start(deliver: { block in analysis.ingest(block) })
        analysis.reset(sampleRate: rates.input)
        self.backend = backend
        self.rates = rates
        input = backend.input
        status = .running
        applyChat()
        if let tone {
            backend.setTone(tone)
        }
    }

    private func handle(_ event: AudioBackendEvent) {
        switch event {
        case .interruptionBegan:
            clip = nil
            status = .interrupted
        case .interruptionEnded, .routeChanged:
            Task { await restart() }
        }
    }

    /// Starts the same input again (after an interruption or a route change picks a new mic or rate).
    func restart() async {
        guard backend != nil || status == .interrupted else { return }
        stop()
        status = .idle
        await start()
    }

    // MARK: Results

    /// Calls `handler` with every analysis result, on the main actor. Returns a token for `removeObserver`.
    @discardableResult
    func observe(_ handler: @escaping @MainActor (AnalysisUpdate) -> Void) -> UUID {
        let id = UUID()
        observers[id] = handler
        return id
    }

    func removeObserver(_ id: UUID) {
        observers[id] = nil
    }

    /// Hands a result to the screens (the analysis queue calls this; tests may too).
    func receive(_ update: AnalysisUpdate) {
        guard backend != nil else { return }
        for handler in observers.values {
            handler(update)
        }
    }

    /// Waits until queued input has been analysed and delivered (tests).
    func drainAnalysis() async {
        analysis?.drain()
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            DispatchQueue.main.async { done.resume() }
        }
    }

    // MARK: Chat

    /// The chat settings: decode every lane count when `listen`, and (demo sound) have the pretend sender use
    /// `plan` on a lane other than `myLane`. Only turning listening on or off starts a new generation (frames under
    /// way are dropped then); the lanes, my lane and the mode don't touch the receivers.
    func configureChat(plan: ChatPlan, myLane: Int, listen: Bool) {
        let listenChanged = chat?.listen != listen
        chat = (plan, myLane, listen)
        if listenChanged {
            chatGeneration += 1
            analysis?.setChat(listening: listen, generation: chatGeneration)
        }
        backend?.setDemoChat(plan: plan, avoidingLane: myLane)
    }

    /// Whether messages are being decoded now (every lane count is, while listening).
    var isListening: Bool {
        guard let chat else { return false }
        return chat.listen && status == .running
    }

    private func applyChat() {
        guard let chat else { return }
        analysis?.setChat(listening: chat.listen, generation: chatGeneration)
        backend?.setDemoChat(plan: chat.plan, avoidingLane: chat.myLane)
    }

    /// Plays a chat message (mono samples at `rates.output`).
    @discardableResult
    func playClip(_ samples: [Float]) throws -> UUID {
        guard let backend, let rates, status == .running else {
            throw AudioFailure("Sound isn't running.")
        }
        stopClip()
        let id = UUID()
        try backend.play(clip: samples, finished: { [weak self] in self?.clipFinished(id) })
        clip = Clip(id: id, started: now(), seconds: Double(samples.count) / rates.output)
        return id
    }

    func stopClip() {
        guard clip != nil else { return }
        backend?.stopClip()
        clip = nil
    }

    /// Seconds of the current clip played by `date` (default now).
    func clipElapsed(at date: Date? = nil) -> Double {
        guard let clip else { return 0 }
        return min(clip.seconds, max(0, (date ?? now()).timeIntervalSince(clip.started)))
    }

    private func clipFinished(_ id: UUID) {
        if clip?.id == id {
            clip = nil
        }
    }

    // MARK: Tone

    func setTone(_ spec: ToneSpec?) {
        tone = spec
        backend?.setTone(spec)
    }
}
