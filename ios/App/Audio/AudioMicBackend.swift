import AVFoundation
import ChatCore
import DSPCore
import Foundation

/// The microphone permission, from iOS.
@MainActor
final class AudioMicPermission: MicPermissionProviding {
    var current: MicPermission {
        switch AVAudioApplication.shared.recordPermission {
        case .granted: .granted
        case .denied: .denied
        default: .undetermined
        }
    }

    func request() async -> Bool {
        await AVAudioApplication.requestRecordPermission()
    }
}

/// The real microphone and speakers through AVAudioEngine.
///
/// The session is `.playAndRecord` in `.measurement` mode: no voice processing, automatic gain or noise
/// suppression, which would filter out the chat's 18-20 kHz band and bend the picture. `.defaultToSpeaker` sends
/// sound to the loudspeaker rather than the earpiece. 48 kHz is asked for; the input's actual rate is used.
@MainActor
final class AudioMicBackend: AudioBackend {
    let input = AudioInput.microphone
    var onEvent: (@MainActor (AudioBackendEvent) -> Void)?

    private var engine: AVAudioEngine?
    private var clipPlayer: AVAudioPlayerNode?
    private var monoFormat: AVAudioFormat?
    private var toneFeeder: AudioMicToneFeeder?
    private var clipToken = 0
    private var observers: [NSObjectProtocol] = []

    func start(deliver: @escaping @Sendable ([Float]) -> Void) async throws -> AudioRates {
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker])
            try? session.setPreferredSampleRate(48_000)
            try? session.setPreferredIOBufferDuration(0.02)
            try session.setActive(true)
        } catch {
            throw AudioFailure("the audio session didn't start: \(error.localizedDescription)")
        }
        guard session.isInputAvailable else {
            throw AudioFailure("no microphone is available")
        }
        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let inFormat = inputNode.outputFormat(forBus: 0)
        guard inFormat.sampleRate > 0, inFormat.channelCount > 0 else {
            throw AudioFailure("the microphone has no usable format")
        }
        inputNode.installTap(onBus: 0, bufferSize: 4096, format: inFormat, block: Self.makeTap(deliver))

        let outRate = engine.outputNode.outputFormat(forBus: 0).sampleRate > 0
            ? engine.outputNode.outputFormat(forBus: 0).sampleRate : session.sampleRate
        guard let mono = AVAudioFormat(standardFormatWithSampleRate: outRate, channels: 1) else {
            inputNode.removeTap(onBus: 0)
            throw AudioFailure("the speakers have no usable format")
        }
        let clipPlayer = AVAudioPlayerNode()
        let tonePlayer = AVAudioPlayerNode()
        engine.attach(clipPlayer)
        engine.attach(tonePlayer)
        engine.connect(clipPlayer, to: engine.mainMixerNode, format: mono)
        engine.connect(tonePlayer, to: engine.mainMixerNode, format: mono)
        engine.prepare()
        do {
            try engine.start()
        } catch {
            inputNode.removeTap(onBus: 0)
            throw AudioFailure("the audio engine didn't start: \(error.localizedDescription)")
        }
        clipPlayer.play()
        self.engine = engine
        self.clipPlayer = clipPlayer
        monoFormat = mono
        toneFeeder = AudioMicToneFeeder(player: tonePlayer, format: mono)
        observe(session: session, engine: engine)
        return AudioRates(input: inFormat.sampleRate, output: outRate)
    }

    func stop() {
        for observer in observers {
            NotificationCenter.default.removeObserver(observer)
        }
        observers = []
        toneFeeder?.set(nil)
        toneFeeder = nil
        clipToken += 1
        if let engine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        engine = nil
        clipPlayer = nil
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    func play(clip: [Float], finished: @escaping @MainActor @Sendable () -> Void) throws {
        guard let clipPlayer, let monoFormat, !clip.isEmpty,
              let buffer = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: AVAudioFrameCount(clip.count)),
              let channel = buffer.floatChannelData?[0] else {
            throw AudioFailure("the speakers aren't ready")
        }
        buffer.frameLength = AVAudioFrameCount(clip.count)
        clip.withUnsafeBufferPointer { source in
            if let base = source.baseAddress {
                channel.update(from: base, count: clip.count)
            }
        }
        clipToken += 1
        let done = Self.makeCompletion(owner: self, token: clipToken, finished: finished)
        clipPlayer.scheduleBuffer(buffer, at: nil, options: .interrupts, completionCallbackType: .dataPlayedBack,
                                  completionHandler: done)
        if !clipPlayer.isPlaying {
            clipPlayer.play()
        }
    }

    func stopClip() {
        clipToken += 1
        clipPlayer?.stop()
        clipPlayer?.play()
    }

    func setTone(_ tone: ToneSpec?) {
        toneFeeder?.set(tone)
    }

    func setDemoChat(plan: ChatPlan, avoidingLane: Int) {}

    fileprivate func clipDone(token: Int, finished: @MainActor @Sendable () -> Void) {
        if token == clipToken {
            finished()
        }
    }

    // MARK: Closures for audio threads (made outside the main actor, so they don't assert it)

    private nonisolated static func makeTap(_ deliver: @escaping @Sendable ([Float]) -> Void) -> AVAudioNodeTapBlock {
        { buffer, _ in
            guard let data = buffer.floatChannelData, buffer.frameLength > 0 else { return }
            deliver(Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength))))
        }
    }

    private nonisolated static func makeCompletion(owner: AudioMicBackend, token: Int,
                                                   finished: @escaping @MainActor @Sendable () -> Void)
        -> AVAudioPlayerNodeCompletionHandler {
        { _ in
            Task { @MainActor in owner.clipDone(token: token, finished: finished) }
        }
    }

    // MARK: Interruptions and route changes

    private func observe(session: AVAudioSession, engine: AVAudioEngine) {
        let center = NotificationCenter.default
        observers.append(center.addObserver(forName: AVAudioSession.interruptionNotification, object: session,
                                            queue: .main) { [weak self] note in
            let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            let began = raw.flatMap(AVAudioSession.InterruptionType.init(rawValue:)) == .began
            MainActor.assumeIsolated {
                self?.onEvent?(began ? .interruptionBegan : .interruptionEnded)
            }
        })
        observers.append(center.addObserver(forName: AVAudioSession.routeChangeNotification, object: session,
                                            queue: .main) { [weak self] note in
            let raw = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            let reason = raw.flatMap(AVAudioSession.RouteChangeReason.init(rawValue:))
            guard reason == .newDeviceAvailable || reason == .oldDeviceUnavailable else { return }
            MainActor.assumeIsolated {
                self?.onEvent?(.routeChanged)
            }
        })
        observers.append(center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine,
                                            queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.onEvent?(.routeChanged)
            }
        })
        observers.append(center.addObserver(forName: AVAudioSession.mediaServicesWereResetNotification,
                                            object: session, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.onEvent?(.routeChanged)
            }
        })
    }
}

/// Keeps a few short tone buffers queued on a player node, made by ToneSynth as they're needed, so a tone plays
/// on and on and a change of pitch or level is heard within about 0.3 s.
final class AudioMicToneFeeder: @unchecked Sendable {
    static let chunkSeconds = 0.1
    static let chunksAhead = 3

    private let lock = NSLock()
    private let player: AVAudioPlayerNode
    private let format: AVAudioFormat
    // Guarded by `lock`.
    private var synth: ToneSynth
    private var spec: ToneSpec?
    private var generation = 0
    private var queued = 0
    /// Frames of fade-in still to apply (the desktop's tone player fades in and out over 30 ms).
    private var fadeInLeft = 0
    private let fadeQueue = DispatchQueue(label: "com.shlummie.audiolab.tonefade")

    init(player: AVAudioPlayerNode, format: AVAudioFormat) {
        self.player = player
        self.format = format
        synth = ToneSynth(sampleRate: format.sampleRate)
    }

    private var fadeFrames: Int { Int(format.sampleRate * 0.03) }

    func set(_ spec: ToneSpec?) {
        lock.lock()
        let wasPlaying = self.spec != nil
        self.spec = spec
        generation += spec == nil ? 1 : 0
        if spec == nil {
            queued = 0
        } else if !wasPlaying {
            fadeInLeft = fadeFrames
        }
        let stopping = generation
        lock.unlock()
        if spec == nil {
            if wasPlaying {
                fadeOutThenStop(generation: stopping)
            }
        } else {
            if !wasPlaying {
                player.volume = 1
                player.play()
            }
            refill()
        }
    }

    /// Turns the player down over about 30 ms, then stops it (unless a new tone started meanwhile).
    private func fadeOutThenStop(generation: Int) {
        fadeQueue.async { [self] in
            for step in 1...6 {
                player.volume = Float(6 - step) / 6
                Thread.sleep(forTimeInterval: 0.005)
            }
            lock.lock()
            let stillStopped = spec == nil && generation == self.generation
            lock.unlock()
            if stillStopped {
                player.stop()
            }
            player.volume = 1
        }
    }

    private func refill() {
        lock.lock()
        defer { lock.unlock() }
        guard let spec else { return }
        let frames = Int(format.sampleRate * Self.chunkSeconds)
        while queued < Self.chunksAhead {
            var samples: [Float]
            switch spec {
            case let .steady(hz, levelDB):
                samples = synth.steady(hz: hz, levelDB: levelDB, frames: frames)
            case let .sweep(fromHz, toHz, seconds, levelDB):
                samples = synth.sweep(from: fromHz, to: toHz, seconds: seconds, levelDB: levelDB, frames: frames)
            }
            if fadeInLeft > 0 {
                let total = Float(fadeFrames)
                for i in 0..<min(fadeInLeft, samples.count) {
                    let done = Float(fadeFrames - fadeInLeft + i) / total
                    samples[i] *= 0.5 - 0.5 * cos(.pi * done)
                }
                fadeInLeft = max(0, fadeInLeft - samples.count)
            }
            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)),
                  let channel = buffer.floatChannelData?[0] else { return }
            buffer.frameLength = AVAudioFrameCount(samples.count)
            samples.withUnsafeBufferPointer { source in
                if let base = source.baseAddress {
                    channel.update(from: base, count: samples.count)
                }
            }
            queued += 1
            player.scheduleBuffer(buffer, at: nil, options: [], completionCallbackType: .dataConsumed,
                                  completionHandler: Self.makeCompletion(feeder: self, generation: generation))
        }
    }

    private func consumed(generation: Int) {
        lock.lock()
        let current = generation == self.generation
        if current {
            queued = max(0, queued - 1)
        }
        lock.unlock()
        if current {
            refill()
        }
    }

    private static func makeCompletion(feeder: AudioMicToneFeeder, generation: Int)
        -> AVAudioPlayerNodeCompletionHandler {
        { _ in feeder.consumed(generation: generation) }
    }
}
