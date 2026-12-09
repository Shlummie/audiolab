import ChatCore
import DSPCore
import Foundation

/// Demo sound: an input made up on the phone (mains hum, a steady tone, quiet noise and, every so often, a chat
/// message from another lane) with everything the app plays mixed back in, so every screen works without a mic
/// or speakers: the simulator, UI tests, or Settings > Demo sound. Nothing reaches the speakers.
@MainActor
final class AudioDemoBackend: AudioBackend {
    let input = AudioInput.demo
    var onEvent: (@MainActor (AudioBackendEvent) -> Void)?
    private let generator: AudioDemoGenerator

    init(sampleRate: Double = 48_000, firstMessageAfter: Double = 3, messageEvery: Double = 25) {
        generator = AudioDemoGenerator(sampleRate: sampleRate, firstMessageAfter: firstMessageAfter,
                                       messageEvery: messageEvery)
    }

    func start(deliver: @escaping @Sendable ([Float]) -> Void) async throws -> AudioRates {
        generator.start(deliver: deliver)
        return AudioRates(input: generator.rate, output: generator.rate)
    }

    func stop() {
        generator.stop()
    }

    func play(clip: [Float], finished: @escaping @MainActor @Sendable () -> Void) throws {
        generator.play(clip, finished: finished)
    }

    func stopClip() {
        generator.stopClip()
    }

    func setTone(_ tone: ToneSpec?) {
        generator.setTone(tone)
    }

    func setDemoChat(plan: ChatPlan, avoidingLane: Int) {
        generator.setChat(plan: plan, avoidingLane: avoidingLane)
    }
}

/// Makes the demo input in real time on its own queue (20 blocks a second).
final class AudioDemoGenerator: @unchecked Sendable {
    /// What the pretend sender says, in turn.
    static let texts = ["Hello from the PC", "Can you hear me?", "The room is quiet tonight"]
    /// The mode of each: the first is Fast (it arrives quickly); the others are Far, so they stay on their way long
    /// enough to watch them come in.
    static let modes: [ChatMode] = [.fast, .far, .far]
    /// The room between "speaker" and "mic": the app's own sound comes back this much quieter.
    static let loopbackGain: Float = 0.5

    let rate: Double
    private let firstMessageAfter: Double
    private let messageEvery: Double
    private let queue = DispatchQueue(label: "com.shlummie.audiolab.demo", qos: .userInitiated)

    // Touched only on `queue`.
    private var timer: DispatchSourceTimer?
    private var deliver: (@Sendable ([Float]) -> Void)?
    private var startNanos: UInt64 = 0
    private var produced = 0
    private var clip: [Float] = []
    private var clipAt = 0
    private var clipFinished: (@MainActor @Sendable () -> Void)?
    private var tone: ToneSpec?
    private var synth: ToneSynth
    private var plan: ChatPlan?
    private var otherLane = 2
    private var incoming: [Float] = []
    private var incomingAt = 0
    private var nextMessageAt = 0
    private var messagesSent = 0
    private var noiseState: UInt64 = 0x9E37_79B9_7F4A_7C15

    init(sampleRate: Double, firstMessageAfter: Double, messageEvery: Double) {
        rate = sampleRate
        self.firstMessageAfter = firstMessageAfter
        self.messageEvery = messageEvery
        synth = ToneSynth(sampleRate: sampleRate)
    }

    func start(deliver: @escaping @Sendable ([Float]) -> Void) {
        queue.async { [self] in
            stopTimer()
            self.deliver = deliver
            startNanos = DispatchTime.now().uptimeNanoseconds
            produced = 0
            incoming = []
            nextMessageAt = Int(firstMessageAfter * rate)
            let timer = DispatchSource.makeTimerSource(queue: queue)
            timer.schedule(deadline: .now() + .milliseconds(50), repeating: .milliseconds(50))
            timer.setEventHandler { [weak self] in self?.tick() }
            self.timer = timer
            timer.resume()
        }
    }

    func stop() {
        queue.async { [self] in
            stopTimer()
            deliver = nil
            clip = []
            clipFinished = nil
        }
    }

    func play(_ samples: [Float], finished: @escaping @MainActor @Sendable () -> Void) {
        queue.async { [self] in
            clip = samples
            clipAt = 0
            clipFinished = finished
        }
    }

    func stopClip() {
        queue.async { [self] in
            clip = []
            clipFinished = nil
        }
    }

    func setTone(_ tone: ToneSpec?) {
        queue.async { [self] in self.tone = tone }
    }

    func setChat(plan: ChatPlan, avoidingLane: Int) {
        queue.async { [self] in
            self.plan = plan
            otherLane = avoidingLane == 1 ? min(2, plan.lanes) : 1
        }
    }

    private func stopTimer() {
        timer?.cancel()
        timer = nil
    }

    private func tick() {
        guard let deliver else { return }
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds &- startNanos) / 1e9
        let n = min(Int(elapsed * rate) - produced, Int(rate / 2))
        guard n > 0 else { return }
        var block = scene(frames: n)
        mixIncoming(into: &block)
        mixOwnSound(into: &block)
        produced += n
        deliver(block)
    }

    /// The room: 60 Hz mains hum with two harmonics, a steady A4 and quiet white noise.
    private func scene(frames n: Int) -> [Float] {
        var block = [Float](repeating: 0, count: n)
        let lines: [(hz: Double, amp: Double)] = [(60, 0.004), (120, 0.002), (180, 0.001), (440, 0.006)]
        for i in 0..<n {
            let t = Double(produced + i) / rate
            var x = 0.0
            for line in lines {
                x += line.amp * sin(2 * .pi * line.hz * t)
            }
            block[i] = Float(x) + noise() * 0.0003
        }
        return block
    }

    private func mixIncoming(into block: inout [Float]) {
        if incoming.isEmpty, let plan, produced >= nextMessageAt {
            let turn = messagesSent % Self.texts.count
            messagesSent += 1
            incoming = (try? chatEncode(Self.texts[turn], plan: plan, lane: otherLane, sampleRate: rate,
                                        mode: Self.modes[turn], levelDB: ChatPlan.defaultLevelDB)) ?? []
            incomingAt = 0
            nextMessageAt = produced + incoming.count + Int(messageEvery * rate)
        }
        guard !incoming.isEmpty else { return }
        let count = min(block.count, incoming.count - incomingAt)
        for i in 0..<count {
            block[i] += incoming[incomingAt + i]
        }
        incomingAt += count
        if incomingAt >= incoming.count {
            incoming = []
        }
    }

    private func mixOwnSound(into block: inout [Float]) {
        if !clip.isEmpty {
            let count = min(block.count, clip.count - clipAt)
            for i in 0..<count {
                block[i] += clip[clipAt + i] * Self.loopbackGain
            }
            clipAt += count
            if clipAt >= clip.count {
                clip = []
                if let finished = clipFinished {
                    clipFinished = nil
                    Task { @MainActor in finished() }
                }
            }
        }
        if let tone {
            let samples: [Float]
            switch tone {
            case let .steady(hz, levelDB):
                samples = synth.steady(hz: hz, levelDB: levelDB, frames: block.count)
            case let .sweep(fromHz, toHz, seconds, levelDB):
                samples = synth.sweep(from: fromHz, to: toHz, seconds: seconds, levelDB: levelDB, frames: block.count)
            }
            for i in 0..<min(block.count, samples.count) {
                block[i] += samples[i] * Self.loopbackGain
            }
        }
    }

    /// Uniform noise in -1...1 (xorshift; the same every run).
    private func noise() -> Float {
        noiseState ^= noiseState << 13
        noiseState ^= noiseState >> 7
        noiseState ^= noiseState << 17
        return Float(Double(noiseState >> 11) / Double(1 << 53) * 2 - 1)
    }
}
