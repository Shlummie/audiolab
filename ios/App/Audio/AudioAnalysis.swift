import ChatCore
import DSPCore
import Foundation

/// Everything the screens show about the input, worked out on one background queue: spectrogram columns, the
/// strongest tone, the level meter and the chat receivers (one per lane count, so messages on 2, 4 and 8 lanes
/// all decode). Blocks arrive from the input on any thread; each processed block goes to `deliver` on the main
/// actor, in order.
final class AudioAnalysis: @unchecked Sendable {
    /// Columns averaged for the tone readout (about 0.1 s at 48 kHz), so it doesn't flicker.
    static let toneColumns = 4

    private let queue = DispatchQueue(label: "com.shlummie.audiolab.analysis", qos: .userInitiated)
    private let deliver: @MainActor @Sendable (AnalysisUpdate) -> Void

    // Touched only on `queue`.
    private var rate: Double = 0
    private var analyzer: SpectrumAnalyzer?
    private var meter = LevelMeter()
    private var recent: [[Float]] = []
    private var listening = false
    private var receivers: [ChatReceiver] = []
    private var chatGeneration = 0
    private var chatProblem: String?

    init(deliver: @escaping @MainActor @Sendable (AnalysisUpdate) -> Void) {
        self.deliver = deliver
    }

    /// A new input (or a new sample rate): fresh analysers. Blocks queued before this are dropped.
    func reset(sampleRate: Double) {
        queue.async { [self] in
            rate = sampleRate
            analyzer = sampleRate > 0 ? SpectrumAnalyzer(sampleRate: sampleRate) : nil
            meter = LevelMeter(sampleRate: sampleRate > 0 ? sampleRate : 48_000)
            recent = []
            rebuildReceiver()
        }
    }

    /// Stops analysing until the next `reset`.
    func clear() {
        queue.async { [self] in
            rate = 0
            analyzer = nil
            receivers = []
            recent = []
        }
    }

    /// Decode chat (every lane count) or not; messages carry `generation`.
    func setChat(listening: Bool, generation: Int) {
        queue.async { [self] in
            self.listening = listening
            chatGeneration = generation
            rebuildReceiver()
        }
    }

    func ingest(_ block: [Float]) {
        queue.async { [self] in process(block) }
    }

    /// Waits until everything queued so far has been processed (tests).
    func drain() {
        queue.sync {}
    }

    private func rebuildReceiver() {
        receivers = []
        chatProblem = nil
        guard listening, rate > 0 else { return }
        do {
            let plans = try ChatPlan.laneCounts.map { try ChatPlan(lanes: $0) }
            try plans.first?.checkRate(rate)
            receivers = plans.map { ChatReceiver(plan: $0, sampleRate: rate) }
        } catch {
            chatProblem = String(describing: error)
        }
    }

    private func process(_ block: [Float]) {
        guard analyzer != nil, !block.isEmpty else { return }
        var update = AnalysisUpdate()
        update.columns = analyzer?.push(block) ?? []
        update.binHz = analyzer?.binHz ?? 0
        meter.push(block)
        update.peakDBFS = meter.peakDBFS
        update.holdDBFS = meter.holdDBFS
        update.clipping = meter.clipping
        if !update.columns.isEmpty {
            recent.append(contentsOf: update.columns)
            if recent.count > Self.toneColumns {
                recent.removeFirst(recent.count - Self.toneColumns)
            }
            update.toneUpdated = true
            update.tone = ToneFinder.strongest(Self.average(recent), binHz: update.binHz)
        }
        for receiver in receivers {
            update.messages += receiver.feed(block)
        }
        // across the three receivers: a loud message's ghosts on other lane counts are left out too
        update.chatProgress = chatProgressAcross(receivers)
        if receivers.count > 1 {
            update.messages.sort { $0.startS < $1.startS }
        }
        update.chatGeneration = chatGeneration
        update.chatProblem = chatProblem
        let deliver = self.deliver
        let result = update
        DispatchQueue.main.async {
            MainActor.assumeIsolated { deliver(result) }
        }
    }

    /// The power average of dB columns, in dB.
    static func average(_ columns: [[Float]]) -> [Float] {
        guard let first = columns.first else { return [] }
        if columns.count == 1 { return first }
        var sum = [Double](repeating: 0, count: first.count)
        for column in columns where column.count == first.count {
            for i in column.indices {
                sum[i] += pow(10, Double(column[i]) / 10)
            }
        }
        let n = Double(columns.count)
        return sum.map { Float(10 * log10(max($0 / n, 1e-30))) }
    }
}
