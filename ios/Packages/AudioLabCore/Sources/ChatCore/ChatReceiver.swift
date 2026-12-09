import Foundation

/// A decoded message (chat.py `Message`).
public struct ChatMessage: Sendable, Equatable, Codable {
    public var text: String
    public var lanes: Int
    public var lane: Int
    public var mode: ChatMode
    /// Seconds from the start of what the receiver was fed (fades included).
    public var startS: Double
    public var endS: Double
    /// In-lane SNR in dB (capped at 30, which means "at least 30"); nil if it couldn't be measured.
    public var snrDB: Double?
    /// SNR above the mode's decoding threshold.
    public var spareDB: Double?
    /// The sender's frequency offset as heard (clock offset and movement), Hz.
    public var freqOffsetHz: Double

    public init(text: String, lanes: Int, lane: Int, mode: ChatMode, startS: Double, endS: Double,
                snrDB: Double?, spareDB: Double?, freqOffsetHz: Double) {
        self.text = text
        self.lanes = lanes
        self.lane = lane
        self.mode = mode
        self.startS = startS
        self.endS = endS
        self.snrDB = snrDB
        self.spareDB = spareDB
        self.freqOffsetHz = freqOffsetHz
    }

    /// `snrDB` reached the engine's 30 dB cap: the real SNR, and so `spareDB`, is at least that (chat.py
    /// `snr_capped`; the CLI's `snr_at_least`).
    public var snrCapped: Bool {
        guard let snrDB else { return false }
        return snrDB >= Proto.snrCapDB - 0.05
    }
}

/// A frame coming in on one lane (`ChatReceiver.progress`).
public struct ChatProgress: Sendable, Equatable {
    /// Seconds of it heard so far.
    public var heardS: Double
    /// The whole frame's length in seconds (without the fades), or nil while its header is still coming in.
    public var totalS: Double?

    public init(heardS: Double, totalS: Double?) {
        self.heardS = heardS
        self.totalS = totalS
    }
}

/// A lane of one plan: lane 3 of 4.
public struct ChatLaneKey: Hashable, Comparable, Sendable {
    public var lanes: Int
    public var lane: Int

    public init(lanes: Int, lane: Int) {
        self.lanes = lanes
        self.lane = lane
    }

    public static func < (a: ChatLaneKey, b: ChatLaneKey) -> Bool {
        (a.lanes, a.lane) < (b.lanes, b.lane)
    }
}

/// Streaming decoder for one plan; listens for both modes on every chosen lane.
/// Not thread-safe: the caller serialises every call (for example on one background queue). It is marked
/// `@unchecked Sendable` only so it can be handed to that queue.
public final class ChatReceiver: @unchecked Sendable {
    public let plan: ChatPlan
    public let sampleRate: Double
    public let lanes: [Int]
    private var tOffset = 0.0
    private var fed = 0
    private var pushed = 0
    private(set) var fe: FrontEnd
    private(set) var tracks: [Track] = []
    private let ffts = FFTCache()
    let usable: Bool

    /// `lanes` nil listens to every lane; invalid lanes are left out (an empty choice listens to all). A sample
    /// rate the chat can't use (`plan.checkRate` throws) gives a receiver that never hears anything.
    public init(plan: ChatPlan, sampleRate: Double, lanes: [Int]? = nil) {
        self.plan = plan
        self.sampleRate = sampleRate
        let chosen = Set((lanes ?? Array(1...plan.lanes)).filter { (1...plan.lanes).contains($0) })
        self.lanes = chosen.isEmpty ? Array(1...plan.lanes) : chosen.sorted()
        usable = (try? plan.checkRate(sampleRate)) != nil
        fe = FrontEnd.make(plan: plan, fs: sampleRate, lanes: self.lanes)
        reset()
    }

    private func reset() {
        fe = FrontEnd.make(plan: plan, fs: sampleRate, lanes: lanes)
        tracks = []
        for (li, lane) in lanes.enumerated() {
            for mode in ChatMode.allCases {
                tracks.append(Track(fe: fe, ffts: ffts, plan: plan, li: li, lane: lane, mode: mode))
            }
        }
        pushed = 0
    }

    /// Feed the next block (any size; NaN and infinity count as silence). Returns messages completed by it.
    public func feed(_ block: [Float]) -> [ChatMessage] {
        guard usable else { return [] }
        let x = block.map { $0.isFinite ? Double($0) : 0 }
        fed += x.count
        pushed += x.count
        fe.push(x)
        return run()
    }

    private func run() -> [ChatMessage] {
        let t = fe.tAvail()
        var out: [ChatMessage] = []
        for tr in tracks { out += tr.step(t, tOffset: tOffset) }
        fe.trim(tracks.map { $0.keepFrom() }.min()!)
        return sortedByStart(out)
    }

    /// Decode what is still buffered (padding with silence); listening then carries on afresh.
    public func flush() -> [ChatMessage] {
        guard usable else { return [] }
        var out: [ChatMessage] = []
        let pad = fe.size + fe.m1
        let x = [Double](repeating: 0, count: 4096)
        var done = 0
        let longest = ChatMode.allCases.map { m in
            Double(plan.symbols(ChatPlan.maxBytes, m) + 2) * plan.symbolS(m)
        }.max()!
        let limit = pad + Int(longest * sampleRate)
        while done < limit {
            fe.push(x)
            done += x.count
            out += run()
            let now = Double(pushed + done) / sampleRate
            let busy = tracks.contains { $0.state != .search }
            if !busy && done >= pad && fe.tAvail() >= now - Double(pad + 4096) / sampleRate { break }
        }
        tOffset = Double(fed) / sampleRate
        reset()
        return sortedByStart(out)
    }

    /// Decimated baseband samples held per lane (tests: history is trimmed as listening goes on).
    var heldBaseband: Int { fe.held }

    /// Lanes with a frame under way and whether its header has checked, before the neighbour filter (tests).
    var unfilteredFrames: [(lane: Int, payload: Bool)] {
        tracks.filter(\.busy).map { ($0.lane, $0.state == .payload) }
    }

    /// Lane -> seconds heard of a frame in progress whose header has checked (so its lane is certain).
    public func receiving() -> [Int: Double] {
        progress().compactMapValues { $0.totalS == nil ? nil : $0.heardS }
    }

    /// Lane -> a frame in progress: seconds heard and, once its header has checked, its whole length. Ghosts of a
    /// loud neighbour are left out (`chatProgressAcross`). chat.py `Receiver.progress`.
    public func progress() -> [Int: ChatProgress] {
        var out: [Int: ChatProgress] = [:]
        for (key, p) in chatProgressAcross([self]) { out[key.lane] = p }
        return out
    }
}

/// Two lanes (of one plan or two) whose bands overlap or lie within half the wider lane's width (chat.py `_near`).
func lanesNear(_ a: ChatPlan, _ laneA: Int, _ b: ChatPlan, _ laneB: Int) -> Bool {
    let ba = a.laneBand(laneA), bb = b.laneBand(laneB)
    return max(ba.lowerBound - bb.upperBound, bb.lowerBound - ba.upperBound) <= max(a.laneWidthHz, b.laneWidthHz) / 2
}

/// (lane count, lane) -> a frame in progress (seconds heard; its whole length once its header has checked), over
/// receivers fed the same sound, one per plan say (chat.py `progress_across`).
///
/// A loud message makes nearby bands ring: its own plan's neighbouring lanes and the other plans' lanes over or
/// beside it. A frame whose preamble came in 10 dB (`Proto.ghostDB`) weaker than one in a nearby band (any plan or
/// mode), at the same time (still synchronising, as a slow plan's long preamble may be) or within that frame's
/// span, is left out: its header checksum can pass by chance (its CRC-16 still decides whether a message comes of
/// it). Levels are the preambles' received power, so they compare across plans and modes.
public func chatProgressAcross(_ receivers: [ChatReceiver]) -> [ChatLaneKey: ChatProgress] {
    let tracks = receivers.filter(\.usable).flatMap { rx in rx.tracks.map { (rx: rx, tr: $0) } }
    let ghost = pow(10, Proto.ghostDB / 10)
    var out: [ChatLaneKey: ChatProgress] = [:]
    for (rx, tr) in tracks {
        guard let p = tr.progress(rx.fe.tAvail()) else { continue }
        let start = tr.frameStart
        let weak = ghost * tr.frameLevel
        let near = tracks.filter { $0.tr !== tr && lanesNear(rx.plan, tr.lane, $0.rx.plan, $0.tr.lane) }.map(\.tr)
        let louder = near.contains { $0.state != .search && $0.frameLevel > weak }
            || near.contains { o in
                guard let last = o.last else { return false }
                return last.start - 1 <= start && start <= last.end && last.level > weak
            }
        if louder { continue }
        let key = ChatLaneKey(lanes: rx.plan.lanes, lane: tr.lane)
        if let old = out[key], !(old.totalS == nil && (p.total != nil || p.heard > old.heardS)) { continue }
        out[key] = ChatProgress(heardS: p.heard, totalS: p.total)
    }
    return out
}

extension FrontEnd {
    /// A front end for the plan's lanes; for a rate the chat can't use, one at 48 kHz that is never fed.
    static func make(plan: ChatPlan, fs: Double, lanes: [Int]) -> FrontEnd {
        let centres = lanes.map { plan.centreHz($0) }
        if let fe = try? FrontEnd(plan: plan, fs: fs, centres: centres) { return fe }
        return try! FrontEnd(plan: plan, fs: 48_000, centres: centres)
    }
}

/// Stable sort by start time (Python's sorted(key=start_s)).
func sortedByStart(_ messages: [ChatMessage]) -> [ChatMessage] {
    messages.enumerated().sorted { a, b in
        a.element.startS != b.element.startS ? a.element.startS < b.element.startS : a.offset < b.offset
    }.map(\.element)
}

/// Every message in a whole recording (mono), fed 10 s at a time. `plan` nil tries 2, 4 and 8 lanes.
public func chatDecode(_ samples: [Float], sampleRate: Double, plan: ChatPlan? = nil) -> [ChatMessage] {
    let plans = plan.map { [$0] } ?? ChatPlan.laneCounts.map { try! ChatPlan(lanes: $0) }
    let step = max(1, Int(Proto.decodeBlockS * sampleRate))
    var out: [ChatMessage] = []
    for p in plans {
        let rx = ChatReceiver(plan: p, sampleRate: sampleRate)
        for i in stride(from: 0, to: samples.count, by: step) {
            out += rx.feed(Array(samples[i..<min(samples.count, i + step)]))
        }
        out += rx.flush()
    }
    return sortedByStart(out)
}
