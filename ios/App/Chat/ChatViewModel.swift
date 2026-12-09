import ChatCore
import Foundation
import Observation

/// The secret chat, as on the desktop's Chat page: settings, the message log, the composer, sending on the
/// speakers and decoding what the mic hears (every lane count at once, so a sender on another number of lanes
/// shows as "Lane 3 of 4"). A message of mine is "Heard back" when the mic decodes the same lane count, lane and
/// text within `heardBackSeconds` of the speakers finishing it. While a message comes in, a placeholder bubble
/// shows who is sending and how far it is.
@MainActor
@Observable
final class ChatViewModel {
    static let levelRange: ClosedRange<Double> = -60 ... -10
    static let nearLimit = 8
    static let logLimit = 200
    /// New installs send in Far: on the user's PC Fast at −30 dB wasn't heard back and Far had 5 dB to spare.
    static let defaultMode = ChatMode.far
    /// No analysis result for this long (the input stopped): nothing counts as coming in.
    static let stallSeconds = 1.0
    /// A frame start must last this long before "A message is arriving…" shows.
    static let arrivingSeconds = 0.5
    /// A placeholder whose frame ended waits this long for its message.
    static let goneSeconds = 1.5

    enum SendPhase: Equatable {
        case idle
        case preparing
        case sending(UUID)
    }

    // Settings (saved).
    var lanes: Int {
        didSet { settingsChanged() }
    }
    var myLane: Int {
        didSet { settingsChanged() }
    }
    var mode: ChatMode {
        didSet { settingsChanged() }
    }
    var levelDB: Double {
        didSet { settingsChanged() }
    }
    var listen: Bool {
        didSet { settingsChanged() }
    }
    private(set) var names: ChatLaneNames

    var draft = ""
    private(set) var entries: [ChatEntry] = []
    private(set) var unread = 0
    private(set) var phase: SendPhase = .idle
    /// Messages coming in now: placeholders at the bottom of the log.
    private(set) var incoming: [ChatIncoming] = []
    /// Lanes a frame is being heard on right now (header checked, not my own message's echo).
    private(set) var receivingKeys: [ChatLaneKey] = []
    /// Someone else's message was decoded on this lane count and lane.
    private(set) var clash: ChatLaneKey?
    /// The last thing that went wrong sending (shown under the composer until the next send).
    private(set) var sendError: String?
    /// Why messages can't be heard, from the receiver (a sample rate too low).
    private(set) var receiverProblem: String?
    /// Updated while a message is on air, awaiting its echo or coming in, so countdowns move.
    private(set) var clock = Date()
    /// The Chat tab is on screen (unread messages count only when it isn't).
    var isVisible = false {
        didSet {
            if isVisible {
                unread = 0
            }
        }
    }

    var heardBackSeconds: TimeInterval = 4

    private let engine: AudioEngine
    private let preferences: AudioPreferences
    private let now: @MainActor () -> Date
    @ObservationIgnored private var preparingToken: UUID?
    @ObservationIgnored private var ticker: Task<Void, Never>?
    @ObservationIgnored private var progress: [ChatLaneKey: ChatProgress] = [:]
    @ObservationIgnored private var progressAt: Date?
    @ObservationIgnored private var arrivingSince: Date?

    init(engine: AudioEngine, preferences: AudioPreferences, now: @escaping @MainActor () -> Date = { Date() }) {
        self.engine = engine
        self.preferences = preferences
        self.now = now
        let lanes = preferences.int(AudioPreferences.Key.chatLanes, default: 2, allowed: ChatPlan.laneCounts)
        self.lanes = lanes
        myLane = min(max(preferences.int(AudioPreferences.Key.chatLane, default: 1), 1), lanes)
        mode = ChatMode(rawValue: preferences.string(AudioPreferences.Key.chatMode) ?? "") ?? Self.defaultMode
        levelDB = preferences.double(AudioPreferences.Key.chatLevel, default: ChatPlan.defaultLevelDB,
                                     in: Self.levelRange).rounded()
        listen = preferences.bool(AudioPreferences.Key.chatListen, default: true)
        let saved = preferences.string(AudioPreferences.Key.chatNames).flatMap { $0.data(using: .utf8) }
        names = saved.flatMap { try? JSONDecoder().decode(ChatLaneNames.self, from: $0) } ?? ChatLaneNames()
        engine.observe { [weak self] update in self?.apply(update) }
        engine.configureChat(plan: plan, myLane: myLane, listen: listen)
    }

    // MARK: Settings

    var plan: ChatPlan {
        Self.plan(lanes)
    }

    private static func plan(_ lanes: Int) -> ChatPlan {
        (try? ChatPlan(lanes: lanes)) ?? fallbackPlan
    }

    private static let fallbackPlan: ChatPlan = {
        guard let plan = try? ChatPlan(lanes: 2) else { preconditionFailure("2 lanes is always a valid plan") }
        return plan
    }()

    private func settingsChanged() {
        if myLane > lanes || myLane < 1 {
            myLane = min(max(myLane, 1), lanes)
            return
        }
        let clamped = min(max(levelDB.rounded(), Self.levelRange.lowerBound), Self.levelRange.upperBound)
        if clamped != levelDB {
            levelDB = clamped
            return
        }
        preferences.set(lanes, for: AudioPreferences.Key.chatLanes)
        preferences.set(myLane, for: AudioPreferences.Key.chatLane)
        preferences.set(mode.rawValue, for: AudioPreferences.Key.chatMode)
        preferences.set(levelDB, for: AudioPreferences.Key.chatLevel)
        preferences.set(listen, for: AudioPreferences.Key.chatListen)
        engine.configureChat(plan: plan, myLane: myLane, listen: listen)
        refreshIncoming()
    }

    func laneLabel(lanes: Int, lane: Int) -> String {
        names.label(lanes: lanes, lane: lane)
    }

    /// A sender: the lane's name, "Lane 2", or "Lane 3 of 4" on another number of lanes than mine.
    func sender(lanes: Int, lane: Int) -> String {
        names.name(lanes: lanes, lane: lane) ?? (lanes == self.lanes ? "Lane \(lane)" : "Lane \(lane) of \(lanes)")
    }

    /// "Lane 1" or "Lane 1 · Sam", for the lane picker.
    func lanePickerLabel(_ lane: Int) -> String {
        if let name = names.name(lanes: lanes, lane: lane) {
            return "Lane \(lane) · \(name)"
        }
        return "Lane \(lane)"
    }

    func rename(lanes: Int, lane: Int, to name: String) {
        names.set(name, lanes: lanes, lane: lane)
        if let data = try? JSONEncoder().encode(names) {
            preferences.set(String(decoding: data, as: UTF8.self), for: AudioPreferences.Key.chatNames)
        }
    }

    /// "Lane 1 of 2 · Far · −30 dB".
    var summary: String {
        "\(laneLabel(lanes: lanes, lane: myLane)) of \(lanes) · \(Self.modeName(mode)) · "
            + "\(LiveFormat.db(levelDB)) dB"
    }

    static func modeName(_ mode: ChatMode) -> String {
        mode == .fast ? "Fast" : "Far"
    }

    func modeHelp(_ mode: ChatMode) -> String {
        let plan = plan
        switch mode {
        case .fast:
            return "Fast: \(ChatFormat.letters(bitsPerSecond: plan.bitRate(.fast))); needs a clearer signal."
        case .far:
            return "Far: \(ChatFormat.letters(bitsPerSecond: plan.bitRate(.far))); still decodes a signal "
                + "\(Int(Self.farGain(plan).rounded())) dB weaker, so it reaches further."
        }
    }

    /// How much weaker a signal Far decodes than Fast, in dB.
    private static func farGain(_ plan: ChatPlan) -> Double {
        plan.thresholdDB(.fast) - plan.thresholdDB(.far)
    }

    // MARK: Problems

    /// Why messages can't be heard right now, if they can't.
    var problem: String? {
        switch engine.status {
        case .denied:
            return "Microphone access is off, so messages can't be heard. Turn it on in iOS Settings."
        case .needsPermission:
            return "Allow the microphone (Live tab) to hear messages."
        case .interrupted:
            return "Another app is using the audio. Chat resumes when it finishes."
        case .idle, .running:
            break
        }
        if listen, let receiverProblem {
            return receiverProblem
        }
        if let rates = engine.rates {
            do {
                try plan.checkRate(rates.output)
            } catch {
                return "Can't send: \(error)"
            }
        }
        return nil
    }

    /// Someone else's message came in on my lane count and lane: we'd talk over each other.
    var laneClash: Bool {
        clash == ChatLaneKey(lanes: lanes, lane: myLane)
    }

    // MARK: Composer

    var byteCount: Int { draft.utf8.count }
    var isTooLong: Bool { byteCount > ChatPlan.maxBytes }
    var isNearLimit: Bool { byteCount >= ChatPlan.maxBytes - Self.nearLimit }
    var counterText: String { "\(byteCount)/\(ChatPlan.maxBytes)" }

    /// "4.2 s on air" for the draft, or nil.
    var airtimeText: String? {
        let text = draft
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !isTooLong else { return nil }
        return "\(ChatFormat.duration(plan.seconds(text, mode: mode))) on air"
    }

    var isBusy: Bool { phase != .idle }

    var canSend: Bool {
        !isBusy && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !isTooLong
            && engine.status == .running && engine.rates != nil
    }

    /// The send button's words: "Send", "Preparing…" or "Sending… 3 s".
    var sendLabel: String {
        switch phase {
        case .idle: "Send"
        case .preparing: "Preparing…"
        case .sending: "Sending… \(ChatFormat.left(sendingEntry.map { $0.seconds - engine.clipElapsed(at: clock) } ?? 0))"
        }
    }

    /// 0...1 of the message on air.
    var sendProgress: Double {
        guard let entry = sendingEntry, entry.seconds > 0 else { return 0 }
        return min(max(engine.clipElapsed(at: clock) / entry.seconds, 0), 1)
    }

    private var sendingEntry: ChatEntry? {
        guard case let .sending(id) = phase else { return nil }
        return entries.first { $0.id == id }
    }

    /// Sends the draft on my lane in the chosen mode.
    func send() {
        guard canSend else { return }
        let text = draft
        if start(text: text, lanes: lanes, lane: myLane, mode: mode) {
            draft = ""
        }
    }

    /// "Send again in Far" ("Send again" for a Far message) under a message that wasn't heard back: plays the
    /// same text once more in Far on the same lane; the Mode setting stays as it is.
    func sendAgain(_ entry: ChatEntry) {
        guard entry.mine, entry.state == .notHeardBack, !entry.retried else { return }
        guard !isBusy else {
            sendError = "One message at a time: try again when this one ends."
            return
        }
        if start(text: entry.text, lanes: entry.lanes, lane: entry.lane, mode: .far) {
            update(entry.id) { $0.retried = true }
        }
    }

    /// The words of the "Send again" button under `entry`, or nil when it has none.
    func sendAgainLabel(_ entry: ChatEntry) -> String? {
        guard entry.mine, entry.state == .notHeardBack, !entry.retried else { return nil }
        return entry.mode == .fast ? "Send again in Far" : "Send again"
    }

    /// What "Send again" does (VoiceOver hint).
    func sendAgainHint(_ entry: ChatEntry) -> String {
        guard entry.mode == .fast else { return "Plays it again, in Far." }
        let gain = Int(Self.farGain(Self.plan(entry.lanes)).rounded())
        return "Plays it again in Far: slower, but it decodes a signal about \(gain) dB weaker. "
            + "Your Mode setting stays as it is."
    }

    /// Encodes `text` off the main thread, then plays it. False when sound isn't ready.
    private func start(text: String, lanes: Int, lane: Int, mode: ChatMode) -> Bool {
        guard engine.status == .running, let rate = engine.rates?.output else { return false }
        let plan = Self.plan(lanes)
        let level = levelDB
        do {
            try plan.checkRate(rate)
        } catch {
            sendError = "Couldn't send: \(error)"
            return false
        }
        let token = UUID()
        preparingToken = token
        phase = .preparing
        sendError = nil
        Task {
            let result: Result<[Float], Error> = await Task.detached(priority: .userInitiated) {
                Result { try chatEncode(text, plan: plan, lane: lane, sampleRate: rate, mode: mode, levelDB: level) }
            }.value
            finishPreparing(token: token, text: text, lanes: lanes, lane: lane, mode: mode, rate: rate,
                            result: result)
        }
        return true
    }

    private func finishPreparing(token: UUID, text: String, lanes: Int, lane: Int, mode: ChatMode, rate: Double,
                                 result: Result<[Float], Error>) {
        guard preparingToken == token else { return }
        preparingToken = nil
        do {
            let samples = try result.get()
            try engine.playClip(samples)
            clock = now()
            var entry = ChatEntry(mine: true, text: text, lanes: lanes, lane: lane, at: now(), mode: mode,
                                  state: .sending)
            entry.seconds = Double(samples.count) / rate
            entry.canHear = engine.isListening
            append(entry)
            phase = .sending(entry.id)
            startTicking()
        } catch {
            phase = .idle
            sendError = "Couldn't send: \(error)"
            if draft.isEmpty {
                draft = text
            }
        }
    }

    /// Stops the message being made or on air.
    func cancelSend() {
        switch phase {
        case .idle:
            return
        case .preparing:
            preparingToken = nil
            phase = .idle
        case let .sending(id):
            engine.stopClip()
            update(id) { $0.state = .stopped }
            phase = .idle
        }
    }

    // MARK: Hearing

    func apply(_ update: AnalysisUpdate) {
        guard update.chatGeneration == engine.chatGeneration else { return }
        if update.chatProblem != receiverProblem {
            receiverProblem = update.chatProblem
        }
        progress = update.chatProgress
        progressAt = now()
        for message in update.messages {
            heard(message)
        }
        refreshIncoming()
    }

    private func heard(_ message: ChatMessage) {
        let key = ChatLaneKey(lanes: message.lanes, lane: message.lane)
        incoming.removeAll { $0.key == key }
        if let index = entries.lastIndex(where: {
            $0.mine && ($0.state == .sending || $0.state == .sent) && $0.canHear
                && $0.key == key && $0.text == message.text
        }) {
            entries[index].state = .heardBack
            entries[index].spareDB = message.spareDB
            entries[index].capped = message.snrCapped
            return
        }
        if key == ChatLaneKey(lanes: lanes, lane: myLane) {
            clash = key
        }
        var entry = ChatEntry(mine: false, text: message.text, lanes: message.lanes, lane: message.lane, at: now(),
                              mode: message.mode, state: .received)
        entry.spareDB = message.spareDB
        entry.capped = message.snrCapped
        entry.message = message
        append(entry)
        if !isVisible {
            unread += 1
        }
    }

    /// (lane count, lane) of my messages on air or awaiting their echo: the mic hearing them isn't news.
    private var echoKeys: Set<ChatLaneKey> {
        Set(entries.filter { $0.mine && (phase == .sending($0.id) || ($0.state == .sent && $0.canHear)) }.map(\.key))
    }

    /// The placeholders and the receiving lanes follow the receivers: one placeholder per lane with a frame whose
    /// header has checked (who and how far), or one lane-less "A message is arriving…" before that; none for my
    /// own messages' echoes.
    private func refreshIncoming() {
        let t = now()
        let fresh = listen && progressAt.map { t.timeIntervalSince($0) <= Self.stallSeconds } == true
        let live = fresh ? progress : [:]
        let echo = echoKeys
        let named = live.filter { $0.value.totalS != nil && !echo.contains($0.key) }
        if echo.isEmpty && named.isEmpty && live.values.contains(where: { $0.totalS == nil }) {
            arrivingSince = arrivingSince ?? t
        } else {
            arrivingSince = nil         // (my own message makes neighbouring lanes ring: no guessing then)
        }
        var next: [ChatIncoming] = []
        for var item in incoming {
            guard let key = item.key else { continue }
            if let p = named[key], let total = p.totalS {
                item.heardS = p.heardS
                item.totalS = total
                item.gone = nil
                next.append(item)
            } else {
                let gone = item.gone ?? t
                if t.timeIntervalSince(gone) <= Self.goneSeconds {
                    item.gone = gone
                    next.append(item)
                }
            }
        }
        for (key, p) in named.sorted(by: { $0.key < $1.key }) where !next.contains(where: { $0.key == key }) {
            next.append(ChatIncoming(key: key, heardS: p.heardS, totalS: p.totalS ?? 0))
        }
        if let since = arrivingSince, t.timeIntervalSince(since) >= Self.arrivingSeconds {
            next.append(ChatIncoming(key: nil))
        }
        if next != incoming {
            incoming = next
        }
        let receiving = named.keys.sorted()
        if receiving != receivingKeys {
            receivingKeys = receiving
        }
        if !incoming.isEmpty || arrivingSince != nil {
            startTicking()
        }
    }

    /// "Anna is sending…", "Lane 3 of 4 is sending…" or "A message is arriving…".
    func incomingTitle(_ item: ChatIncoming) -> String {
        guard let key = item.key else { return "A message is arriving…" }
        return "\(sender(lanes: key.lanes, lane: key.lane)) is sending…"
    }

    /// "about 12 s left" or "almost there"; nil before the sender is known.
    func incomingNote(_ item: ChatIncoming) -> String? {
        guard item.key != nil else { return nil }
        let left = item.totalS - item.heardS
        return left >= 1 ? "about \(ChatFormat.left(left)) left" : "almost there"
    }

    /// The longer explanation of a placeholder (VoiceOver hint).
    func incomingDetail(_ item: ChatIncoming) -> String {
        guard let key = item.key else {
            return "Something between 18,000 and 20,000 Hz looks like the start of a message; who sends it shows "
                + "once its first part checks out."
        }
        return "Lane \(key.lane) of \(key.lanes): the message shows here once all of it is in."
    }

    // MARK: States of my messages

    /// The muted line under a message: "14:05 · Heard back · 12 dB to spare" (mine) or "12 dB to spare".
    func status(of entry: ChatEntry) -> String {
        if !entry.mine {
            return ChatFormat.spare(entry.spareDB, atLeast: entry.capped) ?? ""
        }
        return "\(ChatFormat.clock(entry.at)) · \(stateText(entry))"
    }

    func stateText(_ entry: ChatEntry) -> String {
        switch entry.state {
        case .received:
            return ""
        case .sending:
            let left = phase == .sending(entry.id) ? entry.seconds - engine.clipElapsed(at: clock) : 0
            return "Sending… \(ChatFormat.left(left))"
        case .heardBack:
            guard let spare = ChatFormat.spare(entry.spareDB, atLeast: entry.capped) else { return "Heard back" }
            return "Heard back · \(spare.prefix(1).lowercased() + spare.dropFirst())"
        case .notHeardBack:
            return "Not heard back"
        case .stopped:
            return "Stopped"
        case .sent:
            return "Sent"
        }
    }

    /// The longer explanation (VoiceOver hint, long-press).
    func detail(of entry: ChatEntry) -> String {
        let lane = "\(laneLabel(lanes: entry.lanes, lane: entry.lane)) of \(entry.lanes)"
        if !entry.mine {
            var parts = ["\(Self.modeName(entry.mode)) mode"]
            if let snr = entry.message?.snrDB {
                parts.append("\(entry.capped ? "at least " : "")\(Int(snr.rounded())) dB above the noise in its lane")
            }
            if let offset = entry.message?.freqOffsetHz {
                parts.append("clocks \(LiveFormat.signed(Int(offset.rounded()))) Hz apart")
            }
            return "\(lane). How much quieter it could have been and still come through. "
                + parts.joined(separator: "; ") + "."
        }
        let why: String
        switch entry.state {
        case .heardBack: why = "This phone's mic decoded it: the room carried it."
        case .notHeardBack:
            why = "This phone's mic didn't decode it. Far reaches further; louder or closer speakers help too."
        case .sent: why = entry.canHear ? "Played to the end." : "Played to the end. Listening was off, so it wasn't checked."
        case .stopped: why = "Stopped before the end."
        case .sending, .received: why = ""
        }
        return "\(lane), \(Self.modeName(entry.mode)), \(String(format: "%.1f", entry.seconds)) s on air. \(why)"
    }

    /// Moves my messages along (on air -> sent -> heard back / not heard back) and the placeholders.
    func tick() {
        clock = now()
        if case let .sending(id) = phase, engine.clip == nil {
            phase = .idle
            update(id) { entry in
                entry.ended = clock
                if entry.state == .sending {
                    entry.state = .sent
                }
            }
        }
        for index in entries.indices where entries[index].mine && entries[index].state == .sent
            && entries[index].canHear {
            if let ended = entries[index].ended, clock.timeIntervalSince(ended) > heardBackSeconds {
                entries[index].state = .notHeardBack
            }
        }
        refreshIncoming()
    }

    /// Whether anything still needs `tick`.
    var isWaiting: Bool {
        phase != .idle || entries.contains { $0.mine && $0.state == .sent && $0.canHear } || !incoming.isEmpty
            || arrivingSince != nil
    }

    private func startTicking() {
        guard ticker == nil else { return }
        ticker = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(200))
                guard let self else { return }
                self.tick()
                if !self.isWaiting {
                    self.ticker = nil
                    return
                }
            }
        }
    }

    // MARK: Log

    private func append(_ entry: ChatEntry) {
        entries.append(entry)
        if entries.count > Self.logLimit {
            entries.removeFirst(entries.count - Self.logLimit)
        }
    }

    private func update(_ id: UUID, _ change: (inout ChatEntry) -> Void) {
        if let index = entries.firstIndex(where: { $0.id == id }) {
            change(&entries[index])
        }
    }

    /// The "Receiving Anna" / "Receiving Lane 2 and Lane 3 of 4" chip, or nil.
    var receivingText: String? {
        let who = receivingKeys.map { sender(lanes: $0.lanes, lane: $0.lane) }
        guard let last = who.last else { return nil }
        return "Receiving " + (who.count == 1 ? last : who.dropLast().joined(separator: ", ") + " and " + last)
    }
}
