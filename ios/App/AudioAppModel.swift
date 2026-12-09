import Foundation
import Observation

/// The app's screens and the sound service they share.
@MainActor
@Observable
final class AudioAppModel {
    enum Tab: String, Hashable {
        case live, chat, tone, settings
    }

    var tab: Tab = .live {
        didSet { chat.isVisible = tab == .chat }
    }

    let preferences: AudioPreferences
    let engine: AudioEngine
    let live: LiveViewModel
    let chat: ChatViewModel
    let tone: ToneViewModel

    init(engine: AudioEngine, preferences: AudioPreferences) {
        self.preferences = preferences
        self.engine = engine
        live = LiveViewModel(engine: engine, preferences: preferences)
        chat = ChatViewModel(engine: engine, preferences: preferences)
        tone = ToneViewModel(engine: engine, preferences: preferences)
    }

    /// Launch options (UserDefaults arguments, e.g. `-AudioLabSynthetic YES`).
    enum LaunchKey {
        /// Demo sound instead of the microphone, whatever Settings says (UI tests).
        static let synthetic = "AudioLabSynthetic"
        /// Forget saved settings first (UI tests).
        static let reset = "AudioLabReset"
    }
}
