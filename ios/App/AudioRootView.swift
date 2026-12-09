import SwiftUI

/// Four tabs: Live (the picture), Chat, Tone and Settings.
struct AudioRootView: View {
    @Bindable var model: AudioAppModel
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        TabView(selection: $model.tab) {
            LiveView(model: model.live, engine: model.engine, chat: model.chat, tone: model.tone)
                .tabItem { Label("Live", systemImage: "waveform") }
                .tag(AudioAppModel.Tab.live)
            ChatView(model: model.chat, engine: model.engine)
                .tabItem { Label("Chat", systemImage: "bubble.left.and.bubble.right") }
                .tag(AudioAppModel.Tab.chat)
                .badge(model.chat.unread)
            ToneView(model: model.tone, engine: model.engine)
                .tabItem { Label("Tone", systemImage: "tuningfork") }
                .tag(AudioAppModel.Tab.tone)
            SettingsView(live: model.live, engine: model.engine)
                .tabItem { Label("Settings", systemImage: "gearshape") }
                .tag(AudioAppModel.Tab.settings)
        }
        .tint(AudioTheme.accent)
        .task {
            await model.engine.start()
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .active:
                Task { await model.engine.start() }
            case .background:
                model.engine.stop()
            default:
                break
            }
        }
    }
}
