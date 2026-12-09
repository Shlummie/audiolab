import Foundation
import SwiftUI
import UIKit

/// Settings: the input (microphone or demo sound), the picture's pitch scale and range, and about.
struct SettingsView: View {
    @Bindable var live: LiveViewModel
    let engine: AudioEngine
    @Environment(\.openURL) private var openURL

    var body: some View {
        NavigationStack {
            Form {
                inputSection
                pictureSection
                aboutSection
            }
            .audioFormStyle()
            .navigationTitle("Settings")
        }
        .accessibilityIdentifier("screen.settings")
    }

    private var demoBinding: Binding<Bool> {
        Binding(get: { engine.demoChosen }, set: { on in Task { await engine.setDemoSound(on) } })
    }

    private var inputSection: some View {
        Section {
            LabeledContent("Listening to") {
                Text(SettingsText.input(engine))
                    .multilineTextAlignment(.trailing)
            }
            .accessibilityIdentifier("settings.input")
            if let rates = engine.rates {
                LabeledContent("Sample rate") {
                    Text("\(LiveFormat.grouped(Int(rates.input.rounded()))) Hz").monospacedDigit()
                }
            }
            Toggle("Demo sound", isOn: demoBinding)
                .accessibilityIdentifier("settings.demo")
            switch engine.status {
            case .needsPermission:
                Button("Allow microphone") {
                    Task { await engine.requestMicrophone() }
                }
            case .denied:
                Button("Open iOS Settings") {
                    if let url = URL(string: UIApplication.openSettingsURLString) {
                        openURL(url)
                    }
                }
            default:
                EmptyView()
            }
        } header: {
            Text("Input")
        } footer: {
            Text("Demo sound makes up the input on the phone (mains hum, a tone, quiet noise and a chat message now "
                 + "and then) and hears back what the app plays. Nothing reaches the speaker.")
        }
    }

    private var pictureSection: some View {
        Section {
            Picker("Pitch spacing", selection: $live.spacing) {
                ForEach(LiveSpacing.allCases) { spacing in
                    Text(spacing.title).tag(spacing)
                }
            }
            .pickerStyle(.segmented)
            .accessibilityIdentifier("settings.spacing")
            Picker("Lowest pitch", selection: $live.lowHz) {
                ForEach(LiveViewModel.lowChoices, id: \.self) { hz in
                    Text(LiveFormat.hz(hz)).tag(hz)
                }
            }
            Picker("Highest pitch", selection: $live.highHz) {
                ForEach(LiveViewModel.highChoices, id: \.self) { hz in
                    Text(LiveFormat.hz(hz)).tag(hz)
                }
            }
        } header: {
            Text("Picture")
        } footer: {
            Text("Mel spaces pitches like hearing does, Log gives every octave the same room, Even spaces them "
                 + "evenly. Colours are Friture's, from −140 to 0 dB/Hz.")
        }
    }

    private var aboutSection: some View {
        Section {
            LabeledContent("Version", value: SettingsText.version)
            LabeledContent("Chat", value: "Protocol v1, 18,000–20,000 Hz")
        } header: {
            Text("About")
        } footer: {
            Text("Chat messages interoperate with Audio Lab on the PC: pick the same number of lanes on both.")
        }
    }
}

enum SettingsText {
    @MainActor
    static func input(_ engine: AudioEngine) -> String {
        switch engine.status {
        case .needsPermission: return "Microphone (not allowed yet)"
        case .denied: return "Nothing (microphone off)"
        case .interrupted: return "Paused by another app"
        case .idle: return "Starting…"
        case .running: return engine.input == .demo ? "Demo sound" : "Microphone"
        }
    }

    static var version: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "?"
        let build = info?["CFBundleVersion"] as? String ?? "?"
        return "\(version) (\(build))"
    }
}
