import SwiftUI
import UIKit

/// Tone: a steady tone or a rising sweep on the speaker, with Play / Stop as the one main action.
struct ToneView: View {
    @Bindable var model: ToneViewModel
    let engine: AudioEngine

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("Kind", selection: $model.mode) {
                        ForEach(ToneViewModel.Mode.allCases) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .accessibilityIdentifier("tone.mode")
                } footer: {
                    Text(model.mode == .steady ? "One pitch, on and on."
                         : "A pitch that rises from low to high, then starts over.")
                }

                if model.mode == .steady {
                    Section {
                        ToneFrequencyRow(title: "Frequency", hz: $model.frequency, identifier: "tone.frequency")
                    }
                } else {
                    Section {
                        ToneFrequencyRow(title: "From", hz: $model.fromHz, identifier: "tone.from")
                        ToneFrequencyRow(title: "To", hz: $model.toHz, identifier: "tone.to")
                        Stepper(value: $model.seconds, in: ToneViewModel.secondsRange, step: 1) {
                            LabeledContent("Climb in") {
                                Text("\(Int(model.seconds)) s").monospacedDigit()
                            }
                        }
                        .accessibilityIdentifier("tone.seconds")
                    }
                }

                Section {
                    LabeledContent("Level") {
                        Text("\(LiveFormat.db(model.levelDB)) dB").monospacedDigit()
                    }
                    Slider(value: $model.levelDB, in: ToneViewModel.levelRange) {
                        Text("Level")
                    } minimumValueLabel: {
                        Text("−60").font(.caption2).foregroundStyle(AudioTheme.muted)
                    } maximumValueLabel: {
                        Text("−6").font(.caption2).foregroundStyle(AudioTheme.muted)
                    }
                    .accessibilityValue("\(LiveFormat.db(model.levelDB)) dB")
                    .accessibilityIdentifier("tone.level")
                } footer: {
                    Text("Loudness of the tone in dB below full scale. Start with a low volume.")
                }

                Section {
                    Button {
                        model.toggle()
                    } label: {
                        Label(model.isPlaying ? "Stop" : "Play", systemImage: model.isPlaying ? "stop.fill" : "play.fill")
                    }
                    .buttonStyle(AudioPrimaryButtonStyle(running: model.isPlaying))
                    .disabled(!model.isPlaying && !model.canPlay)
                    .listRowInsets(EdgeInsets())
                    .listRowBackground(Color.clear)
                    .accessibilityIdentifier("tone.play")
                } footer: {
                    VStack(alignment: .leading, spacing: 6) {
                        if let status = model.statusText {
                            Text(status)
                                .foregroundStyle(AudioTheme.accent)
                                .accessibilityIdentifier("tone.status")
                        }
                        if let heard = model.heardText {
                            Text(heard)
                        }
                        if model.showsPetWarning {
                            Label("Tones above about 15,000 Hz can bother pets even when you can't hear them.",
                                  systemImage: "pawprint")
                                .foregroundStyle(AudioTheme.warn)
                        }
                        if engine.input == .demo {
                            Text("Demo sound is on: the tone goes into the demo input, not the speaker.")
                        }
                    }
                    .padding(.top, 4)
                }
            }
            .audioFormStyle()
            .navigationTitle("Tone")
            .scrollDismissesKeyboard(.interactively)
            .toolbar {
                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button("Done") {
                        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil,
                                                        for: nil)
                    }
                }
            }
        }
        .accessibilityIdentifier("screen.tone")
    }
}

/// A frequency: a log-scale slider with the value, which can also be typed.
struct ToneFrequencyRow: View {
    let title: String
    @Binding var hz: Double
    let identifier: String
    @State private var typed = ""
    @FocusState private var editing: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            LabeledContent(title) {
                HStack(spacing: 4) {
                    TextField("Hz", text: $typed)
                        .keyboardType(.numberPad)
                        .multilineTextAlignment(.trailing)
                        .monospacedDigit()
                        .focused($editing)
                        .frame(minWidth: 80)
                        .onSubmit(commit)
                        .accessibilityLabel("\(title) in hertz")
                        .accessibilityIdentifier("\(identifier).field")
                    Text("Hz")
                        .foregroundStyle(AudioTheme.muted)
                }
            }
            Slider(value: Binding(get: { ToneViewModel.sliderPosition(hz) },
                                  set: { hz = ToneViewModel.frequency(atSlider: $0) })) {
                Text(title)
            } minimumValueLabel: {
                Text("20").font(.caption2).foregroundStyle(AudioTheme.muted)
            } maximumValueLabel: {
                Text("23k").font(.caption2).foregroundStyle(AudioTheme.muted)
            }
            .accessibilityValue(LiveFormat.hz(hz))
            .accessibilityIdentifier(identifier)
        }
        .onAppear { typed = LiveFormat.grouped(Int(hz.rounded())) }
        .onChange(of: hz) { _, new in
            if !editing {
                typed = LiveFormat.grouped(Int(new.rounded()))
            }
        }
        .onChange(of: editing) { _, isEditing in
            if !isEditing {
                commit()
            }
        }
    }

    private func commit() {
        let digits = typed.filter(\.isNumber)
        if let value = Double(digits) {
            hz = min(max(value, ToneViewModel.hzRange.lowerBound), ToneViewModel.hzRange.upperBound)
        }
        typed = LiveFormat.grouped(Int(hz.rounded()))
    }
}
