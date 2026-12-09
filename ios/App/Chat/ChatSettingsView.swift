import ChatCore
import SwiftUI

/// The chat's settings, as on the desktop's Chat page: lanes, my lane, mode, level, listening and lane names.
struct ChatSettingsView: View {
    @Bindable var model: ChatViewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("Lanes", selection: $model.lanes) {
                        ForEach(ChatPlan.laneCounts, id: \.self) { n in
                            Text("\(n)").tag(n)
                        }
                    }
                    .pickerStyle(.segmented)
                    .accessibilityIdentifier("chat.lanes")
                } header: {
                    Text("Lanes")
                } footer: {
                    Text("\(model.lanes) lanes: up to \(model.lanes) people send at once. Pick the same number as "
                         + "everyone else (messages on another number still show).")
                }

                Section {
                    Picker("My lane", selection: $model.myLane) {
                        ForEach(1...model.lanes, id: \.self) { lane in
                            Text(model.lanePickerLabel(lane)).tag(lane)
                        }
                    }
                    .accessibilityIdentifier("chat.myLane")
                } footer: {
                    Text("The lane you send on: one each, so several people can send at once. The phone hears every "
                         + "lane.")
                }

                Section {
                    Picker("Mode", selection: $model.mode) {
                        Text("Fast").tag(ChatMode.fast)
                        Text("Far").tag(ChatMode.far)
                    }
                    .pickerStyle(.segmented)
                    .accessibilityIdentifier("chat.mode")
                } header: {
                    Text("Mode")
                } footer: {
                    Text(model.modeHelp(model.mode) + " Receivers hear both modes.")
                }

                Section {
                    LabeledContent("Level") {
                        Text("\(LiveFormat.db(model.levelDB)) dB")
                            .monospacedDigit()
                    }
                    Slider(value: $model.levelDB, in: ChatViewModel.levelRange) {
                        Text("Level")
                    } minimumValueLabel: {
                        Text("−60").font(.caption2).foregroundStyle(AudioTheme.muted)
                    } maximumValueLabel: {
                        Text("−10").font(.caption2).foregroundStyle(AudioTheme.muted)
                    }
                    .accessibilityValue("\(LiveFormat.db(model.levelDB)) dB")
                    .accessibilityIdentifier("chat.level")
                } footer: {
                    Text("How loud you send, in dB below full scale. Louder reaches further; quiet keeps it inaudible "
                         + "and spares pets. Start low.")
                }

                Section {
                    Toggle("Listen for messages", isOn: $model.listen)
                        .accessibilityIdentifier("chat.listen")
                } footer: {
                    Text("Decode the messages the mic hears, on every lane of 2, 4 and 8 lanes. Off: nothing is "
                         + "decoded.")
                }

                Section {
                    ForEach(1...model.lanes, id: \.self) { lane in
                        ChatLaneNameField(model: model, lanes: model.lanes, lane: lane)
                    }
                } header: {
                    Text("Lane names")
                } footer: {
                    Text("Names stay on this phone and cost no air time.")
                }
            }
            .audioFormStyle()
            .navigationTitle("Chat settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                        .accessibilityIdentifier("chat.settings.done")
                }
            }
        }
        .presentationDragIndicator(.visible)
    }
}

/// A lane's name, saved when editing ends (so trimming doesn't fight the typing).
struct ChatLaneNameField: View {
    let model: ChatViewModel
    let lanes: Int
    let lane: Int
    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some View {
        LabeledContent("Lane \(lane)") {
            TextField("No name", text: $text)
                .multilineTextAlignment(.trailing)
                .submitLabel(.done)
                .focused($focused)
                .onSubmit(save)
                .onChange(of: focused) { _, isFocused in
                    if !isFocused {
                        save()
                    }
                }
                .onChange(of: text) { _, new in
                    if new.count > ChatLaneNames.maxLength {
                        text = String(new.prefix(ChatLaneNames.maxLength))
                    }
                }
        }
        .onAppear {
            text = model.names.name(lanes: lanes, lane: lane) ?? ""
        }
        .onDisappear(perform: save)
    }

    private func save() {
        model.rename(lanes: lanes, lane: lane, to: text)
    }
}
