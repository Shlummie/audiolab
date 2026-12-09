import ChatCore
import SwiftUI
import UIKit

/// Chat: the message log (others on the left, mine on the right) and the composer; settings in a sheet.
struct ChatView: View {
    @Bindable var model: ChatViewModel
    let engine: AudioEngine
    @State private var showingSettings = false
    @State private var renaming: ChatRename?
    @State private var renameText = ""
    @FocusState private var composing: Bool

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if let problem = model.problem {
                    AudioBanner(text: problem)
                        .padding(.horizontal, AudioTheme.pageMargin)
                        .padding(.vertical, 8)
                        .accessibilityIdentifier("chat.problem")
                } else if model.laneClash {
                    AudioBanner(text: "Someone else is sending on your lane.") {
                        Button("Pick another lane") {
                            showingSettings = true
                        }
                        .font(.subheadline.weight(.semibold))
                        .frame(minHeight: 44)
                        .accessibilityIdentifier("chat.clash.pick")
                    }
                    .padding(.horizontal, AudioTheme.pageMargin)
                    .padding(.vertical, 8)
                    .accessibilityIdentifier("chat.clash")
                }
                log
                ChatComposer(model: model, composing: $composing)
            }
            .background(AudioTheme.background)
            .navigationBarTitleDisplayMode(.inline)
            .navigationTitle("Chat")
            .toolbar {
                ToolbarItem(placement: .principal) {
                    VStack(spacing: 0) {
                        Text("Chat")
                            .font(.headline)
                            .foregroundStyle(AudioTheme.text)
                        Text(model.summary)
                            .font(.caption2)
                            .foregroundStyle(AudioTheme.muted)
                            .lineLimit(1)
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("chat.summary")
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showingSettings = true
                    } label: {
                        Label("Chat settings", systemImage: "slider.horizontal.3")
                    }
                    .accessibilityIdentifier("chat.settings")
                }
            }
            .sheet(isPresented: $showingSettings) {
                ChatSettingsView(model: model)
            }
            .alert(renaming.map { "Name lane \($0.lane)" + ($0.lanes == model.lanes ? "" : " of \($0.lanes)") } ?? "",
                   isPresented: renameShown, presenting: renaming) { rename in
                TextField("Name", text: $renameText)
                Button("Save") {
                    model.rename(lanes: rename.lanes, lane: rename.lane, to: renameText)
                }
                Button("Cancel", role: .cancel) {}
            } message: { _ in
                Text("The name stays on this phone. Leave it empty for none.")
            }
        }
        .accessibilityIdentifier("screen.chat")
    }

    private var renameShown: Binding<Bool> {
        Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })
    }

    private var log: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(spacing: 8) {
                    if model.entries.isEmpty && model.incoming.isEmpty {
                        emptyState
                    }
                    ForEach(model.entries) { entry in
                        ChatBubble(entry: entry, model: model) {
                            renameText = model.names.name(lanes: entry.lanes, lane: entry.lane) ?? ""
                            renaming = ChatRename(lanes: entry.lanes, lane: entry.lane)
                        }
                        .id(entry.id)
                    }
                    ForEach(model.incoming) { item in
                        ChatIncomingBubble(item: item, model: model)
                            .id(item.id)
                    }
                }
                .padding(.horizontal, AudioTheme.pageMargin)
                .padding(.vertical, 12)
            }
            .defaultScrollAnchor(.bottom)
            .scrollDismissesKeyboard(.immediately)
            .scrollBounceBehavior(.always)
            .accessibilityIdentifier("chat.log")
            .simultaneousGesture(TapGesture().onEnded { composing = false })
            .onChange(of: model.entries.last?.id) { _, id in
                guard let id else { return }
                withAnimation(.easeOut(duration: 0.2)) {
                    proxy.scrollTo(id, anchor: .bottom)
                }
            }
            .onChange(of: model.incoming.map(\.id)) { _, ids in
                guard let id = ids.last else { return }
                withAnimation(.easeOut(duration: 0.2)) {
                    proxy.scrollTo(id, anchor: .bottom)
                }
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            Image(systemName: "bubble.left.and.bubble.right")
                .font(.largeTitle)
                .foregroundStyle(AudioTheme.muted)
                .accessibilityHidden(true)
            Text("Messages sent above 18,000 Hz show up here")
                .font(.headline)
                .foregroundStyle(AudioTheme.text)
            Text("Short messages travel as sound between 18,000 and 20,000 Hz, which most adults can't hear. "
                 + "Everyone in the room picks the same number of lanes and a lane of their own; the phone decodes "
                 + "every lane of every lane count it hears. It works with Audio Lab on the PC.")
                .font(.subheadline)
                .foregroundStyle(AudioTheme.muted)
        }
        .multilineTextAlignment(.center)
        .padding(.top, 48)
        .padding(.horizontal, 8)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("chat.empty")
    }
}

/// Which lane is being named.
struct ChatRename: Identifiable, Equatable {
    var lanes: Int
    var lane: Int
    var id: String { "\(lanes)/\(lane)" }
}

/// One message: others on the left in control grey with the sender's name, mine on the right in Selection Slate
/// with its state and, when it wasn't heard back, "Send again in Far" under it.
struct ChatBubble: View {
    let entry: ChatEntry
    let model: ChatViewModel
    let rename: () -> Void

    var body: some View {
        VStack(alignment: entry.mine ? .trailing : .leading, spacing: 2) {
            row
            if let again = model.sendAgainLabel(entry) {
                Button(again) {
                    model.sendAgain(entry)
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(AudioTheme.accent)
                .frame(minHeight: 44)
                .accessibilityHint(model.sendAgainHint(entry))
                .accessibilityIdentifier("chat.sendAgain")
            }
        }
        .frame(maxWidth: .infinity, alignment: entry.mine ? .trailing : .leading)
    }

    private var row: some View {
        HStack(spacing: 0) {
            if entry.mine {
                Spacer(minLength: 40)
            }
            VStack(alignment: entry.mine ? .trailing : .leading, spacing: 3) {
                if !entry.mine {
                    Text("\(model.sender(lanes: entry.lanes, lane: entry.lane)) · \(ChatFormat.clock(entry.at))")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(AudioTheme.muted)
                }
                Text(entry.text)
                    .font(.body)
                    .foregroundStyle(AudioTheme.text)
                    .multilineTextAlignment(entry.mine ? .trailing : .leading)
                    .fixedSize(horizontal: false, vertical: true)
                note
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: AudioTheme.surfaceRadius + 4, style: .continuous)
                    .fill(entry.mine ? AudioTheme.selection : AudioTheme.control)
            )
            .overlay(
                RoundedRectangle(cornerRadius: AudioTheme.surfaceRadius + 4, style: .continuous)
                    .strokeBorder(entry.mine ? AudioTheme.selectionBorder : AudioTheme.border, lineWidth: 1)
            )
            if !entry.mine {
                Spacer(minLength: 40)
            }
        }
        .contextMenu {
            Button {
                UIPasteboard.general.string = entry.text
            } label: {
                Label("Copy", systemImage: "doc.on.doc")
            }
            if !entry.mine {
                Button {
                    rename()
                } label: {
                    Label("Name lane \(entry.lane)" + (entry.lanes == model.lanes ? "" : " of \(entry.lanes)") + "…",
                          systemImage: "pencil")
                }
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityHint(model.detail(of: entry))
        .accessibilityIdentifier(entry.mine ? "chat.bubble.mine" : "chat.bubble.other")
    }

    @ViewBuilder private var note: some View {
        if entry.mine {
            HStack(spacing: 0) {
                Text("\(ChatFormat.clock(entry.at)) · ")
                    .foregroundStyle(AudioTheme.muted)
                Text(model.stateText(entry))
                    .foregroundStyle(stateColour)
            }
            .font(.caption)
            .monospacedDigit()
        } else if let spare = ChatFormat.spare(entry.spareDB, atLeast: entry.capped) {
            Text(spare)
                .font(.caption)
                .foregroundStyle(AudioTheme.muted)
        }
    }

    private var stateColour: Color {
        switch entry.state {
        case .sending: AudioTheme.accent
        case .heardBack: AudioTheme.good
        case .notHeardBack: AudioTheme.warn
        case .sent, .stopped, .received: AudioTheme.muted
        }
    }
}

/// A message still coming in, at the bottom of the log on the left: who is sending and how far it is ("about
/// 12 s left"), or, before its first part checks out, "A message is arriving…" with a busy bar.
struct ChatIncomingBubble: View {
    let item: ChatIncoming
    let model: ChatViewModel

    var body: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    if item.key == nil {
                        ProgressView()
                            .controlSize(.small)
                            .tint(AudioTheme.muted)
                    }
                    Text(model.incomingTitle(item))
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(AudioTheme.muted)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if item.key != nil {
                    ProgressView(value: item.fraction)
                        .tint(AudioTheme.accent)
                }
                if let note = model.incomingNote(item) {
                    Text(note)
                        .font(.caption)
                        .monospacedDigit()
                        .foregroundStyle(AudioTheme.muted)
                }
            }
            .frame(minWidth: 160, maxWidth: 300, alignment: .leading)
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: AudioTheme.surfaceRadius + 4, style: .continuous)
                    .fill(AudioTheme.control)
            )
            .overlay(
                RoundedRectangle(cornerRadius: AudioTheme.surfaceRadius + 4, style: .continuous)
                    .strokeBorder(AudioTheme.border, style: StrokeStyle(lineWidth: 1, dash: [4, 3]))
            )
            Spacer(minLength: 40)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel([model.incomingTitle(item), model.incomingNote(item)].compactMap { $0 }
            .joined(separator: ", "))
        .accessibilityHint(model.incomingDetail(item))
        .accessibilityAddTraits(.updatesFrequently)
        .accessibilityIdentifier("chat.incoming")
    }
}

/// The message field, byte counter, time on air, the send button and, while a message plays, its progress with
/// Cancel.
struct ChatComposer: View {
    @Bindable var model: ChatViewModel
    var composing: FocusState<Bool>.Binding

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if model.isBusy {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(model.sendLabel)
                            .font(.caption.weight(.semibold))
                            .monospacedDigit()
                            .foregroundStyle(AudioTheme.accent)
                        ProgressView(value: model.sendProgress)
                            .tint(AudioTheme.accent)
                    }
                    Button("Cancel", role: .cancel) {
                        model.cancelSend()
                    }
                    .frame(minHeight: 44)
                    .accessibilityIdentifier("chat.cancel")
                }
                .accessibilityElement(children: .contain)
            }
            HStack(alignment: .center, spacing: 8) {
                TextField("Message", text: $model.draft)
                    .textFieldStyle(.plain)
                    .font(.body)
                    .foregroundStyle(AudioTheme.text)
                    .submitLabel(.send)
                    .onSubmit { model.send() }
                    .focused(composing)
                    .padding(.horizontal, 12)
                    .frame(minHeight: 40)
                    .background(
                        RoundedRectangle(cornerRadius: 20, style: .continuous)
                            .fill(AudioTheme.field)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 20, style: .continuous)
                            .strokeBorder(composing.wrappedValue ? AudioTheme.accent : AudioTheme.border, lineWidth: 1)
                    )
                    .accessibilityIdentifier("chat.field")
                Button {
                    model.send()
                } label: {
                    Image(systemName: "arrow.up")
                        .font(.body.weight(.bold))
                        .foregroundStyle(model.canSend ? AudioTheme.text : AudioTheme.muted)
                        .frame(width: 36, height: 36)
                        .background(Circle().fill(model.canSend ? AudioTheme.primary : AudioTheme.control))
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .disabled(!model.canSend)
                .accessibilityLabel("Send")
                .accessibilityHint("Plays the message on the speaker. Start with a low volume.")
                .accessibilityIdentifier("chat.send")
            }
            HStack {
                Text(model.counterText)
                    .font(.caption2.weight(model.isTooLong ? .semibold : .regular))
                    .monospacedDigit()
                    .foregroundStyle(model.isNearLimit ? AudioTheme.warn : AudioTheme.muted)
                    .accessibilityLabel("\(model.byteCount) of \(ChatPlan.maxBytes) bytes")
                Spacer()
                if let airtime = model.airtimeText {
                    Text(airtime)
                        .font(.caption2)
                        .monospacedDigit()
                        .foregroundStyle(AudioTheme.muted)
                }
            }
            if let error = model.sendError {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(AudioTheme.warn)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, AudioTheme.pageMargin)
        .padding(.top, 8)
        .padding(.bottom, 6)
        .background(AudioTheme.panel)
        .overlay(alignment: .top) {
            Rectangle()
                .fill(AudioTheme.border)
                .frame(height: 1)
        }
    }
}
