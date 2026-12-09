import SwiftUI
import UIKit

/// Live: the scrolling spectrogram with the strongest-tone readout over its corner, and the level meter.
struct LiveView: View {
    @Bindable var model: LiveViewModel
    let engine: AudioEngine
    let chat: ChatViewModel
    let tone: ToneViewModel
    @Environment(\.openURL) private var openURL

    var body: some View {
        NavigationStack {
            VStack(spacing: 8) {
                if let reason = engine.fallbackReason {
                    AudioBanner(text: reason)
                }
                switch engine.status {
                case .needsPermission, .denied:
                    permissionPanel
                default:
                    picture
                }
            }
            .padding(.horizontal, AudioTheme.pageMargin)
            .padding(.bottom, 8)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(AudioTheme.background)
            .navigationTitle("Live")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        model.paused.toggle()
                    } label: {
                        Label(model.paused ? "Resume" : "Pause", systemImage: model.paused ? "play.fill" : "pause.fill")
                    }
                    .accessibilityIdentifier("live.pause")
                }
            }
        }
        .accessibilityIdentifier("screen.live")
    }

    private var picture: some View {
        VStack(alignment: .leading, spacing: 6) {
            ZStack(alignment: .topLeading) {
                // Its pitch labels are decorative (VoiceOver reads the range); past xxxLarge they'd eat the picture.
                LiveSpectrogramView(model: model)
                    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                LiveReadoutPlate(model: model, chips: chips)
                    .padding(8)
            }
            .frame(maxHeight: .infinity)
            Text("SPECTROGRAM · last 10 s · colour = level, −140 to 0 dB/Hz")
                .font(.caption2)
                .foregroundStyle(AudioTheme.muted)
                .lineLimit(2)
                .accessibilityHidden(true)
            LiveLevelMeter(peakDBFS: model.peakDBFS, holdDBFS: model.holdDBFS, clipping: model.clipping,
                           text: model.meterText)
        }
    }

    /// Status words on the readout plate, coloured by state like the desktop's chips.
    private var chips: [(String, Color)] {
        var out: [(String, Color)] = []
        if model.paused {
            out.append(("Paused", AudioTheme.warn))
        }
        if engine.status == .interrupted {
            out.append(("Interrupted", AudioTheme.warn))
        }
        if engine.input == .demo, engine.status == .running {
            out.append(("Demo sound", AudioTheme.muted))
        }
        if tone.isPlaying {
            out.append((tone.mode == .steady ? "Tone \(LiveFormat.hz(tone.frequency))" : "Sweep", AudioTheme.accent))
        }
        if chat.isBusy {
            out.append(("Sending", AudioTheme.accent))
        }
        if let receiving = chat.receivingText {
            out.append((receiving, AudioTheme.good))
        }
        return out
    }

    private var permissionPanel: some View {
        ContentUnavailableView {
            Label(engine.status == .denied ? "Microphone is off" : "Listen to the room",
                  systemImage: engine.status == .denied ? "mic.slash" : "mic")
        } description: {
            Text(engine.status == .denied
                 ? "Audio Lab can't hear anything until you allow the microphone in iOS Settings."
                 : "Audio Lab draws what the microphone hears. Nothing is recorded or sent anywhere.")
        } actions: {
            if engine.status == .denied {
                Button("Open Settings") {
                    if let url = URL(string: UIApplication.openSettingsURLString) {
                        openURL(url)
                    }
                }
                .buttonStyle(AudioPrimaryButtonStyle())
                .accessibilityIdentifier("live.openSettings")
            } else {
                Button("Allow microphone") {
                    Task { await engine.requestMicrophone() }
                }
                .buttonStyle(AudioPrimaryButtonStyle())
                .accessibilityIdentifier("live.allowMic")
            }
            Button("Use demo sound") {
                Task { await engine.setDemoSound(true) }
            }
            .frame(minHeight: 44)
            .accessibilityIdentifier("live.useDemo")
        }
        .frame(maxHeight: .infinity)
    }
}

/// The tone readout over the picture's corner: translucent plot black with a hairline edge.
struct LiveReadoutPlate: View {
    let model: LiveViewModel
    let chips: [(String, Color)]

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(model.toneTitle)
                .font(.largeTitle.weight(.semibold))
                .monospacedDigit()
                .foregroundStyle(model.tone == nil ? AudioTheme.muted : AudioTheme.text)
                .lineLimit(1)
                .minimumScaleFactor(0.6)
                .accessibilityIdentifier("live.tone")
            Text(model.toneDetail)
                .font(.footnote)
                .monospacedDigit()
                .foregroundStyle(AudioTheme.muted)
                .fixedSize(horizontal: false, vertical: true)
            if !chips.isEmpty {
                LiveChipLine(chips: chips)
                    .padding(.top, 2)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: AudioTheme.surfaceRadius, style: .continuous)
                .fill(AudioTheme.plate)
        )
        .overlay(
            RoundedRectangle(cornerRadius: AudioTheme.surfaceRadius, style: .continuous)
                .strokeBorder(AudioTheme.border, lineWidth: 1)
        )
        .accessibilityElement(children: .combine)
        .accessibilityLabel(model.toneAccessibilityLabel)
        .accessibilityValue(chips.map(\.0).joined(separator: ", "))
        .accessibilityIdentifier("live.readout")
    }
}

/// Status words separated by spaces, wrapping onto a second line when they don't fit.
struct LiveChipLine: View {
    let chips: [(String, Color)]

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) { content }
            VStack(alignment: .leading, spacing: 2) { content }
        }
    }

    @ViewBuilder private var content: some View {
        ForEach(Array(chips.enumerated()), id: \.offset) { _, chip in
            AudioChip(text: chip.0, colour: chip.1)
        }
    }
}

/// The input level: a trough with a bar shading green to amber at 85 % and red at the end, a peak-hold tick,
/// and the reading (CLIP in red for two seconds after the input hits full scale).
struct LiveLevelMeter: View {
    let peakDBFS: Double
    let holdDBFS: Double
    let clipping: Bool
    let text: String

    var body: some View {
        HStack(spacing: 8) {
            Text("Level")
                .font(.caption)
                .foregroundStyle(AudioTheme.muted)
            GeometryReader { geo in
                let width = geo.size.width
                let fraction = LiveViewModel.meterFraction(peakDBFS)
                let hold = LiveViewModel.meterFraction(holdDBFS)
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .fill(AudioTheme.field)
                    LinearGradient(stops: [.init(color: AudioTheme.good, location: 0),
                                           .init(color: AudioTheme.good, location: 0.7),
                                           .init(color: AudioTheme.warn, location: 0.85),
                                           .init(color: AudioTheme.bad, location: 1)],
                                   startPoint: .leading, endPoint: .trailing)
                        .mask(alignment: .leading) {
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .frame(width: max(0, (width - 4) * fraction))
                        }
                        .padding(2)
                    if hold > 0 {
                        Rectangle()
                            .fill(AudioTheme.text)
                            .frame(width: 1.5)
                            .padding(.vertical, 2)
                            .offset(x: 2 + (width - 4) * hold - 0.75)
                    }
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .strokeBorder(AudioTheme.border, lineWidth: 1)
                }
            }
            .frame(height: 20)
            Text(clipping ? "CLIP" : text)
                .font(clipping ? .caption.weight(.bold) : .caption)
                .monospacedDigit()
                .foregroundStyle(clipping ? AudioTheme.bad : AudioTheme.muted)
                .frame(minWidth: 72, alignment: .trailing)
        }
        .frame(minHeight: 28)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Input level")
        .accessibilityValue(clipping ? "Clipping" : text)
        .accessibilityIdentifier("live.meter")
    }
}
