import SwiftUI

/// The desktop's design tokens (DESIGN.md / audiolab/theme.py), for a dark-only iPhone app. Saturated colour
/// belongs to the spectrogram; chrome is the grey ladder, one blue for action and selection, and green, amber and
/// red only for state.
enum AudioTheme {
    static let background = Color(hex: 0x1B1D22)
    static let panel = Color(hex: 0x23262D)
    static let field = Color(hex: 0x16181C)
    static let border = Color(hex: 0x363A44)
    static let text = Color(hex: 0xE7E8EA)
    static let muted = Color(hex: 0x9AA1AB)
    static let control = Color(hex: 0x2C3038)
    /// Signal Blue: focus, selection, the tint of every control.
    static let accent = Color(hex: 0x4FA3FF)
    /// Action Blue: the fill of a screen's main action.
    static let primary = Color(hex: 0x2F6FD6)
    static let selection = Color(hex: 0x2C3646)
    static let selectionBorder = Color(hex: 0x3C5A86)
    static let good = Color(hex: 0x3ECF8E)
    static let warn = Color(hex: 0xF5B942)
    static let bad = Color(hex: 0xFF5C5C)
    /// Stop Red: a running action's button.
    static let danger = Color(hex: 0xA33A3A)
    static let bannerBackground = Color(hex: 0x3A2A12)
    static let bannerBorder = Color(hex: 0x6B4D1A)
    static let plot = Color(hex: 0x111317)
    /// Readout Glass: plot black at 85 %, over the picture.
    static let plate = Color(hex: 0x111317).opacity(0.85)

    static let controlRadius: CGFloat = 6
    static let surfaceRadius: CGFloat = 8
    static let pageMargin: CGFloat = 16
    static let rowGap: CGFloat = 10
}

extension Color {
    init(hex: UInt32) {
        self.init(.sRGB,
                  red: Double((hex >> 16) & 0xFF) / 255,
                  green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255,
                  opacity: 1)
    }
}

/// A screen's main action: full width, Action Blue, switching to Stop Red while it runs.
struct AudioPrimaryButtonStyle: ButtonStyle {
    var running = false
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.body.weight(.semibold))
            .frame(maxWidth: .infinity, minHeight: 44)
            .padding(.horizontal, 12)
            .foregroundStyle(isEnabled ? AudioTheme.text : AudioTheme.muted)
            .background(
                RoundedRectangle(cornerRadius: AudioTheme.controlRadius, style: .continuous)
                    .fill(isEnabled ? (running ? AudioTheme.danger : AudioTheme.primary) : AudioTheme.control)
            )
            .opacity(configuration.isPressed ? 0.8 : 1)
            .contentShape(Rectangle())
    }
}

/// A one-line warning strip (Warning Umber), like the banner over the desktop's picture.
struct AudioBanner<Actions: View>: View {
    let text: String
    @ViewBuilder var actions: Actions

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label {
                Text(text)
                    .font(.subheadline)
                    .foregroundStyle(AudioTheme.text)
                    .fixedSize(horizontal: false, vertical: true)
            } icon: {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(AudioTheme.warn)
            }
            actions
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: AudioTheme.controlRadius, style: .continuous)
                .fill(AudioTheme.bannerBackground)
        )
        .overlay(
            RoundedRectangle(cornerRadius: AudioTheme.controlRadius, style: .continuous)
                .strokeBorder(AudioTheme.bannerBorder, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
    }
}

extension AudioBanner where Actions == EmptyView {
    init(text: String) {
        self.text = text
        actions = EmptyView()
    }
}

/// A coloured status word ("Paused", "Receiving lane 2"), as in the desktop's readout chips.
struct AudioChip: View {
    let text: String
    let colour: Color

    var body: some View {
        Text(text)
            .font(.caption.weight(.semibold))
            .foregroundStyle(colour)
    }
}

extension View {
    /// Grouped-list look on the dark ground: panel rows on the background.
    func audioFormStyle() -> some View {
        scrollContentBackground(.hidden)
            .background(AudioTheme.background)
    }
}
