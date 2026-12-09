import CoreGraphics
import SwiftUI

/// The picture: the raster scaled to the space, on plot black, with pitch labels down the right edge.
struct LiveSpectrogramView: View {
    let model: LiveViewModel
    @ScaledMetric(relativeTo: .caption2) private var axisWidth: CGFloat = 34
    /// Room a label needs (its line height), so neighbours don't overlap.
    @ScaledMetric(relativeTo: .caption2) private var labelHeight: CGFloat = 14

    var body: some View {
        let _ = model.frame
        let ticks = model.axisTicks
        // The labels grow with Dynamic Type, but the picture keeps most of the width (they shrink to fit instead).
        let gutter = min(axisWidth, 50)
        let gap = min(labelHeight, 20)
        GeometryReader { geo in
            let pictureWidth = max(0, geo.size.width - gutter)
            let height = geo.size.height
            ZStack(alignment: .topLeading) {
                AudioTheme.plot
                if let image = model.raster.makeImage() {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .interpolation(.medium)
                        .frame(width: pictureWidth, height: height)
                }
                ForEach(Self.spaced(ticks, height: height, gap: gap), id: \.label) { tick in
                    let y = CGFloat(1 - tick.position) * height
                    Rectangle()
                        .fill(AudioTheme.muted.opacity(0.6))
                        .frame(width: 4, height: 1)
                        .position(x: pictureWidth + 2, y: y)
                    Text(tick.label)
                        .font(.caption2)
                        .monospacedDigit()
                        .foregroundStyle(AudioTheme.muted)
                        .lineLimit(1)
                        .minimumScaleFactor(0.5)
                        .frame(width: gutter - 6, alignment: .leading)
                        .position(x: pictureWidth + 6 + (gutter - 6) / 2,
                                  y: min(max(y, gap / 2), height - gap / 2))
                }
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: AudioTheme.surfaceRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AudioTheme.surfaceRadius, style: .continuous)
                .strokeBorder(AudioTheme.border, lineWidth: 1)
        )
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Spectrogram of the last 10 seconds, \(model.spacing.title) pitch scale, "
            + "\(LiveFormat.hz(model.lowHz)) to \(LiveFormat.hz(model.highHz))")
        .accessibilityIdentifier("live.spectrogram")
    }

    /// The ticks that fit: from the top down, each at least `gap` points below the last one kept.
    static func spaced(_ ticks: [(label: String, position: Double)], height: CGFloat,
                       gap: CGFloat) -> [(label: String, position: Double)] {
        var kept: [(label: String, position: Double)] = []
        var lastY = -CGFloat.infinity
        for tick in ticks.sorted(by: { $0.position > $1.position }) {
            let y = min(max(CGFloat(1 - tick.position) * height, gap / 2), height - gap / 2)
            if y - lastY >= gap {
                kept.append(tick)
                lastY = y
            }
        }
        return kept
    }
}

extension LiveSpectrogramRaster {
    /// The pixels as an image (0xRRGGBBAA words in native little-endian order).
    func makeImage() -> CGImage? {
        let data = pixels.withUnsafeBytes { Data($0) }
        guard let provider = CGDataProvider(data: data as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: space, bitmapInfo: info, provider: provider, decode: nil, shouldInterpolate: true,
                       intent: .defaultIntent)
    }
}
