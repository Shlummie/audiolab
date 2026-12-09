import AudioLabFFT
import Foundation
#if canImport(Accelerate)
import Accelerate
#endif

/// Real-input FFT power spectrum of a fixed power-of-two size: |X[k]|^2 for bins 0...N/2 (no window, no
/// scaling: a full-scale cosine's bin reads (N/2)^2). Uses Accelerate's vDSP where it exists (Apple platforms) and
/// a pure-Swift radix-2 FFT elsewhere; `pureSwift: true` forces the latter (tests compare the two).
public struct FFTSetupReal: Sendable {
    public let size: Int
    private let swiftFFT: RealFFT
    #if canImport(Accelerate)
    private let vdsp: VDSPSetup?
    #endif

    /// `size`: a power of two, 4 or more.
    public init(size: Int) {
        self.init(size: size, pureSwift: false)
    }

    public init(size: Int, pureSwift: Bool) {
        precondition(size >= 4 && size & (size - 1) == 0, "FFT size must be a power of two ≥ 4, not \(size)")
        self.size = size
        swiftFFT = RealFFT(size: size)
        #if canImport(Accelerate)
        vdsp = pureSwift ? nil : VDSPSetup(size: size)
        #endif
    }

    /// Whether this setup runs on vDSP.
    public var usesAccelerate: Bool {
        #if canImport(Accelerate)
        return vdsp != nil
        #else
        return false
        #endif
    }

    /// |X|^2 for bins 0...N/2 of `frame` (count == size).
    public func powerSpectrum(_ frame: [Float]) -> [Float] {
        precondition(frame.count == size, "frame must hold \(size) samples, not \(frame.count)")
        #if canImport(Accelerate)
        if let vdsp { return vdsp.power(frame) }
        #endif
        var re: [Double] = [], im: [Double] = []
        swiftFFT.forward(frame.map(Double.init), re: &re, im: &im)
        var out = [Float](repeating: 0, count: size / 2 + 1)
        for k in 0...(size / 2) { out[k] = Float(re[k] * re[k] + im[k] * im[k]) }
        return out
    }
}

#if canImport(Accelerate)
/// vDSP's packed real FFT (vDSP_fft_zrip). Immutable after init; vDSP setups may be shared between threads.
final class VDSPSetup: @unchecked Sendable {
    let size: Int
    private let log2n: vDSP_Length
    private let setup: FFTSetup

    init?(size: Int) {
        var bits = 0
        while 1 << bits < size { bits += 1 }
        guard let s = vDSP_create_fftsetup(vDSP_Length(bits), FFTRadix(kFFTRadix2)) else { return nil }
        self.size = size
        log2n = vDSP_Length(bits)
        setup = s
    }

    deinit { vDSP_destroy_fftsetup(setup) }

    func power(_ frame: [Float]) -> [Float] {
        let half = size / 2
        var real = [Float](repeating: 0, count: half)
        var imag = [Float](repeating: 0, count: half)
        var out = [Float](repeating: 0, count: half + 1)
        real.withUnsafeMutableBufferPointer { rp in
            imag.withUnsafeMutableBufferPointer { ip in
                var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                frame.withUnsafeBufferPointer { fp in
                    fp.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: half) { cp in
                        vDSP_ctoz(cp, 2, &split, 1, vDSP_Length(half))
                    }
                }
                vDSP_fft_zrip(setup, &split, 1, log2n, FFTDirection(kFFTDirection_Forward))
                // zrip returns 2 X[k]; realp[0] = 2 X[0], imagp[0] = 2 X[N/2]
                out[0] = (rp[0] / 2) * (rp[0] / 2)
                out[half] = (ip[0] / 2) * (ip[0] / 2)
                for k in 1..<half {
                    let r = rp[k] / 2, i = ip[k] / 2
                    out[k] = r * r + i * i
                }
            }
        }
        return out
    }
}
#endif
