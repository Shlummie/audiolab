import Foundation

/// Iterative radix-2 complex FFT on split real/imaginary Double arrays (pure Swift, no platform libraries).
/// numpy's conventions: forward X[k] = Σ x[n] e^(-2πi kn/N), inverse divides by N.
/// Immutable after init, so one setup may be shared between threads.
public struct ComplexFFT: Sendable {
    public let size: Int
    private let log2n: Int
    private let cosTable: [Double]      // cos(2π k / N), k < N/2
    private let sinTable: [Double]      // sin(2π k / N)
    private let bitReverse: [Int32]

    /// `size` must be a power of two (1 or more).
    public init(size: Int) {
        precondition(size >= 1 && size & (size - 1) == 0, "FFT size must be a power of two, not \(size)")
        self.size = size
        var bits = 0
        while 1 << bits < size { bits += 1 }
        log2n = bits
        let half = max(1, size / 2)
        var c = [Double](repeating: 0, count: half)
        var s = [Double](repeating: 0, count: half)
        for k in 0..<half {
            let a = 2.0 * Double.pi * Double(k) / Double(size)
            c[k] = cos(a)
            s[k] = sin(a)
        }
        cosTable = c
        sinTable = s
        var rev = [Int32](repeating: 0, count: size)
        for i in 0..<size {
            var r = 0
            var v = i
            for _ in 0..<bits {
                r = (r << 1) | (v & 1)
                v >>= 1
            }
            rev[i] = Int32(r)
        }
        bitReverse = rev
    }

    /// In-place forward transform.
    public func forward(_ re: inout [Double], _ im: inout [Double]) {
        transform(&re, &im, sign: -1)
    }

    /// In-place inverse transform, scaled by 1/N.
    public func inverse(_ re: inout [Double], _ im: inout [Double]) {
        transform(&re, &im, sign: 1)
        let scale = 1.0 / Double(size)
        for i in 0..<size {
            re[i] *= scale
            im[i] *= scale
        }
    }

    private func transform(_ reArr: inout [Double], _ imArr: inout [Double], sign: Double) {
        precondition(reArr.count == size && imArr.count == size, "FFT input length must be \(size)")
        let n = size
        if n == 1 { return }
        reArr.withUnsafeMutableBufferPointer { re in
            imArr.withUnsafeMutableBufferPointer { im in
                bitReverse.withUnsafeBufferPointer { rev in
                    for i in 0..<n {
                        let j = Int(rev[i])
                        if j > i {
                            re.swapAt(i, j)
                            im.swapAt(i, j)
                        }
                    }
                }
                cosTable.withUnsafeBufferPointer { ct in
                    sinTable.withUnsafeBufferPointer { st in
                        var len = 2
                        while len <= n {
                            let halfLen = len / 2
                            let stride = n / len
                            var start = 0
                            while start < n {
                                var t = 0
                                for k in 0..<halfLen {
                                    let wr = ct[t]
                                    let wi = sign * st[t]
                                    let a = start + k
                                    let b = a + halfLen
                                    let xr = re[b] * wr - im[b] * wi
                                    let xi = re[b] * wi + im[b] * wr
                                    re[b] = re[a] - xr
                                    im[b] = im[a] - xi
                                    re[a] += xr
                                    im[a] += xi
                                    t += stride
                                }
                                start += len
                            }
                            len <<= 1
                        }
                    }
                }
            }
        }
    }
}

/// Real-input FFT of even power-of-two size N via one N/2-point complex FFT.
/// Output: bins 0...N/2 (N/2 + 1 values), the same as numpy.fft.rfft.
public struct RealFFT: Sendable {
    public let size: Int
    private let half: ComplexFFT
    private let cosTable: [Double]      // cos(2π k / N), k ≤ N/2
    private let sinTable: [Double]

    public init(size: Int) {
        precondition(size >= 2 && size & (size - 1) == 0, "Real FFT size must be a power of two ≥ 2, not \(size)")
        self.size = size
        half = ComplexFFT(size: size / 2)
        let m = size / 2
        cosTable = (0...m).map { cos(2.0 * Double.pi * Double($0) / Double(size)) }
        sinTable = (0...m).map { sin(2.0 * Double.pi * Double($0) / Double(size)) }
    }

    /// Spectrum of `x` (count == size): re/im arrays of N/2 + 1 bins.
    public func forward(_ x: UnsafeBufferPointer<Double>, re outRe: inout [Double], im outIm: inout [Double]) {
        precondition(x.count == size, "Real FFT input length must be \(size)")
        let m = size / 2
        var zr = [Double](repeating: 0, count: m)
        var zi = [Double](repeating: 0, count: m)
        for k in 0..<m {
            zr[k] = x[2 * k]
            zi[k] = x[2 * k + 1]
        }
        half.forward(&zr, &zi)
        if outRe.count != m + 1 { outRe = [Double](repeating: 0, count: m + 1) }
        if outIm.count != m + 1 { outIm = [Double](repeating: 0, count: m + 1) }
        // X[k] = E[k] + e^(-2πik/N) O[k], E = (Z[k] + conj Z[m-k]) / 2, O = (Z[k] - conj Z[m-k]) / (2i)
        for k in 0...m {
            let a = k % m
            let b = (m - k) % m
            let er = 0.5 * (zr[a] + zr[b])
            let ei = 0.5 * (zi[a] - zi[b])
            let or = 0.5 * (zi[a] + zi[b])
            let oi = -0.5 * (zr[a] - zr[b])
            let c = cosTable[k]
            let s = -sinTable[k]
            outRe[k] = er + (or * c - oi * s)
            outIm[k] = ei + (or * s + oi * c)
        }
    }

    public func forward(_ x: [Double], re: inout [Double], im: inout [Double]) {
        x.withUnsafeBufferPointer { forward($0, re: &re, im: &im) }
    }
}
