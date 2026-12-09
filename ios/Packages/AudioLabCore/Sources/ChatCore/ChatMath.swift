import AudioLabFFT
import Foundation

/// A rows x cols complex matrix, row-major, split real/imaginary.
struct CMatrix {
    var rows: Int
    var cols: Int
    var re: [Double]
    var im: [Double]

    init(rows: Int, cols: Int) {
        self.rows = rows
        self.cols = cols
        re = [Double](repeating: 0, count: rows * cols)
        im = [Double](repeating: 0, count: rows * cols)
    }

    /// |z|^2 per element.
    func power() -> Matrix {
        var p = Matrix(rows: rows, cols: cols)
        for i in 0..<re.count { p.v[i] = re[i] * re[i] + im[i] * im[i] }
        return p
    }

    /// Rows a..<b.
    func rowSlice(_ a: Int, _ b: Int) -> CMatrix {
        var out = CMatrix(rows: b - a, cols: cols)
        out.re = Array(re[(a * cols)..<(b * cols)])
        out.im = Array(im[(a * cols)..<(b * cols)])
        return out
    }
}

/// A rows x cols real matrix, row-major.
struct Matrix {
    var rows: Int
    var cols: Int
    var v: [Double]

    init(rows: Int, cols: Int) {
        self.rows = rows
        self.cols = cols
        v = [Double](repeating: 0, count: rows * cols)
    }

    @inline(__always) subscript(r: Int, c: Int) -> Double {
        get { v[r * cols + c] }
        set { v[r * cols + c] = newValue }
    }

    func row(_ r: Int) -> [Double] { Array(v[(r * cols)..<((r + 1) * cols)]) }
}

/// np.median of a list (mean of the two middle values when the count is even).
func median(_ x: [Double]) -> Double {
    if x.isEmpty { return .nan }
    let s = x.sorted()
    let h = s.count / 2
    return s.count % 2 == 1 ? s[h] : (s[h - 1] + s[h]) / 2
}

/// np.median of a slice.
func median(_ x: ArraySlice<Double>) -> Double {
    median(Array(x))
}

/// First index of the largest value (np.argmax).
func argmax(_ x: [Double]) -> Int {
    var best = 0
    for i in 1..<x.count where x[i] > x[best] { best = i }
    return best
}

func argmax(_ x: ArraySlice<Double>) -> Int {
    var best = x.startIndex
    for i in x.indices where x[i] > x[best] { best = i }
    return best - x.startIndex
}

/// Each window's bin powers in units of its own noise (median / ln 2); silent windows become zeros.
func normalise(_ p: Matrix) -> Matrix {
    var out = p
    let ln2 = log(2.0)
    for r in 0..<p.rows {
        let a = r * p.cols, b = a + p.cols
        let floor = median(p.v[a..<b]) / ln2
        let div = max(floor, 1e-30)
        for i in a..<b { out.v[i] = floor > 1e-30 ? p.v[i] / div : 0 }
    }
    return out
}

/// Fractional peak position near bin k (parabola through magnitudes, circular).
func peakFrac(_ mag: [Double], _ k: Int) -> Double {
    let n = mag.count
    let a = mag[pyMod(k - 1, n)], b = mag[k], c = mag[(k + 1) % n]
    let den = a - 2 * b + c
    let off = den >= 0 ? 0.0 : 0.5 * (a - c) / den
    return Double(k) + min(max(off, -0.5), 0.5)
}

/// Fractional offset (bins, -0.5..0.5) of row r's peak near bin k, from the complex spectrum.
func jacobsen(_ y: CMatrix, row r: Int, k: Int) -> Double {
    let n = y.cols
    let o = r * n
    let ia = o + pyMod(k - 1, n), ib = o + k, ic = o + (k + 1) % n
    // (a - c) / den, den = 2b - a - c (1 where |den| = 0)
    let nr = y.re[ia] - y.re[ic], ni = y.im[ia] - y.im[ic]
    var dr = 2 * y.re[ib] - y.re[ia] - y.re[ic], di = 2 * y.im[ib] - y.im[ia] - y.im[ic]
    if (dr * dr + di * di).squareRoot() == 0 { dr = 1; di = 0 }
    let real = (nr * dr + ni * di) / (dr * dr + di * di)
    return min(max(real, -0.5), 0.5)
}

/// FFT plans for the sizes the receiver uses (shared across tracks of one receiver).
final class FFTCache {
    private var plans: [Int: ComplexFFT] = [:]

    func plan(_ n: Int) -> ComplexFFT {
        if let p = plans[n] { return p }
        let p = ComplexFFT(size: n)
        plans[n] = p
        return p
    }

    /// Row-wise forward FFT in place.
    func forwardRows(_ m: inout CMatrix) {
        let fft = plan(m.cols)
        var re = [Double](repeating: 0, count: m.cols)
        var im = [Double](repeating: 0, count: m.cols)
        for r in 0..<m.rows {
            let o = r * m.cols
            for c in 0..<m.cols { re[c] = m.re[o + c]; im[c] = m.im[o + c] }
            fft.forward(&re, &im)
            for c in 0..<m.cols { m.re[o + c] = re[c]; m.im[o + c] = im[c] }
        }
    }

    /// Circular convolution of two real sequences: real(ifft(fft(a) * fft(b))), clipped at 0 below.
    func circularConvolvePositive(_ a: [Double], _ b: [Double]) -> [Double] {
        let n = a.count
        let fft = plan(n)
        var ar = a, ai = [Double](repeating: 0, count: n)
        var br = b, bi = [Double](repeating: 0, count: n)
        fft.forward(&ar, &ai)
        fft.forward(&br, &bi)
        var pr = [Double](repeating: 0, count: n), pi = [Double](repeating: 0, count: n)
        for i in 0..<n {
            pr[i] = ar[i] * br[i] - ai[i] * bi[i]
            pi[i] = ar[i] * bi[i] + ai[i] * br[i]
        }
        fft.inverse(&pr, &pi)
        return pr.map { max($0, 0) }
    }
}

/// Kaiser window (np.kaiser).
func kaiser(_ m: Int, beta: Double) -> [Double] {
    if m == 1 { return [1] }
    let alpha = Double(m - 1) / 2
    let denom = besselI0(beta)
    return (0..<m).map { n in
        let r = (Double(n) - alpha) / alpha
        return besselI0(beta * max(0, 1 - r * r).squareRoot()) / denom
    }
}

/// Modified Bessel function of the first kind, order 0 (power series; converges fast for the betas used).
func besselI0(_ x: Double) -> Double {
    var sum = 1.0
    var term = 1.0
    let q = x * x / 4
    var k = 1.0
    while true {
        term *= q / (k * k)
        sum += term
        if term < sum * 1e-17 { break }
        k += 1
    }
    return sum
}

/// np.sinc.
func sinc(_ x: Double) -> Double {
    if x == 0 { return 1 }
    let y = Double.pi * x
    return sin(y) / y
}
