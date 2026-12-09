import AudioLabFFT
import Foundation

/// Every lane's complex baseband (mixed down to the lane centre, low-passed, decimated), by overlap-save
/// (chat.py `_FrontEnd`).
final class FrontEnd {
    let fs: Double
    let d: Int
    let m1: Int
    let size: Int
    let k: Int
    let hop: Int
    let noiseHz: Double
    let delay: Double
    private let hselRe: [Double]
    private let hselIm: [Double]
    private let kc: [Int]
    private let fo: [Double]
    private let rfft: RealFFT
    private let cfft: ComplexFFT

    private var buf: [Double]
    private var bufStart = 0           // buf[bufStart...] is pending input
    private var seg = 0                // padded index of the next segment
    private(set) var bbRe: [[Double]]
    private(set) var bbIm: [[Double]]
    private(set) var j0 = 0            // global decimated index of bb[_, 0]
    // scratch
    private var specRe: [Double] = []
    private var specIm: [Double] = []
    private var zRe: [Double]
    private var zIm: [Double]

    init(plan: ChatPlan, fs: Double, centres: [Double]) throws {
        self.fs = fs
        d = try plan.decimation(fs)
        let w = plan.laneWidthHz, bw = plan.chirpHz
        let fPass = bw / 2 + Proto.hzMargin * w
        let fStop = w - bw / 2
        let taps = 4.32 * fs / (fStop - fPass)                    // Kaiser, about 70 dB
        m1 = Int((taps / Double(d)).rounded(.up)) * d             // filter length - 1
        var size = 16384
        while size < 3 * m1 { size *= 2 }
        self.size = size
        k = size / d
        hop = size - m1
        let cut = (fPass + fStop) / 2 / fs
        let win = kaiser(m1 + 1, beta: 6.76)
        let taps1 = m1
        var h = (0...taps1).map { i -> Double in
            let n = Double(i) - Double(taps1) / 2
            return 2 * cut * sinc(2 * cut * n) * win[i]
        }
        let hsum = h.reduce(0, +)
        h = h.map { $0 / hsum }
        noiseHz = h.reduce(0) { $0 + $1 * $1 } * fs               // the filter's noise bandwidth
        var hr = [Double](repeating: 0, count: size)
        var hi = [Double](repeating: 0, count: size)
        for i in 0...m1 { hr[i] = h[i] }
        ComplexFFT(size: size).forward(&hr, &hi)
        let scale = Double(k) / Double(size)
        var sr = [Double](repeating: 0, count: k)
        var si = [Double](repeating: 0, count: k)
        for i in 0..<(k / 2) {
            sr[i] = hr[i] * scale
            si[i] = hi[i] * scale
            sr[k / 2 + i] = hr[size - k / 2 + i] * scale
            si[k / 2 + i] = hi[size - k / 2 + i] * scale
        }
        hselRe = sr
        hselIm = si
        kc = centres.map { Int(pyRound($0 * Double(size) / fs)) }
        fo = zip(centres, kc).map { c, kc in c - Double(kc) * fs / Double(size) }
        delay = Double(m1) / 2
        buf = [Double](repeating: 0, count: m1)
        bbRe = [[Double]](repeating: [], count: centres.count)
        bbIm = [[Double]](repeating: [], count: centres.count)
        rfft = RealFFT(size: size)
        cfft = ComplexFFT(size: k)
        zRe = [Double](repeating: 0, count: k)
        zIm = [Double](repeating: 0, count: k)
    }

    var held: Int { bbRe.first?.count ?? 0 }

    func push(_ x: [Double]) {
        buf.append(contentsOf: x)
        let keep = m1 / d
        let half = k / 2
        let twoPi = 2 * Double.pi
        while buf.count - bufStart >= size {
            buf.withUnsafeBufferPointer { p in
                rfft.forward(UnsafeBufferPointer(rebasing: p[bufStart..<(bufStart + size)]),
                             re: &specRe, im: &specIm)
            }
            let q0 = seg
            for li in 0..<kc.count {
                let c = kc[li]
                for i in 0..<half {
                    // spec[kc:kc + k/2] then spec[kc - k/2:kc], times hsel
                    let a = c + i, b = c - half + i
                    var r = specRe[a], m = specIm[a]
                    zRe[i] = r * hselRe[i] - m * hselIm[i]
                    zIm[i] = r * hselIm[i] + m * hselRe[i]
                    r = specRe[b]
                    m = specIm[b]
                    zRe[half + i] = r * hselRe[half + i] - m * hselIm[half + i]
                    zIm[half + i] = r * hselIm[half + i] + m * hselRe[half + i]
                }
                cfft.inverse(&zRe, &zIm)
                let rot = Double(pyMod(c * (seg - m1), size)) / Double(size)
                let f = fo[li]
                bbRe[li].reserveCapacity(bbRe[li].count + k - keep)
                bbIm[li].reserveCapacity(bbIm[li].count + k - keep)
                for j in keep..<k {
                    let q = Double(q0 + d * (j - keep))
                    let ang = -twoPi * (rot + pyFMod(f * q / fs, 1.0))
                    let cr = cos(ang), ci = sin(ang)
                    bbRe[li].append(zRe[j] * cr - zIm[j] * ci)
                    bbIm[li].append(zRe[j] * ci + zIm[j] * cr)
                }
            }
            bufStart += hop
            seg += hop
        }
        if bufStart > 0 && bufStart >= buf.count / 2 {
            buf.removeFirst(bufStart)
            bufStart = 0
        }
    }

    /// Latest time (s) that can be interpolated.
    func tAvail() -> Double {
        (Double((j0 + held - 3) * d) - delay) / fs
    }

    func trim(_ t: Double) {
        let j = Int(((t * fs + delay) / Double(d)).rounded(.down)) - 4 - j0
        if j > 4096 {
            for li in 0..<bbRe.count {
                bbRe[li].removeFirst(min(j, bbRe[li].count))
                bbIm[li].removeFirst(min(j, bbIm[li].count))
            }
            j0 += j
        }
    }

    /// Cubic Lagrange interpolation of lane li's baseband at times t (s); zero outside what is held.
    func sample(_ li: Int, _ t: [Double], re outRe: inout [Double], im outIm: inout [Double], at offset: Int) {
        let b = bbRe[li], bi = bbIm[li]
        let n = b.count
        let dd = Double(d)
        let j0d = Double(j0)
        for (ti, tt) in t.enumerated() {
            let p = (tt * fs + delay) / dd - j0d
            let fl = p.rounded(.down)
            let i = Int(fl)
            let mu = p - fl
            let w0 = -mu * (mu - 1) * (mu - 2) / 6
            let w1 = (mu + 1) * (mu - 1) * (mu - 2) / 2
            let w2 = -(mu + 1) * mu * (mu - 2) / 2
            let w3 = (mu + 1) * mu * (mu - 1) / 6
            var sr = 0.0, si = 0.0
            var idx = i - 1
            if idx >= 0 && idx < n { sr += b[idx] * w0; si += bi[idx] * w0 }
            idx = i
            if idx >= 0 && idx < n { sr += b[idx] * w1; si += bi[idx] * w1 }
            idx = i + 1
            if idx >= 0 && idx < n { sr += b[idx] * w2; si += bi[idx] * w2 }
            idx = i + 2
            if idx >= 0 && idx < n { sr += b[idx] * w3; si += bi[idx] * w3 }
            outRe[offset + ti] = sr
            outIm[offset + ti] = si
        }
    }
}
