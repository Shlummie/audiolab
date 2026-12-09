import Foundation

/// One lane in one mode: preamble search, sync, header, payload (chat.py `_Track`).
final class Track {
    enum State { case search, sync, header, payload }

    struct Frame {
        var tTrig = 0.0
        var t0 = 0.0
        var need = 0.0
        var tH = 0.0
        var eps = 0.0
        var dfo = 0.0
        var sym = 0.0
        var profRe: [Double] = []
        var profIm: [Double] = []
        var tStart = 0.0
        var nbytes = 0
        var word = 0
        var headNib: [Int] = []
        var total = 0
        /// The preamble's received power: the mean dechirped peak power / n², the lane's baseband |amplitude|²
        /// (comparable across plans and modes). Provisional from the trigger windows until sync measures it.
        var level = 0.0
    }

    let li: Int
    let lane: Int
    let mode: ChatMode
    let plan: ChatPlan
    let sf: Int
    let n: Int
    let bw: Double
    let sym: Double
    let fc: Double
    let sync: (Int, Int)
    private let upcRe: [Double]       // conjugate base upchirp
    private let upcIm: [Double]
    private unowned let fe: FrontEnd
    private let ffts: FFTCache

    private(set) var state: State = .search
    private var tNext = 0.0
    private var hist = Matrix(rows: 0, cols: 0)
    private var frame = Frame()
    /// The last frame read to its end with a good CRC: start, end (receiver time) and level.
    private(set) var last: (start: Double, end: Double, level: Double)?

    init(fe: FrontEnd, ffts: FFTCache, plan: ChatPlan, li: Int, lane: Int, mode: ChatMode) {
        self.fe = fe
        self.ffts = ffts
        self.plan = plan
        self.li = li
        self.lane = lane
        self.mode = mode
        sf = mode.sf
        n = 1 << sf
        bw = plan.chirpHz
        sym = Double(n) / bw
        fc = plan.centreHz(lane)
        let nd = Double(n)
        upcRe = (0..<n).map { k in let x = -Double.pi * (Double(k * k) / nd - Double(k)); return cos(x) }
        upcIm = (0..<n).map { k in let x = -Double.pi * (Double(k * k) / nd - Double(k)); return sin(x) }
        sync = syncValues(plan, lane: lane, n: n)
        hist = Matrix(rows: 0, cols: n)
    }

    // windows of chips ---------------------------------------------------------------------------------------

    func chips(_ starts: [Double], eps: Double = 0, dfo: Double = 0, tRef: Double = 0) -> CMatrix {
        var z = CMatrix(rows: starts.count, cols: n)
        let rate = bw * (1 + eps)
        var t = [Double](repeating: 0, count: n)
        for (r, s) in starts.enumerated() {
            for c in 0..<n { t[c] = s + Double(c) / rate }
            fe.sample(li, t, re: &z.re, im: &z.im, at: r * n)
            if dfo != 0 {
                for c in 0..<n {
                    let a = -2 * Double.pi * dfo * (t[c] - tRef)
                    let cr = cos(a), ci = sin(a)
                    let i = r * n + c
                    let zr = z.re[i], zi = z.im[i]
                    z.re[i] = zr * cr - zi * ci
                    z.im[i] = zr * ci + zi * cr
                }
            }
        }
        return z
    }

    func spectra(_ z: CMatrix, down: Bool = false) -> CMatrix {
        var y = z
        let s = down ? -1.0 : 1.0                    // conj(upc) for downchirps
        for r in 0..<z.rows {
            for c in 0..<n {
                let i = r * n + c
                let ur = upcRe[c], ui = s * upcIm[c]
                y.re[i] = z.re[i] * ur - z.im[i] * ui
                y.im[i] = z.re[i] * ui + z.im[i] * ur
            }
        }
        ffts.forwardRows(&y)
        return y
    }

    // state machine ------------------------------------------------------------------------------------------

    func keepFrom() -> Double {
        switch state {
        case .search: return tNext - Double(Proto.detectWindows + 2) * sym
        case .sync: return frame.tTrig - Double(Proto.detectWindows + 2) * sym
        default: return frame.tH - 2 * sym
        }
    }

    /// The frame under way (header or payload), if any.
    var busy: Bool { state == .header || state == .payload }
    var frameStart: Double { frame.tStart }
    var frameLevel: Double { frame.level }

    /// While a frame comes in: seconds of it heard, and its whole length once its header has checked.
    func progress(_ tNow: Double) -> (heard: Double, total: Double?)? {
        switch state {
        case .header: return (max(0, tNow - frame.tStart), nil)
        case .payload: return (max(0, tNow - frame.tStart), frame.tH + Double(frame.total) * frame.sym - frame.tStart)
        default: return nil
        }
    }

    func step(_ tAvail: Double, tOffset: Double) -> [ChatMessage] {
        var out: [ChatMessage] = []
        while true {
            switch state {
            case .search:
                if !search(tAvail) { return out }
            case .sync:
                if tAvail < frame.need { return out }
                syncFrame()
            case .header:
                if tAvail < frame.need { return out }
                header()
            case .payload:
                if tAvail < frame.need { return out }
                if let msg = payload(tOffset: tOffset) { out.append(msg) }
            }
        }
    }

    private func restart(_ t: Double) {
        state = .search
        tNext = t
        hist = Matrix(rows: 0, cols: n)
        frame = Frame()
    }

    private func search(_ tAvail: Double) -> Bool {
        var count = Int((tAvail - tNext) / sym)
        if count <= 0 { return false }
        count = min(count, 256)
        let starts = (0..<count).map { tNext + sym * Double($0) }
        let p = normalise(spectra(chips(starts)).power())
        var allp = Matrix(rows: hist.rows + p.rows, cols: n)
        allp.v = hist.v + p.v
        let r = Proto.detectWindows
        if allp.rows >= r {
            // cumulative sums over windows, then sums of r consecutive windows
            var cs = Matrix(rows: allp.rows + 1, cols: n)
            for row in 0..<allp.rows {
                for c in 0..<n { cs[row + 1, c] = cs[row, c] + allp[row, c] }
            }
            let rows = allp.rows - r + 1
            for w in 0..<rows {
                var s = [Double](repeating: 0, count: n)
                for c in 0..<n { s[c] = cs[w + r, c] - cs[w, c] }
                let k = argmax(s)
                let peak = s[k]
                let near = peak + s[pyMod(k - 1, n)] + s[(k + 1) % n]
                let noise = (s.reduce(0, +) - near) / Double(n - 3)
                if peak > Proto.detectRatio * noise {
                    let last = w + r - 1 - hist.rows
                    let kUp = wrapTo(peakFrac(s.map { $0.squareRoot() }, k), Double(n))
                    let t0 = starts[last] - kUp / bw
                    // the trigger windows (held already) give a provisional level until sync measures the preamble
                    let run = spectra(chips((-r..<0).map { t0 + sym * Double($0) })).power()
                    state = .sync
                    frame = Frame()
                    frame.tTrig = starts[last]
                    frame.t0 = t0
                    frame.need = t0 + Double(mode.preamble + 6) * sym
                    frame.level = (run.v.max() ?? 0) / Double(n * n)
                    return true
                }
            }
        }
        let keep = min(r - 1, allp.rows)
        hist = Matrix(rows: keep, cols: n)
        hist.v = Array(allp.v[((allp.rows - keep) * n)...])
        tNext += Double(count) * sym
        return true
    }

    private func syncFrame() {
        let fr = frame
        let nd = Double(n)
        let pre = mode.preamble
        let r = Proto.detectWindows
        let a = Array((-r - 1)..<(pre + 5))
        let starts = a.map { fr.t0 + Double($0) * sym }
        let z = chips(starts)
        let pu = normalise(spectra(z).power())
        let pd = normalise(spectra(z, down: true).power())
        // movement and clock offsets make the preamble peak drift window by window: fit a line through the
        // strong windows near the trigger whose peaks stay near bin 0 (sync and downchirps fall outside)
        var xs: [Double] = [], ys: [Double] = []
        for row in 1..<(r + 4) {
            let v = pu.row(row)
            let pk = argmax(v)
            let pos = wrapTo(peakFrac(v.map { $0.squareRoot() }, pk), nd)
            let aa = Double(a[row])
            if v[pk] > 12 && abs(pos) <= abs(aa) * Proto.maxShift * nd + 2 {
                xs.append(aa)
                ys.append(pos)
            }
        }
        var drift = 0.0
        var at0: Double? = nil
        if xs.count >= 3 {
            let (slope, icpt) = lineFit(xs, ys)
            var worst = 0.0
            for (x, y) in zip(xs, ys) { worst = max(worst, abs(slope * x + icpt - y)) }
            if worst < 0.5 && abs(slope) * Double(pre) >= 1 {
                drift = min(max(slope, -Proto.maxShift * nd), Proto.maxShift * nd)
                at0 = icpt
            }
        }
        let (s1, s2) = sync
        var best: (score: Double, j: Int, kd: Int, dsum: [Double], syncE: Double)? = nil
        for j in 3..<(a.count - 1) {
            var dsum = [Double](repeating: 0, count: n)
            for c in 0..<n { dsum[c] = pd[j, c] + pd[j + 1, c] }
            let kd = argmax(dsum)
            let e1 = Int(pyRound(Double(s1) + drift * Double(a[j - 2])))
            let e2 = Int(pyRound(Double(s2) + drift * Double(a[j - 1])))
            var syncE = 0.0
            for o in -2...2 { syncE += pu[j - 2, pyMod(e1 + o, n)] }
            for o in -2...2 { syncE += pu[j - 1, pyMod(e2 + o, n)] }
            syncE -= 2 * 5
            let score = dsum[kd] + syncE
            if best == nil || score > best!.score { best = (score, j, kd, dsum, syncE) }
        }
        let (_, j, kd, dsum, syncE) = best!
        if dsum[kd] < Proto.downRatio * 2 || syncE < Proto.syncRatio * 2 {
            restart(fr.tTrig + sym)
            return
        }
        // coarse frequency and timing (see chat.py); the frequency is known only modulo N/2 bins
        let u0: Double, d0: Double
        if let at0 {
            u0 = at0 + drift * (Double(a[j]) + 0.5)
            d0 = wrapTo(peakFrac(dsum.map { $0.squareRoot() }, kd), nd)
        } else {
            var up = [Double](repeating: 0, count: n)
            for row in max(0, j - pre - 1)..<(j - 2) {
                for c in 0..<n { up[c] += pu[row, c] }
            }
            u0 = wrapTo(peakFrac(up.map { $0.squareRoot() }, argmax(up)), nd)
            let both = ffts.circularConvolvePositive(up, dsum)
            d0 = wrapTo(peakFrac(both.map { $0.squareRoot() }, argmax(both)), nd) - u0
        }
        let npre = pre - 1
        var pick: (score: Double, t: Double, cfo: Double)? = nil
        for m in -4...4 {
            let cfo = (u0 + d0 + Double(m) * nd) / 2
            if abs(cfo * bw / nd) > min(Proto.maxShift * fc, 0.5 * bw) { continue }
            let tC = starts[j] - (u0 - d0 - Double(m) * nd) / 2 / bw
            let eps = cfo * bw / nd / fc
            let st = (-5..<3).map { tC + Double($0) * sym / (1 + eps) }
            let z2 = chips(st, eps: eps, dfo: cfo * bw / nd, tRef: tC)
            let pu2 = normalise(spectra(z2).power())
            let pd2 = normalise(spectra(z2, down: true).power())
            // the echo profile from two windows that are preamble whatever the shift
            var w = [Double](repeating: 0, count: n)
            for c in 0..<n { w[c] = max(pu2[0, c] + pu2[1, c] - 2, 0) }
            let wsum = w.reduce(0, +)
            if wsum > 0 {
                w = w.map { $0 / wsum }
            } else {
                w = (0..<n).map { $0 == 0 ? 1 : 0 }
            }
            for sh in -1...1 {
                let i = 5 + sh
                var t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0, t5 = 0.0, t6 = 0.0
                for d in 0..<n {
                    t1 += w[d] * pu2[i - 4, d]
                    t2 += w[d] * pu2[i - 3, d]
                    t3 += w[d] * pu2[i - 2, (s1 + d) % n]
                    t4 += w[d] * pu2[i - 1, (s2 + d) % n]
                    t5 += w[d] * pd2[i, (n - d) % n]
                    t6 += w[d] * pd2[i + 1, (n - d) % n]
                }
                // each window's match counts on a log scale, so the shift whose six windows all agree wins: summed
                // as they are, two strong windows outvote the rest, and preamble windows (a chirp running on into
                // an identical one) read far cleaner than the sync and down windows, whose edges meet another symbol
                let score = log1p(t1) + log1p(t2) + log1p(t3) + log1p(t4) + log1p(t5) + log1p(t6)
                if pick == nil || score > pick!.score {
                    pick = (score, tC + Double(sh) * sym / (1 + eps), cfo)
                }
            }
        }
        guard let chosen = pick else {
            restart(fr.tTrig + sym)
            return
        }
        var tJ = chosen.t
        var dfo = chosen.cfo * bw / nd
        var eps = dfo / fc
        // refine on the time-scaled, derotated grid until offsets vanish, then take the fine frequency from the
        // phase step between identical windows
        let b = Array((-npre - 2)..<2)
        var yu = CMatrix(rows: 0, cols: n)
        var ku = 0
        for it in 0..<4 {
            let sym2 = sym / (1 + eps)
            let z2 = chips(b.map { tJ + Double($0) * sym2 }, eps: eps, dfo: dfo, tRef: tJ)
            yu = spectra(z2.rowSlice(0, npre))
            let yd = spectra(z2.rowSlice(z2.rows - 2, z2.rows), down: true)
            var pu2 = [Double](repeating: 0, count: n)
            var pd2 = [Double](repeating: 0, count: n)
            for row in 0..<npre {
                for c in 0..<n {
                    let i = row * n + c
                    pu2[c] += yu.re[i] * yu.re[i] + yu.im[i] * yu.im[i]
                }
            }
            for row in 0..<2 {
                for c in 0..<n {
                    let i = row * n + c
                    pd2[c] += yd.re[i] * yd.re[i] + yd.im[i] * yd.im[i]
                }
            }
            let both = ffts.circularConvolvePositive(pu2, pd2)
            var freq = wrapTo(peakFrac(both.map { $0.squareRoot() }, argmax(both)), nd) / 2
            ku = argmax(pu2)
            let kdd = argmax(pd2)
            var jac = 0.0
            for row in 0..<npre { jac += jacobsen(yu, row: row, k: ku) }
            var late = wrapTo(Double(ku) + jac / Double(npre) - freq, nd)
            let settled = abs(freq) < 0.5 && abs(late) < 0.5
            if abs(freq) > nd / 8 || abs(late) > nd / 8 || (it == 3 && !settled) {
                restart(fr.tTrig + sym)
                return
            }
            if settled {
                var sr = 0.0, si = 0.0
                for row in 1..<npre {
                    let a1 = row * n + ku, a0 = (row - 1) * n + ku
                    // yu[row] * conj(yu[row - 1])
                    sr += yu.re[a1] * yu.re[a0] + yu.im[a1] * yu.im[a0]
                    si += yu.im[a1] * yu.re[a0] - yu.re[a1] * yu.im[a0]
                }
                let d1 = n + kdd, d0i = kdd
                sr += yd.re[d1] * yd.re[d0i] + yd.im[d1] * yd.im[d0i]
                si += yd.im[d1] * yd.re[d0i] - yd.re[d1] * yd.im[d0i]
                let fine = freq + wrapTo(atan2(si, sr) / (2 * Double.pi) - freq, 1)
                late += freq - fine
                freq = fine
            }
            dfo += freq * bw / nd
            tJ -= late / (bw * (1 + eps))
            eps = dfo / fc
            if settled { break }
        }
        let sym2 = sym / (1 + eps)
        let tH = tJ + 2 * sym2
        // echo profile: weighting each offset by its power relative to the main path (non-coherent rake)
        let pw = yu.power()
        let s2v = sigma2(pw.v)
        var mean = [Double](repeating: 0, count: n)
        for row in 0..<npre {
            for c in 0..<n { mean[c] += pw[row, c] }
        }
        let floorTerm = 1 + 3 / Double(npre).squareRoot()
        var prof = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let v = mean[(i + ku) % n] / Double(npre)       // np.roll(mean, -ku)
            prof[i] = max(v / s2v - floorTerm, 0)
        }
        let top = max(prof[0], prof.max() ?? 0, 1e-30)
        prof = prof.map { $0 / top }
        prof[0] = 1
        var pr = prof, pi = [Double](repeating: 0, count: n)
        ffts.plan(n).forward(&pr, &pi)
        state = .header
        var nf = Frame()
        nf.tH = tH
        nf.eps = eps
        nf.dfo = dfo
        nf.sym = sym2
        nf.profRe = pr
        nf.profIm = pi.map { -$0 }
        nf.tStart = tJ - Double(pre + 2) * sym2
        nf.tTrig = fr.tTrig
        nf.need = tH + Double(Proto.headerSymbols + 1) * sym2
        nf.level = mean[ku] / Double(npre) / Double(n * n)
        frame = nf
    }

    private func spectraAt(_ q: [Double], _ corr: [Double]) -> CMatrix {
        let starts = zip(q, corr).map { frame.tH + $0 * frame.sym + $1 }
        return spectra(chips(starts, eps: sym / frame.sym - 1, dfo: frame.dfo, tRef: frame.tH))
    }

    /// Per shift s: sum over echo offsets d of profile[d] * |Y[s + d]|^2.
    private func metric(_ y: CMatrix) -> Matrix {
        var out = Matrix(rows: y.rows, cols: n)
        let fft = ffts.plan(n)
        var re = [Double](repeating: 0, count: n), im = [Double](repeating: 0, count: n)
        for r in 0..<y.rows {
            for c in 0..<n {
                let i = r * n + c
                re[c] = y.re[i] * y.re[i] + y.im[i] * y.im[i]
                im[c] = 0
            }
            fft.forward(&re, &im)
            for c in 0..<n {
                let ar = re[c], ai = im[c], br = frame.profRe[c], bi = frame.profIm[c]
                re[c] = ar * br - ai * bi
                im[c] = ar * bi + ai * br
            }
            fft.inverse(&re, &im)
            for c in 0..<n { out[r, c] = re[c] }
        }
        return out
    }

    /// Header metric per value u (shift 4u, +-1 bin).
    private func reduced(_ met: Matrix) -> Matrix {
        var out = Matrix(rows: met.rows, cols: n / 4)
        for r in 0..<met.rows {
            for u in 0..<(n / 4) {
                let idx = 4 * u
                out[r, u] = max(max(met[r, idx], met[r, pyMod(idx - 1, n)]), met[r, (idx + 1) % n])
            }
        }
        return out
    }

    private func decide(_ met: Matrix, reducedRows: Int) -> [Int] {
        var k = (0..<met.rows).map { argmax(met.row($0)) }
        if reducedRows > 0 {
            var sub = Matrix(rows: reducedRows, cols: n)
            sub.v = Array(met.v[0..<(reducedRows * n)])
            let red = reduced(sub)
            for r in 0..<reducedRows {
                let bestU = 4 * argmax(red.row(r))
                let cand = [pyMod(bestU - 1, n), bestU, (bestU + 1) % n]
                var bi = 0
                for c in 1..<3 where met[r, cand[c]] > met[r, cand[bi]] { bi = c }
                k[r] = cand[bi]
            }
        }
        return k
    }

    /// Spectra of symbols 0..count-1 from the header start, after fitting the timing drift (two passes).
    private func demod(_ count: Int) -> CMatrix {
        let q = (0..<count).map(Double.init)
        let reducedRows = min(count, Proto.headerSymbols)
        var corr = [Double](repeating: 0, count: count)
        for _ in 0..<2 {
            let y = spectraAt(q, corr)
            let p = y.power()
            let s2v = sigma2(p.v)
            let k = decide(metric(y), reducedRows: reducedRows)
            var off = [Double](repeating: 0, count: count)
            var wgt = [Double](repeating: 0, count: count)
            for r in 0..<count {
                off[r] = jacobsen(y, row: r, k: k[r])
                wgt[r] = min(max(p[r, k[r]] / s2v - 4.0, 0), 60)
            }
            let wsum = wgt.reduce(0, +)
            if wsum < 1e-9 { break }
            var c0 = 0.0, c1 = 0.0
            if count >= 12 {
                (c0, c1) = weightedLineFit(q, off, wgt)
            } else {
                var s = 0.0
                for r in 0..<count { s += off[r] * wgt[r] }
                c0 = s / wsum
            }
            var fit = q.map { c0 + c1 * $0 }
            if count >= 96 {
                let kern = hanning(33)
                var resid = [Double](repeating: 0, count: count)
                for r in 0..<count { resid[r] = (off[r] - fit[r]) * wgt[r] }
                let num = convolveSame(resid, kern)
                let denW = convolveSame(wgt, kern)
                for r in 0..<count {
                    let v = denW[r] > 1e-9 ? num[r] / max(denW[r], 1e-9) : 0
                    fit[r] += v * min(1, denW[r] / 8)
                }
            }
            for r in 0..<count { corr[r] -= fit[r] * frame.sym / Double(n) }
        }
        return spectraAt(q, corr)
    }

    private func sigma2(_ p: [Double]) -> Double {
        max(median(p) / log(2.0), 1e-30)
    }

    private func headNibbles(_ y: CMatrix) -> [Int] {
        var met = reduced(metric(y))
        let s = sigma2(y.power().v)
        met.v = met.v.map { $0 / s }
        return unblock(llr(met.v, rows: met.rows, k: sf - 2), c: 8, k: sf - 2)
    }

    private func header() {
        let nib = headNibbles(demod(Proto.headerSymbols))
        let word = nib[0] | nib[1] << 4 | nib[2] << 8
        let nbytes = (word & 0x3F) + 1
        if headerWord(nbytes, plan, lane: lane, mode: mode) != word {
            restart(frame.tH)
            return
        }
        let total = plan.symbols(nbytes, mode) - mode.preamble - 4
        frame.nbytes = nbytes
        frame.word = word
        frame.headNib = nib
        frame.total = total
        frame.need = frame.tH + Double(total + 1) * frame.sym
        state = .payload
    }

    private func payload(tOffset: Double) -> ChatMessage? {
        let fr = frame
        let c = mode.codeword
        let y = demod(fr.total)
        var head = headNibbles(y.rowSlice(0, Proto.headerSymbols))
        if head[0] | head[1] << 4 | head[2] << 8 != fr.word { head = fr.headNib }
        let ypay = y.rowSlice(Proto.headerSymbols, y.rows)
        let p = ypay.power()
        var met = metric(ypay)
        let s = sigma2(p.v)
        met.v = met.v.map { $0 / s }
        var nibs = Array(head[3...])
        for b in 0..<(p.rows / c) {
            let part = Array(met.v[(b * c * n)..<((b + 1) * c * n)])
            nibs += unblock(llr(part, rows: c, k: sf), c: c, k: sf)
        }
        let nb = fr.nbytes + 2
        let w = whitening(nb)
        var body = [UInt8](repeating: 0, count: nb)
        for i in 0..<nb { body[i] = UInt8((nibs[2 * i] & 15) | (nibs[2 * i + 1] & 15) << 4) ^ w[i] }
        let data = Array(body[0..<(nb - 2)])
        let crc = Int(body[nb - 2]) << 8 | Int(body[nb - 1])
        let tEnd = fr.tH + Double(fr.total) * fr.sym
        restart(tEnd)
        if crc16(data) != crc { return nil }
        last = (fr.tStart, tEnd, fr.level)
        let text = String(decoding: data, as: UTF8.self)
        if Array(text.utf8) != data { return nil }            // not valid UTF-8 (repairs change the bytes)
        // SNR from the known symbols: power within +-1 bin of each one vs the bins further away
        let known = Array(ChatCore.frame(data, plan, lane: lane, mode: mode).values.dropFirst(mode.preamble + 4))
        let allp = y.power()
        var sigSum = 0.0
        var noiseSum = 0.0
        var noiseCount = 0
        for r in 0..<known.count {
            var masked = Set<Int>()
            for o in -2...2 { masked.insert(pyMod(known[r] + o, n)) }
            for o in -1...1 { sigSum += allp[r, pyMod(known[r] + o, n)] }
            for col in 0..<n where !masked.contains(col) {
                noiseSum += allp[r, col]
                noiseCount += 1
            }
        }
        let noiseBin = noiseCount > 0 ? noiseSum / Double(noiseCount) : 0
        let sigMean = sigSum / Double(known.count)
        var snr = noiseBin > 0 ? (sigMean - 3 * noiseBin) / (Double(n) * noiseBin) : Double.infinity
        snr *= fe.noiseHz / bw
        let cap = pow(10, -Proto.snrCapDB / 10)
        if snr > 0 { snr = 1 / max(1 / snr - pow(10, -mode.selfSNRDB / 10), cap) }
        let snrDB: Double? = snr > 0 && snr.isFinite ? 10 * log10(snr) : nil
        let thr = plan.thresholdDB(mode)
        return ChatMessage(text: text, lanes: plan.lanes, lane: lane, mode: mode,
                           startS: fr.tStart - Proto.fadeS + tOffset, endS: tEnd + Proto.fadeS + tOffset,
                           snrDB: snrDB, spareDB: snrDB.map { $0 - thr }, freqOffsetHz: fr.dfo)
    }
}

/// Least-squares line y = slope x + intercept (np.polyfit degree 1).
func lineFit(_ x: [Double], _ y: [Double]) -> (Double, Double) {
    let n = Double(x.count)
    let mx = x.reduce(0, +) / n, my = y.reduce(0, +) / n
    var sxx = 0.0, sxy = 0.0
    for (a, b) in zip(x, y) {
        sxx += (a - mx) * (a - mx)
        sxy += (a - mx) * (b - my)
    }
    let slope = sxx > 0 ? sxy / sxx : 0
    return (slope, my - slope * mx)
}

/// np.linalg.lstsq of [1, q] * w against off * w: minimises Σ w² (c0 + c1 q - off)²; the minimum-norm
/// solution when only one distinct q carries weight. Returns (c0, c1).
func weightedLineFit(_ q: [Double], _ off: [Double], _ w: [Double]) -> (Double, Double) {
    var s0 = 0.0, s1 = 0.0, s2 = 0.0, t0 = 0.0, t1 = 0.0
    for i in 0..<q.count {
        let w2 = w[i] * w[i]
        s0 += w2
        s1 += w2 * q[i]
        s2 += w2 * q[i] * q[i]
        t0 += w2 * off[i]
        t1 += w2 * off[i] * q[i]
    }
    let det = s0 * s2 - s1 * s1
    if s0 > 0 && det > 1e-12 * max(s0 * s2, 1e-300) {
        return ((s2 * t0 - s1 * t1) / det, (s0 * t1 - s1 * t0) / det)
    }
    // rank one: every weighted row is [1, q0]
    guard s0 > 0 else { return (0, 0) }
    let q0 = s1 / s0
    let m = t0 / s0 / (1 + q0 * q0)
    return (m, m * q0)
}

/// np.hanning(m).
func hanning(_ m: Int) -> [Double] {
    if m == 1 { return [1] }
    return (0..<m).map { 0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(m - 1)) }
}

/// np.convolve(x, k, "same") for len(x) >= len(k).
func convolveSame(_ x: [Double], _ k: [Double]) -> [Double] {
    let n = x.count, m = k.count
    let off = (m - 1) / 2
    var out = [Double](repeating: 0, count: n)
    for i in 0..<n {
        let full = i + off                               // index in the full convolution
        var s = 0.0
        let lo = max(0, full - (m - 1)), hi = min(n - 1, full)
        if lo <= hi {
            for j in lo...hi { s += x[j] * k[full - j] }
        }
        out[i] = s
    }
    return out
}
