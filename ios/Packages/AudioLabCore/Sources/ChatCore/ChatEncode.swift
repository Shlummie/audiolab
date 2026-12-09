import Foundation

/// Centred moving average over m (odd) samples, ends held (chat.py `_box`, the same cumulative-sum arithmetic).
func boxAverage(_ x: [Double], _ m: Int) -> [Double] {
    if m < 2 || x.isEmpty { return x }
    let h = m / 2
    let n = x.count
    var cs = [Double](repeating: 0, count: n + 2 * h + 1)
    var acc = 0.0
    for i in 0..<(n + 2 * h) {
        let v = i < h ? x[0] : (i >= n + h ? x[n - 1] : x[i - h])
        acc += v
        cs[i + 1] = acc
    }
    let md = Double(m)
    var out = [Double](repeating: 0, count: n)
    for i in 0..<n { out[i] = (cs[i + m] - cs[i]) / md }
    return out
}

/// The message as sound: mono samples, peak `levelDB` dBFS, faded in and out. Matches the desktop's
/// `chat.encode` sample by sample (the same frequency smoothing, phase integration and fades).
public func chatEncode(_ text: String, plan: ChatPlan, lane: Int, sampleRate: Double,
                       mode: ChatMode = .fast, levelDB: Double = ChatPlan.defaultLevelDB) throws -> [Float] {
    let data = try textBytes(text)
    let lane = try plan.checkLane(lane)
    try plan.checkRate(sampleRate)
    guard levelDB.isFinite, levelDB <= 0 else { throw ChatError.badLevel(levelDB) }
    let fs = sampleRate
    let (kinds, values) = frame(data, plan, lane: lane, mode: mode)
    let bw = plan.chirpHz
    let n = Double(1 << mode.sf)
    let sym = n / bw
    let total = Double(values.count) * sym + 2 * Proto.fadeS
    let count = Int(pyRound(total * fs))
    var f = [Double](repeating: 0, count: count)
    for i in 0..<count {
        let t = Double(i) / fs - Proto.fadeS                    // seconds from the first preamble symbol
        let tq = t / sym
        let qf = tq.rounded(.down)
        let u = tq - qf
        let q = Int(qf)
        let inside = q >= 0 && q < values.count
        let kind = inside ? kinds[q] : 1
        let val = inside ? Double(values[q]) : 0
        f[i] = kind > 0 ? bw * pyFMod(val / n + u, 1.0) - bw / 2 : bw / 2 - bw * u
    }
    let m = max(1, Int(pyRound(Proto.smoothChips / bw * fs / 3))) | 1
    for _ in 0..<3 { f = boxAverage(f, m) }
    let fc = plan.centreHz(lane)
    for i in 0..<count { f[i] += fc }
    let amp = pow(10, levelDB / 20)
    let nf = Int(pyRound(Proto.fadeS * fs))
    var out = [Float](repeating: 0, count: count)
    var phase = 0.0
    let k = Double.pi / fs
    for i in 0..<count {
        if i > 0 { phase += (f[i] + f[i - 1]) * k }
        var env = 1.0
        if i < nf {
            env = 0.5 - 0.5 * cos(Double.pi * (Double(i) + 0.5) / Double(nf))
        }
        if i >= count - nf {
            let r = count - 1 - i                             // ramp[::-1]
            env = 0.5 - 0.5 * cos(Double.pi * (Double(r) + 0.5) / Double(nf))
        }
        out[i] = Float(amp * env * cos(phase))
    }
    return out
}
