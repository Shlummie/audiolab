import Foundation

// Bits: CRCs, whitening, Hamming codes, interleaving and Gray coding (chat.py "Bits" and "Coding").

/// CRC-16/CCITT-FALSE: polynomial 0x1021, initial 0xFFFF, no reflection, no final XOR.
func crc16(_ data: [UInt8]) -> Int {
    var crc = 0xFFFF
    for b in data {
        crc ^= Int(b) << 8
        for _ in 0..<8 {
            crc = crc & 0x8000 != 0 ? ((crc << 1) ^ 0x1021) & 0xFFFF : (crc << 1) & 0xFFFF
        }
    }
    return crc
}

/// CRC-8: polynomial 0x07, initial 0x00.
func crc8(_ data: [UInt8]) -> Int {
    var crc = 0
    for b in data {
        crc ^= Int(b)
        for _ in 0..<8 {
            crc = crc & 0x80 != 0 ? ((crc << 1) ^ 0x07) & 0xFF : (crc << 1) & 0xFF
        }
    }
    return crc
}

/// LFSR x^8+x^6+x^5+x^4+1 from 0xFF, one shift per byte.
func whitening(_ n: Int) -> [UInt8] {
    var out = [UInt8](repeating: 0, count: n)
    var w = 0xFF
    for i in 0..<n {
        out[i] = UInt8(w)
        w = ((w << 1) | ((w & 0xB8).nonzeroBitCount & 1)) & 0xFF
    }
    return out
}

/// (16, c) codewords: d0..d3, p0=d0^d1^d3, p1=d0^d2^d3, p2=d1^d2^d3 (and p3 = parity of all seven).
func hamming(_ c: Int) -> [[Int]] {
    (0..<16).map { v in
        let d0 = v & 1, d1 = v >> 1 & 1, d2 = v >> 2 & 1, d3 = v >> 3 & 1
        var cols = [d0, d1, d2, d3, d0 ^ d1 ^ d3, d0 ^ d2 ^ d3, d1 ^ d2 ^ d3]
        if c == 8 { cols.append(d0 ^ d1 ^ d2 ^ d3 ^ cols[4] ^ cols[5] ^ cols[6]) }
        return cols
    }
}

let hamming7 = hamming(7)
let hamming8 = hamming(8)

@inline(__always) func gray(_ v: Int) -> Int { v ^ (v >> 1) }

func grayInverse(_ v: Int) -> Int {
    var s = v
    var shift = v >> 1
    while shift != 0 {
        s ^= shift
        shift >>= 1
    }
    return s
}

/// k nibbles -> c symbol values of k bits: symbol j's bit i = bit j of codeword (i + j) mod k.
func block(_ nibbles: [Int], k: Int, c: Int) -> [Int] {
    let ham = c == 7 ? hamming7 : hamming8
    let cw = nibbles.map { ham[$0] }
    return (0..<c).map { j in
        var v = 0
        for i in 0..<k { v |= cw[(i + j) % k][j] << i }
        return v
    }
}

/// (c, k) bit LLRs (positive = 0), row-major -> k nibbles by soft maximum-likelihood Hamming decoding.
func unblock(_ llr: [Double], c: Int, k: Int) -> [Int] {
    let ham = c == 7 ? hamming7 : hamming8
    // cw[(i + j) % k][j] = llr[j][i]
    var cw = [Double](repeating: 0, count: k * c)
    for j in 0..<c {
        for i in 0..<k { cw[((i + j) % k) * c + j] = llr[j * k + i] }
    }
    var out = [Int](repeating: 0, count: k)
    for row in 0..<k {
        var best = -Double.infinity
        var arg = 0
        for nib in 0..<16 {
            var s = 0.0
            let h = ham[nib]
            for j in 0..<c { s += cw[row * c + j] * Double(1 - 2 * h[j]) }
            if s > best { best = s; arg = nib }
        }
        out[row] = arg
    }
    return out
}

/// (c, 2^k) metrics over shifts u (row-major; value bits = gray(u)) -> (c, k) max-log bit LLRs (positive = 0).
func llr(_ metric: [Double], rows c: Int, k: Int) -> [Double] {
    let width = 1 << k
    var out = [Double](repeating: 0, count: c * k)
    for r in 0..<c {
        for i in 0..<k {
            var zero = -Double.infinity
            var one = -Double.infinity
            for u in 0..<width {
                let m = metric[r * width + u]
                if (gray(u) >> i) & 1 == 1 {
                    if m > one { one = m }
                } else if m > zero {
                    zero = m
                }
            }
            out[r * k + i] = zero - one
        }
    }
    return out
}

func context(_ plan: ChatPlan, lane: Int, mode: ChatMode) -> Int {
    plan.laneCode << 4 | (lane - 1) << 1 | mode.index
}

func syncValues(_ plan: ChatPlan, lane: Int, n: Int) -> (Int, Int) {
    let base: Int
    switch plan.lanes {
    case 2: base = 0
    case 4: base = 2
    default: base = 6
    }
    let ident = base + lane - 1
    return (n / 8 * (1 + ident % 7), n / 8 * (2 + 3 * (ident / 7)))
}

func headerWord(_ nbytes: Int, _ plan: ChatPlan, lane: Int, mode: ChatMode) -> Int {
    let check = crc8([UInt8(nbytes - 1), UInt8(context(plan, lane: lane, mode: mode))]) & 0x3F
    return (nbytes - 1) | check << 6
}

func payloadNibbles(_ data: [UInt8]) -> [Int] {
    let crc = crc16(data)
    let w = whitening(data.count + 2)
    var body = data + [UInt8(crc >> 8), UInt8(crc & 0xFF)]
    for i in 0..<body.count { body[i] ^= w[i] }
    var out: [Int] = []
    out.reserveCapacity(2 * body.count)
    for b in body {
        out.append(Int(b & 15))
        out.append(Int(b >> 4))
    }
    return out
}

/// (kinds, values): kind +1 upchirp with cyclic shift `value`, -1 downchirp.
func frame(_ data: [UInt8], _ plan: ChatPlan, lane: Int, mode: ChatMode) -> (kinds: [Int], values: [Int]) {
    let sf = mode.sf
    let n = 1 << sf
    let c = mode.codeword
    let (s1, s2) = syncValues(plan, lane: lane, n: n)
    let word = headerWord(data.count, plan, lane: lane, mode: mode)
    let pay = payloadNibbles(data)
    let head = [word & 15, word >> 4 & 15, word >> 8 & 15] + pay.prefix(sf - 5)
    var rest = Array(pay.dropFirst(sf - 5))
    let blocks = ceilDiv(rest.count, sf)
    rest += [Int](repeating: 0, count: blocks * sf - rest.count)
    var values = [Int](repeating: 0, count: mode.preamble) + [s1, s2, 0, 0]
    values += block(head, k: sf - 2, c: 8).map { 4 * grayInverse($0) }
    for b in 0..<blocks {
        values += block(Array(rest[(b * sf)..<((b + 1) * sf)]), k: sf, c: c).map(grayInverse)
    }
    var kinds = [Int](repeating: 1, count: values.count)
    kinds[mode.preamble + 2] = -1
    kinds[mode.preamble + 3] = -1
    return (kinds, values)
}

func textBytes(_ text: String) throws -> [UInt8] {
    let data = Array(text.utf8)
    if data.isEmpty { throw ChatError.emptyText }
    if data.count > ChatPlan.maxBytes { throw ChatError.tooLong(bytes: data.count) }
    return data
}
