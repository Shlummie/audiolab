// swift-tools-version: 6.0
// Platform-neutral logic for Audio Lab on iPhone: the secret chat (ChatCore, an exact port of protocol v1 in
// audiolab/chat.py) and the live picture maths (DSPCore). Foundation only, so it builds and tests on macOS, iOS,
// Linux and the Windows Swift toolchain (see ../../scripts/swift-test-windows.sh).
import PackageDescription

let libraries = ["ChatCore", "DSPCore"]
/// AUDIOLABCORE_ONLY=<library> builds and tests just that library (and the FFT both share), so work on one
/// library is never blocked by an unfinished edit in the other.
let selected = Context.environment["AUDIOLABCORE_ONLY"].map { [$0] } ?? libraries

let package = Package(
    name: "AudioLabCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: selected.map { .library(name: $0, targets: [$0]) },
    targets: [.target(name: "AudioLabFFT")] + selected.flatMap { name -> [Target] in
        [
            .target(name: name, dependencies: ["AudioLabFFT"]),
            .testTarget(name: "\(name)Tests", dependencies: [.target(name: name)],
                        resources: [.copy("Vectors")]),
        ]
    }
)
