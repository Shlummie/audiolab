#!/usr/bin/env bash
# Runs the AudioLabCore package tests with the Windows Swift toolchain (Git Bash).
# Swift on Windows links against MSVC and the Windows SDK; this script finds the newest
# installed copies and exports the variables swiftc and lld-link need.
#
# The build folder lives outside OneDrive (OneDrive locks and syncs thousands of small files):
#   SWIFT_SCRATCH  default C:/Users/<you>/AppData/Local/audiolab-ios-build/default
# Extra arguments go to `swift test`, for example:
#   scripts/swift-test-windows.sh --filter ChatCoreTests
#   scripts/swift-test-windows.sh -c release --filter ChatPerformanceTests
#   AUDIOLABCORE_ONLY=DSPCore scripts/swift-test-windows.sh
# Run it with Git Bash: "C:/Program Files/Git/bin/bash.exe" scripts/swift-test-windows.sh
# (plain `bash` on Windows may be WSL, which has no Swift).
set -euo pipefail

msvc=""
for edition in BuildTools Community Professional Enterprise; do
  for base in "/c/Program Files (x86)/Microsoft Visual Studio/2022/$edition" "/c/Program Files/Microsoft Visual Studio/2022/$edition"; do
    if [ -d "$base/VC/Tools/MSVC" ]; then
      msvc="$base/VC/Tools/MSVC/$(ls "$base/VC/Tools/MSVC" | sort -V | tail -n 1)"
      break 2
    fi
  done
done
[ -n "$msvc" ] || { echo "MSVC tools not found (install Visual Studio Build Tools with the C++ workload)" >&2; exit 1; }

kits="/c/Program Files (x86)/Windows Kits/10"
sdk=$(ls "$kits/Lib" | sort -V | tail -n 1)

win() { cygpath -w "$1"; }
export VCToolsInstallDir="$(win "$msvc")\\"
export UniversalCRTSdkDir="$(win "$kits")\\"
export WindowsSdkDir="$UniversalCRTSdkDir"
export UCRTVersion="$sdk"
export WindowsSDKVersion="$sdk\\"
export LIB="$(win "$msvc/lib/x64");$(win "$kits/Lib/$sdk/ucrt/x64");$(win "$kits/Lib/$sdk/um/x64")"
export INCLUDE="$(win "$msvc/include");$(win "$kits/Include/$sdk/ucrt");$(win "$kits/Include/$sdk/um");$(win "$kits/Include/$sdk/shared")"

swift_bin="/c/Users/$USERNAME/AppData/Local/Programs/Swift/Toolchains"
if ! command -v swift >/dev/null 2>&1 && [ -d "$swift_bin" ]; then
  export PATH="$swift_bin/$(ls "$swift_bin" | sort -V | tail -n 1)/usr/bin:$PATH"
fi

scratch="${SWIFT_SCRATCH:-/c/Users/$USERNAME/AppData/Local/audiolab-ios-build/default}"
mkdir -p "$scratch"

cd "$(dirname "$0")/../Packages/AudioLabCore"
swift test --scratch-path "$(win "$scratch")" "$@"
