#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
    echo "Usage: bash $0 /path/to/spirv-cross /path/to/CUSA08809_nodma /absolute/output/directory [rewritten-depth-pair-directory]" >&2
    exit 2
fi
spirv_cross=$1
cache=$2
output=$3
if [[ ! -x "$spirv_cross" || ! -d "$cache" || "$output" != /* ]]; then
    echo "Expected a SPIRV-Cross executable, captured shader directory, and absolute output directory" >&2
    exit 2
fi
tool_dir="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$output/tmp"
export TMPDIR="$output/tmp/"

xcrun --sdk macosx clang++ -arch arm64 -std=c++17 -fobjc-arc -Wall -Wextra -Werror \
    "$tool_dir/captured_metal_smoke.mm" -framework Foundation -framework Metal -o "$output/captured_metal_smoke"

compile_shader() {
    local input=$1 target=$2
    "$spirv_cross" "$input" --msl --msl-version 20300 --output "$target.metal"
    xcrun --sdk macosx metal -std=macos-metal2.3 -c "$target.metal" -o "$target.air"
    xcrun --sdk macosx metallib "$target.air" -o "$target.metallib"
}

for kernel in min max; do
    case "$kernel" in
        min) hash=a25486fc ;;
        max) hash=f5e2b2c4 ;;
    esac
    compile_shader "$cache/0x00000000$hash"_0.spv "$output/$hash"
    "$output/captured_metal_smoke" "$kernel" "$output/$hash.metallib"
done

if (( $# == 4 )); then
    compile_shader "$4/vertex.spv" "$output/depth-vertex"
    compile_shader "$4/fragment-flat.spv" "$output/depth-fragment"
    "$output/captured_metal_smoke" depth "$output/depth-vertex.metallib" "$output/depth-fragment.metallib"
fi
