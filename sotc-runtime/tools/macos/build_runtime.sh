#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
set -euo pipefail
if [[ $# != 3 || $1 != /* || $2 != /* || $3 != /* ]]; then
    echo "Usage: bash $0 /absolute/tools /absolute/donor/Contents /absolute/output" >&2; exit 2
fi
tools=$1; contents=$2; out=$3
cd "$(dirname "$0")/../.."
mkdir -p "$out"/{obj,tmp,modules}
export TMPDIR="$out/tmp/" CLANG_MODULE_CACHE_PATH="$out/modules"
flags=(-arch x86_64 -mmacosx-version-min=15.4 -O1 -gline-tables-only -I. -Isrc)
objects=()
compile() {
    local compiler=$1 source=$2 key="${2##*/}"
    local object="$out/obj/$(basename "$(dirname "$source")")-$key.o"
    shift 2
    "$compiler" "${flags[@]}" "$@" -c "$source" -o "$object"
    objects+=("$object")
}
for source in gpu/sotc/{cpu_patches,dwarf,sotc_patches}.cpp gpu/shadps4/common/{decoder,signal_context}.cpp gpu/shim/common/{assert,logging/log}.cpp; do
    compile clang++ "$source" -std=c++23 -Igpu/shim -Igpu/shadps4 -Igpu/third_party/xbyak \
        -I"$tools/fmt/include" -I"$tools/zydis/include" -I"$tools/zydis/dependencies/zycore/include" \
        -DZYDIS_STATIC_BUILD -DZYCORE_STATIC_BUILD
done
compile clang++ "$tools/fmt/src/format.cc" -std=c++20 -I"$tools/fmt/include"
for source in third_party/LibAtrac9/C/src/*.c; do compile clang "$source" -std=c99 -w; done
for source in src/{probe,runtime,runtime_*,macos_*,gpu_process}.c; do
    compile clang "$source" -std=c11 -I"$tools/sdl-headers/include"
done
clang++ "${flags[@]}" "${objects[@]}" "$tools/zydis-build/libZydis.a" "$tools/zydis-build/zycore/libZycore.a" \
    -Wl,-dead_strip -Wl,-export_dynamic -Wl,-pagezero_size,0x1000 \
    -L"$contents/Frameworks" -Wl,-rpath,"$contents/Frameworks" -framework CoreFoundation -lbbgpu -lSDL3.0 -o "$out/sotc-runtime"

# The donor dylib resolves these callbacks from its executable at runtime. A
# missing wait/flip callback otherwise surfaces as a null call during gameplay.
LC_ALL=C nm -arch x86_64 -m "$contents/Frameworks/libbbgpu.dylib" |
    awk '/dynamically looked up/ {print $3}' | LC_ALL=C sort -u >"$out/obj/gpu-imports.txt"
LC_ALL=C nm -gjU "$out/sotc-runtime" | LC_ALL=C sort -u >"$out/obj/host-exports.txt"
missing=$(LC_ALL=C comm -23 "$out/obj/gpu-imports.txt" "$out/obj/host-exports.txt")
if [[ -n "$missing" ]]; then
    echo "Missing GPU runtime callbacks" >&2
    echo "$missing" >&2
    exit 1
fi
