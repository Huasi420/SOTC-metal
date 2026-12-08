#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
set -euo pipefail
if [[ $# != 2 || "$2" != /* ]]; then
    echo "Usage: bash $0 /path/to/boot-linked.bin /absolute/output/directory" >&2
    exit 2
fi
repo="$(cd "$(dirname "$0")/../.." && pwd)"
boot=$1
out=$2
mkdir -p "$out/tmp"
export TMPDIR="$out/tmp/"
flags=(-arch x86_64 -mmacosx-version-min=15.4 -std=c11 -Wall -Wextra -Werror
       -I"$repo" -I"$repo/src")

for source in probe runtime_thread; do
    xcrun --sdk macosx clang "${flags[@]}" -c "$repo/src/$source.c" -o "$out/$source.o"
done
xcrun --sdk macosx clang "${flags[@]}" \
    "$repo/src/macos_image.c" "$repo/src/macos_tls.c" "$repo/src/runtime_memory.c" \
    "$repo/tools/macos/loader_smoke.c" -Wl,-pagezero_size,0x1000 -o "$out/loader_smoke"
arch -x86_64 "$out/loader_smoke" "$boot"
