#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
set -euo pipefail
if [[ $# -lt 6 ]]; then
    echo "Usage: bash $0 /absolute/runtime /absolute/donor/Contents /absolute/boot-linked.bin /absolute/boot-config-dir /absolute/game-dir /absolute/test-profile [extra runtime flags]" >&2
    exit 2
fi
binary=$1; contents=$2; image=$3; boot=$4; game=$5; profile=$6; shift 6
for path in "$binary" "$contents" "$image" "$boot" "$game" "$profile"; do
    [[ "$path" == /* ]] || { echo 'Paths must be absolute' >&2; exit 2; }
done
[[ -x "$binary" && -x "$contents/MacOS/bbgpu-host" && -f "$game/eboot.bin" ]]
mkdir -p "$profile"/{tmp,cache}
export TMPDIR="$profile/tmp/" XDG_CACHE_HOME="$profile/cache"
export BB_GPU_USER_DIR="$profile" BB_GPU_HOST="$contents/MacOS/bbgpu-host" BB_CONFIG="$profile/graphics.ini"
export ROSETTA_ADVERTISE_AVX=1 SOTC_OUTPUT_RES="${SOTC_OUTPUT_RES:-640x360}"
cd "$profile"
exec arch -x86_64 "$binary" "$image" --sotc-cpu "$boot/sotc-cpu.bin" \
    --content-profile "$boot/content.bin" --patches "$boot/patches.bin" --sotc-cmdline "$boot/cmdline.bin" \
    --app0 "$game" --user "$profile" "$@"
