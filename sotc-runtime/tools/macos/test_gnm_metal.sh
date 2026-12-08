#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
set -euo pipefail
if [[ $# != 2 || $1 != /* || $2 != /* ]]; then
    echo "Usage: bash $0 /absolute/path/to/donor/Contents /absolute/output" >&2
    exit 2
fi
contents=$1
out=$2
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"/{tmp,profile,modules}
export TMPDIR="$out/tmp/" CLANG_MODULE_CACHE_PATH="$out/modules" XDG_CACHE_HOME="$out/profile/cache"
export BB_GPU_USER_DIR="$out/profile"
export BB_GPU_HOST="$contents/MacOS/bbgpu-host" BB_CONFIG="$out/profile/graphics.ini"
cd "$repo"
exports=(runtime_disabled_optimizations runtime_fault_recover runtime_thread_attach_host runtime_errno
         runtime_tsc_frequency runtime_process_time_counter runtime_process_time_us runtime_memory_clamp
         runtime_memory_gpu_protect runtime_memory_region runtime_memory_vma_info runtime_memory_read_backing
         runtime_memory_set_gpu_hooks runtime_memory_write_backing)
flags=()
for name in "${exports[@]}"; do flags+=("-Wl,-exported_symbol,_$name"); done
xcrun clang -O1 -g0 -arch x86_64 -mmacosx-version-min=15.4 -Wall -Wextra -Werror -I. -Isrc \
    src/{runtime,runtime_kernel,runtime_memory,runtime_thread,runtime_sotc,macos_tls,gpu_process}.c \
    tools/macos/gnm_metal_smoke.c -Wl,-dead_strip -Wl,-pagezero_size,0x1000 "${flags[@]}" \
    -L"$contents/Frameworks" -Wl,-rpath,"$contents/Frameworks" -lbbgpu -o "$out/gnm_metal_smoke"
cd "$out"
arch -x86_64 "$out/gnm_metal_smoke" "$out/profile"
