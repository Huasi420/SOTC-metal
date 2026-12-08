#!/bin/bash
set -euo pipefail

if [[ $# != 1 || ! -f "$1/Frameworks/libbbgpu.dylib" ]]; then
    echo "Usage: build_split_host.sh <absolute app Contents path with libbbgpu.dylib>" >&2
    exit 2
fi

contents="$1"
cd "$(dirname "$0")/../.."
host_cc=(/usr/bin/clang -arch arm64 -mmacosx-version-min=15.4 -std=c11 -O2 -g
    -Wall -Wextra -Werror -I. host/main.c host/host_runtime.c
    -L"$contents/Frameworks" -lbbgpu -Wl,-rpath,@executable_path/../Frameworks
    -framework CoreFoundation)
host="$contents/MacOS/bbgpu-host.new"
reserved_host="$contents/MacOS/bbgpu-host-macos27.new"
"${host_cc[@]}" -o "$host"
reservation=(host/guest_reservation.s -Wl,-segaddr,__GUESTRSV,0x7000000000
    -Wl,-segprot,__GUESTRSV,---,--- -o "$reserved_host")
reservation_size() {
    /usr/bin/otool -l "$reserved_host" |
        awk '/segname __GUESTRSV/ { found=1 } found && /vmsize/ { print $2; exit }'
}
"${host_cc[@]}" "${reservation[@]}"
if [[ "$(reservation_size)" != 0x0000008c00000000 ]]; then
    "${host_cc[@]}" "${reservation[@]}" -Wl,-ld_classic
    [[ "$(reservation_size)" == 0x0000008c00000000 ]]
fi
for executable in "$host" "$reserved_host"; do
    /usr/bin/codesign --force --sign - "$executable"
    /usr/bin/codesign --verify "$executable"
    mv -f "$executable" "${executable%.new}"
done
