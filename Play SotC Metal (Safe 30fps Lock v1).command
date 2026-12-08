#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

exec /usr/bin/python3 -B - "$@" <<'PY'
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading

root = Path.cwd()
milestone = root / "out/milestones/30fps-lock-v1"
preset_path = milestone / "preset.json"
runtime_bin = milestone / "runtime/sotc-runtime"
host_contents = milestone / "Contents"
mask_src = milestone / "mask"

parser = argparse.ArgumentParser(
    description="Play the frozen safe 30 FPS lock milestone (30fps-lock-v1, never rebuilds)."
)
parser.add_argument("--check", action="store_true", help="verify frozen milestone files and code signatures")
args = parser.parse_args()

if not preset_path.exists():
    parser.exit(1, f"Missing frozen milestone preset: {preset_path}\n")

preset = json.loads(preset_path.read_text())
command = preset["command"].copy()
runner, _, _, boot_image, boot, game, seed = map(Path, command[1:8])

dependencies = [
    preset_path,
    runtime_bin,
    host_contents / "Frameworks/libbbgpu.dylib",
    host_contents / "MacOS/bbgpu-host",
    host_contents / "MacOS/bbgpu-host-macos27",
    mask_src,
    runner,
    boot_image,
    game / "eboot.bin",
    seed / "cache",
]
dependencies.extend(boot / name for name in ("cmdline.bin", "content.bin", "patches.bin", "sotc-cpu.bin"))
for path in dependencies:
    if not path.exists():
        parser.exit(1, f"Missing frozen milestone dependency: {path}\n")

if args.check:
    for bin_path in (
        runtime_bin,
        host_contents / "Frameworks/libbbgpu.dylib",
        host_contents / "MacOS/bbgpu-host",
        host_contents / "MacOS/bbgpu-host-macos27",
    ):
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(bin_path)], check=True)
    print("Frozen milestone 30fps-lock-v1 binaries, preset, and code signatures verified (no rebuild).")
    raise SystemExit(0)

playtest = root / "out/playtest-metal"
playtest.mkdir(exist_ok=True)
profile = playtest / "profile"
with (playtest / "session.lock").open("a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.exit(1, "A Metal playtest is already open.\n")

    if not profile.exists():
        with tempfile.TemporaryDirectory(dir=playtest) as staging:
            staged_profile = Path(staging) / "profile"
            subprocess.run(["/bin/cp", "-cR", str(seed), str(staged_profile)], check=True)
            staged_profile.rename(profile)

    with tempfile.TemporaryDirectory(prefix="session-safe-30fps-v1-", dir=playtest) as control:
        control = Path(control)
        command[2] = str(runtime_bin)
        command[3] = str(host_contents)
        mask = control / "mask"
        mask.write_bytes(mask_src.read_bytes())
        markers = (control / "arm-cpu-replicate", control / "arm-model-page")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BB_", "SOTC_", "MTL_", "DYLD_"))}
        env.update(preset["env"])
        env.update(
            BB_TOGGLE_FILE=str(mask),
            SOTC_REPLICATE_CPU_ARM=str(markers[0]),
            SOTC_SHRINE_MODEL_ARM=str(markers[1]),
        )
        command[7] = str(profile)
        command[-1] = "0"
        log_path = playtest / "last-playtest-30fps-lock-v1.log"
        print(
            "Starting frozen safe milestone: 30fps-lock-v1 (1080p Metal, never rebuilds).\n"
            f"Close the game window when finished.\nLog: {log_path}",
            flush=True,
        )
        timer = None

        def arm_tables():
            for marker in markers:
                marker.touch()

        with log_path.open("w", buffering=1) as log, subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        ) as game_process:
            try:
                for line in game_process.stdout:
                    log.write(line)
                    if "st_gameflow() starting game" in line and timer is None:
                        timer = threading.Timer(3, arm_tables)
                        timer.start()
                    if line.startswith(("Metal:", "Crash:", "STOP:", "GPU process:", "SotC shader-table sync:")):
                        print(line, end="", flush=True)
            except KeyboardInterrupt:
                if game_process.poll() is None:
                    os.killpg(game_process.pid, signal.SIGTERM)
            finally:
                if timer is not None:
                    timer.cancel()
                    timer.join()
            raise SystemExit(game_process.wait())
PY
