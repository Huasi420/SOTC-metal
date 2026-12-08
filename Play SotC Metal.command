#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

exec /usr/bin/python3 -B - "$@" <<'PY'
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading

sys.path.insert(0, str(Path.cwd() / "tools"))
from metal_playtest_build import ROOT as root, VERIFIED as verified, build_dependencies
from metal_playtest_build import playtest_config, prepare_playtest

parser = argparse.ArgumentParser(description="Play the current native Metal build of SotC.")
parser.add_argument("--check", action="store_true", help="check the launcher without starting")
args = parser.parse_args()

config = playtest_config()
command = config["command"].copy()
runner, _, host, boot_image, boot, game, seed = map(Path, command[1:8])
dependencies = [*build_dependencies(host), runner, boot_image, game / "eboot.bin", seed / "cache",
                verified / "mask"]
dependencies.extend(boot / name for name in ("cmdline.bin", "content.bin", "patches.bin", "sotc-cpu.bin"))
for path in dependencies:
    if not path.exists():
        parser.exit(1, f"Missing playtest dependency: {path}\n")

if args.check:
    with tempfile.TemporaryDirectory() as directory:
        prepare_playtest(Path(directory), host)
    print("Current guest runtime, renderer, and native hosts built and signatures verified.")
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

    with tempfile.TemporaryDirectory(prefix="session-", dir=playtest) as control:
        control = Path(control)
        command[2], command[3] = prepare_playtest(control, host)
        mask = control / "mask"
        mask.write_bytes((verified / "mask").read_bytes())
        markers = (control / "arm-cpu-replicate", control / "arm-model-page")
        excluded = {
            "BB_PAD_FILE", "BB_PAD_REPLAY", "BB_PASS_STATS", "BB_FRAME_STATS",
            "BB_PIPE_VERIFY", "BB_GUEST_READBACK_STATS", "SOTC_CMD_STATS",
            "BB_SNAPSHOT_TRIGGER",
        }
        env = {k: v for k, v in os.environ.items() if not k.startswith(("BB_", "SOTC_", "MTL_", "DYLD_"))}
        env.update({k: v for k, v in config["env"].items() if k not in excluded})
        env.update(
            BB_TOGGLE_FILE=str(mask),
            SOTC_REPLICATE_CPU_ARM=str(markers[0]),
            SOTC_SHRINE_MODEL_ARM=str(markers[1]),
            SOTC_RELOCATE_SHORT_SSE4A="1",
            SOTC_TERRAIN_TABLE_SYNC_VERIFIED="1",
            BB_NO_UPLOAD_HOISTING="0",
            BB_ANISO="0",
            SOTC_RB_NARROW="512",
            SOTC_BATCH_INDIRECT_RECORDS="1",
            SOTC_NARROW_INDIRECT_RECORDS="1",
            SOTC_BATCH_SHARED_READBACK="1",
            SOTC_PIPELINED_WAIT_REG_MEM="1",
            SOTC_SNAPSHOT_DRAW_ARGS="1",
            SOTC_QUEUE_REPLICATE="1",
            SOTC_STORAGE_EARLY_TESTS="1",
        )
        command[7] = str(profile)
        command[-1] = "0"
        log_path = playtest / "last-playtest.log"
        print(f"Starting 1080p Metal playtest. Close the game window when finished.\nLog: {log_path}", flush=True)
        timer = None

        def arm_tables():
            for marker in markers:
                marker.touch()

        with log_path.open("w", buffering=1) as log, subprocess.Popen(
            command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True,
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
