"""Run the native SotC build against the external test profile."""
import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

from metal_playtest_build import ROOT, build_dependencies, playtest_config, prepare_playtest
GAME = ROOT.parent / "Bottles/sotc/drive_c/Program Files (x86)/DODI-Repacks/Shadow of the Colossus/Game"
SUPPORT = ROOT.parent / "SotC CrossOver Support"
BUILD = ROOT / "out/boot-metal"
BOOT = SUPPORT / "Project/work/upstream-win/SotC-PC/out/boot-linked.bin"
PROFILE = BUILD / "profile"


def swap_mib():
    usage = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    amount, unit = re.search(r"used\s*=\s*([\d.]+)([MGT])", usage).groups()
    return float(amount) * {"M": 1, "G": 1024, "T": 1048576}[unit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the installation without starting the game")
    parser.add_argument("--validate", action="store_true", help="enable Metal API validation")
    args = parser.parse_args()
    runner = ROOT / "sotc-runtime/tools/macos/run_runtime.sh"
    donor = Path(playtest_config()["command"][3])
    paths = [*build_dependencies(donor), runner, GAME / "eboot.bin", BOOT]
    paths.extend(SUPPORT / "boot" / name for name in ("patches.bin", "content.bin", "cmdline.bin", "sotc-cpu.bin"))
    for path in paths:
        if not path.is_file():
            sys.exit(f"Missing {path}")

    with tempfile.TemporaryDirectory(prefix="test-build-", dir=BUILD) as directory:
        runtime, host = prepare_playtest(Path(directory), donor)
        if args.check:
            print("Current guest runtime, renderer, and native hosts built and signatures verified.")
            return 0
        return run_test(runner, runtime, host, args.validate)


def run_test(runner, runtime, host, validate):
    log_path = ROOT / "logs/last-metal-session.log"
    print(f"Starting a three-minute Metal test. Close the game window to finish early.\nLog: {log_path}", flush=True)
    mask = PROFILE / "sotc-gpu-mask.txt"
    # SotC requires precise readbacks and in-order recording for draw preparation.
    mask.write_text(f"{(1 << 39) | (1 << 59) | (1 << 60)}\n")
    env = dict(os.environ, BB_ARENA_LAYOUT="runs", BB_ARENA_GUARD_MB="1",
               SOTC_METAL_FRAME_STATS="1", SOTC_METAL_DEMAND_BUFFERS="1",
               SOTC_STAGING_CACHE_MB="256", SOTC_LIMIT_UNBOUNDED_READS="1",
               BB_METAL_ARCHIVE="0", BB_READBACKS="2", BB_DRAW_PIPE="0",
               BB_PREP_WORKERS="0", BB_TOGGLE_FILE=str(mask))
    env.pop("BB_ARENA_GIB", None)
    env.pop("BB_ARENA_MIB", None)
    if validate:
        env["MTL_DEBUG_LAYER"] = "1"
    command = ["/bin/bash", runner, runtime, host, BOOT,
               SUPPORT / "boot", GAME, PROFILE, "--timeout", "180"]
    baseline = swap_mib()
    stop = threading.Event()
    stop_reason = []
    with log_path.open("w", buffering=1) as log, subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", start_new_session=True
    ) as game:
        def terminate():
            try:
                os.killpg(game.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

        def monitor():
            deadline = time.monotonic() + 185
            while not stop.wait(1):
                growth = swap_mib() - baseline
                if growth > 160 or time.monotonic() >= deadline:
                    reason = "macOS swap grew by %.0f MiB" % growth if growth > 160 else "the test reached its time limit"
                    stop_reason.append(reason)
                    print(f"Ending the test because {reason}.", flush=True)
                    terminate()
                    return

        watcher = threading.Thread(target=monitor)
        watcher.start()
        try:
            for line in game.stdout:
                if line.startswith(("  run ", "  past the last run:", "GPU runs:", "GPU runs (", "GPU arena: buffer ")):
                    continue
                if log.tell() < 4_000_000:
                    log.write(line)
                if line.startswith(("Metal:", "Crash:", "STOP:", "[MSG-", "GPU process: game window", "GPU process: host lost")) or "failed assertion" in line:
                    print(line, end="", flush=True)
        except KeyboardInterrupt:
            terminate()
        finally:
            stop.set()
            watcher.join()
        result = game.wait()
        if stop_reason:
            log.write(f"Test stopped because {stop_reason[0]}.\n")
            return 2
        return result


if __name__ == "__main__":
    sys.exit(main())
