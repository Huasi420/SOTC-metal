#!/usr/bin/env python3
"""Reproduce the 1080p SotC shrine route and summarize performance, readbacks, and memory."""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


def swap_mib() -> float:
    out = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    amount, unit = re.search(r"used\s*=\s*([\d.]+)([MGT])", out).groups()
    return float(amount) * {"M": 1.0, "G": 1024.0, "T": 1048576.0}[unit]


def pressure_level() -> int:
    out = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
    ).strip()
    return int(out) if out.isdigit() else 0


def process_rss_kib(host_pid: int) -> dict:
    host = subprocess.run(
        ["/bin/ps", "-p", str(host_pid), "-o", "ppid=,rss="],
        capture_output=True, text=True, check=False,
    ).stdout.split()
    if len(host) != 2:
        return {}
    guest = subprocess.run(
        ["/bin/ps", "-p", host[0], "-o", "rss="],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    return {
        "host_rss_kib": int(host[1]) if host[1].isdigit() else None,
        "runtime_pid": int(host[0]) if host[0].isdigit() else None,
        "runtime_rss_kib": int(guest) if guest.isdigit() else None,
    }


def prepare_host_from_build(root: Path, base_host: Path, dest_contents: Path) -> Path:
    ninja = root / "tools/python/bin/ninja"
    build = root / "tools/native-build/gpu"
    subprocess.run([str(ninja), "-C", str(build), "-j", "4", "libbbgpu.dylib"], check=True)
    if dest_contents.exists():
        subprocess.run(["/bin/rm", "-rf", str(dest_contents)], check=True)
    subprocess.run(["/bin/cp", "-cR", str(base_host), str(dest_contents)], check=True)
    framework = dest_contents / "Frameworks/libbbgpu.dylib"
    replacement = framework.with_suffix(".new")
    subprocess.run(
        ["/usr/bin/lipo", str(framework), "-replace", "arm64",
         str(build / "libbbgpu.dylib"), "-output", str(replacement)],
        check=True,
    )
    replacement.replace(framework)
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(framework)], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", str(framework)], check=True)
    host_build = root / "metal-renderer/scripts/macos/build_split_host.sh"
    subprocess.run(["/bin/bash", str(host_build), str(dest_contents)], check=True)
    return dest_contents


def wait_for_file(path: Path, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists() and path.stat().st_size > 0:
            return True
        time.sleep(0.1)
    return False


def publish_control(path: Path, content: str) -> None:
    pending = path.with_name(path.name + ".pending")
    pending.write_text(content)
    pending.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_name", help="Directory name under out/shrine-debug")
    parser.add_argument("--host-dir", help="Existing host Contents directory to use instead of building")
    parser.add_argument("--runtime", type=Path, help="Guest runtime executable to test")
    parser.add_argument("--boot-dir", default="boot-1080", help="Boot config dir under out/shrine-debug (default: boot-1080)")
    parser.add_argument("--build-host", help="Prepare and save host Contents under out/shrine-debug/<name>/Contents")
    parser.add_argument("--profile-from", default="trial-free-400-07", help="Profile seed under out/shrine-debug")
    parser.add_argument("--cache-from", help="Use only the shader cache from a second trial")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env override")
    parser.add_argument("--duration-after-flow", type=float, default=35.0)
    parser.add_argument("--arm-delay", type=float, default=3.0)
    parser.add_argument("--idle-snap-delay", type=float, default=15.0)
    parser.add_argument("--move-delay", type=float, default=19.0)
    parser.add_argument("--move-duration", type=float, default=4.0)
    parser.add_argument("--move-snap-delay", type=float, default=27.0)
    parser.add_argument("--pad-replay", type=Path,
                        help="Replay a custom pad recording at gameflow unless pad steps are supplied")
    parser.add_argument("--pad-step", action="append", default=[], metavar="SECONDS:INPUT",
                        help="Replace the default move with timed pad input after gameflow")
    parser.add_argument("--extra-snap-delay", action="append", type=float, default=[],
                        help="Capture additional views at these times after gameflow")
    parser.add_argument("--swap-guard-mb", type=float, default=768.0)
    parser.add_argument("--pressure-guard", type=int, default=4)
    parser.add_argument("--no-memory-probe", action="store_true")
    parser.add_argument("--timeout", type=float, default=175.0)
    args = parser.parse_args()
    if args.pad_replay and not args.pad_replay.is_file():
        parser.error(f"Pad replay file missing: {args.pad_replay}")

    pad_steps = []
    for step in args.pad_step:
        when, separator, pad = step.partition(":")
        try:
            delay = float(when)
        except ValueError:
            delay = -1
        if not separator or not pad or not 0 <= delay < args.duration_after_flow:
            parser.error(f"Invalid --pad-step: {step!r}")
        pad_steps.append((delay, pad))
    if pad_steps:
        pad_steps.sort(key=lambda step: step[0])
    elif args.pad_replay:
        pad_steps = [(0.0, "replay")]
    else:
        pad_steps = [(args.move_delay, "ly=0"),
                     (args.move_delay + args.move_duration, "replay")]
    if any(not 0 <= t < args.duration_after_flow for t in args.extra_snap_delay):
        parser.error("--extra-snap-delay must be within the gameplay window")
    extra_times = sorted(set(args.extra_snap_delay))

    root = Path.cwd()
    dbg = root / "out/shrine-debug"
    trial = dbg / args.trial_name
    if trial.exists():
        raise SystemExit(f"Trial already exists: {trial}")
    if args.host_dir:
        host_contents = Path(args.host_dir).expanduser()
        if not host_contents.is_absolute():
            from_trial_dir = dbg / host_contents
            if len(host_contents.parts) == 1 and not (root / host_contents).is_dir():
                host_contents = from_trial_dir
            else:
                host_contents = root / host_contents
        if (host_contents / "Contents").is_dir():
            host_contents /= "Contents"
        if not (host_contents / "MacOS/bbgpu-host").is_file():
            parser.error(f"GPU host missing under {host_contents}")

    profile_src = dbg / args.profile_from / "profile"
    if not profile_src.is_dir():
        parser.error(f"Profile seed missing at {profile_src}")

    cache_src = dbg / args.cache_from / "profile/cache" if args.cache_from else None
    if cache_src is not None and not cache_src.is_dir():
        parser.error(f"Shader cache missing at {cache_src}")

    trial.mkdir(parents=True)
    base_host = dbg / "shrine-register-mask-host-020442/Contents"
    if not args.host_dir and args.build_host:
        host_dir = dbg / args.build_host
        host_dir.mkdir(parents=True, exist_ok=True)
        host_contents = prepare_host_from_build(root, base_host, host_dir / "Contents")
    elif not args.host_dir:
        host_contents = prepare_host_from_build(root, base_host, trial / "host/Contents")

    profile_dst = trial / "profile"
    if cache_src is None:
        subprocess.run(["/bin/cp", "-cR", str(profile_src), str(profile_dst)], check=True)
    else:
        profile_dst.mkdir()
        files = [str(p) for p in profile_src.iterdir() if p.name != "cache"]
        subprocess.run(["/bin/cp", "-cR", *files, str(cache_src), str(profile_dst)], check=True)

    mask_path = trial / "mask"
    mask_path.write_text("1729382806666084352\n")  # bits 39, 59, 60

    pad_neutral = trial / "pad-neutral.txt"
    pad_neutral.write_text("0 0 128 128 128 128 0 0\n180000 0 128 128 128 128 0 0\n")
    pad_control = trial / "pad-control.txt"
    if args.pad_replay:
        pad_neutral.write_bytes(args.pad_replay.read_bytes())
    pad_control.write_text("\n" if args.pad_replay else "replay\n")

    arm_cpu = trial / "arm-cpu-replicate"
    arm_model = trial / "arm-model-page"
    snap_trig = trial / "snapshot.trig"

    cfg = {
        "SOTC_METAL_DEMAND_BUFFERS": "1",
        "BB_METAL_ARCHIVE": "0",
        "BB_READBACKS": "2",
        "BB_DRAW_PIPE": "1",
        "SOTC_PIPELINED_REPLICATE": "1",
        "SOTC_PIPELINED_MODEL_SYNC": "1",
        "SOTC_PIPELINED_REPLICATE_NARROW": "1",
        "BB_PREP_WORKERS": "0",
        "BB_ARENA_LAYOUT": "runs",
        "BB_ARENA_GUARD_MB": "1",
        "SOTC_LIMIT_UNBOUNDED_READS": "1",
        "SOTC_STAGING_CACHE_MB": "256",
        "SOTC_STAGING_BURST_MB": "384",
        "SOTC_PROBE_VS": "0x1fecb550",
        "SOTC_PROBE_COUNT": "12195",
        "SDL_MAC_BACKGROUND_APP": "0",
        "SDL_WINDOW_ACTIVATE_WHEN_SHOWN": "1",
        "BB_GPU_LOG": "warning",
        "SOTC_OUTPUT_RES": "1920x1080",
        "SOTC_PROBE_PACKED_FACADE": "1",
        "SOTC_PROBE_PACKED_TERRAIN": "1",
        "SOTC_REPLICATE_CPU": "1",
        "BB_NO_UPLOAD_HOISTING": "1",
        "BB_METAL_HAZARD_TRACKING": "1",
        "BB_PASS_STATS": "1",
        "BB_GUEST_READBACK_STATS": "1",
        "BB_FRAME_STATS": "1",
        "SOTC_CMD_STATS": "1",
        "SOTC_METAL_FRAME_STATS": "1",
        "BB_GNM_TRACE": "0",
        "SOTC_RB_NARROW": "64",
        "BB_PIPE_VERIFY": "32768",
        "SOTC_REPLICATE_FREE_MAX_BYTES": "400",
        "BB_HOT_PAGES": "0",
        "BB_TOGGLE_FILE": str(mask_path),
        "SOTC_REPLICATE_CPU_ARM": str(arm_cpu),
        "SOTC_SHRINE_MODEL_ARM": str(arm_model),
        "BB_SNAPSHOT_TRIGGER": str(snap_trig),
        "BB_PAD_FILE": str(pad_control),
        "BB_PAD_REPLAY": str(pad_neutral),
    }
    if not args.no_memory_probe:
        cfg["SOTC_PROBE_MEMORY"] = "1"
    for item in args.env:
        if "=" not in item:
            raise SystemExit(f"Invalid --env {item!r}, expected KEY=VALUE")
        k, v = item.split("=", 1)
        if v == "__UNSET__":
            cfg.pop(k, None)
        else:
            cfg[k] = v

    runner = root / "sotc-runtime/tools/macos/run_runtime.sh"
    runtime = args.runtime.expanduser().resolve() if args.runtime else dbg / "runtime-signed-check"
    boot_linked = root.parent / "SotC CrossOver Support/Project/work/upstream-win/SotC-PC/out/boot-linked.bin"
    boot_dir = dbg / args.boot_dir
    game_dir = root.parent / "Bottles/sotc/drive_c/Program Files (x86)/DODI-Repacks/Shadow of the Colossus/Game"
    cmd = [
        "/bin/bash", str(runner), str(runtime), str(host_contents),
        str(boot_linked), str(boot_dir), str(game_dir), str(profile_dst),
        "--timeout", str(int(args.timeout)),
    ]

    (trial / "configuration.json").write_text(
        json.dumps(
            {
                "env": cfg,
                "command": cmd,
                "profile_source": str(profile_src),
                "cache_source": str(cache_src) if cache_src is not None else None,
                "arm_delay_s": args.arm_delay,
                "idle_snap_delay_s": args.idle_snap_delay,
                "move_delay_s": args.move_delay,
                "move_duration_s": args.move_duration,
                "move_snap_delay_s": args.move_snap_delay,
                "duration_after_flow_s": args.duration_after_flow,
                "pad_steps": pad_steps,
                "extra_snap_delays_s": extra_times,
            },
            indent=2,
        )
    )

    env = {k: v for k, v in os.environ.items() if not k.startswith(("BB_", "SOTC_", "MTL_", "DYLD_"))}
    env.update(cfg)

    t0 = time.monotonic()
    swap_base = swap_mib()
    peak_swap = 0.0
    peak_pressure = pressure_level()
    flow_s = None
    host_pid = None
    done_ev = threading.Event()

    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
    )

    def reader():
        nonlocal flow_s, host_pid
        with (trial / "run.log").open("w", buffering=1) as log:
            for raw in proc.stdout:
                line = raw.decode(errors="replace")
                dt = time.monotonic() - t0
                if line.startswith("GPU process: host pid "):
                    parts = line.split()
                    if len(parts) >= 5 and parts[4].isdigit():
                        host_pid = int(parts[4])
                if "st_gameflow() starting game" in line and flow_s is None:
                    flow_s = dt
                log.write(f"{dt:.3f} {line}")
        done_ev.set()

    threading.Thread(target=reader, daemon=True).start()

    armed = False
    next_pad_step = 0
    next_snapshot = 0
    stop_reason = "process ended"
    last_mem_t = -1.0

    idle_png = trial / "vegetation-start.png"
    move_png = trial / "present.png"
    extra_snapshots = [(t, trial / f"terrain-{i + 1:02}.png") for i, t in enumerate(extra_times)]
    snapshots = sorted(
        [(args.idle_snap_delay, idle_png), (args.move_snap_delay, move_png), *extra_snapshots],
        key=lambda snapshot: snapshot[0],
    )

    try:
        while not done_ev.wait(0.2):
            dt = time.monotonic() - t0
            sg = max(0.0, swap_mib() - swap_base)
            peak_swap = max(peak_swap, sg)
            pl = pressure_level()
            peak_pressure = max(peak_pressure, pl)

            if host_pid and (dt - last_mem_t >= 1.0 or sg > args.swap_guard_mb * 0.75 or pl >= 2):
                last_mem_t = dt
                rec = {"seconds": round(dt, 2), "swap_growth_mib": round(sg, 2), "pressure": pl}
                rec.update(process_rss_kib(host_pid))
                with (trial / "memory.jsonl").open("a") as mf:
                    mf.write(json.dumps(rec) + "\n")

            if args.pressure_guard and pl >= args.pressure_guard:
                stop_reason = f"macOS memory pressure guard (level {pl})"
                break
            if args.swap_guard_mb and sg > args.swap_guard_mb:
                stop_reason = f"{int(args.swap_guard_mb)} MiB swap growth guard"
                break
            if dt > args.timeout - 2.0:
                stop_reason = "wall timeout"
                break

            if flow_s is not None:
                since_flow = dt - flow_s
                if not armed and since_flow >= args.arm_delay:
                    arm_cpu.touch()
                    arm_model.touch()
                    armed = True
                while next_pad_step < len(pad_steps) and since_flow >= pad_steps[next_pad_step][0]:
                    publish_control(pad_control, pad_steps[next_pad_step][1] + "\n")
                    next_pad_step += 1
                if (next_snapshot < len(snapshots) and not snap_trig.exists()
                        and since_flow >= snapshots[next_snapshot][0]):
                    publish_control(snap_trig, str(snapshots[next_snapshot][1]) + "\n")
                    next_snapshot += 1
                if since_flow >= args.duration_after_flow:
                    stop_reason = "planned gameplay duration"
                    break
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(4)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        done_ev.wait(2)
        captured = {p for _, p in snapshots if p.is_file() and p.stat().st_size}
        exit_info = {
            "flow_s": flow_s,
            "elapsed_s": time.monotonic() - t0,
            "exit": proc.returncode if proc.returncode is not None else 0,
            "stop": stop_reason,
            "peak_swap_growth_mib": round(peak_swap, 2),
            "peak_pressure": peak_pressure,
            "idle_capture": idle_png in captured,
            "capture": move_png in captured,
            "extra_captures": [p.name for _, p in extra_snapshots if p in captured],
        }
        (trial / "exit.json").write_text(json.dumps(exit_info, indent=2))
        print(json.dumps(exit_info, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
