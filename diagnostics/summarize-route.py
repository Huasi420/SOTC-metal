#!/usr/bin/env python3
"""Summarize a 1080p shrine route trial under out/shrine-debug."""
import json
import re
import sys
from pathlib import Path


def summarize(trial_dir: Path) -> None:
    ex = json.loads((trial_dir / "exit.json").read_text()) if (trial_dir / "exit.json").exists() else {}
    flow = ex.get("flow_s")
    lines = (trial_dir / "run.log").read_text(errors="replace").splitlines()

    move_t = None
    configuration = trial_dir / "configuration.json"
    if flow is not None and configuration.is_file():
        pad_steps = json.loads(configuration.read_text()).get("pad_steps", [])
        move_t = next((flow + delay for delay, pad in pad_steps if pad != "replay"), None)
    if move_t is None:
        for line in lines:
            if "Runtime: pad file: buttons 0x0 sticks -1 0 -1 -1" in line:
                move_t = float(line.split()[0])
                break

    print(f"=== {trial_dir.name} ===")
    print(f"exit: {ex}")
    for line in lines:
        if re.search(r"\b(?:Window: \d+x\d+ pixels|Output resolution: \d+x\d+|Snapshot: )", line):
            print(f"  {line.strip()}")

    if (trial_dir / "memory.jsonl").exists():
        mems = [json.loads(x) for x in (trial_dir / "memory.jsonl").read_text().splitlines() if x.strip()]
        if mems:
            max_host = max((m.get("host_rss_kib") or 0) for m in mems) / 1024.0
            max_rt = max((m.get("runtime_rss_kib") or 0) for m in mems) / 1024.0
            max_p = max((m.get("pressure") or 0) for m in mems)
            print(f"process RSS peak: host={max_host:.1f} MiB, runtime={max_rt:.1f} MiB, peak_pressure={max_p}")

    # Parse Metal FPS windows
    for l in lines:
        if "Metal: " in l and "presented frames" in l:
            t = float(l.split()[0])
            if flow is None or t >= flow - 5.0:
                phase = "pre-flow" if (flow is None or t < flow) else ("move+" if (move_t and t >= move_t) else "opening")
                print(f"  [{phase:7s}] {l.strip()}")

    # Parse Frame stats + Frame timeline + Frame pacing
    for i, l in enumerate(lines):
        if "Frame stats:" in l:
            t = float(l.split()[0])
            if flow is not None and t >= flow:
                phase = "move+" if (move_t and t >= move_t) else "opening"
                print(f"  [{phase:7s}] {l.strip()}")
                for j in (i + 1, i + 2):
                    if j < len(lines) and ("Frame timeline" in lines[j] or "Frame pacing" in lines[j]):
                        print(f"            {lines[j].strip()}")

    # Parse BB fast readbacks
    print("--- Readbacks (post-flow) ---")
    for l in lines:
        if "BB fast readbacks:" in l or "BB guest readbacks:" in l or l.strip().endswith(")" ) and "fault page" in l:
            t = float(l.split()[0])
            if flow is None or t >= flow - 2.0:
                print(f"  {l.strip()}")

    # Memory / staging drains
    drains = [l for l in lines if "staging submitted after" in l]
    buckets = [l for l in lines if "allocation buckets" in l]
    mems = [l for l in lines if "Scene capture: memory " in l]
    print(f"--- Memory probes: drains={len(drains)}, bucket_samples={len(buckets)}, drain_mem={len(mems)} ---")
    for l in buckets[-6:]:
        print(f"  {l.strip()}")
    if mems:
        print(f"  last drain mem: {mems[-1].strip()}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        p = Path(arg)
        if not p.is_absolute():
            p = Path("out/shrine-debug") / arg
        summarize(p)
