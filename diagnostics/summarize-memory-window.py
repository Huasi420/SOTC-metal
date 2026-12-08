"""Summarize one bounded 1080p capture without combining shared-memory counters."""
import json
from pathlib import Path
import re
import sys

trial = Path(sys.argv[1])
config = json.loads((trial / "configuration.json").read_text())
exit_record = json.loads((trial / "exit.json").read_text())
samples = [
    json.loads(line) for line in (trial / "memory.jsonl").read_text().splitlines()
]
pattern = re.compile(
    r"^([\d.]+) Scene capture: memory phase=(\w+) metal_allocated_mib=([\d.]+) "
    r"resident_buffers_mib=([\d.]+) submitted=(\d+) completed=(\d+)$", re.MULTILINE
)
phases = [
    dict(seconds=float(t), phase=phase, metal_allocated_mib=float(allocated),
         tracked_resident_buffers_mib=float(resident), current_tick=int(current),
         completed_tick=int(done))
    for t, phase, allocated, resident, current, done
    in pattern.findall((trial / "run.log").read_text())
]
report = {
    "gc_budget_override_mib": config["env"].get("BB_GC_BUDGET_MB"),
    "stop": exit_record["stop"],
    "peak_swap_growth_mib": exit_record["peak_swap_growth_mib"],
    "peak_sampled_host_rss_mib": max(s.get("host_rss_kib", 0) / 1024 for s in samples),
    "peak_sampled_runtime_rss_mib": max((s.get("runtime_rss_kib") or 0) / 1024 for s in samples),
    "last_samples": samples[-3:],
    "metal_phase_samples": phases,
    "tonemap_patch_saved": any((trial / "scene").glob("post-output-*.raw")),
}
(trial / "memory-summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
