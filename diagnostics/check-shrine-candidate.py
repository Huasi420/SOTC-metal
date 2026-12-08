"""Report shader barriers and façade bindings from a native 1080p shrine capture."""
from pathlib import Path
from collections import defaultdict
import json
import re
import struct
import sys
import numpy as np

trial = Path(sys.argv[1])
scene = trial / "scene"
log = (trial / "run.log").read_text()
report = json.loads((trial / "exit.json").read_text())
bindings = defaultdict(dict)
pattern = r"facade draw=(\d+) slot=(\d+) guest=(0x[\da-f]+|0)"
for draw, slot, address in re.findall(pattern, log):
    bindings[draw][slot] = int(address, 0)
report["facade_bindings"] = {
    draw: {"total": len(slots), "nonzero": sum(map(bool, slots.values()))}
    for draw, slots in bindings.items()
}
for draw, result in report["facade_bindings"].items():
    samples = {}
    for when in ("before", "after"):
        matches = list(scene.glob(f"facade-{draw}-{when}-g0-*-41x41-*.raw"))
        if len(matches) != 1:
            continue
        pitch = int(matches[0].stem.rsplit("-", 1)[-1])
        patch = np.fromfile(matches[0], "<u4").reshape(41, pitch // 4)
        samples[when] = patch[:, :41]
    if "before" in samples and "after" in samples:
        result["changed_gbuffer0_texels"] = int(np.count_nonzero(samples["before"] != samples["after"]))
        result["gbuffer0_center_before"] = hex(int(samples["before"][20, 20]))
        result["gbuffer0_center_after"] = hex(int(samples["after"][20, 20]))

report["producer_events"] = re.findall(r'SotC replicate HLE: ([^\n]+)', log)
refresh_pattern = r"texture bank refresh at shader=(0x[\da-f]+) in (\d+) us"
report["texture_bank_refreshes"] = [
    {"shader": shader, "elapsed_us": int(elapsed)}
    for shader, elapsed in re.findall(refresh_pattern, log)
]
burst_pattern = r"staging submitted after (\d+) MiB grew in one tick, wait=(\d+) us"
report["staging_submissions"] = [
    {"growth_mib": int(growth), "wait_us": int(wait)}
    for growth, wait in re.findall(burst_pattern, log)
]
view_pattern = r"TAA slot=(\d+) address=(0x[\da-f]+|0) extent=(\d+x\d+) metal_fmt=(\d+)"
report["taa_views"] = {
    slot: {"guest_address": address, "extent": extent, "metal_format": int(fmt)}
    for slot, address, extent, fmt in re.findall(view_pattern, log)
}
if (scene / "taa-live.spv").exists():
    words = [word for word, in struct.iter_unpack("<I", (scene / "taa-live.spv").read_bytes())]
    count = 0
    offset = 5
    while offset < len(words):
        size = words[offset] >> 16
        assert size and offset + size <= len(words)
        count += (words[offset] & 0xffff) == 224
        offset += size
    report["live_taa_control_barriers"] = count
# Measure the captured 33x33 interior using the same four-neighbor filter
# as the earlier TAA audit.
for stage in ("taa-input0", "taa-output"):
    patches = list(scene.glob(f"{stage}-115-*-41x41-*.raw"))
    if len(patches) != 1:
        continue
    patch = patches[0]
    pitch = int(patch.stem.rsplit("-", 1)[-1])
    rows = np.fromfile(patch, "<f2").reshape(41, pitch // 2)
    luminance = rows[:, :164].reshape(41, 41, 4)[4:37, 4:37, :3].astype("f4").mean(2)
    neighbors = (luminance[:-2, 1:-1] + luminance[2:, 1:-1] +
                 luminance[1:-1, :-2] + luminance[1:-1, 2:]) / 4
    contrast = luminance[1:-1, 1:-1] - neighbors
    report[f"{stage}_contrast_rms"] = float(np.sqrt(np.mean(contrast ** 2)))
for name in ("gbuffer0", "lighting-after"):
    files = list(scene.glob(f"{name}-*-1920x1080-*.raw"))
    if len(files) != 1:
        continue
    path = files[0]
    if name == "gbuffer0":
        data = np.fromfile(path, "<u4").reshape(1080, -1)[:, :1920]
        report["facade_gbuffer0_at_960_320"] = hex(int(data[320, 960]))
    else:
        data = np.fromfile(path, "<f2").reshape(1080, -1)[:, :7680].reshape(1080, 1920, 4)
        report["facade_lighting_rgb_at_960_320"] = data[320, 960, :3].tolist()
        report["lit_pixels"] = int(np.any(data[:, :, :3] != 0, axis=2).sum())
(trial / "shrine-verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
