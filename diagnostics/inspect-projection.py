"""Compare precisely the projection DWORDs read by the shader table walker."""
import json
from pathlib import Path
import struct
import sys

scene = Path(sys.argv[1])
indices = [*range(32, 48), 80, 81]
def view(path, offsets):
    if not path.exists():
        return None
    data = path.read_bytes()
    return [f"{struct.unpack_from('<I', data, n*4)[0]:08x}" for n in offsets]

cpu = view(scene / "one-projection-cpu.bin", [n-32 for n in indices])
gpu = view(scene / "one-projection-gpu.bin", [n-32 for n in indices])
flat = view(scene / "one-binding3.bin", list(range(26,44)))
results = {"guest_dwords":indices,"cpu":cpu,"gpu":gpu,"flat":flat}
if cpu and gpu:
    results["changed_guest_dwords"]=[n for n,c,g in zip(indices,cpu,gpu) if c!=g]
if cpu and flat:
    results["flat_matches_cpu"] = flat == cpu
(scene / "projection-comparison.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
