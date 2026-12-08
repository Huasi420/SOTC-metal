import json
import sys
from pathlib import Path

import numpy as np

scene = Path(sys.argv[1])
report = {}
for f in sorted(scene.glob("*.pairs")):
    target = f.name.split(".")[0]
    pair = np.fromfile(f, "<u4").reshape(-1, 2)
    direct, copied = pair.T
    host = np.fromfile(next(scene.glob(target+"-*.raw")), "<u4", count=len(pair))
    def values(a):
        v, c = np.unique(a, return_counts=True)
        return {hex(int(k)): int(n) for k,n in zip(v[:12],c[:12])}
    report[target] = dict(
        metadata=f.with_suffix(".pairs.txt").read_text(),
        texture=values(direct), gpu_blit=values(copied), original_cpu_blit=values(host),
        texture_vs_gpu_blit=int((direct != copied).sum()),
        gpu_blit_vs_host=int((host != copied).sum()), row=0, width=len(pair))
(scene / "paired-readback.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report,indent=2))
