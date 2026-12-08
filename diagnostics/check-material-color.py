"""Compare the R32Uint G-buffer target immediately around one material draw."""
from pathlib import Path
import json
import sys

import numpy as np

scene = Path(sys.argv[1])
def target(name):
    match = list(scene.glob(f"material-{name}-*-R32Uint-*.raw"))
    if len(match) != 1:
        raise SystemExit(f"Expected one R32Uint material-{name} target, found {len(match)}")
    path = match[0]
    _, _, address, extent, _, pitch = path.stem.split("-")
    width, height = map(int, extent.split("x"))
    return address, np.fromfile(path, "<u4").reshape(height, int(pitch)//4)[:, :width]

address, before = target("before")
after_address, after = target("after")
if address != after_address or before.shape != after.shape:
    raise SystemExit("Material snapshots use different attachments.")

result = dict(address=address, width=before.shape[1], height=before.shape[0],
              changed_texels=int(np.count_nonzero(before != after)),
              unique_before=int(np.unique(before).size), unique_after=int(np.unique(after).size))
final = list(scene.glob(f"gbuffer0-{address}-*-R32Uint-*.raw"))
if final:
    same = np.fromfile(final[0], "<u4").reshape(before.shape)
    result["changed_texels_retained"] = int(np.count_nonzero((before != after) & (same == after)))
(scene/"material-color.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
