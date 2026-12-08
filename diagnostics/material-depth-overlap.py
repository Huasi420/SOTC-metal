"""Measure same-frame overlap between the selected depth and material draws."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

scene = Path(sys.argv[1])
def attachment(prefix, fmt):
    path, = scene.glob(f"{prefix}-*-{fmt}-*.raw")
    _, extent, _, stride = path.stem.rsplit("-", 4)[1:]
    width, height = map(int, extent.split("x"))
    return np.fromfile(path, "<u4").reshape(height, int(stride) // 4)[:, :width]

depth_before = attachment("one-before", "D32SfloatS8Uint")
depth_after = attachment("one-after", "D32SfloatS8Uint")
color_before = attachment("material-before", "R32Uint")
color_after = attachment("material-after", "R32Uint")
assert depth_before.shape == depth_after.shape == color_before.shape == color_after.shape
depth_values = depth_after.view("<f4")
depth = np.isfinite(depth_values) & (depth_values != 0) & (depth_before != depth_after)
color = color_before != color_after
both = depth & color
report = {
    "depth_changed_to_nonzero": int(np.count_nonzero(depth)),
    "depth_nonzero_after": int(np.count_nonzero(np.isfinite(depth_values) & (depth_values != 0))),
    "material_changed": int(np.count_nonzero(color)),
    "changed_by_both": int(np.count_nonzero(both)),
    "material_changed_outside_depth": int(np.count_nonzero(color & ~depth)),
}
mask = np.zeros((*depth.shape, 3), dtype=np.uint8)
mask[depth] = (0, 129, 180)
mask[color] = (225, 115, 30)
mask[both] = (100, 220, 100)
Image.fromarray(mask).save(scene / "material-depth-overlap.png")
(scene / "material-depth-overlap.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
