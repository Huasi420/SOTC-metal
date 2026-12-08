"""Measure deferred-light RGB output immediately after the draw and at postprocessing."""
import json
from pathlib import Path
import sys

import numpy as np

scene = Path(sys.argv[1])
stats = {}
for stage in ("lighting-after", "lighting", "scene-color", "pre-hud"):
    files = [p for p in scene.glob(stage + "-*-R16G16B16A16Sfloat-*.raw")
             if p.stem.rsplit("-",4)[0] == stage]
    if len(files) != 1:
        continue
    parts = files[0].stem.rsplit("-", 4)
    width, height = map(int, parts[-3].split("x"))
    stride = int(parts[-1]) // 2
    rgba = np.fromfile(files[0], "<f2").reshape(height, stride)[:, :width*4].reshape(height, width, 4)
    rgb = rgba[:, :, :3]
    finite = np.isfinite(rgb)
    nonzero = np.any((rgb != 0) & finite, axis=2)
    stats[stage] = dict(width=width, height=height, rgb_nonzero_pixels=int(nonzero.sum()),
                        nonfinite_components=int((~finite).sum()),
                        min=float(rgb[finite].min()), max=float(rgb[finite].max()))
(scene/"lighting-values.json").write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
