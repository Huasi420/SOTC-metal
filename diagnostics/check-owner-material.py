"""Compare the exact shrine texel and the newly nearer surfaces before and after material."""
from pathlib import Path
import json
import sys

import numpy as np

trial = Path(sys.argv[1])
scene = trial / "scene"
def read(prefix, dtype, channels=1):
    path, = scene.glob(f"{prefix}-*-1920x1080-*.raw")
    pitch = int(path.stem.rsplit("-", 1)[1]) // np.dtype(dtype).itemsize
    values = np.fromfile(path, dtype).reshape(1080, pitch)[:, :1920*channels]
    return values.reshape(1080, 1920, channels)

x, y = 960, 620
terrain = read("one-after", "<f4")[:, :, 0]
prepass = read("depth-prepass", "<f4")[:, :, 0]
scene_depth = read("scene-depth", "<f4")[:, :, 0]
near = (terrain > 0) & (prepass > terrain)
targets = [read(f"gbuffer{i}", "<u4")[:, :, 0] for i in range(4)]
empty = np.logical_and.reduce([target == 0xff000000 for target in targets])
lighting = read("lighting-after", "<f2", 4)[:, :, :3]
lit = np.any(lighting != 0, axis=2)
report = dict(
    serial=(scene / "presented.txt").read_text().split()[0],
    pixel=[x, y],
    terrain_depth=float(terrain[y, x]),
    prepass_depth=float(prepass[y, x]),
    material_end_depth=float(scene_depth[y, x]),
    gbuffer_at_pixel=[hex(int(target[y, x])) for target in targets],
    lighting_at_pixel=lighting[y, x].tolist(),
    near_depth_count=int(near.sum()),
    near_depth_lit=int((near & lit).sum()),
    near_depth_all_empty=int((near & empty).sum()),
    nearby_owner_geometry=[row.split() for row in
                           (scene / "depth-owner-draws.tsv").read_text().splitlines()
                           if row.split()[5] == "24780"],
)
(trial / "owner-material.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
