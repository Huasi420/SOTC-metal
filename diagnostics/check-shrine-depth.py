"""Count changed depth texels and preserve a displayable depth image."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

scene = Path(sys.argv[1])
names = ("one-before", "one-after", "depth-prepass", "scene-depth")
stats = {}
data = {}
for key in names:
    path = next(scene.glob(key+"-*.raw"), None)
    if path is None:
        continue
    shape = path.name.split("-D32")[0].rsplit("-", 1)[1]
    width, height = map(int, shape.split("x"))
    stride = int(path.stem.rsplit("-",1)[1])//4
    a = np.fromfile(path, "<f4").reshape(height, stride)[:,:width]
    data[key] = a
    finite = np.isfinite(a)
    covered = finite & (a != 0)
    stats[key] = dict(width=width, height=height, finite=int(finite.sum()),
                      depth_nonzero=int(covered.sum()),
                      min_written=float(a[covered].min()) if covered.any() else None,
                      max_written=float(a[covered].max()) if covered.any() else None)
    image = np.zeros(a.shape, np.uint8)
    if covered.any():
        image[covered] = np.uint8(48 + 207*a[covered]/a[covered].max())
    Image.fromarray(image).save(scene/(key+".png"))
if "one-before" in data and "one-after" in data:
    stats["selected_draw_changed_depth_texels"] = int(np.count_nonzero(data["one-before"]!=data["one-after"]))
(scene/"depth-coverage.json").write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
