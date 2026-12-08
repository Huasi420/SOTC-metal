"""Compare the same screen-space patch from depth prepass through presentation."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

trial = Path(sys.argv[1])
scene = trial / "scene"
report = {}
patch_origin = None
for path in sorted(scene.glob("gap-*.raw")):
    label, fmt, extent, origin, size, pitch = path.stem.rsplit("-", 5)
    x, y = map(int, origin.split("x"))
    width, height = map(int, size.split("x"))
    patch_origin = (x, y, width, height)
    dtype, channels = {"260": ("<f4", 1), "53": ("<u4", 1), "115": ("<f2", 4)}[fmt]
    rows = np.fromfile(path, dtype).reshape(height, int(pitch) // np.dtype(dtype).itemsize)
    data = rows[:, :width * channels].reshape(height, width, channels)
    center = data[height // 2, width // 2]
    entry = {"origin": [x, y], "size": [width, height]}
    if fmt == "53":
        entry.update(center=hex(int(center[0])), distinct_words=int(np.unique(data).size),
                     clear_words=int(np.count_nonzero(data == 0xff000000)))
    elif fmt == "260":
        values = data[..., 0]
        entry.update(center=float(center[0]), depth_min=float(values.min()),
                     depth_max=float(values.max()), depth_nonzero=int(np.count_nonzero(values)))
    else:
        rgb = data[..., :3].astype("f4")
        entry.update(center=rgb[height // 2, width // 2].tolist(),
                     rgb_mean=rgb.mean((0, 1)).tolist(),
                     nonzero_rgb=int(np.count_nonzero(np.any(rgb != 0, axis=2))))
    report[label.removeprefix("gap-")] = entry
if patch_origin and (scene / "present.png").exists():
    x, y, width, height = patch_origin
    image = np.asarray(Image.open(scene / "present.png").convert("RGB"))
    pixels = image[y:y + height, x:x + width]
    report["present"] = {"center": pixels[height // 2, width // 2].tolist(),
                         "rgb_mean": pixels.mean((0, 1)).tolist()}
(trial / "ground-gap.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
