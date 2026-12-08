"""Follow one game-content pixel through the matched 1080p attachment captures."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

run = Path(sys.argv[1])
x, y = map(int, sys.argv[2:4])
assert 0 <= x < 1920 and 0 <= y < 1080
scene = run / "scene"
summary = {"pixel_xy": [x, y], "region_radius_px": 4, "attachments": {}}
for name in ("one-before", "one-after", "depth-prepass", "scene-depth", "material-before",
             "material-after", "gbuffer0", "gbuffer1", "gbuffer2", "gbuffer3", "lighting",
             "scene-color", "pre-hud"):
    paths = list(scene.glob(name + "-*.raw"))
    if len(paths) != 1:
        continue
    path = paths[0]
    _, extent, fmt, pitch = path.stem.rsplit("-", 4)[1:]
    width, height = map(int, extent.split("x"))
    assert (width, height) == (1920, 1080)
    dtype = "<f2" if fmt == "R16G16B16A16Sfloat" else "<f4" if fmt.startswith("D32") else "<u4"
    channels = 4 if dtype == "<f2" else 1
    values = np.fromfile(path, dtype).reshape(height, int(pitch) // np.dtype(dtype).itemsize)
    values = values[:, :width * channels].reshape(height, width, channels)
    value = values[y, x]
    local = values[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5]
    if dtype == "<u4":
        summary["attachments"][name] = {"value": f"0x{value[0]:08x}",
                                        "unique_words_nearby": int(np.unique(local).size)}
    else:
        summary["attachments"][name] = {"value": value.tolist()}
window = run / "macos-content.png"
if window.exists():
    with Image.open(window) as im:
        im = im.convert("RGB")
        assert im.size == (1920, 1080)
        summary["window_rgb"] = list(im.getpixel((x, y)))
        draw = ImageDraw.Draw(im)
        draw.rectangle((x - 18, y - 18, x + 18, y + 18), outline="#ff3f4d", width=4)
        im.resize((960, 540)).save(run / "foreground-pixel-preview.jpg", quality=91)
(run / "foreground-pixel.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
