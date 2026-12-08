"""Decode the diagnostic tag separately on each observer; inspect non-tag image data."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

trial = Path(sys.argv[1])
scene = trial / "scene"
source_text = (scene / "presented.txt").read_text()
serial = int(re.search(r"serial=(\d+)", source_text).group(1))
reference = np.array(Image.open(scene / "present.png").convert("RGB")).astype(float)
result = {}
for path in sorted([scene / "present.png", *scene.glob("window-*.png"), *scene.glob("screen-*.png")]):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    height = w * 9 // 16
    im = im.crop((0, h - height, w, h))
    if im.size != (reference.shape[1], reference.shape[0]):
        im = im.resize((reference.shape[1], reference.shape[0]), Image.Resampling.BOX)
    a = np.asarray(im, dtype=float)
    # Middle 4 scanlines of a self-clocking black/white pattern.
    stripe = a[26:30, 24:280].mean(axis=(0, 2)).reshape(32, 8)
    diff = stripe[:, 1:3].mean(axis=1) - stripe[:, 5:7].mean(axis=1)
    detected = int(sum(1 << i for i, v in enumerate(diff) if v > 0)) if min(abs(diff)) > 100 else None
    area = np.s_[40:reference.shape[0]-25, 32:reference.shape[1]-32]
    bright_a = a[area].mean(axis=2) > 5
    bright_b = reference[area].mean(axis=2) > 5
    result[path.name] = dict(size=[w, h], content=[0, h-height, w, height],
        serial=detected, tag_min_contrast=float(min(abs(diff))), matches=detected == serial,
        central_bright_pixels=int(bright_a.sum()), drawable_bright_pixels=int(bright_b.sum()),
        common_bright_pixels=int((bright_a & bright_b).sum()))
    if path.name.startswith("window-"):
        im.save(trial / "macos-content.png")
output = dict(callback=source_text.strip(), observers=result)
(trial / "presentation-match.json").write_text(json.dumps(output, indent=2))
print(json.dumps(output, indent=2))
