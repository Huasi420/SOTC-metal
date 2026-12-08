"""Identify when the normal patch first acquires the values consumed by lighting."""
import json
import re
import sys
from pathlib import Path

import numpy as np

trial = Path(sys.argv[1])
scene = trial / "scene"

def read(path):
    pitch = int(path.stem.rsplit("-", 1)[-1])
    return np.fromfile(path, "<u4").reshape(41, pitch // 4)[4:37, 4:37]

(final_path,) = scene.glob("light-input-7-*-41x41-*.raw")
final = read(final_path)
draw_log = []
for line in (scene / "normal-owner-draws.tsv").read_text().splitlines():
    ordinal, draw, vertex, fragment, count, address = line.split()
    draw_log.append((int(ordinal), int(draw), vertex, fragment, int(count), address))

binding = re.search(r"light slot=7 guest=0x([0-9a-f]+)", (trial / "run.log").read_text())
assert binding, "The lighting pass did not log its normal texture address"
target_address = binding[1]
eligible_ordinals = {draw[0] for draw in draw_log if draw[-1] == target_address}
samples = [(max(n for n, *_ in draw_log) + 1, final_path)]
for path in scene.glob("normal-owner-*-*.raw"):
    match = re.match(r"normal-owner-(\d+)-", path.name)
    if match and int(match[1]) in eligible_ordinals:
        samples.append((int(match[1]), path))

previous = None
last = 0
changes = []
for ordinal, path in sorted(samples):
    pixels = read(path)
    if previous is None or np.any(pixels != previous):
        candidates = [
            dict(ordinal=n, draw=draw, vertex=vs, fragment=ps, count=count, address=address)
            for n, draw, vs, ps, count, address in draw_log
            if last <= n < ordinal and address == target_address
        ]
        changes.append(dict(
            before_ordinal=ordinal,
            center=hex(int(pixels[16, 16])),
            matching_final_texels=int(np.count_nonzero(pixels == final)),
            changed_texels=int(np.count_nonzero(pixels != previous)) if previous is not None else None,
            candidates=candidates
        ))
    previous = pixels
    last = ordinal
(trial / "normal-owner.json").write_text(json.dumps(changes, indent=2) + "\n")
for change in changes:
    print({k: v for k, v in change.items() if k != "candidates"})
    print("  shaders", sorted({(d["vertex"], d["fragment"]) for d in change["candidates"]}))
