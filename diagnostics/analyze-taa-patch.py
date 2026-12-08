"""Compare captured TAA channels and evaluate the tonemap branch for the observed patch."""
from pathlib import Path
import json
import sys

import numpy as np

trial = Path(sys.argv[1])
x, y = (445, 593)


def load(name):
    path, = (trial / "scene").glob(name + "-*.raw")
    _, fmt, extent, origin, size, pitch = path.stem.rsplit("-", 5)
    fmt = int(fmt)
    width, height = map(int, extent.split("x"))
    left, top = map(int, origin.split("x"))
    w, h = map(int, size.split("x"))
    dtype, channels = {115: ("<f2", 4), 30: ("u1", 2)}[fmt]
    rows = np.fromfile(path, dtype).reshape(h, int(pitch) // np.dtype(dtype).itemsize)
    return (rows[:, :w * channels].reshape(h, w, channels).astype("float32"),
            (width, height), (left, top))


def highpass_luminance(patch):
    rgb = patch[4:37, 4:37, :3].mean(2)
    return (rgb[1:-1, 1:-1] - (rgb[:-2, 1:-1] + rgb[2:, 1:-1] +
                              rgb[1:-1, :-2] + rgb[1:-1, 2:]) / 4).ravel()


report = {"sample_xy": [x, y]}
a, _, _ = load("post-input0")
report["slot0_alpha_min_max"] = [float(a[..., 3].min()), float(a[..., 3].max())]
if report["slot0_alpha_min_max"][1] < 1:
    report["tonemap_alpha_less_than_one_for_any_sample_in_patch"] = True
if any((trial / "scene").glob("post-input1-*.raw")):
    a, _, (left, top) = load("post-input1")
    report["slot1_tile_rg"] = a[y // 16 - top, x // 16 - left].tolist()
    report["additional_overlay_branch"] = max(report["slot1_tile_rg"]) > 0

out, _, _ = load("taa-output")
next_input, _, _ = load("post-input2")
report["taa_output_diff_texels_vs_tonemap_input"] = int(np.any(out != next_input, axis=2).sum())
rgb_in = load("taa-input0")[0][4:37, 4:37, :3]
rgb_out = out[4:37, 4:37, :3]
pair = np.isfinite(rgb_in) & np.isfinite(rgb_out)
if np.any(pair) and np.dot(rgb_in[pair], rgb_in[pair]):
    gain = float(np.dot(rgb_in[pair], rgb_out[pair]) / np.dot(rgb_in[pair], rgb_in[pair]))
    report["current_color_linear_fit"] = {"gain": gain,
        "rms_residual": float(np.sqrt(np.mean((rgb_out[pair] - gain * rgb_in[pair]) ** 2)))}
expected = highpass_luminance(out)
report["local_contrast"] = {}
for name in ("taa-input0", "taa-input4", "taa-output", "post-input2", "post-output"):
    pixels, _, _ = load(name)
    contrast = highpass_luminance(pixels)
    report["local_contrast"][name] = dict(
        rms=float(np.sqrt(np.mean(contrast ** 2))),
        correlation_with_taa_output=float(np.corrcoef(contrast, expected)[0, 1])
        if contrast.std() and expected.std() else None,
    )
(trial / "taa-patch-analysis.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
