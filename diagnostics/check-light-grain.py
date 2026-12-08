"""Compare live lighting inputs and diffuse output in one foreground patch."""
import json
import sys
from pathlib import Path

import numpy as np

trial = Path(sys.argv[1])
scene = trial / "scene"

def patch(name, dtype, channels):
    matches = list(scene.glob(f"{name}-*-41x41-*.raw"))
    if len(matches) != 1:
        return None
    path = matches[0]
    pitch = int(path.stem.rsplit("-", 1)[-1])
    rows = np.fromfile(path, dtype).reshape(41, pitch // np.dtype(dtype).itemsize)
    return rows[:, :41 * channels].reshape(41, 41, channels)[4:37, 4:37]

def contrast(values):
    return values[1:-1, 1:-1] - (values[:-2, 1:-1] + values[2:, 1:-1] +
                                values[1:-1, :-2] + values[1:-1, 2:]) / 4

def correlation(left, right):
    if left.std() and right.std():
        return float(np.corrcoef(left.ravel(), right.ravel())[0, 1])
    return None

def rms(values):
    return float(np.sqrt(np.mean(values ** 2)))

normal_word = patch("light-input-7", "<u4", 1)[..., 0]
gbuffer_normal = patch("shrine-gbuffer1", "<u4", 1)[..., 0]
x = (normal_word & 4095) / 2047.5 - 1
y = ((normal_word >> 12) & 4095) / 2047.5 - 1
z = 1 - np.abs(x) - np.abs(y)
normal = np.stack([np.where(z < 0, (1 - np.abs(y)) * np.sign(x), x),
                   np.where(z < 0, (1 - np.abs(x)) * np.sign(y), y), z], axis=-1)
normal /= np.linalg.norm(normal, axis=-1, keepdims=True)

def luminance(name):
    return patch(name, "<f2", 4)[..., :3].astype("f4").mean(2)

before = luminance("light-before-0")
diffuse = luminance("light-after-0")
scene_color = luminance("light-after-1")
final_diffuse = luminance("shrine-lighting")
light_contrast = contrast(diffuse - before)
diffuse_mean = float(diffuse[1:-1, 1:-1].mean())
diffuse_rms = rms(contrast(diffuse))
normal_contrast = contrast(normal)
report = {
    "gbuffer1_equals_bound_slot7": bool(np.array_equal(normal_word, gbuffer_normal)),
    "diffuse_before_rms": rms(contrast(before)),
    "diffuse_after_rms": diffuse_rms,
    "diffuse_after_mean": diffuse_mean,
    "diffuse_rms_to_mean": diffuse_rms / diffuse_mean if diffuse_mean else None,
    "scene_minus_diffuse_rms": rms(contrast(scene_color - diffuse)),
    "lighting_pass_to_final_diffuse_correlation": correlation(light_contrast,
                                                             contrast(final_diffuse)),
    "normal_to_lighting_delta_correlation": [
        correlation(normal_contrast[..., channel], light_contrast) for channel in range(3)
    ],
    "normal_packed_y_zero_words": int(np.count_nonzero(((normal_word >> 12) & 4095) == 0)),
}
terrain_before = patch("terrain-normal-before", "<u4", 1)
terrain_after = patch("terrain-normal-after", "<u4", 1)
if terrain_before is not None and terrain_after is not None:
    before_word = terrain_before[..., 0]
    after_word = terrain_after[..., 0]
    touched = before_word != after_word
    report["terrain_changed_texels"] = int(touched.sum())
    report["terrain_texels_persisting_into_light"] = int((touched & (after_word == normal_word)).sum())
    report["terrain_texels_with_zero_y_written"] = int(
        (touched & (((after_word >> 12) & 4095) == 0)).sum()
    )
(trial / "light-grain.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
