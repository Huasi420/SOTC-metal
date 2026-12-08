"""Compare the spatial structure of an effect across captured attachments and sampled views."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

run = Path(sys.argv[1])
x, y = 445, 593
patch = np.s_[y-16:y+17, x-16:x+17]
scene = run / "scene"


def local_highpass(values):
    """Subtract the mean of four direct neighbors."""
    return values[1:-1, 1:-1] - (values[:-2, 1:-1] + values[2:, 1:-1] +
                                values[1:-1, :-2] + values[1:-1, 2:]) / 4


def luminance(values):
    return values[..., :3].mean(axis=-1) if values.ndim == 3 else values


def color_patch(name):
    path, = scene.glob(name + "-*.raw")
    color = np.fromfile(path, "<f2").reshape(1080, 1920, 4).astype("float32")
    return luminance(color[patch])


with Image.open(scene / "present.png") as image:
    presented = luminance(np.asarray(image.convert("RGB"), dtype=np.float32)[patch] / 255)
final_highpass = local_highpass(presented)
patches = {name: color_patch(name) for name in ("lighting", "scene-color", "pre-hud")
           if any(scene.glob(name + "-*.raw"))}
patches["present"] = presented
report = {"pixel_xy": [x, y], "patch_size": 33, "attachments": {}, "post_inputs": {}}


def statistics(values):
    signal = local_highpass(values).ravel()
    reference = final_highpass.ravel()
    finite = np.isfinite(signal)
    signal = signal[finite]
    reference = reference[finite]
    sigma = float(np.std(signal)) if signal.size else None
    return {"highpass_rms": float(np.sqrt(np.mean(signal * signal))) if signal.size else None,
            "highpass_corr_with_present": float(np.corrcoef(signal, reference)[0, 1])
            if sigma and np.std(reference) else None}


for name, values in patches.items():
    report["attachments"][name] = statistics(values)

# Pixel format values from the local Metal SDK's MTLPixelFormat.h.
formats = {10: ("u1", 1), 25: ("<f2", 1), 30: ("u1", 2), 55: ("<f4", 1),
           65: ("<f2", 2), 70: ("u1", 4), 80: ("u1", 4), 92: ("<u4", 1),
           105: ("<f4", 2), 115: ("<f2", 4), 125: ("<f4", 4)}


def unpack_float(words, shift, mantissa_bits):
    bits = (words >> shift) & ((1 << (mantissa_bits + 5)) - 1)
    exponent = (bits >> mantissa_bits).astype(np.int32)
    mantissa = (bits & ((1 << mantissa_bits) - 1)) / (1 << mantissa_bits)
    value = np.ldexp(mantissa + (exponent != 0), np.maximum(exponent, 1) - 15)
    return np.where(exponent == 31, np.where(mantissa == 0, np.inf, np.nan), value)


def screen_patch(values, width, height, left, top):
    sx = (np.arange(x-16, x+17) + .5) * width / 1920 - .5 - left
    sy = (np.arange(y-16, y+17) + .5) * height / 1080 - .5 - top
    i = np.floor(sx).astype(int)
    j = np.floor(sy).astype(int)
    if min(i.min(), j.min()) < 0 or i.max()+1 >= values.shape[1] or j.max()+1 >= values.shape[0]:
        return None
    ax = (sx - i)[None, :, None]
    ay = (sy - j)[:, None, None]
    return (1-ay) * ((1-ax)*values[j[:,None],i] + ax*values[j[:,None],i+1]) + (
        ay * ((1-ax)*values[j[:,None]+1,i] + ax*values[j[:,None]+1,i+1]))


for path in sorted([*scene.glob("post-*-*.raw"), *scene.glob("taa-*-*.raw")]):
    name, fmt, extent, origin, size, pitch = path.stem.rsplit("-", 5)
    width, height = map(int, extent.split("x"))
    left, top = map(int, origin.split("x"))
    w, h = map(int, size.split("x"))
    fmt = int(fmt)
    entry = {"format": fmt, "extent": [width, height], "captured_rect": [left, top, w, h]}
    if fmt in formats:
        dtype, channels = formats[fmt]
        rows = np.fromfile(path, dtype).reshape(h, int(pitch) // np.dtype(dtype).itemsize)
        values = rows[:, :w * channels].reshape(h, w, channels)
        if fmt == 92:
            words = values[..., 0]
            values = np.stack([unpack_float(words, shift, n)
                               for shift, n in ((0,6),(11,6),(22,5))], axis=-1)
        values = values.astype("float32")
        values = values / 255 if dtype == "u1" else values
        mapped = screen_patch(values, width, height, left, top)
        if mapped is not None:
            for ch, channel in enumerate(mapped.transpose(2, 0, 1)):
                entry[f"channel_{ch}"] = statistics(channel)
            entry["luminance"] = statistics(luminance(mapped))
            patches[name] = luminance(mapped)
        center_x = x * width // 1920 - left
        center_y = y * height // 1080 - top
        entry["center_values"] = values[center_y, center_x].tolist()
    report["post_inputs"][name] = entry

(run / "speckle-data.json").write_text(json.dumps(report, indent=2) + "\n")
tile = 165
sheet = Image.new("RGB", (4 * 185, ((len(patches) + 3) // 4) * 206), "#171b20")
draw = ImageDraw.Draw(sheet)
for i, (name, values) in enumerate(patches.items()):
    x0, y0 = (i % 4) * 185 + 10, (i // 4) * 206
    low, high = np.nanpercentile(values, (5, 95))
    normalized = np.clip((values - low) / (high - low), 0, 1) if high > low else np.zeros_like(values)
    image = Image.fromarray(np.uint8(np.nan_to_num(normalized) * 255)).resize((tile, tile),
                                                                           Image.Resampling.NEAREST)
    sheet.paste(image, (x0, y0 + 27))
    draw.text((x0, y0 + 7), name, fill="white")
sheet.save(run / "speckle-stages.png")
print(json.dumps(report, indent=2))
