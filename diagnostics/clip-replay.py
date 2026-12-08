"""Run the original vertex calculations in a bounded, isolated Metal dispatch."""
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

d = Path(sys.argv[1])
scene = d / "scene"
root = Path.cwd()
tools = root / "out/shrine-debug/tools"
converted = d / "shaders"
converted.mkdir(exist_ok=True)
orig = root / "out/shrine-debug/metal-reference-draw/shaders"
indices = [i[0] for i in struct.iter_unpack("<H", (scene / "one-indices.bin").read_bytes())]
if (max(indices)*3 + 3)*4 > (scene/"one-binding0.bin").stat().st_size:
    raise SystemExit("Position sample cannot cover these indices.")
results = {}
for path in sorted(orig.glob("metal-*1fecb550*.metal")):
    source = path.read_text()
    source = re.sub(r"\s*\[\[.*?\]\]", "", source)
    source = source.replace("vertex main0_out main0(", "static inline main0_out main0(")
    vx, model, flat = re.search(r"const device (_\d+)& ssbo_1, const device (_\d+)& ssbo_2, const device (_\d+)& srt_flatbuf",source).groups()
    instance = ", 0" if "uint gl_BaseInstance)" in source else ""
    source += f"""
kernel void replay(constant AuxData& push [[buffer(0)]], const device {vx}& positions [[buffer(1)]],
                   const device {model}& model [[buffer(2)]], const device {flat}& flat [[buffer(3)]],
                   const device ushort* indices [[buffer(4)]], device float4* out [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {{
    out[i] = main0(push, positions, model, flat, indices[i], 0{instance}).gl_Position;
}}
"""
    msl = converted / path.name
    out = converted / (path.stem+".clip.bin")
    msl.write_text(source)
    cmd = [str(tools/"clip-replay"), str(msl), str(scene), str(out)]
    subprocess.run(cmd,check=True)
    clips = list(struct.iter_unpack("<4f",out.read_bytes()))
    results[path.name] = dict(command=cmd, invocations=len(clips), unique_clip_positions=len(set(clips)),
                              w_zero=sum(c[3]==0 for c in clips),
                              finite=sum(all(map(math.isfinite,c)) for c in clips),
                              inside_clip_volume=sum(w>0 and abs(x)<=w and abs(y)<=w and 0<=z<=w
                                                     for x,y,z,w in clips),
                              first_clip_position=[v if math.isfinite(v) else str(v) for v in clips[0]])
(d/"clip-replay.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
