"""Inspect the bytes used by the two cached vertex variants for the selected draw."""
import json
import struct
import sys
from pathlib import Path

scene = Path(sys.argv[1])
word = lambda b, n: struct.unpack_from("<I", b, n*4)[0]
flat = (scene / "one-binding3.bin").read_bytes()
push = (scene / "one-push.bin").read_bytes()
matrix = (scene / "one-binding1.bin").read_bytes()
indices = (scene / "one-indices.bin").read_bytes()
positions = (scene / "one-binding0.bin").read_bytes()
index_values = set(i[0] for i in struct.iter_unpack("<H", indices))
vertex_bias = (word(push, 20) & 255) // 4
model_bias = ((word(push, 20) >> 8) & 255) // 4
projection = struct.unpack_from("<18f", flat, 26*4)

result = {"descriptor_set":0, "position_binding":0, "model_binding":1, "flat_constants_binding":3,
          "position_dword_bias":vertex_bias, "model_dword_bias":model_bias, "projection_dwords_26_to_43":list(projection),
          "position_sample_bytes":len(positions), "indexed_positions_in_sample":sum((idx*3 + vertex_bias + 3)*4 <= len(positions) for idx in index_values)}
for name, model in [("native_permutation_0",0),("native_permutation_1",word(flat,2)&65535)]:
    off=(model*32 + model_bias)*4
    data={"instance":model,"transform_byte_offset":off}
    if off + 48 <= len(matrix):
        values=struct.unpack_from("<12f",matrix,off)
        data["transform_rows"]=[list(values[n:n+4]) for n in (0,4,8)]
        data["all_zero"]=not any(values)
        if data["all_zero"]:
            w=projection[41-26]
            data["constant_clip_position_for_finite_vertices"]=[projection[29-26]+projection[42-26]*w,
                projection[33-26]+projection[43-26]*w,projection[37-26],w]
    result[name]=data
(scene/"transform-analysis.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
