"""Find the SRT operations that produced the selected model-buffer descriptor."""
import json
from pathlib import Path
import re
import struct
import sys

s = Path(sys.argv[1])
meta = (s / "one-draw.txt").read_text()
walker = (s / "one-srt-walker.bin").read_bytes()
sharp = re.findall(r"^sharp 1 word (\d+) (flat|immediate)\[(\d+)\]=(0x[\da-f]+)$", meta, re.M)
names = ("end imm load_flat add sub mul shl shr and or xor not umin umax bfe "
         "push_ptr_imm push_ptr_expr copy_imm copy_expr pop_ptr").split()
stack = []
all_ops = []
writers = []
for number, (word,a,b) in enumerate(struct.iter_unpack("<3I", walker[4:])):
    kind = names[word & 0x7fffffff]
    op = dict(instruction=number, op=kind, a=a, b=b, fault_zeroed=bool(word>>31))
    all_ops.append(op)
    if kind.startswith("push_ptr"):
        stack.append(op)
    elif kind == "pop_ptr":
        stack.pop()
    elif kind.startswith("copy"):
        if any(typ=="flat" and int(index)==b for _,typ,index,_ in sharp):
            writers.append(dict(destination=b, producer=op, pointer_load_path=stack.copy()))
result = dict(sharp_words=sharp, matching_writes=writers,
              fault_zeroed_operations=[op for op in all_ops if op["fault_zeroed"]],
              instructions=all_ops)
(s / "sharp-source-analysis.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!="instructions"},indent=2))
