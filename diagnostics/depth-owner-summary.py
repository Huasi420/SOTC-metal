"""Find the last sampled change to a scene depth texel and its candidate draws."""
from pathlib import Path
import json
import struct
import sys

scene = Path(sys.argv[1])
with (scene / "depth-owner-samples.tsv").open() as file:
    samples = [line.split() for line in file]
with (scene / "depth-owner-draws.tsv").open() as file:
    draws = [line.split() for line in file]
depth_draws = [draw for draw in draws if draw[0] == "depth"]
material_draws = [draw for draw in draws if draw[0] == "material"]
required = [] 
for address in sorted({sample[2] for sample in samples}):
    changes = []
    for sample in sorted((s for s in samples if s[2] == address), key=lambda s: int(s[1])):
        if not changes or changes[-1][0][3] != sample[3]:
            changes.append([sample, sample])
        else:
            changes[-1][1] = sample
    records = []
    for index, (first, last) in enumerate(changes):
        if index == 0:
            continue
        start = int(changes[index-1][1][1])
        end = int(first[1])
        candidates = [draw for draw in depth_draws
                      if draw[7] == address and start <= int(draw[2]) < end]
        signatures = {(draw[5], draw[6]) for draw in candidates}
        matching_material = [draw for draw in material_draws
                             if draw[7] == address and (draw[5], draw[6]) in signatures]
        value = struct.unpack('<f', struct.pack('<I', int(first[3], 16)))[0]
        records.append(dict(value=value, bit_pattern=first[3], first_next_draw=int(first[0]),
                            last_next_draw=int(last[0]), writer_sequence=[start, end],
                            candidates=candidates, matched_material_draws=matching_material))
    required.append(dict(address=address, samples=sum(s[2] == address for s in samples),
                         changes=records))
(scene.parent / "depth-owner-summary.json").write_text(json.dumps(required, indent=2) + "\n")
for item in required:
    print(item['address'], item['samples'], 'samples')
    for event in item['changes'][-10:]:
        print(event['value'], event['writer_sequence'], 'candidates', len(event['candidates']),
              'paired material', len(event['matched_material_draws']))
