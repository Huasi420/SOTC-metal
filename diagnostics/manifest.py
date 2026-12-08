import json
import re
from pathlib import Path

root=Path.cwd();d=root/'out/shrine-debug'
for name,capture in [('pattern',True),('pattern-readback',False),('pattern-xcode',True)]:
    r=d/name;file=r/'configuration.json'
    cfg={'device':'Apple M1 Pro','frame':'fixture-0','draw':0,'dimensions':[64,32],
         'format':['R32Uint','Depth32Float_Stencil8'],'primitive':'one full-coverage triangle',
         'color':'13*x + 71*y','depth':'0.75 if (x xor y) is odd, otherwise 0.25',
         'command':[str(d/'tools/readback-fixture'),str(r)],'capture':capture,
         'scope':'command queue, one draw','env':{'MTL_CAPTURE_ENABLED':'1','SOTC_CAPTURE_FIXTURE':'1'} if capture else {},
         'status':'stopped at file ceiling during first trace' if name=='pattern' else 'completed; see readback-results.json'}
    if capture:cfg['per_file_size_limit_bytes']=(16 if name=='pattern' else 256)*1024**2
    file.write_text(json.dumps(cfg,indent=2))
trials=[]
for t in sorted(d.glob('presentation-*')):
    s=t/'scene';m=t/'presentation-match.json';r=s/'readback-results.json';e=t/'exit.json';c=t/'run.log'
    binding=re.findall(r'Scene capture: display (0x[\da-f]+), (\d+) draws including (\d+) G-buffer draws',c.read_text(errors='replace'))
    bounds=json.loads((t/'windows.json').read_text()) if (t/'windows.json').exists() else []
    windows=[w for w in bounds if w['visible'] and w['title'].startswith('SHADOW') and w['bounds']['Height']>100]
    rec={'trial':t.name,'configuration':f'{t.name}/configuration.json','launcher_log':f'{t.name}/run.log','exit':json.loads(e.read_text()) if e.exists() else 'pre-execution stall, SIGKILL pending in kernel',
        'actual_game_windows':windows,'game_frame_ended_at':binding[-1] if binding else None,'actual_captured_files_bytes':sum(p.stat().st_size for p in s.iterdir() if p.is_file())}
    if m.exists():rec['same_frame']=json.loads(m.read_text())
    if r.exists():rec['row_check']=json.loads(r.read_text())
    trials.append(rec)
(d/'trial-index.json').write_text(json.dumps(trials,indent=2))
