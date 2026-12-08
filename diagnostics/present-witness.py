from pathlib import Path
import os,json,subprocess,sys,signal,time,threading,re,shlex
base=Path.cwd(); dbg=base/'out/shrine-debug'; trial=dbg/sys.argv[1];trial.mkdir()
profile=trial/'profile'; scene=trial/'scene';scene.mkdir()
subprocess.run(['/bin/cp','-cR',str(base/'out/boot-metal/profile'),str(profile)],check=True)
mask=trial/'mask';mask.write_text(str(1<<39|1<<59|1<<60)+'\n')
cfg=dict(SOTC_METAL_DEMAND_BUFFERS='1',BB_METAL_ARCHIVE='0',BB_READBACKS='2',BB_DRAW_PIPE='0',BB_PREP_WORKERS='0',BB_TOGGLE_FILE=str(mask),BB_ARENA_LAYOUT='runs',BB_ARENA_GUARD_MB='1',SOTC_LIMIT_UNBOUNDED_READS='1',SOTC_STAGING_CACHE_MB='256',SOTC_SCENE_CAPTURE_DIR=str(scene),SOTC_HOLD_PRESENT='1',SOTC_VERIFY_READBACK='1',SOTC_READBACK_WITNESS='1',SDL_MAC_BACKGROUND_APP='0',SDL_WINDOW_ACTIVATE_WHEN_SHOWN='1',BB_GPU_LOG='warning',SOTC_OUTPUT_RES='640x360')
env={k:v for k,v in os.environ.items() if not k.startswith(('BB_','SOTC_','MTL_','DYLD_'))}; env.update(cfg)
support=base.parent/'SotC CrossOver Support'
cmd=list(map(str,['/bin/bash',base/'sotc-runtime/tools/macos/run_runtime.sh',dbg/'runtime-signed-check',dbg/'host/Contents',support/'Project/work/upstream-win/SotC-PC/out/boot-linked.bin',support/'boot',base.parent/'Bottles/sotc/drive_c/Program Files (x86)/DODI-Repacks/Shadow of the Colossus/Game',profile,'--timeout','120']))
(trial/'configuration.json').write_text(json.dumps(dict(env=cfg,command=cmd,max_captured_frames=1,max_capture_bytes=64*1024**2),indent=2))
def swap():
 s=subprocess.check_output(['sysctl','-n','vm.swapusage'],text=True);n,u=re.search(r'used\s*=\s*([\d.]+)([MGT])',s).groups();return float(n)*{'M':1,'G':1024,'T':1048576}[u]
t0=time.monotonic();before=swap();flow=None;pid=None;end=threading.Event();armed=False
p=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
def read():
 global flow,pid
 with (trial/'run.log').open('w',buffering=1) as log:
  for line in p.stdout:
   s=line.decode(errors='replace');t=time.monotonic()-t0
   if s.startswith('GPU process: host pid'):pid=int(s.split()[4])
   if 'st_gameflow() starting game' in s and flow is None:flow=t
   if (('Scene capture' in s or 'st_gameflow' in s) or log.tell()<1000000) and not s.startswith(('GPU runs','  run ','  past the last run','GPU arena: buffer ')):log.write(f'{t:.3f} {s}')
 end.set()
threading.Thread(target=read,daemon=True).start()
try:
 while not end.wait(.2):
  t=time.monotonic()-t0
  if t>117 or swap()-before>160 or sum(f.stat().st_size for f in scene.iterdir())>64*1024**2:break
  if flow is not None and not armed and t>flow+8:(scene/'arm-scene').touch();armed=True
  if (scene/'present.png').exists() and (scene/'presented.txt').exists() and pid:
   time.sleep(.45)
   wins=json.loads(subprocess.check_output([dbg/'tools/window-inventory',str(pid)]));(trial/'windows.json').write_text(json.dumps(wins,indent=2))
   for w in wins:
    b=w['bounds'];ww,hh=b['Width'],b['Height']
    if w['visible'] and w['layer']==0 and ww>=300 and hh>=160 and w['title'].startswith('SHADOW OF THE COLOSSUS') and abs(hh-ww*9/16)<65:
     subprocess.run(['/usr/sbin/screencapture','-x','-o','-l',str(w['id']),str(scene/f"window-{w['id']}.png")],timeout=4)
     for n in range(2):
      time.sleep(.5)
      subprocess.run(['/usr/sbin/screencapture','-x','-R',f"{int(b['X'])},{int(b['Y']+hh-ww*9/16)},{int(ww)},{int(ww*9/16)}",str(scene/f"screen-{n}.png")],timeout=3)
   (scene/'window.done').touch();time.sleep(.5);break
finally:
 try:os.killpg(p.pid,signal.SIGTERM)
 except ProcessLookupError:pass
 try:p.wait(4)
 except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
 end.wait(2)
 (trial/'exit.json').write_text(json.dumps(dict(host_pid=pid,flow_s=flow,elapsed_s=time.monotonic()-t0,exit=p.returncode,armed=armed),indent=2))
