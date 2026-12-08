from pathlib import Path
import os,json,subprocess,sys,signal,time,threading,re,shlex
base=Path.cwd(); dbg=base/'out/shrine-debug'; trial=dbg/sys.argv[1];trial.mkdir()
profile=trial/'profile'; scene=trial/'scene';scene.mkdir()
cache_profile = next((arg.split('=',1)[1] for arg in sys.argv[4:]
                      if arg.startswith('--profile-from=')), None)
if cache_profile and (Path(cache_profile).name != cache_profile or cache_profile in ('.', '..')):
 raise SystemExit('Use the name of an existing shrine-debug trial.')
profile_source = dbg/cache_profile/'profile' if cache_profile else base/'out/boot-metal/profile'
subprocess.run(['/bin/cp','-cR',str(profile_source),str(profile)],check=True)
mask=trial/'mask'
disabled_optimizations=1 << 39
if '--hoist-copies' not in sys.argv[4:]:
 disabled_optimizations |= (1 << 59) | (1 << 60)
mask.write_text(str(disabled_optimizations)+'\n')
cfg=dict(SOTC_METAL_DEMAND_BUFFERS='1',BB_METAL_ARCHIVE='0',BB_READBACKS='2',BB_DRAW_PIPE='0',BB_PREP_WORKERS='0',BB_TOGGLE_FILE=str(mask),BB_ARENA_LAYOUT='runs',BB_ARENA_GUARD_MB='1',SOTC_LIMIT_UNBOUNDED_READS='1',SOTC_STAGING_CACHE_MB='256',SOTC_SCENE_CAPTURE_DIR=str(scene),SOTC_HOLD_PRESENT='1',SOTC_VERIFY_READBACK='1',SOTC_READBACK_WITNESS='1',SOTC_PROBE_VS=sys.argv[2],SOTC_PROBE_COUNT=sys.argv[3],SDL_MAC_BACKGROUND_APP='0',SDL_WINDOW_ACTIVATE_WHEN_SHOWN='1',BB_GPU_LOG='warning',SOTC_OUTPUT_RES='960x540')
boot=dbg/'boot-1080'
boot_override = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                      if arg.startswith('--boot-from=')), None)
if boot_override:
 if not re.fullmatch(r'[a-zA-Z0-9_-]+', boot_override):
  raise SystemExit('Use an existing boot directory name under shrine-debug.')
 boot=dbg/boot_override

gc_budget = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                  if arg.startswith('--gc-budget-mib=')), None)
if gc_budget is not None:
 if not gc_budget.isdecimal() or int(gc_budget) <= 0:
  raise SystemExit('Texture collector budget must be a positive integer in MiB.')
 cfg['BB_GC_BUDGET_MB']=gc_budget
if '--720-control' in sys.argv[4:]:
 boot=base.parent/'SotC CrossOver Support'/'boot'
 cfg['SOTC_OUTPUT_RES']='640x360'
if '--sync-shader-tables' in sys.argv[4:]:
 cfg['SOTC_SYNC_SHADER_TABLES']='1'
for model_mode in ('observe', 'substitute', 'material-control', 'material-reuse', 'material-fragment'):
 if f'--model-{model_mode}' in sys.argv[4:]:
  cfg.update(SOTC_SYNC_SHADER_TABLES='1', SOTC_TRACE_TABLE_PRODUCERS='1',
             SOTC_PROBE_MODEL_DESCRIPTOR=model_mode)
post_observe = '--observe-post' in sys.argv[4:]
if '--taa-barriers' in sys.argv[4:]:
 cfg['SOTC_PROBE_TAA_BARRIERS']='1'
if '--taa-no-history' in sys.argv[4:]:
 cfg['SOTC_PROBE_TAA_NO_HISTORY']='1'
if '--taa-inputs' in sys.argv[4:]:
 cfg['SOTC_TAA_INPUTS']='1'
if post_observe:
 cfg['SOTC_OBSERVE_POST']='1'
if post_observe or '--post-inputs' in sys.argv[4:]:
 cfg['SOTC_PROBE_POST_INPUTS']='1'
if '--sync-material' in sys.argv[4:]:
 cfg['SOTC_SYNC_MATERIAL']='1'
if '--split-packed-facade' in sys.argv[4:]:
 cfg['SOTC_PROBE_PACKED_FACADE']='1'
if '--split-packed-terrain' in sys.argv[4:]:
 cfg['SOTC_PROBE_PACKED_TERRAIN']='1'
if '--flat-terrain-control' in sys.argv[4:]:
 cfg['SOTC_PROBE_FLAT_TERRAIN']='1'
if '--metal-safe-math' in sys.argv[4:]:
 cfg['BB_MSL_SAFE_MATH']='1'
normal_range = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                     if arg.startswith('--normal-range=')), None)
if normal_range is not None:
 match = re.fullmatch(r'(\d+):(\d+)', normal_range)
 if not match:
  raise SystemExit('Normal range must be start:end.')
 start, end = map(int, match.groups())
 if not 1 <= start <= end <= 8192 or end - start > 128:
  raise SystemExit('Normal range must cover at most 129 draws within 1 to 8192.')
 cfg['SOTC_SHRINE_NORMAL_RANGE']=normal_range
if '--normal-owner' in sys.argv[4:] or normal_range is not None:
 cfg['SOTC_SHRINE_NORMAL_OWNER']='1'
if '--light-inputs' in sys.argv[4:]:
 cfg['SOTC_SHRINE_LIGHT_INPUTS']='1'
if '--sync-lighting' in sys.argv[4:]:
 cfg['SOTC_SYNC_LIGHTING']='1'
if '--cpu-table-producer' in sys.argv[4:] or '--late-cpu-table-producer' in sys.argv[4:]:
 cfg['SOTC_REPLICATE_CPU']='1'
if '--early-model-producer' in sys.argv[4:]:
 cfg['SOTC_REPLICATE_CPU_EARLY_MODEL']='1'
if '--preserve-startup-page' in sys.argv[4:]:
 cfg['SOTC_REPLICATE_CPU_PRESERVE_STARTUP_PAGE']='1'
table_limit = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                    if arg.startswith('--cpu-table-limit-kib=')), None)
if table_limit is not None:
 if not table_limit.isdecimal() or not 1 <= int(table_limit) <= 8192:
  raise SystemExit('CPU table limit must be 1 to 8192 KiB.')
 cfg['SOTC_REPLICATE_CPU_LIMIT_KIB']=table_limit
if '--small-cpu-tables' in sys.argv[4:]:
 cfg['SOTC_REPLICATE_CPU_SMALL_TABLES']='1'
if '--late-cpu-table-producer' in sys.argv[4:]:
 cfg['SOTC_REPLICATE_CPU_ARM']=str(trial/'arm-cpu-replicate')
if '--live-model-page' in sys.argv[4:]:
 cfg['SOTC_SHRINE_MODEL_ARM']=str(trial/'arm-model-page')
if '--expand-tables' in sys.argv[4:]:
 cfg['SOTC_EXPAND_SHADER_TABLES']='1'
if '--share-tables' in sys.argv[4:]:
 cfg['SOTC_SHARE_SHADER_TABLES']='1'
depth_owner = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                    if arg.startswith('--depth-owner=')), None)
if depth_owner is not None:
 if not depth_owner.isdecimal() or not 1 <= int(depth_owner) <= 32:
  raise SystemExit('Depth-owner sample stride must be 1 to 32 draws.')
 cfg['SOTC_SHRINE_DEPTH_OWNER']=depth_owner
depth_texel = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                    if arg.startswith('--depth-texel=')), None)
if depth_texel is not None:
 if not re.fullmatch(r'[0-9]+,[0-9]+',depth_texel) or any(
         int(value) >= extent for value,extent in zip(depth_texel.split(','),(1920,1080))):
  raise SystemExit('Use an x,y depth texel inside 1920x1080.')
 cfg['SOTC_SHRINE_DEPTH_TEXEL']=depth_texel
ground_texel = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                     if arg.startswith('--ground-texel=')), None)
if ground_texel is not None:
 if not re.fullmatch(r'[0-9]+,[0-9]+', ground_texel) or any(
         int(value) >= extent for value,extent in zip(ground_texel.split(','),(1920,1080))):
  raise SystemExit('Use an x,y ground texel inside 1920x1080.')
 cfg['SOTC_SHRINE_GROUND_TEXEL']=ground_texel
if '--shrine-table-producer' in sys.argv[4:]:
 cfg['SOTC_SHRINE_TABLE_PRODUCER']='1'
staging_burst = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                      if arg.startswith('--staging-burst-mib=')), None)
if staging_burst is not None:
 if not staging_burst.isdecimal() or not 16 <= int(staging_burst) <= 16384:
  raise SystemExit('Staging burst budget must be 16 to 16384 MiB.')
 cfg['SOTC_STAGING_BURST_MB']=staging_burst
if '--compact-shrine' in sys.argv[4:]:
 cfg['SOTC_SHRINE_COMPACT_CAPTURE']='1'
if '--texture-table' in sys.argv[4:]:
 cfg['SOTC_SHRINE_TEXTURE_TABLE']='1'
if '--sync-facade' in sys.argv[4:]:
 cfg['SOTC_SHRINE_SYNC_FACADE']='1'
if '--wait-owner-material' in sys.argv[4:]:
 cfg['SOTC_SHRINE_WAIT_MATERIAL']='1'
if '--prioritize-owner-material' in sys.argv[4:]:
 cfg['SOTC_SHRINE_PRIORITIZE_MATERIAL']='1'
if '--trace-producers' in sys.argv[4:]:
 cfg['SOTC_TRACE_TABLE_PRODUCERS']='1'
if '--output-1080' in sys.argv[4:]:
 cfg['SOTC_OUTPUT_RES']='1920x1080'
if '--output-720' in sys.argv[4:]:
 cfg['SOTC_OUTPUT_RES']='1280x720'
capture_limit=(144 if '--output-1080' in sys.argv[4:] else 128)*1024**2
movement='--movement' in sys.argv[4:]
mount_probe='--mount-probe' in sys.argv[4:]
movement_delay = next((float(arg.split('=', 1)[1]) for arg in sys.argv[4:]
                       if arg.startswith('--movement-delay=')), 42)
if '--skip-hoist-bookkeeping' in sys.argv[4:]:
 if '--hoist-copies' in sys.argv[4:]:
  raise SystemExit('Copy hoisting requires submission-use bookkeeping.')
 cfg['BB_NO_UPLOAD_HOISTING']='1'
if '--tracked-metal-hazards' in sys.argv[4:]:
 cfg['BB_METAL_HAZARD_TRACKING']='1'
if '--render-pass-profile' in sys.argv[4:]:
 cfg['BB_PASS_STATS']='1'
if '--guest-readback-profile' in sys.argv[4:]:
 cfg['BB_GUEST_READBACK_STATS']='1'
if '--gpu-profile' in sys.argv[4:]:
 cfg['BB_GPU_PROFILE']='1'
frame_profile='--frame-profile' in sys.argv[4:]
if frame_profile:
 cfg['BB_FRAME_STATS']='1'
 cfg['SOTC_CMD_STATS']='1'
if movement or frame_profile:
 cfg['SOTC_METAL_FRAME_STATS']='1'
memory_profile='--memory-profile' in sys.argv[4:]
if memory_profile:
 cfg['SOTC_PROBE_MEMORY']='1'
scene_delay = next((float(arg.split('=', 1)[1]) for arg in sys.argv[4:] if arg.startswith('--scene-delay=')),
                   16 if cfg.get('SOTC_PROBE_MODEL_DESCRIPTOR', '').startswith('material-') else 8)
producer_delay = next((float(arg.split('=', 1)[1]) for arg in sys.argv[4:]
                       if arg.startswith('--producer-delay=')), 8)
if producer_delay < 0 or (not post_observe and producer_delay > scene_delay):
 raise SystemExit('Producer arming must occur after gameflow and by scene arming.')
if movement:
 cfg.pop('SOTC_SCENE_CAPTURE_DIR',None)
 cfg.pop('SOTC_HOLD_PRESENT',None)
env={k:v for k,v in os.environ.items() if not k.startswith(('BB_','SOTC_','MTL_','DYLD_'))}; env.update(cfg)
support=base.parent/'SotC CrossOver Support'
host = 'material-probe-host' if post_observe or cfg.get('SOTC_PROBE_MODEL_DESCRIPTOR', '').startswith('material-') else 'host'
host_override = next((arg.split('=', 1)[1] for arg in sys.argv[4:]
                      if arg.startswith('--host-from=')), None)
if host_override:
 if Path(host_override).name != host_override or host_override in ('.', '..'):
  raise SystemExit('Use an existing host name under shrine-debug.')
 host = host_override
cmd=list(map(str,['/bin/bash',base/'sotc-runtime/tools/macos/run_runtime.sh',dbg/'runtime-signed-check',dbg/host/'Contents',support/'Project/work/upstream-win/SotC-PC/out/boot-linked.bin',boot,base.parent/'Bottles/sotc/drive_c/Program Files (x86)/DODI-Repacks/Shadow of the Colossus/Game',profile,'--timeout','120']))
(trial/'configuration.json').write_text(json.dumps(dict(env=cfg,command=cmd,max_captured_frames=1,max_capture_bytes=capture_limit,movement_test=movement,movement_delay_s=movement_delay,scene_arm_delay_s=scene_delay,producer_arm_delay_s=producer_delay,profile_source=str(profile_source),memory_profile=memory_profile),indent=2))
def swap():
 s=subprocess.check_output(['sysctl','-n','vm.swapusage'],text=True);n,u=re.search(r'used\s*=\s*([\d.]+)([MGT])',s).groups();return float(n)*{'M':1,'G':1024,'T':1048576}[u]
def process_memory(host_pid):
 host = subprocess.run(['/bin/ps','-p',str(host_pid),'-o','ppid=,rss='],
                       capture_output=True,text=True,check=False).stdout.split()
 if len(host) != 2: return {}
 guest = subprocess.run(['/bin/ps','-p',host[0],'-o','rss='],
                        capture_output=True,text=True,check=False).stdout.strip()
 return dict(host_rss_kib=int(host[1]),runtime_pid=int(host[0]),
             runtime_rss_kib=int(guest) if guest.isdecimal() else None)
last_memory_sample = -1
t0=time.monotonic();before=swap();flow=None;pid=None;end=threading.Event();armed=False;scene_armed=False;stop="process ended";peak=0.0;drawable_seen=None
p=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
def read():
 global flow,pid
 with (trial/'run.log').open('w',buffering=1) as log:
  for line in p.stdout:
   s=line.decode(errors='replace');t=time.monotonic()-t0
   if s.startswith('GPU process: host pid'):pid=int(s.split()[4])
   if 'st_gameflow() starting game' in s and flow is None:flow=t
   if (any(marker in s for marker in ('Scene capture','st_gameflow','Crash:','watchdog','STOP:','shader-table sync','host lost','replicate HLE','Metal: ','BB guest readbacks:')) or (frame_profile and (s.startswith(("BB ", "GPU[", "Frame ", "frame ", "Stall:", "SotC sys", "SotC cmd", "GPU profile", "Render passes:", "GPU memory", "  ")) or "GPU busy" in s)) or log.tell()<1000000) and not s.startswith(('GPU runs','  run ','  past the last run','GPU arena: buffer ')):log.write(f'{t:.3f} {s}')
 end.set()
threading.Thread(target=read,daemon=True).start()
movement_observer = None
movement_started = None
def captured_bytes():
 total=0
 for path in scene.iterdir():
  try:total+=path.stat().st_size
  except FileNotFoundError:continue  # Metal's atomic writes rename temporary files.
 return total
try:
 while not end.wait(.2):
  t=time.monotonic()-t0
  swap_growth=swap()-before
  peak=max(peak,swap_growth)
  if t>117:stop="wall timeout";break
  if memory_profile and pid and (t-last_memory_sample >= 1 or peak>160):
   last_memory_sample=t
   with (trial/'memory.jsonl').open('a') as log:
    log.write(json.dumps(dict(seconds=t,swap_growth_mib=swap_growth,
                              **process_memory(pid)))+'\n')
  if peak>160:stop="swap growth limit";break
  if captured_bytes()>capture_limit:stop="capture byte limit";break
  if flow is not None and not armed and t>flow+producer_delay:
   for key in ('SOTC_REPLICATE_CPU_ARM', 'SOTC_SHRINE_MODEL_ARM'):
    if key in cfg:Path(cfg[key]).touch()
   armed=True
  if flow is not None and (armed or post_observe) and not movement and not scene_armed:
   if t > flow + scene_delay:
    (scene/'arm-scene').touch()
    scene_armed=True
  if movement and armed and pid and t>flow+movement_delay:
   if movement_observer is None:
    movement_command = [sys.executable, '-B', str(dbg/'tools/window-movement.py'),
                        str(trial), str(pid)]
    if mount_probe:
     movement_command.append('--mount-probe')
    with (trial/'movement.log').open('w') as log:
     movement_observer = subprocess.Popen(movement_command, stdout=log, stderr=subprocess.STDOUT)
    movement_started = t
   elif (result := movement_observer.poll()) is not None:
    stop = 'movement observer completed' if result == 0 else 'movement observer failed'
    break
   elif t - movement_started > 28:
    stop = 'movement observer timeout'
    break
  if (scene/'present.png').exists() and drawable_seen is None:drawable_seen=t
  presented=(scene/'presented.txt').exists()
  if drawable_seen is not None and pid and (presented or t-drawable_seen>4):
   time.sleep(.45)
   wins=json.loads(subprocess.check_output([dbg/'tools/window-inventory',str(pid)]));(trial/'windows.json').write_text(json.dumps(wins,indent=2))
   for w in wins:
    b=w['bounds'];ww,hh=b['Width'],b['Height']
    if w['visible'] and w['layer']==0 and ww>=300 and hh>=160 and w['title'].startswith('SHADOW OF THE COLOSSUS') and abs(hh-ww*9/16)<65:
     subprocess.run(['/usr/sbin/screencapture','-x','-o','-l',str(w['id']),str(scene/f"window-{w['id']}.png")],timeout=4)
     break
   (scene/'window.done').touch();stop='window observer completed' if presented else 'drawable captured; no presentation callback';time.sleep(.5);break
finally:
 if movement_observer is not None and movement_observer.poll() is None:
  movement_observer.terminate()
  try:movement_observer.wait(2)
  except subprocess.TimeoutExpired:movement_observer.kill();movement_observer.wait()
 try:os.killpg(p.pid,signal.SIGTERM)
 except (ProcessLookupError, PermissionError):pass
 try:p.wait(4)
 except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
 end.wait(2)
 (trial/'exit.json').write_text(json.dumps(dict(host_pid=pid,flow_s=flow,elapsed_s=time.monotonic()-t0,exit=p.returncode,armed=armed,stop=stop,swap_baseline_mib=before,peak_swap_growth_mib=peak),indent=2))
