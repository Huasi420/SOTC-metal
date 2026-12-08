"""One selected draw, one optional occlusion result. Write bounded logs on the external drive."""
import os,sys,time,re,threading,signal,subprocess,json
from pathlib import Path
p=Path.cwd(); dbg=p/'out/shrine-debug'; d=dbg/sys.argv[1]; d.mkdir()
qa=p.parent/'SotC CrossOver Support/Project/work/performance-qa'
profile=d/'profile'; profile.mkdir()
subprocess.run(['/bin/cp','-cR',p/'out/comparison/reference-state/cache',profile/'cache'],check=True)
settings=dict(SOTC_BENCH_PROFILE=os.path.relpath(profile,qa),VK_INSTANCE_LAYERS='VK_LAYER_LOCAL_sotc_trace',VK_LAYER_PATH=str(dbg/'reference-state-layer'),SOTC_REF_DRAW=str(d/'draw.txt'),SOTC_REF_QUERY=str(d/'query.txt'),SOTC_REF_ARM=str(d/'arm'),BB_READBACKS='2',SOTC_ASYNC_TRANSLATE='0')
cmd=['/bin/zsh',str(qa/'run.zsh')]
(d/'configuration.json').write_text(json.dumps(dict(command=cmd,env=settings,scan_present_intervals=32,trace_selected_draws=1,trace_selected_frames=1,maximum_trace_bytes=2048,max_run_log_bytes=800000),indent=2))
env={k:v for k,v in os.environ.items() if not k.startswith(('BB_','SOTC_','VK_','MTL_','DYLD_'))};env.update(settings)
t=time.monotonic();proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True);flow=threading.Event()
def read():
 with (d/'run.log').open('wb') as f:
  for b in proc.stdout:
   if b'st_gameflow() starting game' in b:flow.set()
   if f.tell()+len(b)<=790000 or (b'st_gameflow' in b and f.tell()+len(b)<=800000): f.write(b);f.flush()
threading.Thread(target=read,daemon=True).start()
def swap():
 return float(re.search(r'used\s*=\s*([\d.]+)M',subprocess.check_output(['sysctl','-n','vm.swapusage'],text=True))[1])
start_swap=swap();armed=None; result='timeout';victims=[]
try:
 while time.monotonic()-t<205 and swap()-start_swap<160:
  if flow.is_set() and armed is None:
   armed=time.monotonic();(d/'arm').touch()
  if (d/'query.txt').exists():result='query available';break
  if armed and time.monotonic()-armed>55:result='armed window expired';break
  if proc.poll() is not None:result='launcher exited';break
  time.sleep(.25)
finally:
 # Wine can reparent a game. Only target processes whose actual command line
 # names this unique trial profile plus the specific reference executable.
 rows=subprocess.check_output(['ps','-axo','pid=,command='],text=True)
 for row in rows.splitlines():
  pid,_,command=row.lstrip().partition(' ')
  if str(profile.relative_to(p)) in command.replace(chr(92),"/") and 'bb-probe-expansion.exe' in command and int(pid)!=os.getpid():
   victims.append(int(pid))
 try:os.killpg(proc.pid,signal.SIGTERM)
 except ProcessLookupError:pass
 for pid in victims:
  try:os.kill(pid,signal.SIGTERM)
  except ProcessLookupError:pass
 time.sleep(.6)
 for row in subprocess.check_output(['ps','-axo','pid=,command='],text=True).splitlines():
  pid,_,c=row.lstrip().partition(' ')
  if int(pid) in victims and str(profile.relative_to(p)) in c.replace(chr(92),"/") and 'bb-probe-expansion.exe' in c:
   try:os.kill(int(pid),signal.SIGKILL)
   except ProcessLookupError:pass
 (d/'exit.json').write_text(json.dumps(dict(seconds=time.monotonic()-t,startup=flow.is_set(),stop=result,pids=victims),indent=2))
