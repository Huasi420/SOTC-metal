"""Hold the game's mapped movement key in its own process and capture before/after."""
import ctypes as c
import json
import subprocess
import sys
import time
from pathlib import Path

trial = Path(sys.argv[1])
pid = int(sys.argv[2])
observer = Path(__file__).with_name("window-inventory")
windows = json.loads(subprocess.check_output([observer, str(pid)],timeout=3))
window = next((w for w in windows if w["layer"] == 0 and w["visible"]
               and w["title"].startswith("SHADOW OF THE COLOSSUS")), None)
if window is None:
    raise SystemExit("No visible game window owned by the test host")
(trial/"movement-window.json").write_text(json.dumps(window,indent=2))

def capture(name):
    subprocess.run(["/usr/sbin/screencapture","-x","-o","-l",str(window["id"]),
                    str(trial/name)],check=True,timeout=4)

cg = c.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
cg.CGPreflightPostEventAccess.restype = c.c_bool
if not cg.CGPreflightPostEventAccess():
    raise SystemExit("macOS does not allow targeted keyboard posting")
cg.CGEventCreateKeyboardEvent.argtypes = [c.c_void_p,c.c_uint16,c.c_bool]
cg.CGEventCreateKeyboardEvent.restype = c.c_void_p
cg.CGEventPostToPid.argtypes = [c.c_int,c.c_void_p]
cf.CFRelease.argtypes = [c.c_void_p]

def send(key, down):
    event = cg.CGEventCreateKeyboardEvent(None, key, down)
    if not event:
        raise RuntimeError("Could not create keyboard event")
    cg.CGEventPostToPid(pid,event)
    cf.CFRelease(event)

def hold(key, seconds):
    send(key, True)
    try:
        time.sleep(seconds)
    finally:
        send(key, False)

capture("movement-before.png")
time.sleep(1.5)
capture("movement-idle.png")

mount_probe = "--mount-probe" in sys.argv[3:]
approach = 3.3 if mount_probe else 4
hold(13, approach)  # W
time.sleep(1.5)
capture("movement-after.png")

if mount_probe:
    hold(49, 0.6)  # Space, mapped to Cross in the updated layout
    time.sleep(1.5)
    capture("mount-after-cross.png")
    hold(12, 0.6)  # Q, mapped to Triangle
    time.sleep(1.5)
    capture("mount-after-triangle.png")
    hold(13, 2.0)
    capture("mount-after-forward.png")

(trial / "movement-input.json").write_text(json.dumps(dict(
    pid=pid, key="W", hold_seconds=approach, window=window["id"], mount_probe=mount_probe
), indent=2))
