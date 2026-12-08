"""Stage fresh SotC playtest executables from the current local sources."""
import fcntl
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent.parent
VERIFIED = ROOT / "out/shrine-debug/shrine-verify-regmask-020445"
NINJA = ROOT / "tools/python/bin/ninja"
BUILD = ROOT / "tools/native-build/gpu"
HOST_BUILD = ROOT / "metal-renderer/scripts/macos/build_split_host.sh"
RUNTIME_BUILD = ROOT / "sotc-runtime/tools/macos/build_runtime.sh"


def playtest_config():
    return json.loads((VERIFIED / "configuration.json").read_text())


def build_dependencies(donor):
    return [NINJA, BUILD / "build.ninja", HOST_BUILD, RUNTIME_BUILD,
            donor / "Frameworks/libbbgpu.dylib"]


def prepare_playtest(directory, donor):
    contents = directory / "Contents"
    subprocess.run(["/bin/cp", "-cR", str(donor), str(contents)], check=True)
    framework = contents / "Frameworks/libbbgpu.dylib"
    replacement = framework.with_suffix(".new")
    with (BUILD / ".sotc-playtest-build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run([str(NINJA), "-C", str(BUILD), "-j", "4", "libbbgpu.dylib"], check=True)
        subprocess.run(["/usr/bin/lipo", str(framework), "-replace", "arm64",
                        str(BUILD / "libbbgpu.dylib"), "-output", str(replacement)], check=True)
    replacement.replace(framework)
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(framework)], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", str(framework)], check=True)
    subprocess.run(["/bin/bash", str(HOST_BUILD), str(contents)], check=True)
    runtime_dir = directory / "runtime"
    subprocess.run(["/bin/bash", str(RUNTIME_BUILD), str(ROOT / "tools"),
                    str(contents), str(runtime_dir)], check=True)
    runtime = runtime_dir / "sotc-runtime"
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(runtime)], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", str(runtime)], check=True)
    return runtime, contents
