"""Own a single 3090 from the native W16 fixture through the last scored sample."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time

HOST = Path("/srv/recurrent-aux/kda-176k-20261202")
CAMPAIGN = HOST / "native-w16-256k-20261204"
GPUS = {"gpu2": os.environ.get("GDN_KDA_GPU_AUX_2", "<AUX_2>"), "gpu3": os.environ.get("GDN_KDA_GPU_AUX_3", "<AUX_3>")}


def main(slot):
    assert socket.gethostname() == "nlpg-3090-55"
    parent = HOST / slot
    out = CAMPAIGN / slot
    release = CAMPAIGN / "software" / slot
    wrapper = parent / "kda_fused.sh"
    prefix, delim, _ = wrapper.read_text().partition('if [[ "$1" == fixture ]]')
    assert delim and GPUS[slot] in prefix
    env = dict(os.environ, STAGE0_MODEL="kda", STAGE0_SLOT=slot, STAGE0_UUID=GPUS[slot],
               STAGE0_PARENT=str(parent), STAGE0_OUT=str(out),
               TRITON_CACHE_DIR=str(HOST / "cache/triton"), CUDA_CACHE_PATH=str(HOST / "cache/cuda"),
               HF_HOME=str(HOST / "cache/hf"), XDG_CACHE_HOME=str(HOST / "cache"))
    invoke = ["bash", "-c", prefix + 'export PYTHONPATH="$PYTHONPATH:$PWD"\nexec "$py" -u -B "$@"',
              str(wrapper)]
    with (out / "device.lock").open("a+") as new_lock, (HOST / "stage0-w16-20261203" / slot / "device.lock").open("a+") as old_lock:
        for lock in (new_lock, old_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = subprocess.check_output(["nvidia-smi", "-i", GPUS[slot], "--query-compute-apps=pid",
                                          "--format=csv,noheader,nounits"], text=True).strip()
        if active:
            raise RuntimeError(f"{slot} already has a compute process: {active}")
        for name in ("fixture.py", "formal.py"):
            if name == "formal.py" and (out / "finished.json").exists():
                receipt = json.loads((out / "finished.json").read_bytes())
                assert receipt["assigned"] == receipt["scored"] == 30
                return
            print(time.strftime("%FT%TZ", time.gmtime()), "starting", slot, name, flush=True)
            rc = subprocess.call(invoke + [str(release / name)], cwd=parent, env=env,
                                 pass_fds=(new_lock.fileno(), old_lock.fileno()))
            print(time.strftime("%FT%TZ", time.gmtime()), "exited", slot, name, rc, flush=True)
            if rc:
                raise SystemExit(rc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("slot", choices=GPUS)
    main(parser.parse_args().slot)
