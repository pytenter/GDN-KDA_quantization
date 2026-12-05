"""Launch only on one of the five assigned, UUID-bound GPUs using its installed runtime."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

GPUS = {
    "a":os.environ.get("GDN_KDA_GPU_RENTAL_A", "<RENTAL_A>"),
    "b":os.environ.get("GDN_KDA_GPU_RENTAL_B", "<RENTAL_B>"),
    "c":os.environ.get("GDN_KDA_GPU_RENTAL_C", "<RENTAL_C>"),
    "gpu2":os.environ.get("GDN_KDA_GPU_AUX_2", "<AUX_2>"),
    "gpu3":os.environ.get("GDN_KDA_GPU_AUX_3", "<AUX_3>"),
}
RENTAL = Path("/srv/recurrent-rental/gdn-three-20261202")
DUAL = Path("/srv/recurrent-aux/kda-176k-20261202")
HERE = Path(__file__).resolve().parent


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("slot",choices=GPUS)
    cli.add_argument("action",choices=("fixture","formal","spec"))
    a=cli.parse_args()
    kda=a.slot in ("gpu2","gpu3")
    root=DUAL if kda else RENTAL
    out=root/"stage0-w16-20261203"/a.slot
    out.mkdir(exist_ok=True,parents=True)
    app="fixture.py" if a.action=="fixture" else "formal.py" if a.action=="formal" else "spec.py"
    script=HERE/app
    assert script.is_file()
    if kda:
        slot=root/a.slot
        wrapper=slot/"kda_fused.sh"
        prefix,sep,_=wrapper.read_text().partition('if [[ "$1" == fixture ]]')
        assert sep
        args=["bash","-c",prefix+'export PYTHONPATH="$PYTHONPATH:$PWD"\nexec "$py" -u -B "$@"',
              str(wrapper),str(script)]
        env=dict(os.environ,TRITON_CACHE_DIR=str(root/"cache/triton"),CUDA_CACHE_PATH=str(root/"cache/cuda"),
                 XDG_CACHE_HOME=str(root/"cache"),HF_HOME=str(root/"cache/hf"))
    else:
        slot=root/"deployed/slot0"
        sys.path.insert(0,str(root/"ops"))
        from bootstrap import command,environment
        args=command(script)
        env=environment()
    uuid=GPUS[a.slot]
    env.update(STAGE0_MODEL="kda" if kda else "gdn",STAGE0_SLOT=a.slot,STAGE0_UUID=uuid,
               STAGE0_OUT=str(out),STAGE0_PARENT=str(slot))
    with (out/"device.lock").open("a+") as lock:
        if a.action=="spec":
            if a.slot!=("gpu2" if kda else "a"):
                raise ValueError("Unassigned speculative test device")
            print("waiting for the assigned formal panel",a.slot,flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
            finished=json.loads((out/"finished.json").read_bytes())
            assert finished["assigned"]==finished["scored"]==(60 if kda else 40)
        else:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        live=subprocess.check_output(["nvidia-smi","-i",uuid,"--query-compute-apps=pid",
                                     "--format=csv,noheader,nounits"],text=True).strip()
        if live:
            raise RuntimeError(f"{a.slot} already has compute processes: {live}")
        phases=(["qualify","formal"] if not kda and a.action=="formal" else [None])
        for phase in phases:
            invocation=args+[phase] if phase else args
            proc=subprocess.Popen(invocation,cwd=slot,env=env,pass_fds=(lock.fileno(),))
            print("started",a.slot,a.action,phase or "",uuid,"pid",proc.pid,flush=True)
            rc=proc.wait()
            if rc:
                return rc
        return 0


if __name__=="__main__":
    sys.exit(main())
