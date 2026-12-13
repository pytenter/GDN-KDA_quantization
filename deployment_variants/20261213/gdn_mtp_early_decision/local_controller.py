"""Freeze the development-only controller and stage the durable GPU pipeline."""

from argparse import ArgumentParser
from pathlib import Path
from shlex import join, quote
from subprocess import run
import sys
from time import sleep

from plan import write
from policy_early import GROUPS
from prepare import file_hash, read
from sync_stage import sync


SOURCE = (
    "run_experiment.sh","run_online.sh","run_depth.sh","deep_probe.py","paired_deep.py",
    "online_early.py","draft_segments.py","control_cuda.py","signals.py","hibana_feedback.py",
    "collect_test_gpu.sh","collect_test.py","paired_test.py",
)


def wait_for_exit(path):
    while not path.exists() or not path.read_text().strip():
        sleep(15)
    assert path.read_text().strip()=="0", (str(path),path.read_text())


class Route:
    def __init__(self,connection,remote):
        spec=read(connection)
        self.host=spec["host"]
        self.ssh=["ssh","-T","-S",spec["socket"],"-o","ProxyCommand=false","-o","ControlMaster=no",
             "-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=8","-p",str(spec["port"])]
        self.remote=remote

    def command(self,*commands):
        return run([*self.ssh,self.host," && ".join((f"cd {quote(self.remote)}",*commands))],check=True)

    def push(self,path,where):
        paths=[str(x) for x in path] if isinstance(path,(list,tuple)) else [str(path)]
        rsync=["rsync","-a","--no-owner","--no-group","-e",join(self.ssh)]
        run([*rsync,*paths,f"{self.host}:{self.remote}/{where}"],check=True)

    def start(self,session,script,uuid):
        bash=f"export MOTIVATION_GPU={quote(uuid)} && cd {quote(self.remote)} && exec bash {script}"
        result=run([*self.ssh,self.host,f"tmux has-session -t {session}"],capture_output=True)
        if result.returncode!=0:
            self.command(f"tmux new-session -d -s {session} {quote('bash -lc '+quote(bash))}")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("local",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("dense",type=Path)
    p.add_argument("route",type=Path)
    p.add_argument("remote")
    args=p.parse_args()
    root=args.local
    code=Path(__file__).resolve().parent
    route=Route(args.route,args.remote)
    uuid=read(root/"new-test.json")["archived_manifest"]["gpu_uuid"]
    sync(args.route,root,args.remote,["qualify"])
    wait_for_exit(root/"ops"/"fit.exit")
    model={str(m):read(root/"fit"/"frozen"/f"F{m}-446.json") for m in range(1,7)}
    # Forced traces decide exactly k=7. These coefficients affect the predictor
    # work run inside E/F but cannot affect the measured candidate history.
    config=dict(models=model,groups={g:dict(family="F",m=3,interval=2,cost=[.029,.031,.033,.037,.041],
             hibana_slope=.08,dloop=-.9,svip_h=.5,uncertain_thresholds=[.28,.75],rho=120.,
             utility={str(m):{} for m in range(1,7)}) for g in GROUPS})
    controller=root/"controller-profile.json"
    write(controller,config)
    route.push(controller,"")
    route.start("gdn-early-overhead","source/run_online.sh overhead",uuid)
    sync(args.route,root,args.remote,["overhead"])
    run([sys.executable,str(code/"policy_early.py"),"fit",str(root),str(args.archive),str(args.dense)],check=True)
    winner=root/"fit"/"decision.json"
    print("EARLY_DEPLOYMENT_FROZEN",file_hash(winner),flush=True)
    route.push([code/x for x in SOURCE],"source/")
    route.push(winner,"")
    sealed=root/"ops"/"decision-freeze.sha256"
    data=root/"new-test.json"
    sealed.write_text(f"{file_hash(winner)}  decision.json\n{file_hash(data)}  new-test.json\n")
    route.push(sealed,"ops/")
    full=root/"ops"/"formal-source.sha256"
    test=root/"ops"/"test-source.sha256"
    full.write_text("".join(f"{file_hash(code/x)}  source/{x}\n" for x in SOURCE))
    test_names=("collect_test_gpu.sh","collect_test.py","paired_test.py")
    test.write_text("".join(f"{file_hash(code/x)}  source/{x}\n" for x in test_names))
    route.push([full,test],"ops/")
    route.command("sha256sum -c ops/formal-source.sha256",
                  "sha256sum -c ops/test-source.sha256","sha256sum -c ops/decision-freeze.sha256")
    route.start("gdn-early-formal","source/run_experiment.sh",uuid)
    (root/"ops"/"formal.launched").write_text(file_hash(winner)+"\n")
    print("EARLY_FORMAL_LAUNCHED",flush=True)


if __name__=="__main__":
    main()
