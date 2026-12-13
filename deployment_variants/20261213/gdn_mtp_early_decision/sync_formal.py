"""Mirror GPU receipts, recompute results, and retain independent stages on failure."""

from argparse import ArgumentParser
from pathlib import Path
from shlex import join,quote
from subprocess import CalledProcessError,TimeoutExpired,check_output,run
from time import sleep
import sys

from local_controller import Route
from plan import write
from prepare import file_hash,read


STAGES=("timeline","depth-16","depth-32","test","wide-qualify","wide-dloop",*(
    f"{prefix}-{panel}-r{repeat}" for panel in ("primary","confirmation")
    for repeat in range(3) for prefix in ("online","ar")))


def local_command(source,root,*args):
    name,*rest=args
    return run([sys.executable,"-B","-u",str(source/name),str(root),*map(str,rest)],check=True)


def stages(route):
    paths=" ".join(f"ops/{stage}.exit" for stage in STAGES)+ " ops/formal.exit ops/depth-repair.exit"
    cmd=f"cd {quote(route.remote)} && for f in {paths}; do if test -s \"$f\"; then printf '%s ' \"$f\"; cat \"$f\"; fi; done"
    lines=check_output([*route.ssh,route.host,cmd],text=True,timeout=20).splitlines()
    return {Path(k).stem:int(value) for k,value in map(str.split,lines)}


def pull(route,remote_path,local_path):
    local_path.parent.mkdir(parents=True,exist_ok=True)
    rs=["rsync","-a","--no-owner","--no-group","--timeout=45","--partial-dir=.rsync-partial","--exclude=*.tmp","-e",join(route.ssh)]
    return run([*rs,f"{route.host}:{route.remote}/{remote_path}",str(local_path)],capture_output=True,text=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("dense",type=Path)
    parser.add_argument("connection",type=Path)
    parser.add_argument("remote")
    args=parser.parse_args()
    root=args.root
    source=Path(__file__).resolve().parent
    route=Route(args.connection,args.remote)
    known={}
    disconnected=False
    while True:
        try:
            state=stages(route)
        except (CalledProcessError,TimeoutExpired) as error:
            if isinstance(error,CalledProcessError) and error.returncode!=255:
                raise
            if not disconnected:
                print("EARLY_WAITING_FOR_SSH",flush=True)
            disconnected=True
            sleep(55)
            continue
        if disconnected:
            print("EARLY_SSH_RESTORED",flush=True)
        disconnected=False
        new={name:rc for name,rc in state.items() if name in STAGES and known.get(name)!=rc}
        synced=False
        for name,rc in new.items():
            local=root/"results"/name
            local.mkdir(exist_ok=True,parents=True)
            result=pull(route,"results/"+name+"/",local)
            exit_receipt=pull(route,f"ops/{name}.exit",root/"ops"/f"{name}.exit")
            if exit_receipt.returncode or (rc==0 and result.returncode):
                print("EARLY_SYNC_RETRY",name,exit_receipt.returncode,result.returncode,flush=True)
                continue
            for item in ("start","end","gpu-start.csv","gpu-end.csv"):
                pull(route,f"ops/{name}.{item}",root/"ops"/f"{name}.{item}")
            pull(route,f"logs/{name}.log",root/"logs"/f"{name}.log")
            if rc==0:
                assert read(local/"complete.json")["passed"]
            known[name]=rc
            synced=True
            print("EARLY_FORMAL_SYNC",name,rc,flush=True)
        if synced:
            if known.get("test")==0 and not (root/"analysis"/"complete.json").is_file():
                for program,order in (("fit_early.py",("evaluate",root,args.archive,args.dense)),
                                      ("policy_early.py",("evaluate",root,args.archive,args.dense)),
                                      ("statistics_early.py",(root,args.archive,args.dense))):
                    run([sys.executable,"-B","-u",str(source/program),*map(str,order)],check=True)
            if any(k.startswith(("ar-","online-")) and v==0 for k,v in known.items()):
                local_command(source,root,"summarize_online.py")
            if any(known.get(x)==0 for x in ("depth-16","depth-32")):
                local_command(source,root,"summarize_depth.py")
            if "timeline" in known:
                local_command(source,root,"summarize_trace.py")
            if (root/"analysis"/"information.json").is_file():
                local_command(source,root,"report_early.py")
                local_command(source,root,"plot_early.py")
        repair_pending=(root/"ops"/"depth-repair.queued").is_file() and "depth-repair" not in state
        if "formal" in state and not repair_pending and all(k in known and known[k]==v for k,v in state.items() if k in STAGES):
            for path in ("ops/formal-progress.tsv","ops/formal.start","ops/formal.end","ops/formal.exit",
                         "ops/formal-source.sha256","ops/test-source.sha256","ops/decision-freeze.sha256"):
                pull(route,path,root/path)
            current=state
            break
        sleep(55)
    out=root/"analysis"
    online=read(out/"online-results.json") if (out/"online-results.json").exists() else {}
    figures=read(out/"figures"/"manifest.json") if (out/"figures"/"manifest.json").exists() else {}
    verified=[s for s in STAGES if known.get(s)==0]
    expected=len(STAGES)
    files={p.relative_to(root).as_posix():file_hash(p) for p in sorted(out.glob("*")) if p.is_file()}
    overall=len(verified)==expected and bool(online.get("passed")) and figures.get("complete")
    write(root/"ops"/"final-verification.json",dict(passed=bool(overall),gpu=known,completed=verified,
          total_stages=expected,formal_status=current["formal"],analysis=files,figures=figures))
    print("EARLY_FINAL_AUDIT",bool(overall),len(verified),expected,flush=True)
    if not overall:
        raise RuntimeError("one or more experiment receipts or figures are missing")


if __name__=="__main__":
    main()
