#!/usr/bin/env python3
"""Private-site bridge for the pinned dual-4090 pilot. Check the host with Codex first."""
from __future__ import annotations
import argparse, fcntl, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from plan import (PILOT,ORIGIN,ENGINE,PHYSICAL,ROLES,SIZES,phase_dir,verify_lock,check,
                  filehash,read,put,load_pilot,csvread,schedule,csvbytes)

FILESET = ("code/build.py","code/adapter.py","code/turn2.py","code/progress.py","code/engine.sh",
           "code/startqual.sh","code/freeze.py","code/audit.py","ops/verify.sh","GDN_TAU40_CrossTask/prepare.py")

def adapt(src,d,phase):
    load_pilot(src)
    manifest=src/"CHECKSUMS.sha256"
    check(filehash(manifest)=="b251dbfb32a1ee821adfdd5a4d27519ca333ea024cbb81d1fc963438054d4fd1","wrong pilot manifest")
    sums={f:h for h,f in (line.split("  ",1) for line in manifest.read_text().splitlines() if line)}
    total=PHYSICAL[phase]
    nturn2=SIZES[phase][0]
    a1=total//len(ROLES[phase])
    patches={
      "GDN_TAU40_CrossTask/prepare.py":[("in range(1,9)","in range(1,16)")],
      "code/adapter.py":[("['physical']==2880",f"['physical']=={total}"),
                         ("'jobs.csv'))==2880",f"'jobs.csv'))=={total}"),
                         ("len(total)==1440",f"len(total)=={total//2}"),
                         ("len(bound)==8",f"len(bound)=={nturn2//2}"),
                         ("==2880 and counter['A1']==192 and counter['second_turn']==480",
                          f"=={total} and counter['A1']=={a1} and counter['second_turn']=={nturn2*2*len(ROLES[phase])}")],
      "code/audit.py":[(ORIGIN,PILOT),("stat['req']==45","stat['req']==3*(1+len(SD))")],
      "code/freeze.py":[("q['physical']==2880",f"q['physical']=={total}"),
                        ("units='dataset/gpu/fold stratified, paired, MT dialogue intact, equal log ratios, CV reselect per draw'",
                         "units='P1 pooled selection; P2 fixed k, GPU and MT category strata, paired dialogue bootstrap'")],
      "code/progress.py":[("remaining=1440-len(complete)","remaining=len(assigned)-len(complete)")],
      "code/startqual.sh":[('"$PY" -B code/build.py\n"$PY" -B code/freeze.py',
                            'if [[ ! -s protocol.json ]]; then\n "$PY" -B code/build.py\n "$PY" -B code/freeze.py\nelse\n "$PY" -B -c \'import sys; sys.path.insert(0,"code"); import audit; audit.check_files()\'\nfi')]
    }
    for f in FILESET:
        check(filehash(src/f)==sums[f],"changed origin file "+f)
        code=(src/f).read_text()
        for a,b in patches.get(f,[]):
            check(code.count(a)==1,"unexpected patch context "+f+" "+a)
            code=code.replace(a,b)
        if f.endswith(".py"):
            compile(code,f,"exec")
        else:
            subprocess.run(["bash","-n"],input=code,text=True,check=True)
        put(d/f,code.encode())
    # prepare.py in this deployment is only a constants/helper module. Never execute its old main.
    return {f:filehash(d/f) for f in FILESET}

def status(d,state):
    dst=d/"status.json"
    tmp=d/"site.status.tmp"
    tmp.write_text('{"state":"'+state+'"}\n')
    tmp.replace(dst)

def launch(d,phase):
    env=os.environ.copy()
    py=env.get("PY",sys.executable)
    check(d==phase_dir(d.parent,phase),"phase path")
    q=read(d/"queue.json")
    check(q["phase"]==phase and q["base"]==PILOT and q["engine_sd"]==list(ENGINE),"stage setup")
    root=d.parent
    check(q["design_sha256"]==filehash(root/"design.json"),"unsealed design")
    if phase=="P2":
        check(q["fixed_depth"]==verify_lock(root)["k"] and q["lock_sha256"]==filehash(root/"fixed.lock.json"),"unsealed k")
    for f,key in (("jobs.csv","jobs_sha256"),("selection.csv","selection_sha256"),("private/messages.jsonl","inputs_sha256")):
        check(q[key]==filehash(d/f),"queue digest "+f)
    check((d/"jobs.csv").read_bytes()==csvbytes(schedule(csvread(d/"selection.csv"),phase,q["fixed_depth"])),"invalid jobs")
    src=Path(env["PILOT"]).resolve()
    origin=Path(env["CT_ORIGIN"]).resolve()
    prev=Path(env["PREVIOUS"]).resolve()
    hist=Path(env["CT_HISTORY"]).resolve()
    check((origin/"base.sh").is_file() and (prev/"manifest.private.json").is_file() and read(hist),"private runtime or history metadata missing")
    for folder in ("checks","ops","deploy","public"):
        (d/folder).mkdir(exist_ok=True)
    check(not (d/"audit_raw.json").exists(),"raw audit exists, use run_all.sh")
    with (d/"ops/site.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        info=adapt(src,d,phase)
        put(d/"history.json",hist.read_bytes())
        put(d/"ops/origin",(str(origin)+"\n").encode())
        put(d/"checks/site.json",dict(phase=phase,bridge=filehash(Path(__file__)),scripts=info,
            previous_manifest=filehash(prev/"manifest.private.json"),base=filehash(origin/"base.sh")))
        env.update(PREVIOUS=str(prev),PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        env.pop("PYTHONOPTIMIZE",None)
        def run(cmd,log,allowed=False):
            with (d/"ops"/log).open("ab") as out:
                return subprocess.run(cmd,cwd=d,env=env,stdout=out,stderr=subprocess.STDOUT,check=not allowed).returncode
        def adapter(mode,gpu=None):
            args=[py,"-B","code/adapter.py",mode,"--repo",str(d),"--run",str(d)]
            if gpu is None:
                run(args,mode+".log")
                return
            for delay in (0,60,180,600):
                if delay:
                    time.sleep(delay)
                rc=run(args+["--gpu",str(gpu)],f"worker{gpu}.log",True)
                if rc==0:
                    return
                if rc!=75 or list((d/"deploy").glob("*/out/*/*.divergence.json")):
                    break
            raise RuntimeError(f"GPU {gpu} failed ({rc}), inspect ops/worker{gpu}.log")
        try:
            status(d,"QUALIFYING")
            run(["bash","ops/verify.sh"],"weights.log")
            run(["bash","code/startqual.sh"],"qualification.log")
            check((d/"ops/qual.rc").read_text().strip()=="0","qualification exit")
            run([py,"-B","code/audit.py"],"qualification_audit.log")
            put(d/"checks/runner.json",{str(p.relative_to(d)):filehash(p) for p in sorted((d/"code").iterdir()) if p.is_file()})
            adapter("preflight")
            # No timing until the reporting entry point is installed and sealed.
            marker=root/"site/report.ready"
            while not marker.is_file():
                status(d,"WAIT_FOR_REPORT_ENTRY")
                time.sleep(5)
            subprocess.run(["sha256sum","--quiet","-c","site/report.ready"],cwd=root,check=True)
            status(d,"RUNNING")
            with (d/"ops/progress.jsonl").open("ab") as log,(d/"ops/progress.log").open("ab") as err:
                monitor=subprocess.Popen([py,"-B","code/progress.py"],cwd=d,env=env,stdout=log,stderr=err)
                try:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        workers=[pool.submit(adapter,"worker",i) for i in (0,1)]
                        for task in workers:
                            task.result()
                finally:
                    if monitor.poll() is None:
                        monitor.terminate()
                    monitor.wait()
            status(d,"VERIFYING")
            adapter("audit")
            status(d,"RAW_AUDITED")
        except BaseException:
            status(d,"INCOMPLETE")
            raise

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["P1","P2"])
    parser.add_argument("stage_dir",type=Path)
    a=parser.parse_args()
    os.umask(0o077)
    launch(a.stage_dir.resolve(),a.phase)
