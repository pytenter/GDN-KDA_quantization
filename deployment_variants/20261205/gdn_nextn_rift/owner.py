"""One durable handoff per physical GPU; previous rentals finish before acquisition."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid
from panel import *


def plan():
    assert sha(PROTOCOL)==PROTO_SHA
    sources=read(CODE/"source-lock.json")
    assert all(sha(CODE/f)==h for f,h in sources.items())
    cases=read(PROTOCOL)["cases"]
    assert set(cases)=={f"aime26_{i:02}" for i in range(1,31)}
    assert all(tokens_sha(v["ids"])==v["prompt_sha"] for v in cases.values())
    data=dict(model=MODEL,paper="https://arxiv.org/html/2610.31098v1#S4.SS2",protocol_sha256=PROTO_SHA,
              seeds=[1,2],questions=sorted(cases),target="physical C128 W16" if GDN else "physical R128 W16",
              basis="native",protected=0,arms={"B":"full draft KV","C":"recent 4096","D":"RIFT-dyn"},
              d=dict(budget=4096,recent=2048,refresh_committed=128,observation_queries=64,block_tokens=128,
                     score="post-RoPE causal attention, Eq (2) per physical KV head; mean per block; full backing KV"),
              assignments=ARMS if GDN else {"0":"paired subset B/D then C","1":"complementary subset B/D then C"},
              scorer_sha256=SCORER,gold_sha256=GOLD,requested_rows=180)
    save(ROOT/"release.json",data,True)
    return sha(CODE/"source-lock.json")


def state(phase,**details):
    save(ROOT/"owners"/SLOT/"state.json",dict(phase=phase,time=utc(),gpu=GPU,slot=SLOT,pid=os.getpid(),**details))


def occupied():
    return subprocess.check_output(["nvidia-smi","-i",GPU,"--query-compute-apps=pid",
                       "--format=csv,noheader,nounits"],text=True).strip()


def previous():
    if not GDN: return
    old=STAGE/SLOT
    while not (old/"finished.json").exists():
        n=len(list((old/"endpoints/formal").glob("*/*/*/score.json")))
        state("waiting for original panel",prior_scored=n,prior_assigned=40)
        time.sleep(20)
    counts=read(old/"finished.json")
    assert counts["assigned"]==counts["scored"]==40
    for q in range(1+"abc".index(SLOT),31,3):
        for s in (1,2):
            for a in ("0A","0B"):
                assert verified(q,s,a,old)
    if SLOT=="a":
        while not any((old/"spec"/n).exists() for n in ("passed.json","failure.json")):
            state("waiting for original 0F",prior_scored=40)
            time.sleep(15)
        # A failure is preserved. This independent native target still requires
        # its own ordinary/verification and real dynamic-read checks.
        f=next(old/"spec"/n for n in ("passed.json","failure.json") if (old/"spec"/n).exists())
        save(ROOT/"owners"/SLOT/"original-0F.json",dict(file=str(f),sha256=sha(f)),True)


def command(script,args):
    if GDN:
        sys.path.insert(0,str(STUDY/"ops"))
        from bootstrap import command as original,environment
        return original(script,*args),environment(),CANON
    wrapper=EARLIER/"code/run.sh"
    prefix,mark,_=wrapper.read_text().partition('exec "$runtime/bin/python"')
    assert mark
    shell=prefix+'exec "$runtime/bin/python" -u -B "$@"'
    return ["bash","-c",shell,str(wrapper),SLOT,str(script),*args],dict(os.environ),STUDY/"gpu2"


def process(script,args,folder,arm,action,gate_arm):
    invocation,env,wd=command(script,args)
    env.update(STAGE0_MODEL=MODEL,STAGE0_PARENT=str(CANON if GDN else STUDY/"gpu2"),
               STAGE0_SLOT=SLOT,STAGE0_UUID=GPU,STAGE0_SPEC_ON=str(int(arm!="A")),STAGE0_OUT=str(folder),
               STAGE0_SPEC_EVIDENCE=str(folder),STAGE0_SPEC_AUDIT=str(int(action=="gate")),
               RIFT_ARM=arm,RIFT_ACTION=action,RIFT_TARGET_MATCH="1",DYN_GATE_ARM=gate_arm,
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    with (folder/"process.log").open("xb") as log:
        proc=subprocess.Popen(invocation,cwd=wd,env=env,stdout=log,stderr=subprocess.STDOUT)
        start=Path("/proc",str(proc.pid),"stat").read_text().rsplit(")",1)[1].split()[19]
        save(folder/"owner.json",dict(pid=proc.pid,starttick=int(start),parent=os.getpid(),gpu=GPU,utc=utc()),True)
        rc=proc.wait()
    save(folder/"exit.json",dict(returncode=rc,ended=utc()),True)
    if rc: raise RuntimeError(f"{script.name} exited {rc}: {folder/'process.log'}")


def launch(arm,action,gate_arm,pairs=()):
    tag=f"{action}-{SLOT}-{arm}-{uuid.uuid4().hex[:10]}"
    folder=ROOT/"workers"/tag; folder.mkdir(parents=True)
    state(action,arm=arm,worker=str(folder),pairs=pairs)
    assert not occupied()
    process(CODE/"runner.py",[action,arm,str(folder),*(f"{q}/{s}" for q,s in pairs)],folder,arm,action,gate_arm)
    return folder


def gate(key):
    arm=ARMS[SLOT] if GDN else "D"
    gatepath=ROOT/"gates"/(SLOT if GDN else "kda")/key
    passed=gatepath/"passed.json"
    if passed.exists(): return passed
    gatepath.mkdir(parents=True,exist_ok=True)
    with (gatepath/"gate.lock").open("a+") as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        if passed.exists(): return passed
        def evidence(label,action):
            memo=gatepath/(label+".json")
            if memo.is_file():
                p=Path(read(memo)["folder"])
                assert read(p/"exit.json")["returncode"]==0
                return p
            p=action()
            save(memo,dict(folder=str(p),manifest=sha(p/"manifest.json")),True)
            return p
        if GDN:
            oracle=evidence("A",lambda:launch("A","gate",arm))
            full=evidence("B",lambda:launch("B","gate",arm))
        else:
            oracle=EARLIER/"results/gate03-A"; full=EARLIER/"results/gate05-B"
            assert read(EARLIER/"results/qualification.json")
        trial=full if arm=="B" else evidence(arm,lambda:launch(arm,"gate",arm))
        evidence_dir=gatepath/("check-"+uuid.uuid4().hex[:8]);evidence_dir.mkdir()
        process(CODE/"gate_check.py",[str(oracle),str(full),str(trial),str(passed)],evidence_dir,arm,"check",arm)
        assert passed.exists()
        return passed


def run():
    key=plan()
    dev=subprocess.check_output(["nvidia-smi","-i",GPU,"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    assert dev==GPU
    previous()
    gatepass=ROOT/"gates"/("kda" if not GDN else SLOT)/key/"passed.json"
    with ((STAGE/SLOT/"device.lock") if GDN else (ROOT/"owners"/SLOT/"device.lock")).open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while occupied():
            state("waiting for previous GPU worker to exit",compute_pids=occupied())
            time.sleep(10)
        allrows=[(q,s) for s in (1,2) for q in range(1,31)]
        def blocks(arm,rows):
            for i in range(0,len(rows),3):
                todo=[(q,s) for q,s in rows[i:i+3] if not finished(q,s,arm)]
                if todo:
                    if arm=="D" or GDN: assert gatepass.exists()
                    launch(arm,"formal",arm,todo)
                    assert all(finished(q,s,arm) for q,s in todo)
        if GDN:
            a=ARMS[SLOT];gate(key); blocks(a,allrows)
        else:
            # Preserve completed original B and C per-result seals. No legacy
            # D result qualifies as a dynamic refresh result in this namespace.
            rows=[(q,s) for q,s in allrows if (q+s-2)%2==int(SLOT)]
            if SLOT=="0": gate(key)
            else:
                while not gatepass.exists():
                    ready=next(((q,s) for q,s in rows if not finished(q,s,"B")),None)
                    if ready: blocks("B",[ready])
                    else:
                        state("waiting for RIFT-dyn GPU qualification")
                        time.sleep(20)
            for i in range(0,len(rows),3):
                for a in ("DB" if (i//3+int(SLOT))%2==0 else "BD"): blocks(a,rows[i:i+3])
            while not all(finished(q,s,a) for a in "BD" for q,s in allrows):
                state("waiting for both B and corrected D to finish")
                time.sleep(20)
            blocks("C",rows)
        state("complete",source_lock=key)


if __name__=="__main__":
    owner=ROOT/"owners"/SLOT;owner.mkdir(parents=True,exist_ok=True)
    with (owner/"owner.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: run()
        except Exception:
            state("failed",traceback=traceback.format_exc());raise
