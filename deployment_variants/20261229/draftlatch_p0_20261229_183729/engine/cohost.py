"""Only the explicitly allowed preexisting idle process may share GPU 1.
Readiness and request gates are outside all inference timers."""
import os,time,subprocess,json
from pathlib import Path
import threading
def nvs(*args):
    return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=12).strip()
def stats(pid):
    fields=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
    return int(fields[1]),int(fields[2]),int(fields[19])
def ours(pid,pg):
    if not pg:return False
    while pid>1:
        parent,group,_=stats(pid)
        if pid==pg or group==pg:return True
        pid=parent
    return False
def check(g,pg=None):
    rows=nvs('-i',str(g),'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits')
    util,free,used=map(int,nvs('-i',str(g),'--query-gpu=utilization.gpu,memory.free,memory.used','--format=csv,noheader,nounits').split(','))
    other=[]
    for r in rows.splitlines():
        p,mem=map(int,r.split(','))
        if not ours(p,pg):
            if g!=1 or p!=int(os.environ['DL_IDLE_PID']) or stats(p)[2]!=int(os.environ['DL_IDLE_START']):
                return 'other-compute'
            if mem>1000:return 'idle-memory-changed'
            other.append(p)
    if not pg:
        if util!=0:return 'prior-gpu-activity'
        if free< (22900 if other else 23700) or used> (1140 if other else 511):return 'low-headroom'
    if other and pg:
        pmon=nvs('pmon','-i','1','-c','1','-s','u')
        valid=False
        for line in pmon.splitlines():
            v=line.split()
            if len(v)<5 or v[1]!=str(other[0]):continue
            valid=True
            if any(x not in ('0','-') for x in v[3:7]):return 'idle-process-active'
        if not valid:return 'process-check-pending'
    return 'ready'
def safely(g,pg=None):
    try:return check(g,pg)
    except Exception as e:return 'check-'+type(e).__name__
def supervise(cmd,log,g,root):
    gate=root/('idle-check-%s.json'%g)
    def setstate(s):
        tmp=gate.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(g=g,state=s,time=time.time())))
        tmp.replace(gate)
    setstate('checking')
    with subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
          env={**os.environ,'DL_GATE':str(gate)}) as p:
        prev=None; count=0
        while p.poll() is None:
            state=safely(g,p.pid)
            count=count+1 if state=='ready' else 0
            if count==1:state='checking'
            setstate(state)
            if state!=prev:
                with (root/('share-%s.log'%g)).open('a') as f: print(time.strftime('%F %T'),p.pid,state,file=f)
                prev=state
            try:p.wait(timeout=2)
            except subprocess.TimeoutExpired:pass
        return p.returncode
def wait_idle():
    gate=Path(os.environ['DL_GATE'])
    while True:
        t=json.loads(gate.read_bytes())
        assert t['g']==int(os.environ['DEVICE'])
        if t['state']=='ready' and time.time()-t['time']<15:return
        time.sleep(2)
