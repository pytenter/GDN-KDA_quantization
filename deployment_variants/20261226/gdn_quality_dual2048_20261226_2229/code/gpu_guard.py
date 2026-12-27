"""Read-only admission checks. Never manage another user's process."""
import csv, subprocess, time, os, typing
from pathlib import Path
from design import DEVICE,save,rd
def query(g,fmt):
    out=subprocess.check_output(['nvidia-smi','-i',str(g),'--query-'+fmt,'--format=csv,noheader,nounits'],text=True,timeout=20)
    return [[f.strip() for f in row] for row in csv.reader(out.splitlines()) if row]
def snapshot(g):
    assert g in (0,1)
    (line,)=query(g,'gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu')
    idx,name,uuid,total,used,free,util=line
    assert int(idx)==g and name=='NVIDIA GeForce RTX 4090' and uuid.startswith('GPU-')
    tasks=[]
    try:running=query(g,'compute-apps=pid,used_gpu_memory')
    except subprocess.CalledProcessError:running=query(g,'compute-apps=pid,used_memory')
    for pid,amount in running:
        pid=int(pid)
        try:birth=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
        except (OSError,IndexError):birth='unknown'
        tasks.append(dict(pid=pid,birth=birth,mib=int(amount)))
    return dict(gpu=g,uuid=uuid,name=name,total=int(total),used=int(used),free=int(free),util=int(util),processes=tasks)
def eligibility(x,m,before=None):
    g=DEVICE[m]
    assert x['gpu']==g
    if before is not None:assert x['uuid']==before['uuid'] and before['gpu']==g
    if x['util']>5:return 'busy'
    if x['free'] < (23000 if g==0 else 16384):return 'low-free-memory'
    procs=x['processes']
    if not procs:return 'ok'
    if g==0:return 'gpu0-compute-process'
    if len(procs)!=1 or procs[0]['mib']>1024:return 'unexpected-gpu1-use'
    if before is not None:
        if not any((old['pid'],old['birth'])==(procs[0]['pid'],procs[0]['birth']) for old in before['processes']):
            return 'new-gpu1-process'
    return 'ok'
def ready(root,m):
    g=DEVICE[m]
    path=root/'private/initial_gpu.json'
    baseline=rd(path) if path.exists() else None
    good=0
    for attempt in range(125):
        x=snapshot(g)
        assert x['uuid']==os.environ['P0_UUID']
        if baseline is None:
            baseline=x
            save(path,x)
        state=eligibility(x,m,baseline)
        with (root/'private/admission.jsonl').open('a') as f:
            import json
            f.write(json.dumps(dict(**x,when=time.time(),decision=state))+'\n')
        if state=='ok':
            good+=1
            if good>=3:
                print(f"GPU {g} admitted, free {x['free']} MiB, existing processes {len(x['processes'])}",flush=True)
                return
            time.sleep(2)
        else:
            good=0
            if attempt%4==0:print('WAIT',m,g,state,flush=True)
            time.sleep(30)
    raise RuntimeError(f'GPU {g} unavailable. No processes touched. Resume this model later.')
