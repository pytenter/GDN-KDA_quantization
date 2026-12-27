"""Reuse local dual-device approval, without assuming that a resident PID still identifies the same process."""
import csv, subprocess,time,os,json
from pathlib import Path
def query(g,fmt):
    out=subprocess.check_output(['nvidia-smi','-i',str(g),'--query-'+fmt,'--format=csv,noheader,nounits'],text=True,timeout=20)
    return [[f.strip() for f in row] for row in csv.reader(out.splitlines()) if row]
def eligible(g,uid):
    assert g in (0,1)
    old=json.loads((Path(os.environ['D_QUALITY'])/'lanes'/('9B','4B')[g]/'private/initial_gpu.json').read_bytes())
    for attempt in range(3):
        (line,)=query(g,'gpu=index,name,uuid,memory.free,utilization.gpu')
        idx,name,uuid,free,util=line
        assert int(idx)==g and name=='NVIDIA GeForce RTX 4090' and uuid==uid==old['uuid']
        tasks=query(g,'compute-apps=pid,used_memory')
        if int(util)>5 or int(free)<(23000 if g==0 else 16384) or len(tasks)>g:return False
        for pid,mib in tasks:
            try:birth=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
            except (OSError,IndexError):return False
            if int(mib)>1024 or not any(int(pid)==p['pid'] and birth==p['birth'] for p in old['processes']):return False
        if attempt<2:time.sleep(2)
    return True
