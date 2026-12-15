from pathlib import Path
import json,time,subprocess,os,sys,shutil,statistics
from collections import Counter,defaultdict
from prepare import read
from plan import write
def status():
    root=Path('results');ops=Path('ops');jobs=[];seen=Counter();fresh={}
    for d in sorted(root.glob('*')):
        if not (d/'manifest.json').exists():continue
        m=read(d/'manifest.json')
        goal=sum(len(m['per_group'][r['group']]) for r in m['cases'])
        files=list((d/'requests').glob('*.json'));end=ops/(d.name+'.exit')
        t=max([f.stat().st_mtime for f in files]+[(d/'manifest.json').stat().st_mtime])
        rc=int(end.read_text()) if end.exists() and end.stat().st_size else None
        state='closed' if (d/'verified.json').exists() else 'done' if rc==0 else 'failed' if rc is not None else 'active'
        item=dict(tag=d.name,target=goal,stored=len(files),age=round(time.time()-t),rc=rc,state=state)
        seen[state]+=1
        if state=='active' and files:
            rates=[read(f)['seconds'] for f in files]
            item['mean_s']=round(sum(rates)/len(rates),2)
            item['project_remaining_s']=int((goal-len(rates))*item['mean_s'])
        jobs.append(item)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
    return dict(epoch=time.time(),space_gib=round(shutil.disk_usage('.').free/2**30,2),gpu=gpu,counts=seen,jobs=jobs)
if __name__=='__main__':
    if len(sys.argv)==1:print(status())
    else:
        while True:
            v=status()
            write(Path('ops/live.json'),v)
            print(json.dumps(v,separators=(',',':')),flush=True)
            if Path('ops/v4.exit').exists():break
            time.sleep(60)

