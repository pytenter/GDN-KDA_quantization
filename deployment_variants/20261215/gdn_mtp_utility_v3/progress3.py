"""Status and projection from small committed request receipts, no GPU calls."""
import os,time,csv,sys,json,statistics,math
from pathlib import Path
from collections import Counter,defaultdict
from datetime import timezone,timedelta,datetime
from prepare import read,DATASETS
from plan import write
def china(t):return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def progress():
    rows=[];jobs=read(Path('panel/tasks.json'));gpu={};ts=time.time()
    for p in Path('results').iterdir():
        if not p.is_dir() or not p.name.startswith(('ar-','online-','screen-','controls-')):continue
        if not (p/'manifest.json').is_file():continue
        m=read(p/'manifest.json'); task=jobs[m['schedule']];dev=task['device']
        for f in (p/'requests').glob('*.json'):
            a=read(f)
            assert a['key'] in task['keys'] and a['repeat']==task['rep'] and a['finish']['type'] in ('stop','length')
            assert a['output_tokens']==len(a['ids'])>0
            assert a.get('draft_steps')==a.get('graph_steps')
            rows.append(dict(phase=p.name.split('-')[0],group=a['group'],key=a['key'],method=a['method'],device=dev,repeat=a['repeat'],tokens=a['decode_tokens'],sec=a['decode_seconds'],request=a['seconds'],end=f.stat().st_mtime,stage_audited=(p/'verified.json').is_file()))
    done=Counter(r['phase'] for r in rows)
    estimate={};rates={};loads=defaultdict(list)
    for a in rows:loads[a['group'],a['phase']=='ar',a['key']].append(a['request'])
    for g in DATASETS:
        v=[statistics.median(d) for (group,ar,k),d in loads.items() if group==g and not ar]
        assumed={'speed8':11,'speed32':16}[g]
        estimate[g]=round((sum(v)+4*assumed)/(len(v)+4),3)
        ar=[statistics.median(d) for (group,is_ar,k),d in loads.items() if group==g and is_ar]
        estimate[g+'-ar']=round((sum(ar)+4*estimate[g]*1.55)/(len(ar)+4),3)
        rates[g]={}
        for phase in ['screen','controls','online','ar']:
            rates[g][phase]={}
            for meth in sorted({r['method'] for r in rows if r['group']==g and r['phase']==phase}):
                v=[r for r in rows if r['group']==g and r['phase']==phase and r['method']==meth]
                rates[g][phase][meth]=[len(v),round(sum(x['tokens'] for x in v)/sum(x['sec'] for x in v),3)]
    targets=Counter();eta={}
    for i in (0,1):
        remain=0;work=0
        active=[]
        for name,z in jobs.items():
            if z['device']!=i:continue
            for stage in (('screen','controls') if z['mode']=='dev' else ('ar','online')):
                cpath=Path('fit')/dict(screen='dev-controller.json',controls='control-controller.json',online='final-controller.json',ar='final-controller.json')[stage]
                cfg=read(cpath) if cpath.exists() else None
                d=Path('results')/(stage+'-'+name)
                finished={(r['key'],r['method']) for r in rows if r['phase']==stage and r['device']==i and r['repeat']==z['rep']}
                left=0
                for key in z['keys']:
                    g=key.split('-')[1]
                    num=1 if stage=='ar' else len(cfg['methods'][g]) if cfg else (14 if stage=='controls' else 14)
                    targets[stage]+=num
                    pending=num-sum(k==key for k,_ in finished)
                    assert pending>=0
                    left+=pending
                    remain+=pending*estimate[g+('-ar' if stage=='ar' else '')]
                work+=left
                if left and not (d/'requests').exists():remain+=260
                if left and (d/'requests').exists():active.append(d.name)
        eta[i]=dict(active=active,pending=work,hours=round(remain/3600,2),end=china(ts+remain))
    return dict(china=china(ts),receipts=done,audited=sum(r['stage_audited'] for r in rows),planned=targets,conditional=not Path('fit/final-controller.json').exists(),est_s=estimate,eta=eta,rates=rates)
if __name__=='__main__':
    o=progress()
    if '--save' in sys.argv:write(Path('ops/progress.json'),o)
    if '--short' in sys.argv:o.pop('rates')
    print(json.dumps(o,ensure_ascii=False))
