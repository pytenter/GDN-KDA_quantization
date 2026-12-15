"""Two selection gates. Only dev prompts are eligible inputs. Stage ledger is immutable."""
from comparisons3 import *
from audit3 import audit
import hashlib
from pathlib import Path
from collections import defaultdict
from statistics import median
def aggregate(stage):
    ranks=defaultdict(lambda:defaultdict(list))
    refs={}
    meta=read(Path('panel/metadata.json'))
    for task,z in read(Path('panel/tasks.json')).items():
        if z['mode']!='dev':continue
        tag=f'{stage}-{task}';root=Path('results')/tag
        check=audit(tag,task)
        refs[tag]=file_hash(root/'verified.json')
        for rid in check['receipts']:
            v=read(root/'requests'/(rid+'.json'));key=v['key']
            assert key in z['keys'] and meta[key]['idx']<16
            ranks[v['group']][v['method']].append(v)
    perf={}
    for g in GROUPS:
        perf[g]={}
        for method,rows in ranks[g].items():
            assert len(rows)==len(set((r['key'],r['repeat']) for r in rows))==32
            perf[g][method]=sum(r['decode_tokens'] for r in rows)/sum(r['decode_seconds'] for r in rows)
    return perf,refs
def best(scores,options):
    return max(sorted(options),key=lambda n:scores[n])
def saveproof(name,recipe):
    target=Path(f'fit/{name}.json')
    if target.exists():assert read(target)==recipe
    else:write(target,recipe)
def match():
    torch.set_num_threads(1)
    perf,proof=aggregate('screen')
    cfg=read(Path('fit/dev-controller.json'));ds=data();selected={}
    assert cfg['stage']=='screen'
    for g in GROUPS:
        perf_g=perf[g];winner=best(perf_g,cfg['v3'][g])
        a=cfg['v3'][g][winner]
        mask=ds['group']==g;name=a['model']
        tr=take(ds,load(name,4),mask)
        book=prices(ds,g,mask)
        extra=siblings(tr,book,a)
        selected[g]=dict(candidate=winner,definition=cfg['shortlist'][g][int(winner[4:])],fixed=best(perf_g,[k for k in perf_g if k.startswith('fixed')]))
        new={n:control(a,n,extra) for n in all_names}
        # Existing dev timings for the winner are retained. Only new competitors enter the second phase.
        cfg['v3'][g]=new
        cfg['methods'][g]=[n for n in new if n!='adaptive' and not(new[n]==a)]
    saveproof('screen-selection',dict(scores=perf,receipts=proof,choice=selected,rule='pooled decode token rate, 16 prompt pairs x two crossover repeats per band'))
    cfg.update(stage='controls',chosen=selected)
    finish(cfg,ds,Path('fit/control-controller.json'))
def final():
    torch.set_num_threads(1)
    r=read(Path('fit/screen-selection.json'))
    cfg=read(Path('fit/control-controller.json'));perf,proof=aggregate('controls')
    selected={}
    for g in GROUPS:
        scores=perf[g]
        sp=cfg['v3'][g];pick=r['choice'][g]
        scores['adaptive']=r['scores'][g][pick['candidate']]
        for n in sp:
            if n not in scores:
                assert sp[n]==sp['adaptive']
                scores[n]=scores['adaptive']
        refs=dict(single=best(scores,['once1','once2','once3']),period=best(scores,['sched'+str(i) for i in range(4)]),static=best(scores,['sched'+str(i) for i in range(7)]),uncertainty='uncertainty',v3='adaptive',forced='forced')
        # Preserve aliases and collapse identical executable rules.
        uniq={};rename={}
        for k in ('v3','period','static','single','forced','uncertainty'):
            source=sp[refs[k]]
            label=next((m for m,a in uniq.items() if a==source),k)
            uniq[label]=source;rename[k]=label
        cfg['v3'][g]=uniq
        # An A1/A2 winner is an independent ablation. Never rename it as the learned interval.
        runner_up=best(r['scores'][g],['a1','a2'])
        extra=[runner_up] if r['scores'][g][runner_up]>scores['adaptive'] else []
        selected[g]=dict(**pick,controls=refs,aliases=rename,extra_minimum=extra)
        cfg['methods'][g]=list(dict.fromkeys(['fixed5','fixed6',pick['fixed'],'hibana','svip-opt','dloop','dloop-full','v2',*uniq,*extra]))
    cfg.update(stage='test',chosen=selected)
    saveproof('frozen-selection',dict(scores=perf,receipts=proof,choice=selected,screen_hash=file_hash(Path('fit/screen-selection.json')),methods=cfg['methods'],test_plan=file_hash(Path('panel/tasks.json'))))
    finish(cfg,data(),Path('fit/final-controller.json'))
if __name__=='__main__':
    {'match':match,'final':final}[sys.argv[1]]()
