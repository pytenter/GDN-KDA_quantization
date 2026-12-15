"""Same original prompt, GPU, input hash and repeat, then bootstrap entire prompts."""
import pandas as pd,numpy as np,sys
from prepare import *
from stat3 import extract,summary,compare
from plan import write
from collections import defaultdict
def admit(root,matches,alias):
    a=read(root/'verified.json');m=read(root/'manifest.json')
    assert a['passed'] and file_hash(root/'controller.json')==a['controller']==m['controller']
    assert file_hash(root/'manifest.json')==a['manifest'] and m['cap']==4096
    assert m['seed']==1 and m['natural_stop'] and m['ring']==32
    assert m['gpu_uuid']==matches['devices'][a['device']]
    cfg=read(root/'controller.json');formal=matches['ctl'];meta=matches['meta']
    if alias in ('controls','screen'):
        for g in DATASETS:
            z=formal['chosen'][g]
            src,dst=(z['candidate'],'v3') if alias=='screen' else (z['controls']['static'],z['aliases']['static'])
            assert cfg['v3'][g][src]==formal['v3'][g][dst]
            assert cfg['groups'][g]['a2']==formal['groups'][g]['a2']
    for rid,h in a['receipts'].items():
        f=root/'requests'/(rid+'.json');v=read(f);g=v['group']
        name=v['method'];tag=formal['chosen'][g]
        if alias=='screen':
            new={tag['candidate']:'v3','a2':'v3k1','fixed5':'fixed5','fixed6':'fixed6'}.get(name)
        elif alias=='controls':new='static' if name==tag['controls']['static'] else None
        else:new='static' if name==tag['aliases']['static'] else name
        if not new:continue
        assert file_hash(f)==h and ids_hash(v['ids'])==v['output_sha256'] and v['input_sha256']==meta[v['key']]['sha']
        y=extract(v,root,a['device'],meta);y['method']=new
        y['origin']=alias;y['gpu_uuid']=m['gpu_uuid'];y['trigger12']=None
        if name!='ar':
            p=root/'rounds'/f.name;assert file_hash(p)==v['rounds_sha256']
            y['trigger12']=sum(z['k']>=12 for z in read(p))
        y['file']=str(f)
        assert y['device']==(meta[y['key']]['idx']+y['repeat'])%2
        matches['rows'].append(y)
def summarize(rows):
    s=summary(rows)
    s.update(ge12=sum(r['trigger12'] for r in rows)/s['rounds'] if s['rounds'] else None)
    return s
def reduce(scope):
    dest=Path('report')/scope;dest.mkdir(parents=True,exist_ok=True)
    import csv
    public=read(Path('v3/fit/final-controller.json'))
    meta=read(Path('panel2/metadata.json'))
    matches=dict(meta=meta,devices=[r[1].strip() for r in list(csv.reader(open('ops/hardware.csv')))[1:]],ctl=public,rows=[])
    test=scope=='test'
    reps=3 if test else 2
    if test:
        descriptor=read(Path('fit/freeze.json'));cards=descriptor['n']
    else:cards={g:16 for g in DATASETS}
    for rep in range(reps):
        for i in range(2):
            task=f'{scope}-r{rep}-g{i}'
            if test:
                for kind in ['ar','new']:
                    root=Path('results')/(kind+'-'+task)
                    assert file_hash(root/'controller.json')==descriptor['controller']
                    admit(root,matches,'official')
            else:
                for tag in ['screen','controls']:admit(Path('v3/results')/(tag+'-'+task),matches,tag)
                for tag in ['baseR','new']:admit(Path('results')/(tag+'-'+task),matches,tag)
    rows=matches['rows']
    expected=sum(cards.values())*reps*(13 if test else 12)
    assert len(rows)==expected,(len(rows),expected)
    pd.DataFrame(rows).to_csv(dest/'requests.csv',index=False)
    methods=set(x['method'] for x in rows);index={(x['method'],x['key'],x['repeat']):x for x in rows}
    assert len(index)==len(rows)
    sums=[];cross=[];divs=[];strata=[]
    for g in DATASETS:
        keys=sorted(set((x['key'],x['repeat']) for x in rows if x['group']==g))
        assert len(keys)==cards[g]*reps
        times={name:[index[name,k,r] for k,r in keys] for name in methods}
        for name in sorted(methods):
            part=times[name]
            sums.append(dict(group=g,method=name,**summarize(part)))
            for field in ('category','repeat','device'):
                for k in sorted(set(x[field] for x in part)):
                    strata.append(dict(group=g,method=name,stratum=field,value=k,**summarize([x for x in part if x[field]==k])))
        anchor='v4draft'
        for method in sorted(methods):
            for x,y in zip(times[method],times[anchor]):
                if x['output_sha256']==y['output_sha256']:continue
                aa=read(Path(x['file']))['ids'];bb=read(Path(y['file']))['ids']
                pos=next((j for j,(a,b) in enumerate(zip(aa,bb)) if a!=b),min(len(aa),len(bb)))
                divs.append(dict(group=g,key=x['key'],repeat=x['repeat'],device=x['device'],method=method,base=anchor,position=pos+1,token=aa[pos:pos+1],reference=bb[pos:pos+1],stop=x['finish'],reference_stop=y['finish'],length=len(aa),reference_length=len(bb)))
        for name in sorted(methods):
            if not name.startswith('v4'):continue
            for base in sorted(methods-{name}):
                a=times[name];b=times[base]
                subs={'all':list(range(len(a))),'identical':[j for j,(x,y) in enumerate(zip(a,b)) if x['output_sha256']==y['output_sha256']]}
                for field in ('device','repeat','category'):
                    for v in sorted(set(x[field] for x in a)):subs[field+'='+str(v)]=[i for i,x in enumerate(a) if x[field]==v]
                for label,ii in subs.items():
                    score=compare([a[j] for j in ii],[b[j] for j in ii],446) if ii else dict(prompts=0,requests=0)
                    cross.append(dict(group=g,method=name,base=base,subset=label,**score))
    family=sorted([r for r in cross if r['subset']=='all' and r.get('p') is not None],key=lambda t:t['p'])
    v=0
    for j,r in enumerate(family):v=min(1,max(v,(len(family)-j)*r['p']));r['holm']=v
    for n,z in [('T1',sums),('T10',strata),('paired',cross),('divergences',divs)]:pd.DataFrame(z).to_csv(dest/(n+'.csv'),index=False,float_format='%.10g')
    df=pd.DataFrame(sums)
    print(scope,len(rows),len(divs),df.pivot(index='method',columns='group',values='tok_s').round(3).to_string(),flush=True)
    write(dest/'audit.json',dict(requests=len(rows),prompts=cards,reps=reps,unique=len(index),traces_differ=len(divs),controller=file_hash(Path('fit/finalS.json' if test else 'fit/devS.json')),paired_family=len(family),scope=scope))
if __name__=='__main__':reduce(sys.argv[1])

