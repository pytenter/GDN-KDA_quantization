"""Produce strict prefixes and separate continuous trajectory diagnostics."""
from pathlib import Path
import numpy as np,torch,sys
from prepare import *
from plan import write
from scan_analysis import csvout
from history4 import current,summarize,history,counters
from collections import Counter
from hashlib import sha256
def bank(rows):
    n=len(rows)
    def get(k,w):
        a=np.zeros((n,16,w),dtype='f')
        for i,r in enumerate(rows):a[i,:len(r[k])]=r[k]
        return torch.from_numpy(a)
    x,t,p=get('x',6),get('target',5),get('pair',6)
    a=torch.tensor([r['accepted']+1 for r in rows]);d=torch.tensor([r['k'] for r in rows])
    summaries,counts=summarize(x,t,p,a,d,*counters())
    # Shift before indexing, so no row uses its own verify statistics.
    z=torch.cat([torch.zeros((16,31)),summaries])
    ar=z[torch.arange(n)[:,None]+torch.arange(15,-1,-1)[None,:]]
    cum=torch.cat([torch.zeros((1,6,3)),counts.cumsum(0)])[:-1]
    ema=torch.zeros_like(summaries)
    if n>1:ema[1]=summaries[0]
    for i in range(2,n):ema[i]=ema[i-1]*.8+summaries[i-1]*.2
    return history(ar,ema,cum),summaries,ar,cum,ema
def build(tags,title):
    meta=read(Path('panel/metadata.json'));tokens=read(Path('panel/input-tokens.json'))
    rows=[];dropped=[];checks=[];series=[];pair=[];requests=set();offsets=[]
    for tag in tags:
        d=Path('results')/tag
        for f in sorted((d/'requests').glob('*.json')):
            r=read(f);key=r['key'];g=r['group'];u=meta[key]
            assert key not in requests and u['role'] in ('pilot','extend')
            requests.add(key)
            assert r['input_sha256']==u['sha'] and r['output_sha256']==ids_hash(r['ids']) and r['method']=='mix4'
            raw=d/'rounds'/f.name;assert file_hash(raw)==r['rounds_sha256']
            rr=read(raw);assert len(rr)==r['rounds']
            if not rr:continue
            h,s,ar,cum,ema=bank(rr)
            th=np.array([v['th'] for v in rr],dtype='f')
            assert np.isfinite(th).all() and (h[0,:159]==0).all()
            from hibana_feedback import HibanaFeedback
            hib=HibanaFeedback();end=1
            for j,v in enumerate(rr):
                q=hib.q;hib.observe(v['k'],v['accepted'])
                k=v['k'];a=v['accepted'];shown=v['after']-v['before']
                assert j==v['trajectory_round'] and v['before']==end and v['pos']==r['input_tokens']+end-1
                assert v['candidates'][0]==r['ids'][end-1] and v['raw_emitted'][:shown]==r['ids'][end:end+shown]
                assert a==len(v['target'])-1 and len(v['pair'])==min(a+1,k)
                assert j==len(rr)-1 or shown==a+1
                end+=shown
                if j<len(rr)-1:
                    for i,(x,pt) in enumerate(zip(v['x'],v['pair'])):
                        pair.append((key,g,j,i+1,x[0],pt[1],x[4]-pt[0],pt[3],int(pt[5]),int(a==k)))
                series.append((key,g,j,k,a,int(k==a),float(s[j,18]),float(s[j,8]),float(s[j,11])))
                if 'label' not in v:continue
                y=v['label'];pos=v['before'];L=y['L']
                assert len(y['candidates'])==len(y['x'])==15 and len(y['raw'])==L+1
                assert y['prefix_sha']==ids_hash(tokens[key]['input_ids']+r['ids'][:pos])
                assert v['candidates'][1:]==y['candidates'][:k]
                assert y['raw'][:-1]==y['candidates'][:L]
                reason=''
                if r['output_tokens']-pos<=16 or set(y['raw'])&{248044,248046}:reason='EOS/cap'
                elif v['width_delta'] or y['raw'][:a+1]!=v['raw_emitted']:reason='width_fork'
                elif 'timed' in y and not all(z['raw_output']==y['raw'][:z['k']+1] and z['candidates'][1:]==y['candidates'][:z['k']] for z in y['timed']):reason='timing_fork'
                if reason:
                    dropped.append(dict(key=key,group=g,position=pos,reason=reason,k=k,L=L,main=v['raw_emitted'],wide=y['raw'],prefix=y['prefix_sha']));continue
                own=np.array(y['hidden'],dtype='f');prev=th[j-1] if j else np.zeros(64,dtype='f')
                delta=prev-th[j-2] if j>1 else np.zeros_like(prev)
                hd=np.stack([np.broadcast_to(prev,own.shape),np.broadcast_to(delta,own.shape),own,own-np.concatenate([own[:1],own[:-1]])],1).reshape(15,256)
                timed=y.get('timed',[])
                rawT=np.zeros(15);rawN=np.zeros(15)
                for z in timed:rawT[z['k']-1]=z['wall_ns']*1.e-9;rawN[z['k']-1]=len(z['raw_output'])
                if timed:assert len(timed)==15 and (rawT>0).all()
                rows.append(dict(tag=tag,key=key,group=g,task=u['category'],ctx=v['pos'],q=q,pos=pos,phase=3*pos//r['output_tokens'],prefix=y['prefix_sha'],L=L,r=j,H=h[j].numpy(),X=np.array(y['x'],dtype='f'),proj=hd,rawT=rawT,rawN=rawN,timed=bool(timed)))
                if len(checks)<48 and j>0:
                    checks.append(dict(key=key,at=j,memory=ar[j].tolist(),hist=cum[j].tolist(),ema=ema[j].tolist(),feature=h[j].tolist(),x=y['x'],ctx=v['pos'],group=g))
            assert end==len(r['ids'])
    if not rows:return
    out=Path('analysis');data={k:np.array([r[k] for r in rows]) for k in rows[0]}
    assert len(set(data['prefix']))==len(rows)
    for k in ('X','H','proj','rawT'):assert np.isfinite(data[k]).all(),k
    def export(name,fields,items):
        import csv,gzip
        with gzip.open(out/f'{title}-{name}.csv.gz','wt') as f:
            w=csv.writer(f);w.writerow(fields.split());w.writerows(items)
    export('feedback','key group round position p_d p_t divergence gap match right_censored',pair)
    export('episodes','key group round k accepted right_censored D p1 entropy',series)
    csvout(out/f'{title}-excluded.csv',dropped)
    data['F']=np.stack([current(torch.from_numpy(data['X']),m).numpy() for m in range(1,15)],1)
    np.savez_compressed(out/f'{title}.npz',**data)
    write(Path('checks')/(title+'-examples.json'),checks)
    stats=dict(prompts=len(requests),rounds=len(series),legal_pairs=len(pair),full_labels=len(rows),timed=int(data['timed'].sum()),groups=Counter(data['group']),removed=Counter(z['reason'] for z in dropped),L8=int((data['L']>=8).sum()),L15=int((data['L']==15).sum()),source=tags)
    print(stats,flush=True);write(out/(title+'-coverage.json'),stats)
if __name__=='__main__':build(sys.argv[2:],sys.argv[1])
