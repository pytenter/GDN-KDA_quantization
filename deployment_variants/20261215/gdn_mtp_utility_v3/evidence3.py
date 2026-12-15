"""Recheck each same-width pair and annotate the first across-width disagreement."""
from prepare import read,file_hash
from plan import write
from pathlib import Path
import json
def inspect(name):
    root=Path('results')/name
    data=[]
    for case in read(root/'manifest.json')['cases']:
        g,key=case['group'],case['key']
        def lookup(path,kind):return read(root/path/f'early:{g}:{key}:{kind}:0.json')
        a=lookup('requests','fixed1');b=lookup('requests','fixed2')
        for k in (1,2):
            assert lookup('requests','fixed'+str(k))['ids']==lookup('requests','force'+str(k))['ids']
        ids0,ids1=a['ids'],b['ids']
        def find(pos,k):
            rows=lookup('rounds','fixed'+str(k))
            r=next(x for x in rows if x['before']<=pos<x['after'])
            j=pos-r['before'];values=r['logit_top2'][j];top=min(i for i,v in values if v==values[0][1])
            candidates=r['candidates']
            return dict(position=r['verify_positions'][j],k=k,row=j,top2=values,margin=values[0][1]-values[1][1],committed=r['raw_emitted'][j],matches_greedy_top1=r['raw_emitted'][j]==top,accepted=r['accepted'],candidate=candidates[j+1] if j+1<len(candidates) else None,ring=r['ring_before'])
        fork=next((i for i,(a,b) in enumerate(zip(ids0,ids1)) if a!=b),None)
        x=dict(group=g,key=key,same_width_segment_parity=True,output_1=len(ids0),output_2=len(ids1),first_diff=fork+1 if fork is not None else None)
        if fork is not None:
            assert fork>0
            v,w=find(fork,1),find(fork,2)
            assert v['matches_greedy_top1'] and w['matches_greedy_top1'] and v['position']==w['position']
            x.update(first=v,second=w)
        data.append(x)
    write(Path('analysis')/(name+'-forks.json'),data)
    print(name,[(z['group'],z['first_diff'],z.get('first',{}).get('margin'),z.get('second',{}).get('margin')) for z in data])
if __name__=='__main__':
    import sys
    for t in sys.argv[1:]:inspect(t)
