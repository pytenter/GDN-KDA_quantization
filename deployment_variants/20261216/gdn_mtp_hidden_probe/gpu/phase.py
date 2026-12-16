import json
def qualify(root,out):
 def read(f):return json.loads(f.read_bytes())
 total=0; matched=0; times=[]
 old=read(root/'links/records.json')
 for p in read(root/'qualification.json'):
    name=p['key']+'.json'
    for x,y in zip(read(root/'qa/prefixes'/name),read(out/'prefixes'/name),strict=True):
        z=old[y['hash']]['raw']
        assert all(x[n]==y[n] for n in ('hash','position','snapshot','physical_ring','metrics','wp','natural_flush'))
        assert y['metrics']==z['metrics'] and y['physical_ring']==z['physical_ring']
        for a,b in zip(x['rows'],y['rows'],strict=True):
            c=next(v for v in z['rows'] if v['k']==a['k'] and v['repeat']==0)
            assert all(a[n]==b[n]==c[n] for n in ('k','candidates','accepted','raw_output','state_after','graph_width'))
        if 'micro' in y['hp']:times.append(y['hp']['micro'])
        total+=1;matched+=int(y['snapshot']==z['snapshot'])
 assert total==24 and len(times)==2
 return dict(total=total,old_hash=matched,times=times)
