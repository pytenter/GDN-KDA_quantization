"""CPU-only independent reread from raw receipts. No score data or model necessary."""
import sys,json,collections,math,hashlib,array
from pathlib import Path
def verify(folder,phase):
    keys=set();tab=collections.defaultdict(list);roll=collections.Counter()
    for f in sorted(Path(folder).glob(phase+'-*/requests/*.json')):
        data=json.loads(f.read_bytes())
        case=data['group'],data['key'],data['method'],data['repeat']
        if phase=='qualify':case=case+(f.parents[1].name,)
        assert case not in keys;keys.add(case)
        assert data['output_sha256']==hashlib.sha256(array.array('I',data['ids']).tobytes()).hexdigest()
        n=len(data['ids'])-data['first_tokens']; t=data['seconds']-data['ttft']
        assert n==data['decode_tokens'] and abs(t-data['decode_seconds'])<1e-7
        if data['method']!='ar':
            raw=(f.parents[1]/'rounds'/f.name).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==data['rounds_sha256']
            rows=json.loads(raw);last=data['first_tokens']
            for l in rows:
                assert l['before']==last and l['graph'] and l['verify_width']==l['k']+1
                last=l['after']
            assert last==len(data['ids'])
            roll[case[0]]+=len(rows)
        tab[case[0],case[2]].append((n,t))
    return dict(items=len(keys),rounds=roll,throughput={g+'_'+m:dict(n=sum(x for x,t in a),s=math.fsum(t for x,t in a),tps=sum(x for x,t in a)/math.fsum(t for x,t in a)) for (g,m),a in tab.items()})
if __name__=='__main__':print(json.dumps(verify(sys.argv[1],sys.argv[2]),indent=2))
