"""Small regression on private receipt layout. No SGLang or weights are loaded."""
from inputs import *
import tempfile,audit
def check_model(m):
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        save(root/'protocol.json',dict(test=True))
        w=root/'deploy'/m
        save(w/'frozen.json',dict(test=True));save(w/'warm.json',dict(test=True))
        ids=[11,12];sig=ih(ids)
        save(w/'input-tokens.json',{k:dict(input_ids=ids,input_sha256=sig) for k in ['probeG','probeH']})
        for b in blocks(m,True):
            bind(root,b)
            tag=b['tag'];out=w/'out'/tag
            for j in b['jobs']:
                u=j['key'];a=j['method']
                seq=[15,248044] if b['arm']!='A0' else [16,248044]
                fn=audit.name(u,a)
                row=dict(rid=fn[:-5],ids=seq,job_id=j['job_id'],assignment=j,
                   phase='short',protocol_sha=sha(root/'protocol.json'),protocol=sha(w/'plans'/(tag+'.json')),run_id=root.name,
                   repeat=0,limit=OUTPUT_LIMIT,method=a,key=u,group='speed8',history_sha256='',input_sha256=sig,input_tokens=2,
                   output_tokens=2,output_sha256=ih(seq),finish=dict(type='stop'),packets=[[1,1.0],[2,2.0]],first_tokens=1,first_packet=1.0,
                   decode_tokens=1,start=0.0,end=2.0,ttft=1.0,decode_seconds=1.,seconds=2.,graph_histogram={'DECODE/1/1':1})
                if a!='ar':
                    fixed=a.startswith('fixed');k=int(a[5:]) if fixed else 2
                    f=out/'rounds'/fn
                    save(f,[dict(method=a,group='speed8',before=1,after=2,k=k,accepted=0,graph=True,verify_width=k+1,
                         bursts=[k-1],draft_graph_steps=k-1,wall_ns=100,sync_ns=0,decisions=[] if fixed else [1],actions=[] if fixed else [2],p12_extend=False)])
                    row.update(rounds_sha256=sha(f),rounds=1,verify_count=1,non_emitting_rounds=0,proposed=k,accepted=0,
                               decisions=0 if fixed else 1,graph_steps=k-1,draft_steps=k-1)
                save(out/'requests'/fn,row)
                audit.check(root,b,{},None,partial=True)
        row.update(ids=[99,248044],output_sha256=ih([99,248044]))
        save(out/'requests'/fn,row,replace=True)
        try:audit.check(root,b,{},None,partial=True)
        except AssertionError:pass
        else:raise AssertionError('Expected divergence rejection')
def check():
    for m in MODELS:check_model(m)
    print('PASS partial resume audit, independent A0 allowed, mismatched speculation rejected')
if __name__=='__main__':check()
