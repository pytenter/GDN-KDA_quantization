"""Exercise real private audit logic on a tiny in-memory fixture with one SD receipt."""
from design import *
import tempfile, audit,build
def test():
    with tempfile.TemporaryDirectory() as d:
        r=Path(d);m='9B';w=r/'deploy'/m
        b=list(blocks('local','dev',m,0))[1]
        j=b['jobs'][0];k=int(j['method'][5:]);u=j['key'];tag=b['tag']
        save(r/'protocol.json',{});save(w/'warm.json',{});save(w/'frozen.json',{})
        build.bind(r,b,None)
        fn=audit.name(u,j['method'])
        out=w/'out'/tag
        ids=[44,248044];xx=[50,51]
        save(w/'input-tokens.json',{u:dict(input_ids=xx,input_sha256=ih(xx))})
        common=dict(ids=ids,finish=dict(type='stop'),output_sha256=ih(ids),input_sha256=ih(xx))
        save(w/'out'/b['ar']/'requests'/audit.name(u,'ar'),common)
        row=dict(before=1,after=2,accepted=0,k=k,verify_width=k+1,method=j['method'],group=band(u),
            graph=True,bursts=[k-1],draft_graph_steps=k-1,decisions=[],actions=[],wall_ns=1,sync_ns=0,switch_ns=0)
        save(out/'rounds'/fn,[row])
        x=dict(**common,rid=fn[:-5],key=u,group=band(u),job_id=j['job_id'],assignment=j,limit=4096,phase='dev',
            method=j['method'],protocol_sha=sha(r/'protocol.json'),protocol=sha(w/'plans'/(tag+'.json')),
            repeat=0,run_id=r.name,input_tokens=2,history_sha256='',output_tokens=2,first_tokens=1,
            decode_tokens=1,packets=[[1,1.0],[2,2.0]],start=0.,first_packet=1.,end=2.,ttft=1.,
            seconds=2.,decode_seconds=1.,rounds_sha256=sha(out/'rounds'/fn),rounds=1,verify_count=1,
            non_emitting_rounds=0,proposed=k,accepted=0,graph_steps=k-1,draft_steps=k-1,decisions=0)
        save(out/'requests'/fn,x)
        assert len(audit.check(r,b,{},None,partial=True)[0])==1
        def deny():
            try:audit.check(r,b,{},None,partial=True)
            except AssertionError:return
            raise AssertionError('corrupt resume accepted')
        save(out/'requests'/fn,dict(x,method='fixed0'),True);deny()
        save(out/'requests'/fn,x,True)
        save(out/'requests'/'extra.json',{});deny()
        (out/'requests'/'extra.json').unlink()
        save(out/'rounds'/fn,[],True);deny()
        save(out/'rounds'/fn,[row],True);save(out/'e.divergence.json',{});deny()
    print('PASS partial receipt, changed job, gap, round digest and divergence rejection')
if __name__=='__main__':test()
