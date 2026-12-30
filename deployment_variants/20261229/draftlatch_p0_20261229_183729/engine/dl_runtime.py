"""Inserted alongside r2 online3.py. All warmup and graph capture is outside timers."""
import os,json
from pathlib import Path
from time import perf_counter_ns
CAPS={'cap4':4,'cap5':5,'cap8':8,'cap12':12,'linearTau11':15}
ALT=('rawU','single104','raw2','eq7','refit1','refit15','jointOLS','jointNo','joint1')
JOINT=('jointOLS','jointNo','joint1')
ONLY=('single104','refit1','joint1','eq7','raw2')
def project(head,m):
    (w,b),=head['layers']
    assert 1<=m<=13 and len(w)==m and len(b)==15 and all(len(r)==15 for r in w)
    return dict(mu=head['mu'],sd=head['sd'],layers=[[[[r[m+1]] for r in w],[b[m+1]]]])
def oracle(cfg,aux,g,a,m,s):
    import numpy as np
    if a in ONLY and m==14:return 15
    q=cfg['live'][g]['linearTau11']['heads'][str(m)]
    if a.startswith('refit'):q=aux[a][str(m)]
    if a in ('single104','joint1'):q=project(q,m)
    (w,b),=q['layers']
    x=np.clip((np.asarray(s,np.float32)-np.asarray(q['mu'],np.float32))/np.asarray(q['sd'],np.float32),-12,12)
    z=x@np.array(w,np.float32)+np.asarray(b,np.float32)
    p=1/(1+np.exp(-np.clip(z,-60,60)))
    if a not in ('rawU','raw2'):p=np.minimum.accumulate(p)
    if a in ONLY:return -1 if p[0 if len(p)==1 else m+1]>np.float32(.4) else m+1
    k=m+int(np.argmax(np.r_[np.float32(0.),np.cumsum(p[m:]-np.float32(.4),dtype=np.float32)]))
    if a in ('linno','jointNo'):return k if m==14 or k==m else -1
    return -1 if k>=m+2 else m+1

class Policy:
    def __init__(self,seg,rules,cfg,checking,stage):
        self.seg=seg;self.rules=rules;self.cfg=cfg;self.checking=checking
        self.graphs={};self.aux={}
        if stage not in ('main','qual'):return
        import torch
        from predict3 import apply,bind
        from p1_kernel import current
        self.aux=json.loads(Path(os.environ['DL_REFIT']).read_bytes())['heads']
        for g in ('speed8','speed32'):
            for a in ALT:
                for m in range(1,15):
                    if m==14 and a in ONLY:continue
                    kind='linno' if a=='jointNo' else 'linearTau11'
                    rule=rules.ready[g,kind,m][2]
                    q=cfg['live'][g][kind]['heads'][str(m)]
                    if a.startswith('refit'):q=self.aux[a][str(m)]
                    if a in ('single104','joint1'):q=project(q,m)
                    head=bind(q,seg.values.device)
                    out=torch.empty((),device=seg.values.device,dtype=torch.long)
                    def run():
                        if a in JOINT:current(seg,m-1)
                        if a in ('jointOLS','jointNo'):
                            out.copy_(rule.value())
                            return
                        raw=apply(head,seg.values[:,:m,0]).sigmoid()
                        p=raw if a in ('rawU','raw2','single104','joint1','refit1') else raw.cummin(1).values
                        if a in ONLY:
                            val=p[0,0 if a in ('single104','joint1','refit1') else m+1]
                            out.copy_(torch.where(val>.4,-1,m+1))
                        else:
                            k=m+torch.nn.functional.pad((p[:,m:]-rule.price).cumsum(1),(1,0)).max(1).indices[0]
                            stop=torch.where(k==m,k+16,k)
                            out.copy_(torch.where(k<=m+1,stop,-1))
                    gr=seg._graph(run)
                    self.graphs[g,a,m]=gr,out,head
        assert len(self.graphs)==2*(14*len(ALT)-len(ONLY))
        if checking:
            # Exercise all graph shapes, even if a qualification request stops early.
            for (g,a,m),(gr,out,_) in self.graphs.items():
                for v in (.05,.83,.999):
                    seg.values.fill_(v)
                    gr.replay()
                    ans=int(out.item())
                    if ans>15:ans=m+1
                    self.check(g,a,m,ans)
    def check(self,g,a,m,ans):
        s=self.seg.values[0,:m,0].tolist()
        cpu=oracle(self.cfg,self.aux,g,a,m,s)
        assert ans==cpu,(g,a,m,ans,cpu)
    def choose(self,g,a,m,active,ev,scalar):
        if m==14 and a in ONLY:return 15
        if a not in JOINT:ev('feature',self.seg.p_only[m-1].replay)
        graph,out,_=self.graphs[g,a,m]
        ev('joint' if a in JOINT else 'predict',graph.replay)
        active['decisions'].append(m)
        ans=scalar(out)
        if ans>15:
            assert a in ('rawU','refit15','jointOLS') and ans==m+16
            ans=m+1
        if self.checking:self.check(g,a,m,ans)
        return ans
    def chain(self,g,a,active,ev,scalar,decision,piece):
        if a=='force15':
            for m in range(1,15):
                self.seg.p_only[m-1].replay()
                piece(m,m+1,True)
            active['c14']=self.seg.values[0,:14,0].tolist()
            return 15
        if a.startswith(('lock','feat','device','read','trace')):
            return self.cost(g,a,active,ev,scalar,decision,piece)
        cap=CAPS.get(a,15)
        assert a in CAPS or a in ALT or a=='linno',a
        for m in range(1,cap):
            if a in CAPS or a=='linno':
                answer=decision(g,'linno' if a=='linno' else 'linearTau11',m-1,m)
            else:answer=self.choose(g,a,m,active,ev,scalar)
            if a in ('linno','jointNo'):
                assert answer in (-1,m,15) and (answer!=15 or m==14)
                if answer==m:
                    active['actions'].append(m)
                    return m
            else:
                assert answer in (-1,m+1)
                if m==cap-1 and answer<0:
                    assert cap<15
                    active['forced_cap']=True
                    answer=cap
            active['actions'].append(answer)
            piece(m,m+1,True)
            if answer>0:
                assert answer==m+1
                return answer
        raise AssertionError('missing final action')

    def cost(self,g,a,active,ev,scalar,decision,piece):
        # Same decisions (ignored) up to k-1. Only the extra final assessment varies.
        op=a.rstrip('0123456789');k=int(a[len(op):])
        assert k in (3,5,8,12)
        for m in range(1,k):
            decision(g,'linearTau11',m-1,m)
            active['actions'].append(k if m==k-1 else -1)
            piece(m,m+1,True)
        if op=='lock':return k
        if op=='trace':
            # Separate diagnostic run. CPU intervals and GPU timelines overlap.
            t0=perf_counter_ns()
            ev('last_feature',self.seg.p_only[k-1].replay)
            t1=perf_counter_ns()
            value=ev('last_predict',lambda:self.rules.output(g,'linearTau11',k))
            t2=perf_counter_ns()
            scalar(value)
            t3=perf_counter_ns()
            active['host_ns']=[t1-t0,t2-t1,t3-t2]
        else:
            ev('feature',self.seg.p_only[k-1].replay)
            if op in ('device','read'):
                value=ev('predict',lambda:self.rules.output(g,'linearTau11',k))
                if op=='read':scalar(value)
        return k

