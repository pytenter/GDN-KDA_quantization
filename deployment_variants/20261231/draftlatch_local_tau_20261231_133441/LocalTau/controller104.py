"""r2 integration module. Only call from the segmented branch for the named arms.
The parent engine must initialize the draft seed and keep this object alive.
No imports of CUDA or PyTorch when used as a CPU reference.
"""
import math
TAUS=tuple(f'{v/100:.2f}' for v in (20,25,30,*range(35,56),60))
COST={op+str(k):(op,k) for k in (3,5,8,12) for op in ('read','lock')}
CF=('latest_cf','history_cf')
SPECIAL={'single104','stepwise','static5','force15',*CF,*COST}
def need(test,msg):
    if not test:raise ValueError(msg)
def project(q,m,offset=2,latest=False):
    """Select the raw j=m+offset logit. Layer storage is [inputs,outputs]."""
    j=m+offset-1
    need(offset in (1,2) and m>=1 and j<15,'illegal horizon')
    (w,b),=q['layers'];n=1 if latest else m
    need(len(w)==len(q['mu'])==len(q['sd'])==n and min(q['sd'])>0,'shape/sd')
    need(len(b)==15 and all(len(r)==15 for r in w),'expected a 15-column parent')
    return dict(mu=list(q['mu']),sd=list(q['sd']),layers=[[[[r[j]] for r in w],[b[j]]]])
def main_heads(cfg):
    heads=[cfg['live'][g]['linearTau11']['heads'] for g in ('speed8','speed32')]
    need(heads[0]==heads[1],'dual group mismatch')
    out={str(m):project(heads[0][str(m)],m) for m in range(1,14)}
    need(sum(len(q['mu'])+1 for q in out.values())==104,'parameter count')
    return out
def forward_cpu(q,x):
    import numpy as np
    (w,b),=q['layers']
    x=np.asarray(x,np.float32);need(x.shape==(len(w),),'input shape')
    z=np.clip((x-np.asarray(q['mu'],np.float32))/np.asarray(q['sd'],np.float32),-12,12)
    l=z@np.asarray(w,np.float32)+np.asarray(b,np.float32)
    return (np.float32(1)/(np.float32(1)+np.exp(-np.clip(l,-60,60))))[0]
def answer(m,p,tau,step=False):
    import numpy as np
    need(1<=m<=14 and str(tau) in TAUS,'invalid target')
    if m==14 and not step:return 15
    need(math.isfinite(p),'bad score')
    return (15 if m==14 else -1) if np.float32(p)>np.float32(tau) else (m if step else m+1)
def runtime_key(arm,tau):
    if arm in COST or arm=='static5':return 'single104','0.40'
    need(arm in ('single104','stepwise',*CF) and tau in TAUS,'unknown decision')
    need(arm=='single104' or tau=='0.40','wrong non-sweep threshold')
    return arm,tau
class Policy:
    """Pass wanted=[(arm,tau_as_string), ...] for this phase, excluding all native baselines.
    For CF pass fold-specific one-column heads from cf.train via cf['latest_cf' or 'history_cf'][str(m)].
    """
    def __init__(self,seg,cfg,wanted,cf=None,checking=False):
        import torch
        from predict3 import apply,bind
        self.seg=seg;self.checking=checking;self.graphs={}
        main_heads(cfg)
        need(all(a in SPECIAL for a,t in wanted),'unrelated baseline')
        for arm,tau in sorted({runtime_key(a,t) for a,t in wanted if a!='force15'}):
            step=arm=='stepwise'
            for m in range(1,15 if step else 14):
                latest=arm=='latest_cf'
                q=(cf[arm] if arm in CF else cfg['live']['speed8']['linearTau11']['heads'])[str(m)]
                if arm in CF:
                    head=q
                    (w,b),=q['layers']
                    need(len(w)==len(q['mu'])==len(q['sd'])==(1 if latest else m) and len(b)==1 and all(len(r)==1 for r in w),'CF head')
                else:
                    head=project(q,m,1 if step else 2,latest)
                bound=bind(head,seg.values.device)
                out=torch.empty((),device=seg.values.device,dtype=torch.long)
                yes=15 if m==14 else -1
                no=m if step else m+1
                def run(m=m,latest=latest,bound=bound,out=out,t=float(tau),yes=yes,no=no):
                    x=seg.values[:,m-1:m,0] if latest else seg.values[:,:m,0]
                    p=apply(bound,x).sigmoid()[0,0]
                    out.copy_(torch.where(p>t,yes,no))
                graph=seg._graph(run)
                self.graphs[arm,tau,m]=(graph,out,bound,head)
        if checking:
            for (arm,tau,m),(graph,out,bound,q) in self.graphs.items():
                for v in (.05,.83,.999):
                    seg.values.fill_(v);graph.replay()
                    x=seg.values[0,:m,0].tolist()
                    p=forward_cpu(q,x[-1:] if arm=='latest_cf' else x)
                    need(int(out.item())==answer(m,p,tau,arm=='stepwise'),str((arm,tau,m,p,v)))
    def read(self,key,m,active,ev,scalar):
        arm,tau=key
        graph,out,bound,head=self.graphs[arm,tau,m]
        ev('feature',self.seg.p_only[m-1].replay)
        ev('predict',graph.replay)
        active['decisions'].append(m)
        ans=int(scalar(out))
        if self.checking:
            x=self.seg.values[0,:m,0].tolist()
            p=forward_cpu(head,x[-1:] if arm=='latest_cf' else x)
            need(ans==answer(m,p,tau,arm=='stepwise'),str((arm,tau,m,p,ans)))
        return ans
    def chain(self,arm,tau,active,ev,scalar,piece):
        need(arm in SPECIAL,'do not route baselines here')
        if arm=='force15':
            for m in range(1,15):
                self.seg.p_only[m-1].replay();piece(m,m+1,True)
            active['c14']=self.seg.values[0,:14,0].tolist()
            return 15
        key=runtime_key(arm,tau)
        if arm in COST or arm=='static5':
            op,k=COST.get(arm,('lock',5))
            for m in range(1,k):
                self.read(key,m,active,ev,scalar)
                active['actions'].append(k if m==k-1 else -1)
                piece(m,m+1,True)
            if op=='read':self.read(key,k,active,ev,scalar)
            return k
        step=arm=='stepwise'
        for m in range(1,15):
            a=15 if m==14 and not step else self.read(key,m,active,ev,scalar)
            active['actions'].append(a)
            if step and a==m:return m
            need(a in (-1,m+1) and (not step or a==-1 or m==14),'bad action')
            piece(m,m+1,True)
            if a>0:return a
        raise RuntimeError('missing final decision')
