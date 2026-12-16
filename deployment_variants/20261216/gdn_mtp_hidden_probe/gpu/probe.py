"""Capture outputs on graph at native positions, no second model forward."""
import os,hashlib
from time import perf_counter_ns
import numpy as np
class Reader:
 def __init__(self,torch,out):
    self.t=torch
    self.out=out
    self.layers=[]
    self.anchors={}
    self.active=int(os.environ['HP_CAPTURE'])
    self.cost=int(os.environ['HP_COST'])
    self.head=None
    self.runs={}
    (out/'vectors').mkdir(exist_ok=True)
 def forward(self,fn,owner,ids,pos,frame,stage,args,kw):
    if not stage or not self.active: return fn(owner,ids,pos,frame,*args,**kw)
    self.head=owner.lm_head.weight
    ht=frame.spec_info.hidden_states.clone()
    nums=ids.clone(),pos.clone()
    got=[]
    def keep(mod,inputs,outputs):
        if isinstance(outputs,tuple):got.extend([outputs[0].clone(),outputs[1].clone()])
        else:got.append(outputs.clone())
    h=owner.model.norm.register_forward_hook(keep)
    try:res=fn(owner,ids,pos,frame,*args,**kw)
    finally:h.remove()
    assert len(got)==2,len(got)
    meta=(ht,*got,*nums)
    if stage==1:self.first=meta
    else:self.layers.append(meta)
    return res
 def remember(self,key,n):
    if self.active:self.anchors[key]=[x[n-1:n].clone() for x in self.first]
 def export(self,key,pre,preview,scores,spec,case):
    t=self.t
    if not self.active:return {}
    assert len(self.layers)==14
    h,d,r,ids,pos=[t.cat(v,0) for v in zip(self.anchors[key],*self.layers)]
    assert d.shape==(15,4096) and h.dtype==r.dtype==d.dtype==t.bfloat16
    assert t.isfinite(d).all() and t.isfinite(h).all() and t.isfinite(r).all()
    assert ids.flatten().tolist()==preview[:-1],(ids.tolist(),preview)
    assert pos.flatten().tolist()==list(range(pre-1,pre+14)),(pos.tolist(),pre)
    assert t.equal(h[1:],d[:-1]), (h[1:]-d[:-1]).abs().max().item()
    # Preserve the native projection height, 4 rows for the seed, then 1.
    proj=t.cat([t.nn.functional.linear(x.unsqueeze(0).expand(4 if j==0 else 1,-1).contiguous(),self.head)[:1] for j,x in enumerate(d)]).float()[:,:scores.shape[1]]
    e=(proj-scores).abs()
    aligned=proj.argmax(1).tolist()
    name=spec['prefix_sha256']
    assert aligned==preview[1:],(aligned,preview)
    buf=t.cat([h[:1],d,r])
    if self.cost: self.buf=buf
    raw=buf.contiguous().view(t.uint16).cpu().numpy()
    path=self.out/'vectors'/(name+'.npy')
    if not self.cost:np.save(path,raw)
    info=dict(inputs=ids.flatten().tolist(),positions=pos.flatten().tolist(),shape=list(buf.shape),dtype='bf16',sha256=hashlib.sha256(raw.tobytes()).hexdigest(),max_error=e.max().item(),mean_error=e.mean().item(),top1=aligned)
    if self.out.name.startswith('qb') and case['group'] not in self.runs:
        w=t.eye(16,4096,device=d.device)
        x=t.empty(4096,dtype=d.dtype,device=d.device)
        def f():
            x.copy_(d[2]);return w@x.float()
        for _ in range(32):f()
        t.cuda.synchronize()
        a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        begin=perf_counter_ns();a.record()
        for _ in range(256):f()
        b.record();b.synchronize()
        info['micro']=dict(gpu_us=a.elapsed_time(b)*1000/256,wall_us=(perf_counter_ns()-begin)/256000)
        self.runs[case['group']]=True
    return info
