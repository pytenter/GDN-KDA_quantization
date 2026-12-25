"""Read controller tensors once at startup; extra decision probes are qualification-only."""
import numpy as np,torch
from live import marginal
from reference import decision
from predict3 import apply,survival
from actions import act,switch
from plan import write
from tau9_spec import BANDS,PRICE,check,cpu_step,signature
def bindings(rules,cfg,root):
    check(cfg)
    rows=[]
    pointers=set()
    for g in BANDS:
        for name,t in PRICE.items():
            for m in range(1,15):
                graph,val,r=rules.ready[g,name,m]
                assert graph is not None and r.mode==name and r.f=='F1b' and r.m==m
                assert r.q==cfg['live'][g][name] and switch(name)==(1,1)
                assert r.price.dtype==torch.float32 and r.price.ndim==0 and r.price.is_cuda
                assert r.price.item()==float(np.float32(t)),(g,name,m,t,r.price.item())
                assert r.price.data_ptr() not in pointers
                pointers.add(r.price.data_ptr())
            rows.append(dict(group=g,name=name,tau=t,fp32=float(np.float32(t)),graphs=14,heads=signature(cfg['live'][g][name]['heads'])))
    assert len(pointers)==252
    write(root/'tau9_bindings.json',dict(count=len(pointers),rows=rows))
def refcheck(rule,cfg,g,name,m,features,a):
    t=PRICE[name]
    p=survival(apply(rule.first,features[:,:m,0]),'logit')
    vals=marginal(p,m,rule.price)
    cpu,gap,s,scores=decision(cfg,g,name,m,features[0,:m].cpu().numpy())
    pp=p[0].cpu().numpy()
    e=float(abs(pp-s).max());d=float(abs(vals.cpu().numpy()[0]-scores).max())
    k=m+int(vals.max(1).indices.item())
    kk,j,ext=cpu_step(pp,m,t)
    assert k==kk and e<5e-5 and d<1e-4 and int(a)==cpu==j,(name,m,e,d,a,cpu,kk,k)
    return dict(m=m,tau=t,kstar=k,action=int(a),extend=bool(ext),error=e,score_error=d,gap=float(gap))
def verify(seg,rules,cfg,root):
    before=seg.graphs_created;worst=0.;out=[];total=0
    for g in BANDS:
        for name,t in PRICE.items():
            tau=np.float32(t)
            rng=np.random.default_rng(446)
            seq=np.vstack([np.full((1,15),v,np.float32) for v in (tau,np.nextafter(tau,np.float32(0)),np.nextafter(tau,np.float32(1)),tau-1e-4,tau+1e-4)]+[np.sort(rng.random((48,15),dtype=np.float32),axis=1)[:,::-1],(np.arange(15)[None,:]<np.arange(16)[:,None]).astype(np.float32)])
            signals=torch.as_tensor(seq,device='cuda')
            assert len(seq)==69
            for m in range(1,16):
                if m<15:
                    rule=rules.ready[g,name,m][2];price=rule.price
                    assert price.item()==float(tau)
                    for v in (0.,.4,.999999):
                        seg.values.fill_(v)
                        code=int(rules.output(g,name,m).item())
                        assert code==int(rule.value().item())
                        if code>15:assert code==m+16
                        ck=refcheck(rule,cfg,g,name,m,seg.values,m+1 if code>15 else code)
                        worst=max(worst,ck['error'])
                        assert (code>15)==ck['extend']
                ks=torch.empty(len(seq),dtype=torch.long,device='cuda');ans=torch.empty_like(ks)
                def run():
                    if m==15:ks.fill_(15);ans.fill_(15);return
                    ks.copy_(m+marginal(signals,m,price).max(1).indices)
                    ans.copy_(act(m,ks,switch(name)))
                gr=seg._graph(run);gr.replay();kg=ks.tolist();ag=ans.tolist()
                for i,p in enumerate(seq):
                    kk,j,ext=cpu_step(p,m,t)
                    assert (kg[i],ag[i])==(kk,j),(name,g,m,i,kg[i],ag[i],kk,j)
                    total+=1
            out.append(dict(band=g,arm=name,tau=t,all_cases=len(seq)*15,comparisons=len(seq)*14))
    assert total==18630
    write(root/'p12_checks.json',dict(comparisons=total,worst=worst,rows=out,added_graphs=seg.graphs_created-before))
