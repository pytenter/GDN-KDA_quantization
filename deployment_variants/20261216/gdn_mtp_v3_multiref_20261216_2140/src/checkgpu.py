def test_scores(torch,seg,cfg,rules,root):
    from plan import write
    from reference import decision
    import numpy as np
    from predict3 import apply,survival
    err=[];gap=[];scoreerr=[]
    for g in ['speed8','speed32']:
        for m in range(1,15):
            name='lean'
            rule=rules.ready[g,name,m][2]
            for v in [0.,1.,.999999,.0001,.5]:
                seg.values.fill_(v)
                z=survival(apply(rule.first,seg.values[0:1,:m,0]),'logit')
                cpu,a,s,scores=decision(cfg,g,name,m,seg.values[0,:m].cpu().numpy())
                err.append(float(abs(z.cpu().numpy()[0]-s).max()))
                scoreerr.append(float(abs((1+z.cumsum(1)[0,m-1:]-rule.cost).cpu().numpy()-scores).max()))
                gap.append(float(a))
                assert int(rule.value())==int(rules.output(g,name,m))==cpu
    # Same reduction as score.max(1), using exact and near ties.
    t=torch.tensor([[1.,1.],[1.,1.00001],[1.00001,1.]],device='cuda')
    a=t.new_empty((3,),dtype=torch.long)
    graph=seg._graph(lambda:a.copy_(t.max(1).indices))
    graph.replay();assert a.tolist()==[0,1,0]
    write(root/'numeric.json',dict(n=len(err),max_survival_error=max(err),max_score_error=max(scoreerr),min_margin=min(gap),tie=a.tolist()))
