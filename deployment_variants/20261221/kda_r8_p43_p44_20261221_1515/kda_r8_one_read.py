"""C5-10. Reference actions and historical clock regression, no generation."""
from pathlib import Path
import argparse,csv,json,hashlib,statistics,math
from collections import Counter
OLD='kda_r8_p41_p42_20261221_0949'
SHA='9e99a6d48f33713a56ba8c357df94a52f94d4f48c91dd13c82d6cb84d23804d3'
def sequential(best):
    x=best(1)
    assert 1<=x<=15
    if x<=2:return 2
    y=best(2)
    if y not in (2,3):raise RuntimeError(('C3 fold or cost error',x,y))
    return y
def best_gpu(values,head,price,m):
    import torch
    mu,sd,w,b=head[m]
    x=values[:,:m,0]
    p=torch.addmm(b,((x-mu)/sd).clamp(-12,12),w).sigmoid().cummin(1).values
    return (1+p.cumsum(1)[:,m-1:15]-price[m-1:15]).max(1).indices[0]+m
def write_depth(values,head,price,raw_k,debug=None):
    import torch
    a=best_gpu(values,head,price,1)
    b=best_gpu(values,head,price,2)
    # All reached b>3 values propagate to the host as errors.
    raw_k.copy_(torch.where(a<=2,2,b))
    if debug is not None:
        debug[0].copy_(a)
        debug[1].copy_(b)
def reference(values,head,price):
    """Separate, sequential control flow. Use only outside timing."""
    return sequential(lambda m:int(best_gpu(values,head,price,m)))
def params(model,band,device):
    import torch
    def arr(a):return torch.tensor(a,device=device,dtype=torch.float32)
    return ({m:[arr(model['heads'][str(m)][k]) for k in ('mean','std','w','b')] for m in (1,2)},arr(model['cost'][band]['charge']))
def public(p,test=False):
    def load(n):return list(csv.DictReader((p/n).open()))
    anchors={(r['key'],r['anchor']):r for r in load('anchors.csv')}
    fixed={(r['key'],r['anchor'],int(r['k'])):r for r in load('fixed_times.csv')}
    assert len(fixed)==3690 and len(anchors)==246
    assert json.loads((p/'verification.json').read_bytes())['model']==SHA
    result={}
    for row in load('oof.csv'):
        if row['method']!='C3':continue
        ix=row['key'],row['anchor']
        a=anchors[ix]
        assert row['fold']==a['fold'] and row['band']==a['band'] and ix not in result
        history=json.loads(row['actions'])
        k=sequential(lambda m:history[m-1][1])
        assert len(history)==(1 if history[0][1]<=2 else 2)
        n=1+min(int(a['L']),k)
        t=fixed[*ix,k]
        assert n==int(t['N'])
        ticks=lambda r:statistics.median(int(r['ns'+str(j)]) for j in (1,2,3))
        three=fixed[*ix,3]
        result[ix]=dict(key=ix[0],anchor=int(ix[1]),fold=a['fold'],band=a['band'],k=k,N=n,ns=ticks(t),N3=int(three['N']),ns3=ticks(three),best1=history[0][1],best2=history[1][1] if len(history)>1 else None)
    assert result.keys()==anchors.keys()
    for band,want in [('8K',(56,71,407,272.671,252.455)),('32K',(49,70,374,230.472,115.860))]:
        vals=[r for r in result.values() if r['band']==band]
        cnt=Counter(x['k'] for x in vals)
        n,ns,n3,ns3=(sum(x[k] for x in vals) for k in ('N','ns','N3','ns3'))
        tps=n*1e9/ns
        room=(n*ns3/(1.01*n3)-ns)/1e3/len(vals)
        print('historical only',band,cnt,n,tps,room)
        assert (cnt[2],cnt[3],n)==want[:3] and abs(tps-want[3])<.001 and abs(room-want[4])<.001
    if test:
        import torch
        torch.set_num_threads(1)
        x=torch.zeros(1,15,8);price=torch.zeros(15);buf=torch.empty((),dtype=torch.int32)
        heads={m:[torch.zeros(m),torch.ones(m),torch.zeros(m,15),torch.zeros(15)] for m in (1,2)}
        for a in range(1,16):
            for b in range(2,16):
                for i,k in enumerate([a,b],1):
                    v=heads[i][-1];v.fill_(-20);v[:k]=20
                price.copy_(torch.arange(1,16)*.5)
                write_depth(x,heads,price,buf)
                assert int(buf)==(2 if a<=2 else b)
                if a<=2 or b<=3:assert reference(x,heads,price)==int(buf)
                else:
                    try:reference(x,heads,price)
                    except RuntimeError:continue
                    raise AssertionError
        for m in heads:heads[m][-1].zero_()
        assert [int(best_gpu(x,heads,price,m)) for m in heads]==[1,2]
        print('PASS 210 decision combinations, unreachable-depth guard, ties')
    return result
def private(old,test=True):
    import torch
    torch.set_num_threads(1)
    rec=public(old/'public',test)
    src=(old/'frozen/models.json').read_bytes()
    assert hashlib.sha256(src).hexdigest()==SHA
    assert json.loads((old/'frozen/ready.json').read_bytes())['model']==SHA
    models=json.loads(src)['C3']
    panel=json.loads((old/'frozen/panel.json').read_bytes())
    assert len(panel)==246
    keys=set()
    for row in panel:
        ix=row['key'],str(row['anchor'])
        r=rec[ix];keys.add(ix)
        m=models[str(row['fold'])]
        assert row['key'] in m['test'] and row['key'] not in m['train']+m['external']
        assert str(row['fold'])==r['fold'] and row['band']==r['band']
        head,price=params(m,r['band'],'cpu')
        v=torch.empty(1,15,8);v.fill_(float('nan'));v[0,:2,0]=torch.tensor(row['prob'][:2])
        raw=torch.empty((),dtype=torch.int32)
        proof=torch.zeros(2,dtype=torch.int32)
        write_depth(v,head,price,raw,proof)
        assert int(raw)==reference(v,head,price)==r['k']
        assert int(proof[0])==r['best1'] and (r['best2'] is None or proof[1]==r['best2'])
        assert statistics.median(row['ns'][r['k']-1])==r['ns']
    assert len(keys)==246
    print('PASS all 246 private C3 actions and reference clocks')
    return rec
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path)
    ap.add_argument('--test-torch',action='store_true')
    ap.add_argument('--private-run',type=Path)
    args=ap.parse_args()
    public(args.repo/'results'/OLD,args.test_torch)
    if args.private_run:private(args.private_run,False)
