"""Offline only. Exact causal permutation of prior rounds, for every prefix and fold."""
import numpy as np,torch,sys
from historyR import history,counters,summarize
from reliabilityR import lookup,counts
from prepare import *
from jointR import panel_folds
import pandas as pd
def permute(title):
    d=dict(np.load('analysis/'+title+'.npz'));fold=panel_folds(d)
    mapping=dict(zip(d['key'],fold));src=read(Path('analysis/'+title+'-paths.json'))
    df=pd.read_csv('analysis/'+title+'-feedback.csv.gz')
    cnt={k:counts(v) for k,v in df.groupby('key') if k in mapping}
    cs=[sum(cnt[k] for k in cnt if mapping[k]!=f) for f in range(5)]
    shuffled=np.zeros((5,*d['H'].shape),dtype='f')
    for key in mapping:
        r=read(Path(src[key]));ix=np.flatnonzero(d['key']==key)
        def get(k,w):
            a=np.zeros((len(r),16,w),dtype='f')
            for i,z in enumerate(r):a[i,:len(z[k])]=z[k]
            return torch.from_numpy(a)
        vals=(get('x',6),get('target',5),get('pair',6),torch.tensor([t['accepted']+1 for t in r]),torch.tensor([t['k'] for t in r]))
        allz=[];rng=np.random.default_rng(int(sha256(('history-R:'+key).encode()).hexdigest()[:8],16))
        for f in range(5):
            table=lookup(cs[f] if mapping[key]==f else cs[f]-cnt[key])
            z,b=summarize(*vals,*counters(table=table));allz.append(z.numpy())
        z=np.stack(allz);b=b.numpy()
        for j in ix:
            n=d['r'][j]
            if not n:continue
            order=rng.permutation(n);t=z[:,order,:]
            ema=t[:,0,:]
            for u in range(1,n):ema=.8*ema+.2*t[:,u,:]
            ages=np.zeros((5,8),dtype='f')
            for col,h in enumerate(b[order].T):
                w=np.flatnonzero(h)
                if len(w):ages[:,col]=n-w[-1]
                ages[:,col+4]=np.cumprod(h[::-1]).sum()
            mem=np.zeros((5,16,z.shape[-1]),dtype='f')
            mem[:,:min(n,16),:]=t[:,::-1,:][:,:16]
            shuffled[:,j]=history(*map(torch.from_numpy,(mem,ema,ages))).numpy()
    np.savez_compressed('fit/'+title+'/shuffled.npz',H=shuffled)
    print('causal shuffles',shuffled.shape,flush=True)
if __name__=='__main__':permute(sys.argv[1])

