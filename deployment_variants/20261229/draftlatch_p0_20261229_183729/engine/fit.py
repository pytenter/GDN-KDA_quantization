"""Train two independent controls on the identical 9B development examples.
The official controller is never changed. No Qwen-4B labels or main inputs here.
"""
from design import *
import numpy as np
def source(base):
    for sub,kind in [('gdn_tau40_pred_cost_20261225_091236','p1'),('gdn_p01_gpu0_20261225_2247','p01')]:
        root=Path(os.environ.get(kind.upper()+'_DIR',base/sub))
        required=[root/n for n in ('DONE.json','protocol.json','jobs.csv','panel.csv','deploy/9B/frozen.json')]
        for v in rows(HERE/'data/dev.csv'):
            g=v['gpu'];u=v['unit'];w=root/'deploy/9B/out'
            sd,ar=('collect'+g,'baseAR'+g) if kind=='p1' else ('force','AR')
            required.extend([w/sd/'complete.json',w/sd/'manifest.json',w/sd/'requests'/rid(u,'force15'),
                             w/sd/'rounds'/rid(u,'force15'),w/ar/'requests'/rid(u,'ar')])
        if all(z.is_file() for z in required):return kind,root
    return 'collect',None

def extract(kind,root):
    w=root/'deploy/9B'
    if kind!='collect':
        assert sha(w/'frozen.json')==PINS['9B']
        done=rd(root/'DONE.json')
        assert done['verified'] and done['collection' if kind=='p1' else 'force']==64
        assert sha(root/'jobs.csv')=={'p1':'db7a2c79417237ceb7bb59c5da2b04de71463f0b883baf16c0048a65948a275d',
            'p01':'d8d2bfdaeaab3d0d9d67fab294453bc8be6dac7add244a8fc3dfb8e6cf74a848'}[kind]
        assert sha(root/'panel.csv')==sha(HERE/'data/dev.csv')
    data=[];proof=[];count=0
    for row in sorted(rows(HERE/'data/dev.csv'),key=lambda x:x['unit']):
        g=int(row['gpu']);key=row['unit']
        sd,ar={'p1':('collect'+str(g),'baseAR'+str(g)),'p01':('force','AR'),
               'collect':(tag('collect',g,False),ref('collect',g))}[kind]
        d=w/'out'/sd
        f=rid(key,'force15')
        x=rd(d/'requests'/f)
        z=rd(w/'out'/ar/'requests'/rid(key,'ar'))
        meta=rd(d/'manifest.json')
        assert x['protocol']==meta['protocol'] and x['protocol_sha']==sha(root/'protocol.json')
        assert meta['ring']==32 and meta['kmax']==15 and meta['natural_stop'] and meta['seed']==1 and meta['sglang']=='0.5.19'
        assert x['ids']==z['ids'] and x['finish']==z['finish'] and x['input_sha256']==z['input_sha256']==row['fingerprint']
        assert ih(x['ids'])==x['output_sha256']==z['output_sha256']
        file=d/'rounds'/f
        assert x['rounds_sha256']==sha(file)
        proof.append([key,sha(file)])
        assert x['limit']==4096 and x['method']=='force15' and x['key']==key
        seq=rd(file);cur=1
        assert len(seq)==x['rounds'] and rd(d/'complete.json')['passed']
        for a in seq:
            count+=1
            assert a['key']==key and a['method']=='force15' and a['before']==cur and a['k']==15 and a['graph'] and a['verify_width']==16
            n=len(x['ids']);l=a['accepted']
            assert 0<=l<=15 and 0<a['after']-cur<=l+1 and (a['after']==n or a['after']==cur+l+1)
            if n-cur>16:
                v=a['p1b' if kind=='p01' else 'c14'][:14]
                assert len(v)==14 and all(math.isfinite(z) and 0<=z<=1 for z in v)
                data.append(v+[l])
            cur=a['after']
        assert cur==len(x['ids'])
    assert count==11147 and len(data)==11022 and sum(v[-1]>=5 for v in data)==3195, '9B dev forced trace mismatch'
    return np.asarray(data,np.float64),h(raw(proof))

def solve(x,y):
    # Newton with L2 coefficient 1e-4 on standardized non-intercept weights, no column coupling.
    n,d=x.shape
    a=np.column_stack([x,np.ones(n)])
    w=np.zeros(d+1)
    reg=np.r_[np.full(d,1e-4),0.]
    for _ in range(60):
        z=a@w
        p=1/(1+np.exp(-np.clip(z,-60,60)))
        grad=a.T@(p-y)/n+reg*w
        if abs(grad).max()<1.e-9:break
        H=(a.T*(p*(1-p)))@a/n+np.diag(reg)+np.eye(d+1)*1e-12
        step=np.linalg.solve(H,grad)
        def loss(u):
            z=a@u
            return np.mean(np.logaddexp(0.,z)-y*z)+.5*reg@(u*u)
        scale=1.
        while loss(w-scale*step)>loss(w)+1e-13:
            scale/=2
            assert scale>1.e-10
        w-=scale*step
    assert np.isfinite(w).all() and abs(grad).max()<1.e-7
    return w
def fit(data):
    heads={};single={}
    for m in range(1,15):
        X=data[:,:m];mu=X.mean(0);sd=X.std(0).clip(1e-4)
        x=np.clip((X-mu)/sd,-12,12)
        def model(js):
            mat=np.stack([solve(x,(data[:,-1]>=j).astype(float)) for j in js],axis=1)
            return dict(mu=mu.tolist(),sd=sd.tolist(),layers=[[mat[:-1].tolist(),mat[-1].tolist()]])
        heads[str(m)]=model(range(1,16))
        if m<=13:
            single[str(m)]=model([m+2])
            for w,v in zip(heads[str(m)]['layers'][0],single[str(m)]['layers'][0]):
                np.testing.assert_allclose(np.asarray(w)[...,m+1],np.asarray(v)[...,0],rtol=0,atol=1e-9)
    return dict(refit1=single,refit15=heads)
def train(root,kind,old):
    x,proof=extract(kind,old or root)
    path=root/'refit.json'
    info=dict(source=kind,proof=proof,rows=len(x),prompts=32,model='9B',features='top1_history',optimizer='Newton BCE mean + 0.00005 ||W||^2')
    if path.exists():
        assert rd(path)['info']==info
    else:
        save(path,dict(info=info,heads=fit(x)))
    return sha(path)

