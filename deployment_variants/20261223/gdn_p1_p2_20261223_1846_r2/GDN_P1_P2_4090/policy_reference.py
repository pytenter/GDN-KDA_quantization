"""Semantic CPU oracle for qualification only. Inputs are 15 survival probabilities, p[0] for token 1.
Use actual FP32 graph outputs, compare to the independent CPU implementation, and inspect close ties.
Never call from the GPU measurement loop.
"""
import numpy as np

A_TAU={'8K':0.35338789336984755,'32K':0.3782330900255322}
ARMS=('A','B','FULL40','STATIC40','NOEXT40','NOLOCK40')

def step(arm,context,m,probs,static=None):
    if arm not in ARMS or context not in A_TAU or m not in range(1,16):
        raise ValueError('arm, context or observed depth')
    p=np.asarray(static if arm=='STATIC40' else probs,dtype=np.float32)
    if p.shape!=(15,) or not (np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1)) and np.all(p[1:]<=p[:-1])):
        raise ValueError('provide a monotone survival curve, and the frozen curve for STATIC40')
    if m==15:
        return 15,'verify',15
    tau=np.float32(A_TAU[context] if arm=='A' else .4)
    scores=np.r_[np.float32(0.),np.cumsum(p[m:]-tau,dtype=np.float32)]
    k=m+int(np.argmax(scores))
    if k==m and arm in ('NOEXT40','NOLOCK40'):
        return k,'verify',m
    if m==14 or (k<=m+1 and arm!='NOLOCK40'):
        return k,'lock',m+1
    return k,'recheck',m+1

if __name__=='__main__':
    import json,sys
    from pathlib import Path
    from check_queue import ROOT
    curves=json.loads((Path(sys.argv[1])/ROOT/'static_curves.json').read_text())['curves']
    for context,key in [('8K','speed8'),('32K','speed32')]:
        static=curves[key]['survival']
        m=1
        while True:
            k,act,t=step('STATIC40',context,m,np.ones(15),static)
            if act!='recheck':
                assert t==5
                break
            m=t
        for arm in ('A','B','FULL40','NOEXT40','NOLOCK40'):
            t=np.float32(A_TAU[context] if arm=='A' else .4)
            for m in range(1,16):
                for d in (-1,0,1):
                    p=np.full(15,t+d*1.e-4,dtype=np.float32)
                    k,act,j=step(arm,context,m,p)
                    assert k==(m if d<=0 else 15)
                    if m==15:
                        assert (act,j)==('verify',15)
                    elif d<=0:
                        assert (act,j)==(('verify',m) if arm in ('NOEXT40','NOLOCK40') else ('lock',m+1))
                    else:
                        assert (act,j)==(('lock' if m==14 else 'recheck'),m+1)
        for m in range(1,14):
            p=np.r_[np.ones(m+1),np.zeros(14-m)]
            assert step('NOEXT40',context,m,p)==(m+1,'lock',m+1)
            assert step('NOLOCK40',context,m,p)==(m+1,'recheck',m+1)
            assert step('B',context,m,p)==step('FULL40',context,m,p)
    print('PASS | CPU policy boundaries, lock vs extension, both STATIC40 normal depths = 5')
