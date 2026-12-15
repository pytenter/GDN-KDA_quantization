"""Write immutable executable portfolios, CPU parity and scheduling metadata."""
from jointR import *
from plan import write
import sys
from collections import defaultdict
def entry(m,b,rule='look',edge=0.,context=True):
    f=m['features']
    return dict(model=m,book=b,rule=rule,edge=edge,context=context,feedback={'B':'length','A':'none','E':'lean','F':'lean','lean':'lean','cal':'lean','compactR':'lean','compactL':'lean'}.get(f,'full'))
def export(bank,title,examples,methods):
    ctl=read(Path('v3/fit/final-controller.json'))
    ctl['reliability']=read(Path('fit')/(examples+'-table.json'));ctl['joint']=bank;ctl['stage']='v4-'+title
    ctl['methods']=methods;ctl['parity']=[]
    for r in read(Path('checks')/(examples+'-examples.json')):
        y={k:r[k] for k in ('key','at','x','ctx','feature','group')};checks={}
        g=r['group'];x=torch.tensor(r['x'])[None]
        for method,j in bank[g].items():
            f=j['model'];s=[]
            from historyR import current
            mtx=torch.stack([torch.cat([current(x,m)[0],torch.tensor(r['feature'])])[columns(f['features'])] for m in range(1,15)])
            z=predict(mtx,bind(f,'cpu'),f['arch']).detach().numpy()[None]
            c=charge(j['book'],np.array([r['ctx']]),j['context'])
            a=decisions(z,c,np.array([[j['book']['rho']]]),j['rule'],j['edge'])[0]
            checks[method]=[(15 if m==14 else -1) if go else m for m,go in enumerate(a,1)]
        ctl['parity'].append(dict(y,checks=checks))
    path=Path('fit')/(title+'.json')
    if path.exists():assert read(path)==ctl
    else:write(path,ctl)
    print(path,file_hash(path),methods,len(ctl['parity']),flush=True)
    return ctl
def proto():
    d=dict(np.load('analysis/probe.npz'));i=np.ones(len(d['L']),bool)
    b={g:prices(g) for g in DATASETS}
    bank={g:{} for g in DATASETS}
    for var in ('A','B','H','lean'):
        x=feature(d,var)
        m=training(x,d['L'],i,'multi','ce',np.zeros((len(x),15)),d['timed'],epochs=10)
        m['features']=var
        for g in DATASETS:bank[g]['proto'+var]=entry(m,b[g])
    export(bank,'probe','probe',{g:list(bank[g]) for g in DATASETS})
if __name__=='__main__':proto()
