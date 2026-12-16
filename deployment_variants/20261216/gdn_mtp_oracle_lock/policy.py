from base import *
def signals(x):
    p=x[:,:,0];meanprev=(p.cumsum(1)-p)/np.maximum(1,np.arange(15))
    return np.stack([-p,-x[:,:,2],x[:,:,4],-x[:,:,6].cumsum(1),np.column_stack([p[:,0]*0,-np.diff(p,axis=1)]),meanprev-p],-1)


from dataclasses import dataclass,replace

@dataclass(frozen=True)
class Plan:
    k:int
    visits:tuple
    split:float
    fee:float
    monitor:float=0.
    monitors:int=0
    shortened:int=0
    added:int=0
    first_lock:int=0
    original:int=0
    @property
    def cost(self):return self.fee+self.split+self.monitor
    @property
    def checks(self):return len(self.visits)

def walk(actions):
    seen=[];m=1
    while m<15:
        v=int(actions[m]);seen.append(m)
        if v>0:
            assert m<=v<=15
            return seen,v
        assert v<0 and m-v<15
        m-=v
    raise ValueError('invalid path')

def bill(s,vis,k,mon=(),obs=0.,**flags):
    # Split boundaries include observations even where the predictor is not run.
    pts=sorted(set(vis).union(mon))
    assert 1<=k<=15 and list(vis)==sorted(set(vis)) and all(0<m<=k for m in pts)
    assert all(m<15 for m in vis)
    delta=sum(s['delta'][a][b] for a,b in zip(pts,pts[1:]+[k]))
    # Untriggered monitor tokens have already been observed. Never bill them twice.
    fee=sum(s['fee'][b-a] for a,b in zip([0]+pts,pts) if b in vis)
    only=len(set(mon)-set(vis))
    return Plan(int(k),tuple(vis),float(delta),float(fee),float(obs*only),only,**flags)

def run(name,s,action,best,trigger,obs):
    # No outcome, target result, future feature or per-prefix clock is an input.
    vis,cap=walk(action)
    m=vis[-1]; stop=cap;short=added=0;mon=[]
    if name in ('B3','B6','B7'):
        for j in range(m+1,cap):
            if name=='B7':
                mon.append(j)
                if not trigger[j]:continue
            vis.append(j)
            if best[j]==j:
                stop=j;short=cap-j;break
    if name in ('B4','B5','B6') and cap>m and not short:
        while stop<15:
            vis.append(stop)
            new=int(best[stop])
            assert stop<=new<=15
            if new==stop:break
            stop=new;added=stop-cap
            if name=='B4':break
    assert not (added and short) and stop==cap-short+added
    return bill(s,vis,stop,mon,obs,shortened=short,added=added,first_lock=m,original=cap)

def ideal(s,p,L,opt):
    assert 0<=L<=15
    k=p.k;bad=L+1
    raw=lambda j:Plan(int(j),(),0.,0.)
    edit=lambda j: replace(p,k=int(j))
    point=next((m for m in p.visits if m>L),None)
    a6=p if point is None else bill(s,[m for m in p.visits if m<=point],point)
    end=min(k,bad)
    a7=bill(s,list(range(1,min(k-1,bad)+1)),end)
    d={'A0':p,'A1':replace(p,fee=0.),'A2':edit(end),'A3':edit(max(k,L)),
       'A5':edit(max(1,L) if L<=2 else k),'A6':a6,'A7':a7,'A8':raw(min(15,bad)),
       'A9':raw(opt),'A2+A3':edit(max(end,L)),'A2+A3-free':raw(max(end,L)),
       'A2+short':edit(max(1,L) if L<=2 else end),'A7-free':replace(a7,fee=0.),
       'depth-only':raw(k),'cut-at-L':edit(min(k,max(1,L)))}
    for v in (8,12,15):
        d['A4-'+str(v)]=edit(max(k,L) if L>=v else k)
        d['A2+A4-'+str(v)]=edit(max(end,L) if L>=v else end)
    return d
