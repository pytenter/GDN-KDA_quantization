"""Positive => lock final depth, negative => buy -action more proposals. All time in seconds."""
from predict3 import tensor,features,apply,survival,bind
import torch

def init(spec,m,device='cpu'):
    to=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    lo=max(m,spec['low'])
    options=[b for b in spec['steps'] if m+b<15]
    c=spec['cost']
    book={k:to(spec[k]) for k in ('rho',)}
    book.update(cost=to([x+y for x,y in zip(c,spec['delta'][m][1:])]),depth=torch.arange(1,16,device=device),lo=lo,
                neg=torch.tensor([-b for b in options],device=device,dtype=torch.long),options=options)
    h=spec['heads'].get(str(m))
    if h:book['value']=bind(h,device)
    return book

def score(p,book):
    lo=book['lo']
    survival_p=p.clamp(1e-6,1-1e-6)
    h=-(survival_p*survival_p.log()+(1-survival_p)*(1-survival_p).log()).mean(1)
    full=1+p.cumsum(1)-book['rho']*book['cost']
    valid=full[:,lo-1:]
    j=valid.argmax(1)
    best=valid.gather(1,j[:,None])[:,0]
    gap=valid.topk(2,dim=1).values
    gap=gap[:,0]-gap[:,1]
    return j+lo,best,h,gap

def design(p,m,best,h,gap):
    # Acceptance forecasts already summarize the visible features. No unseen token is used.
    return torch.cat((p,p*p,best[:,None],h[:,None],gap[:,None],p[:,m-1:m+1]*(1-p[:,m-1:m+1])),1)

def policy(p,m,spec,book):
    k,val,h,gap=score(p,book)
    mode=spec.get('restrict','free')
    if not book['options'] or mode=='single':return k
    if mode in ('static','period','noearly'):
        nxt=next((i for i in spec['schedule'] if i>m),15)
        if mode=='noearly':
            return torch.where(k==m,k,-1)
        if nxt==15:return k
        return torch.where(k<=nxt,k,m-nxt)
    kind=spec['kind']
    if kind in ('B','C'):
        signal=h if kind=='B' else gap
        edge=spec['threshold']
        low=signal<edge[0];high=signal>=edge[1]
        index=torch.where(low,0,torch.where(high,2,1))
        if 'map' not in book:return index
        action=book['map'].index_select(0,index)
        return torch.where(action==0,k,action)
    raw=apply(book['value'],design(p,m,val,h,gap))
    r=len(book['options'])
    if kind=='D1':raw=raw-val[:,None]
    if kind=='D4':raw=raw[:,:r]-spec['guard']*raw[:,r:].clamp_min(0).sqrt()
    if mode=='one':
        return torch.where(raw[:,0]>0,-1,k)
    i=raw.argmax(1)
    return torch.where(raw.gather(1,i[:,None])[:,0]>0,book['neg'].index_select(0,i),k)

class Online:
    def __init__(self,config,group,method,m,buf,ctx):
        self.s=config['v3'][group][method];self.m=m
        f=config['predictors'][self.s['model']]
        self.pred=bind(f['heads'][str(m)],buf.device)
        self.method=f['method'];self.fx=f['features'];self.ctx=ctx
        self.book=torch.as_tensor(f['book'],device=buf.device,dtype=torch.float32)
        self.buf=buf;self.rule=init(self.s,m,buf.device)
        if self.s['kind'] in ('B','C') and self.rule['options']:
            self.rule['map']=torch.tensor(self.s['map'][str(m)],device=buf.device,dtype=torch.long)
    def value(self):
        x=features(self.buf[:,:self.m],self.ctx,self.fx,self.book)
        p=survival(apply(self.pred,x),self.method)
        return policy(p,self.m,self.s,self.rule)[0]
