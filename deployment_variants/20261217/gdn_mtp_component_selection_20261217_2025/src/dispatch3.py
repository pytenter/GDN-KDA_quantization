"""One graph per reachable (prompt band, rule, observed length).
Positive actions lock a depth. Negative actions request additional proposals.
"""
import torch
from signals import vector
from control_cuda import Rule

def first_visit(info,method):
    if method in info.get('starts',{}):return info['starts'][method]
    if method in ('dloop','dloop-full','svip-opt'):return 3
    if method in ('single','interval'):return int(info[method].split('-')[1])
    return 1

def reachable(info,method,M):
    start=first_visit(info,method)
    if method in ('single','dloop'):return (start,)
    if method=='dloop-full':return tuple(range(3,3*(M//3),3))
    if method=='interval':return tuple(range(start,M,start))
    return tuple(range(start,M))

class OnlineRule(Rule):
    def __init__(self,config,group,kind,m,features,context):
        self.kind=kind;self.m=m;self.features=features
        self.device=features.device
        self.M=config['cap']
        self.minimum=max(config.get('kmin',{}).get(kind,3),m)
        self.context=context
        self.g=config['groups'][group]
        self.params=self.g[kind if kind in ('v2','a1','a2') else 'utility']
        self.ranges=torch.arange(self.minimum,self.M+1,device=self.device,dtype=torch.int64)
        tensor=lambda v:torch.as_tensor(v,device=self.device,dtype=torch.float32)
        self.price=self.params['price']
        self.cost=tensor(self.price['mean'][self.minimum-1:])
        self.slope=tensor(self.price['slope'][self.minimum-1:])
        self.surcharge=torch.zeros_like(self.cost)
        mode=self.params['model']['cost']
        if mode=='pieces':
            self.surcharge=tensor(self.params['segments']['delta'][m][self.minimum:])
        if mode=='segments' and m>1:
            self.surcharge=(self.ranges>m).float()*self.params['segments']['segment_mean']
        self.model=self.bind(config['models'][str(m)])
        self.continuation=()
        if kind in ('v2','a1','a2','utility') and m<self.M-1:
            opts=self.params['model']
            self.continuation=tuple(b for b in opts['steps'] if m+b<self.M)
            h=self.params['heads'][str(m)]
            self.norm=[tensor(h[k]) for k in ('mean','std')]
            self.piece=h['kind']=='piece'
            self.layers=[(tensor(w),tensor(b)) for w,b in zip(h['W'],h['B'],strict=True)]
            self.action=torch.tensor([0]+[-b for b in self.continuation],device=self.device,dtype=torch.int64)

    def value(self):
        m=self.m;M=self.M;kind=self.kind
        s=self.features[:,:m]
        def advance(b):return -b if m+b<M else M
        if kind=='svip-opt':
            return torch.where(s[0,-1,4]>self.params['svip_h']**2,m,advance(1))
        if kind in ('dloop','dloop-full'):
            threshold=self.params['dloop' if kind=='dloop' else 'full_gate']
            return torch.where(s[0,-3:,6].sum()<threshold,m,m+3 if kind=='dloop' or m+6>M else -3)
        x=vector(s,'F',array=torch)
        prob=self.affine(x,self.model).sigmoid().cummin(1).values
        if kind=='uncertain':
            lo,hi=self.params['uncertain_thresholds']
            return torch.where(prob[0,m]<lo,max(3,m),torch.where(prob[0,m]>=hi,advance(4),advance(1)))
        committed=1+prob.cumsum(1)[0,self.minimum-1:]
        price=self.cost
        opts=self.params['model']
        if opts['cost']=='context':
            price=(price+((self.context-self.price['center'])/10000)*self.slope).clamp_min(.001)
        if opts['cost'] in ('pieces','segments'):
            price=price+self.surcharge
        score=committed-self.params['rho']*price
        if kind in ('single','interval') and self.g[kind].endswith('ratio'):score=committed/price
        index=score.argmax().reshape(1)
        lock=self.ranges.index_select(0,index)[0]
        if kind=='interval':
            return torch.where(lock==m,m,advance(first_visit(self.g,kind)))
        if not self.continuation:return lock
        mu,sd=self.norm
        y=((torch.where(torch.isfinite(x),x,mu)-mu)/sd).clamp(-12.,12.)
        if self.piece:y=torch.cat((y,(y-.5).relu(),(y+.5).relu()),dim=1)
        for i,(w,b) in enumerate(self.layers):
            y=(y.relu() if i else y)@w+b
        gains=y[0] if opts['advantage'] else y[0]-score.index_select(0,index)[0]
        chosen=self.action.index_select(0,torch.cat((gains.new_zeros(1),gains)).argmax().reshape(1))[0]
        return torch.where(chosen==0,lock,chosen)

class Rules:
    def __init__(self,config,features,capture):
        self.spec=config;self.features=features;self.capture=capture
        self.context=features.new_zeros(())
        self.ready={}

    def output(self,group,kind,m):
        graph,value,_=self.ready[group,kind,m]
        graph.replay()
        return value

    def warm(self):
        from decide3 import Online
        for group,g in self.spec['groups'].items():
            from live import Live
            for kind in dict.fromkeys(self.spec['methods'][group]+[k for r in self.spec['cpu_checks'] if r['group']==group for k in r['rules']]):
                if kind.startswith('fixed') or kind in ('dv','specpp'):continue
                custom=self.spec['v3'][group].get(kind)
                ms=reachable(g,kind,self.spec['cap'])
                if kind in self.spec['live'][group]:ms=self.spec['live'][group][kind]['schedule']
                if custom:
                    if custom.get('restrict') in ('period','static'):ms=custom['schedule']
                    if custom.get('restrict')=='single':ms=[custom['first']]
                for m in ms:
                    rule=(Online if custom else Live)(self.spec,group,kind,m,self.features,self.context)
                    v=rule.value().new_empty(())
                    graph=self.capture(lambda:v.copy_(rule.value()))
                    self.ready[group,kind,m]=(graph,v,rule)

    def check(self,rows):
        # Independent features and decisions generated on CPU before deployment.
        for row in rows:
            self.features.copy_(self.features.new_tensor([row['features']]))
            self.context.fill_(row['ctx'])
            for kind,pairs in row['rules'].items():
                for m,expected in pairs:
                    found=int(self.output(row['group'],kind,m).item())
                    assert found==expected,(row['prefix'],kind,m,found,expected)
        return sum(sum(len(v) for v in r['rules'].values()) for r in rows)
