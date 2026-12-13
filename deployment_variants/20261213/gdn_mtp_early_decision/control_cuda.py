"""Small GPU-resident depth and continuation rules with one scalar dispatch."""

import torch

from signals import vector


class Rule:
    def __init__(self,config,group,kind,m,features,cfg):
        self.g=config["groups"][group]
        self.kind=kind
        self.m=m
        self.features=features
        self.device=features.device
        self.model=None
        self.minimum=max(3,m)
        self.ranges=torch.arange(self.minimum,8,device=self.device,dtype=torch.int64)
        self.cost=torch.as_tensor(self.g["cost"][self.minimum-3:],device=self.device,dtype=torch.float32)
        self.readers={}
        if kind in ("single","interval","uncertain","utility","profile"):
            self.model=self.bind(config["models"][str(m)]["model"])
        if kind=="utility":
            data=self.g["utility"][str(m)]
            self.readers={int(x):self.bind(v) for x,v in data.items()}
        self.continuation=tuple(sorted(self.readers))
        self.choices=torch.cat((self.ranges,self.ranges.new_tensor([m+b+8 for b in self.continuation])))
        self.interval=cfg.get("interval",1)

    def bind(self,model):
        return {k:torch.as_tensor(model[k],device=self.device,dtype=torch.float32)
                for k in ("mean","std","w","b")}

    @staticmethod
    def affine(x,head):
        safe=torch.where(torch.isfinite(x),x,head["mean"])
        z=(safe-head["mean"])/head["std"]
        return z.clamp(-12.,12.)@head["w"]+head["b"]

    def value(self):
        m=self.m
        kind=self.kind
        s=self.features[:,:m]
        if kind=="svip-opt":
            stop=s[0,-1,4]>self.g["svip_h"]**2
            return torch.where(stop,m,m+1+8)
        if kind=="dloop":
            stop=s[0,:,6].sum()<self.g["dloop"]
            return torch.where(stop,3,6)
        x=vector(s,self.g["family"],array=torch)
        prob=self.affine(x,self.model).sigmoid().cummin(1).values
        committed=1+prob.cumsum(1)[0,self.minimum-1:]
        if kind in ("single","interval","profile"):
            best=self.ranges[(committed/self.cost).argmax().reshape(1)][0]
            if kind=="interval":
                fallback=min(7,m+self.interval)
                return torch.where(best==m,m,fallback+8 if fallback<7 else fallback)
            return best
        if kind=="uncertain":
            low,high=self.g["uncertain_thresholds"]
            near=prob[0,m]
            short=min(7,m+1)
            long=min(7,m+4)
            return torch.where(near<low,max(3,m),
                  torch.where(near>=high,long+8 if long<7 else long,short+8 if short<7 else short))
        assert kind=="utility"
        terminal=committed-self.g["rho"]*self.cost
        continuation=[self.affine(x,self.readers[b]).reshape(1) for b in self.continuation]
        scores=torch.cat((terminal,*continuation)) if continuation else terminal
        return self.choices[scores.argmax().reshape(1)][0]


class DeviceRules:
    def __init__(self,config,features,interval,capture):
        self.spec=config
        self.feature_storage=features
        self.interval=interval
        self.capture=capture
        self.ready={}

    def output(self,group,kind,m):
        key=(group,kind,m)
        if key not in self.ready:
            rule=Rule(self.spec,group,kind,m,self.feature_storage,dict(interval=self.interval.get(group,1)))
            result=rule.value().new_empty(())
            graph=self.capture(lambda:result.copy_(rule.value()))
            # CUDA Graph records device addresses. The bound rule owns the
            # input coefficients and action vectors used on every replay.
            self.ready[key]=(graph,result,rule)
        graph,value,_=self.ready[key]
        graph.replay()
        return value

    def warm(self):
        for group,g in self.spec["groups"].items():
            for kind,m in (("single",g["m"]),("dloop",3)):
                self.output(group,kind,m)
            for kind in ("svip-opt","interval","uncertain","utility","profile"):
                for m in range(1,7):
                    self.output(group,kind,m)
