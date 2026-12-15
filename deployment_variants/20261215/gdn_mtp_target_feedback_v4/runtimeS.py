"""Single V4 model per active strategy, GPU-resident summaries. No speculative target calls."""
import torch
from historyR import S,init,counters,step,history,current,summarize,columns
from jointR import predict,bind,survival
class Feedback:
    def __init__(self,seg,cfg,rules):
        self.seg=seg;self.cfg=cfg;self.rules=rules
        dev=seg.tokens.device
        self.buffers=init(device=dev);self.counts=counters(dev,cfg["reliability"])
        self.hist=torch.zeros((1,S),device=dev)
        self.cv=torch.zeros((1,16,6),device=dev)
        self.log=seg.logits.new_zeros((16,seg.logits.shape[-1]))
        self.actual=torch.ones(1,device=dev,dtype=torch.long)
        self.depth=torch.ones(1,device=dev,dtype=torch.long)
        self.bin=torch.zeros(1,device=dev,dtype=torch.long)
        self.ids=torch.zeros((16,),device=dev,dtype=torch.long)
        self.xids=torch.tensor([0,1,3,4,6,2],device=dev)
        self.j=torch.arange(15,device=dev)
        self.pending={}
        self.update_graph={}
        self.device=dev
        self.heads={}
    def reset(self):
        for t in self.buffers:t.zero_()
        self.hist.zero_()
        self.cv.zero_();self.tmpP.zero_();self.tmpT.zero_()
    def state(self):
        self.hist.copy_(history(*self.buffers))
    def update(self,w,mode):
        ii,bins,table=self.counts;pos=ii[0,:w]
        # Mask padded/rejected rows explicitly, even though only masked reductions survive.
        k=w-1;ok=pos<self.actual[0];t=self.log[:w]
        if mode=='length':
            self.tmpT.zero_();self.tmpP.zero_()
        else:
            # No dense probability transfer. Limit expensive reductions to current width.
            z=torch.where(ok[:,None],t,0.)
            values=z.topk(2,dim=1).values
            peak=values[:,0];gap=peak-values[:,1]
            raw=z.gather(1,self.ids[:w,None]).squeeze(1)
            distance=peak-raw
            same=(pos<self.actual[0]-1).float()
            if mode=='full':
                shifted=z-peak[:,None];ex=shifted.exp();den=ex.sum(1)
                p1=den.reciprocal();p2=p1*(-gap).exp()
                ent=den.log()-(ex*shifted).sum(1)/den
                lp=-den.log()-distance
                rank=(z>raw[:,None]).sum(1)+1
                self.tmpT[0,:w].copy_(torch.stack([p1,p2,gap,ent,p1-p2],1))
                self.tmpP[0,:w].copy_(torch.stack([lp,lp.exp(),raw,distance,rank,same],1))
            else:
                self.tmpT[0,:w,2].copy_(gap)
                self.tmpP[0,:w,3].copy_(distance);self.tmpP[0,:w,5].copy_(same)
        self.cv[0,:k].copy_(self.seg.values[0,:k].index_select(1,self.xids))
        z,h=summarize(self.cv,self.tmpT,self.tmpP,self.actual,self.depth,ii,bins,table)
        step(self.buffers,z,h)
        self.state()
    def record(self,result,k,mode):
        if mode=='none':return
        if k==15 and mode!='length':
            self.seg.parts_graphs[14,15].replay()
        self.actual.copy_(result.accept_lens.reshape(1))
        self.depth.fill_(k)
        if mode!='length':
            self.ids[:k].copy_(self.seg.tokens[0,:k])
            self.log[:k+1].copy_(result.logits_output.next_token_logits[:k+1])
        self.update_graph[k+1,mode].replay()
    def load(self,g,method,entry):
        key=g,method
        f=entry['model']
        self.heads[key]=bind(f,self.device)
        p=entry['book']
        to=lambda v:torch.as_tensor(v,dtype=torch.float32,device=self.device)
        idx=torch.tensor(columns(f['features']),device=self.device,dtype=torch.long)
        c=to(p['mean'])+to(p['extra']);slope=to(p['slope'])
        self.pending[key]=(entry,idx,c,slope)
    def controller(self,g,method,m):
        entry,idx,c,slope=self.pending[g,method]
        z=current(self.seg.values[:,:m].index_select(2,self.xids),m)
        if entry['feedback']!='none':
            z=torch.cat([z,self.hist],1)
        x=z.index_select(1,idx)
        p=predict(x,self.heads[g,method],entry['model']['arch'])
        s=survival(p)[0]
        if entry['context']:c=c+(self.rules.context-entry['book']['center'])/10000.*slope
        rho=entry['book']['rho'];rule=entry['rule']
        if rule=='threshold':gain=s[m-1]
        elif rule=='myopic':gain=s[m]-rho*(c[m]-c[m-1])
        else:
            score=s[m:].cumsum(0)-rho*(c[m:]-c[m-1])
            gain=score.amax()
        # k=15 has no decision. Return 15 at m=14 to emit exactly the last proposal.
        return torch.where(gain>entry['edge'],15 if m==14 else -1,m)
    def warm(self):
        self.prior=None
        self.f0=self.hist.new_zeros((17,))
        self.z=self.hist.new_zeros((16,))
        from stopR import fast
        self.tmpP=self.cv.new_zeros((1,16,6));self.tmpT=self.cv.new_zeros((1,16,5))
        self.reset();self.seg.values.zero_();self.seg.tokens.zero_()
        modes=set()
        for g,which in self.cfg['joint'].items():
            for method,entry in which.items():
                self.load(g,method,entry);modes.add(entry['feedback'])
                for m in range(1,15):
                    a=self.actual.new_zeros(())
                    if entry['model']['arch']=='multi':
                        gr=self.seg._graph(lambda:fast(self,g,method,m,a))
                    else:
                        gr=self.seg._graph(lambda:a.copy_(self.controller(g,method,m)))
                    self.rules.ready[g,method,m]=(gr,a,None)
        if modes-{'none','length'}:self.seg.parts_graphs[14,15]=self.seg._graph(lambda:self.seg._stats(14,15))
        for mode in sorted(modes-{'none'}):
            for w in range(2,17):
                self.update_graph[w,mode]=self.seg._graph(lambda:self.update(w,mode))
        self.reset()
    def check(self,examples):
        n=0
        for r in examples:
            g=r['group']
            self.rules.context.fill_(r['ctx'])
            self.hist.copy_(self.hist.new_tensor(r['feature']))
            self.seg.values[0].index_copy_(1,self.xids,self.hist.new_tensor(r['x']))
            for method,actions in r['checks'].items():
                for m,expected in enumerate(actions,1):
                    v=self.rules.output(g,method,m).item()
                    assert v==expected,(g,method,m,v,expected)
                    n+=1
        self.reset()
        return n
