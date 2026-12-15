"""One causal feature contract shared by collection replay and Graph execution.
x columns [p1,p2,margin,H,log_pd,p1-p2], t columns [p1,p2,margin,H,p1-p2],
pair columns [logpt(d),pt(d),zt(d),max-z,rank,match]. No target row > first rejection.
"""
import torch
def current(x,m):
    # x[N,15,6]. Only current observed prefix is visible.
    y=x[:,:m];p=y[:,:,0];e=y[:,:,3];margin=y[:,:,2]
    mu=p.mean(1)
    one=torch.ones_like(mu)
    return torch.cat((y[:,-1],(m*one)[:,None],
        torch.stack((y[:,:,4].sum(1),p.amin(1),mu,e.amax(1),e.mean(1),margin.amin(1),
        (p[:,-1]-p[:,0])/max(1,m-1),(e[:,-1]-e[:,0])/max(1,m-1),
        (p.flip(1)>=.9).float().cumprod(1).sum(1),((p-mu[:,None])**2).mean(1)),1)),1)
def summarize(x,t,pair,n,dep,ii,bins):
    # n includes correction/bonus. For a full accept, row k is valid for target-only stats.
    n=n.reshape(-1,1);dep=dep.reshape(-1,1)
    alive=(ii<n-1);legal=(ii<n)&(ii<dep)
    reject=legal&~alive
    valid=(ii<=n-1)
    total=legal.float().sum(1).clamp_min(1)
    def mean(z):return (z*legal).sum(1)/total
    def single(z,mask):return (z*mask[:,:,None]).sum(1)
    last=single(t,ii==n-1)
    avg=single(t,valid)/n
    d=x[:,:,4]-pair[:,:,0];err=x[:,:,0]-pair[:,:,1]
    agree=pair[:,:,5];high=(x[:,:,0]>=.9)&legal
    hit=legal&alive
    diff=mean(d)
    f4=torch.stack((diff,mean(err),mean(pair[:,:,2]),mean(pair[:,:,3]),mean(pair[:,:,4].clamp_max(100).log1p()),
       mean(agree),(reject&high).sum(1)/high.sum(1).clamp_min(1),
       (d*hit).sum(1)/hit.sum(1).clamp_min(1),(d*reject).sum(1),
       d.masked_fill(~legal,-1e9).amax(1),mean((d-diff[:,None])**2).sqrt(),
       (pair[:,:,3]*reject).sum(1),((x[:,:,0]>=.99)&reject).sum(1).float()),1)
    a=n-1;full=(a==dep)
    f2=torch.cat((a.float(),dep.float(),full.float(),a/dep,(a==0).float(),
          ((a>=1)&(a<3)&~full).float(),((a>=3)&(a<7)&~full).float(),((a>=7)&~full).float()),1)
    p=x[:,:,0:1]
    b=(p>=bins[:-1])&(p<bins[1:])&legal[:,:,None]
    counts=torch.stack((b.float().sum(1),(b*agree[:,:,None]).sum(1),(b*p).sum(1)),2)
    return torch.cat((f2,last,avg,f4),1),counts
def history(memory,ema,histogram):
    # newest first, 31 statistics each, dep>0 iff row exists
    hist=memory
    mask=hist[:,:,1]>0
    def pool(w):return hist[:,:w].sum(1)/mask[:,:w].sum(1,keepdim=True).clamp_min(1)
    last=hist[:,0];means=[pool(w) for w in (4,8,16)]
    h=torch.cat([last]+means+[ema],1)
    trend=last-means[-1]
    count,matched,confidence=histogram.unbind(2)
    # Beta shrinkage toward each bin's midpoint, not a claim of expected calibration.
    prior=histogram.new_ones((1,6))
    prior[:,0]=.25;prior[:,1]=.60;prior[:,2]=.80;prior[:,3]=.925;prior[:,4]=.97;prior[:,5]=.995
    rate=(matched+4*prior)/(count+4)
    avg=(confidence+4*prior)/(count+4)
    return torch.cat((h,trend[:,[0,3,18,19]],torch.stack((count.log1p(),rate,avg,rate-avg),2).flatten(1)),1)
def columns(group):
    # F0+F1 have 17 columns. Last/4/8/16/EMA summaries are 31 columns each.
    base=list(range(17))
    def span(i,lo,hi):return list(range(17+31*i+lo,17+31*i+hi))
    def stacked(lo,hi):return sum([span(i,lo,hi) for i in range(5)],[])
    f2=stacked(0,8)+[172,173];f3=span(0,8,18)+span(4,8,13)
    f4=stacked(18,31)+[174,175];f5=list(range(176,200))
    all_=f2+f3+f4+f5
    s={'A':list(range(7)),'B':base,'C':base+f2,'D':base+f3,'E':base+f4,'F':base+f5,'G':base+all_,
       'last':base+span(0,8,13),'avg':base+span(0,13,18),'emaT':base+span(4,8,13),
       'length':base+stacked(0,1),'lean':base+f2+stacked(10,11)+stacked(21,22)+stacked(23,24)+stacked(29,30),
       'cal':base+f2+f5,'match':base+f2+f4,'constant':base+all_,'shuffle':base+all_,'width':base+all_}
    for i,w in enumerate(('1','4','8','16','ema')):s['W'+w]=base+span(i,18,31)
    for d in (16,32,64):
        s['H'+str(d)]=base+all_+sum([list(range(200+j*64,200+j*64+d)) for j in range(4)],[])
    return s[group]
def counters(device='cpu'):
    return torch.arange(16,device=device)[None,:],torch.tensor([0,.5,.7,.9,.95,.99,1.001],device=device)
def init(N=1,device='cpu'):
    return [torch.zeros((N,*shape),device=device) for shape in ((16,31),(31,),(6,3))]
def step(buffers,z,bins):
    memory,ema,hist=buffers
    ema.copy_(torch.where(memory[:,0,1:2]>0,ema*.8+z*.2,z))
    memory.copy_(torch.cat([z[:,None,:],memory[:,:-1]],1))
    hist.add_(bins)

