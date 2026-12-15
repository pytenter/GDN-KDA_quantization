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

# z = F1 5, F2 3, F3 16, F4 12, F5 12. Ring newest first. All causal.
W=48;S=5*W+4+12
def counters(device='cpu',table=None):
    tab=torch.as_tensor(table,dtype=torch.float,device=device) if table is not None else torch.full((16,7),.5,device=device)
    return (torch.arange(16,device=device)[None,:],torch.tensor([.5,.7,.9,.95,.99,.999],device=device),tab)
def summarize(x,t,pair,n,dep,ii,bins,tab):
    n=n.reshape(-1,1);dep=dep.reshape(-1,1)
    alive=ii<n-1;legal=(ii<n)&(ii<dep);reject=legal&~alive
    count=legal.sum(1).clamp_min(1)
    def mean(v):return (v*legal).sum(1)/count
    a=n-1;full=(a==dep)
    f1=torch.cat((a,dep,full,a/dep,n*(~full)),1)
    f2=(t*(ii==a)[:,:,None]).sum(1)
    f2=torch.cat((f2[:,0:1],f2[:,3:4],f2[:,2:3]),1)
    p=x[:,:,0];d=x[:,:,4]-pair[:,:,0];dp=p-pair[:,:,1];gap=pair[:,:,3];agree=pair[:,:,5]
    md=mean(d);ix=(ii-(count[:,None]-1)*.5)*legal
    s=(ix*d).sum(1)/ix.square().sum(1).clamp_min(1)
    f3=torch.stack([md,mean(dp),mean(gap),mean(agree),mean(pair[:,:,4].log1p()),
       mean(x[:,:,3]-t[:,:,3]),mean(x[:,:,2]-t[:,:,2]),mean(t[:,:,2]),mean((-gap).exp()),
       (d*alive).sum(1)/alive.sum(1).clamp_min(1),d.masked_fill(~alive,-1e6).amax(1)*(n[:,0]>1),
       (d*reject).sum(1),mean((d-md[:,None])**2).sqrt(),s,(gap*reject).sum(1),mean(d.abs())],1)
    ge=p[:,:,None]>=bins
    high=ge[:,:,2:]&legal[:,:,None]
    hits=(high&alive[:,:,None]).sum(1);nn=high.sum(1);bad=nn-hits
    f4=torch.cat([nn,hits,bad],1)
    index=ge.sum(2)+ii*7
    prior=tab.flatten().index_select(0,index.flatten()).reshape_as(p)
    r=(agree-prior)*legal
    def stats(mask):return [(r*mask).sum(1),(mask&legal).sum(1)]
    f5=torch.stack([r.sum(1),count,r.square().sum(1),(prior*legal).sum(1),*stats(ge[:,:,3]),
                    *stats(ii<3),*stats((ii>=3)&(ii<7)),*stats(ii>=7)],1)
    return torch.cat([f1,f2,f3,f4,f5],1),bad.float()
def history(memory,ema,ages):
    mask=memory[:,:,1]>0
    def pool(w):return memory[:,:w].sum(1)/mask[:,:w].sum(1,keepdim=True).clamp_min(1)
    values=torch.stack((memory[:,0],pool(4),pool(8),pool(16),ema),1)
    den=values[:,:,24:28].clamp_min(.001)
    bad=values[:,:,32:36]; U=values[:,:,36:]
    nc=U[:,:,1:2].clamp_min(.001)
    mu=U[:,:,:1]/nc
    residual=torch.cat([mu,(U[:,:,2:3]/nc-mu.square()).relu(),U[:,:,3:4]/nc,
                   U[:,:,4::2]/(U[:,:,5::2]+1.),U[:,:,5::2].log1p(),U[:,:,1:2].log1p()],2)
    ready=torch.cat([values[:,:,:32],bad/den,residual],2)
    trend=ready[:,0]-ready[:,3]
    return torch.cat([ready.flatten(1),trend[:,:1],trend[:,3:4],trend[:,8:10],
                 trend[:,32:36],ages[:,:4].log1p(),ages[:,4:].log1p()],1)
def columns(group):
    base=list(range(17))
    def seq(i,l,r):return list(range(17+i*W+l,17+i*W+r))
    def many(l,r):return sum([seq(i,l,r) for i in range(5)],[])
    end=17+W*5
    b=many(0,5)+[end,end+1];c=seq(0,5,8);d=many(8,24)+[end+2,end+3]
    e=many(24,36)+list(range(end+4,end+16));f=many(36,48)
    lean=b+many(10,12)+many(15,17)+many(22,23)+e+f
    allfeat=b+c+d+e+f
    groups={'A':[],'B':b,'C':c,'D':d,'E':e,'F':f,'G':b+d+e+f,'H':allfeat,
            'lean':lean,'cal':b+f,'match':b+d,'global':many(39,40),
            'length':many(0,1),'constant':allfeat,'shuffle':allfeat,'cross':allfeat,'width':allfeat}
    for j,w in enumerate(('1','4','8','16','ema')):groups['W'+w]=seq(j,8,24)
    groups['compactD']=b+[17+48*1+i for i in (8,9,10,15,17,19,23)]
    groups['compactR']=b+[17+48*1+i for i in (36,37,40,41,42,43)]+[17+48*4+36]
    groups['compactL']=b+[17+48*1+i for i in (10,11,15,16,32,33,36,37,40,41,42,43)]
    groups['globalNow']=[]
    return base+groups[group]
def init(N=1,device='cpu'):
    return [torch.zeros((N,*shape),device=device) for shape in ((16,W),(W,),(8,))]
def step(buffers,z,bad):
    memory,ema,ages=buffers
    ema.copy_(torch.where(memory[:,0,1:2]>0,ema*.8+z*.2,z))
    ages[:,:4].copy_(torch.where(bad>0,1.,torch.where(ages[:,:4]>0,ages[:,:4]+1,0.)))
    ages[:,4:].copy_((ages[:,4:]+1)*bad)
    memory.copy_(torch.cat([z[:,None,:],memory[:,:-1]],1))
