"""Small, frozen-backbone probes for acceptance survival."""

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.decomposition import PCA
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Spec:
    method: str
    width: int = 64
    depth: int = 1
    rank: int = 8
    norm: str = "scale"
    layout: str = "best4"
    pairs: tuple = ()


class Transform:
    """Fold-fitted compression and scaling. Serving uses the saved arrays."""

    def __init__(self,arrays=None):
        self.arrays={} if arrays is None else arrays

    def project(self,key,x,rows,rank):
        if key not in self.arrays:
            pca=PCA(n_components=min(rank,len(rows)-1,x.shape[-1]),
                    svd_solver="randomized",random_state=821)
            pca.fit(x[rows])
            self.arrays[key]=pca.mean_,pca.components_.T
        mean,matrix=self.arrays[key]
        return ((x-mean)@matrix).astype(np.float32)

    def scale(self,key,x,rows):
        x=np.asarray(x,np.float32)
        finite=np.isfinite(x)
        if key not in self.arrays:
            n=finite[rows].sum(0)
            train=np.where(finite[rows],x[rows],0)
            mean=train.sum(0)/np.maximum(1,n)
            sq=np.where(finite[rows],(train-mean)**2,0).sum(0)/np.maximum(1,n)
            self.arrays[key]=mean.astype(np.float32),np.maximum(sq**.5,1e-5).astype(np.float32)
        mean,scale=self.arrays[key]
        return np.clip((np.where(finite,x,mean)-mean)/scale,-12.,12.).astype(np.float32)

    def save(self,path):
        np.savez(path,**{f"{k}_{i}":value for k,arr in self.arrays.items() for i,value in enumerate(arr)})

    @classmethod
    def from_file(cls,path):
        with np.load(path,allow_pickle=False) as source:
            payload={key[:-2]:(source[key],source[key[:-2]+"_1"]) for key in source.files if key.endswith("_0")}
        return cls(payload)


def prepare(data,train,transform=None):
    c=data.cols
    prep=Transform() if transform is None else transform
    rows=np.flatnonzero(train)
    draft=c["draft"]
    logp=np.log(np.maximum(draft[:,:,0],1e-30))
    pro=np.column_stack((logp,logp.sum(-1),logp.min(-1),logp.mean(-1),np.diff(logp,axis=-1)))
    d=draft[:,:,[1,2,3,4,5]].reshape(len(draft),-1)
    logs=prep.scale("p",pro,rows)
    confidence=np.column_stack((logs,prep.scale("draft_stats",d,rows)))
    draft_raw=c["draft_hidden"]
    embed=c["embedding"]
    token_rows=(rows[:,None]*3+np.arange(3)).reshape(-1)
    projected=prep.project("draft_h",draft_raw.reshape(-1,draft_raw.shape[-1]),token_rows,64)
    embeddings=prep.project("draft_emb",embed.reshape(-1,embed.shape[-1]),token_rows,24)
    hd=prep.scale("draft_hidden_scale",projected.reshape(len(draft),-1),rows)
    he=prep.scale("embedding_scale",embeddings.reshape(len(draft),-1),rows)
    target=prep.project("target_h",c["target"],rows,80)
    ht=prep.scale("target_scale",target,rows)
    hist=prep.scale("history",c["history"],rows)
    context=prep.scale("context",c["context"],rows)
    hd_e=np.column_stack((hd,he))
    combined=np.column_stack((confidence,hd_e,ht,hist,context))
    simple=prep.project("state_statistics",prep.scale("state_in",c["simple"],rows),rows,64)
    simple=prep.scale("state_projected",simple,rows)
    panels=dict(A=hist,B=logs,C=confidence,D=hd,E=ht,F=combined,
                G=np.column_stack((combined,simple)),D_full=draft_raw.reshape(len(draft),-1),
                E_full=c["target"])
    return panels,dict(draft=hd_e,target=ht,joint=np.column_stack((hd_e,ht))),prep


class Estimator(nn.Module):
    def __init__(self,spec,input_dim,query_dim,seed):
        super().__init__()
        self.spec=spec
        self.path=spec.method
        if spec.depth==0:
            self.trunk=nn.Identity()
            ordinary=input_dim
        else:
            self.trunk=nn.Sequential(nn.Linear(input_dim,spec.width),nn.GELU())
            if spec.depth==2:
                self.trunk.extend([nn.Linear(spec.width,spec.width),nn.GELU()])
            ordinary=spec.width
        self.base=nn.Linear(ordinary,7)
        if spec.method not in "HIJKLMOP":
            return
        rank=spec.rank
        if spec.method=="H":
            gen=np.random.default_rng(seed)
            main=np.linalg.qr(gen.standard_normal((rank,rank)))[0][:,:4].T
            self.register_buffer("fixed",torch.as_tensor(main,dtype=torch.float32))
        elif spec.method!="I":
            self.fixed=nn.Parameter(F.normalize(torch.randn(4,rank),dim=-1))
            if spec.method in "KLMOP":
                self.query=nn.Sequential(nn.Linear(query_dim,rank),nn.Tanh(),
                                         nn.Linear(rank,4*rank,bias=False))
        dim=len(spec.pairs)*rank
        if spec.norm=="scale":
            dim+=len(spec.pairs)
        bottleneck=min(32,max(8,rank))
        self.branch=nn.Sequential(nn.Linear(dim,bottleneck),nn.GELU(),nn.Linear(bottleneck,1))

    def queries(self,ctx):
        q=self.fixed[None,:,:]
        if self.path in "KLMOP":
            q=q+self.query(ctx).reshape(-1,4,self.spec.rank)
        return F.normalize(q,dim=-1).expand(len(ctx),-1,-1)

    def state_logits(self,y,rms):
        if self.spec.norm!="raw":
            y=y/rms.clamp_min(1e-5)[:,None,:,None]
        y=y.flatten(2)
        if self.spec.norm=="scale":
            y=torch.cat((y,rms.clamp_min(1e-5).log()[:,None,:].expand(-1,4,-1)),-1)
        return self.branch(y).squeeze(-1)

    def combine(self,x,y,rms):
        logits=self.base(self.trunk(x))
        return torch.cat((logits[:,:3],logits[:,3:]+self.state_logits(y,rms)),dim=1)

    def forward(self,x,ctx,bank,rms):
        if self.path=="I":
            y=bank[:,None,:,:].expand(-1,4,-1,-1)
        elif self.path in "HJKLMOP":
            y=torch.einsum("nsvk,njk->njsv",bank,self.queries(ctx))
        else:
            return self.base(self.trunk(x))
        return self.combine(x,y,rms)


def size(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mode(spec):
    return {"K":"draft","L":"target","M":"joint","O":"joint","P":"joint"}.get(spec.method,"joint")


def permutation(data,mask,seed):
    rng=np.random.default_rng(seed)
    mapping=np.arange(len(data.meta))
    lengths=data.cols["context"][:,2]
    prompt=data.key
    for g in sorted(set(data.group[mask])):
        for r in sorted(set(data.role[mask])):
            group=np.flatnonzero(mask&(data.group==g)&(data.role==r))
            order=group[np.argsort(lengths[group],kind="stable")]
            if len(order)<2:
                continue
            blocks=np.array_split(order,max(1,len(order)//40))
            while True:
                bad=next((i for i,block in enumerate(blocks)
                          if 2*np.unique(prompt[block],return_counts=True)[1].max()>len(block)),None)
                if bad is None:
                    break
                if len(blocks)==1:
                    raise ValueError(("length-matched shuffle has a majority prompt",g,r))
                left=min(bad,len(blocks)-2)
                blocks[left:left+2]=[np.concatenate(blocks[left:left+2])]
            for block in blocks:
                values=block[np.argsort(prompt[block],kind="stable")]
                _,counts=np.unique(prompt[values],return_counts=True)
                m=int(counts.max())
                shift=rng.integers(m,len(values)-m+1)
                mapping[values]=np.roll(values,shift)
    assert np.all(mask[mapping[mask]])
    assert np.all(data.group[mask]==data.group[mapping[mask]])
    assert np.all(data.role[mask]==data.role[mapping[mask]])
    assert np.all(prompt[mask]!=prompt[mapping[mask]])
    return mapping


def tensors(spec,data,panels,conditions,mask,seed,device):
    rows=np.flatnonzero(mask)
    m=spec.method
    inputs=panels.get(m,panels["F"])[rows]
    if m in ("D_full","E_full"):
        # Per-example RMS scaling has no fitted test statistics.
        scale=np.sqrt(np.mean(inputs**2,axis=1,keepdims=True)).clip(1e-5)
        inputs=inputs/scale
    ctx=conditions[mode(spec)]
    raw_state=m in "HIJKLMOP"
    if raw_state:
        state_rows=rows
        query_rows=rows
        if m in ("O","P"):
            perm=permutation(data,mask,seed+509)
            if m=="O":
                state_rows=perm[rows]
            else:
                query_rows=perm[rows]
        bank=data.view(spec.pairs,spec.rank,"native_read" if m=="I" else "bank")[state_rows]
        lid,hid=np.asarray(spec.pairs,dtype=int).T
        rms=data.cols["rms"][state_rows[:,None],lid[None,:],hid[None,:]]
        ctx=ctx[query_rows]
    else:
        ctx=ctx[rows]
        bank=rms=np.zeros((len(rows),1),np.float32)
    return tuple(torch.as_tensor(v,dtype=torch.float32,device=device) for v in (inputs,ctx,bank,rms))


def fit(spec,data,panels,conditions,train,seed,device,epochs):
    torch.manual_seed(seed)
    first=tensors(spec,data,panels,conditions,train,seed,device)
    model=Estimator(spec,first[0].shape[-1],first[1].shape[-1],seed).to(device)
    y=torch.as_tensor(data.cols["survival"][train],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.018)
    gen=torch.Generator(device="cpu").manual_seed(seed+81)
    for epoch in range(epochs):
        for idx in torch.randperm(len(y),generator=gen).split(192):
            optimizer.zero_grad(set_to_none=True)
            idx=idx.to(device)
            z=model(*(v[idx] for v in first))
            loss=F.binary_cross_entropy_with_logits(z,y[idx])
            loss.backward()
            optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def prediction(model,spec,data,panels,conditions,scope,seed,device):
    args=tensors(spec,data,panels,conditions,scope,seed,device)
    parts=[]
    for start in range(0,len(args[0]),256):
        pred=model(*(a[start:start+256] for a in args)).sigmoid().cpu().numpy()
        parts.append(pred)
    return np.concatenate(parts)


def save_estimator(path,model,spec,panels,conditions,seed):
    temp=path.with_suffix(".tmp")
    torch.save(dict(weights=model.state_dict(),spec=asdict(spec),seed=seed,
                    input_dim=panels.get(spec.method,panels["F"]).shape[-1],
                    query_dim=conditions[mode(spec)].shape[-1]),temp)
    temp.replace(path)


def restore(path,device):
    payload=torch.load(path,map_location=device,weights_only=True)
    spec=Spec(**payload["spec"])
    model=Estimator(spec,payload["input_dim"],payload["query_dim"],payload["seed"]).to(device)
    model.load_state_dict(payload["weights"])
    return model.eval(),spec,payload["seed"]
