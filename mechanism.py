"""Frozen-driver counterfactuals. No simulator tensors are used by model inference."""
import torch
import torch.nn.functional as F
from mixed import quantize,ValueBasis
from study import ANCHORS


def masks(indices,width=128):
    v=torch.zeros((*indices.shape[:-1],width),device=indices.device,dtype=torch.bool)
    return v.scatter_(-1,indices,True)


def simulated_write(x,keep,layout):
    # x [candidate, head, K, V]; the mask varies independently by head.
    if layout=="col":
        lo=quantize(x,-2)
        mask=keep.unsqueeze(-2)
    elif layout=="row_c":
        mask=keep.unsqueeze(-1)
        lo=quantize(x.masked_fill(mask,0),-2)
    else:
        grouping=layout=="row_g"
        q=x.unflatten(-1,(-1,32)) if grouping else x
        code,sc=quantize(q,-1)
        y=code.float()*sc
        if grouping:y=y.flatten(-2)
        return torch.where(keep.unsqueeze(-1),x.half().float(),y)
    code,sc=lo
    return torch.where(mask,x.half().float(),code.float()*sc)


def layer_anchor(doc,layer,anchor,window=64,full_drive=True):
    z=doc["layers"][layer]
    start=anchor-ANCHORS[0]
    item=dict(s=z["states"][anchor].to("cuda",dtype=torch.float32))
    for k in ("a","q","k","v","beta","core","z","out") if full_drive else ("a",):
        item[k]=z[k][start:start+window].to("cuda",dtype=torch.float32)
        assert item[k].shape[0]==window
    return item


def future_queries(d,h):
    # M_j = (I-beta_j k_j k_j^T) diag(a_j). The pre-write read for t has already happened.
    q=d["q"][:h].clone()
    for t in reversed(range(h)):
        k=d["k"][t]
        q[t:]=d["a"][t]*(q[t:]-d["beta"][t][None,:,None]*k*(q[t:]*k).sum(-1,keepdim=True))
    return q


class GDNReadout:
    """Projected full-layer loss change when only one head changes, other heads stay at baseline."""
    def __init__(self,geom):
        self.w=geom["weight"].float().cuda()
        self.gain=geom["norm"].float().cuda()
        self.eps=geom["eps"]
        hw=self.w.reshape(self.w.shape[0],-1,128).permute(1,0,2)
        self.gram=hw.transpose(1,2) @ hw

    def normalized(self,x,z):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.gain*F.silu(z)

    def context(self,reference,z,out,base):
        self.z=z
        fp=self.normalized(reference,z)
        self.base=self.normalized(base,z)
        proj=(self.base-fp).flatten(-2) @ self.w.T
        self.direction=(proj @ self.w).reshape_as(fp)
        self.den=out.square().sum(-1).clamp_min(1e-12)

    def candidate_scores(self,alternative):
        # Full projection norm identity with all cross-head terms of the baseline kept.
        dx=self.normalized(alternative,self.z)-self.base
        quadratic=(torch.einsum("cthv,hvw->cthw",dx,self.gram)*dx).sum(-1)
        linear=2*(dx*self.direction).sum(-1)
        return (-(quadratic+linear)/self.den[None,:,None]).mean(1)


def screen(d,geom,layout,window=16):
    heads,width=d["s"].shape[:2]
    empty=torch.zeros((1,heads,width),device="cuda",dtype=torch.bool)
    s=d["s"].unsqueeze(0)
    q=future_queries(d,window)
    def impulse(kept):
        err=simulated_write(s.expand(len(kept),-1,-1,-1),kept,layout)-s
        return d["core"][:window].unsqueeze(0)+torch.einsum("thk,chkv->cthv",q,err)
    geom.context(d["core"][:window],d["z"][:window],d["out"][:window],impulse(empty)[0])
    scores=[]
    for indices in torch.arange(width,device="cuda").split(16):
        ids=indices[:,None,None].expand(-1,heads,1)
        scores.append(geom.candidate_scores(impulse(masks(ids))))
    return torch.cat(scores).T


def driven_roll(d,keep,layout,window):
    s=simulated_write(d["s"].unsqueeze(0).expand(len(keep),-1,-1,-1),keep,layout)
    output=[]
    for t in range(window):
        k,v=d["k"][t],d["v"][t]
        aged=s*d["a"][t].unsqueeze(-1)
        delta=(v-torch.einsum("hk,chkv->chv",k,aged))*d["beta"][t,:,None]
        updated=aged+k[:, :, None]*delta.unsqueeze(-2)
        output.append(torch.einsum("hk,chkv->chv",d["q"][t],updated))
        s=simulated_write(updated,keep,layout)
    return torch.stack(output,dim=1)


def shortlist_scores(d,geom,layout,shortlist,window=16):
    empty=torch.zeros((1,*d["s"].shape[:2]),device="cuda",dtype=torch.bool)
    base=driven_roll(d,empty,layout,window)[0]
    geom.context(d["core"][:window],d["z"][:window],d["out"][:window],base)
    parts=[]
    for candidates in shortlist.T.split(8):
        out=driven_roll(d,masks(candidates.unsqueeze(-1)),layout,window)
        parts.append(geom.candidate_scores(out))
    return torch.cat(parts).T


def correction(d,kind,basis,h):
    if basis=="H":
        if kind=="gdn":
            d["s"]=h.T @ d["s"]
            for k in ("k","q"):
                if k in d:d[k]=d[k] @ h
        else:
            d["s"]=d["s"] @ h
    return d


def weighted_errors(s,a,basis,layout):
    # Row errors and Eq. (16) are evaluated after returning to the native coordinates.
    work=basis.state(s)
    if layout=="row_g":
        q,sc=quantize(work.unflatten(-1,(-1,32)),-1)
        restored=(q.float()*sc).flatten(-2)
    else:
        dim=-2 if layout=="row_c" else -1
        q,sc=quantize(work,dim);restored=q.float()*sc
    weight=1+a.double().square().cumprod(0).sum(0)
    e8=(basis.state(restored,True)-s).double().square().sum(-1)
    e16=(basis.state(work.half().float(),True)-s).double().square().sum(-1)
    return weight*e8,weight*e16


def concentration(s,kind):
    c,scale=quantize(s,-2 if kind=="gdn" else -1)
    e=(s-c.float()*scale).double().square()
    mass=e.sum((-1,-2))
    row=e.sum(-1).topk(16,-1).values.sum(-1)
    col=e.sum(-2).topk(16,-1).values.sum(-1)
    return torch.stack((mass,row,col),-1)


def sr_candidate(rms,power):
    scale=rms.clamp_min(1e-12).pow(power)
    scale=scale/scale.log().mean(-1,keepdim=True).exp()
    order=torch.argsort(rms/scale,dim=-1,stable=True)
    return ValueBasis("SR",scale=scale,order=order)
