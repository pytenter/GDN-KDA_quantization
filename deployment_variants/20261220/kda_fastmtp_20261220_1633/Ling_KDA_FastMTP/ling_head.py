"""A standalone training reference for Ling-3.0-tiny's single NextN layer.
The target trunk is never optimized. The online measurement path remains SGLang.
All sequence indices are zero based. A start is the index of the FIRST unknown token.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE_SHA = "43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6"
PREFIX = "model.layers.24."


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha(f)


def _sha(f):
    h = hashlib.sha256()
    for piece in iter(lambda: f.read(1048576), b""):
        h.update(piece)
    return h.hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Config:
    d: int = 1536
    v: int = 157184
    h: int = 16
    q: int = 256
    latent: int = 512
    plain: int = 128
    rot: int = 64
    value: int = 128
    ff: int = 512
    experts: int = 128
    groups: int = 8
    keep_groups: int = 4
    top: int = 8
    scale: float = 2.5
    theta: float = 6000000.
    eps: float = 1e-6

    def check(self, raw):
        expected = dict(hidden_size=self.d, vocab_size=self.v, num_attention_heads=self.h,
                        q_lora_rank=self.q, kv_lora_rank=self.latent, qk_nope_head_dim=self.plain,
                        qk_rope_head_dim=self.rot, v_head_dim=self.value, num_experts=self.experts,
                        moe_intermediate_size=self.ff, moe_shared_expert_intermediate_size=self.ff,
                        n_group=self.groups, topk_group=self.keep_groups, num_experts_per_tok=self.top,
                        num_shared_experts=1, num_hidden_layers=24, num_nextn_predict_layers=0,
                        rope_theta=self.theta, rope_interleave=True, rope_scaling=None,
                        rms_norm_eps=self.eps, routed_scaling_factor=self.scale,
                        score_function="sigmoid", gated_attention_proj_granularity_type="head_wise",
                        norm_topk_prob=True, hidden_act="silu", tie_word_embeddings=False)
        bad = [k for k, v in expected.items() if raw.get(k) != v]
        require(not bad, "Incompatible target config: " + ",".join(bad))

    def shapes(self):
        d, h = self.d, self.h
        shapes = {name+".weight": (d,) for name in (
            "enorm", "hnorm", "input_layernorm", "post_attention_layernorm", "final_layernorm")}
        shapes["eh_proj.weight"] = (d, 2*d)
        for key, shape in {
            "q_a_proj": (self.q,d), "q_a_layernorm": (self.q,),
            "q_b_proj": (h*(self.plain+self.rot),self.q),
            "kv_a_proj_with_mqa": (self.latent+self.rot,d), "kv_a_layernorm": (self.latent,),
            "kv_b_proj": (h*(self.plain+self.value),self.latent),
            "g_proj": (h,d), "dense": (d,h*self.value)
        }.items():
            shapes["attention."+key+".weight"] = shape
        shapes["mlp.gate.weight"] = (self.experts,d)
        shapes["mlp.gate.expert_bias"] = (self.experts,)
        for name in ["shared_experts"] + [f"experts.{j}" for j in range(self.experts)]:
            for k in ["gate_proj","up_proj","down_proj"]:
                shapes[f"mlp.{name}.{k}.weight"] = (d,self.ff) if k=="down_proj" else (self.ff,d)
        return shapes


def read_shared(target, key):
    root = Path(target)
    index = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    path = (root/index[key]).resolve()
    require(path.is_relative_to(root.resolve()), "External shard path")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def load_ling(target, path, device, scope="full", expected=BASE_SHA):
    c = Config()
    c.check(json.loads((Path(target)/"config.json").read_text()))
    require(expected and sha(path)==expected, "Incorrect NextN weight digest")
    raw = load_file(str(path), device="cpu")
    require(set(raw)=={PREFIX+n for n in c.shapes()}, "Unexpected layer or incomplete MTP")
    return NextN(c, {n[len(PREFIX):]:v for n,v in raw.items()},
                 read_shared(target,"model.word_embeddings.weight"),read_shared(target,"lm_head.weight"),
                 scope, device, torch.bfloat16)


class NextN(nn.Module):
    def __init__(self, c, tensors, embedding, lm, scope, device, dtype):
        super().__init__()
        self.c = c
        require(scope in ("full", "shared", "frozen"), "Bad training scope")
        require(tuple(embedding.shape)==tuple(lm.shape)==(c.v,c.d), "Shared matrices do not align")
        self.register_buffer("embedding",embedding.detach().to(device=device,dtype=dtype), persistent=False)
        self.register_buffer("lm",lm.detach().to(device=device,dtype=dtype),persistent=False)
        inv = c.theta ** (-torch.arange(0,c.rot,2,device=device,dtype=torch.float32)/c.rot)
        self.register_buffer("freq",inv,persistent=False)
        self.w = nn.ParameterDict()
        self.original_dtypes = {}
        shapes = c.shapes()
        require(set(tensors)==set(shapes),"Unexpected NextN keys")
        for key, shape in shapes.items():
            val = tensors[key].detach()
            require(tuple(val.shape)==shape and val.is_floating_point(),"Wrong shape or dtype: "+key)
            self.original_dtypes[key] = val.dtype
            train = scope=="full" or (scope=="shared" and not key.startswith(("mlp.experts.","mlp.gate.")))
            train = train and key!="mlp.gate.expert_bias"
            dt = torch.float32 if train or key.startswith("mlp.gate.") else dtype
            val = val.to(device=device, dtype=dt, copy=True)
            self.w[key.replace(".","__")] = nn.Parameter(val, requires_grad=train)

    def get(self, key):
        return self.w[key.replace(".","__")]

    def export(self, out):
        out = Path(out)
        require(not out.exists(),"Refusing to overwrite "+str(out))
        mat = {PREFIX+n:self.get(n).detach().to(device="cpu",dtype=dt).contiguous()
               for n,dt in self.original_dtypes.items()}
        require(all(torch.isfinite(v).all().item() for v in mat.values()),"Non-finite export")
        tmp = out.with_suffix(".partial")
        save_file(mat,str(tmp))
        with safe_open(str(tmp),framework="pt",device="cpu") as check:
            require(set(check.keys())==set(mat),"Incomplete export")
            for key,v in mat.items():
                vv = check.get_tensor(key)
                require(vv.dtype==v.dtype and torch.equal(vv,v),"Bad export "+key)
        tmp.replace(out)
        return sha(out)

    def norm(self, x, n):
        z = x.float()
        return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+self.c.eps)).to(x.dtype)*self.get(n+".weight").to(x.dtype)

    def lin(self, x, n):
        return F.linear(x,self.get(n+".weight").to(x.dtype))

    def fuse(self, token, hidden):
        e = self.norm(F.embedding(token,self.embedding),"enorm")
        h = self.norm(hidden.to(e.dtype),"hnorm")
        return self.lin(torch.cat([e,h],-1),"eh_proj")

    def rotary(self, x, pos):
        angle = pos.float()[:,None,None]*self.freq[None,None,:]
        cos,sin = angle.cos().to(x.dtype),angle.sin().to(x.dtype)
        a,b = x[...,::2],x[...,1::2]
        return torch.cat([a*cos-b*sin,b*cos+a*sin],-1)

    def kv(self, x, pos):
        c = self.c
        z,r = self.lin(x,"attention.kv_a_proj_with_mqa").split([c.latent,c.rot],-1)
        a = self.lin(self.norm(z,"attention.kv_a_layernorm"),"attention.kv_b_proj")
        k,v = a.view(len(pos),c.h,c.plain+c.value).split([c.plain,c.value],-1)
        kr = self.rotary(r[:,None,:],pos).expand(-1,c.h,-1)
        return torch.cat([k,kr],-1),v

    def query(self, x, pos):
        c = self.c
        z = self.norm(self.lin(x,"attention.q_a_proj"),"attention.q_a_layernorm")
        q = self.lin(z,"attention.q_b_proj").view(len(pos),c.h,c.plain+c.rot)
        return torch.cat([q[...,:c.plain],self.rotary(q[...,c.plain:],pos)],-1)

    def expert(self, x, name):
        p = "mlp."+name+"."
        return self.lin(F.silu(self.lin(x,p+"gate_proj"))*self.lin(x,p+"up_proj"),p+"down_proj")

    def moe(self, x):
        c = self.c
        score = F.linear(x.float(),self.get("mlp.gate.weight").float()).sigmoid()
        rank = (score.detach()+self.get("mlp.gate.expert_bias").float()).reshape(len(x),c.groups,-1)
        best = rank.topk(2,-1).values.sum(-1).topk(c.keep_groups,-1).indices
        keep = torch.zeros_like(rank[:,:,0],dtype=torch.bool).scatter_(1,best,True)
        ids = rank.masked_fill(~keep[:,:,None],-torch.inf).flatten(1).topk(c.top,-1).indices
        prob = score.gather(1,ids)
        weight = c.scale*prob/prob.sum(-1,keepdim=True).clamp_min(1e-20)
        # Sort once. Every path through an active expert must be differentiable.
        order = torch.argsort(ids.flatten(), stable=True)
        counts = torch.bincount(ids.flatten(),minlength=c.experts).tolist()
        packed = x.index_select(0,order//c.top)
        pieces = [self.expert(part,f"experts.{j}") for j,part in enumerate(packed.split(counts)) if counts[j]]
        routes = torch.cat(pieces,0).index_select(0,order.argsort()).view(len(x),c.top,c.d)
        return (routes.float()*weight[:,:,None]).sum(1).to(x.dtype)+self.expert(x,"shared_experts")

    def finish(self, residual, x, context):
        g = self.lin(x,"attention.g_proj").float().sigmoid().to(x.dtype)
        z = residual+self.lin((context*g[...,None]).flatten(1),"attention.dense")
        return self.norm(z+self.moe(self.norm(z,"post_attention_layernorm")),"final_layernorm")

    def rollout(self, ids, hidden, starts, depth, teacher):
        """For first unread index b, use h[b-2], x[b-1] and position b-2.
        Prefix keys j<b-2 use (h[j],x[j+1]). All remaining keys are per-chain.
        Teacher mode substitutes only the input tokens. It never refreshes recurrent h.
        """
        require(depth>0 and starts.ndim==1 and starts.numel()>0 and starts.dtype==torch.long,
                "Positive depth and nonempty int64 starts required")
        left,right = int(starts.min()),int(starts.max())
        require(ids.ndim==1 and left>=2 and right+(depth-1 if teacher else 0)<=len(ids),
                "Start outside causal prompt")
        require(hidden.ndim==2 and hidden.shape[1]==self.c.d and len(hidden)>=right-1,
                "Teacher rows do not cover the anchors")
        base = starts-2
        hist = torch.arange(right-2,device=ids.device)
        prior = self.fuse(ids[1:right-1], hidden[:right-2])
        pk,pv = self.kv(self.norm(prior,"input_layernorm"),hist)
        valid = hist[None,None,:]<base[:,None,None]
        state = hidden[base]
        token = ids[starts-1]
        local_k,local_v,all_logits = [],[],[]
        for i in range(depth):
            pos = base+i
            residual = self.fuse(token,state)
            x = self.norm(residual,"input_layernorm")
            q = self.query(x,pos)
            k,v = self.kv(x,pos)
            local_k.append(k)
            local_v.append(v)
            old = torch.einsum("mhd,thd->mht",q,pk).masked_fill(~valid,-torch.inf)
            fresh = torch.einsum("mhd,mhsd->mhs",q,torch.stack(local_k,2))
            scores = torch.cat((old,fresh),-1).float()*(q.size(-1)**-0.5)
            a,b = scores.softmax(-1).to(x.dtype).split([len(hist),i+1],-1)
            context = torch.einsum("mht,thv->mhv",a,pv)+torch.einsum("mhs,mhsv->mhv",b,torch.stack(local_v,2))
            state = self.finish(residual,x,context)
            logits = F.linear(state,self.lm)
            all_logits.append(logits)
            if i+1<depth:
                token = ids[starts+i] if teacher else logits.argmax(-1)
        return torch.stack(all_logits,1)


def paired_loss(model,ids,hidden,starts,depth,beta,recurrent):
    """Both conditions see exactly the same labels, weights, documents and windows."""
    require(0<beta<=1 and int(starts.max())+depth<=len(ids),"Incomplete label window")
    offset = torch.arange(depth,device=starts.device)
    index = starts[:,None]+offset[None,:]
    if recurrent:
        logits = model.rollout(ids,hidden,starts,depth,teacher=True)
    else:
        logits = model.rollout(ids,hidden,index.flatten(),1,teacher=True).view(len(starts),depth,-1)
    loss = F.cross_entropy(logits.flatten(0,1).float(),ids[index].flatten(),reduction="none").view_as(index)
    weights = float(beta)**offset.float()
    by_depth = loss.mean(0)
    return (by_depth*weights).sum()/weights.sum(), by_depth.detach()
