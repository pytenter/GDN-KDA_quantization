"""Original model forwards, native recurrent operators and frozen checkpoint coordinates."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import inspect
import os
import sys
import torch

from mixed import pack, unpack, sylvester, ValueBasis
from study import ARCH, OLD, QMODEL, KMODEL, digest, read


class Model:
    def __init__(self, kind):
        self.kind = kind
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if kind == "gdn":
            sys.path.insert(0, str(ARCH / "source"))
            import common  # selects the original port's Transformers source and user site
            from engine import HIST
            from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
            from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
            expected = read(ARCH / "provenance/original_runtime.json")["modeling_sha256"]
            assert digest(mod.__file__) == expected
            m, info = Qwen3_5ForConditionalGeneration.from_pretrained(str(QMODEL), torch_dtype=torch.bfloat16,
                device_map=None, local_files_only=True, low_cpu_mem_usage=False, attn_implementation="sdpa",
                output_loading_info=True)
            assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
            assert all("mtp" in k for k in info["unexpected_keys"])
            m.model.language_model.to("cuda"); m.lm_head.to("cuda")
            self.body, self.head, self.mod = m.model.language_model, m.lm_head, mod
            self.layers = {i:l.linear_attn for i,l in enumerate(self.body.layers) if hasattr(l,"linear_attn")}
            self.hist = HIST
            self.tokenizer = AutoTokenizer.from_pretrained(str(QMODEL), local_files_only=True)
            self.heads, self.model_path = 32, QMODEL
            self.H = HIST.hadamard(dtype=torch.float32,device="cuda")
        elif kind == "kda":
            from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
            config = AutoConfig.from_pretrained(str(KMODEL),trust_remote_code=True,local_files_only=True)
            config.rope_scaling = {"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":131072}
            config.max_position_embeddings = 262144
            m = AutoModelForCausalLM.from_pretrained(str(KMODEL), config=config, trust_remote_code=True,
                dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True).eval().to("cuda")
            self.body, self.head = m.model, m.lm_head
            self.layers = {i:l.attention for i,l in enumerate(self.body.layers)
                           if type(l.attention).__name__ == "BailingMoeV3KimiDeltaAttention"}
            self.mod = sys.modules[type(next(iter(self.layers.values()))).__module__]
            assert digest(self.mod.__file__) == digest(KMODEL / "modeling_bailing_moe_v3.py")
            self.tokenizer = AutoTokenizer.from_pretrained(str(KMODEL),trust_remote_code=True,local_files_only=True)
            self.heads, self.model_path = 16, KMODEL
            self.H = sylvester(128,"cuda")
        else:
            raise ValueError(kind)
        self.net = m.eval().requires_grad_(False)
        self.shape = (self.heads,128,128)
        assert len(self.layers) == (24 if kind=="gdn" else 18)
        assert torch.equal(self.H,sylvester(128,"cuda"))
        import transformers
        self.identity = dict(model=str(self.model_path), config_sha256=digest(self.model_path/"config.json"),
            index_sha256=digest(self.model_path/"model.safetensors.index.json"), model_code_sha256=digest(self.mod.__file__),
            transformer=transformers.__version__,torch=torch.__version__,layers=list(self.layers),
            heads=self.heads, gpu=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(),
            normalized_hadamard="Sylvester / sqrt(128), positive first row/column, no random sign or rotation seed")

    def forward(self, ids, cache, start):
        x = torch.as_tensor(ids, dtype=torch.long, device="cuda").reshape(1,-1)
        kwargs = dict(input_ids=x,past_key_values=cache,use_cache=True)
        if self.kind == "gdn":
            kwargs["cache_position"] = torch.arange(start,start+x.shape[1],device="cuda")
        out = self.body(**kwargs)
        return self.head(out.last_hidden_state[:, -1, :]), out.past_key_values

    def geometry(self):
        out = {}
        for layer,m in self.layers.items():
            norm = m.norm if self.kind=="gdn" else m.o_norm
            proj = m.out_proj if self.kind=="gdn" else m.o_proj
            out[layer] = dict(weight=proj.weight.detach().cpu(),norm=norm.weight.detach().cpu(),
                              eps=float(getattr(norm,"variance_epsilon",getattr(norm,"eps",1e-6))))
        return out


class Boundary:
    """A fresh instance and cache per request; no persistent floating shadow in packed arms."""
    def __init__(self, model, basis="I", parts=None, sr=None, recorder=None, storage="packed"):
        self.m, self.basis, self.parts = model,basis,parts
        self.storage,self.recorder = storage,recorder
        self.values,self.bases,self.ptrs = {},{},{}
        self.writes,self.reads,self.calls = Counter(),Counter(),Counter()
        self.current, self.end = None,0
        self.stack=ExitStack()
        for i in model.layers:
            if basis=="SR":
                scale,order=sr[i]
                self.bases[i]=ValueBasis("SR",scale=scale.to("cuda"),order=order.to("cuda"))
            else:
                self.bases[i]=ValueBasis("H" if model.kind=="kda" and basis=="H" else "I",model.H)
        self.marker = torch.empty(0,device="cuda",dtype=torch.float32)

    def read(self,layer):
        if layer not in self.values: return None
        item=self.values[layer]
        x = unpack(item,self.parts[layer],self.m.shape) if self.storage=="packed" else item.float()
        self.reads[layer]+=1
        x=x.unsqueeze(0)
        self.ptrs[layer]=x.data_ptr()
        return x

    def write(self,layer,state):
        assert state.dtype==torch.float32 and tuple(state.shape)==(1,*self.m.shape)
        if self.recorder is not None: self.recorder.state(layer,state[0])
        if self.storage=="packed": self.values[layer]=pack(state[0],self.parts[layer])
        elif self.storage=="fp16": self.values[layer]=state[0].half().contiguous()
        elif self.storage=="fp32": self.values[layer]=state[0].contiguous()
        else: raise ValueError(self.storage)
        self.writes[layer]+=1

    def new_cache(self):
        if self.m.kind=="gdn":
            from physical_bank import make_cache
            return make_cache(self.m.net.config.text_config,self)
        from transformers import DynamicCache
        return DynamicCache()

    def gdn(self, fn, q,k,v,g,beta,initial_state=None,output_final_state=True,use_qk_l2norm_in_kernel=False,**kw):
        layer=self.current
        assert output_final_state and ((initial_state is None and not self.writes[layer]) or
                                      (initial_state is not None and self.ptrs[layer]==initial_state.data_ptr()))
        if self.recorder:
            nq=self.m.mod.l2norm(q,dim=-1,eps=1e-6) if use_qk_l2norm_in_kernel else q
            nk=self.m.mod.l2norm(k,dim=-1,eps=1e-6) if use_qk_l2norm_in_kernel else k
            self.recorder.drive(layer,nq.float() / 128**0.5,nk,v,g.float().exp().unsqueeze(-1),beta)
        value_dtype=v.dtype
        if self.basis=="H":
            q=self.m.hist.normalize_qk(q) if use_qk_l2norm_in_kernel else q
            k=self.m.hist.normalize_qk(k) if use_qk_l2norm_in_kernel else k
            q,k=q.float() @ self.m.H,k.float() @ self.m.H
            use_qk_l2norm_in_kernel=False
        elif self.basis=="SR":
            q=self.m.mod.l2norm(q,dim=-1,eps=1e-6) if use_qk_l2norm_in_kernel else q
            k=self.m.mod.l2norm(k,dim=-1,eps=1e-6) if use_qk_l2norm_in_kernel else k
            q,k=q.float(),k.float()
            use_qk_l2norm_in_kernel=False
            v=self.bases[layer].encode_vector(v)
        o,s=fn(q,k,v,g=g,beta=beta,initial_state=initial_state,output_final_state=True,
               use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,**kw)
        self.calls[fn.__name__]+=1
        return self.bases[layer].decode_vector(o).to(value_dtype),s

    def kda(self,fn,**kw):
        layer=self.current
        assert kw["output_final_state"] and not kw.get("state_v_first",False)
        initial=kw.get("initial_state")
        if layer in self.values:
            assert initial is self.marker
            kw["initial_state"]=self.read(layer)
        else: assert initial is None
        if self.recorder and kw["q"].shape[1]==1:
            assert kw["use_gate_in_kernel"] and kw["use_qk_l2norm_in_kernel"]
            q,k,v=kw['q'].float(),kw['k'].float(),kw['v']
            q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+1e-6)/128**0.5
            k=k*torch.rsqrt(k.square().sum(-1,keepdim=True)+1e-6)
            a=kw['A_log'].float().reshape(-1,1).exp()
            g=kw['g'].float()+kw['dt_bias'].float().reshape(self.m.heads,128)
            bound=kw.get("lower_bound")
            log_decay=bound*torch.sigmoid(a*g) if bound is not None else -a*torch.nn.functional.softplus(g)
            self.recorder.drive(layer,q,k,v,log_decay.exp(),kw['beta'])
        basis=self.bases[layer]
        dtype=kw['v'].dtype
        kw['v']=basis.encode_vector(kw['v']).to(dtype).contiguous()
        o,s=fn(**kw)
        self.write(layer,s)
        self.calls[fn.__name__]+=1
        return basis.decode_vector(o).to(dtype),self.marker

    def __enter__(self):
        for i,m in self.m.layers.items():
            h=m.register_forward_pre_hook(lambda mod,args,idx=i:setattr(self,"current",idx))
            self.stack.callback(h.remove)
            if self.recorder:
                norm=m.norm if self.m.kind=="gdn" else m.o_norm
                proj=m.out_proj if self.m.kind=="gdn" else m.o_proj
                h=norm.register_forward_pre_hook(lambda mod,args,idx=i:self.recorder.norm(idx,*args))
                self.stack.callback(h.remove)
                h=proj.register_forward_hook(lambda mod,args,out,idx=i:self.recorder.out(idx,out))
                self.stack.callback(h.remove)
        if self.m.kind=="gdn":
            for name in ("torch_recurrent_gated_delta_rule","torch_chunk_gated_delta_rule"):
                fn=getattr(self.m.mod,name)
                self.stack.enter_context(patch.object(self.m.mod,name,lambda *a,_f=fn,**kw:self.gdn(_f,*a,**kw)))
        else:
            for name in ("chunk_kda","fused_recurrent_kda"):
                fn=getattr(self.m.mod,name)
                self.stack.enter_context(patch.object(self.m.mod,name,lambda _f=fn,**kw:self.kda(_f,**kw)))
        return self

    def check(self,cache,steps):
        expected=set(self.m.layers)
        assert set(self.writes)==expected and all(self.writes[i]==steps for i in expected)
        assert all(self.reads[i]==steps-1 for i in expected)
        for i in expected:
            if self.m.kind=="gdn": assert list(dict.values(cache.layers[i].recurrent_states))==[None]
            else: assert cache.layers[i].keys is self.marker and self.marker.numel()==0

    def __exit__(self,*exc):
        self.stack.close()
