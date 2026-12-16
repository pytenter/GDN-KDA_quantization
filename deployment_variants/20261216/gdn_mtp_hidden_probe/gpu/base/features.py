"""Read causal diagnostics from the graphs that actually produced the tokens."""

from collections import defaultdict, deque
from functools import wraps
from pathlib import Path
import os

import numpy as np
import torch

import attention
from plan import write
import state_kernels


MTP_NAMES = ("p1","p2","margin","entropy","p1_top8","entropy_top8","argmax")
HIDDEN_LAYERS = tuple(range(26,32))
RUNTIME_NAMES = ("pending","fold_next","ring_origin")
TIMING_NAMES = ("gdn_exact_ms","gdn_ring24_ms","gdn_ring4_ms","gdn_ring4_wall_ms",
                "mtp_full_ms","mtp_top8_ms","mtp_full_wall_ms","mtp_top8_wall_ms")
ATTENTION_NAMES = ("q_l2","k_l2","v_l2","o_l2","o_delta","split_mass_max","split_entropy")


def top8(logits):
    return logits.float().topk(8,dim=-1).values


def low_entropy(logits):
    values = top8(logits)
    z = values-values[:, :1]
    weight = z.softmax(-1)
    return -(weight*z.log_softmax(-1)).sum(-1)


def vocab_entropy(logits):
    z = logits.float()
    z = z-z.amax(-1,keepdim=True)
    exp = z.exp()
    total = exp.sum(-1)
    return total.log()-(exp*z).sum(-1)/total


def logits_metrics(logits):
    logits = logits.reshape(-1,logits.shape[-1])
    best = top8(logits)
    z = logits.float()-best[:,:1]
    exp = z.exp()
    total = exp.sum(-1)
    tail = best-best[:,:1]
    p1 = total.reciprocal()
    gap = -tail[:,1]
    log_mass = tail.log_softmax(-1)
    return torch.stack((p1,p1*(-gap).exp(),gap,total.log()-(exp*z).sum(-1)/total,
                       log_mass[:,0].exp(),-(log_mass.exp()*log_mass).sum(-1),logits.argmax(-1).float()),-1)


def timed_gpu(call):
    start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    value = call()
    end.record()
    return value,(start,end)


class Collector:
    def __init__(self, output: Path, phase):
        self.output = output
        self.phase = phase
        self.canonical_history = defaultdict(list)
        self.tail = defaultdict(lambda:deque(maxlen=16))
        self.last_hidden = {}
        self.last_qkv = {}
        self.last_attn = {}
        self.pre_features = {}
        self.feature_rows = defaultdict(list)
        self.draft = {}
        self.extend = {}
        self.gdn = {}
        self.hidden = {}
        self.attn = {}
        self.split_lse = None
        self.active_layer = None

    def install(self):
        from sglang.kernels.ops.attention.verify_mla import VerifyMLA
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer, Qwen3_5LinearDecoderLayer
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner

        # Holding references to capture-time outputs keeps their buffers live.
        # There are no feature reductions or data transfers in the timed graphs.
        draft_capture = EAGLEDraftCudaGraphRunner.capture_one_shape
        mtp_forward = Qwen3_5ForCausalLMMTP.forward
        recurrence = GDNAttnBackend._replayssm_target_verify
        target_extend = TritonAttnBackend.forward_extend
        mla = VerifyMLA.__call__

        @wraps(draft_capture)
        def capture(graph,*args,**kwargs):
            self.draft[attention.WIDTH-1] = []
            return draft_capture(graph,*args,**kwargs)

        @wraps(mtp_forward)
        def mtp(model,input_ids,positions,forward_batch,*args,**kwargs):
            result = mtp_forward(model,input_ids,positions,forward_batch,*args,**kwargs)
            if torch.cuda.is_current_stream_capturing():
                k = attention.WIDTH-1
                if forward_batch.forward_mode.is_draft_extend_v2():
                    self.extend[k] = result.next_token_logits
                elif forward_batch.forward_mode.is_decode():
                    self.draft[k].append(result.next_token_logits)
            return result

        @wraps(recurrence)
        def gdn(backend,**params):
            result = recurrence(backend,**params)
            if attention.WIDTH == 4 and torch.cuda.is_current_stream_capturing():
                layer = params["layer"]
                self.gdn[layer.layer_id] = (
                    params["query"].reshape(-1,layer.num_k_heads,layer.head_k_dim),
                    params["key"].reshape(-1,layer.num_k_heads,layer.head_k_dim),
                    params["value"].reshape(-1,layer.num_v_heads,layer.head_v_dim),
                )
            return result

        @wraps(target_extend)
        def extend(backend,q,k,v,layer,batch,*args,**kwargs):
            record = (attention.WIDTH == 4 and batch.forward_mode.is_target_verify()
                      and torch.cuda.is_current_stream_capturing() and hasattr(backend,"replay_verify_seen"))
            if not record:
                return target_extend(backend,q,k,v,layer,batch,*args,**kwargs)
            self.active_layer = layer.layer_id
            try:
                result = target_extend(backend,q,k,v,layer,batch,*args,**kwargs)
            finally:
                self.active_layer = None
            self.attn[layer.layer_id] = (q,k,v,result)
            return result

        @wraps(mla)
        def splits(op,*args,**kwargs):
            value = mla(op,*args,**kwargs)
            if self.active_layer == 31:
                self.split_lse = op.att_lse
            return value

        def record_hidden(owner):
            native = owner.forward

            @wraps(native)
            def forward(layer,*args,**kwargs):
                out = native(layer,*args,**kwargs)
                if attention.WIDTH == 4 and layer.layer_id in HIDDEN_LAYERS and torch.cuda.is_current_stream_capturing():
                    self.hidden[layer.layer_id] = out[:2]
                return out

            owner.forward = forward

        EAGLEDraftCudaGraphRunner.capture_one_shape = capture
        Qwen3_5ForCausalLMMTP.forward = mtp
        GDNAttnBackend._replayssm_target_verify = gdn
        TritonAttnBackend.forward_extend = extend
        VerifyMLA.__call__ = splits
        record_hidden(Qwen3_5AttentionDecoderLayer)
        record_hidden(Qwen3_5LinearDecoderLayer)

    def probe_draft(self, k, candidates):
        from time import perf_counter

        values = self.draft[k]
        assert len(values) == k-1
        rows = torch.cat(values)
        metrics = logits_metrics(rows).cpu().numpy()
        assert metrics[:, -1].astype(int).tolist() == candidates[2:], ("draft logits",k,candidates,metrics[:, -1])
        timings = []
        walls = []
        for stat in (vocab_entropy,low_entropy):
            start = perf_counter()
            _,(a,b) = timed_gpu(lambda:stat(rows[-1:]))
            b.synchronize()
            walls.append((perf_counter()-start)*1000)
            timings.append(a.elapsed_time(b))
        return metrics, (*timings,*walls)

    def full_attention(self, upto, history, previous):
        result = []
        for layer, (q,k,v,o) in sorted(self.attn.items()):
            qs,ks,vs,os = [x.reshape(4,-1).float() for x in (q,k,v,o)]
            last = upto-1
            before = os[last-1] if last else previous.get(layer)
            delta = (os[last]-before).norm() if before is not None else os.new_tensor(float("nan"))
            extra = os.new_full((2,), float("nan"))
            if layer == 31:
                assert self.split_lse is not None and history >= 32*64
                lse = self.split_lse[0,:,:32,last].float()
                mass = lse.softmax(-1)
                extra = torch.stack((mass.amax(-1).mean(),-(mass*mass.clamp_min(1e-30).log()).sum(-1).mean()))
            result.append(torch.cat((torch.stack((qs[last].norm(),ks[last].norm(),vs[last].norm(),
                                                   os[last].norm(),delta)),extra)))
        assert len(result) == 8
        return torch.stack(result)

    def canonical(self, worker, batch, out, context, position, probes):
        req, = batch.reqs
        rid = req.rid
        accepted, = out.accept_lens.tolist()
        sent = out.next_token_ids.reshape(-1)[:accepted].tolist()
        history = self.canonical_history[rid]
        assert 1 <= accepted <= 4 and out.speculative_num_draft_tokens == 4
        assert not history or history[-1]["position"]+history[-1]["committed"]==position
        history.append(dict(position=position,proposed=3,accepted=accepted-1,committed=accepted,
                            tested=min(accepted,3),first_reject=accepted if accepted<4 else None,
                            output=sent))
        if self.phase == "discover":
            return

        rp = worker.req_to_token_pool
        slot = int(rp.translate_mamba_indices(rp.get_mamba_indices(batch.req_pool_indices))[0])
        pool = rp.mamba_pool
        wp,base,flush = (int(getattr(pool,f"replayssm_{f}")[slot])
                         for f in ("write_pos","cache_base","is_flush"))
        cache = pool.mamba_cache
        exact,(s,e) = timed_gpu(lambda:state_kernels.exact(cache,slot,base,wp,accepted))
        exact_cpu = exact.cpu().numpy()
        tail = self.tail[rid]
        for record in exact_cpu:
            tail.append(record[:,:,3].mean(axis=-1))
        hidden = out.logits_output.hidden_states[:accepted].reshape(accepted,-1).float()
        target_ready = hidden[-1].clone()
        prev_hidden = hidden[-2] if accepted>1 else self.last_hidden.get(rid)
        self.last_hidden[rid] = target_ready
        triples = list(self.gdn[k] for k in sorted(self.gdn))
        raw = [torch.stack([t[d][:accepted] for t in triples]).float().norm(dim=-1) for d in range(3)]
        qkv = torch.stack((raw[0].repeat_interleave(2,-1),raw[1].repeat_interleave(2,-1),raw[2]),-1)
        qkv_ready = qkv[:,-1].clone()
        qkv_before = qkv[:,-2] if accepted>1 else self.last_qkv.get(rid)
        self.last_qkv[rid] = qkv_ready
        previous_attention = self.last_attn.get(rid,{})
        self.last_attn[rid] = {l:o.reshape(4,-1)[accepted-1].float()
                               for l,(_,_,_,o) in self.attn.items()}
        position_after = position+accepted
        if position_after not in probes:
            return

        cheap,(i,j) = timed_gpu(lambda:state_kernels.cheap(cache,slot,base,wp,accepted))
        cheap4,(u,v) = timed_gpu(lambda:state_kernels.cheap(cache,slot,base,wp,1,layers=4))
        assert len(self.gdn)==24 and len(self.hidden)==len(HIDDEN_LAYERS)
        feature_hidden = []
        for layer in HIDDEN_LAYERS:
            x,residual = self.hidden[layer]
            x = x[accepted-1].float()
            if residual is not None:
                x = x+residual[accepted-1].float()
            feature_hidden.append(torch.stack((x.norm(),x.square().mean().sqrt(),x.mean(),x.std())))
        hnorm = target_ready.norm()
        if prev_hidden is None:
            cosine = change = torch.full_like(hnorm,float("nan"))
        else:
            cosine = (target_ready*prev_hidden).sum()/(hnorm*prev_hidden.norm()+1e-12)
            change = (target_ready-prev_hidden).norm()
        first = logits_metrics(self.extend[3][accepted-1:accepted])[0]
        assert int(first[-1]) == int(out.next_draft_input.topk_index[0,0])
        target = logits_metrics(out.logits_output.next_token_logits[accepted-1:accepted])[0]
        trends = []
        for length in (4,8,16):
            available = list(tail)[-length:]
            recent = np.stack(available)
            trends.append(np.stack((recent.mean(axis=0),recent[-1]-recent[0],
                                    np.full_like(recent[0],len(available))),-1))
        attn = self.full_attention(accepted,context,previous_attention)
        cpu = lambda x:x.detach().cpu().numpy()
        feature = dict(
            position=np.int32(position_after), exact=exact_cpu[-1], cheap=cpu(cheap[-1]),
            cheap4=cpu(cheap4[-1]),qkv=cpu(qkv_ready),
            qkv_delta=cpu(qkv_ready-qkv_before) if qkv_before is not None else np.zeros((24,32,3),np.float32),
            trend=np.stack(trends),
            target_hidden=cpu(target_ready.half()),
            hidden_stats=cpu(torch.stack((hnorm,target_ready.square().mean().sqrt(),cosine,change))),
            hidden_layers=cpu(torch.stack(feature_hidden)),target_logits=cpu(target),
            attention=cpu(attn),mtp1=cpu(first),
        )
        from time import perf_counter
        began = perf_counter()
        state_kernels.cheap(cache,slot,base,wp,1,layers=4).mean(dim=(0,1,2)).cpu()
        feature["cost"] =np.array((s.elapsed_time(e),i.elapsed_time(j),u.elapsed_time(v),
                                  (perf_counter()-began)*1000),dtype=np.float32)
        if self.phase == "qual":
            state_kernels.check_reference(cache,slot,base,wp,accepted,exact)
        self.pre_features[rid] = feature

    def sample(self,rid,position,mtp,overhead,ring,candidates):
        result = self.pre_features.pop(rid)
        assert result["position"]==position
        assert int(result["mtp1"][-1])==candidates[1]
        result["mtp"] = np.concatenate((result.pop("mtp1")[None,:],mtp),axis=0)
        result["cost"] = np.concatenate((result["cost"],np.array(overhead,dtype=np.float32)))
        wp,base,fold = ring
        result["runtime"] = np.array((wp,fold,base),dtype=np.int16)
        self.feature_rows[rid].append(result)

    def export(self):
        for rid,history in self.canonical_history.items():
            write(self.output/"history"/f"{rid}.json",history)
        for rid,rows in self.feature_rows.items():
            path = self.output/"features"/f"{rid}.npz"
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream,**{name:np.stack([r[name] for r in rows]) for name in rows[0]})
            temporary.replace(path)
        self.canonical_history.clear()
        self.feature_rows.clear()
        self.tail.clear()
        self.last_hidden.clear()
        self.last_qkv.clear()
        self.last_attn.clear()
        self.pre_features.clear()
