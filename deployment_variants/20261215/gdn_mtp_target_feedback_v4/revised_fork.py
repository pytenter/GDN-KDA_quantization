"""Collection only. Keep causal feedback on the real path, independent K15 replays."""
from copy import copy
from hashlib import sha256
import torch
import attention,paired_deep
from prepare import ids_hash
def dup(obj):
    z=copy(obj)
    for key,v in vars(obj).items():
        if torch.is_tensor(v):setattr(z,key,v.clone())
    return z
def branch(worker,batch,control,seed,main,forward,set_active,full=False):
    prefix=int(batch.seq_lens[0])
    snap=paired_deep.Snapshot(torch,worker,batch,prefix,attention.LAYERS,control['extend'][4]['layer'],full,16,32)
    trial=dup(batch);trial.spec_info=dup(batch.spec_info)
    # Guard against native graph outputs aliasing the preceding iteration.
    src=dup(batch.spec_info);saved=seed.clone()
    a=dict(main,method='force15',fork=True,k=15,audit=False,events=[],bursts=[],actions=[],decisions=[],seed=saved)
    set_active(a)
    try:
        snap.restore();control['apply'](worker,15)
        out=forward(worker,trial)
        n=int(out.accept_lens[0])
        assert out.can_run_cuda_graph and out.speculative_num_draft_tokens==16 and out.new_seq_lens.tolist()==[prefix+n]
        tok=out.next_token_ids.reshape(-1)[:n].tolist()
        assert a['raw_emitted']==tok and tok[:-1]==a['candidates'][1:n]
        assert n==16 or tok[-1]!=a['candidates'][n]
        assert a['pos']==prefix and a['draft_graph_steps']==14
        assert torch.equal(trial.out_cache_loc,snap.suffix_pages)
        t=dict(snapshot=snap.sha256,full=snap.full_sha256,prefix=prefix,anchor=a['candidates'][0],candidates=a['candidates'][1:],L=n-1,raw=tok,x=a['x'],wide_top2=a['wide_top2'])
        # Native all-k branch time. Independent of segmented online timing.
        # Reuse K15 label. Always restore before each alternative.
        set_active(None)
        shift=int(sha256(f'cost446:{prefix}:{main["key"]}'.encode()).hexdigest()[:8],16)
        order=list(range(1,16))[::(-1 if shift%2 else 1)]
        order=order[shift%15:]+order[:shift%15]
        timed=[]
        for m in order:
            z=control['raw'](worker,batch,snap,m)
            timed.append({k:z[k] for k in ('k','raw_output','candidates','accepted','wall_ns','gpu_ms','graph_width')})
        t['timed']=timed
    finally:
        snap.restore();snap.check()
        for key,value in vars(src).items():
            if torch.is_tensor(value):getattr(batch.spec_info,key).copy_(value)
        seed.copy_(saved);set_active(main)
    main['label']=t

_proj={}
def project(h):
    h=h.reshape(-1,h.shape[-1])
    if h.shape[-1] not in _proj:
        gen=torch.Generator(device='cpu');gen.manual_seed(446+h.shape[-1])
        _proj[h.shape[-1]]=torch.randn(h.shape[-1],64,generator=gen).div_(h.shape[-1]**.5).to(h.device)
    return (h.float()@_proj[h.shape[-1]]).half()
def inspect(record,info,out,segments):
    # At j=0 target sees only the anchor. Row n-1 emits the bonus/correction.
    k=record['k'];n=int(out.accept_lens[0])
    cand=info.draft_token.tolist()
    posted=out.next_token_ids.flatten()[:n].tolist()
    pos=info.positions.tolist()
    assert pos==list(range(pos[0],pos[0]+k+1)) and len(cand)==k+1
    assert posted[:-1]==cand[1:n] and (n==k+1 or posted[-1]!=cand[n])
    record.update(pos=pos[0],raw_emitted=posted,candidates=cand)
    x=segments.logits[:k];ids=segments.tokens[0,:k]
    assert torch.equal(x.argmax(1),ids) and cand[1:]==ids.tolist()
    segments._stats(0,k)
    record['x']=segments.values[0,:k][:,[0,1,3,4,6,2]].tolist()
    if record.get('fork'):
        w=out.logits_output.next_token_logits[:n].float()
        record['wide_top2']=w.topk(2,1).values.tolist()
        assert w.argmax(1).tolist()==posted
        return
    # Never access distributions on a wrong suffix.
    log=out.logits_output.next_token_logits[:n].float()
    assert log.argmax(1).tolist()==posted
    v,ii=log.topk(2,dim=-1);peak=v[:,0]
    s=log-peak[:,None];e=s.exp();den=e.sum(1)
    ent=den.log()-(s*e).sum(1)/den
    margin=peak-v[:,1];p1=den.reciprocal();p2=p1*(-margin).exp()
    record['target']=torch.stack([p1,p2,margin,ent,p1-p2],1).tolist()
    count=min(k,n);y=log[:count];c=ids[:count].long()
    raw=y.gather(1,c[:,None])[:,0];gap=peak[:count]-raw
    rank=(y>raw[:,None]).sum(1)+1
    lp=-gap-den[:count].log()
    record['pair']=torch.stack([lp,lp.exp(),raw,gap,rank,(c==log.argmax(1)[:count]).float()],1).tolist()
    assert [int(q[-1]) for q in record['pair']]==[1]*(n-1)+[0]*int(n<=k)
    record['true_top2']=v.tolist()
    record['true_top2_ids']=ii.tolist()
    record['target_ids']=posted
    record['reject_at']=n if n<=k else 0
    record['censored']=n==k+1
    if 'label' in record:
        z=record['label']
        assert z['prefix']==pos[0] and z['anchor']==cand[0] and z['candidates'][:k]==cand[1:]
        record['width_delta']=min(k,z['L'])-(n-1)
def policy(key,i):
    # Access distribution independent of branch labels, 50% uniform, 25% F5, 25% frozen V3
    z=sha256(f'feedback446:{key}:{i}'.encode()).digest()
    return ('force'+str(1+int.from_bytes(z[1:4],'little')%15) if z[0]<128 else 'force5' if z[0]<192 else 'v3')
def sample(key,i):
    # Uniform phase per block (one in sixteen); early + repeated probes.
    return i==0 or i%16==sha256(f'label446:{key}:{i//16}'.encode()).digest()[0]%16
