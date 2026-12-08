"""RIFT-dyn §4.2 and Eq. (2), using 64 committed queries and mean scores of 128-token blocks."""
import torch

from budget import BUDGET, RECENT, REMOTE


def top_blocks(scores, budget=REMOTE, block=128):
    """Rank contiguous blocks by true mean, including an older tail shorter than a block."""
    h, n = scores.shape
    assert n >= budget
    blocks = (n+block-1)//block
    padded = torch.nn.functional.pad(scores, (0, blocks*block-n))
    sizes = (n-torch.arange(blocks,device=scores.device)*block).clamp(max=block)
    means = padded.view(h, blocks, block).sum(-1) / sizes
    order = torch.argsort(means,dim=-1,descending=True,stable=True)
    # The last partially filled block can be selected. Fill the exact remaining
    # budget in the next ranked block, in its original causal order.
    offset = torch.arange(block,device=scores.device)
    loc = (order[:,:budget//block+2,None]*block+offset).reshape(h,-1)
    valid_order = (loc >= n).long().argsort(dim=-1,stable=True)
    return loc.gather(1, valid_order[:,:budget]).sort(-1).values


@torch.inference_mode()
def select_blocks(q, cache, slots, history, positions, scale, tile=4096):
    # Tile the normalizer and the old-key scores. Scratch is independent of
    # total context length, except for one FP32 score vector per KV head.
    obs, hq, dim = q.shape
    hk = cache.shape[1]
    assert obs in (1,64) and hq % hk == 0 and cache.shape[-1] == dim
    assert positions.numel()==obs and history<=slots.numel()<=history+1
    g = hq//hk
    loc = slots.long()
    old = history-RECENT
    if BUDGET == 1024:
        # Four complete 128-token blocks. Keep the full normalizer below,
        # including the incomplete old tail that is ineligible for selection.
        old -= old % 128
    scores = torch.empty(hk,old,device=q.device,dtype=torch.float32)
    for h in range(hk):
        queries = q[:,h*g:(h+1)*g].reshape(obs*g,dim)
        def logits(lo, hi):
            keys = cache[:,h].index_select(0,loc[lo:hi])
            # BF16 input and FP32 output/accumulation on CUDA.
            if queries.is_cuda and queries.dtype in (torch.bfloat16,torch.float16):
                values = torch.mm(queries,keys.T,out_dtype=torch.float32)
            else:
                values = queries.float() @ keys.float().T
            values = values.view(obs,g,hi-lo).mul_(scale)
            ids = torch.arange(lo,hi,device=q.device)
            return values.masked_fill_(ids[None,None,:] > positions[:,None,None], -float("inf"))
        normalizer = torch.full((obs,g),-float("inf"),device=q.device,dtype=torch.float32)
        for lo in range(0,loc.numel(),tile):
            v = logits(lo,min(lo+tile,loc.numel()))
            normalizer = torch.logaddexp(normalizer,torch.logsumexp(v,dim=-1))
        for lo in range(0,old,tile):
            hi = min(lo+tile,old)
            mass = logits(lo,hi).sub_(normalizer[:,:,None]).exp_()
            scores[h,lo:hi] = mass.sum(dim=(0,1)) / g
    torch._assert_async(torch.isfinite(scores).all(),"non-finite RIFT importance scores")
    return top_blocks(scores)
