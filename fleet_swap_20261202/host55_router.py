"""SM86 launcher for the original, source-pinned FlashInfer Ling grouped router."""
from pathlib import Path
import hashlib


def install():
    import flashinfer
    import torch
    from flashinfer.fused_moe.fused_routing_dsv3 import get_dsv3_fused_routing_module
    from sglang.srt.layers.moe import topk as routing

    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(8,6)
    root=Path(flashinfer.__file__).parent
    native=root/"data/csrc/fused_moe/noAuxTcKernels.cu"
    modules={native:"77e8fdc7ccd8ff616b746fdb030e02ec45680933fc5d85baae073830c6ac3284",
             root/"fused_moe/fused_routing_dsv3.py":"d90b3497de6236f7c30a46b7efc6e4e800bbeadecef25737257fb21e2266eff5",
             Path(routing.__file__):"ff34c4f381af401e250af8fc2a94aa1c00051dfbd40b89a78a77d62ae451213c"}
    for path,expected in modules.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,path
    op=get_dsv3_fused_routing_module().NoAuxTc

    def ling_route(scores, bias, groups, keep, topk, scale, values, ids, launch_with_pdl=True):
        assert (groups,keep,topk)==(8,4,8) and scores.ndim==2 and scores.shape[1]==128
        assert scores.dtype==values.dtype==torch.float32 and ids.dtype==torch.int32
        assert values.shape==ids.shape==(scores.shape[0],topk) and bias.shape==(128,)
        assert scores.device==bias.device==values.device==ids.device and scores.is_cuda
        assert bias.dtype in (torch.float16,torch.bfloat16,torch.float32)
        assert scale in (1.,2.5)
        op(scores,bias,groups,keep,topk,scale,values,ids,False)

    # Preserve SGLang's registered custom op, output allocation, shared expert and
    # scaling paths. The same native kernel is compiled for SM86; PDL stays off.
    routing._fused_topk_deepseek=ling_route
    return dict(implementation="FlashInfer NoAuxTc",compute_capability="sm86",launch_with_pdl=False,
                sources={p.name:h for p,h in modules.items()},
                launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
