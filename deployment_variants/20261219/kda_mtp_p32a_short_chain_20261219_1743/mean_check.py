"""Synthetic regression check. Run alone after all model processes release the GPU."""
import json,os,hashlib,sys
from pathlib import Path
import torch
from sglang.srt.batch_invariant_ops import batch_invariant_ops as bi
assert torch.cuda.device_count()==1
gpu=torch.cuda.get_device_properties(0)
assert gpu.name=='NVIDIA GeForce RTX 4090'
assert 'GPU-'+str(gpu.uuid).removeprefix('GPU-')==os.environ['P2_GPU_UUID']
x=torch.zeros(1,15,8,device='cuda',dtype=torch.float32)
x[0,0,0]=.25;x[0,1,0]=.75
def probe():
    p=x[0,:2,0]
    def f():return torch.stack((p.mean(),p.sum(),(p[0]+p[1])*.5))
    st=torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):a=f()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):b=f()
    g.replay()
    return dict(installed=bi.is_batch_invariant_mode_enabled(),eager=a.tolist(),graph=b.tolist())
before=probe()
bi.enable_batch_invariant_mode()
after=probe()
assert all(t['graph'][2]==t['eager'][2]==0.5 for t in [before,after])
print(json.dumps(dict(columns=['mean','sum','explicit_average'],input=[.25,.75],stride=8,gpu=gpu.name,torch=str(torch.__version__),
 source_sha=hashlib.sha256(Path(bi.__file__).read_bytes()).hexdigest(),before=before,after=after)))
