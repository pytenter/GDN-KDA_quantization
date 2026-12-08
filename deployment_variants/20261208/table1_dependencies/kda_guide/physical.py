"""Runtime evidence for the actual R128/W16 kernel, including verification scratch."""
import hashlib
import json
import os
from pathlib import Path
import torch

def install(original):
    import kda_window
    from sglang.srt.model_executor.model_runner import ModelRunner
    import sglang.srt.layers.attention.hybrid_linear_attn_backend as hybrid
    from study import save_json
    folder = Path(os.environ["STAGE0_SPEC_EVIDENCE"])
    buffers = {}
    proved = False
    audit = os.environ["RIFT_ACTION"] == "gate"
    rows = []
    last_base = {}
    saved_epochs=set()
    # Hook the actual Triton launch, below the ordinary/verification dispatch.
    native_kernel = kda_window._step_window
    class BoundKernel:
        def __getitem__(self, grid):
            launch = native_kernel[grid]
            def run(*args, **kwargs):
                codes, scales = args[5:7]
                basis, width, oracle = args[16], args[19], args[20]
                assert codes.dtype == torch.int8 and scales.dtype == torch.float32
                assert codes.shape[-2:] == (128,128) and scales.numel() == codes.shape[0]*128
                assert basis == "I" and width == 16 and not oracle
                buffers[codes.data_ptr()] = (scales.data_ptr(), list(codes.shape),list(scales.shape))
                return launch(*args, **kwargs)
            return run
    kda_window._step_window = BoundKernel()
    def record_state(manager, clock):
        if not audit or not (folder/"record").is_file(): return
        physical = []
        for idx,layer in manager.layers.items():
            # Compare actual live codes and row scales across committed clocks.
            code = layer.live["codes"]
            scale = layer.live["scale"]
            assert int(layer.live["clock"].item()) == clock
            if idx == min(manager.layers):
                c = code.cpu().numpy()
                s = scale.cpu().numpy()
                current = (hashlib.sha256(c.tobytes()).hexdigest(), hashlib.sha256(s.tobytes()).hexdigest())
                before = last_base.get(idx)
                if before and before[0] < clock and before[0]//16 == clock//16:
                    assert current == before[1], ("unexpected midwindow write", before[0], clock)
                last_base[idx] = (clock,current)
                physical.append([idx,*current])
                if clock <= 40:
                    import numpy as np
                    np.savez_compressed(folder/f"live-{clock:04}.npz",codes=c,scales=s)
        epoch=clock//16
        if epoch<=2 and epoch not in saved_epochs:
            import numpy as np
            np.savez_compressed(folder/f"checkpoint-{epoch}.npz",**{
                f"{idx}-{name}":layer.live[name].detach().cpu().numpy()
                for idx,layer in manager.layers.items() for name in ("codes","scale")})
            saved_epochs.add(epoch)
        rows.append(dict(clock=clock,first_layer=physical))
        save_json(folder/"live-clocks.json",rows)
    def proof(manager):
        nonlocal proved
        if proved: return
        information = []
        spec = os.environ["STAGE0_SPEC_ON"] == "1"
        for idx,layer in manager.layers.items():
            assert layer.codec.basis == "I" and layer.codec.n == 0 and layer.codec.window.dense is None
            used = [f for _,f in layer.candidates] if spec else [layer.live]
            for f in used:
                p=f["codes"].data_ptr()
                assert p in buffers and buffers[p][0]==f["scale"].data_ptr(),(idx,p)
            information.append(dict(layer=idx,live_codes_ptr=layer.live["codes"].data_ptr(),
                live_scale_ptr=layer.live["scale"].data_ptr(),codes_dtype=str(layer.live["codes"].dtype),
                scale_dtype=str(layer.live["scale"].dtype),codes_shape=list(layer.live["codes"].shape),
                scale_shape=list(layer.live["scale"].shape),kernel_codes_ptr=[f["codes"].data_ptr() for f in used],
                kernel_scales_ptr=[f["scale"].data_ptr() for f in used],
                staged_depth=len(layer.candidates),native_dense=False))
        save_json(folder/"physical.json",dict(layers=information,actual_kernel=native_kernel.fn.__module__+"."+native_kernel.fn.__name__,
            basis="I",width=16,high_directions=0,clock=int(next(iter(manager.layers.values())).live["clock"].item()),
            process=os.getpid(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],after_warm=True))
        proved = True
    forward=ModelRunner.forward
    def measured(runner, batch, *a, **kw):
        result=forward(runner,batch,*a,**kw)
        m=original.MANAGER
        if m and runner is m.runner and (audit or not proved) and (folder/"warmed").exists():
            proof(m)
            if audit and not batch.forward_mode.is_target_verify() and not batch.forward_mode.is_idle():
                if (folder/"record").is_file():
                    record_state(m,int(next(iter(m.layers.values())).live["clock"].item()))
        return result
    ModelRunner.forward=measured
    accept=hybrid.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
    def committed(self,*args,**kwargs):
        result=accept(self,*args,**kwargs)
        m=original.MANAGER
        if audit and m and original.recording() and self.linear_attn_backend.req_to_token_pool is m.pool:
            record_state(m,int(next(iter(m.layers.values())).live["clock"].item()))
        return result
    hybrid.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify=committed
