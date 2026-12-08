"""Time the deployed FLA FP32 and author TileLang W16 recurrent kernels."""

import argparse
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import tilelang
import vllm
from leapquant import kernels
from leapquant.state import LeapQuantState
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from vllm.third_party.flash_linear_attention.ops.kda import fused_kda_gate, fused_recurrent_kda


HEADS, DIM, WINDOW, STEPS = 32, 128, 16, 64
REPEATS = 5


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def tune_sm120():
    settings = {
        "make_gdn_step": dict(NSTAGE=2, NCG=1, NNW=2),
        "make_kda_step": dict(NSTAGE=2, NSTAGEQ=2, NCG=1, NNW=2),
        "make_flush": dict(NCG=1),
    }
    for name, options in settings.items():
        fn = getattr(kernels, name)

        @wraps(fn)
        def tuned(*args, _original=fn, _options=options, **kwargs):
            return _original(*args, **dict(kwargs, **_options))

        setattr(kernels, name, tuned)
    return settings


def bytes_for(t):
    return t.numel() * t.element_size()


def compare(model, batch):
    kda = model == "kda"
    seed = 1200 + batch
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand(shape, scale=1., dtype=torch.bfloat16):
        return (torch.randn(shape, device="cuda", generator=gen) * scale).to(dtype)

    q, k, v = (rand((STEPS, batch, HEADS, DIM), 0.35) for _ in range(3))
    mixed = torch.cat([x.flatten(2) for x in (q, k, v)], dim=-1)
    gate = rand((STEPS, batch, HEADS * (DIM if kda else 1)), 0.5)
    beta = rand((STEPS, batch, HEADS), 0.5)
    a_log = rand((HEADS,), 0.2, torch.float32) - 0.7
    bias = rand((HEADS * (DIM if kda else 1),), 0.15, torch.float32) - 3
    slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
    initial = rand((batch + 1, HEADS, DIM, DIM), 0.03, torch.float32)
    fp, lq = initial.clone(), initial.clone()
    output = torch.empty_like(v[0])
    state = LeapQuantState(lq, HEADS, kda=kda, gate_lower_bound=-5.0 if kda else 0.0, nmax=batch)
    state.quantize(lq, slots)
    packed_initial = lq.clone()
    views = state.views(lq)
    assert views["Sq"].dtype == torch.int8 and views["uq"].dtype == torch.float16
    assert views["Sk"].dtype == views["Sv"].dtype == torch.float32
    assert all(views[key].untyped_storage().data_ptr() == lq.untyped_storage().data_ptr()
               for key in ("Sq", "Sk", "Sv", "uq"))

    def fp_step(t):
        if kda:
            g = fused_kda_gate(gate[t], a_log, DIM, g_bias=bias, lower_bound=-5.0)
            o, _ = fused_recurrent_kda(q=q[t].unsqueeze(0), k=k[t].unsqueeze(0), v=v[t].unsqueeze(0),
                                       g=g.unsqueeze(0), beta=beta[t].float().sigmoid().unsqueeze(0),
                                       initial_state=fp, cu_seqlens=starts, ssm_state_indices=slots,
                                       use_qk_l2norm_in_kernel=True)
            return o[0]
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed[t], a=gate[t], b=beta[t], A_log=a_log, dt_bias=bias,
            scale=DIM**-0.5, initial_state=fp, out=output.unsqueeze(1), ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True)
        return output

    def lq_step(t):
        state.decode(lq, mixed[t], gate[t], beta[t], a_log, bias, slots, output)
        return output

    def reset_lq():
        lq.copy_(packed_initial)
        state.hcnt.zero_()
        state.Wbuf.zero_()
        state.Pbuf.fill_(0 if kda else 1)

    def reset_fp():
        fp.copy_(initial)

    # Compare the same projected inputs and checkpoint source over one window.
    reset_fp()
    reset_lq()
    relative_errors, counts = [], []
    for t in range(WINDOW):
        a = fp_step(t).float()
        b = lq_step(t).float()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        relative_errors.append(float((a-b).norm()/a.norm().clamp_min(1e-12)))
        clocks = state.hcnt[1:]
        assert int(clocks.min()) == int(clocks.max()) == (t+1) % WINDOW
        counts.append(int(clocks[0,0]))
    assert max(relative_errors) < 0.04, (model, batch, relative_errors)

    steps = {"fp": fp_step, "lq": lq_step}
    reset = {"fp": reset_fp, "lq": reset_lq}
    graphs = {}
    for arm in ("fp", "lq"):
        reset[arm]()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for t in range(STEPS):
                steps[arm](t)
        graphs[arm] = g
        reset[arm]()
        g.replay()
        torch.cuda.synchronize()

    pairs = []
    for repeat in range(1, REPEATS + 1):
        order = ("fp", "lq") if repeat % 2 else ("lq", "fp")
        timings = {}
        for arm in order:
            reset[arm]()
            torch.cuda.synchronize()
            start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[arm].replay()
            finish.record()
            finish.synchronize()
            timings[arm] = 1000*start.elapsed_time(finish)/STEPS
            assert timings[arm] > 0
            if arm == "lq":
                assert not torch.any(state.hcnt[1:])
        pairs.append(dict(repeat=repeat, order=order, fp_us=timings["fp"], lq_us=timings["lq"],
                          lq_speedup=timings["fp"]/timings["lq"]))
    per_head = {key: bytes_for(views[key]) // ((batch + 1)*HEADS) for key in ("Sq", "Sk", "Sv", "uq")}
    window = {name: bytes_for(getattr(state,name)) // ((batch + 1)*HEADS)
              for name in ("Kbuf", "Ubuf", "Wbuf", "Pbuf", "Gbuf", "hcnt")}
    return dict(model=model, batch=batch, heads=HEADS, k=DIM, v=DIM, seed=seed,
                timing_boundary="projected QKV and raw gate to recurrent readout, including gate and W16 flush",
                cuda_graph_steps=STEPS, flushes_per_request=STEPS//WINDOW,
                qualification=dict(clock_after_each_step=counts, readout_relative_l2=relative_errors),
                layout=dict(fp_checkpoint_bytes_per_head=DIM**2*4,
                            lq_meaningful_checkpoint_bytes_per_head=sum(per_head.values()),
                            lq_backing_bytes_per_head=lq.untyped_storage().nbytes()//((batch+1)*HEADS),
                            lq_checkpoint_fields=per_head, lq_window_fields=window),
                fp_us=median(p["fp_us"] for p in pairs), lq_us=median(p["lq_us"] for p in pairs),
                speedup=median(p["lq_speedup"] for p in pairs), pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, nargs="+", default=(32,128,256,512))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    card = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    assert str(card.uuid).lower().removeprefix("gpu-") == "77ced253-a332-7481-b0a0-75d3237bf389"
    assert vllm.__version__ == "0.30.0" and tilelang.__version__ == "0.1.12"
    tuning = tune_sm120()
    save(args.out/"manifest.json", dict(gpu=card.name, uuid=str(card.uuid), torch=torch.__version__,
         vllm=vllm.__version__, cuda=torch.version.cuda, tilelang=tilelang.__version__, sm120_tuning=tuning,
         author_kernels_sha256=sha256(Path(kernels.__file__).read_bytes()).hexdigest(),
         benchmark_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), batches=args.batch))
    cases = []
    for name in ("gdn", "kda"):
        for batch in args.batch:
            path = args.out/f"{name}-b{batch}.json"
            if path.exists():
                data = json.loads(path.read_bytes())
            else:
                print(f"START 3A {name} batch {batch}", flush=True)
                data = compare(name, batch)
                save(path, data)
                torch.cuda.empty_cache()
            cases.append(data)
            print(f"DONE 3A {name} batch {batch} {data['speedup']:.3f}x", flush=True)
    save(args.out/"summary.json", cases)


if __name__ == "__main__":
    main()
