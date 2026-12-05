"""Independent GPU reference for the physical boundary representation and KDA update."""
import torch
import torch.nn.functional as F

from codec import Checkpoint


def relative(a, b):
    if a.device != b.device:
        a, b = a.cpu(), b.cpu()
    a, b = a.double(), b.double()
    return float((a-b).norm() / b.norm().clamp_min(1.e-16))


def reference(state, start, iters):
    """State is [H,V,K]. Use independent FP64 QR for the subspace projectors."""
    # SGLang installs a process-wide CUDA batched matmul for its model dtypes.
    # Keep the FP64 reference independent of that dispatcher.
    s = state.cpu().double()
    q = start.cpu().double()
    for _ in range(iters):
        p = torch.linalg.qr(s.mT @ q, mode="reduced").Q
        q = torch.linalg.qr(s @ p, mode="reduced").Q
    u, q = (s.mT @ q).half().double(), q.half().double()
    low = q @ u.mT
    residual = s - low
    sk = residual.abs().mean(-2).sqrt().clamp_min(1.e-12)
    sv = (residual.abs() / sk.unsqueeze(-2)).amax(-1).clamp_min(1.e-12)
    scale = sk.unsqueeze(-2) * sv.unsqueeze(-1)
    codes = (residual / scale * 127).round().clamp(-127, 127)
    return low + codes * (scale / 127)


def reconstructed(codec):
    c, sk, sv, u, q = codec.fields()
    low = (q.float()[:, :, :, None] * u.float()[:, :, None, :]).sum(1)
    return low + (c.float() / 127) * sk[:, None, :] * sv[:, :, None]


def compare_pack(codec, state, iters):
    c, sk, sv, u, q = codec.fields()
    assert [t.dtype for t in codec.fields()] == [torch.int8, torch.float32, torch.float32, torch.float16, torch.float16]
    assert c.min().item() >= -127 and c.max().item() <= 127
    assert all(torch.isfinite(x).all().item() for x in (sk, sv, u, q))
    s = state.cpu().double()
    residual = s - q.cpu().double().mT @ u.cpu().double()
    expected_sk = residual.abs().mean(-2).sqrt().clamp_min(1.e-12)
    expected_sv = (residual.abs() / expected_sk[:, None, :]).amax(-1).clamp_min(1.e-12)
    quant = (residual / (sk.cpu().double()[:, None, :] * sv.cpu().double()[:, :, None]) * 127).round().clamp(-127, 127)
    ref = reference(state, codec.start, iters)
    metrics = dict(sk_rel=relative(sk, expected_sk), sv_rel=relative(sv, expected_sv),
                   max_code_delta=int((c.cpu().double()-quant).abs().max()),
                   reference_rel=relative(reconstructed(codec), ref))
    assert metrics["sk_rel"] < 1.e-4 and metrics["sv_rel"] < 2.e-4, metrics
    assert metrics["max_code_delta"] <= 1 and metrics["reference_rel"] < .002, metrics
    return metrics


def update(state, kw):
    h = state.shape[0]
    qkv = kw["mixed_qkv"].float().flatten()
    hq = (qkv.numel() // 128 - h) // 2
    query, key, val = qkv.split((hq*128, hq*128, h*128))
    def normalized(v):
        v = v.view(hq, 128).repeat_interleave(h // hq, 0)
        return v * torch.rsqrt(v.square().sum(-1, keepdim=True) + 1.e-6)
    query, key = normalized(query) * kw["scale"], normalized(key)
    x = kw["a"].reshape(h, 128).float() + kw["dt_bias"].reshape(h, 128).float()
    coeff = kw["A_log"].reshape(h, 1).float().exp()
    lower = kw.get("lower_bound")
    g = -coeff * F.softplus(x) if lower is None else lower * (coeff*x).sigmoid()
    state = state * g.exp()[:, None, :]
    delta = (val.view(h, 128) - (state * key[:, None, :]).sum(-1)) * kw["b"].float().reshape(h, 1).sigmoid()
    state = state + delta[:, :, None] * key[:, None, :]
    return state, (state * query[:, None, :]).sum(-1)


def fixture():
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device="cuda").manual_seed(4380)
    def sample(*shape):
        return torch.randn(shape, generator=gen, device="cuda")
    codec = Checkpoint(2, "cuda")
    start = sample(2, 128, 128)
    start[:, 7, :] *= 4
    start[:, :, 87] *= 6
    codec.write(torch.zeros_like(start))
    assert all(torch.isfinite(t).all() for t in codec.fields()) and not reconstructed(codec).count_nonzero()
    codec.write(start)
    checks = {"prefill": compare_pack(codec, start, 3)}
    state = reconstructed(codec)
    previous = [t.clone() for t in codec.fields()]
    for n in range(1, 35):
        kw = dict(mixed_qkv=sample(1, 6*128).bfloat16(), a=sample(1,256).bfloat16(),
                  b=sample(1,2).bfloat16(), A_log=sample(2)*.1, dt_bias=sample(256)*.1,
                  lower_bound=-1., scale=128**-.5)
        state, out_ref = update(state, kw)
        out, traced = codec.decode(kw, trace=True)
        err, out_err = relative(traced, state), relative(out.view(2,128), out_ref)
        assert err < 3.e-5 and out_err < .005, (n,err,out_err)
        if n % 16 == 0:
            checks[str(n)] = compare_pack(codec, traced, 1)
            assert not torch.equal(previous[0], codec.codes)
            previous = [t.clone() for t in codec.fields()]
            state = reconstructed(codec)
        else:
            assert all(torch.equal(a,b) for a,b in zip(previous,codec.fields()))
    assert codec.window.clock.item() == 34
    return checks


if __name__ == "__main__":
    import json
    print(json.dumps(fixture()), flush=True)
