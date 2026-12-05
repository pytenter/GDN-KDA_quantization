"""Check GDN's new checkpoint-backed recurrence before model qualification."""
import torch

from gdn_leap import GdnCheckpoint


def reconstruct(codec):
    state = codec.codes.float() * (1.0 / 127)
    state *= codec.sk.unsqueeze(1)
    state *= codec.sv.unsqueeze(2)
    for index in range(4):
        state = torch.addcmul(state, codec.q[:, index, :, None].float(),
                             codec.u[:, index, None, :].float())
    return state


@torch.inference_mode()
def check():
    generator = torch.Generator(device="cuda").manual_seed(194)

    def random(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.float32, generator=generator)

    heads = 2
    codec = GdnCheckpoint(heads, "cuda")
    codec.write(random(heads, 128, 128).mul_(0.08))
    state = reconstruct(codec)
    log_a = torch.tensor([-1.1, -0.6], device="cuda")
    bias = torch.tensor([-0.2, 0.4], device="cuda")
    max_readout_error = 0.0
    boundary_errors = []
    for i in range(32):
        qkv = (random(1, (2 + heads) * 128) * 0.25).to(torch.bfloat16)
        a, b = (random(1, heads).to(torch.bfloat16) for _ in range(2))
        q, k, v = qkv.float().reshape(2 + heads, 128).split((1, 1, heads))
        q = q * q.square().sum(-1, keepdim=True).add(1.e-6).rsqrt() / (128 ** 0.5)
        k = k * k.square().sum(-1, keepdim=True).add(1.e-6).rsqrt()
        decay = (-log_a.exp() * torch.nn.functional.softplus(a[0].float() + bias)).exp()
        beta = b[0].float().sigmoid().to(torch.bfloat16).float()
        state *= decay[:, None, None]
        delta = (v - (state * k[:, None, :]).sum(-1)) * beta[:, None]
        state = torch.addcmul(state, delta[:, :, None], k[:, None, :])
        expected = (state * q[:, None, :]).sum(-1)
        actual = codec.decode(dict(mixed_qkv=qkv, a=a, b=b, A_log=log_a, dt_bias=bias)).float().reshape_as(expected)
        max_readout_error = max(max_readout_error, float((actual-expected).norm() / expected.norm()))
        if (i + 1) % 16 == 0:
            repacked = reconstruct(codec)
            boundary_errors.append(float((state-repacked).norm() / state.norm()))
            state = repacked
    assert torch.isfinite(state).all() and int(codec.window.clock.item()) == 32
    assert max_readout_error < .006 and max(boundary_errors) < .05, (max_readout_error, boundary_errors)
    return {"steps": 32, "state_axes": "physical [head,V,K]", "window_boundaries": [16, 32],
            "maximum_relative_readout_error": max_readout_error,
            "relative_state_error_after_writeback": boundary_errors}
