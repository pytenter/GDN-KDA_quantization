"""Identify which output-side operation first changes an SR result on actual layer inputs."""
import torch
from fold import contains_weights, permuted_norm, change
from study import panel, read, save_json


def compare(ref, got):
    delta = got.float() - ref.float()
    return {"elements":ref.numel(), "changed":int(torch.count_nonzero(delta)),
            "max_abs":float(delta.abs().max()),
            "relative_l2":float(delta.norm()/ref.float().norm().clamp_min(1e-12))}


def diagnose(a, decoder, output):
    if output.exists():
        if read(output).get("version")==2:
            return
        output.rename(output.with_suffix(".before_input_clone.json"))
    method = a.methods["DAMP16"]
    module = next(m for m in a.wrapper.torch_runner.model.modules() if contains_weights(m,a.kind))
    layer = module.attn.layer_id
    norm = module.norm if a.kind=="gdn" else module.o_norm
    out = module.out_proj if a.kind=="gdn" else module.o_proj
    doc = next(d for d in panel() if d["role"]=="holdout")
    prefix = a.tok(doc["text"],add_special_tokens=False).input_ids[:96]
    captured = {}
    def save_inputs(_, args):
        if "x" in captured:
            raise RuntimeError("Expected one real prefill call at the chosen layer")
        captured["x"],captured["z"] = (t.detach().clone() for t in args[:2])
    with a.base(a.model,method,a.fit):
        with norm.register_forward_pre_hook(save_inputs):
            decoder(a.wrapper,a.tok,a.kind,prefix,32)
    x,z = captured["x"],captured["z"]
    order = a.fit[layer]["SR_row_g"]["perm"].to(x.device,torch.long)
    heads,width = order.shape
    identity = torch.arange(width,device=x.device).expand_as(order)
    undo = order.argsort(1)
    flat = (order+torch.arange(heads,device=x.device)[:,None]*width).flatten()
    def reorder(arr, perm):
        t=arr.reshape(-1,heads,width)
        return t.gather(-1,perm.expand_as(t)).reshape_as(arr)
    def project(y):
        return out(y.reshape(-1,heads*width))[0]
    # Ling's native norm writes into x. Each implementation must receive the
    # original pre-normalization activations for this isolated comparison.
    y = norm(x.clone(),z)
    ref = project(y)
    identity_y = permuted_norm(norm,identity,a.kind)(x.contiguous(),z)
    physical_y = permuted_norm(norm,order,a.kind)(reorder(x,order).contiguous(),reorder(z,order).contiguous())
    logical_y = reorder(physical_y,undo)
    change(out.weight,1,flat)
    try:
        projected_native_norm = project(reorder(y,order))
        projected_full = project(physical_y)
    finally:
        change(out.weight,1,flat.argsort())
    restored=project(y)
    assert torch.equal(ref,restored)
    save_json(output,dict(version=2,model=a.kind,layer=layer,document=doc["id"],text_sha256=doc["sha"],
              tokens=len(prefix),config=method.label,
              norm_identity_order=compare(y,identity_y),norm_permuted_order=compare(y,logical_y),
              permuted_projection_given_exact_norm=compare(ref,projected_native_norm),
              permuted_norm_and_projection=compare(ref,projected_full),restored_projection_exact=True))
