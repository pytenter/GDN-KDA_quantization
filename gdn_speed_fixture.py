"""Matched fixed-token measurements and a cross-runtime sampler fixture, independent of test labels."""
import importlib.util
import time
import torch
from study import ROOT, ARCH, QMODEL, panel, digest, save_json
from endpoint_protocol import ints_sha

DEST = ROOT / "run/gdn_sglang/qualification"
LABELS = ("FP", "H8", "H_col_16", "H_row_c_16", "DAMP16")
WARM, STEPS = 8, 96


def official():
    path = ARCH / "source/official_sampler.py"
    assert digest(path) == "989366767c5a4b06175550c44fdccf29b1e91451114f8d0b0d41345738ed479e"
    spec = importlib.util.spec_from_file_location("original_qwen_sampler", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sampler_test():
    sampler = official()
    warpers = sampler.build_warpers()
    gen = torch.Generator(device="cuda").manual_seed(1)
    # Exact binary inputs, independent of runtime device RNG.
    i = torch.arange(248320, dtype=torch.int64, device="cuda")[None]
    seen = torch.zeros_like(i, dtype=torch.bool)
    result = []
    for s in range(20):
        logits = (((i * 8191 + s * 16411) % 249017).float() / 1024)
        token, n = sampler.sample_next(warpers, logits, seen, gen)
        result.append([int(token.item()), n])
        seen.scatter_(1, token, True)
    return result


def fixture(tok):
    doc = next(d for d in panel() if d["role"] == "holdout")
    ids = tok(doc["text"], add_special_tokens=False).input_ids[:96 + WARM + STEPS]
    assert len(ids) == 96 + WARM + STEPS
    return doc["id"], ids


def measure(extend, decode, ids):
    sampler = official()
    warpers = sampler.build_warpers()
    rng = torch.Generator(device="cuda").manual_seed(1)
    torch.cuda.synchronize()
    start = time.perf_counter()
    logits = extend(ids[:96])
    torch.cuda.synchronize()
    prefill = time.perf_counter() - start
    seen = torch.zeros_like(logits, dtype=torch.bool)
    snapshots = []
    timed = 0.
    for i, fixed in enumerate(ids[96:]):
        if i == WARM:
            torch.cuda.synchronize()
            start = time.perf_counter()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(i)
        sampled, _ = sampler.sample_next(warpers, logits, seen, rng)
        sampled.item()
        token = torch.full((1, 1), fixed, device="cuda", dtype=torch.int64)
        seen.scatter_(1, token, True)
        if i in (0, 1, 7, 32, 95):
            snapshots.append(logits.float().clone())
        logits = decode(token.flatten(), 96+i)
    torch.cuda.synchronize()
    timed = time.perf_counter() - start
    return dict(prefill_seconds=prefill, elapsed_seconds=timed, measured_tokens=STEPS,
                tokens_per_second=STEPS/timed, warmup_tokens=WARM), torch.cat(snapshots).cpu()


def hf_bench():
    from models import Model
    from plans import assets, boundary, methods
    from capture import torch_file
    model = Model("gdn")
    doc, ids = fixture(model.tokenizer)
    bank = assets("gdn")
    DEST.mkdir(parents=True, exist_ok=True)
    info = dict(backend="HF", runtime=model.identity, document=doc, ids_sha=ints_sha(ids),
                sampler_fixture=sampler_test(), methods={})
    for label in LABELS:
        with torch.inference_mode(), boundary(model, methods("gdn")[label], bank) as boundary_state:
            cache = boundary_state.new_cache()
            def forward(x, pos):
                nonlocal cache
                logits, cache = model.forward(x, cache, pos)
                return logits
            metrics, logits = measure(lambda x: forward(x,0),forward,ids)
            boundary_state.check(cache, 1+WARM+STEPS)
            torch_file(DEST/("hf_"+label+".pt"), logits)
            info["methods"][label] = metrics
            save_json(DEST/"hf_speed.json",info)
            print("HF",label,metrics,flush=True)


if __name__ == "__main__":
    hf_bench()
