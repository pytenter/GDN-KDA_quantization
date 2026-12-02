"""CPU oracle for a single GDN value column. No project model, packer, or GPU code is imported."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scalar(number):
    x = float(number)
    return x if np.isfinite(x) else str(x)


def walsh():
    transform = np.ones((1, 1))
    for _ in range(7):
        transform = np.kron(transform, [[1., 1.], [1., -1.]])
    return transform / np.sqrt(128.)


H = walsh()
BOUNDARY = 65520.


def rounded(value, dtype):
    value = np.asarray(value, dtype=np.float32)
    if dtype == "torch.bfloat16":
        bits = value.view(np.uint32)
        biased = bits + np.uint32(0x7fff) + ((bits >> np.uint32(16)) & np.uint32(1))
        return (biased & np.uint32(0xffff0000)).view(np.float32).astype(np.float64)
    if dtype == "torch.float16":
        return value.astype(np.float16).astype(np.float64)
    if dtype == "torch.float32":
        return value.astype(np.float64)
    raise ValueError(dtype)


def normalized_rotated(x):
    x = np.asarray(x, dtype=np.float64)
    return (x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-6)) @ H


def prepare(row, weights):
    q = normalized_rotated(row["q"]) / np.sqrt(128.)
    k = normalized_rotated(row["k"])
    x = np.asarray(row["a"], np.float64) + float(weights["bias"])
    log_decay = -np.exp(float(weights["log_a"])) * np.where(x <= 20., np.logaddexp(0., x), x)
    raw_beta = np.exp(-np.logaddexp(0., -np.asarray(row["b"], np.float64)))
    beta = rounded(raw_beta, str(row["b_dtype"]))
    return q, k, np.exp(log_decay), beta, np.asarray(row["value"], dtype=np.float64)


def unpack(hi, lo, high, codes, scale):
    # The production reader first multiplies INT8 by stored FP32 scale in FP32.
    state = np.empty(high.shape[:-1] + (128,), dtype=np.float64)
    state[..., hi] = high
    state[..., lo] = codes.astype(np.float32) * np.asarray(scale, np.float32)[..., None]
    return state


def pack(state, hi, lo, high_dtype):
    high = state[..., hi].astype(high_dtype)
    low = state[..., lo]
    scale = (np.maximum(np.max(np.abs(low), axis=-1), 1e-12) / 127.).astype(np.float32)
    codes = np.rint(low / scale[..., None]).clip(-127, 127).astype(np.int8)
    return high, codes, scale


def update(old, keys, decay, beta, val):
    aged = old * decay[..., None]
    innovation = beta * (val - np.sum(aged * keys, axis=-1))
    return aged + innovation[..., None] * keys


def write_diff(recomputed, high, codes, scale):
    ref_h, ref_c, ref_s = recomputed
    selected = np.isfinite(ref_h) & np.isfinite(high)
    return dict(high_values_equal=int(np.sum(ref_h == high)), high_count=int(high.size),
                high_nonfinite_pattern_equal=bool(np.array_equal(np.isinf(ref_h), np.isinf(high))),
                max_abs_finite_high_difference=float(np.max(np.abs(ref_h[selected].astype(float) - high[selected]), initial=0)),
                codes_equal=int(np.sum(ref_c == codes)), code_count=int(codes.size),
                max_abs_code_difference=int(np.max(np.abs(ref_c.astype(int) - codes.astype(int)), initial=0)),
                scale_relative_difference=scalar(abs(float(scale) - float(ref_s)) / max(abs(float(ref_s)), 1e-30)))


def step_report(row, meta):
    hi, lo = row["high_idx"], row["low_idx"]
    assert len(hi) == 16 and np.array_equal(np.sort(np.r_[hi, lo]), np.arange(128))
    slot = meta["slot"]
    j = meta["logical_k"]
    assert hi[slot] == j
    q, k, decay, beta, val = prepare(row, row)
    old = unpack(hi, lo, row["old_high"], row["old_codes"], row["old_scale"])
    new = update(old, k, decay, beta, val)
    write = pack(new, hi, lo, np.float16)
    upstream, fused = row["upstream_updated"], row["fused_precast"]
    o = np.dot(q, new)
    r = float(new[j])
    rotated_prefill = H.T @ row["initial_native"].astype(float)
    metrics = dict(step=meta["step"], layer=meta["layer"], head=meta["head"], logical_k=int(j), v=meta["v"],
                   target_previous=scalar(old[j]), numpy_float64_precast=scalar(r), upstream_fp32_precast=scalar(upstream[j]),
                   fused_trace_precast=scalar(fused[j]), production_fp16=scalar(row["saved_high"][slot]),
                   numpy_fp16=scalar(write[0][slot]), nearest_overflow_magnitude=BOUNDARY, margin_to_overflow=scalar(abs(r)-BOUNDARY),
                   fused_trace_reproduced_actual_bytes=meta["fused_trace_same_write_and_readout_bits"],
                   input_and_old_finite=bool(meta["finite_input"] and meta["finite_old"] and np.isfinite(old).all()),
                   scale=scalar(row["old_scale"]), decay=scalar(decay), beta=scalar(beta), value=scalar(val),
                   max_abs_new=scalar(np.max(np.abs(new))), max_abs_old=scalar(np.max(np.abs(old))),
                   readout_before_model_cast=scalar(o), numpy_readout_in_model_dtype=scalar(rounded(o,meta["output_dtype"])),
                   production_readout=scalar(row["fused_out"]), upstream_readout=scalar(row["upstream_out"]),
                   actual_vs_independent_write=write_diff(write,row["saved_high"],row["saved_codes"],row["saved_scale"]),
                   prefill_vs_independent_write=write_diff(pack(rotated_prefill,hi,lo,np.float16),row["initial_high"],
                                                           row["initial_codes"],row["initial_scale"]))
    for label, other in (("upstream",upstream),("fused",fused)):
        delta = np.asarray(other, np.float64) - new
        metrics[label + "_column_max_abs_error_vs_numpy"] = scalar(np.max(np.abs(delta)))
        metrics[label + "_column_relative_l2_vs_numpy"] = scalar(np.linalg.norm(delta)/max(np.linalg.norm(new),1e-30))
    return metrics


def aligned_history(arrays, drives, hi, lo, dtype, n, slot):
    # For each read use the actual state saved at the preceding token. This isolates
    # one-step code discrepancies from the accumulated effects of different rounding.
    high, codes, scales, outputs = (arrays["actual_"+p] for p in ("high","codes","scale","out"))
    q, k, d, beta, val = drives
    energy = dict(finite_transitions=0, float_update=0., protected_rows_write=0., int8_rows_write=0.)
    thresholds = {}
    result = dict(steps=n, high_mismatches=0, code_mismatches=0, readout_mismatches_after_model_cast=0,
                  nonfinite_sign_or_mask_mismatches=0, max_abs_code_difference=0, max_relative_scale_difference=0.,
                  max_distance_from_half_integer_among_different_codes=0., max_abs_readout_error_before_cast=0.,
                  max_abs_high_difference_finite=0.)
    for t in range(0,n,512):
        end = min(n,t+512)
        chunk = slice(t,end)
        nxt = slice(t+1,end+1)
        old = unpack(hi,lo,high[chunk],codes[chunk],scales[chunk])
        assert np.isfinite(old).all()
        new = update(old,k[chunk],d[chunk],beta[chunk],val[chunk])
        h,c,s = pack(new,hi,lo,np.float16)
        high_mismatch = h != high[nxt]
        code_mismatch = c != codes[nxt]
        o = np.sum(q[chunk]*new,axis=-1)
        readout_mismatch = rounded(o,dtype) != outputs[nxt]
        for key, mask in (("high",high_mismatch),("code",code_mismatch),("readout_after_cast",readout_mismatch)):
            first = "first_"+key+"_mismatch_step"
            if first not in result and mask.any():
                result[first] = int(t + 1 + np.nonzero(mask)[0][0])
        result["high_mismatches"] += int(high_mismatch.sum())
        result["code_mismatches"] += int(code_mismatch.sum())
        result["readout_mismatches_after_model_cast"] += int(readout_mismatch.sum())
        same_inf = (np.isposinf(h)==np.isposinf(high[nxt])) & (np.isneginf(h)==np.isneginf(high[nxt]))
        result["nonfinite_sign_or_mask_mismatches"] += int((~same_inf).sum())
        numbers = np.isfinite(h) & np.isfinite(high[nxt])
        hd = np.abs(h[numbers].astype(float) - high[nxt][numbers])
        result["max_abs_high_difference_finite"] = max(result["max_abs_high_difference_finite"],float(hd.max(initial=0)))
        result["max_abs_code_difference"] = max(result["max_abs_code_difference"],int(np.max(np.abs(c.astype(int)-codes[nxt]))))
        result["max_relative_scale_difference"] = max(result["max_relative_scale_difference"],
                                                       float(np.max(np.abs(s.astype(float)-scales[nxt])/s)))
        result["max_abs_readout_error_before_cast"] = max(result["max_abs_readout_error_before_cast"],
                                                          float(np.max(np.abs(o-outputs[nxt]))))
        if code_mismatch.any():
            ratio = (new[...,lo]/s[:,None])[code_mismatch]
            distance = np.abs(np.abs(ratio - np.rint(ratio)) - .5)
            key = "max_distance_from_half_integer_among_different_codes"
            result[key] = max(result[key], float(distance.max()))
        saved = unpack(hi,lo,high[nxt],codes[nxt],scales[nxt])
        finite_next = np.isfinite(saved).all(axis=-1)
        for threshold in (10,100,1000,10000,65504):
            passed = np.flatnonzero(np.abs(saved[:,hi[slot]]) >= threshold)
            if passed.size and str(threshold) not in thresholds:
                thresholds[str(threshold)] = t + 1 + int(passed[0])
        if finite_next.any():
            saved, raw, before = saved[finite_next],new[finite_next],old[finite_next]
            # Delta in squared column norm. The last two terms include rounding
            # from FP32 arithmetic in the production kernel vs the FP64 reference.
            energy["float_update"] += float(np.sum((raw-before)*(raw+before)))
            at_store = (saved-raw)*(saved+raw)
            energy["protected_rows_write"] += float(at_store[:,hi].sum())
            energy["int8_rows_write"] += float(at_store[:,lo].sum())
            if not energy["finite_transitions"]:
                energy["initial_squared_norm"] = float(np.dot(before[0],before[0]))
            energy["last_finite_squared_norm"] = float(np.dot(saved[-1],saved[-1]))
            energy["finite_transitions"] += len(saved)
    result.update(high_values=n*len(hi), code_values=n*len(lo))
    energy["observed_energy_change"] = energy["last_finite_squared_norm"] - energy["initial_squared_norm"]
    energy["decomposition_residual"] = energy["observed_energy_change"] - sum(energy[key] for key in
                                                                              ("float_update","protected_rows_write","int8_rows_write"))
    result.update(actual_first_abs_crossing_step_at_target=thresholds,energy_budget_before_overflow=energy)
    return result


def trajectory(mode, row, meta, drives, n):
    q, keys, decays, betas, values = drives
    hi = row["high_idx"]
    lo = row["low_idx"]
    initial = H.T @ row["initial_native"].astype(np.float64)
    same_compact = mode in ("mixed_fp16_int8","dense_from_same_compact")
    if same_compact:
        state = unpack(hi,lo,row["initial_high"],row["initial_codes"],row["initial_scale"])
    elif mode == "dense_fp64":
        state = initial
    elif mode == "all_fp16":
        state = initial.astype(np.float16).astype(np.float64)
    else:
        if mode == "all_int8":
            hi,lo = np.array([],int),np.arange(128)
        state = unpack(hi,lo,*pack(initial,hi,lo,np.float32))
    j = meta["logical_k"]
    report = dict(prefill="recorded_compact_bytes" if same_compact else "from_original_unquantized_prefill",
                  peak_abs_finite_precast=0., max_abs_finite_state_at_target=0., max_abs_readout=0., sample_steps={},
                  first_crossing_at_target={}, first_nonfinite_saved_step=None)
    selected_steps = {1,128,1024,8192,16384,24576,32768,40960,45056,49152,n-1,n}
    for i in range(n):
        # GDN's update separates V columns once the observed q/k/v and gates are held fixed.
        aged = state * decays[i]
        new = aged + keys[i] * (betas[i] * (values[i] - np.dot(keys[i],aged)))
        r = float(new[j])
        peak = float(np.max(np.abs(new)))
        o = float(np.dot(q[i],new))
        report["peak_abs_finite_precast"] = max(report["peak_abs_finite_precast"],peak)
        report["max_abs_finite_state_at_target"] = max(report["max_abs_finite_state_at_target"],abs(r))
        report["max_abs_readout"] = max(report["max_abs_readout"],abs(o))
        for edge in (10,100,1000,10000,65520):
            if abs(r) >= edge and str(edge) not in report["first_crossing_at_target"]:
                report["first_crossing_at_target"][str(edge)] = i+1
        if i+1 in selected_steps:
            report["sample_steps"][str(i+1)] = dict(target_before_cast=scalar(r),peak_abs_before_cast=scalar(peak))
        if mode in ("dense_fp64","dense_from_same_compact"):
            state = new
        elif mode == "all_fp16":
            state = new.astype(np.float16).astype(np.float64)
        else:
            dtype = np.float16 if mode == "mixed_fp16_int8" else np.float32
            state = unpack(hi,lo,*pack(new,hi,lo,dtype))
        if not np.isfinite(state).all():
            report["first_nonfinite_saved_step"] = i+1
            report["first_nonfinite_coordinates"] = np.flatnonzero(~np.isfinite(state)).tolist()
            break
    report["steps_executed"] = i+1
    return report


def dense_bound(row, drives, n):
    # For norm(k)<=1 and 0<=beta<=1, a delta update increases squared norm
    # over the decayed state by at most beta*v^2. Start from identical bytes.
    _, keys, decays, betas, values = drives
    assert np.max(np.sum(keys[:n]**2,axis=1)) <= 1. + 1e-12
    assert np.all((betas[:n] >= 0) & (betas[:n] <= 1)) and np.all((decays[:n] >= 0) & (decays[:n] <= 1))
    initial = unpack(row["high_idx"],row["low_idx"],row["initial_high"],row["initial_codes"],row["initial_scale"])
    cap = peak = float(np.dot(initial,initial))
    for decay, contribution in zip(decays[:n],(betas[:n]*values[:n]**2)):
        cap = decay**2 * cap + contribution
        peak = max(cap,peak)
    return dict(peak_column_norm_upper_bound=float(np.sqrt(peak)),last_column_norm_upper_bound=float(np.sqrt(cap)))


def audit(folder):
    point = folder / "fault_step.npz"
    meta_path = folder / "finite_control.json"
    is_control = meta_path.is_file()
    if not is_control:
        meta_path = folder / "first_bad_write.json"
    meta = json.loads(meta_path.read_text())
    with np.load(point,allow_pickle=False) as source:
        row = dict(source)
    hashes = {p.name:sha(p) for p in (point,meta_path)}
    report = dict(implementation_sha256=sha(Path(__file__)),numpy=np.__version__,one_step=step_report(row,meta))
    if not is_control:
        capture = folder / "capture.json"
        stats = json.loads(capture.read_text())
        assert stats["first_bad_write"] == meta
        hashes[capture.name] = sha(capture)
        report.update(nonfinite_logits_at=stats["nonfinite_logits_at"],method=stats["method"],token_sha256=stats["token_sha256"])
        history = folder / "real_column_history.npz"
        if history.is_file():
            hashes[history.name] = sha(history)
            with np.load(history, allow_pickle=False) as record:
                arrays = dict(record)
            n = meta["step"]
            assert len(arrays["k"])>=n
            for key in ("q","k","a","b","value"):
                assert np.array_equal(arrays[key][n-1],row[key]),key
                assert np.isfinite(arrays[key][:n]).all(),key
            drives = prepare(arrays,row)
            if "actual_high" in arrays:
                for name,field in (("high","high"),("codes","codes"),("scale","scale")):
                    assert np.array_equal(arrays["actual_"+name][n-1],row["old_"+field])
                    assert np.array_equal(arrays["actual_"+name][n],row["saved_"+field])
                report["each_step_from_production_bytes"] = aligned_history(arrays,drives,row["high_idx"],row["low_idx"],
                                                                           meta["output_dtype"],n,meta["slot"])
            report["frozen_drive_statistics"] = dict(steps=n,max_abs_v=float(np.max(np.abs(drives[4][:n]))),
                                                      min_decay=float(np.min(drives[2][:n])),max_decay=float(np.max(drives[2][:n])))
            report["dense_bound_from_same_compact_prefill"] = dense_bound(row,drives,n)
            report["independent_feedback_on_identical_drives"] = {
                mode:trajectory(mode,row,meta,drives,n)
                for mode in ("mixed_fp16_int8","dense_from_same_compact","dense_fp64",
                             "all_fp16","all_int8","mixed_fp32_int8")}
    report["input_sha256"] = hashes
    with tempfile.NamedTemporaryFile("w",dir=folder,delete=False) as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    Path(stream.name).replace(folder/"reference.json")
    print(str(folder),json.dumps(report["one_step"],allow_nan=False),flush=True)


def self_test():
    assert np.allclose(H.T@H,np.eye(128),rtol=0.,atol=1e-12)
    assert H[1,1] < 0 and H[1,2] > 0
    assert np.float16(65519.)==65504 and np.isinf(np.float16(BOUNDARY))
    assert rounded(1.00390625,"torch.bfloat16") == 1. and rounded(1.01171875,"torch.bfloat16") == 1.015625
    hi,lo = np.array([3,17]),np.delete(np.arange(128),[3,17])
    vals = np.zeros(128)
    vals[[3,17,0,1,2,4,5]] = [65000.,-179.,127.,.5,1.5,-1.5,-.5]
    h,c,s = pack(vals,hi,lo,np.float16)
    assert s==1. and c[:5].tolist()==[127,0,2,-2,0]
    assert unpack(hi,lo,h,c,s)[3]==float(np.float16(65000.))
    key = np.eye(128)[37]
    state = np.arange(128,dtype=float)
    value = update(state,key,np.array(.5),np.array(1.),np.array(-11.))
    assert value[37]==-11 and value[38]==19.
    print("Independent reference fixtures passed")


if __name__=="__main__":
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        self_test()
        for path in sys.argv[1:]:
            audit(Path(path))
