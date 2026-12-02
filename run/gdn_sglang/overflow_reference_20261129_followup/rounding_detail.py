"""Measure rounding distances when the reference starts every step at the recorded state."""
import json
from pathlib import Path
import sys
import numpy as np
import reference as ref


def ordinal(x):
    bits=x.view(np.uint16).astype(np.int32)
    return np.where(bits>=0x8000,0x8000-(bits&0x7fff),0x8000+bits)


def main(folder):
    p=folder/"real_column_history.npz"
    with np.load(p,allow_pickle=False) as archive:
        if "actual_high" not in archive:
            return
        real=dict(archive)
    with np.load(folder/"fault_step.npz",allow_pickle=False) as archive:
        base=dict(archive)
    meta=json.loads((folder/"first_bad_write.json").read_text())
    hi,lo=base["high_idx"],base["low_idx"]
    _,keys,d,beta,v=ref.prepare(real,base)
    high,code,scales=real["actual_high"],real["actual_codes"],real["actual_scale"]
    hist={}
    code_different=0
    max_half_step_distance=0.
    for t in range(0,meta["step"],1024):
        j=min(t+1024,meta["step"])
        old=ref.unpack(hi,lo,high[t:j],code[t:j],scales[t:j])
        new=ref.update(old,keys[t:j],d[t:j],beta[t:j],v[t:j])
        h,c,s=ref.pack(new,hi,lo,np.float16)
        actual=high[t+1:j+1]
        good=np.isfinite(h)&np.isfinite(actual)
        dist=np.abs(ordinal(h[good])-ordinal(actual[good]))
        units,count=np.unique(dist,return_counts=True)
        for u,n in zip(units,count):
            hist[int(u)]=hist.get(int(u),0)+int(n)
        mismatch=(c!=code[t+1:j+1])
        code_different+=int(mismatch.sum())
        if mismatch.any():
            z=(new[:,lo]/s[:,None])[mismatch]
            max_half_step_distance=max(max_half_step_distance,float(np.max(np.abs(np.abs(z-np.rint(z))-.5))))
    report=dict(physical_inputs_sha256=ref.sha(p),reference_code_sha256=ref.sha(Path(ref.__file__)),
                reference_high_vs_actual_distance_in_fp16_ulps=hist,finite_high_values=sum(hist.values()),
                differing_int8_codes=code_different,max_int8_distance_from_half_integer_when_different=max_half_step_distance)
    (folder/"rounding_detail.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    with np.errstate(over="ignore",invalid="ignore"):
        main(Path(sys.argv[1]))
