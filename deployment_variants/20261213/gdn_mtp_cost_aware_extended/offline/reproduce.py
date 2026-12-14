"""Read-only verification of Utility v1. No model is updated here."""
import sys,os,json
from pathlib import Path
import numpy as np
from corpus import Data
from fit_early import Linear,name
from policy_early import GROUPS,PRIMARY,score,calibration,check_cost
from prepare import read,file_hash
from plan import write
from signals import vector

def main(old,dest):
    root=dest/"v1"
    out=root/"analysis"
    out.mkdir(exist_ok=True,parents=True)
    (root/"new-test.json").write_bytes((old/"new-test.json").read_bytes())
    data=Data(old,old.parent/"gdn_query_state_reader_20261213T0556Z",old.parent/"gdn_state_aware_mtp_20261213",True)
    c=read(old/"fit/decision.json")
    dev=data.role=="development"
    path=old/"analysis/independent.npz"
    result={}
    with np.load(path) as f:
        assert np.array_equal(f["prefixes"],data.hash[~dev])
        result["prefixes"]=f["prefixes"]
        for m in range(1,7):
            key=name(m,PRIMARY)
            est=Linear.restore(c["models"][str(m)]["model"]).predict(vector(data.c["s"][~dev,:m],"F"))
            error=np.max(abs(est-f[key][0]))
            print("match",key,error)
            assert error<1e-6
            result[key]=est[None]
    np.savez(out/"independent.npz",**result)
    score(data,old/"fit",out)
    exact={}
    for f in ("actions.json","offline-policy.json"):
        orig,now=[read(p/f) for p in (old/"analysis",out)]
        if f=="actions.json":
            assert orig==now
        else:
            for role in orig:
                for g in GROUPS:
                    for k,m in orig[role][g]["methods"].items():
                        assert np.isclose(m["net"],now[role][g]["methods"][k]["net"],rtol=1e-11)
        exact[f]=dict(sha_before=file_hash(old/"analysis"/f),sha_after=file_hash(out/f),identical=orig==now)
    ctl={}
    with np.load(old/"fit/out_of_fold.npz") as fold:
        for g in GROUPS:
            q=dev&(data.group==g)
            assert np.array_equal(fold["prefixes"],data.hash[data.role!="test"])
            preds={m:fold[name(m,PRIMARY)][0,q[data.role!="test"]] for m in range(1,7)}
            cfg=calibration(data.c["s"][q],data.c["n"][q].mean(-1),data.c["t"][q].mean(-1),preds,c["overhead"][g],"F")
            prev=c["groups"][g]
            err=max(np.max(np.abs(np.asarray(reg["w"])-np.asarray(prev["utility"][str(m)][str(b)]["w"]))) for m,heads in cfg["utility"].items() for b,reg in heads.items())
            assert err<1e-6
            ctl[g]=dict(rho=cfg["rho"],ridge_max_delta=float(err),independent=now["test"][g]["methods"]["utility"]["net"])
    write(root/"verified.json",dict(pass_v1=True,files=exact,calibration=ctl))
    print(ctl,exact)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
