"""Read-only regression test using the published P2.7 2-repeat records. No new timing."""
import argparse,csv
from pathlib import Path
import numpy as np
import rank_native as rn
from design import ensure

def check(root):
    def read(name):
        with (root/name).open(newline="") as f:
            return list(csv.DictReader(f))
    table=read("natural.csv")
    ref=rn.reference(root/"natural.csv")
    fixed={(r["length"],r["arm"]):r for r in read("T4_natural.csv") if r["rep"]=="both"}
    cross={(r["length"],r["metric"]):float(r["rate"]) for r in read("T4_oof.csv") if r["rule"]=="fixed"}
    qindex={k:i for i,k in enumerate(ref)}
    times=np.zeros((1,len(ref),len(rn.DEPTHS),2),dtype=float)
    seen=set()
    for r in table:
        if r["arm"] not in {f"B{k:02d}" for k in rn.DEPTHS}:
            continue
        i=qindex[r["key"]]
        k=int(r["k"])
        token=(i,k,int(r["repeat"]))
        ensure(token not in seen and int(r["repeat"]) in (1,2),"Bad P2.7 row")
        seen.add(token)
        times[0,i,k-1,:]+=np.asarray([int(r["decode_ns"]),int(r["total_ns"])])/1e9
    ensure(len(seen)==320,"Incomplete historical timing table")
    # The old experiment contains 2 repetitions. The main scorer's production setting stays at 3.
    for band in rn.BANDS:
        ix=[i for i,q in enumerate(ref.values()) if q["band"]==band]
        qs=[q for q in ref.values() if q["band"]==band]
        _,fx,cv=rn.calc_band(qs,times[:,ix,:,:],[dict(tag="history")],rn.DEPTHS,np.ones((1,16)),nrep=2)
        for row in fx:
            old=fixed[band,"B%02d"%row["k"]]
            for a,b in (("decode_tps","tok_s"),("e2e_tps","e2e")):
                ensure(abs(row[a]-float(old[b]))<1e-8,"Mismatch with T4_natural")
        for a,b in (("decode_tps","tok_s"),("e2e_tps","e2e")):
            ensure(abs(cv[0][a]-cross[band,b])<1e-8,"Mismatch with T4_oof")
        print(band,cv[0]["k_by_heldout_fold"],"decode %.3f e2e %.3f"%(cv[0]["decode_tps"],cv[0]["e2e_tps"]))
    print("P2.7 regression passed. Historical data only.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    check(parser.parse_args().root)
