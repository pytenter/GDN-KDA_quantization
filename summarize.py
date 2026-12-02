"""Summaries are derived only from committed records. Documents and questions are the cluster units."""
import argparse
import csv
import itertools
import statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
from study import ROOT,RANDOM_SEEDS,read,save_json,ANCHORS,FUTURE,digest


def emit(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w") as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def compare(documents,ref,arm):
    a={r["document"]:r["relative_mse"] for r in documents if r["method"]==ref}
    b={r["document"]:r["relative_mse"] for r in documents if r["method"]==arm}
    carried=[(k,a[k],b[k]) for k in sorted(a.keys()&b.keys())]
    if not carried:return None
    u=statistics.mean(x for _,x,_ in carried);v=statistics.mean(y for _,_,y in carried)
    return dict(reference=ref,method=arm,documents=len(carried),ref_mse=u,method_mse=v,
                absolute_reduction=u-v,relative_reduction_pct=(100*(u-v)/u if u>0 else None),
                documents_with_lower_error=sum(x>y for _,x,y in carried),by_doc={k:x-y for k,x,y in carried})


def mechanism(kind,base,out):
    ref=read(base/"reference/complete.json")
    documents=[p.stem for p in (base/"reference").glob("wikitext*.json") if read(p)["role"]=="holdout"]
    layers=ref["model"]["layers"]; heads=ref["model"]["heads"]
    fixed=base/"fixed/complete.json";full=base/"replay/complete.json"
    end={}
    for stage,complete in (("replay",full),("fixed",fixed)):
        if not complete.exists():continue
        # Equal weight per position, layer, anchor, then document. Preserve all
        # raw measurements, including negative gains, in their original file.
        doc_rows=[];energies=[];parent=base/stage
        for doc in sorted(documents):
            per=defaultdict(list)
            for a in ANCHORS:
                rows=sorted((parent/doc/str(a)).glob("*.json"))
                if stage=="replay":
                    for f in rows:
                        r=read(f); assert r["steps"]==FUTURE and r["layers"]==layers
                        per[r["method"]].append(r["mean"])
                else:
                    assert len(rows)==len(layers)
                    for f in rows:
                        r=read(f)
                        for method,series in r["all_heads_joint_relative_squared_error"].items():
                            per[method].append(statistics.mean(series))
                        for basis,values in r["energy_by_head"].items():
                            for head,(total,k,v) in enumerate(values):
                                energies.append(dict(document=doc,anchor=a,layer=r["layer"],head=head,basis=basis,
                                    residual_total_sse=total,top16_row_residual_sse=k,top16_col_residual_sse=v,
                                    top16_K_fraction=k/total if total else 0,top16_V_fraction=v/total if total else 0))
            for m,x in per.items():
                assert len(x)==len(ANCHORS)*(len(layers) if stage=="fixed" else 1)
                doc_rows.append(dict(document=doc,method=m,relative_mse=statistics.mean(x)))
        emit(out/(stage+"_document_means.csv"),doc_rows)
        if energies:
            emit(out/"residual_concentration_per_head.csv",energies)
            energy={mode:{k:statistics.mean(r[k] for r in energies if r["basis"]==mode)
                          for k in ("residual_total_sse","top16_K_fraction","top16_V_fraction")} for mode in ("I","H")}
            save_json(out/"residual_summary.json",energy)
        names=sorted({r["method"] for r in doc_rows})
        means={m:statistics.mean(r["relative_mse"] for r in doc_rows if r["method"]==m) for m in names}
        diffs=[]
        for m in names:
            if m!="H8":diffs.append(compare(doc_rows,"H8",m))
        layouts=("col","row_c") if kind=="gdn" else ("row_r",)
        random_info={};interactions={}
        for layout in layouts:
            method="H_"+layout+"_16";rd=[f"H_{layout}_random{s}" for s in RANDOM_SEEDS]
            random_values=[means[n] for n in rd]
            for n in rd:diffs.append(compare(doc_rows,n,method))
            random_info[layout]=dict(mask_seeds=RANDOM_SEEDS,mean_mse=statistics.mean(random_values),min_mse=min(random_values),
                max_mse=max(random_values),scored_mse=means[method],random_minus_scored=statistics.mean(random_values)-means[method])
            on=means["H8"]-means[method];off=means["I8"]-means["I_"+layout+"_16"]
            interactions[layout]=dict(on_gain=on,off_gain=off,gain_difference=on-off)
        if kind=="gdn":
            for v,k in ((16,16),(16,15),(17,16)):
                diffs.append(compare(doc_rows,f"H_row_c_{k}",f"H_col_{v}"))
        else:
            for control,treatment in (("DAMP16","H_row_r_16"),("DAMP16","H_G32_16"),("SR_G32_8","H_G32_8"),
                                      ("H_G32_8","H_G32_16"),("SR_G32_8","DAMP16")):
                diffs.append(compare(doc_rows,control,treatment))
        end[stage]=dict(document_count=len(documents),method_means=means,random=random_info,
            interaction=interactions,comparisons=diffs)
    if not end:return
    save_json(out/"mechanism_summary.json",end)
    ledger=read(base/"codec_cuda.json") if (base/"codec_cuda.json").exists() else None
    if ledger:
        tab=[]
        for x in ledger["ledger"]:
            used=x["per_layer"]
            tab.append(dict(layout=x["layout"],protected=x["high_count"],high_fp16_bytes=used["high"],int8_bytes=used["codes"],
                scale_bytes=used["scale"],padding_bytes=x["storage_padding_bytes"],per_request_index_bytes=x["request_index_bytes"],
                per_layer_bytes=x["layer_bytes"],whole_recurrent_model_bytes=x["model_bytes"],bpv=x["logical_bits_per_value"],
                shared_partition_indices_per_layer=x["static_index_bytes_per_layer"],
                isolated_step_allocator_peak_above_input_indices=x["isolated_pack_unpack_peak_above_input_bytes"]))
        emit(out/"persistent_bytes.csv",tab)


def paired(a,b):
    # Keep every seed for each resampled question in the same bootstrap cluster.
    matched=sorted(a.keys()&b.keys())
    if not matched:return {}
    changes=defaultdict(list);rescued=[];lost=[]
    for key in matched:
        delta=int(b[key]["correct"])-int(a[key]["correct"])
        changes[key[0]].append(delta)
        if delta==1:rescued.append(key)
        if delta==-1:lost.append(key)
    question_means=np.array([np.mean(v) for v in changes.values()])
    rng=np.random.default_rng(20261128)
    ci=np.quantile(rng.choice(question_means,(10000,len(question_means)),replace=True).mean(axis=1),[.025,.975])
    return dict(paired_outputs=len(matched),distinct_questions=len(changes),raw_net=sum(map(sum,changes.values())),
        question_equal_weight_net_percentage_points=100*question_means.mean(),rescue=rescued,regression=lost,
        descriptive_question_cluster_percentile_95pct_pp=(100*ci).tolist())


def endpoints(base,out):
    rows=[read(p) for p in sorted((base/"endpoints/formal").glob("*/*/*/score.json"))]
    emit(out/"formal_samples.csv",rows)
    keyed=defaultdict(dict)
    for r in rows:
        key=(r["question_id"],r["seed"]); assert key not in keyed[r["method"]]
        keyed[r["method"]][key]=r
    sampling={m:dict(scored_outputs=len(rs),distinct_questions=len({k[0] for k in rs}),
        correct=sum(r["correct"] for r in rs.values()),truncations=sum(r["truncated"] for r in rs.values()),
        observed_seeds=sorted({k[1] for k in rs}),accuracy=statistics.mean(int(r["correct"]) for r in rs.values()))
        for m,rs in keyed.items()}
    pairs={f"{baseline} -> {arm}":paired(keyed[baseline],keyed[arm]) for baseline in sorted(keyed)
        for arm in sorted(keyed) if baseline!=arm and (baseline in ("FP","I8","H8","DAMP16","H_G32_8","SR_G32_8") or "random" in baseline)}
    # Report the historical panel separately from any additional seeds.
    kind=read(base/"endpoint_protocol.json")["model"]
    historical=(1,2) if kind=="gdn" else (1,)
    panel_size=30 if kind=="gdn" else 20
    historical_results={}
    for arm,records in keyed.items():
        subset=[v for (q,s),v in records.items() if s in historical]
        historical_results[arm]=dict(completed=len(subset),target=panel_size*len(historical),
            correct=sum(v["correct"] for v in subset),closed=len(subset)==panel_size*len(historical),
            observed_rate=(sum(v["correct"] for v in subset)/len(subset) if subset else None))
    task_readout=[]
    for path in sorted((base/"question_replay").glob("*/*/*.json")):
        doc=read(path);m=doc["arm"];key=(doc["question"],doc["seed"]);other=path.with_name("H8.json")
        if m in ("FP","H8") or not other.exists() or key not in keyed[m] or key not in keyed["H8"]:continue
        b=keyed["H8"][key];v=keyed[m][key];joint=read(other)
        task_readout.append(dict(question=key[0],seed=key[1],method=m,steps=doc["steps"],
            reference_MSE=joint["mean"],method_MSE=doc["mean"],error_reduction=joint["mean"]-doc["mean"],
            reference_correct=b["correct"],method_correct=v["correct"],rescue=int(v["correct"])-int(b["correct"])))
    emit(out/"question_readout_and_rescue.csv",task_readout)
    completed=sum(1 for _ in (base/"endpoints/formal").glob("*/*/*/validated.json"))
    save_json(out/"formal_summary.json",dict(methods=sampling,historical_panel=historical_results,historical_seeds=historical,paired=pairs,validated_outputs=completed,scored_outputs=len(rows)))


def main(kind):
    base=ROOT/"run"/kind;out=base/"analysis";out.mkdir(exist_ok=True,parents=True)
    mechanism(kind,base,out);endpoints(base,out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("gdn","kda"));main(p.parse_args().kind)
