"""Join sampled features to distinct prompts, continuous histories, and GPU costs."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from policies import DEPTHS, History
from prepare import file_hash, read


def repetition(prefix):
    fields = []
    for n in (8,32,64):
        row = prefix[-n:]
        fields.extend((1-len(set(row))/max(1,len(row)),sum(x==y for x,y in zip(row,row[1:]))/max(1,len(row)-1)))
        for width in (2,3,4):
            grams = [tuple(row[i:i+width]) for i in range(len(row)-width+1)]
            fields.append(1-len(set(grams))/len(grams) if grams else 0)
    for lag in (1,2,4,8,16):
        fields.append(float(len(prefix)>lag and prefix[-1]==prefix[-1-lag]))
    return fields


def load(root:Path,phase):
    plan = read(root/f"plan-{'original' if phase=='qual' else phase}.json")
    run = root/"results"/phase
    columns = defaultdict(list)
    meta = []
    for p in plan["prompts"]:
        key = p["key"]
        receipt_path = run/"receipts"/f"{key}.json"
        if not receipt_path.exists():
            continue
        receipt = read(receipt_path)
        feature_path = run/"features"/f"{key}.npz"
        paired_path = run/"prefixes"/f"{key}.json"
        history_path = run/"effective-history"/f"{key}.json"
        assert receipt["passed"] and receipt["feature_sha256"]==file_hash(feature_path)
        assert receipt["prefix_sha256"]==file_hash(paired_path) and receipt["effective_history_sha256"]==file_hash(history_path)
        paired = read(paired_path)
        history = read(history_path)
        tokens = receipt["output_ids"]
        feedback = History()
        j = 0
        with np.load(feature_path,allow_pickle=False) as archive:
            f = {name:archive[name] for name in archive.files}
        for i,row in enumerate(paired):
            pos = row["position"]
            assert f["position"][i]==pos
            while j<len(history) and history[j]["position"]<pos:
                h = history[j]
                assert h["position"]+h["effective"]<=pos
                feedback.observe(h["proposed"],h["accepted"],h["effective"])
                j += 1
            assert history[j]["position"]==pos
            rs = [[x for x in row["rounds"] if x["k"]==k] for k in DEPTHS]
            repeats = plan["repeats"]
            assert all(len(x)==repeats and sorted(r["repeat"] for r in x)==list(range(repeats)) for x in rs)
            first = [a[0] for a in rs]
            nest = [all(x["candidates"]==y["candidates"][:len(x["candidates"])] for x,y in zip(a,b))
                    for a,b in zip(rs,rs[1:])]
            stable = all(len({tuple(r["reference_output"]) for r in a}) == 1 and
                         len({tuple(r["candidates"]) for r in a}) == 1 for a in rs)
            wide = first[-1]["reference_accepted"]
            actual = np.array([[len(x["output"]) for x in a] for a in rs])
            neutral = np.array([[len(x["reference_output"]) for x in a] for a in rs])
            wall = np.array([[x["wall_ns"]/1e9 for x in a] for a in rs])
            target = np.array([int(wide>=r) for r in range(1,8)],dtype=np.int8)
            target[3:] = neutral[1:,0]>neutral[:-1,0]
            if stable and all(nest) and not any(r["reference_stop"] for r in first):
                assert np.array_equal(target,np.arange(1,8)<=wide)
            meta.append(dict(key=key,prompt_id=p["prompt_id"],group=p["group"],role=p["role"],
                             position=pos,prefix_hash=row["prefix_sha256"],region=row["region"],
                             source_original=row.get("original_sample",phase!="dense"),
                             window=int(f["runtime"][i,0]),fold_next=int(f["runtime"][i,1]),
                             stable=stable,nested=nest,raw_accepted=wide))
            for name in f:
                if name!="position":
                    columns[name].append(f[name][i])
            columns["base"].append([p["prompt_tokens"],pos,p["prompt_tokens"]+pos,feedback.total,
                int(p["group"]=="speed32"),*repetition(tokens[:pos])])
            columns["history"].append(feedback.features())
            columns["history_success"].append(feedback.success[:])
            columns["history_tested"].append(feedback.tested[:])
            columns["curve"].append(feedback.curve if feedback.curve is not None else -1)
            columns["q"].append(feedback.q)
            columns["y"].append(target)
            columns["actual"].append(actual)
            columns["reference"].append(neutral)
            columns["seconds"].append(wall)
            columns["branch_same"].append([[r["output"]==r["reference_output"] for r in group]
                                            for group in rs])
            columns["same"].append(bool(np.array_equal(actual,neutral) and
                all(r["output"]==r["reference_output"] for a in rs for r in a)))
    assert meta and len(meta)==len({r["prefix_hash"] for r in meta})
    return meta,{key:np.stack(values) for key,values in columns.items()}
