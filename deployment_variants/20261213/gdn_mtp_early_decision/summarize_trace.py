"""Attribute GPU work and idle intervals using observed Nsight correlations."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sqlite3

import numpy as np

from plan import write
from prepare import file_hash,read


def union(records):
    intervals=sorted((a,b) for a,b in records if b>a)
    if not intervals:
        return 0
    left,right=intervals[0]
    count=0
    for a,b in intervals[1:]:
        if a>right:
            count+=right-left
            left,right=a,b
        else:
            right=max(right,b)
    return count+right-left


def read_sqlite(path):
    with sqlite3.connect(f"file:{path}?mode=ro",uri=True) as db:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"NVTX_EVENTS","CUPTI_ACTIVITY_KIND_RUNTIME","StringIds"}<=tables:
            return []
        nvtx=db.execute("""
            SELECT v.start,v.end,v.globalTid,COALESCE(v.text,s.value)
            FROM NVTX_EVENTS v LEFT JOIN StringIds s ON v.textId=s.id
            WHERE v.end IS NOT NULL AND COALESCE(v.text,s.value) LIKE 'early/%'
            ORDER BY v.start
        """).fetchall()
        calls=defaultdict(list)
        for a,b,tid,correlation,name in db.execute("""
            SELECT r.start,r.end,r.globalTid,r.correlationId,s.value
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON r.nameId=s.id ORDER BY r.start
        """):
            calls[tid].append((a,b,correlation,name or ""))
        gpu=defaultdict(list)
        for kind in ("KERNEL","MEMCPY","MEMSET"):
            table="CUPTI_ACTIVITY_KIND_"+kind
            if table in tables:
                for a,b,replay in db.execute(f"SELECT start,end,correlationId FROM {table}"):
                    gpu[replay].append((a,b,kind))
    rows=[]
    for a,b,tid,label in nvtx:
        if not label.startswith("early/round/"):
            continue
        group,method=label.split("/")[2:]
        origin=[item for item in calls[tid] if a<=item[0]<b]
        device=[work for _,_,idx,_ in origin for work in gpu[idx]]
        if not device:
            continue
        window=max(j for _,j,_ in device)-min(i for i,_,_ in device)
        busy=union((i,j) for i,j,_ in device)
        graph=[(x,y) for x,y,_,name in origin if "GraphLaunch" in name]
        graph_gpu=union((i,j) for _,_,idx,n in origin if "GraphLaunch" in n for i,j,_ in gpu[idx])
        waits=[(i,j) for i,j,owner,n in nvtx if owner==tid and a<=i<j<=b and n=="early/cpu-scalar"]
        rows.append(dict(group=group,method=method,trace=path.name,host_round_ms=(b-a)*1e-6,
            kernel_ms=sum(j-i for i,j,k in device if k=="KERNEL")*1e-6,
            gpu_busy_ms=busy*1e-6,gpu_span_ms=window*1e-6,gpu_idle_ms=(window-busy)*1e-6,
            host_graph_launch_ms=union(graph)*1e-6,graph_gpu_busy_ms=graph_gpu*1e-6,
            graph_launches=len(graph),cpu_scalar_span_ms=union(waits)*1e-6))
    return rows


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    target=a.root/"results"/"timeline"
    files=sorted(target.glob("*.sqlite"))
    rows=[]
    errors={}
    for file in files:
        try:
            rows.extend(read_sqlite(file))
        except sqlite3.Error as error:
            errors[file.name]=str(error)
    by=defaultdict(list)
    for row in rows:
        by[row["group"],row["method"]].append(row)
    result={g+"/"+m:dict(rounds=len(v),**{key:float(np.median([r[key] for r in v]))
        for key in v[0] if key.endswith("_ms") or key=="graph_launches"}) for (g,m),v in by.items()}
    receipts={}
    for path in (target/"requests").glob("*.json"):
        r=read(path)
        if r["method"] in ("svip","svip-opt"):
            receipts[r["group"],r["method"]]=r
    pairing={}
    for g in {k[0] for k in receipts}:
        arms=[receipts[g,m] for m in ("svip","svip-opt")]
        source=[target/"rounds"/f'{r["rid"]}.json' for r in arms]
        assert [file_hash(x) for x in source]==[r["rounds_sha256"] for r in arms]
        eager,graph=map(read,source)
        fields=("before","after","candidates","raw_emitted")
        equal=sum(all(x[k]==y[k] for k in fields) for x,y in zip(eager,graph))
        pairing[g]=dict(same_input=arms[0]["input_sha256"]==arms[1]["input_sha256"],
                        same_output=arms[0]["output_sha256"]==arms[1]["output_sha256"],
                        eager_rounds=len(eager),graph_rounds=len(graph),matched_rounds=equal,
                        draft_graph_steps=[r["graph_steps"] for r in arms])
    out=a.root/"analysis"
    out.mkdir(exist_ok=True)
    status="kernel-linked NVTX ranges" if rows else "no verified SQLite kernel correlations"
    write(out/"trace-results.json",dict(measurement=status,sources=[f.name for f in files],
        errors=errors,summary=result,rounds=rows,svip_same_trajectory=pairing))


if __name__=="__main__":
    main()
