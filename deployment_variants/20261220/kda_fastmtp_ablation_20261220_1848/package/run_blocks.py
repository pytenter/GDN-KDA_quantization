"""Block-level orchestration for a private engine adapter. One local Python process per block."""
import argparse,csv,fcntl,hashlib,itertools,json,os,subprocess,sys,time
from pathlib import Path
from design import ensure,digest
from rank_native import FIELDS,DEPTHS,reference,get_models,schedule,load_times,table

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def validate(block,rows,ref):
    ensure(len(rows)==len(block)==32,"Adapter must return exactly 32 records")
    for a,b in zip(block,rows):
        ensure(set(FIELDS)<=set(b),"Native CSV schema mismatch")
        ensure(all(str(a[k])==str(b[k]) for k in ("key","tag","sha","gpu","k","repeat")),"Unexpected job or order")
        r=ref[b["key"]]
        ensure(all(b[k]==r[k] for k in ("input_sha","output_sha","end")),"Output differs from A1")
        ensure(0<int(b["decode_ns"])<int(b["total_ns"]),"Invalid timer")
        ensure(int(b["decode_n"])+1==int(b["n"])==r["n"],"Token counts differ")

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def publish(path,data):
    tmp=path.with_name("tmp_"+str(time.time_ns()))
    table(tmp,data)
    tmp.replace(path)

def run(a):
    os.umask(0o077)
    files=[a.reference,a.models,a.incumbent,a.adapter]
    ensure(all(x.is_file() for x in files),"Check inputs and private adapter path")
    ref=reference(a.reference)
    models,gpu=get_models(a.models)
    ensure(gpu==os.environ.get("CUDA_VISIBLE_DEVICES"),"Use the same spare GPU UUID")
    folder=a.out.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    with (a.models.parent/"sweep.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return locked_run(a,ref,models,gpu,folder)

def locked_run(a,ref,models,gpu,folder):
    identity=dict(models=sha(a.models),adapter=sha(a.adapter),runner=sha(Path(__file__)),
                  engine=a.engine_id,scorer=sha(Path(__file__).with_name("rank_native.py")),gpu=gpu)
    identity_file=folder/"identity.json"
    if identity_file.exists():
        ensure(json.loads(identity_file.read_text())==identity,"Native program or weights changed. Use a fresh output path.")
    else:
        with identity_file.open("x") as f:
            json.dump(identity,f,indent=2)
    weights={}
    for m in models:
        key=m["tag"]
        ensure(Path(key).name==key and key not in (".",".."),"Unsafe model tag")
        p=a.incumbent if key=="old_R4" else a.models.parent/(key+"_s446")/"model-mtp.safetensors"
        ensure(sha(p)==m["sha"],"Changed checkpoint")
        weights[key]=p.resolve()
    jobs=list(schedule(ref,models,gpu,DEPTHS))
    sched=folder/"schedule.csv"
    if not sched.exists():
        publish(sched,jobs)
    ensure(read(sched)==[{k:str(v) for k,v in x.items()} for x in jobs],"Schedule drift")
    all_data=[]
    for n,blocks in itertools.groupby(jobs,key=lambda x:x["block"]):
        block=list(blocks)
        head=block[0]
        done=folder/("block_%02d"%n)
        stamp=digest([identity,block])
        if done.exists():
            rec=json.loads((done/"receipt.json").read_text())
            ensure(rec["stamp"]==stamp and rec["measurements"]==sha(done/"timing.csv"),"Cached measurements changed")
            rows=read(done/"timing.csv")
            validate(block,rows,ref)
        else:
            tmp=folder/(".partial_%02d_%d"%(n,time.time_ns()))
            tmp.mkdir()
            table(tmp/"jobs.csv",block)
            # Run the CUDA preflight in a transient process. The orchestrator holds no CUDA context.
            subprocess.run([sys.executable,"-c","from sweep import gpu_check; gpu_check()"],
                           cwd=Path(__file__).resolve().parent,check=True)
            cmd=[sys.executable,str(a.adapter.resolve()),"--jobs",str(tmp/"jobs.csv"),
                 "--weights",str(weights[head["tag"]]),"--out",str(tmp/"timing.csv")]
            with (tmp/"engine.log").open("xb") as log:
                subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
            rows=read(tmp/"timing.csv")
            validate(block,rows,ref)
            (tmp/"receipt.json").write_text(json.dumps(dict(stamp=stamp,measurements=sha(tmp/"timing.csv"))))
            tmp.rename(done)
        all_data.extend({k:x[k] for k in FIELDS} for x in rows)
        print("Verified block",n,"of 45",head["tag"],"k",head["k"],"repeat",head["repeat"],flush=True)
        if n==27:
            publish(folder/"partial_k234.csv",all_data)
        if a.stop_after_core and n==27:
            return
    publish(folder/"natural.csv",all_data)
    load_times(folder/"natural.csv",ref,models,gpu,DEPTHS)
    print("All scheduled measurements verified. Run rank_native.py on natural.csv.")

def main():
    p=argparse.ArgumentParser()
    for k in ("reference","models","incumbent","adapter","out"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--engine-id",required=True,help="Frozen private deployment code/config digest")
    p.add_argument("--stop-after-core",action="store_true",help="Stop after k=2,3,4. Resume without this flag.")
    run(p.parse_args())

if __name__=="__main__":
    main()
